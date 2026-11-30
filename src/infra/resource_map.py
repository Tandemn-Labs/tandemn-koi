from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from src.core.models import LADDER_ACTIONS, Placement, Plan, env_gpu_type
from tandemn_system_data.clients import (  # type: ignore[import-untyped]
    JobStore,
    PostgresClient,
    ResourceMapStore,
)
from tdcp import global_resource_map_pb2, resource_map_pb2, resource_map_service_pb2

ACTIVE_CHAIN_STATUSES = ("launching", "running")
WAITING_JOB_STATUSES = ("waiting",)
RANK_FAILURE_HISTORY_TICKS = 3
DEFAULT_TICK_INTERVAL_SECONDS = 300


def chain_id_for_rank(rank_id: str, chain_index: int) -> str:
    return f"{rank_id}_chain_{chain_index}"


def merge_hardware_catalogs(catalogs: Sequence[object]) -> dict[str, Any]:
    """Normalize Store provider catalogs into deployment X's region schema."""
    regions = []
    for hardware in catalogs:
        catalog = getattr(hardware, "catalog", None)
        if not isinstance(catalog, dict):
            continue
        source_regions = catalog.get("regions", [])
        if source_regions and isinstance(source_regions[0], dict):
            regions.extend(source_regions)
            continue
        cloud = catalog.get("cloud")
        if not isinstance(cloud, str):
            continue
        for region in source_regions:
            if not isinstance(region, str):
                continue
            regions.append(
                {
                    "cloud": cloud,
                    "region": region,
                    "instance_types": [
                        instance
                        for instance in catalog.get("instance_types", [])
                        if any(
                            offering.get("region") == region
                            for offering in instance.get("offerings", [])
                        )
                    ],
                }
            )
    return {"regions": regions}


@dataclass
class RankPlanningView:
    placement: Placement
    resource_state: resource_map_pb2.RankState | None


@dataclass
class JobPlanningView:
    job: dict[str, Any]
    ranks: dict[str, RankPlanningView]


@dataclass
class GlobalPlanningSnapshot:
    tick: int
    captured_at: datetime
    resource_map: global_resource_map_pb2.GlobalResourceMap
    job_intents: dict[str, JobPlanningView]
    model_catalogs: dict[str, dict[str, Any]]
    hardware_catalog: dict[str, Any]
    recent_rank_failures: list[dict[str, Any]]


@dataclass
class ClusterResourceSnapshot:
    tick: int | None
    resources: dict[str, Any]
    active_jobs: list[dict[str, Any]]
    pending_jobs: list[dict[str, Any]]
    model_catalogs: dict[str, dict[str, Any]] = field(kw_only=True)
    hardware_catalog: dict[str, Any] = field(kw_only=True)

    def resources_summary(self) -> dict[str, Any]:
        return self.resources

    def active_jobs_summary(self) -> list[dict[str, Any]]:
        return self.active_jobs

    def pending_jobs_summary(self) -> list[dict[str, Any]]:
        return self.pending_jobs

    def current_ladder(self, job_id: str) -> list[dict[str, Any]]:
        for job in self.active_jobs:
            if job.get("job_id", job.get("id")) == job_id:
                return list(job.get("current_ladder") or job.get("active_chains") or [])
        return []


@dataclass(frozen=True)
class AllocationUnit:
    """What one rank replica reserves and pays for."""

    env_key: str
    allocation_kind: str
    instance_type: str | None
    gpu_type: str | None
    gpus_per_unit: int
    price_per_unit_hour: float | None = None


class ResourceMapManager:
    """Read live resource maps and job/catalog state for Koi."""

    def __init__(
        self,
        user_id: str | None = None,
        postgres_client=None,
        rank_failure_history_seconds: int = RANK_FAILURE_HISTORY_TICKS
        * DEFAULT_TICK_INTERVAL_SECONDS,
        *,
        resource_map_stub=None,  # shortcut: make required when startup wiring is migrated.
        pool=None,
    ):
        self.user_id = user_id
        self._postgres_client = postgres_client
        self._rank_failure_history_seconds = int(rank_failure_history_seconds)
        self._resource_map_stub = resource_map_stub
        self._pool = pool
        self._resource_map_tick: int | None = None
        self._frozen_resource_map: global_resource_map_pb2.GlobalResourceMap | None = None
        self._frozen_planning_snapshot: GlobalPlanningSnapshot | None = None

    # ------------------------------------------------------------------
    # Tandemn Store access
    # ------------------------------------------------------------------

    def _client(self):
        if self._postgres_client is None:
            self._postgres_client = PostgresClient()
        return self._postgres_client

    def _effective_user_id(self, user_id: str | None = None) -> str:
        effective = user_id or self.user_id
        if not effective:
            raise ValueError("user_id is required for Tandemn Store resource map access")
        return effective

    def _resource_map_store(self, user_id: str | None = None):
        return ResourceMapStore(self._client(), user_id=self._effective_user_id(user_id))

    def hardware_catalog(self) -> dict[str, Any]:
        """Return all Store provider catalogs in deployment X's region schema."""
        from tandemn_system_data.clients import HardwareCatalogStore

        catalogs = HardwareCatalogStore(self._client()).all()
        catalog = merge_hardware_catalogs(catalogs)
        if not catalog["regions"]:
            raise ValueError("hardware catalog is required for deployment X")
        return catalog

    def model_catalog(self, model_id: str) -> dict[str, Any]:
        """Return one Store model catalog row, raising when absent."""
        from tandemn_system_data.clients import ModelCatalogStore

        catalog = ModelCatalogStore(self._client()).get(model_id)
        if catalog is None:
            raise ValueError(f"model catalog missing {model_id!r}")
        value = dict(catalog.model_dump(mode="json"))
        # ponytail: local catalog-read alias; centralize GPU identity if aliases expand.
        for entries in value.values():
            if not isinstance(entries, list):
                continue
            for entry in entries:
                if isinstance(entry, dict) and "gpu_type" in entry:
                    name = str(entry["gpu_type"] or "").upper().replace("_", "-")
                    entry["gpu_type"] = {
                        "RTX-PRO-6000": "RTXPRO6000",
                        "RTX-PRO-6000-BSE": "RTXPRO6000",
                        "RTX PRO 6000": "RTXPRO6000",
                    }.get(name, name)
        return value

    def _job_store(self):
        return JobStore(self._client())

    def _failure_since(self) -> datetime:
        return datetime.now(UTC) - timedelta(seconds=self._rank_failure_history_seconds)

    # ------------------------------------------------------------------
    # Live-state reconciliation (Layer 2): reserve LIVE replicas, not the
    # committed max_chains. The store tracks status per rank_id, not per
    # replica, so a rank whose second replica never materialized stays
    # RUNNING and koi reserved a whole box that sits physically empty
    # (real100gpubenchmark run-17: one H100 and one A100-80 held by dead
    # replicas of 8YFER0 / 9R10Y5, starving GLM/phi). gpu_metrics carry
    # (rank_id, chain_index), so per-replica liveness IS observable.
    # ------------------------------------------------------------------
    _REPLICA_LIVENESS_WINDOW_SECONDS = 2 * DEFAULT_TICK_INTERVAL_SECONDS
    _REPLICA_GRACE = timedelta(seconds=2 * DEFAULT_TICK_INTERVAL_SECONDS)

    def observed_replica_liveness(
        self,
        user_id: str | None,
        job_ids,
        window_seconds: int | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Per-rank live replicas + mean SM utilization from recent telemetry.

        Returns ``{rank_id: {"live_indexes": set[int], "avg_util": float|None}}``
        over the last ``window_seconds`` (default two ticks). A replica counts
        as LIVE if it emitted any gpu_metric row in the window - liveness, not
        activity - so an idle-but-alive low-traffic replica is never mistaken
        for dead. Fully defensive: any store failure yields ``{}`` so callers
        fall back to trusting the committed plan (keeps sim inert).
        """
        result: dict[str, dict[str, Any]] = {}
        ids = {str(j) for j in (job_ids or []) if j}
        if not ids:
            return result
        try:
            from tandemn_system_data.clients import GpuMetricStore

            store = GpuMetricStore(self._client())
            effective_user = self._effective_user_id(user_id)
        except Exception:
            return result
        seconds = int(window_seconds or self._REPLICA_LIVENESS_WINDOW_SECONDS)
        end = datetime.now(UTC)
        start = end - timedelta(seconds=seconds)
        for job_id in ids:
            try:
                rows = store.rows_for_job_window(effective_user, job_id, start, end)
            except Exception:
                continue
            for row in rows or []:
                rank_id = getattr(row, "rank_id", None)
                chain_index = getattr(row, "chain_index", None)
                if rank_id is None or chain_index is None:
                    continue
                if isinstance(chain_index, bool) or not isinstance(chain_index, int):
                    continue
                entry = result.setdefault(
                    str(rank_id),
                    {"live_indexes": set(), "_util_sum": 0.0, "_util_n": 0},
                )
                entry["live_indexes"].add(int(chain_index))
                util = getattr(row, "sm_utilization", None)
                if isinstance(util, (int, float)) and not isinstance(util, bool):
                    entry["_util_sum"] += float(util)
                    entry["_util_n"] += 1
        for entry in result.values():
            n = entry.pop("_util_n", 0)
            total = entry.pop("_util_sum", 0.0)
            entry["avg_util"] = (total / n) if n else None
        return result

    @staticmethod
    def _as_utc(value) -> datetime | None:
        if isinstance(value, datetime):
            return value if value.tzinfo else value.replace(tzinfo=UTC)
        if isinstance(value, str):
            try:
                parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError:
                return None
            return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)
        return None

    def _phantom_chain_ids(self, chains, user_id: str | None) -> set[str]:
        """Chain ids whose replica is DEAD - reserved but physically absent.

        A chain is reaped only when its rank has at least one live replica
        (positive-contrast: the telemetry channel works for this rank), the
        rank is older than the 2-tick launch grace, and this replica emitted
        nothing in the window. Never reaps a whole silent rank (fail-safe for
        sim, monitoring gaps, and cold starts - a fully-dead rank is handled
        by the store's active-status filter instead).
        """
        by_rank: dict[str, list[dict[str, Any]]] = {}
        job_ids: set[str] = set()
        for chain in chains:
            shape = chain.get("shape_json") or {}
            rank_id = shape.get("rank_id")
            if not rank_id:
                continue
            by_rank.setdefault(str(rank_id), []).append(chain)
            if chain.get("job_id"):
                job_ids.add(str(chain.get("job_id")))
        if not by_rank:
            return set()
        live = self.observed_replica_liveness(user_id, job_ids)
        if not live:
            return set()
        now = datetime.now(UTC)
        reap: set[str] = set()
        for rank_id, members in by_rank.items():
            live_indexes = (live.get(rank_id) or {}).get("live_indexes") or set()
            if not live_indexes:
                continue  # fail-safe: no telemetry for this rank -> trust commit
            for chain in members:
                created = self._as_utc(chain.get("rank_created_at"))
                if created is not None and (now - created) < self._REPLICA_GRACE:
                    continue  # launch grace: young rank, replicas may be cold-starting
                index = chain.get("chain_index")
                if index is None:
                    tail = str(chain.get("chain_id") or "").rsplit("_chain_", 1)
                    index = int(tail[1]) if len(tail) == 2 and tail[1].isdigit() else None
                if index is None:
                    continue
                if int(index) not in live_indexes:
                    chain_id = chain.get("chain_id")
                    if chain_id:
                        reap.add(str(chain_id))
        return reap

    # ------------------------------------------------------------------
    # Jobs and chains
    # ------------------------------------------------------------------

    def get_submitted_jobs(self, user_id: str | None = None) -> list[dict[str, Any]]:
        """Return waiting jobs for compatibility with the old submitted name."""
        return self.get_waiting_jobs(user_id=user_id)

    def get_running_jobs(
        self, user_id: str | None = None, *, failure_since: datetime | None = None
    ) -> list[dict[str, Any]]:
        """Return running jobs with active chains and recent rank failures."""
        effective_user_id = self._effective_user_id(user_id)
        jobs = self._job_store()
        failure_since = failure_since or self._failure_since()
        return [
            self._running_job_to_summary(
                running_job,
                jobs.failed_ranks_since(running_job.job.job_id, failure_since),
            )
            for running_job in jobs.running_jobs(effective_user_id)
        ]

    def get_waiting_jobs(
        self, user_id: str | None = None, *, failure_since: datetime | None = None
    ) -> list[dict[str, Any]]:
        """Return waiting jobs with failures from prior placement attempts."""
        effective_user_id = self._effective_user_id(user_id)
        jobs = self._job_store()
        failure_since = failure_since or self._failure_since()
        return [
            self._job_to_summary(job, jobs.failed_ranks_since(job.job_id, failure_since))
            for job in jobs.waiting_jobs(effective_user_id)
        ]

    def get_paused_jobs(self, user_id: str | None = None) -> list[dict[str, Any]]:
        """Return paused jobs for future preempt/resume support."""
        effective_user_id = self._effective_user_id(user_id)
        return [
            self._job_to_summary(job) for job in self._job_store().paused_jobs(effective_user_id)
        ]

    def get_running_chains(self, user_id: str | None = None) -> list[dict[str, Any]]:
        """Return active chains with owning job context."""
        chains: list[dict[str, Any]] = []
        for job in self.get_running_jobs(user_id=user_id):
            for chain in job.get("active_chains", []):
                chains.append({"job_id": job["job_id"], "user_id": job["user_id"], **chain})
        return chains

    @staticmethod
    def _model_dump(model) -> dict[str, Any]:
        dump = getattr(model, "model_dump", None)
        if callable(dump):
            return dump(mode="json")
        return dict(model)

    @classmethod
    def _job_to_summary(cls, job, recent_rank_failures=()) -> dict[str, Any]:
        raw = cls._model_dump(job)
        spec = dict(raw.get("spec_json") or {})
        job_features = dict(spec.get("job_features") or spec.get("features") or spec)
        return {
            "job_id": raw.get("job_id"),
            "user_id": raw.get("user_id"),
            "kind": raw.get("kind"),
            "status": raw.get("status"),
            "created_at": raw.get("created_at"),
            "finished_at": raw.get("finished_at"),
            "finish_reason": raw.get("finish_reason"),
            "job_features": job_features,
            "spec_json": spec,
            "input_source": raw.get("input_source") or {},
            "output_target": raw.get("output_target") or {},
            "recent_rank_failures": [
                cls._rank_failure_summary(rank) for rank in recent_rank_failures
            ],
        }

    @classmethod
    def _rank_failure_summary(cls, rank) -> dict[str, Any]:
        """Return rank failure feedback for the next planning tick."""
        raw = cls._model_dump(rank)
        return {
            "rank_id": raw["rank_id"],
            "plan_id": raw.get("plan_id"),
            "role": raw.get("role"),
            "shape_json": dict(raw.get("shape_json") or {}),
            "reason_code": raw.get("reason_code"),
            "failed_at": raw.get("updated_at"),
        }

    @classmethod
    def _rank_to_chains(cls, rank) -> list[dict[str, Any]]:
        raw = cls._model_dump(rank)
        rank_id = str(raw["rank_id"])
        max_chains = raw["n_replicas"]
        shape = dict(raw.get("shape_json") or {})
        shape["rank_id"] = rank_id
        return [
            {
                "chain_id": chain_id_for_rank(rank_id, chain_index),
                "chain_index": chain_index,
                "plan_id": raw.get("plan_id"),
                "role": raw.get("role"),
                "chain_status": raw.get("status"),
                "rank_created_at": raw.get("created_at"),
                "shape_json": dict(shape),
                "target_node": shape.get("target_node"),
            }
            for chain_index in range(max_chains)
        ]

    @classmethod
    def _running_job_to_summary(cls, running_job, recent_rank_failures=()) -> dict[str, Any]:
        job = cls._job_to_summary(running_job.job, recent_rank_failures)
        chains = [chain for rank in running_job.ranks for chain in cls._rank_to_chains(rank)]
        job["active_chains"] = chains
        job["current_ladder"] = chains
        return job

    # ------------------------------------------------------------------
    # Koi-facing snapshot API
    # ------------------------------------------------------------------

    def snapshot_resource_map(self, tick: int) -> global_resource_map_pb2.GlobalResourceMap:
        """Acquire the global map once for this tick."""
        if self._resource_map_tick == tick and self._frozen_resource_map is not None:
            return self.get_frozen_resource_map()

        response = self._resource_map_stub.GetCurrGlobalRM(
            resource_map_service_pb2.GetCurrGlobalRMRequest()
        )
        self._frozen_resource_map = deepcopy(response.global_resource_map)
        self._resource_map_tick = tick
        return self.get_frozen_resource_map()

    def get_frozen_resource_map(self) -> global_resource_map_pb2.GlobalResourceMap:
        """Return a copy so mutable protobuf messages cannot alter the cached observation."""
        if self._frozen_resource_map is None:
            raise RuntimeError("resource map has not been acquired for this tick")
        return deepcopy(self._frozen_resource_map)

    def snapshot_resource_state(self, tick: int) -> GlobalPlanningSnapshot:
        """Join the acquired RM with one read-only snapshot of Koi's database."""
        if self._resource_map_tick != tick:
            raise RuntimeError(f"resource map has not been acquired for tick {tick}")
        snapshot = self._frozen_planning_snapshot
        if snapshot is not None and snapshot.tick == tick:
            return deepcopy(snapshot)
        if self._pool is None:
            raise RuntimeError("PostgreSQL pool is required to capture planning inputs")
        resource_map = self.get_frozen_resource_map()
        captured_at = datetime.now(UTC)
        observed_job_ids = {
            job.job_id for cluster in resource_map.cluster_resource_maps for job in cluster.jobs
        }
        with self._pool.connection() as conn, conn.transaction():
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            jobs = {
                row["job_id"]: JobPlanningView(job=row, ranks={})
                for row in conn.execute(
                    "SELECT * FROM jobs WHERE status IN ('queued', 'pending', 'running') "
                    "OR job_id = ANY(%s) ORDER BY job_id",
                    (sorted(observed_job_ids),),
                )
            }
            job_ids = list(jobs)
            for row in conn.execute(
                "SELECT job_id, rank_id, cluster_id, pool_id, node_type_id, "
                "tensor_parallelism, pipeline_parallelism, "
                "min_replicas AS min_chains, max_replicas AS max_chains "
                "FROM placement WHERE job_id = ANY(%s) ORDER BY job_id, rank_id",
                (job_ids,),
            ):
                job_id, rank_id = row.pop("job_id"), row.pop("rank_id")
                jobs[job_id].ranks[rank_id] = RankPlanningView(
                    placement=Placement.from_dict(row, job_kind=jobs[job_id].job["kind"]),
                    resource_state=None,
                )
            model_ids = sorted({view.job["model_id"] for view in jobs.values()})
            model_catalogs = {
                row["model_id"]: {**row, "engine_defaults": {}}
                for row in conn.execute(
                    "SELECT * FROM model_architecture WHERE model_id = ANY(%s) ORDER BY model_id",
                    (model_ids,),
                )
            }
            for row in conn.execute(
                "SELECT * FROM job_engine_defaults WHERE model_id = ANY(%s) "
                "ORDER BY model_id, engine_name",
                (model_ids,),
            ):
                model_catalogs[row["model_id"]]["engine_defaults"][row["engine_name"]] = row
            hardware_catalog = {
                row["cloud_name"]: row["catalog"]
                for row in conn.execute(
                    "SELECT cloud_name, catalog FROM hardware_catalog ORDER BY cloud_name"
                )
            }
            recent_rank_failures = conn.execute(
                "SELECT tick, job_id, rank_id, rank_status FROM master_table "
                "WHERE tick >= %s AND tick < %s AND rank_status = 'failed' "
                "AND job_id = ANY(%s) ORDER BY tick, job_id, rank_id",
                (max(0, tick - RANK_FAILURE_HISTORY_TICKS), tick, job_ids),
            ).fetchall()

        phases_by_job: dict[str, set[int]] = {}
        for cluster in resource_map.cluster_resource_maps:
            for observed_job in cluster.jobs:
                view = jobs[observed_job.job_id]
                phases = phases_by_job.setdefault(observed_job.job_id, set())
                phases.add(observed_job.status.phase)
                for rank in observed_job.ranks:
                    view.ranks[rank.rank_id].resource_state = rank
                    phases.add(rank.status.phase)
        # TODO: define partial cluster-loss behavior in the follow-up PR.
        for job_id, phases in phases_by_job.items():
            view = jobs[job_id]
            if phases & {
                resource_map_pb2.WORKLOAD_PHASE_RUNNING,
                resource_map_pb2.WORKLOAD_PHASE_DEGRADED,
                resource_map_pb2.WORKLOAD_PHASE_DRAINING,
            }:
                view.job["status"] = "running"
            elif phases & {
                resource_map_pb2.WORKLOAD_PHASE_PENDING,
                resource_map_pb2.WORKLOAD_PHASE_STARTING,
            }:
                view.job["status"] = "pending"
            elif resource_map_pb2.WORKLOAD_PHASE_FAILED in phases:
                view.job["status"] = "failed"
            elif (
                phases == {resource_map_pb2.WORKLOAD_PHASE_SUCCEEDED}
                and view.ranks
                and all(rank.resource_state is not None for rank in view.ranks.values())
            ):
                view.job["status"] = "finished"

        snapshot = GlobalPlanningSnapshot(
            tick=tick,
            captured_at=captured_at,
            resource_map=resource_map,
            job_intents=jobs,
            model_catalogs=model_catalogs,
            hardware_catalog=hardware_catalog,
            recent_rank_failures=recent_rank_failures,
        )
        self._frozen_planning_snapshot = snapshot
        return deepcopy(snapshot)

    def _planning_snapshot(self) -> GlobalPlanningSnapshot:
        snapshot = self._frozen_planning_snapshot
        if snapshot is None or snapshot.tick != self._resource_map_tick:
            raise RuntimeError("planning inputs have not been captured for this tick")
        return snapshot

    def get_waiting_job_ids(self) -> list[str]:
        """Return stored queued jobs that have not become active in the frozen RM."""
        return [
            job_id
            for job_id, view in self._planning_snapshot().job_intents.items()
            if view.job["status"] == "queued"
        ]

    def get_job_detail(self, job_id: str) -> JobPlanningView:
        """Return this tick's job record with stored placements and reported rank states."""
        return deepcopy(self._planning_snapshot().job_intents[job_id])

    def get_placement(self, job_id: str, rank_id: str) -> Placement:
        """Return the database placement captured for this rank, without a new read."""
        return self._planning_snapshot().job_intents[job_id].ranks[rank_id].placement

    def get_all_cluster_ids(self) -> list[str]:
        """Return visible cluster IDs in snapshot order."""
        return [
            cluster.cluster.cluster_id
            for cluster in self.get_frozen_resource_map().cluster_resource_maps
        ]

    def get_all_pool_ids(self, cluster_id: str) -> list[str]:
        """Return pool IDs within the selected cluster."""
        for cluster in self.get_frozen_resource_map().cluster_resource_maps:
            if cluster.cluster.cluster_id == cluster_id:
                return [pool.id for pool in cluster.capacity_pools]
        raise KeyError(cluster_id)

    def get_all_node_type_ids(self, cluster_id: str, pool_id: str) -> list[str]:
        """Return node-type IDs within the selected cluster and pool."""
        for cluster in self.get_frozen_resource_map().cluster_resource_maps:
            if cluster.cluster.cluster_id != cluster_id:
                continue
            for pool in cluster.capacity_pools:
                if pool.id == pool_id:
                    return [node_type.id for node_type in pool.node_types]
        raise KeyError((cluster_id, pool_id))

    def get_active_job_ids(self) -> list[str]:
        """Return active and pending job IDs once, in snapshot order."""
        active_phases = {
            resource_map_pb2.WORKLOAD_PHASE_PENDING,
            resource_map_pb2.WORKLOAD_PHASE_STARTING,
            resource_map_pb2.WORKLOAD_PHASE_RUNNING,
            resource_map_pb2.WORKLOAD_PHASE_DEGRADED,
            resource_map_pb2.WORKLOAD_PHASE_DRAINING,
        }
        job_ids: list[str] = []
        seen: set[str] = set()
        for cluster in self.get_frozen_resource_map().cluster_resource_maps:
            for job in cluster.jobs:
                if job.status.phase in active_phases and job.job_id not in seen:
                    job_ids.append(job.job_id)
                    seen.add(job.job_id)
        return job_ids

    def get_rank_state(self, job_id: str, rank_id: str) -> resource_map_pb2.RankState:
        """Return the reported rank state, searching across all clusters."""
        for cluster in self.get_frozen_resource_map().cluster_resource_maps:
            for job in cluster.jobs:
                if job.job_id != job_id:
                    continue
                for rank in job.ranks:
                    if rank.rank_id == rank_id:
                        return rank
        raise KeyError((job_id, rank_id))

    def get_rank_chains(self, job_id: str, rank_id: str) -> list[resource_map_pb2.ChainState]:
        """Return explicitly reported chains with their lifecycle state."""
        return list(self.get_rank_state(job_id, rank_id).chains)

    def get_node_type(
        self, cluster_id: str, pool_id: str, node_type_id: str
    ) -> resource_map_pb2.NodeType:
        """Resolve a target from the frozen map."""
        for cluster in self.get_frozen_resource_map().cluster_resource_maps:
            if cluster.cluster.cluster_id != cluster_id:
                continue
            for pool in cluster.capacity_pools:
                if pool.id != pool_id:
                    continue
                for node_type in pool.node_types:
                    if node_type.id == node_type_id:
                        return node_type
        raise KeyError((cluster_id, pool_id, node_type_id))

    def get_capacity_summary(
        self, cluster_id: str, pool_id: str
    ) -> dict[str, dict[str, int | list[int]]]:
        """Return counts and physical/schedulable per-node capacity, keyed by node-type ID."""
        summary: dict[str, dict[str, int | list[int]]] = {}
        for node_type_id in self.get_all_node_type_ids(cluster_id, pool_id):
            node_type = self.get_node_type(cluster_id, pool_id, node_type_id)
            free_per_node = self.physical_free_capacity_per_node(cluster_id, pool_id, node_type_id)
            total_accelerators = node_type.total_count * node_type.accelerators_per_node
            unallocated_accelerators = sum(free_per_node)
            summary[node_type_id] = {
                "existing_nodes": node_type.total_count,
                "occupied_nodes": len(node_type.in_use),
                "total_accelerators": total_accelerators,
                "allocated_accelerators": total_accelerators - unallocated_accelerators,
                "unallocated_accelerators": unallocated_accelerators,
                "free_per_node": free_per_node,
                "schedulable_capacity": self.schedulable_capacity_per_node(
                    cluster_id, pool_id, node_type_id
                ),
            }
        return summary

    def physical_free_capacity_per_node(
        self, cluster_id: str, pool_id: str, node_type_id: str
    ) -> list[int]:
        """Subtract bound allocations only; pending and future demands are separate."""
        node_type = self.get_node_type(cluster_id, pool_id, node_type_id)
        free_capacity = []
        for physical_occupancy in node_type.in_use:
            allocated = sum(
                allocation.accelerator_count for allocation in physical_occupancy.allocations
            )
            free_capacity.append(node_type.accelerators_per_node - allocated)
        idle_nodes = node_type.total_count - len(node_type.in_use)
        return free_capacity + [node_type.accelerators_per_node] * idle_nodes

    def schedulable_capacity_per_node(
        self, cluster_id: str, pool_id: str, node_type_id: str
    ) -> list[int]:
        """Pack outstanding commitments with MostAllocated, preserving bound pods."""
        free_capacity = self.physical_free_capacity_per_node(cluster_id, pool_id, node_type_id)
        pod_demands = self._outstanding_pod_demands(cluster_id, pool_id, node_type_id)
        return self._pack_pod_demands(
            free_capacity, pod_demands, (cluster_id, pool_id, node_type_id)
        )

    def _outstanding_pod_demands(
        self, cluster_id: str, pool_id: str, node_type_id: str
    ) -> list[int]:
        """Collect unbound and future pods in job/rank/chain/pod order."""
        node_type = self.get_node_type(cluster_id, pool_id, node_type_id)
        bound_pods = {
            (allocation.job_id, allocation.rank_id, allocation.chain_id, allocation.pod_index)
            for physical_occupancy in node_type.in_use
            for allocation in physical_occupancy.allocations
        }
        future_chain_counts: dict[tuple[str, str], int] = {}
        for reservation in node_type.reserved_for_autoscaling:
            rank_key = (reservation.job_id, reservation.rank_id)
            future_chain_counts[rank_key] = (
                future_chain_counts.get(rank_key, 0) + reservation.additional_chains
            )
        pod_demands: list[int] = []
        for cluster in self.get_frozen_resource_map().cluster_resource_maps:
            if cluster.cluster.cluster_id != cluster_id:
                continue
            for job in sorted(cluster.jobs, key=lambda job: job.job_id):
                for rank in sorted(job.ranks, key=lambda rank: rank.rank_id):
                    requirements = [
                        (index, requirement)
                        for index, requirement in enumerate(rank.pod_requirements)
                        if requirement.pool_id == pool_id
                        and requirement.node_type_id == node_type_id
                    ]
                    if not requirements:
                        continue
                    future_chains = future_chain_counts.get((job.job_id, rank.rank_id), 0)
                    if rank.status.phase not in (
                        resource_map_pb2.WORKLOAD_PHASE_SUCCEEDED,
                        resource_map_pb2.WORKLOAD_PHASE_FAILED,
                    ):
                        # reported_chains = len(rank.chains) + future_chains
                        # if reported_chains < rank.max_chains:
                        #     raise ValueError(
                        #         f"rank {job.job_id}/{rank.rank_id}: {reported_chains} chains "
                        #         f"accounted for, max_chains={rank.max_chains}"
                        #     )
                        # TODO: TDCP should guarantee this. Check once its made.
                        # Unbound slots, including failed chains, retain the active rank's footprint.
                        for chain in sorted(rank.chains, key=lambda chain: chain.chain_id):
                            for pod_index, requirement in requirements:
                                pod_key = (job.job_id, rank.rank_id, chain.chain_id, pod_index)
                                if pod_key not in bound_pods:
                                    pod_demands.append(requirement.accelerator_count)
                    # Future copies reuse the rank template and follow its reported chains for ties.
                    for _ in range(future_chains):
                        pod_demands.extend(
                            requirement.accelerator_count for _, requirement in requirements
                        )
        return pod_demands

    @staticmethod
    def _pack_pod_demands(
        free_capacity: list[int], pod_demands: list[int], target: tuple[str, str, str]
    ) -> list[int]:
        """Pack into a copy, largest-first onto the fullest fitting node."""
        free_capacity = free_capacity.copy()
        for accelerator_count in sorted(pod_demands, reverse=True):
            fitting_nodes = [
                (available, index)
                for index, available in enumerate(free_capacity)
                if available >= accelerator_count
            ]
            if not fitting_nodes:
                raise ValueError(
                    f"target {target}: committed {accelerator_count}-accelerator pod cannot fit"
                )
            _, node_index = min(fitting_nodes)
            free_capacity[node_index] -= accelerator_count
        return free_capacity

    def rank_resource_requirements(
        self, placement: Placement
    ) -> list[resource_map_pb2.PodRequirement]:
        """Return the maximum commitment in chain/pod order; each pod fits one node."""
        node_type = self.get_node_type(
            placement.cluster_id, placement.pool_id, placement.node_type_id
        )
        if placement.tensor_parallelism > node_type.accelerators_per_node:
            raise ValueError(
                f"target {(placement.cluster_id, placement.pool_id, placement.node_type_id)}: "
                f"TP={placement.tensor_parallelism} exceeds "
                f"{node_type.accelerators_per_node} accelerators per node"
            )
        return [
            resource_map_pb2.PodRequirement(
                pool_id=placement.pool_id,
                node_type_id=placement.node_type_id,
                accelerator_count=placement.tensor_parallelism,
            )
            for _ in range(placement.max_chains * placement.pipeline_parallelism)
        ]

    def snapshot(self) -> ClusterResourceSnapshot:
        return self.snapshot_cluster_state(tick=None)

    def snapshot_cluster_state(self, tick) -> ClusterResourceSnapshot:
        failure_since = self._failure_since()
        resources = self.resources_summary()
        active_jobs = self.get_running_jobs(failure_since=failure_since)
        pending_jobs = self.get_waiting_jobs(failure_since=failure_since)
        model_ids: set[str] = set()
        for job in active_jobs + pending_jobs:
            spec = job.get("spec_json") or {}
            features = job.get("job_features") or {}
            model_id = spec.get("model_id") or features.get("model_id")
            if model_id:
                model_ids.add(str(model_id))
            for chain in job.get("active_chains") or []:
                model_id = (chain.get("shape_json") or {}).get("model_id")
                if model_id:
                    model_ids.add(str(model_id))
        return ClusterResourceSnapshot(
            tick=tick,
            resources=resources,
            active_jobs=active_jobs,
            pending_jobs=pending_jobs,
            model_catalogs={
                model_id: deepcopy(self.model_catalog(model_id)) for model_id in sorted(model_ids)
            },
            hardware_catalog=deepcopy(self.hardware_catalog()) if model_ids else {},
        )

    def resources_summary(self, user_id: str | None = None) -> dict[str, Any]:
        resource_map = self.get_resource_map(user_id=user_id)
        used_gpus, used_instances, used_pool_gpus = self._used_capacity(
            resource_map, user_id=user_id
        )
        return self._normalized_scheduling_summary(
            resource_map, used_gpus, used_instances, used_pool_gpus
        )

    @classmethod
    def _normalized_scheduling_summary(
        cls,
        resource_map,
        used_gpus: dict[str, int] | None = None,
        used_instances: dict[tuple[str, str], int] | None = None,
        used_pool_gpus: dict[tuple[str, str], int] | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Flatten the store ResourceMap to env_key -> capacity info.

        The store map carries total capacity only; ``free`` is derived here
        as ``total`` minus GPUs consumed by running chains (``used``).
        """
        used_gpus = used_gpus or {}
        used_instances = used_instances or {}
        used_pool_gpus = used_pool_gpus or {}
        raw = dict(resource_map.scheduling_summary())
        market = cls._default_market(resource_map)
        out: dict[str, dict[str, Any]] = {}
        for key, info in raw.items():
            body = dict(info)
            parts = str(key).split("|")
            if len(parts) == 5:
                env_key = str(key)
                body.setdefault("market", parts[0])
            elif len(parts) == 4:
                env_key = "|".join([market, *parts])
                body.setdefault("market", market)
            else:
                env_key = str(key)
            pools_by_instance: dict[str, dict[str, Any]] = {}
            pool_shapes: dict[str, tuple[str, int]] = {}
            for raw_pool in body.get("pools") or []:
                pool = dict(raw_pool)
                instance_type = str(pool.get("instance_type"))
                kind = str(
                    pool.get("allocation_kind") or pool.get("allocation_unit") or "instance"
                ).lower()
                gpus_per_instance = int(pool.get("gpus_per_instance", 1))
                total_instances = int(pool.get("total_instances", 0))
                raw_total = pool.get("total")
                total = (
                    int(raw_total) if raw_total is not None else total_instances * gpus_per_instance
                )
                aggregate = pools_by_instance.get(instance_type)
                if aggregate is None:
                    pool["total_instances"] = total_instances
                    pool["total"] = total
                    pool["merged_pool_count"] = 1
                    pool["merged_pool_sources"] = [
                        {
                            "pool_id": pool.get("pool_id"),
                            "fabric_id": pool.get("fabric_id", pool.get("fabric")),
                            "fabric_type": pool.get("fabric_type"),
                            "price_per_instance_hour": pool.get("price_per_instance_hour"),
                            "total_instances": total_instances,
                            "total": total,
                        }
                    ]
                    pools_by_instance[instance_type] = pool
                    pool_shapes[instance_type] = (kind, gpus_per_instance)
                    continue

                first_kind, first_gpus_per_instance = pool_shapes[instance_type]
                if kind != first_kind:
                    raise ValueError(
                        f"duplicate pool {instance_type!r} in env {env_key!r} has conflicting "
                        f"allocation kind: {first_kind!r} != {kind!r}"
                    )
                if gpus_per_instance != first_gpus_per_instance:
                    raise ValueError(
                        f"duplicate pool {instance_type!r} in env {env_key!r} has conflicting "
                        "gpus_per_instance: "
                        f"{first_gpus_per_instance} != {gpus_per_instance}"
                    )
                aggregate["total_instances"] += total_instances
                aggregate["total"] += total
                aggregate["merged_pool_count"] += 1
                aggregate["merged_pool_sources"].append(
                    {
                        "pool_id": pool.get("pool_id"),
                        "fabric_id": pool.get("fabric_id", pool.get("fabric")),
                        "fabric_type": pool.get("fabric_type"),
                        "price_per_instance_hour": pool.get("price_per_instance_hour"),
                        "total_instances": total_instances,
                        "total": total,
                    }
                )

            pools = []
            for instance_type, pool in pools_by_instance.items():
                kind, gpus_per_instance = pool_shapes[instance_type]
                total_instances = int(pool["total_instances"])
                if kind == "gpu":
                    free_instances = total_instances
                    free_gpus = max(
                        0,
                        int(pool["total"]) - used_pool_gpus.get((env_key, instance_type), 0),
                    )
                else:
                    free_instances = max(
                        0,
                        total_instances - used_instances.get((env_key, instance_type), 0),
                    )
                    free_gpus = free_instances * gpus_per_instance
                pool["free_instances"] = free_instances
                pool["free"] = free_gpus
                pools.append(pool)
            body["pools"] = pools
            body["free"] = (
                sum(int(pool["free"]) for pool in pools)
                if pools
                else max(0, int(body.get("total", 0)) - used_gpus.get(env_key, 0))
            )
            out[env_key] = body
        return out

    def _used_capacity(
        self, resource_map, user_id: str | None = None
    ) -> tuple[dict[str, int], dict[tuple[str, str], int], dict[tuple[str, str], int]]:
        """Return used GPUs by env and used instances by env/pool.

        Free capacity is not stored on the resource map (total-only); it is
        inferred by subtracting this from each env's total. One chain row is
        one launched serving unit. GPU-granular pools consume
        ``shape_json["count"]``; instance-atomic pools consume the full
        instance capacity that row reserved.

        The chain's placement env is resolved with precedence
        ``target_node`` -> ``shape_json["env"]`` -> ``shape_json["pool_id"]``;
        the store writes the env key into the first-class ``target_node``
        field. A 4-part legacy env is normalized to 5 parts with the map's
        default market.
        """
        default_market = self._default_market(resource_map)
        resources = self._normalized_scheduling_summary(resource_map)
        used_gpus: dict[str, int] = {}
        used_instances: dict[tuple[str, str], int] = {}
        used_pool_gpus: dict[tuple[str, str], int] = {}
        running_chains = list(self.get_running_chains(user_id=user_id))
        # Layer 2: drop reservations for dead replicas so a box held by a
        # phantom replica is returned to free capacity.
        phantom_chain_ids = self._phantom_chain_ids(running_chains, user_id)
        for chain in running_chains:
            if chain.get("chain_id") in phantom_chain_ids:
                continue
            shape = chain.get("shape_json") or {}
            raw_env = (
                chain.get("target_node")
                or shape.get("env")
                or shape.get("pool_id")
                or shape.get("target_node")
            )
            if raw_env is None:
                continue
            env_key = self._normalize_env_key(raw_env, default_market)
            # tandemn-store guarantees a positive int 'count' at launch; read
            # it directly with no parallelism-derived fallback.
            count = shape.get("count")
            if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
                raise ValueError(
                    f"chain {chain.get('chain_id')} shape_json missing positive int "
                    f"'count'; got {count!r}"
                )
            unit = self.resolve_allocation_unit(env_key, shape, resources)
            footprint = count if unit.allocation_kind == "gpu" else unit.gpus_per_unit
            used_gpus[env_key] = used_gpus.get(env_key, 0) + footprint
            if unit.allocation_kind == "instance" and unit.instance_type:
                key = (env_key, unit.instance_type)
                used_instances[key] = used_instances.get(key, 0) + 1
            elif unit.instance_type:
                key = (env_key, unit.instance_type)
                used_pool_gpus[key] = used_pool_gpus.get(key, 0) + footprint
        return used_gpus, used_instances, used_pool_gpus

    @classmethod
    def _normalize_env_key(cls, env, default_market: str) -> str:
        """Normalize an env (list/tuple or pipe string) to a 5-part key.

        A 4-part key (``cloud|region|zone|gpu_type``) is prefixed with the
        default market so it matches scheduling_summary's 5-part keys.
        """
        key = cls._env_key(env)
        parts = key.split("|")
        if len(parts) == 4:
            return "|".join([default_market, *parts])
        return key

    @staticmethod
    def _default_market(resource_map) -> str:
        markets = getattr(resource_map, "market", None)
        if markets is None:
            markets = getattr(resource_map, "capacity_type", None)
        if isinstance(markets, (list, tuple)) and markets:
            return str(markets[0])
        if markets:
            return str(markets)
        return "reserved"

    def dynamic_view(self, user_id: str | None = None) -> dict[str, Any]:
        resource_map = self.get_resource_map(user_id=user_id)
        used_gpus, used_instances, used_pool_gpus = self._used_capacity(
            resource_map, user_id=user_id
        )
        resources = self._normalized_scheduling_summary(
            resource_map, used_gpus, used_instances, used_pool_gpus
        )
        return {
            "resource_map_version": resource_map.version,
            "updated_at": resource_map.updated_at,
            "resources": resources,
            "running_jobs": self.get_running_jobs(user_id=user_id),
            "waiting_jobs": self.get_waiting_jobs(user_id=user_id),
            "paused_jobs": self.get_paused_jobs(user_id=user_id),
            "running_chains": self.get_running_chains(user_id=user_id),
        }

    def build_keep_all_plan(self, snapshot: ClusterResourceSnapshot) -> dict[str, dict[str, str]]:
        plan: dict[str, dict[str, str]] = {}
        for job in snapshot.active_jobs_summary():
            plan[job["job_id"]] = {"type": "keep"}
        for job in snapshot.pending_jobs_summary():
            plan[job["job_id"]] = {"type": "defer"}
        return plan

    # ------------------------------------------------------------------
    # Resource-map access and simulation
    # ------------------------------------------------------------------

    def get_resource_map(self, user_id: str | None = None):
        return self._resource_map_store(user_id=user_id).get()

    def refresh_resource_map(self, TandemnStore=None):
        return self.get_resource_map()

    def get_avail_capacity(self, env, gpu_type):
        env_key = self._env_key(env)
        requested_gpu = gpu_type or env_gpu_type(env)
        resources = self.resources_summary()
        info = resources.get(env_key)
        if info is None or (requested_gpu is not None and info.get("gpu_type") != requested_gpu):
            return 0
        return int(info.get("free", 0))

    def resolve_allocation_unit(
        self,
        env,
        config: dict[str, Any],
        resources: dict[str, dict[str, Any]] | None = None,
    ) -> AllocationUnit:
        """Resolve one rank replica to the pool Koi reserves.

        Cloud pools are instance-atomic. A config may use fewer GPUs than the
        instance has, but the full instance capacity and price are reserved.
        Pools marked allocation_kind="gpu" remain discrete-GPU pools.
        """
        resources = resources if resources is not None else self.resources_summary()
        env_key = self._env_key(env)
        info = resources.get(env_key)
        if info is None:
            raise ValueError(f"env {env_key!r} is not in the resource map")

        pool = self._select_pool(env_key, info, config)
        if pool is None:
            return AllocationUnit(env_key, "gpu", None, info.get("gpu_type"), 1, None)

        kind = str(pool.get("allocation_kind") or pool.get("allocation_unit") or "instance")
        kind = kind.lower()
        instance_type = pool.get("instance_type")
        gpu_type = pool.get("gpu_type") or info.get("gpu_type")
        if kind == "gpu":
            price = pool.get("price_per_gpu_hour") or pool.get("price_per_unit_hour")
            return AllocationUnit(env_key, "gpu", instance_type, gpu_type, 1, _float_or_none(price))

        gpus = int(pool.get("gpus_per_instance") or pool.get("gpus_per_unit") or 1)
        price = pool.get("price_per_instance_hour") or pool.get("price_per_unit_hour")
        return AllocationUnit(
            env_key, "instance", instance_type, gpu_type, gpus, _float_or_none(price)
        )

    def rank_capacity_per_replica(
        self,
        rank,
        resources: dict[str, dict[str, Any]] | None = None,
    ) -> int:
        return int(self.rank_allocation_summary(rank, resources)["capacity_per_replica"])

    def rank_capacity_footprint(
        self,
        rank,
        resources: dict[str, dict[str, Any]] | None = None,
    ) -> int:
        return int(rank.max_chains) * self.rank_capacity_per_replica(rank, resources)

    def rank_allocation_summary(
        self,
        rank,
        resources: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Return engine demand plus reserved capacity for one rank replica."""
        resources = resources if resources is not None else self.resources_summary()
        engine_gpus = rank.gpus_per_chain()
        unit = self.resolve_allocation_unit(rank.env, rank.config, resources)
        capacity = engine_gpus if unit.allocation_kind == "gpu" else unit.gpus_per_unit
        info = resources[unit.env_key]
        pool = self._select_pool(unit.env_key, info, rank.config)
        return {
            "allocation_kind": unit.allocation_kind,
            "instance_type": unit.instance_type,
            "gpus_per_unit": unit.gpus_per_unit,
            "price_per_unit_hour": unit.price_per_unit_hour,
            "capacity_per_replica": capacity,
            "free_capacity_gpus": int((pool or info).get("free", 0)),
            "engine_gpus": engine_gpus,
        }

    def pool_capacity(
        self,
        resources: dict[str, dict[str, Any]] | None = None,
    ) -> dict[tuple[str, str], dict[str, Any]]:
        """Return available allocation units for each instance pool."""
        resources = resources if resources is not None else self.resources_summary()
        capacity = {}
        for env, info in resources.items():
            for pool in info.get("pools") or []:
                instance_type = pool.get("instance_type")
                if not instance_type:
                    continue
                kind = str(
                    pool.get("allocation_kind") or pool.get("allocation_unit") or "instance"
                ).lower()
                gpus_per_unit = (
                    1
                    if kind == "gpu"
                    else int(pool.get("gpus_per_instance") or pool.get("gpus_per_unit") or 1)
                )
                free_gpus = int(pool.get("free", 0))
                capacity[(env, str(instance_type))] = {
                    "allocation_kind": kind,
                    "available_units": free_gpus // gpus_per_unit,
                    "gpus_per_unit": gpus_per_unit,
                    "free_gpus": free_gpus,
                }
        return capacity

    def requested_capacity(
        self,
        plan,
        resources: dict[str, dict[str, Any]] | None = None,
    ) -> tuple[dict[str, int], dict[tuple[str, str], dict[str, int]]]:
        """Return a plan's reserved GPUs by env and allocation units by pool."""
        resources = resources if resources is not None else self.resources_summary()
        typed = plan if isinstance(plan, Plan) else Plan.from_raw(plan, tick=0)
        by_env: dict[str, int] = {}
        by_pool: dict[tuple[str, str], dict[str, int]] = {}
        for action in typed.actions:
            if action.type not in LADDER_ACTIONS:
                continue
            for rank in action.ladder or []:
                allocation = self.rank_allocation_summary(rank, resources)
                env = self._env_key(rank.env)
                gpus = int(rank.max_chains) * int(allocation["capacity_per_replica"])
                by_env[env] = by_env.get(env, 0) + gpus

                instance_type = allocation.get("instance_type")
                if instance_type is None:
                    continue
                key = (env, str(instance_type))
                requested = by_pool.setdefault(key, {"units": 0, "gpus": 0})
                requested["units"] += (
                    gpus if allocation.get("allocation_kind") == "gpu" else int(rank.max_chains)
                )
                requested["gpus"] += gpus
        return by_env, by_pool

    def switch_pricing_map(self, resources: dict[str, dict[str, Any]] | None = None) -> dict:
        resources = resources if resources is not None else self.resources_summary()
        pricing: dict[str, dict[str, Any]] = {}
        for env, info in resources.items():
            by_instance = {}
            prices = []
            for pool in info.get("pools") or []:
                inst = pool.get("instance_type")
                price = pool.get("price_per_instance_hour") or pool.get("price_per_unit_hour")
                if inst and price is not None:
                    by_instance[str(inst)] = float(price)
                    prices.append(float(price))
            if by_instance:
                pricing[env] = {"by_instance_type": by_instance, "default": max(prices)}
        return pricing

    def check_resource_feasibility(self, plan, snapshot: ClusterResourceSnapshot):
        future = self.simulate_future_resources(plan, snapshot)
        violations = []
        pool_failed_envs = set()
        for env, info in future.items():
            for pool in info.get("pools") or []:
                if pool.get("free_units_after", 0) >= 0:
                    continue
                pool_failed_envs.add(env)
                unit = "GPUs" if pool.get("allocation_kind") == "gpu" else "instances"
                violations.append(
                    f"env {env} pool {pool.get('instance_type')}: requested "
                    f"{pool.get('requested_units', 0)} {unit}, only "
                    f"{pool.get('free_units_now', 0)} free"
                )
        violations.extend(
            f"env {env}: requested {-info['free_after']} more GPUs than available"
            for env, info in future.items()
            if info["free_after"] < 0 and env not in pool_failed_envs
        )
        return len(violations) == 0, violations

    def simulate_future_resources(self, plan, snapshot: ClusterResourceSnapshot):
        resources = snapshot.resources_summary()
        requested, requested_by_pool = self.requested_capacity(plan, resources)
        pool_capacity = self.pool_capacity(resources)
        out = {}
        for env, info in resources.items():
            free_now = int(info.get("free", 0))
            delta = int(requested.get(env, 0))
            pools = []
            for raw_pool in info.get("pools") or []:
                pool = dict(raw_pool)
                key = (env, str(pool.get("instance_type")))
                limit = pool_capacity.get(key, {})
                demand = requested_by_pool.get(key, {})
                pool["free_units_now"] = int(limit.get("available_units", 0))
                pool["requested_units"] = int(demand.get("units", 0))
                pool["free_units_after"] = pool["free_units_now"] - pool["requested_units"]
                pool["free_after"] = int(pool.get("free", 0)) - int(demand.get("gpus", 0))
                pools.append(pool)
            out[env] = {
                **info,
                "pools": pools,
                "free_now": free_now,
                "free_after": free_now - delta,
                "delta": -delta,
            }
        for env, delta in requested.items():
            if env not in out:
                out[env] = {"free_now": 0, "free_after": -delta, "delta": -delta}
        return out

    def simulate_resource_state_after(self, plan, snapshot: ClusterResourceSnapshot):
        return self.simulate_future_resources(plan, snapshot)

    def _requested_gpus_by_env(
        self,
        plan,
        resources: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, int]:
        """GPUs requested per env by a Plan's ladder-bearing actions.

        Accepts a typed Plan or any raw form Plan.from_raw accepts. Counts
        each rank's full GPU footprint (max_chains * tp * pp), not just its
        replica count.
        """
        return self.requested_capacity(plan, resources)[0]

    @staticmethod
    def _select_pool(env_key: str, info: dict[str, Any], config: dict[str, Any]) -> dict | None:
        pools = list(info.get("pools") or [])
        if not pools:
            return None
        instance_type = config.get("instance_type")
        if instance_type:
            for pool in pools:
                if pool.get("instance_type") == instance_type:
                    return pool
            raise ValueError(f"instance_type {instance_type!r} is not available in env {env_key}")
        if len(pools) == 1:
            return pools[0]
        choices = ", ".join(str(p.get("instance_type")) for p in pools)
        raise ValueError(f"env {env_key} has multiple pools; choose instance_type: {choices}")

    @staticmethod
    def _env_key(env) -> str:
        if isinstance(env, (tuple, list)):
            return "|".join(str(part) for part in env)
        return str(env)


def _float_or_none(value) -> float | None:
    return None if value is None else float(value)


def _smoke_resource_map():
    from tandemn_system_data.models import (  # type: ignore[import-untyped]
        Cloud,
        IntraMachineInterconnect,
        MachinePool,
        NetworkFabric,
        Region,
        ResourceMap,
        Zone,
    )

    pool_fields = getattr(MachinePool, "model_fields", {})
    pool_values = {
        "instance_family": "p4d",
        "gpu_type": "A100",
        "gpu_memory_gb": 40,
        "gpus_per_instance": 8,
        "total_instances": 2,
        "intra_machine_interconnect": IntraMachineInterconnect(type="nvlink_nvswitch"),
    }
    if "price_per_instance_hour" in pool_fields:
        pool_values["price_per_instance_hour"] = 32.77

    resource_fields = getattr(ResourceMap, "model_fields", {})
    resource_values = {
        "clouds": {
            "aws": Cloud(
                regions={
                    "us-east-2": Region(
                        zones={
                            "use2-az3": Zone(
                                network_fabrics={
                                    "efa-cluster-a": NetworkFabric(
                                        fabric_type="efa",
                                        gpu_direct_rdma=True,
                                        machine_pools={
                                            "p4d.24xlarge": MachinePool(**pool_values),
                                        },
                                    )
                                }
                            )
                        }
                    )
                }
            )
        }
    }
    if "market" in resource_fields:
        resource_values["market"] = ["reserved"]
    elif "capacity_type" in resource_fields:
        resource_values["capacity_type"] = ["reserved"]
    return ResourceMap(**resource_values)


class _SmokeResourceMapManager(ResourceMapManager):
    def __init__(self):
        super().__init__(user_id="usr_resource_map_smoke")

    def get_resource_map(self, user_id: str | None = None):
        return _smoke_resource_map()

    def get_running_jobs(
        self, user_id: str | None = None, *, failure_since: datetime | None = None
    ) -> list[dict[str, Any]]:
        return []

    def get_waiting_jobs(
        self, user_id: str | None = None, *, failure_since: datetime | None = None
    ) -> list[dict[str, Any]]:
        return []

    def get_paused_jobs(self, user_id: str | None = None) -> list[dict[str, Any]]:
        return []

    def get_running_chains(self, user_id: str | None = None) -> list[dict[str, Any]]:
        return []


def _run_smoke(manager: ResourceMapManager, label: str) -> dict[str, Any]:
    resources = manager.resources_summary()
    if not resources:
        raise RuntimeError(f"{label}: resource map is empty")

    env_key, info = next(iter(sorted(resources.items())))
    env_parts = env_key.split("|")
    if len(env_parts) != 5:
        raise AssertionError(f"{label}: env key must have 5 parts, got {env_key!r}")
    for required in ("free", "total", "gpu_type", "cloud", "region", "zone", "market"):
        if required not in info:
            raise AssertionError(f"{label}: env {env_key!r} missing {required!r}")

    free = int(info["free"])
    assert manager.get_avail_capacity(env_parts, info["gpu_type"]) == free
    pool: dict[str, Any] = next(iter(info.get("pools") or []), {})
    config = {"gpu_count": 1, "gpu_type": info["gpu_type"]}
    if pool.get("instance_type"):
        config["instance_type"] = pool["instance_type"]

    plan = {
        "actions": [
            {
                "job_id": "job_resource_map_smoke",
                "type": "place",
                "ladder": [
                    {
                        "role": "aggregate",
                        "env": env_parts,
                        "config": config,
                        "max_chains": 1,
                    }
                ],
            }
        ]
    }
    snapshot = manager.snapshot_cluster_state(tick=0)
    simulated = manager.simulate_future_resources(plan, snapshot)
    footprint = manager._requested_gpus_by_env(plan, resources)[env_key]
    if simulated[env_key]["free_after"] != free - footprint:
        raise AssertionError(
            f"{label}: expected free_after={free - footprint}, got {simulated[env_key]}"
        )
    ok, violations = manager.check_resource_feasibility(plan, snapshot)
    if not ok:
        raise AssertionError(f"{label}: feasible smoke plan failed: {violations}")

    dynamic = manager.dynamic_view()
    result = {
        "label": label,
        "env_key": env_key,
        "free": free,
        "total": int(info["total"]),
        "active_jobs": len(snapshot.active_jobs_summary()),
        "pending_jobs": len(snapshot.pending_jobs_summary()),
        "dynamic_view_keys": sorted(dynamic.keys()),
    }
    print(json.dumps(result, indent=2, default=str))
    return result


class _UsedCapacitySmokeManager(ResourceMapManager):
    """80 total A100 GPUs with one running 8-GPU chain placed via target_node.

    Pins the used-capacity contract: free = total - count = 80 - 8 = 72.
    The chain carries its env in the first-class ``target_node`` field (not
    ``shape_json['env']``), exercising the resolution precedence.
    """

    _ENV = "reserved|aws|us-east-2|use2-az3|A100"

    def __init__(self):
        super().__init__(user_id="usr_used_capacity_smoke")

    def get_resource_map(self, user_id: str | None = None):
        from tandemn_system_data.models import (
            Cloud,
            MachinePool,
            NetworkFabric,
            Region,
            ResourceMap,
            Zone,
        )

        pool = MachinePool(
            instance_family="p4d",
            gpu_type="A100",
            gpus_per_instance=8,
            total_instances=10,  # 10 * 8 = 80 total GPUs
        )
        clouds = {
            "aws": Cloud(
                regions={
                    "us-east-2": Region(
                        zones={
                            "use2-az3": Zone(
                                network_fabrics={
                                    "efa-cluster-a": NetworkFabric(
                                        fabric_type="efa",
                                        machine_pools={"p4d.24xlarge": pool},
                                    )
                                }
                            )
                        }
                    )
                }
            )
        }
        return ResourceMap(market=["reserved"], clouds=clouds)

    def get_running_chains(self, user_id: str | None = None) -> list[dict[str, Any]]:
        return [
            {
                "chain_id": "chain_used_capacity_smoke",
                "target_node": self._ENV,
                "shape_json": {"gpu_count": 8, "count": 8},
            }
        ]


def _run_used_capacity_check() -> dict[str, Any]:
    manager = _UsedCapacitySmokeManager()
    resources = manager.resources_summary()
    env = _UsedCapacitySmokeManager._ENV
    info = resources[env]
    if int(info["total"]) != 80:
        raise AssertionError(f"used-capacity: expected total=80, got {info['total']}")
    if int(info["free"]) != 72:
        raise AssertionError(f"used-capacity: expected free=72 (80-8), got {info['free']}")
    result = {"label": "used-capacity", "env_key": env, "total": 80, "free": int(info["free"])}
    print(json.dumps(result, indent=2, default=str))
    return result


def _main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test Koi ResourceMapManager")
    parser.add_argument("--user-id", help="Run against Tandemn Store for this user_id")
    args = parser.parse_args()

    if args.user_id:
        _run_smoke(ResourceMapManager(user_id=args.user_id), "tandemn-store")
    else:
        _run_smoke(_SmokeResourceMapManager(), "in-memory")
        _run_used_capacity_check()


if __name__ == "__main__":
    _main()
