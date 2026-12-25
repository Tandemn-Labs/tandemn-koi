"""
Frozen global observations and pod-shaped resource accounting.
ResourceMapManager acquires and manages planning inputs;
GlobalPlanningSnapshot holds those inputs for one tick.
"""

from __future__ import annotations

import json
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, field, fields
from datetime import UTC, datetime
from typing import Any

from src.core.models import (
    ActionType,
    EnvLabel,
    Placement,
    Plan,
    PlanAction,
    RankPlanningView,
    target_key,
)
from src.system.infra.cluster_consistency import check_clusters
from tandemn.resourcemap.v1alpha1 import (
    global_resource_map_pb2,
    resource_map_pb2,
    resource_map_service_pb2,
)

RANK_FAILURE_HISTORY_TICKS = 3
Target = tuple[str, str, str]


class ResourceCapacityError(ValueError):
    """A valid pod layout exceeds the target's existing capacity."""


_PENDING_PHASES = {
    resource_map_pb2.WORKLOAD_PHASE_UNBOUND,
    resource_map_pb2.WORKLOAD_PHASE_STARTING,
}
_ACTIVE_PHASES = _PENDING_PHASES | {resource_map_pb2.WORKLOAD_PHASE_RUNNING}

# TODO - Technically this should be a SHARED module in the python bindings that can be directly imported.
# Better for maintainability.


def chain_id_for_rank(rank_id: str, chain_index: int) -> str:
    """Legacy metric-adapter identity; never used for capacity accounting."""
    return f"{rank_id}_chain_{chain_index}"


_MARKETS = {
    resource_map_pb2.AVAILABILITY_MODEL_ON_DEMAND: "on_demand",
    resource_map_pb2.AVAILABILITY_MODEL_INTERRUPTIBLE: "spot",
    resource_map_pb2.AVAILABILITY_MODEL_QUEUED: "queued",
    resource_map_pb2.AVAILABILITY_MODEL_RESERVED: "reserved",
    resource_map_pb2.AVAILABILITY_MODEL_FIXED_ASSET: "fixed_asset",
    resource_map_pb2.AVAILABILITY_MODEL_UNSPECIFIED: "unspecified",
}
# TODO - Technically this should be a SHARED module in the python bindings that can be directly imported.
# Better for maintainability.


def placement_environment(placement: Placement, snapshot) -> EnvLabel:
    """Evidence/cost labels are derived facts, never physical placement addresses."""
    cluster = snapshot.get_cluster(placement.cluster_id).cluster
    node = snapshot.get_node_type(*placement.target)
    return (
        _MARKETS[node.availability_model],
        cluster.provider,
        cluster.region,
        node.zone,
        node.accelerator_model,
    )


def _node_type(resource_map, target: Target):
    for cluster in resource_map.cluster_resource_maps:
        if cluster.cluster.cluster_id == target[0]:
            for pool in cluster.capacity_pools:
                if pool.id == target[1]:
                    for node in pool.node_types:
                        if node.id == target[2]:
                            return node
    raise KeyError(target)


def _stored_placement(row, job_kind) -> Placement:
    """Keep the requested bounds intact until the S0 consistency check."""
    values = {f.name: row[f.name] for f in fields(Placement) if f.name in row}
    values["role"] = row["role"] or "aggregate"
    return Placement.from_dict(values, job_kind=job_kind)


@dataclass
class JobPlanningView:
    """

    # TODO (hetarth): document this
    Some important definitions to register -
    - Replacement: A rank is eligible to be replaced when either the cluster
    is lost, rank failed, it's chain/pod failed and no more chains/pods exist
    or a rank is LOST in cold start beyond a grace period.
    A rank is not to be replaced when
    - Stale or inconsistent RM observations — the job is "held" instead.
    ^ which is another important definiton.
    - An individual pod failure while another chain is still serving.

    This RM is intent based so
    - Waiting Jobs - Identifies jobs eligible for PLACE/DEFER.
    - Active Intent Jobs - Identifies jobs eligible for KEEP/SWAP, including failed deployments.

    """

    job: dict[str, Any]
    ranks: dict[str, RankPlanningView]
    # S0 records why each affected rank needs a replacement, e.g. {"r1": "startup_timeout"}.
    replacement_reason_by_rank: dict[str, str] = field(default_factory=dict)
    held: bool = False

    @property
    def waiting(self) -> bool:
        """Use PLACE or DEFER for a queued or displaced job with no ranks."""
        return self.job["status"] in {"queued", "pending"} and not self.ranks

    @property
    def active_intent(self) -> bool:
        """Use KEEP or SWAP for existing intent, even during startup or after failure."""
        return self.job["status"] == "running" or (
            self.job["status"] in {"pending", "failed"} and bool(self.ranks)
        )

    def update_job_and_ranks_from_rm(self, *, uncertain_clusters, dead_clusters, rank_reports):
        """Update this tick's planning view after S0 checks cluster consistency.

        Hold the job if any cluster is uncertain. If a cluster disappeared,
        replan its share, or the whole job if no ranks survived.
        TLDR - Reconciles observations and handles cluster loss.
        """
        if self.job["status"] == "finished":
            return
        for rid, rank in self.ranks.items():
            cid = rank.placement.cluster_id
            if cid in uncertain_clusters:
                self.held = True
            elif cid in dead_clusters:
                self.replacement_reason_by_rank[rid] = "cluster_lost"
        has_lost_ranks = bool(self.replacement_reason_by_rank)
        if has_lost_ranks:
            self.job["status"] = "pending"
            if len(self.replacement_reason_by_rank) == len(self.ranks):
                self.ranks.clear()
                self.replacement_reason_by_rank.clear()
                return
        if self.held:
            # Do not treat stale data as telemetry or evidence of a launch failure.
            if self.job["status"] == "queued":
                self.job["status"] = "pending"
            return
        phases = set()
        for rid, rank in self.ranks.items():
            if rid not in self.replacement_reason_by_rank:
                state = rank_reports[rank.placement.cluster_id, self.job["job_id"], rid]
                rank.resource_state = state
                phases.add(state.status.phase)
        if has_lost_ranks:
            return
        if resource_map_pb2.WORKLOAD_PHASE_RUNNING in phases:
            self.job["status"] = "running"
        elif phases & _PENDING_PHASES or (not phases and self.job["status"] == "running"):
            self.job["status"] = "pending"
        elif resource_map_pb2.WORKLOAD_PHASE_FAILED in phases:
            self.job["status"] = "failed"

    def active_ranks(self) -> list[RankPlanningView]:
        return [
            view
            for view in self.ranks.values()
            if view.resource_state is not None
            and view.resource_state.status.phase in _ACTIVE_PHASES
        ]


def current_ranks(view: JobPlanningView) -> list[RankPlanningView]:
    """Return retainable ranks in stable rank-ID order.
    Basically all ranks WITHOUT FAILED or LOST RANKS"""
    if not view.active_intent:
        return []
    return [
        rank
        for rid, rank in sorted(view.ranks.items())
        if view.replacement_reason_by_rank.get(rid) != "cluster_lost"
        and (
            rank.resource_state is None
            or rank.resource_state.status.phase != resource_map_pb2.WORKLOAD_PHASE_FAILED
        )
    ]


@dataclass
class ResourceSimulation:
    feasible: bool
    violations: list[dict[str, Any]]
    remaining: dict[str, list[int]] = field(default_factory=dict)


@dataclass
class GlobalPlanningSnapshot:
    """
    TODO (hetarth): Document this
    - uncertain_clusters: Stale RM form the current tick, that
    means we dont know anything about the current state of that cluster
    OR
    some missing ranks / wrong states i.e. the RM service has not properly
    ack'd the latest plan provided by the planner.
    - dead_clusters: It is absent in RM
    - reported_cluster_ids: all clusters that received a plan.
    - schedulable_clusters: all clusters that are eligible to get a plan
    """

    tick: int
    captured_at: datetime
    _resource_map: global_resource_map_pb2.GlobalResourceMap = field(repr=False)
    # TODO - Understand why field(repr=False) is needed here.
    job_intents: dict[str, JobPlanningView]
    model_catalogs: dict[str, dict[str, Any]]
    hardware_catalog: dict[str, Any]
    recent_rank_failures: list[dict[str, Any]]
    uncertain_clusters: dict[str, str] = field(default_factory=dict)
    dead_clusters: set[str] = field(default_factory=set)

    @property
    def reported_cluster_ids(self) -> set[str]:
        """All clusters receiving this tick, including those restricted to KEEP."""
        return {c.cluster.cluster_id for c in self._resource_map.cluster_resource_maps}

    @property
    def schedulable_clusters(self):
        return [
            c
            for c in self._resource_map.cluster_resource_maps
            if c.cluster.cluster_id not in self.uncertain_clusters
        ]

    # TODO - Not sure if all these deepcopies are needed. Check soon.
    @property
    def resource_map(self):
        return deepcopy(self._resource_map)

    def job_kinds(self) -> dict[str, str]:
        return {jid: view.job["kind"] for jid, view in self.job_intents.items()}

    def get_canonical_job_states(self) -> dict[str, str]:
        """A replacement of existing intent is a SWAP, including a failed launch."""
        return {
            jid: "running" if view.active_intent else "waiting"
            for jid, view in self.job_intents.items()
            if view.active_intent or view.waiting
        }

    def get_job_detail(self, job_id: str) -> JobPlanningView:
        return self.job_intents[job_id]

    def get_node_type(self, cluster_id: str, pool_id: str, node_type_id: str):
        return deepcopy(_node_type(self._resource_map, (cluster_id, pool_id, node_type_id)))

    def get_cluster(self, cluster_id: str):
        for cluster in self._resource_map.cluster_resource_maps:
            if cluster.cluster.cluster_id == cluster_id:
                return deepcopy(cluster)
        raise KeyError(cluster_id)

    # TODO (hetarth): The code is ambiguous especially around when engine_name is None.
    # needs to be documented properly.
    def model_catalog(self, model_id: str, engine_name: str | None = None) -> dict:
        catalog = deepcopy(self.model_catalogs[model_id])
        defaults = catalog.pop("engine_defaults")
        if engine_name is None:
            # Preserve the planner's vLLM preference; a sole alternative is unambiguous.
            engine_name = (
                "vllm"
                if "vllm" in defaults
                else next(iter(defaults))
                if len(defaults) == 1
                else None
            )
        if engine_name not in defaults:
            raise ValueError(f"model {model_id}: select an engine from {sorted(defaults)}")
        return {**catalog, **defaults[engine_name]}

    def active_jobs(self) -> list[JobPlanningView]:
        return [view for view in self.job_intents.values() if view.active_intent]

    def pending_jobs(self) -> list[JobPlanningView]:
        return [view for view in self.job_intents.values() if view.waiting]

    def resources_summary(self, *, remaining=None) -> dict[str, dict]:
        """Describe the planning inventory, reusing a frozen packing when available."""
        if remaining is None:
            remaining = ResourceMapManager.planning_capacity(self).remaining
        result = {}
        for cluster in self.schedulable_clusters:
            for pool in cluster.capacity_pools:
                for node in pool.node_types:
                    target = (cluster.cluster.cluster_id, pool.id, node.id)
                    free = remaining[target_key(target)]
                    result[target_key(target)] = {
                        "cluster_id": target[0],
                        "pool_id": target[1],
                        "node_type_id": target[2],
                        "accelerator_model": node.accelerator_model,
                        "instance_type": node.instance_type,
                        "accelerators_per_node": node.accelerators_per_node,
                        "total": node.total_count * node.accelerators_per_node,
                        "free": sum(free),
                        "free_per_node": free,
                        "total_count": node.total_count,
                        "price_per_node_hour": node.price_per_node_hour,
                    }
        return result


class ResourceMapManager:
    def __init__(self, *, resource_map_stub=None, pool=None):
        self._resource_map_stub = resource_map_stub
        self._pool = pool
        self._resource_map_tick: int | None = None
        self._frozen_resource_map = None
        self._frozen_planning_snapshot: GlobalPlanningSnapshot | None = None

    def snapshot_resource_map(self, tick: int):
        # TODO (Hetarth): need to extend the cluster dead timeout in operator / TDCP
        # to cover two stale Koi ticks. Only TDCP membership loss declares a cluster dead.
        if self._resource_map_tick != tick:
            response = self._resource_map_stub.GetCurrGlobalRM(
                resource_map_service_pb2.GetCurrGlobalRMRequest()
            )
            if not response.HasField("global_resource_map"):
                raise ValueError("TDCP returned no global resource map")
            self._frozen_resource_map = deepcopy(response.global_resource_map)
            self._resource_map_tick = tick
        return self.get_frozen_resource_map()

    def get_frozen_resource_map(self):
        if self._frozen_resource_map is None:
            raise RuntimeError("resource map has not been acquired for this tick")
        return deepcopy(self._frozen_resource_map)

    @staticmethod
    def _read_intent(conn, reported):
        """Only the latest complete decision defines membership. Placement rows outlive it.
        # TODO(hetarth): Document this
        # We still plan for ALL eligible jobs, including new and pending jobs.
        # The committed plan only determines which existing ranks belong to those jobs."""
        committed = conn.execute(
            "SELECT max(tick) AS tick FROM plans WHERE status = 'committed'"
        ).fetchone()["tick"]
        desired = {
            (r["job_id"], r["rank_id"])
            for r in conn.execute(
                "SELECT job_id, rank_id FROM plan_rank WHERE tick = %s", (committed,)
            )
        }
        known_jobs = {jid for jid, _ in desired | reported}
        jobs = {
            row["job_id"]: JobPlanningView(row, {})
            for row in conn.execute(
                "SELECT * FROM jobs WHERE status IN ('queued', 'pending', 'running') "
                "OR job_id = ANY(%s) ORDER BY job_id",
                (sorted(known_jobs),),
            )
        }
        placements = {}
        for row in conn.execute(
            "SELECT * FROM placement WHERE job_id = ANY(%s) ORDER BY job_id, rank_id",
            (list(jobs),),
        ):
            key = row["job_id"], row["rank_id"]
            job = jobs[row["job_id"]].job
            # Bootstrap existing installations before the first full plan_rank commit.
            if committed is None and (key in reported or job["status"] in {"running", "pending"}):
                desired.add(key)
            if key in desired:
                placements[key] = _stored_placement(row, job["kind"])
        if desired - placements.keys():
            raise ValueError("committed plan references a missing Koi placement")
        for jid, rid in sorted(desired):
            jobs[jid].ranks[rid] = RankPlanningView(placements[jid, rid])
        return jobs, placements, committed

    def snapshot_resource_state(self, tick: int) -> GlobalPlanningSnapshot:
        """Freeze planning inputs and screen stale clusters before any capacity checks."""
        if self._resource_map_tick != tick:
            raise RuntimeError(f"resource map has not been acquired for tick {tick}")
        snapshot = self._frozen_planning_snapshot
        if snapshot is not None and snapshot.tick == tick:
            return deepcopy(snapshot)
        if self._pool is None:
            raise RuntimeError("PostgreSQL pool is required to capture planning inputs")
        resource_map = self.get_frozen_resource_map()
        captured_at = datetime.now(UTC)
        reports = {
            (cluster.cluster.cluster_id, job.job_id, rank.rank_id): rank
            for cluster in resource_map.cluster_resource_maps
            for job in cluster.jobs
            for rank in job.ranks
            if rank.max_chains
        }
        reported = {(jid, rid) for _, jid, rid in reports}
        with self._pool.connection() as conn, conn.transaction():
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            jobs, placements, committed = self._read_intent(conn, reported)
            job_ids = list(jobs)
            model_ids = sorted({view.job["model_id"] for view in jobs.values()})
            model_catalogs = {
                row["model_id"]: {**row, "engine_defaults": {}}
                for row in conn.execute(
                    "SELECT * FROM model_architecture WHERE model_id = ANY(%s) ORDER BY model_id",
                    (model_ids,),
                )
            }
            for row in conn.execute(
                "SELECT * FROM job_engine_defaults WHERE model_id = ANY(%s) ORDER BY model_id, engine_name",
                (model_ids,),
            ):
                model_catalogs[row["model_id"]]["engine_defaults"][row["engine_name"]] = row
            hardware_catalog = {
                row["cloud_name"]: row["catalog"]
                for row in conn.execute(
                    "SELECT cloud_name, catalog FROM hardware_catalog ORDER BY cloud_name"
                )
            }
            failures = conn.execute(
                "SELECT tick, job_id, rank_id, rank_status FROM master_table "
                "WHERE tick >= %s AND tick < %s AND rank_status = 'failed' AND job_id = ANY(%s) ORDER BY tick, job_id, rank_id",
                (max(0, tick - RANK_FAILURE_HISTORY_TICKS), tick, job_ids),
            ).fetchall()
        uncertain, dead = check_clusters(resource_map.cluster_resource_maps, placements, committed)
        for view in jobs.values():
            view.update_job_and_ranks_from_rm(
                uncertain_clusters=uncertain, dead_clusters=dead, rank_reports=reports
            )
        snapshot = GlobalPlanningSnapshot(
            tick,
            captured_at,
            resource_map,
            jobs,
            model_catalogs,
            hardware_catalog,
            failures,
            uncertain,
            dead,
        )
        self._frozen_planning_snapshot = snapshot
        return deepcopy(snapshot)

    def _planning_snapshot(self):
        snapshot = self._frozen_planning_snapshot
        if snapshot is None or snapshot.tick != self._resource_map_tick:
            raise RuntimeError("planning inputs have not been captured for this tick")
        return snapshot

    def reconcile_job_statuses(self, snapshot: GlobalPlanningSnapshot) -> None:
        """A concurrent finish request always wins over a telemetry update."""
        with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cursor:
            cursor.executemany(
                "UPDATE jobs SET status = %s WHERE job_id = %s AND status <> 'finished' AND status <> %s",
                [
                    (view.job["status"], jid, view.job["status"])
                    for jid, view in sorted(snapshot.job_intents.items())
                    if (not view.held or "cluster_lost" in view.replacement_reason_by_rank.values())
                    and view.job["status"] in {"running", "pending", "failed"}
                ],
            )

    def get_job_detail(self, job_id: str) -> JobPlanningView:
        return deepcopy(self._planning_snapshot().job_intents[job_id])

    def get_placement(self, job_id: str, rank_id: str) -> Placement:
        return deepcopy(self._planning_snapshot().job_intents[job_id].ranks[rank_id].placement)

    def get_waiting_job_ids(self) -> list[str]:
        return [jid for jid, view in self._planning_snapshot().job_intents.items() if view.waiting]

    def get_all_cluster_ids(self) -> list[str]:
        return [
            cluster.cluster.cluster_id
            for cluster in self.get_frozen_resource_map().cluster_resource_maps
        ]

    def get_all_pool_ids(self, cluster_id: str) -> list[str]:
        for cluster in self.get_frozen_resource_map().cluster_resource_maps:
            if cluster.cluster.cluster_id == cluster_id:
                return [pool.id for pool in cluster.capacity_pools]
        raise KeyError(cluster_id)

    def get_all_node_type_ids(self, cluster_id: str, pool_id: str) -> list[str]:
        for cluster in self.get_frozen_resource_map().cluster_resource_maps:
            if cluster.cluster.cluster_id == cluster_id:
                for pool in cluster.capacity_pools:
                    if pool.id == pool_id:
                        return [node.id for node in pool.node_types]
        raise KeyError((cluster_id, pool_id))

    def get_active_job_ids(self) -> list[str]:
        return list(
            dict.fromkeys(
                job.job_id
                for cluster in self.get_frozen_resource_map().cluster_resource_maps
                for job in cluster.jobs
                if job.status.phase in _ACTIVE_PHASES
            )
        )

    def get_rank_state(self, job_id: str, rank_id: str):
        for cluster in self.get_frozen_resource_map().cluster_resource_maps:
            for job in cluster.jobs:
                if job.job_id == job_id:
                    for rank in job.ranks:
                        if rank.rank_id == rank_id:
                            return rank
        raise KeyError((job_id, rank_id))

    def get_rank_chains(self, job_id: str, rank_id: str):
        return list(self.get_rank_state(job_id, rank_id).chains)

    def get_node_type(self, cluster_id: str, pool_id: str, node_type_id: str, *, snapshot=None):
        resource_map = (
            snapshot.resource_map if snapshot is not None else self.get_frozen_resource_map()
        )
        return deepcopy(_node_type(resource_map, (cluster_id, pool_id, node_type_id)))

    @staticmethod
    def _physical(node, reductions) -> list[int]:
        """
        Keep bound pods on their actual nodes unless this plan retires them.

        # TODO (hetarth): This function has an important case to be documented -
        # If a SWAP happens, that leads to one rank being resized and another rank
        # being actually swappped to a different location, technically, only one rank
        # will be physically released. K8S repacking will be eligible for only ONE RANK
        # and it's resources. So releases are PER RANK and not PER JOB.
        #"""
        free = [node.accelerators_per_node] * node.total_count
        for i, occupied in enumerate(node.in_use):
            for allocation in occupied.allocations:
                key = allocation.job_id, allocation.rank_id
                if key in reductions:
                    _, kept = reductions[key]
                    if allocation.chain_id not in kept:
                        continue
                free[i] -= allocation.accelerator_count
        return free

    def physical_free_capacity_per_node(
        self, cluster_id: str, pool_id: str, node_type_id: str, *, snapshot=None
    ) -> list[int]:
        return self._physical(
            self.get_node_type(cluster_id, pool_id, node_type_id, snapshot=snapshot), {}
        )

    @staticmethod
    def _place_pod(free: list[int], width: int) -> bool:
        """MostAllocated: use the fullest fitting node, breaking ties by node index.
        largest pod first, fullest fitting node first."""
        fitting = [(available, i) for i, available in enumerate(free) if available >= width]
        if not fitting:
            return False
        _, index = min(fitting)
        free[index] -= width
        return True

    @classmethod
    def _pack_pod_demands(
        cls, free_capacity: list[int], pod_demands: list[int], target: Target
    ) -> list[int]:
        """
        Pack pod demands onto free nodes using MostAllocated.
        Pods are placed largest-first. Each pod goes on the fitting node with the
        least remaining free capacity (the fullest one), which keeps load packed
        onto fewer nodes and leaves larger contiguous free slots elsewhere.
        Operates on a copy of ``free_capacity`` and returns the residual free list.
        Raises ValueError if a demand cannot fit on any node for ``target``.
        """
        free = free_capacity.copy()
        for demand in sorted(pod_demands, reverse=True):
            if not cls._place_pod(free, demand):
                raise ValueError(f"target {target}: committed {demand}-accelerator pod cannot fit")
        return free

    @classmethod
    def pack_pods(cls, pods, free) -> dict[str, list[int]]:
        """Preview incremental demand on a working inventory; return only touched targets."""
        return {
            key: cls._pack_pod_demands(free[key], widths, tuple(json.loads(key)))
            for key, widths in pods.items()
        }

    @classmethod
    def planning_capacity(
        cls,
        snapshot: GlobalPlanningSnapshot,
        *,
        replacements: dict[str, dict[str, int]] | None = None,
    ) -> ResourceSimulation:
        """Apply reductions from job -> rank -> desired ceiling before packing new pods.

        TODO (hetarth) - document this flow.
        replacements is a data structure that tells per job rank changes
              planning_capacity(snapshot, replacements)
                             │
                             ▼
                    Calculate reductions
                             │
                             ▼
                        _remaining()
                             │
                    ┌────────┴─────────┐
                    ▼                  ▼
                _physical()     _committed_pods()
                    │                  │
                    └────────┬─────────┘
                             ▼
                     _pack_pod_demands()
                             │
                             ▼
                     ResourceSimulation
        """
        reductions = {}
        for jid, desired in (replacements or {}).items():
            for rid, rank in snapshot.get_job_detail(jid).ranks.items():
                state = rank.resource_state
                maximum = desired.get(rid, 0)
                if state is None or maximum >= state.max_chains:
                    continue
                # A shrink keeps whole chains in RM order, never repacking retained stages.
                kept = {chain.chain_id for chain in state.chains[:maximum]}
                reductions[jid, rid] = maximum, kept
        remaining, violations = cls._remaining(snapshot.schedulable_clusters, reductions)
        return ResourceSimulation(not violations, violations, remaining)

    @staticmethod
    def _committed_pods(cluster, pool_id, node, reductions):
        """TDCP reservations exclude existing chains, including their unbound stages.
        TODO (hetarth): create a testbed of scenarios where RM and Koi can have different
        resource views and hence simulation would diverge.
        """
        bound = defaultdict(set)
        for occupied in node.in_use:
            for allocation in occupied.allocations:
                key = (allocation.job_id, allocation.rank_id)
                bound[key, allocation.pod_index].add(allocation.chain_id)

        demands = []
        for entry in node.reserved_for_autoscaling:
            if (entry.job_id, entry.rank_id) in reductions:
                continue
            for pod in entry.pod_requirements:
                if pod.pool_id == pool_id and pod.node_type_id == node.id:
                    demands.extend([pod.accelerator_count] * entry.additional_chains)

        for job in cluster.jobs:
            for rank in job.ranks:
                if not rank.max_chains:
                    continue
                key = (job.job_id, rank.rank_id)
                if key in reductions:
                    maximum, chains = reductions[key]
                    extra = maximum - len(chains)
                else:
                    chains = {c.chain_id for c in rank.chains}
                    extra = 0
                for index, pod in enumerate(rank.pod_requirements):
                    if pod.pool_id != pool_id or pod.node_type_id != node.id:
                        continue
                    copies = len(chains - bound[key, index]) + extra
                    demands.extend([pod.accelerator_count] * copies)
        return demands

    @classmethod
    def _remaining(cls, clusters, reductions):
        """Pack the remaining demands against the cluster's physical free slots."""
        remaining = {}
        violations = []
        for cluster in clusters:
            for pool in cluster.capacity_pools:
                for node in pool.node_types:
                    target = (cluster.cluster.cluster_id, pool.id, node.id)
                    free = cls._physical(node, reductions)
                    try:
                        demands = cls._committed_pods(cluster, pool.id, node, reductions)
                        remaining[target_key(target)] = cls._pack_pod_demands(free, demands, target)
                    except ValueError as exc:
                        remaining[target_key(target)] = [0] * len(free)
                        violations.append(
                            {
                                "code": "existing_commitment_no_fit",
                                "target": list(target),
                                "message": str(exc),
                            }
                        )
        return remaining, violations

    def schedulable_capacity_per_node(
        self, cluster_id: str, pool_id: str, node_type_id: str
    ) -> list[int]:
        remaining, violations = self._remaining(
            self.get_frozen_resource_map().cluster_resource_maps, {}
        )
        for violation in violations:
            if violation["target"] == [cluster_id, pool_id, node_type_id]:
                raise ValueError(violation)
        return remaining[target_key((cluster_id, pool_id, node_type_id))]

    def get_capacity_summary(self, cluster_id: str, pool_id: str) -> dict:
        result = {}
        for node_id in self.get_all_node_type_ids(cluster_id, pool_id):
            node = self.get_node_type(cluster_id, pool_id, node_id)
            free = self.physical_free_capacity_per_node(cluster_id, pool_id, node_id)
            total = node.total_count * node.accelerators_per_node
            result[node_id] = {
                "existing_nodes": node.total_count,
                "occupied_nodes": len(node.in_use),
                "total_accelerators": total,
                "allocated_accelerators": total - sum(free),
                "unallocated_accelerators": sum(free),
                "free_per_node": free,
                "schedulable_capacity": self.schedulable_capacity_per_node(
                    cluster_id, pool_id, node_id
                ),
            }
        return result

    @staticmethod
    def validate_rank_capacity(placement: Placement, node) -> None:
        """Reject impossible widths and maximum commitments before enumerating pods."""
        if placement.tensor_parallelism > node.accelerators_per_node:
            raise ValueError(
                f"target {placement.target}: TP={placement.tensor_parallelism} exceeds {node.accelerators_per_node} accelerators per node"
            )
        if placement.max_chains * placement.pipeline_parallelism > node.total_count * (
            node.accelerators_per_node // placement.tensor_parallelism
        ):
            raise ResourceCapacityError(
                f"target {placement.target}: maximum chain commitment cannot fit on existing nodes"
            )

    def rank_resource_requirements(self, placement: Placement, snapshot=None):
        node = (
            _node_type(snapshot._resource_map, placement.target)
            if snapshot is not None
            else self.get_node_type(*placement.target)
        )
        self.validate_rank_capacity(placement, node)
        return [
            resource_map_pb2.PodRequirement(
                pool_id=placement.pool_id,
                node_type_id=placement.node_type_id,
                accelerator_count=placement.tensor_parallelism,
            )
            for _ in range(placement.max_chains * placement.pipeline_parallelism)
        ]

    @staticmethod
    def _new_pod_indices(placement: Placement, old: RankPlanningView | None) -> range:
        """Each chain has PP stages. Reusing an execution only adds stages above its ceiling."""
        committed = 0
        if old is not None:
            if old.placement.execution_key() != placement.execution_key():
                raise ValueError(f"{placement.rank_id}: rank ID reused across execution changes")
            if old.resource_state is not None:
                committed = old.resource_state.max_chains
        stages = placement.pipeline_parallelism
        return range(committed * stages, placement.max_chains * stages)

    @classmethod
    def pod_demands(cls, placements, *, retained=()) -> dict[str, list[int]]:
        """Return TP-wide pods for full placements or growth above retained commitments."""
        current = {rank.placement.rank_id: rank for rank in retained if rank.placement.rank_id}
        pods: dict[str, list[int]] = defaultdict(list)
        for p in placements:
            indices = cls._new_pod_indices(p, current.get(p.rank_id))
            if indices:
                pods[target_key(p)].extend([p.tensor_parallelism] * len(indices))
        return dict(pods)

    def simulate_job_finish(
        self, job_id: str, snapshot: GlobalPlanningSnapshot
    ) -> ResourceSimulation:
        return self.simulate_plan_resources(
            Plan(snapshot.tick, [PlanAction(job_id, ActionType.TERMINATE)]), snapshot
        )

    def simulate_plan_resources(self, plan, snapshot: GlobalPlanningSnapshot) -> ResourceSimulation:
        """Pack the complete destination after applying the selected releases once."""
        try:
            plan = Plan.from_raw(plan, tick=snapshot.tick, job_kinds=snapshot.job_kinds())
            if len(plan.job_ids()) != len(plan.actions):
                raise ValueError("duplicate job action")
            replacements = {}
            for action in plan.actions:
                view = snapshot.job_intents.get(action.job_id)
                if view and view.held and action.type != ActionType.KEEP:
                    raise ValueError(f"{action.job_id}: uncertain cluster requires KEEP")
                ids = [r.placement.rank_id for r in action.ladder or [] if r.placement.rank_id]
                if len(ids) != len(set(ids)):
                    raise ValueError(f"{action.job_id}: duplicate rank ID")
                if action.type == ActionType.SWAP:
                    replacements[action.job_id] = {
                        r.placement.rank_id: r.placement.max_chains
                        for r in action.ladder or []
                        if r.placement.rank_id
                    }
                elif action.type == ActionType.TERMINATE:
                    replacements[action.job_id] = {}
            # Draining pods can temporarily block existing commitments. Such targets
            # offer zero slots; unrelated targets can still accept placements.
            remaining = self.planning_capacity(snapshot, replacements=replacements).remaining
        except (ValueError, TypeError, KeyError) as exc:
            return ResourceSimulation(False, [{"code": "invalid_plan", "message": str(exc)}])
        demands: dict[str, list[tuple]] = {}
        for action in sorted(plan.actions, key=lambda a: a.job_id):
            if action.type not in {ActionType.PLACE, ActionType.SWAP}:
                continue
            if not action.ladder:
                return ResourceSimulation(
                    False,
                    [
                        {
                            "code": "empty_ladder",
                            "job_id": action.job_id,
                            "message": "deployment requires ranks",
                        }
                    ],
                )
            current = {}
            if action.type == ActionType.SWAP:
                current = snapshot.get_job_detail(action.job_id).ranks
            for index, rank in enumerate(action.ladder):
                placement = rank.placement
                try:
                    snapshot.get_job_detail(action.job_id)
                    if placement.cluster_id in snapshot.uncertain_clusters:
                        raise ValueError(f"{placement.cluster_id}: uncertain cluster")
                    self.validate_rank_capacity(
                        placement, _node_type(snapshot._resource_map, placement.target)
                    )
                    indices = self._new_pod_indices(placement, current.get(placement.rank_id))
                except (KeyError, ValueError, TypeError) as exc:
                    code = (
                        "pod_no_fit"
                        if isinstance(exc, ResourceCapacityError)
                        else "invalid_placement"
                    )
                    return ResourceSimulation(
                        False,
                        [
                            {
                                "code": code,
                                "job_id": action.job_id,
                                "rank_id": placement.rank_id,
                                "target": list(placement.target),
                                "message": str(exc),
                            }
                        ],
                    )
                key = target_key(placement)
                for pod_index in indices:
                    chain, stage = divmod(pod_index, placement.pipeline_parallelism)
                    demands.setdefault(key, []).append(
                        (
                            placement.tensor_parallelism,
                            action.job_id,
                            placement.rank_id or f"rank[{index:08d}]",
                            chain,
                            stage,
                        )
                    )
        for key, requests in demands.items():
            free = remaining[key]
            for count, jid, rid, chain, pod in sorted(
                requests, key=lambda item: (-item[0], *item[1:])
            ):
                if not self._place_pod(free, count):
                    return ResourceSimulation(
                        False,
                        [
                            {
                                "code": "pod_no_fit",
                                "target": json.loads(key),
                                "job_id": jid,
                                "rank_id": rid,
                                "chain_index": chain,
                                "pod_index": pod,
                                "accelerator_count": count,
                                "free_per_node": free.copy(),
                                "message": f"{jid}/{rid}: {count}-accelerator pod cannot fit at {key}",
                            }
                        ],
                    )
        return ResourceSimulation(True, [], remaining)

    def check_resource_feasibility(
        self, plan, snapshot: GlobalPlanningSnapshot
    ) -> ResourceSimulation:
        return self.simulate_plan_resources(plan, snapshot)

    @staticmethod
    def build_keep_all_plan(snapshot: GlobalPlanningSnapshot):
        return {
            jid: {"type": "defer" if state == "waiting" else "keep"}
            for jid, state in snapshot.get_canonical_job_states().items()
        }
