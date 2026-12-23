"""
Frozen global observations and pod-shaped resource accounting.
ResourceMapManager acquires and manages planning inputs;
GlobalPlanningSnapshot holds those inputs for one tick.
"""

from __future__ import annotations

import json
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, field, fields, replace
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


@dataclass
class JobPlanningView:
    job: dict[str, Any]
    ranks: dict[str, RankPlanningView]

    def active_ranks(self) -> list[RankPlanningView]:
        return [
            view
            for view in self.ranks.values()
            if view.resource_state is not None
            and view.resource_state.status.phase in _ACTIVE_PHASES
        ]


def _current_by_id(view: JobPlanningView) -> dict[str, RankPlanningView]:
    """An unobserved placement still reserves capacity; a failed rank cannot be retained."""
    if view.job["status"] not in {"pending", "running"}:
        return {}
    return {
        rid: rank
        for rid, rank in sorted(view.ranks.items())
        if rank.resource_state is None
        or rank.resource_state.status.phase != resource_map_pb2.WORKLOAD_PHASE_FAILED
    }


def current_ranks(view: JobPlanningView) -> list[RankPlanningView]:
    """Return live and outstanding placements in stable rank-ID order."""
    return list(_current_by_id(view).values())


def _committed_maximum(rank: RankPlanningView) -> int:
    """A bound change can reach Store and the observed rank in different ticks."""
    observed = rank.resource_state
    return max(rank.placement.max_chains, observed.max_chains if observed is not None else 0)


def execution_key(placement: Placement) -> str:
    """Only unchanged execution can reuse a rank's committed pods during a rollout."""
    values = placement.to_dict()
    for key in (
        "rank_id",
        "rank_traffic_share",
        "min_chains",
        "max_chains",
        "misc_kubernetes_labels",
    ):
        values.pop(key, None)
    return json.dumps(values, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass
class ResourceSimulation:
    feasible: bool
    violations: list[dict[str, Any]]
    remaining: dict[str, list[int]] = field(default_factory=dict)


@dataclass
class GlobalPlanningSnapshot:
    tick: int
    captured_at: datetime
    _resource_map: global_resource_map_pb2.GlobalResourceMap = field(repr=False)
    # TODO - Understand why field(repr=False) is needed here.
    job_intents: dict[str, JobPlanningView]
    model_catalogs: dict[str, dict[str, Any]]
    hardware_catalog: dict[str, Any]
    recent_rank_failures: list[dict[str, Any]]

    # TODO - Not sure if all these deepcopies are needed. Check soon.
    @property
    def resource_map(self):
        return deepcopy(self._resource_map)

    def job_kinds(self) -> dict[str, str]:
        return {jid: view.job["kind"] for jid, view in self.job_intents.items()}

    def get_canonical_job_states(self) -> dict[str, str]:
        """Map lifecycle states; to the agent, pending and running both mean running."""
        return {
            jid: "running" if view.job["status"] in {"pending", "running"} else "waiting"
            for jid, view in self.job_intents.items()
            if view.job["status"] in {"pending", "running", "queued"}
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
        return [
            view
            for view in self.job_intents.values()
            if view.job["status"] in {"pending", "running"}
        ]

    def pending_jobs(self) -> list[JobPlanningView]:
        return [view for view in self.job_intents.values() if view.job["status"] == "queued"]

    def resources_summary(self, *, remaining=None) -> dict[str, dict]:
        """Describe the planning inventory, reusing a frozen packing when available."""
        if remaining is None:
            inventory = ResourceMapManager.planning_capacity(self)
            if not inventory.feasible:
                raise ValueError(inventory.violations)
            remaining = inventory.remaining
        result = {}
        for cluster in self._resource_map.cluster_resource_maps:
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
        if self._resource_map_tick != tick:
            response = self._resource_map_stub.GetCurrGlobalRM(
                resource_map_service_pb2.GetCurrGlobalRMRequest()
            )
            self._frozen_resource_map = deepcopy(response.global_resource_map)
            self._resource_map_tick = tick
        return self.get_frozen_resource_map()

    def get_frozen_resource_map(self):
        if self._frozen_resource_map is None:
            raise RuntimeError("resource map has not been acquired for this tick")
        return deepcopy(self._frozen_resource_map)

    # TODO (hetarth): code smells, break it down further to make it more readable
    def snapshot_resource_state(self, tick: int) -> GlobalPlanningSnapshot:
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
                row["job_id"]: JobPlanningView(row, {})
                for row in conn.execute(
                    "SELECT * FROM jobs WHERE status IN ('queued', 'pending', 'running') "
                    "OR job_id = ANY(%s) ORDER BY job_id",
                    (sorted(observed_job_ids),),
                )
            }
            job_ids = list(jobs)
            placement_fields = {item.name for item in fields(Placement)}
            for row in conn.execute(
                "SELECT * FROM placement WHERE job_id = ANY(%s) ORDER BY job_id, rank_id",
                (job_ids,),
            ):
                jid, rid = row["job_id"], row["rank_id"]
                placement_values = {
                    name: value for name, value in row.items() if name in placement_fields
                }
                placement_values["role"] = row["role"] or "aggregate"
                # TODO: the placement.from dict is needed to validate the min_chains
                # and max_chains values against the job_kind == batch and
                # some more validation / business logic for placement
                # very important when we start asking users for overrides
                placement = Placement.from_dict(placement_values, job_kind=jobs[jid].job["kind"])
                jobs[jid].ranks[rid] = RankPlanningView(placement)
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
        phases_by_job: dict[str, set[int]] = {}
        for cluster in resource_map.cluster_resource_maps:
            for observed in cluster.jobs:
                view = jobs[observed.job_id]
                phases = phases_by_job.setdefault(observed.job_id, set())
                phases.add(observed.status.phase)
                for rank in observed.ranks:
                    view.ranks[rank.rank_id].resource_state = rank
                    phases.add(rank.status.phase)
        # TODO: partial cluster loss and status-only evidence rows belong to the follow-up PR.
        for jid, phases in phases_by_job.items():
            view = jobs[jid]
            if resource_map_pb2.WORKLOAD_PHASE_RUNNING in phases:
                view.job["status"] = "running"
            # TODO (hetarth : I think UNBOUND should be in FAILED. Discuss.
            elif phases & _PENDING_PHASES:
                view.job["status"] = "pending"
            elif resource_map_pb2.WORKLOAD_PHASE_FAILED in phases:
                view.job["status"] = "failed"

        reported_clusters = {
            cluster.cluster.cluster_id for cluster in resource_map.cluster_resource_maps
        }
        for jid, view in jobs.items():
            # Stored pending/running states come from earlier RM reconciliation.
            if jid in observed_job_ids or view.job["status"] not in {"pending", "running"}:
                continue
            placement_clusters = {entry.placement.cluster_id for entry in view.ranks.values()}
            # TDCP omits completed jobs; a timed-out cluster can also be absent from the view.
            if placement_clusters and placement_clusters <= reported_clusters:
                view.job["status"] = "finished"
        snapshot = GlobalPlanningSnapshot(
            tick, captured_at, resource_map, jobs, model_catalogs, hardware_catalog, failures
        )
        self._frozen_planning_snapshot = snapshot
        return deepcopy(snapshot)

    def _planning_snapshot(self):
        snapshot = self._frozen_planning_snapshot
        if snapshot is None or snapshot.tick != self._resource_map_tick:
            raise RuntimeError("planning inputs have not been captured for this tick")
        return snapshot

    def reconcile_job_statuses(self, snapshot: GlobalPlanningSnapshot) -> None:
        """Persist reported statuses and completion inferred in this tick's snapshot."""
        observed = {
            job.job_id
            for cluster in snapshot.resource_map.cluster_resource_maps
            for job in cluster.jobs
        }
        with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cursor:
            cursor.executemany(
                "UPDATE jobs SET status = %s WHERE job_id = %s",
                [
                    (view.job["status"], jid)
                    for jid, view in sorted(snapshot.job_intents.items())
                    if jid in observed or view.job["status"] == "finished"
                ],
            )

    def get_job_detail(self, job_id: str) -> JobPlanningView:
        return deepcopy(self._planning_snapshot().job_intents[job_id])

    def get_placement(self, job_id: str, rank_id: str) -> Placement:
        return deepcopy(self._planning_snapshot().job_intents[job_id].ranks[rank_id].placement)

    def get_waiting_job_ids(self) -> list[str]:
        return [
            jid
            for jid, view in self._planning_snapshot().job_intents.items()
            if view.job["status"] == "queued"
        ]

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
    def _physical(node, released: set[str]) -> list[int]:
        # This is just a helper providing the
        # ACTUAL free capacity and not the autoscaling/pending capacity.
        # WHAT IS running.
        return [
            node.accelerators_per_node
            - sum(
                allocation.accelerator_count
                for allocation in occupied.allocations
                if allocation.job_id not in released
            )
            for occupied in node.in_use
        ] + [node.accelerators_per_node] * (node.total_count - len(node.in_use))

    def physical_free_capacity_per_node(
        self, cluster_id: str, pool_id: str, node_type_id: str, *, snapshot=None
    ) -> list[int]:
        return self._physical(
            self.get_node_type(cluster_id, pool_id, node_type_id, snapshot=snapshot), set()
        )

    @staticmethod
    def _place_pod(free: list[int], width: int) -> bool:
        """MostAllocated: use the fullest fitting node, breaking ties by node index."""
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
        cls, snapshot: GlobalPlanningSnapshot, *, released=()
    ) -> ResourceSimulation:
        """Reserve observed allocations and pending Store intent once per job/rank.

        Only the steady-state counterfactual can release jobs before packing.
        """
        released = set(released)
        commitments: dict[Target, dict[tuple[str, str], Placement]] = defaultdict(dict)
        for view in snapshot.active_jobs():
            jid = view.job["job_id"]
            if jid in released:
                continue
            for rid, rank in _current_by_id(view).items():
                p = rank.placement
                maximum = _committed_maximum(rank)
                if maximum > p.max_chains:
                    p = replace(p, max_chains=maximum)
                commitments[p.target][jid, rid] = p
        remaining, violations = cls._remaining(snapshot._resource_map, released, commitments)
        return ResourceSimulation(not violations, violations, remaining)

    @classmethod
    def _committed_pods(cls, cluster, pool_id, node, released, pending):
        """Return only pods not already deducted from this target's physical free slots."""
        bound = defaultdict(set)
        for occupied in node.in_use:
            for allocation in occupied.allocations:
                key = (allocation.job_id, allocation.rank_id)
                bound[key, allocation.pod_index].add(allocation.chain_id)

        reservations = defaultdict(list)
        for entry in node.reserved_for_autoscaling:
            if entry.job_id not in released:
                reservations[entry.job_id, entry.rank_id].append(entry)

        demands = []

        def reserve(key, stages, maximum, chains):
            extra = sum(r.additional_chains for r in reservations.pop(key, ()))
            for index, width in stages.items():
                # A chain can be partially bound, or draining after leaving RankState.
                # Fill the maximum per stage, including any larger explicit reservation.
                allocated = bound[key, index]
                unbound = len(chains - allocated)
                copies = max(maximum - len(allocated), unbound + extra)
                demands.extend([width] * copies)

        for job in cluster.jobs:
            if job.job_id in released:
                continue
            for rank in job.ranks:
                stages = {
                    i: pod.accelerator_count
                    for i, pod in enumerate(rank.pod_requirements)
                    if pod.pool_id == pool_id and pod.node_type_id == node.id
                }
                if not stages:
                    continue
                key = (job.job_id, rank.rank_id)
                if rank.status.phase == resource_map_pb2.WORKLOAD_PHASE_FAILED:
                    reserve(key, stages, 0, set())
                    continue
                maximum = rank.max_chains
                intent = pending.pop(key, None)
                if intent is not None:
                    cls.validate_rank_capacity(intent, node)
                    if len(stages) != intent.pipeline_parallelism or any(
                        width != intent.tensor_parallelism for width in stages.values()
                    ):
                        raise ValueError(f"{job.job_id}/{rank.rank_id}: conflicting pod layout")
                    maximum = max(maximum, intent.max_chains)
                reserve(key, stages, maximum, {chain.chain_id for chain in rank.chains})

        # Store can precede RankState, even when a subset of its pods has bound.
        for key, placement in pending.items():
            cls.validate_rank_capacity(placement, node)
            stages = dict.fromkeys(
                range(placement.pipeline_parallelism), placement.tensor_parallelism
            )
            reserve(key, stages, placement.max_chains, set())

        # An explicit RM reservation survives a missing rank observation.
        for entries in reservations.values():
            for entry in entries:
                widths = [
                    pod.accelerator_count
                    for pod in entry.pod_requirements
                    if pod.pool_id == pool_id and pod.node_type_id == node.id
                ]
                demands.extend(widths * entry.additional_chains)
        return demands

    @classmethod
    def _remaining(cls, resource_map, released: set[str], commitments=None):
        """Pack observed reservations, merging matching desired maxima exactly once."""
        commitments = dict(commitments or {})
        remaining = {}
        violations = []
        for cluster in resource_map.cluster_resource_maps:
            for pool in cluster.capacity_pools:
                for node in pool.node_types:
                    target = (cluster.cluster.cluster_id, pool.id, node.id)
                    free = cls._physical(node, released)
                    try:
                        demands = cls._committed_pods(
                            cluster, pool.id, node, released, dict(commitments.pop(target, {}))
                        )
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
        for target, ranks in commitments.items():
            for jid, rid in ranks:
                violations.append(
                    {
                        "code": "missing_commitment_target",
                        "job_id": jid,
                        "rank_id": rid,
                        "target": list(target),
                        "message": f"{jid}/{rid}: committed target absent from the snapshot",
                    }
                )
        return remaining, violations

    def schedulable_capacity_per_node(
        self, cluster_id: str, pool_id: str, node_type_id: str
    ) -> list[int]:
        remaining, violations = self._remaining(self.get_frozen_resource_map(), set())
        if violations:
            raise ValueError(violations)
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
            if execution_key(old.placement) != execution_key(placement):
                raise ValueError(f"{placement.rank_id}: rank ID reused across execution changes")
            committed = _committed_maximum(old)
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

    def simulate_plan_resources(
        self, plan, snapshot: GlobalPlanningSnapshot, *, overlap: bool = False
    ) -> ResourceSimulation:
        """Pack a destination, or test the rollout before any release is confirmed.

        During overlap, old ranks stay committed. An unchanged rank pays only for
        growth; a replacement needs its entire footprint alongside the old one.
        """
        submitted = plan
        try:
            plan = Plan.from_raw(plan, tick=snapshot.tick, job_kinds=snapshot.job_kinds())
            if len(plan.job_ids()) != len(plan.actions):
                raise ValueError("duplicate job action")
            for action in plan.actions:
                ids = [r.placement.rank_id for r in action.ladder or [] if r.placement.rank_id]
                if len(ids) != len(set(ids)):
                    raise ValueError(f"{action.job_id}: duplicate rank ID")
            if not isinstance(submitted, Plan):
                actions = (
                    submitted.get("actions", list(submitted.values()))
                    if isinstance(submitted, dict)
                    else submitted
                )
                if isinstance(actions, dict):
                    actions = actions.values()
                for source, action in zip(actions, plan.actions, strict=True):
                    for raw, rank in zip(
                        source.get("ladder") or [], action.ladder or [], strict=True
                    ):
                        # Preview ties use declared rank IDs, or the stable proposal order.
                        rank.placement = replace(
                            rank.placement, rank_id=raw["placement"].get("rank_id")
                        )
        except (ValueError, TypeError, KeyError) as exc:
            return ResourceSimulation(False, [{"code": "invalid_plan", "message": str(exc)}])
        released = {
            a.job_id
            for a in plan.actions
            if not overlap and a.type in {ActionType.SWAP, ActionType.TERMINATE}
        }
        inventory = self.planning_capacity(snapshot, released=released)
        if not inventory.feasible:
            return ResourceSimulation(False, inventory.violations)
        remaining = inventory.remaining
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
            if overlap and action.type == ActionType.SWAP and action.job_id in snapshot.job_intents:
                current = _current_by_id(snapshot.get_job_detail(action.job_id))
            for index, rank in enumerate(action.ladder):
                placement = rank.placement
                try:
                    snapshot.get_job_detail(action.job_id)
                    pods = self.rank_resource_requirements(placement, snapshot)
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
                            pods[pod_index].accelerator_count,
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
        self, plan, snapshot: GlobalPlanningSnapshot, *, overlap: bool = False
    ) -> ResourceSimulation:
        return self.simulate_plan_resources(plan, snapshot, overlap=overlap)

    @staticmethod
    def build_keep_all_plan(snapshot: GlobalPlanningSnapshot):
        return {
            jid: {"type": "defer" if state == "waiting" else "keep"}
            for jid, state in snapshot.get_canonical_job_states().items()
        }
