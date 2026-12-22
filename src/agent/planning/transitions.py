"""Peak loss and pod overlap before an operator has confirmed any releases."""

import json
import math
from collections import defaultdict
from dataclasses import dataclass, field

from src.agent.planning.decision import current_ranks, execution_key
from src.agent.planning.scoring import LATENCY, TPS
from src.core.models import (
    LADDER_ACTIONS,
    ActionType,
    PlanAction,
    deployment_ladder_identity,
    target_key,
)
from src.system.infra.resource_map import ResourceMapManager
from src.validation import throughput_met
from tandemn.resourcemap.v1alpha1 import resource_map_pb2 as rm


@dataclass(frozen=True)
class TransitionLimits:
    """Maximum simultaneously exposed fractions, independent of S3's change count."""

    job: float = 0.10
    service: float = 0.10
    domain: float = 0.10

    def __post_init__(self):
        if not all(0 <= v <= 1 for v in (self.job, self.service, self.domain)):
            raise ValueError("exposure limits must be in [0, 1]")


@dataclass
class Change:
    pods: dict[str, list[int]] = field(default_factory=lambda: defaultdict(list))
    lost: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    violations: list[str] = field(default_factory=list)
    readiness: dict = field(default_factory=dict)


def recovery_error(job, action):
    """Recovery credit is available only after the failing service improves.

    Compare like metrics. Idle throughput is demand, never a capacity ceiling.
    Refuse to buy improvements in one breached dimension by regressing another.
    """
    health = job.get("health") or {}
    observed = health.get("observed") or {}
    forecast = action.predicted_y or {}
    reasons = set(health.get("reasons") or ())
    if health.get("status") not in {"critical", "degraded"}:
        return None
    if not health.get("rehabilitation_eligible"):
        return "not eligible for recovery this tick"
    if not action.target_tps or not action.achieved_tps:
        return "recovery needs measured demand and forecast service"
    capacity_breach = reasons.intersection(
        {"zero_throughput", "throughput_shortfall", "queue_critical", "queue_growing"}
    )
    if not throughput_met(action.achieved_tps, action.target_tps):
        return "recovery leaves the sizing target uncovered"
    if (
        capacity_breach
        and (observed.get(TPS) or 0) >= (forecast.get(TPS) or 0)
        and (job["kind"] == "batch" or (observed.get("depth_req_q") or 0) > 0)
    ):
        return "no capacity improvement under measured backlog"
    improved = bool(capacity_breach)
    for name, cause in zip(LATENCY, ("ttft_breach", "tpot_breach"), strict=True):
        before, after = observed.get(name), forecast.get(name)
        if before is not None and (after is None or after > before):
            return f"recovery regresses {name}"
        if cause in reasons:
            if before is None or after is None or after >= 0.9 * before:
                return f"recovery does not materially improve {name}"
            improved = True
    if not reasons:
        improved = observed.get(TPS) is not None and action.achieved_tps > observed[TPS]
    if not improved:
        return "no measured recovery gain"
    return None


def _ready(rank) -> int:
    """Never count a reservation or a partially started chain as serving."""
    state = rank.resource_state
    if state is None:
        return 0
    return sum(
        chain.status.phase == rm.WORKLOAD_PHASE_RUNNING
        and len(chain.pods) == rank.placement.pipeline_parallelism
        and all(p.status.phase == rm.WORKLOAD_PHASE_RUNNING for p in chain.pods)
        for chain in state.chains
    )


class TransitionModel:
    """Use the same frozen, additive change model for the restricted solve and S5."""

    def __init__(self, snapshot, limits: TransitionLimits):
        self.snapshot = snapshot
        self.limits = limits
        self.resources = snapshot.resources_summary()
        self.unavailable: set[str] = set()
        self.conflicts: list[str] = []
        self.free = {key: info["free_per_node"].copy() for key, info in self.resources.items()}
        self.capacity: dict[str, float] = defaultdict(float)
        self.ranks: dict = {}
        self.outstanding: dict[str, list[int]] = defaultdict(list)
        for view in snapshot.active_jobs():
            job = view.job
            jid = job["job_id"]
            for rank in current_ranks(view):
                p = rank.placement
                if target_key(p) not in self.free:
                    self.unavailable.add(jid)
                    self.conflicts.append(f"{jid}: committed target absent from the snapshot")
                    continue
                ready = _ready(rank)
                state = rank.resource_state
                committed = max(state.max_chains, len(state.chains)) if state is not None else 0
                deficit = max(0, p.max_chains - committed)
                if deficit:
                    self.outstanding[target_key(p)].extend(
                        [p.tensor_parallelism] * (p.pipeline_parallelism * deficit)
                    )
                # The per-rank launch estimate is already aggregated over max_chains.
                # Idle observed throughput is not an estimate of serving capacity.
                lineage = rank.planning.prediction_lineage or {}
                rate = (lineage.get("decision_y") or rank.planning.predicted_y or {}).get(TPS)
                unit = job.get("osl_token_avg") if job["kind"] == "online" else 1
                per_chain = 0.0
                if rate and unit and float(rate) > 0 and float(unit) > 0:
                    per_chain = float(rate) / (p.max_chains * float(unit))
                    if not math.isfinite(per_chain):
                        per_chain = 0.0
                groups = {
                    self._group("job", job["kind"], jid),
                    self._group("service", job["kind"], job.get("priority_class") or "STANDARD"),
                    self._group("domain", job["kind"], p.cluster_id),
                }
                zone = getattr(snapshot.get_node_type(*p.target), "zone", None)
                if zone:
                    groups.add(self._group("domain", job["kind"], p.cluster_id, zone))
                if job.get("service_id"):
                    groups.add(self._group("service", job["kind"], "id", job["service_id"]))
                self.ranks[jid, p.rank_id] = (ready, per_chain, groups)
                for group in groups:
                    self.capacity[group] += ready * per_chain
        for key, demands in self.outstanding.items():
            try:
                self.free[key] = ResourceMapManager._pack_pod_demands(
                    self.free[key], demands, tuple(json.loads(key))
                )
            except ValueError as exc:
                self.conflicts.append(f"cannot cover outstanding commitments: {exc}")
                self.free[key] = [0] * len(self.free[key])

    @staticmethod
    def _group(name, *parts):
        return name + ":" + json.dumps(parts, separators=(",", ":"))

    def allowance(self, group: str) -> float:
        return self.capacity[group] * getattr(self.limits, group.split(":", 1)[0])

    def pack(self, pods, free=None):
        """Return a new packing witness; never consume budget by testing a candidate."""
        base = self.free if free is None else free
        return {
            key: ResourceMapManager._pack_pod_demands(base[key], widths, tuple(json.loads(key)))
            for key, widths in pods.items()
        }

    def demands(self, jid, placements):
        current = {
            r.placement.rank_id: r.placement
            for r in current_ranks(self.snapshot.get_job_detail(jid))
        }
        pods = defaultdict(list)
        for p in placements:
            old = current.get(p.rank_id)
            extra = max(0, p.max_chains - (old.max_chains if old else 0))
            if extra:
                pods[target_key(p)].extend(
                    [p.tensor_parallelism] * (p.pipeline_parallelism * extra)
                )
        return dict(pods)

    def change_blocker(self, jid):
        """Lifecycle checks that can rule out a move before buying any forecasts."""
        job = self.snapshot.job_intents[jid].job
        if jid in self.unavailable:
            return f"{jid}: committed target absent from the snapshot"
        if job.get("deployment_status") == "deployment_pending":
            return f"{jid}: another deployment is in flight"
        if (
            job.get("deployment_status") == "deployment_not_materialized"
            and job.get("deployment_retry_allowed") is not True
        ):
            return f"{jid}: retry is blocked or exhausted"
        if job["status"] == "pending":
            return f"{jid}: pending intent cannot be replaced"
        if job["status"] != "running":
            return None
        health = job.get("health") or {}
        if health.get("status") == "unknown":
            return f"{jid}: incomplete active telemetry"
        if health.get("status") in {"critical", "degraded"}:
            if not health.get("rehabilitation_eligible"):
                return f"{jid}: not eligible for recovery this tick"
        elif self.snapshot.tick - health.get("last_swap_tick", -10000) < health.get(
            "swap_cooldown_ticks", 2
        ):
            return f"{jid}: active change cooldown"
        return None

    def change(self, action: PlanAction) -> Change:
        """A new runtime overlaps the old one, even for a same-job replacement."""
        delta = Change()
        if action.type not in LADDER_ACTIONS:
            return delta
        jid = action.job_id
        view = self.snapshot.get_job_detail(jid)
        job = view.job
        if blocker := self.change_blocker(jid):
            delta.violations.append(blocker)
            return delta
        if job.get(
            "deployment_status"
        ) == "deployment_not_materialized" and deployment_ladder_identity(action.ladder) in (
            job.get("attempted_deployment_identities") or ()
        ):
            delta.violations.append(f"{jid}: cannot retry a failed deployment shape")
        current = {rank.placement.rank_id: rank for rank in current_ranks(view)}
        proposed = {rank.placement.rank_id: rank.placement for rank in action.ladder or []}
        for rid, p in proposed.items():
            old = current.get(rid)
            if old and execution_key(old.placement) != execution_key(p):
                delta.violations.append(f"{jid}/{rid}: rank ID reused across execution changes")
                continue
        delta.pods = self.demands(jid, proposed.values())
        if action.type == ActionType.SWAP:
            if not current:
                delta.violations.append(f"{jid}: no reliable incumbent to replace")
            health = job.get("health") or {}
            if health.get("status") in {"critical", "degraded"}:
                if error := recovery_error(job, action):
                    delta.violations.append(f"{jid}: {error}")
            elif health.get("status") == "healthy" and action.base_latency_within_target is False:
                delta.violations.append(f"{jid}: proactive change misses a declared latency target")
            if job["kind"] == "batch" and action.target_tps and not action.meets_target:
                delta.violations.append(f"{jid}: cannot establish batch deadline coverage")
            for rid, old in current.items():
                if old.resource_state is None:
                    delta.violations.append(f"{jid}/{rid}: no observation for committed rank")
                    continue
                ready, per_chain, groups = self.ranks[jid, rid]
                after = proposed.get(rid)
                if after and after.max_chains < old.placement.max_chains:
                    if job["kind"] == "online" and (job.get("peak_to_mean_ratio") or 1) >= 3:
                        delta.violations.append(f"{jid}/{rid}: preserve burst headroom")
                    if action.target_tps and not action.meets_target:
                        delta.violations.append(f"{jid}/{rid}: shrink would miss service objective")
                if after is None and not ready:
                    delta.violations.append(f"{jid}/{rid}: readiness unknown or in flight")
                retained = after.max_chains if after else 0
                if after and after.min_chains < old.placement.min_chains:
                    retained = after.min_chains
                lost = max(0, ready - retained)
                if after and old.placement.rank_traffic_share and after.rank_traffic_share:
                    # A changed split may divert service to a not-yet-ready rank.
                    divert = max(0, 1 - after.rank_traffic_share / old.placement.rank_traffic_share)
                    if proposed.keys() - current.keys():
                        lost = max(lost, divert * ready)
                delta.readiness[rid] = {
                    "before": ready,
                    "retained": ready - lost,
                    "capacity_per_chain": per_chain,
                    "basis": "launch_estimate" if per_chain else "unknown",
                }
                if not lost:
                    continue
                if not per_chain:
                    delta.violations.append(f"{jid}/{rid}: serving capacity at risk is unknown")
                for group in groups:
                    delta.lost[group] += lost * per_chain
            ready_floor = job.get("min_ready_chains")
            if ready_floor and sum(r["retained"] for r in delta.readiness.values()) < min(
                ready_floor, sum(r["before"] for r in delta.readiness.values())
            ):
                delta.violations.append(f"{jid}: below minimum ready service")
        return delta

    def verify(self, changes) -> tuple[dict[str, float], list[str]]:
        """Sum all losses first; independently pack only new demand on currently free nodes."""
        pods: dict[str, list[int]] = defaultdict(list)
        lost: dict[str, float] = defaultdict(float)
        errors = list(self.conflicts)
        for change in changes:
            errors.extend(change.violations)
            for group, amount in change.lost.items():
                lost[group] += amount
            for key, widths in change.pods.items():
                pods[key].extend(widths)
        exposure = {}
        for group, loss in lost.items():
            if loss > 0:
                exposure[group] = loss / self.capacity[group]
                if loss > self.allowance(group) + 1e-9:
                    errors.append(
                        f"simultaneous exposure {group}={exposure[group]:.2%} exceeds cap"
                    )
        for key, demands in pods.items():
            try:
                ResourceMapManager._pack_pod_demands(
                    self.free[key], demands, tuple(json.loads(key))
                )
            except (ValueError, KeyError) as exc:
                errors.append(f"overlap cannot spend unconfirmed releases: {exc}")
        return exposure, errors
