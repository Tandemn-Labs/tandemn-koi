"""Rollout policy: lifecycle gates, recovery and simultaneous serving-capacity loss."""

import json
import math
from collections import defaultdict
from dataclasses import dataclass, field

from src.agent.planning.scoring import LATENCY, TPS, demand
from src.core.models import (
    LADDER_ACTIONS,
    ActionType,
    Plan,
    PlanAction,
    deployment_ladder_identity,
    target_key,
)
from src.system.infra.resource_map import ResourceMapManager, current_ranks, execution_key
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
    action: PlanAction
    pods: dict[str, list[int]] = field(default_factory=dict)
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


def _ready_chain(chain, stages):
    return (
        chain.status.phase == rm.WORKLOAD_PHASE_RUNNING
        and len(chain.pods) == stages
        and all(p.status.phase == rm.WORKLOAD_PHASE_RUNNING for p in chain.pods)
    )


def ready_chains(rank) -> int:
    """Never count a reservation or a partially started chain as serving."""
    state = rank.resource_state
    if state is None or state.status.phase != rm.WORKLOAD_PHASE_RUNNING:
        return 0
    return sum(_ready_chain(c, rank.placement.pipeline_parallelism) for c in state.chains)


def unready_reason(rank) -> str | None:
    """Require affirmative RM evidence. A single serving chain rules out blind replacement."""
    state = rank.resource_state
    if state is None or any(
        _ready_chain(c, rank.placement.pipeline_parallelism) for c in state.chains
    ):
        return None
    if state.status.phase == rm.WORKLOAD_PHASE_FAILED:
        return "rank_failed"
    chains = {c.status.phase for c in state.chains}
    pods = {p.status.phase for c in state.chains for p in c.pods}
    if rm.WORKLOAD_PHASE_FAILED in pods:
        return "pod_failed"
    if rm.WORKLOAD_PHASE_FAILED in chains:
        return "chain_failed"
    if {state.status.phase, *chains, *pods} & {
        rm.WORKLOAD_PHASE_UNBOUND,
        rm.WORKLOAD_PHASE_STARTING,
    }:
        return "starting"
    return None


def recovery_placement_error(view, placements) -> str | None:
    """During launch recovery, only replace the affected share with a different execution."""
    affected = view.replacement_reason_by_rank.keys()
    if not affected:
        return None
    proposed = {p.rank_id: p for p in placements}
    preserved = {
        r.placement.rank_id: r.placement
        for r in current_ranks(view)
        if r.placement.rank_id not in affected
    }
    if any(proposed.get(rid) != old for rid, old in preserved.items()):
        return "recovery must preserve the other ranks, bounds and traffic shares"
    blocked = {execution_key(view.ranks[rid].placement) for rid in affected}
    for p in placements:
        if p.rank_id in affected or (p.rank_id not in preserved and execution_key(p) in blocked):
            return "recovery cannot retry the unavailable execution"
    return None


class TransitionModel:
    """Use the same frozen, additive change model for the restricted solve and S5."""

    def __init__(self, snapshot, limits: TransitionLimits, resource_map=None):
        self.snapshot = snapshot
        self.limits = limits
        self.resource_map = resource_map or ResourceMapManager()
        self.free = self.resource_map.planning_capacity(snapshot).remaining
        self.resources = snapshot.resources_summary(remaining=self.free)
        self.unavailable: set[str] = set()
        self.capacity: dict[str, float] = defaultdict(float)
        self.ranks: dict = {}
        for view in snapshot.active_jobs():
            job = view.job
            jid = job["job_id"]
            if view.held:
                continue
            for rank in current_ranks(view):
                p = rank.placement
                if target_key(p) not in self.free:
                    self.unavailable.add(jid)
                    continue
                ready = ready_chains(rank)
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
                # TODO: add a service_id group when the service registry supplies
                # a shared identity. Today's "service" limit covers a priority class.
                groups = {
                    self._group("job", job["kind"], jid),
                    self._group("service", job["kind"], job.get("priority_class") or "STANDARD"),
                    self._group("domain", job["kind"], p.cluster_id),
                }
                zone = getattr(snapshot.get_node_type(*p.target), "zone", None)
                if zone:
                    groups.add(self._group("domain", job["kind"], p.cluster_id, zone))
                self.ranks[jid, p.rank_id] = (ready, per_chain, groups)
                for group in groups:
                    self.capacity[group] += ready * per_chain

    @staticmethod
    def _group(name, *parts):
        return name + ":" + json.dumps(parts, separators=(",", ":"))

    def allowance(self, group: str) -> float:
        return self.capacity[group] * getattr(self.limits, group.split(":", 1)[0])

    def change_blocker(self, jid):
        """Lifecycle checks that can rule out a move before buying any forecasts."""
        view = self.snapshot.job_intents[jid]
        job = view.job
        if view.held:
            return f"{jid}: uncertain cluster requires KEEP"
        if jid in self.unavailable:
            return f"{jid}: committed target absent from the snapshot"
        if job.get("deployment_status") == "deployment_pending":
            return f"{jid}: another deployment is in flight"
        if (
            job.get("deployment_status") == "deployment_not_materialized"
            and job.get("deployment_retry_allowed") is not True
        ):
            return f"{jid}: deployment retry backoff"
        if job["status"] == "pending" and not view.waiting and not view.replacement_reason_by_rank:
            return f"{jid}: awaiting readiness or a confirmed launch failure"
        if view.replacement_reason_by_rank:
            for rank in current_ranks(view):
                if (
                    rank.placement.rank_id not in view.replacement_reason_by_rank
                    and not ready_chains(rank)
                ):
                    return f"{jid}: another rank is still starting or unobserved"
            # Startup failures have no serving metrics. Only the failed legs may change.
            return None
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

    @staticmethod
    def _retained_chains(old, after, ready):
        if after is None:
            return 0
        bound = after.min_chains if after.min_chains < old.min_chains else after.max_chains
        return min(ready, bound)

    def _uncovered_transfer(self, job, current, proposed) -> float:
        """Fraction of rerouted traffic without a ready receiver at the new load."""
        increases = uncovered = 0.0
        # Online per-chain capacity is in requests/s; batch is already in tokens/s.
        unit = job.get("osl_token_avg") if job["kind"] == "online" else 1
        for rid, placement in proposed.items():
            before = current[rid].placement if rid in current else None
            old_share = (before.rank_traffic_share or 0) if before else 0
            new_share = placement.rank_traffic_share or 0
            increase = new_share - old_share
            if increase <= 0:
                continue
            increases += increase
            if before is None:
                # A new rank is a destination, not evidence of available service.
                uncovered += increase
                continue
            ready, per_chain, _ = self.ranks[job["job_id"], rid]
            retained = self._retained_chains(before, placement, ready)
            try:
                capacity_share = retained * per_chain * float(unit or 0) / demand(job).offered
            except ValueError:
                capacity_share = 0.0
            # Count only the new shortfall, not an existing deficit, against this change.
            uncovered += min(increase, max(0.0, new_share - capacity_share))
        # Apply the uncovered fraction once, on the ranks traffic leaves, so
        # the loss is charged to their original service and failure domains.
        return uncovered / increases if increases else 0.0

    def change(self, action: PlanAction) -> Change:
        """A new runtime overlaps the old one, even for a same-job replacement."""
        delta = Change(action)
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
        placements = [r.placement for r in action.ladder or []]
        if any(p.cluster_id in self.snapshot.uncertain_clusters for p in placements):
            delta.violations.append(f"{jid}: cannot place on an uncertain cluster")
            return delta
        if error := recovery_placement_error(view, placements):
            delta.violations.append(f"{jid}: {error}")
            return delta
        proposed = {p.rank_id: p for p in placements}
        try:
            delta.pods = self.resource_map.pod_demands(placements, retained=current.values())
        except ValueError as exc:
            delta.violations.append(f"{jid}/{exc}")
            return delta
        if action.type == ActionType.SWAP:
            if not current and not view.replacement_reason_by_rank:
                delta.violations.append(f"{jid}: no reliable incumbent to replace")
            if view.replacement_reason_by_rank and not action.meets_target:
                delta.violations.append(f"{jid}: launch recovery must cover the service objective")
            health = job.get("health") or {}
            if health.get("status") in {"critical", "degraded"}:
                if error := recovery_error(job, action):
                    delta.violations.append(f"{jid}: {error}")
            elif health.get("status") == "healthy" and action.base_latency_within_target is False:
                delta.violations.append(f"{jid}: proactive change misses a declared latency target")
            if job["kind"] == "batch" and action.target_tps and not action.meets_target:
                delta.violations.append(f"{jid}: cannot establish batch deadline coverage")
            uncovered = self._uncovered_transfer(job, current, proposed)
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
                if after is None and not ready and rid not in view.replacement_reason_by_rank:
                    delta.violations.append(f"{jid}/{rid}: readiness unknown or in flight")
                retained = self._retained_chains(old.placement, after, ready)
                lost = ready - retained
                if after and old.placement.rank_traffic_share and after.rank_traffic_share:
                    divert = max(0, 1 - after.rank_traffic_share / old.placement.rank_traffic_share)
                    lost = max(lost, divert * ready * uncovered)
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
            # TODO: enforce min_ready_chains when rollout policy declares a job-wide
            # floor. A rank's autoscaling min_chains is not that guarantee.
        return delta

    def verify(self, changes) -> tuple[dict[str, float], list[str]]:
        """Sum losses across the fleet and require a separate RM overlap witness."""
        plan = Plan(self.snapshot.tick)
        lost: dict[str, float] = defaultdict(float)
        errors = []
        for change in changes:
            plan.actions.append(change.action)
            errors.extend(change.violations)
            for group, amount in change.lost.items():
                lost[group] += amount
        exposure = {}
        for group, loss in lost.items():
            if loss > 0:
                exposure[group] = loss / self.capacity[group]
                if loss > self.allowance(group) + 1e-9:
                    errors.append(
                        f"simultaneous exposure {group}={exposure[group]:.2%} exceeds cap"
                    )
        result = self.resource_map.check_resource_feasibility(plan, self.snapshot, overlap=True)
        for violation in result.violations:
            errors.append(f"overlap cannot spend unconfirmed releases: {violation['message']}")
        return exposure, errors
