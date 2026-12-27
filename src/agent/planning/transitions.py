"""Rollout policy: lifecycle gates, recovery and simultaneous useful service loss."""

import json
import math
from collections import defaultdict
from dataclasses import dataclass, field

from src.agent.planning.scoring import LATENCY, TPS, demand
from src.core.models import (
    LADDER_ACTIONS,
    ActionType,
    PlanAction,
    deployment_ladder_identity,
    target_key,
)
from src.system.infra.resource_map import ResourceMapManager, current_ranks
from src.validation import throughput_met
from tandemn.resourcemap.v1alpha1 import resource_map_pb2 as rm

# TODO (hetarth) - this is a huge TODO
# Revisit disruption and exposure calculations once the global
# router's failover semantics are defined. Currently, Koi assumes that
# traffic assigned to an unavailable rank cannot automatically be
# redistributed to other ready ranks, even if they have spare capacity.
# If redistribution is guaranteed, calculate incremental service loss
# against aggregate retained capacity and offered demand instead.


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
    pods: dict[str, list[int]] = field(default_factory=dict)
    lost: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    violations: list[str] = field(default_factory=list)
    readiness: dict = field(default_factory=dict)
    before_tps: float = 0.0
    retained_tps: float = 0.0
    headroom_risk_tps: float = 0.0

    @property
    def lost_tps(self) -> float:
        return max(0.0, self.before_tps - self.retained_tps)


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
    """Each chain is unique. If a partially running rank starts we should be able to
    truthfully report the running chains."""
    state = rank.resource_state
    if state is None:
        return 0
    return sum(_ready_chain(c, rank.placement.pipeline_parallelism) for c in state.chains)


def unready_reason(rank) -> str | None:
    """Require affirmative RM evidence. A single serving chain rules out blind replacement."""
    state = rank.resource_state
    if state is None or ready_chains(rank):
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
    blocked = {view.ranks[rid].placement.execution_key() for rid in affected}
    for p in placements:
        if p.rank_id in affected or (p.rank_id not in preserved and p.execution_key() in blocked):
            return "recovery cannot retry the unavailable execution"
    return None


class TransitionModel:
    """Use the same frozen, additive change model for the restricted solve and S5."""

    def __init__(self, snapshot, limits: TransitionLimits, resource_map=None):
        self.snapshot = snapshot
        self.limits = limits
        self.resource_map = resource_map or ResourceMapManager()
        inventory = self.resource_map.planning_capacity(snapshot)
        self.free = inventory.remaining
        self.commitment_deficits = inventory.violations
        self.resources = snapshot.resources_summary(remaining=self.free)
        self.unavailable: set[str] = set()
        self.useful_service: dict[str, float] = defaultdict(float)
        self.workloads: dict[str, tuple[float, float]] = {}
        self.ranks: dict = {}
        for view in snapshot.active_jobs():
            job = view.job
            jid = job["job_id"]
            if view.held:
                continue
            try:
                protected = demand(job).protected
            except ValueError:
                # TODO (hetarth) - - Concurrency-only workload without sufficient
                # latency objectives also scores as 0. Figure out if this is right behavior.
                protected = 0.0
            # Compare requests/s across online jobs with different output lengths, TPS for batch.
            unit = float(job.get("osl_token_avg") or 0) if job["kind"] == "online" else 1.0
            self.workloads[jid] = protected, unit
            for rank in current_ranks(view):
                p = rank.placement
                if target_key(p) not in self.free:
                    self.unavailable.add(jid)
                    continue
                ready = ready_chains(rank)
                # The per-rank launch estimate is already aggregated over max_chains.
                # Idle observed throughput is not an estimate of serving capacity.
                # TODO (hetarth): document this as it represents adding the band's lower bound
                lineage = rank.planning.prediction_lineage or {}
                rate = (lineage.get("decision_y") or rank.planning.predicted_y or {}).get(TPS)
                per_chain = float(rate or 0) / p.max_chains
                if not 0 < per_chain < math.inf:
                    per_chain = 0.0
                band = (lineage.get("decision_dro_band") or {}).get(TPS) or {}
                lower = max(0.0, float(band.get("lower", rate) or 0) / p.max_chains)
                assigned = protected * (p.rank_traffic_share or 0.0)
                before = min(ready * per_chain, assigned)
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
                self.ranks[jid, p.rank_id] = (ready, per_chain, min(lower, per_chain), groups)
                if before:
                    for group in groups:
                        self.useful_service[group] += before / unit

    @staticmethod
    def _group(name, *parts):
        return name + ":" + json.dumps(parts, separators=(",", ":"))

    def allowance(self, group: str) -> float:
        return self.useful_service[group] * getattr(self.limits, group.split(":", 1)[0])

    def change_blocker(self, jid):
        """Lifecycle checks that can rule out a move before buying any forecasts."""
        view = self.snapshot.job_intents[jid]
        job = view.job
        if view.held:
            return f"{jid}: uncertain cluster requires KEEP"
        if jid in self.unavailable:
            return f"{jid}: committed target absent from the snapshot"
        # A FAILED rank cannot be retained by the planner. Protect its surviving chains.
        if any(
            r.resource_state is not None
            and r.resource_state.status.phase == rm.WORKLOAD_PHASE_FAILED
            and ready_chains(r)
            for r in view.ranks.values()
        ):
            return f"{jid}: partially failed rank still has serving chains"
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

    def change(self, action: PlanAction) -> Change:
        """Estimate service lost while the replacement starts."""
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
            protected, unit = self.workloads.get(jid, (0.0, 1.0))
            shortfalls = []
            transfers = []
            lower_before = lower_kept = 0.0
            for rid, old in current.items():
                if old.resource_state is None:
                    delta.violations.append(f"{jid}/{rid}: no observation for committed rank")
                    continue
                ready, per_chain, lower, groups = self.ranks[jid, rid]
                after = proposed.get(rid)
                if (
                    after
                    and after.max_chains < old.placement.max_chains
                    and action.target_tps
                    and not action.meets_target
                ):
                    delta.violations.append(f"{jid}/{rid}: shrink would miss service objective")
                if after is None and not ready and rid not in view.replacement_reason_by_rank:
                    delta.violations.append(f"{jid}/{rid}: readiness unknown or in flight")
                retained = self._retained_chains(old.placement, after, ready)
                old_share = old.placement.rank_traffic_share or 0.0
                new_share = (after.rank_traffic_share or 0.0) if after else 0.0
                if (
                    ready
                    and (retained < ready or new_share != old_share)
                    and not (per_chain and protected and old_share)
                ):
                    delta.violations.append(f"{jid}/{rid}: serving capacity at risk is unknown")
                # Only explicit traffic assignments to already ready chains can preserve service.
                assigned = protected * old_share
                during = protected * new_share
                before = min(ready * per_chain, assigned)
                kept = min(retained * per_chain, during)
                delta.before_tps += before
                delta.retained_tps += kept
                lower_before += min(ready * lower, assigned)
                lower_kept += min(retained * lower, during)
                if min(before, during) > kept:
                    shortfalls.append((min(before, during) - kept, groups))
                if before > during:
                    transfers.append((before - during, groups))
                delta.readiness[rid] = {
                    "before": ready,
                    "retained": retained,
                    "capacity_per_chain": per_chain / unit if unit else 0.0,
                    "basis": "launch_estimate" if per_chain else "unknown",
                    "before_tps": before,
                    "retained_tps": kept,
                    "headroom_tps": max(0.0, retained * per_chain - during),
                }
            # Credit ready receivers against transfers first, not an unrelated local shortfall.
            remaining = delta.lost_tps
            for sources in (shortfalls, transfers):
                if not sources or remaining <= 0:
                    continue
                total = math.fsum(amount for amount, _ in sources)
                fraction = min(1.0, remaining / total)
                for amount, groups in sources:
                    for group in groups:
                        delta.lost[group] += amount * fraction / unit
                remaining -= total
            delta.headroom_risk_tps = max(0.0, lower_before - lower_kept - delta.lost_tps)
            if (
                job["kind"] == "online"
                and any(r["before"] for r in delta.readiness.values())
                and not any(r["retained"] for r in delta.readiness.values())
            ):
                delta.violations.append(f"{jid}: swap would remove all ready online chains")
        return delta

    def verify(self, changes) -> tuple[dict[str, float], list[str]]:
        """Check service exposure across the fleet. C5 verifies the GPU destination."""
        lost: dict[str, float] = defaultdict(float)
        errors = []
        for change in changes:
            errors.extend(change.violations)
            for group, amount in change.lost.items():
                lost[group] += amount
        exposure = {}
        for group, loss in lost.items():
            if loss > 0:
                exposure[group] = loss / self.useful_service[group]
                if loss > self.allowance(group) + 1e-9:
                    errors.append(
                        f"simultaneous exposure {group}={exposure[group]:.2%} exceeds cap"
                    )
        return exposure, errors
