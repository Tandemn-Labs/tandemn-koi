"""Pure scoring of sealed operating points and paired fleet scenarios.

The restricted solver optimizes the additive sigma policy. Fleet v1 is computed
on full finalists, never compared numerically to a sigma score.
"""

import math
from dataclasses import dataclass
from types import SimpleNamespace

from src.agent.cost.switch_cost import compute_switch_cost
from src.agent.exploration import eig
from src.agent.prediction.tchebycheff import compute_tchebycheff
from src.config.hyperparameters import GAMMA_SLO, SIZING_HEADROOM_FACTOR
from src.core.models import ActionType
from src.system.infra.resource_map import placement_environment

TPS = "throughput_token_per_sec"
LATENCY = ("p99_ttft_ms", "p99_tpot_ms")
BONUS_CAP = 0.05
IDLE_GAIN = 1e-9


def priority(job: dict) -> float:
    """Score the submitted priority class and the orchestrator's failure streak."""
    # TODO: use user_priority, deadline_pressure, queue_age_ticks and job-level
    # slo_margin only when supplied by the scheduler. Today's margin is per rank.
    levels = {"LOW": 0, "STANDARD": 1, "HIGH": 2}
    level = levels.get(str(job.get("priority_class")).strip().upper(), 0)
    failures = job.get("recent_failures")
    if type(failures) is not int or failures < 0:
        failures = 0
    return 10.0 * (1 + level) + 3 * (job["kind"] == "online") + 2 * failures


@dataclass(frozen=True)
class Demand:
    offered: float
    protected: float
    sizing: float
    basis: str
    deadline_seconds: float | None = None


def demand(job: dict) -> Demand:
    """Separate expected work, transition demand and long-term sizing reserve."""
    seconds = None
    if job["kind"] == "batch":
        # TODO: use remaining_tokens and remaining_seconds together once the batch
        # executor reports progress and time left at the same observation cutoff.
        seconds = float(job.get("deadline_hrs") or 0) * 3600
        if seconds <= 0:
            raise ValueError("batch deadline duration must be positive")
        offered = float(job.get("total_token_budget") or 0) / seconds
        protected = offered
        basis = "static_batch"
    else:
        length = float(job.get("osl_token_avg") or 0)
        rate = float(job.get("request_arrival_rate") or 0)
        basis = "request_rate"
        if not rate and job.get("max_concurrent_streaming"):
            # Little's law at the declared latency objective, not an observed arrival rate.
            ttft, tpot = (job.get("target_" + k) for k in LATENCY)
            if not ttft or not tpot:
                raise ValueError(
                    "concurrency-only workload requires latency objectives to estimate pace"
                )
            rate = (
                1000 * float(job["max_concurrent_streaming"]) / (ttft + max(0, length - 1) * tpot)
            )
            basis = "concurrency_at_slo"
        offered = rate * length
        # A declared peak is a window-independent proxy. Backlogged output is a demand floor.
        protected = offered * max(1.0, float(job.get("peak_to_mean_ratio") or 1))
        observed = (job.get("health") or {}).get("observed") or {}
        if (observed.get("depth_req_q") or 0) > 0:
            protected = max(protected, float(observed.get(TPS) or 0))
    sizing = offered * SIZING_HEADROOM_FACTOR
    if not (0 < offered <= sizing < math.inf and offered <= protected < math.inf):
        raise ValueError("missing positive demand or invalid sizing headroom")
    return Demand(offered, protected, sizing, basis, seconds)


def thresholds(job):
    return {
        k: float(job["target_" + k])
        for k in LATENCY
        if job["kind"] == "online" and job.get("target_" + k)
    }


def aggregate(ys: list[dict]) -> dict:
    """Direct already includes chain multiplicity. Use the worst serving latency."""
    result = {TPS: math.fsum(y[TPS] for y in ys)}
    for name in sorted(set.intersection(*(set(y) for y in ys)) - {TPS}):
        if any(y[name] is None for y in ys):
            continue
        values = [float(y[name]) for y in ys]
        if name in LATENCY:
            result[name] = max(values)
        elif name == "slo_margin":
            result[name] = min(values)
        else:
            result[name] = math.fsum(y[TPS] * y[name] for y in ys) / result[TPS]
    return result


def _distance(gaps, weights):
    if not gaps:
        return 0.0
    # These are already one-sided deficits, including for maximized objectives.
    return -compute_tchebycheff(
        gaps, weights, dict.fromkeys(gaps, 0), dict.fromkeys(gaps, 1), maximize_objs=()
    )


def account_service(job, placements, ys, weights, *, load_factor=1.0, horizon=300.0):
    """Per-leg routing caps prevent capacity on one rank masking another rank's shortfall."""
    required = demand(job)
    offered = required.offered * load_factor
    horizon = min(horizon, required.deadline_seconds or horizon)
    usable = sized = 0.0
    legs = []
    for p, y in zip(placements, ys, strict=True):
        assigned = offered * p.rank_traffic_share
        served = min(assigned, y[TPS])
        usable += served
        sized += min(required.sizing * p.rank_traffic_share, y[TPS])
        legs.append({"assigned_tps": assigned, "capacity_tps": y[TPS], "useful_tps": served})
    gaps = {
        k: min(1.0, max(0.0, max(y[k] for y in ys) / v - 1)) for k, v in thresholds(job).items()
    }
    latency_weights = {k: weights.get(k, 1.0) for k in gaps}
    maximum = _distance(dict.fromkeys(gaps, 1.0), latency_weights)
    quality = 1 - _distance(gaps, latency_weights) / maximum if maximum else 1.0
    return {
        "basis": required.basis,
        "offered_tps": offered,
        "protected_tps": required.protected,
        "sizing_tps": required.sizing,
        "achieved_tps": min(sized, required.sizing),
        "useful_tps": min(usable, offered),
        "unmet_work_tps": max(0, offered - usable),
        "reserve_shortfall_tps": max(0, required.sizing - sized - max(0, offered - usable)),
        "latency_quality": quality,
        "q": min(1, usable / offered) * quality,
        "horizon_seconds": horizon,
        "required_tokens": horizon * offered,
        "useful_tokens": horizon * usable,
        "legs": legs,
        "deadline_covered": usable >= offered if required.deadline_seconds else None,
    }


def _objective(y, reference, weights):
    gaps = {}
    for key, target in reference.items():
        if key in weights and y.get(key) is not None:
            gap = target - y[key] if key == TPS else y[key] - target
            gaps[key] = max(0.0, gap / target)
    return -_distance(gaps, weights)


def _keep(view, reference, weights, penalty):
    observed = dict((view.job.get("health") or {}).get("observed") or {})
    rate = observed.get(TPS)
    loaded = view.job["kind"] == "batch" or (observed.get("depth_req_q") or 0) > 0
    if not loaded:
        observed.pop(TPS, None)
    if rate is None:
        predicted = [
            (
                (r.planning.prediction_lineage or {}).get("decision_y")
                or r.planning.predicted_y
                or {}
            ).get(TPS)
            for r in view.active_ranks()
            if r.placement.rank_id not in view.replacement_reason_by_rank
        ]
        if predicted and all(v is not None and v > 0 for v in predicted):
            rate = math.fsum(v for v in predicted if v is not None)
            loaded = True
    # A launch forecast cannot cover a lost or failed rank's share. Charge the
    # larger shortfall once, even when telemetry also shows the outage.
    unavailable = math.fsum(
        view.ranks[rid].placement.rank_traffic_share or 0.0
        for rid in view.replacement_reason_by_rank
    )
    deficit = 1 - rate / reference[TPS] if loaded and rate is not None else 0.0
    floor = -penalty * max(unavailable, deficit)
    return min(floor, _objective(observed, reference, weights))


def _runtime_config(p, snapshot):
    node = snapshot.get_node_type(*p.target)
    return {
        **p.launch_config(),
        "tp": p.tensor_parallelism,
        "pp": p.pipeline_parallelism,
        "gpu_count": p.gpus_per_chain(),
        "instance_type": node.instance_type,
        "gpu_type": node.accelerator_model,
        "gpu_per_node": node.accelerators_per_node,
    }


def _information(inputs, ranks):
    registry = inputs.mechanism_registry
    adapted = [
        SimpleNamespace(
            mechanism_id=r.planning.mechanism_id,
            config=_runtime_config(r.placement, inputs.cluster_snapshot),
            n_replicas=r.placement.max_chains,
            env=placement_environment(r.placement, inputs.cluster_snapshot),
        )
        for r in ranks
    ]
    ladder = SimpleNamespace(
        ranks=adapted,
        duration_minutes=inputs.horizon / 60,
        envs=lambda: {r.env for r in adapted},
        applicable_mechanisms=[registry.get_mechanism(r.mechanism_id) for r in adapted],
    )
    return float(
        eig.compute_eig(
            ladder,
            inputs.candidate_graph,
            registry,
            inputs.confidence_service,
            inputs.evidence_store,
        )
    )


def _capped(value):
    return BONUS_CAP * value / (value + BONUS_CAP) if value > 0 else 0.0


def sigma_terms(inputs, action, service, change):
    """One-job sigma delta against KEEP/DEFER, computed without querying any live service."""
    snapshot = inputs.cluster_snapshot
    jid = action.job_id
    view = snapshot.get_job_detail(jid)
    job = view.job
    settings = inputs.slow_state
    weights = inputs.weights(job)
    penalty = inputs.penalty(jid)
    slo = thresholds(job)
    reference = {TPS: action.target_tps, **slo}
    y = dict(action.predicted_y)
    if action.achieved_tps < action.target_tps:
        y[TPS] = action.achieved_tps
    j = _objective(y, reference, weights)
    information = _information(inputs, action.ladder)
    catalog = snapshot.model_catalogs[job["model_id"]]
    switch = compute_switch_cost(
        view.ranks,
        action.ladder,
        model_size_gb=catalog.get("model_size_gb"),
    )
    risk = float(inputs.dro.dro_chance_constraint(y, slo, settings.epsilon_dro)["_any_violated"])
    cost_ref = settings.z_star_t.get("cost_per_token") or 1e-8
    if (
        cost_ref <= 0
        or cost_ref in {99999, 999999}
        or (len(set(settings.z_star_t.values())) == 1 and len(settings.z_star_t) > 1)
    ):
        cost_ref = 1e-8
    scale = inputs.slow_loop.typical_ranges.get("cost_per_token")
    if not scale or scale == 1:
        scale = 1e-5
    cost = _capped(
        weights.get("cost_per_token", 0) * max(0, (y.get("cost_per_token") or 0) - cost_ref) / scale
    )
    axes = (TPS,) if job["kind"] == "batch" else tuple(slo)
    bonus = _capped(
        math.fsum(
            weights.get(k, 0) * max(0, (y[k] / reference[k] - 1) * (1 if k == TPS else -1))
            for k in axes
        )
    )
    # Initial admission has a launch cost, but no churn penalty against KEEP.
    switching = switch.total if action.type == ActionType.SWAP else 0.0
    steady = j + max(0.0, bonus - cost) + settings.beta_t * information - GAMMA_SLO * risk
    model = steady - settings.lambda_swit * switching
    keep = _keep(view, reference, weights, penalty) if action.type == ActionType.SWAP else 0.0
    recovery = 0.0
    if not view.replacement_reason_by_rank:
        recovery = penalty * {"critical": 1.0, "degraded": 0.5}.get(
            action.rehabilitation_status, 0.0
        )
    horizon = service["horizon_seconds"]
    lost_tps = change.lost_tps
    delay = 0.0
    if switch.c_coldstart:
        warmup = catalog.get("min_chain_warmup_time")
        if warmup and math.isfinite(warmup) and warmup > 0:
            delay = min(horizon, warmup)
        elif lost_tps or change.headroom_risk_tps:
            delay = horizon
    # Without a new launch there is no predicted readiness event to end a shortfall.
    window = delay if switch.c_coldstart else horizon
    lost_seconds = window * lost_tps / service["protected_tps"]
    headroom_seconds = window * change.headroom_risk_tps / service["protected_tps"]
    disruption = penalty * (lost_seconds + headroom_seconds) / horizon
    # Discount only the upside of a voluntary switch, never its one-time costs.
    # Recovery must still be worth starting when a failed job takes a full tick to load.
    delayed_gain = 0.0
    if action.type == ActionType.SWAP and not view.replacement_reason_by_rank:
        upside = max(0.0, steady + recovery - keep)
        delayed_gain = upside * delay / horizon
    sigma = model + recovery - disruption - delayed_gain
    avoided = penalty * action.served_fraction if action.type == ActionType.PLACE else 0.0
    if action.queue_state == "unstable":
        sigma = -avoided + IDLE_GAIN
    gain = sigma - keep + avoided
    if not math.isfinite(gain):
        raise ValueError("non-finite option value")
    return {
        "J": j,
        "eig": information,
        "switch_cost_total": switching,
        "switch_components": switch.as_dict(),
        "warmup_seconds": delay,
        "lost_service_tps": lost_tps,
        "lost_service_seconds": lost_seconds,
        "headroom_risk_seconds": headroom_seconds,
        "disruption_penalty": disruption,
        "delayed_gain": delayed_gain,
        "pr_slo_dro": risk,
        "cost_penalty": cost,
        "opt_bonus": bonus,
        "value_bonus": max(0, bonus - cost),
        "rehabilitation_credit": recovery,
        "keep_baseline_sigma": keep,
        "swap_gain_over_keep": sigma - keep,
        "model_sigma": model,
        "sigma": sigma,
        "avoided_defer": avoided,
        "gain": gain,
        "service": service,
    }


def score_plan(base_score, options):
    """Scalar reference for the additive solver and the blocked numerical comparison."""
    return base_score + math.fsum(o.terms["gain"] for o in options)


def fleet_value(gaps, weights, *, risk, switching, information, settings):
    """Fleet v1 uses fixed, dimensionless gaps and one common stress basis."""
    j = -_distance({k: min(1, max(0, v)) for k, v in gaps.items()}, weights)
    value = j - GAMMA_SLO * risk - settings.lambda_swit * switching
    return {
        "J": j,
        "Risk": risk,
        "SwitchCost": switching,
        "I": information,
        "Value": value,
        "Score": value + settings.beta_t * information,
    }
