"""Pure scoring of sealed operating points and paired fleet scenarios.

The restricted solver optimizes the additive sigma policy. Fleet v1 is computed
on full finalists, never compared numerically to a sigma score.
"""

import math
from dataclasses import dataclass
from types import SimpleNamespace

from src.agent.cost.switch_cost import ChainEntry, compute_switch_cost
from src.agent.exploration import eig
from src.agent.planning.decision import current_ranks, execution_key
from src.agent.prediction.tchebycheff import compute_tchebycheff
from src.config.hyperparameters import GAMMA_SLO
from src.core.models import ActionType, target_key
from src.system.infra.resource_map import placement_environment

TPS = "throughput_token_per_sec"
LATENCY = ("p99_ttft_ms", "p99_tpot_ms")
BONUS_CAP = 0.05
IDLE_GAIN = 1e-9


def priority(job: dict) -> float:
    def number(key, default=0.0):
        value = job.get(key)
        if value is None:
            return default
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return default
        return parsed if not isinstance(value, bool) and math.isfinite(parsed) else default

    levels = {"LOW": 0, "STANDARD": 1, "HIGH": 2, "CRITICAL": 3}
    level = levels.get(str(job.get("priority_class")).strip().upper(), number("priority_class"))
    return max(
        1.0,
        10 * (number("user_priority", 1) + level)
        + 3 * (job["kind"] == "online")
        + 5 * number("deadline_pressure")
        + 8 * max(0, -number("slo_margin"))
        + 0.5 * number("queue_age_ticks")
        + 2 * number("recent_failures"),
    )


@dataclass(frozen=True)
class Demand:
    offered: float
    sizing: float
    basis: str
    seconds_left: float | None = None


def demand(job: dict) -> Demand:
    """Separate useful work from the reserve requested for sizing."""
    seconds = None
    if job["kind"] == "batch":
        seconds = job.get("remaining_seconds")
        if seconds is None:
            seconds = float(job.get("deadline_hrs") or 0) * 3600
        tokens = job.get("remaining_tokens")
        basis = (
            "remaining_work"
            if tokens is not None and job.get("remaining_seconds") is not None
            else "static_batch"
        )
        if seconds <= 0:
            raise ValueError("batch deadline expired or unavailable")
        offered = (
            float(tokens if tokens is not None else job.get("total_token_budget") or 0) / seconds
        )
    else:
        length = float(job.get("osl_token_avg") or 0)
        rate = float(job.get("request_arrival_rate") or 0)
        basis = "request_rate"
        if (not rate or job.get("_traffic_mode") == "concurrency") and job.get(
            "max_concurrent_streaming"
        ):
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
    sizing = offered * float(job.get("headroom_factor", 1.5))
    if not (0 < offered <= sizing < math.inf):
        raise ValueError("missing positive demand or invalid sizing headroom")
    return Demand(offered, sizing, basis, seconds)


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
    horizon = min(horizon, required.seconds_left or horizon)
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
        "deadline_covered": usable >= offered if required.seconds_left else None,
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
        ]
        if predicted and all(v is not None and v > 0 for v in predicted):
            rate = math.fsum(v for v in predicted if v is not None)
            loaded = True
    floor = -penalty * max(0.0, 1 - rate / reference[TPS]) if loaded and rate is not None else 0.0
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


def _chains(ranks, snapshot):
    return [
        ChainEntry(
            f"{r.placement.rank_id}:{execution_key(r.placement)}",
            _runtime_config(r.placement, snapshot),
            target_key(r.placement),
            r.placement.max_chains,
        )
        for r in ranks
    ]


def _information(inputs, ranks):
    registry = inputs.mechanism_registry
    adapted = [
        SimpleNamespace(
            mechanism_id=r.planning.mechanism_id,
            config=_runtime_config(r.placement, inputs.cluster_snapshot),
            n_replicas=r.placement.max_chains,
            is_canary=False,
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


def sigma_terms(inputs, action, service):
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
    prior = current_ranks(view)
    switch = compute_switch_cost(
        _chains(prior, snapshot),
        _chains(action.ladder, snapshot),
        inputs.dro,
        settings.epsilon_dro,
        pricing_map=inputs.pricing_map,
        slo_thresholds=slo,
        pred_y_new=y,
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
    # The old c_risk reuses the steady-state breach probability already charged
    # by gamma. Keep the original number for replay but charge the risk once.
    switching = (switch.c_parallel + switch.c_coldstart + switch.c_kill) if prior else 0.0
    model = (
        j
        + max(0.0, bonus - cost)
        + settings.beta_t * information
        - GAMMA_SLO * risk
        - settings.lambda_swit * switching
    )
    keep = _keep(view, reference, weights, penalty) if prior else 0.0
    recovery = penalty * {"critical": 1.0, "degraded": 0.5}.get(action.rehabilitation_status, 0.0)
    sigma = model + recovery
    legacy_sigma = sigma - (settings.lambda_swit * switch.c_risk if prior else 0.0)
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
        "pr_slo_dro": risk,
        "cost_penalty": cost,
        "opt_bonus": bonus,
        "value_bonus": max(0, bonus - cost),
        "rehabilitation_credit": recovery,
        "keep_baseline_sigma": keep,
        "swap_gain_over_keep": sigma - keep,
        "model_sigma": model,
        "legacy_sigma": legacy_sigma,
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
