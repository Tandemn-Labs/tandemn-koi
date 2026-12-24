"""Compare a fixed shortlist against paired scenarios, including the no-change reference."""

import math
from contextlib import suppress

from src.agent.exploration.eig import find_eligible_paths
from src.agent.planning.scoring import LATENCY, TPS, account_service, demand, fleet_value
from src.core.models import ActionType
from src.system.infra.resource_map import current_ranks
from tandemn.resourcemap.v1alpha1 import resource_map_pb2 as rm

WEIGHTS = {"service": 0.7, "output": 0.2, "spend": 0.1}
SCENARIOS = ("nominal", "peak", "startup", "stress", "residual")


def select_finalists(solver, count=4):
    """Prefer different allocations and change patterns to copies of one hot family."""
    eligible = sorted(
        (p for p in solver.plans.values() if not p.violations and p.ref not in solver.excluded),
        key=lambda p: p.order,
    )
    if not eligible:
        return []
    chosen = [eligible[0]]

    def distance(a, b):
        return sum(x != y for x, y in zip(a.identity, b.identity, strict=True))

    pool = [p for p in eligible[1:] if p is not solver.baseline]
    if pool:
        chosen.append(pool.pop(0))
    if pool:
        low = min(
            pool,
            key=lambda p: (max(p.exposure.values(), default=0), p.swaps, p.added_gpus, p.order),
        )
        chosen.append(low)
        pool.remove(low)
    while pool and len(chosen) < count:
        rival = max(pool, key=lambda p: min(distance(p, q) for q in chosen))
        chosen.append(rival)
        pool.remove(rival)
    if solver.baseline in eligible and solver.baseline not in chosen:
        chosen.append(solver.baseline)
    return chosen


def _running_spend(session, assignment):
    """Use the RM packing witness: all ranks sharing a paid node incur one charge."""
    plan = session.solver.proposal(assignment.choices)
    witness = session.solver.resource_map.simulate_plan_resources(plan, session.snapshot)
    if not witness.feasible:
        return None
    total = 0.0
    for key, free in witness.remaining.items():
        info = session.transitions.resources[key]
        node = session.snapshot.get_node_type(
            info["cluster_id"], info["pool_id"], info["node_type_id"]
        )
        if node.availability_model in {
            rm.AVAILABILITY_MODEL_RESERVED,
            rm.AVAILABILITY_MODEL_FIXED_ASSET,
        }:
            continue
        if not node.price_per_node_hour:
            return None
        total += sum(n < node.accelerators_per_node for n in free) * float(node.price_per_node_hour)
    return total


def _current_service(view, inputs):
    """A KEEP estimate is a fixed launch proxy, never a fresh stress measurement."""
    ranks = [
        r for r in current_ranks(view) if r.placement.rank_id not in view.replacement_reason_by_rank
    ]
    if view.replacement_reason_by_rank and not ranks:
        return {k: {"q": 0.0, "useful_tps": 0.0} for k in SCENARIOS}
    ys = [
        (r.planning.prediction_lineage or {}).get("decision_y") or r.planning.predicted_y or {}
        for r in ranks
    ]
    if not ranks or any(not y.get(TPS) for y in ys):
        return dict.fromkeys(SCENARIOS)
    job = view.job
    ratio = float(job.get("peak_to_mean_ratio") or 1) if job["kind"] == "online" else 1
    try:
        return {
            name: account_service(
                job,
                [r.placement for r in ranks],
                ys,
                inputs.weights(job),
                load_factor=1 if name == "nominal" else ratio,
                horizon=inputs.horizon,
            )
            for name in SCENARIOS
        }
    except (KeyError, TypeError, ValueError):
        return dict.fromkeys(SCENARIOS)


def _residual_stress(option):
    outcomes = []
    for r in option.action.ladder:
        lineage = r.planning.prediction_lineage
        y = dict(lineage["decision_y"])
        bands = lineage["decision_dro_band"]
        y[TPS] = max(0.0, min(y[TPS], bands[TPS]["lower"]))
        for k in LATENCY:
            if k in bands:
                y[k] = max(y[k], bands[k]["upper"])
        outcomes.append(y)
    return outcomes


def _scenarios(s, ref, view, current):
    option = s.solver.options[ref]
    job = view.job
    if option.action.type == ActionType.KEEP:
        return current, []
    if option.action.type == ActionType.DEFER:
        return {k: {"q": 0.0, "useful_tps": 0.0} for k in SCENARIOS}, []
    draft = s.drafts[ref]
    check = s.challenges.get(ref, {})
    missing = [k for k in check if k.endswith("unverified")]
    if ref not in s.challenges:
        missing.append("unverified")
    y = [f.y for f in s.probes[ref]]
    scenarios = {
        "nominal": check.get("mean_y", y),
        "peak": y,
        "startup": check.get("min_chains_y", y),
        "stress": check.get("stress_y", y),
        "residual": _residual_stress(option),
    }
    ratio = float(job.get("peak_to_mean_ratio") or 1) if job["kind"] == "online" else 1
    return {
        name: account_service(
            job,
            draft.placements,
            values,
            s.inputs.weights(job),
            load_factor=1 if name == "nominal" else ratio,
            horizon=s.inputs.horizon,
        )
        for name, values in scenarios.items()
    }, missing


def _information_credit(session, option, view, tests):
    """A repeated contrast receives one credit, only with measurable V and Y."""
    registry = session.inputs.mechanism_registry
    graph = session.inputs.candidate_graph
    previous = [r.placement for r in current_ranks(view)]
    for rank in option.action.ladder or []:
        lineage = rank.planning.prediction_lineage
        binding = lineage["binding"]
        mid = binding["mechanism_id"]
        x = lineage["x_features"]
        alpha, beta = binding["beta"]
        strength = alpha + beta
        uncertainty = 12 * alpha * beta / (strength**2 * (strength + 1))
        observed = session.observability.get((x.get("engine_name"), x.get("workload_type")), set())
        for first, second in find_eligible_paths(registry.get_mechanism(mid), graph):
            if not {first.dst, second.dst} <= observed or first.src not in x:
                continue
            feature = {
                "tp": "tensor_parallelism",
                "pp": "pipeline_parallelism",
                "dp": "max_chains",
            }.get(first.src, first.src)
            before = tuple(sorted(str(getattr(p, feature, None)) for p in previous))
            if not before or str(x[first.src]) in before:
                continue
            key = (
                mid,
                first.src,
                before,
                str(x[first.src]),
                x.get("model_id"),
                x.get("gpu_type"),
                x.get("engine_name"),
            )
            exposure = rank.placement.rank_traffic_share
            tests[key] = max(tests.get(key, 0), uncertainty * exposure)


def _transition(view, option, scenarios, horizon):
    """One overlap interval ending at the captured readiness estimate, then steady service."""
    if option.action.type not in {ActionType.SWAP, ActionType.PLACE}:
        return 0.0, 0.0
    warmups = [
        (r.planning.prediction_lineage["x_features"].get("min_chain_warmup_time") or 0)
        for r in option.action.ladder
    ]
    delay = min(horizon, max(warmups, default=0))
    readiness = option.change.readiness
    if readiness:
        ready = sum(r["before"] * r["capacity_per_chain"] for r in readiness.values())
        kept = sum(r["retained"] * r["capacity_per_chain"] for r in readiness.values())
        if ready > kept and not delay:
            delay = horizon
        unit = float(view.job.get("osl_token_avg") or 0) if view.job["kind"] == "online" else 1.0
        retained = min(1, kept * unit / demand(view.job).offered)
    else:
        retained = 0.0
    lost_seconds = (
        delay * sum(max(0, row["q"] - retained) for row in scenarios.values()) / len(scenarios)
    )
    components = option.terms["switch_components"]
    dollars = components["c_coldstart"]
    if option.action.type == ActionType.SWAP:
        dollars += components["c_kill"] + components["c_parallel"]
    return lost_seconds, dollars


def compare_finalists(session, plans):
    if not plans:
        return {"status": "no_valid_target", "plans": {}}
    solver = session.solver
    inputs = session.inputs
    scale = math.fsum(inputs.priorities.values()) or 1
    weights = {jid: v / scale for jid, v in inputs.priorities.items()}
    reference = 0.0
    current = {}
    for jid in solver.jobs:
        view = session.snapshot.job_intents[jid]
        with suppress(ValueError):
            reference += demand(view.job).offered
        current[jid] = _current_service(view, inputs)
    pricing = {p.ref: _running_spend(session, p) for p in plans}
    priced = all(price is not None for price in pricing.values()) and solver.baseline.ref in pricing
    bound = (
        sum(
            float(r["price_per_node_hour"] or 0) * r["total_count"]
            for r in session.transitions.resources.values()
        )
        or 1
    )
    summaries = {}
    cached = {}
    for p in plans:
        quality = dict.fromkeys(SCENARIOS, 0.0)
        output = dict.fromkeys(SCENARIOS, 0.0)
        tests: dict[tuple, float] = {}
        missing = {}
        unknown = []
        job_scores = {}
        lost = spend = 0.0
        for jid, ref in p.choices.items():
            option = solver.options[ref]
            view = session.snapshot.get_job_detail(jid)
            if ref not in cached:
                cached[ref] = _scenarios(session, ref, view, current[jid])
            scenarios, errors = cached[ref]
            if errors:
                missing[jid] = errors
            if scenarios["nominal"] is None:
                unknown.append(jid)
                continue
            for key, row in scenarios.items():
                quality[key] += weights[jid] * row["q"]
                output[key] += row["useful_tps"]
            job_scores[jid] = {k: v["q"] for k, v in scenarios.items()}
            seconds, dollars = _transition(view, option, scenarios, inputs.horizon)
            lost += weights[jid] * seconds
            spend += dollars
            _information_credit(session, option, view, tests)
        mean = math.fsum(quality.values()) / len(quality)
        incremental = (pricing[p.ref] - pricing[solver.baseline.ref]) if priced else None
        gaps = {
            "service": 1 - mean,
            "output": 1 - math.fsum(output.values()) / (len(output) * max(reference, 1e-12)),
            "spend": max(0, incremental or 0) / bound,
        }
        risk = max(0, mean - min(quality.values()))
        switching = lost / inputs.horizon + spend / max(1, bound * inputs.horizon / 3600)
        summary = fleet_value(
            gaps,
            WEIGHTS,
            risk=risk,
            switching=switching,
            information=min(1, math.fsum(tests.values()) / max(1, len(solver.jobs))),
            settings=inputs.slow_state,
        )
        summary.update(
            scenarios=quality,
            by_job=job_scores,
            missing=missing,
            fixed_keep=[
                j for j, r in p.choices.items() if solver.options[r].action.type == ActionType.KEEP
            ],
            unknown_keep=unknown,
            gaps=gaps,
            incremental_hourly=incremental,
            lost_service_seconds=lost,
            extra_transition_dollars=spend,
            contrasts=len(tests),
        )
        summaries[p.ref] = summary
    complete = [p for p in plans if not summaries[p.ref]["missing"]]
    winner = None
    if (
        complete
        and len(complete) == len(plans)
        and all(
            summaries[p.ref]["unknown_keep"] == summaries[plans[0].ref]["unknown_keep"]
            for p in complete
        )
    ):
        best = max(summaries[p.ref]["Value"] for p in complete)
        eligible = [
            p for p in complete if summaries[p.ref]["Value"] >= best - session.exploration_loss
        ]
        winner = min(eligible, key=lambda p: (-summaries[p.ref]["Score"], p.order)).ref
    return {
        "status": "complete" if winner is not None else "partial",
        "absolute_service_complete": all(
            not entry["unknown_keep"] and not entry["missing"] for entry in summaries.values()
        ),
        "winner": winner,
        "plans": summaries,
        "weights": WEIGHTS,
        "mode": "shadow",
        "basis": "routed_capacity_and_base_latency_proxy",
        "keep_basis": "fixed_launch_estimate",
        "price_supported": priced,
        "scenario_weights": dict.fromkeys(SCENARIOS, 1 / len(SCENARIOS)),
    }


def service_dominates(rival, leader, shadow):
    """Paired safety check, independent of the experimental fleet score."""
    a, b = (shadow["plans"][p.ref] for p in (rival, leader))
    changed = {j for j, ref in leader.choices.items() if rival.choices[j] != ref}
    if changed.intersection(a["missing"]) or changed.intersection(b["missing"]):
        return False
    if a["fixed_keep"] != b["fixed_keep"]:
        return False
    if rival.swaps > leader.swaps or any(
        value > leader.exposure.get(group, 0) for group, value in rival.exposure.items()
    ):
        return False
    if (
        a["lost_service_seconds"] > b["lost_service_seconds"]
        or a["extra_transition_dollars"] > b["extra_transition_dollars"]
    ):
        return False
    if a["incremental_hourly"] is None or a["incremental_hourly"] > b["incremental_hourly"]:
        return False
    improved = False
    for jid in changed:
        before = b["by_job"][jid]
        after = a["by_job"][jid]
        for k in SCENARIOS:
            if after[k] < before[k] - 1e-9:
                return False
            # A duplicated peak estimate is not independent challenge evidence.
            sensitive = before[k] != before["peak"] or after[k] != after["peak"]
            if k in {"stress", "startup"} and sensitive and after[k] > before[k] + 1e-6:
                improved = True
    return improved


def rank_finalists(session, plans):
    """Apply paired vetoes on the frozen shortlist, then use the official ordering.

    The first challenger to disprove a leader need not itself be the best
    remaining target. Repair and offline replay use this same comparison.
    """
    shadow = compare_finalists(session, plans)
    rejected = {}
    for plan in plans:
        for rival in plans:
            if rival is not plan and service_dominates(rival, plan, shadow):
                rejected[plan.ref] = {"reason": "paired service dominance", "safer": rival.ref}
                break
    winner = min((p for p in plans if p.ref not in rejected), key=lambda p: p.order, default=None)
    return shadow, rejected, winner
