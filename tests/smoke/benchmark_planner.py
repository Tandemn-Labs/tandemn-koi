"""Opt-in, CPU-only fleet search benchmark. Run with tests/smoke on PYTHONPATH.

This measures optimization and search on synthetic queued work. It cannot
measure LLM reasoning, actual SLO attainment, or the benefit of a real rollout.
"""

import logging
import random
import statistics
import time

from src.agent.planning.scoring import TPS, demand, priority
from src.core.models import ActionType
from test_fleet_search_smokes import Predictor, fleet, harness, inventory

log = logging.getLogger("fleet_benchmark")


def workload(seed, cohort):
    rng = random.Random(seed)
    rm = inventory(("a", "b"), width=8, nodes=2)
    for index, cluster in enumerate(rm.cluster_resource_maps):
        node = cluster.capacity_pools[0].node_types[0]
        if index:
            node.accelerator_model = "A100"
        for i in range(2):
            held = rng.randint(0, 6)
            if held:
                node.in_use.add().allocations.add(
                    job_id="external", rank_id=str(i), accelerator_count=held
                )
        if cohort in {"easy", "tight_budget"}:
            node.ClearField("in_use")
            node.total_count = 4
    jobs = {}
    for i in range(20):
        kind = cohort if cohort in {"batch", "online"} else rng.choice(["batch", "online"])
        job = {
            "kind": kind,
            "priority_class": rng.choice(["LOW", "STANDARD", "HIGH"]),
            "model_id": rng.choice(["large", "small"]),
            "isl_token_avg": rng.choice([256, 512, 1024]),
            "osl_token_avg": rng.choice([50, 100, 150]),
            "request_arrival_rate": None,
            "deadline_hrs": None,
            "total_token_budget": None,
        }
        if kind == "batch":
            tokens = rng.randint(150, 1200)
            job.update(
                total_token_budget=(40 if cohort == "easy" else tokens) * 3600, deadline_hrs=1
            )
        else:
            rate = rng.randint(1, 10)
            job.update(
                request_arrival_rate=0.2 if cohort == "easy" else rate,
                target_p99_ttft_ms=300.0,
                target_p99_tpot_ms=40.0,
                peak_to_mean_ratio=1.0,
                multi_turn_ratio=0.0,
            )
        jobs[f"j{i:02d}"] = job
    world = fleet(jobs, rm)
    if "large" in world.model_catalogs:
        world.model_catalogs["large"]["model_params_b"] = 25.0
    return world


def point(x, scenario):
    base = (540 if x["gpu_type"] == "H100" else 360) * (0.55 if x["model_id"] == "large" else 1)
    rate = base * x["tp"] ** 0.72 * x["pp"] ** 0.3 * x["dp"] / (1 + x["isl_token_avg"] / 4096)
    return {TPS: rate, "p99_ttft_ms": 160 / x["tp"] ** 0.25, "p99_tpot_ms": 15.0}


def plan_tick(world, budget):
    """Measure a search-no-llm tick against synthetic demand."""
    predictor = Predictor(point)
    agent, state, registry = harness(world, predictor)
    agent.config["surrogate_call_budget"] = budget
    agent.validator.partial_online_admission_mode = "advisory"
    try:
        start = time.perf_counter()
        plan = agent.run_agent_loop(world, state, None, registry, world.tick)
        elapsed = time.perf_counter() - start
        assert not any(e["kind"] == "search_interrupted" for e in agent.trace.events)
        assert agent.validator.val_plan(plan, world, state).feasible
        assert not agent.validate_decision(plan, world, state)
    finally:
        agent.close()
    assert len(predictor.calls) <= budget
    # Recompute from final geometry and shares on a common external scale.
    # All synthetic base latencies are below target. Include every deferral.
    served = weight = 0.0
    jobs = gpus = 0
    for action in plan.actions:
        job = world.job_intents[action.job_id].job
        weight += priority(job)
        if action.type != ActionType.PLACE:
            continue
        jobs += 1
        for rank in action.ladder:
            p = rank.placement
            gpus += p.total_gpus()
            x = {
                **job,
                "gpu_type": world.get_node_type(*p.target).accelerator_model,
                "tp": p.tensor_parallelism,
                "pp": p.pipeline_parallelism,
                "dp": p.max_chains,
            }
            served += priority(job) * min(
                p.rank_traffic_share, point(x, "mean")[TPS] / demand(job).offered
            )
    return {
        "coverage": served / weight,
        "jobs": jobs,
        "gpus": gpus,
        "forecasts": len(predictor.calls),
        "seconds": elapsed,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.ERROR, format="%(message)s")
    log.setLevel(logging.INFO)
    for cohort in ("batch", "online", "mixed", "easy", "tight_budget"):
        budget = 20 if cohort == "tight_budget" else 100
        count = 8 if cohort in {"easy", "tight_budget"} else 12
        results = [plan_tick(workload(seed, cohort), budget) for seed in range(count)]
        for key in results[0]:
            log.info("%s %s: %.4f", cohort, key, statistics.fmean(row[key] for row in results))
