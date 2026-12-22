"""Opt-in, CPU-only paired experiment. Run from the root with tests/smoke on PYTHONPATH.

This measures optimization and search on synthetic queued work. It cannot
measure LLM reasoning, actual SLO attainment, or the benefit of a real rollout.
"""

import logging
import math
import random
import statistics
import time
from copy import deepcopy
from unittest.mock import Mock

from src.agent.core.confidence_service import ConfidenceService
from src.agent.cost import switch_cost
from src.agent.exploration import eig
from src.agent.legacy_agent import KoiAgentHarness as LegacyHarness
from src.agent.llm_clients import MockLLMClient
from src.agent.planning.scoring import TPS, demand, priority
from src.agent.prediction import tchebycheff
from src.agent.tools import legacy_agent_tools as legacy
from src.core.models import ActionType
from src.system.infra.resource_map import ResourceMapManager
from test_fleet_search_smokes import Predictor, fleet, harness, inventory, menu, spec

log = logging.getLogger("paired")


def same_menu(seed, size):
    """Feed both selectors the same actions, scores, priorities, and pod inventory."""
    rng = random.Random(seed)
    rm = inventory(("a", "b"), width=8, nodes=1)
    for cluster in rm.cluster_resource_maps:
        node = cluster.capacity_pools[0].node_types[0]
        free = rng.randint(3, 8)
        if free < 8:
            node.in_use.add().allocations.add(job_id="external", accelerator_count=8 - free)
    jobs = {
        f"j{i:02d}": {
            "kind": "batch",
            "total_token_budget": rng.randint(200, 1700) * 3600,
            "priority_class": rng.choice(["LOW", "STANDARD", "HIGH"]),
        }
        for i in range(size)
    }
    with menu(fleet(jobs, rm), Predictor(lambda x, sc: {TPS: 400 * x["tp"] ** 0.9})) as s:
        refs = [
            s.propose(j, [spec(rng.choice([1, 2, 4]), c)], "global")[0]
            for j in jobs
            for c in ("a", "b")
        ]
        s.evaluate(refs)
        solver = s.solver
        legacy.reset_tick_caches()
        legacy.bind_tools(
            resource_map=ResourceMapManager(),
            cluster_snapshot=s.snapshot,
            slow_state=s.inputs.slow_state,
            plan_validator=s.validator,
        )
        candidates = []
        for ref in refs:
            option = solver.options[ref]
            assert option.gain > 0 and not option.change.violations
            candidates.append(
                {**option.action.to_dict(), "sigma": option.terms["sigma"], "ref": ref}
            )
        start = time.perf_counter()
        old = legacy.jointly_select_placements(candidates)
        old_ms = (time.perf_counter() - start) * 1000
        assert old["candidate_count_after_pruning"] == len(refs)
        old_choices = {**solver.base, **{c["job_id"]: c["ref"] for c in old["chosen"]}}
        start = time.perf_counter()
        result = s.optimize(seconds=2, finalists=1)
        new_ms = (time.perf_counter() - start) * 1000
        new = solver.incumbent
        assert result["plans"] and result["plans"][0] == new.ref
        # Verify legacy after solving so its answer cannot warm-start the search.
        verified = solver.verify(old_choices)
        assert not verified.violations and not new.violations
        assert math.isclose(verified.score - solver.base_score, old["objective"], abs_tol=1e-9)

        def metrics(plan, ms):
            served = sum(
                s.inputs.penalty(j) * solver.options[r].terms.get("service", {}).get("q", 0.0)
                for j, r in plan.choices.items()
            )
            return {
                "gain": plan.score - solver.base_score,
                "coverage": served / sum(s.inputs.priorities.values()),
                "ms": ms,
            }

        return metrics(verified, old_ms), metrics(new, new_ms)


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


def plan_tick(snapshot, budget, *, control):
    """Execute legacy plan_tick or search-no-llm, with no specialist suggestions."""
    world = deepcopy(snapshot)
    predictor = Predictor(point)
    agent, state, registry = harness(world, predictor)
    agent.config["surrogate_call_budget"] = budget
    validator = agent.validator
    validator.partial_online_admission_mode = "advisory"
    store = Mock()
    store.get_planning_rows.return_value = []
    store.envs_for_edge.return_value = set()
    if control:
        legacy.reset_tick_caches()
        legacy.configure_surrogate_call_budget(budget)
        legacy.configure_partial_online_admission("advisory")
        graph = agent.services["candidate_graph"]
        agent = LegacyHarness(
            MockLLMClient(["```repl\nplan = plan_tick()\nFINAL_VAR(plan)\n```"]),
            resource_map=ResourceMapManager(),
            plan_validator=validator,
            tool_dependencies={
                **agent.services,
                "confidence_service": ConfidenceService(graph, registry),
                "eig_module": eig,
                "tchebycheff_module": tchebycheff,
                "switchcost_module": switch_cost,
                "evidence_store": store,
            },
            config={"k_max": 1, "k_p": 1, "wall_clock_sec": 60},
        )
        agent.specialist_runner.run_many = Mock(return_value=[])
    start = time.perf_counter()
    plan = agent.run_agent_loop(world, state, store, registry, world.tick)
    elapsed = time.perf_counter() - start
    assert not any(
        e["kind"] in {"search_interrupted", "safe_fallback_used"} for e in agent.trace.events
    )
    assert validator.val_plan(plan, world, state).feasible
    if not control:
        assert not agent.validate_decision(plan, world, state)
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


def report(name, pairs):
    for key in pairs[0][0]:
        old, new = zip(*[(a[key], b[key]) for a, b in pairs], strict=True)
        higher = sum(b > a + 1e-8 for a, b in zip(old, new, strict=True))
        lower = sum(b < a - 1e-8 for a, b in zip(old, new, strict=True))
        log.info(
            "%s %s: old %.4f new %.4f (higher/tied/lower %s/%s/%s)",
            name,
            key,
            statistics.fmean(old),
            statistics.fmean(new),
            higher,
            len(pairs) - higher - lower,
            lower,
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.ERROR, format="%(message)s")
    log.setLevel(logging.INFO)
    for size in (4, 20):
        report(f"fixed menu, {size} jobs", [same_menu(seed, size) for seed in range(60)])
    for cohort in ("batch", "online", "mixed", "easy", "tight_budget"):
        pairs = []
        for seed in range(8 if cohort in {"easy", "tight_budget"} else 12):
            snapshot = workload(seed, cohort)
            order = (True, False) if seed % 2 else (False, True)
            budget = 20 if cohort == "tight_budget" else 100
            results = {control: plan_tick(snapshot, budget, control=control) for control in order}
            pairs.append((results[True], results[False]))
        report(cohort, pairs)
