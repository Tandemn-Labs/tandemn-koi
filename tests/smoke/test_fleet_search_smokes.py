"""Decision-level acceptance tests for the canonical S4/S5 path, with controlled rates."""

import json
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from itertools import product
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from resource_fixtures import observe, rank, resource_map, snapshot
from src.agent.agent import Investigation, KoiAgentHarness
from src.agent.core.causal_graph_store_adapter import parse_seed_tables
from src.agent.core.mechanism_registry import MechanismRegistry
from src.agent.cost.dro import DRO
from src.agent.learning.slow_loop import SlowLoop
from src.agent.planning.evaluation import STRESS, TPS
from src.agent.planning.replay import replay_selection
from src.agent.planning.scoring import fleet_value
from src.agent.planning.search import SearchSession
from src.agent.prediction.composer import SurrogateComposer
from src.agent.tools.agent_tools import ToolRegistry
from src.core.models import ActionType
from src.orchestrator.fsm_states import FSMState, TickContext, TickRunner
from src.orchestrator.runner import DEFAULT_TYPICAL_RANGES
from src.system.infra.resource_map import ResourceMapManager
from src.validation import Validator
from tandemn.resourcemap.v1alpha1 import resource_map_pb2 as rm_pb


def inventory(clusters=("c",), width=8, nodes=2, full=None):
    rm = resource_map(clusters=clusters, width=width, count=nodes)
    for c in rm.cluster_resource_maps:
        node = c.capacity_pools[0].node_types[0]
        node.id = node.instance_type
        if c.cluster.cluster_id == full:
            for i in range(nodes):
                node.in_use.add().allocations.add(
                    job_id="external", rank_id=str(i), accelerator_count=width
                )
    return rm


def fleet(jobs=None, rm=None):
    world = snapshot(jobs, rm=rm if rm is not None else inventory(), tick=7)
    for model in world.model_catalogs.values():
        model["engine_defaults"]["vllm"]["engine_version"] = "0.33.0"
    for job in world.active_jobs():
        for r in job.ranks.values():
            r.placement = replace(
                r.placement,
                engine_name="vllm",
                engine_version="0.33.0",
                inference_framework="nvidia-dynamo",
            )
    return world


def spec(tp=1, cluster="c", **kw):
    return {"target": [cluster, "default", "p5"], "tp": tp, **kw}


class Predictor:
    def __init__(self, outcome=None):
        self.outcome = outcome or (
            lambda x, _: {TPS: 500 * x["dp"], "p99_ttft_ms": 20, "p99_tpot_ms": 4}
        )
        self.calls = []

    def compose_prediction_with_trace(self, *, job_config, scenario, **kwargs):
        self.calls.append((job_config, scenario))
        y = self.outcome(job_config, scenario)
        return (
            y,
            {},
            {
                "pre_calibration": {"y_hat": y},
                "prediction_semantics": {"basis": "aic_direct_point", "queue_slo_verified": False},
            },
        )


def harness(world, predictor=None, *, empty=False):
    graph, registry = parse_seed_tables()
    if empty:
        registry = MechanismRegistry()
    dro = DRO()
    slow = SlowLoop(None, dro, None, graph.y, DEFAULT_TYPICAL_RANGES)
    state = replace(slow.state, tick=world.tick)
    validator = Validator(
        candidate_graph=graph, mechanism_registry=registry, resource_map=ResourceMapManager()
    )
    agent = KoiAgentHarness(
        plan_validator=validator,
        tool_dependencies={
            "candidate_graph": graph,
            "mechanism_registry": registry,
            "dro": dro,
            "slow_loop": slow,
            "surrogate": predictor or Predictor(),
        },
        config={"surrogate_call_budget": 100, "wall_clock_sec": 60},
    )
    return agent, state, registry


def run(world, predictor=None, **kwargs):
    agent, state, registry = harness(world, predictor, **kwargs)
    plan = agent.run_agent_loop(world, state, None, registry, world.tick)
    assert not [e for e in agent.trace.events if e["kind"] == "search_interrupted"]
    assert agent.validator.val_plan(plan, world, state).feasible
    assert not agent.validate_decision(plan, world, state)
    return agent, state, plan


@contextmanager
def menu(world, predictor=None):
    h, state, registry = harness(world, predictor)
    s = SearchSession(
        world, state, None, registry, h.services, h.validator, h.limits, h.config, h.trace, {}
    )
    try:
        yield s
    finally:
        s.pool.close()


@pytest.mark.parametrize("occupied", ["a", "z"])
def test_reachable_coverage_is_independent_of_cluster_order(occupied):
    jobs = {
        f"j{i:03d}": {"request_arrival_rate": 1 + i / 1000, "multi_turn_ratio": 0.5}
        for i in range(80)
    }
    world = fleet(jobs, inventory(("a", "z"), nodes=12, full=occupied))
    agent, _, plan = run(world)
    assert not plan.deferred
    assert plan.deliverable and plan.budget["misses"] <= 100
    assert all(
        len(ranks) == 1 and ranks[0].cluster_id != occupied for ranks in plan.target.values()
    )
    assert len(agent.session.solver.options) == 160


def test_rehabilitation_bonus_cannot_pay_for_worse_latency():
    rm = inventory()
    observe(rm, "chat", rank(node="p5", rank_id="old"))
    world = fleet({"chat": {"target_p99_ttft_ms": 100, "target_p99_tpot_ms": 10}}, rm)
    runner = TickRunner.__new__(TickRunner)
    runner._health_state = {}
    observed = {TPS: 100, "depth_req_q": 0, "p99_ttft_ms": 120, "p99_tpot_ms": 4}
    for tick in (6, 7):
        runner._update_active_health(
            TickContext(tick, cluster_snapshot=world), {"chat": [observed]}
        )
    assert world.job_intents["chat"].job["health"]["rehabilitation_eligible"]
    world.job_intents["chat"].ranks["old"].planning.predicted_y = observed
    worse = Predictor(lambda x, _: {TPS: 500 * x["dp"], "p99_ttft_ms": 240, "p99_tpot_ms": 20})
    agent, state, plan = run(world, worse)
    runner.agent, runner.plan_validator = agent, agent.validator
    ctx = TickContext(7, cluster_snapshot=world, candidate_plan=plan)
    ctx.planning_settings = state
    assert runner.S5(ctx) == FSMState.S6_DEPLOY
    assert ctx.validated_plan.action_for("chat").type == ActionType.KEEP
    _, _, better = run(world)
    assert better.action_for("chat").type == ActionType.SWAP


def test_batch_tolerance_monotone_across_sizing_boundary():
    world = fleet(
        {"job": {"kind": "batch", "total_token_budget": 3600000, "deadline_hrs": 1}},
        inventory(width=1, nodes=1),
    )
    for capacity in (1498.0, 1499.25, 1500.0):
        _, _, plan = run(world, Predictor(lambda x, sc, tps=capacity: {TPS: tps}))
        assert plan.action_for("job").type == ActionType.PLACE
        assert plan.score["per_job"]["job"]["service"]["unmet_work_tps"] == 0


def test_automatic_shares_reforecast_at_assigned_load():
    world = fleet({"job": {"kind": "batch", "total_token_budget": 2400000, "deadline_hrs": 1}})
    predictor = Predictor(lambda x, _: {TPS: 900 if x["tp"] == 1 else 100})
    with menu(world, predictor) as s:
        ref = s.propose("job", [spec(1), spec(2)], "agent")[0]
        s.evaluate([ref])
        opt = s.solver.options[ref]
        assert opt.action.achieved_tps == 1000
        assert [p.rank_traffic_share for p in s.drafts[ref].placements] == [0.9, 0.1]
        assert sorted(x["total_token_budget"] for x, _ in predictor.calls) == [
            240000,
            2160000,
            2400000,
            2400000,
        ]
        assert s.pool.status()["misses"] == 4


def test_automatic_and_explicit_shares_cannot_create_duplicate_solver_choices():
    world = fleet({"job": {"kind": "batch", "total_token_budget": 2400000, "deadline_hrs": 1}})
    with menu(world, Predictor(lambda x, _: {TPS: 900 if x["tp"] == 1 else 100})) as s:
        raw = s.propose("job", [spec(1), spec(2)], "evolution")[0]
        split = s.propose("job", [spec(2, share=0.1), spec(1, share=0.9)], "agent")[0]
        s.evaluate([raw, split])
        assert len(s.solver.menu["job"]) == 2
        assert s.pool.status()["misses"] == 4
        assert s.solver.options[raw] is s.solver.options[split]
        assert s.solver.verify({"job": raw}) is s.solver.verify({"job": split})
        assert s.optimize(force={"job": split}, forbid=[raw])["status"] == "infeasible"
        assert s.sources[raw] == {"evolution", "agent"}


def test_mutating_workload_invalidates_the_tick_and_its_repair():
    world = fleet()
    agent, state, plan = run(world)
    runner = TickRunner.__new__(TickRunner)
    runner.agent, runner.plan_validator = agent, agent.validator
    ctx = TickContext(world.tick, cluster_snapshot=world, candidate_plan=plan)
    ctx.planning_settings = state
    world.job_intents["job"].job["request_arrival_rate"] *= 1000
    assert runner.S5(ctx) == FSMState.S4_AGENTIC_PLAN
    assert agent.run_agent_loop(world, state, None, agent.session.live_registry, 7) is None


def test_unbound_mechanism_does_not_earn_a_placement():
    _, _, plan = run(fleet(), empty=True)
    assert plan.action_for("job").type == ActionType.DEFER
    assert "mechanism" in plan.deferred["job"]


def test_missing_catalog_is_local_to_that_job():
    world = fleet({"ready": {}, "unresolved": {"model_id": "unknown"}})
    del world.model_catalogs["unknown"]
    _, _, plan = run(world)
    assert plan.action_for("ready").type == ActionType.PLACE
    assert plan.action_for("unresolved").type == ActionType.DEFER
    assert "engine" in plan.deferred["unresolved"]


def test_parent_domains_edit_one_leg_of_the_requested_ladder():
    with menu(fleet()) as s:
        tools = ToolRegistry(s)
        ref = s.propose("job", [spec(1, share=0.8), spec(2, share=0.2)], "agent")[0]
        children = tools.generate_variants(["job"], parents=[ref], domains={"max_chains": [2]})
        assert len(children["refs"]) == 2
        for child in children["refs"]:
            legs = s.drafts[child].placements
            assert sorted(p.max_chains for p in legs) == [1, 2]
            assert {p.tensor_parallelism: p.rank_traffic_share for p in legs} == {1: 0.8, 2: 0.2}


def test_coverage_finds_the_only_shardable_partition_before_spending_on_prediction():
    # A single H100 cannot hold these weights, TP is limited to one GPU,
    # and the layer count allows three stages but not two or four.
    world = fleet(rm=inventory(width=1, nodes=8))
    world.model_catalogs["model"].update(model_params_b=80.0, num_hidden_layers=27)
    agent, state, registry = harness(world)
    agent.config["surrogate_call_budget"] = 1
    plan = agent.run_agent_loop(world, state, None, registry, 7)
    assert plan.target["job"][0].pipeline_parallelism == 3
    assert plan.budget["misses"] == 1
    assert not agent.validate_decision(plan, world, state)


def test_paired_challenge_funds_both_differing_options_before_a_common_rank():
    jobs = {
        "a": {"request_arrival_rate": 1.0, "multi_turn_ratio": 0.6},
        "z": {"request_arrival_rate": 10.0, "multi_turn_ratio": 0.6},
    }
    world = fleet(jobs)

    def outcomes(x, scenario):
        if x["request_arrival_rate"] == 1.0:
            return {TPS: 500}
        if x["tp"] == 2:
            return {TPS: 1450}
        return {TPS: 10 if scenario == STRESS else 1600}

    h, state, registry = harness(world, Predictor(outcomes))
    s = SearchSession(
        world,
        state,
        None,
        registry,
        h.services,
        h.validator,
        h.limits,
        {**h.config, "surrogate_call_budget": 7},
        h.trace,
        {},
    )
    try:
        common = s.propose("a", [spec()], "global")[0]
        first, second = [s.propose("z", [spec(tp)], "global")[0] for tp in (1, 2)]
        s.evaluate([common, first, second])
        for ref in (first, second):
            s.solver.verify({"a": common, "z": ref})
        s.challenge()
        plan = s.decision()
        assert plan.score["choices"] == {"a": common, "z": second}
        assert plan.budget["misses"] == 7
        assert plan.score["fleet_v1"]["status"] == "partial"
        assert plan.score["fleet_v1"]["winner"] is None
        assert "mean_unverified" in plan.score["challenge"][common]
        assert s.uncertainty
    finally:
        s.pool.close()


def test_batch_shortlist_skips_infeasible_high_scores():
    rm = inventory(width=4, nodes=1)
    rm.cluster_resource_maps[0].capacity_pools[0].node_types[0].in_use.add().allocations.add(
        job_id="other", accelerator_count=3
    )
    with menu(fleet({j: {} for j in "abcde"}, rm)) as s:
        refs = {j: s.propose(j, [spec()], "agent")[0] for j in s.solver.jobs}
        s.evaluate(refs.values())
        rows = [
            dict(zip(refs, choices, strict=True)) for choices in product(*s.solver.menu.values())
        ]
        report = ToolRegistry(s).score_cluster_plans(rows, base_plan="baseline")
        assert report["scored"] == 32
        assert any(p["eligible"] and p["added_gpus"] == 1 for p in report["checked"])


@pytest.mark.parametrize("widths", [(8, 4, 2, 1), (4, 1, 8, 2)])
def test_full_optimal_face_prefers_minimum_footprint(widths):
    with menu(fleet(rm=inventory(nodes=4))) as s:
        refs = [s.propose("job", [spec(tp)], "global")[0] for tp in widths]
        s.evaluate(refs)
        s.optimize()
        assert s.solver.incumbent.added_gpus == 1


def test_stress_can_disqualify_a_dominated_service_and_replay_without_prediction():
    world = fleet({"job": {"request_arrival_rate": 10, "multi_turn_ratio": 0.6}})

    def reversing(x, scenario):
        return {TPS: (1 if scenario == STRESS else 1600) if x["tp"] == 1 else 1450}

    predictor = Predictor(reversing)
    with menu(world, predictor) as s:
        first, second = [s.propose("job", [spec(tp)], "agent")[0] for tp in (1, 2)]
        s.evaluate([first, second])
        s.optimize()
        assert s.solver.incumbent.choices["job"] == first
        s.challenge()
        decision = s.decision()
        assert decision.score["choices"]["job"] == second
        assert decision.score["fleet_v1"]["winner"] == decision.score["ref"]
        assert decision.score["fleet_v1"]["mode"] == "shadow"
        n = len(predictor.calls)
        events = json.loads(json.dumps(s.trace.events))
        replay = replay_selection(s.inputs, s.transitions, s.validator, events, s.revision)
        assert replay["target"] == decision.target and len(predictor.calls) == n
        modified = deepcopy(decision)
        modified.score["per_job"]["job"]["sigma"] = 9999
        assert modified.score != decision.score
        next(e for e in events if e["kind"] == "option_scored")["terms"]["gain"] += 1
        with pytest.raises(ValueError, match="score mismatch"):
            replay_selection(s.inputs, s.transitions, s.validator, events, s.revision)


def test_partial_failure_retains_intent_and_only_new_work_can_advance():
    rm = inventory()
    observe(rm, "chat", rank(rank_id="alive", node="p5"))
    observe(
        rm,
        "chat",
        rank(rank_id="failed", node="p5"),
        chains=0,
        bound=0,
        phase=rm_pb.WORKLOAD_PHASE_FAILED,
    )
    world = fleet({"chat": {"health": {"status": "unknown"}}, "new": {}}, rm)
    for r in world.job_intents["chat"].ranks.values():
        r.placement = replace(r.placement, rank_traffic_share=0.5)
    _, _, plan = run(world)
    assert plan.action_for("chat").type == ActionType.KEEP
    assert len(plan.target["chat"]) == 2
    assert plan.action_for("new").type == ActionType.PLACE
    assert not plan.deliverable


def test_stress_veto_preserves_the_best_remaining_score_and_replays_from_sorted_json():
    world = fleet({"job": {"request_arrival_rate": 10, "multi_turn_ratio": 0.5}})

    def forecast(x, scenario):
        if scenario == STRESS and x["tp"] in {1, 2}:
            return {TPS: 100}
        return {TPS: {1: 1600, 2: 1480, 4: 1450}[x["tp"]]}

    with menu(world, Predictor(forecast)) as s:
        refs = [s.propose("job", [spec(tp)], "global")[0] for tp in (1, 2, 4)]
        s.evaluate(refs)
        for ref in refs:
            s.solver.verify({"job": ref})
        s.challenge()
        plan = s.decision()
        assert plan.score["choices"]["job"] == refs[2]
        assert len(plan.diagnostics["failed_assumptions"]) == 2
        events = json.loads(json.dumps(s.trace.events, sort_keys=True))
        assert (
            replay_selection(s.inputs, s.transitions, s.validator, events, s.revision)["target"]
            == plan.target
        )
        checks = next(e for e in events if e["kind"] == "finalist_challenge")["checks"]
        checks[refs[0]]["stress_y"][0][TPS] = 1600
        with pytest.raises(ValueError, match="challenge"):
            replay_selection(s.inputs, s.transitions, s.validator, events, s.revision)


def test_fleet_can_reassign_released_capacity_without_double_selling_it():
    rm = inventory(nodes=1)
    observe(rm, "donor", rank(node="p5", maximum=8, rank_id="d"), chains=1, bound=1)
    world = fleet(
        {
            "donor": {"health": {"status": "healthy", "observed": {TPS: 100, "depth_req_q": 0}}},
            "first": {"priority_class": "HIGH"},
            "second": {},
        },
        rm,
    )
    world.job_intents["donor"].ranks["d"].planning.predicted_y = {TPS: 4000}
    _, _, plan = run(world)
    assert plan.action_for("donor").type == ActionType.SWAP
    assert plan.action_for("first").type == ActionType.PLACE
    assert sum(p.total_gpus() for ranks in plan.target.values() for p in ranks) <= 8


def test_scoped_programmatic_investigation_and_read_only_generated_strategy():
    with menu(fleet({"a": {}, "b": {}})) as s:
        other = s.propose("b", [spec()], "agent")[0]
        s.evaluate([other])
        tools = ToolRegistry(s, jobs=["a"])
        branch = Investigation("child", tools, 2, [])
        branch.apply("""```python
rows = inspect(subject="jobs", fields=["job_id"])
ids = [r["job_id"] for r in rows["items"]]
explore_neighborhood(jobs=ids,base_plan="baseline",allowance=2)
```""")
        assert branch.workspace["ids"] == ["a"]
        assert s.solver.incumbent.choices["b"] == s.solver.base["b"]
        tools.create_tool(
            "suggest",
            "small candidates",
            {
                "kind": "proposal",
                "program": '[{j:[{"target":["c","default","p5"],"tp":1}]} for j in rows]',
            },
            ["a"],
        )
        assert tools.invoke("suggest", ["a"])["output"] == [{"a": [spec()]}]
        with pytest.raises(ValueError):
            tools.invoke("suggest", ["b"])
        with pytest.raises(ValueError):
            branch.apply("```python\nimport os\n```")


def test_async_batches_join_forecasts_and_are_scoped_to_one_investigation():
    with menu(fleet({"a": {}, "b": {}})) as s:
        root = ToolRegistry(s)
        refs = [s.propose(j, [spec()], "agent")[0] for j in ("a", "b")]
        first = root.predict_many(refs, background=True)
        second = root.score_ladders(refs, background=True)
        s.collect(drain=True)
        assert root.inspect(first["ref"])["remaining"] == 0
        assert root.inspect(second["ref"])["remaining"] == 0
        assert s.pool.status()["misses"] == 1
        assert (
            ToolRegistry(s, jobs=["a"]).dispatch("inspect", {"subject": first["ref"]})["status"]
            == "error"
        )


def test_section_12_reference_and_engine_intervention():
    with menu(fleet()) as s:
        result = fleet_value(
            {"a": 0.1, "b": 0.08, "c": 0.06},
            {"a": 0.7, "b": 0.2, "c": 0.1},
            risk=0.04,
            switching=0,
            information=0.02,
            settings=s.inputs.slow_state,
        )
        assert result["Score"] == pytest.approx(-0.100092)
        tools = ToolRegistry(s)
        variants = tools.generate_variants(
            ["job"],
            domains={
                "max_num_seq": [64],
                "max_num_batched_tokens": [4096],
                "chunked_prefill_enabled": [True],
                "pp": [2],
                "tp": [2],
                "max_chains": [1],
            },
        )
        ref = variants["refs"][0]
        assert s.drafts[ref].placements[0].max_num_batched_tokens == 4096
        assert "unmodeled" in tools.score_ladders([ref])[ref]["error"]
        assert ref not in s.solver.menu["job"]


def test_worked_tick_through_handles_accounts_for_both_clusters_and_rechecks_leader():
    """H=[4], S=[2,2], protected R=[8]. Use synthetic supported tuning and a stress reversal."""
    rm = inventory(("east", "west"), width=4, nodes=1)
    east, west = rm.cluster_resource_maps
    east.capacity_pools[0].id = "premium"
    east.capacity_pools[0].node_types[0].id = "h4"
    east.capacity_pools.add(id="reserved").node_types.add(
        id="r8",
        instance_type="r8",
        accelerator_model="H100",
        accelerators_per_node=8,
        total_count=1,
        price_per_node_hour="2",
        availability_model=rm_pb.AVAILABILITY_MODEL_RESERVED,
    )
    west.capacity_pools[0].id = "standard"
    s2 = west.capacity_pools[0].node_types[0]
    s2.id = "s2"
    s2.total_count = 2
    s2.accelerators_per_node = 2
    observe(
        rm,
        "C",
        rank(cluster="east", pool="reserved", node="r8", rank_id="c", tp=4, maximum=2, minimum=2),
        chains=2,
        bound=2,
    )
    world = fleet(
        {
            "A": {"request_arrival_rate": 10, "multi_turn_ratio": 0.6},
            "B": {"kind": "batch", "total_token_budget": 2400000, "deadline_hrs": 1},
            "C": {"health": {"status": "healthy", "observed": {TPS: 100, "depth_req_q": 0}}},
        },
        rm,
    )
    world.job_intents["C"].ranks["c"].planning.predicted_y = {TPS: 2000}

    def predict(x, scenario):
        if x["workload_type"] == "batch":
            return {TPS: 1000 if x["tp"] == 4 else 500}
        if x["tp"] == 4:
            return {TPS: 1200}
        if x["max_num_batched_tokens"] == 4096:
            return {TPS: 1450}
        return {TPS: 10 if scenario == STRESS else 1600}

    predictor = Predictor(predict)
    predictor.supported_engine_fields = {
        "chunked_prefill_enabled",
        "max_num_seq",
        "max_num_batched_tokens",
    }
    h = {"target": ["east", "premium", "h4"], "tp": 4}
    slow = {"target": ["west", "standard", "s2"], "tp": 2, "pp": 2}
    tuned = {
        **slow,
        "max_num_seq": 64,
        "max_num_batched_tokens": 4096,
        "chunked_prefill_enabled": True,
    }
    with menu(world, predictor) as s:
        tools = ToolRegistry(s)
        variants = tools.generate_variants(
            ["A", "B"],
            bundles=[
                {"A": [h], "B": [slow]},
                {"A": [slow], "B": [h]},
                {"A": [tuned], "B": [h]},
            ],
        )
        tools.score_ladders(variants["refs"])
        report = tools.score_cluster_plans(variants["bundles"], base_plan="baseline")
        assert report["scored"] == 3
        tools.optimize_cluster()
        assert s.solver.incumbent.choices["A"] == variants["bundles"][1]["A"]
        s.challenge()
        result = s.decision()
        assert result.target["A"][0].max_num_batched_tokens == 4096
        assert result.target["A"][0].target == ("west", "standard", "s2")
        assert result.target["B"][0].target == ("east", "premium", "h4")
        assert result.target["C"][0].rank_id == "c"
        assert result.action_for("C").type == ActionType.KEEP
        assert result.diagnostics["failed_assumptions"]
        assert result.deliverable and not result.operator_blockers
        assert any("current adapter" in issue for issue in result.operator_warnings)
        assert any("pool selection" in issue for issue in result.operator_warnings)


def test_integrity_seal_checks_the_complete_decision_including_accounting():
    world = fleet()
    agent, state, plan = run(world)
    for mutate in (
        lambda p: p.jobs["job"].update(model_id="other"),
        lambda p: p.deferred.update(job="not true"),
        lambda p: p.score["per_job"]["job"].update(sigma=999),
        lambda p: p.budget.update(misses=9000),
    ):
        different = deepcopy(plan)
        mutate(different)
        assert agent.validate_decision(different, world, state)


def test_offered_work_and_headroom_have_different_denominators():
    world = fleet({"job": {"request_arrival_rate": 10}})
    with menu(world, Predictor(lambda x, sc: {TPS: 1200})) as s:
        ref = s.propose("job", [spec()], "agent")[0]
        s.evaluate([ref])
        opt = s.solver.options[ref]
        assert opt.action.served_fraction == 0.8
        assert opt.terms["service"]["unmet_work_tps"] == 0
        assert opt.terms["service"]["reserve_shortfall_tps"] == 300
        assert opt.terms["service"]["q"] == 1
        assert opt.terms["J"] < 0


def test_peak_exposure_and_incremental_headroom_risk_survive_challenge_and_s5():
    rm = inventory()
    observe(rm, "job", rank(node="p5", rank_id="old", maximum=5), chains=5, bound=5)
    health = {"status": "healthy", "observed": {TPS: 800, "depth_req_q": 1}}
    world = fleet(
        {"job": {"request_arrival_rate": 6, "peak_to_mean_ratio": 1.25, "health": health}}, rm
    )
    world.model_catalogs["model"]["min_chain_warmup_time"] = 60
    world.job_intents["job"].ranks["old"].planning.prediction_lineage = {
        "decision_y": {TPS: 1000},
        "decision_dro_band": {TPS: {"lower": 875}},
    }
    agent, state, _ = harness(world)
    with menu(world) as session:
        agent.session = session
        ref, _ = session.propose(
            "job", [{"retain": "old", "max_chains": 4, "share": 0.95}, spec(2, share=0.05)], "agent"
        )
        session.evaluate([ref])
        plan = session.solver.verify({"job": ref})
        assert not plan.violations
        # The new rank's 40 TPS cannot use the old rank's spare capacity. At the lower
        # bound 700 TPS remain, so only the additional 60 TPS are headroom risk.
        terms = session.solver.options[ref].terms
        assert terms["lost_service_tps"] == pytest.approx(40)
        assert terms["lost_service_seconds"] == pytest.approx(3)
        assert terms["headroom_risk_seconds"] == pytest.approx(4.5)
        assert terms["disruption_penalty"] == pytest.approx(
            session.inputs.penalty("job") * 7.5 / 300
        )
        session.challenge()
        shadow = session.shadow["plans"][plan.ref]
        assert shadow["lost_service_seconds"] == terms["lost_service_seconds"]
        assert shadow["headroom_risk_seconds"] == terms["headroom_risk_seconds"]
        decision = session.decision()
        assert decision.exposure['job:["online","job"]'] == pytest.approx(0.05)
        assert not agent.validate_decision(decision, world, state)


@pytest.mark.parametrize(
    "intent",
    [
        {"request_arrival_rate": 2.0},
        {"kind": "batch", "total_token_budget": 200000, "deadline_hrs": 1},
    ],
)
def test_direct_only_grades_effective_engine_controls_and_uses_exact_assigned_inputs(
    intent, monkeypatch
):
    from src.agent.prediction.surrogate import SurrogatePrediction

    direct = SurrogatePrediction()
    estimate = Mock(
        side_effect=lambda **kw: SimpleNamespace(
            raw={"tokens/s": 400.0 + kw["batch_size"]}, ttft=12, tpot=4
        )
    )
    monkeypatch.setattr(direct, "_aic_estimate", estimate)
    monkeypatch.setattr(direct, "_enrich_requested_model_values", lambda x: x)
    monkeypatch.setattr(direct, "_rank_aic_profiles", lambda *a, **kw: [])
    with menu(fleet({"job": intent}), SurrogateComposer(primary=direct, peer_mode="off")) as s:
        tools = ToolRegistry(s)
        edits = [
            {},
            {"max_num_seq": 5},
            {"max_num_seq": 64},
            {"max_num_batched_tokens": 4096},
            {"chunked_prefill_enabled": True},
        ]
        variants = tools.generate_variants(
            ["job"], bundles=[{"job": [spec(**edit)]} for edit in edits]
        )
        response = tools.dispatch("score_cluster_plans", {"assignments": variants["bundles"]})
        assert response["status"] == "ok", response
        assert response["cost"] == 5
        assert response["data"]["scored"] == 3
        assert set(response["data"]["failed_options"]) == {variants["refs"][2], variants["refs"][4]}
        assert [
            (c.kwargs["ctx_tokens"], c.kwargs["batch_size"]) for c in estimate.call_args_list
        ] == [(2048, 10), (2048, 5), (2048, 10), (4096, 20), (2048, 10)]
        assert (
            tools.dispatch("score_cluster_plans", {"assignments": variants["bundles"]})["cost"] == 0
        )
        assert s.solver.incumbent.choices["job"] in s.solver.menu["job"]
