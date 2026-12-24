"""Cross-tick checks for Koi's desired state, file handoff and observed execution."""

import json
from copy import deepcopy
from dataclasses import replace
from unittest.mock import Mock

import pytest
import yaml
from resource_fixtures import observe, rank, resource_map, snapshot
from src.agent.planning.decision import FleetPlan, identify_ranks, materialize
from src.agent.planning.evaluation import TPS
from src.agent.tools.agent_tools import ToolRegistry
from src.core.models import ActionType, Plan, PlanAction, RankPlanningView
from src.orchestrator.fsm_states import FSMState, TickContext, TickRunner
from src.orchestrator.plan_export import export_cluster_plans
from tandemn.resourcemap.v1alpha1 import resource_map_pb2 as rm_pb
from test_fleet_search_smokes import Predictor, fleet, harness, inventory, menu, run, spec


@pytest.fixture
def runner(tmp_path):
    return TickRunner(
        evidence_store=None,
        telemetry=None,
        cusum=None,
        icp=None,
        quadrant_validator=None,
        confidence_service=None,
        slow_loop=None,
        dro=None,
        mechanism_registry=None,
        resource_map=None,
        agent=None,
        plan_validator=None,
        plan_dir=tmp_path,
    )


def publish(runner, world, plan):
    ctx = TickContext(world.tick, cluster_snapshot=world, validated_plan=plan)
    assert runner.S6(ctx) == FSMState.S7_EXIT_TICK
    return ctx


def read_plan(directory, cluster):
    return yaml.safe_load((directory / cluster / "plan.yaml").read_text(encoding="utf-8"))


def test_parsed_proposals_get_stable_distinct_ids_per_job_and_copy():
    world = snapshot({"a": {}, "b": {}}, rm=resource_map(clusters=()))
    ids = set()
    for jid in world.job_intents:
        raw = {"job_id": jid, "type": "place", "ladder": [rank().to_dict()] * 2}
        action = PlanAction.from_dict(raw)
        proposals = [r.placement for r in action.ladder]
        assigned = identify_ranks(world, jid, proposals)
        assert identify_ranks(world, jid, proposals) == assigned
        ids.update(p.rank_id for p in assigned)
    assert len(ids) == 4


def test_export_ids_survive_replanning_before_and_after_first_observation():
    world = snapshot(rm=resource_map(clusters=()))
    original = rank(node="p5", engine_name="vllm", engine_version="0.33.0").placement
    first = identify_ranks(world, "job", [original])[0]
    later = replace(world, tick=world.tick + 1)
    scaled = replace(original, min_chains=2, max_chains=3, rank_traffic_share=0.75)
    assert identify_ranks(later, "job", [scaled])[0].rank_id == first.rank_id
    labeled = replace(scaled, misc_kubernetes_labels=["owner=dev"])
    assert identify_ranks(later, "job", [labeled])[0].rank_id == first.rank_id
    assert (
        identify_ranks(later, "job", [replace(original, tensor_parallelism=2)])[0].rank_id
        != first.rank_id
    )
    view = later.job_intents["job"]
    view.job["status"] = "running"
    view.ranks[first.rank_id] = RankPlanningView(first)
    assert identify_ranks(later, "job", [scaled])[0].rank_id == first.rank_id
    copies = identify_ranks(later, "job", [scaled, original])
    assert len({p.rank_id for p in copies}) == 2
    assert next(p for p in copies if p.max_chains == 1).rank_id == first.rank_id
    view.ranks[first.rank_id].resource_state = rm_pb.RankState()
    view.ranks[first.rank_id].resource_state.status.phase = rm_pb.WORKLOAD_PHASE_FAILED
    assert first.rank_id not in {p.rank_id for p in identify_ranks(later, "job", [original])}


@pytest.mark.parametrize("order", [("busy", "spare"), ("spare", "busy")])
def test_same_shape_different_retained_rank_keeps_exposure_and_shares_forecasts(order):
    rm = inventory(nodes=4)
    for rid, count in (("busy", 4), ("spare", 1)):
        observe(rm, "job", rank(rank_id=rid, node="p5", maximum=4), chains=count, bound=count)
    world = fleet(rm=rm)
    for r in world.job_intents["job"].ranks.values():
        r.placement = replace(r.placement, rank_traffic_share=0.5)
        r.planning.predicted_y = {TPS: 2000}
    with menu(world) as session:
        tools = ToolRegistry(session)
        result = tools.generate_variants(
            ["job"],
            bundles=[
                {"job": [{"retain": rid, "max_chains": 2 if rid == shrink else 4} for rid in order]}
                for shrink in order
            ],
        )
        assert len(set(result["refs"])) == 2
        tools.score_ladders(result["refs"])
        assert session.pool.status()["misses"] == 2
        outcomes = {
            rid: session.solver.verify({"job": ref})
            for rid, ref in zip(order, result["refs"], strict=True)
        }
        assert outcomes["busy"].exposure['job:["online","job"]'] == pytest.approx(0.4)
        assert outcomes["busy"].violations
        assert not outcomes["spare"].exposure and not outcomes["spare"].violations


def split_world(ready, capacity=500):
    rm = inventory(("east", "west"))
    for cid, count in (("east", 1), ("west", ready)):
        observe(rm, "chat", rank(cluster=cid, node="p5", rank_id=cid), chains=count, bound=count)
    world = fleet({"chat": {"health": {"status": "healthy"}}}, rm)
    for rid, r in world.job_intents["chat"].ranks.items():
        r.placement = replace(r.placement, rank_traffic_share=0.9 if rid == "east" else 0.1)
        r.planning.predicted_y = {TPS: 500 if rid == "east" else capacity}
    return world


@pytest.mark.parametrize("ready,capacity", [(0, 500), (1, 50), (1, 500)])
def test_existing_receiver_requires_ready_capacity_for_increased_share(ready, capacity):
    with menu(split_world(ready, capacity)) as session:
        ref, _ = session.propose(
            "chat", [{"retain": "east", "share": 0.1}, {"retain": "west", "share": 0.9}], "agent"
        )
        session.evaluate([ref])
        checked = session.solver.verify({"chat": ref})
        if ready and capacity >= 90:
            assert not checked.violations and not checked.exposure
        else:
            assert checked.exposure['job:["online","chat"]'] > 0.1
            assert any("exposure" in v for v in checked.violations)
            assert not session.optimize(force={"chat": ref})["plans"]


def test_labels_and_custom_profile_round_trip_without_becoming_engine_flags(tmp_path, runner):
    world = fleet(
        {
            "chat": {"misc_kubernetes_labels": ["team=research"]},
            "later": {"deployment_status": "deployment_not_materialized"},
        }
    )
    world.model_catalogs["model"]["engine_defaults"]["vllm"]["engine_version"] = "0.34.0"
    agent, settings, plan = run(world)
    try:
        assert plan.action_for("chat").type == ActionType.PLACE
        assert plan.target["chat"][0].misc_kubernetes_labels == ["team=research"]
        assert plan.deliverable and not plan.operator_blockers
        assert any("labels" in w for w in plan.operator_warnings)
        assert any("0.34.0" in w for w in plan.operator_warnings)
        raw = json.loads(json.dumps(plan.to_dict(), allow_nan=False))
        restored = FleetPlan.from_raw(raw, tick=world.tick)
        assert restored.to_dict() == raw
        assert restored.action_for("chat").predicted_y == plan.action_for("chat").predicted_y
        assert agent.validate_decision(restored, world, settings) == []
        ctx = publish(runner, world, restored)
        assert (
            not ctx.deploy_acks and not runner._deployment_ledger and not runner._prediction_ledger
        )
        assert runner._last_submission_tick is None
        manifest = read_plan(tmp_path, "c")
        assert manifest == plan.cluster_plans["c"]
        assert "team=research" not in json.dumps(manifest)
        assert manifest["spec"]["ranks"][0]["executors"]["engine-version"] == "0.34.0"
        assert "later" not in json.dumps(manifest)
        for key in ("target", "jobs", "cluster_plans"):
            with pytest.raises(ValueError):
                FleetPlan.from_raw({k: v for k, v in raw.items() if k != key})
        raw["cluster_plans"]["c"]["spec"]["ranks"].clear()
        with pytest.raises(ValueError, match="cluster plans"):
            FleetPlan.from_raw(raw)
    finally:
        agent.close()


def test_split_s5_winner_publishes_one_complete_yaml_per_cluster(tmp_path, runner):
    world = fleet({"chat": {"request_arrival_rate": 6}}, inventory(("east", "west")))
    predictor = Predictor(lambda x, sc: {TPS: 700, "p99_ttft_ms": 15, "p99_tpot_ms": 2})
    agent, state, _ = harness(world, predictor)
    runner.agent, runner.plan_validator = agent, agent.validator
    with menu(world, predictor) as session:
        agent.session = session
        tools = ToolRegistry(session)
        variants = tools.generate_variants(
            ["chat"],
            bundles=[
                {"chat": [spec(1, "east")]},
                {"chat": [spec(1, "east", share=0.5), spec(1, "west", share=0.5)]},
            ],
        )
        tools.score_ladders(variants["refs"])
        tools.optimize_cluster()
        session.challenge()
        plan = session.decision()
        ctx = TickContext(world.tick, cluster_snapshot=world, candidate_plan=plan)
        ctx.planning_settings = state
        assert runner.S5(ctx) == FSMState.S6_DEPLOY
        assert runner.S6(ctx) == FSMState.S7_EXIT_TICK
    assert ctx.validated_plan is plan and plan.deliverable and not ctx.deploy_acks
    assert [p.rank_traffic_share for p in plan.target["chat"]] == [0.5, 0.5]
    assert set(ctx.plan_exports) == {"east", "west"}
    assert len(list(tmp_path.rglob("*.yaml"))) == 2
    for cid, expected in plan.cluster_plans.items():
        exported = read_plan(tmp_path, cid)
        assert exported == expected
        assert exported["spec"]["plan-id"] == world.tick
        assert set(exported) == {"kind", "apiVersion", "metadata", "spec"}
        assert "rank_traffic_share" not in json.dumps(exported)


def test_staging_failure_does_not_truncate_an_existing_plan(tmp_path, runner, monkeypatch):
    rm = inventory(("a", "b"))
    for cid in ("a", "b"):
        observe(rm, cid, rank(cluster=cid, node="p5", rank_id="local"))
    world = fleet({"a": {}, "b": {}}, rm)
    actions = [PlanAction(j, ActionType.KEEP) for j in ("a", "b")]
    first = materialize(Plan(world.tick, actions), world)
    publish(runner, world, first)
    previous = {f: f.read_bytes() for f in tmp_path.rglob("*") if f.is_file()}
    later = replace(world, tick=8)
    second = materialize(Plan(8, actions), later)
    dump = yaml.safe_dump

    def fail_second(doc, *args, **kwargs):
        if doc["spec"]["cluster-id"] == "b":
            raise OSError("disk full")
        return dump(doc, *args, **kwargs)

    monkeypatch.setattr(yaml, "safe_dump", fail_second)
    with pytest.raises(OSError, match="disk full"):
        publish(runner, later, second)
    assert previous == {f: f.read_bytes() for f in tmp_path.rglob("*") if f.is_file()}
    monkeypatch.undo()
    publish(runner, later, second)
    with pytest.raises(ValueError, match="newer plan"):
        publish(runner, world, first)
    assert read_plan(tmp_path, "a")["spec"]["plan-id"] == 8


def test_never_submitted_proposal_does_not_consume_capacity_in_the_next_export(tmp_path, runner):
    world = fleet()
    for tick, tp in ((7, 1), (8, 2)):
        current = replace(world, tick=tick)
        with menu(current) as session:
            ref, _ = session.propose("job", [spec(tp)], "agent")
            session.evaluate([ref])
            session.optimize()
            plan = session.decision()
            publish(runner, current, plan)
        assert read_plan(tmp_path, "c") == plan.cluster_plans["c"]
        assert len(read_plan(tmp_path, "c")["spec"]["ranks"]) == 1
        assert not runner._deployment_ledger


def test_migration_holds_source_until_ready_routed_and_drained(tmp_path, runner):
    rm = inventory(("east", "west"))
    observe(rm, "chat", rank(cluster="east", node="p5", rank_id="old"))
    world = fleet({"chat": {}}, rm)
    current = world.job_intents["chat"].ranks["old"]
    replacement = replace(current.placement, cluster_id="west", rank_id="new")
    move = PlanAction("chat", ActionType.SWAP, [RankPlanningView(replacement)])
    decision = materialize(Plan(7, [move]), world)
    assert decision.cluster_plans["east"]["spec"]["ranks"] == []
    publish(runner, world, decision)
    assert read_plan(tmp_path, "east")["spec"]["ranks"][0]["rank-id"] == "old"
    assert read_plan(tmp_path, "west") == decision.cluster_plans["west"]
    assert decision.cluster_plans["east"]["spec"]["ranks"] == []

    rm = inventory(("east", "west"))
    observe(rm, "chat", rank(cluster="west", node="p5", rank_id="new"), chains=0)
    cold = replace(fleet({"chat": {}}, rm), tick=8)
    keep = [PlanAction("chat", ActionType.KEEP)]
    runner.confirm_routing("chat", 7, {"new": 1.0}, drained_rank_ids={"old"})
    publish(runner, cold, materialize(Plan(8, keep), cold))
    assert read_plan(tmp_path, "east")["spec"]["ranks"]
    assert read_plan(tmp_path, "east")["spec"]["plan-id"] == 8
    rm = inventory(("east", "west"))
    observe(rm, "chat", rank(cluster="west", node="p5", rank_id="new"))
    ready = replace(fleet({"chat": {}}, rm), tick=9)
    runner.confirm_routing("chat", 8, {"new": 1.0})
    publish(runner, ready, materialize(Plan(9, keep), ready))
    assert read_plan(tmp_path, "east")["spec"]["ranks"]
    assert read_plan(tmp_path, "east")["spec"]["plan-id"] == 9
    runner.confirm_routing("chat", 9, {"new": 1.0}, drained_rank_ids={"old"})
    final = replace(ready, tick=10)
    publish(runner, final, materialize(Plan(10, keep), final))
    assert read_plan(tmp_path, "east")["spec"] == {"cluster-id": "east", "plan-id": 10, "ranks": []}
    assert read_plan(tmp_path, "west")["spec"]["ranks"][0]["rank-id"] == "new"


def test_completion_and_idle_plans_advance_but_missing_cluster_is_untouched(tmp_path, runner):
    rm = inventory(("east", "idle"))
    observe(rm, "job", rank(cluster="east", node="p5", rank_id="r"))
    world = fleet(rm=rm)
    publish(runner, world, materialize(Plan(7, [PlanAction("job", ActionType.KEEP)]), world))
    missing = replace(fleet({}, inventory(("idle",))), tick=8)
    publish(runner, missing, materialize(Plan(8), missing))
    assert read_plan(tmp_path, "east")["spec"]["ranks"]
    assert read_plan(tmp_path, "east")["spec"]["plan-id"] == 7
    assert read_plan(tmp_path, "idle")["spec"] == {"cluster-id": "idle", "plan-id": 8, "ranks": []}
    finished = replace(fleet({"job": {"status": "finished"}}, inventory(("east", "idle"))), tick=9)
    publish(runner, finished, materialize(Plan(9), finished))
    assert read_plan(tmp_path, "east")["spec"]["ranks"] == []
    assert read_plan(tmp_path, "idle")["spec"] == {"cluster-id": "idle", "plan-id": 9, "ranks": []}


def test_missing_engine_and_fallback_do_not_publish_destructive_updates(tmp_path, runner):
    rm = inventory()
    observe(rm, "job", rank(node="p5", rank_id="r"))
    world = fleet(rm=rm)
    keep = [PlanAction("job", ActionType.KEEP)]
    first = materialize(Plan(7, keep), world)
    publish(runner, world, first)
    later = replace(world, tick=8)
    entry = later.job_intents["job"].ranks["r"]
    entry.placement = replace(entry.placement, engine_version=None)
    failed = materialize(Plan(8, keep), later)
    assert failed.operator_blockers and not failed.deliverable
    assert not publish(runner, later, failed).plan_exports
    ctx = TickContext(8, cluster_snapshot=later, validated_plan=Plan(8))
    ctx.planning_failure = ["no valid complete target"]
    runner.S6(ctx)
    assert read_plan(tmp_path, "c") == first.cluster_plans["c"]
    broken = deepcopy(first)
    broken.cluster_plans["c"]["spec"]["ranks"].clear()
    with pytest.raises(ValueError, match="cluster plans"):
        export_cluster_plans(broken, world, tmp_path, {})


def test_partial_receipts_feed_only_the_confirmed_ranks(runner):
    world = fleet({"one": {}, "two": {}}, inventory(("east", "west")))
    actions = [
        PlanAction(jid, ActionType.PLACE, [rank(cluster=cid, node="p5", rank_id="local")])
        for jid, cid in (("one", "east"), ("two", "west"))
    ]
    runner._submit_plan = Mock(
        return_value=[
            {"plan_id": 7, "cluster_id": "east", "status": "accepted"},
            {"plan_id": 7, "cluster_id": "west", "status": "rejected"},
        ]
    )
    publish(runner, world, Plan(7, actions))
    one, two = [runner._deployment_ledger[j]["attempt_details"][0] for j in ("one", "two")]
    assert one["state"] == "acknowledged" and two["state"] == "executor_rejected"
    assert one["executor_ack"][0]["cluster_id"] == "east" and len(one["executor_ack"]) == 1
    assert set(runner._prediction_ledger) == {("one", "local")}


def test_scoped_receipts_for_split_job_do_not_cross_ranks_or_revisions(runner):
    world = fleet({"chat": {}}, inventory(("east", "west")))
    ladder = [
        rank(cluster=cid, node="p5", rank_id=rid, rank_traffic_share=0.5)
        for cid, rid in (("east", "r1"), ("west", "r2"))
    ]
    plan = Plan(7, [PlanAction("chat", ActionType.PLACE, ladder)])
    stale = {"plan-id": 6, "job-id": "chat", "rank-id": "r2", "status": "created"}
    runner._submit_plan = Mock(return_value=[stale])
    assert not publish(runner, world, plan).deploy_acks
    assert not runner._deployment_ledger
    runner._submit_plan = Mock(
        return_value=[
            stale,
            {"plan-id": 7, "job-id": "chat", "rank-id": "r1", "status": "created"},
            {"plan-id": 7, "job-id": "chat", "rank-id": "r2", "status": "failed"},
        ]
    )
    ctx = publish(runner, world, plan)
    assert len(ctx.deploy_acks) == 2
    attempt = runner._deployment_ledger["chat"]["attempt_details"][0]
    assert attempt["rank_status"] == {"r1": "acknowledged", "r2": "executor_rejected"}
    assert attempt["state"] == "partially_rejected"
    assert set(runner._prediction_ledger) == {("chat", "r1")}
    assert runner._observed_swap_rate(TickContext(8)) is None


def test_share_only_update_needs_matching_route_and_observed_weights(runner):
    world = split_world(1)
    ranks = world.job_intents["chat"].ranks
    shares = {"east": 0.2, "west": 0.8}
    desired = [
        RankPlanningView(replace(ranks[r].placement, rank_traffic_share=w))
        for r, w in shares.items()
    ]
    plan = materialize(Plan(7, [PlanAction("chat", ActionType.SWAP, desired)]), world)
    runner._submit_plan = Mock(return_value=[{"status": "accepted"}])
    publish(runner, world, plan)
    next_tick = TickContext(8, cluster_snapshot=replace(world, tick=8))
    assert runner._reconcile_deployments(next_tick)[0]["status"] == "deployment_pending"
    runner.confirm_routing("chat", 7, shares)
    assert runner._reconcile_deployments(next_tick)[0]["status"] == "deployment_pending"
    for rid, weight in shares.items():
        ranks[rid].placement = replace(ranks[rid].placement, rank_traffic_share=weight)
    assert runner._reconcile_deployments(next_tick)[0]["status"] == "active"
