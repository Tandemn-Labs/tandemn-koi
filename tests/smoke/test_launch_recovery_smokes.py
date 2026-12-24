"""S0 launch evidence, S4/S5 replacement, and the S6 handoff."""

import json
from dataclasses import replace
from unittest.mock import Mock

import pytest
from resource_fixtures import observe, rank
from src.agent.planning.replay import replay_trace
from src.agent.planning.transitions import TransitionLimits, TransitionModel
from src.core.models import ActionType, Plan, PlanAction, RankPlanningView
from src.orchestrator import runner as runtime
from src.orchestrator.fsm_states import FSMState, TickContext
from tandemn.resourcemap.v1alpha1 import resource_map_pb2 as rm
from test_deployment_commit_smokes import pool
from test_fleet_search_smokes import Predictor, fleet, harness, inventory, menu, run, spec
from test_plan_export_smokes import publish, read_plan, runner

__all__ = ["pool", "runner"]


def report(tick, phase, *, counter=None, sibling=False, clusters=("east", "west"), width=8):
    resources = inventory(clusters, width=width, nodes=1)
    east = resources.cluster_resource_maps[0]
    east.logical_counter = counter if counter is not None else tick
    resources.vector_clock["east"] = east.logical_counter
    observe(
        resources,
        "job",
        rank(cluster="east", node="p5", rank_id="old"),
        phase=phase,
        bound=int(phase != rm.WORKLOAD_PHASE_UNBOUND),
    )
    if sibling:
        observe(resources, "job", rank(cluster="west", node="p5", rank_id="healthy"))
    world = replace(fleet(rm=resources), tick=tick)
    view = world.job_intents["job"]
    if phase == rm.WORKLOAD_PHASE_FAILED and not sibling:
        view.job["status"] = "failed"
    defaults = world.model_catalogs["model"]["engine_defaults"]["vllm"]
    for rid, r in view.ranks.items():
        share = (0.7 if rid == "healthy" else 0.3) if sibling else 1.0
        r.placement = replace(r.placement, **defaults, rank_traffic_share=share)
    return world


def reconcile(runner, world):
    runner.resource_map = Mock(snapshot_resource_state=Mock(return_value=world))
    ctx = TickContext(world.tick)
    assert runner.S0(ctx) == FSMState.S1_OBSERVE
    ctx.active_health = runner._update_active_health(ctx, {})
    return ctx


def accepted(runner, world, tick=7):
    ranks = [RankPlanningView(r.placement) for r in world.job_intents["job"].ranks.values()]
    plan = Plan(tick, [PlanAction("job", ActionType.PLACE, ranks)])
    ctx = TickContext(tick, cluster_snapshot=fleet(), validated_plan=plan)
    runner._process_receipts(ctx, [{"plan-id": tick, "status": "accepted"}])


@pytest.mark.parametrize("phase", [rm.WORKLOAD_PHASE_UNBOUND, rm.WORKLOAD_PHASE_STARTING])
def test_stuck_launch_respects_grace_and_backoff_then_replans_with_no_metrics(
    runner, tmp_path, phase
):
    accepted(runner, report(7, phase))
    for tick, status in [(8, "deployment_pending"), (9, "deployment_not_materialized")]:
        world = report(tick, phase)
        ctx = reconcile(runner, world)
        assert ctx.deployment_reconciliation[0]["status"] == status
        predictor = Predictor()
        agent, _, plan = run(world, predictor)
        agent.close()
        assert plan.action_for("job").type == ActionType.KEEP
        assert not predictor.calls

    world = report(10, phase)
    ctx = reconcile(runner, world)
    view = world.job_intents["job"]
    assert view.job["deployment_retry_allowed"] and view.job["health"]["status"] == "unknown"
    assert view.replacement_reason_by_rank == {"old": "startup_timeout"}
    agent, state, registry = harness(world)
    agent.config["record_inputs"] = True
    runner.agent, runner.plan_validator = agent, agent.validator
    ctx.planning_settings = state
    ctx.candidate_plan = agent.run_agent_loop(world, state, None, registry, world.tick)
    assert runner.S5(ctx) == FSMState.S6_DEPLOY
    plan = ctx.validated_plan
    action = plan.action_for("job")
    assert action.type == ActionType.SWAP and "startup_timeout" in action.rehabilitation_reasons
    assert plan.score["per_job"]["job"]["keep_baseline_sigma"] < 0
    assert not plan.exposure and plan.diagnostics["limits"]["swap_count"] == 1
    assert replay_trace(json.loads(json.dumps(agent.trace.events)))["target"] == plan.target
    assert runner.S6(ctx) == FSMState.S7_EXIT_TICK
    destination = plan.target["job"][0]
    assert destination.cluster_id == "west" and destination.rank_id != "old"
    assert read_plan(tmp_path, "west")["spec"]["ranks"][0]["rank-id"] == destination.rank_id
    # A timeout is not a confirmed release or a routing acknowledgement.
    assert read_plan(tmp_path, "east")["spec"]["ranks"][0]["rank-id"] == "old"
    assert not ctx.deploy_acks
    runner._process_receipts(ctx, [{"plan-id": 10, "status": "accepted"}])
    overlap = world.resource_map
    observe(overlap, "job", RankPlanningView(destination))
    for tick in (11, 12):
        observed = replace(fleet(rm=overlap), tick=tick)
        # The staged source remains physical occupancy, outside plan_rank membership.
        del observed.job_intents["job"].ranks["old"]
        observed.job_intents["job"].ranks[destination.rank_id].placement = destination
        if tick == 12:
            runner.confirm_routing("job", 10, {destination.rank_id: 1.0}, drained_rank_ids={"old"})
        reconcile(runner, observed)
        agent, _, hold = run(observed)
        agent.close()
        assert hold.action_for("job").type == ActionType.KEEP
        assert hold.target["job"] == (destination,)
        publish(runner, observed, hold)
        assert bool(read_plan(tmp_path, "east")["spec"]["ranks"]) == (tick == 11)


def test_without_receipts_only_fresh_observations_can_exceed_the_model_warmup(runner):
    for tick, counter in [(7, 1), (8, 2), (10, 3), (11, 3), (12, 3), (13, 4), (14, 5), (15, 6)]:
        world = report(tick, rm.WORKLOAD_PHASE_STARTING, counter=counter)
        world.model_catalogs["model"]["min_chain_warmup_time"] = 3 * runner.tick_interval_sec
        ctx = reconcile(runner, world)
        assert not ctx.deployment_reconciliation and not runner._deployment_ledger
        assert bool(world.job_intents["job"].replacement_reason_by_rank) == (tick == 15)
    agent, _, plan = run(world)
    agent.close()
    assert plan.action_for("job").type == ActionType.SWAP


def test_late_readiness_clears_the_timeout_and_a_fresh_cold_start_gets_its_own_grace(runner):
    accepted(runner, report(7, rm.WORKLOAD_PHASE_STARTING))
    reconcile(runner, report(9, rm.WORKLOAD_PHASE_STARTING))
    ready = report(10, rm.WORKLOAD_PHASE_RUNNING)
    ctx = reconcile(runner, ready)
    assert ctx.deployment_reconciliation[0]["status"] == "active"
    assert not ready.job_intents["job"].replacement_reason_by_rank and not runner._deployment_ledger
    again = report(11, rm.WORKLOAD_PHASE_STARTING)
    reconcile(runner, again)
    assert not again.job_intents["job"].replacement_reason_by_rank
    assert TransitionModel(again, TransitionLimits()).change_blocker("job")


def test_old_failure_cannot_short_circuit_a_different_in_flight_attempt(runner):
    failed = report(8, rm.WORKLOAD_PHASE_FAILED)
    reconcile(runner, failed)
    agent, _, replacement = run(failed)
    agent.close()
    assert replacement.action_for("job").type == ActionType.SWAP
    issued = TickContext(8, cluster_snapshot=failed, validated_plan=replacement)
    runner._process_receipts(issued, [{"status": "accepted"}])
    old_report = report(9, rm.WORKLOAD_PHASE_FAILED)
    ctx = reconcile(runner, old_report)
    assert ctx.deployment_reconciliation[0]["status"] == "deployment_pending"
    assert "in flight" in TransitionModel(old_report, TransitionLimits()).change_blocker("job")


@pytest.mark.parametrize("failure", ["rank_failed", "chain_failed", "pod_failed"])
def test_confirmed_failure_skips_cold_start_grace_but_never_frees_bound_capacity(
    runner, tmp_path, failure
):
    starting = report(7, rm.WORKLOAD_PHASE_STARTING, width=1)
    agent, _, keep = run(starting)
    agent.close()
    publish(runner, starting, keep)
    accepted(runner, starting)
    phase = rm.WORKLOAD_PHASE_FAILED if failure == "rank_failed" else rm.WORKLOAD_PHASE_RUNNING
    world = report(8, phase, width=1)
    view = world.job_intents["job"]
    chain = view.ranks["old"].resource_state.chains[0]
    if failure == "pod_failed":
        chain.pods[0].status.phase = rm.WORKLOAD_PHASE_FAILED
    if failure == "chain_failed":
        chain.status.phase = rm.WORKLOAD_PHASE_FAILED
    ctx = reconcile(runner, world)
    assert ctx.deployment_reconciliation[0]["attempt_details"][0]["state"] == "launch_failed"
    assert view.replacement_reason_by_rank == {"old": failure}
    if failure == "rank_failed":
        assert view.job["status"] == "failed" and world.get_canonical_job_states() == {
            "job": "running"
        }
    agent, _, plan = run(world)
    agent.close()
    assert plan.action_for("job").type == ActionType.SWAP
    assert plan.target["job"][0].cluster_id == "west"
    assert plan.target["job"][0].rank_id != "old"
    publish(runner, world, plan)
    assert len(read_plan(tmp_path, "west")["spec"]["ranks"]) == 1
    source = read_plan(tmp_path, "east")["spec"]["ranks"]
    assert [r["rank-id"] for r in source] == ["old"]


def test_after_materialization_a_pod_crash_can_replace_only_the_failed_share(runner):
    healthy = report(8, rm.WORKLOAD_PHASE_RUNNING, sibling=True)
    accepted(runner, healthy)
    runner.confirm_routing("job", 7, {"healthy": 0.7, "old": 0.3})
    assert reconcile(runner, healthy).deployment_reconciliation[0]["status"] == "active"
    world = report(9, rm.WORKLOAD_PHASE_RUNNING, sibling=True)
    view = world.job_intents["job"]
    pod = view.ranks["old"].resource_state.chains[0].pods[0]
    pod.status.phase = rm.WORKLOAD_PHASE_FAILED
    pod.status.reason = "OOM"
    reconcile(runner, world)
    assert view.replacement_reason_by_rank == {"old": "pod_failed"}
    assert view.job["observed_dead_shapes"][0]["reason"] == "OOM"
    with menu(world) as session, pytest.raises(ValueError, match="preserve"):
        session.propose("job", [spec(tp=2, cluster="east")], "agent")
    agent, _, plan = run(world)
    agent.close()
    assert plan.action_for("job").type == ActionType.SWAP
    assert view.ranks["healthy"].placement in plan.target["job"]
    new = next(p for p in plan.target["job"] if p.rank_id != "healthy")
    assert new.rank_traffic_share == pytest.approx(0.3)
    assert new.rank_id != "old" and new.gpus_per_chain() > 1
    assert not plan.exposure


def test_a_serving_chain_or_missing_rank_report_is_not_a_failed_launch(runner):
    for tick in range(7, 12):
        world = report(tick, rm.WORKLOAD_PHASE_RUNNING)
        entry = world.job_intents["job"].ranks["old"]
        chain = entry.resource_state.chains.add(chain_id="crashed")
        chain.status.phase = rm.WORKLOAD_PHASE_FAILED
        reconcile(runner, world)
        assert not world.job_intents["job"].replacement_reason_by_rank
        absent = fleet({"other": {"status": "pending"}})
        absent.tick = tick
        absent.job_intents["other"].ranks["r"] = rank(node="p5", rank_id="r")
        reconcile(runner, absent)
        assert not absent.job_intents["other"].replacement_reason_by_rank


def test_eligible_recovery_still_needs_a_different_execution_overlap_and_swap_budget(runner):
    world = report(8, rm.WORKLOAD_PHASE_RUNNING, clusters=("east",), width=1)
    view = world.job_intents["job"]
    view.ranks["old"].resource_state.chains[0].status.phase = rm.WORKLOAD_PHASE_FAILED
    reconcile(runner, world)
    assert view.replacement_reason_by_rank
    agent, _, plan = run(world)
    agent.close()
    assert plan.action_for("job").type == ActionType.KEEP
    larger = report(9, rm.WORKLOAD_PHASE_RUNNING)
    chain = larger.job_intents["job"].ranks["old"].resource_state.chains[0]
    chain.status.phase = rm.WORKLOAD_PHASE_FAILED
    reconcile(runner, larger)
    with menu(larger) as session:
        with pytest.raises(ValueError, match="unavailable execution"):
            session.propose("job", [{"retain": "old", "max_chains": 2}], "local")
        alternate, _ = session.propose("job", [spec(cluster="west")], "global")
        session.evaluate([alternate])
        assert session.optimize(force={"job": alternate})["plans"]
    agent, state, registry = harness(larger)
    state.B_t = 0
    plan = agent.run_agent_loop(larger, state, None, registry, larger.tick)
    agent.close()
    assert plan.action_for("job").type == ActionType.KEEP


def test_rm_failure_reaches_s4_and_new_pending_intent_preserves_failed_evidence(
    pool, tmp_path, monkeypatch
):
    with pool.connection() as conn:
        conn.execute("UPDATE jobs SET status='finished' WHERE job_id='queued'")
        conn.execute("UPDATE jobs SET request_arrival_rate=1, osl_token_avg=100 WHERE job_id='job'")
        conn.execute(
            "INSERT INTO job_engine_defaults (model_id, engine_name, engine_version) "
            "VALUES ('model', 'vllm', '0.33.0')"
        )
        conn.execute(
            "UPDATE placement SET cluster_id='east', pool_id='default', node_type_id='p5', "
            "tensor_parallelism=1, pipeline_parallelism=1, min_chains=1, max_chains=1, "
            "engine_name='vllm', engine_version='0.33.0', inference_framework='nvidia-dynamo'"
        )
    resources = inventory(("east", "west"), width=1, nodes=1)
    observe(
        resources,
        "job",
        rank(cluster="east", node="p5", rank_id="current"),
        phase=rm.WORKLOAD_PHASE_FAILED,
    )
    stub = Mock()
    stub.GetCurrGlobalRM.return_value.global_resource_map = resources
    monkeypatch.setattr(runtime, "init_surrogate_stack", Mock(return_value=Predictor()))
    args = runtime.parse_args(
        [
            "--planner",
            "search-no-llm",
            "--plan-dir",
            str(tmp_path),
            "--surrogate-call-budget",
            "8",
            "--prometheus-url",
            "http://127.0.0.1:9090",
        ]
    )
    fsm, _, agent, _ = runtime.build_runner(args, pool=pool, resource_map_stub=stub)
    monkeypatch.setattr(fsm, "_sleep_tick_remainder", lambda ctx: None)
    monkeypatch.setattr(fsm.telemetry, "collect_telemetry", Mock(return_value={}))
    ctx = fsm.run_tick(2)
    agent.close()
    assert ctx.error is None, ctx.error
    assert ctx.validated_plan.action_for("job").type == ActionType.SWAP
    assert read_plan(tmp_path, "west")["spec"]["ranks"][0]["rank-id"] != "current"
    with pool.connection() as conn:
        assert (
            conn.execute("SELECT status FROM jobs WHERE job_id='job'").fetchone()["status"]
            == "pending"
        )
        row = conn.execute(
            "SELECT job_status, rank_status FROM master_table WHERE tick=2"
        ).fetchone()
        assert row == {"job_status": "failed", "rank_status": "failed"}
        ids = {row["rank_id"] for row in conn.execute("SELECT rank_id FROM placement")}
        assert ids == {"current", ctx.validated_plan.target["job"][0].rank_id}
