"""Fleet search, frozen evidence and the S4 -> S5 -> ClusterPlan handoff."""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime
from itertools import product
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import yaml
from planner_fixtures import TARGET, PointPredictor, bound_registry, services, session_factory
from resource_fixtures import observe, rank, resource_map, snapshot
from src.agent.agent import KoiAgentHarness
from src.agent.core.causal_graph_store_adapter import PostgresMechanismRegistry
from src.agent.core.evidence_service import EvidenceService
from src.agent.core.mechanism_registry import MechanismRegistry
from src.agent.learning.slow_loop import SlowState
from src.agent.llm_clients import MockLLMClient, OpenAICompatClient, RecordingLLMClient
from src.agent.planning.decision import (
    FleetPlan,
    engine_args,
    identify_ranks,
    materialize,
    project_cluster_plans,
)
from src.agent.planning.evaluation import TPS, EvidenceView
from src.agent.planning.replay import replay_trace
from src.agent.planning.transitions import TransitionLimits, TransitionModel
from src.agent.prediction.backends.base import SurrogateEstimate
from src.agent.prediction.backends.perfdb import PerfDBBackend
from src.agent.prediction.composer import SurrogateComposer
from src.agent.tools.agent_tools import ROOT_TOOLS, SPECIALIST_TOOLS, ToolRegistry
from src.core.models import (
    ActionType,
    EvidenceMetric,
    EvidenceRow,
    Mechanism,
    Plan,
    PlanAction,
    RankPlanningView,
)
from src.orchestrator import runner
from src.orchestrator.debug_logging import DebugLogger
from src.orchestrator.fsm_states import FSMState, TickContext, TickRunner
from src.system.db.postgres import postgres_pool
from src.system.infra.metrics.base import RankObservations
from src.validation import Validator
from tandemn.resourcemap.v1alpha1 import global_resource_map_pb2, resource_map_pb2
from test_migration_smokes import migration_database
from test_perfdb_backend_smokes import _write_perfdb

__all__ = ["migration_database", "session_factory"]

LAUNCH = {"engine_name": "vllm", "engine_version": "0.33.0", "inference_framework": "nvidia-dynamo"}


class IsolatedBackend:
    """Pickleable primary used to exercise real composer processes without external models."""

    name = "primary"
    version = "test-v1"

    def provides(self):
        return {TPS}

    def estimate(self, candidate, **kwargs):
        return SurrogateEstimate(
            y_hat={TPS: 500 * candidate.job_config["tp"]},
            version=self.version,
            source="primary",
            coverage={TPS: 1.0},
        )


def test_global_solve_beats_priority_greedy_and_matches_exhaustive_menu(session_factory):
    rm = resource_map(width=8, count=1)
    node = rm.cluster_resource_maps[0].capacity_pools[0].node_types[0]
    node.in_use.add().allocations.add(job_id="external", accelerator_count=6)
    snap = snapshot({"a": {"priority_class": "HIGH"}, "b": {}, "c": {}}, rm=rm)
    session = session_factory(snap)
    solver = session.solver
    options = {
        j: session.propose(j, [{"target": TARGET, "tp": width}], "agent")[0]
        for j, width in (("a", 2), ("b", 1), ("c", 1))
    }
    session.evaluate(options.values())
    result = session.optimize()
    winner = solver.incumbent
    assert result["plans"][0] == winner.ref
    assert winner.choices == {"a": solver.base["a"], "b": options["b"], "c": options["c"]}
    assert winner.score == pytest.approx(-33)
    assert session.pool.status()["misses"] == 2
    exhaustive = [
        dict(zip(solver.jobs, row, strict=True)) for row in product(*solver.menu.values())
    ]
    checked, n = solver.score_batch(exhaustive, None, session.search_deadline)
    assert n == 8
    assert winner.score == max(p.score for p in checked if not p.violations)
    assert any(p.violations for p in checked)
    assert session.pool.status()["misses"] == 2
    forced = session.optimize(force={"a": options["a"]})
    assert solver.plans[forced["plans"][0]].score < winner.score
    assert solver.incumbent == winner


def test_joint_menu_above_old_exact_cutoff_reuses_two_forecasts(session_factory):
    jobs = {f"j{i}": {} for i in range(12)}
    session = session_factory(snapshot(jobs, rm=resource_map(width=4, count=3)), budget=3)
    refs = [
        session.propose(jid, [{"target": TARGET, "tp": width}], "global")[0]
        for jid in jobs
        for width in (2, 1)
    ]
    session.evaluate(refs)
    # Three options per job including defer, 531,441 assignments; all jobs fit only at TP1.
    session.optimize()
    plan = session.decision()
    assert not plan.deferred and all(
        ladder[0].tensor_parallelism == 1 for ladder in plan.target.values()
    )
    assert plan.budget["misses"] == 2
    assert plan.score["aggregate_sigma"] == 0


def test_challenge_checks_startup_floor_separately_and_respects_total_budget(session_factory):
    session = session_factory(snapshot(), budget=10)
    ref = session.propose("job", [{"target": TARGET, "min_chains": 1, "max_chains": 3}], "agent")[0]
    session.evaluate([ref])
    session.optimize()
    session.challenge()
    plan = session.decision()
    assert plan.action_for("job").predicted_y[TPS] == 1500
    assert plan.score["challenge"][ref]["min_chains_y"][0][TPS] == 500
    assert plan.budget["misses"] == 3


def test_in_flight_and_retry_gates_override_a_good_forecast(session_factory):
    session = session_factory(
        snapshot(
            {
                "pending": {"deployment_status": "deployment_pending"},
                "retry": {
                    "deployment_status": "deployment_not_materialized",
                    "deployment_retry_allowed": False,
                },
            }
        )
    )
    session.advance(["pending", "retry"], 4)
    assert set(session.decision().deferred) == {"pending", "retry"}
    assert not session.decision().cluster_plans
    assert any("in flight" in issue for issue in session.decision().operator_blockers)


def test_mixed_ladders_charge_distinct_assigned_load_and_do_not_scale_twice(session_factory):
    predictor = PointPredictor(500)
    snap = snapshot({"job": {"request_arrival_rate": 10}})
    session = session_factory(snap, predictor)
    refs = [
        session.propose(
            "job",
            [
                {"target": TARGET, "share": a},
                {"target": TARGET, "tp": 2, "share": 1 - a},
            ],
            "agent",
        )[0]
        for a in (0.75, 0.50)
    ]
    session.evaluate(refs, predict_only=True)
    session.evaluate(refs)
    assert len(predictor.calls) == 4
    assert sorted(c["job_config"]["request_arrival_rate"] for c in predictor.calls) == [
        2.5,
        5,
        5,
        7.5,
    ]
    assert {c["job_features"]["_traffic_mode"] for c in predictor.calls} == {"request_rate"}
    assert len({c["as_of_timestamp_utc"] for c in predictor.calls}) == 1
    unequal, equal = [session.solver.options[r].action for r in refs]
    assert unequal.target_tps == equal.target_tps == 1500
    assert unequal.achieved_tps == 875
    assert unequal.served_fraction == pytest.approx(875 / 1500) and not unequal.queue_slo_verified
    assert equal.achieved_tps == 1000 and equal.served_fraction == pytest.approx(1000 / 1500)
    assert session.solver.options[refs[0]].terms["service"]["useful_tps"] == 750
    assert session.solver.options[refs[1]].terms["service"]["useful_tps"] == 1000
    assert unequal.ladder[0].planning.predicted_y[TPS] == 490
    assert unequal.predicted_y[TPS] == 1000
    doubled = session.propose("job", [{"target": TARGET, "max_chains": 2}], "global")[0]
    session.evaluate([doubled])
    assert session.solver.options[doubled].action.predicted_y[TPS] == 1000
    with pytest.raises(ValueError, match="sum to one"):
        session.propose("job", [{"target": TARGET, "share": 0.75}], "agent")


def test_routed_forecasts_are_reserved_before_capacity_probes_are_funded(session_factory):
    session = session_factory(snapshot(), budget=5)
    extra = session.propose("job", [{"target": TARGET, "tp": 4}], "global")[0]
    mixed = session.propose("job", [{"target": TARGET}, {"target": TARGET, "tp": 2}], "agent")[0]
    results = session.evaluate([extra, mixed])
    assert mixed in session.solver.menu["job"]
    assert results[extra]["error"] == "prediction budget"
    assert session.pool.status()["remaining"] == 1
    assert session.pool.status()["search_remaining"] == 0


def test_concurrency_driven_ladder_splits_the_actual_request_and_preserves_observed_x(
    session_factory,
):
    snap = snapshot(
        {
            "job": {
                "request_arrival_rate": None,
                "max_concurrent_streaming": 12,
                "target_p99_ttft_ms": 500,
                "target_p99_tpot_ms": 50,
            }
        }
    )
    predictor = PointPredictor()
    session = session_factory(snap, predictor)
    mixed = session.propose(
        "job",
        [{"target": TARGET, "share": 0.75}, {"target": TARGET, "tp": 2, "share": 0.25}],
        "agent",
    )[0]
    session.evaluate([mixed])
    assert sorted(
        request["job_config"]["max_concurrent_streaming"] for request in predictor.calls
    ) == [3, 9]
    assert all(
        request["job_features"]["_traffic_mode"] == "concurrency" for request in predictor.calls
    )
    action = session.solver.options[mixed].action
    assert action.queue_state == "unmodeled"
    for rank_view in action.ladder:
        lineage = rank_view.planning.prediction_lineage
        assert lineage["x_features"]["max_concurrent_streaming"] == 12
        assert lineage["assigned_concurrency"] == rank_view.placement.rank_traffic_share * 12


def test_migration_has_complete_source_destination_and_job_local_rank_ids():
    rm = resource_map(clusters=("c", "d", "idle"))
    for cluster in rm.cluster_resource_maps:
        cluster.capacity_pools[0].node_types[0].id = "p5"
    for jid, cid in (("move", "c"), ("stay", "d")):
        observe(rm, jid, rank(cluster=cid, node="p5", rank_id="local"))
    snap = snapshot({"stay": {}, "move": {}, "later": {}}, rm=rm, tick=27)
    for job in snap.active_jobs():
        r = job.ranks["local"]
        r.placement = replace(r.placement, **LAUNCH, max_model_len=4096)
    old = snap.job_intents["move"].ranks["local"].placement
    scaled = identify_ranks(snap, "move", [replace(old, max_chains=2, rank_id=None)])
    assert scaled[0].rank_id == "local"
    moved = identify_ranks(
        snap,
        "move",
        [
            replace(
                old,
                cluster_id="d",
                pipeline_parallelism=2,
                rank_id=None,
                extra_args=["--trust-remote-code", "--served-model-name", "chat v2"],
            )
        ],
    )
    assert moved[0].rank_id != "local"
    plan = Plan(
        27,
        [
            PlanAction("stay", ActionType.KEEP),
            PlanAction("later", ActionType.DEFER, rationale="budget"),
            PlanAction("move", ActionType.SWAP, [RankPlanningView(moved[0])]),
        ],
    )
    decision = materialize(plan, snap)
    assert decision.deferred == {"later": "budget"}
    assert decision.target["stay"][0].rank_id == "local"
    assert not decision.operator_blockers
    assert set(decision.cluster_plans) == {"c", "d", "idle"}
    assert decision.cluster_plans["idle"]["spec"] == {
        "cluster-id": "idle",
        "plan-id": 27,
        "ranks": [],
    }
    assert decision.cluster_plans["c"]["spec"] == {"cluster-id": "c", "plan-id": 27, "ranks": []}
    destination = decision.cluster_plans["d"]
    assert destination["metadata"] == {"name": "koi"}
    a, b = destination["spec"]["ranks"]
    assert a["job-id"] == "move" and b["job-id"] == "stay"
    assert a["parallelism"] == {"tp": 1, "pp": 2, "same-node": False}
    assert b["parallelism"]["same-node"] is True
    assert a["executors"]["engine-args"] == {
        "max-model-len": "4096",
        "trust-remote-code": "",
        "served-model-name": "chat v2",
    }
    assert "planning" not in a and "rank_traffic_share" not in a
    assert json.loads(json.dumps(decision.to_dict()))["cluster_plans"] == decision.cluster_plans
    plan.actions[2].ladder[0].placement = replace(moved[0], rank_id="local")
    with pytest.raises(ValueError, match="execution change"):
        materialize(plan, snap)
    with pytest.raises(ValueError, match="one decision"):
        materialize(Plan(27, plan.actions[:1]), snap)


@pytest.mark.parametrize(
    "args",
    [
        ["--tp=2"],
        ["--tensor-par"],
        ["--data-parallel-rank", "2"],
        ["--gpu-memory-utilization=0.5"],
        ["--foo", "--foo=2"],
        ["--foo="],
        ["--bad_name"],
    ],
)
def test_executor_translation_fails_closed_on_lossy_or_owned_flags(args):
    p = rank(**LAUNCH, gpu_mem_util=0.9, extra_args=args).placement
    with pytest.raises(ValueError):
        engine_args(p)


def test_unsupported_adapter_and_unresolved_launch_are_distinct():
    snap = snapshot({"queue": {"kind": "batch"}})
    p = rank(**LAUNCH, rank_id="batch").placement
    manifests, issues = project_cluster_plans({"queue": (p,)}, snap)
    assert manifests["c"]["spec"]["ranks"][0]["type"] == "batch"
    assert any("online/nvidia-dynamo/vllm" in issue for issue in issues)
    manifests, issues = project_cluster_plans({"queue": (replace(p, engine_version=None),)}, snap)
    assert not manifests and "engine-version" in issues[0]


def test_service_loss_accumulates_without_dilution_by_idle_or_reserved_chains():
    rm = resource_map()
    for jid in ("a", "b"):
        observe(rm, jid, rank(maximum=4, rank_id="r"), chains=2, bound=2)
    observe(rm, "idle", rank(rank_id="r"))
    snap = snapshot(
        {"a": {"request_arrival_rate": 5}, "b": {"request_arrival_rate": 4}, "idle": {}}, rm=rm
    )
    snap.job_intents["idle"].ranks["r"].planning.predicted_y = {TPS: 10000}
    changes = []
    for jid in ("a", "b"):
        view = snap.job_intents[jid]
        current = view.ranks["r"]
        current.planning.predicted_y = {TPS: 800}
        changes.append(
            PlanAction(
                view.job["job_id"],
                ActionType.SWAP,
                [RankPlanningView(replace(current.placement, max_chains=1))],
            )
        )
    model = TransitionModel(snap, TransitionLimits(job=0.60, service=0.30, domain=0.30))
    deltas = [model.change(a) for a in changes]
    exposure, errors = model.verify(deltas[:1])
    assert errors == []
    assert exposure['job:["online","a"]'] == 0.5
    # Useful rates are 4, 4 and 1 req/s. A's existing 1 req/s deficit isn't a SWAP loss.
    assert exposure['domain:["online","c"]'] == pytest.approx(2 / 9)
    assert exposure['service:["online","STANDARD"]'] == pytest.approx(2 / 9)
    # A synthetic readiness floor or extra service group would block this safe change.
    snap.job_intents["a"].job.update(min_ready_chains=2, service_id="unpublished")
    injected = TransitionModel(snap, model.limits)
    assert injected.verify([injected.change(changes[0])]) == (exposure, errors)
    exposure, errors = model.verify(deltas)
    assert exposure['domain:["online","c"]'] == pytest.approx(4 / 9)
    assert any("service:" in e for e in errors) and any("domain:" in e for e in errors)
    snap.job_intents["a"].ranks["r"].planning.predicted_y = None
    unknown = TransitionModel(snap, TransitionLimits())
    assert "unknown" in unknown.change(changes[0]).violations[0]


def test_receiver_needs_a_selected_shrink_in_the_same_assignment(session_factory):
    rm = resource_map(width=4, count=1)
    observe(rm, "giver", rank(maximum=4, rank_id="old"))
    snap = snapshot({"giver": {}, "receiver": {}}, rm=rm)
    session = session_factory(snap)
    shrink = session.propose("giver", [{"retain": "old", "max_chains": 3}], "local")[0]
    place = session.propose("receiver", [{"target": TARGET}], "global")[0]
    session.evaluate([shrink, place])
    choices = {"giver": shrink, "receiver": place}
    solver = session.solver
    assert session.validator.val_plan(
        solver.proposal(choices), snap, session.inputs.slow_state
    ).feasible
    assert not solver.verify(choices).violations
    assert session.optimize(force=choices)["plans"]
    assert not session.optimize(force={"giver": solver.base["giver"], "receiver": place})["plans"]
    checked, _ = solver.score_batch([choices], solver.baseline.ref, session.search_deadline)
    assert checked[0].choices == choices and not checked[0].violations


def pending_launch(width):
    rm = resource_map(width=width, count=1)
    observe(
        rm,
        "inflight",
        rank(maximum=2, rank_id="r"),
        chains=0,
        bound=0,
        phase=resource_map_pb2.WORKLOAD_PHASE_UNBOUND,
    )
    snap = snapshot({"inflight": {}, "new": {}}, rm=rm)
    pending = snap.job_intents["inflight"].ranks["r"]
    pending.placement = replace(pending.placement, **LAUNCH)
    return snap


def test_unbound_rank_with_no_pods_blocks_new_allocation(session_factory):
    snap = pending_launch(width=2)
    session = session_factory(snap)
    session.advance(["new"], 3)
    plan = session.decision()
    assert plan.target["inflight"][0].rank_id == "r" and plan.target["new"] == ()
    assert plan.action_for("new").type == ActionType.DEFER
    ref = session.propose("new", [{"target": TARGET}], "agent")[0]
    session.evaluate([ref])
    assert not session.optimize(force={"new": ref})["plans"]


def test_existing_capacity_deficit_allows_keep_but_no_new_admission(session_factory):
    snap = pending_launch(width=1)
    session = session_factory(snap)
    session.advance(["new"], 3)
    plan = session.decision()
    assert plan.action_for("inflight").type == ActionType.KEEP
    assert plan.action_for("new").type == ActionType.DEFER
    assert plan.diagnostics["commitment_deficits"]


def test_s6_blocks_failed_planning_but_exports_schema_valid_batch_intent(tmp_path):
    snap = pending_launch(width=1)
    fsm = TickRunner.__new__(TickRunner)
    fsm.trace = None
    fsm._submit_plan = Mock(side_effect=AssertionError("submission should not be called"))
    ctx = TickContext(1, cluster_snapshot=snap, validated_plan=Plan(1, []))
    ctx.planning_failure = ["no valid complete target"]
    assert fsm.S6(ctx) == FSMState.S7_EXIT_TICK
    fsm._submit_plan.assert_not_called()
    del fsm._submit_plan
    fsm.plan_dir = tmp_path
    batch = snapshot({"queue": {"kind": "batch"}})
    decision = materialize(
        Plan(1, [PlanAction("queue", ActionType.PLACE, [rank(rank_id="unsupported", **LAUNCH)])]),
        batch,
    )
    assert decision.deliverable and not decision.operator_blockers
    assert any("current adapter" in w for w in decision.operator_warnings)
    ctx = TickContext(1, cluster_snapshot=batch, validated_plan=decision)
    assert fsm.S6(ctx) == FSMState.S7_EXIT_TICK
    assert yaml.safe_load((tmp_path / "c/plan.yaml").read_text()) == decision.cluster_plans["c"]
    assert not ctx.deploy_acks


def test_scoped_tools_keep_raw_cases_separate_from_calibration_and_stage_hypotheses(
    session_factory,
):
    snap = snapshot({"job": {}, "other": {}}, tick=3)
    row = EvidenceRow(
        2,
        "job",
        "r",
        ("reserved", "aws", "r", "z", "H100"),
        "running",
        "running",
        y_observed={
            TPS: EvidenceMetric([0.0], [1.0]),
            "p99_ttft_ms": EvidenceMetric([3], [1], partial=True),
            "p99_tpot_ms": EvidenceMetric([2], [1], compared=True),
        },
        created_at=datetime.fromtimestamp(1, UTC),
    )
    store = Mock()
    store.get_planning_rows.return_value = [
        row,
        replace(row, tick=4),
        replace(row, created_at=datetime.fromtimestamp(3, UTC)),
    ]
    pinned = EvidenceView.capture(store, 3, 3)
    assert pinned.rows == (row,)
    assert set(pinned.get_rows_available_before(3, 10)[0].y_observed) == {"p99_tpot_ms"}
    store.get_planning_rows.return_value = [row]
    session = session_factory(snap, store=store, registry=MechanismRegistry())
    child = ToolRegistry(session, jobs=["job"])
    assert len(ROOT_TOOLS) == 19 and len(SPECIALIST_TOOLS) == 17
    assert child.dispatch("finish", {})["status"] == "error"
    assert child.dispatch("query_evidence", {"job_id": "other"})["status"] == "error"
    assert child.dispatch("generate_variants", {"jobs": ["other"]})["status"] == "error"
    assert child.dispatch("query_evidence", {"job_id": "job"})["data"][0]["y"][TPS]["mean"] == 0
    metric = child.query_metrics([["job", "r"]], ["p99_ttft_ms"])[0]
    assert metric["partial"] and not metric["compared"]
    drafts = child.generate_variants(["job"], domains={"tp": [1, 2], "pp": [1], "max_chains": [1]})
    proposal = {
        "edges": ["a", "b"],
        "scope": {"x": ["tp"], "v": ["sm"]},
        "contrast": drafts["refs"],
        "expected_change": "Higher TP improves utilization",
        "falsifier": "No change under load",
        "evidence_refs": [row.key],
    }
    first = child.dispatch("propose_mechanism", proposal)
    assert first["status"] == "ok", first
    assert child.dispatch("propose_mechanism", proposal)["data"]["ref"] == first["data"]["ref"]
    assert len(session.hypotheses) == 1
    assert not session.inputs.mechanism_registry.mechanism_table
    assert (
        child.dispatch("propose_mechanism", {**proposal, "edges": ["unknown"]})["status"] == "error"
    )
    rows = [{"tp": 2, "rate": 10}, {"tp": 2, "rate": 30}, {"tp": 1}]
    child.create_tool(
        "by_tp", "mean throughput", {"op": "mean", "group_by": ["tp"], "value": "rate"}, rows
    )
    analysis = child.invoke("by_tp", rows)
    assert analysis["groups"][0]["value"] == 20 and analysis["missing"] == 1
    assert session.pool.status()["misses"] == 0


@pytest.mark.skipif(not os.getenv("TEST_DATABASE_URL"), reason="Requires local PostgreSQL")
def test_s5_admission_requires_independent_matched_deployments_and_never_resets_a_prior(
    session_factory, migration_database
):
    world = snapshot({"job": {"kind": "batch"}}, tick=4)
    world.model_catalogs["model"]["engine_defaults"]["vllm"]["engine_version"] = "0.33.0"
    fixture = session_factory(world)
    samples = []
    for tp in (1, 2):
        ref = fixture.propose("job", [{"target": TARGET, "tp": tp}], "agent")[0]
        x = fixture.drafts[ref].features[0]
        samples.append(
            EvidenceRow(
                tp,
                "job",
                f"old-{tp}",
                ("reserved", "aws", "r", "z", "H100"),
                "running",
                "running",
                x_snapshot=x,
                v_observed={"sm": EvidenceMetric([tp * 0.35], [float(tp)], compared=True)},
                y_observed={TPS: EvidenceMetric([tp * 450.0], [float(tp)], compared=True)},
                v_predicted={"sm": tp * 0.3},
                y_predicted={TPS: tp * 500.0},
                prediction_lineage={"deployment_id": f"historic-{tp}"},
            )
        )
    with postgres_pool(migration_database) as pool:
        with pool.connection() as conn:
            sql = Path("db/migrations/20261109000000_initial_schema.sql").read_text()
            conn.execute(sql.split("-- migrate:down")[0])
            conn.execute("INSERT INTO model_architecture (model_id) VALUES ('model')")
            conn.execute(
                "INSERT INTO jobs (job_id,kind,status,model_id) VALUES ('job','batch','queued','model')"
            )
        store = EvidenceService(pool)
        for observation in samples:
            store.write_tick([observation])
        registry = PostgresMechanismRegistry(pool)
        registry.add_mechanism(Mechanism(["a", "b"], {"x": ["tp"], "v": ["sm"]}, "existing"))
        deps = services()
        validator = Validator(deps["candidate_graph"], registry)
        expected = {
            "input": "tp",
            "mediator": "sm",
            "outcome": TPS,
            "v_direction": "increase",
            "y_direction": "increase",
        }
        request = {
            "edges": ["a", "b"],
            "scope": {"x": ["tp"], "v": ["sm"], "workload_type": "batch"},
            "contrast": "$pair.refs",
            "expected_change": expected,
            "falsifier": "Throughput falls at fixed load",
            "evidence_refs": [row.key for row in samples],
        }

        def accepted_tick(proposal):
            llm = MockLLMClient(
                [
                    json.dumps(
                        {
                            "calls": [
                                {
                                    "tool": "generate_variants",
                                    "args": {
                                        "jobs": ["job"],
                                        "bundles": [
                                            {"job": [{"target": TARGET, "tp": i}]} for i in (1, 2)
                                        ],
                                    },
                                    "as": "pair",
                                },
                                {"tool": "propose_mechanism", "args": proposal},
                                {"tool": "finish", "args": {}},
                            ]
                        }
                    )
                ]
            )
            agent = KoiAgentHarness(
                llm,
                tool_dependencies=deps,
                plan_validator=validator,
                config={
                    "evidence_cutoff": time.time() + 2,
                    "surrogate_call_budget": 10,
                    "k_max": 1,
                },
            )
            state = SlowState(tick=4, w_t={TPS: 1.0})
            plan = agent.run_agent_loop(world, state, store, registry, 4)
            assert plan.action_for("job").type == ActionType.PLACE
            assert len(agent.session.hypotheses) == 1
            assert len(registry.mechanism_table) == 1
            ctx = TickContext(4, cluster_snapshot=world, candidate_plan=plan)
            ctx.planning_settings = state
            fsm = TickRunner.__new__(TickRunner)
            fsm.agent, fsm.plan_validator = agent, validator
            assert fsm.S5(ctx) == FSMState.S6_DEPLOY
            return [e for e in agent.trace.events if e["kind"] == "hypothesis_admitted"]

        assert accepted_tick({**request, "evidence_refs": [samples[0].key] * 2}) == []
        assert (
            accepted_tick({**request, "expected_change": {**expected, "y_direction": "decrease"}})
            == []
        )
        admitted = accepted_tick(request)
        mid = admitted[0]["mechanism_id"]
        assert len(registry.mechanism_table) == 2
        with pool.connection() as conn:
            assert conn.execute(
                "SELECT alpha,beta,visit_count FROM causal_mechanisms WHERE mechanism_id=%s", (mid,)
            ).fetchone() == {"alpha": 1, "beta": 1, "visit_count": 0}
            conn.execute("UPDATE causal_mechanisms SET alpha=8 WHERE mechanism_id=%s", (mid,))
        stale = PostgresMechanismRegistry(pool)
        assert stale.admit_hypothesis(registry.mechanism_table[mid]) is None
        assert not stale.mechanism_table
        with pool.connection() as conn:
            assert (
                conn.execute(
                    "SELECT alpha FROM causal_mechanisms WHERE mechanism_id=%s", (mid,)
                ).fetchone()["alpha"]
                == 8
            )


def test_unpublished_engine_pins_cannot_change_catalog_tuning_or_evidence_matching(session_factory):
    world = snapshot(tick=2)
    world.model_catalogs["model"]["engine_defaults"]["vllm"]["engine_version"] = "0.34.0"
    baseline = session_factory(world)
    ref, _ = baseline.propose("job", [{"target": TARGET}], "global")
    facts = baseline.drafts[ref].features[0]
    store = Mock()
    store.get_planning_rows.return_value = [
        EvidenceRow(
            1,
            "previous",
            "r",
            ("reserved", "aws", "r", "z", "H100"),
            "running",
            "running",
            x_snapshot=facts,
            y_observed={TPS: EvidenceMetric([500], [1])},
            v_observed={"depth_req_q": EvidenceMetric([1], [1])},
            created_at=datetime.fromtimestamp(1, UTC),
        )
    ]
    world.job_intents["job"].job.update(
        engine_config={"engine_name": "other", "gpu_mem_util": 0.1},
        engine_pins={"engine_version": "unknown", "max_num_seq": 1},
    )
    predictor = PointPredictor()
    predictor.supported_engine_fields = {"max_num_seq"}
    session = session_factory(world, predictor, store=store)
    assert session.measured_profiles("job")["total_profiles"] == 1
    default, _ = session.propose("job", [{"target": TARGET}], "global")
    assert session.drafts[default].features[0] == facts
    edited, _ = session.propose(
        "job", [{"target": TARGET, "engine": "vllm", "max_num_seq": 64}], "agent"
    )
    session.evaluate([edited])
    placement = session.solver.options[edited].action.ladder[0].placement
    assert placement.engine_version == "0.34.0" and placement.max_num_seq == 64


def test_perfdb_groups_real_episodes_and_keeps_idle_and_partial_windows_out_of_capacity(
    session_factory,
):
    world = snapshot({"next": {}}, rm=global_resource_map_pb2.GlobalResourceMap(), tick=10)
    facts = {
        "workload_type": "online",
        "tp": 2,
        "pp": 1,
        "dp": 2,
        "gpu_type": "H100",
        "engine_name": "vllm",
        "engine_version": "0.33.0",
        "weight_dtype": "fp16",
        "request_arrival_rate": 1.0,
        "isl_token_avg": 100.0,
        "osl_token_avg": 100.0,
    }

    def window(tick, rid, value, queue, *, partial=False, model="model"):
        return EvidenceRow(
            tick,
            "previous",
            rid,
            ("reserved", "aws", "r", "z", "H100"),
            "running",
            "running",
            x_snapshot=facts,
            prediction_lineage={"context": {"hard": {"model_id": model}}, "deployment_id": rid},
            y_observed={TPS: EvidenceMetric([value], [tick], partial=partial)},
            v_observed={"depth_req_q": EvidenceMetric([queue], [tick])},
            created_at=datetime.fromtimestamp(tick, UTC),
        )

    rows = [
        window(1, "a", 400, 4),
        window(2, "a", 600, 4),
        window(3, "b", 800, 4),
        window(4, "a", 10, 0),
        window(5, "partial", 5000, 4, partial=True),
        window(6, "other", 9000, 4, model="other"),
        replace(window(7, "dead", 10, 4), rank_status="failed", y_observed={}, v_observed={}),
        window(11, "future", 12000, 3),
    ]
    store = Mock()
    store.get_planning_rows.return_value = rows
    s = session_factory(world, store=store)
    root = ToolRegistry(s)
    reply = root.dispatch("query_perfdb", {"job_id": "next"})
    assert reply["cost"] == 0 and reply["status"] == "ok"
    perfdb = reply["data"]
    assert perfdb["version"] == s.revision["evidence"]
    assert perfdb["table"] == "master_table" and perfdb["total_profiles"] == 1
    point = perfdb["rows"][0]
    assert point["y"][TPS] == 700
    assert point["features"]["dp"] == 2
    assert point["support"][TPS]["episodes"] == 2
    assert sorted(point["support"][TPS]["keys"]) == [rows[1].key, rows[2].key]
    assert perfdb["excluded"] == {"idle_arrival_limited": 1, "partial": 1}
    assert perfdb["failure_keys"] == [rows[6].key]
    assert not s.inputs.evidence_store.get_rows_available_before(time.time(), 100)
    assert not ToolRegistry(s, jobs=["next"]).query_perfdb("next")["rows"]
    assert "model_id" not in rows[0].x_snapshot
    assert not s.inputs.evidence_store.rows[0].x_snapshot.get("model_id")
    store.get_planning_rows.assert_called_once()


def test_perfdb_steers_first_probe_but_composer_alone_learns_the_residual(session_factory):
    world = snapshot({"next": {"kind": "batch", "total_token_budget": 3_240_000}}, tick=20)
    world.model_catalogs["model"]["engine_defaults"]["vllm"]["engine_version"] = "0.33.0"
    predictor = SurrogateComposer(primary=IsolatedBackend(), peer_mode="off")
    cold = session_factory(world, predictor, budget=1)
    cold.advance(["next"], 1)
    assert cold.decision().target["next"][0].tensor_parallelism == 1
    before = session_factory(world, predictor, budget=1)
    ref = before.propose("next", [{"target": TARGET, "tp": 2}], "global")[0]
    before.evaluate([ref])
    metadata = before.solver.options[ref].action.ladder[0].planning
    assert metadata.predicted_y[TPS] == 1000
    base = EvidenceRow(
        1,
        "previous",
        "leg",
        ("reserved", "aws", "r", "z", "H100"),
        "running",
        "running",
        x_snapshot={
            k: v for k, v in metadata.prediction_lineage["x_features"].items() if k != "model_id"
        },
        y_predicted=metadata.predicted_y,
        y_observed={TPS: EvidenceMetric([1250], [1], compared=True)},
        prediction_lineage=metadata.prediction_lineage,
        created_at=datetime.now(UTC),
    )
    store = Mock()
    store.get_planning_rows.return_value = [
        replace(base, tick=t, created_at=datetime.fromtimestamp(time.time() - 60 + t, UTC))
        for t in range(1, 6)
    ]

    def probe():
        s = session_factory(world, predictor, budget=1, store=store)
        s.advance(["next"], 1)
        s.challenge()
        plan = s.decision()
        assert plan.target["next"][0].tensor_parallelism == 2
        assert plan.budget["misses"] == 1
        chosen = plan.score["choices"]["next"]
        assert plan.diagnostics["evidence"][chosen][0]["role"] == "perfdb_seed"
        assert plan.score["challenge"][chosen]["perfdb"]["ranks"][0]["status"] == "measured"
        return plan.action_for("next").ladder[0].planning.prediction_lineage, s

    repeated, single = probe()
    assert single.strategy_outcomes["global"]["episodes"] == 1
    assert repeated["decision_y"][TPS] == 1000
    store.get_planning_rows.return_value = [
        replace(
            row,
            prediction_lineage={**row.prediction_lineage, "deployment_id": f"deploy-{row.tick}"},
        )
        for row in store.get_planning_rows.return_value
    ]
    learned, many = probe()
    assert many.strategy_outcomes["global"] == {"episodes": 5, "median_relative_error": 0.2}
    assert learned["pre_calibration"]["y_hat"][TPS] == 1000
    assert learned["calibration"]["status"] == "learned"
    assert learned["decision_y"][TPS] == pytest.approx(1250)
    assert learned["support"][TPS]["perfdb_calibration"] == 1
    assert repeated["decision_y"][TPS] == 1000


def test_csv_benchmarks_are_not_perfdb_deployments(session_factory, tmp_path, monkeypatch):
    path = tmp_path / "perfdb.csv"
    _write_perfdb(path)
    backend = PerfDBBackend(path, enforce_readiness=False)
    estimate = Mock(wraps=backend.estimate)
    monkeypatch.setattr(backend, "estimate", estimate)
    predictor = SurrogateComposer(
        primary=IsolatedBackend(), perfdb_backend=backend, peer_mode="off"
    )
    snap = snapshot({"job": {"kind": "batch", "isl_token_avg": 128, "osl_token_avg": 64}})
    catalog = snap.model_catalogs["model"]
    catalog.update(
        model_class="LlamaForCausalLM",
        hidden_size=4096,
        num_hidden_layers=32,
        num_attn_heads=32,
        num_kv_heads=8,
        weight_dtype="bf16",
    )
    catalog["engine_defaults"]["vllm"].update(max_num_seq=8, engine_version="0.33.0")
    session = session_factory(snap, predictor)
    perfdb = ToolRegistry(session).query_perfdb("job")
    assert perfdb["source"] == "EvidenceRow" and perfdb["rows"] == []
    session.advance(["job"], 3, strategies=["evidence"])
    assert not session.drafts
    estimate.assert_not_called()

    ref = session.propose("job", [{"target": TARGET, "tp": 2}], "agent")[0]
    session.evaluate([ref])
    session.optimize()
    session.challenge()
    decision = session.decision()
    estimate.assert_called_once()
    assert decision.action_for("job").predicted_y[TPS] == pytest.approx(600.0)
    assert not decision.diagnostics["evidence"][ref]
    assert decision.score["challenge"][ref]["perfdb"]["ranks"][0]["status"] == "no_coverage"


def test_agent_requests_missing_latency_outputs_through_the_existing_composer(session_factory):
    peers = Mock()
    peers.predict.return_value = {
        "latency": {"status": "success", "ttft_ms_p99": 100.0, "tpot_ms_p99": 5.0}
    }
    predictor = SurrogateComposer(
        primary=IsolatedBackend(), peer_client=peers, peer_mode="shadow", perfdb_mode="off"
    )
    world = snapshot({"job": {"target_p99_ttft_ms": 200.0, "target_p99_tpot_ms": 10.0}})
    session = session_factory(world, predictor, budget=1)
    session.advance(["job"], 1)
    action = session.decision().action_for("job")
    assert action.type == ActionType.PLACE
    assert action.predicted_y[TPS] == 500.0
    assert action.predicted_y["p99_ttft_ms"] == 100.0
    assert action.predicted_y["p99_tpot_ms"] == 5.0
    assert action.base_latency_within_target and not action.queue_slo_verified
    assert (
        action.ladder[0].planning.prediction_lineage["support"][TPS]["perfdb_calibration"] is None
    )


def test_process_workers_use_the_same_frozen_composer_and_charge_unique_points(session_factory):
    predictor = SurrogateComposer(primary=IsolatedBackend(), peer_mode="off")
    session = session_factory(snapshot({"a": {}, "b": {}}), predictor, workers=2, budget=5)
    refs = [
        session.propose(jid, [{"target": TARGET, "tp": tp}], "agent")[0]
        for jid, tp in (("a", 1), ("b", 1), ("a", 2))
    ]
    results = session.evaluate(refs, predict_only=True)
    assert [results[r]["rank_y"][0][TPS] for r in refs] == [500, 500, 1000]
    assert session.pool.status()["misses"] == 2 and session.pool.status()["hits"] == 1
    session.evaluate(refs)
    assert session.pool.status()["misses"] == 2
    assert predictor.last_trace == {}


def test_reused_prediction_processes_repin_the_cutoff_and_workload_on_every_tick():
    predictor = SurrogateComposer(primary=IsolatedBackend(), peer_mode="off")
    agent = KoiAgentHarness(
        tool_dependencies=services(predictor),
        config={
            "prediction_workers": 2,
            "surrogate_call_budget": 5,
            "wall_clock_sec": 60,
        },
    )
    registry = bound_registry()
    try:
        for tick in (1, 2):
            snap = snapshot({"job": {"request_arrival_rate": float(tick)}}, tick=tick)
            state = SlowState(tick=tick, w_t={TPS: 1.0})
            agent.config["evidence_cutoff"] = 100 + tick
            decision = agent.run_agent_loop(snap, state, None, registry, tick)
            assert not agent.validate_decision(decision, snap, state)
            if tick == 1:
                pool = agent.services["workers"]
            assert agent.services["workers"] is pool
            lineage = decision.action_for("job").ladder[0].planning.prediction_lineage
            assert lineage["as_of_timestamp_utc"] == 100 + tick
            assert lineage["x_features"]["request_arrival_rate"] == tick
            agent.close_session(decision)
    finally:
        agent.close()


def test_agent_joins_multi_job_specialist_and_ignores_model_supplied_scores(capsys):
    snap = snapshot({"a": {}, "b": {}})
    root = MockLLMClient(
        [
            json.dumps(
                {
                    "calls": [
                        {
                            "tool": "investigate",
                            "args": {"question": "Try TP2 on both", "jobs": ["a", "b"]},
                        },
                        {"tool": "finish", "args": {}},
                    ]
                }
            )
        ]
    )
    child = MockLLMClient(
        [
            json.dumps(
                {
                    "calls": [
                        {
                            "tool": "generate_variants",
                            "args": {
                                "jobs": ["a", "b"],
                                "bundles": [{j: [{"target": TARGET, "tp": 2}] for j in ("a", "b")}],
                            },
                            "as": "test",
                        },
                        {"tool": "score_ladders", "args": {"drafts": "$test.refs"}},
                        {"tool": "score_cluster_plans", "args": {"assignments": "$test.bundles"}},
                        {"tool": "finish", "args": {"score": 1000}},
                    ]
                }
            )
        ]
    )
    predictor = SurrogateComposer(primary=IsolatedBackend(), peer_mode="off")
    harness = KoiAgentHarness(
        RecordingLLMClient(root),
        RecordingLLMClient(child),
        tool_dependencies=services(predictor),
        config={"surrogate_call_budget": 8},
    )
    harness.log_llm = DebugLogger(None, log_llm=True).write_llm_event
    settings = SlowState(tick=1, w_t={TPS: 1.0})
    result = harness.run_agent_loop(snap, settings, None, bound_registry(), 1)
    logs = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    branches = {e["payload"]["branch"] for e in logs if e["kind"] == "llm_call"}
    assert branches == {"root0", "child1"}
    assert isinstance(result, FleetPlan) and result.score["aggregate_sigma"] == 0
    assert result.budget["misses"] <= 8
    assert all(result.target.values())
    events = [e for e in harness.trace.events if e["kind"] == "tool_call" and not e["root"]]
    assert any(e["name"] == "score_cluster_plans" and e["status"] == "ok" for e in events)
    assert any(e["name"] == "finish" and e["status"] == "error" for e in events)
    assert harness.validate_decision(result, snap, settings) == []


def test_llm_logs_keep_full_repl_and_tool_results_without_expanding_model_input(capsys):
    text = "x" * 12_000 + "end"
    code = f'inspect(subject="jobs", fields=["job_id"])\n"{text}"'
    response = f"```repl\n{code}\n```"
    invalid = {"tool": "inspect", "args": {"subject": text}}
    model = MockLLMClient([response, json.dumps({"calls": [invalid]})])
    agent = KoiAgentHarness(
        RecordingLLMClient(model),
        tool_dependencies=services(),
        config={"surrogate_call_budget": 4, "k_max": 2},
    )
    agent.log_llm = DebugLogger(None, log_llm=True).write_llm_event
    agent.run_agent_loop(snapshot(), SlowState(tick=1), None, bound_registry(), 1)

    output = capsys.readouterr()
    events = [json.loads(line) for line in output.out.splitlines()]
    assert all(e["tick"] == 1 and e["payload"]["branch"] == "root0" for e in events)
    first, tool, repl, second, failed = [e["payload"] for e in events]
    assert first["messages"] == model.calls[0]
    assert first["response"] == response
    assert tool["arguments"] == {"subject": "jobs", "fields": ["job_id"]}
    assert tool["result"]["data"]["items"] == [{"job_id": "job"}]
    assert repl["code"] == code and repl["result"] == text
    assert second["messages"] == model.calls[1]
    assert json.loads(model.calls[1][-1]["content"])["truncated"] is True
    assert text in failed["result"]["error"]
    assert text not in output.err


def test_late_model_reply_cannot_enter_next_ticks_transcript():
    started, release = Event(), Event()

    def complete(messages):
        if messages[0]["content"] == "old":
            started.set()
            assert release.wait(5)
        return "ok"

    client = RecordingLLMClient(SimpleNamespace(complete=complete))
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(client.complete, [{"role": "user", "content": "old"}])
        assert started.wait(5)
        client.complete([{"role": "user", "content": "parallel"}])
        assert [c["call_index"] for c in client.calls] == [0, 1]
        runner.clear_tick_buffers(None, client)
        client.complete([{"role": "user", "content": "new"}])
        release.set()
        assert pending.result(timeout=5) == "ok"
    assert [c["messages"][0]["content"] for c in client.calls] == ["new"]


def test_live_client_obeys_the_search_window_and_records_only_provider_reported_usage(monkeypatch):
    request = Mock()
    request.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"calls":[]}'))],
        usage=SimpleNamespace(prompt_tokens=321, completion_tokens=9, total_tokens=330),
    )
    monkeypatch.setattr("openai.OpenAI", Mock(return_value=request))
    request.with_options.return_value = request
    client = RecordingLLMClient(OpenAICompatClient("http://localhost", "test", timeout_sec=300))
    agent = KoiAgentHarness(
        client,
        tool_dependencies=services(),
        config={"wall_clock_sec": 10, "surrogate_call_budget": 4, "k_max": 1},
    )
    world = snapshot()
    state = SlowState(tick=1, w_t={TPS: 1.0})
    plan = agent.run_agent_loop(world, state, None, bound_registry(), 1)
    assert not agent.validate_decision(plan, world, state)
    assert 0 < request.with_options.call_args.kwargs["timeout"] <= 10 * 195 / 240
    assert request.with_options.call_args.kwargs["max_retries"] == 0
    summary = DebugLogger._llm_summary(client)
    assert summary["reported_tokens"]["total_tokens"] == 330
    with pytest.raises(TimeoutError):
        client.complete([], deadline=time.monotonic() - 1)
    request.chat.completions.create.assert_called_once()


def test_unresponsive_root_keeps_the_verified_assignment_and_cannot_publish_late():
    started, release, done = Event(), Event(), Event()

    def complete(messages):
        started.set()
        release.wait(5)
        done.set()
        return '{"calls":[{"tool":"finish","args":{"explanation":"too late"}}]}'

    agent = KoiAgentHarness(
        SimpleNamespace(complete=complete),
        tool_dependencies=services(),
        config={"wall_clock_sec": 1.0, "surrogate_call_budget": 8, "k_max": 1},
    )
    world = snapshot()
    state = SlowState(tick=1, w_t={TPS: 1.0})
    try:
        plan = agent.run_agent_loop(world, state, None, bound_registry(), 1)
        assert started.is_set() and not done.is_set()
        assert plan.action_for("job").type == ActionType.PLACE
        assert any(e["kind"] == "reasoning_deadline" for e in agent.trace.events)
        assert not agent.validate_decision(plan, world, state)
        agent.close_session(plan)
        events = list(agent.trace.events)
    finally:
        release.set()
        agent.close()
    assert done.wait(1)
    assert agent.trace.events == events
    assert "too late" not in plan.tick_rationale


def test_s5_rejects_modified_projection_reuses_settings_and_repairs_without_new_misses(tmp_path):
    snap = snapshot(tick=7)
    deps = services()
    store = Mock()
    store.get_fleet_settings.return_value = SlowState(tick=7)
    store.get_planning_rows.return_value = []
    runner = TickRunner.__new__(TickRunner)
    runner.plan_dir = tmp_path / "plans"
    runner.plan_validator = Validator()
    runner.agent = KoiAgentHarness(
        MockLLMClient(["invalid response"]),
        plan_validator=runner.plan_validator,
        tool_dependencies=deps,
        config={"surrogate_call_budget": 10, "k_max": 1, "record_inputs": True},
    )
    runner.mechanism_registry = bound_registry()
    runner.slow_loop = deps["slow_loop"]
    runner.evidence_store = store
    runner.trace = None
    ctx = TickContext(7, cluster_snapshot=snap)
    assert runner.S4(ctx) is FSMState.S5_VALIDATE_PLAN
    original = ctx.candidate_plan
    assert original.action_for("job").type == ActionType.PLACE
    original.cluster_plans["c"]["spec"]["ranks"].clear()
    count = len(deps["surrogate"].calls)
    assert runner.S5(ctx) is FSMState.S4_AGENTIC_PLAN
    assert runner.S4(ctx) is FSMState.S5_VALIDATE_PLAN
    assert runner.S5(ctx) is FSMState.S6_DEPLOY
    assert ctx.validated_plan.score["ref"] != original.score["ref"]
    assert runner.S6(ctx) is FSMState.S7_EXIT_TICK
    assert ctx.deploy_acks == [] and runner.agent.session is None
    assert len(deps["surrogate"].calls) == count
    store.get_fleet_settings.assert_called_once_with(7)
    store.get_planning_rows.assert_called_once()
    assert not snap.job_intents["job"].ranks
    logger = DebugLogger(tmp_path, trace="all")
    logger.persist_runner_tick(ctx, runner.agent, None)
    records = [json.loads(row) for row in logger.events_path.read_text().splitlines()]
    target = next(row["payload"] for row in records if row["kind"] == "fleet_target")
    assert target["cluster_plans"] == ctx.validated_plan.cluster_plans
    assert target["score"]["ref"] == ctx.validated_plan.score["ref"]
    events = next(row["payload"]["events"] for row in records if row["kind"] == "agent_trace")
    replay = replay_trace(events)
    assert replay["ref"] == target["score"]["ref"]
    assert replay["target"] == ctx.validated_plan.target


def test_deadline_preserves_verified_incumbent_and_failed_predictions_buy_no_service(
    session_factory,
):
    broken = PointPredictor(capacity=0)
    session = session_factory(snapshot(), broken, budget=2)
    session.advance(["job"], 2)
    assert session.failures and session.decision().action_for("job").type == ActionType.DEFER
    assert session.solver.solve(time.monotonic() - 1)["status"] == "deadline"
    assert session.solver.incumbent == session.solver.baseline


def test_late_forecast_cannot_displace_verified_incumbent_or_be_reused(session_factory):
    started, release = Event(), Event()

    class Late(PointPredictor):
        def compose_prediction_with_trace(self, **kwargs):
            if kwargs["job_config"]["tp"] == 2:
                started.set()
                assert release.wait(5)
            return super().compose_prediction_with_trace(**kwargs)

    s = session_factory(snapshot(), Late())
    first, second = [s.propose("job", [{"target": TARGET, "tp": k}], "agent")[0] for k in (1, 2)]
    s.evaluate([first])
    s.optimize()
    best = s.solver.incumbent
    try:
        s.search_deadline = time.monotonic() + 0.05
        batch = ToolRegistry(s).score_ladders([second], background=True)
        assert started.wait(1)
        s.collect(drain=True)
        assert s.batches[batch["ref"]]["results"][second]["error"] == "deadline"
    finally:
        release.set()
    assert (
        s.pool.batch({second: s.drafts[second]}, s.deadline, challenge=True)[second] == "deadline"
    )
    assert s.solver.incumbent is best and second not in s.solver.menu["job"]


@pytest.mark.skipif(not os.getenv("TEST_DATABASE_URL"), reason="Requires local PostgreSQL")
def test_search_runner_crosses_real_evidence_and_policy_transactions(
    migration_database, monkeypatch, tmp_path
):
    """Only inference, the RM transport and metrics are doubles; use real graph and S0-S7."""
    rm = resource_map()
    rm.cluster_resource_maps[0].capacity_pools[0].node_types[0].id = "p5"
    observe(rm, "old", rank(node="p5", rank_id="r"))
    stub = Mock()
    stub.GetCurrGlobalRM.return_value.global_resource_map = rm
    monkeypatch.setattr(runner, "init_surrogate_stack", Mock(return_value=PointPredictor()))
    args = runner.parse_args(
        [
            "--planner",
            "search-no-llm",
            "--trace",
            "all",
            "--plan-dir",
            str(tmp_path / "plans"),
            "--surrogate-call-budget",
            "10",
            "--tick-interval-sec",
            "1",
            "--prometheus-url",
            "http://127.0.0.1:9090",
        ]
    )
    with postgres_pool(migration_database) as pool:
        with pool.connection() as conn:
            sql = Path("db/migrations/20261109000000_initial_schema.sql").read_text()
            conn.execute(sql.split("-- migrate:down")[0])
            conn.execute("INSERT INTO model_architecture (model_id) VALUES ('model')")
            conn.execute(
                "INSERT INTO job_engine_defaults (model_id, engine_name, engine_version) "
                "VALUES ('model', 'vllm', '0.33.0')"
            )
            conn.execute(
                "INSERT INTO jobs (job_id, kind, status, model_id, request_arrival_rate, osl_token_avg) "
                "VALUES ('old', 'online', 'running', 'model', 1, 100), "
                "('new', 'online', 'queued', 'model', 1, 100)"
            )
            conn.execute(
                "INSERT INTO placement (job_id, rank_id, cluster_id, pool_id, node_type_id, "
                "tensor_parallelism, pipeline_parallelism, min_chains, max_chains, rank_traffic_share, "
                "engine_name, engine_version, inference_framework) VALUES "
                "('old', 'r', 'c', 'default', 'p5', 1, 1, 1, 1, 1, 'vllm', '0.33.0', 'nvidia-dynamo')"
            )
        fsm, store, agent, llm = runner.build_runner(args, pool=pool, resource_map_stub=stub)
        assert isinstance(agent, KoiAgentHarness) and llm is None
        monkeypatch.setattr(fsm.telemetry, "collect_telemetry", Mock(return_value={}))
        ctx = fsm.run_tick(1)
        assert ctx.error is None, ctx.error
        assert store.get_fleet_settings(1).B_t == ctx.planning_settings.B_t
        assert [row.key for row in store.get_planning_rows(1, time.time(), 16)] == [(1, "old", "r")]
        assert not store.get_planning_rows(0, time.time(), 16)
        decision = ctx.validated_plan
        assert isinstance(decision, FleetPlan) and not decision.operator_blockers
        assert decision.action_for("new").type == ActionType.PLACE
        assert decision.target["old"][0].rank_id == "r"
        assert len(decision.cluster_plans["c"]["spec"]["ranks"]) == 2
        assert (
            yaml.safe_load((tmp_path / "plans/c/plan.yaml").read_text())
            == decision.cluster_plans["c"]
        )
        assert ctx.deploy_acks == []
        with pool.connection() as conn:
            saved = conn.execute("SELECT job_id, rank_id FROM placement").fetchall()
            assert {r["job_id"]: r["rank_id"] for r in saved} == {
                "old": "r",
                "new": decision.target["new"][0].rank_id,
            }
            assert (
                conn.execute("SELECT status FROM jobs WHERE job_id='new'").fetchone()["status"]
                == "pending"
            )
        # The previous plan is not yet visible. Freeze the entire cluster.
        manager = fsm.resource_map
        manager.snapshot_resource_map(2)
        unseen = manager.snapshot_resource_state(2)
        assert unseen.job_intents["new"].held
        assert unseen.resources_summary() == {}

        # The operator reports UNBOUND before any pod exists. No external Store write.
        proposed = decision.target["new"][0]
        rm.cluster_resource_maps[0].current_tick = 1
        rm.cluster_resource_maps[0].logical_counter = 2
        rm.vector_clock["c"] = 2
        observe(
            rm,
            "new",
            RankPlanningView(proposed),
            chains=0,
            bound=0,
            phase=resource_map_pb2.WORKLOAD_PHASE_UNBOUND,
        )
        manager.snapshot_resource_map(3)
        pending = manager.snapshot_resource_state(3)
        assert pending.job_intents["new"].job["status"] == "pending"
        assert pending.job_intents["new"].ranks[proposed.rank_id].placement == proposed
        assert (
            sum(t["free"] for t in pending.resources_summary().values())
            == 15 - proposed.total_gpus()
        )
    log = DebugLogger(tmp_path, trace="all")
    log.persist_runner_tick(ctx, agent, llm)
    events = next(
        record["payload"]["events"]
        for record in map(json.loads, log.events_path.read_text().splitlines())
        if record["kind"] == "agent_trace"
    )
    replay = replay_trace(events)
    assert replay["target"] == decision.target
    assert replay["cluster_plans"] == decision.cluster_plans
    assert replay["score"] == decision.score["aggregate_sigma"]
    next(e for e in events if e["kind"] == "frozen_inputs")["data"]["evidence"][0][
        "rank_status"
    ] = "failed"
    with pytest.raises(ValueError, match="input revision"):
        replay_trace(events)


@pytest.mark.skipif(not os.getenv("TEST_DATABASE_URL"), reason="Requires local PostgreSQL")
@pytest.mark.parametrize("receipt", [False, True])
def test_confirmed_deployment_updates_confidence_and_guides_a_new_job_after_restart(
    migration_database, monkeypatch, tmp_path, receipt
):
    """Exercise S6 -> matching RM -> S2 learning, with and without a transport receipt."""
    rm = resource_map()
    cluster = rm.cluster_resource_maps[0]
    node = cluster.capacity_pools[0].node_types[0]
    node.id = "p5"
    stub = Mock()
    stub.GetCurrGlobalRM.return_value.global_resource_map = rm

    class Predictor:
        def compose_prediction_with_trace(self, *, job_config, **kwargs):
            y = {TPS: 1000 if job_config["tp"] == 2 else 100, "p99_ttft_ms": 40, "p99_tpot_ms": 5}
            v = {"sm_utilization": 0.6}
            return y, v, {"pre_calibration": {"y_hat": y, "v_hat": v}}

    monkeypatch.setattr(runner, "init_surrogate_stack", lambda **kwargs: Predictor())

    def start(pool, budget):
        args = runner.parse_args(
            [
                "--planner",
                "search-no-llm",
                "--trace",
                "all",
                "--surrogate-call-budget",
                str(budget),
                "--plan-dir",
                str(tmp_path),
                "--prometheus-url",
                "http://127.0.0.1:9090",
            ]
        )
        fsm, store, agent, _ = runner.build_runner(args, pool=pool, resource_map_stub=stub)
        monkeypatch.setattr(fsm, "_sleep_tick_remainder", lambda ctx: None)
        monkeypatch.setattr(fsm.telemetry, "collect_telemetry", Mock(return_value={}))
        return fsm, store, agent

    def enqueue(conn, job):
        conn.execute(
            """INSERT INTO jobs (job_id, kind, status, model_id, request_arrival_rate,
                        isl_token_avg, osl_token_avg, target_p99_ttft_ms, target_p99_tpot_ms)
                        VALUES (%s,'online','queued','model',5,100,100,500,50)""",
            (job,),
        )

    with postgres_pool(migration_database) as pool:
        with pool.connection() as conn:
            sql = Path("db/migrations/20261109000000_initial_schema.sql").read_text()
            conn.execute(sql.split("-- migrate:down")[0])
            conn.execute(
                "INSERT INTO model_architecture (model_id,weight_dtype) VALUES ('model','fp16')"
            )
            conn.execute(
                "INSERT INTO job_engine_defaults (model_id,engine_name,engine_version) VALUES ('model','vllm','0.33.0')"
            )
            enqueue(conn, "source")
        first, store, agent = start(pool, 24)
        mid = first.mechanism_registry.add_mechanism(
            Mechanism(
                ["tp->sm_utilization", f"sm_utilization->{TPS}"],
                {"x": ["tp"], "v": ["sm_utilization"]},
                "TP and utilization",
            )
        )
        if receipt:
            monkeypatch.setattr(first, "_submit_plan", Mock(return_value=[{"status": "accepted"}]))
        placed = first.run_tick(1)
        assert placed.error is None, placed.error
        assert bool(placed.deploy_acks) == receipt and not placed.evidence_rows
        if not receipt:
            assert placed.plan_exports and not first._deployment_ledger
        assert first.confidence_service.get_mechanism_alpha_beta(mid) == (1, 1)
        p = placed.validated_plan.target["source"][0]
        assert p.tensor_parallelism == 2
        # Only RM transport is simulated: Koi must already own the full placement.
        cluster.current_tick = 1
        cluster.logical_counter = rm.vector_clock["c"] = 2
        observe(rm, "source", RankPlanningView(p))

        def collect(*, end, **kw):
            v = {"sm_utilization": np.full(8, 0.6), "depth_req_q": np.full(8, 4.0)}
            y = {
                TPS: np.full(8, 900.0),
                "p99_ttft_ms": np.full(8, 40.0),
                "p99_tpot_ms": np.full(8, 5.0),
            }
            timestamps = {k: np.arange(8) + end.timestamp() - 10 for k in (*v, *y)}
            return {("source", p.rank_id): RankObservations(v=v, y=y, timestamps=timestamps)}

        monkeypatch.setattr(first.telemetry, "collect_telemetry", collect)
        if receipt:
            monkeypatch.setattr(first, "_submit_plan", Mock(return_value=None))
        observed = first.run_tick(2)
        assert observed.error is None, observed.error
        row = store.get_rows_for_job("source")[0]
        assert row.y_observed[TPS].compared and row.y_predicted[TPS] == 1000
        assert row.prediction_lineage["x_features"]["model_id"] == "model"
        posterior = first.confidence_service.get_mechanism_alpha_beta(mid)
        assert posterior != (1, 1)
        assert first.dro.get_residual_history(TPS).tolist() == [-100]
        agent.close()

        cluster.current_tick = 2
        cluster.logical_counter = rm.vector_clock["c"] = 3
        with pool.connection() as conn:
            conn.execute("UPDATE jobs SET status='finished' WHERE job_id='source'")
            enqueue(conn, "next")
        restarted, _, fresh = start(pool, 1)
        assert restarted.confidence_service.get_mechanism_alpha_beta(mid) == posterior
        assert restarted.dro.get_residual_history(TPS).tolist() == [-100]
        assert restarted.slow_loop.state.tick == 2
        result = restarted.run_tick(3)
        assert result.error is None, result.error
        plan = result.validated_plan
        assert plan.budget["misses"] == 1 and plan.target["next"][0].tensor_parallelism == 2
        choice = plan.score["choices"]["next"]
        assert plan.diagnostics["evidence"][choice][0] == {"key": row.key, "role": "perfdb_seed"}
        assert plan.score["challenge"][choice]["perfdb"]["ranks"][0]["rows"][0]["y"][TPS] == 900
        assert plan.action_for("next").predicted_y[TPS] == 1000
        assert (
            replay_trace(json.loads(json.dumps(fresh.trace.events, sort_keys=True)))["target"]
            == plan.target
        )
        fresh.close()
