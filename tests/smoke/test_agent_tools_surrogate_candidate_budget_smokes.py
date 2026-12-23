"""Forecast accounting, service credit and joint selection in one planner session."""

from dataclasses import replace

import pytest
from planner_fixtures import TARGET, PointPredictor, session_factory
from resource_fixtures import observe, rank, resource_map, snapshot
from src.agent.learning.slow_loop import SlowState
from src.agent.planning.evaluation import TPS
from src.agent.tools.agent_tools import ToolRegistry
from src.core.models import ActionType, RankPlanningView, deployment_ladder_identity

__all__ = ["session_factory"]


def draft(session, job="job", **spec):
    return session.propose(job, [{"target": TARGET, **spec}], "agent")[0]


def test_predictions_are_cached_by_scenario_without_recharging_the_decision(session_factory):
    predictor = PointPredictor()
    session = session_factory(snapshot(), predictor, budget=2)
    tools = ToolRegistry(session)
    first, second = draft(session), draft(session, tp=2)
    for scenario in ("mean", "peak"):
        result = tools.dispatch("predict_many", {"drafts": [first], "scenarios": [scenario]})
        assert result["cost"] == 1
    assert first not in session.solver.options
    result = tools.dispatch("score_ladders", {"drafts": [first, second]})
    assert result["cost"] == 0
    assert result["data"][first]["gain"] > 0
    assert result["data"][second]["error"] == "prediction budget"
    assert second not in session.solver.options
    tools.optimize_cluster()
    plan = session.decision()
    assert plan.action_for("job").type == ActionType.PLACE
    assert [call["scenario"] for call in predictor.calls] == ["mean", "peak"]
    assert plan.budget["hits"] == 1 and plan.budget["remaining"] == 0


def test_composite_cannot_consume_only_half_its_required_forecasts(session_factory):
    session = session_factory(snapshot(), budget=1)
    mixed, _ = session.propose(
        "job",
        [{"target": TARGET, "share": 0.4}, {"target": TARGET, "tp": 2, "share": 0.6}],
        "agent",
    )
    single = draft(session)
    results = session.evaluate([mixed, single])
    assert results[mixed]["error"] == "prediction budget"
    assert single in session.solver.menu["job"]
    assert mixed not in session.solver.menu["job"]
    assert session.pool.status()["misses"] == 1


def test_search_cannot_spend_finalist_reserve_even_through_joint_scoring(session_factory):
    session = session_factory(snapshot(), budget=5)
    tools = ToolRegistry(session)
    refs = [draft(session, max_chains=k) for k in range(1, 6)]
    reply = tools.score_cluster_plans([{"job": ref} for ref in refs])
    assert reply["failed_options"] == {refs[-1]: "prediction budget"}
    assert reply["scored"] == 4
    assert tools.inspect("budget")["search_remaining"] == 0
    assert tools.inspect("budget")["remaining"] == 1
    assert session.decision().budget["misses"] == 4


def test_identical_candidates_from_two_sources_share_score_and_forecast(session_factory):
    predictor = PointPredictor()
    session = session_factory(snapshot(), predictor)
    root = ToolRegistry(session)
    child = ToolRegistry(session, jobs=["job"])
    ref, _ = session.propose("job", [{"target": TARGET, "tp": 2}], "global")
    proposed = child.generate_variants(["job"], bundles=[{"job": [{"target": TARGET, "tp": 2}]}])
    assert proposed["duplicates"] == 1 and proposed["refs"] == [ref]
    assert child.dispatch("score_ladders", {"drafts": [ref]})["cost"] == 1
    assert root.dispatch("score_ladders", {"drafts": [ref]})["cost"] == 0
    assert session.solver.menu["job"] == [session.solver.base["job"], ref]
    assert set(root.inspect(ref)["items"][0]["sources"]) == {"global", "agent"}
    assert len(predictor.calls) == 1


def test_partial_batch_admission_charges_residual_work_and_ignores_online_targets(session_factory):
    snap = snapshot(
        {
            "job": {
                "kind": "batch",
                "total_token_budget": 1000 * 3600,
                "target_p99_ttft_ms": 1,
            }
        }
    )
    predictor = PointPredictor(400)
    session = session_factory(snap, predictor)
    ref = draft(session)
    session.evaluate([ref])
    session.optimize()
    action = session.decision().action_for("job")
    assert action.type == ActionType.PLACE
    assert action.target_tps == 1500
    assert action.served_fraction == pytest.approx(400 / 1500)
    assert action.unmet_tps == 1100
    assert action.service_class == "partial"
    assert action.queue_state == "not_applicable"
    assert action.target_p99_ttft_ms is None
    assert predictor.calls[0]["scenario"] == "mean"
    terms = session.solver.options[ref].terms
    assert terms["avoided_defer"] == pytest.approx(400 / 1500 * session.inputs.penalty("job"))
    assert terms["service"]["basis"] == "static_batch"
    assert terms["service"]["unmet_work_tps"] == 600
    assert terms["service"]["useful_tokens"] == 400 * 300


@pytest.mark.parametrize(
    "unsupported",
    [
        {"remaining_tokens": 90_000},
        {"remaining_seconds": 300},
        {"remaining_tokens": 90_000, "remaining_seconds": 300},
    ],
)
def test_unpublished_batch_progress_cannot_change_submitted_demand(session_factory, unsupported):
    job = {
        "kind": "batch",
        "total_token_budget": 360_000,
        "deadline_hrs": 1,
        "headroom_factor": 10,
        **unsupported,
    }
    session = session_factory(snapshot({"job": job}))
    ref = draft(session)
    session.evaluate([ref])
    service = session.solver.options[ref].terms["service"]
    assert service["basis"] == "static_batch"
    assert service["offered_tps"] == 100
    assert service["sizing_tps"] == 150


def test_point_capacity_is_distinct_from_latency_and_queue_guarantees(session_factory):
    snap = snapshot({"job": {"target_p99_ttft_ms": 10, "target_p99_tpot_ms": 10}})
    predictor = PointPredictor()
    session = session_factory(snap, predictor)
    ref = draft(session)
    session.evaluate([ref])
    action = session.solver.options[ref].action
    assert action.point_capacity_covers_target and action.served_fraction == 1
    assert not action.meets_target and not action.base_latency_within_target
    assert not action.queue_slo_verified
    assert action.admitted_tps is None
    assert predictor.calls[0]["method"] == ("AIC_Direct",)
    assert [call["scenario"] for call in predictor.calls] == ["peak"]


@pytest.mark.parametrize(
    "mode,expected", [("off", ActionType.DEFER), ("advisory", ActionType.PLACE)]
)
def test_unstable_queue_only_uses_idle_capacity_when_allowed(session_factory, mode, expected):
    snap = snapshot({"job": {"request_arrival_rate": 20.0}})
    session = session_factory(snap, admission=mode)
    ref = draft(session)
    session.evaluate([ref])
    session.optimize()
    candidate = session.solver.options[ref].action
    assert candidate.queue_state == "unstable"
    assert candidate.service_class == "idle_capacity_fallback"
    assert candidate.admitted_tps is None
    assert session.decision().action_for("job").type == expected


def test_idle_capacity_fallback_cannot_displace_real_service(session_factory):
    snap = snapshot(
        {"overloaded": {"priority_class": "HIGH", "request_arrival_rate": 20}, "small": {}},
        rm=resource_map(width=1, count=1),
    )
    session = session_factory(snap, admission="advisory")
    session.evaluate([draft(session, "overloaded"), draft(session, "small")])
    session.optimize()
    plan = session.decision()
    assert plan.action_for("overloaded").type == ActionType.DEFER
    assert plan.action_for("small").type == ActionType.PLACE


def test_priority_uses_workload_class_and_orchestrator_failure_streak(session_factory):
    snap = snapshot(
        {
            "z": {"recent_failures": "N/A"},
            "a": {},
            "batch": {"kind": "batch"},
            "high": {"priority_class": "HIGH"},
            "urgent": {"priority_class": "HIGH", "recent_failures": 2},
        }
    )
    tools = ToolRegistry(session_factory(snap))
    jobs = tools.inspect("jobs")["items"]
    assert [j["job_id"] for j in jobs] == ["urgent", "high", "a", "z", "batch"]
    assert jobs[2]["priority_score"] == jobs[3]["priority_score"]


def test_unpublished_priority_hints_cannot_jump_the_queue(session_factory):
    hints = {"user_priority": 5, "deadline_pressure": 1, "queue_age_ticks": 10, "slo_margin": -1}
    session = session_factory(snapshot({"standard": {}, "hinted": hints}))
    assert session.inputs.penalty("hinted") == session.inputs.penalty("standard")


@pytest.mark.parametrize(
    "job",
    [
        {"deployment_status": "deployment_pending"},
        {"deployment_status": "deployment_not_materialized", "deployment_retry_allowed": False},
        {"health": {"status": "unknown"}},
        {"health": {"status": "healthy", "last_swap_tick": 1}},
        {"health": {"status": "critical", "rehabilitation_eligible": False}},
    ],
)
def test_ineligible_active_jobs_do_not_spend_search_budget(session_factory, job):
    rm = resource_map()
    observe(rm, "job", rank(rank_id="old"))
    session = session_factory(snapshot({"job": job}, rm=rm))
    session.advance(["job"], 5)
    assert session.decision().action_for("job").type == ActionType.KEEP
    assert session.pool.status()["misses"] == 0


def test_retry_backoff_filters_the_attempted_shape_but_allows_an_alternative(session_factory):
    snap = snapshot()
    first = session_factory(snap)
    failed = first.drafts[draft(first)].placements
    identity = deployment_ladder_identity([RankPlanningView(p) for p in failed])
    snap.job_intents["job"].job.update(
        deployment_status="deployment_not_materialized",
        deployment_retry_allowed=True,
        attempted_deployment_identities=[identity],
    )
    retry = session_factory(replace(snap, tick=2))
    same, alternate = draft(retry), draft(retry, tp=2)
    retry.evaluate([same, alternate])
    assert any("cannot retry" in v for v in retry.solver.options[same].change.violations)
    retry.optimize()
    assert retry.solver.incumbent.choices == {"job": alternate}


def test_observed_dead_shapes_are_excluded_across_replica_counts(session_factory):
    snap = snapshot({"job": {"observed_dead_shapes": [{"gpu_type": "H100", "tp": 1, "pp": 1}]}})
    session = session_factory(snap)
    tools = ToolRegistry(session)
    result = tools.generate_variants(
        ["job"], domains={"tp": [1, 2], "pp": [1], "max_chains": [1, 2]}
    )
    assert len(result["refs"]) == 2
    assert all(session.drafts[r].placements[0].tensor_parallelism == 2 for r in result["refs"])
    assert sum(result["rejects"].values()) == 2
    assert session.pool.status()["misses"] == 0


def test_joint_swap_budget_prioritizes_gain_over_loaded_keep_baseline(session_factory):
    rm = resource_map()
    jobs = {}
    for jid, rate in (("low", 100), ("high", 10)):
        observe(rm, jid, rank(rank_id="old"))
        jobs[jid] = {"health": {"status": "healthy", "observed": {TPS: rate, "depth_req_q": 1}}}
    session = session_factory(
        snapshot(jobs, rm=rm), settings=SlowState(tick=1, w_t={TPS: 1}, beta_t=0, B_t=1)
    )
    options = {
        jid: session.propose(jid, [{"retain": "old", "max_chains": 2}], "local")[0] for jid in jobs
    }
    session.evaluate(options.values())
    assert any("swap budget" in v for v in session.solver.verify(options).violations)
    session.optimize()
    plan = session.decision()
    assert plan.action_for("low").type == ActionType.KEEP
    assert plan.action_for("high").type == ActionType.SWAP
    assert plan.action_for("high").swap_gain_over_keep > 0
