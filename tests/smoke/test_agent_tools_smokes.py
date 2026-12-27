"""Smoke tests for the planner's public tools against a frozen tick."""

from unittest.mock import Mock

import pytest
from planner_fixtures import TARGET, PointPredictor, session_factory
from resource_fixtures import resource_map, snapshot
from src.agent.core.mechanism_registry import MechanismRegistry
from src.agent.planning.evaluation import TPS
from src.agent.tools.agent_tools import ToolRegistry
from src.core.models import Mechanism, target_key
from src.system.infra.resource_map import ResourceMapManager

__all__ = ["session_factory"]


def test_prediction_uses_snapshot_allocation_price_hardware_and_catalog(session_factory):
    rm = resource_map(count=3)
    node = rm.cluster_resource_maps[0].capacity_pools[0].node_types[0]
    node.price_per_node_hour = "55.04"
    snap = snapshot(rm=rm)
    snap.model_catalogs["model"]["model_params_b"] = 70
    predictor = PointPredictor()
    session = session_factory(snap, predictor)
    node.price_per_node_hour = "0"
    snap.model_catalogs["model"]["model_params_b"] = 1
    tools = ToolRegistry(session)
    refs = tools.generate_variants(["job"], bundles=[{"job": [{"target": TARGET, "tp": 8}]}])
    tools.score_ladders(refs["refs"])
    tools.optimize_cluster()
    config = predictor.calls[0]["job_config"]
    assert config["price_per_hour"] == 55.04
    assert config["gpu_type"] == "H100"
    assert config["gpu_mem_gb"] == 80
    assert config["model_params_b"] == 70
    key = target_key(tuple(TARGET))
    assert session.transitions.resources[key]["price_per_node_hour"] == "55.04"
    simulation = ResourceMapManager().simulate_plan_resources(session.decision(), session.snapshot)
    assert simulation.feasible
    assert sum(simulation.remaining[key]) == 16
    assert sum(session.transitions.free[key]) == 24


def test_resource_and_budget_views_expire_with_their_session(session_factory):
    old = session_factory(snapshot(tick=1), budget=10)
    tools = ToolRegistry(old)
    ref, _ = old.propose("job", [{"target": TARGET}], "agent")
    tools.predict_many([ref])
    old.pool.close()
    current = ToolRegistry(session_factory(snapshot(tick=2, rm=resource_map(count=1)), budget=5))
    assert tools.dispatch("inspect", {"subject": "resources"})["status"] == "error"
    assert current.dispatch("predict_many", {"drafts": [ref]})["status"] == "error"
    assert current.inspect("resources")["items"][0]["free"] == 8
    assert current.inspect("budget")["remaining"] == 5


@pytest.mark.parametrize("condition", ["tp", "dp"])
def test_scope_matches_concrete_rank_geometry_before_binding(session_factory, condition):
    registry = MechanismRegistry()
    mid = registry.add_mechanism(
        Mechanism(
            edge_ids=["a", "b"],
            scope={
                "x": ["tp"],
                "v": ["sm"],
                "workload_type": "online",
                "conditions": [{"feature": condition, "op": ">", "value": 1}],
            },
            narrative="Parallelism affects utilization.",
        )
    )
    session = session_factory(snapshot(), registry=registry)
    tools = ToolRegistry(session)
    field = "max_chains" if condition == "dp" else "tp"
    invalid, valid = [
        session.propose("job", [{"target": TARGET, field: n}], "agent")[0] for n in (1, 2)
    ]
    assert tools.query_mechanisms("job", invalid, outcome=TPS)["matches"] == [[]]
    report = tools.query_mechanisms("job", valid, outcome=TPS)
    match = report["matches"][0][0]
    assert match["mechanism_id"] == mid
    assert match["conditions"][0]["actual"] == 2
    assert match["beta"] == [1, 1]
    assert {edge["src"] for edge in report["edges"]} == {"tp", "sm"}
    scores = tools.score_ladders([invalid, valid])
    assert "no registered applicable mechanism" in scores[invalid]["error"]
    assert invalid not in session.solver.menu["job"]
    assert session.solver.options[valid].action.ladder[0].planning.mechanism_id == mid


def test_memory_no_fit_is_rejected_before_forecasting_but_sharding_can_fit(session_factory):
    snap = snapshot()
    snap.model_catalogs["model"]["model_params_b"] = 70
    predictor = PointPredictor()
    tools = ToolRegistry(session_factory(snap, predictor))
    drafts = tools.generate_variants(["job"], domains={"tp": [1, 4], "pp": [1], "max_chains": [1]})
    assert any("physical GPU memory" in reason for reason in drafts["rejects"])
    assert len(drafts["refs"]) == 1
    tools.predict_many(drafts["refs"])
    assert [call["job_config"]["tp"] for call in predictor.calls] == [4]


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {TPS: 0},
        {TPS: -1},
        {TPS: float("inf")},
        {TPS: float("nan")},
        {TPS: True},
        {TPS: 100},  # Declared latency target without a matching forecast.
        {TPS: 100, "p99_ttft_ms": -1},
    ],
)
def test_incomplete_or_unusable_prediction_never_certifies_service(session_factory, bad):
    predictor = PointPredictor()
    predictor.compose_prediction_with_trace = Mock(return_value=(bad, {}, {}))
    session = session_factory(snapshot({"job": {"target_p99_ttft_ms": 100}}), predictor)
    ref, _ = session.propose("job", [{"target": TARGET}], "agent")
    result = ToolRegistry(session).score_ladders([ref])
    assert "error" in result[ref]
    assert ref not in session.solver.options
    assert "job" in session.decision().deferred


def test_surrogate_error_is_diagnostic_and_cached_without_consuming_a_second_call(session_factory):
    predictor = PointPredictor()
    predictor.compose_prediction_with_trace = Mock(side_effect=RuntimeError("engine unavailable"))
    session = session_factory(snapshot(), predictor)
    tools = ToolRegistry(session)
    ref, _ = session.propose("job", [{"target": TARGET}], "agent")
    for name, cost in (("predict_many", 1), ("score_ladders", 0)):
        response = tools.dispatch(name, {"drafts": [ref]})
        assert response["cost"] == cost
        assert "engine unavailable" in response["data"][ref]["error"]
    predictor.compose_prediction_with_trace.assert_called_once()
    assert "engine unavailable" in tools.inspect(ref)["items"][0]["error"]
    assert ref not in session.solver.options


def test_prediction_requires_captured_drafts_and_ignores_untrusted_scores(session_factory):
    session = session_factory(snapshot())
    tools = ToolRegistry(session)
    ref, _ = session.propose("job", [{"target": TARGET}], "agent")
    for name, args in (
        ("predict_many", {"drafts": [{"tp": 2, "model_id": "arbitrary"}]}),
        ("score_ladders", {"drafts": [ref], "sigma": 1000}),
        ("score_ladders", {"drafts": [ref], "fidelity": "capacity"}),
        ("score_cluster_plans", {"assignments": [{"job": "unknown"}]}),
        ("admit_hypotheses", {}),
        ("decision", {}),
    ):
        response = tools.dispatch(name, args)
        assert response["status"] == "error"
        assert response["cost"] == 0
    assert session.solver.incumbent == session.solver.baseline


def test_raw_rank_predictions_and_decision_estimates_survive_final_selection(session_factory):
    predictor = PointPredictor()
    session = session_factory(snapshot(), predictor)
    tools = ToolRegistry(session)
    ref, _ = session.propose("job", [{"target": TARGET, "max_chains": 2}], "agent")
    forecast = tools.dispatch("predict_many", {"drafts": [ref]})
    forecast["data"][ref]["rank_y"][0][TPS] = -1
    tools.score_ladders([ref])
    tools.optimize_cluster()
    decision = session.decision()
    action = decision.action_for("job")
    metadata = action.ladder[0].planning
    assert action.predicted_y[TPS] == 1000
    assert metadata.predicted_y[TPS] == 990
    assert metadata.prediction_lineage["decision_y"][TPS] == 1000
    assert metadata.prediction_lineage["operating_chains"] == 2
    assert metadata.prediction_lineage["evidence_baseline"] == "pre_calibration"
    assert len(predictor.calls) == decision.budget["misses"] == 1
