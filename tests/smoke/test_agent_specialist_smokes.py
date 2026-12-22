"""Specialists can propose scoped geometries; the host owns plan materialization."""

import pytest
from planner_fixtures import TARGET, session_factory
from resource_fixtures import rank, snapshot
from src.agent.tools.agent_tools import ToolRegistry
from src.core.models import Plan, PlanAction, RankPlanningView

__all__ = ["session_factory"]


def test_specialist_only_sees_and_edits_its_assigned_jobs(session_factory):
    session = session_factory(snapshot({"mine": {}, "other": {}}))
    root = ToolRegistry(session)
    child = ToolRegistry(session, jobs=["mine"])
    other, _ = session.propose("other", [{"target": TARGET}], "global")
    assert [j["job_id"] for j in child.inspect("jobs")["items"]] == ["mine"]
    assert set(child.inspect("policy")["priorities"]) == {"mine"}
    assert child.inspect("drafts")["items"] == []
    assert child.inspect("best")["choices"] == {"mine": session.solver.base["mine"]}
    for name, args in (
        ("inspect", {"subject": other}),
        ("score_ladders", {"drafts": [other]}),
        ("generate_variants", {"jobs": ["other"]}),
        ("optimize_cluster", {"force": {"other": other}}),
        ("investigate", {"question": "delegate again", "jobs": ["mine"]}),
        ("finish", {}),
    ):
        assert child.dispatch(name, args)["status"] == "error"
    assert root.inspect("budget")["misses"] == 0
    assert not root.finished


@pytest.mark.parametrize(
    "invalid",
    [
        {"target": ["c", "default"]},
        {"tp": 0},
        {"ep": 2},
        {"mechanism_id": "made-up"},
        {"predicted_y": {"throughput_token_per_sec": 100000}},
        {"sigma": 100},
        {"engine": "missing"},
        {"rank_id": "made-up"},
    ],
)
def test_rejected_specialist_bundle_is_atomic_and_costs_no_forecasts(session_factory, invalid):
    session = session_factory(snapshot({"a": {}, "b": {}}))
    child = ToolRegistry(session, jobs=["a", "b"])
    proposal = {"a": [{"target": TARGET}], "b": [{"target": TARGET, **invalid}]}
    result = child.dispatch("generate_variants", {"jobs": ["a", "b"], "bundles": [proposal]})
    assert result["status"] == "error" and result["cost"] == 0
    assert not session.drafts
    assert session.solver.incumbent == session.solver.baseline


def test_specialist_ranks_receive_catalog_settings_and_independent_rationales(session_factory):
    session = session_factory(snapshot())
    child = ToolRegistry(session, jobs=["job"])
    proposal = [{"target": TARGET, "tp": tp, "share": 0.5} for tp in (1, 2)]
    refs = child.generate_variants(["job"], bundles=[{"job": proposal}])["refs"]
    child.score_ladders(refs)
    child.optimize_cluster()
    action = session.decision().action_for("job")
    assert len(action.ladder) == 2
    assert {r.placement.tensor_parallelism for r in action.ladder} == {1, 2}
    assert len({r.planning.rationale for r in action.ladder}) == 2
    for entry in action.ladder:
        assert entry.placement.max_num_seq == 128
        assert entry.placement.max_num_batched_tokens == 2048
        assert entry.placement.block_size == 16
        assert entry.placement.gpu_mem_util == 0.9
        assert entry.planning.mechanism_id in session.inputs.mechanism_registry.mechanism_table
        assert entry.planning.rationale != action.rationale


def test_placement_owns_named_launch_settings():
    launch = {"max_num_seq": 1, "max_num_batched_tokens": 2, "block_size": 3}
    explicit = RankPlanningView.from_dict(rank(**launch).to_dict())
    assert explicit.placement.max_num_seq == 1
    assert explicit.placement.max_num_batched_tokens == 2
    assert explicit.placement.block_size == 3
    with pytest.raises(ValueError):
        RankPlanningView.from_dict({"aggregate": {"tp": 1, **launch}})


def test_plan_action_and_rank_rationales_are_independent_and_round_trip():
    raw = {
        "job_id": "job",
        "type": "place",
        "rationale": "Action rationale.",
        "ladder": [
            rank(planning={"rationale": "Rank-specific rationale."}).to_dict(),
            rank().to_dict(),
        ],
    }
    plan = Plan.from_raw({"tick_rationale": "Plan rationale.", "actions": [raw]}, tick=1)
    assert plan.tick_rationale == "Plan rationale."
    action = plan.actions[0]
    for item in (action, PlanAction.from_dict(action.to_dict())):
        assert not hasattr(item, "user_id")
        assert "user_id" not in item.to_dict()
        assert item.rationale == "Action rationale."
        assert [r.planning.rationale for r in item.ladder] == ["Rank-specific rationale.", None]
        for entry in item.ladder:
            assert "rationale" not in entry.placement.to_dict()
            restored = RankPlanningView.from_dict(entry.to_dict())
            assert restored.planning.rationale == entry.planning.rationale
