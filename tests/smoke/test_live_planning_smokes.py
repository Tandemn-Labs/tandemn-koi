import pytest
from planner_fixtures import TARGET, PointPredictor, session_factory
from resource_fixtures import observe, rank, resource_map, snapshot
from src.agent.planning.transitions import TransitionLimits, TransitionModel
from src.agent.tools.agent_tools import ToolRegistry
from src.core.models import Plan, PlanAction, RankPlanningView, target_key
from src.deployment_x import assemble_deployment_x, build_deployment_x
from src.system.infra.resource_map import ResourceMapManager
from src.validation import Validator

__all__ = ["session_factory"]


def action(job, proposed, kind="place", **values):
    return {"job_id": job, "type": kind, "ladder": [proposed.to_dict()], **values}


def test_planning_uses_views_and_only_tool_outputs_are_serialized(session_factory):
    rm = resource_map()
    observe(rm, "busy", rank(tp=2, maximum=3, rank_id="r1"), chains=1)
    snap = snapshot(
        {
            "busy": {},
            "waiting": {},
            "pending": {"status": "pending"},
            "finished": {"status": "finished"},
        },
        rm=rm,
    )
    view = snap.get_job_detail("busy")
    assert snap.get_canonical_job_states() == {
        "busy": "running",
        "waiting": "waiting",
        "pending": "running",
    }
    assert ResourceMapManager.build_keep_all_plan(snap) == {
        "busy": {"type": "keep"},
        "waiting": {"type": "defer"},
        "pending": {"type": "keep"},
    }
    assert snap.active_jobs() == [view, snap.get_job_detail("pending")]
    assert snap.active_jobs()[0] is view
    assert view.active_ranks()[0] is view.ranks["r1"]
    assert [entry.job["job_id"] for entry in snap.pending_jobs()] == ["waiting"]
    session = session_factory(snap)
    jobs = ToolRegistry(session).dispatch("inspect", {"subject": "jobs"})["data"]["items"]
    assert {row["job_id"] for row in jobs} == {"busy", "pending", "waiting"}
    serialized = next(row for row in jobs if row["job_id"] == "busy")
    assert serialized["current"][0]["max_chains"] == 3
    serialized["model_id"] = "changed"
    serialized["current"][0]["max_chains"] = 100
    serialized["options"].clear()
    frozen = session.snapshot.get_job_detail("busy")
    assert frozen.job["model_id"] == "model"
    assert frozen.ranks["r1"].placement.max_chains == 3
    assert len(frozen.ranks["r1"].resource_state.chains) == 1
    assert session.solver.menu["busy"] == [session.solver.base["busy"]]
    assert view.job["model_id"] == "model"
    assert view.ranks["r1"].placement.max_chains == 3


def test_maximum_commitment_shared_nodes_swaps_and_global_jobs():
    rm = resource_map(clusters=("c", "d"))
    observe(rm, "busy", rank(tp=2, maximum=5, rank_id="busy-c"))
    observe(rm, "busy", rank(cluster="d", tp=4, maximum=2, rank_id="busy-d"))
    snap = snapshot({"busy": {}, "new": {}}, rm=rm)
    manager = ResourceMapManager()
    key = target_key(("c", "default", "gpu"))
    before = manager.simulate_plan_resources({"actions": []}, snap)
    assert before.remaining[key] == [0, 6]
    assert not manager.simulate_plan_resources(
        {"actions": [action("new", rank(tp=8))]}, snap
    ).feasible
    assert manager.simulate_plan_resources(
        {"actions": [action("new", rank(tp=2, maximum=3))]}, snap
    ).feasible
    swapped = manager.simulate_plan_resources(
        {"actions": [action("busy", rank(tp=8, maximum=2), "swap")]}, snap
    )
    assert swapped.feasible
    assert swapped.remaining[key] == [0, 0]
    assert swapped.remaining[target_key(("d", "default", "gpu"))] == [8, 8]
    assert manager.simulate_job_finish("busy", snap).remaining[key] == [8, 8]
    assert manager.simulate_plan_resources({"actions": []}, snap) == before


def test_fragmentation_largest_first_and_atomic_rejection():
    rm = resource_map()
    node = rm.cluster_resource_maps[0].capacity_pools[0].node_types[0]
    for jid in ("a", "b"):
        node.in_use.add().allocations.add(job_id=jid, accelerator_count=4)
    snap = snapshot({"job": {}}, rm=rm)
    manager = ResourceMapManager()
    bad = manager.simulate_plan_resources({"actions": [action("job", rank(tp=8))]}, snap)
    assert not bad.feasible
    assert bad.violations[0]["code"] == "pod_no_fit"
    assert bad.violations[0]["free_per_node"] == [4, 4]
    assert manager.simulate_plan_resources({"actions": [action("job", rank(tp=8))]}, snap) == bad
    assert manager.simulate_plan_resources(
        {"actions": [action("job", rank(tp=4, pp=2))]}, snap
    ).feasible
    assert manager.simulate_plan_resources(
        {"actions": {"job": action("job", rank(tp=4, pp=2))}}, snap
    ).feasible
    too_wide = manager.simulate_plan_resources({"actions": [action("job", rank(tp=16))]}, snap)
    assert not too_wide.feasible
    assert too_wide.violations[0]["code"] == "invalid_placement"
    ranks = [rank(tp=2).to_dict(), rank(tp=4).to_dict(), rank(tp=2).to_dict()]
    assert manager.simulate_plan_resources(
        {"actions": [{"job_id": "job", "type": "place", "ladder": ranks}]}, snap
    ).feasible


def test_prediction_uses_placement_and_frozen_facts_without_double_dp():
    snap = snapshot()
    proposed = rank(tp=2, pp=2, maximum=3)
    x = build_deployment_x(
        assemble_deployment_x(snapshot=snap, job_id="job", placement=proposed.placement)
    )
    assert (x["gpu_count"], x["dp"], x["tp"], x["pp"]) == (4, 3, 2, 2)
    assert (x["cloud"], x["region"], x["gpu_type"], x["instance_type"]) == (
        "aws",
        "r",
        "H100",
        "p5",
    )
    assert x["price_per_hour"] == 2


def test_steady_state_swap_can_fit_without_room_for_overlap():
    rm = resource_map(count=1)
    observe(rm, "job", rank(tp=4, maximum=2, rank_id="old"))
    snap = snapshot({"job": {}}, rm=rm)
    manager = ResourceMapManager()
    replacement = PlanAction.from_dict(action("job", rank(tp=2, pp=2, maximum=2), "swap"))
    assert Validator(resource_map=manager).val_plan(Plan(1, [replacement]), snap).feasible
    model = TransitionModel(snap, TransitionLimits())
    assert sum(model.free[target_key(rank().placement)]) == 0
    _, errors = model.verify([model.change(replacement)])
    assert any("overlap" in error for error in errors)


def test_joint_selection_preserves_scores_but_checks_pod_geometry(session_factory):
    rm = resource_map(count=3)
    node = rm.cluster_resource_maps[0].capacity_pools[0].node_types[0]
    for _ in range(2):
        node.in_use.add().allocations.add(job_id="occupied", accelerator_count=4)
    node.in_use.add().allocations.add(job_id="occupied", accelerator_count=8)
    snap = snapshot({"a": {}, "b": {}}, rm=rm)
    session = session_factory(snap)
    refs = [
        session.propose(jid, [{"target": TARGET, "tp": tp}], "agent")[0]
        for jid, tp in (("a", 8), ("a", 4), ("b", 4))
    ]
    assert refs[0] in session.blocked
    session.evaluate(refs)
    session.optimize()
    assert session.solver.incumbent.choices == {"a": refs[1], "b": refs[2]}


@pytest.mark.parametrize("tp,maximum", [(8, 2), (1, 10**30), (1, 0)])
def test_sizing_rejects_physical_failure_before_surrogate(session_factory, tp, maximum):
    predictor = PointPredictor()
    session = session_factory(snapshot(rm=resource_map(count=1)), predictor)
    with pytest.raises(ValueError):
        session.propose("job", [{"target": TARGET, "tp": tp, "max_chains": maximum}], "agent")
    assert not predictor.calls


def test_placement_materializes_and_generates_with_live_targets(session_factory):
    snap = snapshot()
    session = session_factory(snap)
    tools = ToolRegistry(session)
    refs = tools.generate_variants(["job"], bundles=[{"job": [{"target": TARGET, "tp": 2}]}])
    tools.score_ladders(refs["refs"])
    tools.optimize_cluster()
    plan = session.decision()
    assert plan.target["job"][0].tensor_parallelism == 2
    assert plan.target["job"][0].max_num_seq == 128
    assert session.validator.val_plan(plan, snap).feasible


def test_joint_swaps_do_not_spend_another_jobs_release():
    rm = resource_map(clusters=("c", "d"), count=1)
    observe(rm, "busy", rank(tp=8, rank_id="old"))
    snap = snapshot({"busy": {}, "new": {}}, rm=rm)
    candidates = [
        action("busy", rank(cluster="d", tp=8, rank_id="replacement"), "swap"),
        action("new", rank(tp=8, rank_id="new")),
    ]
    assert ResourceMapManager().simulate_plan_resources({"actions": candidates}, snap).feasible
    model = TransitionModel(snap, TransitionLimits())
    _, errors = model.verify(model.change(PlanAction.from_dict(c)) for c in candidates)
    assert any("unconfirmed releases" in error for error in errors)


@pytest.mark.parametrize(
    "raw",
    [
        [None],
        {"actions": [1]},
        {
            "actions": [
                {
                    "job_id": "job",
                    "type": "place",
                    "ladder": [{"role": "aggregate", "placement": {}}],
                }
            ]
        },
    ],
)
def test_malformed_proposal_returns_structured_failure(raw):
    snap = snapshot()
    result = ResourceMapManager().simulate_plan_resources(raw, snap)
    assert not result.feasible
    assert result.violations[0]["code"] == "invalid_plan"
    assert not Validator().val_plan(raw, snap).feasible


@pytest.mark.parametrize(
    "config",
    [
        {"pd_enabled": True},
        {"prefill_worker_count": 1},
        {"decode_worker_count": 1},
        {"ep": 2},
        {"cp": 2},
        {"sp": 2},
    ],
)
def test_rank_rejects_runtime_layouts_outside_tp_pp(config):
    with pytest.raises((TypeError, ValueError)):
        RankPlanningView.from_dict({"placement": {**rank().placement.to_dict(), **config}})
