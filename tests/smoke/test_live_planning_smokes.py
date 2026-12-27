from dataclasses import replace

import pytest
from planner_fixtures import TARGET, PointPredictor, session_factory
from resource_fixtures import observe, rank, resource_map, snapshot
from src.agent.planning.scoring import TPS
from src.agent.planning.transitions import TransitionLimits, TransitionModel
from src.agent.tools.agent_tools import ToolRegistry
from src.core.models import ActionType, Plan, PlanAction, RankPlanningView, target_key
from src.deployment_x import assemble_deployment_x, build_deployment_x
from src.system.infra.resource_map import ResourceMapManager
from src.validation import Validator
from tandemn.resourcemap.v1alpha1 import resource_map_pb2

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
        "pending": "waiting",
    }
    assert ResourceMapManager.build_keep_all_plan(snap) == {
        "busy": {"type": "keep"},
        "waiting": {"type": "defer"},
        "pending": {"type": "defer"},
    }
    assert snap.active_jobs() == [view]
    assert snap.active_jobs()[0] is view
    assert view.active_ranks()[0] is view.ranks["r1"]
    assert [entry.job["job_id"] for entry in snap.pending_jobs()] == ["waiting", "pending"]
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
    assert manager.check_resource_feasibility([action("job", rank(tp=8))], snap) == bad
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


@pytest.mark.parametrize(
    "ready,offered,peak,retained,exposure",
    [
        (10, 700, 700, 8, 0),
        (10, 850, 850, 8, 50 / 850),
        (10, 950, 950, 8, 150 / 950),
        (10, 1000, 1000, 5, 0.5),
        (10, 700, 700, 0, 1),
        (8, 1000, 1000, 8, 0),
        (10, 700, 900, 8, 100 / 900),
    ],
)
def test_swap_exposure_tracks_incremental_service_in_solve_and_batch(
    session_factory, ready, offered, peak, retained, exposure
):
    rm = resource_map(count=4)
    observe(rm, "job", rank(rank_id="old", maximum=10), chains=ready, bound=ready)
    job = {"request_arrival_rate": offered / 100, "peak_to_mean_ratio": peak / offered}
    snap = snapshot({"job": job}, rm=rm)
    snap.job_intents["job"].ranks["old"].planning.predicted_y = {TPS: 1000}
    session = session_factory(snap, PointPredictor(2000))
    # A single retained rank can use all its ready chains without cross-rank failover.
    edit = {"retain": "old", "max_chains": retained} if retained else {"target": TARGET, "tp": 2}
    ref, _ = session.propose("job", [edit], "agent")
    transition = session.evaluate([ref])[ref]["transition"]
    assert transition["protected_tps"] == pytest.approx(peak)
    assert transition["headroom_tps"] == pytest.approx(max(0, retained * 100 - peak))
    assert transition["exposure"] == pytest.approx(exposure)
    choices = {"job": ref}
    plan = session.solver.verify(choices)
    for group in ('job:["online","job"]', 'service:["online","STANDARD"]', 'domain:["online","c"]'):
        assert plan.exposure.get(group, 0) == pytest.approx(exposure)
    eligible = exposure <= 0.1
    assert (not plan.violations) == eligible
    assert bool(session.optimize(force=choices)["plans"]) == eligible
    batch, _ = session.solver.score_batch([choices], None, session.search_deadline)
    assert any(not row.violations for row in batch) == eligible


def test_successful_transfer_does_not_dilute_another_domains_local_loss():
    rm = resource_map(clusters=("east", "west"))
    observe(rm, "job", rank(cluster="east", rank_id="local", maximum=2), chains=2, bound=2)
    for rid in ("send", "receive"):
        observe(rm, "job", rank(cluster="west", rank_id=rid))
    snap = snapshot({"job": {"request_arrival_rate": 10}}, rm=rm)
    ladder = []
    for rid, share, new_share, capacity in (
        ("local", 0.2, 0.2, 200),
        ("send", 0.4, 0.3, 400),
        ("receive", 0.4, 0.5, 500),
    ):
        old = snap.job_intents["job"].ranks[rid]
        old.placement = replace(old.placement, rank_traffic_share=share)
        old.planning.predicted_y = {TPS: capacity}
        placement = replace(old.placement, rank_traffic_share=new_share, max_chains=1)
        ladder.append(RankPlanningView(placement))
    model = TransitionModel(snap, TransitionLimits())
    change = model.change(PlanAction("job", ActionType.SWAP, ladder))
    exposure, errors = model.verify([change])
    assert exposure['job:["online","job"]'] == pytest.approx(0.1)
    assert exposure['domain:["online","east"]'] == pytest.approx(0.5)
    assert 'domain:["online","west"]' not in exposure
    assert errors and all("east" in e for e in errors)


def test_full_node_swap_fits_but_still_needs_service_exposure_approval():
    rm = resource_map(count=1)
    observe(rm, "job", rank(tp=4, maximum=2, rank_id="old"))
    snap = snapshot({"job": {}}, rm=rm)
    manager = ResourceMapManager()
    replacement = PlanAction.from_dict(action("job", rank(tp=2, pp=2, maximum=2), "swap"))
    plan = Plan(1, [replacement])
    assert Validator(resource_map=manager).val_plan(plan, snap).feasible
    result = manager.check_resource_feasibility(plan, snap)
    assert result.feasible and result.remaining[target_key(tuple(TARGET))] == [0]
    snap.job_intents["job"].ranks["old"].planning.predicted_y = {"throughput_token_per_sec": 500}
    model = TransitionModel(snap, TransitionLimits())
    assert sum(model.free[target_key(rank().placement)]) == 0
    exposure, errors = model.verify([model.change(replacement)])
    assert exposure['job:["online","job"]'] == 1
    assert any("exposure" in error for error in errors)
    relaxed = TransitionModel(snap, TransitionLimits(job=1, service=1, domain=1))
    _, errors = relaxed.verify([relaxed.change(replacement)])
    assert any("remove all ready online chains" in error for error in errors)


def test_search_can_replace_a_failed_execution_on_a_full_node(session_factory):
    rm = resource_map(count=1)
    observe(rm, "job", rank(tp=8, rank_id="old"), phase=resource_map_pb2.WORKLOAD_PHASE_FAILED)
    snap = snapshot(rm=rm)
    view = snap.job_intents["job"]
    view.job["status"] = "failed"
    view.replacement_reason_by_rank["old"] = "rank_failed"
    session = session_factory(snap)
    ref, _ = session.propose("job", [{"target": TARGET, "tp": 4, "pp": 2}], "global")
    assert ref not in session.blocked
    session.evaluate([ref])
    assert session.optimize(force={"job": ref})["plans"]
    assert session.solver.options[ref].terms["disruption_penalty"] == 0
    assert session.transitions.free[target_key(tuple(TARGET))] == [0]


@pytest.mark.parametrize("observed,stored,free", [(1, 3, [4, 8]), (3, 1, [0, 4])])
def test_swap_charges_growth_above_the_reported_maximum(observed, stored, free):
    rm = resource_map()
    observe(rm, "job", rank(tp=2, pp=2, maximum=observed, rank_id="r"))
    snap = snapshot(rm=rm)
    current = snap.job_intents["job"].ranks["r"]
    current.placement = replace(current.placement, max_chains=stored)
    key = target_key(current.placement)
    manager = ResourceMapManager()
    before = manager.simulate_plan_resources({}, snap)
    assert before.remaining[key] == free
    assert snap.resources_summary()[key]["free_per_node"] == free

    growth = action("job", rank(tp=2, pp=2, maximum=4, rank_id="r"), "swap")
    model = TransitionModel(snap, TransitionLimits(), manager)
    assert model.change(PlanAction.from_dict(growth)).pods == {key: [2] * (sum(free) // 2)}
    result = manager.check_resource_feasibility([growth], snap)
    assert result.feasible and result.remaining[key] == [0, 0]
    assert manager.simulate_plan_resources({}, snap) == before


def test_starting_rank_and_an_already_bound_stage_share_one_commitment():
    rm = resource_map(count=1)
    pending = rank(tp=2, pp=2, maximum=2, rank_id="r")
    observe(rm, "pending", pending, phase=resource_map_pb2.WORKLOAD_PHASE_STARTING)
    node = rm.cluster_resource_maps[0].capacity_pools[0].node_types[0]
    del node.in_use[0].allocations[1]
    snap = snapshot({"pending": {}, "new": {}}, rm=rm)
    manager = ResourceMapManager()
    held = manager.simulate_plan_resources({}, snap)
    assert held.feasible and held.remaining[target_key(pending.placement)] == [0]
    blocked = manager.check_resource_feasibility([action("new", rank())], snap)
    assert not blocked.feasible
    assert blocked.violations[0]["job_id"] == "new"
    plan = [{"job_id": "pending", "type": "keep"}, action("new", rank())]
    assert "C5" in Validator(resource_map=manager).val_plan(plan, snap).by_constraint


def test_missing_rank_observation_does_not_cancel_an_rm_reservation():
    rm = resource_map(count=1)
    observe(rm, "busy", rank(tp=2, maximum=3, rank_id="r"))
    rm.cluster_resource_maps[0].ClearField("jobs")
    snap = snapshot(rm=rm)
    result = ResourceMapManager().simulate_plan_resources({}, snap)
    assert result.feasible and result.remaining[target_key(tuple(TARGET))] == [2]


def test_partial_drain_holds_bound_pods_without_recreating_departed_stages():
    rm = resource_map(count=1)
    observe(rm, "job", rank(tp=2, pp=2, rank_id="r"))
    node = rm.cluster_resource_maps[0].capacity_pools[0].node_types[0]
    node.in_use[0].allocations.add(
        job_id="job", rank_id="r", chain_id="draining", pod_index=0, accelerator_count=2
    )
    result = ResourceMapManager().simulate_plan_resources({}, snapshot(rm=rm))
    assert result.feasible and result.remaining[target_key(tuple(TARGET))] == [2]


def test_swap_cannot_reuse_a_retained_rank_twice_or_change_its_execution():
    rm = resource_map()
    observe(rm, "job", rank(tp=2, rank_id="r"))
    snap = snapshot(rm=rm)
    manager = ResourceMapManager()
    changed = action("job", rank(tp=2, rank_id="r", max_num_seq=64), "swap")
    invalid = manager.check_resource_feasibility([changed], snap)
    assert not invalid.feasible and invalid.violations[0]["code"] == "invalid_placement"
    assert "rank ID reused" in invalid.violations[0]["message"]
    doubled = PlanAction.from_dict(action("job", rank(tp=2, rank_id="r"), "swap"))
    doubled.ladder.append(rank(tp=2, rank_id="r"))
    invalid = manager.simulate_plan_resources(Plan(snap.tick, [doubled]), snap)
    assert not invalid.feasible and invalid.violations[0]["code"] == "invalid_plan"


def test_draining_rank_only_occupies_its_remaining_bound_stage():
    rm = resource_map(count=1)
    state = observe(rm, "job", rank(tp=2, pp=2, rank_id="r"))
    snap = snapshot(rm=rm)
    state.min_chains = state.max_chains = 0
    node = rm.cluster_resource_maps[0].capacity_pools[0].node_types[0]
    del node.in_use[0].allocations[1]
    result = ResourceMapManager().check_resource_feasibility({}, snap)
    assert result.feasible and result.remaining[target_key(tuple(TARGET))] == [6]


def test_bound_retained_ranks_do_not_move_to_make_a_swap_fit():
    rm = resource_map(count=2)
    observe(rm, "job", rank(tp=4, rank_id="kept"))
    observe(rm, "job", rank(tp=4, rank_id="old"))
    node = rm.cluster_resource_maps[0].capacity_pools[0].node_types[0]
    node.in_use.add().allocations.add(job_id="external", accelerator_count=4)
    snap = snapshot(rm=rm)
    swap = action("job", rank(tp=4, rank_id="kept"), "swap")
    swap["ladder"].append(rank(tp=8, rank_id="new").to_dict())
    result = ResourceMapManager().simulate_plan_resources([swap], snap)
    assert not result.feasible
    assert result.violations[0]["free_per_node"] == [4, 4]


def test_pending_replacement_behind_a_drain_only_blocks_that_target():
    rm = resource_map(clusters=("c", "d"), count=1)
    observe(
        rm,
        "job",
        rank(tp=8, rank_id="new"),
        chains=0,
        phase=resource_map_pb2.WORKLOAD_PHASE_UNBOUND,
    )
    snap = snapshot({"job": {}, "waiting": {}}, rm=rm)
    draining = observe(rm, "job", rank(tp=8, rank_id="old"))
    draining.min_chains = draining.max_chains = 0
    manager = ResourceMapManager()
    key = target_key(tuple(TARGET))
    assert snap.resources_summary()[key]["free"] == 0
    assert manager.planning_capacity(snap).violations[0]["code"] == "existing_commitment_no_fit"
    assert not manager.simulate_plan_resources([action("waiting", rank())], snap).feasible
    keep = {"job_id": "job", "type": "keep"}
    result = manager.simulate_plan_resources([keep, action("waiting", rank(cluster="d"))], snap)
    assert result.feasible and result.remaining[key] == [0]
    # Replacing the new intent cannot release the old rank's still-bound pods.
    assert not manager.simulate_plan_resources(
        [action("job", rank(rank_id="next"), "swap")], snap
    ).feasible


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


@pytest.mark.parametrize("release", ["swap", "terminate"])
def test_joint_plan_can_spend_a_selected_release_once(release):
    rm = resource_map(clusters=("c", "d"), count=1)
    observe(rm, "busy", rank(tp=8, rank_id="old"))
    snap = snapshot({"busy": {}, "new": {}, "another": {}}, rm=rm)
    candidates = [
        action("busy", rank(cluster="d", tp=8, rank_id="replacement"), "swap")
        if release == "swap"
        else {"job_id": "busy", "type": "terminate"},
        action("new", rank(tp=8, rank_id="new")),
    ]
    manager = ResourceMapManager()
    assert not manager.simulate_plan_resources(candidates[1:], snap).feasible
    assert manager.simulate_plan_resources(candidates[::-1], snap).feasible
    assert not manager.simulate_plan_resources(
        [*candidates, action("another", rank())], snap
    ).feasible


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
