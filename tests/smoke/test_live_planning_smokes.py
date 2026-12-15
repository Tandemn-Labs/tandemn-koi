from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from resource_fixtures import observe, rank, resource_map, snapshot
from src.agent.agent import KoiAgentHarness
from src.agent.tools import agent_tools
from src.core.models import Plan, PlanAction, RankPlanningView, target_key
from src.infra.deployment_x import assemble_deployment_x, build_deployment_x, materialize_placement
from src.infra.resource_map import ResourceMapManager
from src.orchestrator.fsm_states import TickContext, TickRunner
from src.validation.validator import Validator


def action(job, proposed, kind="place", **values):
    return {"job_id": job, "type": kind, "ladder": [proposed.to_dict()], **values}


def test_planning_uses_views_and_only_tool_outputs_are_serialized():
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
    with patch.multiple(
        agent_tools._CTX,
        cluster_snapshot=snap,
        resource_map=ResourceMapManager(),
        slow_loop=SimpleNamespace(state=SimpleNamespace(tick=1)),
        user_envelopes=None,
    ):
        serialized = agent_tools.get_active_jobs()[0]
        with (
            patch.object(
                agent_tools, "get_active_jobs", side_effect=AssertionError("internal serialization")
            ),
            patch.object(
                agent_tools,
                "get_pending_jobs",
                side_effect=AssertionError("internal serialization"),
            ),
        ):
            assert set(agent_tools.allocate_budget_book()["job_budgets"]) == {
                "busy",
                "pending",
                "waiting",
            }
    assert set(serialized) == {"job", "ranks"}
    assert serialized["ranks"][0]["placement"]["max_chains"] == 3
    assert len(serialized["ranks"][0]["resource_state"]["chains"]) == 1
    serialized["job"]["model_id"] = "changed"
    serialized["ranks"][0]["placement"]["max_chains"] = 100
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


def test_budget_and_final_validator_use_same_swap_replacement():
    rm = resource_map(count=1)
    observe(rm, "job", rank(tp=4, maximum=2, rank_id="old"))
    snap = snapshot({"job": {}}, rm=rm)
    manager = ResourceMapManager()
    slow = SimpleNamespace(state=SimpleNamespace(tick=1, B_t=2), get_sss_swap_budget_t=lambda: 2)
    with patch.multiple(
        agent_tools._CTX,
        resource_map=manager,
        cluster_snapshot=snap,
        slow_loop=slow,
        user_envelopes=None,
        validated_budget_book=None,
    ):
        book = agent_tools.allocate_budget_book()
        assert agent_tools.validate_budget_book(book)["ok"]
        replacement = PlanAction.from_dict(action("job", rank(tp=2, pp=2, maximum=2), "swap"))
        assert not agent_tools._budget_violations(replacement, book["job_budgets"]["job"])
        assert Validator(resource_map=manager).val_plan(Plan(1, [replacement]), snap).feasible
        assert (
            sum(agent_tools.get_resource_map()[target_key(rank().placement)]["free_per_node"]) == 0
        )


def test_joint_selection_preserves_scores_but_checks_pod_geometry():
    rm = resource_map()
    node = rm.cluster_resource_maps[0].capacity_pools[0].node_types[0]
    for _ in range(2):
        node.in_use.add().allocations.add(job_id="occupied", accelerator_count=4)
    snap = snapshot({"a": {}, "b": {}}, rm=rm)
    candidates = [
        action("a", rank(tp=8), sigma=100),
        action("a", rank(tp=4), sigma=2),
        action("b", rank(tp=4), sigma=3),
    ]
    for candidate in candidates:
        candidate.update(target_tps=100, achieved_tps=100, served_fraction=1)
    with patch.multiple(
        agent_tools._CTX,
        resource_map=ResourceMapManager(),
        cluster_snapshot=snap,
        slow_loop=SimpleNamespace(get_sss_swap_budget_t=lambda: 2),
    ):
        selected = agent_tools.jointly_select_placements(candidates)["chosen"]
    assert {c["job_id"] for c in selected} == {"a", "b"}
    assert all(c["ladder"][0]["placement"]["tensor_parallelism"] == 4 for c in selected)


def test_sizing_rejects_physical_failure_before_surrogate():
    snap = snapshot(rm=resource_map(count=1))
    surrogate = Mock()
    with patch.multiple(
        agent_tools._CTX,
        resource_map=ResourceMapManager(),
        cluster_snapshot=snap,
        surrogate=surrogate,
        candidate_graph=object(),
        dro=object(),
    ):
        result = agent_tools.size_ladder(
            [rank(tp=8, maximum=2).to_dict()], snap.job_intents["job"].job, job_id="job"
        )
    assert result["failure_status"] == "no_pool_capacity"
    surrogate.compose_prediction.assert_not_called()
    with patch.multiple(
        agent_tools._CTX,
        resource_map=ResourceMapManager(),
        cluster_snapshot=snap,
        surrogate=surrogate,
        candidate_graph=object(),
        dro=object(),
    ):
        huge = agent_tools.size_ladder(
            [rank(maximum=10**30).to_dict()], snap.job_intents["job"].job, job_id="job"
        )
        invalid_rank = rank().to_dict()
        invalid_rank["placement"]["max_chains"] = 0
        malformed = agent_tools.size_ladder(
            [rank().to_dict(), invalid_rank], snap.job_intents["job"].job, job_id="job"
        )
    assert huge["failure_status"] == "no_pool_capacity"
    assert malformed["failure_status"] == "invalid_config"
    surrogate.compose_prediction.assert_not_called()


def test_placement_materializes_and_generates_with_live_targets():
    snap = snapshot()
    from src.core.mechanism_registry import MechanismRegistry
    from src.core.models import Mechanism

    registry = MechanismRegistry()
    mid = registry.add_mechanism(
        Mechanism(edge_ids=[], scope={"x": ["tp"], "v": []}, narrative="test")
    )
    raw = action("job", rank(tp=2, mechanism_id=mid), target_tps=100, mechanism_id=mid)
    harness = KoiAgentHarness.__new__(KoiAgentHarness)
    harness._current_tick = 1
    harness.resource_map = ResourceMapManager()
    with patch.multiple(
        agent_tools._CTX,
        resource_map=harness.resource_map,
        cluster_snapshot=snap,
        mechanism_registry=registry,
        validated_budget_book=None,
    ):
        plan = harness.materialize_plan({"actions": [raw]}, snap)
        assert plan.actions[0].ladder[0].placement.tensor_parallelism == 2
        assert Validator(resource_map=harness.resource_map).val_plan(plan, snap).feasible


def test_joint_swaps_do_not_spend_another_jobs_release():
    rm = resource_map(clusters=("c", "d"), count=1)
    observe(rm, "busy", rank(tp=8, rank_id="old"))
    snap = snapshot({"busy": {}, "new": {}}, rm=rm)
    candidates = [
        action("busy", rank(cluster="d", tp=8), "swap", sigma=10, swap_gain_over_keep=10),
        action("new", rank(tp=8), sigma=5),
    ]
    for candidate in candidates:
        candidate.update(target_tps=100, achieved_tps=100, served_fraction=1)
    with patch.multiple(
        agent_tools._CTX,
        resource_map=ResourceMapManager(),
        cluster_snapshot=snap,
        slow_loop=SimpleNamespace(get_sss_swap_budget_t=lambda: 2),
    ):
        selected = agent_tools.jointly_select_placements(candidates)["chosen"]
    assert [candidate["job_id"] for candidate in selected] == ["busy"]
    assert ResourceMapManager().simulate_plan_resources({"actions": candidates}, snap).feasible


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


def test_s0_restores_predictions_only_for_matching_resolved_launch_settings():
    rm = resource_map()
    proposed = rank(tp=2, maximum=3, rank_id="old")
    observe(rm, "job", proposed)
    snap = snapshot({"job": {}}, rm=rm)
    proposed.placement = materialize_placement(
        snapshot=snap, job_id="job", placement=proposed.placement
    )
    snap.job_intents["job"].ranks["old"].placement = proposed.placement
    proposed.planning.predicted_y = {"throughput_token_per_sec": 300}
    proposed.planning.prediction_lineage = {
        "x_features": build_deployment_x(
            assemble_deployment_x(snapshot=snap, job_id="job", placement=proposed.placement)
        )
    }
    runner = TickRunner.__new__(TickRunner)
    runner._pool = None
    runner.on_tick_start = None
    runner._deployment_ledger = {}
    runner._health_state = {}
    runner._dead_shapes = {}
    runner._prediction_ledger = {("job", "old"): proposed}
    runner.resource_map = Mock()
    runner.resource_map.snapshot_resource_state.side_effect = lambda tick: deepcopy(snap)
    ctx = TickContext(tick=1)
    runner.S0(ctx)
    restored = ctx.cluster_snapshot.job_intents["job"].ranks["old"]
    assert restored.planning.predicted_y == proposed.planning.predicted_y
    assert restored.placement.max_chains == 3
    assert len(ctx.cluster_snapshot.get_job_detail("job").ranks["old"].resource_state.chains) == 1
    snap.job_intents["job"].ranks["old"].placement = replace(proposed.placement, max_num_seq=256)
    changed = TickContext(tick=2)
    runner.S0(changed)
    assert changed.cluster_snapshot.job_intents["job"].ranks["old"].planning.predicted_y is None
