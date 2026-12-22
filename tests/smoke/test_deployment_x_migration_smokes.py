from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import UUID

import pytest
from resource_fixtures import rank, snapshot
from src.agent.learning.slow_loop import SlowState
from src.agent.tools import legacy_agent_tools as agent_tools
from src.core.models import ActionType, Plan, PlanAction
from src.deployment_x import assemble_deployment_x, build_deployment_x, materialize_placement
from src.orchestrator.fsm_states import TickContext, TickRunner
from src.system.infra.resource_map import ResourceMapManager
from src.validation import Validator
from tandemn.resourcemap.v1alpha1 import resource_map_pb2


@pytest.fixture
def frozen_inputs():
    snap = snapshot({"job": {"request_arrival_rate": 100.0, "total_token_budget": 1000}})
    with patch.multiple(
        agent_tools._CTX,
        cluster_snapshot=snap,
        resource_map=ResourceMapManager(),
        candidate_graph=object(),
        dro=SimpleNamespace(compute_dro_band=lambda y: {}),
        surrogate=object(),
    ):
        yield snap


def prediction(config, features, **kwargs):
    return {
        "y_hat": {
            "throughput_token_per_sec": config["tp"] * config["dp"] * 100.0,
            "p99_ttft_ms": 10.0,
            "p99_tpot_ms": 1.0,
        },
        "v_hat": {},
        "prediction_semantics": {"basis": "aic_direct_point"},
    }


def test_payload_exports_resolved_placement_without_fetching_defaults(frozen_inputs):
    proposed = rank(rank_traffic_share=0.4, max_num_seq=17)
    before = deepcopy(proposed.placement)
    with patch.object(frozen_inputs, "model_catalog", side_effect=AssertionError("defaults")):
        payload = agent_tools._rank_prediction_payload(proposed, job_id="job")
    assert payload["job_config"]["max_num_seq"] == 17
    assert payload["job_config"]["request_arrival_rate"] == 40.0
    assert payload["job_features"] == {}
    assert proposed.placement == before


def test_materialization_uses_authoritative_sources_and_preserves_resolved_scalars(frozen_inputs):
    catalog = frozen_inputs.model_catalogs["model"]
    catalog["weight_dtype"] = "float16"
    catalog["engine_defaults"]["vllm"].update(weight_dtype="bfloat16", scheduling_policy="wspt")
    frozen_inputs.job_intents["job"].job["scheduling_policy"] = "fcfs"
    proposed = rank(max_num_seq=17)
    resolved = materialize_placement(
        snapshot=frozen_inputs, job_id="job", placement=proposed.placement
    )
    features = build_deployment_x(
        assemble_deployment_x(snapshot=frozen_inputs, job_id="job", placement=resolved)
    )
    assert features["weight_dtype"] == "float16"
    assert features["scheduling_policy"] == "fcfs"
    assert resolved.max_num_seq == 17
    assert (
        materialize_placement(snapshot=frozen_inputs, job_id="job", placement=resolved) == resolved
    )


def test_public_prediction_uses_the_captured_job_and_selected_target(frozen_inputs):
    before = deepcopy(frozen_inputs)
    with patch.object(agent_tools, "_predict_outcome_core", side_effect=prediction) as predict:
        agent_tools.predict_outcome(rank(tp=2).to_dict(), job_id="job", env=["wrong"] * 5)
    config, features = predict.call_args.args
    assert config["model_id"] == "model"
    assert config["gpu_type"] == "H100"
    assert config["request_arrival_rate"] == 100.0
    assert config["max_num_seq"] == 128
    assert features == {}
    assert frozen_inputs == before


def test_missing_catalogs_reach_the_surrogate_with_partial_x(frozen_inputs):
    frozen_inputs.model_catalogs = {}
    frozen_inputs.hardware_catalog = {}
    with (
        patch.object(frozen_inputs, "model_catalog", side_effect=AssertionError("missing catalog")),
        patch.object(agent_tools, "_predict_outcome_core", side_effect=prediction) as predict,
    ):
        agent_tools.predict_outcome(rank().to_dict(), job_id="job")
    config = predict.call_args.args[0]
    assert config["request_arrival_rate"] == 100.0
    assert config["gpu_type"] == "H100"
    assert "gpu_mem_gb" not in config
    assert "weight_dtype" not in config


def test_unreported_per_gpu_default_is_not_invented(frozen_inputs):
    frozen_inputs.model_catalogs["model"]["engine_defaults"]["vllm"]["max_num_seq"] = [
        {"gpu_type": "A100", "value": 64}
    ]
    with patch.object(agent_tools, "_predict_outcome_core", side_effect=prediction) as predict:
        agent_tools.predict_outcome(rank().to_dict(), job_id="job")
    assert "max_num_seq" not in predict.call_args.args[0]


def test_optimizer_returns_the_resolved_placement_it_evaluated(frozen_inputs):
    node = (
        frozen_inputs._resource_map.cluster_resource_maps[0]
        .capacity_pools[0]
        .node_types.add(
            id="other",
            instance_type="other",
            accelerator_model="A100",
            accelerators_per_node=8,
            total_count=2,
        )
    )
    frozen_inputs.model_catalogs["model"]["engine_defaults"]["vllm"]["max_num_seq"] = [
        {"gpu_type": "H100", "value": 128},
        {"gpu_type": "A100", "value": 64},
    ]

    def predict(config, features, **kwargs):
        return {
            "y_hat": {
                "throughput_token_per_sec": 200
                if config["gpu_type"] == node.accelerator_model
                else 100
            }
        }

    with (
        patch.multiple(
            agent_tools._CTX,
            tchebycheff_module=object(),
            slow_loop=object(),
            slow_state=SlowState(tick=1),
        ),
        patch.object(agent_tools, "_predict_outcome_core", side_effect=predict) as predict_core,
        patch.object(
            agent_tools,
            "compute_tchebycheff",
            side_effect=lambda y, *args: y["throughput_token_per_sec"],
        ),
    ):
        result = agent_tools.optimize_config(
            rank(max_num_seq=17).to_dict(),
            {"node_type_id": ["gpu", "other"]},
            max_passes=1,
            job_id="job",
        )
    placement = result["config"]["placement"]
    assert placement["node_type_id"] == "other"
    assert placement["max_num_seq"] == 64
    assert placement["rank_traffic_share"] == 1.0
    assert [call.args[0]["max_num_seq"] for call in predict_core.call_args_list] == [17, 64]


def test_composite_capacity_probes_precede_allocation_and_final_prediction(frozen_inputs):
    proposed = [rank(tp=1, maximum=2).to_dict(), rank(tp=2, maximum=3).to_dict()]
    with patch.object(agent_tools, "_predict_outcome_core", side_effect=prediction) as predict:
        result = agent_tools.size_ladder(
            proposed, frozen_inputs.job_intents["job"].job, target_tps=100, job_id="job"
        )
    assert result["candidate_kind"] == "service"
    assert [r["placement"]["rank_traffic_share"] for r in result["ranks"]] == [0.25, 0.75]
    assert [call.args[0]["request_arrival_rate"] for call in predict.call_args_list] == [
        100.0,
        100.0,
        25.0,
        75.0,
    ]
    assert [call.args[0]["total_token_budget"] for call in predict.call_args_list] == [
        1000.0,
        1000.0,
        250.0,
        750.0,
    ]
    assert all(r["placement"]["max_num_seq"] == 128 for r in result["ranks"])
    assert all(r["placement"]["rank_traffic_share"] == 1.0 for r in proposed)


def test_unusable_composite_capacity_reports_unresolved_allocation(frozen_inputs):
    with patch.object(agent_tools, "_predict_outcome_core", return_value={"y_hat": {}}):
        result = agent_tools.size_ladder(
            [rank().to_dict(), rank(tp=2).to_dict()],
            frozen_inputs.job_intents["job"].job,
            job_id="job",
        )
    assert result["failure_status"] == "allocation_unresolved"
    assert result["ranks"] == []


def test_nonfinite_total_capacity_reports_unresolved_allocation(frozen_inputs):
    with patch.object(
        agent_tools,
        "_predict_outcome_core",
        return_value={"y_hat": {"throughput_token_per_sec": 1e308}},
    ):
        result = agent_tools.size_ladder(
            [rank().to_dict(), rank(tp=2).to_dict()],
            frozen_inputs.job_intents["job"].job,
            job_id="job",
        )
    assert result["failure_status"] == "allocation_unresolved"
    assert result["ranks"] == []


def test_final_prediction_rejection_retains_allocated_shares_and_diagnostics(frozen_inputs):
    def predict(config, features, **kwargs):
        if config["request_arrival_rate"] < 100:
            raise agent_tools.SurrogateExecutionError("final prediction failed")
        return prediction(config, features)

    with patch.object(agent_tools, "_predict_outcome_core", side_effect=predict):
        result = agent_tools.size_ladder(
            [rank().to_dict(), rank(tp=2).to_dict()],
            frozen_inputs.job_intents["job"].job,
            job_id="job",
        )
    assert result["candidate_kind"] == "exploratory"
    assert result["failure_status"] == "prediction_failed"
    assert [r["placement"]["rank_traffic_share"] for r in result["ranks"]] == [1 / 3, 2 / 3]
    assert all(detail["reason"] == "final prediction failed" for detail in result["per_rank"])
    assert all(detail["prediction_failures"] for detail in result["per_rank"])


def test_scoring_and_stamping_preserve_allocated_shares(frozen_inputs):
    action = PlanAction(
        "job",
        ActionType.PLACE,
        [
            rank(rank_traffic_share=0.4, rank_id="first"),
            rank(tp=2, rank_traffic_share=0.6, rank_id="second"),
        ],
    )
    with patch.object(agent_tools, "_predict_outcome_core", side_effect=prediction) as predict:
        agent_tools._compose_job_y_hat(action)
        plan = agent_tools.stamp_plan_predictions(Plan(1, [action]), frozen_inputs)
    assert [call.args[0]["request_arrival_rate"] for call in predict.call_args_list] == [
        40.0,
        60.0,
        40.0,
        60.0,
    ]
    for proposed, share in zip(plan.actions[0].ladder, (0.4, 0.6), strict=True):
        assert proposed.placement.rank_traffic_share == share
        assert proposed.planning.prediction_lineage["x_features"] == build_deployment_x(
            assemble_deployment_x(
                snapshot=frozen_inputs, job_id="job", placement=proposed.placement
            )
        )


@pytest.mark.parametrize("change", [None, "share", "workload", "hardware", "launch"])
def test_s0_reuses_predictions_only_for_matching_exported_inputs(frozen_inputs, change):
    proposed = rank(rank_id="committed", rank_traffic_share=0.4)
    proposed.placement = materialize_placement(
        snapshot=frozen_inputs, job_id="job", placement=proposed.placement
    )
    proposed.resource_state = Mock()
    cached = deepcopy(proposed)
    cached.planning.predicted_y = {"throughput_token_per_sec": 100.0}
    cached.planning.prediction_lineage = {
        "x_features": build_deployment_x(
            assemble_deployment_x(snapshot=frozen_inputs, job_id="job", placement=cached.placement)
        )
    }
    frozen_inputs.job_intents["job"].ranks["committed"] = proposed
    if change == "share":
        proposed.placement = replace(proposed.placement, rank_traffic_share=0.6)
    elif change == "workload":
        frozen_inputs.job_intents["job"].job["request_arrival_rate"] = 200.0
    elif change == "hardware":
        frozen_inputs.hardware_catalog["aws"]["regions"][0]["instance_types"][0]["accelerators"][0][
            "memory_mib_each"
        ] = 40960
    elif change == "launch":
        proposed.placement = replace(proposed.placement, max_num_seq=17)
    committed = deepcopy(proposed.placement)
    runner = TickRunner.__new__(TickRunner)
    runner._pool = None
    runner.on_tick_start = None
    runner.resource_map = Mock()
    runner.resource_map.snapshot_resource_state.return_value = frozen_inputs
    runner._prediction_ledger = {("job", "committed"): cached}
    runner._reconcile_deployments = Mock(return_value={})
    runner._annotate_dead_shapes = Mock()
    with patch.object(frozen_inputs, "model_catalog", side_effect=AssertionError("defaults")):
        runner.S0(TickContext(tick=1))
    assert proposed.placement == committed
    assert proposed.planning.predicted_y == (
        cached.planning.predicted_y if change is None else None
    )


@pytest.mark.parametrize(
    "updates,reuse",
    [
        ({"rank_traffic_share": 0.8}, True),
        ({"max_num_seq": 17}, False),
        ({"engine_version": "new"}, False),
        ({"tensor_parallelism": 2}, False),
        ({"pipeline_parallelism": 2}, False),
        ({"max_chains": 2}, False),
        ({"extra_args": ["--test"]}, False),
        ({"misc_kubernetes_labels": ["team=test"]}, False),
    ],
)
def test_rank_identity_reuses_only_unchanged_current_deployment(frozen_inputs, updates, reuse):
    committed = rank(rank_id="current")
    committed.placement = materialize_placement(
        snapshot=frozen_inputs, job_id="job", placement=committed.placement
    )
    job = frozen_inputs.job_intents["job"]
    job.job["status"] = "running"
    job.ranks["current"] = committed
    proposed = replace(committed, placement=replace(committed.placement, **updates))
    action = PlanAction("job", ActionType.SWAP, [proposed])
    agent_tools._assign_deployment_rank_ids(action, frozen_inputs)
    assert (proposed.placement.rank_id == "current") is reuse
    assert proposed.placement.rank_traffic_share == updates.get("rank_traffic_share", 1.0)
    if not reuse:
        assert UUID(proposed.placement.rank_id).version == 4


def test_failed_rank_id_is_not_reused_and_matching_is_one_to_one(frozen_inputs):
    job = frozen_inputs.job_intents["job"]
    job.job["status"] = "running"
    committed = rank(rank_id="current")
    job.ranks["current"] = committed
    action = PlanAction("job", ActionType.SWAP, [rank(), rank()])
    agent_tools._assign_deployment_rank_ids(action, frozen_inputs)
    first, second = action.ladder
    assert first.placement.rank_id == "current"
    assert second.placement.rank_id != "current"
    committed.resource_state = resource_map_pb2.RankState()
    committed.resource_state.status.phase = resource_map_pb2.WORKLOAD_PHASE_FAILED
    agent_tools._assign_deployment_rank_ids(action, frozen_inputs)
    assert all(entry.placement.rank_id != "current" for entry in action.ladder)
    previous_ids = {entry.placement.rank_id for entry in action.ladder}
    job.ranks.clear()
    agent_tools._assign_deployment_rank_ids(action, frozen_inputs)
    assert not previous_ids & {entry.placement.rank_id for entry in action.ladder}


def test_materializing_current_placement_does_not_recalculate_missing_settings(frozen_inputs):
    committed = rank(rank_id="current", max_num_seq=None)
    frozen_inputs.job_intents["job"].ranks["current"] = committed
    action = PlanAction("job", ActionType.SWAP, [deepcopy(committed)])
    with patch.object(frozen_inputs, "model_catalog", side_effect=AssertionError("defaults")):
        agent_tools._materialize_action_placements(action, frozen_inputs)
    assert action.ladder[0].placement == committed.placement


@pytest.mark.parametrize("share", [None, True, False, 0, -1, 1.1, float("nan"), float("inf"), 0.6])
def test_all_deployments_require_a_complete_allocation(share):
    action = PlanAction("job", ActionType.PLACE, [rank(rank_traffic_share=share)])
    action.served_fraction = 0.6
    violations = Validator._check_rank_traffic_shares(action, "test")
    assert violations


def test_materialization_assigns_missing_composite_shares(frozen_inputs):
    action = PlanAction(
        "job",
        ActionType.PLACE,
        [rank(rank_traffic_share=None), rank(tp=2, rank_traffic_share=None)],
    )
    with patch.object(agent_tools, "_predict_outcome_core", side_effect=prediction):
        agent_tools._materialize_action_placements(action, frozen_inputs)
    assert [r.placement.rank_traffic_share for r in action.ladder] == [1 / 3, 2 / 3]
