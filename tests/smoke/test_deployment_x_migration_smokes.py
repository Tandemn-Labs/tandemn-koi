from copy import deepcopy
from dataclasses import replace
from unittest.mock import Mock, patch
from uuid import UUID

import pytest
from planner_fixtures import TARGET, PointPredictor, session_factory
from resource_fixtures import rank, resource_map, snapshot
from src.agent.planning.decision import identify_ranks
from src.agent.planning.evaluation import TPS, features_for
from src.agent.tools.agent_tools import ToolRegistry
from src.core.models import ActionType, PlanAction
from src.deployment_x import assemble_deployment_x, build_deployment_x, materialize_placement
from src.orchestrator.fsm_states import TickContext, TickRunner
from src.validation import Validator
from tandemn.resourcemap.v1alpha1 import resource_map_pb2

__all__ = ["session_factory"]


@pytest.fixture
def frozen_inputs():
    return snapshot(
        {"job": {"request_arrival_rate": 100.0, "total_token_budget": 1000}},
        rm=resource_map(count=3),
    )


def prediction(*, job_config, **kwargs):
    return {TPS: job_config["tp"] * job_config["dp"] * 100.0}, {}, {}


def test_payload_exports_resolved_placement_without_fetching_defaults(frozen_inputs):
    proposed = rank(rank_traffic_share=0.4, max_num_seq=17)
    before = deepcopy(proposed.placement)
    with patch.object(frozen_inputs, "model_catalog", side_effect=AssertionError("defaults")):
        config = features_for(frozen_inputs, "job", proposed.placement)
    assert config["max_num_seq"] == 17
    assert config["request_arrival_rate"] == 40.0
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


def test_public_prediction_uses_the_captured_job_and_selected_target(
    frozen_inputs, session_factory
):
    before = deepcopy(frozen_inputs)
    predictor = PointPredictor()
    session = session_factory(frozen_inputs, predictor)
    ref, _ = session.propose("job", [{"target": TARGET, "tp": 2}], "agent")
    ToolRegistry(session).predict_many([ref])
    config = predictor.calls[0]["job_config"]
    assert config["model_id"] == "model"
    assert config["gpu_type"] == "H100"
    assert config["request_arrival_rate"] == 100.0
    assert config["max_num_seq"] == 128
    assert predictor.calls[0]["job_features"] == {"_traffic_mode": "request_rate"}
    assert frozen_inputs == before


def test_missing_catalogs_preserve_partial_x_for_an_existing_placement(frozen_inputs):
    frozen_inputs.model_catalogs = {}
    frozen_inputs.hardware_catalog = {}
    with patch.object(
        frozen_inputs, "model_catalog", side_effect=AssertionError("missing catalog")
    ):
        config = features_for(frozen_inputs, "job", rank().placement)
    assert config["request_arrival_rate"] == 100.0
    assert config["gpu_type"] == "H100"
    assert "gpu_mem_gb" not in config
    assert "weight_dtype" not in config


def test_unreported_per_gpu_default_is_not_invented(frozen_inputs, session_factory):
    frozen_inputs.model_catalogs["model"]["engine_defaults"]["vllm"]["max_num_seq"] = [
        {"gpu_type": "A100", "value": 64}
    ]
    session = session_factory(frozen_inputs)
    ref, _ = session.propose("job", [{"target": TARGET}], "agent")
    assert "max_num_seq" not in session.drafts[ref].features[0]


def test_optimizer_returns_the_resolved_placement_it_evaluated(frozen_inputs, session_factory):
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

    def predict(*, job_config, **kwargs):
        return {TPS: 20000 if job_config["gpu_type"] == node.accelerator_model else 100}, {}, {}

    predictor = PointPredictor()
    predictor.compose_prediction_with_trace = Mock(side_effect=predict)
    session = session_factory(frozen_inputs, predictor)
    refs = [
        session.propose("job", [{"target": ["c", "default", target]}], "agent")[0]
        for target in ("gpu", "other")
    ]
    session.evaluate(refs)
    session.optimize()
    placement = session.decision().target["job"][0]
    assert placement.node_type_id == "other"
    assert placement.max_num_seq == 64
    assert placement.rank_traffic_share == 1.0
    calls = predictor.compose_prediction_with_trace.call_args_list
    assert [call.kwargs["job_config"]["max_num_seq"] for call in calls] == [128, 64]


def test_composite_capacity_probes_precede_allocation_and_final_prediction(
    frozen_inputs, session_factory
):
    predictor = PointPredictor()
    predictor.compose_prediction_with_trace = Mock(side_effect=prediction)
    session = session_factory(frozen_inputs, predictor)
    proposed = [{"target": TARGET, "max_chains": 2}, {"target": TARGET, "tp": 2, "max_chains": 3}]
    ref, _ = session.propose("job", proposed, "agent")
    session.evaluate([ref])
    ranks = session.solver.options[ref].action.ladder
    assert [r.placement.rank_traffic_share for r in ranks] == [0.25, 0.75]
    calls = predictor.compose_prediction_with_trace.call_args_list
    assert [call.kwargs["job_config"]["request_arrival_rate"] for call in calls] == [
        100.0,
        100.0,
        25.0,
        75.0,
    ]
    assert [call.kwargs["job_config"]["total_token_budget"] for call in calls] == [
        1000.0,
        1000.0,
        250.0,
        750.0,
    ]
    assert all(r.placement.max_num_seq == 128 for r in ranks)
    assert all("share" not in spec for spec in proposed)


@pytest.mark.parametrize("capacity", [0.0, float("nan"), 1e308])
def test_unusable_composite_capacity_never_enters_the_menu(
    frozen_inputs, session_factory, capacity
):
    session = session_factory(frozen_inputs, PointPredictor(capacity))
    ref, _ = session.propose("job", [{"target": TARGET}, {"target": TARGET, "tp": 2}], "agent")
    result = ToolRegistry(session).dispatch("score_ladders", {"drafts": [ref]})
    assert result["status"] == "error" or "error" in result["data"][ref]
    assert session.drafts[ref].automatic_shares
    assert ref not in session.solver.options


def test_final_prediction_rejection_retains_allocated_shares_and_diagnostics(
    frozen_inputs, session_factory
):
    def predict(*, job_config, **kwargs):
        if job_config["request_arrival_rate"] < 100:
            raise RuntimeError("final prediction failed")
        return prediction(job_config=job_config)

    predictor = PointPredictor()
    predictor.compose_prediction_with_trace = predict
    session = session_factory(frozen_inputs, predictor)
    ref, _ = session.propose("job", [{"target": TARGET}, {"target": TARGET, "tp": 2}], "agent")
    result = session.evaluate([ref])
    assert "final prediction failed" in result[ref]["error"]
    assert [p.rank_traffic_share for p in session.drafts[ref].placements] == [1 / 3, 2 / 3]
    assert ref not in session.solver.options


def test_scoring_and_stamping_preserve_allocated_shares(frozen_inputs, session_factory):
    predictor = PointPredictor(10000)
    session = session_factory(frozen_inputs, predictor)
    ref, _ = session.propose(
        "job",
        [{"target": TARGET, "share": 0.4}, {"target": TARGET, "tp": 2, "share": 0.6}],
        "agent",
    )
    session.evaluate([ref])
    session.optimize()
    plan = session.decision()
    assert [c["job_config"]["request_arrival_rate"] for c in predictor.calls] == [40.0, 60.0]
    for proposed, share in zip(plan.actions[0].ladder, (0.4, 0.6), strict=True):
        assert proposed.placement.rank_traffic_share == share
        assert proposed.planning.prediction_lineage["x_features"] == build_deployment_x(
            assemble_deployment_x(
                snapshot=frozen_inputs, job_id="job", placement=proposed.placement
            )
        )


@pytest.mark.parametrize(
    "change", [None, "share", "workload", "hardware", "launch", "runtime", "held"]
)
def test_s0_reuses_predictions_only_for_matching_exported_inputs(frozen_inputs, change):
    proposed = rank(rank_id="committed", rank_traffic_share=0.4)
    proposed.placement = materialize_placement(
        snapshot=frozen_inputs, job_id="job", placement=proposed.placement
    )
    proposed.resource_state = resource_map_pb2.RankState(rank_id="committed")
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
    elif change == "runtime":
        proposed.resource_state.runtime.engine = "sglang"
    elif change == "held":
        frozen_inputs.job_intents["job"].held = True
    committed = deepcopy(proposed.placement)
    runner = TickRunner.__new__(TickRunner)
    runner._pool = None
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
        ({"max_chains": 2}, True),
        ({"extra_args": ["--test"]}, False),
        ({"misc_kubernetes_labels": ["team=test"]}, True),
    ],
)
def test_rank_identity_reuses_only_unchanged_execution(frozen_inputs, updates, reuse):
    committed = rank(rank_id="current")
    committed.placement = materialize_placement(
        snapshot=frozen_inputs, job_id="job", placement=committed.placement
    )
    job = frozen_inputs.job_intents["job"]
    job.job["status"] = "running"
    job.ranks["current"] = committed
    proposed = replace(committed.placement, rank_id=None, **updates)
    (resolved,) = identify_ranks(frozen_inputs, "job", [proposed])
    assert (resolved.rank_id == "current") is reuse
    assert resolved.rank_traffic_share == updates.get("rank_traffic_share", 1.0)
    if not reuse:
        assert UUID(resolved.rank_id).version == 5
        assert identify_ranks(frozen_inputs, "job", [proposed]) == [resolved]
        with pytest.raises(ValueError, match="retained rank"):
            identify_ranks(frozen_inputs, "job", [replace(proposed, rank_id="current")])


def test_failed_rank_id_is_not_reused_and_matching_is_one_to_one(frozen_inputs):
    job = frozen_inputs.job_intents["job"]
    job.job["status"] = "running"
    committed = rank(rank_id="current")
    job.ranks["current"] = committed
    proposed = [rank().placement, rank().placement]
    first, second = identify_ranks(frozen_inputs, "job", proposed)
    assert first.rank_id == "current"
    assert second.rank_id != "current"
    committed.resource_state = resource_map_pb2.RankState()
    committed.resource_state.status.phase = resource_map_pb2.WORKLOAD_PHASE_FAILED
    ids = {p.rank_id for p in identify_ranks(frozen_inputs, "job", proposed)}
    assert "current" not in ids
    assert len(ids) == 2


def test_resizing_current_placement_does_not_recalculate_missing_settings(
    frozen_inputs, session_factory
):
    committed = rank(rank_id="current", max_num_seq=None)
    job = frozen_inputs.job_intents["job"]
    job.job["status"] = "running"
    job.ranks["current"] = committed
    session = session_factory(frozen_inputs)
    with patch.object(session.snapshot, "model_catalog", side_effect=AssertionError("defaults")):
        ref, _ = session.propose("job", [{"retain": "current", "max_chains": 2}], "agent")
    assert session.drafts[ref].placements == (replace(committed.placement, max_chains=2),)


@pytest.mark.parametrize("share", [None, True, False, 0, -1, 1.1, float("nan"), float("inf"), 0.6])
def test_all_deployments_require_a_complete_allocation(share):
    action = PlanAction("job", ActionType.PLACE, [rank(rank_traffic_share=share)])
    action.served_fraction = 0.6
    violations = Validator._check_rank_traffic_shares(action, "test")
    assert violations


def test_materialization_assigns_missing_composite_shares(frozen_inputs, session_factory):
    predictor = PointPredictor()
    predictor.compose_prediction_with_trace = prediction
    session = session_factory(frozen_inputs, predictor)
    ref, _ = session.propose("job", [{"target": TARGET}, {"target": TARGET, "tp": 2}], "agent")
    session.evaluate([ref])
    assert [p.rank_traffic_share for p in session.drafts[ref].placements] == [1 / 3, 2 / 3]
