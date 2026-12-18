import unittest
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from resource_fixtures import planning_snapshot as ClusterResourceSnapshot
from resource_fixtures import rank as planned_rank
from src.agent.core.candidate_graph import CandidateGraph
from src.agent.core.confidence_service import ConfidenceService
from src.agent.core.mechanism_registry import MechanismRegistry
from src.agent.cost.dro import DRO
from src.agent.learning.regret import RegretCalculator
from src.agent.learning.slow_loop import SlowLoop
from src.agent.validation.cusum import Cusum, CusumResult
from src.agent.validation.icp import ICP, ICPResult
from src.agent.validation.quadrants import Quadrant, QuadrantValidator
from src.core.models import (
    ActionType,
    Edge,
    EdgeMetadata,
    Mechanism,
    MechanismMetadata,
    Node,
    Plan,
    PlanAction,
    RankPlanningMetadata,
)
from src.deployment_x import (
    _catalog_by_instance,
    _gpu,
    build_deployment_x_index,
    materialize_launch_config,
)
from src.orchestrator.fsm_states import TickContext, TickRunner
from src.system.infra.metrics.base import RankObservations

ENV = "reserved|aws|us-east-2|use2-az3|H100"
ENV_LABEL = tuple(ENV.split("|"))
START = datetime(2026, 11, 19, tzinfo=UTC)
END = START + timedelta(minutes=5)


def _tick(snapshot, tick=1):
    return TickContext(
        tick=tick, cluster_snapshot=snapshot, telemetry_start=START, telemetry_end=END
    )


@pytest.mark.parametrize("delivery", ["accepted", "rejected", None])
def test_only_submitted_plans_feed_the_next_tick(delivery):
    snap = _snapshot()
    observed = snap.job_intents["job_1"].ranks["rank_a"]
    observed.planning = RankPlanningMetadata()
    proposed = deepcopy(observed)
    name = "throughput_token_per_sec"
    graph = _candidate_graph()
    proposed.planning.predicted_y = {name: 100.0}
    proposed.planning.prediction_lineage = {
        "x_features": build_deployment_x_index(snap, x_fields=graph.x).resolve("job_1", "rank_a")
    }
    evidence = Mock(
        iter_decided_per_mechanism=Mock(return_value=[]),
        get_recent_outcome_rows=Mock(return_value=[]),
    )
    dro = DRO()
    slow = SlowLoop(evidence, dro, RegretCalculator(), [name], {name: 100.0})
    runner = TickRunner(
        telemetry=Mock(
            collect_telemetry=Mock(
                return_value={
                    ("job_1", "rank_a"): RankObservations(
                        v={"depth_req_q": np.array([1.0])},
                        y={name: np.array([70.0])},
                        timestamps={
                            key: np.array([END.timestamp()]) for key in ("depth_req_q", name)
                        },
                    ),
                }
            )
        ),
        resource_map=Mock(snapshot_resource_state=Mock(return_value=snap)),
        evidence_store=evidence,
        slow_loop=slow,
        dro=dro,
        candidate_graph=graph,
        mechanism_registry=_MechanismRegistry(),
        cusum=Cusum(),
        icp=ICP(),
        quadrant_validator=QuadrantValidator(),
        confidence_service=Mock(),
        agent=Mock(),
        plan_validator=Mock(),
    )

    first = _tick(snap)
    first.validated_plan = Plan(1, [PlanAction("job_1", ActionType.SWAP, [proposed])])
    if delivery is not None:
        runner._submit_plan = Mock(return_value=[{"status": delivery}])
    if delivery == "rejected":
        with pytest.raises(RuntimeError, match="rejected"):
            runner.S6(first)
    else:
        runner.S6(first)

    second = _tick(snap, tick=2)
    runner.S0(second)
    runner.S1(second)
    runner.S2(second)
    penalty = slow.state.lambda_swit
    runner._update_learning(second)

    (row,) = second.evidence_rows
    assert row.y_observed_mean == {name: 70.0}
    if delivery == "accepted":
        assert row.residuals_per_y[name].tolist() == [-30.0]
        np.testing.assert_array_equal(dro.get_residual_history(name), [-30.0])
        assert second.new_slow_state.observed_swap_rate == 1.0
        assert second.new_slow_state.lambda_swit > penalty
        assert second.active_health["job_1"]["last_swap_tick"] == 2
        # A subsequent accepted keep-all is a real zero, valid for just the next tick.
        second.validated_plan = Plan(2, [PlanAction("job_1", ActionType.KEEP)])
        runner.S6(second)
        assert runner._observed_swap_rate(_tick(snap, tick=3)) == 0.0
        assert runner._observed_swap_rate(_tick(snap, tick=4)) is None
    else:
        assert not row.y_predicted and not row.residuals_per_y
        assert not len(dro.get_residual_history(name))
        assert second.new_slow_state.observed_swap_rate is None
        assert second.new_slow_state.lambda_swit == penalty
        assert second.active_health["job_1"]["last_swap_tick"] != 2
        if delivery is None:
            assert second.deployment_reconciliation == []
        else:
            assert second.deployment_reconciliation[0]["status"] == "deployment_not_materialized"


def _x_fields():
    return [
        "model_params_b",
        "num_attn_heads",
        "num_kv_heads",
        "attn_heads_per_kv_head",
        "gpu_bandwidth_gbps",
        "gpu_tflops_fp16",
        "gpu_mem_gb",
        "gpu_per_node",
        "cuda_compute_capability",
        "gpu_generation",
        "nvlink_bandwidth_gbps",
        "internode_bandwidth_gbps",
        "pcie_bandwidth_gbps",
        "bandwidth_per_param",
        "flops_per_param",
        "gpu_watts",
        "request_arrival_rate",
        "multi_turn_avg_turns",
        "total_token_budget",
        "deadline_hrs",
        "target_p99_ttft_ms",
        "target_p99_tpot_ms",
        "max_num_seq",
        "max_num_batched_tokens",
        "max_model_len",
        "block_size",
        "gpu_mem_util",
        "kv_cache_dtype",
        "chunked_prefill_enabled",
        "cloud",
        "region",
        "market",
        "gpu_type",
        "instance_type",
        "sp",
        "dp",
        "ep",
        "cp",
        "prefill_worker_count",
        "decode_worker_count",
        "num_nodes_per_chain",
        "tp",
        "pp",
        "engine_name",
        "prefix_cache_enabled",
    ]


def _snapshot():
    features = {
        "type": "online",
        "model_id": "Qwen/Qwen2.5-72B-Instruct",
        "request_arrival_rate": 100,
        "multi_turn_avg_turns": 2.0,
        "total_token_budget": 1000,
        "deadline_hrs": 2,
        "target_p99_ttft_ms": 200,
        "target_p99_tpot_ms": 40,
        "gpu_mem_util": 0.99,
    }
    rank = planned_rank(
        cluster=ENV,
        node="p5.48xlarge",
        tp=8,
        maximum=2,
        minimum=2,
        rank_id="rank_a",
        mechanism_id=None,
        planning={
            "predicted_y": {"p99_ttft_ms": 90.0},
            "predicted_v": {"kv_cache_util": 0.1},
            "prediction_lineage": {"schema_version": 3, "deployment_id": "deploy-a"},
        },
        **materialize_launch_config(_model_catalogs()["Qwen/Qwen2.5-72B-Instruct"], "H100"),
    ).to_dict()
    return ClusterResourceSnapshot(
        tick=1,
        resources={
            ENV: {
                "market": "reserved",
                "cloud": "aws",
                "region": "us-east-2",
                "zone": "use2-az3",
                "gpu_type": "H100",
                "total": 16,
                "free": 0,
                "pools": [
                    {
                        "instance_type": "p5.48xlarge",
                        "gpu_type": "H100",
                        "gpus_per_instance": 8,
                        "total_instances": 2,
                        "fabric_type": "efa",
                    }
                ],
            }
        },
        active_jobs=[
            {
                "job_id": "job_1",
                **features,
                "ranks": [
                    {
                        **rank,
                        "observed_chains": 2,
                        "bound_chains": 2,
                        "chain_ids": ["chain_1", "chain_2"],
                    }
                ],
            }
        ],
        pending_jobs=[],
        model_catalogs=_model_catalogs(),
        hardware_catalog=_hardware_catalog(),
    )


def _hardware_catalog():
    return {
        "cloud": "aws",
        "regions": [
            {
                "cloud": "aws",
                "region": "us-east-2",
                "instance_types": [
                    {
                        "instance_type": "p5.48xlarge",
                        "accelerators": [
                            {
                                "kind": "gpu",
                                "name": "H100",
                                "canonical_gpu_name": "H100",
                                "count": 8,
                                "memory_mib_each": 81920,
                                "gpu_bandwidth_gbps": 3350,
                                "gpu_tflops_fp16": 989.5,
                                "cuda_compute_capability": "9.0",
                                "gpu_generation": "Hopper",
                                "nvlink_bandwidth_gbps": 900,
                                "pcie_bandwidth_gbps": 128,
                                "gpu_watts": 700,
                            }
                        ],
                        "network": {
                            "efa_supported": True,
                            "network_cards": [{"peak_bandwidth_gbps": 3200}],
                        },
                    }
                ],
            }
        ],
    }


def _azure_hardware_catalog():
    return {
        "cloud": "azure",
        "regions": [
            {
                "region": "eastus",
                "instance_types": [
                    {
                        "instance_type": "Standard_ND96amsr_A100_v4",
                        "accelerators": [],
                        "network": {"network_cards": [{"peak_bandwidth_gbps": 1600}]},
                    }
                ],
            }
        ],
    }


def _model_catalogs():
    return {
        "Qwen/Qwen2.5-72B-Instruct": {
            "model_id": "Qwen/Qwen2.5-72B-Instruct",
            "model_params_b": 70,
            "num_attn_heads": 64,
            "num_kv_heads": 8,
            "engine_name": "vllm",
            "gpu_mem_util": 0.85,
            "prefix_cache_enabled": True,
            "max_model_len": 8192,
            "chunked_prefill_enabled": True,
            "max_num_seq": [{"gpu_type": "H100", "value": 256}],
            "max_num_batched_tokens": [{"gpu_type": "H100", "value": 8192}],
            "block_size": [{"gpu_type": "H100", "value": 16}],
            "kv_cache_dtype": [{"gpu_type": "H100", "value": "auto"}],
        }
    }


def _candidate_graph():
    nodes = {name: Node(name, "X") for name in _x_fields()}
    nodes["kv_cache_util"] = Node("kv_cache_util", "V")
    nodes["p99_ttft_ms"] = Node("p99_ttft_ms", "Y")
    return CandidateGraph(nodes, {}, {})


def _diagnostic_graph():
    nodes = {name: Node(name, "X") for name in _x_fields()}
    nodes["kv_cache_util"] = Node("kv_cache_util", "V")
    nodes["p99_ttft_ms"] = Node("p99_ttft_ms", "Y")
    x_to_v = Edge("gpu_mem_util->kv_cache_util", "gpu_mem_util", "kv_cache_util", "X", "V")
    v_to_y = Edge("kv_cache_util->p99_ttft_ms", "kv_cache_util", "p99_ttft_ms", "V", "Y")
    graph = CandidateGraph(
        nodes,
        {x_to_v.edge_id: x_to_v, v_to_y.edge_id: v_to_y},
        {
            x_to_v.edge_id: EdgeMetadata(x_to_v.edge_id),
            v_to_y.edge_id: EdgeMetadata(v_to_y.edge_id),
        },
    )
    mechanism = Mechanism(
        mechanism_id="M_diagnostic",
        edge_ids=[x_to_v.edge_id, v_to_y.edge_id],
        scope={},
        narrative="Diagnostic mechanism.",
    )
    return graph, mechanism


def _catalog_x_assertions():
    return {
        "engine_name": "vllm",
        "prefix_cache_enabled": True,
        "max_num_seq": 256,
        "max_num_batched_tokens": 8192,
        "block_size": 16,
        "gpu_mem_util": 0.85,
        "kv_cache_dtype": "auto",
        "max_model_len": 8192,
        "chunked_prefill_enabled": True,
    }


class DeploymentXSmokeTests(unittest.TestCase):
    def test_gpu_catalog_match_normalizes_store_labels(self):
        """Match Store's underscore labels with catalog hyphen labels."""
        hardware = {
            "accelerators": [
                {
                    "kind": "gpu",
                    "name": "A100-80GB",
                    "canonical_gpu_name": "A100-40GB",
                }
            ]
        }

        gpu = _gpu(hardware, "A100_80GB")

        self.assertEqual(gpu["name"], "A100-80GB")

    def test_hardware_catalog_merges_aws_and_azure_store_rows(self):
        """Index both providers using the same region-grouped structure."""
        by_instance = _catalog_by_instance(
            {"aws": _hardware_catalog(), "azure": _azure_hardware_catalog()}
        )
        self.assertIn(("aws", "us-east-2", "p5.48xlarge"), by_instance)
        self.assertIn(("azure", "eastus", "Standard_ND96amsr_A100_v4"), by_instance)

    def test_hardware_catalog_requires_region_objects(self):
        with self.assertRaises(TypeError):
            _catalog_by_instance({"azure": {"regions": ["eastus"], "instance_types": []}})

    def test_composite_ranks_split_workload_by_traffic_share(self):
        snapshot = _snapshot()
        ranks = snapshot.job_intents["job_1"].ranks
        first = ranks["rank_a"]
        first.placement = replace(first.placement, min_chains=1, max_chains=1)
        ranks["rank_b"] = deepcopy(ranks["rank_a"])
        second = ranks["rank_b"]
        second.placement = replace(second.placement, rank_id="rank_b", rank_traffic_share=0.6)
        first.placement = replace(first.placement, rank_traffic_share=0.4)
        for rank in (first, second):
            rank.planning.prediction_lineage["partial_admission"] = {
                "mode": "advisory",
                "enforced": False,
            }

        index = build_deployment_x_index(snapshot, x_fields=_x_fields())

        self.assertEqual(index.resolve("job_1", "rank_a")["request_arrival_rate"], 40.0)
        self.assertEqual(index.resolve("job_1", "rank_b")["request_arrival_rate"], 60.0)

    def test_single_rank_honors_explicit_traffic_share(self):
        snapshot = _snapshot()
        rank = snapshot.job_intents["job_1"].ranks["rank_a"]
        rank.placement = replace(rank.placement, rank_traffic_share=0.4)

        index = build_deployment_x_index(snapshot, x_fields=_x_fields())

        self.assertEqual(index.resolve("job_1", "rank_a")["request_arrival_rate"], 40.0)

    def test_admission_metadata_does_not_override_committed_share(self):
        snapshot = _snapshot()
        evidence = {
            "mode": "advisory",
            "requested_tps": 100.0,
            "admitted_tps": 40.0,
            "served_fraction": 0.4,
            "enforced": False,
        }
        rank = snapshot.job_intents["job_1"].ranks["rank_a"]
        rank.placement = replace(rank.placement, rank_traffic_share=0.4)
        rank.planning.prediction_lineage["partial_admission"] = evidence

        index = build_deployment_x_index(snapshot, x_fields=_x_fields())

        self.assertEqual(index.resolve("job_1", "rank_a")["request_arrival_rate"], 40.0)

    def test_explicit_traffic_share_must_be_finite_and_bounded(self):
        for share in (0.0, -0.1, 1.1, float("inf"), float("nan")):
            with self.subTest(share=share):
                snapshot = _snapshot()
                rank = snapshot.job_intents["job_1"].ranks["rank_a"]
                rank.placement = replace(rank.placement, rank_traffic_share=share)

                with self.assertRaisesRegex(ValueError, "finite and in"):
                    build_deployment_x_index(
                        snapshot,
                        x_fields=_x_fields(),
                    )

    def test_idle_index_needs_no_catalogs(self):
        snapshot = ClusterResourceSnapshot(
            tick=1,
            resources={},
            active_jobs=[],
            pending_jobs=[],
            model_catalogs={},
            hardware_catalog={},
        )

        index = build_deployment_x_index(snapshot, x_fields=["model_id"])

        self.assertEqual(index.by_rank, {})

    def test_idle_s1_does_not_fetch_catalogs(self):
        snapshot = ClusterResourceSnapshot(
            tick=1,
            resources={},
            active_jobs=[],
            pending_jobs=[],
            model_catalogs={},
            hardware_catalog={},
        )
        runner = TickRunner(
            evidence_store=object(),
            telemetry=_Telemetry(),
            cusum=object(),
            icp=object(),
            quadrant_validator=object(),
            confidence_service=SimpleNamespace(candidate_graph=_candidate_graph()),
            slow_loop=object(),
            dro=object(),
            mechanism_registry=object(),
            resource_map=_IdleResourceMap(),
            agent=object(),
            plan_validator=object(),
            candidate_graph=_candidate_graph(),
        )
        with self.assertRaisesRegex(RuntimeError, "S0 must assign a telemetry window"):
            runner.S1(TickContext(tick=1, cluster_snapshot=snapshot))
        ctx = _tick(snapshot)

        runner.S1(ctx)

        self.assertEqual(ctx.deployment_x.by_rank, {})

    def test_builds_rank_x_from_snapshot_and_catalog(self):
        snapshot = _snapshot()
        index = build_deployment_x_index(snapshot, x_fields=_x_fields())

        x = index.resolve("job_1", "rank_a")
        self.assertIsInstance(x, dict)

        self.assertEqual(x["gpu_mem_gb"], 80)
        self.assertEqual(x["gpu_tflops_fp16"], 989.5)
        self.assertEqual(x["internode_bandwidth_gbps"], 3200)
        self.assertEqual(x["request_arrival_rate"], 100)
        self.assertNotIn("multi_turn_avg_turns", x)
        self.assertEqual(x["total_token_budget"], 1000)
        self.assertEqual(x["deadline_hrs"], 2)
        self.assertEqual(x["num_nodes_per_chain"], 1)
        self.assertEqual(x["dp"], 2)
        self.assertEqual(x["sp"], 1)
        self.assertEqual(x["ep"], 1)
        self.assertEqual(x["cp"], 1)
        self.assertEqual(x["prefill_worker_count"], 0)
        self.assertEqual(x["decode_worker_count"], 0)
        self.assertEqual(
            {key: x[key] for key in _catalog_x_assertions()},
            _catalog_x_assertions(),
        )
        self.assertEqual(x["attn_heads_per_kv_head"], 8)
        self.assertAlmostEqual(x["bandwidth_per_param"], 3350 / 70)
        self.assertAlmostEqual(x["flops_per_param"], 989.5 / 70)
        planning = snapshot.get_job_detail("job_1").ranks["rank_a"].planning
        self.assertEqual(planning.predicted_y, {"p99_ttft_ms": 90.0})
        self.assertEqual(planning.predicted_v, {"kv_cache_util": 0.1})
        self.assertEqual(planning.prediction_lineage["deployment_id"], "deploy-a")
        self.assertNotIn("predicted_y", x)
        with self.assertRaises(ValueError):
            index.resolve("job_1")
        with self.assertRaises(KeyError):
            index.resolve("job_1", "missing_rank")

    def test_materializes_catalog_launch_config_for_gpu(self):
        config = materialize_launch_config(_model_catalogs()["Qwen/Qwen2.5-72B-Instruct"], "H100")

        self.assertEqual(
            config,
            {
                "engine_name": "vllm",
                "gpu_mem_util": 0.85,
                "prefix_cache_enabled": True,
                "max_model_len": 8192,
                "chunked_prefill_enabled": True,
                "max_num_seq": 256,
                "max_num_batched_tokens": 8192,
                "block_size": 16,
                "kv_cache_dtype": "auto",
            },
        )

    def test_missing_rank_id_is_contract_error(self):
        snapshot = _snapshot()
        rank = snapshot.job_intents["job_1"].ranks["rank_a"]
        rank.placement = replace(rank.placement, rank_id=None)

        with self.assertRaises(ValueError):
            build_deployment_x_index(snapshot, x_fields=_x_fields())

    def test_missing_hardware_catalog_produces_partial_x(self):
        snapshot = _snapshot()
        snapshot.hardware_catalog = {}
        features = build_deployment_x_index(snapshot, x_fields=_x_fields()).resolve(
            "job_1", "rank_a"
        )
        self.assertNotIn("gpu_mem_gb", features)
        self.assertEqual(features["request_arrival_rate"], 100.0)

    def test_s2_writes_deployment_x_without_telemetry_x(self):
        evidence_store = _EvidenceStore()
        mechanism_registry = _MechanismRegistry()
        runner = TickRunner(
            evidence_store=evidence_store,
            telemetry=_Telemetry(),
            cusum=_Cusum(),
            icp=object(),
            quadrant_validator=object(),
            confidence_service=SimpleNamespace(candidate_graph=_candidate_graph()),
            slow_loop=_SlowLoop(),
            dro=_Dro(),
            mechanism_registry=mechanism_registry,
            resource_map=_ResourceMap(),
            agent=object(),
            plan_validator=object(),
            candidate_graph=_candidate_graph(),
        )
        ctx = _tick(_snapshot())

        runner.S1(ctx)
        self.assertEqual(ctx.telemetry_diagnostics["expected_rank_count"], 1)
        self.assertEqual(ctx.telemetry_diagnostics["observed_rank_count"], 1)
        self.assertEqual(
            ctx.telemetry_diagnostics["observed_ranks"][0]["v_sample_counts"],
            {"kv_cache_util": 2, "depth_req_q": 2},
        )
        runner.S2(ctx)

        self.assertEqual(len(evidence_store.rows), 1)
        row = evidence_store.rows[0]
        self.assertEqual(row.rank_id, "rank_a")
        self.assertEqual(row.evidence_env_label, ENV_LABEL)
        self.assertEqual(row.x_snapshot["request_arrival_rate"], 100)
        self.assertEqual(row.x_snapshot["workload_type"], "online")
        self.assertEqual(row.x_snapshot["gpu_generation"], "Hopper")
        self.assertEqual(row.y_predicted, {"p99_ttft_ms": 90.0})
        self.assertEqual(row.v_predicted, {"kv_cache_util": 0.1})
        self.assertEqual(row.prediction_lineage["deployment_id"], "deploy-a")
        self.assertEqual(row.prediction_lineage["schema_version"], 3)
        self.assertEqual(mechanism_registry.context["type"], "online")
        self.assertEqual(mechanism_registry.context["request_arrival_rate"], 100)
        self.assertNotIn("job_id", mechanism_registry.context)
        self.assertNotIn("status", mechanism_registry.context)
        self.assertNotIn("health", mechanism_registry.context)

    def test_s2_applicability_requires_x_values_and_preserves_committed(self):
        registry = MechanismRegistry()
        exact_id = registry.add_mechanism(
            Mechanism(
                edge_ids=["tp->comm_overhead_pct"],
                scope={
                    "x": ["tp"],
                    "v": ["comm_overhead_pct"],
                    "workload_type": "online",
                    "conditions": [{"feature": "tp", "op": ">", "value": 1}],
                },
                narrative="Tensor parallel communication.",
            )
        )
        partial_id = registry.add_mechanism(
            Mechanism(
                edge_ids=["tp->comm_overhead_pct"],
                scope={
                    "x": ["tp", "unknown_knob"],
                    "v": ["comm_overhead_pct"],
                    "workload_type": "online",
                    "conditions": [{"feature": "unknown_knob", "op": ">", "value": 0}],
                },
                narrative="Partially known communication mechanism.",
            )
        )
        false_id = registry.add_mechanism(
            Mechanism(
                edge_ids=["peak_to_mean_ratio->depth_req_q"],
                scope={
                    "x": ["peak_to_mean_ratio"],
                    "v": ["depth_req_q"],
                    "workload_type": "online",
                    "conditions": [{"feature": "peak_to_mean_ratio", "op": ">", "value": 2}],
                },
                narrative="Only bursty workloads use this mechanism.",
            )
        )
        runner = TickRunner.__new__(TickRunner)
        runner.mechanism_registry = registry
        runner.candidate_graph = CandidateGraph(
            node_table={
                "tp": Node("tp", "X"),
                "comm_overhead_pct": Node("comm_overhead_pct", "V"),
                "peak_to_mean_ratio": Node("peak_to_mean_ratio", "X"),
                "depth_req_q": Node("depth_req_q", "V"),
            },
            edge_table={
                "tp->comm_overhead_pct": Edge(
                    "tp->comm_overhead_pct", "tp", "comm_overhead_pct", "X", "V"
                ),
                "peak_to_mean_ratio->depth_req_q": Edge(
                    "peak_to_mean_ratio->depth_req_q",
                    "peak_to_mean_ratio",
                    "depth_req_q",
                    "X",
                    "V",
                ),
            },
            edge_metadata_table={
                "tp->comm_overhead_pct": EdgeMetadata("tp->comm_overhead_pct"),
                "peak_to_mean_ratio->depth_req_q": EdgeMetadata("peak_to_mean_ratio->depth_req_q"),
            },
        )
        context = {"type": "online", "tp": 2, "peak_to_mean_ratio": 2}

        matched = {m.mechanism_id for m in runner._applicable_mechanisms(context, None)}
        committed = {m.mechanism_id for m in runner._applicable_mechanisms(context, false_id)}

        self.assertEqual(matched, {exact_id})
        self.assertEqual(committed, {exact_id, false_id})
        self.assertNotIn(partial_id, matched)

    def test_s2_records_mechanism_cusum_and_icp_diagnostics(self):
        graph, mechanism = _diagnostic_graph()
        evidence_store = _EvidenceStore()
        runner = TickRunner(
            evidence_store=evidence_store,
            telemetry=_Telemetry(),
            cusum=Cusum(),
            icp=ICP(),
            quadrant_validator=QuadrantValidator(),
            confidence_service=SimpleNamespace(candidate_graph=graph),
            slow_loop=_SlowLoop(),
            dro=_Dro(),
            mechanism_registry=_MechanismRegistry([mechanism]),
            resource_map=_ResourceMap(),
            agent=object(),
            plan_validator=object(),
            candidate_graph=graph,
        )
        ctx = _tick(_snapshot())

        runner.S1(ctx)
        runner.S2(ctx)

        diagnostic = ctx.mechanism_diagnostics[0]
        self.assertEqual(diagnostic["status"], "evaluated")
        self.assertEqual(diagnostic["q_label"].value, "Q4")
        self.assertEqual(diagnostic["cusum"]["V"][0]["name"], "kv_cache_util")
        self.assertEqual(diagnostic["cusum"]["V"][0]["observed"], [0.2, 0.3])
        self.assertEqual(diagnostic["cusum"]["V"][0]["predicted"], 0.1)
        self.assertTrue(diagnostic["cusum"]["V"][0]["fired"])
        self.assertEqual(diagnostic["icp"][0]["result"].value, "undecided")
        self.assertEqual(diagnostic["icp"][0]["reason"], "no_evidence")

    def test_s2_partially_evaluates_bundle_without_rewarding_missing_axis(self):
        graph, mechanism = _diagnostic_graph()
        evidence_store = _EvidenceStore()
        runner = TickRunner(
            evidence_store=evidence_store,
            telemetry=_Telemetry(),
            cusum=Cusum(),
            icp=ICP(),
            quadrant_validator=QuadrantValidator(),
            confidence_service=SimpleNamespace(candidate_graph=graph),
            slow_loop=_SlowLoop(),
            dro=_Dro(),
            mechanism_registry=_MechanismRegistry([mechanism]),
            resource_map=_ResourceMap(),
            agent=object(),
            plan_validator=object(),
            candidate_graph=graph,
        )
        ctx = _tick(_snapshot())

        runner.S1(ctx)
        ctx.cluster_snapshot.get_job_detail("job_1").ranks["rank_a"].planning.predicted_v = {}
        runner.S2(ctx)

        diagnostic = ctx.mechanism_diagnostics[0]
        row = evidence_store.rows[0]
        self.assertEqual(diagnostic["status"], "partially_evaluated")
        self.assertIsNone(diagnostic["v_verdict"])
        self.assertEqual(diagnostic["y_verdict"], "diverged")
        self.assertIsNone(row.q_label_per_mechanism[mechanism.mechanism_id])
        self.assertEqual(
            row.cusum_per_mechanism[mechanism.mechanism_id][1].value,
            "diverged",
        )

    def test_s2_computes_icp_once_per_unique_edge_per_tick(self):
        graph, mechanism = _diagnostic_graph()
        snapshot = _snapshot()
        ranks = snapshot.job_intents["job_1"].ranks
        ranks["rank_a"].placement = replace(ranks["rank_a"].placement, rank_traffic_share=0.5)
        ranks["rank_b"] = deepcopy(ranks["rank_a"])
        ranks["rank_b"].placement = replace(ranks["rank_b"].placement, rank_id="rank_b")

        class TwoRankCollector(_Telemetry):
            def collect_telemetry(self, **kwargs):
                observations = super().collect_telemetry(**kwargs)
                observations["job_1", "rank_b"] = observations["job_1", "rank_a"]
                return observations

        class CountingICP:
            def __init__(self):
                self.calls = []

            def compute_icp_details_per_edge(self, edge, evidence_store, before_tick=None):
                self.calls.append((edge.edge_id, before_tick))
                return {
                    "edge_id": edge.edge_id,
                    "result": ICPResult.UNDECIDED,
                    "reason": "no_evidence",
                }

        icp = CountingICP()
        runner = TickRunner(
            evidence_store=_EvidenceStore(),
            telemetry=TwoRankCollector(),
            cusum=Cusum(),
            icp=icp,
            quadrant_validator=QuadrantValidator(),
            confidence_service=SimpleNamespace(candidate_graph=graph),
            slow_loop=_SlowLoop(),
            dro=_Dro(),
            mechanism_registry=_MechanismRegistry([mechanism]),
            resource_map=_ResourceMap(),
            agent=object(),
            plan_validator=object(),
            candidate_graph=graph,
        )
        ctx = _tick(snapshot, tick=3)

        runner.S1(ctx)
        runner.S2(ctx)

        self.assertEqual(
            sorted(icp.calls),
            sorted((edge_id, 3) for edge_id in mechanism.edge_ids),
        )

    def test_s2_only_learns_semantically_comparable_online_outcomes(self):
        def observe_at_depth(depth, *, partial_throughput=False):
            snapshot = _snapshot()
            for entry in snapshot.job_intents["job_1"].ranks.values():
                entry.planning.predicted_y.update(
                    throughput_token_per_sec=100.0,
                    p99_tpot_ms=5.0,
                )

            class SemanticTelemetry(_Telemetry):
                def collect_telemetry(self, **kwargs):
                    return {
                        ("job_1", "rank_a"): RankObservations(
                            v={"depth_req_q": np.array([depth])} if depth is not None else {},
                            y={
                                "throughput_token_per_sec": np.array([1.0]),
                                "p99_ttft_ms": np.array([50.0]),
                                "p99_tpot_ms": np.array([10.0]),
                            },
                            timestamps={
                                key: np.array([END.timestamp()])
                                for key in (
                                    "depth_req_q",
                                    "throughput_token_per_sec",
                                    "p99_ttft_ms",
                                    "p99_tpot_ms",
                                )
                            },
                            warnings=("throughput query returned partial data",)
                            if partial_throughput
                            else (),
                            partial_fields={"throughput_token_per_sec"}
                            if partial_throughput
                            else set(),
                        )
                    }

            graph = _candidate_graph()
            graph.node_table["throughput_token_per_sec"] = Node("throughput_token_per_sec", "Y")
            graph.node_table["p99_tpot_ms"] = Node("p99_tpot_ms", "Y")
            runner = TickRunner(
                evidence_store=_EvidenceStore(),
                telemetry=SemanticTelemetry(),
                cusum=Cusum(),
                icp=ICP(),
                quadrant_validator=QuadrantValidator(),
                confidence_service=SimpleNamespace(candidate_graph=graph),
                slow_loop=_SlowLoop(),
                dro=_Dro(),
                mechanism_registry=_MechanismRegistry(),
                resource_map=_ResourceMap(),
                agent=object(),
                plan_validator=object(),
                candidate_graph=graph,
            )
            ctx = _tick(snapshot)
            runner.S1(ctx)
            runner.S2(ctx)
            return ctx

        idle = observe_at_depth(0.0).evidence_rows[0]
        queued = observe_at_depth(100.0).evidence_rows[0]
        unknown = observe_at_depth(None).evidence_rows[0]

        self.assertNotIn("throughput_token_per_sec", idle.residuals_per_y)
        self.assertIn("p99_ttft_ms", idle.residuals_per_y)
        self.assertIn("throughput_token_per_sec", queued.residuals_per_y)
        self.assertNotIn("p99_ttft_ms", queued.residuals_per_y)
        self.assertNotIn("p99_tpot_ms", queued.residuals_per_y)
        self.assertEqual(unknown.residuals_per_y, {})

        partial = observe_at_depth(1.0, partial_throughput=True)
        row = partial.evidence_rows[0]
        self.assertEqual(row.y_observed_mean["throughput_token_per_sec"], 1.0)
        self.assertNotIn("throughput_token_per_sec", row.residuals_per_y)
        self.assertIsNone(partial.active_health["job_1"]["observed"]["throughput_token_per_sec"])
        self.assertEqual(
            partial.telemetry_diagnostics["query_messages"][0]["partial_fields"],
            ["throughput_token_per_sec"],
        )

    def test_s3_records_confidence_and_slow_dro_diagnostics(self):
        graph, mechanism = _diagnostic_graph()
        registry = MechanismRegistry(
            mechanism_table={mechanism.mechanism_id: mechanism},
            mechanism_metadata_table={
                mechanism.mechanism_id: MechanismMetadata(mechanism.mechanism_id)
            },
        )
        confidence = ConfidenceService(graph, registry)
        dro = DRO()
        slow_loop = _S3SlowLoop(dro)
        runner = TickRunner(
            evidence_store=object(),
            telemetry=object(),
            cusum=object(),
            icp=object(),
            quadrant_validator=object(),
            confidence_service=confidence,
            slow_loop=slow_loop,
            dro=dro,
            mechanism_registry=registry,
            resource_map=object(),
            agent=object(),
            plan_validator=object(),
            candidate_graph=graph,
            recalibrate_every=0,
        )
        ctx = TickContext(
            tick=1,
            evidence_rows=[
                SimpleNamespace(
                    key=(1, "job_1", "rank_a"),
                    job_id="job_1",
                    rank_id="rank_a",
                    evidence_env_label=ENV_LABEL,
                    q_label_per_mechanism={mechanism.mechanism_id: Quadrant.Q4},
                    icp_result_per_edge=dict.fromkeys(mechanism.edge_ids, ICPResult.UNDECIDED),
                    residuals_per_y={"p99_ttft_ms": np.array([0.0])},
                    y_observed_mean={"p99_ttft_ms": 100.0},
                    y_predicted={"p99_ttft_ms": 100.0},
                    prediction_lineage={
                        "decision_dro_band": {
                            "p99_ttft_ms": {
                                "point": 100.0,
                                "lower": 99.85,
                                "upper": 100.15,
                            }
                        },
                        "decision_required_objectives": ["p99_ttft_ms"],
                    },
                )
            ],
        )

        runner._update_learning(ctx)

        confidence_change = ctx.confidence_diagnostics[0]
        self.assertEqual(confidence_change["mechanism"]["before"]["beta"], 1.0)
        self.assertEqual(confidence_change["mechanism"]["delta"], {"alpha": 0.0, "beta": 1.5})
        self.assertEqual(confidence_change["mechanism"]["after"]["beta"], 2.5)
        self.assertEqual(confidence_change["edges"][0]["icp_result"], "undecided")
        self.assertEqual(confidence_change["edges"][0]["delta"], {"alpha": 0.0, "beta": 0.5})

        slow_change = ctx.slow_update_diagnostics
        self.assertEqual(slow_change["before"]["beta_t"], 0.5)
        self.assertEqual(slow_change["after"]["beta_t"], 0.6)
        self.assertEqual(slow_change["dro"]["coverage"]["inside_rows"], 1)
        self.assertAlmostEqual(slow_change["dro"]["before"]["epsilon"], 0.15)
        self.assertAlmostEqual(slow_change["dro"]["after"]["epsilon"], 0.1425)

    def test_s3_penalizes_partial_divergence_without_claiming_q4(self):
        graph, mechanism = _diagnostic_graph()
        registry = MechanismRegistry(
            mechanism_table={mechanism.mechanism_id: mechanism},
            mechanism_metadata_table={
                mechanism.mechanism_id: MechanismMetadata(mechanism.mechanism_id)
            },
        )
        confidence = ConfidenceService(graph, registry)
        dro = DRO()
        runner = TickRunner(
            evidence_store=object(),
            telemetry=object(),
            cusum=object(),
            icp=object(),
            quadrant_validator=object(),
            confidence_service=confidence,
            slow_loop=_S3SlowLoop(dro),
            dro=dro,
            mechanism_registry=registry,
            resource_map=object(),
            agent=object(),
            plan_validator=object(),
            candidate_graph=graph,
            recalibrate_every=0,
        )
        ctx = TickContext(
            tick=1,
            evidence_rows=[
                SimpleNamespace(
                    key=(1, "job_1", "rank_a"),
                    job_id="job_1",
                    rank_id="rank_a",
                    evidence_env_label=ENV_LABEL,
                    q_label_per_mechanism={mechanism.mechanism_id: None},
                    cusum_per_mechanism={mechanism.mechanism_id: (None, CusumResult.DIVERGED)},
                    residuals_per_v={"kv_cache_util": np.array([0.1])},
                    residuals_per_y={"p99_ttft_ms": np.array([10.0])},
                    icp_result_per_edge={},
                    y_observed_mean={"p99_ttft_ms": 110.0},
                    y_predicted={"p99_ttft_ms": 100.0},
                    prediction_lineage=None,
                )
            ],
        )

        runner._update_learning(ctx)

        metadata = registry.mechanism_metadata_table[mechanism.mechanism_id]
        self.assertEqual(metadata.alpha, 1.0)
        self.assertEqual(metadata.beta, 1.5)
        self.assertEqual(metadata.q_histogram["Q4"], 0)
        self.assertTrue(ctx.confidence_diagnostics[0]["partial_divergence"])


class _Telemetry:
    def collect_telemetry(self, *, snapshot, start, end):
        assert (start, end) == (START, END)
        if "job_1" not in snapshot.job_intents:
            return {}
        return {
            ("job_1", "rank_a"): RankObservations(
                v={"kv_cache_util": np.array([0.2, 0.3]), "depth_req_q": np.zeros(2)},
                y={"p99_ttft_ms": np.array([100.0, 110.0])},
                timestamps={
                    key: np.array([END.timestamp() - 10, END.timestamp()])
                    for key in ("kv_cache_util", "depth_req_q", "p99_ttft_ms")
                },
            )
        }


class _EvidenceStore:
    def __init__(self):
        self.rows = []

    def write_tick(self, rows):
        self.rows.extend(rows)

    def get_rows_for_edge(self, edge_id, *, before_tick=None):
        return []


class _SlowLoop:
    def __init__(self):
        self.typical_ranges = {}

    def get_sss_wt(self):
        return {}

    def get_sss_z_star_t(self):
        return {}

    def get_sss_cusum_params_v(self):
        return {}

    def get_sss_cusum_params_y(self):
        return {}


class _S3SlowLoop:
    def __init__(self, dro):
        self.dro = dro
        self.state = SimpleNamespace(
            w_t={"p99_ttft_ms": 1.0},
            z_star_t={"p99_ttft_ms": 100.0},
            lambda_swit=0.05,
            beta_t=0.5,
            B_t=1,
            epsilon_dro=0.15,
            regret_slope=0.0,
            q1_rate=0.0,
            observed_swap_rate=0.0,
            observed_coverage=0.9,
            cusum_params_v={},
            cusum_params_y={},
            tick=0,
        )

    @staticmethod
    def anneal_targets(tick):
        return {"target_swap_rate": 0.1, "target_slope": 0.1}

    def slow_update_all(
        self,
        tick,
        observed_swap_rate,
        observed_coverage,
        r2_gradient,
        target_overrides,
    ):
        self.state.tick = tick
        self.state.observed_swap_rate = observed_swap_rate
        self.state.observed_coverage = observed_coverage
        self.state.beta_t = 0.6
        self.state.B_t = 10
        self.state.lambda_swit = 0.04
        self.state.epsilon_dro = self.dro.update_epsilon_dro(
            self.state.epsilon_dro, observed_coverage
        )
        return self.state


class _Cusum:
    def cusum_params_per_v(self, name, residuals):
        return 0.0, 1.0


class _Dro:
    def append_residual_history(self, pred_y, obs_y):
        pass


class _MechanismRegistry:
    def __init__(self, mechanisms=()):
        self.mechanisms = list(mechanisms)

    def find_applicable(self, context):
        self.context = context
        return [(mechanism, 1.0) for mechanism in self.mechanisms]


class _ResourceMap:
    def reconcile_job_statuses(self, snapshot):
        pass

    def hardware_catalog(self):
        raise AssertionError("S1 must use the captured hardware catalog")

    def model_catalog(self, model_id):
        raise AssertionError("S1 must use the captured model catalogs")


class _IdleResourceMap:
    def hardware_catalog(self):
        raise AssertionError("idle S1 must not fetch hardware catalog")

    def model_catalog(self, model_id):
        raise AssertionError("idle S1 must not fetch model catalog")


if __name__ == "__main__":
    unittest.main()
