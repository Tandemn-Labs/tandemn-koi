import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, patch

from resource_fixtures import planning_snapshot as ClusterResourceSnapshot
from resource_fixtures import rank as planned_rank
from src.agent.core.candidate_graph import CandidateGraph
from src.agent.core.mechanism_registry import MechanismRegistry
from src.agent.learning.slow_loop import SlowState
from src.agent.prediction.surrogate import (
    SurrogateExecutionError,
    SurrogateMemoryNoFit,
    SurrogateUnsupportedConfig,
)
from src.agent.tools import legacy_agent_tools as agent_tools
from src.core.models import (
    Edge,
    EdgeMetadata,
    Mechanism,
    Node,
    PlanAction,
    RankPlanningView,
    target_key,
)
from src.system.infra.resource_map import ResourceMapManager


def _proposed_rank(
    *,
    cluster,
    node,
    tp=1,
    pp=1,
    maximum=1,
    minimum=None,
    rank_id=None,
    mechanism_id=None,
    planning=None,
    **launch,
):
    if isinstance(cluster, (list, tuple)):
        cluster = "|".join(cluster)
    return planned_rank(
        cluster=cluster,
        node=node,
        tp=tp,
        pp=pp,
        maximum=maximum,
        minimum=maximum if minimum is None else minimum,
        rank_id=rank_id,
        mechanism_id=mechanism_id,
        planning=planning,
        **launch,
    ).to_dict()


class _DRO:
    def compute_dro_band(self, y_hat, *, epsilon_dro):
        return {}


class _ResourceMap(ResourceMapManager):
    def snapshot(self):
        return _Snapshot()

    def resources_summary(self):
        return {
            "reserved|aws|us-east-1|use1-az1|H100": {
                "free": 8,
                "gpu_type": "H100",
                "pools": [
                    {
                        "instance_type": "p5.48xlarge",
                        "gpu_type": "H100",
                        "gpus_per_instance": 8,
                        "fabric_type": "efa",
                    }
                ],
            }
        }

    def hardware_catalog(self):
        return {
            "regions": [
                {
                    "cloud": "aws",
                    "region": "us-east-1",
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
                            "network": {"network_cards": [{"peak_bandwidth_gbps": 3200}]},
                        }
                    ],
                }
            ]
        }

    def rank_allocation_summary(self, rank, resources=None):
        gpus = rank.gpus_per_chain()
        return {
            "allocation_kind": "gpu",
            "instance_type": rank.placement.node_type_id,
            "gpus_per_unit": gpus,
            "price_per_unit_hour": None,
            "capacity_per_replica": gpus,
        }

    def model_catalog(self, model_id):
        return {
            "model_id": model_id,
            "model_params_b": 70.0,
            "hidden_size": 8192,
            "engine_name": "vllm",
            "max_num_seq": [{"gpu_type": "H100", "value": 256}],
            "max_num_batched_tokens": [{"gpu_type": "H100", "value": 8192}],
            "block_size": [{"gpu_type": "H100", "value": 16}],
            "kv_cache_dtype": [{"gpu_type": "H100", "value": "auto"}],
        }


class _EvidenceStore:
    def get_rows_for_job(self, job_id, *, limit=None, measured_only=False):
        return []

    def retrieve_similar_rows(self, job_features, top_k=10):
        return []


class _MechanismRegistry:
    def find_applicable(self, context, require_x_overlap=True):
        return []


class _ConfidenceService:
    pass


class _RecordingSurrogate:
    def __init__(self):
        self.calls = []

    def compose_prediction(
        self, job_config, job_features, candidate_graph, method=("AIC_Direct",), scenario="mean"
    ):
        self.calls.append((dict(job_config), dict(job_features)))
        return (
            {
                "p99_ttft_ms": 10.0,
                "p99_tpot_ms": 1.0,
                "throughput_token_per_sec": 1000.0,
            },
            {"kv_cache_util": 0.4},
        )

    def compose_prediction_with_trace(
        self,
        job_config,
        job_features,
        candidate_graph,
        method=("AIC_Direct",),
        scenario="mean",
        as_of_timestamp_utc=None,
    ):
        y_hat, v_hat = self.compose_prediction(
            job_config, job_features, candidate_graph, method=method, scenario=scenario
        )
        return (
            y_hat,
            v_hat,
            {
                "schema_version": 3,
                "raw": {"y_hat": y_hat, "v_hat": v_hat},
                "backends": {"primary": {"version": "recording-v1", "y_hat": y_hat}},
                "fusion": {"status": "insufficient_evidence", "lower_throughput": None},
                "calibration": {"offsets_y": {}},
            },
        )


class AgentToolsSmokeTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.multiple(
                agent_tools._CTX, cluster_snapshot=_Snapshot(), slow_state=SlowState(tick=1)
            )
        )

    def test_rank_prediction_payload_attaches_allocation_price(self):
        manager = ResourceMapManager()
        catalogs = _ResourceMap()
        resources = catalogs.resources_summary()
        env = "reserved|aws|us-east-1|use1-az1|H100"
        resources[env]["pools"][0].update(price_per_instance_hour=55.04, free=8)
        snapshot = _Snapshot(resources)
        rank = RankPlanningView.from_dict(_proposed_rank(cluster=env, node="p5.48xlarge", tp=8))
        features = {
            "kind": "online",
            "model_id": "Qwen/Qwen2.5-72B-Instruct",
            "request_arrival_rate": 1.0,
            "isl_token_avg": 100,
            "osl_token_avg": 100,
        }
        with (
            patch.multiple(
                agent_tools._CTX,
                resource_map=manager,
                cluster_snapshot=snapshot,
                surrogate=_RecordingSurrogate(),
                candidate_graph=object(),
                dro=_DRO(),
            ),
            patch.object(
                manager, "snapshot_resource_map", side_effect=AssertionError("fresh resource read")
            ) as read,
            patch.object(
                manager, "snapshot_resource_state", side_effect=AssertionError("snapshot refresh")
            ) as refresh,
        ):
            payload = agent_tools._rank_prediction_payload(rank, job_id="job_1")
            sized = agent_tools.size_ladder(
                [rank.to_dict()], features, target_tps=100, job_id="job_1"
            )
            pricing = agent_tools._switch_pricing_map()
            simulation = agent_tools.simulate_allocation(
                {"actions": [{"job_id": "job_1", "type": "place", "ladder": [rank.to_dict()]}]}
            )
            read.assert_not_called()
            refresh.assert_not_called()
        self.assertEqual(payload["job_config"]["price_per_hour"], 55.04)
        self.assertEqual(payload["job_config"]["gpu_mem_gb"], 80)
        self.assertEqual(payload["job_config"]["model_params_b"], 70)
        self.assertEqual(len(sized["ranks"]), 1)
        key = target_key((env, "default", "p5.48xlarge"))
        self.assertEqual(pricing[key]["by_instance_type"]["p5.48xlarge"], 55.04)
        self.assertTrue(simulation["feasible"])
        self.assertEqual(simulation["remaining"][key], [0])
        self.assertEqual(resources[env]["free"], 8)
        self.assertEqual(resources[env]["pools"][0]["free"], 8)

    def test_resource_tools_require_a_snapshot_each_tick(self):
        manager = Mock()
        with patch.object(agent_tools._CTX, "resource_map", manager):
            agent_tools._CTX.cluster_snapshot = None
            with self.assertRaisesRegex(RuntimeError, "cluster_snapshot"):
                agent_tools.get_resource_map()
            snapshot = _Snapshot({})
            agent_tools.bind_tools(cluster_snapshot=snapshot)
            self.assertIs(agent_tools._snapshot(), snapshot)
            self.assertEqual(agent_tools.get_resource_map(), {})
            agent_tools.reset_tick_caches()
            with self.assertRaisesRegex(RuntimeError, "cluster_snapshot"):
                agent_tools.get_resource_map()
            manager.snapshot.assert_not_called()
            manager.resources_summary.assert_not_called()

    def test_set_new_mechanisms_uses_canonical_validation(self):
        xv = Edge("tp->kv_cache_util", "tp", "kv_cache_util", "X", "V")
        vy = Edge(
            "kv_cache_util->p99_tpot_ms",
            "kv_cache_util",
            "p99_tpot_ms",
            "V",
            "Y",
        )
        graph = CandidateGraph(
            {
                "tp": Node("tp", "X"),
                "kv_cache_util": Node("kv_cache_util", "V"),
                "p99_tpot_ms": Node("p99_tpot_ms", "Y"),
            },
            {xv.edge_id: xv, vy.edge_id: vy},
            {
                xv.edge_id: EdgeMetadata(xv.edge_id),
                vy.edge_id: EdgeMetadata(vy.edge_id),
            },
        )
        registry = MechanismRegistry()

        class Confidence:
            def __init__(self):
                self.seeded = []

            def seed_new_mechanism_confidence(self, mechanism_id):
                self.seeded.append(mechanism_id)
                return 0.5

        confidence = Confidence()
        saved = (
            agent_tools._CTX.candidate_graph,
            agent_tools._CTX.mechanism_registry,
            agent_tools._CTX.confidence_service,
        )
        try:
            agent_tools._CTX.candidate_graph = graph
            agent_tools._CTX.mechanism_registry = registry
            agent_tools._CTX.confidence_service = confidence
            empty = agent_tools.set_new_mechanisms(
                [],
                {"x": ["tp"], "v": ["kv_cache_util"]},
                "Empty bundle.",
            )
            malformed = agent_tools.set_new_mechanisms(
                [xv.edge_id],
                {
                    "x": ["tp"],
                    "v": ["kv_cache_util"],
                    "conditions": [{"feature": "tp", "op": "!=", "value": 1}],
                },
                "Malformed condition.",
            )
            set_scope = agent_tools.set_new_mechanisms(
                [xv.edge_id, vy.edge_id],
                {"x": {"tp"}, "v": ["kv_cache_util"]},
                "Non-serializable scope.",
            )
            valid = agent_tools.set_new_mechanisms(
                [xv.edge_id, vy.edge_id],
                {
                    "x": ["tp"],
                    "v": ["kv_cache_util"],
                    "workload_type": "online",
                    "model_type": "any",
                },
                "Tensor parallelism changes KV pressure and TPOT.",
            )
        finally:
            (
                agent_tools._CTX.candidate_graph,
                agent_tools._CTX.mechanism_registry,
                agent_tools._CTX.confidence_service,
            ) = saved

        self.assertFalse(empty["ok"])
        self.assertFalse(malformed["ok"])
        self.assertFalse(set_scope["ok"])
        self.assertEqual(len(registry.mechanism_table), 1)
        self.assertTrue(valid["ok"])
        self.assertEqual(confidence.seeded, [valid["mechanism_id"]])
        stored = registry.get_mechanism(valid["mechanism_id"])
        self.assertEqual(
            stored.scope,
            {
                "x": ["tp"],
                "v": ["kv_cache_util"],
                "workload_type": "online",
                "model_type": "any",
                "conditions": [],
            },
        )
        self.assertEqual(
            registry.match_scope(stored, {"kind": "online", "type": "online", "tp": 2})["quality"],
            "exact",
        )

    def test_get_scope_uses_condition_values(self):
        registry = MechanismRegistry()
        prefix = Mechanism(
            edge_ids=["prefix_cache_enabled->kvcache_hit_rate"],
            scope={
                "x": ["prefix_cache_enabled", "shared_prefix_length_avg"],
                "v": ["kvcache_hit_rate"],
                "workload_type": "online",
                "conditions": [{"feature": "shared_prefix_length_avg", "op": ">", "value": 256}],
            },
            narrative="Shared prefixes can benefit from prefix caching.",
        )
        burst = Mechanism(
            edge_ids=["peak_to_mean_ratio->depth_req_q"],
            scope={
                "x": ["peak_to_mean_ratio"],
                "v": ["depth_req_q"],
                "workload_type": "online",
                "conditions": [{"feature": "peak_to_mean_ratio", "op": ">", "value": 2}],
            },
            narrative="Bursts build queues.",
        )
        prefix_id = registry.add_mechanism(prefix)
        registry.add_mechanism(burst)

        class Confidence:
            @staticmethod
            def get_mechanism_confidence(mechanism_id):
                return 0.5

            @staticmethod
            def get_mechanism_visit_count(mechanism_id):
                return 0

        saved = (agent_tools._CTX.mechanism_registry, agent_tools._CTX.confidence_service)
        try:
            agent_tools.bind_tools(mechanism_registry=registry, confidence_service=Confidence())
            matches = agent_tools.get_scope(
                {
                    "kind": "online",
                    "type": "online",
                    "shared_prefix_length_avg": 500,
                    "peak_to_mean_ratio": 2,
                }
            )
        finally:
            agent_tools._CTX.mechanism_registry, agent_tools._CTX.confidence_service = saved

        self.assertEqual([match["mechanism_id"] for match in matches], [prefix_id])
        self.assertEqual(matches[0]["match_quality"], "partial")

    def test_get_applicable_mechanisms_uses_rank_dp(self):
        registry = MechanismRegistry()
        mechanism_id = registry.add_mechanism(
            Mechanism(
                edge_ids=["dp->depth_req_q"],
                scope={
                    "x": ["dp", "request_arrival_rate", "priority_class"],
                    "v": ["depth_req_q"],
                    "workload_type": "online",
                },
                narrative="Replica count trades cost for queueing latency.",
            )
        )

        class Confidence:
            @staticmethod
            def get_mechanism_confidence(mechanism_id):
                return 0.5

            @staticmethod
            def get_mechanism_visit_count(mechanism_id):
                return 0

        saved = (
            agent_tools._CTX.mechanism_registry,
            agent_tools._CTX.confidence_service,
            agent_tools._CTX.resource_map,
        )
        try:
            agent_tools._CTX.mechanism_registry = registry
            agent_tools._CTX.confidence_service = Confidence()
            agent_tools._CTX.resource_map = None
            agent_tools._CTX.cluster_snapshot.job_intents["job_1"].job.update(
                request_arrival_rate=1.0, priority_class="STANDARD"
            )
            matches = agent_tools.get_applicable_mechanisms(
                _proposed_rank(
                    cluster="reserved|aws|us-east-1|use1-az1|H100",
                    node="p5.48xlarge",
                    maximum=4,
                ),
                job_id="job_1",
            )
        finally:
            (
                agent_tools._CTX.mechanism_registry,
                agent_tools._CTX.confidence_service,
                agent_tools._CTX.resource_map,
            ) = saved

        self.assertEqual([match["mechanism_id"] for match in matches], [mechanism_id])
        self.assertEqual(matches[0]["match_quality"], "exact")

    def test_get_influencing_knobs_attaches_structured_scope_matches(self):
        graph = CandidateGraph(
            {
                "tp": Node("tp", "X"),
                "kv_cache_util": Node("kv_cache_util", "V"),
                "p99_tpot_ms": Node("p99_tpot_ms", "Y"),
            },
            {
                "tp->kv_cache_util": Edge("tp->kv_cache_util", "tp", "kv_cache_util", "X", "V"),
                "kv_cache_util->p99_tpot_ms": Edge(
                    "kv_cache_util->p99_tpot_ms",
                    "kv_cache_util",
                    "p99_tpot_ms",
                    "V",
                    "Y",
                ),
            },
            {
                edge_id: EdgeMetadata(edge_id=edge_id)
                for edge_id in ("tp->kv_cache_util", "kv_cache_util->p99_tpot_ms")
            },
        )
        registry = MechanismRegistry()
        partial_id = registry.add_mechanism(
            Mechanism(
                edge_ids=["tp->kv_cache_util"],
                scope={
                    "x": ["tp"],
                    "v": ["kv_cache_util"],
                    "workload_type": "online",
                    "conditions": [{"feature": "tp", "op": ">", "value": 1}],
                },
                narrative="Tensor parallelism changes KV pressure.",
            )
        )
        registry.add_mechanism(
            Mechanism(
                edge_ids=["tp->kv_cache_util"],
                scope={
                    "x": ["peak_to_mean_ratio"],
                    "v": ["kv_cache_util"],
                    "workload_type": "online",
                    "conditions": [{"feature": "peak_to_mean_ratio", "op": ">", "value": 2}],
                },
                narrative="Only bursty workloads use this mechanism.",
            )
        )

        class Confidence:
            @staticmethod
            def get_edge_confidence(edge_id):
                return 0.8

        saved = (
            agent_tools._CTX.candidate_graph,
            agent_tools._CTX.confidence_service,
            agent_tools._CTX.mechanism_registry,
        )
        try:
            agent_tools._CTX.candidate_graph = graph
            agent_tools._CTX.confidence_service = Confidence()
            agent_tools._CTX.mechanism_registry = registry
            knobs = agent_tools.get_influencing_knobs(
                {"kind": "online", "type": "online", "peak_to_mean_ratio": 2},
                "p99_tpot_ms",
            )
        finally:
            (
                agent_tools._CTX.candidate_graph,
                agent_tools._CTX.confidence_service,
                agent_tools._CTX.mechanism_registry,
            ) = saved

        self.assertEqual(knobs[0]["knob"], "tp")
        self.assertEqual(knobs[0]["mechanisms"], [partial_id])

    def test_size_ladder_caps_each_instance_pool(self):
        env = "reserved|aws|us-east-1|us-east-1b|L40S"

        class MixedResourceMap(ResourceMapManager):
            def resources_summary(self):
                return {
                    env: {
                        "free": 16,
                        "gpu_type": "L40S",
                        "pools": [
                            {
                                "instance_type": "g6e.xlarge",
                                "gpus_per_instance": 1,
                                "free_instances": 4,
                                "free": 4,
                            },
                            {
                                "instance_type": "g6e.12xlarge",
                                "gpus_per_instance": 4,
                                "free_instances": 3,
                                "free": 12,
                            },
                        ],
                    }
                }

            def rank_allocation_summary(self, rank, resources=None):
                info = (resources or self.resources_summary())[env]
                pool = next(
                    pool
                    for pool in info["pools"]
                    if pool["instance_type"] == rank.placement.node_type_id
                )
                return {
                    "allocation_kind": "instance",
                    "instance_type": pool["instance_type"],
                    "gpus_per_unit": pool["gpus_per_instance"],
                    "price_per_unit_hour": None,
                    "capacity_per_replica": pool["gpus_per_instance"],
                    "free_capacity_gpus": pool["free"],
                    "engine_gpus": rank.gpus_per_chain(),
                }

        saved_context = {
            name: getattr(agent_tools._CTX, name)
            for name in ("resource_map", "surrogate", "candidate_graph", "dro")
        }
        saved_payload = agent_tools._rank_prediction_payload
        saved_predict = agent_tools._predict_outcome_core
        try:
            agent_tools.bind_tools(
                resource_map=MixedResourceMap(),
                cluster_snapshot=_Snapshot(MixedResourceMap().resources_summary()),
                surrogate=object(),
                candidate_graph=object(),
                dro=_DRO(),
            )
            agent_tools._rank_prediction_payload = lambda rank, **_kwargs: {
                "job_config": {},
                "job_features": {},
            }
            agent_tools._predict_outcome_core = lambda config, features, **_kwargs: {
                "y_hat": {
                    "p99_ttft_ms": 10.0,
                    "p99_tpot_ms": 1.0,
                    "throughput_token_per_sec": 1000.0,
                }
            }
            features = {
                "kind": "online",
                "type": "online",
                "target_p99_ttft_ms": 100.0,
                "target_p99_tpot_ms": 10.0,
            }

            result = agent_tools.size_ladder(
                [
                    _proposed_rank(cluster=env, node="g6e.xlarge"),
                    _proposed_rank(cluster=env, node="g6e.12xlarge", tp=2),
                ],
                features,
                target_tps=10_000,
                job_id="job_1",
            )

            self.assertEqual(
                [rank["max_replicas_by_capacity"] for rank in result["per_rank"]], [4, 6]
            )
            self.assertEqual([rank["placement"]["max_chains"] for rank in result["ranks"]], [1, 1])
            self.assertAlmostEqual(
                sum(rank["placement"]["rank_traffic_share"] for rank in result["ranks"]),
                1.0,
            )

            shared = agent_tools.size_ladder(
                [_proposed_rank(cluster=env, node="g6e.12xlarge", tp=2) for _ in range(2)],
                features,
                target_tps=10_000,
                job_id="job_1",
            )
            self.assertEqual(
                [rank["max_replicas_by_capacity"] for rank in shared["per_rank"]], [6, 6]
            )
            self.assertEqual([rank["placement"]["max_chains"] for rank in shared["ranks"]], [1, 1])
        finally:
            agent_tools._rank_prediction_payload = saved_payload
            agent_tools._predict_outcome_core = saved_predict
            for name, value in saved_context.items():
                setattr(agent_tools._CTX, name, value)

    def test_size_ladder_marks_aic_memory_preflight_failure_physical_no_fit(self):
        env = "reserved|aws|us-east-1|us-east-1b|H100"

        class ResourceMap(ResourceMapManager):
            def resources_summary(self):
                return {
                    env: {
                        "free": 1,
                        "gpu_type": "H100",
                        "pools": [
                            {
                                "instance_type": "p5.4xlarge",
                                "gpus_per_instance": 1,
                                "free_instances": 1,
                                "free": 1,
                            }
                        ],
                    }
                }

            def rank_allocation_summary(self, rank, resources=None):
                return {
                    "allocation_kind": "instance",
                    "instance_type": "p5.4xlarge",
                    "gpus_per_unit": 1,
                    "price_per_unit_hour": 6.88,
                    "capacity_per_replica": 1,
                    "free_capacity_gpus": 1,
                    "engine_gpus": rank.gpus_per_chain(),
                }

        class FailingSurrogate:
            @staticmethod
            def compose_prediction(**_kwargs):
                raise SurrogateMemoryNoFit("AIC memory preflight no-fit: no KV budget")

        saved_context = {
            name: getattr(agent_tools._CTX, name)
            for name in ("resource_map", "surrogate", "candidate_graph", "dro")
        }
        saved_payload = agent_tools._rank_prediction_payload
        try:
            agent_tools.bind_tools(
                resource_map=ResourceMap(),
                cluster_snapshot=_Snapshot(ResourceMap().resources_summary()),
                surrogate=FailingSurrogate(),
                candidate_graph=object(),
                dro=_DRO(),
            )
            agent_tools._rank_prediction_payload = lambda rank, **_kwargs: {
                "job_config": {},
                "job_features": {},
            }

            result = agent_tools.size_ladder(
                [_proposed_rank(cluster=env, node="p5.4xlarge")],
                {
                    "kind": "online",
                    "type": "online",
                    "target_p99_ttft_ms": 100.0,
                    "target_p99_tpot_ms": 10.0,
                },
                target_tps=100,
                job_id="job_1",
            )
        finally:
            agent_tools._rank_prediction_payload = saved_payload
            for name, value in saved_context.items():
                setattr(agent_tools._CTX, name, value)

        self.assertEqual(result["ranks"], [])
        self.assertEqual(result["candidate_kind"], "rejected")
        self.assertEqual(result["failure_status"], "physical_no_fit")
        self.assertEqual(result["per_rank"][0]["max_chains"], 0)
        self.assertEqual(result["per_rank"][0]["failure_status"], "physical_no_fit")
        self.assertIn(
            "AIC memory preflight no-fit", result["per_rank"][0]["physical_violations"][0]
        )
        self.assertEqual(
            agent_tools._online_sizing_rejection(
                result,
                {"kind": "online", "type": "online", "target_p99_ttft_ms": 100.0},
            )[0],
            "physical_no_fit",
        )

    def test_size_ladder_rejects_known_memory_no_fit_before_surrogate_call(self):
        saved_context = {
            name: getattr(agent_tools._CTX, name)
            for name in ("resource_map", "surrogate", "candidate_graph", "dro")
        }
        saved_payload = agent_tools._rank_prediction_payload
        saved_predict = agent_tools._predict_outcome_core
        calls = []
        try:
            agent_tools.bind_tools(
                resource_map=_ResourceMap(),
                surrogate=object(),
                candidate_graph=object(),
                dro=_DRO(),
            )
            agent_tools._rank_prediction_payload = lambda rank, **_kwargs: {
                "job_config": {
                    "model_id": "too-large",
                    "model_params_b": 100,
                    "weight_quantization_bits": 16,
                    "gpu_type": "H100",
                    "gpu_mem_gb": 80,
                    "gpu_mem_util": 0.9,
                    "tp": 1,
                    "pp": 1,
                },
                "job_features": {},
            }
            agent_tools._predict_outcome_core = lambda *_args, **_kwargs: calls.append(True)

            result = agent_tools.size_ladder(
                [
                    _proposed_rank(
                        cluster="reserved|aws|us-east-1|use1-az1|H100",
                        node="p5.48xlarge",
                    )
                ],
                {"kind": "batch", "type": "batch"},
                target_tps=100,
                job_id="job_1",
            )
        finally:
            agent_tools._rank_prediction_payload = saved_payload
            agent_tools._predict_outcome_core = saved_predict
            for name, value in saved_context.items():
                setattr(agent_tools._CTX, name, value)

        self.assertEqual(calls, [])
        self.assertEqual(result["failure_status"], "physical_no_fit")

    def test_size_ladder_keeps_unsupported_prediction_out_of_physical_failures(self):
        class UnsupportedSurrogate:
            @staticmethod
            def compose_prediction(**_kwargs):
                raise SurrogateUnsupportedConfig("AIC has no supported profile")

        saved_context = {
            name: getattr(agent_tools._CTX, name)
            for name in ("resource_map", "surrogate", "candidate_graph", "dro")
        }
        saved_payload = agent_tools._rank_prediction_payload
        try:
            agent_tools.bind_tools(
                resource_map=_ResourceMap(),
                surrogate=UnsupportedSurrogate(),
                candidate_graph=object(),
                dro=_DRO(),
            )
            agent_tools._rank_prediction_payload = lambda rank, **_kwargs: {
                "job_config": {},
                "job_features": {},
            }
            features = {
                "kind": "online",
                "type": "online",
                "target_p99_ttft_ms": 100.0,
                "target_p99_tpot_ms": 10.0,
            }
            result = agent_tools.size_ladder(
                [
                    _proposed_rank(
                        cluster="reserved|aws|us-east-1|use1-az1|H100",
                        node="p5.48xlarge",
                    )
                ],
                features,
                target_tps=100,
                job_id="job_1",
            )
        finally:
            agent_tools._rank_prediction_payload = saved_payload
            for name, value in saved_context.items():
                setattr(agent_tools._CTX, name, value)

        self.assertEqual(len(result["ranks"]), 1)
        self.assertEqual(result["ranks"][0]["placement"]["max_chains"], 1)
        self.assertEqual(result["candidate_kind"], "exploratory")
        self.assertEqual(result["failure_status"], "unsupported_prediction")
        self.assertEqual(result["per_rank"][0]["failure_status"], "unsupported_prediction")
        self.assertEqual(result["per_rank"][0]["physical_violations"], [])
        self.assertEqual(
            result["per_rank"][0]["prediction_failures"],
            [
                {
                    "status": "unsupported_prediction",
                    "reason": "AIC has no supported profile",
                }
            ],
        )
        self.assertIsNone(agent_tools._online_sizing_rejection(result, features))

    def test_score_one_frame_reports_invalid_config_before_prediction(self):
        result = agent_tools._score_one_frame(
            "job",
            "slice",
            {
                "placement": {
                    "cluster_id": "reserved|aws|us-east-1|use1-az1|H100",
                    "pool_id": "default",
                    "node_type_id": "p5.48xlarge",
                    "tensor_parallelism": 0,
                    "pipeline_parallelism": 1,
                    "min_chains": 1,
                    "max_chains": 1,
                },
                "planning": {},
            },
            {},
        )

        self.assertIsNone(result["candidate"])
        self.assertEqual(result["diag"]["status"], "invalid_config")
        self.assertIn("positive integer", result["diag"]["reason"])

    def test_size_ladder_reports_no_pool_capacity_without_prediction(self):
        class EmptyResourceMap(_ResourceMap):
            def resources_summary(self):
                resources = super().resources_summary()
                resources["reserved|aws|us-east-1|use1-az1|H100"]["free"] = 0
                return resources

        class UnusedSurrogate:
            @staticmethod
            def compose_prediction(**_kwargs):
                raise AssertionError("surrogate should not run without pool capacity")

        saved_context = {
            name: getattr(agent_tools._CTX, name)
            for name in ("resource_map", "surrogate", "candidate_graph", "dro")
        }
        saved_payload = agent_tools._rank_prediction_payload
        try:
            agent_tools.bind_tools(
                resource_map=EmptyResourceMap(),
                cluster_snapshot=_Snapshot(EmptyResourceMap().resources_summary()),
                surrogate=UnusedSurrogate(),
                candidate_graph=object(),
                dro=_DRO(),
            )
            agent_tools._rank_prediction_payload = lambda rank, **_kwargs: {
                "job_config": {},
                "job_features": {},
            }
            features = {
                "kind": "online",
                "type": "online",
                "target_p99_ttft_ms": 100.0,
                "target_p99_tpot_ms": 10.0,
            }
            result = agent_tools.size_ladder(
                [
                    _proposed_rank(
                        cluster="reserved|aws|us-east-1|use1-az1|H100",
                        node="p5.48xlarge",
                    )
                ],
                features,
                target_tps=100,
                job_id="job_1",
            )
        finally:
            agent_tools._rank_prediction_payload = saved_payload
            for name, value in saved_context.items():
                setattr(agent_tools._CTX, name, value)

        self.assertEqual(result["ranks"], [])
        self.assertEqual(result["failure_status"], "no_pool_capacity")
        self.assertIn("cannot fit", result["failure_reason"])
        self.assertEqual(result["per_rank"][0]["failure_status"], "no_pool_capacity")
        self.assertEqual(result["per_rank"][0]["prediction_failures"], [])
        self.assertEqual(result["per_rank"][0]["physical_violations"][0]["code"], "pod_no_fit")
        self.assertEqual(
            agent_tools._online_sizing_rejection(result, features)[0],
            "no_pool_capacity",
        )

    def test_size_ladder_reports_surrogate_execution_error_as_prediction_failed(self):
        class FailingSurrogate:
            @staticmethod
            def compose_prediction(**_kwargs):
                raise SurrogateExecutionError("AIC database unavailable")

        saved_context = {
            name: getattr(agent_tools._CTX, name)
            for name in ("resource_map", "surrogate", "candidate_graph", "dro")
        }
        saved_payload = agent_tools._rank_prediction_payload
        try:
            agent_tools.bind_tools(
                resource_map=_ResourceMap(),
                surrogate=FailingSurrogate(),
                candidate_graph=object(),
                dro=_DRO(),
            )
            agent_tools._rank_prediction_payload = lambda rank, **_kwargs: {
                "job_config": {},
                "job_features": {},
            }
            features = {
                "kind": "online",
                "type": "online",
                "target_p99_ttft_ms": 100.0,
                "target_p99_tpot_ms": 10.0,
            }
            result = agent_tools.size_ladder(
                [
                    _proposed_rank(
                        cluster="reserved|aws|us-east-1|use1-az1|H100",
                        node="p5.48xlarge",
                    )
                ],
                features,
                target_tps=100,
                job_id="job_1",
            )
        finally:
            agent_tools._rank_prediction_payload = saved_payload
            for name, value in saved_context.items():
                setattr(agent_tools._CTX, name, value)

        self.assertEqual(result["failure_status"], "prediction_failed")
        self.assertEqual(result["failure_reason"], "AIC database unavailable")
        self.assertEqual(result["candidate_kind"], "exploratory")
        self.assertEqual(len(result["ranks"]), 1)
        self.assertEqual(result["per_rank"][0]["physical_violations"], [])
        self.assertIsNone(agent_tools._online_sizing_rejection(result, features))

    def test_size_ladder_classifies_unusable_prediction_outputs(self):
        saved_context = {
            name: getattr(agent_tools._CTX, name)
            for name in ("resource_map", "surrogate", "candidate_graph", "dro")
        }
        saved_payload = agent_tools._rank_prediction_payload
        saved_predict = agent_tools._predict_outcome_core
        features = {
            "kind": "online",
            "type": "online",
            "target_p99_ttft_ms": 100.0,
            "target_p99_tpot_ms": 10.0,
        }
        try:
            agent_tools.bind_tools(
                resource_map=_ResourceMap(),
                surrogate=object(),
                candidate_graph=object(),
                dro=_DRO(),
            )
            agent_tools._rank_prediction_payload = lambda rank, **_kwargs: {
                "job_config": {},
                "job_features": {},
            }
            cases = (
                (
                    {
                        "y_hat": {},
                        "prediction_lineage": {
                            "backends": {
                                "primary": {
                                    "status": "failed",
                                    "metadata": {"error": "AIC runtime unavailable"},
                                }
                            }
                        },
                    },
                    "prediction_failed",
                    "AIC runtime unavailable",
                ),
                (
                    {
                        "y_hat": {},
                        "prediction_lineage": {"backends": {"primary": {"status": "success"}}},
                    },
                    "prediction_empty",
                    "surrogate prediction returned no Y values",
                ),
                (
                    {"y_hat": {"p99_ttft_ms": 10.0, "p99_tpot_ms": 1.0}},
                    "prediction_incomplete",
                    "surrogate prediction omitted throughput_token_per_sec",
                ),
                (
                    {
                        "y_hat": {
                            "throughput_token_per_sec": 0.0,
                            "p99_ttft_ms": 10.0,
                            "p99_tpot_ms": 1.0,
                        }
                    },
                    "zero_predicted_capacity",
                    "surrogate predicted unusable throughput 0.0",
                ),
            )
            for prediction, expected_status, expected_reason in cases:
                with self.subTest(status=expected_status):
                    agent_tools._predict_outcome_core = (
                        lambda config, values, result=prediction, **_kwargs: result
                    )
                    result = agent_tools.size_ladder(
                        [
                            _proposed_rank(
                                cluster="reserved|aws|us-east-1|use1-az1|H100",
                                node="p5.48xlarge",
                            )
                        ],
                        features,
                        target_tps=100,
                        job_id="job_1",
                    )
                    self.assertEqual(result["failure_status"], expected_status)
                    self.assertEqual(result["failure_reason"], expected_reason)
                    self.assertEqual(result["candidate_kind"], "exploratory")
                    self.assertEqual(len(result["ranks"]), 1)
                    self.assertIsNone(agent_tools._online_sizing_rejection(result, features))
        finally:
            agent_tools._rank_prediction_payload = saved_payload
            agent_tools._predict_outcome_core = saved_predict
            for name, value in saved_context.items():
                setattr(agent_tools._CTX, name, value)

    def test_size_ladder_does_not_treat_missing_fallback_latency_as_zero(self):
        saved_context = {
            name: getattr(agent_tools._CTX, name)
            for name in ("resource_map", "surrogate", "candidate_graph", "dro")
        }
        saved_payload = agent_tools._rank_prediction_payload
        saved_predict = agent_tools._predict_outcome_core
        try:
            agent_tools.bind_tools(
                resource_map=_ResourceMap(),
                surrogate=object(),
                candidate_graph=object(),
                dro=_DRO(),
            )
            agent_tools._rank_prediction_payload = lambda rank, **_kwargs: {
                "job_config": {},
                "job_features": {},
            }
            agent_tools._predict_outcome_core = lambda config, features, **_kwargs: {
                "y_hat": {"throughput_token_per_sec": 1000.0}
            }

            result = agent_tools.size_ladder(
                [
                    _proposed_rank(
                        cluster="reserved|aws|us-east-1|use1-az1|H100",
                        node="p5.48xlarge",
                        rank_id="rank-fallback",
                    )
                ],
                {
                    "kind": "online",
                    "type": "online",
                    "target_p99_ttft_ms": 100.0,
                    "target_p99_tpot_ms": 10.0,
                },
                target_tps=100.0,
                job_id="job_1",
            )
        finally:
            agent_tools._rank_prediction_payload = saved_payload
            agent_tools._predict_outcome_core = saved_predict
            for name, value in saved_context.items():
                setattr(agent_tools._CTX, name, value)

        self.assertFalse(result["meets_target"])
        self.assertFalse(result["per_rank"][0]["slo_ok"])
        self.assertEqual(result["failure_status"], "prediction_incomplete")
        self.assertEqual(result["candidate_kind"], "exploratory")
        self.assertIn("omitted a declared", result["per_rank"][0]["reason"])

    def test_budget_book_tracks_and_enforces_instance_pools(self):
        env = "reserved|aws|us-east-1|us-east-1b|L40S"
        resources = {
            env: {
                "free": 16,
                "total": 16,
                "gpu_type": "L40S",
                "pools": [
                    {
                        "instance_type": "g6e.xlarge",
                        "gpus_per_instance": 1,
                        "free_instances": 4,
                        "free": 4,
                    },
                    {
                        "instance_type": "g6e.12xlarge",
                        "gpus_per_instance": 4,
                        "free_instances": 3,
                        "free": 12,
                    },
                ],
            }
        }
        snapshot = ClusterResourceSnapshot(
            tick=1,
            resources=resources,
            active_jobs=[],
            pending_jobs=[
                {"job_id": "job_1", "status": "queued"},
                {"job_id": "job_2", "status": "queued"},
            ],
            model_catalogs={},
            hardware_catalog={},
        )

        class BudgetResourceMap(ResourceMapManager):
            def snapshot(self):
                return snapshot

        saved = {
            name: getattr(agent_tools._CTX, name)
            for name in (
                "resource_map",
                "slow_state",
                "user_envelopes",
                "validated_budget_book",
                "cluster_snapshot",
            )
        }
        try:
            agent_tools._CTX.resource_map = BudgetResourceMap()
            agent_tools._CTX.slow_state = SlowState(tick=1, B_t=10)
            agent_tools._CTX.user_envelopes = None
            agent_tools._CTX.cluster_snapshot = snapshot
            book = agent_tools.allocate_budget_book()
            slice_ = book["job_budgets"]["job_1"]
            small = target_key((env, "default", "g6e.xlarge"))
            large = target_key((env, "default", "g6e.12xlarge"))
            capacity = {small: 4, large: 12}

            self.assertEqual(
                agent_tools.get_user_envelopes(),
                {"allowed_envs": list(capacity), "denied_envs": [], "hard_quota": capacity},
            )
            for job_budget in book["job_budgets"].values():
                self.assertNotIn("user_id", job_budget)
                self.assertEqual(job_budget["env_budget"], capacity)
            self.assertTrue(agent_tools.validate_budget_book(book)["ok"])

            legacy_book = {"job_budgets": {"job_1": {"env_budget": {large: 16}}}}
            legacy_result = agent_tools.validate_budget_book(legacy_book)
            self.assertFalse(legacy_result["ok"])
            self.assertTrue(any("exceeds free capacity" in v for v in legacy_result["violations"]))

            split_book = {
                "job_budgets": {
                    job_id: {
                        "env_budget": {large: 8},
                    }
                    for job_id in ("job_1", "job_2")
                }
            }
            split_result = agent_tools.validate_budget_book(split_book)
            self.assertTrue(split_result["ok"])

            unknown_target = agent_tools.validate_budget_book(
                {
                    "job_budgets": {
                        "job_1": {"env_budget": {target_key(("missing", "default", "gpu")): 0}}
                    }
                }
            )
            self.assertFalse(unknown_target["ok"])
            self.assertTrue(any("is not allowed" in v for v in unknown_target["violations"]))

            action = PlanAction.from_dict(
                {
                    "job_id": "job_1",
                    "type": "place",
                    "ladder": [_proposed_rank(cluster=env, node="g6e.12xlarge", tp=2, maximum=7)],
                }
            )
            self.assertIn(
                "cannot fit",
                agent_tools._budget_violations(action, slice_)[0],
            )
        finally:
            for name, value in saved.items():
                setattr(agent_tools._CTX, name, value)

    def test_size_ladder_threads_rank_env_and_job_model_to_surrogate(self):
        saved = {
            name: getattr(agent_tools._CTX, name)
            for name in ("resource_map", "surrogate", "candidate_graph", "dro")
        }
        surrogate = _RecordingSurrogate()
        try:
            agent_tools.bind_tools(
                resource_map=_ResourceMap(),
                surrogate=surrogate,
                candidate_graph=object(),
                dro=_DRO(),
            )
            result = agent_tools.size_ladder(
                ranks=[
                    _proposed_rank(
                        cluster="reserved|aws|us-east-1|use1-az1|H100",
                        node="p5.48xlarge",
                        maximum=2,
                        minimum=1,
                        max_num_seq=1,
                        block_size=1,
                    )
                ],
                job_features={
                    "model_id": "meta-llama/Llama-3.1-8B-Instruct",
                    "kind": "online",
                    "type": "online",
                    "request_arrival_rate": 1.0,
                    "output_len_tokens_avg": 100.0,
                    "headroom_factor": 1.0,
                    "target_p99_ttft_ms": 100.0,
                    "target_p99_tpot_ms": 10.0,
                    "max_num_batched_tokens": 1,
                },
                job_id="job_1",
            )

            self.assertTrue(result["meets_target"])
            job_config, job_features = surrogate.calls[0]
            self.assertEqual(job_config["model_id"], "meta-llama/Llama-3.1-8B-Instruct")
            self.assertEqual(job_config["model_params_b"], 70.0)
            self.assertEqual(job_config["hidden_size"], 8192)
            self.assertEqual(job_config["max_num_seq"], 1)
            self.assertEqual(job_config["max_num_batched_tokens"], 8192)
            self.assertEqual(job_config["block_size"], 1)
            self.assertEqual(job_config["gpu_mem_gb"], 80)
            self.assertEqual(job_config["gpu_bandwidth_gbps"], 3350)
            self.assertEqual(job_config["interconnect_type"], "efa")
            self.assertEqual(job_config["dp"], 2)
            self.assertEqual(job_config["gpu_count"], 1)
            self.assertEqual(result["ranks"][0]["placement"]["min_chains"], 1)
            self.assertEqual(result["ranks"][0]["placement"]["max_chains"], 2)
            self.assertEqual(job_config["gpu_type"], "H100")
            self.assertEqual(job_config["market"], "reserved")
            self.assertEqual(job_config["cloud"], "aws")
            self.assertEqual(job_config["region"], "us-east-1")
            self.assertEqual(job_config["zone"], "use1-az1")
            self.assertEqual(job_config["instance_type"], "p5.48xlarge")
            self.assertEqual(job_features, {})
        finally:
            for name, value in saved.items():
                setattr(agent_tools._CTX, name, value)

    def test_predict_outcome_rejects_arbitrary_flat_x_inputs(self):
        saved = {
            name: getattr(agent_tools._CTX, name)
            for name in ("surrogate", "candidate_graph", "dro")
        }
        surrogate = _RecordingSurrogate()
        try:
            agent_tools.bind_tools(surrogate=surrogate, candidate_graph=object(), dro=_DRO())
            with self.assertRaises(ValueError):
                agent_tools.predict_outcome(
                    {
                        "job_config": {"model_id": "model", "max_num_seq": 1, "block_size": 1},
                        "job_features": {"max_num_batched_tokens": 1},
                    },
                    job_id="job_1",
                )
            self.assertEqual(surrogate.calls, [])
        finally:
            for name, value in saved.items():
                setattr(agent_tools._CTX, name, value)

    def test_predictions_are_cached_by_scenario_without_recharging_budget(self):
        class ScenarioSurrogate:
            def __init__(self):
                self.calls = []

            def compose_prediction(self, **kwargs):
                scenario = kwargs["scenario"]
                self.calls.append((scenario, kwargs["method"]))
                return ({"throughput_token_per_sec": 10.0 if scenario == "mean" else 20.0}, {})

        saved = {
            name: getattr(agent_tools._CTX, name)
            for name in ("surrogate", "candidate_graph", "dro")
        }
        surrogate = ScenarioSurrogate()
        dro = Mock(epsilon=0.05)
        dro.compute_dro_band.return_value = {}
        agent_tools._CTX.slow_state.epsilon_dro = 0.37
        saved_calls = agent_tools._surrogate_calls
        saved_cache = dict(agent_tools._prediction_cache)
        try:
            agent_tools.bind_tools(surrogate=surrogate, candidate_graph=object(), dro=dro)
            agent_tools._surrogate_calls = 0
            agent_tools._prediction_cache.clear()
            mean = agent_tools._predict_outcome_core({}, {}, scenario="mean")
            peak = agent_tools._predict_outcome_core({}, {}, scenario="peak")
            stress = agent_tools._predict_outcome_core({}, {}, scenario="peak_all_multiturn_stress")
            mean_cached = agent_tools._predict_outcome_core({}, {}, scenario="mean")
            agent_tools.compute_slo_dro({"p99_ttft_ms": 10}, {"p99_ttft_ms": 9})
            calls_after = agent_tools._surrogate_calls
        finally:
            agent_tools._surrogate_calls = saved_calls
            agent_tools._prediction_cache.clear()
            agent_tools._prediction_cache.update(saved_cache)
            for name, value in saved.items():
                setattr(agent_tools._CTX, name, value)

        self.assertEqual(mean["y_hat"]["throughput_token_per_sec"], 10.0)
        self.assertEqual(peak["y_hat"]["throughput_token_per_sec"], 20.0)
        self.assertEqual(stress["y_hat"]["throughput_token_per_sec"], 20.0)
        self.assertEqual(mean_cached["y_hat"]["throughput_token_per_sec"], 10.0)
        self.assertEqual(
            {call.kwargs["epsilon_dro"] for call in dro.compute_dro_band.call_args_list}, {0.37}
        )
        self.assertEqual(dro.dro_chance_constraint.call_args.kwargs["epsilon_dro"], 0.37)
        self.assertEqual(calls_after, 2)
        self.assertEqual(
            surrogate.calls,
            [
                ("mean", ("AIC_Direct",)),
                ("peak", ("AIC_Direct",)),
                ("peak_all_multiturn_stress", ("AIC_Direct",)),
            ],
        )

    def test_composer_trace_is_logged_once_per_cache_miss(self):
        class TraceLogger:
            def __init__(self):
                self.calls = []

            def persist_surrogate_prediction(self, trace, *, tick=None):
                self.calls.append((trace, tick))

        saved = {
            name: getattr(agent_tools._CTX, name)
            for name in ("surrogate", "candidate_graph", "dro", "trace_logger", "cluster_snapshot")
        }
        logger = TraceLogger()
        try:
            agent_tools.bind_tools(
                surrogate=_RecordingSurrogate(),
                candidate_graph=object(),
                dro=_DRO(),
                trace_logger=logger,
                cluster_snapshot=type("Snapshot", (), {"tick": 7})(),
            )
            agent_tools._prediction_cache.clear()
            agent_tools._predict_outcome_core({}, {}, scenario="peak")
            agent_tools._predict_outcome_core({}, {}, scenario="peak")
        finally:
            agent_tools._prediction_cache.clear()
            for name, value in saved.items():
                setattr(agent_tools._CTX, name, value)

        self.assertEqual(len(logger.calls), 1)
        self.assertEqual(logger.calls[0][0]["schema_version"], 3)
        self.assertEqual(logger.calls[0][1], 7)

    def test_surrogate_calls_are_serialized(self):
        class SlowSurrogate:
            def __init__(self):
                self.active = 0
                self.max_active = 0
                self.calls = 0

            def compose_prediction(self, **_kwargs):
                self.active += 1
                self.max_active = max(self.max_active, self.active)
                self.calls += 1
                time.sleep(0.01)
                self.active -= 1
                return ({"throughput_token_per_sec": 1.0}, {})

        saved = {
            name: getattr(agent_tools._CTX, name)
            for name in ("surrogate", "candidate_graph", "dro")
        }
        saved_calls = agent_tools._surrogate_calls
        surrogate = SlowSurrogate()
        saved_cache = dict(agent_tools._prediction_cache)
        try:
            agent_tools.bind_tools(surrogate=surrogate, candidate_graph=object(), dro=_DRO())
            agent_tools._surrogate_calls = 0
            agent_tools._prediction_cache.clear()
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(lambda _: agent_tools._predict_outcome_core({}, {}), range(4)))
        finally:
            agent_tools._surrogate_calls = saved_calls
            agent_tools._prediction_cache.clear()
            agent_tools._prediction_cache.update(saved_cache)
            for name, value in saved.items():
                setattr(agent_tools._CTX, name, value)

        self.assertEqual(surrogate.calls, 1)
        self.assertEqual(surrogate.max_active, 1)

    def test_multiturn_stress_diagnostic_skip_and_failure_are_non_selecting(self):
        action = {"sigma": 7.0, "meets_target": True, "ladder": []}
        agent_tools._attach_peak_multiturn_stress(action, {"multi_turn_ratio": 0})
        self.assertNotIn("selection_diagnostics", action)

        def fail_stress(*_args, **_kwargs):
            raise SurrogateExecutionError("stress replay failed")

        saved_predict = agent_tools._predict_outcome_core
        saved_payload = agent_tools._rank_prediction_payload
        try:
            agent_tools._predict_outcome_core = fail_stress
            agent_tools._rank_prediction_payload = lambda rank, **_kwargs: {
                "job_config": {},
                "job_features": {},
            }
            stressed = {
                "job_id": "job_1",
                "sigma": 7.0,
                "meets_target": True,
                "ladder": [
                    _proposed_rank(
                        cluster="reserved|aws|us-east-1|use1-az1|H100",
                        node="p5.48xlarge",
                    )
                ],
            }
            agent_tools._attach_peak_multiturn_stress(stressed, {"multi_turn_ratio": 0.5})
        finally:
            agent_tools._predict_outcome_core = saved_predict
            agent_tools._rank_prediction_payload = saved_payload

        diag = stressed["selection_diagnostics"]["peak_all_multiturn_stress"]
        self.assertEqual(stressed["sigma"], 7.0)
        self.assertTrue(stressed["meets_target"])
        self.assertEqual(len(stressed["ladder"]), 1)
        self.assertIn("stress replay failed", diag["error"])

        stress_calls = []

        def predict_stress(*_args, **kwargs):
            stress_calls.append(kwargs)
            return {
                "y_hat_raw": {
                    "p99_ttft_ms": 11.0,
                    "p99_tpot_ms": 2.0,
                    "throughput_token_per_sec": 33.0,
                },
                "v_hat": {"completed_requests": 21},
            }

        ok = {"job_id": "job_1", "sigma": 7.0, "meets_target": True, "ladder": stressed["ladder"]}
        saved_predict = agent_tools._predict_outcome_core
        saved_payload = agent_tools._rank_prediction_payload
        try:
            agent_tools._predict_outcome_core = predict_stress
            agent_tools._rank_prediction_payload = lambda rank, **_kwargs: {
                "job_config": {},
                "job_features": {},
            }
            agent_tools._attach_peak_multiturn_stress(ok, {"multi_turn_ratio": 0.5})
        finally:
            agent_tools._predict_outcome_core = saved_predict
            agent_tools._rank_prediction_payload = saved_payload

        ok_diag = ok["selection_diagnostics"]["peak_all_multiturn_stress"]
        self.assertEqual(ok_diag["p99_ttft_ms"], 11.0)
        self.assertEqual(ok_diag["p99_tpot_ms"], 2.0)
        self.assertEqual(ok_diag["throughput_token_per_sec"], 33.0)
        self.assertEqual(ok_diag["completed_requests"], 21)
        self.assertIsNone(ok_diag["error"])
        self.assertEqual(stress_calls[0]["method"], ("AIC_Direct",))
        self.assertEqual(stress_calls[0]["scenario"], "peak_all_multiturn_stress")

    def test_predict_outcome_derives_gpu_type_from_placement(self):
        saved = {
            name: getattr(agent_tools._CTX, name)
            for name in ("surrogate", "candidate_graph", "dro")
        }
        surrogate = _RecordingSurrogate()
        try:
            agent_tools.bind_tools(surrogate=surrogate, candidate_graph=object(), dro=_DRO())
            agent_tools.predict_outcome(
                _proposed_rank(cluster="reserved|aws|us-east-1|use1-az1|H100", node="p5.48xlarge"),
                env=["reserved", "aws", "us-east-1", "use1-az1", "wrong"],
                job_id="job_1",
            )

            job_config, _job_features = surrogate.calls[0]
            self.assertEqual(job_config["gpu_type"], "H100")
        finally:
            for name, value in saved.items():
                setattr(agent_tools._CTX, name, value)

    def test_eig_materialization_uses_committed_mechanisms_only(self):
        class Registry:
            def __init__(self):
                self.mechanisms = {
                    "M_test": type("Mechanism", (), {"mechanism_id": "M_test"})(),
                    "M_unrelated": type("Mechanism", (), {"mechanism_id": "M_unrelated"})(),
                }

            def get_mechanism(self, mechanism_id):
                return self.mechanisms[mechanism_id]

        saved = agent_tools._CTX.mechanism_registry
        registry = Registry()
        try:
            agent_tools.bind_tools(mechanism_registry=registry)
            ladder = agent_tools._materialize_ladder(
                [
                    _proposed_rank(
                        cluster="reserved|aws|us-east-1|use1-az1|H100",
                        node="p5.48xlarge",
                        mechanism_id="M_test",
                        max_num_seq=1,
                        block_size=1,
                    )
                ]
            )

            self.assertEqual(ladder.ranks[0].config["tp"], 1)
            self.assertEqual(ladder.ranks[0].config["max_num_seq"], 1)
            self.assertEqual(
                [mechanism.mechanism_id for mechanism in ladder.applicable_mechanisms],
                ["M_test"],
            )
            with self.assertRaisesRegex(ValueError, "unknown mechanism_id"):
                proposed = _proposed_rank(
                    cluster="reserved|aws|us-east-1|use1-az1|H100",
                    node="p5.48xlarge",
                    mechanism_id="M_missing",
                )
                agent_tools._materialize_ladder([proposed])
        finally:
            agent_tools._CTX.mechanism_registry = saved

    def test_get_job_brief_includes_model_catalog(self):
        saved = {
            name: getattr(agent_tools._CTX, name)
            for name in (
                "resource_map",
                "evidence_store",
                "mechanism_registry",
                "confidence_service",
            )
        }
        try:
            agent_tools.bind_tools(
                resource_map=_ResourceMap(),
                evidence_store=_EvidenceStore(),
                mechanism_registry=_MechanismRegistry(),
                confidence_service=_ConfidenceService(),
            )
            brief = agent_tools.get_job_brief("job_1")

            self.assertNotIn("user_id", brief)
            self.assertEqual(brief["job"]["model_id"], "meta-llama/Llama-3.1-8B-Instruct")
            self.assertEqual(brief["model_catalog"]["model_params_b"], 70.0)
            self.assertNotIn("model_params_b", brief["job"])
            self.assertEqual(brief["mechanism_candidates"], [])
            self.assertNotIn("applicable_mechanisms", brief)
        finally:
            for name, value in saved.items():
                setattr(agent_tools._CTX, name, value)

    def test_switch_cost_adapter_uses_maximum_chain_count(self):
        rank = RankPlanningView.from_dict(
            _proposed_rank(
                cluster="reserved|aws|us-east-1|use1-az1|H100",
                node="p5.48xlarge",
                maximum=3,
                minimum=1,
                planning={"chain_id": "rank-shape"},
            )
        )
        for value in (rank, rank.to_dict()):
            chain = agent_tools._materialize_chain_list([value])[0]
            self.assertEqual(chain.n_replicas, 3)
            self.assertEqual(chain.chain_id, "rank-shape")
            self.assertIs(agent_tools._materialize_chain_list([chain])[0], chain)

    def test_stamp_plan_predictions_writes_raw_rank_predictions(self):
        saved = {
            name: getattr(agent_tools._CTX, name)
            for name in ("surrogate", "candidate_graph", "dro")
        }
        try:
            agent_tools.bind_tools(
                surrogate=_RecordingSurrogate(),
                candidate_graph=object(),
                dro=_DRO(),
            )
            snapshot = _Snapshot()
            agent_tools._CTX.cluster_snapshot = None
            plan = agent_tools.stamp_plan_predictions(
                {
                    "actions": [
                        {
                            "job_id": "job_1",
                            "type": "place",
                            "service_class": "supported",
                            "ladder": [
                                _proposed_rank(
                                    cluster="reserved|aws|us-east-1|use1-az1|H100",
                                    node="p5.48xlarge",
                                )
                            ],
                        }
                    ]
                },
                snapshot,
            )

            rank = plan.actions[0].ladder[0]
            self.assertEqual(rank.planning.predicted_y["p99_ttft_ms"], 10.0)
            self.assertEqual(rank.planning.predicted_v, {"kv_cache_util": 0.4})
            self.assertEqual(rank.planning.prediction_lineage["schema_version"], 3)
            self.assertEqual(rank.planning.prediction_lineage["service_class"], "supported")
            self.assertTrue(rank.planning.prediction_lineage["deployment_id"].startswith("deploy:"))
        finally:
            for name, value in saved.items():
                setattr(agent_tools._CTX, name, value)


def _Snapshot(resources=None):
    catalogs = _ResourceMap()
    return ClusterResourceSnapshot(
        1,
        resources if resources is not None else catalogs.resources_summary(),
        [],
        [{"job_id": "job_1", "kind": "online", "model_id": "meta-llama/Llama-3.1-8B-Instruct"}],
        model_catalogs={
            model_id: catalogs.model_catalog(model_id)
            for model_id in ("meta-llama/Llama-3.1-8B-Instruct", "Qwen/Qwen2.5-72B-Instruct")
        },
        hardware_catalog=catalogs.hardware_catalog(),
    )


if __name__ == "__main__":
    unittest.main()
