import unittest
from copy import deepcopy
from dataclasses import fields, replace
from unittest.mock import patch

from pydantic import ValidationError
from resource_fixtures import observe, rank, resource_map, snapshot
from src.deployment_x import (
    DeploymentX,
    assemble_deployment_x,
    build_deployment_x,
)
from src.system.api.schemas import JobSubmission
from tandemn.resourcemap.v1alpha1 import resource_map_pb2


class TypedDeploymentXSmokeTests(unittest.TestCase):
    def setUp(self):
        self.snapshot = snapshot(
            {
                "job": {
                    "request_arrival_rate": 100.0,
                    "total_token_budget": 1000,
                    "target_p99_ttft_ms": 200.0,
                    "target_p99_tpot_ms": 40.0,
                    "max_concurrent_streaming": 20.0,
                    "scheduling_policy": "fcfs",
                    "router_policy": "kv_aware",
                }
            }
        )
        self.placement = rank(
            tp=4,
            pp=2,
            maximum=3,
            rank_traffic_share=0.4,
            engine_name="vllm",
            max_num_seq=17,
            max_num_batched_tokens=1024,
            block_size=16,
            kv_cache_dtype="auto",
        ).placement

    def assemble(self, placement=None):
        return assemble_deployment_x(
            snapshot=self.snapshot,
            job_id="job",
            placement=placement if placement is not None else self.placement,
        )

    def export(self, placement=None):
        return build_deployment_x(self.assemble(placement))

    def test_assembly_is_typed_and_excludes_planning_metadata(self):
        self.snapshot.job_intents["job"].job.update(
            health={"dead": True},
            predicted_y={"throughput_token_per_sec": 999},
            mechanism_id="not-x",
            extra_args=["--custom-option", "exact token"],
        )
        x = self.assemble()
        self.assertIsInstance(x.job, JobSubmission)
        self.assertIsInstance(x.cluster, resource_map_pb2.ClusterIdentity)
        self.assertIsInstance(x.node, resource_map_pb2.NodeType)
        self.assertIs(x.placement, self.placement)
        self.assertEqual(
            {field.name for field in fields(DeploymentX)},
            {"job", "placement", "model", "cluster", "node", "fabric", "hardware"},
        )
        self.assertEqual(x.job.spec.engine_config.extra_args, ["--custom-option", "exact token"])
        features = build_deployment_x(x)
        self.assertTrue(all(type(value) in (str, int, float, bool) for value in features.values()))
        for name in ("job_id", "status", "health", "predicted_y", "mechanism_id", "extra_args"):
            self.assertNotIn(name, features)

    def test_sources_are_explicit_and_launch_defaults_are_not_resolved(self):
        catalog = self.snapshot.model_catalogs["model"]
        catalog["weight_dtype"] = "float16"
        catalog["weight_quantization_method"] = "none"
        catalog["weight_quantization_bits"] = 16
        catalog["engine_defaults"]["vllm"].update(
            weight_dtype="bfloat16",
            scheduling_policy="wspt",
            router_policy="round_robin",
            max_num_seq=[{"gpu_type": "H100", "value": 256}],
        )
        self.snapshot.job_intents["job"].job.update(weight_dtype="int8", max_num_seq=999)
        placement = self.placement
        with (
            patch.object(
                self.snapshot, "model_catalog", side_effect=AssertionError("engine lookup")
            ),
            patch(
                "src.deployment_x.materialize_launch_config",
                side_effect=AssertionError("launch materialization"),
            ),
        ):
            features = self.export(placement)
        self.assertEqual(features["weight_dtype"], "float16")
        self.assertEqual(features["weight_quantization_method"], "none")
        self.assertEqual(features["weight_quantization_bits"], 16)
        self.assertEqual(features["scheduling_policy"], "fcfs")
        self.assertEqual(features["router_policy"], "kv_aware")
        self.assertEqual(features["max_num_seq"], 17)
        self.assertEqual(features["max_num_batched_tokens"], 1024)
        self.assertEqual(features["kv_cache_dtype"], "auto")

    def test_share_scales_only_demand_once_without_mutating_inputs(self):
        before = deepcopy(self.snapshot)
        x = self.assemble()
        features = build_deployment_x(x)
        self.assertEqual(features["request_arrival_rate"], 40.0)
        self.assertEqual(features["total_token_budget"], 400.0)
        self.assertEqual(features["max_concurrent_streaming"], 20.0)
        self.assertEqual(features["target_p99_ttft_ms"], 200.0)
        self.assertEqual(features["target_p99_tpot_ms"], 40.0)
        self.assertEqual(features["isl_token_avg"], 100.0)
        self.assertEqual(features["deadline_hrs"], 1.0)
        self.assertEqual((features["tp"], features["pp"], features["dp"]), (4, 2, 3))
        self.assertEqual(features["gpu_count"], 8)
        self.assertEqual(features["num_nodes_per_chain"], 1)
        self.assertEqual(x.job.spec.job_intent.request_arrival_rate, 100.0)
        self.assertEqual(x.job.spec.job_intent.total_token_budget, 1000)
        self.assertEqual(build_deployment_x(x), features)
        self.assertEqual(self.snapshot, before)

    def test_proposed_and_observed_ranks_export_identical_facts(self):
        proposed_features = self.export()
        self.assertNotIn("zone", proposed_features)
        rm = resource_map()
        proposed = rank(tp=4, pp=2, maximum=3, rank_id="observed", rank_traffic_share=0.4)
        observe(rm, "job", proposed, chains=1)
        self.snapshot._resource_map = rm
        self.snapshot.job_intents["job"].ranks["observed"] = proposed
        self.assertEqual(self.export(), proposed_features)

    def test_missing_catalog_records_preserve_known_workload_and_target(self):
        self.snapshot.model_catalogs = {}
        self.snapshot.hardware_catalog = {}
        features = self.export()
        self.assertEqual(features["model_id"], "model")
        self.assertEqual(features["gpu_type"], "H100")
        self.assertEqual(features["price_per_hour"], 2.0)
        self.assertEqual(features["request_arrival_rate"], 40.0)
        for name in ("gpu_mem_gb", "weight_dtype", "attn_heads_per_kv_head", "bandwidth_per_param"):
            self.assertNotIn(name, features)

    def test_missing_optional_values_do_not_export_request_schema_defaults(self):
        self.snapshot.job_intents["job"].job = {
            "job_id": "job",
            "kind": "online",
            "status": "queued",
            "model_id": "model",
            "request_arrival_rate": None,
            "isl_token_avg": None,
            "scheduling_policy": None,
        }
        self.snapshot.model_catalogs["model"].update(
            model_params_b=None, num_kv_heads=None, weight_dtype="NA"
        )
        accelerator = self.snapshot.hardware_catalog["aws"]["regions"][0]["instance_types"][0][
            "accelerators"
        ][0]
        accelerator["memory_mib_each"] = None
        features = self.export()
        for name in (
            "request_arrival_rate",
            "total_token_budget",
            "isl_token_avg",
            "priority_class",
            "scheduling_policy",
            "weight_dtype",
            "gpu_mem_gb",
            "bandwidth_per_param",
            "flops_per_param",
            "attn_heads_per_kv_head",
        ):
            self.assertNotIn(name, features)
        self.assertEqual(features["gpu_tflops_fp16"], 989.5)

    def test_missing_instance_or_accelerator_is_partial_x(self):
        provider = self.snapshot.hardware_catalog["aws"]
        for change in (
            {"regions": None},
            {"regions": [{"region": "elsewhere", "instance_types": []}]},
            {"regions": [{"region": "r", "instance_types": None}]},
            {
                "regions": [
                    {
                        "region": "r",
                        "instance_types": [{"instance_type": "p5", "accelerators": None}],
                    }
                ]
            },
        ):
            with self.subTest(change=change):
                self.snapshot.hardware_catalog["aws"] = change
                self.assertNotIn("gpu_mem_gb", self.export())
        self.snapshot.hardware_catalog["aws"] = provider

    def test_fabric_bandwidth_wins_and_zero_values_are_preserved(self):
        cluster = self.snapshot._resource_map.cluster_resource_maps[0]
        node = cluster.capacity_pools[0].node_types[0]
        node.fabric_id = "fabric"
        node.price_per_node_hour = "0"
        fabric = cluster.fabrics.add(id="fabric", transport="efa", bandwidth_per_node_bps=0)
        instance = self.snapshot.hardware_catalog["aws"]["regions"][0]["instance_types"][0]
        instance["network"] = {"network_cards": [{"peak_bandwidth_gbps": 3200}, {}]}
        self.snapshot.model_catalogs["model"]["is_moe"] = False
        placement = replace(self.placement, prefix_cache_enabled=False)
        features = self.export(placement)
        self.assertEqual(features["interconnect_type"], "efa")
        self.assertEqual(features["internode_bandwidth_gbps"], 0.0)
        self.assertEqual(features["price_per_hour"], 0.0)
        self.assertIs(features["is_moe"], False)
        self.assertIs(features["prefix_cache_enabled"], False)
        fabric.ClearField("bandwidth_per_node_bps")
        self.assertEqual(self.export()["internode_bandwidth_gbps"], 3200.0)
        instance["accelerators"] = []
        self.assertEqual(self.export()["internode_bandwidth_gbps"], 3200.0)
        instance["network"] = None
        self.assertNotIn("internode_bandwidth_gbps", self.export())

    def test_gpu_label_matching_and_required_ratios(self):
        node = self.snapshot._resource_map.cluster_resource_maps[0].capacity_pools[0].node_types[0]
        node.accelerator_model = "A100_80GB"
        accelerator = self.snapshot.hardware_catalog["aws"]["regions"][0]["instance_types"][0][
            "accelerators"
        ][0]
        accelerator["name"] = "A100-80GB"
        features = self.export()
        self.assertEqual(features["gpu_mem_gb"], 80.0)
        self.assertEqual(features["attn_heads_per_kv_head"], 1.0)
        self.assertAlmostEqual(features["bandwidth_per_param"], 3350 / 7)
        self.assertAlmostEqual(features["flops_per_param"], 989.5 / 7)
        self.snapshot.model_catalogs["model"].update(num_kv_heads=None, attn_heads_per_kv_head=2)
        self.assertEqual(self.export()["attn_heads_per_kv_head"], 2.0)
        self.snapshot.model_catalogs["model"]["num_kv_heads"] = 0
        with self.assertRaisesRegex(ValueError, "zero denominator"):
            self.export()

    def test_export_requires_an_explicit_valid_share(self):
        for share in (None, True, False, "0.4", 0, -0.1, 1.1, float("inf"), float("nan")):
            with (
                self.subTest(share=share),
                self.assertRaisesRegex(ValueError, "rank_traffic_share must be assigned"),
            ):
                self.export(replace(self.placement, rank_traffic_share=share))
        self.assertEqual(
            self.export(replace(self.placement, rank_traffic_share=1.0))["request_arrival_rate"],
            100.0,
        )

    def test_unreported_resource_map_values_are_omitted(self):
        cluster = self.snapshot._resource_map.cluster_resource_maps[0]
        cluster.cluster.provider = ""
        cluster.cluster.region = ""
        node = cluster.capacity_pools[0].node_types[0]
        node.price_per_node_hour = ""
        node.availability_model = resource_map_pb2.AVAILABILITY_MODEL_UNSPECIFIED
        node.intra_node_interconnect = ""
        features = self.export()
        for name in ("cloud", "region", "zone", "price_per_hour", "market", "interconnect_type"):
            self.assertNotIn(name, features)

    def test_unresolved_launch_values_and_invalid_input_are_not_missing_facts(self):
        with self.assertRaisesRegex(ValueError, "resolved scalar"):
            self.export(replace(self.placement, max_num_seq=[{"gpu_type": "H100", "value": 256}]))
        with self.assertRaisesRegex(ValueError, "must be finite"):
            self.export(replace(self.placement, gpu_mem_util=float("nan")))
        with self.assertRaisesRegex(ValueError, "fit on one node"):
            self.assemble(replace(self.placement, tensor_parallelism=16))
        self.snapshot.job_intents["job"].job["scheduling_policy"] = "invented"
        with self.assertRaises(ValidationError):
            self.assemble()


if __name__ == "__main__":
    unittest.main()
