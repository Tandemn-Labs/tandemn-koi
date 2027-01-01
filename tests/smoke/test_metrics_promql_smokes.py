"""Evaluate profile aggregation rules with promtool in a local container."""

import json
import os
import subprocess
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path

from src.system.infra.metrics.backends.prometheus import collect_measurements
from src.system.infra.metrics.base import QueryResult

PROFILE_DIR = Path(__file__).resolve().parents[2] / "src/system/infra/metrics/profiles"
IMAGE = os.environ.get("KOI_TEST_PROMETHEUS_IMAGE")


@unittest.skipUnless(IMAGE, "set KOI_TEST_PROMETHEUS_IMAGE to run local promtool checks")
class MetricsPromQLSmokeTests(unittest.TestCase):
    def test_profiles_aggregate_rank_series_and_ratio_counter_totals(self):
        vllm = json.loads((PROFILE_DIR / "vllm_promql.json").read_text())["queries"]
        dcgm = json.loads((PROFILE_DIR / "dcgm_promql.json").read_text())["queries"]
        sglang = json.loads((PROFILE_DIR / "sglang_promql.json").read_text())["queries"]
        inputs = []

        def add(metric, replica, values, **labels):
            tags = {
                "tandemn_cluster_id": "west",
                "tandemn_job_id": "job_1",
                "tandemn_rank_id": "rank_1",
                "instance": replica,
                **labels,
            }
            selector = ",".join(f"{key}={json.dumps(value)}" for key, value in tags.items())
            inputs.append({"series": metric + "{" + selector + "}", "values": values})

        for replica, hits, lookups, prompt, requests, generated in (
            ("a", 5, 10, 100, 10, 150),
            ("b", 5, 10, 200, 20, 300),
            ("idle", 0, 0, 0, 0, 0),
        ):
            for metric, increment in (
                ("prefix_cache_hits_total", hits),
                ("prefix_cache_queries_total", lookups),
                ("request_prompt_tokens_sum", prompt),
                ("request_prompt_tokens_count", requests),
                ("request_generation_tokens_sum", generated),
                ("request_generation_tokens_count", requests),
                ("request_prefill_time_seconds_sum", hits),
                ("request_decode_time_seconds_sum", lookups),
                ("generation_tokens_total", hits),
            ):
                add("vllm:" + metric, replica, f"0+{increment}x10")
        for replica, buckets in (("a", (990, 1000, 1000)), ("b", (990, 1000, 1000))):
            for le, increment in zip(("1", "2", "+Inf"), buckets, strict=True):
                add("vllm:time_to_first_token_seconds_bucket", replica, f"0+{increment}x10", le=le)
        for replica, gpu, used, free, reserved in (
            ("a", "0", 1, 2, 1),
            ("a", "1", 6, 2, 0),
            ("b", "0", 2, 2, 0),
        ):
            for metric, value in (("USED", used), ("FREE", free), ("RESERVED", reserved)):
                add(
                    f"DCGM_FI_DEV_FB_{metric}_BYTES",
                    replica,
                    f"{value * 1024**3}+0x10",
                    gpu_index=gpu,
                )
        for gpu, dram, tx, rx in (("0", 0.25, 100, 300), ("1", 0.75, 200, 400)):
            add("DCGM_FI_PROF_DRAM_UTIL_RATIO", "a", f"{dram}+0x10", gpu_index=gpu)
            add("DCGM_FI_PROF_PCIE_TX_BYTES_PER_SECOND", "a", f"{tx}+0x10", gpu_index=gpu)
            add("DCGM_FI_PROF_PCIE_RX_BYTES_PER_SECOND", "a", f"{rx}+0x10", gpu_index=gpu)

        for replica, running, waiting, throughput, usage in (
            ("a", 2, 1, 2, 0.25),
            ("b", 3, 2, 4, 0.75),
        ):
            for tp_rank in ("0", "1"):
                add("sglang:num_running_reqs", replica, f"{running}+0x10", tp_rank=tp_rank)
                add("sglang:gen_throughput", replica, f"{throughput}+0x10", tp_rank=tp_rank)
                add("sglang:full_token_usage", replica, f"{usage}+0x10", tp_rank=tp_rank)
            add("sglang:num_running_reqs", replica, f"{running // 2}+0x10", priority="1")
            add("sglang:num_queue_reqs", replica, f"{waiting}+0x10")
            for metric, increment in (
                ("prompt_tokens_histogram_sum", 1000 if replica == "a" else 300),
                ("generation_tokens_histogram_sum", 100 if replica == "a" else 1500),
                ("prompt_tokens_histogram_count", 10 if replica == "a" else 30),
                ("generation_tokens_histogram_count", 10 if replica == "a" else 30),
                ("time_to_first_token_seconds_count", 1000),
                ("request_time_per_output_token_seconds_count", 1000),
            ):
                add(f"sglang:{metric}", replica, f"0+{increment}x10")
            for mode, increment in (
                ("input", 80 if replica == "a" else 10),
                ("device_hit", 20 if replica == "a" else 10),
                ("host_hit", 0),
                ("storage_hit", 0),
            ):
                add(
                    "sglang:prefill_effective_tokens_total",
                    replica,
                    f"0+{increment}x10",
                    mode=mode,
                )
            for metric, buckets in (
                ("time_to_first_token_seconds_bucket", (990, 1000, 1000)),
                ("request_time_per_output_token_seconds_bucket", (990, 1000, 1000)),
            ):
                for le, increment in zip(("0.01", "0.02", "+Inf"), buckets, strict=True):
                    add(f"sglang:{metric}", replica, f"0+{increment}x10", le=le)

        for rank_id, count in (("rank_empty", 0), ("rank_zero", 10)):
            for metric in ("prompt_tokens_histogram", "generation_tokens_histogram"):
                add(f"sglang:{metric}_sum", "empty", "0+0x10", tandemn_rank_id=rank_id)
                add(f"sglang:{metric}_count", "empty", f"0+{count}x10", tandemn_rank_id=rank_id)

        # The same job/rank labels can exist in another cluster or be missing a cluster label.
        for cluster_id in ("east", ""):
            add("vllm:generation_tokens_total", "a", "0+1000x10", tandemn_cluster_id=cluster_id)
            add("sglang:gen_throughput", "a", "1000+0x10", tandemn_cluster_id=cluster_id)
            add(
                "DCGM_FI_DEV_FB_FREE_BYTES",
                "a",
                "1000+0x10",
                tandemn_cluster_id=cluster_id,
                gpu_index="0",
            )
        add(
            "sglang:gen_throughput",
            "a",
            "1000+0x10",
            tandemn_job_id="job_2",
            tandemn_rank_id="rank_1",
        )
        add(
            "sglang:gen_throughput",
            "a",
            "1000+0x10",
            tandemn_job_id="job_1",
            tandemn_rank_id="rank_3",
        )

        class CaptureQueries:
            def __init__(self):
                self.queries = []

            def query_range(self, query, **_):
                self.queries.append(query)
                return QueryResult(())

        def render(queries, ranks):
            capture = CaptureQueries()
            start = datetime(2026, 11, 19, tzinfo=UTC)
            collect_measurements(
                capture,
                ranks,
                {name: item["expression"] for name, item in queries.items()},
                cluster_id="west",
                start=start,
                end=start + timedelta(minutes=1),
                step_seconds=10,
            )
            return dict(zip(queries, capture.queries, strict=True))

        ranks = [("job_1", "rank_1"), ("job_1", "rank_2"), ("job_2", "rank_3")]
        vllm, dcgm, sglang = (render(profile, ranks) for profile in (vllm, dcgm, sglang))

        expected = [
            ("prefix_cache_hit_fraction", vllm, 0.5),
            ("prompt_tokens_per_request", vllm, 10),
            ("generated_tokens_per_request", vllm, 15),
            ("prefill_decode_time_ratio", vllm, 0.5),
            ("generated_output_tokens_per_second", vllm, 1),
            ("ttft_p99_seconds", vllm, 1),
            ("gpu_memory_used_fraction_mean", dcgm, 0.5),
            ("gpu_memory_free_bytes_mean", dcgm, 2 * 1024**3),
            ("dram_active_fraction_mean", dcgm, 0.5),
            ("pcie_bytes_per_second_mean", dcgm, 500),
            ("ttft_p99_seconds", sglang, 0.01),
            ("tpot_p99_seconds", sglang, 0.01),
            ("generation_throughput", sglang, 6),
            ("running_requests", sglang, 5),
            ("waiting_requests", sglang, 3),
            ("full_token_usage", sglang, 0.5),
            ("prefix_cache_hit_fraction", sglang, 0.25),
            ("prompt_tokens_per_request", sglang, 32.5),
            ("generated_tokens_per_request", sglang, 40),
            ("prefill_observations_per_second", sglang, 200),
            ("decode_observations_per_second", sglang, 200),
        ]
        checks = []
        for name, profile, value in expected:
            expression = profile[name]
            checks.append(
                {
                    "expr": f"abs(({expression}) - {value}) < bool 0.000001",
                    "eval_time": "1m",
                    "exp_samples": [
                        {"labels": '{tandemn_job_id="job_1",tandemn_rank_id="rank_1"}', "value": 1}
                    ],
                }
            )
        sglang_raw = json.loads((PROFILE_DIR / "sglang_promql.json").read_text())["queries"]
        for rank_id in ("rank_empty", "rank_zero"):
            for name in ("prompt_tokens_per_request", "generated_tokens_per_request"):
                expression = render({name: sglang_raw[name]}, [("job_1", rank_id)])[name]
                samples = (
                    []
                    if rank_id == "rank_empty"
                    else [
                        {
                            "labels": f'{{tandemn_job_id="job_1",tandemn_rank_id="{rank_id}"}}',
                            "value": 0,
                        }
                    ]
                )
                checks.append({"expr": expression, "eval_time": "1m", "exp_samples": samples})
        for profile in (vllm, dcgm, sglang):
            for expression in profile.values():
                # Discard results after evaluation to check every rendered query's syntax.
                checks.append(
                    {
                        "expr": f"({expression}) and on (tandemn_job_id, tandemn_rank_id) vector(0)",
                        "eval_time": "1m",
                        "exp_samples": [],
                    }
                )
        # JSON is a YAML subset, so promtool can read this without a YAML dependency.
        spec = {
            "evaluation_interval": "10s",
            "tests": [{"interval": "10s", "input_series": inputs, "promql_expr_test": checks}],
        }
        with tempfile.TemporaryDirectory(prefix="koi-promql-", dir="/tmp/opencode") as directory:
            path = Path(directory) / "rules.yaml"
            path.write_text(json.dumps(spec))
            completed = subprocess.run(
                [
                    "docker",
                    "run",
                    "--rm",
                    "--entrypoint",
                    "/bin/promtool",
                    "--user",
                    f"{os.getuid()}:{os.getgid()}",
                    "--volume",
                    f"{directory}:/checks:ro",
                    IMAGE,
                    "test",
                    "rules",
                    "/checks/rules.yaml",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)


if __name__ == "__main__":
    unittest.main()
