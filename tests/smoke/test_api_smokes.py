"""Smoke tests for Koi HTTP endpoints and job-submission schemas."""

import os
import unittest
from datetime import UTC, datetime
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from psycopg import OperationalError
from psycopg.errors import ForeignKeyViolation
from pydantic import ValidationError
from src.system.api.app import app
from src.system.api.schemas import JobSubmission


class ApiSmokeTests(unittest.TestCase):
    """Verify API health and job submission."""

    def setUp(self):
        app.state.shutting_down = False
        self.enterContext(patch.dict(os.environ, DATABASE_URL=""))
        self.client = self.enterContext(TestClient(app))

    def tearDown(self):
        app.state.shutting_down = False

    def test_health_returns_ok_without_runner(self):
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    def submit(self, kind="online", **fields):
        intent = {"isl_token_avg": 200, "osl_token_avg": 100, **fields}
        if kind == "online":
            intent.setdefault("target_p99_ttft_ms", 500)
            intent.setdefault("target_p99_tpot_ms", 50)
        return self.client.post(
            "/job",
            json={
                "kind": kind,
                "spec": {
                    "model_id": "test",
                    "job_intent": intent,
                    "kubernetes_labels": {"team": "research"},
                },
            },
        )

    def test_traffic_conflict_precedes_intent_field_validation(self):
        app.state.pool = MagicMock()
        response = self.submit(request_arrival_rate=0, max_concurrent_streaming=5, isl_token_avg=-1)
        self.assertEqual(response.status_code, 422)
        errors = response.json()["detail"]
        self.assertEqual(len(errors), 1)
        self.assertIn("mutually exclusive", errors[0]["msg"])
        app.state.pool.connection.assert_not_called()

    def test_job_insert(self):
        app.state.pool = MagicMock()
        execute = app.state.pool.connection.return_value.__enter__.return_value.execute
        for kind, fields in [
            ("online", {}),
            ("online", {"request_arrival_rate": 10}),
            ("online", {"max_concurrent_streaming": 5}),
            (
                "online",
                {
                    "request_arrival_rate": 3,
                    "request_arrival_pattern": "Bursty",
                    "peak_to_mean_ratio": 4,
                },
            ),
            ("batch", {"deadline_hrs": 2, "total_token_budget": 5000}),
        ]:
            response = self.submit(kind, **fields)
            self.assertEqual(response.status_code, 202, response.text)
            statement, row = execute.call_args.args
            self.assertIn("INSERT INTO jobs", statement.as_string())
            self.assertEqual(response.json(), {"job_id": row["job_id"], "status": "queued"})
            self.assertEqual(row["status"], "queued")
            self.assertEqual(row["misc_kubernetes_labels"], ["team=research"])
            self.assertEqual(
                row["request_arrival_pattern"],
                fields.get("request_arrival_pattern", "Poisson") if kind == "online" else None,
            )
            self.assertEqual(
                row["peak_to_mean_ratio"],
                fields.get("peak_to_mean_ratio", 1.0) if kind == "online" else None,
            )
            self.assertEqual(
                row["max_concurrent_streaming"],
                fields.get("max_concurrent_streaming") if fields else 10,
            )
            for key in (
                "request_arrival_rate",
                "deadline_hrs",
                "total_token_budget",
            ):
                self.assertEqual(row[key], fields.get(key))

    def test_invalid_job_is_never_inserted(self):
        app.state.pool = MagicMock()
        for fields in [
            {"request_arrival_rate": 1, "max_concurrent_streaming": 5},
            {"max_concurrent_streaming": 5, "request_arrival_pattern": "Constant"},
            {"max_concurrent_streaming": 1.5},
            {"request_arrival_rate": 0},
            {"request_arrival_rate": 1, "target_p99_ttft_ms": None},
            {"request_arrival_rate": 1, "deadline_hrs": 2},
            {"request_arrival_rate": 1, "isl_token_min": 300},
            {"request_arrival_rate": 1, "multi_turn_ratio": 2},
            {"kind": "batch", "deadline_hrs": 1},
            {"kind": "batch", "deadline_hrs": 1, "total_token_budget": 2**63},
            {
                "kind": "batch",
                "deadline_hrs": 1,
                "total_token_budget": 1,
                "request_arrival_rate": 1,
            },
        ]:
            with self.subTest(fields=fields):
                self.assertEqual(self.submit(**fields).status_code, 422)
        app.state.pool.connection.assert_not_called()

    def test_engine_config_is_not_accepted(self):
        app.state.pool = MagicMock()
        response = self.client.post(
            "/job",
            json={
                "kind": "online",
                "spec": {
                    "model_id": "test",
                    "job_intent": {
                        "isl_token_avg": 200,
                        "osl_token_avg": 100,
                        "target_p99_ttft_ms": 500,
                        "target_p99_tpot_ms": 50,
                    },
                    "engine_config": {"gpu_mem_util": 0.9},
                },
            },
        )

        self.assertEqual(response.status_code, 422)
        app.state.pool.connection.assert_not_called()

    def test_list_jobs(self):
        app.state.pool = MagicMock()
        execute = app.state.pool.connection.return_value.__enter__.return_value.execute
        rows = [
            {
                "job_id": str(i),
                "model_id": "test",
                "kind": "online" if i < 3 else "batch",
                "status": status,
                "priority_class": None,
                "target_p99_ttft_ms": 500 if i < 3 else None,
                "target_p99_tpot_ms": 50 if i < 3 else None,
                "deadline_hrs": None if i < 3 else 12,
                "total_token_budget": 5000 if i >= 3 else None,
                "request_arrival_rate": 10.0 if i < 3 else None,
                "max_concurrent_streaming": None,
                "requested_replicas": i,
                "min_replicas": 1 if i else 0,
                "placements": [
                    {
                        "rank_id": f"rank-{i}",
                        "cluster_id": f"cluster-{i}",
                        "pool_id": "h100",
                        "node_type_id": "h100-8",
                        "role": "aggregate",
                        "cloud": "aws",
                        "region": "us-west-2",
                        "zone": "us-west-2a",
                        "market": "on_demand",
                        "accelerator_type": "H100",
                        "tensor_parallelism": 2,
                        "pipeline_parallelism": 1,
                        "engine_name": "vllm",
                        "engine_version": "1.0.3",
                        "inference_framework": "dynamo",
                        "rank_traffic_share": 1.0,
                        "min_chains": 1,
                        "max_chains": i,
                    }
                ]
                if i
                else [],
            }
            for i, status in enumerate(["queued", "pending", "running", "finished", "failed"])
        ]
        execute.return_value.fetchall.side_effect = [[], rows]
        expected_rows = []
        for row in rows:
            expected = dict(row)
            expected["sla"] = {
                key: expected.pop(key)
                for key in ("target_p99_ttft_ms", "target_p99_tpot_ms", "deadline_hrs")
            }
            expected["workload"] = {
                key: expected.pop(key)
                for key in (
                    "total_token_budget",
                    "request_arrival_rate",
                    "max_concurrent_streaming",
                )
            }
            expected_rows.append(expected)
        for expected in ([], expected_rows):
            response = self.client.get("/jobs")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), {"jobs": expected})
        statement = execute.call_args.args[0]
        self.assertIn("LEFT JOIN placement ON placement.job_id = jobs.job_id", statement)
        self.assertIn("COALESCE(SUM(placement.max_chains), 0) AS requested_replicas", statement)
        self.assertIn("COALESCE(SUM(placement.min_chains), 0) AS min_replicas", statement)
        self.assertIn("ORDER BY placement.rank_id", statement)
        self.assertNotIn("DISTINCT jsonb_build_object", statement)

    def test_get_submitted_job(self):
        app.state.pool = MagicMock()
        execute = app.state.pool.connection.return_value.__enter__.return_value.execute
        batch = {"deadline_hrs": 2, "total_token_budget": 5}
        for kind, fields in [("online", {}), ("batch", batch)]:
            receipt = self.submit(kind, **fields).json()
            row = execute.call_args.args[1]
            execute.return_value.fetchone.return_value = {
                **row,
                "extra_args": None,
                "scheduling_policy": None,
                "router_policy": None,
            }
            execute.return_value.fetchall.return_value = (
                [
                    {
                        "rank_id": "rank-1",
                        "cluster_id": "cluster-west",
                        "pool_id": "h100",
                        "node_type_id": "h100-8",
                        "role": "aggregate",
                        "max_chains": 2,
                        "min_chains": 1,
                        "rank_traffic_share": 1,
                        "engine_name": "vllm",
                        "engine_version": "1.0.3",
                        "inference_framework": "dynamo",
                        "cloud": "aws",
                        "region": "us-west-2",
                        "accelerator_type": "H100",
                        "tensor_parallelism": 2,
                        "pipeline_parallelism": 1,
                        "pd_enabled": False,
                        "x_snapshot": {
                            "gpu_type": "H100",
                            "tp": 2,
                            "pp": 1,
                            "gpu_mem_util": 0.9,
                            "engine_name": "vllm",
                            "workload_type": "online",
                        },
                        "x_snapshot_tick": 12,
                        "v_predicted": {
                            "kv_cache_util": 0.65,
                            "comm_overhead_pct": 8.0,
                        },
                    }
                ]
                if kind == "online"
                else []
            )
            response = self.client.get("/job/" + receipt["job_id"])
            self.assertEqual(response.status_code, 200)
            self.assertEqual(execute.call_args.args[1], (receipt["job_id"],))
            job = response.json()
            self.assertEqual(job["job_id"], receipt["job_id"])
            self.assertEqual(job["spec"]["kubernetes_labels"], {"team": "research"})
            intent = job["spec"]["job_intent"]
            self.assertEqual(intent["total_token_budget"], fields.get("total_token_budget"))
            self.assertEqual(intent["max_concurrent_streaming"], 10 if kind == "online" else None)
            if kind == "batch":
                self.assertEqual(job["placements"], [])
            else:
                self.assertEqual(len(job["placements"]), 1)
                placement = job["placements"][0]
                self.assertEqual(placement["rank_id"], "rank-1")
                self.assertEqual(placement["engine_name"], "vllm")
                self.assertEqual(placement["engine_version"], "1.0.3")
                self.assertEqual(placement["inference_framework"], "dynamo")
                self.assertEqual(placement["cloud"], "aws")
                self.assertEqual(placement["region"], "us-west-2")
                self.assertEqual(placement["tensor_parallelism"], 2)
                self.assertEqual(placement["max_chains"], 2)
                self.assertFalse(placement["pd_enabled"])
                self.assertIsNone(placement["preemption_policy"])
                self.assertEqual(
                    placement["x_snapshot"],
                    {
                        "gpu_type": "H100",
                        "tp": 2,
                        "pp": 1,
                        "gpu_mem_util": 0.9,
                        "engine_name": "vllm",
                        "workload_type": "online",
                    },
                )
                self.assertEqual(placement["x_snapshot_tick"], 12)
                self.assertEqual(
                    placement["v_predicted"],
                    {"kv_cache_util": 0.65, "comm_overhead_pct": 8.0},
                )
            statement = execute.call_args.args[0]
            self.assertIn("FROM placement", statement)
            self.assertIn("latest_evidence.x_snapshot", statement)
            self.assertIn("latest_evidence.v_predicted", statement)
            self.assertIn("ORDER BY tick DESC", statement)
            self.assertIn("LIMIT 1", statement)
            self.assertNotIn("v_observed", statement)

    def test_get_job_returns_null_x_before_first_evidence(self):
        app.state.pool = MagicMock()
        execute = app.state.pool.connection.return_value.__enter__.return_value.execute
        receipt = self.submit().json()
        execute.return_value.fetchone.return_value = {
            **execute.call_args.args[1],
            "extra_args": None,
            "scheduling_policy": None,
            "router_policy": None,
        }
        execute.return_value.fetchall.return_value = [{"rank_id": "rank-1"}]

        response = self.client.get("/job/" + receipt["job_id"])

        self.assertEqual(response.status_code, 200, response.text)
        placement = response.json()["placements"][0]
        self.assertIsNone(placement["x_snapshot"])
        self.assertIsNone(placement["x_snapshot_tick"])
        self.assertIsNone(placement["v_predicted"])

    def test_job_lookup_errors(self):
        for path in ("/jobs", "/job/missing"):
            self.assertEqual(self.client.get(path).status_code, 503)
        app.state.pool = MagicMock()
        execute = app.state.pool.connection.return_value.__enter__.return_value.execute
        execute.return_value.fetchone.return_value = None
        self.assertEqual(self.client.get("/job/missing").status_code, 404)

    def test_job_errors(self):
        app.state.pool = MagicMock()
        execute = app.state.pool.connection.return_value.__enter__.return_value.execute
        execute.side_effect = ForeignKeyViolation()
        self.assertEqual(self.submit(request_arrival_rate=1).status_code, 422)
        execute.side_effect = OperationalError()
        self.assertEqual(self.submit(request_arrival_rate=1).status_code, 503)
        app.state.shutting_down = True
        self.assertEqual(self.submit(request_arrival_rate=1).status_code, 503)
        self.assertEqual(execute.call_count, 2)

    def test_get_job_plan_returns_tick_and_rank_evidence(self):
        app.state.pool = MagicMock()
        execute = app.state.pool.connection.return_value.__enter__.return_value.execute
        started_at = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
        ended_at = datetime(2026, 11, 1, 12, 5, tzinfo=UTC)
        observed_at = datetime(2026, 11, 1, 12, 6, tzinfo=UTC)
        row = {
            "tick": 12,
            "telemetry_start": started_at,
            "telemetry_end": ended_at,
            "tick_rationale": "Reduce latency while preserving available capacity.",
            "plan_created_at": observed_at,
            "status": "validated",
            "rank_id": "rank-1",
            "mechanism_id": "mechanism-a",
            "rank_rationale": "Increase tensor parallelism for this rank.",
            "job_status": "running",
            "rank_status": "serving",
            "evidence_env_label": ["on_demand", "aws", "us-west-2", "us-west-2a", "H100"],
            "mechanisms": ["mechanism-a", "mechanism-b"],
            "evidence_mechanism_id": "mechanism-b",
            "configuration": {"cloud": "aws", "tp": 2},
            "v_predicted": {"latency": {"status": "success"}},
            "y_predicted": {"throughput_token_per_sec": 900},
            "v_observed": {"latency": {"timestamps": [1], "values": [450]}},
            "y_observed": {"throughput_token_per_sec": {"timestamps": [1], "values": [850]}},
            "prediction_lineage": {"backends": {"primary": "aic-v1"}},
            "cusum_per_mechanism": {"mechanism-a": {"fired": True}},
            "q_label_per_mechanism": {"mechanism-a": "Q1"},
            "icp_result_per_edge": {"tp->kv_cache_util": {"status": "stable"}},
            "reasoning": "The candidate reduces the observed bottleneck.",
            "rank_beta": 12.5,
            "rank_dro": 0.3,
            "j_realized": 1.5,
            "evidence_created_at": observed_at,
        }
        execute.return_value.fetchall.side_effect = [[row], []]

        response = self.client.get("/job/job-a/plans/12")
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["job_id"], "job-a")
        self.assertEqual(result["tick"], 12)
        self.assertEqual(datetime.fromisoformat(result["telemetry_start"]), started_at)
        self.assertEqual(datetime.fromisoformat(result["telemetry_end"]), ended_at)
        self.assertEqual(datetime.fromisoformat(result["created_at"]), observed_at)
        self.assertEqual(result["status"], "validated")
        self.assertEqual(result["tick_rationale"], row["tick_rationale"])
        self.assertEqual(len(result["ranks"]), 1)
        rank = result["ranks"][0]
        self.assertEqual(rank["rank_id"], "rank-1")
        self.assertEqual(rank["rank_rationale"], row["rank_rationale"])
        self.assertEqual(rank["mechanism_id"], "mechanism-a")
        for key in (
            "evidence_env_label",
            "mechanisms",
            "evidence_mechanism_id",
            "job_status",
            "rank_status",
            "configuration",
            "v_predicted",
            "y_predicted",
            "v_observed",
            "y_observed",
            "prediction_lineage",
            "cusum_per_mechanism",
            "q_label_per_mechanism",
            "icp_result_per_edge",
            "reasoning",
            "rank_beta",
            "rank_dro",
            "j_realized",
        ):
            self.assertEqual(rank[key], row[key])
        self.assertEqual(datetime.fromisoformat(rank["evidence_created_at"]), observed_at)
        statement, params = execute.call_args_list[0].args
        self.assertIn("JOIN plan_rank", statement)
        self.assertIn("LEFT JOIN master_table", statement)
        self.assertNotIn("slow_state_fleet", statement)
        self.assertEqual(params, ("job-a", 12))

        missing = self.client.get("/job/missing/plans/12")
        self.assertEqual(missing.status_code, 404)
        self.assertEqual(missing.json(), {"detail": "No plan record exists for this job and tick"})

    def test_unimplemented_routes_return_not_found(self):
        self.assertEqual(self.client.get("/resource_map").status_code, 404)
        self.assertEqual(self.client.get("/job/job-a/lifecycle/latest").status_code, 404)
        self.assertEqual(self.client.get("/job/job-a/plans").status_code, 404)
        self.assertEqual(self.client.get("/job/job-a/events").status_code, 404)

    def test_plan_query_validation_and_openapi_models(self):
        self.assertEqual(self.client.get("/job/job-a/plans/-1").status_code, 422)

        spec = self.client.get("/openapi.json").json()
        for name in (
            "JobDetail",
            "JobPlacement",
            "JobPlacementDetail",
            "JobSummary",
            "JobWorkloadSummary",
            "JobPlanEvidence",
            "JobPlanRankEvidence",
        ):
            self.assertIn(name, spec["components"]["schemas"])
        self.assertNotIn("/job/{job_id}/events", spec["paths"])
        self.assertNotIn("/job/{job_id}/lifecycle/latest", spec["paths"])
        self.assertNotIn("/job/{job_id}/plans", spec["paths"])
        plan_responses = spec["paths"]["/job/{job_id}/plans/{tick}"]["get"]["responses"]
        self.assertIn("200", plan_responses)
        self.assertIn("404", plan_responses)
        self.assertNotIn("501", plan_responses)


class EngineConfigSchemaTests(unittest.TestCase):
    """Verify the optional engine_config schema parses and rejects bad input."""

    def test_job_spec_stores_user_kubernetes_labels(self):
        submission = JobSubmission.model_validate(
            {
                "kind": "online",
                "spec": {
                    "model_id": "test",
                    "kubernetes_labels": {"team": "inference", "app": "chat"},
                },
            }
        )

        self.assertEqual(
            submission.spec.kubernetes_labels,
            {"team": "inference", "app": "chat"},
        )

    def test_job_spec_without_engine_config_still_parses(self):
        submission = JobSubmission.model_validate({"kind": "online", "spec": {"model_id": "test"}})

        self.assertIsNone(submission.spec.engine_config)
        self.assertEqual(submission.spec.kubernetes_labels, {})

    def test_partial_engine_config_leaves_unset_fields_unset(self):
        submission = JobSubmission.model_validate(
            {
                "kind": "batch",
                "spec": {
                    "model_id": "test",
                    "engine_config": {
                        "gpu_mem_util": 0.92,
                        "prefix_cache_enabled": False,
                        "chunked_prefill_enabled": False,
                    },
                },
            }
        )

        engine = submission.spec.engine_config
        self.assertEqual(engine.gpu_mem_util, 0.92)
        self.assertFalse(engine.prefix_cache_enabled)
        self.assertFalse(engine.chunked_prefill_enabled)
        self.assertIsNone(engine.max_model_len)
        self.assertIsNone(engine.max_num_seq)
        self.assertEqual(engine.extra_args, [])

    def test_per_gpu_overrides_and_extra_args_parse(self):
        submission = JobSubmission.model_validate(
            {
                "kind": "online",
                "spec": {
                    "model_id": "test",
                    "engine_config": {
                        "max_num_seq": [{"gpu_type": "H100", "value": 256}],
                        "kv_cache_dtype": [{"gpu_type": "MI300X", "value": "fp8"}],
                        "extra_args": ["--enable-prefix-caching", "--swap-space", "4"],
                    },
                },
            }
        )

        engine = submission.spec.engine_config
        self.assertEqual(engine.max_num_seq[0].value, 256)
        self.assertEqual(engine.kv_cache_dtype[0].gpu_type, "MI300X")
        self.assertEqual(engine.kv_cache_dtype[0].value, "fp8")
        self.assertEqual(engine.extra_args, ["--enable-prefix-caching", "--swap-space", "4"])

    def test_scalar_overrides_parse_without_per_gpu_entries(self):
        submission = JobSubmission.model_validate(
            {
                "kind": "online",
                "spec": {
                    "model_id": "test",
                    "engine_config": {"max_num_seq": 256, "gpu_mem_util": 0.9},
                },
            }
        )

        engine = submission.spec.engine_config
        self.assertEqual(engine.max_num_seq, 256)
        self.assertEqual(engine.gpu_mem_util, 0.9)

    def test_invalid_engine_config_is_rejected(self):
        bad_engine_configs = [
            {"gpu_mem_util": 0},
            {"gpu_mem_util": 1.5},
            {"max_model_len": 0},
            {"max_num_seq": -1},
            {"block_size": [{"gpu_type": "", "value": 16}]},
            {"chunk_size": 0.5},
            {"scheduling_policy": "wspt-lowercase"},
            {"router_policy": "kv_router"},
            {"spec_acceptance_threshold": -0.1},
            {"unknown_engine_field": True},
        ]
        for engine_config in bad_engine_configs:
            with (
                self.subTest(engine_config=engine_config),
                self.assertRaises(ValidationError),
            ):
                JobSubmission.model_validate(
                    {
                        "kind": "online",
                        "spec": {"model_id": "test", "engine_config": engine_config},
                    }
                )


if __name__ == "__main__":
    unittest.main()
