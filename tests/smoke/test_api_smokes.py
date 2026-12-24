"""Smoke tests for Koi HTTP endpoints and job-submission schemas."""

import os
import unittest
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

    def test_valid_batch_rejected_before_store_access(self):
        app.state.pool = MagicMock()
        response = self.submit("batch", deadline_hrs=2, total_token_budget=5000)
        self.assertEqual(response.status_code, 422)
        self.assertIn("Only online jobs", response.json()["detail"])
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

    def test_resource_map_returns_501(self):
        response = self.client.get("/resource_map")

        self.assertEqual(response.status_code, 501)
        self.assertEqual(response.json(), {"detail": "Not implemented"})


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
