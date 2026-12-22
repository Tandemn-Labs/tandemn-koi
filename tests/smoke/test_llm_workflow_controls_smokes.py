"""Focused smoke tests for bounded LLM workflow and trace controls."""

import json
import os
import tempfile
import types
import unittest
from unittest.mock import patch

from planner_fixtures import bound_registry, services
from resource_fixtures import snapshot
from src.agent.agent import KoiAgentHarness
from src.agent.learning.slow_loop import SlowState
from src.agent.llm_clients import MockLLMClient
from src.agent.planning.decision import FleetPlan
from src.agent.planning.evaluation import TPS
from src.orchestrator import runner
from src.orchestrator.debug_logging import DebugLogger


class LLMWorkflowControlsSmokeTests(unittest.TestCase):
    """Exercise workflow controls without external services."""

    def test_invalid_turns_stop_at_error_limit_and_preserve_verified_assignment(self):
        llm = MockLLMClient(["", '{"actions":[{"job_id":"job","type":"defer"}]}', '{"calls":[]}'])
        agent = KoiAgentHarness(
            llm,
            tool_dependencies=services(),
            config={"consecutive_error_limit": 2, "k_max": 4, "surrogate_call_budget": 6},
        )
        self.addCleanup(agent.close)
        snap = snapshot()
        state = SlowState(tick=1, w_t={TPS: 1.0})
        plan = agent.run_agent_loop(snap, state, None, bound_registry(), 1)
        self.assertEqual(len(llm.calls), 2)
        self.assertTrue(plan.target["job"])
        self.assertEqual(agent.validate_decision(plan, snap, state), [])
        self.assertLessEqual(plan.budget["misses"], 6)

    def test_cli_defaults_and_environment_validation(self):
        with patch.dict(os.environ, {}, clear=True):
            defaults = runner.parse_args([])

        self.assertEqual(defaults.planner, "search")
        self.assertIsNone(defaults.temperature)
        self.assertIsNone(defaults.max_tokens)
        self.assertEqual(defaults.wall_clock_sec, 240.0)
        self.assertEqual(defaults.k_p, 1)
        self.assertEqual(defaults.k_max, 4)
        self.assertEqual(defaults.surrogate_call_budget, 100)
        self.assertEqual(defaults.surrogate_lower_quantile, 0.05)
        self.assertEqual(defaults.partial_online_admission, "advisory")
        self.assertEqual(
            runner.parse_args(["--partial-online-admission", "off"]).partial_online_admission,
            "off",
        )

        with patch.dict(
            os.environ,
            {
                "KOI_SURROGATE_CALL_BUDGET": "37",
                "KOI_SURROGATE_LOWER_QUANTILE": "0.2",
                "KOI_PARTIAL_ONLINE_ADMISSION": "advisory",
            },
            clear=True,
        ):
            environment = runner.parse_args([])
        self.assertEqual(environment.surrogate_call_budget, 37)
        self.assertEqual(environment.surrogate_lower_quantile, 0.2)
        self.assertEqual(environment.partial_online_admission, "advisory")

        with patch.dict(os.environ, {}, clear=True), self.assertRaises(SystemExit):
            runner.parse_args(["--surrogate-call-budget", "0"])
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(SystemExit):
            runner.parse_args(["--partial-online-admission", "enabled"])
        with (
            patch.dict(
                os.environ,
                {"KOI_PARTIAL_ONLINE_ADMISSION": "enabled"},
                clear=True,
            ),
            self.assertRaises(SystemExit),
        ):
            runner.parse_args([])

    def test_foundry_model_routes_supply_endpoint_and_safe_defaults(self):
        routes = (
            (
                "gpt-5.6-sol",
                "KOI_FOUNDRY_OPENAI_BASE_URL",
                "KOI_FOUNDRY_OPENAI_API_KEY",
                20_000,
            ),
            (
                "DeepSeek-V4-Pro",
                "KOI_FOUNDRY_DEEPSEEK_BASE_URL",
                "KOI_FOUNDRY_DEEPSEEK_API_KEY",
                20_000,
            ),
            (
                "Cohere-command-a",
                "KOI_FOUNDRY_COHERE_BASE_URL",
                "KOI_FOUNDRY_COHERE_API_KEY",
                8_000,
            ),
        )
        for model, base_url_env, api_key_env, max_tokens in routes:
            with (
                self.subTest(model=model),
                patch.dict(
                    os.environ,
                    {
                        base_url_env: "https://resource.openai.azure.com/openai/v1",
                        api_key_env: "foundry-key",
                    },
                    clear=True,
                ),
            ):
                args = runner.parse_args(["--model", model])
                base_url, api_key, temperature, resolved_max_tokens, token_limit_param = (
                    runner.resolve_llm_settings(args)
                )

            self.assertEqual(base_url, "https://resource.openai.azure.com/openai/v1")
            self.assertEqual(api_key, "foundry-key")
            self.assertIsNone(temperature)
            self.assertEqual(resolved_max_tokens, max_tokens)
            self.assertEqual(token_limit_param, "max_completion_tokens")

        with (
            patch.dict(
                os.environ,
                {
                    "KOI_FOUNDRY_DEEPSEEK_BASE_URL": "https://resource.openai.azure.com/openai/v1",
                    "KOI_FOUNDRY_DEEPSEEK_API_KEY": "foundry-key",
                },
                clear=True,
            ),
            self.assertRaisesRegex(SystemExit, "does not support --temperature"),
        ):
            runner.resolve_llm_settings(
                runner.parse_args(["--model", "DeepSeek-V4-Pro", "--temperature", "1"])
            )

        with (
            patch.dict(os.environ, {}, clear=True),
            self.assertRaisesRegex(SystemExit, "KOI_FOUNDRY_DEEPSEEK_BASE_URL"),
        ):
            runner.resolve_llm_settings(runner.parse_args(["--model", "DeepSeek-V4-Pro"]))

    def test_tick_summary_and_surrogate_trace_keep_compact_provenance(self):
        budget_status = {"limit": 23, "misses": 7, "hits": 2, "remaining": 16}
        ctx = types.SimpleNamespace(
            tick=5,
            state_history=[],
            evidence_rows=[],
            error=None,
            state_durations_ms={},
            candidate_plan=FleetPlan(5, [], budget=budget_status),
            validated_plan=None,
        )
        with tempfile.TemporaryDirectory() as log_dir:
            logger = DebugLogger(log_dir, trace="no-llm", run_id="compact-controls")
            logger.persist_runner_tick(ctx, None, None)
            logger.persist_surrogate_prediction(
                {
                    "schema_version": 3,
                    "scenario": "mean",
                    "method": ["AIC_Direct"],
                    "components": {},
                    "backends": {},
                },
                tick=5,
            )
            logger.persist_runner_tick(types.SimpleNamespace(tick=6), None, None)
            events = [json.loads(line) for line in logger.events_path.read_text().splitlines()]

        summaries = [e["payload"] for e in events if e["kind"] == "tick_summary"]
        self.assertEqual(summaries[0]["surrogate_budget"], budget_status)
        self.assertEqual(summaries[1]["surrogate_budget"], {})
        prediction = next(e for e in events if e["kind"] == "surrogate_prediction")
        self.assertEqual(prediction["payload"]["method"], ["AIC_Direct"])

    def test_run_manifest_is_non_secret_and_records_budget_and_revision(self):
        with patch.dict(os.environ, {}, clear=True):
            args = runner.parse_args(["--api-key", "do-not-log"])
        budget_status = {"limit": 100, "remaining": 100}
        admission_status = {"mode": "advisory", "queue_slo_verified": False}
        with tempfile.TemporaryDirectory() as log_dir:
            logger = DebugLogger(log_dir, trace="no-llm", run_id="manifest-controls")
            with (
                patch.object(runner, "_source_revision", return_value="466d69f"),
                patch.object(runner, "_source_dirty", return_value=True),
            ):
                runner.emit_run_manifest(logger, args)
            event = json.loads(logger.events_path.read_text().splitlines()[0])

        self.assertEqual(event["kind"], "run_manifest")
        self.assertEqual(event["payload"]["source_revision"], "466d69f")
        self.assertIs(event["payload"]["source_dirty"], True)
        self.assertEqual(event["payload"]["surrogate_budget"], budget_status)
        self.assertEqual(event["payload"]["config"]["surrogate_call_budget"], 100)
        self.assertEqual(event["payload"]["config"]["surrogate_lower_quantile"], 0.05)
        self.assertEqual(event["payload"]["config"]["partial_online_admission"], "advisory")
        self.assertEqual(event["payload"]["partial_online_admission"], admission_status)
        self.assertNotIn("do-not-log", json.dumps(event))
        self.assertNotIn("api_key", json.dumps(event))

    def test_source_dirty_is_bounded_and_fails_open(self):
        completed = types.SimpleNamespace(returncode=0, stdout=" M src/agent/agent.py\n")
        with patch.object(runner.subprocess, "run", return_value=completed) as run:
            self.assertIs(runner._source_dirty(), True)
        self.assertEqual(run.call_args.kwargs["timeout"], 2)
        self.assertNotIn("shell", run.call_args.kwargs)

        with patch.object(runner.subprocess, "run", side_effect=OSError):
            self.assertIsNone(runner._source_revision())
            self.assertIsNone(runner._source_dirty())


if __name__ == "__main__":
    unittest.main()
