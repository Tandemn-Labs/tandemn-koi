import json
import unittest
from unittest.mock import patch

from src.agent.agent import KoiAgentHarness, PlanMaterializationError, SpecialistRunner
from src.agent.tools import agent_tools
from src.core.mechanism_registry import MechanismRegistry
from src.core.models import Mechanism, Plan, PlanAction, RankSpec

ENV = "reserved|aws|us-east-1|us-east-1b|L40S"


def _slice():
    return {"user_id": "usr_test", "env_budget": {ENV: 4}}


def _valid_place():
    return {
        "job_id": "job_1",
        "type": "place",
        "ladder": [
            {
                "role": "aggregate",
                "env": ENV.split("|"),
                "config": {
                    "model_id": "Qwen/Qwen2.5-7B-Instruct",
                    "instance_type": "g6e.xlarge",
                    "gpu_type": "L40S",
                    "gpu_count": 1,
                    "tp": 1,
                    "pp": 1,
                    "engine_name": "vllm",
                },
                "n_replicas": 4,
                "mechanism_id": "M_demo",
            }
        ],
        "predicted_y": {},
        "predicted_sigma": 0.0,
        "budget_utilization": {ENV: 4},
        "used_capacity": {ENV: 4},
        "fitness": "happy",
        "marginal_value_of_more": {},
        "unused_capacity": {},
        "mechanism_ids": ["M_demo"],
        "new_mechanism_proposals": [],
        "reasoning": "canonical placement",
    }


class SpecialistSchemaSmokeTests(unittest.TestCase):
    def test_prompt_defines_single_rank_specialist_contract(self):
        prompt = SpecialistRunner._default_prompt("job_1", _slice(), {"job_id": "job_1"})

        self.assertIn("Ladder ranks are simultaneous deployment components", prompt)
        self.assertIn("return exactly one ladder rank", prompt)
        self.assertIn("deterministic candidate builder owns alternatives and composites", prompt)
        self.assertIn("gpu_count must equal tp*pp exactly", prompt)
        self.assertIn("EP is unsupported in this version; omit it", prompt)
        self.assertIn("keys: job_id, type, ladder", prompt)
        self.assertNotIn("user_id", KoiAgentHarness._plan_schema_section())

    def test_fallback_preserves_rejected_specialist_proposal(self):
        class LLM:
            def __init__(self, response):
                self.response = response

            def complete(self, _messages):
                return self.response

        saved = agent_tools.get_job_brief
        rejected = _valid_place()
        rejected["job_id"] = "wrong_job"
        try:
            agent_tools.get_job_brief = lambda _job_id: {
                "job_id": "job_1",
                "job_features": {"model_id": "Qwen/Qwen2.5-7B-Instruct"},
            }
            result = SpecialistRunner(LLM(json.dumps(rejected))).run_one("job_1", _slice())

            self.assertEqual(result["type"], "defer")
            self.assertNotIn("user_id", result)
            self.assertEqual(result["fitness"], "blocked")
            self.assertEqual(result["rejected_ladder"], rejected["ladder"])
            self.assertEqual(result["rejected_proposal"]["ladder"], rejected["ladder"])
            self.assertTrue(
                any("job_id mismatch" in violation for violation in result["rejected_violations"])
            )
        finally:
            agent_tools.get_job_brief = saved

    def test_unknown_mechanism_fails_before_scoring(self):
        class Registry:
            def get_mechanism(self, mechanism_id):
                raise KeyError(mechanism_id)

        saved = agent_tools._CTX.mechanism_registry
        agent_tools._CTX.mechanism_registry = Registry()
        action = PlanAction.from_dict(_valid_place())
        try:
            with self.assertRaisesRegex(PlanMaterializationError, "unknown mechanism_id"):
                KoiAgentHarness.__new__(KoiAgentHarness)._validate_ladder(action, None)
        finally:
            agent_tools._CTX.mechanism_registry = saved

    def test_rank_spec_strips_engine_knobs_from_both_forms(self):
        forbidden = {
            "max_num_seq": 1,
            "max_num_batched_tokens": 2,
            "block_size": 3,
        }
        explicit = RankSpec.from_dict({"role": "aggregate", "config": {"tp": 1, **forbidden}})
        shorthand = RankSpec.from_dict({"aggregate": {"tp": 1, **forbidden}})

        self.assertEqual(explicit.config, {"tp": 1})
        self.assertEqual(shorthand.config, {"tp": 1})

    def test_plan_action_and_rank_rationales_are_independent_and_round_trip(self):
        raw = _valid_place()
        raw["rationale"] = "Action rationale."
        raw["ladder"][0]["rationale"] = "Rank-specific rationale."
        raw["ladder"].append({"aggregate": {"env": ENV.split("|"), "tp": 1}})

        plan = Plan.from_raw(
            {
                "tick_rationale": "Plan rationale.",
                "actions": [raw],
            },
            tick=1,
        )
        action = plan.actions[0]

        self.assertFalse(hasattr(action, "user_id"))
        self.assertNotIn("user_id", action.to_dict())
        self.assertEqual(plan.tick_rationale, "Plan rationale.")
        self.assertEqual(action.rationale, "Action rationale.")
        self.assertEqual(
            [rank.rationale for rank in action.ladder],
            ["Rank-specific rationale.", None],
        )
        self.assertEqual(
            [rank.to_dict()["rationale"] for rank in action.ladder],
            ["Rank-specific rationale.", None],
        )
        for rank in action.ladder:
            self.assertNotIn("rationale", rank.config)
            self.assertEqual(RankSpec.from_dict(rank.to_dict()).rationale, rank.rationale)

        restored = PlanAction.from_dict(action.to_dict())
        self.assertEqual(restored.rationale, "Action rationale.")
        self.assertEqual(
            [rank.rationale for rank in restored.ladder],
            ["Rank-specific rationale.", None],
        )

    def test_materialization_does_not_copy_action_rationale_to_ranks(self):
        raw = _valid_place()
        raw["rationale"] = "Original action rationale."
        raw["ladder"][0]["rationale"] = "Rank-specific rationale."
        raw["ladder"].append({"aggregate": {"env": ENV.split("|"), "tp": 1}})
        action = PlanAction.from_dict(raw)
        action.rationale = "Final action rationale."
        plan = Plan(
            tick=1,
            actions=[action],
            tick_rationale="Plan rationale.",
        )
        harness = KoiAgentHarness.__new__(KoiAgentHarness)
        harness._current_tick = 1

        with (
            patch.object(harness, "_materialize_launch_configs"),
            patch.object(harness, "_validate_ladder"),
            patch.object(agent_tools._CTX, "validated_budget_book", None),
        ):
            result = harness.materialize_plan(plan, None)

        self.assertIs(result, plan)
        self.assertEqual(result.tick_rationale, "Plan rationale.")
        self.assertEqual(result.actions[0].rationale, "Final action rationale.")
        self.assertEqual(
            [rank.rationale for rank in result.actions[0].ladder],
            ["Rank-specific rationale.", None],
        )

    def test_catalog_launch_config_is_added_after_parsing(self):
        class ResourceMap:
            def model_catalog(self, model_id):
                return {
                    "model_id": model_id,
                    "max_num_seq": [{"gpu_type": "L40S", "value": 128}],
                    "max_num_batched_tokens": [{"gpu_type": "L40S", "value": 4096}],
                    "block_size": [{"gpu_type": "L40S", "value": 16}],
                    "gpu_mem_util": 0.9,
                }

        plan = Plan.from_raw({"actions": [_valid_place()]}, tick=1)
        harness = KoiAgentHarness.__new__(KoiAgentHarness)
        harness.resource_map = ResourceMap()
        harness._materialize_launch_configs(
            plan,
            type(
                "Snapshot",
                (),
                {
                    "pending_jobs_summary": lambda self: [
                        {
                            "job_id": "job_1",
                            "job_features": {"model_id": "Qwen/Qwen2.5-7B-Instruct"},
                        }
                    ]
                },
            )(),
        )

        config = plan.actions[0].ladder[0].config
        self.assertEqual(config["max_num_seq"], 128)
        self.assertEqual(config["max_num_batched_tokens"], 4096)
        self.assertEqual(config["block_size"], 16)
        self.assertEqual(config["gpu_mem_util"], 0.9)

    def test_ladder_rejects_false_scope_but_accepts_partial(self):
        registry = MechanismRegistry()
        burst_id = registry.add_mechanism(
            Mechanism(
                edge_ids=["peak_to_mean_ratio->depth_req_q"],
                scope={
                    "x": ["peak_to_mean_ratio"],
                    "v": ["depth_req_q"],
                    "workload_type": "online",
                    "conditions": [{"feature": "peak_to_mean_ratio", "op": ">", "value": 2}],
                },
                narrative="Bursts build queues.",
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

        class Snapshot:
            @staticmethod
            def pending_jobs_summary():
                return [
                    {
                        "job_id": "job_1",
                        "job_features": {"type": "online", "peak_to_mean_ratio": 2},
                    }
                ]

        saved = (agent_tools._CTX.mechanism_registry, agent_tools._CTX.resource_map)
        harness = KoiAgentHarness.__new__(KoiAgentHarness)
        try:
            agent_tools._CTX.mechanism_registry = registry
            agent_tools._CTX.resource_map = None

            false_scope = _valid_place()
            false_scope["ladder"][0]["mechanism_id"] = burst_id
            with self.assertRaisesRegex(PlanMaterializationError, "does not apply"):
                harness._validate_ladder(PlanAction.from_dict(false_scope), None, Snapshot())

            partial = _valid_place()
            partial["ladder"][0]["mechanism_id"] = partial_id
            harness._validate_ladder(PlanAction.from_dict(partial), None, Snapshot())
        finally:
            agent_tools._CTX.mechanism_registry, agent_tools._CTX.resource_map = saved

    def test_swap_restores_trusted_keep_relative_scores(self):
        raw = _valid_place()
        raw["type"] = "swap"
        action = PlanAction.from_dict(raw)
        trusted = {
            **raw,
            "keep_baseline_sigma": -2.0,
            "swap_gain_over_keep": 3.0,
        }

        class Snapshot:
            @staticmethod
            def active_jobs_summary():
                return [
                    {
                        "job_id": "job_1",
                        "job_features": {"model_id": "Qwen/Qwen2.5-7B-Instruct"},
                        "health": {
                            "rehabilitation_eligible": True,
                            "status": "critical",
                            "reasons": ["zero_throughput"],
                        },
                    }
                ]

        registry = type(
            "Registry",
            (),
            {
                "get_mechanism": lambda self, _mechanism_id: object(),
                "match_scope": lambda self, _mechanism, _context: {
                    "quality": "exact",
                    "reasons": [],
                },
            },
        )()
        with (
            patch.object(agent_tools._CTX, "mechanism_registry", registry),
            patch.object(agent_tools, "config_runnable", return_value=(True, "")),
            patch.object(agent_tools, "_rank_mechanism_context", return_value={}),
        ):
            KoiAgentHarness.__new__(KoiAgentHarness)._validate_ladder(
                action,
                None,
                Snapshot(),
                trusted_candidate=trusted,
            )

        self.assertEqual(action.keep_baseline_sigma, -2.0)
        self.assertEqual(action.swap_gain_over_keep, 3.0)

    def test_valid_canonical_place_passes(self):
        self.assertEqual(SpecialistRunner._validate(_valid_place(), "job_1", _slice()), [])

    def test_rank_schema_rejects_engine_footprint_and_ep_mismatch(self):
        oversized = _valid_place()
        oversized["ladder"][0]["config"].update(gpu_count=8, tp=2, pp=1)
        self.assertIn(
            "ladder[0].config.gpu_count must equal tp*pp=2",
            SpecialistRunner._validate(oversized, "job_1", _slice()),
        )

        expert_parallel = _valid_place()
        expert_parallel["ladder"][0]["config"]["ep"] = 2
        self.assertIn(
            "ladder[0].config.ep must be exactly 1",
            SpecialistRunner._validate(expert_parallel, "job_1", _slice()),
        )

    def test_place_and_swap_reject_multiple_simultaneous_ranks(self):
        for action_type in ("place", "swap"):
            with self.subTest(action_type=action_type):
                result = _valid_place()
                result["type"] = action_type
                result["ladder"].append({**result["ladder"][0], "n_replicas": 1})

                violations = SpecialistRunner._validate(result, "job_1", _slice())

                self.assertIn(
                    f"{action_type} must return exactly one ladder rank; "
                    "ladder ranks are simultaneous deployment components",
                    violations,
                )

    def test_shorthand_ladder_fails(self):
        result = _valid_place()
        result["ladder"] = [{"env": ENV, "count": 4}]
        violations = SpecialistRunner._validate(result, "job_1", _slice())
        self.assertIn("ladder[0].role must be 'aggregate'", violations)
        self.assertIn("ladder[0].config must be a dict", violations)

    def test_four_part_env_fails(self):
        result = _valid_place()
        result["used_capacity"] = {"aws|us-east-1|us-east-1b|L40S": 4}
        result["ladder"][0]["env"] = ["aws", "us-east-1", "us-east-1b", "L40S"]
        violations = SpecialistRunner._validate(result, "job_1", _slice())
        self.assertTrue(any("ladder[0].env" in violation for violation in violations))

    def test_defer_must_not_include_ladder(self):
        result = _valid_place()
        result["type"] = "defer"
        violations = SpecialistRunner._validate(result, "job_1", _slice())
        self.assertIn("defer must not include ladder", violations)


if __name__ == "__main__":
    unittest.main()
