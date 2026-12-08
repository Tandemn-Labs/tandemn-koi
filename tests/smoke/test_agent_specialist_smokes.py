import json
import unittest
from unittest.mock import Mock, patch

from resource_fixtures import option_snapshot
from resource_fixtures import planning_snapshot as ClusterResourceSnapshot
from resource_fixtures import rank as planned_rank
from src.agent.agent import KoiAgentHarness, PlanMaterializationError, SpecialistRunner
from src.agent.tools import agent_tools
from src.core.mechanism_registry import MechanismRegistry
from src.core.models import Mechanism, Plan, PlanAction, RankPlanningView, target_key
from src.infra.resource_map import ResourceMapManager

ENV = "reserved|aws|us-east-1|us-east-1b|L40S"
TARGET = target_key((ENV, "default", "g6e.xlarge"))


def _slice():
    return {"env_budget": {TARGET: 4}}


def _valid_place():
    return {
        "job_id": "job_1",
        "type": "place",
        "ladder": [
            planned_rank(
                cluster=ENV,
                node="g6e.xlarge",
                tp=1,
                maximum=4,
                minimum=4,
                mechanism_id="M_demo",
                engine_name="vllm",
            ).to_dict()
        ],
        "predicted_y": {},
        "predicted_sigma": 0.0,
        "budget_utilization": {TARGET: 4},
        "used_capacity": {TARGET: 4},
        "fitness": "happy",
        "marginal_value_of_more": {},
        "unused_capacity": {},
        "mechanism_ids": ["M_demo"],
        "new_mechanism_proposals": [],
        "reasoning": "canonical placement",
    }


class SpecialistSchemaSmokeTests(unittest.TestCase):
    def setUp(self):
        self.snapshot = option_snapshot(
            {ENV: {"free": 4, "gpu_type": "L40S"}},
            {ENV: {"g6e.xlarge": {"gpus_per_instance": 1, "free_instances": 4}}},
            [{"job_id": "job_1", "model_id": "Qwen/Qwen2.5-7B-Instruct", "kind": "online"}],
        )
        binding = patch.multiple(
            agent_tools._CTX,
            cluster_snapshot=self.snapshot,
            resource_map=ResourceMapManager(),
            validated_budget_book=None,
        )
        binding.start()
        self.addCleanup(binding.stop)

    def test_prompt_defines_single_rank_specialist_contract(self):
        prompt = SpecialistRunner._default_prompt("job_1", _slice(), {"job_id": "job_1"})

        self.assertIn("Ladder ranks are simultaneous deployment components", prompt)
        self.assertIn("return exactly one ladder rank", prompt)
        self.assertIn("deterministic candidate builder owns alternatives and composites", prompt)
        self.assertIn("Each chain has PP pods", prompt)
        self.assertIn("engine-internal DP", prompt)
        self.assertIn("keys: job_id, type, ladder", prompt)
        self.assertNotIn("user_id", KoiAgentHarness._plan_schema_section())

    def test_action_validation_errors_are_not_swallowed(self):
        proposal = _valid_place()
        proposal["service_class"] = "banana"
        violations = SpecialistRunner._validate(proposal, "job_1", _slice())
        self.assertTrue(any("service_class" in violation for violation in violations))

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
        harness = KoiAgentHarness.__new__(KoiAgentHarness)
        harness.resource_map = ResourceMapManager()
        try:
            with self.assertRaisesRegex(PlanMaterializationError, "unknown mechanism_id"):
                harness._validate_ladder(action, None, self.snapshot)
        finally:
            agent_tools._CTX.mechanism_registry = saved

    def test_placement_owns_named_launch_settings(self):
        launch = {
            "max_num_seq": 1,
            "max_num_batched_tokens": 2,
            "block_size": 3,
        }
        raw = _valid_place()["ladder"][0]
        raw["placement"].update(launch)
        explicit = RankPlanningView.from_dict(raw)
        self.assertEqual(explicit.placement.max_num_seq, 1)
        self.assertEqual(explicit.placement.max_num_batched_tokens, 2)
        self.assertEqual(explicit.placement.block_size, 3)
        with self.assertRaises(ValueError):
            RankPlanningView.from_dict({"aggregate": {"tp": 1, **launch}})

    def test_plan_action_and_rank_rationales_are_independent_and_round_trip(self):
        raw = _valid_place()
        raw["rationale"] = "Action rationale."
        raw["ladder"][0]["planning"]["rationale"] = "Rank-specific rationale."
        raw["ladder"].append(_valid_place()["ladder"][0])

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
            [rank.planning.rationale for rank in action.ladder],
            ["Rank-specific rationale.", None],
        )
        self.assertEqual(
            [rank.to_dict()["planning"].get("rationale") for rank in action.ladder],
            ["Rank-specific rationale.", None],
        )
        for rank in action.ladder:
            self.assertNotIn("rationale", rank.placement.to_dict())
            self.assertEqual(
                RankPlanningView.from_dict(rank.to_dict()).planning.rationale,
                rank.planning.rationale,
            )

        restored = PlanAction.from_dict(action.to_dict())
        self.assertEqual(restored.rationale, "Action rationale.")
        self.assertEqual(
            [rank.planning.rationale for rank in restored.ladder],
            ["Rank-specific rationale.", None],
        )

    def test_materialization_does_not_copy_action_rationale_to_ranks(self):
        raw = _valid_place()
        raw["ladder"][0]["placement"].update(min_chains=1, max_chains=1)
        raw["rationale"] = "Original action rationale."
        raw["ladder"][0]["planning"]["rationale"] = "Rank-specific rationale."
        raw["ladder"].append(
            {**raw["ladder"][0], "planning": {**raw["ladder"][0]["planning"], "rationale": None}}
        )
        action = PlanAction.from_dict(raw)
        action.rationale = "Final action rationale."
        plan = Plan(
            tick=1,
            actions=[action],
            tick_rationale="Plan rationale.",
        )
        harness = KoiAgentHarness.__new__(KoiAgentHarness)
        harness._current_tick = 1
        harness.resource_map = ResourceMapManager()

        with (
            patch.object(harness, "_materialize_launch_configs"),
            patch.object(harness, "_validate_ladder"),
            patch.object(agent_tools._CTX, "validated_budget_book", None),
        ):
            result = harness.materialize_plan(plan, self.snapshot)

        self.assertIs(result, plan)
        self.assertEqual(result.tick_rationale, "Plan rationale.")
        self.assertEqual(result.actions[0].rationale, "Final action rationale.")
        self.assertEqual(
            [rank.planning.rationale for rank in result.actions[0].ladder],
            ["Rank-specific rationale.", None],
        )

    def test_catalog_launch_config_is_added_after_parsing(self):
        model_id = "Qwen/Qwen2.5-7B-Instruct"
        snapshot = ClusterResourceSnapshot(
            1,
            {
                ENV: {
                    "free": 4,
                    "gpu_type": "L40S",
                    "pools": [{"instance_type": "g6e.xlarge", "gpus_per_instance": 1, "free": 4}],
                }
            },
            [],
            [{"job_id": "job_1", "model_id": model_id}],
            model_catalogs={
                model_id: {
                    "model_id": model_id,
                    "max_num_seq": [{"gpu_type": "L40S", "value": 128}],
                    "max_num_batched_tokens": [{"gpu_type": "L40S", "value": 4096}],
                    "block_size": [{"gpu_type": "L40S", "value": 16}],
                    "gpu_mem_util": 0.9,
                }
            },
            hardware_catalog={},
        )
        proposal = _valid_place()
        proposal["ladder"][0]["placement"].update(
            max_num_seq=1, max_num_batched_tokens=2, block_size=3
        )
        plan = Plan.from_raw({"actions": [proposal]}, tick=1)
        harness = KoiAgentHarness.__new__(KoiAgentHarness)
        harness.resource_map = Mock()
        harness._materialize_launch_configs(plan, snapshot)
        harness.resource_map.model_catalog.assert_not_called()

        config = plan.actions[0].ladder[0].placement.launch_config()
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

        snapshot = self.snapshot
        snapshot.job_intents["job_1"].job["peak_to_mean_ratio"] = 2

        saved = (agent_tools._CTX.mechanism_registry, agent_tools._CTX.resource_map)
        harness = KoiAgentHarness.__new__(KoiAgentHarness)
        try:
            harness.resource_map = ResourceMapManager()
            agent_tools._CTX.mechanism_registry = registry
            agent_tools._CTX.resource_map = None

            false_scope = _valid_place()
            false_scope["ladder"][0]["planning"]["mechanism_id"] = burst_id
            with self.assertRaisesRegex(PlanMaterializationError, "does not apply"):
                harness._validate_ladder(PlanAction.from_dict(false_scope), None, snapshot)

            partial = _valid_place()
            partial["ladder"][0]["planning"]["mechanism_id"] = partial_id
            harness._validate_ladder(PlanAction.from_dict(partial), None, snapshot)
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

        self.snapshot.job_intents["job_1"].job.update(
            status="running",
            health={
                "rehabilitation_eligible": True,
                "status": "critical",
                "reasons": ["zero_throughput"],
            },
        )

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
            harness = KoiAgentHarness.__new__(KoiAgentHarness)
            harness.resource_map = ResourceMapManager()
            harness._validate_ladder(
                action,
                None,
                self.snapshot,
                trusted_candidate=trusted,
            )

        self.assertEqual(action.keep_baseline_sigma, -2.0)
        self.assertEqual(action.swap_gain_over_keep, 3.0)

    def test_valid_canonical_place_passes(self):
        self.assertEqual(SpecialistRunner._validate(_valid_place(), "job_1", _slice()), [])

    def test_rank_schema_rejects_engine_footprint_and_ep_mismatch(self):
        oversized = _valid_place()
        oversized["ladder"][0]["placement"]["gpu_count"] = 8
        self.assertTrue(
            any(
                "gpu_count" in item
                for item in SpecialistRunner._validate(oversized, "job_1", _slice())
            )
        )

        expert_parallel = _valid_place()
        expert_parallel["ladder"][0]["placement"]["moe_expert_parallelism"] = 2
        self.assertTrue(
            any(
                "unsupported pod layout" in item
                for item in SpecialistRunner._validate(expert_parallel, "job_1", _slice())
            )
        )

    def test_place_and_swap_reject_multiple_simultaneous_ranks(self):
        for action_type in ("place", "swap"):
            with self.subTest(action_type=action_type):
                result = _valid_place()
                result["type"] = action_type
                result["ladder"].append(result["ladder"][0])

                violations = SpecialistRunner._validate(result, "job_1", _slice())

                self.assertIn(
                    f"{action_type} must return exactly one ladder rank; "
                    "ladder ranks are simultaneous deployment components",
                    violations,
                )

    def test_shorthand_ladder_fails(self):
        result = _valid_place()
        result["ladder"] = [{"env": ["reserved"], "config": {}}]
        violations = SpecialistRunner._validate(result, "job_1", _slice())
        self.assertIn("rank proposal fields must be placement and planning", violations)
        self.assertTrue(any("placement" in item for item in violations))

    def test_four_part_env_fails(self):
        result = _valid_place()
        result["used_capacity"] = {"aws|us-east-1|us-east-1b|L40S": 4}
        result["ladder"][0]["env"] = ["aws", "us-east-1", "us-east-1b", "L40S"]
        violations = SpecialistRunner._validate(result, "job_1", _slice())
        self.assertTrue(any("placement" in violation for violation in violations))

    def test_defer_must_not_include_ladder(self):
        result = _valid_place()
        result["type"] = "defer"
        violations = SpecialistRunner._validate(result, "job_1", _slice())
        self.assertIn("defer must not include ladder", violations)


if __name__ == "__main__":
    unittest.main()
