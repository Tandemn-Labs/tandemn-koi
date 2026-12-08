from types import SimpleNamespace
from unittest.mock import patch

import pytest
from resource_fixtures import planning_snapshot as ClusterResourceSnapshot
from resource_fixtures import rank, resource_map
from resource_fixtures import rank as planned_rank
from resource_fixtures import snapshot as global_snapshot
from src.agent.tools import agent_tools
from src.agent.tools.agent_tools import _generated_tp_options, config_runnable
from src.config.policy import load_config_policy
from src.core.models import ActionType, Plan, PlanAction
from src.infra.resource_map import ResourceMapManager
from src.validation.validator import Validator


@pytest.fixture(autouse=True)
def planning_snapshot():
    rm = resource_map(count=4)
    rm.cluster_resource_maps[0].capacity_pools[0].node_types.add(
        id="a10g",
        accelerator_model="A10G",
        accelerators_per_node=8,
        total_count=4,
    )
    snapshot = global_snapshot({"phi": {"model_id": "microsoft/phi-4"}}, rm=rm)
    snapshot.model_catalogs["microsoft/phi-4"] = {
        "num_attn_heads": 40,
        "engine_defaults": {"vllm": {}},
    }
    with patch.object(agent_tools._CTX, "cluster_snapshot", snapshot):
        yield snapshot


JOB = {"model_id": "microsoft/phi-4", "kind": "online"}


def test_policy_resolves_phi_rules_and_global_tp_ceiling():
    policy = load_config_policy()

    assert policy.rule_for("H100", "microsoft/phi-4").allowed_tp == (1, 2)
    assert policy.rule_for("A100_80GB", "microsoft/phi-4").allowed_tp == (1, 2)
    assert policy.rule_for("MI300", "microsoft/phi-4").allowed_tp == (1, 2)

    ok, reason = config_runnable(
        rank(tp=8),
        JOB,
    )

    assert not ok
    assert "limits TP to 2" in reason


def test_policy_matches_servingsim_quantization_availability():
    policy = load_config_policy()

    expected_h100 = {
        "meta-llama/Llama-3.2-1B-Instruct": "fp16",
        "microsoft/phi-4": "fp16",
        "mistralai/Mixtral-8x7B-Instruct-v0.1": "bf16",
        "Qwen/Qwen2.5-Coder-32B-Instruct": "fp16",
    }
    for model_id, precision in expected_h100.items():
        assert policy.rule_for("H100", model_id).precision == precision

    assert policy.rule_for("L40S", "moonshotai/Kimi-K2-Instruct") is None
    assert policy.rule_for("L40S", "deepseek-ai/DeepSeek-V3") is None


def test_policy_accepts_allowed_phi_tp_and_enforces_known_gpu_rule():
    allowed, _ = config_runnable(
        rank(tp=2),
        JOB,
    )
    disallowed, reason = config_runnable(
        rank(tp=1, node="a10g"),
        JOB,
    )

    assert allowed
    assert not disallowed
    assert "allows TP [2]" in reason


def test_policy_precision_is_checked_when_catalog_launch_config_supplies_it():
    ok, reason = config_runnable(
        rank(tp=2, weight_dtype="float16"),
        JOB,
    )
    wrong_precision, wrong_reason = config_runnable(
        rank(tp=2, weight_dtype="bfloat16"),
        JOB,
    )

    assert ok
    assert reason == ""
    assert not wrong_precision
    assert "requires fp16 precision" in wrong_reason

    quantized, quantized_reason = config_runnable(
        rank(tp=2, weight_dtype="float16", weight_quantization_method="fp8"),
        JOB,
    )
    assert not quantized
    assert "requires fp16 precision" in quantized_reason


def test_expert_parallelism_is_fixed_to_one():
    valid, _ = config_runnable(
        rank(tp=4, moe_expert_parallelism=1),
        {"kind": "online"},
    )

    assert valid
    for ep in (2, 8, "1", 1.5, True):
        with_ep, reason = config_runnable(
            {"placement": {**rank(tp=4).placement.to_dict(), "moe_expert_parallelism": ep}},
            {"kind": "online"},
        )
        assert not with_ep
        assert "unsupported pod layout" in reason


def test_gpu_count_must_equal_engine_parallelism():
    proposed = rank(tp=2)
    assert proposed.placement.gpus_per_chain() == 2
    oversized, reason = config_runnable(
        {"placement": {**proposed.placement.to_dict(), "gpu_count": 8}}, {"kind": "online"}
    )
    assert not oversized
    assert "gpu_count" in reason


def test_validator_rejects_phi_tp8_from_snapshot_model_identity():
    snapshot = ClusterResourceSnapshot(
        1,
        {
            "reserved|aws|us-east-1|zone-a|H100": {
                "gpu_type": "H100",
                "free": 8,
                "pools": [{"instance_type": "p5.48xlarge", "gpus_per_instance": 8, "free": 8}],
            }
        },
        [],
        [{"job_id": "phi", "kind": "online", "model_id": "microsoft/phi-4"}],
        model_catalogs={},
        hardware_catalog={},
    )
    plan = {
        "actions": [
            {
                "job_id": "phi",
                "type": "place",
                "ladder": [
                    planned_rank(
                        cluster="reserved|aws|us-east-1|zone-a|H100",
                        node="p5.48xlarge",
                        tp=8,
                        mechanism_id=None,
                    ).to_dict()
                ],
            }
        ]
    }

    result = Validator().val_plan(plan, snapshot)

    assert not result.feasible
    assert any("C6 policy" in violation for violation in result.violations)

    rank = plan["actions"][0]["ladder"][0]
    rank["placement"]["tensor_parallelism"] = 2
    snapshot.model_catalogs = {
        "microsoft/phi-4": {
            "weight_dtype": "bfloat16",
            "engine_defaults": {"vllm": {"engine_name": "vllm"}},
        }
    }
    result = Validator().val_plan(plan, snapshot)
    assert not result.feasible
    assert any("requires fp16" in violation for violation in result.violations)


def test_generated_phi_frames_use_policy_tp_values_on_eight_gpu_instance():
    assert _generated_tp_options(
        heads=40,
        gpu_cap=8,
        gpu_type="H100",
        model_id="microsoft/phi-4",
        allocation_kind="instance",
    ) == [1, 2]


@pytest.mark.parametrize("tp,feasible", [(8, False), (4, True)])
def test_tool_and_final_validator_share_attention_head_check(planning_snapshot, tp, feasible):
    snapshot = planning_snapshot
    job = snapshot.job_intents["phi"].job
    job["model_id"] = "unlisted-model"
    snapshot.model_catalogs["unlisted-model"] = {
        "num_attn_heads": 28,
        "engine_defaults": {"vllm": {}},
    }
    proposed = rank(tp=tp)
    plan = Plan(1, [PlanAction("phi", ActionType.PLACE, [proposed])])
    validator = Validator()
    assert config_runnable(proposed, job)[0] is feasible
    with patch.multiple(
        agent_tools._CTX,
        plan_validator=validator,
        resource_map=ResourceMapManager(),
        slow_loop=SimpleNamespace(state=SimpleNamespace(B_t=2)),
    ):
        checked = agent_tools.check_feasibility(plan)
    final = validator.val_plan(plan, snapshot)
    assert final.feasible is feasible
    assert checked["violations"] == final.violations
    if not feasible:
        assert any("28 attention heads" in violation for violation in final.violations)


def test_footprint_ceiling_is_enforced_by_final_validator():
    snapshot = global_snapshot(rm=resource_map(count=2))
    validator = Validator()
    plan = Plan(1, [PlanAction("job", ActionType.PLACE, [rank(tp=8)])])
    with patch.multiple(
        agent_tools._CTX,
        cluster_snapshot=snapshot,
        plan_validator=validator,
        resource_map=ResourceMapManager(),
        slow_loop=SimpleNamespace(state=SimpleNamespace(B_t=2)),
    ):
        checked = agent_tools.check_feasibility(plan)
    final = validator.val_plan(plan, snapshot)
    assert not final.feasible
    assert checked["violations"] == final.violations
    assert any("footprint ceiling" in violation for violation in final.violations)
    snapshot.job_intents["job"].job["status"] = "running"
    plan.actions[0].type = ActionType.SWAP
    assert validator.val_plan(plan, snapshot).feasible
