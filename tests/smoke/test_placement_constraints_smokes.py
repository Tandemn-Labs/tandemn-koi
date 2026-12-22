from unittest.mock import patch

import pytest
from resource_fixtures import rank, resource_map, snapshot
from src.agent.learning.slow_loop import SlowState
from src.agent.tools import legacy_agent_tools as agent_tools
from src.core.models import ActionType, Plan, PlanAction
from src.deployment_x import materialize_launch_config
from src.system.infra.resource_map import ResourceMapManager
from src.validation import Validator, rank_configuration_error


def test_catalog_precision_is_not_overridden_or_copied_into_placement():
    config = materialize_launch_config(
        {
            "model_id": "meta-llama/Llama-3.3-70B-Instruct",
            "weight_dtype": "float16",
            "engine_name": "vllm",
        },
        "H100",
    )
    assert config == {"engine_name": "vllm"}


@pytest.mark.parametrize(
    "field",
    [
        "weight_dtype",
        "weight_quantization_method",
        "weight_quantization_bits",
        "scheduling_policy",
        "router_policy",
    ],
)
def test_placement_rejects_catalog_and_job_owned_fields(field):
    with pytest.raises(TypeError, match=field):
        rank(**{field: "override"})


def test_phi_tp8_is_governed_by_catalog_geometry_not_model_policy():
    snap = snapshot({"phi": {"model_id": "microsoft/phi-4"}}, rm=resource_map(count=4))
    snap.model_catalogs["microsoft/phi-4"].update(num_attn_heads=40, num_kv_heads=8)
    job = snap.job_intents["phi"].job
    proposed = rank(tp=8)
    assert rank_configuration_error(proposed.placement, job, snap) is None
    plan = Plan(1, [PlanAction("phi", ActionType.PLACE, [proposed])])
    assert Validator().val_plan(plan, snap).feasible
    assert agent_tools._generated_tp_options(heads=40, gpu_cap=8) == [1, 2, 4, 8]


@pytest.mark.parametrize(
    "tp,pp,field,value",
    [
        (8, 1, "num_attn_heads", 28),
        (4, 1, "num_kv_heads", 2),
        (1, 3, "num_hidden_layers", 16),
    ],
)
def test_tool_and_validator_keep_model_sharding_checks(tp, pp, field, value):
    snap = snapshot(rm=resource_map(count=4))
    snap.model_catalogs["model"][field] = value
    proposed = rank(tp=tp, pp=pp)
    plan = Plan(1, [PlanAction("job", ActionType.PLACE, [proposed])])
    validator = Validator()
    with patch.multiple(
        agent_tools._CTX,
        cluster_snapshot=snap,
        plan_validator=validator,
        resource_map=ResourceMapManager(),
        slow_state=SlowState(tick=1, B_t=2),
    ):
        assert not agent_tools.config_runnable(proposed, snap.job_intents["job"].job)[0]
        checked = agent_tools.check_feasibility(plan)
    final = validator.val_plan(plan, snap)
    assert not final.feasible
    assert checked["violations"] == final.violations


@pytest.mark.parametrize("ep", [2, 8, "1", 1.5, True])
def test_expert_parallelism_remains_fixed_to_one(ep):
    with pytest.raises(ValueError, match="unsupported pod layout"):
        rank(moe_expert_parallelism=ep)


def test_footprint_and_pod_width_are_still_enforced():
    snap = snapshot(rm=resource_map(count=2))
    plan = Plan(1, [PlanAction("job", ActionType.PLACE, [rank(tp=8)])])
    result = Validator().val_plan(plan, snap)
    assert any("footprint ceiling" in violation for violation in result.violations)
    assert (
        rank_configuration_error(rank(tp=16).placement, snap.job_intents["job"].job, snap)
        == "TP accelerators must fit on one node"
    )
