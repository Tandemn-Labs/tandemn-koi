"""Compile deployment X from a proposed Placement and one frozen global snapshot."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from src.config.policy import load_config_policy
from src.core.models import PLACEMENT_LAUNCH_FIELDS, EnvLabel, RankPlanningView
from src.infra.resource_map import placement_environment

RankKey = tuple[str, str]
_PER_GPU_MODEL_FIELDS = {"max_num_seq", "max_num_batched_tokens", "block_size", "kv_cache_dtype"}
_GPU_FIELDS = (
    "gpu_bandwidth_gbps",
    "gpu_tflops_fp16",
    "cuda_compute_capability",
    "gpu_generation",
    "nvlink_bandwidth_gbps",
    "pcie_bandwidth_gbps",
    "gpu_watts",
)


@dataclass
class RankDeployment:
    job_id: str
    rank_id: str
    env_label: EnvLabel
    x: dict[str, object]
    v_predicted: dict[str, float]
    y_predicted: dict[str, float]
    prediction_lineage: dict | None = None


@dataclass
class DeploymentXIndex:
    by_rank: dict[RankKey, RankDeployment]

    def resolve(self, job_id: str, rank_id: str | None = None) -> RankDeployment:
        if rank_id is None:
            raise ValueError("rank_id is required to resolve deployment X")
        return self.by_rank[(job_id, rank_id)]


def build_deployment_x_index(
    snapshot: Any,
    *,
    x_fields: list[str] | tuple[str, ...],
) -> DeploymentXIndex:
    """Return the rank-level X index consumed by S2 evidence creation."""
    if not x_fields:
        raise ValueError("candidate graph X fields are required")

    active_jobs = list(snapshot.active_jobs_summary())
    if not any(job.get("active_chains") for job in active_jobs):
        return DeploymentXIndex({})
    if not snapshot.hardware_catalog:
        raise ValueError("hardware catalog is required to build deployment X")

    resources = dict(snapshot.resources_summary())
    catalog = _catalog_by_instance(snapshot.hardware_catalog)
    by_rank: dict[RankKey, RankDeployment] = {}

    for job in active_jobs:
        job_id = str(job["job_id"])
        groups = _groups_by_rank(job["active_chains"])
        total_replicas = sum(len(chains) for chains in groups.values())
        for rank_id, chains in groups.items():
            by_rank[(job_id, rank_id)] = _rank_deployment(
                job=job,
                job_id=job_id,
                rank_id=rank_id,
                chains=chains,
                total_replicas=total_replicas,
                resources=resources,
                catalog=catalog,
                model_catalogs=snapshot.model_catalogs,
                x_fields=x_fields,
            )
    return DeploymentXIndex(by_rank)


def build_rank_x(
    *,
    job_values: dict[str, Any],
    shape: dict[str, Any],
    env: EnvLabel,
    resources: dict[str, Any],
    hardware_catalog: dict[str, Any],
    model_catalog: dict[str, Any],
    replica_count: int,
    total_replicas: int | None = None,
) -> dict[str, Any]:
    """Build one rank's unprojected X from the same sources S2 uses."""
    return _rank_x(
        job_values=job_values,
        shape=shape,
        env=env,
        resources=resources,
        catalog=_catalog_by_instance(hardware_catalog),
        model_catalog=model_catalog,
        replica_count=replica_count,
        total_replicas=total_replicas or replica_count,
    )


def _groups_by_rank(chains: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group chain replicas by explicit rank id."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for chain in chains:
        shape = dict(chain["shape_json"])
        rank_id = shape.get("rank_id")
        if not rank_id:
            raise ValueError(f"chain {chain.get('chain_id')!r} missing rank_id")
        groups.setdefault(str(rank_id), []).append(chain)
    return groups


def _rank_deployment(
    *,
    job: dict[str, Any],
    job_id: str,
    rank_id: str,
    chains: list[dict[str, Any]],
    total_replicas: int,
    resources: dict[str, Any],
    catalog: dict[tuple[str, str, str], dict[str, Any]],
    model_catalogs: dict[str, dict[str, Any]],
    x_fields: list[str] | tuple[str, ...],
) -> RankDeployment:
    """Assemble, enrich, derive, and filter X for one rank."""
    shape = dict(chains[0]["shape_json"])
    env = _env(chains[0])
    replica_count = len(chains)
    for chain in chains[1:]:
        if _env(chain) != env:
            raise ValueError(f"rank {rank_id!r} has mixed env labels")

    job_values = _job_x(job)
    model_id = _model_id(job_values, shape)
    x = _rank_x(
        job_values=job_values,
        shape=shape,
        env=env,
        resources=resources,
        catalog=catalog,
        model_catalog=model_catalogs[model_id],
        replica_count=replica_count,
        total_replicas=total_replicas,
    )

    projected_x = _project_x(x, x_fields)
    workload_type = job_values.get("workload_type") or job_values.get("type") or job.get("kind")
    if workload_type is not None:
        projected_x["workload_type"] = str(workload_type).lower()
    return RankDeployment(
        job_id=job_id,
        rank_id=rank_id,
        env_label=env,
        x=projected_x,
        v_predicted={
            name: value
            for name, value in dict(shape.get("predicted_v") or {}).items()
            if value is not None
        },
        y_predicted={
            name: value
            for name, value in dict(shape.get("predicted_y") or {}).items()
            if value is not None
        },
        prediction_lineage=dict(shape.get("prediction_lineage") or {}) or None,
    )


def _rank_x(
    *,
    job_values: dict[str, Any],
    shape: dict[str, Any],
    env: EnvLabel,
    resources: dict[str, Any],
    catalog: dict[tuple[str, str, str], dict[str, Any]],
    model_catalog: dict[str, Any],
    replica_count: int,
    total_replicas: int,
) -> dict[str, Any]:
    catalog_x = _model_catalog_x(model_catalog, env[4])
    x: dict[str, Any] = {
        **_available_x(catalog_x),
        **_available_x(job_values),
        **_available_x({key: value for key, value in shape.items() if key not in _X_SKIP}),
    }
    x["market"] = env[0]
    x["cloud"] = env[1]
    x["region"] = env[2]
    x["gpu_type"] = env[4]
    x.setdefault("sp", 1)
    x.setdefault("ep", 1)
    x.setdefault("cp", 1)
    x["dp"] = replica_count
    x["prefill_worker_count"] = 0
    x["decode_worker_count"] = 0

    pool = _resource_pool(resources, env, str(x["instance_type"]))
    x["interconnect_type"] = pool["fabric_type"]

    hardware = catalog[(env[1], env[2], str(x["instance_type"]))]
    x.update(_hardware_x(hardware, env[4]))
    _derive_x(x)
    _allocate_load_x(x, job_values, shape, replica_count, total_replicas)
    return x


def _job_x(job: dict[str, Any]) -> dict[str, Any]:
    """Flatten job spec/profile fields that can contribute to X."""
    spec = dict(job.get("spec_json") or {})
    values: dict[str, Any] = {}
    for source in (spec, spec.get("features"), spec.get("job_features"), job.get("job_features")):
        if isinstance(source, dict):
            values.update({key: value for key, value in source.items() if key in _USER_JOB_X})
            for nested in ("model_profile", "model_config", "workload_profile", "slo"):
                if isinstance(source.get(nested), dict):
                    values.update(
                        {key: value for key, value in source[nested].items() if key in _USER_JOB_X}
                    )
    for canonical, aliases in _ALIASES.items():  # this is just aliasing the names
        for alias in aliases:
            if alias in values:
                values[canonical] = values[alias]
                break
    return values


def _model_id(job_values: dict[str, Any], shape: dict[str, Any]) -> str:
    for source in (shape, job_values):
        value = source.get("model_id")
        if value:
            return str(value)
    raise ValueError("model_id is required to build deployment X")


def _model_catalog_x(catalog: dict[str, Any], gpu_type: str) -> dict[str, Any]:
    return {
        key: _per_gpu_model_value(value, gpu_type, key) if key in _PER_GPU_MODEL_FIELDS else value
        for key, value in catalog.items()
        if key not in _MODEL_IDENTITY_FIELDS
    }


def materialize_launch_config(catalog: dict, gpu_type: str) -> dict:
    """
    Resolve catalog-owned engine settings for the chosen GPU.

    Koi's agent chooses the placement: where to run, TP/PP, and chain
    counts. This function supplies engine settings the agent does not
    choose, such as engine_name, max_model_len, and gpu_mem_util.

    Including these settings in the deployment intent lets the operator
    launch with the same defaults Koi used for prediction. They also
    provide deployment context for Koi's learning.

    Resolves GPU-specific catalog values and applies fixed launch policy,
    including required precision adjustments.
    """
    if catalog.get("pd_enabled"):
        raise ValueError("unsupported pod layout: prefill/decode disaggregation is disabled")
    resolved = _model_catalog_x(catalog, gpu_type)
    config = {
        key: value
        for key, value in resolved.items()
        if key in _LAUNCH_CONFIG_FIELDS and not _is_missing_x_value(value)
    }
    rule = load_config_policy().rule_for(gpu_type, str(catalog.get("model_id") or ""))
    if (
        rule is not None
        and rule.precision == "bf16"
        and str(config.get("weight_quantization_method") or "none").lower() == "none"
        and str(config.get("weight_dtype") or "").lower() in {"float16", "fp16"}
    ):
        config["weight_dtype"] = "bfloat16"
    return config

# TODO (hetarth): these helper functions were added due to the old GPU names and 
# dictionaries. Revisit after db is fully migrated
def _per_gpu_model_value(value, gpu_type, field):
    if not isinstance(value, list):
        return value
    if not value:
        return None
    for entry in value:
        if _gpu_name(entry.get("gpu_type")) == _gpu_name(gpu_type):
            return entry.get("value")
    raise ValueError(f"model catalog field {field!r} missing gpu_type {gpu_type!r}")


def _catalog_by_instance(catalog: dict) -> dict:
    return {
        (cloud, region["region"], instance["instance_type"]): instance
        for cloud, provider in catalog.items()
        for region in provider["regions"]
        for instance in region["instance_types"]
    }


def hardware_gpu_memory_gb(
    catalog, provider: str, region: str, instance_type: str, accelerator_model: str
) -> float | None:
    try:
        hardware = _catalog_by_instance(catalog)[(provider, region, instance_type)]
        return float(_gpu(hardware, accelerator_model)["memory_mib_each"]) / 1024
    except (KeyError, TypeError, ValueError):
        return None


def _hardware_x(hardware, gpu_type):
    gpu = _gpu(hardware, gpu_type)
    out = {key: gpu[key] for key in _GPU_FIELDS if key in gpu and not _is_missing_x_value(gpu[key])}
    out["gpu_mem_gb"] = float(gpu["memory_mib_each"]) / 1024
    out["gpu_per_node"] = gpu["count"]
    cards = hardware.get("network", {}).get("network_cards", [])
    if cards:
        out["internode_bandwidth_gbps"] = max(float(card["peak_bandwidth_gbps"]) for card in cards)
    return out


def _gpu(hardware, gpu_type):
    for accelerator in hardware["accelerators"]:
        if accelerator.get("kind") == "gpu" and _gpu_name(gpu_type) in {
            _gpu_name(accelerator.get("name")),
            _gpu_name(accelerator.get("canonical_gpu_name")),
        }:
            return dict(accelerator)
    raise ValueError(f"hardware catalog missing GPU accelerator {gpu_type!r}")


def _gpu_name(value: object) -> str:
    """Normalize Store and catalog GPU labels before matching them."""
    normalized = str(value or "").upper().replace("_", "-")
    return _GPU_NAME_ALIASES.get(normalized, normalized)


def _network_bandwidth(hardware: dict[str, Any]) -> float | None:
    """Return peak network bandwidth when the catalog provides network cards."""
    cards = hardware.get("network", {}).get("network_cards", [])
    if not cards:
        return None
    return max(float(card["peak_bandwidth_gbps"]) for card in cards)


def _derive_x(x: dict[str, Any]) -> None:
    """Compute derived X values from already assembled source fields."""
    _set_ratio(x, "attn_heads_per_kv_head", "num_attn_heads", "num_kv_heads")
    _set_ratio(x, "bandwidth_per_param", "gpu_bandwidth_gbps", "model_params_b")
    _set_ratio(x, "flops_per_param", "gpu_tflops_fp16", "model_params_b")
    gpu_count = x["count"] if "count" in x else x["gpu_count"]
    x["num_nodes_per_chain"] = math.ceil(float(gpu_count) / float(x["gpu_per_node"]))


def _set_ratio(x: dict[str, Any], out: str, numerator: str, denominator: str) -> None:
    """Set a derived ratio only when both source fields are present."""
    top = x.get(numerator)
    bottom = x.get(denominator)
    if _is_missing_x_value(top) or _is_missing_x_value(bottom):
        return
    assert top is not None and bottom is not None
    bottom = float(bottom)
    if bottom == 0.0:
        raise ValueError(f"cannot derive {out}: {denominator} is zero")
    x[out] = float(top) / bottom


def _allocate_load_x(
    x: dict[str, Any],
    job_values: dict[str, Any],
    shape: dict[str, Any],
    replica_count: int,
    total_replicas: int,
) -> None:
    """Allocate job-level load to a rank as its FULL traffic share.

    The surrogate now simulates num_workers = dp = replica_count workers and splits
    this load across them internally (round_robin), so we must pass the rank's whole
    offered load here and let DynoSim divide it. Dividing by replica_count here too
    made the simulator see load/replica_count^2 per worker -> queueing/latency were
    under-predicted by the replica factor. size_ladder searches replica_count against
    the surrogate's latency, so the load it hands in is already the rank's share.
    """
    share = _rank_traffic_share(shape, replica_count, total_replicas)
    for field in _LOAD_FIELDS:
        value = job_values.get(field)
        if not _is_missing_x_value(value):
            assert value is not None
            x[field] = float(value) * share


def _rank_traffic_share(shape: dict[str, Any], replica_count: int, total_replicas: int) -> float:
    """Return a valid explicit rank share, or the single-rank default."""
    lineage = shape.get("prediction_lineage")
    partial_admission = lineage.get("partial_admission") if isinstance(lineage, dict) else None
    if (
        total_replicas == replica_count
        and isinstance(partial_admission, dict)
        and partial_admission.get("mode") == "advisory"
        and partial_admission.get("enforced") is False
    ):
        return 1.0
    for key in ("rank_traffic_share", "traffic_share"):
        value = shape.get(key)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{key} must be finite and in (0, 1]")
        share = float(value)
        if not math.isfinite(share) or share <= 0.0 or share > 1.0:
            raise ValueError(f"{key} must be finite and in (0, 1]")
        return share
    if total_replicas == replica_count:
        return 1.0
    # The launch compile keeps config knobs but drops top-level rank fields, so
    # a deployed multi-rank shape can lack the planned share (koi_debug_run_v4:
    # this raise wedged the whole control loop in S1_OBSERVE, 1,744 aborted
    # ticks). Attribute load by replica proportion instead of raising -
    # telemetry corrects the estimate as soon as it observes the deployment.
    share = replica_count / total_replicas if 0 < replica_count <= total_replicas else 1.0
    log.warning(
        "multi-rank shape missing rank_traffic_share; using replica proportion "
        "%.4f (%d of %d replicas)",
        share,
        replica_count,
        total_replicas,
    )
    return share


def _project_x(x: dict[str, Any], x_fields: list[str] | tuple[str, ...]) -> dict[str, object]:
    """Keep available values from the candidate graph's X vocabulary."""
    return {key: x[key] for key in x_fields if key in x and not _is_missing_x_value(x[key])}


def _available_x(values: dict[str, Any]) -> dict[str, Any]:
    """Return source values that are known rather than absent sentinels."""
    return {key: value for key, value in values.items() if not _is_missing_x_value(value)}


def _is_missing_x_value(value: object) -> bool:
    """Return whether a source value represents unknown deployment X."""
    return value is None or value == "NA"
