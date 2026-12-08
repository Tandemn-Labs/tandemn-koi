"""Compile deployment X from a proposed Placement and one frozen global snapshot."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from src.config.policy import load_config_policy
from src.core.models import PLACEMENT_LAUNCH_FIELDS, EnvLabel, RankPlanningView
from src.infra.resource_map import placement_environment

RankKey = tuple[str, str]
# TODO (hetarth): what are these needed for?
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


def build_deployment_x_index(snapshot, *, x_fields) -> DeploymentXIndex:
    if not x_fields:
        raise ValueError("candidate graph X fields are required")
    by_rank = {}
    for jid, job in snapshot.job_intents.items():
        ranks = [view for view in job.ranks.values() if view.resource_state is not None]
        total = sum(rank.placement.max_chains for rank in ranks)
        for rank in ranks:
            if not rank.placement.rank_id:
                raise ValueError("observed rank requires rank_id")
            x = build_rank_x(rank=rank, job_values=job.job, snapshot=snapshot, total_replicas=total)
            by_rank[(jid, rank.placement.rank_id)] = RankDeployment(
                job_id=jid,
                rank_id=rank.placement.rank_id,
                env_label=placement_environment(rank.placement, snapshot),
                x={**_project_x(x, x_fields), "workload_type": job.job["kind"]},
                v_predicted=dict(rank.planning.predicted_v or {}),
                y_predicted=dict(rank.planning.predicted_y or {}),
                prediction_lineage=rank.planning.prediction_lineage,
            )
    return DeploymentXIndex(by_rank)


def build_rank_x(
    *,
    rank: RankPlanningView,
    job_values: dict[str, Any],
    snapshot,
    total_replicas: int | None = None,
) -> dict[str, Any]:
    """GPU count is per chain; DP is the maximum chain count, applied only once."""
    if not snapshot.hardware_catalog:
        raise ValueError("hardware catalog is required to build deployment X")
    placement = rank.placement
    cluster = snapshot.get_cluster(placement.cluster_id)
    node = snapshot.get_node_type(*placement.target)
    market, cloud, region, zone, gpu_type = placement_environment(placement, snapshot)
    model_id = job_values["model_id"]
    catalog = snapshot.model_catalog(model_id, placement.engine_name)
    x = {
        **_available_x(_model_catalog_x(catalog, gpu_type)),
        **_available_x(job_values),
        **materialize_launch_config(catalog, gpu_type),
        **placement.launch_config(),
    }
    x.update(
        model_id=model_id,
        type=job_values["kind"],
        workload_type=job_values["kind"],
        cloud=cloud,
        region=region,
        zone=zone,
        market=market,
        gpu_type=gpu_type,
        instance_type=node.instance_type,
        gpu_count=placement.gpus_per_chain(),
        tp=placement.tensor_parallelism,
        pp=placement.pipeline_parallelism,
        dp=placement.max_chains,
        sp=1,
        cp=1,
        ep=1,
        prefill_worker_count=0,
        decode_worker_count=0,
    )
    hardware = _catalog_by_instance(snapshot.hardware_catalog)[(cloud, region, node.instance_type)]
    x.update(_hardware_x(hardware, gpu_type))
    x["gpu_per_node"] = node.accelerators_per_node
    x["interconnect_type"] = node.intra_node_interconnect
    for fabric in cluster.fabrics:
        if fabric.id == node.fabric_id:
            x["interconnect_type"] = fabric.transport
            if fabric.HasField("bandwidth_per_node_bps"):
                x["internode_bandwidth_gbps"] = fabric.bandwidth_per_node_bps / 1e9
    if node.price_per_node_hour:
        # TODO: definition of price per hour should be reasoned correctly - per node or per resource?
        x["price_per_hour"] = float(node.price_per_node_hour)
    _set_ratio(x, "attn_heads_per_kv_head", "num_attn_heads", "num_kv_heads")
    _set_ratio(x, "bandwidth_per_param", "gpu_bandwidth_gbps", "model_params_b")
    _set_ratio(x, "flops_per_param", "gpu_tflops_fp16", "model_params_b")
    x["num_nodes_per_chain"] = math.ceil(x["pp"] / (x["gpu_per_node"] // x["tp"]))
    share = _rank_traffic_share(rank, total_replicas or placement.max_chains)
    for name in ("request_arrival_rate", "total_token_budget"):
        if job_values.get(name) is not None:
            x[name] = float(job_values[name]) * share
    return x


def _model_catalog_x(catalog: dict, gpu_type: str) -> dict:
    return {
        key: _per_gpu_model_value(value, gpu_type, key) if key in _PER_GPU_MODEL_FIELDS else value
        for key, value in catalog.items()
        if key not in {"engine_defaults", "updated_at"}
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
        if key in PLACEMENT_LAUNCH_FIELDS and not _is_missing_x_value(value)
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


def _gpu_name(value):
    return str(value or "").upper().replace("_", "-")


def _set_ratio(x, out, numerator, denominator):
    top, bottom = x.get(numerator), x.get(denominator)
    if _is_missing_x_value(top) or _is_missing_x_value(bottom):
        return
    if float(bottom) == 0:
        raise ValueError(f"cannot derive {out}: {denominator} is zero")
    x[out] = float(top) / float(bottom)


def _rank_traffic_share(rank: RankPlanningView, total_replicas: int) -> float:
    replica_count = rank.placement.max_chains
    lineage = rank.planning.prediction_lineage
    admission = lineage.get("partial_admission") if isinstance(lineage, dict) else None
    if (
        total_replicas == replica_count
        and isinstance(admission, dict)
        and admission.get("mode") == "advisory"
        and admission.get("enforced") is False
    ):
        return 1.0
    value = rank.placement.rank_traffic_share
    if value is not None:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0 < value <= 1
        ):
            raise ValueError("rank_traffic_share must be finite and in (0, 1]")
        return float(value)
    if total_replicas == replica_count:
        return 1.0
    return replica_count / total_replicas if 0 < replica_count <= total_replicas else 1.0


def _project_x(x, x_fields):
    return {key: x[key] for key in x_fields if key in x and not _is_missing_x_value(x[key])}


def _available_x(values):
    return {key: value for key, value in values.items() if not _is_missing_x_value(value)}


def _is_missing_x_value(value):
    return value is None or value == "NA"
