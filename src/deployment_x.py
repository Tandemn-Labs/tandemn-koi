"""Compile deployment X from a proposed Placement and one frozen global snapshot."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

from pydantic import BaseModel, ConfigDict
from tandemn.resourcemap.v1alpha1 import resource_map_pb2

from src.core.models import PLACEMENT_LAUNCH_FIELDS, Placement
from src.system.api.schemas import JobEngineArguments, JobIntent, JobSpec, JobSubmission
from src.system.infra.resource_map import _MARKETS, GlobalPlanningSnapshot

type XValue = str | int | float | bool
type XFeatures = dict[str, XValue]


class ModelArchitecture(BaseModel):
    """Captured model-catalog facts, excluding engine defaults and bookkeeping."""

    model_config = ConfigDict(frozen=True, strict=True, allow_inf_nan=False)

    model_params_b: float | None = None
    model_size_gb: float | None = None
    num_hidden_layers: int | None = None
    hidden_size: int | None = None
    num_attn_heads: int | None = None
    num_kv_heads: int | None = None
    attn_heads_per_kv_head: float | None = None
    intermediate_size: int | None = None
    max_pos_embeddings: int | None = None
    vocab_size: int | None = None
    is_moe: bool | None = None
    num_routed_experts: int | None = None
    num_active_experts: int | None = None
    weight_dtype: str | None = None
    weight_quantization_method: str | None = None
    weight_quantization_bits: int | None = None
    sliding_window_size: int | None = None
    min_chain_warmup_time: float | None = None


# TODO (hetarth) - these fields NEED to exist in the hardware catalog
# which has been left unchanged, so we can keep it unchanged
class GpuHardware(BaseModel):
    """Specifications of the selected accelerator, when reported."""

    model_config = ConfigDict(frozen=True, strict=True, allow_inf_nan=False)

    memory_mib_each: float | None = None
    gpu_bandwidth_gbps: float | None = None
    gpu_tflops_fp16: float | None = None
    cuda_compute_capability: str | float | None = None
    gpu_generation: str | None = None
    nvlink_bandwidth_gbps: float | None = None
    pcie_bandwidth_gbps: float | None = None
    gpu_watts: float | None = None


class NetworkCard(BaseModel):
    """The network-card fact used by the existing bandwidth estimate."""

    model_config = ConfigDict(frozen=True, strict=True, allow_inf_nan=False)

    peak_bandwidth_gbps: float | None = None


@dataclass(frozen=True)
class InstanceHardware:
    gpu: GpuHardware
    network_cards: tuple[NetworkCard, ...]


@dataclass(frozen=True)
class DeploymentX:
    """One resolved rank and its workload context from a single planning snapshot."""

    job: JobSubmission
    placement: Placement
    model: ModelArchitecture
    cluster: resource_map_pb2.ClusterIdentity
    node: resource_map_pb2.NodeType
    fabric: resource_map_pb2.Fabric | None
    hardware: InstanceHardware


def assemble_deployment_x(
    *, snapshot: GlobalPlanningSnapshot, job_id: str, placement: Placement
) -> DeploymentX:
    """Select captured inputs without resolving settings or evaluating a deployment."""
    record = snapshot.get_job_detail(job_id).job
    intent = JobIntent.model_validate(
        _without_missing_values(
            {
                "target_p99_ttft_ms": record.get("target_p99_ttft_ms"),
                "target_p99_tpot_ms": record.get("target_p99_tpot_ms"),
                "deadline_hrs": record.get("deadline_hrs"),
                "isl_token_avg": record.get("isl_token_avg"),
                "isl_token_min": record.get("isl_token_min"),
                "isl_token_max": record.get("isl_token_max"),
                "isl_distribution_type": record.get("isl_distribution_type"),
                "osl_token_avg": record.get("osl_token_avg"),
                "osl_token_min": record.get("osl_token_min"),
                "osl_token_max": record.get("osl_token_max"),
                "osl_distribution_type": record.get("osl_distribution_type"),
                "request_arrival_rate": record.get("request_arrival_rate"),
                "max_concurrent_streaming": record.get("max_concurrent_streaming"),
                "request_arrival_pattern": record.get("request_arrival_pattern"),
                "peak_to_mean_ratio": record.get("peak_to_mean_ratio"),
                "workload_prefix_concentration": record.get("workload_prefix_concentration"),
                "multi_turn_ratio": record.get("multi_turn_ratio"),
                "shared_prefix_length_avg": record.get("shared_prefix_length_avg"),
                "is_session_affinity": record.get("is_session_affinity"),
                "total_token_budget": record.get("total_token_budget"),
                "priority_class": record.get("priority_class"),
                "scheduling_policy": record.get("scheduling_policy"),
                "router_policy": record.get("router_policy"),
            }
        )
    )
    job = JobSubmission(
        kind=record["kind"],
        spec=JobSpec(
            model_id=record["model_id"],
            job_intent=intent,
            engine_config=(
                JobEngineArguments(extra_args=record["extra_args"])
                if record.get("extra_args") is not None
                else None
            ),
        ),
    )
    cluster = snapshot.get_cluster(placement.cluster_id)
    node = snapshot.get_node_type(*placement.target)
    if placement.tensor_parallelism > node.accelerators_per_node:
        raise ValueError("TP accelerators must fit on one node")
    provider = snapshot.hardware_catalog.get(cluster.cluster.provider) or {}
    region: dict[str, Any] = next(
        (
            region
            for region in provider.get("regions") or []
            if region["region"] == cluster.cluster.region
        ),
        {},
    )
    instance: dict[str, Any] = next(
        (
            instance
            for instance in region.get("instance_types") or []
            if instance["instance_type"] == node.instance_type
        ),
        {},
    )
    accelerator: dict[str, Any] = next(
        (
            gpu
            for gpu in instance.get("accelerators") or []
            if gpu.get("kind") == "gpu"
            and _gpu_name(node.accelerator_model)
            in {_gpu_name(gpu.get("name")), _gpu_name(gpu.get("canonical_gpu_name"))}
        ),
        {},
    )
    return DeploymentX(
        job=job,
        placement=placement,
        model=ModelArchitecture.model_validate(
            _without_missing_values(snapshot.model_catalogs.get(job.spec.model_id) or {})
        ),
        cluster=cluster.cluster,
        node=node,
        fabric=next((fabric for fabric in cluster.fabrics if fabric.id == node.fabric_id), None),
        hardware=InstanceHardware(
            gpu=GpuHardware.model_validate(_without_missing_values(accelerator)),
            network_cards=tuple(
                NetworkCard.model_validate(_without_missing_values(card))
                for card in (instance.get("network") or {}).get("network_cards") or []
            ),
        ),
    )


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None:
        return None
    if denominator == 0:
        raise ValueError("cannot calculate a ratio with a zero denominator")
    return numerator / denominator


def build_deployment_x(x: DeploymentX) -> XFeatures:
    """Export explicit scalar facts; do not fetch data, choose settings, or mutate X."""
    workload = x.job.spec.job_intent
    placement, model, node, gpu = x.placement, x.model, x.node, x.hardware.gpu
    share = placement.rank_traffic_share
    if (
        isinstance(share, bool)
        or not isinstance(share, int | float)
        or not math.isfinite(share)
        or not 0 < share <= 1
    ):
        raise ValueError("rank_traffic_share must be assigned, finite and in (0, 1]")

    head_ratio = _ratio(model.num_attn_heads, model.num_kv_heads)
    internode_bandwidth = max(
        (
            card.peak_bandwidth_gbps
            for card in x.hardware.network_cards
            if card.peak_bandwidth_gbps is not None
        ),
        default=None,
    )
    interconnect_type = node.intra_node_interconnect
    if x.fabric is not None:
        interconnect_type = x.fabric.transport
        if x.fabric.HasField("bandwidth_per_node_bps"):
            internode_bandwidth = x.fabric.bandwidth_per_node_bps / 1e9
    pods_per_node = node.accelerators_per_node // placement.tensor_parallelism
    values = {
        "model_id": x.job.spec.model_id,
        # TODO (hetarth) - code smell, why is type and kind the same?  huh?
        "type": x.job.kind,
        "workload_type": x.job.kind,
        "model_params_b": model.model_params_b,
        "model_size_gb": model.model_size_gb,
        "num_hidden_layers": model.num_hidden_layers,
        "hidden_size": model.hidden_size,
        "num_attn_heads": model.num_attn_heads,
        "num_kv_heads": model.num_kv_heads,
        "attn_heads_per_kv_head": (
            head_ratio if head_ratio is not None else model.attn_heads_per_kv_head
        ),
        "intermediate_size": model.intermediate_size,
        "max_pos_embeddings": model.max_pos_embeddings,
        "vocab_size": model.vocab_size,
        "is_moe": model.is_moe,
        "num_routed_experts": model.num_routed_experts,
        "num_active_experts": model.num_active_experts,
        "sliding_window_size": model.sliding_window_size,
        "min_chain_warmup_time": model.min_chain_warmup_time,
        "weight_dtype": model.weight_dtype,
        "weight_quantization_method": model.weight_quantization_method,
        "weight_quantization_bits": model.weight_quantization_bits,
        "cloud": x.cluster.provider or None,
        "region": x.cluster.region or None,
        "zone": node.zone or None,
        "market": (
            _MARKETS[node.availability_model]
            if node.availability_model != resource_map_pb2.AVAILABILITY_MODEL_UNSPECIFIED
            else None
        ),
        "gpu_type": node.accelerator_model or None,
        "instance_type": node.instance_type or None,
        "interconnect_type": interconnect_type or None,
        # TODO: definition of price per hour should be reasoned correctly - per node or per resource?
        "price_per_hour": float(node.price_per_node_hour) if node.price_per_node_hour else None,
        "tp": placement.tensor_parallelism,
        "pp": placement.pipeline_parallelism,
        "dp": placement.max_chains,
        "gpu_count": placement.gpus_per_chain(),
        "gpu_per_node": node.accelerators_per_node,
        "num_nodes_per_chain": math.ceil(placement.pipeline_parallelism / pods_per_node),
        "sp": 1,
        "cp": 1,
        "ep": 1,
        "pd_enabled": False,
        "prefill_worker_count": 0,
        "decode_worker_count": 0,
        "gpu_mem_gb": gpu.memory_mib_each / 1024 if gpu.memory_mib_each is not None else None,
        "gpu_bandwidth_gbps": gpu.gpu_bandwidth_gbps,
        "gpu_tflops_fp16": gpu.gpu_tflops_fp16,
        "cuda_compute_capability": gpu.cuda_compute_capability,
        "gpu_generation": gpu.gpu_generation,
        "nvlink_bandwidth_gbps": gpu.nvlink_bandwidth_gbps,
        "pcie_bandwidth_gbps": gpu.pcie_bandwidth_gbps,
        "gpu_watts": gpu.gpu_watts,
        "internode_bandwidth_gbps": internode_bandwidth,
        "bandwidth_per_param": _ratio(gpu.gpu_bandwidth_gbps, model.model_params_b),
        "flops_per_param": _ratio(gpu.gpu_tflops_fp16, model.model_params_b),
        "engine_name": placement.engine_name,
        "engine_version": placement.engine_version,
        "inference_framework": placement.inference_framework,
        "moe_expert_parallelism": placement.moe_expert_parallelism,
        "moe_tensor_parallelism": placement.moe_tensor_parallelism,
        "max_model_len": placement.max_model_len,
        "gpu_mem_util": placement.gpu_mem_util,
        "max_num_seq": placement.max_num_seq,
        "max_num_batched_tokens": placement.max_num_batched_tokens,
        "block_size": placement.block_size,
        "kv_cache_dtype": placement.kv_cache_dtype,
        "attn_backend": placement.attn_backend,
        "activation_quantization_method": placement.activation_quantization_method,
        "activation_dtype": placement.activation_dtype,
        "prefix_cache_enabled": placement.prefix_cache_enabled,
        "chunked_prefill_enabled": placement.chunked_prefill_enabled,
        "lmcache_enabled": placement.lmcache_enabled,
        "spec_decoding_enabled": placement.spec_decoding_enabled,
        "draft_model_id": placement.draft_model_id,
        "spec_decoding_method": placement.spec_decoding_method,
        "num_speculative_tokens": placement.num_speculative_tokens,
        "spec_acceptance_threshold": placement.spec_acceptance_threshold,
        "cuda_graph_enabled": placement.cuda_graph_enabled,
        "torch_compile_enabled": placement.torch_compile_enabled,
        "preemption_policy": placement.preemption_policy,
        "kv_transfer_method": placement.kv_transfer_method,
        "chunk_size": placement.chunk_size,
        "max_chunked_steps_per_request": placement.max_chunked_steps_per_request,
    }
    workload_values = {
        "target_p99_ttft_ms": workload.target_p99_ttft_ms,
        "target_p99_tpot_ms": workload.target_p99_tpot_ms,
        "deadline_hrs": workload.deadline_hrs,
        "isl_token_avg": workload.isl_token_avg,
        "isl_token_min": workload.isl_token_min,
        "isl_token_max": workload.isl_token_max,
        "isl_distribution_type": workload.isl_distribution_type,
        "osl_token_avg": workload.osl_token_avg,
        "osl_token_min": workload.osl_token_min,
        "osl_token_max": workload.osl_token_max,
        "osl_distribution_type": workload.osl_distribution_type,
        "request_arrival_rate": (
            workload.request_arrival_rate * share
            if workload.request_arrival_rate is not None
            else None
        ),
        "max_concurrent_streaming": workload.max_concurrent_streaming,
        "request_arrival_pattern": workload.request_arrival_pattern,
        "peak_to_mean_ratio": workload.peak_to_mean_ratio,
        "workload_prefix_concentration": workload.workload_prefix_concentration,
        "multi_turn_ratio": workload.multi_turn_ratio,
        "shared_prefix_length_avg": workload.shared_prefix_length_avg,
        "is_session_affinity": workload.is_session_affinity,
        "total_token_budget": workload.total_token_budget * share,
        "priority_class": workload.priority_class,
        "scheduling_policy": workload.scheduling_policy,
        "router_policy": workload.router_policy,
    }
    # Reconstruction must not export request-schema defaults for unreported SQL facts.
    values.update(
        {
            name: value
            for name, value in workload_values.items()
            if name in workload.model_fields_set
        }
    )
    features: XFeatures = {}
    for name, value in values.items():
        if _is_missing_x_value(value):
            continue
        if not isinstance(value, str | int | float | bool):
            raise ValueError(f"deployment X feature {name!r} requires a resolved scalar")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"deployment X feature {name!r} must be finite")
        features[name] = value
    return features


RankKey = tuple[str, str]
# TODO (hetarth): what are these needed for?
_PER_GPU_MODEL_FIELDS = {"max_num_seq", "max_num_batched_tokens", "block_size", "kv_cache_dtype"}


@dataclass
class DeploymentXIndex:
    by_rank: dict[RankKey, XFeatures]

    def resolve(self, job_id: str, rank_id: str | None = None) -> XFeatures:
        if rank_id is None:
            raise ValueError("rank_id is required to resolve deployment X")
        return self.by_rank[(job_id, rank_id)]


def build_deployment_x_index(snapshot, *, x_fields) -> DeploymentXIndex:
    if not x_fields:
        raise ValueError("candidate graph X fields are required")
    by_rank: dict[RankKey, XFeatures] = {}
    for jid, job in snapshot.job_intents.items():
        ranks = [view for view in job.ranks.values() if view.resource_state is not None]
        for rank in ranks:
            if not rank.placement.rank_id:
                raise ValueError("observed rank requires rank_id")
            by_rank[(jid, rank.placement.rank_id)] = build_deployment_x(
                assemble_deployment_x(snapshot=snapshot, job_id=jid, placement=rank.placement)
            )
    return DeploymentXIndex(by_rank)


# TODO (hetarth) - this will move around when we choose to add / remove stuff from catalog
# and dump them into the hands of the agent to plan for
def materialize_placement(
    *, snapshot: GlobalPlanningSnapshot, job_id: str, placement: Placement
) -> Placement:
    """Resolve a proposal's launch defaults before it is evaluated or submitted."""
    job = snapshot.get_job_detail(job_id).job
    architecture = _without_missing_values(snapshot.model_catalogs.get(job["model_id"]) or {})
    catalog = (
        snapshot.model_catalog(job["model_id"], placement.engine_name)
        if architecture.get("engine_defaults")
        else architecture
    )
    node = snapshot.get_node_type(*placement.target)
    settings = materialize_launch_config(catalog, node.accelerator_model)
    settings.update(placement.launch_config())
    settings.setdefault("extra_args", job.get("extra_args"))
    settings.setdefault("misc_kubernetes_labels", job.get("misc_kubernetes_labels"))
    return replace(placement, **settings)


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

    Precision and job policies are read from their sources, not copied into Placement.
    """
    if catalog.get("pd_enabled"):
        raise ValueError("unsupported pod layout: prefill/decode disaggregation is disabled")
    resolved = _model_catalog_x(catalog, gpu_type)
    config = {
        key: value
        for key, value in resolved.items()
        if key in PLACEMENT_LAUNCH_FIELDS and not _is_missing_x_value(value)
    }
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
    return None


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


def _without_missing_values(values):
    return {key: value for key, value in values.items() if not _is_missing_x_value(value)}


def _is_missing_x_value(value):
    return value is None or value == "NA"
