import re
from datetime import datetime
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class RequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


PositiveInt = Annotated[int, Field(gt=0)]
GpuMemoryUtilization = Annotated[float, Field(gt=0, le=1)]
Probability = Annotated[float, Field(ge=0, le=1)]


class PerGpuIntOverride(RequestModel):
    gpu_type: str = Field(min_length=1)
    value: PositiveInt


class PerGpuStringOverride(RequestModel):
    gpu_type: str = Field(min_length=1)
    value: str = Field(min_length=1)


class JobEngineArguments(RequestModel):
    max_model_len: PositiveInt | None = None
    gpu_mem_util: GpuMemoryUtilization | None = None

    # Scalar applies to any GPU; a list overrides only the listed GPU types.
    max_num_seq: PositiveInt | list[PerGpuIntOverride] | None = None
    max_num_batched_tokens: PositiveInt | list[PerGpuIntOverride] | None = None
    block_size: PositiveInt | list[PerGpuIntOverride] | None = None
    kv_cache_dtype: str | list[PerGpuStringOverride] | None = None

    attn_backend: str | None = None
    activation_quantization_method: str | None = None
    activation_dtype: str | None = None

    prefix_cache_enabled: bool | None = None
    chunked_prefill_enabled: bool | None = None
    lmcache_enabled: bool | None = None

    spec_decoding_enabled: bool | None = None
    draft_model_id: str | None = None
    spec_decoding_method: str | None = None
    num_speculative_tokens: PositiveInt | None = None
    spec_acceptance_threshold: Probability | None = None

    cuda_graph_enabled: bool | None = None
    torch_compile_enabled: bool | None = None

    chunk_size: PositiveInt | None = None
    max_chunked_steps_per_request: PositiveInt | None = None

    # Exact argv tokens; do not join into or execute as a shell command.
    extra_args: list[str] = Field(default_factory=list)


Distribution = Literal["Constant", "Uniform", "Normal", "LogNormal", "Exponential"]

ArrivalPattern = Literal["Poisson", "Constant", "Bursty", "Diurnal"]


class WorkloadFields(RequestModel):
    isl_distribution_type: Distribution = "LogNormal"
    osl_distribution_type: Distribution = "LogNormal"
    is_session_affinity: bool = True
    priority_class: Literal["HIGH", "STANDARD", "LOW"] = "STANDARD"


class JobIntent(WorkloadFields):
    """Stored workload, including scheduler-selected policies."""

    target_p99_ttft_ms: float | None = None
    target_p99_tpot_ms: float | None = None

    deadline_hrs: float | None = None
    total_token_budget: int = 1_000_000

    isl_token_avg: float = 4000
    isl_token_min: float = 1
    isl_token_max: float = 8000

    osl_token_avg: float = 1000
    osl_token_min: float = 1
    osl_token_max: float = 4000

    # The populated field identifies the submitted traffic mode.
    request_arrival_rate: float | None = None
    max_concurrent_streaming: float | None = None
    request_arrival_pattern: ArrivalPattern = "Poisson"
    peak_to_mean_ratio: float = 1.0

    workload_prefix_concentration: float = 0
    multi_turn_ratio: float = 0.5
    shared_prefix_length_avg: float = 500
    scheduling_policy: Literal["fcfs", "lcfs", "wspt"] | None = None
    router_policy: Literal["kv_aware", "round_robin"] | None = None


class JobSpec(RequestModel):
    model_id: str
    job_intent: JobIntent = Field(default_factory=JobIntent)
    engine_config: JobEngineArguments | None = None
    kubernetes_labels: dict[str, str] = Field(default_factory=dict)


class JobSubmission(RequestModel):
    kind: Literal["online", "batch"]
    spec: JobSpec


class SubmissionIntent(WorkloadFields):
    """Workload inputs accepted from callers before scheduling."""

    model_config = ConfigDict(allow_inf_nan=False, strict=True)
    target_p99_ttft_ms: float | None = Field(None, gt=0)
    target_p99_tpot_ms: float | None = Field(None, gt=0)
    deadline_hrs: float | None = Field(None, gt=0)
    total_token_budget: int | None = Field(None, gt=0, le=2**63 - 1)
    isl_token_avg: float = Field(gt=0)
    isl_token_min: float = Field(1, ge=0)
    isl_token_max: float = Field(8000, gt=0)
    osl_token_avg: float = Field(gt=0)
    osl_token_min: float = Field(1, ge=0)
    osl_token_max: float = Field(4000, gt=0)
    request_arrival_rate: float | None = Field(
        None,
        gt=0,
        description="Requests per second. Mutually exclusive with max_concurrent_streaming.",
    )
    max_concurrent_streaming: int | None = Field(
        None,
        gt=0,
        le=2**53 - 1,
        description="Defaults to 10 streams for online jobs when neither traffic field is set.",
    )
    request_arrival_pattern: ArrivalPattern | None = Field(
        None, description="Defaults to Poisson for online jobs. Overrides require a request rate."
    )
    peak_to_mean_ratio: float | None = Field(None, ge=1)
    workload_prefix_concentration: Probability = 0
    multi_turn_ratio: Probability = 0.5
    shared_prefix_length_avg: float = Field(500, ge=0)

    @model_validator(mode="before")
    @classmethod
    def reject_conflicting_traffic(cls, data: object) -> object:
        if (
            isinstance(data, dict)
            and data.get("request_arrival_rate") is not None
            and data.get("max_concurrent_streaming") is not None
        ):
            raise ValueError(
                "request_arrival_rate and max_concurrent_streaming are mutually exclusive"
            )
        return data

    @model_validator(mode="after")
    def validate_lengths(self) -> Self:
        if not self.isl_token_min <= self.isl_token_avg <= self.isl_token_max:
            raise ValueError("Expected isl_token_min <= isl_token_avg <= isl_token_max")
        if not self.osl_token_min <= self.osl_token_avg <= self.osl_token_max:
            raise ValueError("Expected osl_token_min <= osl_token_avg <= osl_token_max")
        return self


class SubmissionSpec(RequestModel):
    model_id: str = Field(min_length=1, pattern=r"^[^\s\x00]+$")
    job_intent: SubmissionIntent
    kubernetes_labels: dict[str, str] = Field(default_factory=dict)

    @field_validator("kubernetes_labels")
    @classmethod
    def validate_labels(cls, labels: dict[str, str]) -> dict[str, str]:
        name_pattern = r"[a-zA-Z0-9](?:[-a-zA-Z0-9_.]{0,61}[a-zA-Z0-9])?"
        for key, value in labels.items():
            prefix, separator, name = key.rpartition("/")
            if separator and (
                len(prefix) > 253
                or not all(
                    re.fullmatch(r"[a-z0-9](?:[-a-z0-9]{0,61}[a-z0-9])?", part)
                    for part in prefix.split(".")
                )
            ):
                raise ValueError("Invalid Kubernetes label prefix")
            if not re.fullmatch(name_pattern, name) or (
                value and not re.fullmatch(name_pattern, value)
            ):
                raise ValueError("Invalid Kubernetes label name or value")
        return labels


class JobSubmissionRequest(RequestModel):
    kind: Literal["online", "batch"]
    spec: SubmissionSpec

    @model_validator(mode="after")
    def validate_workload(self) -> Self:
        intent = self.spec.job_intent
        rate = intent.request_arrival_rate is not None
        concurrency = intent.max_concurrent_streaming is not None
        if not rate and (
            intent.request_arrival_pattern is not None or intent.peak_to_mean_ratio is not None
        ):
            raise ValueError(
                "request_arrival_pattern and peak_to_mean_ratio require request_arrival_rate"
            )
        if self.kind == "online":
            if intent.target_p99_ttft_ms is None or intent.target_p99_tpot_ms is None:
                raise ValueError("Online jobs require target_p99_ttft_ms and target_p99_tpot_ms")
            if intent.deadline_hrs is not None or intent.total_token_budget is not None:
                raise ValueError("deadline_hrs and total_token_budget are batch-only")
        else:
            if (
                rate
                or concurrency
                or intent.target_p99_ttft_ms is not None
                or intent.target_p99_tpot_ms is not None
            ):
                raise ValueError("Batch jobs cannot specify online traffic or latency targets")
            if intent.deadline_hrs is None or intent.total_token_budget is None:
                raise ValueError("Batch jobs require deadline_hrs and total_token_budget")
        return self


class JobSubmissionResponse(RequestModel):
    job_id: str
    status: Literal["queued"] = "queued"


class JobStatusResponse(RequestModel):
    job_id: str
    kind: Literal["online", "batch"]
    status: Literal["queued", "pending", "running", "finished", "failed"]


class JobSla(RequestModel):
    target_p99_ttft_ms: float | None
    target_p99_tpot_ms: float | None
    deadline_hrs: float | None


class JobWorkloadSummary(RequestModel):
    total_token_budget: int | None
    request_arrival_rate: float | None
    max_concurrent_streaming: float | None


class JobPlacement(RequestModel):
    rank_id: str
    cluster_id: str | None
    pool_id: str | None
    node_type_id: str | None
    role: str | None
    cloud: str | None
    region: str | None
    zone: str | None
    market: str | None
    accelerator_type: str | None
    tensor_parallelism: int | None
    pipeline_parallelism: int | None
    engine_name: str | None
    engine_version: str | None
    inference_framework: str | None
    rank_traffic_share: float | None
    min_chains: int | None
    max_chains: int | None


class JobPlacementDetail(JobPlacement):
    x_snapshot: dict[str, Any] | None
    x_snapshot_tick: int | None
    v_predicted: dict[str, Any] | None
    moe_expert_parallelism: int | None
    moe_tensor_parallelism: int | None
    max_model_len: int | None
    gpu_mem_util: float | None
    max_num_seq: int | None
    max_num_batched_tokens: int | None
    block_size: int | None
    kv_cache_dtype: str | None
    attn_backend: str | None
    activation_quantization_method: str | None
    activation_dtype: str | None
    prefix_cache_enabled: bool | None
    chunked_prefill_enabled: bool | None
    lmcache_enabled: bool | None
    spec_decoding_enabled: bool | None
    draft_model_id: str | None
    spec_decoding_method: str | None
    num_speculative_tokens: int | None
    spec_acceptance_threshold: float | None
    cuda_graph_enabled: bool | None
    torch_compile_enabled: bool | None
    preemption_policy: str | None
    pd_enabled: bool | None
    kv_transfer_method: str | None
    chunk_size: int | None
    max_chunked_steps_per_request: int | None
    extra_args: list[str] | None
    misc_kubernetes_labels: list[str] | None


class JobSummary(JobStatusResponse):
    model_id: str
    priority_class: str | None
    sla: JobSla
    workload: JobWorkloadSummary
    requested_replicas: int = Field(
        description="Sum of max_chains across configured ranks, not observed runtime replicas."
    )
    min_replicas: int = Field(
        description="Sum of min_chains across configured ranks, not observed runtime replicas."
    )
    placements: list[JobPlacement]


class StoredJobSpec(RequestModel):
    model_id: str
    kubernetes_labels: dict[str, str]
    extra_args: list[str] | None
    job_intent: dict[str, str | bool | int | float | None]


class JobDetail(JobStatusResponse):
    spec: StoredJobSpec
    placements: list[JobPlacementDetail]


class JobPlanRankEvidence(RequestModel):
    rank_id: str
    mechanism_id: str | None
    rank_rationale: str | None
    job_status: Literal["queued", "pending", "running", "finished", "failed"] | None
    rank_status: str | None
    evidence_env_label: list[str] | None
    mechanisms: list[str] | None
    evidence_mechanism_id: str | None
    configuration: dict[str, Any] | None
    v_predicted: dict[str, Any] | None
    y_predicted: dict[str, Any] | None
    v_observed: dict[str, Any] | None
    y_observed: dict[str, Any] | None
    prediction_lineage: dict[str, Any] | None
    cusum_per_mechanism: dict[str, Any] | None
    q_label_per_mechanism: dict[str, Any] | None
    icp_result_per_edge: dict[str, Any] | None
    reasoning: str | None
    rank_beta: float | None
    rank_dro: float | None
    j_realized: float | None
    evidence_created_at: datetime | None


class JobPlanEvidence(RequestModel):
    job_id: str
    tick: int
    telemetry_start: datetime
    telemetry_end: datetime
    tick_rationale: str | None
    created_at: datetime | None
    status: str | None
    ranks: list[JobPlanRankEvidence]
