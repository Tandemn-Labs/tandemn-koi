import json
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import datetime
from enum import Enum
from typing import TYPE_CHECKING
from uuid import uuid4

import numpy as np
from tandemn.resourcemap.v1alpha1 import resource_map_pb2

if TYPE_CHECKING:
    # think of TYPE_CHECKING as saying “this import is for mypy, not for running Koi.”
    from src.agent.validation.cusum import CusumResult
    from src.agent.validation.icp import ICPResult
    from src.agent.validation.quadrants import Quadrant

EnvLabel = tuple[str, str, str, str, str]
ENV_MARKET_INDEX = 0
ENV_CLOUD_INDEX = 1
ENV_REGION_INDEX = 2
ENV_ZONE_INDEX = 3
ENV_GPU_TYPE_INDEX = 4


@dataclass
class Node:
    node_id: str
    node_type: str
    description: str | None = None
    unit: str | None = None


@dataclass
class Edge:
    edge_id: str
    src: str
    dst: str
    src_type: str
    dst_type: str
    status: str = "active"


@dataclass
class EdgeMetadata:
    edge_id: str
    alpha: float = 1.0
    beta: float = 1.0
    visit_count: int = 0
    last_touched_tick: int | None = None
    q_histogram: dict[str, int] = field(
        default_factory=lambda: {"Q1": 0, "Q2": 0, "Q3": 0, "Q4": 0}
    )
    envs_seen: set[EnvLabel] = field(default_factory=set)
    q3_frequency: float = 0.0


@dataclass
class Mechanism:
    edge_ids: list[str]
    scope: dict
    narrative: str
    status: str = "active"
    name: str | None = None
    mechanism_id: str | None = None
    archived_reason: str | None = None


@dataclass
class MechanismMetadata:
    mechanism_id: str
    alpha: float = 1.0
    beta: float = 1.0
    visit_count: int = 0
    envs_seen: set[EnvLabel] = field(default_factory=set)
    last_touched_tick: int | None = None
    q_histogram: dict[str, int] = field(
        default_factory=lambda: {"Q1": 0, "Q2": 0, "Q3": 0, "Q4": 0}
    )
    inspection_count: int = 0


@dataclass(frozen=True)  # we add frozen to make class immutable and hashable to use in dicts
class EdgeConfidenceRecord:
    edge: Edge
    metadata: EdgeMetadata


@dataclass(frozen=True)
class MechanismConfidenceRecord:
    mechanism: Mechanism
    metadata: MechanismMetadata


@dataclass(frozen=True)
class EvidenceMetric:
    """Measured samples and their Unix timestamps, in observation order."""

    values: list[float]
    timestamps: list[float]
    # TODO (hetarth): Document these - True if telemetry collection reported incomplete data for this metric.
    partial: bool = False
    # True if S2 subtracted the prediction from the measured samples.
    compared: bool = False

    def __post_init__(self):
        if not self.values or len(self.values) != len(self.timestamps):
            raise ValueError("each evidence sample requires one timestamp")


@dataclass
class EvidenceRow:
    """What one reported rank did in one tick, with its original prediction."""

    # TODO (hetarth): eventually youll end up adding rank beta and rank dro
    # over here (check what in dro tho) and theory blob which is
    # one theory of placement per rank.
    tick: int
    job_id: str
    rank_id: str
    evidence_env_label: EnvLabel
    job_status: str
    rank_status: str
    x_snapshot: dict[str, object] = field(default_factory=dict)
    v_predicted: dict = field(default_factory=dict)
    y_predicted: dict = field(default_factory=dict)
    v_observed: dict[str, EvidenceMetric] = field(default_factory=dict)
    y_observed: dict[str, EvidenceMetric] = field(default_factory=dict)
    prediction_lineage: dict = field(default_factory=dict)
    mechanism_ids: list[str] = field(default_factory=list)
    mechanism_id: str | None = None  # mechanism chosen with the original prediction
    cusum_per_mechanism: dict[str, tuple["CusumResult | None", "CusumResult | None"]] = field(
        default_factory=dict
    )
    q_label_per_mechanism: dict[str, "Quadrant | None"] = field(default_factory=dict)
    icp_result_per_edge: dict[str, "ICPResult"] = field(default_factory=dict)
    reasoning: str = ""
    j_realized: float | None = None
    created_at: datetime | None = None

    # @property is usually added for derived features
    # such as timestamp, mean, residuals etc
    @property
    def key(self) -> tuple[int, str, str]:
        return self.tick, self.job_id, self.rank_id

    @property
    def evidence_available_timestamp_utc(self) -> float | None:
        return self.created_at.timestamp() if self.created_at is not None else None

    @property
    def V_observed_trajectory(self) -> dict[str, list[float]]:
        return {name: series.values for name, series in self.v_observed.items()}

    @property
    def y_observed_mean(self) -> dict[str, float]:
        return {name: float(np.mean(series.values)) for name, series in self.y_observed.items()}

    @staticmethod
    def _residuals(observed: dict[str, EvidenceMetric], predicted: dict) -> dict[str, np.ndarray]:
        return {
            name: np.asarray(series.values, dtype=float) - np.asarray(predicted[name], dtype=float)
            for name, series in observed.items()
            if series.compared
        }

    @property
    def residuals_per_v(self) -> dict[str, np.ndarray]:
        return self._residuals(self.v_observed, self.v_predicted)

    @property
    def residuals_per_y(self) -> dict[str, np.ndarray]:
        return self._residuals(self.y_observed, self.y_predicted)


# ======================================================================
# Plan schema - the typed, validated output the S4 agent must emit.
#
# The root LLM assembles a loose dict/list in its REPL (easy for any
# model, including small open ones), commits it with FINAL_VAR(plan), and
# the harness materializes it into these typed objects. FINAL_VAR does NOT
# let arbitrary Python escape validation: Plan.from_raw parses, and
# agent.materialize_plan adds contextual checks (job existence, state
# legality, env presence) before S5's C0-C7 validation runs.
# ======================================================================


class ActionType(Enum):
    """What a PlanAction does to a job, named by the state transition.

    PLACE     waiting  -> running   launch a new job on a ladder
    KEEP      running  -> running   no change
    SWAP      running  -> running   relaunch on a new/modified ladder
                                     (scale up/down, migrate, retune, replace
                                      a dead chain - see swap_reason)
    DEFER     waiting  -> waiting    stay queued
    TERMINATE any      -> stopped    give up (budget/policy exhausted)
    """

    PLACE = "place"
    KEEP = "keep"
    SWAP = "swap"
    DEFER = "defer"
    # TODO(v0): restore PREEMPT/RESUME/RETRY with lifecycle snapshot/executor support.
    # PREEMPT = "preempt"
    # RESUME = "resume"
    # RETRY = "retry"
    TERMINATE = "terminate"


# Actions that deploy or relaunch a ladder (require one).
LADDER_ACTIONS = frozenset(
    {
        ActionType.PLACE,
        ActionType.SWAP,
    }
)

# # Active-job churn counted against the swap budget B_t (C4). PLACE/DEFER are
# # admission, not churn; KEEP/TERMINATE move no running workload.
SWAP_BUDGET_ACTIONS = frozenset(
    {
        ActionType.SWAP,
    }
)

# # Required job state per action for the consistency check. None = any state.
REQUIRED_JOB_STATE = {
    ActionType.PLACE: "waiting",
    ActionType.DEFER: "waiting",
    ActionType.KEEP: "running",
    ActionType.SWAP: "running",
    ActionType.TERMINATE: None,
}

# v0 is AGGREGATE-ONLY: one engine serves prefill+decode for a job. Prefill/
# decode disaggregation is disabled this version - the surrogate exposes no
# per-role throughput (it returns one system-level output tok/s) and rejects
# online PD. To re-enable, restore the full set on the commented line below.
# KNOWN_ROLES = frozenset({"prefill", "decode", "aggregate"})  # full PD set
KNOWN_ROLES = frozenset({"aggregate"})
ALLOWED_SERVICE_CLASSES = frozenset(
    {"supported", "partial", "exploratory", "idle_capacity_fallback"}
)


def _as_env_tuple(env) -> tuple | None:
    """Normalize an env list/tuple or pipe-delimited key to a tuple."""
    if env is None:
        return None
    if isinstance(env, (list, tuple)):
        return tuple(str(part) for part in env)
    text = str(env)
    if "|" in text:
        return tuple(text.split("|"))
    return (text,)


def deployment_rank_identity(raw) -> tuple:
    """Resolved deployment fields, excluding the ID and assigned workload share."""
    if isinstance(raw, Placement):
        placement = raw
    else:
        rank = raw if isinstance(raw, RankPlanningView) else RankPlanningView.from_dict(raw)
        placement = rank.placement
    return (
        *placement.target,
        placement.tensor_parallelism,
        placement.pipeline_parallelism,
        placement.min_chains,
        placement.max_chains,
        placement.role,
        json.dumps(placement.launch_config(), sort_keys=True),
    )


def deployment_ladder_identity(ranks) -> tuple:
    """Return an order-independent physical identity for a deployment ladder."""
    return tuple(sorted(deployment_rank_identity(rank) for rank in ranks or []))


def env_gpu_type(env) -> str | None:
    """Return gpu_type from a canonical env label, if present."""
    env_tuple = _as_env_tuple(env)
    if env_tuple is None or len(env_tuple) <= ENV_GPU_TYPE_INDEX:
        return None
    return str(env_tuple[ENV_GPU_TYPE_INDEX])


@dataclass(frozen=True)
class Placement:
    """Deployment intent: target, chain geometry, routing, and resolved launch settings."""

    cluster_id: str
    pool_id: str
    node_type_id: str
    tensor_parallelism: int
    pipeline_parallelism: int
    max_chains: int
    min_chains: int = 1
    rank_id: str | None = None
    role: str = "aggregate"
    rank_traffic_share: float | None = None
    engine_name: str | None = None
    engine_version: str | None = None
    inference_framework: str | None = None
    moe_expert_parallelism: int | None = None
    moe_tensor_parallelism: int | None = None
    max_model_len: int | None = None
    gpu_mem_util: float | None = None
    max_num_seq: int | None = None
    max_num_batched_tokens: int | None = None
    block_size: int | None = None
    kv_cache_dtype: str | None = None
    attn_backend: str | None = None
    activation_quantization_method: str | None = None
    activation_dtype: str | None = None
    prefix_cache_enabled: bool | None = None
    chunked_prefill_enabled: bool | None = None
    lmcache_enabled: bool | None = None
    spec_decoding_enabled: bool | None = None
    draft_model_id: str | None = None
    spec_decoding_method: str | None = None
    num_speculative_tokens: int | None = None
    spec_acceptance_threshold: float | None = None
    cuda_graph_enabled: bool | None = None
    torch_compile_enabled: bool | None = None
    preemption_policy: str | None = None
    pd_enabled: bool | None = None
    kv_transfer_method: str | None = None
    chunk_size: int | None = None
    max_chunked_steps_per_request: int | None = None
    extra_args: list[str] | None = None
    misc_kubernetes_labels: list[str] | None = None

    @property
    def target(self) -> tuple[str, str, str]:
        return self.cluster_id, self.pool_id, self.node_type_id

    def __post_init__(self) -> None:
        # Business Logic-
        # positive chain counts and min_chains ≤ max_chains
        if self.role not in KNOWN_ROLES:
            raise ValueError("only aggregate ranks are supported")
        if self.pd_enabled or (
            self.moe_expert_parallelism is not None
            and (type(self.moe_expert_parallelism) is not int or self.moe_expert_parallelism != 1)
        ):
            raise ValueError(
                "unsupported pod layout: only TP accelerators per PP pod are supported"
            )
        for name in ("cluster_id", "pool_id", "node_type_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"placement {name} must be a non-empty string")
        for name in ("tensor_parallelism", "pipeline_parallelism", "min_chains", "max_chains"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"placement {name} must be a positive integer")
        if self.min_chains > self.max_chains:
            raise ValueError("placement min_chains must not exceed max_chains")

    @classmethod
    def from_dict(cls, raw: dict, *, job_kind: str | None = None) -> "Placement":
        """Resolve chain bounds using the authoritative job kind."""
        if job_kind is not None and job_kind not in ("online", "batch"):
            raise ValueError("job kind must be 'online' or 'batch'")
        if not isinstance(raw, dict):
            raise ValueError("placement must be a dict")
        values = dict(raw)
        if values.get("min_chains") is None:
            values["min_chains"] = values.get("max_chains") if job_kind == "batch" else 1
        placement = cls(**values)
        if job_kind is not None:
            placement.validate_job_kind(job_kind)
        return placement

    def validate_job_kind(self, job_kind: str) -> None:
        """Check the job-dependent bound that construction alone cannot establish."""
        # Business Logic: batch requires min_chains == max_chains
        if job_kind == "batch" and self.min_chains != self.max_chains:
            raise ValueError("batch placements require min_chains = max_chains")

    def to_dict(self) -> dict:
        return {key: value for key, value in asdict(self).items() if value is not None}

    def launch_config(self) -> dict:
        return {
            name: getattr(self, name)
            for name in PLACEMENT_LAUNCH_FIELDS
            if getattr(self, name) is not None
        }

    def gpus_per_chain(self) -> int:
        """Each chain has PP pods requesting TP accelerators apiece."""
        return self.tensor_parallelism * self.pipeline_parallelism

    def total_gpus(self) -> int:
        return self.max_chains * self.gpus_per_chain()


# TODO(hetarth): very messy MAGIC VARIABLE, need a more graceful solution for this
PLACEMENT_LAUNCH_FIELDS = tuple(
    item.name
    for item in fields(Placement)
    if item.name
    not in {
        "cluster_id",
        "pool_id",
        "node_type_id",
        "tensor_parallelism",
        "pipeline_parallelism",
        "max_chains",
        "min_chains",
        "rank_id",
        "role",
        "rank_traffic_share",
    }
)


def target_key(target) -> str:
    """Encode opaque target IDs without delimiter collisions in JSON tool results."""
    if isinstance(target, Placement):
        target = target.target
    elif isinstance(target, dict):
        target = [target[name] for name in ("cluster_id", "pool_id", "node_type_id")]
    elif isinstance(target, str):
        target = json.loads(target)
    if (
        not isinstance(target, (list, tuple))
        or len(target) != 3
        or any(not isinstance(part, str) or not part for part in target)
    ):
        raise ValueError("target requires cluster_id, pool_id, node_type_id")
    return json.dumps(target, separators=(",", ":"))


@dataclass
class RankPlanningMetadata:
    """In-memory planning and evidence annotations; never deployment settings."""

    # TODO (hetarth): this replaces RankSpec so we need to document it well

    mechanism_id: str | None = None
    chain_id: str | None = None  # stable fingerprint for switch-cost delta matching
    predicted_y: dict | None = None
    predicted_v: dict | None = None
    prediction_lineage: dict | None = None
    rationale: str | None = None
    proposal_source: str | None = None
    # TODO (hetarth): document this well, the proposal source is coming
    # from the agent, specialist, fallback or composite.


@dataclass
class RankPlanningView:
    placement: Placement
    resource_state: resource_map_pb2.RankState | None = None
    planning: RankPlanningMetadata = field(default_factory=RankPlanningMetadata)

    @classmethod
    def from_dict(cls, raw, *, job_kind: str | None = None) -> "RankPlanningView":
        """Parse proposal intent and metadata; observations come only from the RM."""
        if not isinstance(raw, dict):
            raise ValueError(f"rank must be a dict, got {type(raw).__name__}")

        if set(raw) - {"placement", "planning"}:
            raise ValueError("rank proposal fields must be placement and planning")
        return cls(
            placement=Placement.from_dict(raw.get("placement", {}), job_kind=job_kind),
            planning=RankPlanningMetadata(**raw.get("planning", {})),
        )

    def to_dict(self) -> dict:
        return {
            "placement": self.placement.to_dict(),
            "planning": {
                key: value for key, value in asdict(self.planning).items() if value is not None
            },
        }


@dataclass
class PlanAction:
    """One job's decision this tick."""

    job_id: str
    type: ActionType
    ladder: list[RankPlanningView] | None = None
    target_tps: float | None = None
    target_p99_ttft_ms: float | None = None
    target_p99_tpot_ms: float | None = None
    mechanism_id: str | None = None  # job-level committed mechanism; ranks may override
    swap_reason: str | None = None  # scale_up|scale_down|migrate|replace|retune (SWAP trace)
    budget_ref: str | None = None  # BudgetSlice reference for resource-consuming actions
    rationale: str | None = None
    predicted_y: dict | None = None  # advisory: LLM's predict_outcome result; scoring re-derives
    admitted_tps: float | None = None
    achieved_tps: float | None = None
    unmet_tps: float | None = None
    meets_target: bool | None = None
    served_fraction: float | None = None
    admission_mode: str | None = None
    prediction_assessment: dict | None = None
    point_capacity_covers_target: bool | None = None
    base_latency_within_target: bool | None = None
    queue_state: str | None = None
    queue_slo_verified: bool | None = None
    observed_slo_met: bool | None = None
    rehabilitation_status: str | None = None
    rehabilitation_reasons: list[str] | None = None
    keep_baseline_sigma: float | None = None
    swap_gain_over_keep: float | None = None
    service_class: str | None = None

    def __post_init__(self) -> None:
        if self.service_class is not None and self.type not in LADDER_ACTIONS:
            raise ValueError(
                f"job {self.job_id}: service_class is valid only for place/swap actions"
            )
        if self.service_class is not None and (
            not isinstance(self.service_class, str)
            or self.service_class not in ALLOWED_SERVICE_CLASSES
        ):
            raise ValueError(
                f"job {self.job_id}: service_class must be one of "
                f"{sorted(ALLOWED_SERVICE_CLASSES)}, got {self.service_class!r}"
            )

    @classmethod
    def from_dict(
        cls, raw, job_id: str | None = None, *, job_kind: str | None = None
    ) -> "PlanAction":
        """Parse a PlanAction from a dict.

        Requires the canonical "type" key, case-insensitively. job_id may
        come from the dict or be supplied by the caller (when the plan is
        keyed by job_id).

        Raises:
            ValueError: If the dict is malformed or the action is unknown.
        """
        if not isinstance(raw, dict):
            raise ValueError(f"action must be a dict, got {type(raw).__name__}")
        jid = raw.get("job_id", job_id)
        if not jid:
            raise ValueError("action missing job_id")
        type_name = raw.get("type")
        if type_name is None:
            raise ValueError(f"job {jid}: action missing canonical 'type'")
        try:
            action_type = (
                type_name
                if isinstance(type_name, ActionType)
                else ActionType(str(type_name).lower())
            )
        except ValueError as exc:
            valid = [a.value for a in ActionType]
            raise ValueError(
                f"job {jid}: unknown action type {type_name!r}; valid: {valid}"
            ) from exc

        ladder_raw = raw.get("ladder")
        ladder = (
            [RankPlanningView.from_dict(r, job_kind=job_kind) for r in ladder_raw]
            if isinstance(ladder_raw, list)
            else None
        )
        cls.assign_rank_ids(str(jid), ladder)
        return cls(
            job_id=str(jid),
            type=action_type,
            ladder=ladder,
            service_class=raw.get("service_class"),
            target_tps=raw.get("target_tps"),
            admitted_tps=raw.get("admitted_tps"),
            achieved_tps=raw.get("achieved_tps"),
            unmet_tps=raw.get("unmet_tps"),
            meets_target=raw.get("meets_target"),
            served_fraction=raw.get("served_fraction"),
            admission_mode=raw.get("admission_mode"),
            prediction_assessment=raw.get("prediction_assessment"),
            point_capacity_covers_target=raw.get("point_capacity_covers_target"),
            base_latency_within_target=raw.get("base_latency_within_target"),
            queue_state=raw.get("queue_state"),
            queue_slo_verified=raw.get("queue_slo_verified"),
            observed_slo_met=raw.get("observed_slo_met"),
            rehabilitation_status=raw.get("rehabilitation_status"),
            rehabilitation_reasons=raw.get("rehabilitation_reasons"),
            keep_baseline_sigma=raw.get("keep_baseline_sigma"),
            swap_gain_over_keep=raw.get("swap_gain_over_keep"),
            target_p99_ttft_ms=raw.get("target_p99_ttft_ms"),
            target_p99_tpot_ms=raw.get("target_p99_tpot_ms"),
            mechanism_id=raw.get("mechanism_id"),
            swap_reason=raw.get("swap_reason"),
            budget_ref=raw.get("budget_ref"),
            rationale=raw.get("rationale"),
            predicted_y=raw.get("predicted_y") or raw.get("y_hat"),
        )

    @staticmethod
    def assign_rank_ids(
        job_id: str,
        ladder: list[RankPlanningView] | None,
        *,
        current: list[Placement] | None = None,
    ) -> None:
        """Resolve deployment IDs against current placements, or fill provisional parse IDs."""
        if not ladder:
            return
        seen: set[str] = set()

        for rank in ladder:
            if current is None:
                rank_id = rank.placement.rank_id
            else:
                identity = deployment_rank_identity(rank.placement)
                rank_id = next(
                    (
                        placement.rank_id
                        for placement in current
                        if placement.rank_id not in seen
                        and deployment_rank_identity(placement) == identity
                    ),
                    None,
                )
            if not rank_id:
                rank_id = str(uuid4())
            rank.placement = replace(rank.placement, rank_id=rank_id)
            if rank_id in seen:
                raise ValueError(f"job {job_id}: duplicate rank_id {rank_id!r}")
            seen.add(rank_id)

    def to_dict(self) -> dict:
        raw = {
            "job_id": self.job_id,
            "type": self.type.value,
            "ladder": [r.to_dict() for r in self.ladder] if self.ladder else None,
            "target_tps": self.target_tps,
            "target_p99_ttft_ms": self.target_p99_ttft_ms,
            "target_p99_tpot_ms": self.target_p99_tpot_ms,
            "mechanism_id": self.mechanism_id,
            "swap_reason": self.swap_reason,
            "budget_ref": self.budget_ref,
            "rationale": self.rationale,
        }
        for field_name in (
            "admitted_tps",
            "service_class",
            "achieved_tps",
            "unmet_tps",
            "meets_target",
            "served_fraction",
            "admission_mode",
            "prediction_assessment",
            "point_capacity_covers_target",
            "base_latency_within_target",
            "queue_state",
            "queue_slo_verified",
            "observed_slo_met",
            "rehabilitation_status",
            "rehabilitation_reasons",
            "keep_baseline_sigma",
            "swap_gain_over_keep",
        ):
            value = getattr(self, field_name)
            if value is not None:
                raw[field_name] = value
        return raw


@dataclass
class Plan:
    """The cluster-wide decision for one tick: one action per job."""

    tick: int
    actions: list[PlanAction] = field(default_factory=list)
    koi_version: str | None = None
    tick_rationale: str | None = None

    def action_for(self, job_id: str) -> PlanAction | None:
        """Return the action for one job, or None."""
        for action in self.actions:
            if action.job_id == job_id:
                return action
        return None

    def job_ids(self) -> set:
        return {a.job_id for a in self.actions}

    @classmethod
    def from_raw(cls, raw, tick: int, *, job_kinds: dict[str, str] | None = None) -> "Plan":
        """Normalize whatever the LLM committed into a typed Plan.

        Accepts: an already-typed Plan; a dict with an "actions" list
        (Plan-shaped); a plain list of action dicts; or a dict keyed by
        job_id -> action dict (the internal convenience form). Parsing
        raises ValueError on malformed input; contextual validation
        (state legality, env presence, coverage) is the caller's job.
        """
        if isinstance(raw, Plan):
            if job_kinds is not None:
                for action in raw.actions:
                    if action.job_id in job_kinds:
                        for rank in action.ladder or []:
                            rank.placement.validate_job_kind(job_kinds[action.job_id])
            return raw

        meta = {}
        if isinstance(raw, dict) and "actions" in raw:
            meta = raw
            raw_actions = raw["actions"]
        else:
            raw_actions = raw

        actions: list[PlanAction] = []
        if isinstance(raw_actions, list):
            for entry in raw_actions:
                if not isinstance(entry, dict):
                    raise ValueError("plan actions must be dictionaries")
                actions.append(
                    PlanAction.from_dict(
                        entry, job_kind=(job_kinds or {}).get(entry.get("job_id", ""))
                    )
                )
        elif isinstance(raw_actions, dict):
            for job_id, entry in raw_actions.items():
                actions.append(
                    PlanAction.from_dict(
                        entry, job_id=job_id, job_kind=(job_kinds or {}).get(job_id)
                    )
                )
        else:
            raise ValueError("plan must be a Plan, an actions list, or a job_id->action dict")

        return cls(
            tick=int(meta.get("tick", tick)),
            actions=actions,
            koi_version=meta.get("koi_version"),
            tick_rationale=meta.get("tick_rationale"),
        )
