"""Full-fleet intent and its projection onto planner.tandemn.com/v1alpha1."""

import json
import math
import re
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field, replace
from uuid import NAMESPACE_URL, uuid5

from src.core.models import LADDER_ACTIONS, ActionType, Placement, Plan, RankPlanningView
from src.system.infra.resource_map import GlobalPlanningSnapshot
from tandemn.resourcemap.v1alpha1 import resource_map_pb2 as rm


@dataclass
class FleetPlan(Plan):
    """Plan.actions is the S5 compatibility view. Target includes KEEP and explicit DEFER."""

    target: dict[str, tuple[Placement, ...]] = field(default_factory=dict)
    jobs: dict[str, dict[str, str]] = field(default_factory=dict)
    deferred: dict[str, str] = field(default_factory=dict)
    cluster_plans: dict[str, dict] = field(default_factory=dict)
    operator_blockers: list[str] = field(default_factory=list)
    score: dict = field(default_factory=dict)
    exposure: dict[str, float] = field(default_factory=dict)
    budget: dict = field(default_factory=dict)
    revision: dict = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)

    @property
    def deliverable(self) -> bool:
        """Only complete supported cluster objects may cross the submission boundary."""
        return bool(self.cluster_plans) and not self.operator_blockers

    def to_dict(self) -> dict:
        """Serialize the Koi decision with full desired placements, including unchanged ranks."""
        return {
            "tick": self.tick,
            "koi_version": self.koi_version,
            "tick_rationale": self.tick_rationale,
            "jobs": deepcopy(self.jobs),
            "target": {j: [p.to_dict() for p in ranks] for j, ranks in self.target.items()},
            "deferred": dict(self.deferred),
            "actions": [a.to_dict() for a in self.actions],
            "cluster_plans": deepcopy(self.cluster_plans),
            "operator_blockers": list(self.operator_blockers),
            "deliverable": self.deliverable,
            "score": deepcopy(self.score),
            "exposure": dict(self.exposure),
            "budget": dict(self.budget),
            "revision": dict(self.revision),
            "diagnostics": deepcopy(self.diagnostics),
        }


def current_ranks(view) -> list[RankPlanningView]:
    """Missing RM observations do not cancel an outstanding placement."""
    if view.job["status"] not in {"pending", "running"}:
        return []
    return [
        rank
        for _, rank in sorted(view.ranks.items())
        if rank.resource_state is None
        or rank.resource_state.status.phase != rm.WORKLOAD_PHASE_FAILED
    ]


def committed_ranks(view):
    """KEEP preserves the recorded allocation, even during a partial failure.

    Previously removed ranks can remain in RM history. Include a terminal leg
    only when the live subset alone would lose part of the recorded routing.
    """
    live = current_ranks(view)
    if live and math.isclose(
        sum(r.placement.rank_traffic_share or 0 for r in live), 1, rel_tol=1e-6
    ):
        return live
    return [r for _, r in sorted(view.ranks.items())]


def execution_key(placement: Placement) -> str:
    """The operator freezes execution, but allows bounds to change under a stable ID."""
    values = placement.to_dict()
    for key in ("rank_id", "rank_traffic_share", "min_chains", "max_chains"):
        values.pop(key, None)
    return json.dumps(values, sort_keys=True, separators=(",", ":"), allow_nan=False)


def identify_ranks(snapshot, job_id: str, placements: list[Placement]) -> list[Placement]:
    """Match identical ranks before bound edits, one to one, independent of proposal order."""
    view = snapshot.get_job_detail(job_id)
    available = [r.placement for r in current_ranks(view)]
    ordered = sorted(placements, key=lambda p: json.dumps(p.to_dict(), sort_keys=True))
    ids = {}
    for index, p in enumerate(ordered):
        if p.rank_id is None:
            continue
        old = view.ranks.get(p.rank_id)
        if (
            not old
            or old.placement not in available
            or execution_key(old.placement) != execution_key(p)
        ):
            raise ValueError(f"{job_id}: invalid or repeated retained rank")
        ids[index] = p.rank_id
        available.remove(old.placement)
    for exact in (True, False):
        for index, placement in enumerate(ordered):
            if index in ids:
                continue
            for old in available:
                if execution_key(old) != execution_key(placement):
                    continue
                if exact and (old.min_chains, old.max_chains) != (
                    placement.min_chains,
                    placement.max_chains,
                ):
                    continue
                if not old.rank_id:
                    raise ValueError(f"{job_id}: cannot reuse a committed rank without its ID")
                ids[index] = old.rank_id
                available.remove(old)
                break
    result = []
    ordinal: Counter[str] = Counter()
    for index, placement in enumerate(ordered):
        rank_id = ids.get(index)
        if not rank_id:
            key = execution_key(placement)
            identity = [snapshot.tick, job_id, key, ordinal[key]]
            ordinal[key] += 1
            rank_id = str(uuid5(NAMESPACE_URL, json.dumps(identity)))
            if rank_id in view.ranks:
                raise ValueError(f"{job_id}: new rank conflicts with an existing deployment")
        result.append(replace(placement, rank_id=rank_id))
    return result


def complete_target(
    plan: Plan, snapshot: GlobalPlanningSnapshot
) -> dict[str, tuple[Placement, ...]]:
    """Reject partial assignments; omission from a ClusterPlan is an instruction to prune."""
    states = snapshot.get_canonical_job_states()
    if (
        plan.tick != snapshot.tick
        or plan.job_ids() != set(states)
        or len(plan.actions) != len(states)
    ):
        raise ValueError("expected one decision per canonical job for the frozen tick")
    result = {}
    for action in plan.actions:
        jid = action.job_id
        view = snapshot.get_job_detail(jid)
        if not jid.strip() or view.job["kind"] not in {"online", "batch"}:
            raise ValueError(f"{jid}: invalid job ID or missing job kind")
        active = states[jid] == "running"
        allowed = (
            {ActionType.KEEP, ActionType.SWAP} if active else {ActionType.DEFER, ActionType.PLACE}
        )
        if action.type not in allowed or bool(action.ladder) != (action.type in LADDER_ACTIONS):
            raise ValueError(f"{jid}: invalid action or ladder for {states[jid]}")
        ranks = committed_ranks(view) if action.type == ActionType.KEEP else action.ladder or []
        if active and not ranks:
            raise ValueError(f"{jid}: active intent missing; cannot infer an empty target")
        ids = set()
        share_sum = 0.0
        for rank in ranks:
            p = rank.placement
            if not isinstance(p.rank_id, str) or not p.rank_id.strip() or p.rank_id in ids:
                raise ValueError(f"{jid}: missing or duplicate rank ID")
            ids.add(p.rank_id)
            share = p.rank_traffic_share
            if share is None or isinstance(share, bool) or not 0 < share <= 1:
                raise ValueError(f"{jid}: rank traffic share must be in (0, 1]")
            share_sum += share
            p.validate_job_kind(view.job["kind"])
            old = view.ranks.get(p.rank_id)
            if old and execution_key(old.placement) != execution_key(p):
                raise ValueError(f"{jid}/{p.rank_id}: execution change requires a new rank ID")
        if ranks and not math.isclose(share_sum, 1.0, rel_tol=1e-6):
            raise ValueError(f"{jid}: assigned shares must sum to one")
        result[jid] = tuple(deepcopy(r.placement) for r in ranks)
    return result


_VLLM_ARGUMENTS = {
    "max_model_len": "max-model-len",
    "gpu_mem_util": "gpu-memory-utilization",
    "max_num_seq": "max-num-seqs",
    "max_num_batched_tokens": "max-num-batched-tokens",
    "block_size": "block-size",
    "kv_cache_dtype": "kv-cache-dtype",
    "attn_backend": "attention-backend",
    "activation_dtype": "dtype",
}
_VLLM_FLAGS = {
    "prefix_cache_enabled": "enable-prefix-caching",
    "chunked_prefill_enabled": "enable-chunked-prefill",
}
# Mirrors internal/inference/dynamo.go, including its prefix check for abbreviated flags.
_OWNED = (
    "model",
    "model-path",
    "tensor-parallel-size",
    "tp",
    "pipeline-parallel-size",
    "pp",
    "data-parallel-size",
    "dp",
    "data-parallel-size-local",
    "dpl",
    "data-parallel-backend",
    "dpb",
    "distributed-executor-backend",
    "nnodes",
    "node-rank",
    "master-addr",
    "master-port",
    "headless",
    "disaggregation-mode",
    "kv-transfer-config",
    "is-prefill-worker",
    "is-decode-worker",
    "enable-elastic-ep",
)


def engine_args(placement: Placement) -> dict[str, str]:
    """Translate lossless argv tokens only; the CRD has no ordering or duplicate-key semantics."""
    params = placement.launch_config()
    args: dict[str, str] = {}
    if placement.engine_name == "vllm":
        for field_name, flag in _VLLM_ARGUMENTS.items():
            if field_name in params:
                args[flag] = str(params.pop(field_name))
        for field_name, flag in _VLLM_FLAGS.items():
            if field_name in params:
                args[flag if params.pop(field_name) else f"no-{flag}"] = ""
    tokens = params.pop("extra_args", [])
    for key in ("engine_name", "engine_version", "inference_framework"):
        params.pop(key, None)
    for key in ("pd_enabled", "lmcache_enabled", "spec_decoding_enabled", "misc_kubernetes_labels"):
        if not params.get(key):
            params.pop(key, None)
    for key in ("moe_expert_parallelism", "moe_tensor_parallelism"):
        if params.get(key) == 1:
            params.pop(key)
    if params:
        raise ValueError(f"no lossless executor mapping for {sorted(params)}")
    i = 0
    while i < len(tokens):
        token = tokens[i]
        i += 1
        if not isinstance(token, str) or not token.startswith("--"):
            raise ValueError("extra_args must use long flags")
        key, separator, value = token[2:].partition("=")
        if not re.fullmatch("[a-z][a-z0-9-]*", key):
            raise ValueError(f"invalid executor flag {key!r}")
        if key.startswith("data-parallel-") or any(flag.startswith(key) for flag in _OWNED):
            raise ValueError(f"operator controls --{key}")
        if key in args or f"no-{key}" in args or key.removeprefix("no-") in args:
            raise ValueError(f"duplicate executor flag {key!r}")
        if not separator and i < len(tokens) and not tokens[i].startswith("--"):
            value = tokens[i]
            i += 1
            separator = " "
        if separator and not value:
            raise ValueError(f"empty --{key} value is ambiguous with a bare flag")
        args[key] = value
    return args


def _rank_spec(job: dict, p: Placement) -> dict:
    if not all(
        isinstance(v, str) and v.strip() for v in (p.engine_name, p.engine_version, job["model_id"])
    ):
        raise ValueError("model, engine and engine-version must be resolved")
    if max(p.tensor_parallelism, p.pipeline_parallelism, p.max_chains) >= 2**31:
        raise ValueError("chain bounds or parallelism exceed int32")
    executors: dict = {"engine": p.engine_name, "engine-version": p.engine_version}
    if p.inference_framework:
        executors["framework"] = p.inference_framework
    if args := engine_args(p):
        executors["engine-args"] = args
    return {
        "job-id": job["job_id"],
        "rank-id": p.rank_id,
        "type": job["kind"],
        "model": job["model_id"],
        "pool-id": p.pool_id,
        "node-type-id": p.node_type_id,
        "min-chains": p.min_chains,
        "max-chains": p.max_chains,
        "parallelism": {
            "tp": p.tensor_parallelism,
            "pp": p.pipeline_parallelism,
            # The RM budgets one TP-wide pod per PP stage, never a fused TP*PP pod.
            "same-node": p.pipeline_parallelism == 1,
        },
        "executors": executors,
    }


def project_cluster_plans(
    target: dict[str, tuple[Placement, ...]], snapshot
) -> tuple[dict, list[str]]:
    """Render complete previews, never a partial rank list when translation fails."""
    if not 0 <= snapshot.tick < 2**63:
        return {}, ["plan-id must fit a nonnegative int64"]
    if set(target) != set(snapshot.get_canonical_job_states()):
        return {}, ["incomplete fleet target"]
    clusters = {c.cluster.cluster_id: c for c in snapshot.resource_map.cluster_resource_maps}
    ranks: dict[str, list] = {}
    blockers = []
    for view in snapshot.active_jobs():
        for rank in current_ranks(view):
            # Include an explicit empty source on a deliberate last-rank migration.
            source = rank.placement.cluster_id
            if source not in clusters:
                return {}, [f"{source}: previously active cluster missing from snapshot"]
            ranks.setdefault(source, [])
    for jid, ladder in sorted(target.items()):
        view = snapshot.get_job_detail(jid)
        job = view.job
        if job.get("deployment_status") == "deployment_pending":
            return {}, [f"{jid}: previous deployment is still in flight"]
        if not ladder and job["status"] in {"pending", "running"}:
            return {}, [f"{jid}: refusing to omit active job"]
        live = {r.placement.rank_id for r in current_ranks(view)}
        if any(p.rank_id in view.ranks and p.rank_id not in live for p in ladder):
            return {}, [f"{jid}: partial failure; reconcile recorded routing before delivery"]
        if len({p.rank_id for p in ladder}) != len(ladder):
            return {}, [f"{jid}: duplicate rank identity"]
        if len(ladder) > 1:
            blockers.append(f"{jid}: traffic shares require separate routing support")
        for p in sorted(ladder, key=lambda item: item.rank_id or ""):
            prefix = f"{jid}/{p.rank_id}"
            try:
                node = snapshot.get_node_type(*p.target)
                spec = _rank_spec(job, p)
            except (KeyError, ValueError, TypeError) as exc:
                return {}, [f"{prefix}: {exc}"]
            if not p.rank_id or not p.rank_id.strip() or job["kind"] not in {"online", "batch"}:
                return {}, [f"{prefix}: invalid rank identity or workload kind"]
            ranks.setdefault(p.cluster_id, []).append(spec)
            if (job["kind"], p.inference_framework, p.engine_name) != (
                "online",
                "nvidia-dynamo",
                "vllm",
            ):
                blockers.append(f"{prefix}: current adapter requires online/nvidia-dynamo/vllm")
            elif p.engine_version != "0.33.0":
                blockers.append(
                    f"{prefix}: verify a matching custom profile for vLLM {p.engine_version}"
                )
            if not re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9_.-]{0,61}[A-Za-z0-9])?", p.node_type_id):
                blockers.append(f"{prefix}: node-type-id is not a valid Kubernetes label value")
            elif node.instance_type and p.node_type_id != node.instance_type:
                blockers.append(f"{prefix}: node-type-id differs from the instance-type selector")
            if len(clusters[p.cluster_id].capacity_pools) > 1:
                blockers.append(f"{prefix}: operator does not enforce pool selection")
    return {
        cid: {
            "apiVersion": "planner.tandemn.com/v1alpha1",
            "kind": "ClusterPlan",
            "metadata": {"name": "koi"},
            "spec": {"cluster-id": cid, "plan-id": snapshot.tick, "ranks": items},
        }
        for cid, items in sorted(ranks.items())
    }, blockers


def materialize(plan: Plan, snapshot, **diagnostics) -> FleetPlan:
    """Keep routing, evidence and planner annotations outside the operator's desired state."""
    target = complete_target(plan, snapshot)
    manifests, blockers = project_cluster_plans(target, snapshot)
    return FleetPlan(
        tick=plan.tick,
        actions=deepcopy(plan.actions),
        tick_rationale=plan.tick_rationale,
        koi_version="search-v1",
        target=target,
        jobs={
            jid: {field: snapshot.job_intents[jid].job[field] for field in ("kind", "model_id")}
            for jid in target
        },
        deferred={
            a.job_id: a.rationale or "No eligible admission"
            for a in plan.actions
            if a.type == ActionType.DEFER
        },
        cluster_plans=manifests,
        operator_blockers=blockers,
        **deepcopy(diagnostics),
    )
