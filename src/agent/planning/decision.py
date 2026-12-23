"""Full-fleet intent and its projection onto planner.tandemn.com/v1alpha1."""

import json
import math
import re
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field, replace
from uuid import NAMESPACE_URL, uuid5

from src.core.models import LADDER_ACTIONS, ActionType, Placement, Plan
from src.system.infra.resource_map import GlobalPlanningSnapshot, current_ranks, execution_key


@dataclass
class FleetPlan(Plan):
    """Plan.actions is the S5 compatibility view. Target includes KEEP and explicit DEFER."""

    target: dict[str, tuple[Placement, ...]] = field(default_factory=dict)
    jobs: dict[str, dict[str, str]] = field(default_factory=dict)
    deferred: dict[str, str] = field(default_factory=dict)
    cluster_plans: dict[str, dict] = field(default_factory=dict)
    operator_blockers: list[str] = field(default_factory=list)
    operator_warnings: list[str] = field(default_factory=list)
    score: dict = field(default_factory=dict)
    exposure: dict[str, float] = field(default_factory=dict)
    budget: dict = field(default_factory=dict)
    revision: dict = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)

    @property
    def deliverable(self) -> bool:
        """The complete target can be exported. This does not certify a live adapter."""
        return bool(self.cluster_plans) and not self.operator_blockers

    @property
    def projection(self) -> tuple[dict, list[str]]:
        """Canonical projection and its diagnostics, shared by S5 and trace replay."""
        return self.cluster_plans, self.operator_blockers or self.operator_warnings

    def to_dict(self) -> dict:
        """Serialize the Koi decision with full desired placements, including unchanged ranks."""
        actions = []
        for action in self.actions:
            record = action.to_dict()
            if action.predicted_y is not None:
                record["predicted_y"] = deepcopy(action.predicted_y)
            actions.append(record)
        return {
            "tick": self.tick,
            "koi_version": self.koi_version,
            "tick_rationale": self.tick_rationale,
            "jobs": deepcopy(self.jobs),
            "target": {j: [p.to_dict() for p in ranks] for j, ranks in self.target.items()},
            "deferred": dict(self.deferred),
            "actions": actions,
            "cluster_plans": deepcopy(self.cluster_plans),
            "operator_blockers": list(self.operator_blockers),
            "operator_warnings": list(self.operator_warnings),
            "deliverable": self.deliverable,
            "score": deepcopy(self.score),
            "exposure": dict(self.exposure),
            "budget": dict(self.budget),
            "revision": dict(self.revision),
            "diagnostics": deepcopy(self.diagnostics),
        }

    @classmethod
    def from_raw(cls, raw, tick: int | None = None, *, job_kinds=None) -> "FleetPlan":
        """Restore a full decision. Never interpret a missing target as an empty cluster."""
        if isinstance(raw, cls):
            raw = raw.to_dict()
        if (
            not isinstance(raw, dict)
            or not {"jobs", "target", "cluster_plans", "actions"} <= raw.keys()
        ):
            raise ValueError(
                "expected a complete FleetPlan with jobs, target, actions and cluster_plans"
            )
        data = deepcopy(raw)
        recorded_tick = data.get("tick")
        if (
            type(recorded_tick) is not int
            or not 0 <= recorded_tick < 2**63
            or (tick is not None and recorded_tick != tick)
        ):
            raise ValueError("fleet plan tick missing or inconsistent")
        jobs, target = data["jobs"], data["target"]
        if (
            not isinstance(jobs, dict)
            or not isinstance(target, dict)
            or jobs.keys() != target.keys()
        ):
            raise ValueError("fleet target must cover exactly the recorded jobs")
        kinds = {}
        placements = {}
        for jid, job in jobs.items():
            if (
                not isinstance(jid, str)
                or not jid.strip()
                or not isinstance(job, dict)
                or job.get("kind") not in ("online", "batch")
                or not isinstance(job.get("model_id"), str)
                or not job["model_id"].strip()
                or not isinstance(target[jid], list)
                or (job_kinds is not None and job_kinds.get(jid) != job["kind"])
            ):
                raise ValueError(f"{jid}: invalid fleet job or target")
            kinds[jid] = job["kind"]
            placements[jid] = tuple(
                Placement.from_dict(p, job_kind=job["kind"]) for p in target[jid]
            )
        plan = Plan.from_raw(data, recorded_tick, job_kinds=kinds)
        restored = cls(
            tick=recorded_tick,
            actions=plan.actions,
            tick_rationale=plan.tick_rationale,
            koi_version=plan.koi_version,
            jobs=jobs,
            target=placements,
            cluster_plans=data["cluster_plans"],
            deferred=data.get("deferred", {}),
            operator_blockers=data.get("operator_blockers", []),
            operator_warnings=data.get("operator_warnings", []),
            score=data.get("score", {}),
            exposure=data.get("exposure", {}),
            budget=data.get("budget", {}),
            revision=data.get("revision", {}),
            diagnostics=data.get("diagnostics", {}),
        )
        restored.validate_target()
        return restored

    def validate_target(self) -> None:
        """Check action, desired-state and CRD views against each other without live reads."""
        if self.job_ids() != self.jobs.keys() or len(self.actions) != len(self.jobs):
            raise ValueError("expected one decision per job")
        if self.target.keys() != self.jobs.keys():
            raise ValueError("incomplete fleet target")
        if self.deferred.keys() != {a.job_id for a in self.actions if a.type == ActionType.DEFER}:
            raise ValueError("inconsistent fleet deferrals")
        for action in self.actions:
            jid = action.job_id
            ranks = self.target[jid]
            if action.type in LADDER_ACTIONS:
                if tuple(r.placement for r in action.ladder or []) != ranks:
                    raise ValueError(f"{jid}: action differs from fleet target")
            elif action.type not in (ActionType.KEEP, ActionType.DEFER) or action.ladder:
                raise ValueError(f"{jid}: invalid fleet action")
            if bool(ranks) != (action.type != ActionType.DEFER):
                raise ValueError(f"{jid}: incomplete rank list")
            _validate_ranks(jid, self.jobs[jid]["kind"], ranks)

        if not isinstance(self.cluster_plans, dict):
            raise ValueError("expected cluster_plans keyed by cluster ID")
        if not self.cluster_plans and self.operator_blockers:
            return
        expected = _manifests(self.tick, self.jobs, self.target, self.cluster_plans.keys())
        if self.cluster_plans != expected:
            raise ValueError("cluster plans differ from fleet target")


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
    for exact in ("all", "bounds", "share", "any"):
        for index, placement in enumerate(ordered):
            if index in ids:
                continue
            for old in available:
                if execution_key(old) != execution_key(placement):
                    continue
                if (
                    exact in {"all", "share"}
                    and old.rank_traffic_share != placement.rank_traffic_share
                ):
                    continue
                if exact in {"all", "bounds"} and (old.min_chains, old.max_chains) != (
                    placement.min_chains,
                    placement.max_chains,
                ):
                    continue
                if not old.rank_id:
                    raise ValueError(f"{job_id}: cannot reuse a committed rank without its ID")
                ids[index] = old.rank_id
                available.remove(old)
                break
    # Before RM observes a new rank, repeated exports must still name the same resource.
    # Only the live matching above can reuse a previously recorded ID.
    reserved = set(view.ranks)
    reserved.update(
        row["rank_id"] for row in snapshot.recent_rank_failures if row["job_id"] == job_id
    )
    result = []
    ordinal: Counter[str] = Counter()
    for index, placement in enumerate(ordered):
        rank_id = ids.get(index)
        if rank_id is None:
            key = execution_key(placement)
            while True:
                identity = [job_id, view.job["model_id"], view.job["kind"], key, ordinal[key]]
                ordinal[key] += 1
                rank_id = str(uuid5(NAMESPACE_URL, json.dumps(identity)))
                if rank_id not in reserved:
                    reserved.add(rank_id)
                    break
        result.append(replace(placement, rank_id=rank_id))
    return result


def _validate_ranks(jid, kind, ranks):
    ids = set()
    share_sum = 0.0
    for placement in ranks:
        rid = placement.rank_id
        if not isinstance(rid, str) or not rid.strip() or rid in ids:
            raise ValueError(f"{jid}: missing or duplicate rank ID")
        ids.add(rid)
        share = placement.rank_traffic_share
        if type(share) not in (int, float) or not 0 < share <= 1:
            raise ValueError(f"{jid}: rank traffic share must be in (0, 1]")
        share_sum += share
        placement.validate_job_kind(kind)
    if ranks and not math.isclose(share_sum, 1.0, rel_tol=1e-6):
        raise ValueError(f"{jid}: assigned shares must sum to one")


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
        placements = tuple(deepcopy(r.placement) for r in ranks)
        _validate_ranks(jid, view.job["kind"], placements)
        for p in placements:
            assert p.rank_id is not None
            old = view.ranks.get(p.rank_id)
            if old and execution_key(old.placement) != execution_key(p):
                raise ValueError(f"{jid}/{p.rank_id}: execution change requires a new rank ID")
        result[jid] = placements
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
    # Job labels stay on the internal placement. They are neither CLI flags nor
    # labels for the whole cluster's shared ClusterPlan object.
    params.pop("misc_kubernetes_labels", None)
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
    for key in ("pd_enabled", "lmcache_enabled", "spec_decoding_enabled"):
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


def rank_spec(jid: str, job: dict, p: Placement) -> dict:
    """Render one operator RankSpec, excluding Koi metadata and global routing."""
    if (
        not jid.strip()
        or not p.rank_id
        or not p.rank_id.strip()
        or job["kind"] not in {"online", "batch"}
    ):
        raise ValueError("invalid job, rank identity or workload kind")
    if not all(
        isinstance(v, str) and v.strip() for v in (p.engine_name, p.engine_version, job["model_id"])
    ):
        raise ValueError("model, engine and engine-version must be resolved")
    if max(p.tensor_parallelism, p.pipeline_parallelism, p.max_chains) >= 2**31:
        raise ValueError("chain bounds or parallelism exceed int32")
    if not re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9_.-]{0,61}[A-Za-z0-9])?", p.node_type_id):
        raise ValueError("node-type-id is not a valid Kubernetes label value")
    executors: dict = {"engine": p.engine_name, "engine-version": p.engine_version}
    if p.inference_framework:
        executors["framework"] = p.inference_framework
    if args := engine_args(p):
        executors["engine-args"] = args
    return {
        "job-id": jid,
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


def _manifests(tick, jobs, target, sources):
    if type(tick) is not int or not 0 <= tick < 2**63:
        raise ValueError("plan-id must fit a nonnegative int64")
    ranks: dict[str, list] = {cid: [] for cid in sources}
    for jid, ladder in sorted(target.items()):
        for p in sorted(ladder, key=lambda item: item.rank_id or ""):
            try:
                spec = rank_spec(jid, jobs[jid], p)
            except ValueError as exc:
                raise ValueError(f"{jid}/{p.rank_id}: {exc}") from exc
            ranks.setdefault(p.cluster_id, []).append(spec)
    return {
        cid: {
            "apiVersion": "planner.tandemn.com/v1alpha1",
            "kind": "ClusterPlan",
            "metadata": {"name": "koi"},
            "spec": {"cluster-id": cid, "plan-id": tick, "ranks": items},
        }
        for cid, items in sorted(ranks.items())
    }


def project_cluster_plans(
    target: dict[str, tuple[Placement, ...]], snapshot
) -> tuple[dict, list[str]]:
    """Return complete manifests and runtime warnings, or no manifests and a blocking error."""
    if set(target) != set(snapshot.get_canonical_job_states()):
        return {}, ["incomplete fleet target"]
    clusters = {c.cluster.cluster_id: c for c in snapshot.resource_map.cluster_resource_maps}
    sources = set()
    warnings = []
    for view in snapshot.active_jobs():
        for rank in current_ranks(view):
            # Include an explicit empty source on a deliberate last-rank migration.
            source = rank.placement.cluster_id
            if source not in clusters:
                return {}, [f"{source}: previously active cluster missing from snapshot"]
            sources.add(source)
    # Only affirmative completion on a reported cluster authorizes clearing
    # its last placement. A missing cluster is not an empty cluster.
    for view in snapshot.job_intents.values():
        if view.job["status"] == "finished":
            sources.update(
                rank.placement.cluster_id
                for rank in view.ranks.values()
                if rank.placement.cluster_id in clusters
            )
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
        try:
            _validate_ranks(jid, job["kind"], ladder)
        except ValueError as exc:
            return {}, [str(exc)]
        if len(ladder) > 1:
            warnings.append(f"{jid}: apply traffic shares through the global router")
        if any(p.misc_kubernetes_labels for p in ladder):
            warnings.append(f"{jid}: job labels retained in Koi; RankSpec has no pod label field")
        for p in sorted(ladder, key=lambda item: item.rank_id or ""):
            prefix = f"{jid}/{p.rank_id}"
            try:
                node = snapshot.get_node_type(*p.target)
            except (KeyError, ValueError, TypeError) as exc:
                return {}, [f"{prefix}: {exc}"]
            if (job["kind"], p.inference_framework, p.engine_name) != (
                "online",
                "nvidia-dynamo",
                "vllm",
            ):
                warnings.append(f"{prefix}: current adapter requires online/nvidia-dynamo/vllm")
            elif p.engine_version != "0.33.0":
                warnings.append(
                    f"{prefix}: verify a matching custom profile for vLLM {p.engine_version}"
                )
            if node.instance_type and p.node_type_id != node.instance_type:
                warnings.append(f"{prefix}: node-type-id differs from the instance-type selector")
            if len(clusters[p.cluster_id].capacity_pools) > 1:
                warnings.append(f"{prefix}: operator does not enforce pool selection")
    try:
        jobs = {jid: snapshot.job_intents[jid].job for jid in target}
        return _manifests(snapshot.tick, jobs, target, sources), warnings
    except (TypeError, ValueError) as exc:
        return {}, [str(exc)]


def materialize(plan: Plan, snapshot, **diagnostics) -> FleetPlan:
    """Keep routing, evidence and planner annotations outside the operator's desired state."""
    target = complete_target(plan, snapshot)
    manifests, issues = project_cluster_plans(target, snapshot)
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
        operator_blockers=[] if manifests else issues,
        operator_warnings=issues if manifests else [],
        **deepcopy(diagnostics),
    )
