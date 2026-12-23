"""Publish one ClusterPlan YAML per cluster, without asserting a deployment occurred."""

from __future__ import annotations

import logging
import math
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote

import yaml
from src.agent.planning.decision import FleetPlan, rank_spec
from src.agent.planning.transitions import ready_chains
from src.core.models import Placement, deployment_rank_identity
from src.system.infra.resource_map import current_ranks

log = logging.getLogger("koi.plan_export")


@dataclass(frozen=True)
class RouteConfirmation:
    """The router's observed per-job distribution and explicitly drained source ranks."""

    plan_id: int
    shares: dict[str, float]
    drained: frozenset[str] = frozenset()

    def matches(self, tick, shares):
        return (
            self.plan_id == tick
            and self.shares.keys() == shares.keys()
            and all(
                value is not None and math.isclose(self.shares[rid], value, rel_tol=1e-6)
                for rid, value in shares.items()
            )
        )


def _plan_path(directory: Path, cluster_id: str) -> Path:
    # Cluster IDs are opaque RM keys, not relative filesystem paths.
    if not cluster_id.strip() or cluster_id in (".", ".."):
        raise ValueError("invalid cluster ID for plan export")
    folder = directory / quote(cluster_id, safe="")
    if folder.resolve().parent != directory.resolve():
        raise ValueError(f"cluster directory outside plan directory: {cluster_id}")
    return folder / "plan.yaml"


def _cutover_complete(plan, view, previous, source_id, confirmation):
    jid = view.job["job_id"]
    ranks = plan.target[jid]
    if not confirmation or source_id not in confirmation.drained:
        return False
    shares = {p.rank_id: p.rank_traffic_share for p in ranks}
    if not ranks:
        return False
    for p in ranks:
        # The source can stay at an older revision while the destination
        # warms up. The route must acknowledge the actual destination revision.
        destination = previous.get(p.cluster_id, {}).get("spec", {})
        observed = view.ranks.get(p.rank_id)
        if (
            not confirmation.matches(destination.get("plan-id"), shares)
            or rank_spec(jid, view.job, p) not in destination["ranks"]
            or observed is None
            or ready_chains(observed) < p.min_chains
            or deployment_rank_identity(observed) != deployment_rank_identity(p)
            or not math.isclose(
                observed.placement.rank_traffic_share or 0, p.rank_traffic_share, rel_tol=1e-6
            )
        ):
            return False
    return True


def _stage_plans(plan, snapshot, directory, confirmations):
    """Keep serving sources until the replacement is ready, routed and drained."""
    documents = deepcopy(plan.cluster_plans)
    if snapshot is None or snapshot.tick != plan.tick:
        raise ValueError("export requires the matching frozen snapshot")
    if plan.target.keys() != snapshot.get_canonical_job_states().keys():
        raise ValueError("cannot publish a partial fleet")
    reported = {c.cluster.cluster_id for c in snapshot.resource_map.cluster_resource_maps}
    if not documents.keys() <= reported:
        raise ValueError("cannot update an unreported cluster")

    # The previous local export identifies sources even after the RM reports
    # only the destination. Its existence is never a readiness signal.
    active: dict[str, dict[tuple[str, str], Placement]] = {}
    for view in snapshot.active_jobs():
        for rank in current_ranks(view):
            p = rank.placement
            if not p.rank_id:
                raise ValueError("cannot stage a source without a rank ID")
            active.setdefault(p.cluster_id, {})[view.job["job_id"], p.rank_id] = p
    previous = {}
    for cid in reported:
        path = _plan_path(directory, cid)
        if not path.exists():
            continue
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        if (
            not isinstance(doc, dict)
            or doc.get("apiVersion") != "planner.tandemn.com/v1alpha1"
            or doc.get("kind") != "ClusterPlan"
            or doc.get("metadata", {}).get("name") != "koi"
            or doc.get("spec", {}).get("cluster-id") != cid
            or type(doc["spec"].get("plan-id")) is not int
            or not isinstance(doc["spec"].get("ranks"), list)
        ):
            raise ValueError(f"unexpected cluster plan at {path}")
        previous[cid] = doc

    for cid in sorted(documents.keys() | previous.keys()):
        prior = previous.get(cid, {}).get("spec", {})
        previous_tick = prior.get("plan-id")
        old = {(r["job-id"], r["rank-id"]): r for r in prior.get("ranks", [])}
        document = documents.get(cid)
        if document is None:
            # Do not clear an idle cluster just because it disappeared from a target.
            if not any(
                jid in snapshot.job_intents
                and (snapshot.job_intents[jid].job["status"] == "finished" or jid in confirmations)
                for jid, _ in old
            ):
                continue
            document = deepcopy(previous[cid])
            document["spec"] = {"cluster-id": cid, "plan-id": plan.tick, "ranks": []}
            documents[cid] = document
        if previous_tick is not None and previous_tick > plan.tick:
            raise ValueError(f"{cid}: refusing to overwrite a newer plan")
        ranks = document["spec"]["ranks"]
        desired = {(r["job-id"], r["rank-id"]): r for r in ranks}
        for key, p in active.get(cid, {}).items():
            if key not in desired:
                jid = key[0]
                old[key] = rank_spec(jid, snapshot.job_intents[jid].job, p)

        for (jid, rid), row in old.items():
            if (jid, rid) in desired:
                updated = desired[jid, rid]
                if any(
                    row[k] != updated.get(k) for k in row if k not in {"min-chains", "max-chains"}
                ):
                    raise ValueError(f"{jid}/{rid}: execution change requires a new rank ID")
                continue
            source = snapshot.job_intents.get(jid)
            if source and source.job["status"] == "finished":
                continue
            if source and source.job["status"] == "queued" and not source.ranks:
                # A superseded proposal, not an observed or pending deployment.
                continue
            if (
                source
                and jid in plan.target
                and _cutover_complete(plan, source, previous, rid, confirmations.get(jid))
            ):
                continue
            if (jid, rid) not in active.get(cid, {}):
                # This source is not in the current packing witness. Preserve
                # the old file rather than adding unaccounted ranks to a new one.
                log.info(
                    "tick=%s holding %s pending confirmation for %s/%s", plan.tick, cid, jid, rid
                )
                del documents[cid]
                break
            ranks.append(row)
            log.info("tick=%s holding source %s/%s on %s pending cutover", plan.tick, jid, rid, cid)
        if cid not in documents:
            continue
        ranks.sort(key=lambda row: (row["job-id"], row["rank-id"]))
        if previous_tick == plan.tick and document != previous[cid]:
            raise ValueError(f"{cid}: conflicting export for plan {plan.tick}")
    return documents


def export_cluster_plans(
    plan: FleetPlan, snapshot, directory: Path, confirmations: dict[str, RouteConfirmation]
) -> dict[str, str]:
    """Stage all documents before replacing any individual plan.yaml atomically."""
    if plan.operator_blockers:
        return {}
    plan.validate_target()
    documents = _stage_plans(plan, snapshot, directory, confirmations)
    paths = {cid: _plan_path(directory, cid) for cid in documents}
    if len(set(paths.values())) != len(paths):
        raise ValueError("cluster IDs map to the same output path")
    with ExitStack() as cleanup:
        staged = {}
        for cid, path in paths.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(
                mode="w", dir=path.parent, encoding="utf-8", delete=False
            ) as stream:
                temporary = Path(stream.name)
                cleanup.callback(temporary.unlink, missing_ok=True)
                yaml.safe_dump(documents[cid], stream, sort_keys=False, allow_unicode=True)
            staged[path] = temporary
        for path, temporary in staged.items():
            temporary.replace(path)
            log.info("tick=%s exported %s", plan.tick, path)
    return {cid: str(path) for cid, path in paths.items()}
