"""Publish one ClusterPlan YAML per cluster, without asserting a deployment occurred."""

from __future__ import annotations

import logging
import math
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote

import yaml
from psycopg.types.json import Jsonb
from src.agent.planning.decision import FleetPlan, committed_ranks, rank_spec
from src.agent.planning.transitions import ready_chains
from src.core.models import Placement, deployment_rank_identity

log = logging.getLogger("koi.plan_export")


def _upsert_placements(conn, rows):
    """Under a stable rank ID only scaling, routing and labels can change."""
    if not rows:
        return
    saved = conn.execute(
        """
        INSERT INTO placement
        SELECT * FROM jsonb_populate_recordset(NULL::placement, %s)
        ON CONFLICT (job_id, rank_id) DO UPDATE SET
            min_chains = EXCLUDED.min_chains,
            max_chains = EXCLUDED.max_chains,
            rank_traffic_share = EXCLUDED.rank_traffic_share,
            misc_kubernetes_labels = EXCLUDED.misc_kubernetes_labels
        RETURNING *
        """,
        (Jsonb(list(rows.values())),),
    )
    # A historical ID can collide even when it no longer appears in the RM.
    for row in saved:
        key = row["job_id"], row["rank_id"]
        row["role"] = row["role"] or "aggregate"
        if any(row[name] != value for name, value in rows[key].items()):
            raise ValueError(f"{key}: execution change requires a new rank ID")


def store_placement_intent(pool, plan: FleetPlan) -> None:
    """Commit one complete fleet revision, including KEEP and an empty target."""
    plan.validate_target()
    membership = {(jid, p.rank_id) for jid, ranks in plan.target.items() for p in ranks}
    rows = {
        (action.job_id, rank.placement.rank_id): {"job_id": action.job_id, **asdict(rank.placement)}
        for action in plan.actions
        for rank in action.ladder or []
    }
    with pool.connection() as conn, conn.transaction():
        jobs = conn.execute(
            "SELECT job_id, status FROM jobs WHERE job_id = ANY(%s) ORDER BY job_id FOR UPDATE",
            (list(plan.target),),
        )
        if any(r["status"] == "finished" for r in jobs):
            raise ValueError("job finished after S0; discard stale plan")
        if conn.execute(
            "SELECT 1 FROM plans WHERE status = 'committed' AND tick > %s", (plan.tick,)
        ).fetchone():
            raise ValueError("cannot replace a newer committed plan")
        revision = conn.execute(
            "SELECT status FROM plans WHERE tick = %s FOR UPDATE", (plan.tick,)
        ).fetchone()
        if revision is None:
            raise ValueError("missing S0 plan revision")
        if revision["status"] == "committed":
            existing = {
                (r["job_id"], r["rank_id"]): r
                for r in conn.execute(
                    "SELECT p.* FROM placement p JOIN plan_rank USING (job_id, rank_id) WHERE tick = %s",
                    (plan.tick,),
                )
            }
            if existing.keys() != membership or any(
                existing[key][name] != value
                for key, row in rows.items()
                for name, value in row.items()
            ):
                raise ValueError(f"conflicting intent for committed tick {plan.tick}")
            return
        _upsert_placements(conn, rows)
        conn.execute(
            "UPDATE jobs SET status = 'pending' WHERE job_id = ANY(%s) AND status IN ('queued','failed')",
            (sorted({jid for jid, _ in rows}),),
        )
        with conn.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO plan_rank (tick, job_id, rank_id) VALUES (%s, %s, %s)",
                [(plan.tick, jid, rid) for jid, rid in sorted(membership)],
            )
        conn.execute(
            "UPDATE plans SET status = 'committed', tick_rationale = %s WHERE tick = %s",
            (plan.tick_rationale, plan.tick),
        )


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


def _previous_exports(directory: Path, cluster_ids) -> dict[str, dict]:
    """Check output ordering and protect unfinished cutovers during export only."""
    plans = {}
    for cid in cluster_ids:
        path = _plan_path(directory, cid)
        if not path.exists():
            continue
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        spec = doc.get("spec", {}) if isinstance(doc, dict) else {}
        if (
            spec.get("cluster-id") != cid
            or doc.get("apiVersion") != "planner.tandemn.com/v1alpha1"
            or doc.get("kind") != "ClusterPlan"
            or doc.get("metadata", {}).get("name") != "koi"
            or type(spec.get("plan-id")) is not int
            or not isinstance(spec.get("ranks"), list)
        ):
            raise ValueError(f"unexpected cluster plan at {path}")
        plans[cid] = doc
    return plans


def _cutover_complete(plan, view, previous, source_id, confirmation):
    jid = view.job["job_id"]
    ranks = plan.target[jid]
    if not confirmation or source_id not in confirmation.drained:
        return False
    shares = {p.rank_id: p.rank_traffic_share for p in ranks}
    if not ranks:
        return False
    for p in ranks:
        # A new KEEP tick alone says nothing about readiness or routing.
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
    reported = snapshot.reported_cluster_ids
    if documents.keys() != reported:
        raise ValueError("expected one ClusterPlan per reported cluster")

    previous = _previous_exports(directory, reported)
    sources_by_cluster: dict[str, dict[tuple[str, str], Placement]] = {}
    for view in snapshot.active_jobs():
        sources = [r.placement for r in committed_ranks(view)]
        for p in view.migration_sources.values():
            # A stale report must not reintroduce a source already drained from
            # the last export. After a restart we can rebuild a live source from Store.
            if p.cluster_id not in previous or p.cluster_id not in snapshot.uncertain_clusters:
                sources.append(p)
        for p in sources:
            if p.cluster_id not in reported:
                continue
            if not p.rank_id:
                raise ValueError("cannot stage a source without a rank ID")
            sources_by_cluster.setdefault(p.cluster_id, {})[view.job["job_id"], p.rank_id] = p

    for cid, document in documents.items():
        prior = previous.get(cid, {}).get("spec", {})
        previous_tick = prior.get("plan-id")
        old = {(r["job-id"], r["rank-id"]): r for r in prior.get("ranks", [])}
        if previous_tick is not None and previous_tick > plan.tick:
            raise ValueError(f"{cid}: refusing to overwrite a newer plan")
        ranks = document["spec"]["ranks"]
        desired = {(r["job-id"], r["rank-id"]): r for r in ranks}
        for key, p in sources_by_cluster.get(cid, {}).items():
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
            if not plan.target.get(jid) or snapshot.job_intents[jid].waiting:
                # Superseded proposals and finished jobs are not migration sources.
                continue
            if cid not in snapshot.uncertain_clusters and _cutover_complete(
                plan, snapshot.job_intents[jid], previous, rid, confirmations.get(jid)
            ):
                continue
            ranks.append(row)
            log.info("tick=%s holding source %s/%s on %s pending cutover", plan.tick, jid, rid, cid)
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
