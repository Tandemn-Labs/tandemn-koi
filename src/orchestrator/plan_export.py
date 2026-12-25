"""Publish one ClusterPlan YAML per cluster, without asserting a deployment occurred."""

from __future__ import annotations

import logging
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote

import yaml
from psycopg.types.json import Jsonb
from src.agent.planning.decision import FleetPlan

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


def _plan_path(directory: Path, cluster_id: str) -> Path:
    # Cluster IDs are opaque RM keys, not relative filesystem paths.
    if not cluster_id.strip() or cluster_id in (".", ".."):
        raise ValueError("invalid cluster ID for plan export")
    folder = directory / quote(cluster_id, safe="")
    if folder.resolve().parent != directory.resolve():
        raise ValueError(f"cluster directory outside plan directory: {cluster_id}")
    return folder / "plan.yaml"


def _check_previous_export(path: Path, document: dict) -> None:
    """Prevent cross-cluster writes, revision rollback and conflicting retries."""
    if not path.exists():
        return
    previous = yaml.safe_load(path.read_text(encoding="utf-8"))
    prior = previous.get("spec") if isinstance(previous, dict) else None
    spec = document["spec"]
    cid, tick = spec["cluster-id"], spec["plan-id"]
    if not isinstance(prior, dict) or prior.get("cluster-id") != cid:
        raise ValueError(f"unexpected cluster plan at {path}")
    previous_tick = prior.get("plan-id")
    if type(previous_tick) is not int:
        raise ValueError(f"invalid plan-id at {path}")
    if previous_tick > tick:
        raise ValueError(f"{cid}: refusing to overwrite a newer plan")
    if previous_tick == tick and previous != document:
        raise ValueError(f"{cid}: conflicting export for plan {tick}")


def export_cluster_plans(plan: FleetPlan, snapshot, directory: Path) -> dict[str, str]:
    """Stage the validated manifests unchanged, then replace each plan.yaml atomically."""
    if plan.operator_blockers:
        return {}
    plan.validate_target()
    if snapshot is None or snapshot.tick != plan.tick:
        raise ValueError("export requires the matching frozen snapshot")
    if plan.target.keys() != snapshot.get_canonical_job_states().keys():
        raise ValueError("cannot publish a partial fleet")
    if plan.cluster_plans.keys() != snapshot.reported_cluster_ids:
        raise ValueError("expected one ClusterPlan per reported cluster")

    paths = {cid: _plan_path(directory, cid) for cid in plan.cluster_plans}
    if len(set(paths.values())) != len(paths):
        raise ValueError("cluster IDs map to the same output path")
    with ExitStack() as cleanup:
        staged = {}
        for cid, path in paths.items():
            document = plan.cluster_plans[cid]
            _check_previous_export(path, document)
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(
                mode="w", dir=path.parent, encoding="utf-8", delete=False
            ) as stream:
                temporary = Path(stream.name)
                cleanup.callback(temporary.unlink, missing_ok=True)
                yaml.safe_dump(document, stream, sort_keys=False, allow_unicode=True)
            staged[path] = temporary
        for path, temporary in staged.items():
            temporary.replace(path)
            log.info("tick=%s exported %s", plan.tick, path)
    return {cid: str(path) for cid, path in paths.items()}
