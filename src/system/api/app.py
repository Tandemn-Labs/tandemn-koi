"""HTTP endpoints for Koi's supervised runner."""

import logging
import os
from contextlib import asynccontextmanager, contextmanager, nullcontext
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Path, Request, status
from psycopg import OperationalError, sql
from psycopg.errors import ForeignKeyViolation
from psycopg_pool import PoolTimeout
from src.system.api.schemas import (
    JobDetail,
    JobIntent,
    JobPlacementDetail,
    JobPlanEvidence,
    JobPlanRankEvidence,
    JobSubmissionRequest,
    JobSubmissionResponse,
    JobSummary,
    StoredJobSpec,
)
from src.system.db.postgres import postgres_pool

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    database_url = os.getenv("DATABASE_URL")
    with postgres_pool(database_url) if database_url else nullcontext() as pool:
        app.state.pool = pool
        yield


app = FastAPI(title="Koi", lifespan=lifespan)
app.state.shutting_down = False


@app.get("/health")
async def health() -> dict[str, str]:
    """Confirm that the HTTP API can respond."""
    return {"status": "ok"}


@contextmanager
def _job_reader(request: Request):
    pool = getattr(request.app.state, "pool", None)
    if request.app.state.shutting_down or pool is None:
        raise HTTPException(503, "Job lookup temporarily unavailable")
    try:
        with pool.connection() as conn:
            yield conn
    except (OperationalError, PoolTimeout) as exc:
        log.exception("Database unavailable during job lookup")
        raise HTTPException(503, "Job lookup temporarily unavailable") from exc



@app.post("/job", status_code=status.HTTP_202_ACCEPTED)
def submit_job(submission: JobSubmissionRequest, request: Request) -> JobSubmissionResponse:
    """Submit a new job for placement"""
    pool = getattr(request.app.state, "pool", None)
    if request.app.state.shutting_down or pool is None:
        raise HTTPException(503, "Job submission temporarily unavailable")

    spec = submission.spec
    intent = spec.job_intent
    job = intent.model_dump()
    if submission.kind == "online":
        if intent.request_arrival_rate is None and intent.max_concurrent_streaming is None:
            job["max_concurrent_streaming"] = 10
        job["request_arrival_pattern"] = intent.request_arrival_pattern or "Poisson"
        if intent.peak_to_mean_ratio is None:
            job["peak_to_mean_ratio"] = 1.0 if job["request_arrival_pattern"] == "Poisson" else 2

    receipt = JobSubmissionResponse(job_id=str(uuid4()))
    job.update(
        receipt.model_dump(),
        kind=submission.kind,
        model_id=spec.model_id,
        misc_kubernetes_labels=[f"{k}={v}" for k, v in spec.kubernetes_labels.items()] or None,
    )

    insert = sql.SQL("INSERT INTO jobs ({}) VALUES ({})").format(
        sql.SQL(", ").join(map(sql.Identifier, job)),
        sql.SQL(", ").join(map(sql.Placeholder, job)),
    )
    try:
        with pool.connection() as conn:
            conn.execute(insert, job)
    except ForeignKeyViolation as exc:
        # jobs.model_id references model_architecture.
        raise HTTPException(422, "Unknown model_id") from exc
    except (OperationalError, PoolTimeout) as exc:
        log.exception("Database unavailable while submitting job %s", receipt.job_id)
        raise HTTPException(503, "Job submission temporarily unavailable") from exc
    return receipt



@app.get("/jobs")
def list_jobs(request: Request) -> dict[str, list[JobSummary]]:
    """List all workloads, including finished and failed jobs.

    Replica counts and placements describe committed configuration, not runtime observations.
    """
    with _job_reader(request) as conn:
        rows = conn.execute(
            """
            SELECT
                jobs.job_id,
                jobs.model_id,
                jobs.kind,
                jobs.status,
                jobs.priority_class,
                jobs.target_p99_ttft_ms,
                jobs.target_p99_tpot_ms,
                jobs.deadline_hrs,
                jobs.total_token_budget,
                jobs.request_arrival_rate,
                jobs.max_concurrent_streaming,
                COALESCE(SUM(placement.max_chains), 0) AS requested_replicas,
                COALESCE(SUM(placement.min_chains), 0) AS min_replicas,
                COALESCE(
                    jsonb_agg(
                        jsonb_build_object(
                            'rank_id', placement.rank_id,
                            'cluster_id', placement.cluster_id,
                            'pool_id', placement.pool_id,
                            'node_type_id', placement.node_type_id,
                            'role', placement.role,
                            'cloud', placement.cloud,
                            'region', placement.region,
                            'zone', placement.zone,
                            'market', placement.market,
                            'accelerator_type', placement.accelerator_type,
                            'tensor_parallelism', placement.tensor_parallelism,
                            'pipeline_parallelism', placement.pipeline_parallelism,
                            'engine_name', placement.engine_name,
                            'engine_version', placement.engine_version,
                            'inference_framework', placement.inference_framework,
                            'rank_traffic_share', placement.rank_traffic_share,
                            'min_chains', placement.min_chains,
                            'max_chains', placement.max_chains
                        ) ORDER BY placement.rank_id
                    ) FILTER (WHERE placement.job_id IS NOT NULL),
                    '[]'::jsonb
                ) AS placements
            FROM jobs
            LEFT JOIN placement ON placement.job_id = jobs.job_id
            GROUP BY jobs.job_id
            ORDER BY jobs.job_id
            """
        ).fetchall()
    return {
        "jobs": [
            JobSummary(
                job_id=row["job_id"],
                kind=row["kind"],
                status=row["status"],
                model_id=row["model_id"],
                priority_class=row["priority_class"],
                sla={
                    "target_p99_ttft_ms": row["target_p99_ttft_ms"],
                    "target_p99_tpot_ms": row["target_p99_tpot_ms"],
                    "deadline_hrs": row["deadline_hrs"],
                },
                workload={
                    "total_token_budget": row["total_token_budget"],
                    "request_arrival_rate": row["request_arrival_rate"],
                    "max_concurrent_streaming": row["max_concurrent_streaming"],
                },
                requested_replicas=row["requested_replicas"],
                min_replicas=row["min_replicas"],
                placements=row["placements"],
            )
            for row in rows
        ]
    }


@app.get("/job/{job_id}")
def get_job(job_id: str, request: Request) -> JobDetail:
    """Return stored intent, placements, and each rank's latest stored X and predicted V.

    The evidence belongs to its tick and may predate the current placement.
    Placements represent committed configuration, not observed runtime health or telemetry.
    """
    with _job_reader(request) as conn:
        row = conn.execute("SELECT * FROM jobs WHERE job_id = %s", (job_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "Job not found")
        placement_rows = conn.execute(
            """
            SELECT
                placement.*,
                latest_evidence.x_snapshot,
                latest_evidence.tick AS x_snapshot_tick,
                latest_evidence.v_predicted
            FROM placement
            LEFT JOIN LATERAL (
                SELECT x_snapshot, tick, v_predicted
                FROM master_table
                WHERE master_table.job_id = placement.job_id
                  AND master_table.rank_id = placement.rank_id
                ORDER BY tick DESC
                LIMIT 1
            ) latest_evidence ON TRUE
            WHERE placement.job_id = %s
            ORDER BY placement.rank_id
            """,
            (job_id,),
        ).fetchall()

    labels = row["misc_kubernetes_labels"] or []
    placements = [
        JobPlacementDetail.model_validate(
            {key: placement.get(key) for key in JobPlacementDetail.model_fields}
        )
        for placement in placement_rows
    ]
    return JobDetail(
        job_id=row["job_id"],
        kind=row["kind"],
        status=row["status"],
        spec=StoredJobSpec(
            model_id=row["model_id"],
            kubernetes_labels=dict(label.split("=", 1) for label in labels if "=" in label),
            extra_args=row["extra_args"],
            job_intent={key: row[key] for key in JobIntent.model_fields},
        ),
        placements=placements,
    )


@app.get(
    "/job/{job_id}/plans/{tick}",
    responses={404: {"description": "No plan record exists for this job and tick."}},
)
def get_job_plan(job_id: str, request: Request, tick: int = Path(ge=0)) -> JobPlanEvidence:
    """Return a job's tick metadata, rationales, and per-rank planning evidence.

    The join preserves captured input configuration and observations; it does not
    reconstruct an after-plan placement or substitute the job's current placement.
    """
    with _job_reader(request) as conn:
        rows = conn.execute(
            """
            SELECT
                plans.tick,
                plans.telemetry_start,
                plans.telemetry_end,
                plans.tick_rationale,
                plans.created_at AS plan_created_at,
                plans.status,
                plan_rank.rank_id,
                plan_rank.mechanism_id,
                plan_rank.rank_rationale,
                master_table.job_status,
                master_table.rank_status,
                master_table.x_snapshot AS configuration,
                master_table.v_predicted,
                master_table.y_predicted,
                master_table.v_observed,
                master_table.y_observed,
                master_table.prediction_lineage,
                master_table.reasoning,
                master_table.j_realized,
                master_table.created_at AS evidence_created_at
            FROM plans
            JOIN plan_rank
                ON plan_rank.tick = plans.tick
               AND plan_rank.job_id = %s
            LEFT JOIN master_table
                ON master_table.tick = plan_rank.tick
               AND master_table.job_id = plan_rank.job_id
               AND master_table.rank_id = plan_rank.rank_id
            WHERE plans.tick = %s
            ORDER BY plan_rank.rank_id
            """,
            (job_id, tick),
        ).fetchall()
    if not rows:
        raise HTTPException(404, "No plan record exists for this job and tick")

    plan = rows[0]
    return JobPlanEvidence(
        job_id=job_id,
        tick=plan["tick"],
        telemetry_start=plan["telemetry_start"],
        telemetry_end=plan["telemetry_end"],
        tick_rationale=plan["tick_rationale"],
        created_at=plan["plan_created_at"],
        status=plan["status"],
        ranks=[
            JobPlanRankEvidence.model_validate(
                {key: row[key] for key in JobPlanRankEvidence.model_fields}
            )
            for row in rows
        ],
    )
