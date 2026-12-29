"""HTTP endpoints for Koi's supervised runner."""

import logging
import os
from contextlib import asynccontextmanager, contextmanager, nullcontext
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Path, Request, status
from fastapi.encoders import jsonable_encoder
from psycopg import OperationalError, sql
from psycopg.errors import ForeignKeyViolation
from psycopg_pool import PoolTimeout
from src.agent.core.evidence_service import EvidenceService
from src.core.models import Placement
from src.system.api.schemas import (
    JobDetail,
    JobPlanHistory,
    JobSpec,
    JobSubmissionRequest,
    JobSubmissionResponse,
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


def prefilter_job(submission: JobSubmissionRequest) -> None:
    """Reject workloads unsupported by the current cluster operator."""
    # TODO: Allow batch submissions once the operator has a batch executor.
    if submission.kind != "online":
        raise HTTPException(422, "Only online jobs are supported in this release")


@app.post("/job", status_code=status.HTTP_202_ACCEPTED)
def submit_job(submission: JobSubmissionRequest, request: Request) -> JobSubmissionResponse:
    """Queue an online workload with both latency targets and at most one traffic field."""
    prefilter_job(submission)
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


@app.post("/job_finish/{job_id}")
def finish_job(job_id: str, request: Request) -> dict[str, str]:
    """Finish an online job idempotently. Batch completion belongs to the chunk manager."""
    pool = request.app.state.pool
    if request.app.state.shutting_down or pool is None:
        raise HTTPException(503, "Job completion temporarily unavailable")
    try:
        with pool.connection() as conn, conn.transaction():
            job = conn.execute(
                "SELECT kind, status FROM jobs WHERE job_id = %s FOR UPDATE", (job_id,)
            ).fetchone()
            if job is None:
                raise HTTPException(404, "Unknown job_id")
            if job["kind"] != "online":
                raise HTTPException(409, "Only online jobs can be finished through this endpoint")
            if job["status"] != "finished":
                conn.execute("UPDATE jobs SET status = 'finished' WHERE job_id = %s", (job_id,))
    except (OperationalError, PoolTimeout) as exc:
        log.exception("Database unavailable while finishing job %s", job_id)
        raise HTTPException(503, "Job completion temporarily unavailable") from exc
    return {"job_id": job_id, "status": "finished"}


@contextmanager
def _job_lookup_pool(request: Request):
    pool = getattr(request.app.state, "pool", None)
    if request.app.state.shutting_down or pool is None:
        raise HTTPException(503, "Job lookup temporarily unavailable")
    try:
        yield pool
    except (OperationalError, PoolTimeout) as exc:
        log.exception("Database unavailable during job lookup")
        raise HTTPException(503, "Job lookup temporarily unavailable") from exc


@app.get("/jobs")
def list_jobs(request: Request) -> dict[str, list[dict[str, str]]]:
    """List IDs for jobs with a stored status of running."""
    with _job_lookup_pool(request) as pool, pool.connection() as conn:
        rows = conn.execute(
            "SELECT job_id FROM jobs WHERE status = 'running' ORDER BY job_id"
        ).fetchall()
    return {"jobs": rows}


# TODO (hetarth): Does Frontend need the Latest Evidence RIGHT next to
# the data structure of JobDetail?
# Long term I believe evidence fetching should be a separate endpoint
# Talk to max.
@app.get("/job/{job_id}", response_model_exclude_unset=True)
def get_job(job_id: str, request: Request) -> JobDetail:
    """Return committed placement intent; saved predictions may be from an earlier tick."""
    with _job_lookup_pool(request) as pool, pool.connection() as conn:
        row = conn.execute(
            """
            SELECT job.*,
                   jsonb_agg(p ORDER BY p.rank_id) FILTER (WHERE p.rank_id IS NOT NULL) AS placements,
                   jsonb_object_agg(p.rank_id, e) FILTER (WHERE e.tick IS NOT NULL) AS latest_evidence
            FROM jobs AS job
            LEFT JOIN plan_rank AS pr ON pr.job_id = job.job_id
                AND pr.tick = (SELECT max(tick) FROM plans WHERE status = 'committed')
            LEFT JOIN placement AS p ON p.job_id = pr.job_id AND p.rank_id = pr.rank_id
            LEFT JOIN LATERAL (
                SELECT tick, x_snapshot, v_predicted
                FROM master_table
                WHERE job_id = p.job_id AND rank_id = p.rank_id
                ORDER BY tick DESC
                LIMIT 1
            ) AS e ON TRUE
            WHERE job.job_id = %s
            GROUP BY job.job_id
            """,
            (job_id,),
        ).fetchone()
    if row is None:
        raise HTTPException(404, "Job not found")

    return JobDetail(
        job_id=row["job_id"],
        kind=row["kind"],
        status=row["status"],
        spec=JobSpec.from_row(row),
        placements=[Placement.from_row(p, job_kind=row["kind"]) for p in row["placements"] or []],
        latest_evidence=row["latest_evidence"] or {},
    )


@app.get("/job/{job_id}/plans/{tick}")
def get_job_plan(job_id: str, request: Request, tick: int = Path(ge=0)) -> JobPlanHistory:
    """Return committed rank IDs and evidence observed for the job at the same tick."""
    with _job_lookup_pool(request) as pool:
        with pool.connection() as conn:
            plan = conn.execute(
                """
                SELECT tick, telemetry_start, telemetry_end, tick_rationale, ARRAY(
                    SELECT rank_id FROM plan_rank
                    WHERE plan_rank.tick = plans.tick AND job_id = %s
                    ORDER BY rank_id
                ) AS planned_rank_ids
                FROM plans
                WHERE tick = %s AND status = 'committed'
                """,
                (job_id, tick),
            ).fetchone()
        if plan is None:
            raise HTTPException(404, "No plan record exists for this job and tick")
        evidence = EvidenceService(pool).get_rows_for_job_at_tick(job_id, tick)
    if not plan["planned_rank_ids"] and not evidence:
        raise HTTPException(404, "No plan record exists for this job and tick")
    return JobPlanHistory(job_id=job_id, evidence=jsonable_encoder(evidence), **plan)


@app.get("/resource_map", status_code=status.HTTP_501_NOT_IMPLEMENTED)
async def get_resource_map() -> None:
    """Reserve resource-map access until its Store integration is implemented."""
    raise HTTPException(status_code=status.HTTP_501_NOT_IMPLEMENTED, detail="Not implemented")
