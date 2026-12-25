"""HTTP endpoints for Koi's supervised runner."""

import logging
import os
from contextlib import asynccontextmanager, nullcontext
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, status
from psycopg import OperationalError, sql
from psycopg.errors import ForeignKeyViolation
from psycopg_pool import PoolTimeout
from src.system.api.schemas import JobSubmissionRequest, JobSubmissionResponse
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


@app.get("/resource_map", status_code=status.HTTP_501_NOT_IMPLEMENTED)
async def get_resource_map() -> None:
    """Reserve resource-map access until its Store integration is implemented."""
    raise HTTPException(status_code=status.HTTP_501_NOT_IMPLEMENTED, detail="Not implemented")
