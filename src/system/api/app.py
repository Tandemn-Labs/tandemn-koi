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


@app.post("/job", status_code=status.HTTP_202_ACCEPTED)
def submit_job(submission: JobSubmissionRequest, request: Request) -> JobSubmissionResponse:
    """Queue a workload. Online jobs require both latency targets and allow at most
    one traffic field. Batch jobs require deadline_hrs and total_token_budget.
    """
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


@app.get("/resource_map", status_code=status.HTTP_501_NOT_IMPLEMENTED)
async def get_resource_map() -> None:
    """Reserve resource-map access until its Store integration is implemented."""
    raise HTTPException(status_code=status.HTTP_501_NOT_IMPLEMENTED, detail="Not implemented")
