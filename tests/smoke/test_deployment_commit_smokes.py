import os
from pathlib import Path
from unittest.mock import Mock
from urllib.parse import urlsplit
from uuid import uuid4

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo
from resource_fixtures import rank, snapshot
from src.core.models import ActionType, Plan, PlanAction
from src.orchestrator.fsm_states import FSMState, TickContext, TickRunner
from src.system.db.postgres import postgres_pool
from src.system.infra.resource_map import ResourceMapManager


@pytest.fixture
def pool():
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("Requires local PostgreSQL")
    assert urlsplit(url).hostname in {"localhost", "127.0.0.1", "::1"}
    schema = "plan_only_" + uuid4().hex
    with psycopg.connect(url, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        try:
            with postgres_pool(make_conninfo(url, options=f"-csearch_path={schema}")) as pool:
                migration = Path("db/migrations/20261109000000_initial_schema.sql").read_text()
                with pool.connection() as conn:
                    conn.execute(migration.split("-- migrate:down")[0])
                    conn.execute("INSERT INTO model_architecture (model_id) VALUES ('model')")
                    conn.execute(
                        "INSERT INTO jobs (job_id, kind, status, model_id) VALUES "
                        "('job', 'online', 'running', 'model'), "
                        "('queued', 'online', 'queued', 'model')"
                    )
                    conn.execute(
                        "INSERT INTO placement (job_id, rank_id, rank_traffic_share) "
                        "VALUES ('job', 'current', 1)"
                    )
                    conn.execute(
                        "INSERT INTO plans (tick, telemetry_start, telemetry_end) "
                        "VALUES (1, now() - interval '5 minutes', now())"
                    )
                yield pool
        finally:
            admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


@pytest.mark.parametrize("abort", [False, True])
def test_plan_and_abort_do_not_commit_or_submit(pool, abort):
    runner = TickRunner.__new__(TickRunner)
    runner._pool = pool
    runner.resource_map = ResourceMapManager(pool=pool)
    runner.trace = Mock()
    runner._sleep_tick_remainder = Mock()
    proposed = Plan(
        1,
        [
            PlanAction("job", ActionType.SWAP, [rank(rank_id="replacement")]),
            PlanAction("queued", ActionType.PLACE, [rank(rank_id="new")]),
        ],
    )
    ctx = TickContext(
        tick=1,
        validated_plan=proposed,
        cluster_snapshot=snapshot(
            {
                "job": {"status": "running"},
                "queued": {"status": "queued"},
            }
        ),
    )

    with pool.connection() as conn:
        before = conn.execute("SELECT * FROM placement").fetchall()
        assigned_window = conn.execute("SELECT * FROM plans").fetchall()
    if abort:
        ctx.error = RuntimeError("observe failed")
        runner._handle_abort(ctx)
        assert {action.job_id: action.type for action in ctx.validated_plan.actions} == {
            "job": ActionType.KEEP,
            "queued": ActionType.DEFER,
        }
        runner._sleep_tick_remainder.assert_called_once_with(ctx)
    else:
        assert runner.S6(ctx) is FSMState.S7_EXIT_TICK
        assert ctx.validated_plan is proposed

    runner.trace.persist_tick.assert_called_once_with(ctx)
    with pool.connection() as conn:
        assert conn.execute("SELECT * FROM placement").fetchall() == before
        assert conn.execute("SELECT * FROM plans").fetchall() == assigned_window
        assert conn.execute("SELECT * FROM plan_actions").fetchall() == []
