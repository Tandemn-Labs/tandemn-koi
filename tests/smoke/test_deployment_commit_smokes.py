import os
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock
from urllib.parse import urlsplit
from uuid import uuid4

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo
from resource_fixtures import rank, snapshot
from src.agent.planning.decision import materialize
from src.core.models import ActionType, Plan, PlanAction
from src.orchestrator.fsm_states import FSMState, TickContext, TickRunner
from src.orchestrator.plan_export import store_placement_intent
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
        assert conn.execute("SELECT * FROM plan_rank").fetchall() == []


def test_placement_ids_allow_bound_and_share_edits_but_never_execution_drift(pool):
    with pool.connection() as conn:
        conn.execute(
            "INSERT INTO plans (tick, telemetry_start, telemetry_end) "
            "SELECT t, now() - interval '5 minutes', now() FROM generate_series(2,3) t"
        )

    def save(tick, *ranks):
        plan = Plan(tick, [PlanAction("queued", ActionType.PLACE, list(ranks))])
        store_placement_intent(pool, materialize(plan, snapshot({"queued": {}}, tick=tick)))

    settings = {
        "engine_name": "vllm",
        "engine_version": "0.33.0",
        "extra_args": ["--enforce-eager"],
    }
    first = rank(rank_id="r", **settings)
    save(1, first)
    save(1, first)
    with pytest.raises(ValueError, match="conflicting intent"):
        save(1, rank(rank_id="other", **settings))
    scaled = replace(
        first, placement=replace(first.placement, max_chains=2, rank_traffic_share=0.6)
    )
    save(2, scaled, rank(rank_id="s", rank_traffic_share=0.4, **settings))
    drift = replace(scaled, placement=replace(scaled.placement, tensor_parallelism=2, max_chains=3))
    with pytest.raises(ValueError, match="new rank ID"):
        save(3, rank(rank_id="rollback", rank_traffic_share=0.4, **settings), drift)
    with pool.connection() as conn:
        rows = conn.execute(
            "SELECT rank_id, max_chains, rank_traffic_share, extra_args FROM placement "
            "WHERE job_id='queued' ORDER BY rank_id"
        ).fetchall()
        assert [tuple(r.values()) for r in rows] == [
            ("r", 2, 0.6, ["--enforce-eager"]),
            ("s", 1, 0.4, ["--enforce-eager"]),
        ]
