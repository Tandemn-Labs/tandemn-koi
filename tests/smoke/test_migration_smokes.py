"""Verify dbmate against disposable databases on local PostgreSQL."""

import os
import shutil
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

import psycopg
import pytest
from psycopg import sql
from src.agent.planning.decision import engine_args
from src.core.models import Placement
from src.deployment_x import hardware_gpu_memory_gb, materialize_launch_config
from src.orchestrator.fsm_states import FSMState, TickContext, TickRunner
from src.orchestrator.runner import next_tick
from src.system.db.postgres import postgres_pool

pytestmark = pytest.mark.skipif(
    not os.environ.get("TEST_DATABASE_URL") or not shutil.which("dbmate"),
    reason="Requires dbmate and TEST_DATABASE_URL pointing to local PostgreSQL",
)


@pytest.fixture
def migration_database():
    url = os.environ["TEST_DATABASE_URL"]
    parsed = urlsplit(url)
    assert parsed.hostname in {"localhost", "127.0.0.1", "::1"}
    name = f"koi_migration_test_{uuid4().hex}"
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
        try:
            yield urlunsplit(parsed._replace(path=f"/{name}"))
        finally:
            conn.execute(sql.SQL("DROP DATABASE {}").format(sql.Identifier(name)))


def test_migration_seeds_default_catalogs_once(migration_database):
    env = {**os.environ, "DATABASE_URL": migration_database}
    command = [sys.executable, "-m", "src.service", "--migrate"]
    subprocess.run(command, env=env, check=True, timeout=60)
    model = "Qwen/Qwen2.5-7B-Instruct"

    with postgres_pool(migration_database) as pool, pool.connection() as conn:
        assert conn.execute("SELECT count(*) AS n FROM model_architecture").fetchone() == {"n": 14}
        engines = conn.execute("SELECT * FROM job_engine_defaults").fetchall()
        assert len(engines) == 14
        for row in engines:
            for gpu in ("H100", "L4"):
                config = materialize_launch_config(row, gpu)
                assert config["engine_version"] == "0.33.0"
                args = engine_args(Placement("demo", "default", "node", 1, 1, 1, **config))
                assert args["max-num-seqs"] == ("1024" if gpu == "H100" else "256")
                assert args["max-num-batched-tokens"] == ("8192" if gpu == "H100" else "2048")
                assert args["kv-cache-dtype"] == "auto"

        hardware = {
            s["cloud_name"]: s["catalog"] for s in conn.execute("SELECT * FROM hardware_catalog")
        }
        assert hardware.keys() == {"aws", "gcp"}
        assert hardware_gpu_memory_gb(hardware, "aws", "us-east-1", "p5.48xlarge", "H100") == 80
        assert hardware_gpu_memory_gb(hardware, "gcp", "us-central1", "g2-standard-4", "L4") == 24

        with conn.transaction():
            conn.execute(
                "UPDATE model_architecture SET hidden_size = 123 WHERE model_id = %s", (model,)
            )
            conn.execute(
                "UPDATE job_engine_defaults SET max_model_len = 123 WHERE model_id = %s", (model,)
            )
            conn.execute("UPDATE hardware_catalog SET catalog = '{}' WHERE cloud_name = 'aws'")
            conn.execute("DELETE FROM hardware_catalog WHERE cloud_name = 'gcp'")
        subprocess.run(command, env=env, check=True, timeout=60)
        assert conn.execute(
            "SELECT hidden_size, max_model_len FROM model_architecture JOIN job_engine_defaults "
            "USING (model_id) WHERE model_id = %s",
            (model,),
        ).fetchone() == {"hidden_size": 123, "max_model_len": 123}
        assert conn.execute("SELECT cloud_name, catalog FROM hardware_catalog").fetchall() == [
            {"cloud_name": "aws", "catalog": {}}
        ]


def test_concurrent_and_repeated_migrations(migration_database):
    migrations = Path(__file__).resolve().parents[2] / "db" / "migrations"
    env = {**os.environ, "DATABASE_URL": migration_database}
    command = [
        "dbmate",
        "--wait",
        "--migration-lock",
        "--no-dump-schema",
        "--migrations-dir",
        str(migrations),
        "migrate",
        "--strict",
    ]
    with (
        subprocess.Popen(command, env=env) as first,
        subprocess.Popen(command, env=env) as second,
    ):
        assert first.wait(timeout=60) == 0
        assert second.wait(timeout=60) == 0
    subprocess.run(command, env=env, check=True, timeout=60)

    with postgres_pool(migration_database) as pool:
        assert next_tick(pool, None) == 1
        runner = TickRunner.__new__(TickRunner)
        runner._pool = pool
        runner.tick_interval_sec = 17
        runner.resource_map = Mock()
        runner.resource_map.snapshot_resource_state.return_value.job_intents = {}
        runner._deployment_ledger = {}
        runner._annotate_dead_shapes = Mock()

        first = TickContext(tick=1)
        before = datetime.now(UTC)
        assert runner.S0(first) == FSMState.S1_OBSERVE
        assert before <= first.telemetry_end <= datetime.now(UTC)
        assert first.telemetry_start.tzinfo is first.telemetry_end.tzinfo is UTC
        assert first.telemetry_end - first.telemetry_start == timedelta(seconds=17)

        runner.tick_interval_sec = 30
        retry = TickContext(tick=1)
        assert runner.S0(retry) == FSMState.S1_OBSERVE
        assert retry.telemetry_start == first.telemetry_start
        assert retry.telemetry_end == first.telemetry_end
        with pool.connection() as conn:
            assert conn.execute("SELECT count(*) AS count FROM master_table").fetchone() == {
                "count": 0
            }
        assert next_tick(pool, None) == 2

    with psycopg.connect(migration_database) as conn:
        assert conn.execute(
            "SELECT version FROM schema_migrations ORDER BY version"
        ).fetchall() == [
            ("20261109000000",),
            ("20261109000001",),
        ]
        assert conn.execute(
            """
            SELECT count(*) FROM information_schema.tables
            WHERE table_schema = 'public' AND table_name <> 'schema_migrations'
            """
        ).fetchone() == (12,)
        for table in (
            "job_intent",
            "job_engine_arguments",
            "plan_rank_predictions",
            "rank_metrics",
            "resource_map_snapshots",
            "tick_resource_map",
        ):
            assert conn.execute("SELECT to_regclass(%s)", (f"public.{table}",)).fetchone() == (
                None,
            )
        for table, key in (
            ("master_table", "PRIMARY KEY (tick, job_id, rank_id)"),
            ("placement", "PRIMARY KEY (job_id, rank_id)"),
            ("plans", "PRIMARY KEY (tick)"),
            ("plan_rank", "PRIMARY KEY (tick, job_id, rank_id)"),
            ("job_engine_defaults", "PRIMARY KEY (model_id, engine_name)"),
        ):
            assert conn.execute(
                "SELECT pg_get_constraintdef(oid) FROM pg_constraint "
                "WHERE conrelid = %s::regclass AND contype = 'p'",
                (f"public.{table}",),
            ).fetchone() == (key,)
        assert (
            conn.execute(
                """
            SELECT column_name FROM information_schema.columns
            WHERE table_schema = 'public' AND column_name = 'plan_id'
            """
            ).fetchall()
            == []
        )
        assert conn.execute(
            """
            SELECT column_name, data_type FROM information_schema.columns
            WHERE table_schema = 'public' AND table_name = 'placement'
              AND column_name IN ('cluster_id', 'pool_id', 'node_type_id')
            ORDER BY ordinal_position
            """
        ).fetchall() == [("cluster_id", "text"), ("pool_id", "text"), ("node_type_id", "text")]
        assert not conn.execute(
            """
            SELECT column_name FROM information_schema.columns
            WHERE table_schema = 'public' AND table_name = 'placement'
              AND column_name IN ('market', 'cloud', 'region', 'zone', 'accelerator_type')
            """
        ).fetchall()
        assert conn.execute(
            """
            SELECT data_type, is_nullable, column_default FROM information_schema.columns
            WHERE table_schema = 'public' AND table_name = 'master_table'
              AND column_name = 'prediction_lineage'
            """
        ).fetchone() == ("jsonb", "NO", "'{}'::jsonb")
        assert conn.execute(
            """
            SELECT pg_get_constraintdef(oid) FROM pg_constraint
            WHERE conrelid = 'public.master_table'::regclass
              AND conname = 'master_table_prediction_lineage_check'
            """
        ).fetchone() == ("CHECK ((jsonb_typeof(prediction_lineage) = 'object'::text))",)
        assert conn.execute(
            """
            SELECT column_name FROM information_schema.columns
            WHERE table_schema = 'public' AND table_name = 'job_engine_defaults'
              AND column_name IN ('engine_name', 'engine_version')
            ORDER BY column_name
            """
        ).fetchall() == [("engine_name",), ("engine_version",)]
        assert conn.execute(
            """
            SELECT table_name, column_name, data_type FROM information_schema.columns
            WHERE table_schema = 'public'
              AND table_name IN ('job_engine_defaults', 'placement')
              AND column_name IN ('kv_cache_dtype', 'chunked_prefill_enabled')
            ORDER BY table_name, column_name
            """
        ).fetchall() == [
            ("job_engine_defaults", "chunked_prefill_enabled", "boolean"),
            ("job_engine_defaults", "kv_cache_dtype", "jsonb"),
            ("placement", "chunked_prefill_enabled", "boolean"),
            ("placement", "kv_cache_dtype", "text"),
        ]
        assert conn.execute(
            """
            SELECT table_name, column_name, data_type FROM information_schema.columns
            WHERE table_schema = 'public'
              AND table_name IN ('jobs', 'job_engine_defaults')
              AND column_name IN ('extra_args', 'misc_kubernetes_labels')
            ORDER BY table_name, column_name
            """
        ).fetchall() == [
            ("jobs", "extra_args", "ARRAY"),
            ("jobs", "misc_kubernetes_labels", "ARRAY"),
        ]
        assert (
            conn.execute(
                """
            SELECT tgname FROM pg_trigger AS t
            JOIN pg_class AS c ON c.oid = t.tgrelid
            JOIN pg_namespace AS n ON n.oid = c.relnamespace
            WHERE n.nspname = 'public' AND NOT t.tgisinternal
            """
            ).fetchall()
            == []
        )
        assert conn.execute(
            "SELECT to_regprocedure('public.reject_append_only_mutation()')"
        ).fetchone() == (None,)

        conn.execute("INSERT INTO model_architecture (model_id) VALUES ('model-1')")
        conn.execute(
            "INSERT INTO job_engine_defaults (model_id, engine_name, max_num_seq) "
            "VALUES ('model-1', 'vllm', '64'), ('model-1', 'sglang', '128')"
        )
        with pytest.raises(psycopg.errors.UniqueViolation), conn.transaction():
            conn.execute(
                "INSERT INTO job_engine_defaults (model_id, engine_name) VALUES ('model-1', 'vllm')"
            )
        with pytest.raises(psycopg.errors.NotNullViolation), conn.transaction():
            conn.execute("INSERT INTO job_engine_defaults (model_id) VALUES ('model-1')")
        conn.execute(
            "INSERT INTO jobs "
            "(job_id, kind, status, model_id, target_p99_ttft_ms, extra_args, "
            "misc_kubernetes_labels) "
            "VALUES ('job-1', 'online', 'queued', 'model-1', 100, %s, %s)",
            (["--enable-prefix-caching"], ["team=serving"]),
        )
        assert conn.execute(
            "SELECT extra_args, misc_kubernetes_labels FROM jobs WHERE job_id = 'job-1'"
        ).fetchone() == (["--enable-prefix-caching"], ["team=serving"])
        insert_plan = "INSERT INTO plans (tick, telemetry_start, telemetry_end) VALUES (%s, %s, %s)"
        conn.execute(insert_plan, (2, first.telemetry_start, first.telemetry_end))
        with pytest.raises(psycopg.errors.UniqueViolation), conn.transaction():
            conn.execute(insert_plan, (1, first.telemetry_start, first.telemetry_end))
        with pytest.raises(psycopg.errors.NotNullViolation), conn.transaction():
            conn.execute("INSERT INTO plans (tick) VALUES (3)")
        with pytest.raises(psycopg.errors.CheckViolation), conn.transaction():
            conn.execute(insert_plan, (3, first.telemetry_end, first.telemetry_end))
        conn.execute("INSERT INTO causal_mechanisms (mechanism_id) VALUES ('mechanism-1')")
        conn.execute(
            "INSERT INTO plan_rank (tick, job_id, rank_id, mechanism_id) "
            "VALUES (1, 'job-1', 'rank-1', 'mechanism-1')"
        )
        conn.execute(
            "INSERT INTO plan_rank (tick, job_id, rank_id) "
            "VALUES (1, 'job-1', 'rank-2'), (2, 'job-1', 'rank-1')"
        )
        assert conn.execute(
            "SELECT rank_id, mechanism_id FROM plan_rank WHERE tick = 1 ORDER BY rank_id"
        ).fetchall() == [("rank-1", "mechanism-1"), ("rank-2", None)]
        with pytest.raises(psycopg.errors.ForeignKeyViolation), conn.transaction():
            conn.execute(
                "INSERT INTO plan_rank (tick, job_id, rank_id) VALUES (3, 'job-1', 'rank-1')"
            )
        with pytest.raises(psycopg.errors.ForeignKeyViolation), conn.transaction():
            conn.execute(
                "INSERT INTO plan_rank (tick, job_id, rank_id, mechanism_id) "
                "VALUES (1, 'job-1', 'rank-3', 'missing-mechanism')"
            )
        with pytest.raises(psycopg.errors.UniqueViolation), conn.transaction():
            conn.execute(
                "INSERT INTO plan_rank (tick, job_id, rank_id) VALUES (1, 'job-1', 'rank-1')"
            )
        with pytest.raises(psycopg.errors.CheckViolation), conn.transaction():
            conn.execute("UPDATE jobs SET target_p99_ttft_ms = -1 WHERE job_id = 'job-1'")
        conn.execute("UPDATE jobs SET target_p99_ttft_ms = 200 WHERE job_id = 'job-1'")
        conn.execute(
            "INSERT INTO placement (job_id, rank_id, tensor_parallelism, max_num_seq, rank_traffic_share) "
            "VALUES ('job-1', 'rank-1', 2, 64, 1)"
        )
        with pytest.raises(psycopg.errors.UniqueViolation), conn.transaction():
            conn.execute(
                "INSERT INTO placement (job_id, rank_id, rank_traffic_share) VALUES ('job-1', 'rank-1', 1)"
            )
        for share in (0, -0.1, 1.1, float("nan"), float("inf")):
            with pytest.raises(psycopg.errors.CheckViolation), conn.transaction():
                conn.execute("UPDATE placement SET rank_traffic_share = %s", (share,))
        assert conn.execute(
            "UPDATE placement SET max_num_seq = 128 "
            "WHERE job_id = 'job-1' AND rank_id = 'rank-1' RETURNING max_num_seq"
        ).fetchone() == (128,)
        assert conn.execute(
            "INSERT INTO master_table "
            "(tick, job_id, rank_id, evidence_env_label, reasoning, "
            "v_predicted, y_predicted, v_observed, y_observed, mechanism_id) "
            "VALUES (1, 'job-1', 'rank-1', '{reserved,aws,region,zone,H100}', '', "
            "'{\"utilization\": 0.5}', '{\"ttft_ms\": 100}', "
            '\'{"utilization": {"values":[0.6],"timestamps":[100],"compared":true,"partial":false}}\', '
            '\'{"ttft_ms": {"values":[110],"timestamps":[100],"compared":true,"partial":false}}\', '
            "'mechanism-1') "
            "RETURNING v_predicted, y_predicted, v_observed, y_observed"
        ).fetchone() == (
            {"utilization": 0.5},
            {"ttft_ms": 100},
            {
                "utilization": {
                    "values": [0.6],
                    "timestamps": [100],
                    "compared": True,
                    "partial": False,
                }
            },
            {"ttft_ms": {"values": [110], "timestamps": [100], "compared": True, "partial": False}},
        )
        assert conn.execute(
            "INSERT INTO master_table (tick, job_id, rank_id, evidence_env_label, reasoning) "
            "VALUES (2, 'job-1', 'rank-1', '{reserved,aws,region,zone,H100}', '') "
            "RETURNING job_status, v_observed, y_observed"
        ).fetchone() == ("pending", None, None)
        assert (
            conn.execute(
                "DELETE FROM placement WHERE job_id = 'job-1' AND rank_id = 'rank-1'"
            ).rowcount
            == 1
        )
        assert conn.execute("SELECT count(*) FROM master_table").fetchone() == (2,)


def test_failed_migration_rolls_back(migration_database, tmp_path):
    (tmp_path / "20261109000001_failing.sql").write_text(
        "-- migrate:up\nCREATE TABLE migration_check (id INTEGER);\n"
        "SELECT 1 / 0;\n-- migrate:down\nDROP TABLE migration_check;\n"
    )
    result = subprocess.run(
        [
            "dbmate",
            "--migration-lock",
            "--no-dump-schema",
            "--migrations-dir",
            str(tmp_path),
            "migrate",
            "--strict",
        ],
        env={**os.environ, "DATABASE_URL": migration_database},
        check=False,
        timeout=60,
    )
    assert result.returncode != 0
    with psycopg.connect(migration_database) as conn:
        assert conn.execute("SELECT to_regclass('public.migration_check')").fetchone() == (None,)
        assert conn.execute("SELECT count(*) FROM schema_migrations").fetchone() == (0,)
