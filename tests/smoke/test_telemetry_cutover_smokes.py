"""Run a planner tick against local PostgreSQL, TDCP gRPC, and Prometheus."""

import os
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock
from urllib.request import urlopen

import grpc
import psycopg
import pytest
from resource_fixtures import observe, rank, resource_map
from src.orchestrator import fsm_states, runner
from tandemn.resourcemap.v1alpha1 import (
    resource_map_pb2,
    resource_map_service_pb2,
    resource_map_service_pb2_grpc,
)
from test_migration_smokes import migration_database

__all__ = ["migration_database"]

PROMETHEUS_IMAGE = os.getenv("KOI_TEST_PROMETHEUS_IMAGE")


@pytest.fixture
def prometheus():
    if not PROMETHEUS_IMAGE:
        pytest.skip("Set KOI_TEST_PROMETHEUS_IMAGE to test the live HTTP query path")
    start = datetime.now(UTC).replace(microsecond=0) - timedelta(minutes=2)
    end = start + timedelta(minutes=1)
    metrics = [
        (
            'vllm:generation_tokens_total{tandemn_cluster_id="west",tandemn_job_id="job",tandemn_rank_id="shared"}',
            0,
        ),
        (
            'vllm:num_requests_waiting{tandemn_cluster_id="west",tandemn_job_id="job",tandemn_rank_id="shared"}',
            3,
        ),
        (
            'DCGM_FI_PROF_SM_ACTIVE{tandemn_cluster_id="west",tandemn_job_id="job",tandemn_rank_id="shared"}',
            0.5,
        ),
        (
            'sglang:gen_throughput{tandemn_cluster_id="east",tandemn_job_id="job",tandemn_rank_id="sgl"}',
            12,
        ),
        (
            'sglang:gen_throughput{tandemn_cluster_id="west",tandemn_job_id="job",tandemn_rank_id="sgl"}',
            900,
        ),
        (
            'sglang:gen_throughput{tandemn_cluster_id="east",tandemn_job_id="other",tandemn_rank_id="shared"}',
            7,
        ),
        (
            'sglang:gen_throughput{tandemn_cluster_id="east",tandemn_job_id="job",tandemn_rank_id="pending"}',
            900,
        ),
        ('sglang:gen_throughput{cluster_id="east",job_id="job",rank_id="sgl"}', 900),
    ]
    with tempfile.TemporaryDirectory(prefix="koi-cutover-", dir="/tmp/opencode") as directory:
        samples = [
            f"{series} {value} {metric_time}"
            for series, value in metrics
            for metric_time in range(int(start.timestamp()) - 60, int(end.timestamp()) + 1, 10)
        ]
        Path(directory, "samples.om").write_text("\n".join([*samples, "# EOF", ""]))
        docker = [
            "docker",
            "run",
            "--rm",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--volume",
            f"{directory}:/fixture",
        ]
        subprocess.run(
            [
                *docker,
                "--entrypoint",
                "/bin/promtool",
                PROMETHEUS_IMAGE,
                "tsdb",
                "create-blocks-from",
                "openmetrics",
                "/fixture/samples.om",
                "/fixture",
            ],
            check=True,
            capture_output=True,
            timeout=30,
        )
        container = subprocess.check_output(
            [
                *docker,
                "-d",
                "-p",
                "127.0.0.1::9090",
                PROMETHEUS_IMAGE,
                "--config.file=/etc/prometheus/prometheus.yml",
                "--storage.tsdb.path=/fixture",
            ],
            text=True,
            timeout=30,
        ).strip()
        try:
            host = subprocess.check_output(
                ["docker", "port", container, "9090/tcp"], text=True, timeout=10
            ).strip()
            url = f"http://{host}"
            deadline = time.monotonic() + 10
            while True:
                try:
                    with urlopen(f"{url}/-/ready", timeout=1):
                        break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(0.05)
            yield url, start, end
        finally:
            subprocess.run(
                ["docker", "stop", container], check=True, capture_output=True, timeout=15
            )


def test_cutover_uses_saved_window_and_observed_ranks(
    migration_database,
    prometheus,
    monkeypatch,
    tmp_path,
):
    url, start, end = prometheus
    rm = resource_map(clusters=("west", "east"))
    for job, cluster, rank_id, engine, phase in (
        ("job", "west", "shared", "vllm", resource_map_pb2.WORKLOAD_PHASE_RUNNING),
        ("job", "east", "sgl", "sglang", resource_map_pb2.WORKLOAD_PHASE_RUNNING),
        ("job", "east", "missing", "sglang", resource_map_pb2.WORKLOAD_PHASE_RUNNING),
        ("job", "east", "failed", "sglang", resource_map_pb2.WORKLOAD_PHASE_FAILED),
        ("other", "east", "shared", "sglang", resource_map_pb2.WORKLOAD_PHASE_RUNNING),
    ):
        kind = "batch" if job == "other" else "online"
        observe(
            rm, job, rank(cluster=cluster, rank_id=rank_id), phase=phase, kind=kind
        ).runtime.engine = engine
    with psycopg.connect(migration_database) as conn:
        migration = Path("db/migrations/20261109000000_initial_schema.sql").read_text()
        conn.execute(migration.split("-- migrate:down")[0])
        conn.execute("INSERT INTO model_architecture (model_id) VALUES ('model')")
        conn.execute(
            "INSERT INTO jobs (job_id, kind, status, model_id) VALUES "
            "('job', 'online', 'running', 'model'), ('other', 'batch', 'running', 'model')"
        )
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO placement (job_id, rank_id, cluster_id, pool_id, node_type_id, "
                "tensor_parallelism, pipeline_parallelism, max_chains, min_chains, rank_traffic_share) "
                "VALUES (%s, %s, %s, 'default', 'gpu', 1, 1, 1, 1, %s)",
                [
                    (
                        job.job_id,
                        rank_state.rank_id,
                        c.cluster.cluster_id,
                        0.25 if job.job_id == "job" else 1,
                    )
                    for c in rm.cluster_resource_maps
                    for job in c.jobs
                    for rank_state in job.ranks
                ],
            )
        conn.execute(
            "INSERT INTO plans (tick, telemetry_start, telemetry_end) VALUES (1, %s, %s)",
            (start, end),
        )
        placements = conn.execute("SELECT * FROM placement ORDER BY job_id, rank_id").fetchall()

    response = resource_map_service_pb2.GetCurrGlobalRMResponse(global_resource_map=rm)
    servicer = resource_map_service_pb2_grpc.ResourceMapServiceServicer()
    servicer.GetCurrGlobalRM = Mock(return_value=response)
    monkeypatch.setenv("DATABASE_URL", migration_database)
    monkeypatch.delenv("KOI_PROMETHEUS_BEARER_TOKEN", raising=False)
    monkeypatch.setattr(fsm_states, "_DEFAULT_RUNNER", None)
    monkeypatch.setattr(runner, "init_surrogate_stack", Mock())
    monkeypatch.setattr(
        runner, "KoiAgentHarness", Mock(return_value=Mock(run_agent_loop=Mock(return_value=None)))
    )
    contexts = []

    def run_tick(tick):
        ctx = fsm_states.run_tick(tick)
        contexts.append(ctx)
        return ctx

    with ThreadPoolExecutor(max_workers=1) as workers:
        server = grpc.server(workers)
        resource_map_service_pb2_grpc.add_ResourceMapServiceServicer_to_server(servicer, server)
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        try:
            code = runner.main(
                [
                    "--tick",
                    "1",
                    "--tick-interval-sec",
                    "1",
                    "--api-key",
                    "local",
                    "--prometheus-url",
                    url,
                    "--resource-map-address",
                    f"127.0.0.1:{port}",
                    "--openai-model",
                    "gpt-5.5",
                    "--log-dir",
                    str(tmp_path),
                ],
                run_tick_fn=run_tick,
            )
        finally:
            server.stop(0).wait(5)

    ctx = contexts[0]
    assert code == 0, ctx.error
    assert ctx.state_history[-1] is fsm_states.FSMState.S7_EXIT_TICK
    servicer.GetCurrGlobalRM.assert_called_once()
    assert (ctx.telemetry_start, ctx.telemetry_end) == (start, end)
    assert ctx.telemetry_diagnostics["missing_ranks"] == [{"job_id": "job", "rank_id": "missing"}]
    assert ("job", "failed") not in ctx.telemetry
    rows = {(row.job_id, row.rank_id): row for row in ctx.evidence_rows}
    assert set(rows) == {
        ("job", "shared"),
        ("job", "sgl"),
        ("job", "missing"),
        ("job", "failed"),
        ("other", "shared"),
    }
    assert rows["job", "shared"].y_observed_mean == {"throughput_token_per_sec": 0.0}
    assert rows["job", "shared"].v_observed["sm_utilization"].values == [0.5] * 6
    assert rows["job", "sgl"].y_observed_mean == {"throughput_token_per_sec": 12.0}
    assert ctx.telemetry["job", "sgl"].timestamps["throughput_token_per_sec"].tolist() == [
        start.timestamp() + offset for offset in range(10, 61, 10)
    ]
    assert rows["other", "shared"].y_observed_mean == {"throughput_token_per_sec": 7.0}
    assert all(not row.y_predicted and not row.residuals_per_y for row in rows.values())
    assert all(not row.icp_result_per_edge for row in rows.values())
    assert ctx.active_health["job"]["observed"]["throughput_token_per_sec"] is None
    with psycopg.connect(migration_database) as conn:
        assert conn.execute(
            "SELECT rank_status, job_status, v_observed, y_observed, rank_beta, rank_dro, j_realized "
            "FROM master_table WHERE job_id = 'job' AND rank_id = 'failed'"
        ).fetchone() == ("failed", "running", None, None, None, None, None)
        assert (
            conn.execute(
                "SELECT j_realized FROM master_table WHERE job_id = 'job' AND rank_id = 'shared'"
            ).fetchone()[0]
            == rows["job", "shared"].j_realized
            < 0
        )
        assert conn.execute("SELECT count(*) FROM master_table").fetchone() == (5,)
        assert (
            conn.execute("SELECT * FROM placement ORDER BY job_id, rank_id").fetchall()
            == placements
        )
        assert conn.execute("SELECT status FROM jobs WHERE job_id = 'job'").fetchone() == (
            "running",
        )
        assert conn.execute("SELECT telemetry_start, telemetry_end FROM plans").fetchone() == (
            start,
            end,
        )
        assert conn.execute("SELECT * FROM plan_rank").fetchall() == []
