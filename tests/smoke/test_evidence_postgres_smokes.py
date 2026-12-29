"""Exercise the master_table write and read contracts against PostgreSQL."""

import os
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from psycopg.errors import CheckViolation, UniqueViolation
from src.agent.bootstrap.initialization import init_causal_graph
from src.agent.core.evidence_service import EvidenceService
from src.agent.cost.dro import DRO
from src.agent.learning.regret import RegretCalculator
from src.agent.learning.slow_loop import SlowLoop, SlowState
from src.agent.prediction.calibration import build_prediction_context, calibrate_prediction
from src.agent.validation.cusum import Cusum, CusumResult
from src.agent.validation.icp import ICP, ICPResult
from src.agent.validation.quadrants import Quadrant
from src.core.models import Edge, EvidenceMetric, EvidenceRow, Plan
from src.orchestrator.fsm_states import FSMState, TickContext, TickRunner
from src.orchestrator.runner import next_tick
from src.system.api.app import app
from src.system.db.postgres import postgres_pool
from test_migration_smokes import migration_database

__all__ = ["migration_database"]

pytestmark = pytest.mark.skipif(not os.getenv("TEST_DATABASE_URL"), reason="Needs local PostgreSQL")

ENV = ("reserved", "aws", "east", "east-a", "H100")
OTHER_ENV = ("spot", "aws", "west", "west-a", "H100")
METRIC = "throughput_token_per_sec"
EDGE = Edge("sm->throughput", "sm", METRIC, "V", "Y")


@pytest.fixture
def pool(migration_database):
    with postgres_pool(migration_database) as pool:
        with pool.connection() as conn:
            migration = Path("db/migrations/20261109000000_initial_schema.sql").read_text()
            conn.execute(migration.split("-- migrate:down")[0])
            conn.execute("INSERT INTO model_architecture (model_id) VALUES ('model')")
            conn.execute(
                "INSERT INTO jobs (job_id, kind, status, model_id) VALUES "
                "('job', 'online', 'running', 'model'), ('other', 'batch', 'running', 'model')"
            )
            conn.execute(
                "INSERT INTO plans (tick, telemetry_start, telemetry_end) "
                "SELECT n, now() - interval '5 minutes', now() FROM generate_series(1, 5) AS n"
            )
        yield pool


def test_job_detail_and_history_after_rank_move(pool, monkeypatch):
    with pool.connection() as conn, conn.transaction():
        conn.execute(
            "UPDATE jobs SET is_session_affinity = false, multi_turn_ratio = 0, "
            "extra_args = ARRAY['--custom-option'], misc_kubernetes_labels = ARRAY['team=research'] "
            "WHERE job_id = 'job'"
        )
        conn.execute(
            """
            INSERT INTO placement (job_id, rank_id, cluster_id, pool_id, node_type_id,
                                   tensor_parallelism, pipeline_parallelism,
                                   min_chains, max_chains, rank_traffic_share, max_model_len)
            VALUES ('job', 'A', 'east', 'default', 'gpu', 1, 1, 1, 1, 1, 4096),
                   ('job', 'B', 'west', 'default', 'gpu', 1, 1, 1, 1, 1, 8192)
            """
        )
        conn.execute("INSERT INTO plan_rank (tick, job_id, rank_id) VALUES (1, 'job', 'A')")
        conn.execute("UPDATE plans SET status = 'committed' WHERE tick = 1")

    observed = EvidenceRow(
        2,
        "job",
        "A",
        ENV,
        "running",
        "running",
        v_predicted={"kv_cache_util": 0.5},
        y_observed={METRIC: EvidenceMetric([90], [10])},
    )
    EvidenceService(pool).write_tick([observed, replace(observed, job_id="other")])
    monkeypatch.setattr(app.state, "pool", pool, raising=False)
    client = TestClient(app)
    assert client.get("/jobs").json() == {"jobs": [{"job_id": "job"}, {"job_id": "other"}]}
    detail = client.get("/job/job").json()
    assert detail["spec"]["job_intent"] == {"is_session_affinity": False, "multi_turn_ratio": 0}
    assert detail["spec"]["kubernetes_labels"] == {"team": "research"}
    assert detail["spec"]["engine_config"] == {"extra_args": ["--custom-option"]}
    (rank,) = detail["placements"]
    assert rank["rank_id"] == "A"
    assert rank["max_model_len"] == 4096
    assert "v_predicted" not in rank
    assert detail["latest_evidence"] == {
        "A": {"tick": 2, "x_snapshot": {}, "v_predicted": {"kv_cache_util": 0.5}}
    }
    assert client.get("/job/job/plans/2").status_code == 404

    with pool.connection() as conn, conn.transaction():
        conn.execute("INSERT INTO plan_rank (tick, job_id, rank_id) VALUES (2, 'job', 'B')")
        conn.execute(
            "UPDATE plans SET status = 'committed', tick_rationale = 'Move west' WHERE tick = 2"
        )

    detail = client.get("/job/job").json()
    (rank,) = detail["placements"]
    assert (rank["rank_id"], rank["cluster_id"]) == ("B", "west")
    assert detail["latest_evidence"] == {}
    history = client.get("/job/job/plans/2").json()
    assert history["planned_rank_ids"] == ["B"]
    assert history["tick_rationale"] == "Move west"
    (evidence,) = history["evidence"]
    assert (evidence["tick"], evidence["job_id"], evidence["rank_id"]) == (2, "job", "A")
    assert evidence["y_observed"][METRIC]["values"] == [90]
    assert "rank_rationale" not in evidence

    with pool.connection() as conn:
        conn.execute("UPDATE plans SET status = 'committed' WHERE tick = 3")
    assert client.get("/job/job").json()["placements"] == []


def test_read_filters_and_duplicate_batch_rollback(pool):
    store = EvidenceService(pool)
    online = EvidenceRow(
        1,
        "job",
        "rank",
        ENV,
        "running",
        "running",
        x_snapshot={"workload_type": "online"},
        v_predicted={"sm": [1, 2]},
        v_observed={"sm": EvidenceMetric([2, 4], [10, 20], compared=True)},
        y_predicted={METRIC: 100},
        y_observed={METRIC: EvidenceMetric([70, 80, 90], [10, 20, 30], compared=True)},
        mechanism_ids=["m", "unset", "also"],
        cusum_per_mechanism={"m": (CusumResult.MATCHED, CusumResult.DIVERGED)},
        q_label_per_mechanism={"m": Quadrant.Q4, "unset": None, "also": Quadrant.Q1},
        icp_result_per_edge={EDGE.edge_id: ICPResult.UNDECIDED},
    )
    batch = replace(
        online,
        tick=2,
        job_id="other",
        evidence_env_label=OTHER_ENV,
        x_snapshot={"workload_type": "batch"},
    )
    skipped = replace(
        online,
        tick=3,
        y_observed={METRIC: EvidenceMetric([0], [30])},
        v_observed={},
        q_label_per_mechanism={},
        cusum_per_mechanism={},
        icp_result_per_edge={},
        mechanism_ids=[],
    )
    failed = EvidenceRow(4, "job", "rank", ENV, "failed", "failed")
    for row in (online, batch, skipped, failed):
        store.write_tick([row])

    with pytest.raises(UniqueViolation):
        store.write_tick([replace(failed, rank_id="would_be_new"), failed])

    store = EvidenceService(pool)
    assert store.current_tick() == 5  # A tick need not have a rank report.
    history = store.get_rows_for_job("job")
    assert [row.key for row in history] == [online.key, skipped.key, failed.key]
    assert history[-1].rank_status == "failed"
    assert history[0].cusum_per_mechanism == online.cusum_per_mechanism
    assert history[0].icp_result_per_edge == online.icp_result_per_edge
    assert history[0].y_observed == online.y_observed
    assert history[1].y_observed_mean == {METRIC: 0}
    assert not history[1].residuals_per_y
    assert [row.key for row in store.get_rows_for_job("job", limit=1, measured_only=True)] == [
        skipped.key
    ]
    assert [row.key for row in store.get_recent_outcome_rows(1)] == [skipped.key]
    assert [
        row.key for row in store.retrieve_similar_rows({"workload_type": "BATCH"}, top_k=1)
    ] == [batch.key]
    assert store.count_mechanism_failures("m", ENV, after_tick=0) == 1
    assert store.count_mechanism_failures("m", ENV, after_tick=1) == 0
    assert store.envs_for_edge(EDGE.edge_id) == {ENV, OTHER_ENV}
    assert {(row.key, mid, q) for row, mid, q in store.iter_decided_per_mechanism(1, tick=1)} == {
        (online.key, "m", Quadrant.Q4),
        (online.key, "also", Quadrant.Q1),
    }
    detail = ICP().compute_icp_details_per_edge(EDGE, store, before_tick=2)
    assert detail["source_row_count"] == 1
    assert detail["environments"][0]["sample_count"] == 3
    assert detail["environments"][0]["residual_mean"] == -20
    np.testing.assert_array_equal(store.get_residual_history_per_v("sm", 4, tick=5), [1, 2, 1, 2])

    cutoff = history[1].evidence_available_timestamp_utc
    assert [row.key for row in store.get_rows_available_before(cutoff, limit=1)] == [batch.key]
    assert [
        row.key for row in store.get_rows_available_before(datetime.now(UTC).timestamp(), limit=1)
    ] == [skipped.key]


def test_prediction_reader_uses_saved_lineage_even_when_s2_did_not_compare(pool):
    store = EvidenceService(pool)
    config = {
        "model_id": "model",
        "gpu_type": "H100",
        "weight_dtype": "bf16",
        "engine_name": "vllm",
        "engine_version": "0.22.0",
        "dp": 1,
    }
    features = {"type": "online"}
    context = build_prediction_context(config, features, scenario="peak")
    for tick in range(1, 6):
        store.write_tick(
            [
                EvidenceRow(
                    tick,
                    "job",
                    "rank",
                    ENV,
                    "running",
                    "running",
                    y_observed={METRIC: EvidenceMetric([120], [tick])},
                    y_predicted={METRIC: 100},
                    prediction_lineage={
                        "schema_version": 3,
                        "composite_version": "test-v1",
                        "deployment_id": f"deploy-{tick}",
                        "context": context,
                        "pre_calibration": {"y_hat": {METRIC: 100}, "v_hat": {}},
                    },
                )
            ]
        )

    # The reader is strictly as-of. A coarse local clock can still equal the
    # fifth transaction timestamp, leaving only four independent deployments.
    latest = store.get_rows_for_job("job", limit=1)[0].evidence_available_timestamp_utc
    result = calibrate_prediction(
        {METRIC: 100.0},
        {},
        config,
        features,
        EvidenceService(pool),
        "test-v1",
        scenario="peak",
        as_of_timestamp_utc=latest + 1e-6,
    )
    assert result.status == "learned"
    assert result.y_hat[METRIC] > 100.0


def _learning_runner(pool):
    _, registry, confidence = init_causal_graph(pool)
    store = EvidenceService(pool)
    dro = DRO(residual_capacity=3)
    cusum = Cusum()
    loop = SlowLoop(store, dro, RegretCalculator(), [METRIC], {METRIC: 100.0}, cusum, ["sm"])
    return TickRunner(
        evidence_store=store,
        telemetry=Mock(),
        cusum=cusum,
        icp=ICP(),
        quadrant_validator=Mock(),
        confidence_service=confidence,
        slow_loop=loop,
        dro=dro,
        mechanism_registry=registry,
        resource_map=Mock(),
        agent=Mock(),
        plan_validator=Mock(),
        pool=pool,
    )


def test_restart_skips_failed_s3_and_restores_last_completed_fit(pool):
    runner = _learning_runner(pool)
    runner.restore_learning()
    assert runner.slow_loop.state.tick == 0
    assert runner.slow_loop.state.cusum_params_v == {}
    mechanism = next(iter(runner.mechanism_registry.mechanism_table.values()))
    mid, edge = mechanism.mechanism_id, mechanism.edge_ids[0]
    store = runner.evidence_store
    with pool.connection() as conn:
        conn.execute("ALTER TABLE slow_state_fleet ADD CHECK (tick NOT IN (99, 142, 200))")
        conn.execute(
            "INSERT INTO plans (tick, telemetry_start, telemetry_end) "
            "SELECT n, now() - interval '1 minute', now() "
            "FROM unnest(ARRAY[98, 99, 100, 142, 143, 200]) AS n"
        )

    def observe(tick, *errors):
        rows = [
            EvidenceRow(
                tick,
                "job",
                f"rank-{index}",
                ENV,
                "running",
                "running",
                q_label_per_mechanism={mid: Quadrant.Q1},
                mechanism_ids=[mid],
                v_observed={"sm": EvidenceMetric([error, error + 2], [10, 20], compared=True)},
                v_predicted={"sm": 0},
                y_observed={METRIC: EvidenceMetric([100 + error], [20], compared=True)},
                y_predicted={METRIC: 100},
                prediction_lineage={"decision_dro_band": {METRIC: {"lower": 99, "upper": 101}}},
            )
            for index, error in enumerate(errors)
        ]
        store.write_tick(rows)
        return TickContext(tick, evidence_rows=rows)

    runner.S3(observe(98, 2, 3))
    with pytest.raises(CheckViolation):
        runner.S3(observe(99, 80))
    runner.S3(observe(100, 4, 5))
    fitted = runner.slow_loop.state
    expected_v = runner.cusum.cusum_params_per_v("sm", np.array([2, 4, 3, 5, 80, 82, 4, 6, 5, 7]))
    expected_y = runner.cusum.cusum_params_per_v(METRIC, np.array([3, 4, 5]))
    assert fitted.cusum_params_v["sm"] == expected_v
    assert fitted.cusum_params_y[METRIC] == expected_y
    before = runner.confidence_service.get_mechanism_alpha_beta(mid)
    before_edge = runner.confidence_service.get_edge_alpha_beta(edge)
    failed = observe(142, 300)
    with pytest.raises(CheckViolation):
        runner.S3(failed)
    assert failed.new_slow_state is None
    assert runner.slow_loop.state is fitted
    assert runner.dro.epsilon == fitted.epsilon_dro
    np.testing.assert_array_equal(runner.dro.get_residual_history(METRIC), [3, 4, 5])
    assert runner.confidence_service.get_mechanism_alpha_beta(mid) == before
    assert runner.confidence_service.get_edge_alpha_beta(edge) == before_edge
    assert store.get_fleet_settings(142) is None
    _, _, reloaded_confidence = init_causal_graph(pool)
    assert reloaded_confidence.get_mechanism_alpha_beta(mid) == before
    assert reloaded_confidence.get_edge_alpha_beta(edge) == before_edge

    completed = observe(143, 12)
    runner.S3(completed)
    runner.agent.run_agent_loop.side_effect = RuntimeError("planning failed after S3")
    with pytest.raises(RuntimeError, match="planning failed"):
        runner.S4(completed)
    with pytest.raises(CheckViolation):
        runner.S3(observe(200, 900))  # This scheduled fit must not survive.

    restarted = _learning_runner(pool)
    restarted.restore_learning()
    restored = restarted.slow_loop.state
    assert next_tick(pool, None) == 201
    assert store.last_fit_tick(100) == 100
    assert restored.tick == 143
    assert restored.z_star_t == completed.new_slow_state.z_star_t
    assert restored.lambda_swit == completed.new_slow_state.lambda_swit
    assert restored.B_t == completed.new_slow_state.B_t
    assert restored.beta_t == completed.new_slow_state.beta_t
    assert restored.epsilon_dro == completed.new_slow_state.epsilon_dro == restarted.dro.epsilon
    assert restored.cusum_params_v == fitted.cusum_params_v
    assert restored.cusum_params_y == fitted.cusum_params_y
    np.testing.assert_array_equal(restarted.dro.get_residual_history(METRIC), [4, 5, 12])
    assert restarted.confidence_service.get_mechanism_visit_count(mid) == 5
    assert len(store.get_rows_in_window((142, 142))) == 1
    restarted.telemetry.collect_telemetry.assert_not_called()


def test_planning_reads_exact_settings_even_for_an_empty_evidence_tick(pool):
    runner = _learning_runner(pool)
    ctx = TickContext(1)
    assert runner.S3(ctx) is FSMState.S4_AGENTIC_PLAN
    with pool.connection() as conn:
        runner.evidence_store.save_fleet_settings(
            conn, SlowState(tick=2, B_t=2, epsilon_dro=0.37, z_star_t={METRIC: 123})
        )
    runner.slow_loop.state.B_t = 99
    runner.slow_loop.state.epsilon_dro = 0.01
    runner.agent.run_agent_loop.return_value = Plan(2, [])
    ctx = TickContext(2, new_slow_state=SlowState(tick=2, B_t=99, epsilon_dro=0.01))
    assert runner.S4(ctx) is FSMState.S5_VALIDATE_PLAN
    used = runner.agent.run_agent_loop.call_args.kwargs["slow_state"]
    assert (used.tick, used.B_t, used.epsilon_dro, used.z_star_t) == (2, 2, 0.37, {METRIC: 123})
    assert runner.S5(ctx) is FSMState.S6_DEPLOY
    assert runner.plan_validator.val_plan.call_args.kwargs["slow_state"] == used
    for state in (runner.S4, runner.S5):
        with pytest.raises(RuntimeError, match="Missing fleet settings for tick 3"):
            state(TickContext(3))
