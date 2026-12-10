import os
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.parse import urlsplit
from uuid import uuid4

import psycopg
import pytest
from db.postgres import postgres_pool
from psycopg import sql
from psycopg.conninfo import make_conninfo
from psycopg.types.json import Jsonb
from resource_fixtures import observe, rank, resource_map
from src.agent.tools import agent_tools
from src.core.models import ActionType, Plan, PlanAction
from src.infra.resource_map import ResourceMapManager
from src.orchestrator.fsm_states import FSMState, TickContext, TickRunner
from tdcp import resource_map_service_pb2

pytestmark = pytest.mark.skipif(
    not os.environ.get("TEST_DATABASE_URL"), reason="Requires local PostgreSQL"
)


@pytest.fixture
def pool():
    url = os.environ["TEST_DATABASE_URL"]
    assert urlsplit(url).hostname in {"localhost", "127.0.0.1", "::1"}
    schema = "deployment_commit_" + uuid4().hex
    with psycopg.connect(url, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        try:
            with postgres_pool(make_conninfo(url, options=f"-csearch_path={schema}")) as pool:
                migration = Path("db/migrations/20261109000000_initial_schema.sql").read_text()
                with pool.connection() as conn:
                    conn.execute(migration.split("-- migrate:down")[0])
                    conn.execute(
                        "INSERT INTO model_architecture (model_id, weight_dtype) VALUES ('model', 'float16')"
                    )
                    conn.execute(
                        "INSERT INTO job_engine_defaults (model_id, engine_name, max_num_seq) VALUES ('model', 'vllm', %s)",
                        (Jsonb([{"gpu_type": "H100", "value": 128}]),),
                    )
                    conn.execute(
                        "INSERT INTO jobs (job_id, kind, status, model_id, scheduling_policy, router_policy) "
                        "VALUES ('job', 'online', 'running', 'model', 'fcfs', 'kv_aware'), "
                        "('other', 'online', 'running', 'model', 'fcfs', 'kv_aware')"
                    )
                yield pool
        finally:
            admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


def runner_for(pool, executor=None):
    runner = TickRunner.__new__(TickRunner)
    runner._pool = pool
    runner.executor = executor or Mock(send_to_executor=Mock(return_value=[{"status": "created"}]))
    runner._deployment_ledger = {}
    runner._prediction_ledger = {}
    runner._record_deployment_requests = Mock(return_value=[])
    runner._record_deployment_acks = Mock()
    runner._count_plan_swaps = Mock(return_value=0)
    runner._active_job_count = Mock(return_value=1)
    runner.trace = None
    return runner


def placements(pool):
    with pool.connection() as conn:
        return conn.execute("SELECT * FROM placement ORDER BY job_id, rank_id").fetchall()


def test_evaluate_commit_reload_preserves_shares_and_resolved_settings(pool):
    rm = resource_map()
    stub = Mock()
    stub.GetCurrGlobalRM.return_value = resource_map_service_pb2.GetCurrGlobalRMResponse(
        global_resource_map=rm
    )
    manager = ResourceMapManager(pool=pool, resource_map_stub=stub)
    manager.snapshot_resource_map(1)
    snapshot = manager.snapshot_resource_state(1)
    action = PlanAction(
        "job",
        ActionType.SWAP,
        [
            rank(rank_id="first", rank_traffic_share=0.4, max_num_seq=17),
            rank(rank_id="second", tp=2, rank_traffic_share=0.6),
        ],
    )
    plan = Plan(1, [action, PlanAction("other", ActionType.KEEP)])
    with (
        patch.multiple(agent_tools._CTX, cluster_snapshot=snapshot),
        patch.object(
            agent_tools,
            "_predict_outcome_core",
            return_value={"y_hat": {"throughput_token_per_sec": 100}},
        ),
    ):
        agent_tools._materialize_action_placements(action, snapshot)
        agent_tools._assign_deployment_rank_ids(action, snapshot)
        agent_tools.stamp_plan_predictions(plan, snapshot)
    evaluated = deepcopy(plan)
    runner = runner_for(pool)
    assert runner.S6(TickContext(tick=1, validated_plan=plan)) == FSMState.S7_EXIT_TICK
    assert plan == evaluated
    assert [row["rank_traffic_share"] for row in placements(pool)] == [
        rank.placement.rank_traffic_share
        for rank in sorted(action.ladder, key=lambda rank: rank.placement.rank_id)
    ]
    for proposed in action.ladder:
        observe(rm, "job", proposed)
    stub.GetCurrGlobalRM.return_value.global_resource_map.CopyFrom(rm)
    manager.snapshot_resource_map(2)
    reloaded = manager.snapshot_resource_state(2)
    for proposed in action.ladder:
        loaded = reloaded.get_job_detail("job").ranks[proposed.placement.rank_id]
        assert loaded.placement == proposed.placement
        payload = agent_tools._rank_prediction_payload(loaded, job_id="job", snapshot=reloaded)
        assert payload["job_config"] == proposed.planning.prediction_lineage["x_features"]
        assert payload["job_config"]["weight_dtype"] == "float16"
        assert payload["job_config"]["scheduling_policy"] == "fcfs"
        assert payload["job_config"]["router_policy"] == "kv_aware"
    columns = placements(pool)[0]
    source_fields = {
        "weight_dtype",
        "weight_quantization_method",
        "weight_quantization_bits",
        "scheduling_policy",
        "router_policy",
    }
    assert not source_fields & columns.keys()


def test_current_placement_replacement_keep_and_terminate(pool):
    runner = runner_for(pool)
    first = Plan(
        1, [PlanAction(jid, ActionType.PLACE, [rank(rank_id="old")]) for jid in ("job", "other")]
    )
    runner.S6(TickContext(tick=1, validated_plan=first))
    replacement = Plan(
        2,
        [
            PlanAction("job", ActionType.SWAP, [rank(rank_id="new", max_num_seq=17)]),
            PlanAction("other", ActionType.KEEP),
        ],
    )
    runner.S6(TickContext(tick=2, validated_plan=replacement))
    assert [(row["job_id"], row["rank_id"]) for row in placements(pool)] == [
        ("job", "new"),
        ("other", "old"),
    ]
    terminate = Plan(3, [PlanAction("job", ActionType.TERMINATE)])
    runner.S6(TickContext(tick=3, validated_plan=terminate))
    assert [(row["job_id"], row["rank_id"]) for row in placements(pool)] == [("other", "old")]


@pytest.mark.parametrize("failure", ["database", "transport", "rejected"])
def test_failed_commit_rolls_back_placements_and_does_not_cache_predictions(pool, failure):
    runner = runner_for(pool)
    initial = Plan(1, [PlanAction("job", ActionType.PLACE, [rank(rank_id="old")])])
    runner.S6(TickContext(tick=1, validated_plan=initial))
    before = placements(pool)
    ledger = deepcopy(runner._prediction_ledger)
    proposed = rank(rank_id="new")
    if failure == "database":
        proposed.placement = replace(proposed.placement, rank_traffic_share=None)
    elif failure == "transport":
        runner.executor.send_to_executor.side_effect = RuntimeError("submission failed")
    else:
        runner.executor.send_to_executor.return_value = [{"status": "rejected"}]
    with pytest.raises((RuntimeError, psycopg.errors.NotNullViolation)):
        replacement = Plan(2, [PlanAction("job", ActionType.SWAP, [proposed])])
        runner.S6(TickContext(tick=2, validated_plan=replacement))
    assert placements(pool) == before
    assert runner._prediction_ledger == ledger
