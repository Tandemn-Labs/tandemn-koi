"""Cross-tick safety at the Store / operator boundary, with real PostgreSQL intent."""

from dataclasses import replace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from resource_fixtures import observe, rank
from src.agent.planning.decision import materialize
from src.core.models import ActionType, Plan, PlanAction, RankPlanningView
from src.orchestrator.fsm_states import TickContext
from src.system.api.app import app
from src.system.infra.resource_map import ResourceMapManager
from tandemn.resourcemap.v1alpha1 import resource_map_pb2 as rm
from test_deployment_commit_smokes import pool
from test_fleet_search_smokes import fleet, inventory, menu, run, spec
from test_plan_export_smokes import publish, read_plan, runner

__all__ = ["pool", "runner"]


def setup_fleet(runner, pool, *, split=False):
    runner._pool = pool
    stub = Mock()
    runner.resource_map = ResourceMapManager(resource_map_stub=stub, pool=pool)
    with pool.connection() as conn:
        conn.execute("UPDATE jobs SET status='queued', request_arrival_rate=1, osl_token_avg=100")
        conn.execute(
            "INSERT INTO job_engine_defaults (model_id,engine_name,engine_version) VALUES ('model','vllm','0.33.0')"
        )
    world = fleet({"job": {}, "queued": {}}, inventory(("east", "west")))
    world.tick = 1
    ranks = [
        rank(
            cluster=cid,
            node="p5",
            rank_id=cid,
            rank_traffic_share=share,
            engine_name="vllm",
            engine_version="0.33.0",
            inference_framework="nvidia-dynamo",
        )
        for cid, share in ([("east", 0.3), ("west", 0.7)] if split else [("east", 1.0)])
    ]
    initial = Plan(
        1, [PlanAction("job", ActionType.PLACE, ranks), PlanAction("queued", ActionType.DEFER)]
    )
    publish(runner, world, materialize(initial, world))

    def capture(
        tick,
        *,
        east=1,
        revision=1,
        west_revision=1,
        phase=rm.WORKLOAD_PHASE_RUNNING,
        change=None,
        destination=None,
    ):
        resources = inventory(("east", "west") if east is not None else ("west",))
        for cluster in resources.cluster_resource_maps:
            cid = cluster.cluster.cluster_id
            cluster.logical_counter = east if cid == "east" else tick
            resources.vector_clock[cid] = cluster.logical_counter
            cluster.current_tick = revision if cid == "east" else west_revision
        for entry in ranks:
            if entry.placement.cluster_id == "west":
                observe(resources, "job", entry)
            elif east is not None:
                state = observe(resources, "job", entry, phase=phase)
                if change:
                    change(state)
        if destination:
            observe(resources, "job", RankPlanningView(destination))
        stub.GetCurrGlobalRM.return_value.global_resource_map = resources
        ctx = TickContext(tick)
        runner.S0(ctx)
        runner.resource_map.reconcile_job_statuses(ctx.cluster_snapshot)
        runner._update_active_health(ctx, {})
        return ctx.cluster_snapshot

    return capture


def test_keep_all_advances_the_tick_while_only_fresh_clusters_accept_work(runner, pool, tmp_path):
    capture = setup_fleet(runner, pool)
    east_path = tmp_path / "east/plan.yaml"
    original = east_path.read_bytes()
    ranks = read_plan(tmp_path, "east")["spec"]["ranks"]
    for tick in (2, 3):
        world = capture(tick, east=tick, revision=tick - 2, west_revision=tick - 1)
        assert set(world.uncertain_clusters) == {"east"}
        assert {t["cluster_id"] for t in world.resources_summary().values()} == {"west"}
        assert world.job_intents["job"].held
        if tick == 2:
            actions = [PlanAction("job", ActionType.KEEP), PlanAction("queued", ActionType.DEFER)]
            plan = materialize(Plan(tick, actions), world)
            assert plan.cluster_plans["west"]["spec"]["ranks"] == []
        else:
            with menu(world) as session, pytest.raises(ValueError, match="uncertain"):
                session.propose("queued", [spec(cluster="east")], "agent")
            agent, _, plan = run(world)
            agent.close()
            assert plan.target["queued"][0].cluster_id == "west"
        assert plan.action_for("job").type == ActionType.KEEP
        assert not plan.withheld_clusters
        assert set(publish(runner, world, plan).plan_exports) == {"east", "west"}
        assert read_plan(tmp_path, "east")["spec"] == {
            "cluster-id": "east",
            "plan-id": tick,
            "ranks": ranks,
        }
        assert read_plan(tmp_path, "west")["spec"]["plan-id"] == tick
    with pool.connection() as conn:
        assert {r["job_id"] for r in conn.execute("SELECT * FROM plan_rank WHERE tick=3")} == {
            "job",
            "queued",
        }
    # The Store, not a local YAML file or S0's newly reserved tick 4, sets the revision.
    east_path.write_bytes(original)
    stub = runner.resource_map._resource_map_stub
    runner.resource_map = ResourceMapManager(resource_map_stub=stub, pool=pool)
    fresh = capture(4, east=4, revision=3, west_revision=2)
    assert not fresh.job_intents["job"].held
    assert fresh.job_intents["queued"].held
    assert set(fresh.uncertain_clusters) == {"west"}
    assert fresh.job_intents["job"].job["status"] == "running"


def test_all_clusters_behind_republish_committed_intent_including_empty_plan(
    runner, pool, tmp_path
):
    capture = setup_fleet(runner, pool)
    (tmp_path / "east/plan.yaml").unlink()
    world = capture(2, revision=0, west_revision=0, change=lambda r: setattr(r, "max_chains", 7))
    assert set(world.uncertain_clusters) == {"east", "west"}
    assert not world.resources_summary()
    agent, _, keep = run(world)
    agent.close()
    assert keep.action_for("job").type == ActionType.KEEP
    assert keep.action_for("queued").type == ActionType.DEFER
    publish(runner, world, keep)
    east = read_plan(tmp_path, "east")["spec"]
    assert east["plan-id"] == 2 and east["ranks"][0]["max-chains"] == 1
    assert read_plan(tmp_path, "west")["spec"] == {"cluster-id": "west", "plan-id": 2, "ranks": []}
    caught_up = capture(3, east=2, revision=2, west_revision=2)
    assert not caught_up.uncertain_clusters


def test_keep_advances_a_protected_source_until_confirmed_cutover(runner, pool, tmp_path):
    capture = setup_fleet(runner, pool)
    world = capture(2, east=2)
    old = world.job_intents["job"].ranks["east"].placement
    destination = replace(old, cluster_id="west", rank_id="new")
    move = PlanAction("job", ActionType.SWAP, [RankPlanningView(destination)])
    defer = PlanAction("queued", ActionType.DEFER)
    publish(runner, world, materialize(Plan(2, [move, defer]), world))
    source_ranks = read_plan(tmp_path, "east")["spec"]["ranks"]
    assert [r["rank-id"] for r in source_ranks] == ["east"]
    # No local source file: the reported overlap must not become a second traffic target.
    (tmp_path / "east/plan.yaml").unlink()
    for tick, revision in [(3, 2), (4, 2), (5, 4), (6, 4)]:
        world = capture(
            tick, east=tick, revision=revision, west_revision=tick - 1, destination=destination
        )
        assert ("east" in world.uncertain_clusters) == (revision < tick - 1)
        keep = materialize(Plan(tick, [PlanAction("job", ActionType.KEEP), defer]), world)
        assert keep.target["job"] == (destination,)
        if tick in (4, 5):
            runner.confirm_routing("job", tick - 1, {"new": 1.0}, drained_rank_ids={"east"})
        publish(runner, world, keep)
        source = read_plan(tmp_path, "east")["spec"]
        assert source["plan-id"] == read_plan(tmp_path, "west")["spec"]["plan-id"] == tick
        assert source["ranks"] == (source_ranks if tick < 5 else [])


def test_repeated_counter_and_wrong_bounds_or_missing_pods_do_not_age_startup(runner, pool):
    capture = setup_fleet(runner, pool)
    for tick, count, edit in [
        (2, 1, None),
        (3, 1, None),
        (4, 1, None),
        (5, 2, lambda r: setattr(r, "max_chains", 2)),
        (6, 3, lambda r: r.ClearField("pod_requirements")),
        (7, 4, lambda r: setattr(r, "max_chains", 0)),
        (8, 5, None),
        (9, 6, None),
        (10, 7, None),
    ]:
        world = capture(tick, east=count, phase=rm.WORKLOAD_PHASE_STARTING, change=edit)
        view = world.job_intents["job"]
        assert view.held == (3 <= tick <= 7)
        assert bool(view.replacement_reason_by_rank) == (tick == 10)
        assert view.ranks["east"].placement.max_chains == 1


@pytest.mark.parametrize("split", [False, True])
def test_absent_cluster_replans_only_the_lost_work(runner, pool, tmp_path, split):
    capture = setup_fleet(runner, pool, split=split)
    world = capture(2, east=None)
    assert world.dead_clusters == {"east"}
    view = world.job_intents["job"]
    assert view.job["status"] == "pending"
    with pool.connection() as conn:
        assert (
            conn.execute("SELECT status FROM jobs WHERE job_id='job'").fetchone()["status"]
            == "pending"
        )
    agent, _, plan = run(world)
    agent.close()
    assert plan.action_for("job").type == (ActionType.SWAP if split else ActionType.PLACE)
    assert all(p.cluster_id == "west" for p in plan.target["job"])
    if split:
        assert view.ranks["west"].placement in plan.target["job"]
    publish(runner, world, plan)
    assert read_plan(tmp_path, "east")["spec"]["plan-id"] == 1
    assert read_plan(tmp_path, "west")["spec"]["plan-id"] == 2


def test_finish_is_authoritative_even_with_a_running_report(runner, pool, tmp_path, monkeypatch):
    capture = setup_fleet(runner, pool)
    before = capture(2)
    old_plan = materialize(
        Plan(2, [PlanAction("job", ActionType.KEEP), PlanAction("queued", ActionType.DEFER)]),
        before,
    )
    with pool.connection() as conn:
        conn.execute("UPDATE jobs SET kind='batch' WHERE job_id='queued'")
    monkeypatch.setattr(app.state, "pool", pool, raising=False)
    client = TestClient(app)
    assert client.post("/job_finish/unknown").status_code == 404
    assert client.post("/job_finish/queued").status_code == 409
    for _ in range(2):
        assert client.post("/job_finish/job").json() == {"job_id": "job", "status": "finished"}
    runner.resource_map.reconcile_job_statuses(before)
    with pytest.raises(ValueError, match="finished after S0"):
        publish(runner, before, old_plan)
    assert read_plan(tmp_path, "east")["spec"]["plan-id"] == 1
    after = capture(3, east=2)
    assert after.job_intents["job"].job["status"] == "finished"
    assert after.resources_summary() == before.resources_summary()
    assert "job" not in after.get_canonical_job_states()
    plan = materialize(Plan(3, [PlanAction("queued", ActionType.DEFER)]), after)
    publish(runner, after, plan)
    assert read_plan(tmp_path, "east")["spec"]["ranks"] == []
