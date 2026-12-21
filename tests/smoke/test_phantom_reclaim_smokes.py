"""Sparse or idle telemetry never releases the RM's maximum commitment."""

import pytest
from resource_fixtures import observe, rank, resource_map, snapshot
from src.core.models import target_key
from src.system.infra.resource_map import ResourceMapManager
from tandemn.resourcemap.v1alpha1 import resource_map_pb2


@pytest.mark.parametrize(
    "chains,bound,phase",
    [
        (0, 0, resource_map_pb2.WORKLOAD_PHASE_UNBOUND),
        (1, 0, resource_map_pb2.WORKLOAD_PHASE_STARTING),
        (1, 1, resource_map_pb2.WORKLOAD_PHASE_RUNNING),
        (3, 2, resource_map_pb2.WORKLOAD_PHASE_RUNNING),
    ],
)
@pytest.mark.parametrize("health", [{}, {"avg_util": 0.0}, {"telemetry_complete": False}])
def test_maximum_commitment_survives_missing_or_idle_telemetry(chains, bound, phase, health):
    rm = resource_map(width=8, count=2)
    proposed = rank(tp=2, maximum=5, rank_id="reserved")
    observe(rm, "busy", proposed, chains=chains, bound=bound, phase=phase)
    captured = snapshot({"busy": {"health": health}}, rm=rm)
    manager = ResourceMapManager()
    key = target_key(proposed.placement)
    before = captured.resource_map.SerializeToString()

    assert manager.simulate_plan_resources({}, captured).remaining[key] == [0, 6]
    assert manager.simulate_job_finish("busy", captured).remaining[key] == [8, 8]
    assert captured.resource_map.SerializeToString() == before
