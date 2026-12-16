"""Sparse or idle telemetry never releases the RM's maximum commitment."""

import pytest
from resource_fixtures import observe, rank, resource_map, snapshot
from src.core.models import target_key
from src.system.infra.resource_map import ResourceMapManager


@pytest.mark.parametrize("chains,bound,phase", [(0, 0, 1), (1, 0, 2), (1, 1, 3), (3, 2, 4)])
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
