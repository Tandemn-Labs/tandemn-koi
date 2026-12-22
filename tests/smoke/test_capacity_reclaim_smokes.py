"""Capacity-reclaim smokes: negative-gain shrink swaps are admitted at the
work-conserving floor (at most one per tick), never displace real gains, and
equal primary scores prefer more simulated GPUs remaining."""

import unittest
from unittest.mock import patch

import pytest
import src.agent.tools.legacy_agent_tools as agent_tools
from resource_fixtures import observe, rank, resource_map, snapshot
from src.agent.learning.slow_loop import SlowState
from src.system.infra.resource_map import ResourceMapManager


def _assessment() -> dict:
    return {
        "basis": "aic_direct_point",
        "kind": "point",
        "status": "success",
        "queue_slo_verified": False,
    }


def _place(job_id, ladder, *, sigma=5.0, marker=None):
    return {
        "job_id": job_id,
        "type": "place",
        "marker": marker,
        "ladder": ladder,
        "target_tps": 100.0,
        "achieved_tps": 100.0,
        "served_fraction": 1.0,
        "sigma": sigma,
        "queue_state": "stable",
        "prediction_assessment": _assessment(),
    }


def _solver_candidates(candidates, solver_mode):
    if solver_mode == "greedy":
        # 3 tied-job choices times 2^17 filler choices exceeds the exact-solver limit.
        return [*candidates, *(_place(f"filler-{i}", [rank().to_dict()]) for i in range(17))]
    return candidates


def _reclaim(job_id: str, gain: float) -> dict:
    return {
        "job_id": job_id,
        "type": "swap",
        "capacity_reclaim": True,
        "rehabilitation_status": None,
        "ladder": [rank().to_dict()],
        "target_tps": 100.0,
        "achieved_tps": 80.0,
        "served_fraction": 0.8,
        "sigma": -1.0,
        "keep_baseline_sigma": -1.0 - gain,
        "swap_gain_over_keep": gain,
        "queue_state": "stable",
        "prediction_assessment": _assessment(),
    }


def _joint(candidates, free_nodes=8, swap_budget=2):
    swap_jobs = {candidate["job_id"] for candidate in candidates if candidate["type"] == "swap"}
    rm = resource_map(count=free_nodes + 2 * len(swap_jobs))
    for job_id in sorted(swap_jobs):
        observe(
            rm,
            job_id,
            rank(tp=8, maximum=2, minimum=2, rank_id=f"{job_id}-old"),
            chains=2,
            bound=2,
        )
    captured = snapshot({candidate["job_id"]: {} for candidate in candidates}, rm=rm)
    assert sum(info["free"] for info in captured.resources_summary().values()) == 8 * free_nodes
    with (
        patch.multiple(
            agent_tools._CTX,
            resource_map=ResourceMapManager(),
            cluster_snapshot=captured,
            slow_state=SlowState(tick=1, B_t=swap_budget),
        ),
        patch.object(agent_tools, "get_priority", return_value=[]),
    ):
        return agent_tools.jointly_select_placements(candidates)


class CapacityReclaimJointSmokeTests(unittest.TestCase):
    def test_negative_gain_reclaim_swap_is_admitted_at_the_floor(self):
        result = _joint([_reclaim("busy", -2.0)])
        chosen = [c for c in result["chosen"] if c.get("job_id") == "busy"]
        self.assertEqual(len(chosen), 1)
        self.assertTrue(chosen[0].get("work_conserving_floor"))
        self.assertEqual(chosen[0]["service_class"], "partial")
        self.assertEqual(
            chosen[0]["prediction_assessment"].get("selection_mode"), "capacity_reclaim"
        )

    def test_at_most_one_reclaim_swap_per_tick_and_least_loss_wins(self):
        result = _joint([_reclaim("a", -5.0), _reclaim("b", -2.0)])
        reclaims = [c for c in result["chosen"] if c.get("capacity_reclaim")]
        self.assertEqual(len(reclaims), 1)
        self.assertEqual(reclaims[0]["job_id"], "b")

    def test_reclaim_never_displaces_a_positive_gain_placement(self):
        place = {
            "job_id": "waiting",
            "type": "place",
            "ladder": [rank(tp=8).to_dict()],
            "target_tps": 100.0,
            "achieved_tps": 100.0,
            "served_fraction": 1.0,
            "sigma": 5.0,
            "queue_state": "stable",
            "prediction_assessment": _assessment(),
        }
        result = _joint([place, _reclaim("busy", -2.0)], free_nodes=1)
        chosen_ids = [c.get("job_id") for c in result["chosen"]]
        # The placement always survives: a reclaim shrink carries zero free-
        # capacity cost and no normal_gain, so it can never outrank or crowd
        # out a positive placement - it may only ride along at the floor.
        self.assertIn("waiting", chosen_ids)
        riders = [c for c in result["chosen"] if c.get("job_id") == "busy"]
        for rider in riders:
            self.assertTrue(rider.get("capacity_reclaim"))
            self.assertTrue(rider.get("work_conserving_floor"))


@pytest.mark.parametrize("solver_mode", ["exact", "greedy"])
@pytest.mark.parametrize(
    "first,second,winner",
    [
        pytest.param({"tp": 8}, {"tp": 1}, "second", id="one-vs-eight-gpus"),
        pytest.param({"tp": 1, "maximum": 8}, {"tp": 2}, "second", id="shared-node-maximum"),
        pytest.param({"tp": 8, "pp": 2}, {"tp": 4, "pp": 2}, "second", id="multi-node-chains"),
        pytest.param({"tp": 16}, {"tp": 1}, "second", id="infeasible-alternative"),
        pytest.param(
            {"tp": 4, "maximum": 3}, {"tp": 6, "pp": 2}, "first", id="equal-gpus-different-packing"
        ),
    ],
)
def test_equal_gain_prefers_more_simulated_gpus_left(solver_mode, first, second, winner):
    candidates = [
        _place("j", [rank(**first).to_dict()], marker="first"),
        _place("j", [rank(**second).to_dict()], marker="second"),
    ]
    result = _joint(_solver_candidates(candidates, solver_mode))
    assert result["solver_mode"] == solver_mode
    chosen = [candidate for candidate in result["chosen"] if candidate["job_id"] == "j"]
    assert len(chosen) == 1
    assert chosen[0]["marker"] == winner


@pytest.mark.parametrize("solver_mode", ["exact", "greedy"])
def test_gpu_leftover_tiebreak_never_overrides_higher_gain(solver_mode):
    candidates = [
        _place("j", [rank().to_dict()], marker="small"),
        _place("j", [rank(tp=8).to_dict()], sigma=6.0, marker="higher-gain"),
    ]
    result = _joint(_solver_candidates(candidates, solver_mode))
    assert result["solver_mode"] == solver_mode
    chosen = next(candidate for candidate in result["chosen"] if candidate["job_id"] == "j")
    assert chosen["marker"] == "higher-gain"


def test_gpu_leftover_tiebreak_compares_complete_exact_assignments():
    candidates = [
        _place("a", [rank(tp=8).to_dict()], sigma=10.0 + agent_tools.UNSERVED_PENALTY),
        _place("a", [rank().to_dict()]),
        _place("b", [rank().to_dict()]),
    ]
    result = _joint(candidates, free_nodes=1)
    assert result["solver_mode"] == "exact"
    assert {candidate["job_id"] for candidate in result["chosen"]} == {"a", "b"}
    assert result["objective"] == 10.0 + 2 * agent_tools.UNSERVED_PENALTY


@pytest.mark.parametrize("solver_mode", ["exact", "greedy"])
def test_gpu_leftover_tiebreak_replaces_the_full_swap_commitment(solver_mode):
    candidates = [
        {
            **_place("busy", [rank(tp=4, maximum=2, minimum=2).to_dict()], marker="large"),
            "type": "swap",
            "swap_gain_over_keep": 5.0,
        },
        {
            **_place("busy", [rank(tp=2, maximum=2, minimum=2).to_dict()], marker="small"),
            "type": "swap",
            "swap_gain_over_keep": 5.0,
        },
    ]
    candidates = _solver_candidates(candidates, solver_mode)
    rm = resource_map(count=8)
    observe(rm, "busy", rank(tp=8, maximum=2, rank_id="old"), chains=1)
    captured = snapshot({candidate["job_id"]: {} for candidate in candidates}, rm=rm)
    manager = ResourceMapManager()
    with (
        patch.multiple(
            agent_tools._CTX,
            resource_map=manager,
            cluster_snapshot=captured,
            slow_state=SlowState(tick=1, B_t=2),
        ),
        patch.object(agent_tools, "get_priority", return_value=[]),
    ):
        result = agent_tools.jointly_select_placements(candidates)
    assert result["solver_mode"] == solver_mode
    chosen = next(candidate for candidate in result["chosen"] if candidate["job_id"] == "busy")
    assert chosen["marker"] == "small"
    simulation = manager.simulate_plan_resources({"actions": result["chosen"]}, captured)
    assert simulation.feasible
    assert sum(sum(per_node) for per_node in simulation.remaining.values()) == (
        64 - 4 - (17 if solver_mode == "greedy" else 0)
    )


class ReclaimFullFleetSmokeTests(unittest.TestCase):
    """Run-16 regression: on a fully committed fleet (0 free GPUs and even a
    spent swap budget) a reclaim shrink must still be chosen -
    it occupies a strict subset of GPUs its job already holds."""

    def test_reclaim_swap_survives_a_fully_committed_fleet(self):
        result = _joint([_reclaim("busy", -2.0)], free_nodes=0)
        chosen = [c for c in result["chosen"] if c.get("job_id") == "busy"]
        self.assertEqual(len(chosen), 1)
        self.assertTrue(chosen[0].get("capacity_reclaim"))

    def test_reclaim_swap_is_exempt_from_the_churn_swap_budget(self):
        result = _joint([_reclaim("busy", -2.0)], free_nodes=0, swap_budget=0)
        self.assertEqual(
            [c.get("job_id") for c in result["chosen"] if c.get("capacity_reclaim")],
            ["busy"],
        )


class ReclaimRankViewSmokeTests(unittest.TestCase):
    def test_reclaim_uses_maximum_and_observed_rank_phase(self):
        from resource_fixtures import observe, rank, resource_map, snapshot
        from tandemn.resourcemap.v1alpha1 import resource_map_pb2

        rm = resource_map()
        observe(rm, "busy", rank(tp=2, maximum=3, rank_id="r1"), chains=1)
        view = snapshot({"busy": {}}, rm=rm).get_job_detail("busy")
        current = agent_tools._reclaim_current_rank(view)
        self.assertIs(current, view.ranks["r1"])
        self.assertEqual(current.placement.max_chains, 3)
        view.ranks["r1"].resource_state.status.phase = resource_map_pb2.WORKLOAD_PHASE_STARTING
        self.assertIsNone(agent_tools._reclaim_current_rank(view))
        view.ranks["r1"].resource_state.status.phase = resource_map_pb2.WORKLOAD_PHASE_RUNNING
        view.ranks["r2"] = view.ranks["r1"]
        self.assertIsNone(agent_tools._reclaim_current_rank(view))
        view.ranks.clear()
        self.assertIsNone(agent_tools._reclaim_current_rank(view))


if __name__ == "__main__":
    unittest.main()
