"""Check maximum commitments, retained growth and the observed traffic-share contract."""

import unittest
from copy import deepcopy
from dataclasses import replace

import pytest
from planner_fixtures import TARGET, session_factory
from resource_fixtures import observe, rank, resource_map, snapshot
from src import deployment_x
from src.agent.planning.evaluation import TPS, resolve_draft
from src.agent.planning.transitions import TransitionLimits, TransitionModel
from src.core.models import ActionType, PlanAction, target_key

__all__ = ["session_factory"]


def test_footprint_ceiling_counts_every_rank_at_its_maximum_without_mutating_the_proposal():
    snap = snapshot(rm=resource_map(count=4))
    model = TransitionModel(snap, TransitionLimits())
    specs = [{"target": TARGET, "tp": 4, "max_chains": n} for n in (2, 1)]
    draft = resolve_draft(model, "job", specs, "agent")
    assert sum(p.total_gpus() for p in draft.placements) == 12
    specs[1]["max_chains"] = 2
    before = deepcopy(specs)
    with pytest.raises(ValueError, match="footprint"):
        resolve_draft(model, "job", specs, "agent")
    assert specs == before


def test_existing_commitment_above_ceiling_can_shrink_but_cannot_grow():
    rm = resource_map()
    observe(rm, "job", rank(maximum=8, rank_id="old"))
    model = TransitionModel(snapshot(rm=rm), TransitionLimits())
    smaller = resolve_draft(model, "job", [{"retain": "old", "max_chains": 7}], "local")
    assert smaller.placements[0].rank_id == "old"
    with pytest.raises(ValueError, match="footprint"):
        resolve_draft(model, "job", [{"retain": "old", "max_chains": 9}], "local")


class RankTrafficShareSmokeTests(unittest.TestCase):
    def export(self, proposed):
        return deployment_x.build_deployment_x(
            deployment_x.assemble_deployment_x(
                snapshot=snapshot(), job_id="job", placement=proposed.placement
            )
        )

    def test_explicit_share_is_honored(self):
        self.assertAlmostEqual(
            self.export(rank(maximum=2, rank_traffic_share=0.3))["request_arrival_rate"], 0.3
        )

    def test_single_rank_uses_assigned_full_share(self):
        self.assertEqual(self.export(rank(maximum=3))["request_arrival_rate"], 1.0)

    def test_missing_share_is_not_inferred_from_chain_count(self):
        with self.assertRaisesRegex(ValueError, "rank_traffic_share must be assigned"):
            self.export(rank(maximum=2, rank_traffic_share=None))

    def test_degenerate_counts_are_rejected_at_construction(self):
        with self.assertRaises(ValueError):
            rank(maximum=0)


def test_active_capacity_counts_only_ready_chains_and_never_multiplies_aggregate_predictions():
    rm = resource_map()
    observe(rm, "job", rank(rank_id="r1", maximum=3))
    observe(rm, "job", rank(rank_id="r2", maximum=2))
    snap = snapshot(rm=rm)
    for current in snap.job_intents["job"].ranks.values():
        current.placement = replace(current.placement, rank_traffic_share=0.5)
        current.planning.predicted_y = {TPS: 300}
    model = TransitionModel(snap, TransitionLimits())
    assert model.capacity['job:["online","job"]'] == 2.5
    snap.job_intents["job"].ranks["r2"].planning.predicted_y = None
    model = TransitionModel(snap, TransitionLimits())
    assert model.capacity['job:["online","job"]'] == 1.0


@pytest.mark.parametrize("free", [0, 1])
def test_growth_swap_charges_only_the_extra_chain(session_factory, free):
    rm = resource_map(count=3)
    observe(rm, "busy", rank(tp=2, maximum=2, rank_id="old"), chains=2, bound=2)
    node = rm.cluster_resource_maps[0].capacity_pools[0].node_types[0]
    node.in_use[0].allocations.add(job_id="external", accelerator_count=4 - 2 * free)
    for _ in range(2):
        node.in_use.add().allocations.add(job_id="external", accelerator_count=8)
    session = session_factory(snapshot({"busy": {}}, rm=rm))
    ref, _ = session.propose("busy", [{"retain": "old", "max_chains": 3}], "local")
    session.evaluate([ref])
    option = session.solver.options[ref]
    assert option.action.swap_reason == "scale_up"
    assert option.change.pods == {target_key(tuple(TARGET)): [2]}
    checked = session.solver.verify({"busy": ref})
    assert checked.added_gpus == 2
    assert bool(checked.violations) == (free == 0)


def test_growth_cannot_reuse_an_id_after_an_execution_change():
    rm = resource_map()
    observe(rm, "job", rank(tp=2, maximum=2, rank_id="old"))
    model = TransitionModel(snapshot(rm=rm), TransitionLimits())
    action = PlanAction("job", ActionType.SWAP, [rank(tp=1, maximum=3, rank_id="old")])
    assert any("rank ID reused" in error for error in model.change(action).violations)


if __name__ == "__main__":
    unittest.main()
