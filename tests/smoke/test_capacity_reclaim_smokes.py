"""Check shrink eligibility, joint admissions and footprint tie-breaking."""

import pytest
from planner_fixtures import TARGET, PointPredictor, session_factory
from resource_fixtures import observe, rank, resource_map, snapshot
from src.agent.planning.evaluation import TPS
from src.core.models import ActionType

__all__ = ["session_factory"]


@pytest.mark.parametrize(
    "large,small",
    [
        ({"tp": 8}, {"tp": 1}),
        ({"max_chains": 8}, {"tp": 2}),
        ({"tp": 8, "pp": 2}, {"tp": 4, "pp": 2}),
    ],
)
def test_equal_gain_prefers_more_simulated_gpus_left(session_factory, large, small):
    session = session_factory(snapshot(rm=resource_map(count=6)))
    refs = [
        session.propose("job", [{"target": TARGET, **spec}], "agent")[0] for spec in (large, small)
    ]
    session.evaluate(refs)
    first, second = (session.solver.options[r] for r in refs)
    assert first.gain == second.gain
    session.optimize()
    assert session.solver.incumbent.choices == {"job": refs[1]}


def test_gpu_leftover_tiebreak_never_overrides_higher_gain(session_factory):
    session = session_factory(snapshot(), PointPredictor(100))
    refs = [
        session.propose("job", [{"target": TARGET, "max_chains": n}], "agent")[0] for n in (1, 2)
    ]
    session.evaluate(refs)
    assert session.solver.options[refs[1]].gain > session.solver.options[refs[0]].gain
    session.optimize()
    assert session.solver.incumbent.choices == {"job": refs[1]}


@pytest.mark.parametrize("chains,burst", [(4, 1.0), (1, 3.0)])
def test_reclaim_can_release_surplus_when_remaining_chains_cover_peak(
    session_factory, chains, burst
):
    rm = resource_map(width=4, count=1)
    observe(rm, "donor", rank(maximum=4, rank_id="old"), chains=chains, bound=chains)
    snap = snapshot(
        {
            "donor": {"health": {"status": "healthy"}, "peak_to_mean_ratio": burst},
            "waiting": {},
        },
        rm=rm,
    )
    snap.job_intents["donor"].ranks["old"].planning.predicted_y = {TPS: 2000}
    session = session_factory(snap)
    receiver, _ = session.propose("waiting", [{"target": TARGET}], "global")
    shrink, _ = session.propose("donor", [{"retain": "old", "max_chains": 3}], "local")
    session.evaluate([receiver, shrink])
    assert session.optimize(force={"donor": shrink, "waiting": receiver})["plans"]
    assert not session.decision().exposure
    assert session.decision().action_for("waiting").type == ActionType.PLACE


def test_reclaim_with_service_loss_cannot_displace_a_reachable_admission(session_factory):
    rm = resource_map(width=4, count=1)
    observe(rm, "donor", rank(maximum=3, rank_id="old"))
    snap = snapshot({"donor": {"request_arrival_rate": 8}, "waiting": {}}, rm=rm)
    session = session_factory(snap)
    shrink, _ = session.propose("donor", [{"retain": "old", "max_chains": 2}], "local")
    receiver, _ = session.propose("waiting", [{"target": TARGET}], "global")
    session.evaluate([shrink, receiver])
    assert any("miss service" in v for v in session.solver.options[shrink].change.violations)
    session.optimize()
    plan = session.decision()
    assert plan.action_for("donor").type == ActionType.KEEP
    assert plan.action_for("waiting").type == ActionType.PLACE
