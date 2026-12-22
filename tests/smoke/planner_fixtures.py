"""Controlled forecasts and a small bound causal graph for planner smoke tests."""

from types import SimpleNamespace

import pytest
from src.agent.core.candidate_graph import CandidateGraph
from src.agent.core.mechanism_registry import MechanismRegistry
from src.agent.cost.dro import DRO
from src.agent.learning.slow_loop import SlowState
from src.agent.planning.evaluation import TPS
from src.agent.planning.search import SearchSession
from src.agent.planning.session import AgentTrace
from src.agent.planning.transitions import TransitionLimits
from src.core.models import Edge, EdgeMetadata, Mechanism, Node
from src.validation import Validator

TARGET = ["c", "default", "gpu"]


class PointPredictor:
    def __init__(self, capacity=500):
        self.calls = []
        self.capacity = capacity

    def compose_prediction_with_trace(self, **kwargs):
        self.calls.append(kwargs)
        x = kwargs["job_config"]
        y = {TPS: self.capacity * x["dp"], "p99_ttft_ms": 20, "p99_tpot_ms": 4}
        return y, {}, {"pre_calibration": {"y_hat": {**y, TPS: y[TPS] - 10}}}


def services(predictor=None):
    nodes = {name: Node(name, kind) for name, kind in (("tp", "X"), ("sm", "V"), (TPS, "Y"))}
    edges = {"a": Edge("a", "tp", "sm", "X", "V"), "b": Edge("b", "sm", TPS, "V", "Y")}
    graph = CandidateGraph(nodes, edges, {key: EdgeMetadata(key) for key in edges})
    return {
        "candidate_graph": graph,
        "dro": DRO(),
        "surrogate": predictor or PointPredictor(),
        "slow_loop": SimpleNamespace(typical_ranges={}, w_by_mode={}, default_weights={TPS: 1.0}),
    }


def bound_registry():
    registry = MechanismRegistry()
    registry.add_mechanism(Mechanism(["a", "b"], {"x": ["tp"], "v": ["sm"]}, "TP contrast"))
    return registry


@pytest.fixture
def session_factory():
    sessions = []

    def open_session(
        snap,
        predictor=None,
        *,
        budget=20,
        workers=1,
        store=None,
        limits=None,
        registry=None,
        admission="off",
        settings=None,
    ):
        deps = services(predictor)
        registry = bound_registry() if registry is None else registry
        validator = Validator(
            candidate_graph=deps["candidate_graph"],
            mechanism_registry=registry,
            partial_online_admission_mode=admission,
        )
        settings = settings or SlowState(tick=snap.tick, w_t={TPS: 1.0}, beta_t=0.0)
        session = SearchSession(
            snap,
            settings,
            store,
            registry,
            deps,
            validator,
            limits or TransitionLimits(),
            {"wall_clock_sec": 60, "surrogate_call_budget": budget, "prediction_workers": workers},
            AgentTrace(),
            {},
        )
        sessions.append(session)
        return session

    yield open_session
    for session in sessions:
        session.pool.close()
