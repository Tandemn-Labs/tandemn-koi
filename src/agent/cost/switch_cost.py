"""Estimate the one-time cost of starting and retiring chains for one job."""

from dataclasses import dataclass

from src.config.hyperparameters import KILL_COST_DEFAULT
from src.core.models import Placement, RankPlanningView


@dataclass(frozen=True)
class SwitchCostBundle:
    c_coldstart: float
    c_kill: float

    @property
    def total(self) -> float:
        return self.c_coldstart + self.c_kill

    def as_dict(self) -> dict[str, float]:
        return {"c_coldstart": self.c_coldstart, "c_kill": self.c_kill, "total": self.total}


# TODO (hetarth): In the next version we need switching cost to be more apt.
# right now it is very NAIVE. We need it to also account for
# - Storage bandwidth.
# - Model caching.
# - GPU count.
# - TP and PP topology.
# - Network transfers.
# - Actual initialization duration.
# or whatever is apt for cold start situations.

# TODO (hetarth): This model of switch cost will break when we move on to
# adding on-demand/spot as that economic model is pay per use. There
# parallely running machines CAN incur costs even during teardown.
# have to model those accurately. Defer for a long time rn the focus is
# purely on reserved.


def compute_delta_L_plus(old: RankPlanningView | None, new: Placement) -> int:
    """Dynamo starts new ranks at their minimum. A higher ceiling only reserves space."""
    if old is None:
        return new.min_chains
    existing = len(old.resource_state.chains) if old.resource_state is not None else 0
    # A shortfall below the previous minimum was already requested before this edit.
    return max(0, new.min_chains - max(existing, old.placement.min_chains))


def compute_delta_L_minus(old: RankPlanningView, new: Placement | None) -> int:
    """Only observed chains forced out by removal or a lower ceiling incur retirement cost."""
    if old.resource_state is None:
        return 0
    existing = len(old.resource_state.chains)
    if new is None:
        return existing
    return max(0, min(existing, old.placement.max_chains) - new.max_chains)


def compute_switch_cost(
    current: dict[str, RankPlanningView],
    proposed: list[RankPlanningView],
    *,
    model_size_gb: float | None = None,
) -> SwitchCostBundle:
    """Compare identified ranks, using RM chain counts rather than autoscaling reservations."""
    desired = {}
    starts = 0
    for rank in proposed:
        placement = rank.placement
        rid = placement.rank_id
        if not rid or rid in desired:
            raise ValueError("expected a unique rank ID for each proposed placement")
        desired[rid] = placement
        starts += compute_delta_L_plus(current.get(rid), placement)
    stops = sum(compute_delta_L_minus(old, desired.get(rid)) for rid, old in current.items())

    # Cached image; estimate weight load and KV initialization in dollars per chain.
    weight_load = 2e-4 * model_size_gb if model_size_gb and model_size_gb > 0 else 0.01
    return SwitchCostBundle(
        c_coldstart=starts * (weight_load + 0.003), c_kill=stops * KILL_COST_DEFAULT
    )
