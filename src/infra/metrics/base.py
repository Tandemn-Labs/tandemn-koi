"""Query and observation contracts for rank-level telemetry."""

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from src.core.telemetry_models import ObservedV, ObservedY

RankKey = tuple[str, str]  # (job_id, rank_id)


class MetricQueryError(RuntimeError):
    """The metrics database failed or returned data Koi cannot use."""


@dataclass(frozen=True)
class TimeSeries:
    """Numeric values and matching Unix timestamps for one label set."""

    labels: dict[str, str]
    timestamps: NDArray[np.float64]
    values: NDArray[np.float64]


@dataclass(frozen=True)
class QueryResult:
    """All series and messages returned by one metrics query."""

    series: tuple[TimeSeries, ...]
    warnings: tuple[str, ...] = ()
    infos: tuple[str, ...] = ()
    sample_warnings: tuple[str, ...] = ()


class MetricReader(Protocol):
    """Execute a time-ranged query for numeric samples."""

    def query_range(
        self,
        query: str,
        *,
        start: datetime,
        end: datetime,
        step_seconds: int = 10,
    ) -> QueryResult: ...


# TODO (hetarth): Please be careful of the partial samples/fields
# especially in the EvidenceRow PR - itll be important there.
# I think a good policy could be to completely drop partial samples as well
# discussion soon.
@dataclass
class RankObservations:
    """Measured series and diagnostics; fields from partial queries are marked separately."""

    v: ObservedV = field(default_factory=ObservedV)
    y: ObservedY = field(default_factory=ObservedY)
    timestamps: dict[str, NDArray[np.float64]] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    infos: tuple[str, ...] = ()
    partial_fields: set[str] = field(default_factory=set)


# Notes from the retired synthetic rank resolver; deployment facts now come from the frozen RM.
# TODO (hetarth): MAssive TODO - needs discussion map node types and hourly prices from the finalized resource-map format.
# TODO - Need to confirm the data structure


class MetricAdapter(Protocol):
    """One engine or device source that collects rank metrics in a cluster."""

    kind: str
    name: str

    def collect(
        self,
        ranks: Iterable[RankKey],
        *,
        cluster_id: str,
        start: datetime,
        end: datetime,
        step_seconds: int = 10,
    ) -> dict[RankKey, RankObservations]: ...


def load_plugins(adapters: Iterable[MetricAdapter]) -> dict[tuple[str, str], MetricAdapter]:
    """Index adapters by (kind, name), rejecting duplicate sources."""
    plugins = {}
    for adapter in adapters:
        kind = getattr(adapter, "kind", None)
        name = getattr(adapter, "name", None)
        if kind not in {"engine", "device"} or not isinstance(name, str) or not name.strip():
            raise ValueError("metric adapters require kind 'engine' or 'device' and a source name")
        key = (kind, name)
        if key in plugins:
            raise ValueError(f"duplicate metric adapter for {key!r}")
        plugins[key] = adapter
    return plugins
