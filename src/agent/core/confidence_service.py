"""Confidence state access and Beta updates for edges and mechanisms.

ConfidenceService is the single writer for alpha/beta, visit counts,
environment coverage, recency, and Q histograms. The FSM applies updates in
S3 after EvidenceRows are written, keeping observation collection idempotent.
"""

from copy import copy, deepcopy
from typing import Any, Self

from src.config.hyperparameters import EDGE_BETA_UPDATE, MECHANISM_BETA_UPDATE
from src.core.models import EdgeConfidenceRecord, MechanismConfidenceRecord


def _key(value: Any) -> str:
    """Normalize Enum values and strings to confidence-table keys."""
    return value.value if hasattr(value, "value") else str(value)


class ConfidenceService:
    """Read and update confidence metadata for the causal graph."""

    def __init__(self, candidate_graph, mechanism_registry):
        """Store graph and registry references used as metadata tables."""
        self.candidate_graph = candidate_graph
        self.mechanism_registry = mechanism_registry

    def stage_updates(self) -> Self:
        """Share the graph structure but keep uncommitted confidence private."""
        staged = copy(self)
        staged.candidate_graph = copy(self.candidate_graph)
        staged.mechanism_registry = copy(self.mechanism_registry)
        staged.candidate_graph.edge_metadata_table = deepcopy(
            self.candidate_graph.edge_metadata_table
        )
        staged.mechanism_registry.mechanism_metadata_table = deepcopy(
            self.mechanism_registry.mechanism_metadata_table
        )
        return staged

    def publish(self, staged: "ConfidenceService") -> None:
        self.candidate_graph.edge_metadata_table = staged.candidate_graph.edge_metadata_table
        self.mechanism_registry.mechanism_metadata_table = (
            staged.mechanism_registry.mechanism_metadata_table
        )

    def get_edge_confidence(self, edge_id: str) -> float:
        """Return c(e) = alpha / (alpha + beta) for one edge."""
        alpha = self.candidate_graph.edge_metadata_table[edge_id].alpha
        beta = self.candidate_graph.edge_metadata_table[edge_id].beta
        return alpha / (alpha + beta)

    def get_edge_alpha_beta(self, edge_id: str) -> tuple[float, float]:
        """Return the Beta posterior parameters for one edge."""
        metadata = self.candidate_graph.edge_metadata_table[edge_id]
        return float(metadata.alpha), float(metadata.beta)

    def get_edge_visit_count(self, edge_id: str) -> int:
        """Return how many S3 confidence updates touched the edge."""
        return self.candidate_graph.edge_metadata_table[edge_id].visit_count

    def get_edge_environment_seen(self, edge_id: str) -> set:
        """Return ICP environment labels where the edge was updated."""
        return self.candidate_graph.edge_metadata_table[edge_id].envs_seen

    def get_edge_last_touched(self, edge_id: str) -> int | None:
        """Return the last FSM tick that updated this edge, if any."""
        return self.candidate_graph.edge_metadata_table[edge_id].last_touched_tick

    def get_edge_q_histogram(self, edge_id: str) -> dict[str, int]:
        """Return Q1-Q4 counts accumulated for one edge."""
        return self.candidate_graph.edge_metadata_table[edge_id].q_histogram

    def get_all_edge_records(self) -> list[EdgeConfidenceRecord]:
        """Return frozen edge + metadata records for diagnostics/tools."""
        records = []
        for edge_id, edge in self.candidate_graph.edge_table.items():
            edge_metadata = self.candidate_graph.edge_metadata_table[edge_id]
            records.append(EdgeConfidenceRecord(edge=edge, metadata=edge_metadata))
        return records

    def get_mechanism_confidence(self, mechanism_id: str) -> float:
        """Return c(M) = alpha / (alpha + beta) for one mechanism."""
        alpha = self.mechanism_registry.mechanism_metadata_table[mechanism_id].alpha
        beta = self.mechanism_registry.mechanism_metadata_table[mechanism_id].beta
        return alpha / (alpha + beta)

    def get_mechanism_alpha_beta(self, mechanism_id: str) -> tuple[float, float]:
        """Return the Beta posterior parameters for one mechanism."""
        metadata = self.mechanism_registry.mechanism_metadata_table[mechanism_id]
        return float(metadata.alpha), float(metadata.beta)

    def get_mechanism_visit_count(self, mechanism_id: str) -> int:
        """Return how many S3 confidence updates touched the mechanism."""
        return self.mechanism_registry.mechanism_metadata_table[mechanism_id].visit_count

    def get_mechanism_environment_seen(self, mechanism_id: str) -> set:
        """Return environment labels where the mechanism was updated."""
        return self.mechanism_registry.mechanism_metadata_table[mechanism_id].envs_seen

    def get_mechanism_last_touched(self, mechanism_id: str) -> int | None:
        """Return the last FSM tick that updated this mechanism, if any."""
        return self.mechanism_registry.mechanism_metadata_table[mechanism_id].last_touched_tick

    def get_mechanism_q_histogram(self, mechanism_id: str) -> dict[str, int]:
        """Return Q1-Q4 counts accumulated for one mechanism."""
        return self.mechanism_registry.mechanism_metadata_table[mechanism_id].q_histogram

    def get_mechanism_record(self, mechanism_ids: list[str]) -> list[MechanismConfidenceRecord]:
        """Return frozen mechanism + metadata records for diagnostics/tools."""
        records = []
        for mechanism_id in mechanism_ids:
            mechanism = self.mechanism_registry.mechanism_table[mechanism_id]
            mechanism_metadata = self.mechanism_registry.mechanism_metadata_table[mechanism_id]
            records.append(
                MechanismConfidenceRecord(
                    mechanism=mechanism,
                    metadata=mechanism_metadata,
                )
            )
        return records

    def apply_delta_c_edge(
        self,
        edge_id: str,
        q_label: Any,
        icp_result: Any,
        env_label: Any = None,
        tick: int | None = None,
    ) -> tuple[float, bool]:
        """Apply one edge Beta update from a Q label and ICP result.

        Args:
            edge_id: Edge being updated.
            q_label: Q1/Q2/Q3/Q4 label from CUSUM quadrant classification.
            icp_result: accept/reject/undecided invariance result.
            env_label: Optional environment label for coverage tracking.
            tick: Optional FSM tick for recency tracking.

        Returns:
            Updated edge confidence and True when the write succeeds.
        """
        edge_metadata = self.candidate_graph.edge_metadata_table[edge_id]
        delta_alpha, delta_beta = self.get_delta_c_edge(q_label, icp_result)

        edge_metadata.alpha += delta_alpha
        edge_metadata.beta += delta_beta
        edge_metadata.visit_count += 1
        # single-writer invariant: env coverage and recency live here too
        if env_label is not None:
            edge_metadata.envs_seen.add(env_label)
        if tick is not None:
            edge_metadata.last_touched_tick = int(tick)

        q_key = _key(q_label)
        edge_metadata.q_histogram[q_key] = edge_metadata.q_histogram.get(q_key, 0) + 1
        return self.get_edge_confidence(edge_id), True

    def apply_delta_c_mechanism(
        self,
        mechanism_id: str,
        q_label: Any,
        env_label: Any = None,
        tick: int | None = None,
    ) -> tuple[float, bool]:
        """Apply one mechanism Beta update from a Q label.

        Mechanism updates do not use ICP directly; ICP modulates only the
        edge update magnitude for the same evidence row.
        """
        mechanism_metadata = self.mechanism_registry.mechanism_metadata_table[mechanism_id]
        delta_alpha, delta_beta = self.get_delta_c_mechanism(q_label)

        mechanism_metadata.alpha += delta_alpha
        mechanism_metadata.beta += delta_beta
        mechanism_metadata.visit_count += 1
        if env_label is not None:
            mechanism_metadata.envs_seen.add(env_label)
        if tick is not None:
            mechanism_metadata.last_touched_tick = int(tick)

        q_key = _key(q_label)
        mechanism_metadata.q_histogram[q_key] = mechanism_metadata.q_histogram.get(q_key, 0) + 1
        return self.get_mechanism_confidence(mechanism_id), True

    def apply_partial_divergence(
        self,
        mechanism_id: str,
        edge_ids: list[str],
        beta_delta: float,
        icp_results: dict[str, Any] | None = None,
        env_label: Any = None,
        tick: int | None = None,
    ) -> None:
        """Penalize observable partial divergence without claiming a Q label."""
        scale = float(beta_delta) / float(MECHANISM_BETA_UPDATE["Q4"][1])
        mechanism_metadata = self.mechanism_registry.mechanism_metadata_table[mechanism_id]
        mechanism_alpha, mechanism_beta = self.get_delta_c_mechanism("Q4")
        mechanism_metadata.alpha += mechanism_alpha * scale
        mechanism_metadata.beta += mechanism_beta * scale
        mechanism_metadata.visit_count += 1
        if env_label is not None:
            mechanism_metadata.envs_seen.add(env_label)
        if tick is not None:
            mechanism_metadata.last_touched_tick = int(tick)

        for edge_id in edge_ids:
            edge_metadata = self.candidate_graph.edge_metadata_table[edge_id]
            icp_result = (icp_results or {}).get(edge_id, "undecided")
            edge_alpha, edge_beta = self.get_delta_c_edge("Q4", icp_result)
            edge_metadata.alpha += edge_alpha * scale
            edge_metadata.beta += edge_beta * scale
            edge_metadata.visit_count += 1
            if env_label is not None:
                edge_metadata.envs_seen.add(env_label)
            if tick is not None:
                edge_metadata.last_touched_tick = int(tick)

    def seed_new_mechanism_confidence(
        self,
        mechanism_id: str,
        alpha: float = 1.0,
        beta: float = 1.0,
    ) -> float:
        """Single-writer seeding of a newly-admitted mechanism's prior.

        The default is the neutral EVEN prior Beta(1, 1) (c = 0.5): a
        runtime agent-proposed theory starts UNPROVEN, never at a
        confidence the proposer chose - the agent does not grade its own
        work. Confidence then moves only via evidence
        (apply_delta_c_mechanism). An offline seeding pass (an LLM
        reviewing accumulated proposals) may call this with a deliberate
        bin's (alpha, beta) when it promotes a mechanism.

        Args:
            mechanism_id: The newly-admitted mechanism.
            alpha: Prior pseudo-successes (default 1).
            beta: Prior pseudo-failures (default 1).

        Returns:
            The seeded c(M).
        """
        meta = self.mechanism_registry.mechanism_metadata_table[mechanism_id]
        meta.alpha = float(alpha)
        meta.beta = float(beta)
        return self.get_mechanism_confidence(mechanism_id)

    def get_delta_c_edge(self, q_label: Any, icp_result: Any) -> tuple[float, float]:
        """Return configured edge alpha/beta increment."""
        return EDGE_BETA_UPDATE[_key(icp_result)][_key(q_label)]

    def get_delta_c_mechanism(self, q_label: Any) -> tuple[float, float]:
        """Return configured mechanism alpha/beta increment."""
        return MECHANISM_BETA_UPDATE[_key(q_label)]
