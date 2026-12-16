"""Check the shared rank observation types."""

import unittest
from typing import get_type_hints

import numpy as np
from src.agent.core.causal_graph_store_adapter import (
    DEFAULT_EDGE_TABLE_PATH,
    parse_seed_candidate_graph,
)
from src.core.telemetry_models import ObservedV, ObservedY
from src.system.infra.metrics.base import RankObservations


class TelemetryModelsSmokeTests(unittest.TestCase):
    def test_all_graph_observations_are_optional_array_fields(self):
        graph = parse_seed_candidate_graph(DEFAULT_EDGE_TABLE_PATH)

        for schema, names in ((ObservedV, graph.v), (ObservedY, graph.y)):
            with self.subTest(schema=schema.__name__):
                hints = get_type_hints(schema)
                self.assertEqual(set(hints), set(names))
                self.assertEqual(schema.__required_keys__, frozenset())
                self.assertEqual(schema.__optional_keys__, frozenset(names))
                for name, value_type in hints.items():
                    with self.subTest(field=name):
                        self.assertIs(value_type, np.ndarray)

    def test_empty_observations_are_ordinary_dictionaries(self):
        for observations in (ObservedV(), ObservedY()):
            self.assertIsInstance(observations, dict)
            self.assertEqual(observations, {})

    def test_partial_observations_keep_measured_zeros(self):
        queue = np.array([0.0, 2.0])
        throughput = np.array([0.0, 20.0])
        v: ObservedV = {"depth_req_q": queue}
        y: ObservedY = {"throughput_token_per_sec": throughput}

        rank = RankObservations(v=v, y=y)

        np.testing.assert_array_equal(rank.v["depth_req_q"], [0.0, 2.0])
        np.testing.assert_array_equal(rank.y["throughput_token_per_sec"], [0.0, 20.0])
        self.assertEqual(set(rank.v), {"depth_req_q"})
        self.assertEqual(set(rank.y), {"throughput_token_per_sec"})


if __name__ == "__main__":
    unittest.main()
