import os
import shutil
import subprocess
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

import psycopg
from grpc import RpcError
from psycopg import sql
from psycopg.types.json import Jsonb
from src.agent.core.candidate_graph import CandidateGraph
from src.agent.core.confidence_service import ConfidenceService
from src.agent.core.mechanism_registry import MechanismRegistry
from src.agent.exploration.eig import aggregate_cluster_eig, compute_eig
from src.core.models import Edge, EdgeMetadata, Mechanism, MechanismMetadata, Node, Placement
from src.system.db.postgres import postgres_pool
from src.system.infra.resource_map import ResourceMapManager
from tandemn.resourcemap.v1alpha1 import (
    global_resource_map_pb2,
    resource_map_pb2,
    resource_map_service_pb2,
)


@dataclass
class Rank:
    mechanism_id: str
    mechanism: Mechanism
    config: dict[str, Any]
    n_replicas: int
    ladder: Any = None
    evidence_store: Any = None


@dataclass
class Ladder:
    ranks: list[Rank]
    duration_minutes: int
    applicable_mechanisms: list[Mechanism]

    def envs(self):
        return ["env_a", "env_b", "env_c"]


class FakeEvidenceStore:
    def __init__(self, edge_envs):
        self.edge_envs = edge_envs

    def envs_for_edge(self, edge_id):
        return self.edge_envs.get(edge_id, [])


def build_eig_case():
    e1 = Edge("edge_batch_to_kv", "batch_size", "kv_cache_pressure", "X", "V")
    e2 = Edge("edge_kv_to_latency", "kv_cache_pressure", "ttft_ms", "V", "Y")
    mechanism = Mechanism(
        mechanism_id="mech_kv_latency",
        edge_ids=[e1.edge_id, e2.edge_id],
        scope={"x": ["batch_size"], "v": ["kv_cache_pressure"]},
        narrative="KV pressure mediates batch size and TTFT.",
    )
    ranks = [
        Rank(
            mechanism.mechanism_id, mechanism, {"batch_size": 8, "kv_cache_pressure": "medium"}, 30
        ),
        Rank(
            mechanism.mechanism_id, mechanism, {"batch_size": 16, "kv_cache_pressure": "high"}, 30
        ),
    ]
    evidence_store = FakeEvidenceStore(
        {e1.edge_id: ["env_a", "env_b"], e2.edge_id: ["env_a", "env_b"]}
    )
    ladder = Ladder(ranks=ranks, duration_minutes=10, applicable_mechanisms=[mechanism])
    for rank in ranks:
        rank.ladder = ladder
        rank.evidence_store = evidence_store

    graph = CandidateGraph(
        node_table={
            "batch_size": Node("batch_size", "X"),
            "kv_cache_pressure": Node("kv_cache_pressure", "V"),
            "ttft_ms": Node("ttft_ms", "Y"),
        },
        edge_table={e1.edge_id: e1, e2.edge_id: e2},
        edge_metadata_table={
            e1.edge_id: EdgeMetadata(e1.edge_id, alpha=1.5, beta=1.5, visit_count=3),
            e2.edge_id: EdgeMetadata(e2.edge_id, alpha=5.6, beta=2.4, visit_count=8),
        },
    )
    registry = MechanismRegistry(
        mechanism_table={mechanism.mechanism_id: mechanism},
        mechanism_metadata_table={
            mechanism.mechanism_id: MechanismMetadata(
                mechanism_id=mechanism.mechanism_id,
                alpha=3.0,
                beta=2.0,
                visit_count=5,
            )
        },
    )
    return ladder, graph, registry, ConfidenceService(graph, registry), evidence_store, ranks


class EigResourceSmokeTests(unittest.TestCase):
    def test_eig_smoke(self):
        ladder, graph, registry, confidence_service, evidence_store, ranks = build_eig_case()

        alpha = compute_eig(ladder, graph, registry, confidence_service, evidence_store)
        alpha_cluster = aggregate_cluster_eig(
            cluster_plan={"job_1": "fake_action"},
            ranks=ranks,
            candidate_graph=graph,
            mechanism_registry=registry,
            confidence_service=confidence_service,
            evidence_store=evidence_store,
        )

        self.assertGreater(alpha, 0.0)
        self.assertGreater(alpha_cluster, 0.0)

    def test_live_resource_map_stays_frozen_until_next_tick(self):
        response = resource_map_service_pb2.GetCurrGlobalRMResponse()
        for cluster_id, counter, accelerators in (("aws", 12, 8), ("gcp", 7, 1)):
            cluster = response.global_resource_map.cluster_resource_maps.add(
                logical_counter=counter
            )
            cluster.cluster.cluster_id = cluster_id
            cluster.collected_at.FromJsonString("2026-11-19T10:00:00Z")
            cluster.capacity_pools.add(id="default", max_nodes=10).node_types.add(
                id="gpu", accelerators_per_node=accelerators, total_count=3
            )
            response.global_resource_map.vector_clock[cluster_id] = counter
        aws = response.global_resource_map.cluster_resource_maps[0]
        aws.capacity_pools[0].node_types.add(id="future", accelerators_per_node=8)
        aws.capacity_pools.add(id="spare").node_types.add(
            id="gpu", accelerators_per_node=2, total_count=1
        )
        stub = Mock()
        stub.GetCurrGlobalRM.return_value = response
        manager = ResourceMapManager(resource_map_stub=stub)

        snapshot = manager.snapshot_resource_map(tick=42)
        self.assertEqual(snapshot, response.global_resource_map)
        response.global_resource_map.Clear()
        snapshot.cluster_resource_maps[0].cluster.cluster_id = "changed"
        snapshot.vector_clock.clear()
        manager.get_frozen_resource_map().Clear()

        frozen = manager.snapshot_resource_map(tick=42)
        self.assertEqual(
            [c.cluster.cluster_id for c in frozen.cluster_resource_maps], ["aws", "gcp"]
        )
        self.assertEqual(dict(frozen.vector_clock), {"aws": 12, "gcp": 7})
        self.assertEqual(
            frozen.cluster_resource_maps[0].collected_at.ToJsonString(), "2026-11-19T10:00:00Z"
        )
        self.assertEqual(manager.get_all_cluster_ids(), ["aws", "gcp"])
        self.assertEqual(manager.get_all_pool_ids("aws"), ["default", "spare"])
        self.assertEqual(manager.get_all_pool_ids("gcp"), ["default"])
        self.assertEqual(manager.get_all_node_type_ids("aws", "default"), ["gpu", "future"])
        self.assertEqual(manager.get_all_node_type_ids("gcp", "default"), ["gpu"])
        node_type = manager.get_node_type("aws", "default", "gpu")
        self.assertEqual(node_type.accelerators_per_node, 8)
        node_type.total_count = 100
        self.assertEqual(
            manager.physical_free_capacity_per_node("aws", "default", "gpu"), [8, 8, 8]
        )
        self.assertEqual(manager.physical_free_capacity_per_node("aws", "default", "future"), [])
        self.assertEqual(manager.physical_free_capacity_per_node("aws", "spare", "gpu"), [2])
        self.assertEqual(
            manager.physical_free_capacity_per_node("gcp", "default", "gpu"), [1, 1, 1]
        )
        with self.assertRaises(KeyError):
            manager.get_all_pool_ids("missing")
        with self.assertRaises(KeyError):
            manager.get_all_node_type_ids("gcp", "spare")
        with self.assertRaises(KeyError):
            manager.get_node_type("gcp", "default", "future")
        stub.GetCurrGlobalRM.assert_called_once_with(
            resource_map_service_pb2.GetCurrGlobalRMRequest()
        )

        empty = global_resource_map_pb2.GlobalResourceMap()
        self.assertEqual(manager.snapshot_resource_map(tick=43), empty)
        self.assertEqual(manager.snapshot_resource_map(tick=43), empty)
        self.assertEqual(manager.get_frozen_resource_map(), empty)
        self.assertEqual(manager.get_all_cluster_ids(), [])
        self.assertEqual(stub.GetCurrGlobalRM.call_count, 2)

    def test_physical_free_capacity_preserves_shared_node_occupancy(self):
        cases = [
            (3, [[4, 2], [3]], [2, 5, 8]),
            (1, [[4, 4]], [0]),
            (2, [], [8, 8]),
            (0, [], []),
        ]
        manager = ResourceMapManager()
        for total_count, allocations, expected in cases:
            with self.subTest(total_count=total_count, allocations=allocations):
                node_type = resource_map_pb2.NodeType(
                    id="gpu", accelerators_per_node=8, total_count=total_count
                )
                for counts in allocations:
                    node = node_type.in_use.add()
                    for count in counts:
                        node.allocations.add(accelerator_count=count)
                with patch.object(manager, "get_node_type", return_value=node_type) as lookup:
                    self.assertEqual(
                        manager.physical_free_capacity_per_node("aws", "default", "gpu"),
                        expected,
                    )
                lookup.assert_called_once_with("aws", "default", "gpu", snapshot=None)

    def test_live_resource_map_requires_explicit_acquisition(self):
        stub = Mock()
        manager = ResourceMapManager(resource_map_stub=stub)
        with self.assertRaisesRegex(RuntimeError, "has not been acquired"):
            manager.get_frozen_resource_map()
        with self.assertRaisesRegex(RuntimeError, "has not been acquired for tick 42"):
            manager.snapshot_resource_state(tick=42)
        with self.assertRaisesRegex(RuntimeError, "planning inputs"):
            manager.get_waiting_job_ids()
        with self.assertRaisesRegex(RuntimeError, "planning inputs"):
            manager.get_job_detail("job")
        with self.assertRaisesRegex(RuntimeError, "has not been acquired"):
            manager.rank_resource_requirements(
                Placement(
                    "aws",
                    "default",
                    "gpu",
                    tensor_parallelism=2,
                    pipeline_parallelism=1,
                    max_chains=3,
                )
            )
        stub.GetCurrGlobalRM.assert_not_called()

    def test_rank_resource_requirements_preserve_pod_shape_and_maximum(self):
        response = resource_map_service_pb2.GetCurrGlobalRMResponse()
        for cluster_id, accelerators in (("aws", 8), ("gcp", 1)):
            cluster = response.global_resource_map.cluster_resource_maps.add()
            cluster.cluster.cluster_id = cluster_id
            cluster.capacity_pools.add(id="default").node_types.add(
                id="gpu", accelerators_per_node=accelerators, total_count=2
            )
        stub = Mock()
        stub.GetCurrGlobalRM.return_value = response
        manager = ResourceMapManager(resource_map_stub=stub)
        frozen = manager.snapshot_resource_map(tick=42)
        response.global_resource_map.Clear()

        target = ("aws", "default", "gpu")
        cases = [
            (2, 1, 3, [2, 2, 2], [2, 8]),
            (2, 2, 3, [2, 2, 2, 2, 2, 2], [0, 4]),
            (4, 2, 1, [4, 4], [0, 8]),
            (8, 2, 1, [8, 8], [0, 0]),
        ]
        for tp, pp, maximum, expected, remaining in cases:
            with self.subTest(tp=tp, pp=pp, maximum=maximum):
                placement = Placement(
                    *target, tensor_parallelism=tp, pipeline_parallelism=pp, max_chains=maximum
                )
                pods = manager.rank_resource_requirements(placement)
                demands = [pod.accelerator_count for pod in pods]
                self.assertEqual(demands, expected)
                self.assertTrue(all((pod.pool_id, pod.node_type_id) == target[1:] for pod in pods))
                self.assertEqual(
                    manager._pack_pod_demands(
                        manager.schedulable_capacity_per_node(*target), demands, target
                    ),
                    remaining,
                )
        for cluster_id, tp in (("aws", 16), ("gcp", 2)):
            with (
                self.subTest(cluster_id=cluster_id, tp=tp),
                self.assertRaisesRegex(ValueError, "accelerators per node"),
            ):
                manager.rank_resource_requirements(
                    Placement(
                        cluster_id,
                        "default",
                        "gpu",
                        tensor_parallelism=tp,
                        pipeline_parallelism=1,
                        max_chains=1,
                    )
                )
        with self.assertRaises(KeyError):
            manager.rank_resource_requirements(
                Placement(
                    "aws",
                    "missing",
                    "gpu",
                    tensor_parallelism=1,
                    pipeline_parallelism=1,
                    max_chains=1,
                )
            )
        self.assertEqual(manager.get_frozen_resource_map(), frozen)
        stub.GetCurrGlobalRM.assert_called_once_with(
            resource_map_service_pb2.GetCurrGlobalRMRequest()
        )

    def test_schedulable_capacity_protects_maximum_across_scale_up(self):
        cases = [
            (1, 1, 1, 2, [0, 6]),
            (1, 3, 1, 2, [0, 6]),
            (3, 3, 1, 2, [0, 6]),
            (1, 1, 2, 3, [0, 0, 4]),
        ]
        for tick, (bound_count, chain_count, pod_count, node_count, expected) in enumerate(cases):
            with self.subTest(bound=bound_count, chains=chain_count, pods=pod_count):
                response = resource_map_service_pb2.GetCurrGlobalRMResponse()
                cluster = response.global_resource_map.cluster_resource_maps.add(logical_counter=1)
                cluster.cluster.cluster_id = "aws"
                cluster.collected_at.FromJsonString("2026-11-19T10:00:00Z")
                response.global_resource_map.vector_clock["aws"] = 1
                node_type = cluster.capacity_pools.add(id="default").node_types.add(
                    id="gpu", accelerators_per_node=8, total_count=node_count
                )
                job = cluster.jobs.add(
                    job_id="online", workload_kind=resource_map_pb2.WORKLOAD_KIND_ONLINE
                )
                job.status.phase = resource_map_pb2.WORKLOAD_PHASE_RUNNING
                rank = job.ranks.add(rank_id="rank-0", min_chains=1, max_chains=5)
                rank.status.phase = resource_map_pb2.WORKLOAD_PHASE_RUNNING
                for _ in range(pod_count):
                    rank.pod_requirements.add(
                        pool_id="default", node_type_id="gpu", accelerator_count=2
                    )
                physical_occupancy = node_type.in_use.add()
                for chain_index in range(chain_count):
                    chain = rank.chains.add(chain_id=f"chain-{chain_index}")
                    chain.status.phase = resource_map_pb2.WORKLOAD_PHASE_UNBOUND
                    for pod_index in range(pod_count):
                        pod = chain.pods.add(pod_index=pod_index)
                        pod.status.phase = resource_map_pb2.WORKLOAD_PHASE_UNBOUND
                        if chain_index * pod_count + pod_index < bound_count:
                            physical_occupancy.allocations.add(
                                job_id=job.job_id,
                                rank_id=rank.rank_id,
                                chain_id=chain.chain_id,
                                pod_index=pod_index,
                                accelerator_count=2,
                            )
                reservation = node_type.reserved_for_autoscaling.add(
                    job_id=job.job_id,
                    rank_id=rank.rank_id,
                    additional_chains=5 - chain_count,
                    pod_requirements=rank.pod_requirements,
                )
                reservation.additional_chains -= 1
                node_type.reserved_for_autoscaling.add(
                    job_id=job.job_id,
                    rank_id=rank.rank_id,
                    additional_chains=1,
                    pod_requirements=rank.pod_requirements,
                )
                stub = Mock()
                stub.GetCurrGlobalRM.return_value = response
                manager = ResourceMapManager(resource_map_stub=stub)
                snapshot = manager.snapshot_resource_map(tick=tick)

                self.assertEqual(
                    manager.schedulable_capacity_per_node("aws", "default", "gpu"), expected
                )
                self.assertEqual(manager.get_frozen_resource_map(), snapshot)
                stub.GetCurrGlobalRM.assert_called_once_with(
                    resource_map_service_pb2.GetCurrGlobalRMRequest()
                )

                rank.chains[-1].status.phase = resource_map_pb2.WORKLOAD_PHASE_FAILED
                for pod in rank.chains[-1].pods:
                    pod.status.phase = resource_map_pb2.WORKLOAD_PHASE_FAILED
                manager.snapshot_resource_map(tick=tick + 1)
                self.assertEqual(
                    manager.schedulable_capacity_per_node("aws", "default", "gpu"), expected
                )

                rank.status.phase = resource_map_pb2.WORKLOAD_PHASE_FAILED
                manager.snapshot_resource_map(tick=tick + 2)
                self.assertEqual(
                    manager.schedulable_capacity_per_node("aws", "default", "gpu"), expected
                )

                # Only removal from the operator spec cancels outstanding pod demand.
                rank.min_chains = rank.max_chains = 0
                node_type.ClearField("reserved_for_autoscaling")
                manager.snapshot_resource_map(tick=tick + 3)
                self.assertEqual(
                    manager.schedulable_capacity_per_node("aws", "default", "gpu"),
                    [8 - bound_count * 2] + [8] * (node_count - 1),
                )

    def test_schedulable_capacity_packs_largest_first_on_fullest_fitting_node(self):
        cases = [
            ("largest first", [4, 3], [2, 3, 4], [0, 0]),
            ("most allocated", [4, 4, 0], [4, 4], [0, 0, 8]),
            ("node order tie", [4, 4, 0], [4], [0, 4, 8]),
            ("fragmented", [4, 4], [8], None),
            ("overcommitted", [4, 4], [4, 4, 4], None),
        ]
        for label, allocated_counts, pending_counts, expected in cases:
            with self.subTest(label=label):
                response = resource_map_service_pb2.GetCurrGlobalRMResponse()
                cluster = response.global_resource_map.cluster_resource_maps.add(logical_counter=1)
                cluster.cluster.cluster_id = "aws"
                cluster.collected_at.FromJsonString("2026-11-19T10:00:00Z")
                response.global_resource_map.vector_clock["aws"] = 1
                node_type = cluster.capacity_pools.add(id="default").node_types.add(
                    id="gpu", accelerators_per_node=8, total_count=len(allocated_counts)
                )
                for index, count in enumerate(allocated_counts + pending_counts):
                    if count == 0:
                        continue
                    job = cluster.jobs.add(job_id=f"job-{index}")
                    job.status.phase = resource_map_pb2.WORKLOAD_PHASE_RUNNING
                    rank = job.ranks.add(rank_id=f"rank-{index}", min_chains=1, max_chains=1)
                    rank.status.phase = resource_map_pb2.WORKLOAD_PHASE_RUNNING
                    rank.pod_requirements.add(
                        pool_id="default", node_type_id="gpu", accelerator_count=count
                    )
                    chain = rank.chains.add(chain_id="chain-0")
                    chain.status.phase = resource_map_pb2.WORKLOAD_PHASE_UNBOUND
                    pod = chain.pods.add(pod_index=0)
                    pod.status.phase = resource_map_pb2.WORKLOAD_PHASE_UNBOUND
                    if index < len(allocated_counts):
                        node_type.in_use.add().allocations.add(
                            job_id=job.job_id,
                            rank_id=rank.rank_id,
                            chain_id=chain.chain_id,
                            pod_index=0,
                            accelerator_count=count,
                        )
                stub = Mock()
                stub.GetCurrGlobalRM.return_value = response
                manager = ResourceMapManager(resource_map_stub=stub)
                snapshot = manager.snapshot_resource_map(tick=42)

                if expected is None:
                    with self.assertRaisesRegex(ValueError, "committed .* pod cannot fit"):
                        manager.schedulable_capacity_per_node("aws", "default", "gpu")
                else:
                    self.assertEqual(
                        manager.schedulable_capacity_per_node("aws", "default", "gpu"), expected
                    )
                self.assertEqual(manager.get_frozen_resource_map(), snapshot)
                stub.GetCurrGlobalRM.assert_called_once_with(
                    resource_map_service_pb2.GetCurrGlobalRMRequest()
                )

    def test_live_resource_map_propagates_rpc_errors(self):
        stub = Mock()
        manager = ResourceMapManager(resource_map_stub=stub)
        error = RpcError("RM unavailable")
        stub.GetCurrGlobalRM.side_effect = error
        with self.assertRaises(RpcError) as raised:
            manager.snapshot_resource_map(tick=42)
        self.assertIs(raised.exception, error)
        stub.GetCurrGlobalRM.assert_called_once_with(
            resource_map_service_pb2.GetCurrGlobalRMRequest()
        )

    def test_omitted_draining_chain_keeps_its_allocation_without_double_counting(self):
        response = resource_map_service_pb2.GetCurrGlobalRMResponse()
        cluster = response.global_resource_map.cluster_resource_maps.add()
        cluster.cluster.cluster_id = "aws"
        node = cluster.capacity_pools.add(id="default").node_types.add(
            id="gpu", accelerators_per_node=8, total_count=1
        )
        job = cluster.jobs.add(job_id="job")
        rank = job.ranks.add(rank_id="rank", max_chains=1)
        rank.status.phase = resource_map_pb2.WORKLOAD_PHASE_RUNNING
        rank.pod_requirements.add(pool_id="default", node_type_id="gpu", accelerator_count=8)
        node.in_use.add().allocations.add(
            job_id="job", rank_id="rank", chain_id="draining", accelerator_count=8
        )
        stub = Mock()
        stub.GetCurrGlobalRM.return_value = response
        manager = ResourceMapManager(resource_map_stub=stub)
        manager.snapshot_resource_map(tick=1)
        self.assertEqual(manager.schedulable_capacity_per_node("aws", "default", "gpu"), [0])

        cluster.ClearField("jobs")
        manager.snapshot_resource_map(tick=2)
        self.assertEqual(manager.schedulable_capacity_per_node("aws", "default", "gpu"), [0])

        node.ClearField("in_use")
        manager.snapshot_resource_map(tick=3)
        self.assertEqual(manager.schedulable_capacity_per_node("aws", "default", "gpu"), [8])

    def test_live_job_and_rank_views_span_clusters(self):
        response = resource_map_service_pb2.GetCurrGlobalRMResponse()
        for cluster_id in ("aws", "gcp"):
            cluster = response.global_resource_map.cluster_resource_maps.add(logical_counter=1)
            cluster.cluster.cluster_id = cluster_id
            cluster.collected_at.FromJsonString("2026-11-19T10:00:00Z")
            response.global_resource_map.vector_clock[cluster_id] = 1
            node_type = cluster.capacity_pools.add(id="default").node_types.add(
                id="gpu", accelerator_model="H100", accelerators_per_node=8, total_count=2
            )
            job = cluster.jobs.add(job_id="shared")
            job.status.phase = resource_map_pb2.WORKLOAD_PHASE_RUNNING
            rank = job.ranks.add(rank_id=f"{cluster_id}-rank", min_chains=1, max_chains=3)
            rank.status.phase = resource_map_pb2.WORKLOAD_PHASE_RUNNING
            rank.pod_requirements.add(pool_id="default", node_type_id="gpu", accelerator_count=2)
            for chain_id, phase in (
                ("chain-0", resource_map_pb2.WORKLOAD_PHASE_RUNNING),
                ("chain-1", resource_map_pb2.WORKLOAD_PHASE_UNBOUND),
            ):
                chain = rank.chains.add(chain_id=chain_id)
                chain.status.phase = phase
                chain.pods.add(pod_index=0).status.phase = phase
            node_type.in_use.add().allocations.add(
                job_id=job.job_id,
                rank_id=rank.rank_id,
                chain_id="chain-0",
                pod_index=0,
                accelerator_count=2,
            )
            node_type.reserved_for_autoscaling.add(
                job_id=job.job_id,
                rank_id=rank.rank_id,
                additional_chains=1,
                pod_requirements=rank.pod_requirements,
            )
        aws = response.global_resource_map.cluster_resource_maps[0]
        aws.capacity_pools[0].node_types.add(
            id="l4-1", accelerator_model="L4", accelerators_per_node=1, total_count=4
        )
        aws.capacity_pools.add(id="spare").node_types.add(
            id="gpu", accelerators_per_node=8, total_count=1
        )
        spare_rank = aws.jobs[0].ranks.add(rank_id="spare-rank", min_chains=1, max_chains=1)
        spare_rank.status.phase = resource_map_pb2.WORKLOAD_PHASE_UNBOUND
        spare_rank.pod_requirements.add(pool_id="spare", node_type_id="gpu", accelerator_count=8)
        spare_chain = spare_rank.chains.add(chain_id="chain-0")
        spare_chain.status.phase = resource_map_pb2.WORKLOAD_PHASE_UNBOUND
        spare_chain.pods.add(pod_index=0).status.phase = resource_map_pb2.WORKLOAD_PHASE_UNBOUND
        for job_id, phase in (
            ("pending", resource_map_pb2.WORKLOAD_PHASE_UNBOUND),
            ("starting", resource_map_pb2.WORKLOAD_PHASE_STARTING),
            ("failed", resource_map_pb2.WORKLOAD_PHASE_FAILED),
        ):
            aws.jobs.add(job_id=job_id).status.phase = phase
        stub = Mock()
        stub.GetCurrGlobalRM.return_value = response
        manager = ResourceMapManager(resource_map_stub=stub)
        manager.snapshot_resource_map(tick=42)
        response.global_resource_map.Clear()

        self.assertEqual(
            manager.get_active_job_ids(),
            ["shared", "pending", "starting"],
        )
        self.assertEqual(manager.schedulable_capacity_per_node("aws", "default", "gpu"), [2, 8])
        self.assertEqual(
            manager.schedulable_capacity_per_node("aws", "default", "l4-1"), [1, 1, 1, 1]
        )
        self.assertEqual(manager.schedulable_capacity_per_node("gcp", "default", "gpu"), [2, 8])
        self.assertEqual(manager.schedulable_capacity_per_node("aws", "spare", "gpu"), [0])
        self.assertEqual(
            manager.get_capacity_summary("aws", "default"),
            {
                "gpu": {
                    "existing_nodes": 2,
                    "occupied_nodes": 1,
                    "total_accelerators": 16,
                    "allocated_accelerators": 2,
                    "unallocated_accelerators": 14,
                    "free_per_node": [6, 8],
                    "schedulable_capacity": [2, 8],
                },
                "l4-1": {
                    "existing_nodes": 4,
                    "occupied_nodes": 0,
                    "total_accelerators": 4,
                    "allocated_accelerators": 0,
                    "unallocated_accelerators": 4,
                    "free_per_node": [1, 1, 1, 1],
                    "schedulable_capacity": [1, 1, 1, 1],
                },
            },
        )
        rank = manager.get_rank_state("shared", "gcp-rank")
        self.assertEqual(rank.status.phase, resource_map_pb2.WORKLOAD_PHASE_RUNNING)
        self.assertEqual(rank.max_chains, 3)
        rank.Clear()
        chains = manager.get_rank_chains("shared", "gcp-rank")
        self.assertEqual([chain.chain_id for chain in chains], ["chain-0", "chain-1"])
        self.assertEqual(chains[1].status.phase, resource_map_pb2.WORKLOAD_PHASE_UNBOUND)
        self.assertEqual(chains[1].pods[0].status.phase, resource_map_pb2.WORKLOAD_PHASE_UNBOUND)
        chains[1].Clear()
        self.assertEqual(manager.get_rank_chains("shared", "gcp-rank")[1].chain_id, "chain-1")
        with self.assertRaises(KeyError):
            manager.get_rank_state("pending", "gcp-rank")
        with self.assertRaises(KeyError):
            manager.get_rank_chains("shared", "missing-rank")
        stub.GetCurrGlobalRM.assert_called_once_with(
            resource_map_service_pb2.GetCurrGlobalRMRequest()
        )


@unittest.skipUnless(
    os.environ.get("TEST_DATABASE_URL") and shutil.which("dbmate"),
    "Requires dbmate and TEST_DATABASE_URL pointing to local PostgreSQL",
)
class GlobalPlanningSnapshotPostgresTests(unittest.TestCase):
    def setUp(self):
        url = os.environ["TEST_DATABASE_URL"]
        parsed = urlsplit(url)
        self.assertIn(parsed.hostname, {"localhost", "127.0.0.1", "::1"})
        name = f"koi_snapshot_test_{uuid4().hex}"
        admin = psycopg.connect(url, autocommit=True)
        self.addCleanup(admin.close)
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
        self.addCleanup(admin.execute, sql.SQL("DROP DATABASE {}").format(sql.Identifier(name)))
        database_url = urlunsplit(parsed._replace(path=f"/{name}"))
        subprocess.run(
            [
                "dbmate",
                "--no-dump-schema",
                "--migrations-dir",
                str(Path(__file__).resolve().parents[2] / "db" / "migrations"),
                "migrate",
                "--strict",
            ],
            env={**os.environ, "DATABASE_URL": database_url},
            check=True,
            timeout=60,
        )
        self.pool = self.enterContext(postgres_pool(database_url))

    def test_global_snapshot_joins_database_and_rm_once_per_tick(self):
        kinds = {
            "shared": "online",
            "starting": "online",
            "unbound": "online",
            "waiting": "online",
            "batch": "batch",
            "failed": "online",
            "retired": "batch",
            "unreported": "batch",
        }
        running = resource_map_pb2.WORKLOAD_PHASE_RUNNING
        starting = resource_map_pb2.WORKLOAD_PHASE_STARTING
        unbound = resource_map_pb2.WORKLOAD_PHASE_UNBOUND
        failed = resource_map_pb2.WORKLOAD_PHASE_FAILED
        rank_rows = [
            ("aws", "shared", "aws-rank", 3, running),
            ("gcp", "shared", "gcp-rank", 2, running),
            ("aws", "starting", "starting-rank", 2, starting),
            ("aws", "unbound", "unbound-rank", 1, unbound),
            ("aws", "batch", "batch-aws", 2, running),
            ("gcp", "batch", "batch-gcp", 2, running),
            ("aws", "failed", "failed-rank", 1, failed),
        ]
        response = resource_map_service_pb2.GetCurrGlobalRMResponse()
        clusters = {}
        for cluster_id, counter in (("aws", 10), ("gcp", 20)):
            cluster = response.global_resource_map.cluster_resource_maps.add(
                logical_counter=counter
            )
            cluster.cluster.cluster_id = cluster_id
            cluster.collected_at.FromJsonString("2026-11-19T10:00:00Z")
            response.global_resource_map.vector_clock[cluster_id] = counter
            cluster.capacity_pools.add(id="default").node_types.add(
                id="gpu", accelerators_per_node=8, total_count=4
            )
            clusters[cluster_id] = cluster
        for cluster_id, job_id, rank_id, maximum, phase in rank_rows:
            job = clusters[cluster_id].jobs.add(
                job_id=job_id,
                workload_kind=(
                    resource_map_pb2.WORKLOAD_KIND_BATCH
                    if kinds[job_id] == "batch"
                    else resource_map_pb2.WORKLOAD_KIND_ONLINE
                ),
            )
            job.status.phase = phase
            desired = maximum if kinds[job_id] == "batch" else 1
            if rank_id == "aws-rank":
                desired = 2
            rank = job.ranks.add(rank_id=rank_id, min_chains=desired, max_chains=maximum)
            rank.status.phase = phase
            rank.runtime.engine = "sglang"
            rank.pod_requirements.add(pool_id="default", node_type_id="gpu", accelerator_count=2)
            node_type = clusters[cluster_id].capacity_pools[0].node_types[0]
            for index in range(desired):
                chain = rank.chains.add(chain_id=f"chain-{index}")
                chain.status.phase = phase
                chain.pods.add(pod_index=0).status.phase = phase
                if phase == running:
                    node_type.in_use.add().allocations.add(
                        job_id=job_id,
                        rank_id=rank_id,
                        chain_id=chain.chain_id,
                        pod_index=0,
                        accelerator_count=2,
                    )
            if maximum > desired:
                node_type.reserved_for_autoscaling.add(
                    job_id=job_id,
                    rank_id=rank_id,
                    additional_chains=maximum - desired,
                    pod_requirements=rank.pod_requirements,
                )
        with self.pool.connection() as conn, conn.transaction():
            conn.execute(
                "INSERT INTO model_architecture (model_id, num_attn_heads) VALUES ('model', 64)"
            )
            for engine in ("vllm", "sglang"):
                conn.execute(
                    "INSERT INTO job_engine_defaults (model_id, engine_name, max_num_seq) VALUES (%s, %s, %s)",
                    ("model", engine, Jsonb([{"gpu_type": "H100", "value": 128}])),
                )
            conn.execute("DELETE FROM hardware_catalog")
            conn.execute(
                "INSERT INTO hardware_catalog (cloud_name, catalog) VALUES (%s, %s)",
                ("aws", Jsonb({"marker": "original"})),
            )
            for job_id, kind in kinds.items():
                status = "queued"
                if job_id == "retired":
                    status = "finished"
                elif job_id == "unreported":
                    status = "pending"
                conn.execute(
                    "INSERT INTO jobs (job_id, kind, status, model_id) VALUES (%s, %s, %s, 'model')",
                    (job_id, kind, status),
                )
            for cluster_id, job_id, rank_id, maximum, _ in rank_rows:
                conn.execute(
                    "INSERT INTO placement (job_id, rank_id, cluster_id, pool_id, node_type_id, "
                    "tensor_parallelism, pipeline_parallelism, max_chains, rank_traffic_share) "
                    "VALUES (%s, %s, %s, 'default', 'gpu', 2, 1, %s, 1)",
                    (job_id, rank_id, cluster_id, maximum),
                )
            for tick, job_id in (
                (38, "shared"),
                (39, "shared"),
                (41, "shared"),
                (42, "shared"),
                (40, "retired"),
            ):
                conn.execute(
                    "INSERT INTO master_table (tick, job_id, rank_id, rank_status, reasoning, evidence_env_label) "
                    "VALUES (%s, %s, 'prior-rank', 'failed', '', '{reserved,aws,region,zone,H100}')",
                    (tick, job_id),
                )
            conn.execute(
                "ALTER TABLE placement ADD COLUMN unrelated_note TEXT DEFAULT 'not a launch setting'"
            )
            conn.execute(
                "UPDATE placement SET engine_name = 'vllm', engine_version = 'test-version', "
                "min_chains = 2, max_model_len = 8192, max_num_seq = 64, gpu_mem_util = 0.85, "
                "extra_args = ARRAY['--enable-prefix-caching'], misc_kubernetes_labels = ARRAY['purpose=test'] "
                "WHERE rank_id = 'aws-rank'"
            )
        stub = Mock()
        stub.GetCurrGlobalRM.return_value = response
        manager = ResourceMapManager(pool=self.pool, resource_map_stub=stub)
        resource_map = manager.snapshot_resource_map(tick=42)
        snapshot = manager.snapshot_resource_state(tick=42)
        self.assertEqual(snapshot.resource_map, resource_map)
        self.assertEqual(snapshot.tick, 42)
        self.assertIsNotNone(snapshot.captured_at.tzinfo)
        self.assertEqual(dict(snapshot.resource_map.vector_clock), {"aws": 10, "gcp": 20})
        self.assertEqual(
            {job_id: view.job["status"] for job_id, view in snapshot.job_intents.items()},
            {
                "shared": "running",
                "starting": "pending",
                "unbound": "pending",
                "waiting": "queued",
                "batch": "running",
                "failed": "failed",
                "unreported": "pending",
            },
        )
        self.assertEqual(manager.get_waiting_job_ids(), ["unreported", "waiting"])
        shared = manager.get_job_detail("shared")
        self.assertEqual(set(shared.ranks), {"aws-rank", "gcp-rank"})
        self.assertEqual(shared.job["kind"], "online")
        self.assertNotIn("user_id", shared.job)
        self.assertNotIn("job_features", shared.job)
        self.assertEqual(
            manager.get_placement("shared", "gcp-rank"),
            Placement(
                "gcp",
                "default",
                "gpu",
                tensor_parallelism=2,
                pipeline_parallelism=1,
                min_chains=1,
                max_chains=2,
                rank_id="gcp-rank",
                rank_traffic_share=1.0,
            ),
        )
        self.assertEqual(manager.get_placement("batch", "batch-gcp").min_chains, 2)
        self.assertEqual(shared.ranks["aws-rank"].resource_state.runtime.engine, "sglang")
        intent = shared.ranks["aws-rank"].placement
        self.assertEqual((intent.min_chains, intent.max_chains), (2, 3))
        self.assertEqual(intent.engine_name, "vllm")
        self.assertEqual(intent.engine_version, "test-version")
        self.assertEqual(intent.max_model_len, 8192)
        self.assertEqual(intent.max_num_seq, 64)
        self.assertEqual(intent.gpu_mem_util, 0.85)
        self.assertEqual(intent.extra_args, ["--enable-prefix-caching"])
        self.assertEqual(intent.misc_kubernetes_labels, ["purpose=test"])
        self.assertNotIn("unrelated_note", intent.to_dict())
        self.assertIsNone(shared.ranks["aws-rank"].planning.predicted_y)
        self.assertEqual(
            set(snapshot.model_catalogs["model"]["engine_defaults"]), {"vllm", "sglang"}
        )
        self.assertEqual(snapshot.hardware_catalog, {"aws": {"marker": "original"}})
        self.assertEqual([row["tick"] for row in snapshot.recent_rank_failures], [39, 41])
        with self.pool.connection() as conn:
            self.assertEqual(
                conn.execute("SELECT status FROM jobs WHERE job_id = 'shared'").fetchone()[
                    "status"
                ],
                "queued",
            )
            conn.execute(
                "UPDATE job_engine_defaults SET max_num_seq = %s WHERE model_id = 'model'",
                (Jsonb([{"gpu_type": "H100", "value": 256}]),),
            )

        snapshot.resource_map.Clear()
        snapshot.job_intents["shared"].job["kind"] = "changed"
        shared.ranks["aws-rank"].resource_state.Clear()
        snapshot.model_catalogs.clear()
        with patch.object(self.pool, "connection", side_effect=AssertionError("same-tick DB read")):
            repeated = manager.snapshot_resource_state(tick=42)
            self.assertEqual(repeated.resource_map, resource_map)
            self.assertEqual(manager.get_job_detail("shared").job["kind"], "online")
            self.assertEqual(manager.get_placement("shared", "aws-rank").max_chains, 3)
            self.assertEqual(manager.get_waiting_job_ids(), ["unreported", "waiting"])
            self.assertEqual(
                repeated.model_catalogs["model"]["engine_defaults"]["vllm"]["max_num_seq"][0][
                    "value"
                ],
                128,
            )
            with self.assertRaisesRegex(RuntimeError, "tick 43"):
                manager.snapshot_resource_state(tick=43)
        stub.GetCurrGlobalRM.assert_called_once_with(
            resource_map_service_pb2.GetCurrGlobalRMRequest()
        )

        manager.reconcile_job_statuses(repeated)
        for cluster in clusters.values():
            index = next(i for i, job in enumerate(cluster.jobs) if job.job_id == "batch")
            del cluster.jobs[index]
            cluster.logical_counter += 1
            response.global_resource_map.vector_clock[cluster.cluster.cluster_id] = (
                cluster.logical_counter
            )

        partial_response = resource_map_service_pb2.GetCurrGlobalRMResponse()
        partial_response.global_resource_map.cluster_resource_maps.add().CopyFrom(clusters["aws"])
        partial_response.global_resource_map.vector_clock["aws"] = clusters["aws"].logical_counter
        stub.GetCurrGlobalRM.return_value = partial_response
        manager.snapshot_resource_map(tick=43)
        with self.assertRaisesRegex(RuntimeError, "planning inputs"):
            manager.get_job_detail("shared")
        partial = manager.snapshot_resource_state(tick=43)
        self.assertEqual(partial.dead_clusters, {"gcp"})
        self.assertIn("aws", partial.uncertain_clusters)
        self.assertTrue(partial.job_intents["batch"].held)
        manager.reconcile_job_statuses(partial)

        # Missing ranks on present clusters cannot finish a batch, even after restart.
        stub.GetCurrGlobalRM.return_value = response
        manager = ResourceMapManager(pool=self.pool, resource_map_stub=stub)
        manager.snapshot_resource_map(tick=44)
        completed = manager.snapshot_resource_state(tick=44)
        self.assertTrue(completed.job_intents["batch"].held)
        self.assertIn("batch", {view.job["job_id"] for view in completed.active_jobs()})
        self.assertEqual(
            completed.model_catalogs["model"]["engine_defaults"]["vllm"]["max_num_seq"][0]["value"],
            256,
        )
        self.assertEqual(stub.GetCurrGlobalRM.call_count, 3)
        manager.reconcile_job_statuses(completed)
        with self.pool.connection() as conn:
            statuses = {
                row["job_id"]: row["status"]
                for row in conn.execute("SELECT job_id, status FROM jobs")
            }
        self.assertEqual(statuses["shared"], "pending")
        self.assertEqual(statuses["starting"], "pending")
        self.assertEqual(statuses["unbound"], "pending")
        self.assertEqual(statuses["batch"], "pending")
        self.assertEqual(statuses["waiting"], "queued")
        self.assertEqual(statuses["failed"], "failed")
        self.assertEqual(statuses["unreported"], "pending")


if __name__ == "__main__":
    unittest.main()
