"""Small, explicit TDCP fixtures shared by planner smoke tests."""

import math
from datetime import UTC, datetime

from src.core.models import (
    Placement,
    RankPlanningMetadata,
    RankPlanningView,
)
from src.system.infra.resource_map import GlobalPlanningSnapshot, JobPlanningView
from tandemn.resourcemap.v1alpha1 import global_resource_map_pb2, resource_map_pb2


def rank(
    *,
    cluster="c",
    pool="default",
    node="gpu",
    tp=1,
    pp=1,
    maximum=1,
    minimum=1,
    rank_id=None,
    mechanism_id="M_test",
    rank_traffic_share=1.0,
    planning=None,
    **launch,
):
    return RankPlanningView(
        placement=Placement(
            cluster,
            pool,
            node,
            tp,
            pp,
            maximum,
            minimum,
            rank_id=rank_id,
            rank_traffic_share=rank_traffic_share,
            **launch,
        ),
        planning=RankPlanningMetadata(mechanism_id=mechanism_id, **(planning or {})),
    )


def resource_map(*, clusters=("c",), width=8, count=2):
    result = global_resource_map_pb2.GlobalResourceMap()
    for cluster_id in clusters:
        cluster = result.cluster_resource_maps.add(logical_counter=1)
        cluster.cluster.cluster_id = cluster_id
        cluster.cluster.provider = "aws"
        cluster.cluster.region = "r"
        cluster.collected_at.FromJsonString("2026-11-19T10:00:00Z")
        cluster.capacity_pools.add(id="default").node_types.add(
            id="gpu",
            instance_type="p5",
            accelerator_model="H100",
            accelerators_per_node=width,
            total_count=count,
            price_per_node_hour="2",
            zone="z",
            availability_model=resource_map_pb2.AVAILABILITY_MODEL_RESERVED,
            intra_node_interconnect="NVLink",
        )
        result.vector_clock[cluster_id] = 1
    return result


def observe(
    rm,
    job_id,
    proposed,
    *,
    chains=1,
    bound=1,
    kind="online",
    phase=resource_map_pb2.WORKLOAD_PHASE_RUNNING,
):
    cluster = next(
        c for c in rm.cluster_resource_maps if c.cluster.cluster_id == proposed.placement.cluster_id
    )
    job = next((j for j in cluster.jobs if j.job_id == job_id), None)
    if job is None:
        job = cluster.jobs.add(
            job_id=job_id,
            workload_kind=(
                resource_map_pb2.WORKLOAD_KIND_BATCH
                if kind == "batch"
                else resource_map_pb2.WORKLOAD_KIND_ONLINE
            ),
        )
    job.status.phase = phase
    state = job.ranks.add(
        rank_id=proposed.placement.rank_id,
        min_chains=proposed.placement.min_chains,
        max_chains=proposed.placement.max_chains,
    )
    state.status.phase = phase
    state.runtime.engine = "vllm"
    for _ in range(proposed.placement.pipeline_parallelism):
        state.pod_requirements.add(
            pool_id=proposed.placement.pool_id,
            node_type_id=proposed.placement.node_type_id,
            accelerator_count=proposed.placement.tensor_parallelism,
        )
    node = next(
        n
        for p in cluster.capacity_pools
        if p.id == proposed.placement.pool_id
        for n in p.node_types
        if n.id == proposed.placement.node_type_id
    )
    for index in range(chains):
        chain = state.chains.add(chain_id=f"{proposed.placement.rank_id}-chain-{index}")
        chain.status.phase = phase
        for pod_index, requirement in enumerate(state.pod_requirements):
            chain.pods.add(pod_index=pod_index).status.phase = phase
            if index < bound:
                occupied = next(
                    (
                        o
                        for o in node.in_use
                        if sum(a.accelerator_count for a in o.allocations)
                        + requirement.accelerator_count
                        <= node.accelerators_per_node
                    ),
                    None,
                )
                if occupied is None:
                    occupied = node.in_use.add()
                occupied.allocations.add(
                    job_id=job_id,
                    rank_id=proposed.placement.rank_id,
                    chain_id=chain.chain_id,
                    pod_index=pod_index,
                    accelerator_count=requirement.accelerator_count,
                )
    if proposed.placement.max_chains > chains:
        node.reserved_for_autoscaling.add(
            job_id=job_id,
            rank_id=proposed.placement.rank_id,
            additional_chains=proposed.placement.max_chains - chains,
            pod_requirements=state.pod_requirements,
        )
    return state


def snapshot(jobs=None, *, rm=None, tick=1):
    rm = rm if rm is not None else resource_map()
    records = jobs if jobs is not None else {"job": {"kind": "online", "status": "queued"}}
    views = {}
    for job_id, values in records.items():
        views[job_id] = JobPlanningView(
            {
                "job_id": job_id,
                "model_id": "model",
                "kind": "online",
                "status": "queued",
                "request_arrival_rate": 1.0,
                "isl_token_avg": 100.0,
                "osl_token_avg": 100.0,
                "total_token_budget": 1000,
                "deadline_hrs": 1.0,
                "priority_class": "STANDARD",
                **values,
            },
            {},
        )
    for cluster in rm.cluster_resource_maps:
        for job in cluster.jobs:
            view = views[job.job_id]
            view.job["status"] = "pending" if job.status.phase in (1, 2) else "running"
            for state in job.ranks:
                req = state.pod_requirements[0]
                proposed = rank(
                    cluster=cluster.cluster.cluster_id,
                    pool=req.pool_id,
                    node=req.node_type_id,
                    tp=req.accelerator_count,
                    pp=len(state.pod_requirements),
                    maximum=state.max_chains,
                    minimum=state.min_chains,
                    rank_id=state.rank_id,
                )
                proposed.resource_state = state
                view.ranks[state.rank_id] = proposed
    models = {
        view.job["model_id"]: {
            "model_id": view.job["model_id"],
            "num_attn_heads": 8,
            "num_kv_heads": 8,
            "num_hidden_layers": 16,
            "model_params_b": 7.0,
            "weight_dtype": "float16",
            "weight_quantization_bits": 16,
            "engine_defaults": {
                "vllm": {
                    "engine_name": "vllm",
                    "max_model_len": 1024,
                    "gpu_mem_util": 0.9,
                    "max_num_seq": 128,
                    "max_num_batched_tokens": 2048,
                    "block_size": 16,
                }
            },
        }
        for view in views.values()
    }
    hardware = {
        "aws": {
            "regions": [
                {
                    "cloud": "aws",
                    "region": "r",
                    "instance_types": [
                        {
                            "instance_type": "p5",
                            "accelerators": [
                                {
                                    "kind": "gpu",
                                    "name": "H100",
                                    "count": 8,
                                    "memory_mib_each": 81920,
                                    "gpu_bandwidth_gbps": 3350,
                                    "gpu_tflops_fp16": 989.5,
                                }
                            ],
                        }
                    ],
                }
            ]
        }
    }
    return GlobalPlanningSnapshot(tick, datetime.now(UTC), rm, views, models, hardware, [])


def planning_snapshot(
    tick, resources, active_jobs, pending_jobs, *, model_catalogs, hardware_catalog
):
    """Build actual TDCP messages from the existing tests' compact capacity descriptors."""
    rm = global_resource_map_pb2.GlobalResourceMap()
    clusters, node_types, free_by_target = {}, {}, {}
    views = {}
    rank_observations = []
    for rows, status in ((active_jobs, "running"), (pending_jobs, "queued")):
        for source in rows:
            record = dict(source.get("job", source))
            record.pop("ranks", None)
            record["status"] = record.get("status", status)
            record.setdefault("kind", "online")
            record.setdefault("model_id", "model")
            views[record["job_id"]] = JobPlanningView(record, {})
            if status == "running":
                rank_observations.extend(
                    (record["job_id"], item) for item in source.get("ranks", [])
                )
    for label, info in resources.items():
        label = "|".join(label) if isinstance(label, tuple) else label
        cluster = rm.cluster_resource_maps.add(logical_counter=1)
        cluster.cluster.cluster_id = label
        parts = label.split("|")
        cluster.cluster.provider = parts[1] if len(parts) == 5 else "aws"
        cluster.cluster.region = parts[2] if len(parts) == 5 else "r"
        clusters[label] = cluster
        rm.vector_clock[label] = 1
        pool = cluster.capacity_pools.add(id="default")
        pools = info.get("pools") or [
            {
                "instance_type": "p5",
                "gpus_per_instance": max(1, info.get("total", info.get("free", 8))),
                "free": info.get("free", 0),
            }
        ]
        for spec in pools:
            width = spec.get("gpus_per_instance", spec.get("gpus_per_unit", 1))
            free = spec.get(
                "free",
                spec.get("free_instances", info.get("free", 0) / width if len(pools) == 1 else 0)
                * width,
            )
            free = int(free)
            count = spec.get("total_instances", math.ceil(spec.get("total", free) / width))
            node = pool.node_types.add(
                id=spec["instance_type"],
                instance_type=spec["instance_type"],
                accelerator_model=info.get("gpu_type", parts[-1] if len(parts) == 5 else "H100"),
                accelerators_per_node=width,
                total_count=count,
                zone=parts[3] if len(parts) == 5 else "z",
                intra_node_interconnect=spec.get("fabric_type", "NVLink"),
                price_per_node_hour=str(spec.get("price_per_instance_hour", 2)),
                availability_model=resource_map_pb2.AVAILABILITY_MODEL_RESERVED,
            )
            target = (label, "default", node.id)
            node_types[target], free_by_target[target] = node, free
    committed = {}
    for jid, observation in rank_observations:
        proposed = RankPlanningView.from_dict(
            {key: observation[key] for key in ("placement", "planning") if key in observation},
            job_kind=views[jid].job["kind"],
        )
        rid = proposed.placement.rank_id or f"{jid}-rank-{len(views[jid].ranks)}"
        proposed.placement = Placement(**{**proposed.placement.to_dict(), "rank_id": rid})
        label, _, node_id = proposed.placement.target
        if label not in clusters:
            cluster = rm.cluster_resource_maps.add()
            cluster.cluster.cluster_id = label
            cluster.cluster.provider, cluster.cluster.region = "aws", "r"
            cluster.capacity_pools.add(id="default")
            clusters[label] = cluster
        if proposed.placement.target not in node_types:
            node = (
                clusters[label]
                .capacity_pools[0]
                .node_types.add(
                    id=node_id,
                    instance_type=node_id,
                    accelerator_model="H100",
                    accelerators_per_node=max(8, proposed.placement.tensor_parallelism),
                    total_count=proposed.placement.max_chains,
                )
            )
            node_types[proposed.placement.target] = node
            free_by_target[proposed.placement.target] = 0
        phase = observation.get("phase", resource_map_pb2.WORKLOAD_PHASE_RUNNING)
        chains = observation.get("observed_chains", proposed.placement.max_chains)
        bound = observation.get(
            "bound_chains",
            chains if phase == resource_map_pb2.WORKLOAD_PHASE_RUNNING else 0,
        )
        state = observe(
            rm,
            jid,
            proposed,
            chains=chains,
            bound=bound,
            kind=views[jid].job["kind"],
            phase=phase,
        )
        chain_ids = observation.get("chain_ids") or []
        for index, chain in enumerate(state.chains):
            old_id = chain.chain_id
            chain.chain_id = chain_ids[index] if index < len(chain_ids) else f"{rid}_chain_{index}"
            for occupied in node_types[proposed.placement.target].in_use:
                for allocation in occupied.allocations:
                    if allocation.rank_id == rid and allocation.chain_id == old_id:
                        allocation.chain_id = chain.chain_id
        proposed.resource_state = state
        views[jid].ranks[rid] = proposed
        committed[proposed.placement.target] = (
            committed.get(proposed.placement.target, 0) + proposed.placement.total_gpus()
        )
    for target, node in node_types.items():
        used = max(
            0,
            node.total_count * node.accelerators_per_node
            - free_by_target[target]
            - committed.get(target, 0),
        )
        while used:
            occupied = next(
                (
                    o
                    for o in node.in_use
                    if sum(a.accelerator_count for a in o.allocations) < node.accelerators_per_node
                ),
                None,
            )
            if occupied is None:
                occupied = node.in_use.add()
            amount = min(
                used,
                node.accelerators_per_node - sum(a.accelerator_count for a in occupied.allocations),
            )
            occupied.allocations.add(job_id="other-work", accelerator_count=amount)
            used -= amount
    models = {
        mid: {
            **values,
            "engine_defaults": values.get(
                "engine_defaults", {values.get("engine_name", "vllm"): dict(values)}
            ),
        }
        for mid, values in model_catalogs.items()
    }
    hardware = hardware_catalog
    if "regions" in hardware:
        hardware = {hardware.get("cloud", "aws"): hardware}
    return GlobalPlanningSnapshot(tick, datetime.now(UTC), rm, views, models, hardware, [])
