"""S0 checks the operator's last desired rank set before admitting a cluster to search."""

from collections import defaultdict


def check_clusters(clusters, placements, expected_ranks, committed_tick):
    """TDCP expires old reports. Koi checks them against committed intent."""
    expected = defaultdict(set)
    for key in expected_ranks:
        expected[placements[key].cluster_id].add(key)
    dead = expected.keys() - {c.cluster.cluster_id for c in clusters}
    holds = {}
    for cluster in clusters:
        cid = cluster.cluster.cluster_id
        reason = _mismatch(cluster, placements, expected[cid], committed_tick)
        if reason:
            holds[cid] = reason
    return holds, dead


def _mismatch(cluster, placements, expected, committed_tick):
    # current_tick means seen, not applied. Check the actual rank shapes as well.
    if committed_tick is not None and cluster.current_tick != committed_tick:
        return f"expected plan {committed_tick}, operator saw {cluster.current_tick}"

    cid = cluster.cluster.cluster_id
    seen = set()
    for job in cluster.jobs:
        for rank in job.ranks:
            if not rank.max_chains:  # Status-only entry while removed pods drain.
                continue
            key = job.job_id, rank.rank_id
            p = placements.get(key)
            if key in seen or p is None or p.cluster_id != cid:
                return f"unknown or conflicting rank {key}"
            seen.add(key)
            if (rank.min_chains, rank.max_chains) != (p.min_chains, p.max_chains):
                return f"chain bounds differ for {key}"
            stage = p.pool_id, p.node_type_id, p.tensor_parallelism
            pods = [(r.pool_id, r.node_type_id, r.accelerator_count) for r in rank.pod_requirements]
            if len(pods) != p.pipeline_parallelism or any(pod != stage for pod in pods):
                return f"missing or conflicting pod requirements for {key}"

    if seen != expected:
        return "reported ranks differ from the committed plan"
    return None
