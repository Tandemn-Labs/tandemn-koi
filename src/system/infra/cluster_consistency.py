"""S0 checks the operator's last desired rank set before admitting a cluster to search."""

from collections import defaultdict


def check_clusters(clusters, placements, committed_tick):
    """TDCP expires old reports. Koi checks them against committed intent."""
    expected = defaultdict(set)
    for key, placement in placements.items():
        expected[placement.cluster_id].add(key)
    dead = expected.keys() - {c.cluster.cluster_id for c in clusters}
    holds = {}
    for cluster in clusters:
        cid = cluster.cluster.cluster_id
        reason = _mismatch(cluster, placements, expected[cid], committed_tick)
        if reason:
            holds[cid] = reason
    return holds, dead


def _mismatch(cluster, placements, expected, committed_tick):
    # An operator may legitimately lag behind Koi's planning clock.
    # Only a revision ahead of Koi's committed history is unexpected.
    if committed_tick is not None and cluster.current_tick > committed_tick:
        return (
            f"operator saw plan {cluster.current_tick}, latest committed plan is {committed_tick}"
        )

    # TODO (hetarth): this logic seems a bit redundant - we can trim it
    # we trust the operator to report a lot of stuff properly. The biggest check should be'
    # current_tick > committed_tick or no RM is present. Rest is OK!
    # this will lead to even more simplification of check_clusters - consider moving to RM.py

    # TODO (hetarth): TDCP/RM/Operator feedback during plan rejection.
    #  Otherwise Koi can get blind for the ByteDance case.
    #  Without explicit feedback a rejected plan and a delayed plan would look the same.
    #  Plan ACKing is missing in the RM from the operators. That needs to be added.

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
