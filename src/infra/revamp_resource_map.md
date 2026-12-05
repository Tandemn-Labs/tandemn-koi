Some pointers before we get started -
- "what about existing users/database records/functions". You do not have to care too much about existing users or making changes that are backward compatible. The whole objective of this edit is to take the Koi's algorithm from a research setup into a full fledged distributed system which is production ready.
- https://docs.tandemn.com/architecture/koi/ and  https://docs.tandemn.com/architecture/tandemn-architecture/ have pictures that show and explain the overall architecture of what we are building. Tandemn's Planner Koi is one thing and Tandemn's Control Plane is another. Both architectures are present in the above links.
- The Research that we have published is https://arxiv.org/pdf/2610.24355. Read it and absorb it. All of our edits are supposed to be taking this repository which acted as the research behind this paper into pointer 2, which is the actual systemm design of a production ready distributed systems software.
- This PR is focused only on migrating the past research-based, in tandemn-store resource map, into a more detailed, more LIVE resource map that Koi- the planner, is sourcing from the Resource Map Service. A good contract definition of the resource map is preset here -> https://github.com/Tandemn-Labs/tdcp/tree/master/proto/tandemn/resourcemap/v1alpha1
- The GLOBAL RESOURCE MAP contains multiple clusters, but they all are GOVERNED By the same agent and agent tools (koi - brain). So, always remember, there is ONE KOI FOR ALL CLUSTERS, and not ONE KOI PER CLUSTER. Ranks and Rank IDs are NOT UNIQUE to each cluster gfiven that rank_id is created by Koi itself.
- There is NO user_id in koi. There is ONE KOI FOR ALL USERS. So a thing called user_id should never be present in our algorithm.
- Koi's logical heirarchy is Job -> Rank -> Chain -> GPU. Alternate names of Chain is Replica. One Deployment can be loosely translated into Multiple Ranks contributing to one Job. Each Rank contains only homogenous chains i.e. all chains within a rank are the same and replicas of each other. However, A job can have multiple ranks across multiple clusters/regions but they all contribute towards one job's progress. Different Ranks clubbed together are called "Ladders" but thats more of a business word / informal word rather than an engineering variable.
As long as the algorithmic logic is sound and similar to the paper, we should not be too attached to the existing code.
- Must remember rule: One Pod can run one one machine. Even for PP>1 machines (either LWS/PodCliqueSet) use one pod per node, but they just work together in a gang. This is less related to the repository, more related to how K8s work. If the PP>1 is happening in the same node, then there will be two pods in one node. All I mean to say here is that One pod cannot run on two or more nodes.
- The legacy implementation has been highly vibe coded to the point a lot of the code is SLOPPY and is not of good quality, not readable and hacky. We are aiming for really good and maintainable code. It is currently not modular. We need to make it very modular. Especially treat the agent tools as heavily slopped and it probably has dead code and hacked code.
- This redesign is kind of complicated for the reason that even the ResourceMap has changed PLUS the schema is also new koi/db/migrations/20261109000000_initial_schema.sql over here.
- The library is ridden with many loose datastructures. Treat koi/db/migrations/20261109000000_initial_schema.sql as a good starting point of a schema. Even this is ok for job submission /home/orange/Desktop/tandemn/koi/src/api/schemas.py and then there is the new resource map of course.
- The observed placement and planned placement will be the same. If koi decides that there is a placement that needs to be provided for some submitted jobs -> it is bound to be the same as the observed. Either the operator is able to reconcile that placement and the same suggested one comes up, or, the plan is completely rejected. That is OUT OF THE SCOPE of this PR and that behavior. But for now, assume that it is the same one as the suggested.
- <- !!! Very important point !!! -> Intent wise - Koi's scheduling for online jobs is that it describes a min and max replica count (example min_chains = 1; max_chains = 5; as seen in the resource map). When the plan is being brought up, Koi kind of wants to see that entire autoscaling group "occupied". Even if one replica is up, or 3 are up, and some are either pending or some are still reserved for autoscaling, to koi and the function that koi's agent imports from the resource_map.py should return something like "hey - all 5 chain's resources are NOT available, find capacity somewhere else". That is the business logic. Koi treats a rank’s maximum autoscaling footprint as committed capacity. Running, pending, and future autoscaling chains are portions of that same commitment. That capacity is unavailable to other placements.
- An AI Agent always urges to split resource_map.py into src/infra/resource_capacity.py as well which will take care of resource simulation from plan and demand checking etc. Not needed for now. The AI Agent also wants me to split agent tools into resource_tools, budget_tools and placement_tools. Not in the scope of this PR, maybe later.
- Execute and change things part by part and let me review changes in between. Something like this -> Some Logic Change, Test case change, wait for my review, continue.... It does not necessarily have to be function by function but more like scoped to "something" which can be a bit more than a function. A Functional change i guess.
- The code changes should be AS MINIMAL as possible, and keep it very readable. This PR Should be more reductive than additive.
- The Resource Map is pre-validated, limit the Error Handling on Koi side and trust that the RM Service will give you validated RMs

## PR boundary and agreed contracts

**This PR:**
1 - Live Resource Map on the resource_map.py surface.
2 - Agent/Agent Tools/FSM states that interact with the live resource map.
3 - models.py - for the data structures of Rank/RankSpec etc.
4 - Include the necessary changes to validator.py, and deployment_x.py so they work with the new placement format and frozen snapshot.
5 - Creating the TDCP bindings. Protobuf message classes and gRPC client stubs so that the new Resource Map has a place to originate from. Do this as STEP 1. The bindings should be generated in TDCP repo and all it's code should be there. Koi will IMPORT those from tdcp. (from tdcp import ____ something).

**Not in this PR:**
1 - RM Service in TDCP. THAt will be implemented outside the scope of this repository.
2 - Any Edits in Telemetry/Metrics/Metric Adapters
3 - Any Edits in Learning/Surrogate(prediction)/cost
4 - If there are edits that NEED to be done, as the resource map changed, in any of the above mentioned components/files, a proper .md file needs to be made with TODOs clealy delineated for them. In certain cases we will just edit things if the edit is small.
5 - Any edits in EvidenceRow - it is a part of the next PR.
6 - The AI Agent also wants me to split agent tools into resource_tools, budget_tools and placement_tools. Not in the scope of this PR, maybe later.
7 - Team based priority and pool-restrictions are not a part of this PR. That is a feature that will be added in coming PRs.
8 - The RM Client should not be created in the runner.py. We will revisit it again.

## Motivation for removing the existing resource map behavior

1 - The biggest problem we had in the legacy tandemn store based resource map was that it had a static resource map and koi was internally tracking the state of all resources. Even though that was a good practice for planning and we need to keep that capability to some extent - the problem was that, we did not let the cluster actually tell us about the live state of the cluster. Each cluster works deifferently and the way kubernetes does bin packing and multiple jobs can run in a single node. What we were doing in legacy version was - in the internal resource_map.py, for example, when we had two jobs, we were reserving TWO NODES separately and koi's next turns would think that two nodes were fully occupied. What ended up happening downstream was that K8s saw the two pods and decided to place them onto single node (as they could satisfy the requirements.). That lead to a SPLIT BRAIN in scheduling. Internal Koi's RM thought 2 nodes were occupied - but only one was actually occupied. Even if the agent and agent tools are doing the legacy scheduling- its ok, not a part of the current PR Migration, but it's intent should atleast not be on the resource_map.py side.
2 - Replica/Chain liveness was coming from multiple places and there was no one source of truth. observed_replica_liveness() and _phantom_chain_ids() and _used_capacity() are legacy functions that should not be used anymore to decide which chains / nodes / jobs are using what capacity. The canonical source of truth is the new live resource map. Telemetry should no longer be the authority for releasing physical capacity. Metrics can establish poor service or incomplete observation. They cannot establish that a pod’s resource reservation disappeared.
3 - The previous resource map is basically a flattened resource map. This one is far more detailed.

## Description of the new Resource Map

The new Resource Heirarchy is as follows:

```python
ClusterResourceMap
 ├─ ClusterIdentity
 ├─ CapacityPool[]
 │   └─ NodeType[] # Node View: Which shows all the nodes and their occupancy grid
 │       ├─ NodeOccupancy[]
 │       │   └─ PodAllocation[]
 │       └─ AutoscalingReservation[]
 └─ JobState[] # Job View: Which shows the job view.
     └─ RankState[]
         ├─ RuntimeConfig
         ├─ PodRequirement[]
         └─ ChainState[]
             └─ PodState[]
```

The GlobalResourceMap is a wrapper with extra info that combines all the cluster's resource maps together.

which is different from the resource heirarchy that the repository thinks:

```python
ResourceMap (per user)
 └─ Cloud
     └─ Region
         └─ Zone
             └─ NetworkFabric
                 └─ MachinePool (keyed by instance_type)
```

Koi previously used to flatten that into market|cloud|region|zone|gpu_type → instance-type pools

The design choice is that there is a Resource Map Service (not implemented in resource_map.py, but present here - https://github.com/Tandemn-Labs/tdcp/blob/master/proto/tandemn/resourcemap/v1alpha1/resource_map_service.proto) and that service acts as a "RECIEVER" of the resource map from the Operators. Resource_map.py is a CLIENT that sends an RPC Call to the RM service and recieves the live resource map. The TDCP repository will have the python objects corresponding to https://github.com/Tandemn-Labs/tdcp/blob/master/proto/tandemn/resourcemap/v1alpha1/global_resource_map.proto and https://github.com/Tandemn-Labs/tdcp/blob/master/proto/tandemn/resourcemap/v1alpha1/resource_map.protov that will be imported in the resource_map.py within Koi' repository and will be the ones that will be populated with the live resource map coming from the RM Service. Do not worry about those right now as it is still TODO, but remember, we will IMPORT those PYTHON OBJECTS and use them. TLDR - The responsibilities of the resource_map.py are these:

a) Get the latest Resource Map Values from the RM Service.
b) Populate those values in an in-memory python class imported from TDCP (still to exist)
c) Have Helper Functions that help Koi's Agent/Agent.py or any other downstream user of Resource Map interact with the resource map, and running jobs.

I find these structs related to Resources Important

| Struct                 | Meaning                                                                                                                                              |
| ---------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| ClusterResourceMap     | One cluster's snapshot, with time, logical counter, current tick, capacity, work, topology, and capabilities.                                        |
| ClusterIdentity        | Possilby unique cluster id plus provider and region.                                                                                                 |
| CapacityPool           | Node Types Per Cluster grouped together                                                                                                              |
| NodeType               | accelerator, existing node count, price, availability, zone, and fabric                                                                              |
| NodeOccupancy          | This defines how many nodes have atleast one pod allocated to it.                                                                                    |
| PodAllocation          | This defines a pod's allocation, that for this pod, which is running this job’s chain, is using this many accelerators on one node.                  |
| AutoscalingReservation | Capacity needed for possible future scale-up. It says how many additional copies of a chain may need to be accommodated, and what each copy requires |
| Fabric                 | Communication Fabric between Clusters                                                                                                                |
| Fabric Link            | Comm link between two fabrics. Probably not going to be used anytime soon, but keep it.                                                              |
| InstalledComponent     | vLLM, SGLang, Dynamo, etc are they installed or not.                                                                                                 |

And I find these structs related to the work Important:

| Struct | Meaning |
|-------|-----|
| JobState | Running Workload's Job ID, Workload, Ranks, Resources it's running on and status?  |
| RankState | Ranks and their placements, running chains, pod configs with desired min and max replicas / chains as well.  |
| RuntimeConfig | Duplicated - just as a second place of data for inspection. |
| ParallelismConfig | Duplicated - just as a second place of data for inspection. |
| PodRequirement | Are we talking about the CPU configs here? Or additional pod labels etc. Not sure of the scope |
| ChainState | Just the status of the chain. |
| PodState | Status of the Pod. |

Also - just to note here. pool_id is supposed to be kept very vague here. "it’s just keeping the option open for being able to group nodes based on diff dimensions down the line, In a full on-prem case, you might not have to use pool, can use one default pool and all node types in there, But in future when we support more clouds etc. E.g. in AWS, it might be useful to have a pool for certain quota groups, Like in Azure, there is global quota as well. " - Added additional context.

An example of the new resource map:

```json
{
  "clusterResourceMaps": [
    {
      "cluster": {
        "clusterId": "aws-production",
        "displayName": "AWS Production",
        "provider": "aws",
        "region": "us-east-1"
      },
      "collectedAt": "2026-11-19T10:00:00Z",
      "logicalCounter": "12",
      "currentTick": "42",
      "capacityPools": [
        {
          "id": "default",
          "nodeTypes": [
            {
              "id": "h100-8",
              "instanceType": "p5.48xlarge",
              "acceleratorModel": "H100",
              "acceleratorsPerNode": 8,
              "totalCount": 2,
              "availabilityModel": "AVAILABILITY_MODEL_RESERVED",
              "zone": "us-east-1a",
              "intraNodeInterconnect": "NVLink/NVSwitch",
              "inUse": [
                {
                  "allocations": [
                    {
                      "jobId": "job-aws-online",
                      "rankId": "rank-0",
                      "chainId": "chain-0",
                      "podIndex": 0,
                      "acceleratorCount": 4
                    }
                  ]
                }
              ]
            },
            {
              "id": "l4-1",
              "instanceType": "g6.xlarge",
              "acceleratorModel": "L4",
              "acceleratorsPerNode": 1,
              "totalCount": 4,
              "availabilityModel": "AVAILABILITY_MODEL_RESERVED",
              "zone": "us-east-1a",
              "inUse": []
            }
          ]
        }
      ],
      "jobs": [
        {
          "jobId": "job-aws-online",
          "workloadKind": "WORKLOAD_KIND_ONLINE",
          "status": { "phase": "WORKLOAD_PHASE_RUNNING" },
          "ranks": [
            {
              "rankId": "rank-0",
              "runtime": {
                "engine": "vllm",
                "parallelism": { "tensor": 4, "pipeline": 1, "data": 1 }
              },
              "podRequirements": [
                {
                  "poolId": "default",
                  "nodeTypeId": "h100-8",
                  "acceleratorCount": 4
                }
              ],
              "minChains": 1,
              "maxChains": 1,
              "desiredChains": 1,
              "status": { "phase": "WORKLOAD_PHASE_RUNNING" },
              "chains": [
                {
                  "chainId": "chain-0",
                  "status": { "phase": "WORKLOAD_PHASE_RUNNING" },
                  "pods": [
                    {
                      "podIndex": 0,
                      "status": { "phase": "WORKLOAD_PHASE_RUNNING" }
                    }
                  ]
                }
              ]
            }
          ]
        }
      ]
    },
    {
      "cluster": {
        "clusterId": "gcp-production",
        "displayName": "GCP Production",
        "provider": "gcp",
        "region": "us-central1"
      },
      "collectedAt": "2026-11-19T10:00:03Z",
      "logicalCounter": "7",
      "currentTick": "42",
      "capacityPools": [
        {
          "id": "default",
          "nodeTypes": [
            {
              "id": "h100-8",
              "instanceType": "a3-highgpu-8g",
              "acceleratorModel": "H100",
              "acceleratorsPerNode": 8,
              "totalCount": 2,
              "availabilityModel": "AVAILABILITY_MODEL_ON_DEMAND",
              "zone": "us-central1-a",
              "intraNodeInterconnect": "NVLink/NVSwitch",
              "inUse": [
                {
                  "allocations": [
                    {
                      "jobId": "job-gcp-batch",
                      "rankId": "rank-0",
                      "chainId": "chain-0",
                      "podIndex": 0,
                      "acceleratorCount": 8
                    }
                  ]
                }
              ]
            },
            {
              "id": "l4-1",
              "instanceType": "g2-standard-4",
              "acceleratorModel": "L4",
              "acceleratorsPerNode": 1,
              "totalCount": 4,
              "availabilityModel": "AVAILABILITY_MODEL_ON_DEMAND",
              "zone": "us-central1-a",
              "inUse": []
            }
          ]
        }
      ],
      "jobs": [
        {
          "jobId": "job-gcp-batch",
          "workloadKind": "WORKLOAD_KIND_BATCH",
          "status": { "phase": "WORKLOAD_PHASE_RUNNING" },
          "ranks": [
            {
              "rankId": "rank-0",
              "runtime": {
                "engine": "vllm",
                "parallelism": { "tensor": 8, "pipeline": 1, "data": 1 }
              },
              "podRequirements": [
                {
                  "poolId": "default",
                  "nodeTypeId": "h100-8",
                  "acceleratorCount": 8
                }
              ],
              "minChains": 1,
              "maxChains": 1,
              "desiredChains": 1,
              "status": { "phase": "WORKLOAD_PHASE_RUNNING" },
              "chains": [
                {
                  "chainId": "chain-0",
                  "status": { "phase": "WORKLOAD_PHASE_RUNNING" },
                  "pods": [
                    {
                      "podIndex": 0,
                      "status": { "phase": "WORKLOAD_PHASE_RUNNING" }
                    }
                  ]
                }
              ]
            }
          ]
        }
      ]
    }
  ],
  "vectorClock": {
    "aws-production": "12",
    "gcp-production": "7"
  }
}
```

Here are some functions we are planning by the business functionality -

a) Snapshot Objects / Functions:
These are a mixture of Resource Map and the Job Store.

```python
def snapshot_resource_map():
    # Remember we will have an in-memory python class imported from TDCP (still to exist). This function will populate the values for that in memory for the duration of one FULL TICK. The Response of this function will be the canonical source of resources for one tick and every other main or helper function will query this data for one tick's duration.
    # Once acquired for a tick, no caller can change the observed map. Proposal calculations operate on separate working data.
    FrozenResourceMap = self.stub.GetCurrGlobalRM(GetCurrGlobalRMRequest())
    return FrozenResourceMap.global_resource_map
```

```python
def get_frozen_resource_map():
    # Just a cached response for the FrozenResourceMap.
    # Raise if acquisition has not happened; never silently fetch.
    return FrozenResourceMap
```

```python
def get_all_cluster_ids()
    # self explanatory from the existing FrozenResourceMap
    return List[cluster_id]
```

```python
def get_all_pool_ids(cluster_id): # cluster_id not optional
    # self explanatory from the existing FrozenResourceMap
    # if the cluster_id is not provided, then return all flattened pools across all clusters
    return List[pool_id]
```

```python
def get_all_node_type_ids(cluster_id, pool_id):
    # self explanatory from the existing FrozenResourceMap
    # if the both args are not provided- all the flattened
    return List[Node_type_id]
```

```python
def get_active_job_ids():
    # Canonical Sources of the Jobs Running should come from the Resource Map.
    # Only Job IDs shhould should be returned.
    # This contains jobs that are both ACTIVE and PENDING - basically any job's who's ranks are still coming up/
    # any job who's pods are still not allocated the resource but has been scheduled.
    return List[job_ids]
```

```python
def get_waiting_job_ids():
    # The Canonical Source is our database. Waiting Jobs are Jobs with the 'queued' status. It may or may not be available in the live resource map, so direct it from the Database.
    # get_submitted_jobs(): It was an alias for the get_waiting_jobs(), it is no longer needed in the future version.
    return List[job_ids]
```

S0 saves current placements alongside the jobs in GlobalPlanningSnapshot, using the already proposed JobPlanningView → ranks → placement.

```python
def get_placement(job_id,rank_id):
    # placements per job and rank.
    # this is read from the database and not from the RM
    return Placement
```

```python
def get_job_detail(job_id):
    # I am not fully sure what should be the in-memory data structure for this
    # but a proposed one can be something like this -
    # JobPlanningView
    # ├─ job                       # one normalized, validated job record
    # └─ ranks[]
    #     ├─ placement             # existing placement schema
    #     └─ resource_state        # corresponding TDCP rank state
    return job_description
```

```python
def snapshot_resource_state():
    # this does something interesting. Legacy version used to previously return these things
    # - Normalized Scheduling Summary
    #       - Per Env: Total GPUs, GPU Type, Market, Free GPUs, Cloud|Region|Zone, (market|cloud|region|zone|gpu_type)
    #       - Per Pool: Pool is a bit different from the new resource map. The old resource map had every node that shared the same
    #                   interconnect, to be one pool. The Stored stuff was Instance Type; Allocation Type; GPUs per Instance;
    #                   TOtal Instances; Total GPUs, Free GPUs, Free Instances, Price Per Instance Hour
    # - Running Jobs & Waiting Jobs: JobId, UserID, Kind, Status, Created_at, Finished_at, Finished_Reason, JobFeatures, JobIntent,
    #   Spec_Json. Roughly it is Job Intent and Job Features/Arguments.
    # - Failures Since - For the last few ticks, how many failures have we seen so far.
    # We are now thinking of replacing this with a unified view of the snapshot :

    # GlobalPlanningSnapshot
    # ├─ tick                         # Koi’s planning tick
    # ├─ captured_at                  # When Koi acquired these inputs
    # │
    # ├─ resource_map: FrozenResourceMap
    # │  ├─ vector_clock              # Exact cluster revisions used
    # │  └─ cluster_resource_maps[]
    # │     ├─ cluster                # ID, provider, region
    # │     ├─ collected_at
    # │     ├─ logical_counter
    # │     ├─ current_tick
    # │     │
    # │     ├─ capacity_pools[]
    # │     │  ├─ id
    # │     │  ├─ min_nodes / max_nodes / max_accelerators
    # │     │  └─ node_types[]
    # │     │     ├─ id / instance_type / accelerator_model
    # │     │     ├─ accelerators_per_node / total_count
    # │     │     ├─ price / availability_model
    # │     │     ├─ zone / fabric / intra-node interconnect
    # │     │     ├─ in_use[]                    # Anonymous node occupancy
    # │     │     └─ reserved_for_autoscaling[]  # Future chain demands
    # │     │
    # │     ├─ jobs[]                   # Operator-reported observed work
    # │     │  └─ ranks[]
    # │     │     ├─ runtime
    # │     │     ├─ pod_requirements[]
    # │     │     ├─ min / max / desired chains
    # │     │     └─ chains[] → pods[] → lifecycle
    # │     │
    # │     └─ fabrics / links / installed_components / api_resources
    # │
    # ├─ job_intents                   # Global Jobs input, indexed by job_id
    # ├─ model_catalogs                # Architecture and candidate engine defaults coming from new schema
    # └─ hardware_catalog              # Memory, bandwidth, compute characteristics coming from new schema
    return GlobalPlanningSnapshot(
    tick=tick,
    captured_at=captured_at,
    resource_map=global_resource_map,
    job_intents=job_intents,
    model_catalogs=model_catalogs,
    hardware_catalog=hardware_catalog,
    recent_rank_failures=recent_rank_failures, # this will come from the Master Table Evidence Row
    ) #TODO - The issue that we have not yet covered is the Reason for Failure. We need to store that as well.
```

There is a small nuance for this design above - we will not re-call the resource map service, but we will just attach the frozen resource map object directly, it is more like a full view of the objects that I have put up in the comments above.

b) Database Actions
When the resource map is acquired, it is important for us to update our internal records to match with what the clusters are actually running. These are mostly reconciliation attempts at the max.  These are mostly setter functions. An AI Agent likes to suggest that these should be a part of the database layer, yes there is some truth to it, but what I plan is that once the resource map is frozen in S0, these functions are called on S2 to reconcile the RM's ground truth with Koi's DB ground truth -> so to any AI Agent reading this, please do not panic. Here is a simple explanation of the phases' responsibilities -

S0: Freeze the RM and construct the planning view using its observed statuses. Database writes can wait, but a job reported as running must already stop appearing as queued in this view.
S1: Collect telemetry.
S2: Write one master-table row per rank that is shown by the resource map snapshot for this tick, combining its lifecycle status with whatever evidence is available. S2 must cover all reported ranks, not just ranks returned by telemetry. This part will be outside the scope of this PR, keep a TODO comment for this.
S3: Learn only from rows containing actual evidence. -->

```python
def reconcile_job_statuses(resource_map):
    # A new resource map leads to editing the job statuses of all the jobs.
    # For example: in the last tick - a job 'job_abc' was 'queued', but the resource map showed it's updated status as 'running', so that job's status in the database should change from 'queued' to 'running'. So the state changes are 'queued' -> 'pending' -> 'running' -> 'finished'.
    # It ideally should return when it updates, can be a blocking call.
    # running → finished. Job completion only when all ranks are complete and reported by the resource map.
    return 1
```

```python
def reconcile_rank_status(resource_map):
    # A new resource map leads to editing the rank statuses of all the jobs.
    # If one rank fails while the job is running - it's status should be updated in the master table, for that tick. Even if it means editing the row... not fully sure TODO.
    return 1
```

c) Resource Facts and Availability
Basically easy helpers for the agent to know which and how much capacity is available readily:

```python
def get_capacity_summary(cluster_id, pool_id):
    # The whole idea of pool_capacity is that
    # existing_nodes, occupied_nodes, total_accelerators
    # allocated_accelerators, unallocated_accelerators, free_per_node, schedulable_capacity
    # this will be the function, that will be sent to the agent and agent tools that will view the free capacity
    return (...)
```

```python
def get_node_type(cluster_id, pool_id, node_type_id, FrozenClusterMap):
    # this is just a getter function - which resolves the actual resource target
    return NodeType
```

```python
def get_rank_state(job_id, rank_id):
    # We read the frozen global resource map and that rank's status.
    # but this just returns the status of the rank.
    # don’t treat rank_A in AWS and rank_A in GCP as two unrelated ranks (this can never happen, rank_id is unique regardless of how many clusters) of the same job just because they appear in different cluster maps.
    return rank_state
```

```python
def get_rank_chains(job_id, rank_id):
    # This DOES NOT read from the table, but reads directly from the Resource Map.
    # Returns explicit chains with their lifecycle state
    return
```

```python
def physical_free_capacity_per_node(
    cluster_id,
    pool_id,
    node_type_id,
    ):
    # the input is the NodeType object of the RM
    # This function is purely needed for REAL GPU CAPACITY and does not account for AUTOSCALING CAPACITY
    # A visual example of the code is here
    # Node 1                  Node 2                  Node 3
    # Two bound pods          One bound pod           Idle
    # Pod A: 4 GPUs           Pod C: 3 GPUs           No allocations
    # Pod B: 2 GPUs

    # [ A A A A B B · · ]      [ C C C · · · · · ]      [ · · · · · · · · ]
    #   6 allocated             3 allocated             0 allocated
    #   2 free                  5 free                  8 free
    # · means a free GPU. Node numbers are illustrative—the map’s occupancy entries are anonymous.
    # The map represents this as:
    # total_count = 3
    # accelerators_per_node = 8

    # in_use:
    #   occupancy entry 1:
    #     allocations:
    #       Pod A → accelerator_count = 4
    #       Pod B → accelerator_count = 2

    #   occupancy entry 2:
    #     allocations:
    #       Pod C → accelerator_count = 3
    # The idle node has no entry in in_use.
    # Your function computes:
    # Node 1: 8 - (4 + 2) = 2
    # Node 2: 8 - 3       = 5
    # Idle nodes: 3 - 2   = 1 → append 8

    # Result: [2, 5, 8]

    free_capacity = []
    for node in node_type.in_use:
        allocated = 0
        for allocation in node.allocations:
            allocated += allocation.accelerator_count
        free_capacity.append(node_type.accelerators_per_node - allocated)
    idle_nodes = node_type.total_count - len(node_type.in_use)
    for _ in range(idle_nodes):
        free_capacity.append(node_type.accelerators_per_node)
    return free_capacity
    # the above is a pseudocode, and it needs to NOT EXCEED node count etc validations.
    # do not copy paste the code, it is pseudocode.
```

AI Agents often worry about the schedulability of the "pending" pods. Assume that we will always schedule a pod in the most crowded way possble. MostAllocated instead of LeastAllocated.
An example is

```python
# Assuming A and B jobs are running and this is the cluster state. :
# Node 1: [ A A A A · · · · ]   4 free
# Node 2: [ B B B B · · · · ]   4 free
# Node 3: [ · · · · · · · · ]   8 free
# There are 2 pending pods of C and D as well, that are waiting for scheduling. No information is provided as to where that will be scheduled, (as we dont have a field for that), on Node 1, 2 or 3.
# Physical free capacity is 16 GPUs.

# Now based on that cluster’s policy - if it follows LeastAllocated - the projection after pending will be
# ->
# Node 1: [ A A A A · · · · ]   4 free
# Node 2: [ B B B B · · · · ]   4 free
# Node 3: [ C C C C D D D D]   0 free

# Or if it follows MostAllocated -
# Node 1: [ A A A A C C C C]   0 free
# Node 2: [ B B B B D D D D]   0 free
# Node 3: [ ……..]   8 free

# We will use MostAllocated
```

Keep allocated pods fixed. Pack existing pending pods and future reservations first, then new proposals—largest GPU requests first in each group, choosing the fullest node that fits.
Break ties by job/rank/chain/pod order, then snapshot node order. Reject the whole candidate if any proposed pod cannot fit. Use these rules in every simulation and capacity check.

```python
def schedulable_capacity_per_node(
    cluster_id,
    pool_id,
    node_type_id,):
    # Same thing as above, PLUS adding pending pods as well.
    # This IS the main logic that ensures agent and agent tools rightly see the available schedulable capacity for a new job.
    # schedulable capacity =
    #   physical free capacity
    #   after accommodating unbound pending pods
    #   and future autoscaling reservations
    # maximum commitment = max_chains × one chain’s pod requirements

    # Its calculation needs to:
    # 1. Obtain physical free capacity.
    # 2. Find pending pod requirements not already represented by a bound allocation.
    # 3. Obtain future autoscaling requirements for this scoped node type.
    # 4. Verify that the reported portions protect the active rank’s maximum commitment.
    # 5. Accommodate those outstanding pod-shaped demands in separate working capacity.
    # 6. Return the remaining capacity.
  return schedulable_capacity
```
The calculation assumes every node outside in_use is usable. Whatever is not in the resource map, is indeed invisible to koi.

c) Simulation, checking, and pricing

```python
def rank_resource_requirements(rank):
    # Converts the proposed placement into resource demands.
    # For online ranks, reserve the maximum, not the minimum/current count.
```

For this PR, each rank targets one (cluster_id, pool_id, node_type_id); each chain consists of PP ordered pods requesting TP accelerators each, with identical layouts across chains.
rank_resource_requirements() derives this layout in memory without separate persistence; MostAllocated permits pods from the same or different chains to share a node when they fit. Reject runtime configurations requiring another layout.

Online: min_chains defaults to 1; require 1 ≤ min_chains ≤ max_chains. Batch: use a fixed count, min_chains = max_chains ≥ 1.
Predictions use dp = max_chains; the RM’s engine-internal parallelism.data remains separate and unchanged.


```python
def simulate_plan_resources(plan, snapshot):
    # Evaluates all proposals together while keeping in mind running GPUs and autoscaling/scheduling commitments.
```


| Input                              | Resource Behavior                                                    |
| ---------------------------------- | -------------------------------------------------------------------- |
| Job Omitted from the Plan          |  Preserve its existing commitment.                                   |
| KEEP                               |  Preserve existing allocations and outstanding commitments.          |
| PLACE                              |  Add the proposed maximum commitment.                                |
| SWAP                               |  Replace the specified existing deployment exactly once.             |
| TERMINATE                          |  Remove that job’s commitment in the counterfactual.                 |


```python
def check_resource_feasibility(plan, snapshot):
    # Returns the simulation’s feasibility and violations. Kinda returns a bool.
```

```python
def simulate_job_finish(job_id, snapshot):
    # How do the resources change, when one job is killed and all.
```

Feasibility functions should return a structured result, not just a bool: feasible (y/n) and violations. The data structure of the violations is important to think about.

After this is done - delete all the dead code in resource_map.py that serves no purpose.

## Changes that will be required on the Agent/Agent_tools side.

Before jumping to change how agent and agent tools work - here is the call stack of how they are supposed to acquire resource map data and do computations. Ideally- all I need to do is understand how individually these functions work.

Below is the legacy/current implementation.

- 🔴 Triggers a fresh resource-map read
- 🔵 Uses the saved S0 resource snapshot

RM = ResourceMapManager; tools = agent_tools. Job/catalog/metric database reads are separate from resource-map reads.

1. S0 acquires the initial snapshot

TickRunner.run_tick(tick)
└─ S0()
   ├─ reset_tick_caches()
   └─ RM.snapshot_cluster_state(tick)
      ├─ 🔴 RM.resources_summary()
      │  ├─ 🔴 RM.get_resource_map()
      │  │  └─ ResourceMapStore.get()             ← actual map read from Postgres
      │  │
      │  ├─ _used_capacity(resource_map)
      │  │  ├─ _normalized_scheduling_summary(resource_map)
      │  │  ├─ get_running_chains()
      │  │  │  └─ get_running_jobs()              ← jobs database
      │  │  ├─ _phantom_chain_ids()
      │  │  │  └─ observed_replica_liveness()     ← metrics database
      │  │  └─ resolve_allocation_unit(..., resources)
      │  │
      │  └─ _normalized_scheduling_summary(resource_map, used_capacity)
      │
      ├─ get_running_jobs()                      ← jobs database, read again
      └─ get_waiting_jobs()                      ← jobs database

```
  Result saved as ctx.cluster_snapshot
```

S1–S3 then observe and learn using that snapshot’s deployment inventory.

2. S4 decides placements

```python
The tool sequence below is the root prompt’s recommended workflow. plan_tick() can run those same stages as one tool call.
TickRunner.S4()
└─ KoiAgentHarness.run_agent_loop(ctx.cluster_snapshot)
   ├─ bind_tools(cluster_snapshot=ctx.cluster_snapshot)
   │
   ├─ one_trajectory()                           ← root LLM's REPL
   │  │
   │  ├─ 🔵 build_user_envelopes()
   │  │  └─ tools.get_resource_map() → _snapshot()
   │  │
   │  ├─ 🔵 get_priority()
   │  │  └─ get_active_jobs() / get_pending_jobs() → _snapshot()
   │  │
   │  ├─ 🔵 allocate_budget_book()
   │  │  ├─ tools.get_resource_map()
   │  │  └─ _pool_budget_by_env(resources)
   │  │     └─ _pool_limits(resources) → RM.pool_capacity(resources)
   │  │
   │  ├─ 🔵 validate_budget_book()
   │  │  └─ tools.get_resource_map() / _pool_limits(resources)
   │  │
   │  ├─ run_job_specialists()
   │  │  └─ SpecialistRunner.run_many() → run_one()
   │  │     ├─ 🔵 get_job_brief()
   │  │     │  └─ instance_catalog() → tools.get_resource_map()
   │  │     └─ 🔵 _validate()
   │  │        └─ _budget_violations()            [expanded below]
   │  │
   │  ├─ build_scored_candidates()               ← MIXED snapshot/live reads
   │  │  ├─ 🔵 tools.get_resource_map() / instance_catalog()
   │  │  ├─ 🔵 _pending_deployment_capacity()
   │  │  │  └─ _ladder_capacity_cost()
   │  │  └─ _score_one_frame() / _score_composite()
   │  │     ├─ config_runnable()
   │  │     ├─ get_applicable_mechanisms()
   │  │     │  └─ _rank_mechanism_context()
   │  │     │     └─ 🔴 _rank_prediction_payload()
   │  │     ├─ 🔵 _candidate_budget_errors() → _budget_violations()
   │  │     ├─ 🔴 size_ladder()
   │  │     │  ├─ RM.resources_summary()
   │  │     │  └─ 🔴 _rank_prediction_payload()     ← further fresh reads
   │  │     ├─ compute_sigma()                   [expanded below]
   │  │     └─ 🔵 check_feasibility()            [expanded below]
   │  │
   │  ├─ 🔵 jointly_select_placements()
   │  │  ├─ tools.get_resource_map() / instance_catalog()
   │  │  ├─ _pending_deployment_capacity()
   │  │  └─ _ladder_capacity_cost()              ← joint GPU/pool accounting
   │  │
   │  ├─ 🔵 check_feasibility(assembled_plan)
   │  │
   │  └─ FINAL_VAR(plan) → _try_materialize() → materialize_plan()
   │     ├─ 🔵 _job_states()
   │     ├─ _materialize_launch_configs()        ← model-catalog read
   │     └─ _validate_ladder()
   │        ├─ 🔵 _budget_violations()
   │        └─ _rank_mechanism_context()
   │           └─ 🔴 _rank_prediction_payload()
   │
   ├─ 🔵 Validator.val_plan(snapshot=...)        ← candidate pre-screen
   ├─ _score_plan()
   │  └─ compute_sigma_for_commit()              ← same mixed-read scorer
   └─ stamp_plan_predictions(winning_plan, snapshot)
      └─ 🔴 _rank_prediction_payload()

TickRunner.S5()
└─ 🔵 Validator.val_plan(ctx.cluster_snapshot)   ← authoritative validation
   └─ failure → S4 repair using the same S0 snapshot

TickRunner.S6()
└─ executor.send_to_executor(validated_plan)

3. Important helper expansions

Prediction enrichment rereads the map
🔴 _rank_prediction_payload()
├─ 🔴 RM.resources_summary()                    ← full fresh-read path from section 1
├─ RM.model_catalog(model_id)                    ← catalog database
├─ RM.hardware_catalog()                        ← catalog database
├─ build_rank_x(...)
└─ _rank_allocation_summary(rank, resources)
Scoring mixes saved job state with fresh resource facts
compute_sigma() / compute_sigma_for_commit()
└─ _compute_sigma()
   ├─ 🔵 _snapshot()
   │  └─ _job_features_for() / _prev_ladder_for() / _slo_thresholds_for()
   ├─ 🔴 _switch_pricing_map()
   │  └─ RM.switch_pricing_map()
   │     └─ RM.resources_summary()
   └─ _compose_job_y_hat()
      └─ 🔴 _rank_prediction_payload()
Budget and final capacity checks use saved resources
🔵 _budget_violations()
└─ RM.requested_capacity(plan, resources_from_snapshot)
   └─ rank_allocation_summary()
      └─ resolve_allocation_unit() → _select_pool()

🔵 check_feasibility()
└─ Validator.val_plan(cluster_snapshot=_snapshot())
   ├─ _check_capacity()
   │  ├─ _resources(snapshot)
   │  ├─ _requested_capacity() → RM.requested_capacity(plan, resources)
   │  └─ RM.pool_capacity(resources)
   └─ _check_chain_physics()
      └─ _rank_allocation_summary(rank, resources)
Optional simulation also rereads
🔴 simulate_allocation(plan)
└─ RM.simulate_resource_state_after()
   └─ RM.simulate_future_resources()
      └─ RM.resources_summary()
```
Two naming traps:

- 🔵 tools.get_resource_map() normally returns the saved snapshot summary; 🔴 RM.get_resource_map() reads Postgres.
- _snapshot() falls back to 🔴 RM.snapshot() if no S0 snapshot is bound. Likewise, manager allocation helpers default to fresh reads when their optional resources argument is omitted.

High level goal - ensure all the 🔴 functions read anything related to the resource map from ultimately behave like 🔵 functions that use the frozen resource map snapshot. Do not change the existing logic, and do not invent any new derived data structures that do not exist already. Try to work with the same list of helper functions as provided.


a) src/core/models.py -
I need some changes to be done here

- Removing PlanAction.user_id, there is no user_id here.
- Replace physical placement through env with something that creates a Placement Object that is similar to the Placement Table in the schema
- The n_replicas is not something we should continue with - we must specify min/max replicas and go ahead from there.
- Replace RankSpec directly with RankPlanningView: Placement owns deployment intent (including named launch settings and routing), resource_state holds the TDCP observation, and RankPlanningMetadata holds predictions and annotations. SQL loading maps intent fields explicitly. Evidence persistence remains in the evidence-row PR.

For agent and agent tools, everywhere there is a RED, there should be a BLUE emoji i.e. the frozen snapshot should be the one that is referred and not re-called to fetch the latest resource map again.

b) agent.py and agent_tools.py

- KoiAgentHarness.__init__(), run_agent_loop(): remove user-registry dependencies
- one_trajectory(): use the frozen snapshot. Use tools that work with the frozen snapshot instead of exposing the live RM. If agent CTX also needs the frozen snapshot - it should be allowed to. Every trajectory uses the same acquired inputs.
- SpecialistRunner._default_prompt(): Prompt needs change.
- _backfill_derived_fields(): Deprecate anything about the (env) dictionary. Not sure if the full function is anyways needed.

- build_user_envelopes(): In the legacy resource map, the responsibility of this function was to to provide envelopes, restrictions, policies of scheduling PER USER. Examples of this is "for this user, it should never run any job on this env, it should never run more than n number of gpus. A job owned by team-a could be limited to specific (cluster, pool, node_type) targets, an 8-GPU maximum, and no spot capacity. The AI Agent will kind of suggest that we should delete it, but what we can do is keep it there for the reason that we will revisit it in the coming PRs. The code should work with the new resource map and use the existing single-user fallback of the build_user_envelopes. We will continue working on this in the following PRs. No job or budget performs a user_id lookup, and no synthetic user identity is introduced.
- get_priority(): should use the new APIs provided above for getting the jobs and their information.
- allocate_budget_book(): Read the frozen global map through the new APIs, do not use the old per env available GPUs, instead use the (cluster_id, pool_id, node_type_id) and use the schedulable_capacity_per_node() (as it can add the pending and autoscaling committments). The _free_pools=_ppol_budget_by_env(resources) also needs to re-design given that the legacy one does not describe shared-node availability properly. allowed_envs, denied_envs, hard_quota can remain there but their values should come back from the fallback -
"allowed_envs	Which resource targets a job may use.	All visible targets.
denied_envs	Which targets a job must avoid. Exclusion overrides permission.	Empty list—nothing excluded.
hard_quota	Maximum accelerator count permitted per target.	That target’s available capacity—no additional policy cap."
- validate_budget_book(): Use the same frozen, target-scoped capacity and single fallback envelope as allocate_budget_book(), without requiring job-level user_id. Validates the above restrictions. Keep the validation fashion similar, and don't change the overall logic behind validation. Budgets remain overlapping per-job proposal limits: do not sum them across jobs. Pending and autoscaling commitments are already accounted for in schedulable capacity; do not subtract them again.
- get_job_brief(): Use the get_job_detail(job_id) function from the resource_map.py files. Do not infer the hardware type using the env and split it using "|" key - instead Extract NodeType and find the accelerator_model from there, and that will also help in making the instance catalog with all the cluster_id, pool_id and node_type_id's. The _CTX.resource_map.model_catalog(model_id) should not come from the direct SQL Query but should come from helpers in resource_map.py. Do not change anything else in the function that is coming from the evidence service. Also a separate instance_catalog → placement_catalog transformation is unnecessary. The new resource map already contains the options that the legacy function had to construct. It probably also needs the schedulable capacity function's result as a helper as well. TLDR - Retain the information the specialist needs, not the legacy catalog structure.
- _validate() / _budget_violations(): The main difference here will be
  i) moving on from the five part env and have explicit (cluster_id, pool_id, node_type_id) checks given the placement will have it
  ii) instance_type pool is replaced by the NodeType.
  iii) n_replicas is replaced by min_chains/max_chains. min_chains should be optional, and max_chains defines the limit.
_budget_violations will use rank_resource_requirements. Budget violations are different from physical fitting that will be more taken care downstream with simulation of plan resources. Multiple proposed placements can individually pass the budget_violations but jointly they might step on each other's budgets and resources leading to contention -but that is okay and the jointly_select_placements is the function that is used to decide it's fate.
- _pending_deployment_capacity(): The information required for this is already present in the resource map and can be calculated from a combination of schedulable resources and physical resources. This will become a wrapper helper function.
-_rank_prediction_payload(): the logical reasoning of using this still remains the same - where this function plumbs the data to assemble it for running with the surrogate. It should move away from the env variable and use cluster_id, pool_id and node_type_id in securing the rank specific information from the new resource map, and should use the FROZEN snapshot and not the live one. The frozen cluster snapshot is the place to find the job schema and the submission stuff. For the deployment_x, we need to ensure that, where the legacy implementation had rank.n_replicas becoming the dp value -> we will have the max_chains as the dp value given that, it is the value that should be used by the surrogate prediction.
Just so we are clear on it- here are the sources of data for each deployment_x formation at this stage and where it comes from either in the DB or the Frozen RM.


| Struct                 | Meaning                                                                          |
| ---------------------------------- | -------------------------------------------------------------------- |
| Model Identity, Workload, SLOs     |  Jobs Table                                                          |
| Model Architecture                 |  Model Architecture Table                                            |
| Engine Defaults                    |  Job Engine Defaults Table                                           |
| Engine Overrides                   |  NOT PLANNED IN THIS PR - just use the defaults                      |
| Placement and proposed parallelism |  In memory placement object that is planned for deployment           |
| Provider and region                |  Resource Map Snapshot ; Proposed Placement in Memory                |
| Accelerator model, instance type, zone, availability model | Resource Map Snapshot ; Proposed Placement in Memory  |
| GPU memory, compute, bandwidth characteristics | Hardware Catalog                                         |
| Communication topology             | Resource Map Snapshot ; Proposed Placement in Memory                 |

I am not sure how the proposed placement in memory, that is proposed by the agent is plumbed into this function - but the selected placement (which contains parallelism, accelerator name, zone etc) is coming from the agent and not from the placement database.
For now - keep the price per node - happily copied in the same was as the legacy worked. Document the required cost-input adaptation separately if resolving that interpretation exceeds this PR (as a TODO in the code). Derive per-chain demand from the pod requirements. Do not multiply gpu_count by max_chains and then apply dp again.

- _candidate_budget_errors(): The biggest change here is just how budget_violations are used. The above comment dealing with budget violations applies to this as well.
- size_ladder(): The existing intent of the size_ladder should NOT CHANGE i.e. it should still evaluate candidates using surrogate after assembling their proper inputs. The changes here are in these directions- use the frozen resource map and never read the database directly, read the resources and catalogs from the snapshot, environment/instance accounting with explicit pool_id, node_type_id, cluster_id, min/max chains and accelerator count (+ anything else in placement). Get rid of the "whole-instance reservation" we had in the legacy system. Thus, min_chains=1, max_chains=3, and one two-GPU pod per chain means six GPUs of commitment, subject to pod packing—not three whole nodes. We should try to use the simulate_plan_resources() function provided in the resource_map.py here, given that it simulates how the new resource map will look like with new suggested ranks - and that will resolve our doubts related to job fitting on the existing GPUs/nodes/clusters etc. Simulation: “Can this deployment fit while preserving existing commitments?”. Surrogate: “What performance would this deployment provide at its maximum size?”. Evaluated chains by the surrogate will always be the same as the maximum number of chains planned for this placement. This is what I imagine the flow to look like:

```python
size_ladder(proposed ranks, frozen snapshot)
 │
 ├─ Call resource_map.simulate_plan_resources(candidate plan, snapshot)
 │    └─ Apply the candidate; preserve other jobs’ commitments
 │
 ├─ If resource-infeasible: return violations
 │
 ├─ Predict each proposed rank using max_chains
 │
 └─ Combine predictions and return candidate diagnostics
 ```

-jointly_select_placements(): Logic should remain the same, but the migrations will include, moving on from env/instance_type based accounting to cluster_id, pool_id and node_type_id based accounting. It should ideally use the same Simulate Plan Resources from the resource map as the rest of the above functions.
- The remaining functions also should similarly migrate to using the new resource map and resource map functions
- Do not invent new functions unless necessary. Do not invent new test cases unless necessary. Focus on changing existing test cases than adding new ones. Try to not leave more comments in the codebase.

Some amiguous points worth providing clarity on:
- for budget_violations and for any kind of simulation used in functions like - allocate_budget_book(), validate_budget_book(), _budget_violations(), specialist validation, candidate prechecks and final materialization: Treat a SWAP as replacement: remove the job’s old commitment from the simulated state, then charge its proposed maximum commitment while preserving every other job’s allocations and reservations. Use this same post-SWAP accounting for budgets, candidate checks, and final validation—never require capacity for the old and new deployments concurrently.
- This PR reads rank lifecycle status from the frozen resource map. Persisting status-only master-table rows, including ranks without telemetry, is deferred to the evidence PR. Missing telemetry must never release resources or imply that a rank has finished.
- Agent was concerned with this Still missing rules for a failed fetch, a missing cluster, or incomplete autoscaling reservations. State that these cannot silently make capacity available or make jobs appear finished. a) you must assume that you will always get a map, as the resource_map service will always run. if it dies you also die (lifecycle outside the scope of this PR), b) that map can have the stale view, and you DO NOT DO ANYTHING for that, you treat it like a map and continue planning. c) if a map disappears and the cluster is no longe3r there, assume all jobs there to be dead and now in the queued state so replan with new capacity.
- Agent was concerned about this - Joint selection: Still missing whether another job’s released capacity can be reused in the same tick. Also specify that candidates with different pod sizes cannot be treated as interchangeable merely because their total GPU demand matches. My answer for that is:

For this PR:
- Preserve how candidates are generated, compared, discarded, and selected—including when released capacity is considered.
- Update their resource inputs and capacity checks to use the frozen map and new placement fields.
