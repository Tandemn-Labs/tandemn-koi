Some pointers before we get started -
- "what about existing users/database records/functions". You do not have to care too much about existing users or making changes that are backward compatible. The whole objective of this edit is to take the Koi's algorithm from a research setup into a full fledged distributed system which is production ready.
- https://docs.tandemn.com/architecture/koi/ and  https://docs.tandemn.com/architecture/tandemn-architecture/ have pictures that show and explain the overall architecture of what we are building. Tandemn's Planner Koi is one thing and Tandemn's Control Plane is another. Both architectures are present in the above links.
- The Research that we have published is https://arxiv.org/pdf/2610.24355. Read it and absorb it. All of our edits are supposed to be taking this repository which acted as the research behind this paper into pointer 2, which is the actual systemm design of a production ready distributed systems software.
- Please read revamp_resource_map.md as well. It's assumptions are true on which we are building this redesign on.
- The Job Submission Schemas are more or less correct but are not wired in to the API. Asusme that it will be wired in considering that it is a TODO and not a hard blocker.
- A rank contains homogeneous chains. A job can have several ranks across different targets/environments
- The code changes should be AS MINIMAL as possible, and keep it very readable. This PR Should be more reductive than additive.
- The deployment_x is a messy code and should not be accepted as is. This PR is FOCUSED redesign of Deployment_X
- The legacy implementation has been highly vibe coded to the point a lot of the code is SLOPPY and is not of good quality, not readable and hacky. We are aiming for really good and maintainable code. It is currently not modular. We need to make it modular.
- Engineering Decision: The reason why I want a more strongly typed X - it is required for surrogate to run; But i dont want V and Y to be more strongly typed as I can expand the list anytime. Even for X, but the developer friction will be higher. Tradeoffs.
- Placement determines the logical rank ID. Identical placements may have the same rank ID across different jobs. A deployed rank is identified by (job_id, rank_id), so each job has its own deployment. Within a job, changing the placement-defining fields changes the rank ID.
- Per-GPU launch settings: Model-catalog defaults may contain per-GPU values stored as JSONB. Before prediction, Placement materialization selects the value for the target accelerator. The resulting Placement—and its persisted SQL record—contains only that resolved scalar, even where the SQL column uses JSONB. Prediction and deployment use these same resolved values. DeploymentX assembly and export read them directly; they never select per-GPU defaults or recalculate settings for an existing committed Placement.
- Do not change my already written TODOs in the existing codebase.

## Part of this PR
- deployment_x.py
- fsm states.py
- Agent and agent tools (not too many rash changes tho)

Hesitate before changing, unless there is a good reason ->
- Schema of the DB
- Models.py
- Validator.py
- Changes in executor.py (there will be another PR that converts the Koi Plan to the plan CRD TBD, so very small change)



## Not Part of this PR
- Changes in EvidenceRow (next PR will focus on migrating that to the new DB Schema)
- Changes in Resource Map (treat that as FIXED)
- Changes in the Surrogate (we will work around it's requirements - treat Surrogate as BlackBox/Fixed for now)
- Changes in Telemetry (assume that -> old telemetry will be deprecated and we will keep the new federated telemetry + metrics adapters)

## Definition of DeploymentX
DeploymentX describes one rank’s deployment configuration and the workload context under which that configuration is evaluated, using facts captured in one planning snapshot.
DeploymentX is then
- Rank-scoped, not job-scoped or cluster-scoped.
- Applicable to proposed and observed deployments.
- IT DOES NOT HAVE These fields:
    - Predicted or observed V/Y.
    - Prediction lineage and mechanism IDs.
    - Health annotations or failure history.
    - Lifecycle status.
    - Available capacity and simulation results.
    - Scoring weights, exploration coefficients, or DRO state.
    - Simulator execution controls.



## Proposed Data Structure for DeploymentX
I feel this task seems to be more daunting because the DAG X is a loosely defined script and not a tightly typed object. The proposition is that there should be a "Logical" set of keys in the DeploymentX data structure, which describes what is being deployed, for which job, on which hardware. The problem is that we are not sure what will be in the next iteraiton of Xs, Vs and Yx in the DAG and hence we have to maintain this loosely typed list of Keys that are called as X. However, they all semantically mean something. Hence the proposition is that there will be a list of "Logical" keys to the DeploymentX data structure and the code in deployment_x.py will be responsible for maintaining a hashmap that has the translation between "LogicalX" and "ActualDAGX".

A Proposed LogicalX Design is here ->


Frozen planning snapshot
    + resolved Placement
                 │
                 ▼
         Logical DeploymentX
                 │
          Explicit translation (hashmap)
                 │
                 ▼
             XFeatures
          ┌──────┼───────────────┐
          ▼      ▼               ▼
      Surrogate  Mechanism       Learning/evidence
      adapter    matching        projection

The DAG vocabulary can evolve without forcing the logical deployment structure to mirror it.


@dataclass(frozen=True)
class DeploymentX:
    job: JobSubmission
    placement: Placement
    model: ModelArchitecture
    cluster: resource_map_pb2.ClusterIdentity
    node: resource_map_pb2.NodeType
    fabric: resource_map_pb2.Fabric | None
    hardware: InstanceHardware


Here are things where it should come from:
- job: Job Inputs and Intents; kind, model reference, workload, targets, requested settings, routing policy/intent etc
- placement: Selected Targets, chain geometry and resolved launch settings
- model: all model architecture facts coming from the catalog
- cluster: Selected cluster identity, provider, and region
- node: Selected node type and its reported resource characteristics
- fabric: Matching communication fabric, when reported
- hardware: Selected instance and accelerator specifications

Do not add separately stored tp, pp, dp, GPU count, environment labels, or copied workload members.

ModelArchitecture and InstanceHardware are not currently defined anywhere, they are basically subsets of the Model Catalog fields and Hardware Catalog fields, etc. Define them here after identifying the missing typed representations of those existing source records. Keep these types beside the implementation in deployment_x.py, they are INTERNAL TO DEPLOYMENT X and not repo wide models. Do not restructure models.py or create another catalog framework. More like an inner DS.

and the function should assemble inputs from here and there to compile the full list of X that will be used for
- Surrogate
- Learning (DAG/SlowState/CUSUM/ICP etc)
- Agent and Agent Tools

```python

type XValue = str | int | float | bool
type XFeatures = dict[str, XValue]

def assemble_deployment_x(
    *,
    snapshot: GlobalPlanningSnapshot,
    job_id: str,
    placement: Placement,
) -> DeploymentX:
    ...


def build_deployment_x(x: DeploymentX) -> XFeatures:
    ...

```
This is proposed and not yet sorted.

Reconstruct JobSubmission locally in deployment_x.py from the existing frozen job record. Select declared input fields explicitly. Leave status, health, IDs, and bookkeeping outside the typed job input. Do not modify Resource Map.


## Function definitions -

S0: Capture TDCP RM + SQL inputs
                ↓
       GlobalPlanningSnapshot
                ↓
assemble_deployment_x(snapshot, placement)

```python
def assemble_deployment_x:
    # Use the captured GlobalPlanningSnapshot - not a fresh SQL query inside assemble_deployment_x()
    # 1. Reconstruct job input from the existing frozen job record which also has intent.
    # 2. Select architecture using job.spec.model_id.
    # 3. Select cluster/node using placement.target.
    # 4. Match the hardware instance and accelerator.
    # 5. Select the node’s matching fabric.
    # 6. Construct DeploymentX.
    pass
```

It should not not:
- Fetch another snapshot. Use the existing one.
- Query SQL / RPC the RM Service.
- Resolve launch defaults.
- Calculate routing/admission policy.
- Run prediction or resource simulation.
- Consult the DAG.
It is a very dumb function.

```python
def build_deployment_x():
    # This function takes an already assembled DeploymentX and returns a flat dictionary
    # with the feature names expected by the DAG, surrogate, #and agent tools.

    # It does five things:
    # - Renames fields: placement.tensor_parallelism becomes "tp".
    # - Copies selected facts: includes the model, workload, and hardware fields consumers need not every field in the source objects.
    # - Calculates values: for example, GPUs per chain equals TP × PP. # is it even needed?
    # - Leaves out missing optional facts: it does not invent values, replace it with NA or leave it empty.
    An example can be

    # Placement: TP = 4, maximum chains = 2
    # Job arrival rate: 100 requests/second
    # The relevant output is:
    # {
    #     "tp": 4,
    #     "dp": 2,
    #     "request_arrival_rate": 40.0,
    # }

    # This is probaly how the function will look like ->
    # def build_deployment_x(x: DeploymentX) -> XFeatures:
    #     """Write deployment facts using the names consumers expect.

    #     The deployment and its settings have already been decided.

    #     Copy the required facts, rename fields, calculate required values,
    #     Leave out optional facts
    #     that are missing.

    #     Do not fetch data, choose settings, or modify the input.
    #     """
    #     job = x.job
    #     workload = job.spec.job_intent
    #     placement = x.placement
    #     model = x.model
    #     cluster = x.cluster
    #     node = x.node
    #     fabric = x.fabric
    #     gpu = x.hardware.gpu

    #     def ratio(
    #         numerator: int | float | None,
    #         denominator: int | float | None,
    #     ) -> float | None:
    #         if numerator is None or denominator is None:
    #             return None
    #         if denominator == 0:
    #             raise ValueError("Cannot calculate a ratio with a zero denominator")
    #         return numerator / denominator

    #     # Prefer the calculated head ratio; otherwise use the model's stored value.
    #     heads_per_kv_head = ratio(model.num_attn_heads, model.num_kv_heads)
    #     if heads_per_kv_head is None:
    #         heads_per_kv_head = model.attn_heads_per_kv_head

    #     # Use reported fabric bandwidth, otherwise the existing network-card estimate.
    #     card_bandwidths = [
    #         card.peak_bandwidth_gbps
    #         for card in x.hardware.network_cards
    #         if card.peak_bandwidth_gbps is not None
    #     ]
    #     internode_bandwidth = max(card_bandwidths, default=None)

    #     if fabric is not None and fabric.HasField("bandwidth_per_node_bps"):
    #         internode_bandwidth = fabric.bandwidth_per_node_bps / 1e9

    #     interconnect_type = (
    #         fabric.transport
    #         if fabric is not None
    #         else node.intra_node_interconnect
    #     )

    #     # Assembly has already checked that one TP pod fits on the selected node.
    #     pods_per_node = node.accelerators_per_node // placement.tensor_parallelism
    #     nodes_per_chain = ceil(placement.pipeline_parallelism / pods_per_node)

    #     # An empty price means unreported. A reported "0" remains a valid zero price.
    #     price_per_hour = (
    #         float(node.price_per_node_hour)
    #         if node.price_per_node_hour
    #         else None
    #     )

    #     values: dict[str, XValue | None] = {
    #         # Identity and consumer context.
    #         "model_id": job.spec.model_id,
    #         "type": job.kind,
    #         "workload_type": job.kind,

    #         # Model facts.
    #         "model_params_b": model.model_params_b,
    #         "model_size_gb": model.model_size_gb,
    #         "num_hidden_layers": model.num_hidden_layers,
    #         "hidden_size": model.hidden_size,
    #         "num_attn_heads": model.num_attn_heads,
    #         "num_kv_heads": model.num_kv_heads,
    #         "attn_heads_per_kv_head": heads_per_kv_head,
    #         "intermediate_size": model.intermediate_size,
    #         "max_pos_embeddings": model.max_pos_embeddings,
    #         "vocab_size": model.vocab_size,
    #         "is_moe": model.is_moe,
    #         "num_routed_experts": model.num_routed_experts,
    #         "num_active_experts": model.num_active_experts,
    #         "sliding_window_size": model.sliding_window_size,
    #         "min_chain_warmup_time": model.min_chain_warmup_time,

    #         # Workload facts and this rank's assigned demand.
    #         "isl_token_avg": workload.isl_token_avg,
    #         "isl_token_min": workload.isl_token_min,
    #         "isl_token_max": workload.isl_token_max,
    #         "isl_distribution_type": workload.isl_distribution_type,
    #         "osl_token_avg": workload.osl_token_avg,
    #         ...
    #         "priority_class": workload.priority_class,

    #         # Job targets are not divided between ranks.
    #         "deadline_hrs": workload.deadline_hrs,
    #         "target_p99_ttft_ms": workload.target_p99_ttft_ms,
    #         "target_p99_tpot_ms": workload.target_p99_tpot_ms,

    #         # Selected environment.
    #         "cloud": cluster.provider,
    #         "region": cluster.region,
    #         ...
    #         "interconnect_type": interconnect_type or None,
    #         "price_per_hour": price_per_hour,

    #         # Deployment geometry.
    #         "tp": placement.tensor_parallelism,
    #         "pp": placement.pipeline_parallelism,
    #         "dp": placement.max_chains,
    #         ...
    #         "num_nodes_per_chain": nodes_per_chain,

    #         # Constants describing the currently supported aggregate layout.
    #         "sp": 1,
    #         "cp": 1,
    #         "ep": 1,
    #         "pd_enabled": False,
    #         "prefill_worker_count": 0,
    #         "decode_worker_count": 0,

    #         # Hardware specifications.
    #         "gpu_mem_gb": gpu.memory_mib_each / 1024,
    #         "gpu_bandwidth_gbps": gpu.gpu_bandwidth_gbps,
    #         ...
    #         "internode_bandwidth_gbps": internode_bandwidth,
    #         "gpu_watts": gpu.gpu_watts,

    #         # Hardware/model ratios.
    #         "bandwidth_per_param": ratio(
    #             gpu.gpu_bandwidth_gbps, model.model_params_b
    #         ),
    #         "flops_per_param": ratio(
    #             gpu.gpu_tflops_fp16, model.model_params_b
    #         ),

    #         # Effective launch settings—not requested job.engine_config values.
    #         "engine_name": placement.engine_name,
    #         "engine_version": placement.engine_version,
    #         "max_model_len": placement.max_model_len,
    #         "gpu_mem_util": placement.gpu_mem_util,
    #         "max_num_seq": placement.max_num_seq,
    #         "max_num_batched_tokens": placement.max_num_batched_tokens,
    #         ...
    #         "weight_quantization_method": model.weight_quantization_method,
    #         "weight_quantization_bits": model.weight_quantization_bits,
    #         "scheduling_policy": workload.scheduling_policy,
    #         "router_policy": workload.router_policy,
    #     }

    #     # Preserve valid zero/False values; omit only missing optional facts.
    #     return {
    #         name: value
    #         for name, value in values.items()
    #         if value is not None
    #     }
```
- Do not use whole-object model_dump(), asdict(), unrestricted ** merges, string paths interpreted through reflection, or a lambda registry.

Before evaluating a candidate, Koi fills in the launch settings it owns—for example, GPU-specific engine defaults and required precision.

Then:
1. Prediction uses that resolved Placement.
2. If selected, Koi submits that same Placement for deployment.
3. Once deployed, DeploymentX uses the committed Placement; not newly calculated defaults.

The exporter only translates those settings into feature names. It does not choose or change them.

## Limitations in terms of schemas:
I feel these fields are not present in the Placement. Some values are decided by the agent while some values are decided by the catalogs.
These fields already exist in Python Placement, but are absent from the SQL placement table. Not every job or catalog fact needs to be duplicated there.

rank_traffic_share - Set by the planning code (this can be added in the sql schema)
weight_dtype, weight_quantization_method, weight_quantization_bits - Catalog-owned facts. Resolve them from the frozen catalogs.
scheduling_policy, router_policy - Job-owned policies. Read from job input / intent when they apply unchanged to every rank.

Add rank_traffic_share to the SQL placement table. Persist it when committing a Placement and restore it when constructing the planning snapshot. Placement.rank_traffic_share is the authoritative planned workload fraction assigned by the agent to this rank.


## Missing Data Contract
Partial X is valid. Missing catalog records or individual feature values should not prevent a prediction attempt. Export all known facts and omit unavailable features, including calculations that depend on missing values. Pass this partial X to the surrogate and preserve its existing fallback/default behavior.
More or less the same legacy behavior.

## Consumer Migration

Agent / Agent Tools

```python
def _rank_prediction_payload:
    # Should be simplified.
    # 1. Obtain the frozen snapshot/job input.
    # 2. Resolve Placement.
    # 3. Use the agent-assigned share in Placement
    # 4. Assemble DeploymentX.
    # 5. Export XFeatures.
    # 6. Adapt to existing surrogate arguments.
    # Delete its independent catalog/job/hardware assembly.
    pass
```

```python
def _rank_mechanism_context:
    # should be simplified
    # and uses the shared deployment x object directly
    # instead of loosely typed dictionaries
    pass
```

There is an issue issue with the use of the _rank_traffic_share function in agent and agent tools -
When agent tools invoke the _rank_prediction_payload function, there is no argument for total_replicas in it. If total_replicas is not present, the src/infra/deployment_x.py's _rank_traffic_share function substitutes it with max_chains and not with the actual replicas. This leads to the evaluation being done only with the max_chains and not with the actual num of replicas, which is accurate ONLY WHEN there are no composite multiple ranks, only one rank is suggested. Ideally, what should be done is, instead of keeping the chain count in mind, the percentage of traffic should come from rank_traffic_share part of the placements and that should decide on how much to scale the input requests per second. The missing denominator is the total maximum-chain count across the ranks being evaluated. It is not the number of currently running replicas.


## Traffic-share ownership

- The planning code assigns rank_traffic_share. The LLM proposes deployments; it does not need to guess traffic percentages.
- First, estimate each rank’s total capacity, including its chain count, using the same workload assumptions and units.
- Preliminary isolated capacity probes use an explicit temporary share of 1.0. These probe shares are not the final composite allocation.
- For a composite deployment, assign:
rank_traffic_share = rank_capacity / total_capacity_across_ranks.
- If a composite lacks usable positive capacity estimates, report that allocation is unresolved rather than inventing shares.
- A single-rank deployment explicitly uses 1.0.
- After assigning shares, evaluate the complete proposal again using those shares. Shares must be fixed before final evaluation and commitment—not before preliminary capacity estimates.
- Each final share must be numeric, finite, and in (0, 1]. Shares across the complete deployment must sum to 1.0, allowing a small floating-point tolerance. Validation enforces these rules.
- DeploymentX only reads the assigned share. It scales request_arrival_rate and total_token_budget exactly once, leaving whole-job input unchanged.
- After allocation, normalization, scoring, and execution must preserve the final shares. Any change to ranks, settings, or shares requires evaluating the revised proposal again.
- Persist and deploy the evaluated shares unchanged. The executor must not recalculate or normalize them.
- S0 preserves shares loaded from committed Placements. The prediction ledger must not overwrite them. Prediction reuse requires matching prediction inputs, not merely matching RankID.

## Policy.py and it's overwriting effects
Remove policy.py;
- Delete src/config/policy.py and update its imports and callers. Remove its hard-coded GPU/model policy overrides and restrictions. Keep independent checks for valid geometry, resource feasibility, and supported runtime layouts.
- Remove the bf16 overwrite in materialize_config.py
- If there are any deployment prevision accomodations to support a prediction backend, that should be in the surrogate side of files, if ever needed, which it should not as surrogate finds the closest source in itself, incase BF16 doesnt work it tries the closest configuration.
- The model catalog is the authoritative source for weight_dtype, weight_quantization_method, and weight_quantization_bits. These values remain fixed for the deployment’s lifetime.
- materialize_launch_config() copies catalog precision into the proposed Placement without changing it. Remove the FP16-to-BF16 conversion. Selecting GPU-specific engine defaults remains part of materialization.

## RankID Invariance - not fully implemented by the code
RankID identifies a serving deployment. Its lookup key is (job_id, rank_id).

Compare resolved Placement fields, excluding rank_id and rank_traffic_share. Changing only the workload share preserves the ID, but predictions must use the updated share.
New or replacement deployments receive a fresh generated ID. Returning to a previously retired placement also receives a fresh ID.

Parse proposal
    ↓
Resolve effective launch settings and workload share
    ↓
Compare deployment-defining fields with the current committed rank
    ├─ Identical → retain existing rank_id
    └─ New or different → generate fresh rank_id
    ↓
Assemble DeploymentX and predict using the resolved values
    ↓
Commit without changing the evaluated settings or share


## Settling Some Disambiguities
- The AI Agent is obsessed with scenarios where if we launch a job on Monday with FP16 coming from the model catalog, then someone changed that row of the catalog to BF16, then DeploymentX's snapshot after that will carry BF16 while the physical one will run FP16. Same with job policies - fcfs on monday something else on tuesday. Do not worry about these cases for now. Assume that these cases cannot happen.
"Reading policies from the job record is fine if they remain unchanged for that deployment’s lifetime. They do not automatically need duplicate Placement columns."
- DeploymentX reads committed configuration from Placement and hardware facts from the captured Resource Map. We assume the reported rank agrees with its committed Placement same as the resource map redesign. DeploymentX reads committed configuration from Placement, subject to the feature-source exceptions below. Resource identity, topology, and pricing come from the captured Resource Map. Detailed GPU specifications come from the captured hardware catalog.
- RankID identifies a serving deployment. Changing workload allocation, such as rank_traffic_share, preserves the ID. Changes that define a replacement deployment receive a new ID.
- The traffic share normalization should not be done at the executor.py's surface. We anyways will migrate it away.


## Feature sources and precedence
These rules apply to both proposed and observed ranks. They replace the legacy behavior where dictionary merge order decided which value won.
- Weight precision comes from the captured model catalog: weight_dtype, weight_quantization_method, and weight_quantization_bits. Export these from DeploymentX.model. Remove the FP16-to-BF16 policy override.
- Scheduling and routing policies come from the captured job intent: scheduling_policy and router_policy. Export these from DeploymentX.job.spec.job_intent. They apply to every rank of that job. Catalog defaults and agent-proposed settings must not overwrite them.
- Placement supplies the selected target, chain geometry, and other resolved launch settings. The catalog-owned precision fields and job-owned policies above are explicit exceptions to the general “read settings from Placement” rule.
- Any copies of precision or job policies placed into the proposed Placement for deployment must match their authoritative sources. They are not independently configurable overrides.
- Catalog precision and job policies are assumed fixed throughout the deployment’s lifetime. They do not require duplicate SQL Placement columns under this assumption.
- Missing source values remain missing in exported X. The surrogate retains its existing fallback/default behavior.
- All rank prediction, mechanism-context, and learning inputs must use the shared assembly/export path. Update the connected callers, including public predict_outcome(), optimize_config(), and FSM code.
