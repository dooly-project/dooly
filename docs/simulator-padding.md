# Simulator physical-row padding

Some captured GPU graphs execute more rows than the scheduler has real tokens.
The simulator can now use those physical rows for explicitly verified operation
usages, while retaining scheduled tokens for attention, request accounting and
communication. This changes lookup inputs; it does not fit or rewrite timings,
signature identities, or cached measurement rows.

## Use with execution fingerprints

For future project experiments, enable execution fingerprints before tracing and
keep them enabled during resolution and profiling:

```bash
export DOOLY_EXECUTION_FINGERPRINT=1
# Trace and profile the actual deployment using the PR checkout.
```

Verify the resulting records contain execution evidence. Legacy profiles do not
become fingerprinted by setting the flag. The fingerprint distinguishes observed
device work for reuse; the padding policy selects the physical workload size.
They serve different purposes and should be used together. This release does
not change the library-wide fingerprint default or automatically infer padding
for arbitrary deployments.

```python
from doolysim.core.padding_policy import PaddingPolicy, PaddingAwarePredictor

# Obtain these from the actual deployment and its execution-shape audit.
policy = PaddingPolicy(tuple(runtime_capture_sizes), tuple(verified_operation_keys))
predictor = PaddingAwarePredictor(base_predictor, policy)
milliseconds = predictor.estimate_step_latency(
    scheduler_output, eligible=dispatcher_graph_eligible)

# Logging and breakdown APIs accept the same explicit mapping.
rows = policy.execution_rows(
    scheduler_output.total_num_scheduled_tokens,
    eligible=dispatcher_graph_eligible)
breakdown = base_predictor.estimate_step_latency_with_breakdown(
    scheduler_output, execution_rows=rows)
```

For zero-token steps, call the underlying API without a row override, as the
facade does. `eligible` must come from the actual dispatcher: a size within a
capture bucket alone does not prove graph eligibility. Eager, disabled and
above-largest-bucket workloads retain their scheduled size. Unknown operations,
context-split operations, nonpositive/noninteger row counts and missing rounded
cache entries raise errors rather than silently accepting invalid overrides.
Operations omitted from the mapping keep their existing inputs. The normal,
logging and breakdown APIs share the same row override.

The validated deployment uses real Qwen3-32B BF16 weights, TP2 on A100 GPUs,
FlashInfer and vLLM 0.17.1, without speculative decoding or LoRA. Only four dense
linear usages were audited: `aten::linear_13723a0f`,
`aten::linear_9480745a`, `aten::linear_2ddecdea`, and
`aten::linear_b4621842`. These keys and capture sizes are deployment-specific;
do not copy them to a different inventory without validating execution shapes.

## Retained validation

The December 16 real-weight collection completed 200 padding runs: 50 workload
conditions, each with three clean measurements and one separate execution probe.
All 7,748 rank-level dispatch/model-input checks passed. Accuracy uses clean
runs; probes are separate. These are historical padding results, not a fresh
joint validation of strict fingerprinting and padding on the updated PR head.

| Scope | Original MAPE | Padding MAPE |
| --- | ---: | ---: |
| All workloads, including eager controls | 3.9809% | 3.9766% |
| Graph-enabled workloads | 1.4731% | 1.4683% |
| Mixed steps, including controls | 13.6118% | 13.4048% |

Fifteen workload conditions improved, one worsened and 34 were unchanged.
The largest mixed-step improvement was 257 tokens: 25.0975% to 21.3587% MAPE.
The `mixed-n481-b8-cap512` mixed step worsened from 17.0422% to 17.1046%.
In the tested deployment, 257 real tokens execute 272 physical rows, whereas
the old rounded lookup queried 264. At 17 tokens, both already use 24 rows.
Existing lookup rounding explains many unchanged cases.

The collection used 10,000 KV blocks. Missing batch-33 all-gather coverage was
measured; missing batch-33 attention entries used documented extrapolation from
the existing fitted model trained through batch 32. Both comparison arms share
those cache additions. Eager controls remain at about 30.74% error; padding does
not fix their execution-mode mismatch. Correct physical shapes do not guarantee
lower total error when other model errors remain.

The separate Ridge/diffusion experiment used the original unpadded simulator
baseline. Its fitted corrections must be recalibrated before use over this
padded baseline. The experiments do not establish cross-model reuse, general
padding correctness for every vLLM path, or reduced profiling requirements.

Machine-readable summary: [padding-results-20261216.json](padding-results-20261216.json).
Original collection: `/mnt/nfs/tchauhan/dooly-real-rerun-20261216/padding`.

## CPU checks

```bash
DOOLY_EXECUTION_FINGERPRINT=1 python -m pytest \
  doolyprof/tests/sim_padding_test.py \
  doolyprof/tests/execution_fingerprint_test.py \
  doolyprof/tests/execution_noninterference_test.py -q
```

The padding contracts execute the real predictor methods with a synthetic
scheduler adapter and deterministic operation predictions. They verify physical
lookup rows, unchanged attention/communication/unselected operations, all three
prediction APIs, cache rejection, dispatch boundaries and no cross-step state.
GPU collection still requires deployment-specific dispatch and shape probes.
