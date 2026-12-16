# MoE routing replay and timing matrix

This is a separate collection. It does not rerun or alter the passing PR and
Attention evidence, campaign worker, existing model checkpoints, or production database.
Production timer selection is unchanged.

## Run on both A100s

In tmux on mew, with both GPUs available:

```bash
cd "$HOME/dooly-execution-fingerprint" &&
git pull --ff-only origin execution-fingerprint &&
DOOLY_PY="$HOME/.venvs/dooly-vllm-0310/bin/python" &&
DOOLY_OUT="$HOME/dooly-moe-replay-$(date -u +%Y%m%d-%H%M%S)" &&
"$DOOLY_PY" doolyprof/tests/moe_replay_matrix.py \
  --gpus 0 1 --processes 6 --out "$DOOLY_OUT"
```

Package results in the same terminal, including when a case fails:

```bash
"$DOOLY_PY" doolyprof/tests/pack_diagnostics.py "$DOOLY_OUT"
```

The default matrix requests 24 timing processes, each with 64 replay checks
and 576 timing blocks: 13,824 blocks total. Four correctness-only canaries
(one per model/dtype) run first. Each model/dtype gates only its own timing
processes. Every timing process repeats its correctness checks. Defaults give
1,792 replay checks including the canaries, if every cell completes.

One serial queue runs on each GPU. Six repetitions give three independent
processes per GPU per model/dtype. Processes do not overlap on a GPU. Each
engine loads dummy model weights and a small 256 MiB KV cache; only the selected
MoE layer is called during the measurements. Model setup still takes time.
A new output directory is required for each invocation; no resume is promised.

## Coverage

| Dimension | Defaults |
|---|---|
| Model architectures | allenai/OLMoE-1B-7B-0924; Qwen/Qwen1.5-MoE-A2.7B |
| Precision | BF16 and FP16 |
| Token rows | 1, 8, 128, 512 |
| Routing path | Native router with controlled logits; Dooly's production forced-routing hook |
| Timing patterns | Concentrated on top-k experts; skewed; spread across experts |
| Graph batch size | 1, 10, 100 calls |
| Timing controls | Ordinary events; optional busy timer |
| Stability | Warmups 5/100, three blocks, six independent processes |

The tests use the actual loaded vLLM MoE layer and kernels, not a toy MoE.
The gate projection that generates router logits outside this layer is excluded;
the layer's actual native expert selection and expert computation are exercised.
Architectures with a gate inside the selected runner are rejected explicitly,
because they would replace the controlled logits.

## What the correctness test actually proves

Capture **one graph per token count and routing mode**, then replay that same
graph for eight revisions, without recapturing:

1. Baseline inputs and spread-out routing.
2. Different hidden-state values at the same addresses.
3. A disjoint expert selection with the original hidden values.
4. Different routing weights while retaining the same expert IDs.
5. Concentrated routing: most experts receive no tokens.
6. Skewed expert loads.
7. Spread-out loads again.
8. Return to the original inputs and routing.

Native routing changes the contents of the existing logits tensor. Forced
routing changes the actual dtype-specific expert-ID and weight tensors created
by `force_moe_routing` in place. It does not replace the hook between capture
and replay and pretend that Python changes are replayed by a CUDA graph.

For every revision, compare all returned output tensors against eager execution,
expert IDs exactly, and routing weights with tight tolerances. Check finite
outputs and unchanged input tensors. Native/forced selected IDs must also match
the requested expert sets, independently of the eager/graph comparison.

Output tolerances are BF16 rtol .02/atol .002 and FP16 rtol .003/atol .0005.
Routing weights use rtol 1e-5/atol 1e-6. Dummy initialization can produce outputs
so small that stale routing passes an absolute tolerance. To prevent that, the
probe reinitializes only the tested layer's two floating expert matrices to a
controlled scale, then requires old baseline outputs to **fail** the output
comparison after hidden-value, expert-ID and weight changes. An insensitive
negative control is a failure, not a pass.

Unsupported layouts, quantized expert matrices, hidden-input mutation or an
unobservable/bypassed router fail explicitly. Backend scratch buffers may change;
this does not assert that arbitrary internal scratch state stays constant.

## Timing and interpretation

Timing runs only after the corresponding replay checks pass. Each measurement
uses the same fixed shape and routing pattern for all candidates. Graph capture
falling back to events is rejected. Raw samples, physical GPU IDs, routing mode,
pattern, graph batch size and runtime timer sources are recorded.

Compare each candidate with a separate 100-call captured graph window and an
eager 100-call event/wall window. These are named measurement targets, not
independent hardware ground truth. Agreement at graph batch size 100 is a
consistency check between separate captures, not independent validation of graph
timing. The 1/10/100 sweep exposes batch-size and launch overhead sensitivity.

The default tests graph timing, with events as a control. To include busy timing,
add `--methods graph event busy`. Add `--gap-us 0 200` for host-delay sensitivity;
the pause is not replayed by a graph. Busy profiling is optional because the
Attention comparison already showed its sensitivity; it is not required to
accept MoE graph replay.

`report.json` records task failures, blocked cells, completeness and expected
row counts. `moe-summary.json` keeps model, dtype, GPU, token count, routing mode,
load pattern, warmup and graph batch size separate. No automatic production
approval or universal timer winner is emitted.

## Limits

This validates fixed-shape replay with changing routing **values**, actual
single-GPU expert computation, and timer consistency. It does not validate:

- Expert-parallel dispatch/all-to-all across GPUs, or TP/DP communication.
- Expert relocation, load-balancer mapping changes, or quantized experts.
- Real-checkpoint accuracy, complete model generation, serving throughput, or
  whether adding operation timings predicts whole-model latency.
- Shape changes inside an existing graph, or every MoE backend/architecture.

The adapter follows vLLM's [MoE runner](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/model_executor/layers/fused_moe/runner/moe_runner.py)
and the model call boundaries in [OLMoE](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/model_executor/models/olmoe.py)
and [Qwen2 MoE](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/model_executor/models/qwen2_moe.py).
GPU collection must still validate the installed runtime; source inspection and
CPU tests are not GPU passes.

## First GPU collection: 20261207-083607

The supplied ZIP contains 11 passing CPU tests, four failed canaries, 24 blocked
timing processes and zero timing blocks. All 32 recorded canary failures came
from the requested-expert-set assertion comparing native int32 router IDs with
int64 oracle IDs (used by scatter_). It failed at each baseline before output
replay comparisons; this is not evidence of incorrect MoE output or a timer
ranking. Model loading and layer discovery succeeded for both model families
and both precisions.

The requested-set check now accepts int32/int64 indices and promotes both to
int64 before comparing exact per-token sets. It rejects noninteger IDs and
incorrect values. The separate graph-versus-eager routing comparison remains
strict about native dtype and values. Passing check records retain both index
dtypes. A CPU regression reproduces the mixed-width case and verifies that
wrong experts and native graph/eager dtype differences still fail.

Start a new output directory after updating the branch. Existing PR/Attention
evidence does not need rerunning. MoE replay correctness and timing remain
unvalidated until the corrected GPU collection completes.

## Pack results after reopening a terminal

Shell variables from a closed terminal are not required. After updating the
branch, this command finds the newest timestamped MoE result directory in your
home directory that contains a report, prints its path and completion state,
and writes a consistently named ZIP:

```bash
"$HOME/.venvs/dooly-vllm-0310/bin/python" \
  "$HOME/dooly-execution-fingerprint/doolyprof/tests/pack_diagnostics.py" \
  --latest-prefix dooly-moe-replay- --out "$HOME/dooly-moe-latest.zip"
```

It does not restart tests. An incomplete report is identified in the output;
packing it does not convert it into a completed collection. An absent input
directory is rejected instead of creating an empty evidence archive.

## Corrected GPU collection: 20261207-090932

The supplied `dooly-moe-latest.zip` reports all 29 tasks passing, 13,824 timing
blocks collected and 1,792 replay checks passing with zero output difference.
All 672 applicable stale-output negative controls were rejected as required.
Both native and forced routing passed the same-graph expert-ID and routing-weight
changes across the default model/precision/token matrix.

Median absolute relative error against the separate 100-call graph reference
was 0.99% (native) and 0.95% (forced) for graph batches of 10; batches of 1 were
4.07% and 3.79%. Batches of 100 agreed to about 0.08%, a consistency check at the
reference batch size rather than independent hardware ground truth. These
results validate the tested single-GPU routing replay scope, not EP dispatch or
whole-model prediction accuracy. The latter has a separate
[Attention-only simulator comparison](sim-attention-ab.md).
