# PR acceptance, quantized variant preservation, and Attention timer accuracy

This matrix has three independent outcomes: PR acceptance, installed-workflow
preservation, and Attention accuracy diagnostics. A preservation failure remains a failure even if the
execution fingerprint correctly notices that quantization was lost. A smaller
time is not, by itself, a more accurate measurement.

## Run

On mew, with the chosen GPU idle:

```bash
cd "$HOME/dooly-execution-fingerprint"
git pull --ff-only origin execution-fingerprint
DOOLY_PY="$HOME/.venvs/dooly-vllm-0310/bin/python"
"$DOOLY_PY" -m pip install -r requirements-test.txt
"$DOOLY_PY" doolyprof/tests/pr_attention_matrix.py --gpu 1
```

Use tmux for this collection. The command creates a new directory and prints
its report path. `report.json` updates as stages finish. Child commands, logs,
GPU snapshots and per-stage JSON remain in that directory. Production profiling
defaults, existing databases, model caches and the installed campaign runner
are not edited. This code requires the current vLLM 0.31 environment; adapter
or backend incompatibility fails explicitly rather than becoming a graph pass.

### Use both GPUs without contaminating a measurement

```bash
"$DOOLY_PY" doolyprof/tests/pr_attention_matrix.py --gpus 0 1 --processes 6
```

This creates one serial benchmark queue per physical GPU and runs the two
queues concurrently. No two benchmark processes from this coordinator share a
GPU. PR GPU panels use the next available queue; the Attention repetitions are
pinned by process index modulo GPU count. Six repetitions therefore give three
independent engine processes on each GPU for every model/backend/dtype case.
That configuration requests 48 Attention processes and 13,824 method blocks.
Single-GPU `--gpu` remains supported.

Results and summaries retain physical GPU IDs, and each task retains its UUID
snapshot. Measurements from different GPUs are not pooled into one summary.
Parallel engines still share host CPU/memory resources, so compare recorded
eager-window references within the same task. A single-GPU run remains useful
for checking host contention. Ctrl-C cancels the coordinator's child process
groups; it does not stop unrelated work.

Small-kernel tests, deliberate CPU pauses and engine setup naturally prevent
continuous 100% GPU utilization. Adding unrelated kernels or concurrent tests
on the same GPU to raise that percentage would change the experiment.

You may run only `--phase pr` or `--phase attention`. Resume with `--resume PATH`
and the same matrix dimensions instead of `--out`. Completed stages are retained;
failed stages are retained as evidence and are not automatically rerun. The
source digest must match. Use a new output after a code fix.

## Stage 1: verify the PR as it stands

| Panel | Actual check | Pass requirement |
|---|---|---|
| CPU contracts | Fingerprint, noninterference, theta, parser, DB scheduling and harness tests | All selected pytest tests pass |
| Native reuse | Actual trace, resolver, profiler and SQLite writer | Baseline measured; repeat reused; inserted copy remeasured; repeat reused; original restored and reused |
| Scoped theta | Actual vanilla RoPE and native measurement/reuse | Theta alias shares timing only in supported scope; copy still splits; semantic state preserved |
| Broad execution | Seven families, two dtypes, layouts, token sizes and copy/cast/noise controls | Stable attribution, numerical/input preservation, expected scheduling; three processes by default |
| Installed variant builder | Run the actual campaign `worker.native` up to its first subprocess launch, which is intercepted | Only the declared theta/table field changes; quantization and auxiliary files stay intact |
| PR variant builder | Run the PR's corrected `model_variants.build_variant` on the same source | Preserve the complete source config and non-weight sidecars |
| Loaded variant | Load original and generated models using current vLLM; inspect real QKV layers | Quantization method, parameter schema and QKV execution remain preserved |

The default variant source is the original Qwen0.5B GPTQ job
`factorial-5c5e79fa933972fe4836e9cd`. The test uses the original job's metadata as
the installed worker does; that panel does not quietly replace it with a corrected
source config. Separately, it tests the corrected PR builder, which deliberately
reads the complete source config. `builder-audit.json` records source, metadata
and generated quantization fields. If the external runner has not adopted the
new builder, its preservation panel should fail even when PR acceptance passes.

Add original completed AWQ/FP8 job IDs with `--quant-jobs ID1 ID2 ...` to extend
preservation coverage. One GPTQ case is not advertised as coverage of every
quantization family. Dummy-weight loading tests implementation preservation,
not accuracy of real checkpoint weights. Independent Attention stages continue
after a failed preservation panel so the collection remains useful.

## Stage 2: Attention matrix

Defaults: Qwen2.5 0.5B and 7B, FLASH_ATTN v2 and FLASHINFER, BF16 and FP16
activations with auto KV dtype, three independent engine processes per cell.

| Workload | Batch | Query tokens per request | Existing KV tokens per request |
|---|---:|---:|---:|
| Tiny prefill | 1 | 1 | 0 |
| Prefill | 1 | 128 | 0 |
| Larger prefill | 1 | 512 | 0 |
| Chunked prefill | 1 | 128 | 2,048 |
| Short decode | 1 | 1 | 128 |
| Decode | 1 | 1 | 2,048 |
| Long-context decode | 1 | 1 | 8,192 |
| Batched decode | 8 | 1 | 2,048 |

Each cell uses warmups 5/100, CPU pause 0/200 microseconds, three timing blocks,
and busy/graph/ordinary-event methods. Defaults give 24 engine processes and
6,912 requested method blocks. Each method retains raw samples; graph samples
are normalized per operation. Method order rotates by process and block.
The pause is a deliberate sensitivity control, not an assumed serving delay.

The layer uses actual vLLM Attention, cache bindings and metadata builders.
Controlled metadata assigns unique physical blocks so unrelated requests do
not accidentally alias. It builds one consistent context and slot mapping;
this is not a claim that every production metadata-construction path is correct.
Shapes are separately captured rather than replayed through a graph for a
different shape. Inputs have explicit contiguous layout in this panel.

Two correctness-only canaries (one per selected backend, using the first model
and dtype) run before the large Attention sweep. Each backend must pass its own eight workloads and state changes. A failed
FlashInfer canary blocks only FlashInfer timing tasks; FlashAttention continues
on both selected GPUs when its canary passes (and conversely). Failed and
blocked tasks remain visible, and a partial collection is not an overall pass. The
forward-context adapter retains token and slot-mapping inputs and supplies the
legacy virtual_engine argument only when the installed API accepts it.

## Correctness gate before graph timing is eligible

For every workload, retain captured output tensors and replay after:

1. Changing Q/K/V values at the same addresses.
2. Changing initial KV contents, then repeating with another set of values.
3. Moving requests to disjoint physical KV blocks, updating slot mappings,
   rebuilding the backend plan and explicitly recapturing the graph.

For the first three revisions, eager execution and graph replay use the same
backend metadata plan. Rebuilding FlashInfer metadata between capture and replay
can replace buffers in its shared wrapper, invalidating the comparison. The
remapping revision releases the old graph before rebuilding metadata, warms up
the new plan and captures a new graph. Reports record `revision`,
`graph_recaptured` and `reference_plan`. This checks fixed-plan profiling and
remap-with-recapture; it does **not** validate a persistent serving graph whose
physical block mappings change without recapture. Compare
outputs using explicit BF16 tolerances (rtol .02, atol .002) or FP16 tolerances
(rtol .003, atol .0005). Compare the entire cache exactly after each call,
including locations that should stay unchanged. Record maximum output error.
Any capture, output, state-update or mapping failure makes graph timing
ineligible for that workload; it is not an automatic eager fallback success.

## What "more accurate" means here

The same callable is compared against two named fixed-layer targets:

| Reference | Measurement | Meaning |
|---|---|---|
| Eager event window | One CUDA event interval over 100 normal calls | Elapsed device interval with eager submission gaps |
| Eager wall window | Synchronized host wall time over those calls | Completed eager layer-loop elapsed time, including host submission |
| Graph window | Independent capture of 100 calls, ten replay measurements | Amortized fixed-graph layer cost |

For each candidate timer, record `abs(measured / reference - 1)` against each
reference. `attention-summary.json` retains model/backend/dtype/workload/pause/
warmup/method groups, process counts and block ranges. Do not pool all workloads
into a single winner or treat a graph-window match as eager-serving accuracy.
Graph batches replay repeated fixed inputs; they are not arbitrary sequences
of serving requests. The longer graph reference checks batching/launch effects,
not an independent hardware ground-truth clock.

The deliberate host pause should affect eager elapsed references while it is
not replayed by a CUDA graph. That difference is expected; it is not a GPU
precision or fingerprint failure. These results can guide the timer used for
operation GPU-cost profiling versus eager elapsed-layer modeling. Full-model
scheduler/serving prediction validation remains a separate gate.

`report.json` reports PR acceptance, installed-workflow preservation, and
Attention correctness/collection separately. It never automatically approves a production timer switch or mixes
timings into an existing measurement database.

## Safetensors metadata and targeted revalidation

The first collection exposed a second variant issue: config fields and JSON
sidecars could all match while the loaded QKV layer still became unquantized.
In vLLM 0.31 AutoGPTQ, when modules_in_block_to_quantize is empty, the loader
infers quantized layers from safetensors tensor-header dtypes. Config-only
copies remove that evidence. See upstream
[AutoGPTQConfig.maybe_update_config](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/model_executor/layers/quantization/auto_gptq.py)
and [local safetensors metadata discovery](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/transformers_utils/config.py).

The builder now links existing source safetensors files, without copying their
payloads, and records those references in dooly_variant.json. It changes only
the requested config field. Dummy-weight probes still require the actual loaded
method, parameter schema and execution to match; links alone do not count as a
GPU preservation pass. Source files remain unchanged.

To adopt the same builder in the external worker, this guarded installer updates
only native()'s recognized config_variant branch and saves a backup:

```bash
"$DOOLY_PY" doolyprof/tests/adopt_variant_builder.py \
  --runner /mnt/nfs/tchauhan/Dooly_V3_Staged --apply
```

Omit --apply to inspect its diff. Unrecognized or already-adopted code is
rejected rather than silently rewritten. Existing variants and campaign data
are never repaired in place.

For the latest collected run, explicitly retain passing native/theta/broad and
quantized-variant evidence while rerunning current CPU checks and Attention:

```bash
"$DOOLY_PY" doolyprof/tests/pr_attention_matrix.py --gpus 0 1 --processes 6 \
  --reuse-pr-results "$HOME/dooly-pr-attention-20261207-043400"
```

Native/theta/broad reports require passing checks and the expected case count.
When a retry already retained those panels, their original sibling collection
and source digest are checked; their provenance is not relabeled as the retry
source. Passing quantization panels require the same selected campaign/job,
runner, complete theta/table preservation checks, and an unchanged installed
worker hash. Missing, failed or worker-changed variant panels run again. Current
CPU checks and all Attention canaries/timing tasks run fresh.

Imported tasks retain their original output paths and source digests, and the
final report lists `reused_prior_pr_evidence`. Keep both original result
directories on mew. This is explicit reuse of previously reviewed regression
evidence, not fresh GPU validation of the merged source. Upstream integration
changed raw-op process orchestration; the native/theta test probes now directly
exercise the production raw-op timer and writers in their own CUDA process so
that their local copy controls remain observable. They do not test production
subprocess orchestration. Omit `--reuse-pr-results` for fresh GPU PR validation.

Package the resulting directory with the provided helper so checkpoint links
do not expand into GBs of weight data:

```bash
"$DOOLY_PY" doolyprof/tests/pack_diagnostics.py /path/to/new-result-directory
```


## Evidence from collection 20261207-043400

The supplied ZIP reports 84 CPU tests and 125 subtests passing, fresh GPTQ
preservation passes for both builders, and retained native/theta/broad passes.
The FlashAttention BF16/Qwen0.5B canary passed 32 checks with zero output error
and exact full-cache equality. FlashInfer failed output comparisons in all eight
workloads; two workloads passed revision 0 before a later failure.

The old coordinator blocked all 48 timing processes, so the Attention summary
was empty. These results establish no busy-versus-graph winner. The replay-plan
and backend-isolation changes here have CPU regression coverage; GPU replay
correctness and timing collection still need a new mew run. Production timer
implementations and defaults are not changed by these harness fixes.

### Controlled released-settings rerun

`sim_paper_rerun.py --source PREVIOUS_ROOT --out NEW_EMPTY_ROOT` reuses the exact
saved workload, operation database, and trained compact models. Only the actual
reference's `load_format="dummy"` and `async_scheduling=False` settings change;
the simulator also explicitly adopts the reference's scheduling setting. Native
measured CPU input/output accounting remains enabled. Three new actual vLLM
repetitions precede prediction. The runner waits for both GPUs to have no compute
processes for 30 seconds and records queue, reference, and simulation progress.
Use `--out NEW_ROOT --status` to monitor. This checks released benchmark settings;
it does not establish an exact reproduction of the paper's unpublished trace.
