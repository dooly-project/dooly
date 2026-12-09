# Attention-only DoolySim comparison against actual vLLM

This experiment asks whether changing **only Attention timing measurements**
improves DoolySim's predictions of measured complete-model execution. A shorter
prediction is not automatically better. Every workload/metric is scored against
actual vLLM, not against the layer-level graph-window reference.

## Start from a fresh terminal on mew

With both GPUs available:

```bash
git -C "$HOME/dooly-execution-fingerprint" pull --ff-only origin execution-fingerprint &&
"$HOME/.venvs/dooly-vllm-0310/bin/python" -m pip install \
  -r "$HOME/dooly-execution-fingerprint/requirements-sim-test.txt" &&
tmux new-session -d -s dooly-sim-attention \
  '"$HOME/.venvs/dooly-vllm-0310/bin/python" "$HOME/dooly-execution-fingerprint/doolyprof/tests/sim_attention_ab.py" --gpus 0 1'
```

The dependency file contains only experiment/training dependencies; it does not
install or replace torch, vLLM, transformers or the CUDA stack. This is a new
profiling collection and model-training job, substantially larger than a layer
microbenchmark. Actual vLLM loads real checkpoint weights by default (`auto`),
which may download weights into the normal Hugging Face cache.

The tmux session continues after closing your terminal. Reattach from any new
mew terminal:

```bash
tmux attach -t dooly-sim-attention
```

Detach without stopping the job with Ctrl-B, then D. If that session name already
exists, the launch command refuses to start another copy; reattach instead.

Check status without any saved shell variables:

```bash
"$HOME/.venvs/dooly-vllm-0310/bin/python" \
  "$HOME/dooly-execution-fingerprint/doolyprof/tests/sim_attention_ab.py" --status
```

After completion (or failure), package the latest report:

```bash
"$HOME/.venvs/dooly-vllm-0310/bin/python" \
  "$HOME/dooly-execution-fingerprint/doolyprof/tests/pack_diagnostics.py" \
  --latest-prefix dooly-sim-attention- --omit-pickles \
  --out "$HOME/dooly-sim-attention-latest.zip"
```

The compact archive omits large trained-model pickles while keeping databases,
CSV predictions, measured results, audits and logs. The complete models remain
in the original result directory.

Download in your **Mac** terminal:

```bash
scp tchauhan@mew0:/home/tchauhan/dooly-sim-attention-latest.zip "$HOME/Downloads/"
```

Resume an interrupted default collection with unchanged source and arguments:

```bash
tmux new-session -d -s dooly-sim-attention \
  '"$HOME/.venvs/dooly-vllm-0310/bin/python" "$HOME/dooly-execution-fingerprint/doolyprof/tests/sim_attention_ab.py" --gpus 0 1 --resume-latest'
```

Completed cases are retained after checking their acceptance and source digest.
Failed cases get new attempt directories; their original evidence is retained.
Source or dimension changes require a new collection. Do not pull changed code
under an active collection and expect it to be resumable.

## What stays identical

Each independent model/backend/GPU/serving-mode case has two databases:

- `current.db`: one fresh complete DoolyProf collection using current timers.
- `graph.db`: SQLite backup of that exact database with only Attention's five
  latency-statistic columns replaced by paired graph measurements.

Model/operation inventories, signature hashes/JSON, operation counts, workload
points, other operation measurements, deployment metadata, creation timestamps
and run IDs stay identical. The paired measurements belong to the same private
collection; timing-policy provenance is recorded in its sidecar files. These
experimental databases are not merged into an existing serving database.

The experiment rejects missing graph pairs, graph-to-event fallback, pairs that
do not reproduce the saved current measurements, changed non-Attention fields,
and missing operation measurements. Duplicate workload entries follow the
native writer's last-entry rule and remain visible in raw paired records.

Timing pairs use the same actual loaded Attention callable, inputs, backend
metadata plan and cache initialization. An eager-versus-graph output comparison
and exact full-cache comparison run before acceptance. Hooks are removed before
timing. Current busy and graph timer order alternates between workload points.
The existing warmup/sample budget is retained, and graph samples are normalized
per call with batch size 10. No production timer implementation is replaced.

`cache-current` is trained from the current database. `cache-graph` starts as an
independent copy, discards only Attention models/predictions, and trains from the
graph database. Non-Attention model and prediction files must have identical
SHA-256 hashes. This prevents regression retraining noise or stale Attention
caches from becoming a second intervention.

Both arms use the existing DoolySim estimator, operation counts, prediction
aggregation and batching corrections. The default `production` training grid
uses the existing estimator hyperparameter defaults. `--training-grid compact`
is an explicitly separate, faster screen (64 trees, depth 16, three folds),
shared by both arms. A compact-grid result is conditional on that grid; it is
not advertised as validation of the default trained estimator.

## Practical inference runs, separate from the serving simulation

The actual GPU worker also generates answers to four readable prompts (short
explanations and a small Python function) with the real small model. Practice
cases use batches of 1 and 4 and output limits 32 and 64, with three timed
repetitions after warmup. Model loading and warmup are excluded. Generated text,
exact token IDs, completed-generation wall time, and an outer CUDA-event window
are saved in `actual-practice.json`.

A lightweight scheduler observer records the actual prefill/decode batch shapes
for each timed generation. Its CPU cost is recorded separately as
`observer_cpu_ms`; it is included in the reported wall time and is not subtracted
as if it were known to be entirely on the critical path. No per-step CUDA
synchronizations or diagnostic printing are added.

Each prediction arm then uses DoolySim's **step predictor** to estimate those
same recorded real batches and adds their costs. This avoids a second simulated
scheduler changing the work in the direct timing check. `practice_runs` in
`comparison.json` compares both estimated generation times with each matching
actual run. Missing steps or changed token counts fail the comparison. The
outer CUDA-event interval includes submission gaps and is not claimed to be
pure GPU busy time. Actual wall time includes host processing/detokenization;
the predictor retains the common zero CPU-overhead policy described below.

The independent nine-stream **full DoolySim** comparison still runs as a second
check, including queueing and timing-dependent batching decisions.

## Actual vLLM reference and simulated workloads

Defaults give four independent cases: Qwen2.5 0.5B, FlashAttention 2 and
FlashInfer, on each of GPUs 0 and 1, BF16, TP=1. Add
`--models Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-7B-Instruct` to extend the
comparison to eight cases. Each GPU has one serial queue;
measurement processes never overlap on the same GPU. Model training and
simulation use CPU and naturally leave the GPU idle during those stages. Host
resources are shared between the two queues.

Before training, a CPU-emulator smoke test must finish fixed-length requests
through its scheduler and mock-output path. The smaller model runs the complete
pipeline first for each backend. An
incompatible backend/mode canary blocks only matching later cases, avoiding a
large repeated failure across later experiments (including 7B if selected).

Every case uses nine synthetic request streams: prefill-heavy, decode-heavy,
and mixed lengths, each with simultaneous arrivals, 20 requests/s and 200
requests/s. Streams have 16 requests by default, with held-out prompt lengths
192, 384 and 768 and fixed output lengths. Exact token IDs, request IDs, arrivals
and output-length requirements are saved once and read by all three runs.
No prompt retokenization or independent random dataset generation occurs.

Actual vLLM runs each stream three times after shape/concurrency warmup. The
reference is an in-process `LLMEngine.add_request`/`step` serving loop, not an HTTP
server. It records materialized token timestamps and includes queueing and host
execution in latency. It adds no per-step CUDA synchronization or diagnostic
printing. Real generated token contents need not match synthetic simulator
outputs; `ignore_eos=True` and fixed lengths keep scheduled work comparable.

The default serving mode enables vLLM graphs. A separate untimed trace must
actually observe CUDA graph launches before graph-serving results are accepted.
`--serving-modes graph eager` adds an independently scored eager control;
it does not pool eager and graph-serving outcomes. `--load-format dummy` is an
optional explicit synthetic-weight experiment, not the default actual-checkpoint
reference.

Actual and simulated runs share max model length 2048, four sequences, token
budget 512, chunked prefill, disabled prefix caching, auto/BF16 KV and a 2 GiB
manual cache budget. The actual block size and number of KV blocks are passed
into the CPU-emulated scheduler and checked after construction. A common
FlashInfer workspace setting matches the profiler. Profiling covers a larger
4096-token context envelope for the simulator's aggregated Attention queries
and eight requests to provide enough logits/Sampler points for training;
small prefill points are added to cover 1/2/3-token chunks. Both arms receive
the exact same profiling workload points.

CPU overhead is fixed to zero in both prediction arms, rather than separately
timing Python input/output handling and introducing another difference. Actual
vLLM still includes real host overhead. This policy can leave absolute prediction
bias and is reported explicitly; it is not fitted using reference timings.
The simulator schedules each arm according to its own predicted step durations:
batch composition can change as a consequence of the Attention intervention,
while request streams and scheduler settings remain fixed.

## Acceptance and outputs

`comparison-summary.json` keeps each model/backend/GPU/mode and workload separate.
It reports current and graph predictions, the median actual reference and its
repeat range, signed errors, absolute relative errors, and which prediction is
closer for time to first token, time per output token, end-to-end latency,
duration and output-token throughput. It never selects a winner just because
it predicts a smaller number and never automatically approves a production
switch. Small differences relative to actual-run variability require care.

Each case retains databases, raw Attention pairs, correctness results, actual
request timestamps, both prediction caches, training settings, scheduler
configuration, runtime/graph-launch evidence and logs. `status.json` identifies
the current stage and `report.json` records failures. A complete collection
means all requested cases passed their integrity gates, not that graph timing
won every comparison.

Missing cache entries, nonpositive/missing operation predictions, incomplete
requests, unexpected token counts, capacity mismatches, and extrapolation outside
profiled feature bounds are rejected. This prevents silent zero-latency/fallback
operations from being scored as a speed improvement. Held-out feature points
inside the measured ranges use the existing regression interpolation policy.

The implementation has CPU audit/integration coverage, including the
production DoolySim step predictor. Completed paired profiling, actual serving,
and emulator checks are recorded below; a pass of a smaller training grid does
not establish completion of the production training grid. TP/EP communication, quantized
models, MoE serving and other architectures are outside this initial A/B scope.

The vLLM adapter follows the installed-runtime-facing
[LLMEngine API](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/v1/engine/llm_engine.py)
and [scheduler output contract](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/v1/core/sched/output.py).
It does not treat source inspection or CPU tests as GPU validation.

### Tracing capacity versus serving capacity

The first collection (`20261207-200817`) stopped before profiling: forcing the
tracing engine to four sequences left no collision-free batch cardinality in
the taint registry (batch 3 also needs the integer 4 for cumulative lengths).
The tracing-only engine now admits 32 sequences, allowing the tracer to choose
its own valid batch. Actual inference and both simulation arms retain the common
four-sequence limit. Profiling was subsequently expanded to eight for the
training coverage described below. A regression reproduces the original
registry conflict and verifies phase separation.

### Synthetic KV allocation correctness

The `20261207-201400` retry passed tracing but both backends stopped at the
320-token prefill chunk with 1,920 cached tokens. Reconstructing the seeded
allocation from the saved workload order showed physical block 6757 twice in
the writable new-token region (140 logical blocks mapped to only 138 distinct
physical blocks). Random sampling with replacement allowed competing cache
writes, invalidating the eager/graph output comparison.

Synthetic profiling now samples blocks without replacement across the entire
batch. Independent requests and positions own distinct writable blocks. Both
timing arms share this corrected allocation; output and full-cache validation
remain mandatory. CPU coverage checks allocation uniqueness, bounds, exact
capacity and overcapacity rejection; the focused CPU suite passes 118 tests.
GPU and end-to-end results remain subject to the running collection.

### Training coverage and request-shaped operations

The next audit exposed four-point logits/Sampler sweeps, below the estimator's
five-sample minimum. The common profiling engine now admits eight requests;
tracing admits 32; actual serving and both simulation arms still admit four.

The comparison also binds request-shaped predictors (rows vary in
`num_requests` with `num_tokens == num_requests`) to the actual scheduled
request count. The stock simulator passes total scheduled tokens to every
non-context predictor, which mislabels logits/Sampler inputs during prefill.
This test-only adapter is identical in both arms and its operation keys are
recorded in both `simulation-config-*.json` files. Non-Attention timing values,
trained models and caches remain identical. The result compares Attention
timers under this shared input correction; it is not an unmodified stock
DoolySim prediction. Profile-range checks remain strict.

### Reusing completed profiling after an inference-adapter fix

A failed downstream stage need not discard paired GPU measurements. Supply
`--reuse-profile-results ROOT --reuse-profile-revision REVISION` on a new run.
The revision must reproduce the original collection's complete Python source
digest, and its profiling implementation must match the current profiler,
tracer, CLI, paired-timer hook and supporting measurement code. Model, backend,
physical GPU and profiling capacities must also match. Only completed audited
profiling stages qualify. A private copy is re-audited, including every paired
baseline latency; `profile-reuse.json` records its provenance. Actual inference,
training and simulation run afresh. Changed profiling code/settings require
fresh measurements. This does not relax the stricter whole-run `--resume` rule.

For the completed profiles in collection `20261207-202710`, the original source
revision is `f3228a1`. Later inference fixes normalize chat-template token IDs and
forward the scheduler's throttle argument through the batch recorder. Direct
validation completed all 12 practical inference repetitions and all 27 stream
repetitions on each backend before the next full pipeline retry.

### Completed production-grid backend comparisons

Both backend cases in collection `20261207-203553` completed the production
training grid, both simulation arms, database/cache invariants and actual
practice/stream comparisons. The parent four-case collection was incomplete
because opposite-GPU jobs were refused while a separate cross-check occupied
those GPUs. Do not count those idle-resource refusals as correctness passes.
See [the measured results and limitations](sim-attention-ab-results.md).

The separate four-case compact-grid cross-check is collection
`20261207-204300`; its final status must be read independently. GitHub CPU CI
passed on Python 3.10 and 3.12 after adding the required NumPy dependency.
