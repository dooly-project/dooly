# Focused timing and execution diagnostic matrix

This runner investigates the measured Attention discrepancy, separates actual
Dooly timer methods, and tests what the execution fingerprint distinguishes.
It writes new private output directories and databases. It does not resume,
modify or overwrite the mega campaign, its model files or its serving database.

## Run on mew

Use an idle physical GPU. The runner never stops other jobs. GPU 0 below is an
example; use `--gpu 1` if that is the idle board. Both historical environment
interpreters and the original job directories must still exist.

```bash
cd "$HOME/dooly-execution-fingerprint"
git pull --ff-only origin execution-fingerprint
DOOLY_PY="$HOME/.venvs/dooly-vllm-0310/bin/python"
"$DOOLY_PY" -m unittest doolyprof.tests.diagnostic_matrix_test -v
"$DOOLY_PY" doolyprof/tests/diagnostic_matrix.py all --gpu 0
```

The default campaign is `/mnt/nfs/tchauhan/dooly-v3-factorial`, and its runner
is `/mnt/nfs/tchauhan/Dooly_V3_Staged`. Override with `--campaign` and
`--runner`. Results go to a fresh `~/dooly-diagnostic-matrix-*` directory.
The top-level `report.json` records completeness. A failed preflight or child
is a failure, not a passing fallback. Each child has its own log and command.
Each child has a 30-minute timeout; cancellation terminates only that diagnostic
process group. There is no campaign-wide deadline.

Individual panels can be run as `audit`, `limits`, `attention`, `moe` or
`quant` instead of `all`. `timers` runs Attention and MoE. Each command creates
a new output directory. The audit is CPU-only. No Python environment installation
or source-file modification occurs during collection.

## 1. Audit the three existing Attention runs

Jobs: `native-a8f20b7a9ae1d93b`, `native-a12ea8d1efe44c8c`,
`native-333a11452f5ffe54`.

Read exact 128/512-token, one-request prefill points with zero prior KV; retain
run IDs, timestamps, samples when linked, and hashes of original evidence files.
The report does not call equal scalar medians proof of identical samples or
copied measurements. Linked candidates retain their full original workload so
KV/prefill identity can be checked rather than guessed.

## 2. Actual-callable timing matrices

The timer panel uses the ORIGINAL profiler command and source checkout recorded
in the successful historical job, with new output paths, overwrite enabled for
the PRIVATE DB and a restricted workload generator. This preserves the code
under investigation. Test-only subprocess hooks filter profiling to one actual
resolved Attention or MoERunner signature; an absent/ambiguous target fails.

| Axis | Attention | MoE |
|---|---|---|
| Source model | Abliterated Qwen2.5-7B AWQ | Qwen3-30B-A3B-FP8 |
| Token points | 128, 512 | 1, 128, 512 |
| Requests / prior KV | 1 / 0; prefill | 1; existing layer's natural dummy-weight routing |
| Timers | busy, event, queued, graph | busy, event, queued, graph |
| Warm-up calls | 5, 100 | 5, 100 |
| Fresh top-level profiler processes per warm-up | 4 | 4 |
| Blocks per condition | 3 | 3 |
| profile_runs budget per block | 100 | 100 |

This is 64 Attention conditions and 96 MoE conditions, each with three blocks:
480 blocks total. There are 16 top-level profiler invocations, each of which can
initialize resolver/profiling engine subprocesses. It is smaller than a mega
sweep but model startup still costs time.

The MoE panel fixes the actual callable/inputs per token point; it does not
forge an activated-experts sweep or claim that natural routing matches every
expert-count case from the campaign.

### Exact timer definitions

All methods use CUDA event timing.

- **busy:** the production `_profile_gpu_busy`: warm up, allocate two 4096x4096
  FP32 tensors, queue three matrix multiplications, then queue event-delimited
  calls and synchronize once. The preamble precedes the timing intervals;
  it is not a separately concurrent background workload.
- **event:** the production `_profile_standard`: warm up, start event, one call,
  end event, synchronize; repeat.
- **queued:** a test control with event-delimited calls queued without the busy
  matrix-multiplication preamble, followed by one synchronization.
- **graph:** the production `_profile_with_batched_cuda_graph`: capture ten
  calls, time graph replays and divide each duration by ten.

Attention normally selects busy. Most other operations, including the selected
MoE path, normally select graph. The original campaign's event intervention
redirected those entries to standard timing.

The default preserves the original campaign's 100-call profile_runs budget.
Graph replay returns ten normalized batch samples (ten calls per batch);
ordinary/busy/queued events return 100 single-call samples. A graph-to-event
fallback returns single-call samples and is labelled `event-fallback`.
Fallback samples are never counted as successful graph replay. All actual
sample counts and calls per sample are retained. Use `--samples` to change the
budget; it does not force equal numbers of samples from different procedures.

Four processes balance which method runs first; order rotates between blocks.
Warm-up settings use separate processes. This does not produce a physically
cold GPU or undo vLLM's startup warm-up.

### Evidence retained

- Every timing sample, requested/actual method and fallback.
- Full workload, signature and observed input shape/dtype/stride.
- Per-block medians/ranges; actual sample count and operations per sample.
- Original timer source text and file digest.
- GPU identity, utilization, memory, clocks, power and temperature at process
  boundaries; effective engine memory audit.
- A separately instrumented eager probe AFTER timing, with Chrome trace and
  execution fingerprint when extraction succeeds.

No probe trace is included in the latency samples. The eager probe does not
prove the exact kernel sequence of every graph replay. Probe extraction errors
are retained separately and do not become an empty matching fingerprint.

### How to interpret the outcome

| Observation | Next interpretation/check |
|---|---|
| Only early blocks slow, later blocks converge | Startup or warm-up effect; inspect samples |
| Busy differs from queued | Inspect the preamble/queue-state effect |
| Event differs from graph | Submission/replay conditions matter; not automatically a kernel regression |
| Graph falls back | Diagnose capture failure before treating it as graph evidence |
| Same recorded execution probe, different timings | Fingerprint is not a latency-stability guarantee |
| Different probes across processes | Inspect kernels/input metadata before attributing timing differences to noise |

Timer completion is a diagnostic collection result, not an automatic equivalence
or causal verdict. Raw data permits the next diagnosis.

## 3. Fingerprint capability and limitation control

Two token points (128,512), each with five stages:

1. Baseline SiLU.
2. Same GPU calculation with an injected 200-microsecond CPU submission gap.
3. Internal input clone followed by the same SiLU.
4. Copy repeat.
5. Restore the baseline.

This synthetic mechanism control is deliberately separate from historical
Attention. The start event is synchronized before calling the operation, making
the injected CPU gap unambiguously part of the event interval. Output agreement
is checked. It demonstrates a possible timing mechanism, not its historical cause.

| Stage | Fingerprint off: controlled legacy key | Fingerprint on |
|---|---|---|
| Baseline | Schedule | Schedule |
| CPU gap | Reuse | Reuse: GPU execution evidence is unchanged |
| Internal copy | Reuse (deliberately colliding legacy control) | Schedule |
| Copy repeat | Reuse | Reuse |
| Restore | Reuse | Reuse |

The panel requires the gap to increase the median event interval by at least
100 microseconds, and requires the GPU fingerprint to remain unchanged for the
gap. A copy must change it. There are 20 comparator checks.

The production comparator is exercised against an isolated diagnostic DB.
This panel tests scheduling; it does not use native profiler DB writers.

## 4. Actual quantization-switch guard

Use vLLM 0.20.2 and the current interpreter (defaults to 0.31.0 environment),
with real loaded QKV modules from the original GPTQ model and historical variant
directories. Each stage starts a separate engine process with dummy weights,
then captures actual GPU work for 128/512 tokens at the same input layout.

| Stage | Purpose |
|---|---|
| Original GPTQ | Require genuine GPTQ/Marlin method and packed parameter evidence |
| Identical GPTQ repeat | Fingerprint stability |
| Explicit dense control | Remove quantization metadata only in a new private model copy |
| Dense repeat | Stability of the changed implementation |
| Restore GPTQ | Restore original identity |
| Historical theta variant | Observe whether quantization was preserved |
| Historical table variant | Observe whether quantization was preserved |
| Fresh theta variant | Build from original config; require the same loaded QKV representation |
| Fresh table variant | Build from original config; require the same loaded QKV representation |

There are 18 engine processes, 36 token/stage probes (each captured twice),
72 strict/legacy comparator checks and four loaded-representation checks. Actual implementation class, parameter
dtype/shape/stride, engine arguments and raw traces/timings are retained.
No numerical equality between quantized and dense dummy-weight outputs is claimed.

Two distinct questions are reported:

- **Did the intervention preserve quantization?** Compare actual methods and
  parameter schemas of original and historical theta/table variants. A changed
  representation is a reported intervention problem, not proof of guard failure.
- **Does the new guard distinguish changed execution?** Feed real captured QKV
  fingerprints to the production comparator while deliberately holding legacy
  semantic descriptors constant. Without the guard the controlled key collides;
  with the guard the genuinely different execution schedules a new measurement.

The latter is an isolated collision control. Natural production hashes may
already distinguish the paths; this test must not claim otherwise. Diagnostic
rows carry actual direct-event timings but are written by the test, not native
profiler DB writers. Full-model tracing, resolver reconstruction and native
quantized measurement/reuse remain outside this panel.

This distinction is essential: a fingerprint can invalidate reuse after a
quantization switch; it cannot prevent a loader from making that switch.

### Quantization-preserving config interventions

The corrected diagnostic workflow uses `model_variants.py` to read the original
on-disk `config.json`, change only the requested theta/capacity fields, and copy
all non-weight sidecars, including standalone quantization JSON. Campaign summary
metadata must not replace the source config. Nested text/RoPE config fields are
supported; quantization metadata is never traversed for an intervention.
Existing destinations and source-contained destinations are rejected.

The external campaign worker is not shipped in this repository. To adopt the
same builder there, replace its summary-config copy/write with
`build_variant(source_path, new_variant_path, 'theta_x2')` (or `'table_x2'`).
The builder can also be invoked directly:

```bash
python doolyprof/tests/model_variants.py --source /path/to/original-model \
  --out /path/to/new-variant --variant theta_x2
```

These diagnostic copies require `load_format='dummy'`. They now reference
existing source safetensors files with symlinks so AutoGPTQ can discover quantized
layer metadata; payloads are not copied. `dooly_variant.json` records the
source, destination, edited paths and file references. Source files remain
unchanged. Package evidence with `pack_diagnostics.py` to omit weight references.

The `quant` panel now tests fresh variants alongside historical variants. Within
each vLLM environment it requires the actual loaded QKV quantization method,
module path and parameter names/shapes/dtypes/strides to match the original.
A mismatch fails the panel before accepting comparator results. Historical
variants remain diagnostic observations; they are not silently repaired.

Run `diagnostic_matrix.py quant --gpu 0` in a fresh output directory to collect
the new GPU evidence. Resuming an already completed release-matrix panel does
not establish that the added checks ran. CPU regression tests cover metadata
preservation and rejection of a changed loaded representation; fresh GPU
validation remains required. This QKV check is not full-model loader validation.

## Result files

`audit.json`, `timer-report.json`, `limits/limits-report.json`,
`quant-report.json` and the top-level `report.json` are retained. A complete
timer report alone is not a pass of quantization or fingerprint contracts.
Historical root-cause diagnosis is not inferred solely from completion.

For the focused CPU scaffolding tests:

```bash
python -m unittest doolyprof.tests.diagnostic_matrix_test -v
```

Local validation of this addition: four CPU tests, syntax compilation and CLI
help pass. CUDA/model collection must be run on mew; it has not run locally.

