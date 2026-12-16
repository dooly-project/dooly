# Experimental execution fingerprint

This optional guard detects changes in device work observed inside an operation's
timed boundary. The first regression is the extra RoPE table conversion observed
in vLLM 0.20.2. There are no RoPE names, version checks or dtype guesses in the
fingerprint extractor.

## Included and excluded

Included: full attributed device-kernel symbols (preserving dtype templates),
device memcpy/memset names and exposed byte counts, event multiplicity and order
within each device stream, and the exact recorded probe inputs (shapes, dtypes,
scalar values; strides when the trace explicitly provides them). Streams are
compared as a multiset of sequences, so arbitrary stream IDs and scheduling
between independent streams do not fragment identity.

Excluded: CPU wrapper names, Python bookkeeping, enclosing model/module names,
timestamps/durations, memory addresses, process/thread/correlation/stream IDs,
launch grid/block geometry, and version strings. CPU ancestry/External IDs are
used only to attribute device work. Untainted casts/copies are included when
their device launches descend from the timed anchor. Unrelated siblings outside
that boundary are excluded. Compile scopes use the containing MODULE when that
is what the profiler replays, including copy work around the compiled region.

Nested CPU op details remain in the original trace for diagnosis; they are not
hashed because they can change due to instrumentation without changing device
work. A conversion with an observable device launch changes this fingerprint
even if its CPU op is opaque.

## Enable

Set `DOOLY_EXECUTION_FINGERPRINT=1` before running the profiler, or pass
`--execution-fingerprint` to `python -m doolyprof.run.run-profiler`. With the
normal `dooly run` wrapper, pass the flag using its `--profiler-args` option.
The environment variable is inherited by spawned resolvers. The default stays
off; existing signatures and reuse behavior are unchanged in that mode.

The guard is added both before trace deduplication and in the final signature.
Its full description is retained in `ModuleInfo` JSON and `signature_json`;
the hash covers the description, including probe metadata. Strict records use
a new signature namespace: old measurements cannot authorize strict reuse.
Missing attributed device evidence raises an error instead of hashing an empty
list. Separate collective communication profiling is unchanged.

Different device work or recorded probe -> schedule a new sweep. Matching
fingerprint -> continue through existing compatibility checks; the upstream
device/engine segregation remains in force. This first implementation gates the
whole operation sweep using its trace probe, rather than reworking the database
into per-workload execution records. That is conservative: different trace
workloads or harmless kernel-symbol changes can cause extra profiling.

## Regression matrix

| Panel | Cases | Expected outcome |
|---|---:|---|
| Existing RoPE traces | 2 versions x 2 cache dtypes x 2 capacities x 2 token counts x 3 processes = 48 | Same-case fingerprints stable; old/new BF16 paths differ |
| General controls | linear/layer_norm/silu x 2 token counts x baseline/outside noise/extra cast/extra copy x 3 processes = 72 | Outside noise retains fingerprint; in-boundary casts/copies change it |
| CPU regression suite | 18 tests | Attribution, transfers, precision symbols, order/counts, noise, serialization, dedup and actual DB scheduling |

The RoPE report runs the real `ModuleComparator.prune_overlaps` against a
temporary SQLite database with *identical* engine/device labels. Thus a pass
demonstrates the execution guard, not the already-existing engine-version gate.
This schedules measurements; it does not claim the new measurements completed.
The legacy semantic signature is intentionally held constant to isolate the
guard. Hardware/engine compatibility checks must never be bypassed in production.

On mew, in a new checkout (no installation or environment changes required):

```bash
git clone --branch execution-fingerprint https://github.com/TanishC4444/dooly.git "$HOME/dooly-execution-fingerprint"
cd "$HOME/dooly-execution-fingerprint"
DOOLY_PY="$HOME/.venvs/dooly-vllm-0310/bin/python"

"$DOOLY_PY" -m unittest doolyprof.tests.execution_fingerprint_test -v

"$DOOLY_PY" doolyprof/tests/execution_matrix.py rope \
  --results /home/tchauhan/dooly-rope-check/results-20261204-192456 \
  --out "$HOME/dooly-rope-check/fingerprint-validation"

# Choose an idle GPU. This panel uses small synthetic tensors and no model.
CUDA_VISIBLE_DEVICES=0 "$DOOLY_PY" doolyprof/tests/execution_matrix.py controls \
  --python "$DOOLY_PY" \
  --out "$HOME/dooly-rope-check/general-controls"
```

Each panel writes `report.md`, `report.json`, and inspectable fingerprint records.
Any failed extraction, missing case, unstable fingerprint, or wrong scheduling
decision makes the panel exit nonzero. The controls retain the GPU traces.
No GPU is needed for the CPU suite or analyzing the existing RoPE traces; those
commands need a compatible Python/PyTorch installation only.

## Limits and rollout

### Native measurement confirmation

After both matrices pass, run:

```bash
git pull --ff-only origin execution-fingerprint
"$HOME/.venvs/dooly-vllm-0310/bin/python" \
  doolyprof/tests/native_execution_integration.py --gpu 0
```

Choose an idle physical GPU. The runner creates a new timestamped output folder
and database, generates a real Qwen2.5-0.5B-Instruct model trace, resolves its
`_C::silu_and_mul` and `_C::rms_norm` operations with the native resolver, and
uses the native profiler to measure them. It does not update the Python
environment or existing databases. The installed vLLM must support this checkout's
native profiler; an import/tracing failure is a failed preflight, not validation.
The runner applies Dooly's existing idle-GPU preflight, requests a 512-token engine
context and an explicit 256 MiB KV cache. The manual KV budget uses vLLM's supported
`kv_cache_memory_bytes` path, which still runs the model warm-up but skips the
automatic free-memory-delta estimate and its consistency assertion. No assertion
is patched or removed. vLLM ignores `gpu_memory_utilization` for KV sizing when
this manual budget is provided. The 80% engine cap remains supplied for other
startup checks. This avoids requesting the model's full 32K context for a short
test. Override with `--trace-max-model-len`, `--trace-kv-cache-mib`, and
`--gpu-memory-cap` if necessary; the 256 MiB default targets the default small
Qwen model, not arbitrary larger models. Other running jobs must finish or a different
idle GPU must be selected; the runner does not stop them. The general tracer
retains its original context default unless `--max-model-len` is supplied.

Five stages: baseline (both measured), identical repeat (neither measured),
controlled input clone inside the SiLU timed callable (only SiLU measured), copy
repeat (neither measured), and restored callable (neither measured). Each stage
captures two warmed, stable GPU probes of the actual callable; the fingerprint
comes from those traces, not a hand-edited record. The same wrapper is used in
actual native profiling. The test verifies positive finite new timing rows and
run IDs, unchanged earlier rows/control signatures, engine/device equality,
and signature restoration. Clone output equivalence is checked at the probe.

This is a native trace/resolver/raw-op profiler/database integration test of two
model-derived operations. It does not inject into the model's original trace,
test Attention's module replay, or establish whole-model/export/simulator
compatibility. `report.json` and `native.log` are retained, including on failure.
Optional `--trace PATH --model MODEL` reuses an existing matching model trace.

- Use repeated, warmed-up calls. The guard does not perform additional warm-up
  or automatically prove stability of arbitrary existing model traces. The
  matrix checks stability in independent processes before rollout.
- Evidence covers attributed events only. Uncorrelated/absent device events,
  opaque kernels, or work missing from a trace cannot be reconstructed by a
  fingerprint. Main parser attribution uses its existing External-id linkage;
  the offline matrix also supports runtime correlation fallback. Single-process
  traces avoid cross-process External-id ambiguity.
- Identical symbols can conceal changed compiled code. This is not a binary
  identity check or a performance-equivalence proof. Inter-stream dependencies
  and arithmetic/accumulation precision inside kernels are not inferred.
- Probe data values, execution modes and layouts absent from a trace are not
  invented. Exact recorded metadata is not proof of identical complete inputs.
  A probe does not cover every workload-dependent branch in a sweep.
- Strict mode is not yet an end-to-end simulator compatibility guarantee. It
  should remain opt-in until profile export/import and downstream consumers of
  additional signature fields have been validated.

## Code walkthrough and wider regression gate

1. `parser.py` links each GPU launch to its CPU operation using existing External
   IDs and builds the operation hierarchy. Strict mode retains memcpy/memset.
2. `execution.for_module()` chooses the callable's timed boundary and records its
   probe inputs. `describe_execution()` walks only that boundary's descendants,
   orders device work per stream, canonicalizes the stream sequences, and hashes
   the description. GPU wall-clock overlap is not ownership.
3. `ModuleInfo.execution_key()` computes or validates the record. Its return value
   is `("execution-v1", digest)`. A saved strict record stays strict after JSON/IPC
   even if a receiving process has the environment switch off; switching off does
   not discard evidence already attached to a record. Fresh unguarded records
   retain the original five-field semantic signature when the feature is off.
4. `TraceParser._deduplicate_module_infos()` adds this key before grouping calls.
   `ModuleComparator._module_signature()` adds it to the final DB identity.
   Neither replaces state/configuration hashes. The comparator still requires
   matching device and engine labels and respects overwrite mode.
5. The profiler performs its existing sweep for scheduled signatures. This patch
   does not fingerprint every swept workload or prove numerical correctness.

The wider CUDA gate covers linear, layer norm, SiLU, softmax, sum, concatenation
and gather: BF16/FP32, tokens 1/32/512, contiguous/strided input, baseline/outside
noise/internal copy/internal cast, in three independent processes (1,008 traces).
It checks output agreement and input preservation, production-parser vs offline
attribution agreement, cross-process fingerprint stability, strict DB scheduling,
and feature-off legacy reuse. Independent processes use different random input
values. Kernels that change with values may legitimately fail stability: inspect
that evidence instead of automatically weakening the fingerprint.

```bash
cd "$HOME/dooly-execution-fingerprint"
git pull --ff-only origin execution-fingerprint
DOOLY_PY="$HOME/.venvs/dooly-vllm-0310/bin/python"
"$DOOLY_PY" -m unittest \
  doolyprof.tests.execution_fingerprint_test \
  doolyprof.tests.execution_noninterference_test \
  doolyprof.tests.execution_broad_check_test \
  doolyprof.tests.native_execution_integration_test \
  doolyprof.tests.rope_timing_reuse_test \
  doolyprof.tests.theta_final_check_test -v
# Select an idle physical GPU; no model download or environment changes.
"$DOOLY_PY" doolyprof/tests/execution_broad_check.py --gpu 0
# Existing upstream tests, in the vLLM environment (requires pytest).
"$DOOLY_PY" -m pytest doolyprof/tests/signature_fields_test.py \
  doolyprof/tests/taint_parse_test.py -q
```

The broad runner writes a fresh `~/dooly-broad-*` folder with per-process logs,
all traces, fingerprint records and `report.json`. Missing/failed processes,
missing cases, unstable fingerprints or wrong reuse decisions fail the report.
Reanalyze saved evidence without GPU collection using `--analyze-only --out DIR`.
It uses temporary databases, never the user's profiling DB. Native completed
measurement/reuse is still covered by `native_execution_integration.py` separately.
This matrix does not validate Attention module replay, full-model retracing,
compile/CUDAGraph behavior, cross-stream dependencies, export or simulators.

Validation is recorded in [Evidence and sources](execution-fingerprint-evidence.md).
The reported mew run now passes the existing signature/taint suites after
installing the test-only requirements; the earlier missing-pytest preflight is
resolved. Broad CUDA checks and native measurement/reuse are separate gates.

## Opt-in theta timing reuse

`DOOLY_ROPE_THETA_REUSE=1` adds a separate timing-only state key for the vanilla
vLLM 0.31.0 `_C::rotary_embedding` path. It requires execution fingerprinting.
The full semantic state hash still includes theta and remains the resolver's
reconstruction check; the timing-only hash excludes only the `base` attribute.
The source records both hashes and theta in a `TIMING:` annotation, decoded by
the parser and retained in ModuleInfo/IPC and signature diagnostics. The same
normalized state is used before dedup and final DB lookup. No DB migration or
in-place rewrite of old measurement rows is performed.

This first policy admits the tested theta values 1e4/1e6, BF16 Q/K/cache, head
and rotary size 128, NeoX style, Q/K widths 3584/512, capacities 32768/131072 and
trace probes of 1/128/512 tokens. Only the exact vanilla class is annotated;
scaled subclasses, other versions/ops, module replay, missing metadata, or
unsupported shapes/layouts keep their original state discriminator. Q/K layout
must be explicitly observed, either in Kineto or at vanilla module entry (the
known forward_cuda path passes the same tensors into the raw op). Cache layout
is checked at capture. Different fingerprints, table capacity and all other
state fields still split timing identity. The alias is not an output cache:
theta changes numerical output. It is an opt-in timing policy whose evidence
comes from the paired A100 experiment, not a claim for other GPUs/versions.

The execution probe still gates an operation sweep, not individual workload
rows. The policy is intentionally experimental; it does not provide independent
execution evidence for each swept shape or branch. Old traces without the new
annotation cannot authorize theta reuse. Saved guarded records remain guarded
across IPC even when a receiving process lacks the environment flags.

Enable both flags **before tracing** and keep them for profiling:

```bash
export DOOLY_EXECUTION_FINGERPRINT=1
export DOOLY_ROPE_THETA_REUSE=1
# Run normal tracer, then profiler on the newly captured trace.
# run-profiler also accepts --rope-theta-reuse (enables the execution guard).
```

The existing paired test establishes timing equivalence in its scope. The new
native gate checks the actual alias decision and completed profiling: baseline,
theta-only change/reuse, internal cache copy/remeasure, copied repeat/reuse and
restoration/reuse, for all six fixed capacity/token points. It constructs real
vLLM caches, uses attributed probes and native profiler/DB writes with a
synthetic model descriptor; it does not validate full-model tracing/resolution.
An alias that fails to activate is a test failure, not a passing fallback.

```bash
cd "$HOME/dooly-execution-fingerprint"
DOOLY_PY="$HOME/.venvs/dooly-vllm-0310/bin/python"
"$DOOLY_PY" -m pip install -r requirements-test.txt
"$DOOLY_PY" -m pytest \
  doolyprof/tests/execution_fingerprint_test.py \
  doolyprof/tests/execution_noninterference_test.py \
  doolyprof/tests/execution_broad_check_test.py \
  doolyprof/tests/native_execution_integration_test.py \
  doolyprof/tests/rope_timing_reuse_test.py \
  doolyprof/tests/theta_final_check_test.py \
  doolyprof/tests/theta_reuse_test.py \
  doolyprof/tests/signature_fields_test.py \
  doolyprof/tests/taint_parse_test.py -q
"$DOOLY_PY" doolyprof/tests/theta_reuse_integration.py --gpu 0
```

Reported mew result on the theta-policy implementation: 59 pytest tests pass,
with 14 PyTorch JIT deprecation warnings, and all 30 native theta/copy stages
pass. The server report is
`/home/tchauhan/dooly-theta-reuse-20261206-195310/report.json`.
These server results were supplied by the contributor; raw reports are not
bundled in this PR. The focused Python 3.10/3.12 CPU workflow also passed on
`d4d8c857f60d20d3aeb98a0fc7faa70153d69d27`.
See [Evidence and sources](execution-fingerprint-evidence.md) for exact scope,
source references and remaining validation limits.
