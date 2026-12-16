# Execution fingerprints: evidence and sources

## What changes

| Code | Responsibility |
|---|---|
| [execution.py](../doolyprof/profiler/execution.py) | Describe attributed GPU kernels, transfers, per-stream order/counts and recorded probe metadata; hash the canonical description. |
| [parser.py](../doolyprof/profiler/parser.py) | Retain device transfers in strict mode and decode optional theta metadata. |
| [module.py](../doolyprof/profiler/module.py), [trace.py](../doolyprof/profiler/trace.py) | Carry and validate records, then use the execution key before deduplication and database scheduling. Existing device/engine checks remain required. |
| [hooks.py](../doolyprof/tracer/hooks.py), [theta_reuse.py](../doolyprof/profiler/theta_reuse.py) | Capture full semantic state and a separate timing state excluding only vanilla RoPE's `base`; admit the alias only within the explicit tested contract. |
| [requirements-test.txt](../requirements-test.txt), [CPU workflow](../.github/workflows/execution-fingerprint.yml) | Install pytest without replacing the serving environment; run focused CPU contracts on Python 3.10 and 3.12. |

Both features default off. Execution fingerprinting is general across observed
operations; theta timing reuse is a separate, narrowly scoped policy.
The full state used for reconstruction still includes theta. A timing alias
does not authorize output reuse or declare different theta outputs equivalent.
See [activation and scope](execution-fingerprint.md#opt-in-theta-timing-reuse).

## Primary implementation sources

1. **Why the old RoPE path needs the conversion in its fingerprint:**
   [vLLM v0.20.2 CUDA implementation, lines 168–187](https://github.com/vllm-project/vllm/blob/v0.20.2/csrc/pos_encoding_kernels.cu#L168-L187).
   It converts the cache to FP32 before launching the rotary kernel. For a BF16
   cache, the conversion processes the whole table, so larger capacity can add
   work even when the same positions are looked up. This source explains the
   mechanism; the contributor's traces and timings establish the observed
   regression.

2. **Why cache dtype changes the later device implementation:**
   [vLLM v0.21.0 CUDA implementation, lines 168–194](https://github.com/vllm-project/vllm/blob/v0.21.0/csrc/pos_encoding_kernels.cu#L168-L194).
   The launch dispatches separately on query and cache types. This supports
   retaining full dtype-specialized kernel symbols and any preceding copy work.
   Neither equal symbols nor equal operation names prove equal latency.

3. **Why theta can have a separate timing key in the tested path:**
   [vLLM v0.31.0 vanilla RoPE](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/model_executor/layers/rotary_embedding/base.py).
   `_compute_inv_freq` and `_compute_cos_sin_cache` use `base` during cache
   construction. `forward_cuda` matches cache dtype/device and passes positions,
   Q, K, head size, cache and style to the raw operation; it does not pass theta
   as a launch argument. This motivates the timing experiment, but does not by
   itself prove timing equivalence. The policy requires the tested theta values,
   version, dtype, dimensions, capacities and explicit layout evidence as well
   as a matching execution fingerprint.

4. **Trace capture contract:**
   [PyTorch profiler documentation](https://docs.pytorch.org/docs/stable/profiler.html)
   describes CPU/CUDA activities, shape recording and Chrome trace export.
   Attribution and fingerprint canonicalization are Dooly policy implemented
   and tested in this PR, rather than a performance-equivalence guarantee from
   PyTorch. Shapes can be recorded without all layout or value information.

Versioned vLLM links identify the reviewed releases. Source behavior and
experimental results are separate evidence; a source link is not a benchmark.

## Validation record

The CUDA results below were reported by the contributor from mew. Their raw
reports remain at the listed server paths and are not attached to the PR.
This document records the supplied output without claiming independent access
to those files.

| Gate | Reported result | Evidence / scope |
|---|---|---|
| Focused CPU CI | Success on Python 3.10 and 3.12 | [Workflow run](https://github.com/TanishC4444/dooly/actions/runs/47564395269), code at `d4d8c857f60d20d3aeb98a0fc7faa70153d69d27`; 53 focused contracts were previously reported locally. |
| Existing signature/taint plus theta pytest selection | 59 passed, 14 warnings, 11.29 s | Contributor terminal output; warnings are PyTorch JIT deprecations. This is a different selection from the focused CPU workflow. |
| Broad CUDA controls | 674/674 checks over 1,008 cases | `/home/tchauhan/dooly-broad-20261205-192822/report.json`; seven operation families, dtypes, shapes, layouts, internal copies/casts and outside noise, three processes. |
| Native SiLU/RMSNorm integration | Baseline measured; repeat reused; internal copy remeasured; copy repeat/restoration reused | `/home/tchauhan/dooly-native-fingerprint-20261205-194319/report.json`; actual model-derived raw operations, native profiling and database writes. |
| Paired theta timing experiment | All six capacity/token points passed | `/home/tchauhan/dooly-theta-final-20261205-190727/report.json`; paired A100 timing screen, not output equivalence. |
| Native theta policy integration | All 30 stages passed | `/home/tchauhan/dooly-theta-reuse-20261206-195310/report.json`; six fixed workloads times baseline, theta change, internal copy, copy repeat and restoration. |

Tests and reproducible commands:
[CPU contracts](../doolyprof/tests/theta_reuse_test.py),
[broad CUDA runner](../doolyprof/tests/execution_broad_check.py),
[native raw-op integration](../doolyprof/tests/native_execution_integration.py),
[paired timing runner](../doolyprof/tests/theta_final_check.py),
[native theta integration](../doolyprof/tests/theta_reuse_integration.py),
[complete commands](execution-fingerprint.md).

The native theta runner constructs real vLLM caches and uses attributed GPU
probes, the production comparator, native timer and database writers with a
controlled synthetic model descriptor. It restricts each measurement to its
fixed validated workload. It verifies actual new rows and unchanged rows,
rather than only comparing hashes.

## Limits of the claim

- The fingerprint observes the traced probe. It does not inspect kernel binaries,
  infer accumulation precision hidden behind an unchanged symbol, or cover
  every branch of a later workload sweep.
- Kernel/transfer differences invalidate reuse; equal fingerprints are an
  additional compatibility condition, not a proof that timings are equal.
  Version/device checks and other state distinctions still apply.
- Theta reuse admits only the documented vanilla vLLM 0.31.0 BF16 contract.
  Capacity remains in the key. Unsupported paths keep their semantic state
  discriminator; missing strict execution evidence cannot authorize reuse.
- Full-model retracing with the theta policy, Attention module replay, compiled
  execution/CUDAGraphs, downstream export/import and simulator compatibility
  remain unverified.
- The separate mega campaign is not evidence that this patch works unless its
  jobs are shown to have run the patched revision with the relevant flags and
  comparable workloads. Its results have not been analyzed for this PR.


## Current review and Attention retry

The PR integrates upstream main at `2e68ddc`, preserving its workload-shape
scheduling and FlashAttention-version state alongside execution/theta metadata.
A regression check verifies that an unchanged execution measures only missing
shapes while an added copy requires measurements for both requested shapes.

The supplied `dooly-pr-attention-20261207-043400.zip` contains fresh passing GPTQ
variant checks for both the PR helper and installed worker (loaded AutoGPTQ
method, parameter structure and QKV execution at 128/512 tokens), plus a passing
32-check FlashAttention canary. Native/theta/broad results in that retry were
retained from its prior collection, not rerun. FlashInfer output mismatches
blocked all Attention timings under the old coordinator.

The corrected harness holds FlashInfer plans fixed during value-change replay,
recaptures after physical remapping, and gates timing independently by backend.
Its GPU validation remains pending. Retaining the previous PR GPU evidence does
not validate the merged source or upstream subprocess orchestration. See the
[Attention matrix scope and rerun command](pr-attention-matrix.md). Production
timer selection and full-model prediction accuracy remain separate work.
