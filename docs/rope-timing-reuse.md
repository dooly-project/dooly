# RoPE theta and table-capacity timing reuse experiment

This test screens latency-sharing candidates. It preserves semantic hashes and
does not activate aliases or remove configuration fields. Theta changes the
rotation values; table capacity changes allocated data and can change timing
when an implementation converts the entire table per call. The execution
fingerprint alone cannot prove equal cost: the same conversion kernel can
process very different table lengths.

36 cases per installed vLLM version: theta 10000/1000000 x capacity
32768/131072 x tokens 1/128/512 x three independent processes. Query/key are
contiguous BF16, head size 128, query width 3584, key width 512, and sequential
positions start at 17 so the theta test is not trivially at position zero.
The real RotaryEmbedding supplies the BF16 table; its actual module state hash
is recorded. Tables are constructed before timing. This tests raw-op latency,
not module construction or full-model numerical accuracy.

Warm-up precedes timing. Each process records 30 CUDA-graph replay samples with
10 raw operations per replay. Q/K are reset outside the measured replay. Each
case keeps a warmed trace and attributed device work. Case order is shuffled
per process. A candidate needs matching observed device work, stable process
medians, and every cross-process median difference within max(5% of baseline,
1 microsecond). This is a screening tolerance, not a guarantee over all token
counts, position distributions, layouts or builds. Same graph samples in one
process are not independent process repeats.

On an idle GPU:

```bash
cd "$HOME/dooly-execution-fingerprint"
git pull --ff-only origin execution-fingerprint
"$HOME/.venvs/dooly-vllm-0310/bin/python" \
  doolyprof/tests/rope_timing_reuse.py --gpu 1 --historical
```

`--historical` discovers installed vLLM 0.20.2 and 0.21.0 environments under
`~/.venvs` and adds them to the selected interpreter (normally 0.31.0): 108
cases across those three versions. It fails if either historical environment
is absent; no environment is installed or upgraded. Omit the flag for just
the selected environment's 36 cases.

To collect while another GPU job is running, add `--allow-shared`. Such runs
set `diagnostic_only=true`, retain timing-screen outcomes, and mark every
timing-sharing candidate false. Even an idle start cannot prove isolation
throughout collection; inspect machine activity before interpreting timings.

The timestamped output directory retains all process logs, case JSON, traces,
and `report.json`. It reports theta and table-capacity comparisons separately
at each workload/version, actual state hashes, output samples, raw timing
samples, and noise. Nonfinite outputs, missing cases or failed workers make
collection incomplete and prevent all candidate endorsements. Do not interpret
a successful collection as every proposed alias passing.

After clean results, an explicit latency alias can be designed for the tested
implementation/device, precision, layout and workload domain. Preserve each
semantic signature and its original configuration. A theta/table change must
never substitute numerical outputs or globally waive remeasurement. No such
production alias is implemented by this experiment.

## Recover a report without collecting again

```bash
python doolyprof/tests/rope_timing_reuse.py --analyze-only --out /path/to/existing/run
```

This launches no GPU workers and does not require idle hardware. Only complete
per-process result filenames (`vVERSION-rN.json`) are read as rows; individual
trace objects are excluded. New runs save isolation metadata. Older runs without
that metadata retain all timing screens and comparisons but are conservatively
marked diagnostic-only; this does not erase the measurements or require a rerun
to inspect them. Corrupt results and missing/duplicate process repeats prevent
collection from being reported complete.

## Final paired theta check

```bash
python doolyprof/tests/theta_final_check.py
```

Automatically selects an idle physical GPU (or `--gpu N`). Tests six fixed
capacity/token combinations in three processes. Within each process and
configuration, interleaved ABBA/BAAB blocks compare theta 1e4 versus 1e6; AC/CA
blocks compare two independently allocated theta-1e4 tables to quantify
same-theta noise. One second of workload warm-up precedes 60 paired blocks.
Each measurement is a 100-call CUDA graph replay, with Q/K reset outside timing.
Tables are constructed before capture. Full paired samples and warmed device
traces are retained in a fresh `dooly-theta-final-*` directory.

Each process must pass for both the theta comparison and identical-theta control:
the block-bootstrap 95% median-delta interval and 95th-percentile absolute paired
delta must fall inside max(5% of baseline, 1 microsecond). Six consecutive blocks
are resampled as a group; graph calls are not treated as independent processes.
All three variants must expose the same device work and produce finite outputs.

The final verdict is either `THETA TIMING REUSE SUPPORTED IN TESTED SCOPE` or
`KEEP THETA IN TIMING KEY`. A failure or noisy result defaults to keeping the key;
no further rerun is required for that conservative decision. Even a pass is
limited to this build/GPU, BF16 cache, contiguous layout, head size 128, the two
theta values, and the six capacity/token configurations. It is not proof for all
theta values or a production hash-policy change.

## Timing-key implementation

The experiment itself remains report-only. The separate opt-in production policy
`DOOLY_ROPE_THETA_REUSE=1` now permits timing reuse for the narrow vanilla
vLLM 0.31.0 raw-op contract, while preserving full semantic theta state and
table-capacity distinctions. It requires the execution guard and a fresh trace
with explicit theta timing metadata. See [execution-fingerprint.md](execution-fingerprint.md#opt-in-theta-timing-reuse)
for scope, fallback rules, pytest commands and the new native reuse gate.
