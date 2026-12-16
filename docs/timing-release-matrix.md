# Timing and execution reuse release matrix

This is a test-only comparison. It retains the execution fingerprint and theta
features and does not switch production timing defaults. The candidate prefers
graphs and rejects fallback. Existing raw-op production timing already uses
graphs: those native cases are regression controls, not demonstrations of a
changed Attention policy.

## Run on mew

Use an idle A100. The earlier campaign, runner, cached models and two Python
environments must remain at their original paths; diagnostic_matrix.py validates
those inputs. No campaign database or existing measurement database is modified.

```bash
cd "$HOME/dooly-execution-fingerprint"
git pull --ff-only origin execution-fingerprint
DOOLY_PY="$HOME/.venvs/dooly-vllm-0310/bin/python"
"$DOOLY_PY" -m pip install -r requirements-test.txt
"$DOOLY_PY" -m pytest doolyprof/tests/execution_fingerprint_test.py doolyprof/tests/execution_noninterference_test.py doolyprof/tests/diagnostic_matrix_test.py doolyprof/tests/timing_release_matrix_test.py -q
"$DOOLY_PY" doolyprof/tests/timing_release_matrix.py --gpu 0
```

The last command prints its output directory. Run in tmux if disconnecting.
It runs sequentially on one GPU; it does not stop other jobs. Each panel's log
and exact command are retained, including failures. A panel failure does not
erase preceding results. Collection can take hours; no ETA is assumed.

To continue a run whose later panels were blocked before launch, use an idle
GPU and the original dimensions (defaults for the command above):

```bash
"$DOOLY_PY" doolyprof/tests/timing_release_matrix.py --gpu 1 \
  --resume "$HOME/dooly-release-matrix-20261207-015916"
```

Resume verifies completed raw condition coverage, duplicate keys, sample counts,
replay checks and successful reports before skipping them. The prior report and
attempt logs are preserved. Partially created failed output directories are not
overwritten; inspect those failures separately. A GPU change is retained in each
attempt's GPU snapshot; compare measurements only within the appropriate device.
An empty broad-panel directory left by an older preflight refusal is safe to
resume. The broad panel retries utilization-only refusals briefly using the same
idle criterion; persistent activity, locks, occupied memory and other-user
process checks remain blocking.

## Coverage

| Panel | Scope | Evidence |
|---|---|---|
| Broad timing | Nine controlled operations: linear, layer norm, SiLU, softmax, reduction, concatenation, gather, copy, cast | BF16/FP32 × 1/128/512 tokens × contiguous/strided × baseline/internal copy × four timers × three blocks × three processes = 7,776 blocks |
| Replay values | Each of 648 operation/process conditions | Capture persistent output, replace input values at the same address three times, compare replay output with eager output |
| Actual Attention and MoE | Original campaign callables, fixed workloads | Four methods, warmups 5/100, balanced order, independent processes; 480 blocks, raw samples, fallback identity |
| CPU-gap control | SiLU with/without CPU pause and GPU copy | Demonstrates that identical device fingerprints can coexist with different elapsed event times |
| Native before | Model trace → native resolver → profiler → SQLite writer | Baseline measures, repeat reuses, copy measures, copy repeat reuses, restore reuses; SiLU and unaffected RMSNorm |
| Native candidate | Same trace, same fingerprints, graph-only test policy | Repeats native writer/reuse sequence in a separate DB; capture fallback fails |
| Broad fingerprint | Seven operation families | Existing 1,008 observed GPU paths: baseline, unrelated work, internal copy, cast; scheduling checks, not native writes |
| Quantization | Old/current vLLM, actual GPTQ/dense QKV callables | Existing 56 controlled comparator checks; separately reports loader quantization preservation |
| Theta | Scoped vanilla RoPE | Existing 30 native measurement/reuse stages; retains table capacity and precision identity |

The nine broad timing operations are controlled PyTorch calls. They do not
stand in for every vLLM implementation of those families. Actual Attention and
MoE timing still use the historical callable panel; those eager fingerprints
do not prove equivalence of a stateful captured replay.

## Read the output

- `method-comparisons.json`: ratios of busy/event/queued timings to graph timing
  for each exact broad-operation condition. A ratio of 10 means that timer
  measured ten times the graph latency, not that the GPU arithmetic changed.
- `timing-summary.json`: median and range of block medians. Check independent
  process spread and raw tails before treating a small difference as real.
- `raw-*/timings.jsonl`: all samples, input metadata, per-call normalization,
  process/block labels and execution fingerprint hashes.
- `raw-*/fingerprints.jsonl`: full observed eager execution records. The latest
  probe trace is retained as `probe.json`; this is not a complete trace archive.
- `native-before/report.json` and `native-after/report.json`: actual newly
  measured rows and unchanged reused rows under each policy.
- `diagnostic/quant-report.json`: distinguishes detecting a quantization switch
  from preserving quantization in the variant loader. Those are separate tasks.
- `report.json`: panel completion, errors and remaining release gates.

## What a successful collection establishes

It compares current production timer functions on identical controlled inputs,
tests changed-input replay on stateless operations, and checks native completed
measurement/reuse controls with fingerprints enabled under both test policies.
There is no timing-equivalence pass based on an arbitrary tolerance.

The before/after DBs are intentionally separate. A timer-policy change is not
necessarily a GPU execution change, so the execution fingerprint cannot serve
as a measurement-policy version. Production adoption requires explicit cache
compatibility for the timer policy, not mixing old and new measurements.

This run does not authorize switching the production timer. Remaining gates:
stateful Attention/MoE graph replay with changed KV contents, slot mappings and
routing; matched full-model serving/prediction validation; and production timer
policy identity plus workload coverage. These are reported explicitly rather
than counted as passing tests.
