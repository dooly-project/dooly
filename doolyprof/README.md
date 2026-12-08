# DoolyProf

DoolyProf measures how long every GPU operation of an LLM takes when vLLM serves it, for any
deployment configuration (GPU, attention backend, model, parallelism, data types), and stores
the results in a SQLite database. It finds the operations by itself, and it measures each
distinct operation only once: an operation that another model or another run already measured
on the same GPU and engine is reused, not timed again. Downstream tools, such as
[DoolySim](../doolysim/README.md), predict serving performance from that database.

DoolyProf is part of [Dooly](../README.md). Run the commands below from the repository root.

- [How it works](#how-it-works)
- [Run it](#run-it): [with Docker](#with-docker) or [natively](#natively)
- [Commands and options](#commands-and-options)
- [Profiling several models](#profiling-several-models)
- [Choosing GPUs](#choosing-gpus)
- [What you get](#what-you-get): the run folder and the database
- [Sharing results: export and import](#sharing-results-export-and-import)
- [Contributing to DoolyDB](#contributing-to-doolydb)
- [Advanced: the two stages by hand](#advanced-the-two-stages-by-hand)
- [Layout](#layout)

## How it works

A run has two stages:

1. **Trace.** vLLM runs the model once (with dummy weights, so only the model's config and
   tokenizer are needed) and DoolyProf records every distinct operation of the forward pass:
   matrix multiplies, attention, normalization, MoE routing, collectives, ... For each one it
   also records how its tensor shapes depend on the batch: on the number of tokens, the number
   of requests, or only on the model's own sizes.
2. **Profile.** DoolyProf times each operation on the GPU over a range of batch shapes (up to
   `--max-batch-size` requests and `--max-seq-len` tokens) and writes the latencies to the
   database. With `--profile-comm` it also times the model's collectives (all-reduce,
   all-gather, ...) on real groups of GPUs.

Terms used throughout the docs:

| Term | Meaning |
|---|---|
| **Operation** (signature) | One kind of computation, identified by its name, its input shapes and how they scale, and the kernels it runs. Operations with one name but different shapes or settings are separate *kinds* (e.g. a model's two MLP linear layers). |
| **Deployment** | A model served one way: attention backend, tensor parallelism, model dtype, KV-cache dtype. |
| **Device and engine** | The GPU a result was measured on (e.g. `nvidia-rtx-pro-6000-blackwell-server-edition`) and the serving engine with its version (e.g. `vllm-0.33.0`). |
| **Reuse** | A run measures only the batch shapes the database lacks for the same device and engine: an operation another model already measured is skipped, and a larger sweep after a smaller one measures just the new shapes. Variants of one model share almost all operations (on a GPU where Qwen2.5-7B was measured, Qwen2.5-7B-Instruct measures 1 of its 13); different architectures share few. |
| **Tensor parallelism** | `--tp N` profiles one rank of an N-way split on a single GPU: the collectives become no-ops that report their shapes, so a 70B model at `--tp 4` is profiled on one GPU. Only `--profile-comm` needs real GPUs, one per rank. |

## Run it

### With Docker

The quickest way: the image `jhkjames1110/doolyprof` has DoolyProf, vLLM 0.33, PyTorch 2.14 and
CUDA 13.0, and `docker/dooly-docker.sh` runs it on free GPUs. You need Linux, an NVIDIA GPU
with driver 580 or newer, Docker with the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html),
and a Hugging Face token in a file ([how](../docker/README.md#what-you-need)).

```bash
docker pull jhkjames1110/doolyprof
export HF_TOKEN_FILE=~/.hf-token.txt
docker/dooly-docker.sh download Qwen/Qwen3-0.6B                           # config and tokenizer, no weights
docker/dooly-docker.sh run --model Qwen/Qwen3-0.6B --out /out/qwen3-0.6b   # results: ./dooly-out/qwen3-0.6b/profile.db
```

[docker/README.md](../docker/README.md) covers every Docker command, setting and error
message, three example workloads (`docker/example.sh`) and running on a Google Cloud GPU.

### Natively

Install Dooly as described in [Installation](../README.md#installation), including a CUDA
toolkit for FlashInfer's kernels. The command line is `python -m doolyprof.cli` (the docs call
it `dooly` for short, as in `dooly run`; there is no separate `dooly` program):

```bash
python -m doolyprof.cli test                                                # self-test, about a minute
python -m doolyprof.cli run --model Qwen/Qwen3-0.6B --out runs/qwen3-0.6b   # results: runs/qwen3-0.6b/profile.db
```

The run ends with:

```
[dooly] traced in 107s: runs/qwen3-0.6b/trace/Qwen_Qwen3-0.6B_1_dooly_trace.json
[dooly] profile exit 0 in 58s: 311 result rows, 0 ops without a working parent
```

`profile exit 0` and `0 ops without a working parent` mean every operation was timed. The
defaults (`--max-batch-size 2 --max-seq-len 128`) are a quick check; for results DoolySim can
use, profile at the scale you will simulate:

```bash
python -m doolyprof.cli run --model meta-llama/Llama-3.1-8B --out runs/llama-3.1-8b \
    --attention-backend FLASHINFER --max-batch-size 32 --max-seq-len 8192
```

A model whose license must be accepted on huggingface.co (Llama, Gemma, ...) needs that done
with the account you are logged in with (`hf auth login`).

More deployments:

```bash
# Tensor parallel 4, profiled on one GPU
python -m doolyprof.cli run --model meta-llama/Llama-3.1-70B --out runs/llama-70b-tp4 --tp 4

# Tensor parallel 2 with its collectives, measured on two linked GPUs
python -m doolyprof.cli run --model Qwen/Qwen3-8B --out runs/qwen3-8b-tp2 --tp 2 --profile-comm

# An fp8 KV cache: only the attention operations get new signatures
python -m doolyprof.cli run --model Qwen/Qwen3-8B --out runs/qwen3-8b-fp8kv \
    --tracer-args='--kv-cache-dtype fp8' --profiler-args='--kv-cache-dtype fp8'

# FlashAttention 3 for the FLASH_ATTN backend (see flash-attn-versions below)
python -m doolyprof.cli run --model Qwen/Qwen3-8B --out runs/qwen3-8b-fa3 --flash-attn-version 3
```

## Commands and options

| Command | What it does |
|---|---|
| `run --model M --out DIR [options]` | Traces, then profiles. The usual command. |
| `run-many --models-file FILE --out DIR [options]` | Profiles several models into one database, one per GPU, measuring each shape once ([below](#profiling-several-models)). |
| `test [suite ...]` | Runs DoolyProf's test suites. |
| `export --db DB --out DIR` | Writes the database's results as a tree of CSV files ([below](#sharing-results-export-and-import)). No GPU. |
| `import DIR --db DB` | Merges such a tree into a database (created if missing). No GPU. |
| `verify DIR` | Checks that a tree is exactly what `export` writes. No GPU. |
| `flash-attn-versions` | Lists the FlashAttention versions vLLM can run on this GPU: what `--flash-attn-version` takes here. |
| `trace ...` / `profile ...` | Runs one stage, with the arguments of `run/run-tracer.py` / `run/run-profiler.py` ([Advanced](#advanced-the-two-stages-by-hand)). |

Options of `run`:

| Option | Default | Meaning |
|---|---|---|
| `--model` | (required) | Hugging Face model name, e.g. `meta-llama/Llama-3.1-8B`. |
| `--out` | (required) | Output folder: `trace/`, `trace.log`, `profile.db`, `profile.log`. |
| `--db` | `OUT/profile.db` | Database to write to and reuse results from, e.g. one DoolyDB was imported into. |
| `--tp N` | 1 | Tensor parallelism: profile one rank of an N-way split, on one GPU. |
| `--dp N` | 1 | Data parallelism (with `--enable-expert-parallel` for MoE expert parallelism). |
| `--enable-expert-parallel` | off | Split MoE experts across the `tp x dp` ranks. |
| `--attention-backend` | `FLASH_ATTN` | vLLM attention backend: `FLASH_ATTN`, `FLASHINFER`, `TRITON_ATTN`, or an MLA backend for MLA models. |
| `--flash-attn-version N` | 2 | FlashAttention version of `FLASH_ATTN` (2 everywhere; 3 on Hopper such as H100 and H200; 4 on Hopper and B200-class Blackwell). Each version is a backend of its own in the results (`FLASH_ATTN-fa2`, `FLASH_ATTN-fa3`, ...). |
| `--max-batch-size` | 2 | Largest number of requests to profile. |
| `--max-seq-len` | 128 | Longest sequence to profile. |
| `--max-num-batched-tokens N` | `--max-seq-len` | The profiling engine's budget of new tokens per step, used as given. By default it is `--max-seq-len`, halved until the engine starts when vLLM's start-up runs out of memory (long contexts); steps above a reduced budget are not measured, KV-cache sizes still go up to `--max-seq-len` ([Long contexts](../docker/README.md#long-contexts)). |
| `--dtype` | `bfloat16` | Model data type. |
| `--gpu-memory-cap F` | | Fraction of GPU memory vLLM may use; raise it if the KV cache cannot hold the trace batch. |
| `--profile-comm` | off | Also time the collectives on real groups of GPUs. |
| `--gpus N` | 1, or the largest group with `--profile-comm` | How many free GPUs to take when `CUDA_VISIBLE_DEVICES` is not set. |
| `--tracer-args=...` / `--profiler-args=...` | | Extra arguments for one stage, e.g. `--profiler-args=--overwrite`. Use the `=` form. |

## Profiling several models

`run-many` profiles the models a file lists into one database, one model per GPU at a time. It
traces and plans all of them first, so that each batch shape any of them needs is measured once,
by one model, and shapes the database already has are not measured at all:

```bash
cat > models.txt <<'EOF'
Qwen/Qwen3.5-9B
openai/gpt-oss-20b      --attention-backend TRITON_ATTN
Qwen/Qwen3-30B-A3B      --gpu-memory-cap 0.95
Qwen/Qwen2.5-72B        --tp 4
EOF
python -m doolyprof.cli run-many --models-file models.txt --out runs/v1 --attention-backend FLASHINFER
```

Each line is a model and, optionally, its own options of `run` (`--tp`, `--attention-backend`,
`--flash-attn-version`, `--gpu-memory-cap`, `--max-seq-len`, `--max-num-batched-tokens`,
`--profile-comm`, ...), `--name` and `--split`;
the command line's options are every line's defaults. The four stages (trace and plan, plan,
measure and write, collectives), the plan table and the output folders are described in
[Profiling several models](../docker/README.md#profiling-several-models) of the Docker guide.
Options of `run-many` beyond those of the lines:

| Option | Default | Meaning |
|---|---|---|
| `--models-file` | (required) | One run per line: `MODEL [run options] [--name NAME] [--split N]`; `#` starts a comment. |
| `--out` | (required) | A folder per run (named after the model, its parallelism and backend, or `--name`), and `profile.db`. |
| `--db` | `OUT/profile.db` | Database to write to and reuse results from. |
| `--gpus N` | a GPU per run (per part) | How many GPUs to use: the ones `CUDA_VISIBLE_DEVICES` names, else free ones (as many as are free when fewer are, but at least the largest `--split`). |
| `--split N` | 1 | Measure each run's shapes in N parts at once, each on a GPU of its own, and write them as one run; a line's own `--split` wins. With fewer than N GPUs, nothing is run. |
| `--plan-only` | off | Trace and plan, print the plan, and stop. |
| `--overwrite` | off | Measure every shape again instead of reusing the database's. |

Only the coordinating process touches the database, one write at a time, so runs never race on
it: the database ends up as if the models had been profiled one after another with `run --db`.
Each run is written as soon as it is measured, so a run that fails, or a job stopped midway, leaves
only the shapes not yet written unmeasured; the same command again measures them.

A model whose sweep takes one GPU many hours (a long `--max-seq-len`) can be measured on several:
`--split N` deals its shapes into N parts, about 1/N of every operation's sweep each, its slow
shapes as evenly as its fast ones; the parts are measured at once on N GPUs and, once the last one
is done, written together as one run, as if one GPU had measured them. Without `--gpus`, run-many
takes a free GPU per part (only N when only one run is split N, however many are free); with
fewer than N GPUs free, it says which GPUs are busy and why, and runs nothing, since parts taking
turns on fewer GPUs would be no faster than a smaller `--split`. A part that fails is measured
once more; if it fails again the run is not written.

## Choosing GPUs

`run` takes a GPU nobody else is on: under 4 GiB in use, no kernels running, no other user's
process, and not taken by another `run`. With `--profile-comm` it takes one GPU per rank of the
largest group, as well linked as the free ones allow (NVLink before a shared PCIe switch, before
crossing CPU sockets), and `--gpus N` asks for another count. It stops when too few are free.
`CUDA_VISIBLE_DEVICES` picks the GPUs instead. (`docker/dooly-docker.sh` waits for free GPUs
instead of stopping: [Choosing GPUs](../docker/README.md#choosing-gpus).)

Collective measurements are labelled with the GPU model and whether the group is linked by
NVLink (e.g. `nvidia-h100-80gb-hbm3-nvlink`), so results from different machines never mix;
`DOOLY_TOPOLOGY` sets the label yourself. Communication is measured within one machine.

## What you get

A run folder holds:

| File | What it is |
|---|---|
| `trace/<model>_<tp>_dooly_trace.json` | The trace: every operation the model runs and how its shapes depend on the batch. |
| `trace.log` | The tracer's log. Look here if the trace fails. |
| `profile.db` | **The results**, a SQLite database (below). With `--db FILE` they go into that file instead. |
| `profile.log` | The profiler's log. Look here if profiling fails. |
| `profile_timings.csv` | How long the profiler spent on each operation (bookkeeping, not results), next to the database. |

Main tables of the database:

| Table | One row per |
|---|---|
| `signatures` | Distinct operation (`operation_name`, and its full description in `signature_json`). |
| `results` | Operation x batch configuration: `num_tokens`, `num_requests`, `is_prefill`, `kv_cache_size`, ... and the measured `mean/median/min/max/std_latency_ms`, with the `device` and `engine` it was measured on. |
| `profiled_models` | Deployment: backend and its version, tensor parallelism, data types, device, engine. |
| `model_operations` | How many times each operation runs in one forward pass of a deployment. |
| `coll_ops`, `coll_op_results` | The deployment's collectives, and (with `--profile-comm`) their latency by message size and group size. |
| `profile_runs` | Profiling run: device, engine, backend, package and driver versions, command line. |
| `run_files` | A run's `trace.log`, `profile.log` and trace, gzipped (home directory, user and host names written as `~`, `<user>`, `<host>`), so a run can be debugged later. |

For example, the median time of every operation at 64 tokens:

```bash
sqlite3 runs/qwen3-0.6b/profile.db "
  SELECT s.operation_name, r.num_tokens, r.num_requests, r.is_prefill, r.median_latency_ms
  FROM results r JOIN signatures s USING (signature_hash)
  WHERE r.num_tokens = 64 ORDER BY r.median_latency_ms DESC"
```

A run into a folder whose `profile.db` already has the operations measures nothing new
(`0 result rows`): use a new `--out`, or `--profiler-args=--overwrite` to measure again.

## Sharing results: export and import

Because results carry their device and engine, one database can hold several GPUs and engine
versions, and runs on different machines can share it. To share results as files, or keep them
under version control, `export` writes a database as a tree of CSV files and `import` merges a
tree back into a database:

```bash
python -m doolyprof.cli export --db runs/qwen3-0.6b/profile.db --out profiles
python -m doolyprof.cli import profiles --db merged.db
python -m doolyprof.cli verify profiles      # the tree is exactly what export writes
```

```
profiles/
├── compute/<gpu>/<engine>/<backend>/<model>/<deployment>/
│   ├── deployment.json   the deployment, and the runs that measured it (versions, options)
│   ├── model.csv         its operations: file, name, signature, calls per forward pass
│   ├── collectives.csv   its collectives: topology, group size, calls, how sizes scale
│   ├── <operation>-<signature>.csv   latency of one operation per batch shape
│   └── runs/<run_uid>/   each run's trace.log.gz, profile.log.gz and trace.json.gz
└── communication/<topology>/<engine>/
    ├── runs.json         the runs that measured them
    ├── runs/<run_uid>/   their logs and traces
    └── <collective>.csv  latency per group size and message size
```

For example `compute/nvidia-rtx-pro-6000-blackwell-server-edition/vllm-0.33.0/FLASH_ATTN-fa2/Qwen/Qwen3.8-27B/tp2-bfloat16-kvauto/`.

- The backend folder names the version of what implements it (`FLASH_ATTN-fa2`,
  `FLASHINFER-0.7.2.post1`, `TRITON_ATTN-3.8.0`).
- Each model folder is self-contained, so an operation two models share is in both.
- Each row of an operation's file starts with what it measures: `model`, `device`, `engine`,
  `backend`, `deployment` (the folder's names), `operation_name` and `signature_hash`. So the
  files can be read together without their paths, e.g. by DoolyDB's dataset viewer. Import reads
  these from the folder, so files written before these columns still import; `verify` rejects
  them until they are exported again.
- An operation is measured once per batch shape: a deployment of another tensor-parallel degree
  with the same operation (same shapes and kernels, e.g. RMSNorm over the full hidden size)
  reuses it, and `num_tensor_parallel_workers` records the degree of the run that measured it.
- Exporting into an existing tree replaces the folders of the deployments the database has (and
  its collectives' files) and leaves the others; importing never overwrites a result the
  database already has. Results measured before devices and engines were recorded are not
  exported.
- `DOOLY_DEVICE` and `DOOLY_ENGINE` override the device and engine labels.

## Contributing to DoolyDB

[DoolyDB](https://huggingface.co/datasets/dooly-project/DoolyDB) is the shared tree of DoolyProf
results on Hugging Face, in the layout above. Import it before profiling so your run only
measures what is not there yet for your GPU and engine, then send what you added as a pull
request. The steps, natively and with Docker, and what to do when `verify` fails:
[docs/how-to-contribute.md](../docs/how-to-contribute.md).

## Advanced: the two stages by hand

`run` calls two scripts, which can also run on their own, e.g. to inspect a trace before
profiling or to profile an existing trace again (`dooly trace` and `dooly profile` pass their
arguments to them):

```bash
# 1. Trace only
python -m doolyprof.run.run-tracer --model meta-llama/Llama-3.1-8B --tp 1

# 2. Profile that trace
python -m doolyprof.run.run-profiler \
    --model meta-llama/Llama-3.1-8B \
    --traces ./vllm_traces_tp/traces-FLASHINFER-bfloat16/tp_1/meta-llama_Llama-3_1-8B/*.json \
    --attention-backend FLASHINFER --max-batch-size 32 --max-seq-len 1024 --tp 1 \
    --db-path ./dooly_data.db
```

`examples/traces/` has two traces made this way. `run-e2e.py` runs both scripts in one command
(`python -m doolyprof.run.run-e2e --model ... --db-path ...`); `doolyprof.cli run` does the same
and also picks free GPUs, keeps the logs with the run and prints the summary, so prefer it.

For `--tp N`, the tracer sets `VLLM_FAKE_TP=N` and patches vLLM's `parallel_state` and
collective ops to no-ops, so the model runs on one GPU while reporting the shapes of an N-way
split.

## Layout

```
doolyprof/
├── cli.py      # `python -m doolyprof.cli`: run, trace, profile, test, export, import, verify
├── run_many.py # `run-many`: several models, one per GPU, each shape measured once
├── tracer/     # taint propagation through PyTorch ops
├── profiler/   # layer profiling and operation capture
├── run/        # entry points: run-tracer, run-profiler, run-e2e; collective profilers
└── tests/      # test suites (`python -m doolyprof.cli test`)
```
