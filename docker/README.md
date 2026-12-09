# Running DoolyProf with Docker

`docker/dooly-docker.sh` runs DoolyProf (and DoolySim) in the public image
`jhkjames1110/doolyprof`, on free GPUs of your machine. The image has everything DoolyProf
needs: CUDA 13.0, Python 3.11, vLLM 0.33, PyTorch 2.14, FlashInfer, DoolyProf and DoolySim, built
from this repository's main branch. You only need a Linux machine with an NVIDIA GPU and this
repository. Model weights are never downloaded: DoolyProf only needs a model's config and
tokenizer. How DoolyProf works, and what its results mean:
[doolyprof/README.md](../doolyprof/README.md#how-it-works).

- [What you need](#what-you-need) and [Quick start](#quick-start)
- [Example workloads](#example-workloads)
- [Profiling several models](#profiling-several-models)
- [FlashAttention versions](#flashattention-versions)
- [On a Google Cloud GPU](#on-a-google-cloud-gpu)
- [What you get](#what-you-get)
- [Commands](#commands)
- [Contributing to DoolyDB](#contributing-to-doolydb)
- [Choosing GPUs](#choosing-gpus) and [Multi-GPU models and communication](#multi-gpu-models-and-communication)
- [Models that need a license accepted](#models-that-need-a-license-accepted)
- [Settings](#settings), [Troubleshooting](#troubleshooting), [Updating, and building the image yourself](#updating-and-building-the-image-yourself)

---

## What you need

| | |
|---|---|
| **GPU** | An NVIDIA GPU. Tested on A100 80GB and RTX PRO 6000 Blackwell. One GPU is enough; communication profiling needs one GPU per rank. |
| **Driver** | NVIDIA driver 580 or newer (CUDA 13.0). Check with `nvidia-smi`. |
| **Docker** | Docker with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). |
| **Disk** | About 18 GB for the image (an 8 GB download); about 26 GB where Docker also keeps the download (its containerd image store). |
| **This repository** | For `docker/dooly-docker.sh`, the script that runs everything. |
| **python3** (optional) | Lets the script pick the best-connected GPUs. Without it, it takes the first free ones. |
| **Hugging Face token** | Every command needs one (create it at https://huggingface.co/settings/tokens; to contribute to DoolyDB it must be allowed to open pull requests). |

Save the token in a file only you can read (typed at a hidden prompt, so it stays out of your
shell history), and tell the script where it is, once per shell:

```bash
(umask 077; read -rsp "Hugging Face token: " T; echo; printf %s "$T" > ~/.hf-token.txt)
export HF_TOKEN_FILE=~/.hf-token.txt
```

`HF_TOKEN=<token>` works too. The commands that reach Hugging Face (`download`, `download-db`,
`upload`) use that token and never a login saved on the machine (`hf auth login`).

If your account cannot run `docker` without `sudo`, run this once in your shell and everything
below works unchanged:

```bash
export DOCKER="sudo docker"
```

---

## Quick start

Run these from the root of this repository.

**1. Get the image** (an 8 GB download, once):

```bash
docker pull jhkjames1110/doolyprof
```

**2. Check that Docker can see your GPUs:**

```bash
docker run --rm --gpus all --entrypoint nvidia-smi jhkjames1110/doolyprof -L
```

You should see one line per GPU, e.g. `GPU 0: NVIDIA A100 80GB PCIe (UUID: ...)`. If you see
`could not select device driver`, the NVIDIA Container Toolkit is missing.

**3. Run the self-test** (about a minute, one GPU):

```bash
docker/dooly-docker.sh test
```

It ends with:

```
[dooly] 14/14 suites passed
```

**4. Download a model's config and tokenizer** (a few MB, no weights):

```bash
docker/dooly-docker.sh download Qwen/Qwen3-0.6B
```

**5. Trace and profile the model:**

```bash
docker/dooly-docker.sh run --model Qwen/Qwen3-0.6B --out /out/qwen3-0.6b
```

This takes about 3 minutes the first time. You will see (the two `[dooly] /opt/venv/...` lines
in between show the commands it runs):

```
[dooly-docker] GPUs 0 -> jhkjames1110/doolyprof:latest run --model Qwen/Qwen3-0.6B --out /out/qwen3-0.6b
[dooly] traced in 107s: /out/qwen3-0.6b/trace/Qwen_Qwen3-0.6B_1_dooly_trace.json
[dooly] profile exit 0 in 58s: 311 result rows, 0 ops without a working parent
```

`profile exit 0` and `0 ops without a working parent` mean every operation was timed.
The results are in `dooly-out/qwen3-0.6b/` on your machine (see [What you get](#what-you-get)).

The first run on a new GPU is slower: FlashInfer and Triton compile kernels and keep them in
`~/.cache/dooly-docker`, so later runs reuse them. On B200-class Blackwell GPUs (compute
capability 10.x: B200, GB200, B300, GB300) FlashInfer also downloads the TensorRT-LLM kernels it
runs there (attention and MoE) from `edge.urm.nvidia.com` into the same folder the first time.

---

## Example workloads

`docker/example.sh` profiles three real models, one after another, each with a different
attention backend:

| Name | Model | What it shows | Attention backend |
|---|---|---|---|
| `dense` | `Qwen/Qwen3.8-27B`, tensor parallel 2 | A dense model (no experts) split in two; three of every four layers use linear attention (Gated DeltaNet), the fourth full attention. With two or more GPUs it also measures the all-reduces between the two ranks. | `FLASH_ATTN` |
| `moe` | `Qwen/Qwen3-30B-A3B` | A mixture of experts (128 experts, 8 used per token). | `FLASHINFER` |
| `hetero` | `openai/gpt-oss-20b` | Layers that alternate sliding-window and full attention. | `TRITON_ATTN` |

You need an 80 GB GPU (for Qwen3-30B-A3B), plus a second GPU for Qwen3.8-27B's communication.
None of the three models is gated; like every command, the script needs your token (`HF_TOKEN_FILE`):

```bash
docker/example.sh                      # all three: ~15 minutes the first time, ~10 after
docker/example.sh moe hetero           # just these two
```

It ends with a summary like this one (RTX PRO 6000 Blackwell; parts left out as `...`). The
first run on a machine takes about 5 minutes longer while FlashInfer and Triton compile kernels.

```
=== summary (./dooly-out/example)
dense   Qwen/Qwen3.8-27B         460s   ok
moe     Qwen/Qwen3-30B-A3B       77s    ok
hetero  openai/gpt-oss-20b       66s    ok

dense: 10 operations to profile, 276 result rows; calls per forward pass:
    GemmaRMSNorm                                 129   2 kinds: 128 + 1
    aten::linear                                 129   3 kinds: 64 + 64 + 1
    _C::silu_and_mul                              64
    QwenGatedDeltaNetAttention                    48
    Qwen3NextAttention                            16
    ...
    all_reduce (group of 2)                      129   collective
    collective latencies measured: 2528 on nvidia-rtx-pro-6000-blackwell-server-edition-pcie, groups of 2
...
hetero: 13 operations to profile, 384 result rows; calls per forward pass:
    ...
    Attention                                     24   2 kinds: 12 + 12
    MoERunner                                     24
```

Operations with the same name but different shapes or settings are profiled separately and
shown as *kinds*. Qwen3.8-27B's two MLP linear layers per block are two kinds (plus the output
layer), and its attention is two operations: 48 linear-attention (Gated DeltaNet) layers and 16
full-attention layers. gpt-oss's attention comes in two kinds, sliding-window and full, 12 layers
each. Each model's results are in `dooly-out/example/<name>/`, laid out as described next;
running an example again replaces them.

---

## Profiling several models

`run-many` profiles a list of models into one database, one model per GPU at a time. It traces
and plans every model before measuring anything, so it knows which operations and batch shapes
the models share: each shape any of them needs is measured once, by one model, and shapes the
database already has (from earlier runs, or imported from DoolyDB) are not measured at all.

List the models in a file under `./dooly-out/`, one per line, each followed by its own `run`
options if it needs any (`#` starts a comment):

```
# dooly-out/models.txt
Qwen/Qwen3.5-9B
openai/gpt-oss-20b      --attention-backend TRITON_ATTN
Qwen/Qwen3-30B-A3B      --gpu-memory-cap 0.95
Qwen/Qwen2.5-72B        --tp 4
```

```bash
docker/dooly-docker.sh download Qwen/Qwen3.5-9B openai/gpt-oss-20b Qwen/Qwen3-30B-A3B Qwen/Qwen2.5-72B
docker/dooly-docker.sh --gpus 4 run-many --models-file /out/models.txt --out /out/v1 --attention-backend FLASHINFER
```

Options on the command line are the defaults of every line (here FlashInfer), and a line's own
options win (gpt-oss uses Triton). Each model is profiled on one GPU, tensor parallelism
emulated as in `run`, so a 72B model at `--tp 4` needs one GPU too. Without `--gpus` the script
takes a GPU per model, or as many as are free (at least one). Links between the GPUs matter only
when a line has `--profile-comm`.

It works in four stages, and says when each starts:

1. **Trace and plan.** Each model is traced and loaded on a GPU of its own, which lists the batch
   shapes each of its operations will be measured at. Models are handed to GPUs as they free up.
2. **Plan.** For each operation, the shapes the database lacks; each one goes to a single model,
   the one that needs the most of them. A table shows, per model, how many shapes it needs, how
   many the database already has, how many it measures itself and how many other models measure
   for it. `--plan-only` stops here.
3. **Measure and write.** The models with the most to measure go first, one per GPU. As soon as a
   model is measured, its results go into the database with its logs and trace (one model at a
   time), so a job stopped midway, e.g. a preempted cloud VM, keeps every model it finished.
   A model with `--split N` is measured in N parts at once, each on a GPU of its own, and written
   as one model once its last part is done ([below](#splitting-a-long-sweep)).
4. **Collectives.** With `--profile-comm` on a line, once every model is measured, that model's
   collectives are measured on the first GPUs.

The database ends up as if the models had been profiled one after another with `run --db`.

Everything lands in `dooly-out/v1/`: `profile.db` (or the `--db` file, e.g. one DoolyDB was
imported into) and a folder per model, named after the model, its parallelism and its backend
(`Qwen3.5-9B-tp1-flashinfer/`, holding `trace/`, `trace.log`, `plan.log`, `profile.log`,
`write.log`, and `comm.log` with `--profile-comm`); `--name NAME` on a line names it yourself. The same model at two settings (e.g.
`--tp 1` and `--tp 4`) is two lines. All models must run on one kind of GPU, since one database run
covers one GPU type and engine.

On 4 A100s, eight 7-30B models (three Llama-3.1-8B variants, Llama-3.1-8B at `--tp 2`, two
Qwen2.5-7B variants, Command R7B and Qwen3-30B-A3B) took 5 minutes, against 10 minutes as one
`run --db` after another, with the same 1281 measured shapes and latencies within the GPUs' noise.

The run ends with a summary, one line per model. If a model fails, the others are still measured
and written, and the script exits 1. Run the same command again to measure what the failed model,
or a job stopped midway, left unmeasured: everything already written is reused. A model's results
are written when its measuring ends. While it measures, each operation's results are saved in its
folder as the operation's sweep ends, and a long sweep's every 5 minutes (`DOOLY_SAVE_EVERY_S`), as
are the results of each part of a split model that finished; the same command writes those into the
database first (as a run of their own), so only the rest is measured again.

### Splitting a long sweep

At a long `--max-seq-len` one model's sweep can take a GPU a day or more: Qwen3.8-27B at 262144
tokens is about 385,000 shapes, most of them attention at long KV caches. `--split N` on its line
(or on the command line, for every line) measures it on N GPUs at once:

```
# dooly-out/models.txt
Qwen/Qwen3.8-27B        --max-seq-len 262144 --gpu-memory-cap 0.975 --split 4
```

Its shapes are dealt into N parts, about 1/N of every operation's sweep each, largest first and
back and forth, so each part gets as many of the slow long-KV shapes as of the fast ones. The plan
prints how many shapes each part got (`--plan-only` too). The parts are handed to GPUs like models,
the biggest first, each starting its own engine with the model's token budget, so each GPU needs
the memory one unsplit run needs. Once the last part is measured, the parts' results are written
together, as one model with one run, its `profile.log` holding each part's log in turn; the
database is the same as an unsplit run's. Without `--gpus`, the script takes a free GPU per part
(N for one model split N, however many are free), and waits until N are free; with `--gpus` or
`--devices` naming fewer than N GPUs it stops at once. A part that fails is measured once more;
if it fails again, the model is not written (its other parts' results stay in
`results.partK.pkl`), and the same command measures it again.

---

## FlashAttention versions

The `FLASH_ATTN` backend comes in FlashAttention 2, 3 and 4, and which ones run depends on the GPU
(FlashAttention 3 on Hopper such as H100 and H200, 4 on Hopper and on B200-class Blackwell GPUs,
2 everywhere). DoolyProf uses FlashAttention 2 unless you pick another with `--flash-attn-version`;
`flash-attn-versions` asks vLLM which ones your GPU runs:

```bash
docker/dooly-docker.sh flash-attn-versions                         # e.g. ... --flash-attn-version 2 3 4
docker/dooly-docker.sh run --model MODEL --out /out/NAME-fa3 --flash-attn-version 3
docker/example.sh dense -- --flash-attn-version 3                  # the example that uses FLASH_ATTN
```

Each version is a backend of its own in the results (`FLASH_ATTN-fa2`, `FLASH_ATTN-fa3`, ...), and
part of the attention operation's signature, so one database can hold several versions: attention
measured with one is never reused for another, while operations that do not depend on attention
are shared. In an exported tree each version has its own folder. DoolySim does not choose among
versions yet (it picks a deployment by backend name): simulate from a database that holds one
FlashAttention version per model. To run the
other examples on FlashAttention too, add `--attention-backend FLASH_ATTN` after the `--`.

---

## On a Google Cloud GPU

Without a GPU machine of your own, `docker/gcp.sh` runs the examples on a Google Cloud VM from
your local machine (it needs only `gcloud`, logged in to a project, and git). It creates the VM
(`MACHINE`, by default `a3-highgpu-2g`: two H100 80GB linked by NVLink) from Google's Deep
Learning VM image with driver 580 in the first zone with capacity, installs Docker and the NVIDIA
Container Toolkit, runs `dooly-docker.sh test` and `example.sh`, copies the results to
`dooly-out/gcp/<vm>/` and deletes the VM:

```bash
HF_TOKEN_FILE=~/.hf-token.txt docker/gcp.sh                                 # 2x H100
MACHINE=a2-ultragpu-2g HF_TOKEN_FILE=~/.hf-token.txt docker/gcp.sh          # 2x A100 80GB
MACHINE=g4-standard-96 HF_TOKEN_FILE=~/.hf-token.txt docker/gcp.sh all -- moe hetero   # 2x RTX PRO 6000
HF_TOKEN_FILE=~/.hf-token.txt docker/gcp.sh all -- dense -- --flash-attn-version 4      # H100, FlashAttention 4
```

VMs are Spot by default (A3 High with fewer than 8 GPUs is Spot or Flex-start only), so the
project needs Spot quota for the GPU, and a preempted VM stops its run. Every VM deletes itself
after `MAX_RUN` (3h by default; it cannot be changed once the VM is up, so give long jobs more,
e.g. `MAX_RUN=12h`). Its boot disk outlives it, so a preemption or `MAX_RUN` loses neither the
results nor the downloads: the next `up` of the same VM boots from that disk again (in its zone),
and `DELETE_DISK=1 docker/gcp.sh down` deletes it. `all` deletes the disk itself once it has
fetched the results. Steps also run one at a time (`up`, `setup`, `run`,
`exec -- COMMAND`, `fetch`, `ssh`, `down`), e.g. with `KEEP=1` to keep the VM, and
`LOCAL_IMAGE=1` runs a thin image of your checkout's HEAD instead of the published one (to try a
fix, as in [AGENTS.md](AGENTS.md#tested-gpus-and-what-to-do-on-others)). If gcloud stops
answering while a run is in progress (network down, or the login expired: `gcloud auth login`),
gcp.sh keeps waiting and the run goes on on the VM; if it cannot reach gcloud at the end, it says
so and leaves deleting the VM to `docker/gcp.sh down` (or `MAX_RUN`). `docker/gcp.sh --help`
lists the settings.

---

## What you get

`/out/...` inside the container is `./dooly-out/...` on your machine, so a run with
`--out /out/NAME` writes to `dooly-out/NAME/`:

| File | What it is |
|---|---|
| `trace/<model>_<tp>_dooly_trace.json` | The trace. |
| `trace.log` | The tracer's log. Look here if the trace fails. |
| `profile.db` | **The results**, a SQLite database. With `--db /out/FILE.db` they go into that file instead. |
| `profile.log` | The profiler's log. Look here if profiling fails. It may say `Wrote N results` with N above the summary's row count: a batch shape measured twice in one run is stored once. |
| `profile_timings.csv` | The profiler's own bookkeeping, next to the database. |

The database's tables, an example query, and the tree of CSV files `export` writes:
[What you get](../doolyprof/README.md#what-you-get) and
[Sharing results](../doolyprof/README.md#sharing-results-export-and-import) in
doolyprof/README.md. The database also keeps both logs and the trace with the run, and `export`
writes them next to its measurements, so a run can be debugged later from there.

---

## Commands

Every command goes through `docker/dooly-docker.sh`:

```
docker/dooly-docker.sh [--gpus N | --devices LIST] COMMAND [options]
```

| Command | What it does |
|---|---|
| `download MODEL [MODEL ...]` | Downloads config and tokenizer files from Hugging Face into your cache. Uses no GPU. |
| `run --model MODEL --out /out/NAME [options]` | Traces, then profiles. The usual command. |
| `run-many --models-file /out/FILE --out /out/NAME [options]` | Profiles the models FILE lists into one database, one per GPU, measuring each shape once ([above](#profiling-several-models)). |
| `test` | Runs DoolyProf's unit tests. |
| `check-update` | Says whether Docker Hub has a newer image than your machine. |
| `export --db /out/NAME/profile.db --out /out/profiles` | Writes the database's results as CSV files, one per operation, in a folder tree by GPU, engine, backend, model and deployment ([layout](../doolyprof/README.md#sharing-results-export-and-import)). Uses no GPU. |
| `import /out/profiles --db /out/NAME/profile.db` | Merges such a tree into a database, so later runs on the same GPU and engine reuse its results. Uses no GPU. |
| `verify /out/profiles` | Checks that a tree is exactly what `export` writes, e.g. before contributing it to [DoolyDB](https://huggingface.co/datasets/dooly-project/DoolyDB). Uses no GPU. |
| `download-db /out/DoolyDB [--revision REV]` | Downloads [DoolyDB](https://huggingface.co/datasets/dooly-project/DoolyDB), or one of its revisions (a pull request's is `refs/pr/N`), into a folder. Uses no GPU. |
| `upload /out/DoolyDB "MESSAGE"` | Checks the folder with `verify`, then uploads it to DoolyDB as a pull request (never to main) and prints its URL and what it adds, changes and removes. Uses no GPU. |
| `trace ...` / `profile ...` | Runs only one stage, with the arguments of `doolyprof/run/run-tracer.py` / `run-profiler.py`. |
| `flash-attn-versions` | Lists the FlashAttention versions vLLM can run on your GPU, i.e. what `run --flash-attn-version` takes (one GPU). |

`run` takes the options of `python -m doolyprof.cli run`
([Commands and options](../doolyprof/README.md#commands-and-options)): `--tp`, `--dp`,
`--enable-expert-parallel`, `--attention-backend`, `--flash-attn-version`, `--max-batch-size`
(default 2), `--max-seq-len` (default 128), `--max-num-batched-tokens`, `--dtype`, `--gpu-memory-cap`, `--profile-comm`,
`--db`, `--tracer-args=...` and `--profiler-args=...`. Here `--out` and `--db` must start with
`/out/`, so they land in `./dooly-out/`. GPUs are chosen by the script ([below](#choosing-gpus)),
not by `--gpus` of `run`. `run-many` takes the same options as the defaults of every line of its
file (which must be under `/out/` too), plus `--db`, `--plan-only` and `--overwrite` (measure every
shape again).

---

## Contributing to DoolyDB

[DoolyDB](https://huggingface.co/datasets/dooly-project/DoolyDB) is the shared tree of
DoolyProf results. With the script, a contribution is `download-db`, `import`, `run --db`,
`export`, `verify` and `upload`, which opens a draft pull request for you to check and publish.
The steps, what to check before uploading and what to do when `verify` fails:
[docs/how-to-contribute.md](../docs/how-to-contribute.md#with-docker). A coding agent doing it
follows [AGENTS.md](AGENTS.md#contributing-to-doolydb).

---

## Choosing GPUs

By default the script takes **one free GPU**. A GPU counts as free when it has less than 4 GB in
use, runs no kernels (under 5% utilization over three seconds), has no other user's process, and no
other run of this script on it (a run locks each GPU it takes with `/tmp/dooly_gpu<i>.lock` until it
ends). On an account several people share, their processes look like yours, so memory, utilization
and the locks are what keep runs off their GPUs. If none is free, it prints
`waiting for 1 free GPU(s)` and checks again every minute.

- `--gpus N` takes N free GPUs. It picks the N with the fastest links between them
  (NVLink before a shared PCIe switch, before crossing CPU sockets). If only worse-connected
  GPUs are free it waits for better ones; `DOOLY_ANY_LINK=1` takes them anyway.
- `--devices 2,3` uses exactly those GPUs (numbers as `nvidia-smi` shows them), in that order.
  It waits while one of them is busy.
- `run-many` takes one GPU per model in its file by default (per part, with `--split`), or as many
  as are free when fewer are (at least one, and at least the largest `--split`: it waits for
  them), and takes them whatever their links unless a line has `--profile-comm`.

Inside the container the chosen GPUs are numbered 0, 1, ... in the order chosen.

---

## Multi-GPU models and communication

`--tp`, `--dp` and `--enable-expert-parallel` describe how the model would be split. The
computation is always traced and profiled on **one** GPU, as one rank of that split, so you can
profile a 70B model at `--tp 4` on a single GPU.

To also time the communication between ranks, add `--profile-comm` and give the run as many
GPUs as ranks:

```bash
docker/dooly-docker.sh --gpus 2 run --model Qwen/Qwen3-0.6B --tp 2 --out /out/qwen3-0.6b-tp2 --profile-comm
```

The summary line then also says how many collective measurements were stored, e.g.
`collective measurements: 2898 on nvidia-rtx-pro-6000-blackwell-server-edition-pcie x2`.

- Measurements are labelled with the GPU model and whether the group is connected by NVLink,
  so results from different machines never get mixed up. Set `DOOLY_TOPOLOGY=mylabel` to choose
  the label yourself.
- Groups larger than the number of GPUs you gave are skipped with a warning.
- Communication is measured within one machine only.
- Each measurement includes the CPU's launch of the call, so while it measures, each rank's
  thread runs only on physical CPU cores no other rank uses (its share of the idle cores close
  to its GPU, read from the machine's CPU topology). Two ranks on the two hyperthreads of one
  core would make small collectives look up to twice as slow. The log names each rank's CPUs
  (`timing thread limited to ...`); `DOOLY_COMM_PIN_CPUS=0` turns this off.

### Long contexts

DoolyProf assumes no prefill chunk size, so it starts its profiling engine with a budget of
`--max-seq-len` tokens per step (vLLM's `max_num_batched_tokens`). vLLM's start-up runs one forward
pass of that many tokens, which for a long `--max-seq-len` (262144 for Qwen3.8-27B) can need more
memory than the GPU has. Then the engine is started again with half the budget, and so on, until it
starts: the largest budget vLLM accepts on that GPU and TP. Steps with more new tokens than that
budget are then not measured, since no deployment on that GPU and TP runs them, while KV-cache sizes
still go up to `--max-seq-len`. The summary says so (`token budget N of M`), and the database keeps
the budget with the run (`profile_runs.stack_json`, `token_budgets`). Each halving is logged in
`profile.log` with vLLM's reason: either the start-up pass did not fit, or what it left could not
hold the KV cache of one `--max-seq-len` sequence. In the second case a higher `--gpu-memory-cap`
keeps a larger budget: Qwen3.8-27B at 262144 tokens on one A100 80GB (TP 1) starts with 16384 tokens
at the default cap and with 65536 at `--gpu-memory-cap 0.975`. `--max-num-batched-tokens N`
sets the budget yourself, e.g. to profile a deployment that chunks prefills at N tokens; it is used
as given.

An engine that starts with a budget can still run out of memory in its largest steps: vLLM's
start-up pass runs attention-style layers without their metadata, and they then skip their core
(FlashInfer attention returns zeros, Gated DeltaNet returns at once), so the memory a large step's
attention needs was never set aside. With the 65536-token budget above, Qwen3.8-27B's Gated
DeltaNet ran out of memory in every step above about 31K new tokens. So while planning, each op
that needs its layer's metadata runs once in the engine at its largest step (with the most KV cache
at that step), and when that does not fit, the largest of its steps that does is found by
bisection: steps of more new tokens are then neither planned nor measured, for every op, as with a
reduced budget. `plan.log` (`profile.log` for `dooly run`) says so (`[BUDGET] <op>: a step of N new tokens runs out of GPU
memory ...`), the summary too (`steps of more than N new tokens not measured`), and the run's
`token_budgets` keep the cap (`step_token_cap`). A shape that still runs out of memory while it is
measured is skipped (`[PROFILER] OOM for ...` in `profile.log`), and the summary counts them
(`N shapes not measured (out of GPU memory)`).

---

## Models that need a license accepted

Some models (Llama, Gemma, ...) require accepting a license on huggingface.co. Accept it on the
model's page with the account your token belongs to, then download as usual:

```bash
docker/dooly-docker.sh download meta-llama/Llama-3.1-8B      # with HF_TOKEN_FILE set
```

Only `download` uses the internet; tracing and profiling run offline from your cache. The
exception is the first run on a B200-class Blackwell GPU (B200, GB200, B300, GB300): FlashInfer
downloads the TensorRT-LLM kernels it runs there from `edge.urm.nvidia.com` into `DOOLY_CACHE`
(132 files, 85 MB for the three [example workloads](#example-workloads) on a GB200). A machine that
cannot reach that host needs a `DOOLY_CACHE` copied from one that ran the same models on the same
kind of GPU with the same image; from then on it runs offline.

---

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `DOCKER` | `docker` | The docker command, e.g. `sudo docker`. |
| `DOOLY_OUT` | `./dooly-out` | Host folder that appears as `/out` in the container. |
| `HF_CACHE` | `~/.cache/huggingface` | Host Hugging Face cache (models are downloaded here). On an account others use too, set a folder of your own, and keep it the same from `download` to `run`. |
| `DOOLY_CACHE` | `~/.cache/dooly-docker` | Host folder for compiled kernels. On an account others use too, set a folder of your own. |
| `DOOLY_IMAGE` | `jhkjames1110/doolyprof:latest` | The image to run. |
| `HF_TOKEN_FILE` | | A file that holds your Hugging Face token (this or `HF_TOKEN` is required). |
| `HF_TOKEN` | | The token itself, instead of `HF_TOKEN_FILE`. |
| `DOOLY_DB_REPO` | `dooly-project/DoolyDB` | The dataset `download-db` and `upload` use. |
| `DOOLY_ANY_LINK` | | `1`: take free GPUs even when better-connected ones exist but are busy. |
| `DOOLY_TOPOLOGY` | derived | Label for communication measurements. |
| `DOOLY_UPDATE_CHECK` | `1` | `0`: skip comparing your image with Docker Hub's before each command. |

---

## Troubleshooting

| You see | What to do |
|---|---|
| `permission denied ... docker.sock` | `export DOCKER="sudo docker"` |
| `could not select device driver "" with capabilities: [[gpu]]` | Install the NVIDIA Container Toolkit and restart Docker. |
| `MODEL is not in ... (the image works offline)` | Run `docker/dooly-docker.sh download MODEL` first. |
| `waiting for N free GPU(s)` | All GPUs are busy. Wait, or name GPUs with `--devices`. A run killed with `kill -9` leaves its lock behind: when no run is on GPU *i*, its owner removes it with `rmdir /tmp/dooly_gpu<i>.lock`. |
| `trace failed (exit N); see .../trace.log` | Read the end of `dooly-out/NAME/trace.log`. If vLLM says the attention backend is not supported on your GPU, try another `--attention-backend`. |
| `profile exit 1` or `ops without a working parent` above 0 | Read `dooly-out/NAME/profile.log`; please report it with the log. |
| KV cache too small for the trace batch | Add `--gpu-memory-cap 0.95`. |
| `token budget N of M (the GPU could not run more ...)` in the summary | A long `--max-seq-len` (e.g. 262144): the profiling engine did not start with a budget of `--max-seq-len` tokens per step, so it was started with half, and so on, until it did ([Long contexts](#long-contexts)). Nothing to do unless you need the longer steps: then `--gpu-memory-cap 0.975` (when `profile.log` says the KV cache did not fit) or a larger `--tp`. |
| `argument --profiler-args: expected one argument` | Use the `=` form: `--profiler-args=--overwrite`. |
| `0 result rows` when running again with the same `--out` | Operations already in that folder's `profile.db` are not measured again (DoolyProf reuses what it has). Use a new `--out`, or add `--profiler-args=--overwrite` to measure again. |
| `Docker Hub has a newer jhkjames1110/doolyprof:latest (built ...) than this machine (built ...)` | Your copy of the image was built before Docker Hub's. Run the `docker pull` command it prints. |
| `Chat template warmup failed` with a traceback, `FlashInfer's precompiled kernels are missing`, or `Unknown vLLM environment variable detected: VLLM_FAKE_*` in `trace.log` / `profile.log` | Harmless: vLLM runs without a tokenizer, compiles (on B200-class GPUs also downloads) the FlashInfer kernels it needs (kept in `DOOLY_CACHE`), and does not know DoolyProf's own `VLLM_FAKE_*` settings (how it emulates the ranks of `--tp`). |
| `AssertionError: Failed to get checksums.txt from ...` (or another FlashInfer download error) in `trace.log` / `profile.log`, on a B200-class Blackwell GPU | FlashInfer could not download the TensorRT-LLM kernels it runs there: the machine cannot reach `edge.urm.nvidia.com`. Allow that host, or copy a `DOOLY_CACHE` from a machine that ran the same models on the same kind of GPU with the same image. |

---

## Updating, and building the image yourself

`jhkjames1110/doolyprof:latest` is the code on the repository's main branch. Docker downloads it
only when your machine has no copy, so before each command the script compares your copy with
Docker Hub's and, if Docker Hub's was built later, prints a warning with both build dates and
commits and the command to update (it still runs your copy; `DOOLY_UPDATE_CHECK=0` turns the
check off). `docker/dooly-docker.sh check-update` runs the check by itself, and also says when
your copy is the newer one (e.g. built here from a newer commit) or a build of the same commit. To update:

```bash
docker pull jhkjames1110/doolyprof
```

To see which commit your image was built from:

```bash
docker inspect --format '{{index .Config.Labels "org.opencontainers.image.revision"}}' jhkjames1110/doolyprof
```

To build the image from this repository instead:

```bash
docker build -f docker/Dockerfile --build-arg DOOLY_REVISION=$(git rev-parse HEAD) -t doolyprof:local .
DOOLY_IMAGE=doolyprof:local docker/dooly-docker.sh test
```
