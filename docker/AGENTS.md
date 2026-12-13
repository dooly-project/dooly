# DoolyProf in Docker: instructions for agents

This file is for coding agents that run DoolyProf for a user. People should read
[README.md](README.md). Everything here is run from the repository root.

## What this is

- `docker/dooly-docker.sh` runs the public image `jhkjames1110/doolyprof:latest` (vLLM 0.33,
  PyTorch 2.14, CUDA 13.0, DoolyProf and DoolySim; `latest` is the repository's main branch).
- `run` traces a model (records every distinct GPU operation and how its shapes depend on the
  batch), then profiles it (times each operation over batch sizes) into a SQLite database.
- The image is **offline** (`HF_HUB_OFFLINE=1`). A model must be fetched with `download` first.
  Weights are never needed; `download` fetches only config and tokenizer files.
- Compute is always traced and profiled on one GPU, also for `--tp N` / `--dp N` (one rank
  of the split is emulated). Real multi-GPU runs are needed only for `--profile-comm`.
- Every command of `dooly-docker.sh` and `example.sh` needs a Hugging Face token:
  `export HF_TOKEN_FILE=/path/to/token.txt`, the path of a file that holds it (ask the user for
  the path), or `HF_TOKEN`. Only `download`, `download-db` and `upload` hand it to a container,
  and they never use a login saved on the machine.
- On an account other people use too (e.g. a shared `ubuntu`), first point `HF_CACHE` and
  `DOOLY_CACHE` at folders of your own (e.g. in your workspace): the defaults,
  `~/.cache/huggingface` and `~/.cache/dooly-docker`, are that account's. Keep the same `HF_CACHE`
  from `download` to `run`. There the script cannot tell other people's GPU processes from yours:
  it goes by memory in use, utilization and the lock folders ([Rules](#rules)).

## Tested GPUs, and what to do on others

DoolyProf has been tested only on NVIDIA **RTX PRO 6000 Blackwell Server Edition** (96 GB, compute
capability 12.0), **A100 80GB PCIe** (8.0) and **H100 80GB HBM3** (9.0; with FlashAttention 2, 3
and 4) GPUs, with the image's vLLM, PyTorch and CUDA. On any other GPU expect bugs nobody has hit
yet, typically where vLLM picks a different implementation for that GPU: FlashAttention 4 or a
newer FlashInfer path (TRT-LLM kernels) on B200-class Blackwell GPUs, other Triton or CUTLASS
kernels, or kernels compiled on first use that fail for that compute capability. These bugs are
yours to deal with; do not hand them back to the user as they are:

1. Find the cause in `trace.log`, `profile.log` and the traceback: which operation, which library,
   which call.
2. Try what needs no code change first: another `--attention-backend` that vLLM supports on this GPU,
   `--gpu-memory-cap`, or an empty `DOOLY_CACHE` of your own if a compiled kernel is broken.
3. If DoolyProf itself is wrong (the tracer misses or misrecords an operation, the profiler cannot
   run one, `ops without a working parent` > 0), fix it in your clone of the repository. The fix
   must be general: no special case for one GPU, library version, model or configuration (no
   hard-coded names, versions or shapes), and nothing other GPUs measure may change. Commit it in
   your clone, build a thin local image with it (the recipe at the end of this file, tagged e.g.
   `doolyprof:local-fix`, with `--build-arg DOOLY_REVISION=$(git rev-parse HEAD)`) and run every
   command with `DOOLY_IMAGE=doolyprof:local-fix`. Never push that image.
4. With a fix, `docker/dooly-docker.sh test` must still pass every suite and the run must meet the
   success criteria below.
5. Tell the user what failed, why, and what you changed (the diff or the commit in your clone), so
   the fix can go into the repository. If you contribute to DoolyDB with it, say so in your report:
   the pull request stays a draft until the user has looked.

## Preflight (run in order; stop and report on the first failure)

| Check | Command | Expected |
|---|---|---|
| Token | `test -r "$HF_TOKEN_FILE" && test -s "$HF_TOKEN_FILE" && echo ok` | `ok`. Otherwise ask the user for the path of their token file. Never read, print or copy it. |
| Driver | `nvidia-smi --query-gpu=index,name,driver_version,memory.used --format=csv` | GPUs listed, driver >= 580 |
| Docker access | `docker info >/dev/null && echo ok` | `ok`. If permission denied: `export DOCKER="sudo docker"` and use `$DOCKER` below (do not run `sudo` for anything else). |
| Image | `${DOCKER:-docker} pull jhkjames1110/doolyprof` | `Status: ...` with digest; 8 GB the first time. Skip it if the user says the image here is the one to use; `docker/dooly-docker.sh check-update` then says whether it or Docker Hub's was built later. On an arm64 machine (`uname -m` is `aarch64`: GB200, GH200) the published image cannot run: build one instead (`docker build -f docker/Dockerfile --build-arg DOOLY_REVISION=$(git rev-parse HEAD) -t doolyprof:local .`, from the repository root) and `export DOOLY_IMAGE=doolyprof:local`. |
| GPUs in containers | `${DOCKER:-docker} run --rm --gpus all --entrypoint nvidia-smi ${DOOLY_IMAGE:-jhkjames1110/doolyprof} -L` | One `GPU i: ...` line per GPU. `could not select device driver` = NVIDIA Container Toolkit missing: report to the user, do not install system packages yourself. |
| Self-test | `docker/dooly-docker.sh test` | Last line `[dooly] N/N suites passed` (every suite passed), exit 0, ~1 min |
| FlashAttention versions | `docker/dooly-docker.sh flash-attn-versions` | Last line `[dooly] <GPU> (compute capability X.Y): --flash-attn-version ...`: the versions to run, see [FlashAttention versions](#flashattention-versions) |

## Commands

```bash
docker/dooly-docker.sh download MODEL [MODEL ...]                 # no GPU; seconds
docker/dooly-docker.sh run --model MODEL --out /out/NAME          # 1 GPU
docker/dooly-docker.sh --gpus N run-many --models-file /out/FILE --out /out/NAME   # several models, 1 GPU each
docker/dooly-docker.sh --gpus N run --model MODEL --tp N --out /out/NAME --profile-comm
docker/dooly-docker.sh --devices 2,3 run ...                      # exact host GPUs, in this order
docker/dooly-docker.sh test
docker/dooly-docker.sh flash-attn-versions                        # which --flash-attn-version this GPU runs
docker/dooly-docker.sh run --model MODEL --out /out/NAME-fa3 --flash-attn-version 3
docker/dooly-docker.sh check-update                               # is Docker Hub's image built later?
docker/dooly-docker.sh export --db /out/NAME/profile.db --out /out/profiles   # no GPU; CSV tree
docker/dooly-docker.sh import /out/profiles --db /out/NAME/profile.db         # no GPU; merge a tree
docker/dooly-docker.sh verify /out/profiles                                   # no GPU; tree == export?
docker/dooly-docker.sh run --model MODEL --out /out/NAME --db /out/dooly.db   # profile into, reuse from, a db
docker/dooly-docker.sh download-db /out/DoolyDB [--revision refs/pr/N]        # no GPU; DoolyDB, or a PR's revision
docker/dooly-docker.sh upload /out/DoolyDB "ORG/MODEL on GPU"                 # no GPU; verify, then a draft PR
docker/example.sh [dense] [moe] [hetero] [-- RUN-OPTIONS]        # example workloads, see below
```

Contributing to DoolyDB: see [its section](#contributing-to-doolydb) below.

`docker/example.sh` runs `Qwen/Qwen3.8-27B` at `--tp 2` (`FLASH_ATTN`; on 2 GPUs with
`--profile-comm` when the machine has two), `Qwen/Qwen3-30B-A3B` (`FLASHINFER`, needs an 80 GB GPU)
and `openai/gpt-oss-20b` (`TRITON_ATTN`), downloading configs it does not find in `HF_CACHE`.
None of the three is gated, but like every command it needs the token (`HF_TOKEN_FILE`).
It exits 0 only if every model's summary row says `ok`; results are in `$DOOLY_OUT/example/NAME/`,
each run's output in `$DOOLY_OUT/example/NAME.log`.

- `--out` must start with `/out/`; it maps to `$DOOLY_OUT` (default `./dooly-out`) on the host.
- Pass extra stage arguments with the `=` form: `--profiler-args=--overwrite`. The space form
  (`--profiler-args "--overwrite"`) is rejected by argparse.
- Other `run` options: `--dp N`, `--enable-expert-parallel`, `--attention-backend`
  (`FLASH_ATTN` default, `FLASHINFER`, `TRITON_ATTN`, MLA backends for MLA models),
  `--flash-attn-version N` (2 by default; see below), `--max-batch-size` (2), `--max-seq-len` (128),
  `--max-num-batched-tokens N` (the engine's budget of new tokens per step; leave it unset unless the
  user asks for a chunked-prefill size), `--dtype` (`bfloat16`), `--gpu-memory-cap F`. `example.sh ... -- OPTIONS` passes options to every
  run, e.g. `docker/example.sh dense -- --flash-attn-version 3`.
- Gated models: the token's account must have accepted the model's license on its page.

## Profiling several models

To profile more than one model on a machine, use `run-many`, not one `run` after another: it traces
and plans all of them first, then measures each batch shape any of them needs once, on one GPU per
model, and writes everything into one database
([README: Profiling several models](README.md#profiling-several-models)).

1. Write the models file under `$DOOLY_OUT` (default `./dooly-out`), one model per line, each with the
   `run` options it needs beyond the command line's (`#` starts a comment). Options on the command
   line are every line's defaults. One line per deployment: the same model at another `--tp`, another
   backend or another FlashAttention version is another line, e.g.
   ```
   Qwen/Qwen3-8B
   Qwen/Qwen3-8B   --attention-backend FLASH_ATTN --flash-attn-version 3
   Qwen/Qwen3-8B   --attention-backend FLASH_ATTN --flash-attn-version 4
   ```
2. `download` every model of the file (the script stops and lists the missing ones otherwise).
3. Optionally check the plan first: `--plan-only` traces and plans, prints the table (per run: shapes
   needed, already in the database, measured by this run, by other runs) and stops; run the same
   command without it afterwards (it traces again).
4. Run it in the background (see [Timing](#timing-for-timeouts-and-background-jobs)) and judge it by
   the [success criteria](#success-criteria).
5. If a run fails, read the logs in its folder (`trace.log`, `plan.log`, `profile.log`, `write.log`,
   `comm.log`), fix the cause as for `run`, and run the same command again: what was written is reused,
   so only the shapes the failed run was given are measured. The same holds after the job was stopped
   (a preempted VM): every run that finished measuring is already in the database.

All models of one `run-many` must run on one kind of GPU (one device label), since the database run
is per GPU type and engine; use `--gpus N` or `--devices LIST` to keep it on matching GPUs.

A model whose sweep would take one GPU many hours (a long `--max-seq-len`, e.g. 262144) gets
`--split N` on its line: its shapes are measured in N parts at once, each on a GPU of its own, and
written as one run once the last part is done
([README: Splitting a long sweep](README.md#splitting-a-long-sweep)). Without `--gpus` the script
takes a free GPU per part and waits until at least N are free (fewer would only make the parts take
turns); each part needs the memory one unsplit run needs.

## FlashAttention versions

The `FLASH_ATTN` backend has several FlashAttention versions, and vLLM runs a different one on
different GPUs (on an H100 it would pick 3, on a B200 4); DoolyProf measures FlashAttention 2 unless
told otherwise. So on every GPU, test every version it runs:

1. `docker/dooly-docker.sh flash-attn-versions` asks vLLM which versions this GPU runs (its last
   line lists them; the other lines say why the rest are not supported). Do not guess from the GPU's
   name.
2. Run each model you test or contribute with `--attention-backend FLASH_ATTN` once per listed
   version: `--flash-attn-version N`, a new `--out` per version (e.g. `/out/NAME-fa3`), or one line per
   version in a `run-many` file ([above](#profiling-several-models)); one shared `--db` is fine, because the version is part of the attention operation's signature (traces made
   before that change give every version one signature: trace again rather than reuse them). Never
   set the version in only one of `--tracer-args`/`--profiler-args`: the trace and the measurements
   must use the same one.
3. Each run must meet the [success criteria](#success-criteria). vLLM refuses a version the GPU cannot
   run (the trace fails), and switches versions by itself for some models (ALiBi needs 2; on Hopper,
   head sizes above 256 move 3 to 4); `run` then stops before profiling with `not profiled: vLLM used
   FlashAttention X, not the N asked for`. Check it anyway:
   `grep "Using FlashAttention version" dooly-out/NAME-faN/trace.log dooly-out/NAME-faN/profile.log`
   must show N in both. A run that shows another number is not to be used or contributed; report it.
4. Each version is its own backend in the results (`FLASH_ATTN-fa2`, `FLASH_ATTN-fa3`, ...): attention
   measurements of one version are never reused for another, operations that do not depend on the
   attention backend are, and `export` writes one folder per version. Report the versions you ran,
   and the ones that failed with the error from `trace.log`. DoolySim cannot choose among versions
   yet: a database you hand it should hold one FlashAttention version per model.

A version that fails where the others work is a bug to handle as in
[Tested GPUs](#tested-gpus-and-what-to-do-on-others) (FlashAttention 3 and 4 failed in the tracer until
it handed plain numbers to CuTe kernels and took FlashAttention 3's undefined outputs as they are).

## Contributing to DoolyDB

[DoolyDB](https://huggingface.co/datasets/dooly-project/DoolyDB) is the shared result tree on
Hugging Face. You do the whole contribution, upload included, and you check it yourself:
`dooly verify` only proves the folder is what `dooly export` writes, not that it holds what you
meant to add. The walkthrough for people is [docs/how-to-contribute.md](../docs/how-to-contribute.md).

```bash
export HF_TOKEN_FILE=/path/to/token.txt                     # from the user
docker/dooly-docker.sh download-db /out/DoolyDB-base        # untouched copy, to compare against
docker/dooly-docker.sh download-db /out/DoolyDB             # the copy your results go into
docker/dooly-docker.sh import /out/DoolyDB --db /out/dooly.db
docker/dooly-docker.sh download MODEL
docker/dooly-docker.sh run --model MODEL --out /out/NAME --db /out/dooly.db --max-batch-size 32 --max-seq-len 8192
docker/dooly-docker.sh export --db /out/dooly.db --out /out/DoolyDB
docker/dooly-docker.sh verify /out/DoolyDB
# your own checks (below), then:
docker/dooly-docker.sh upload /out/DoolyDB "MODEL on GPU"
# your checks of the pull request (below)
```

`upload` runs `dooly verify` again and stops if it fails, uploads as the token's account (it
prints which), always as a pull request (never a commit to main), and prints the pull request's
number and URL and what it adds, changes and removes compared with main.

`download-db` leaves Hugging Face's download bookkeeping in `.cache/huggingface/` inside the
folder; `verify` and `upload` ignore it (hence `--exclude=.cache` below). `hf` may also leave its own
`.agent_harnesses.json` in `HF_CACHE`; it is harmless. While DoolyDB has nothing
for this GPU and engine version, `import` adds 0 rows and the run measures every operation; later
runs reuse what is there (a model's variants share most operations).

Check before uploading (stop and report on any failure; do not upload a folder you could not check):

1. **Only your folders are new.** `diff -rq --exclude=.cache dooly-out/DoolyDB-base dooly-out/DoolyDB`
   prints only `Only in dooly-out/DoolyDB/...: X` lines, where X is your deployment's folder (one per
   backend you ran, e.g. per FlashAttention version) or the highest folder above it that DoolyDB did
   not have yet (in an empty DoolyDB, `Only in dooly-out/DoolyDB: compute`); with `--profile-comm`
   also the collective files of your topology under `communication/`. When X is above your
   deployment, `find dooly-out/DoolyDB/compute -name deployment.json` must list only yours besides
   those of the base. A `Files ... differ` line for an existing deployment is allowed only where
   that deployment shares an operation with yours and you measured batch shapes of it that DoolyDB
   lacked (one measurement per batch shape serves every deployment with the operation, e.g. a TP 2
   run whose larger token budget reaches steps a TP 1 run could not): its operation CSVs only gain
   rows, with every row of the base unchanged
   (`comm -23 <(sort BASE_FILE) <(sort NEW_FILE)` prints nothing), and its `deployment.json` only
   gains your run in `runs[]`. Any other change to an existing file means stop; so does a row of
   the base that is gone or changed, which happens when DoolyDB gained rows after your `import`
   (another pull request merged while you ran): rebuild on the current DoolyDB, below.
2. **The folder names what you ran**: `compute/<gpu>/<engine>/<backend>/<org>/<model>/<deployment>/`,
   with `<gpu>` this GPU (`nvidia-smi` name), `<engine>` the image's vLLM version, `<backend>` your
   `--attention-backend` with the version of what implements it (`FLASH_ATTN-fa<N>` for the
   FlashAttention version you ran, `FLASHINFER-<version>`, ...), and `<deployment>` your
   `tp<N>-<dtype>-kv<cache dtype>`.
3. **deployment.json** has the right `model`, `device`, `engine`, `backend` and `dtype`, and the
   command line in `runs[].stack.argv` holds no path you would not share (paths under `/out/` are
   fine). The same goes for your run's logs and trace in the folder's `runs/<run_uid>/` (`run_uid`
   from `runs[]`): `zcat .../runs/<run_uid>/*.gz | grep -nE "/home/|$(whoami)|$(hostname)"` should
   print nothing you would not share. DoolyProf writes home directories as `~`, and your user and
   host names as `<user>` and `<host>`; in Docker the logs only show paths inside the container.
4. **model.csv lists every operation file and nothing is missing**: each `file` it names exists,
   and every other CSV in the folder is `model.csv` or `collectives.csv`; `runs/<run_uid>/` of your run
   holds `trace.log.gz`, `profile.log.gz` and `trace.json.gz`. Per-layer operations have a `count`
   equal to the model's `num_hidden_layers` (its `config.json` in `HF_CACHE`) or a multiple of it;
   the embedding and the sampler run once.
5. **The numbers are sane**: every operation file has rows; all latencies are positive and finite,
   and min <= median <= max on each row; a linear operation's median latency is higher at the
   largest `num_tokens` than at the smallest. Between neighbouring sizes it may dip (the matrix
   library switches kernels) or stay flat (the output layer, whose large weight dominates small
   batches): that is normal. A curve that falls overall, or the same latency at every size, is not.
   The folder's rows add up to R from the run's summary when the database had none of these
   operations before.

**If DoolyDB changed since your `import`** (a pull request merged while you ran), exporting your
database onto a new download can replace the rows that pull request added, wherever you measured
the same operation and batch shape: `import` never overwrites, so whichever database holds a row
first keeps it. Put your results on top of the current DoolyDB instead, so DoolyDB's rows win and
only yours that are new are added (as in
[docs/how-to-contribute.md](../docs/how-to-contribute.md#if-verify-fails)):

```bash
rm -rf dooly-out/DoolyDB-base dooly-out/DoolyDB dooly-out/mine dooly-out/rebased.db   # the old downloads
docker/dooly-docker.sh download-db /out/DoolyDB-base        # the current DoolyDB, to compare against
docker/dooly-docker.sh download-db /out/DoolyDB             # the copy your results go into
docker/dooly-docker.sh export --db /out/dooly.db --out /out/mine
docker/dooly-docker.sh import /out/DoolyDB-base --db /out/rebased.db   # DoolyDB first
docker/dooly-docker.sh import /out/mine --db /out/rebased.db           # then yours: only what is new
docker/dooly-docker.sh export --db /out/rebased.db --out /out/DoolyDB
```

then check again from step 1.

Check after uploading:

6. `upload` printed `pull request #N`, the account you expected, `changes 0, removes 0` (unless
   step 1 showed collective files or existing files that only gained rows: then exactly those
   after `~`) and only your folders after `+`.
7. **The pull request holds exactly your folder**:
   `docker/dooly-docker.sh download-db /out/pr-N --revision refs/pr/N`, then
   `diff -rq --exclude=.cache dooly-out/DoolyDB dooly-out/pr-N` prints nothing, and
   `docker/dooly-docker.sh verify /out/pr-N` is valid.
8. **It is an open draft by that account** (public dataset, no token needed):
   `${DOCKER:-docker} run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HUB_OFFLINE=0 --entrypoint python ${DOOLY_IMAGE:-jhkjames1110/doolyprof} -c
   "from huggingface_hub import HfApi; d = HfApi().get_discussion_details('dooly-project/DoolyDB', N, repo_type='dataset'); print(d.status, d.author, d.title)"`
   prints `draft <account> <your message>`.

Then report the pull request's URL and the result of each check. It stays a draft: the user
publishes it on its page (the dataset's Community tab) unless they told you to. If a check fails
after uploading, do not edit the pull request; tell the user (fix the folder and upload a new one
if they agree).

Token rules: use only the token file the user gave you (or their `HF_TOKEN`). Never read, print,
copy or log it, never put a token on a command line or in a file you write, never ask for one in
chat, and never use a login saved on the machine or a token you find elsewhere.

## Timing (for timeouts and background jobs)

Measured on one RTX PRO 6000 Blackwell; an A100 is similar.

| Step | Typical |
|---|---|
| `download` | 1-10 s |
| `download-db`, `upload` | seconds to a minute (grows with DoolyDB) |
| `test` | ~1 min |
| `flash-attn-versions` | ~30 s |
| `run`, small model (Qwen3-0.6B) | ~3 min first time, ~1.5 min after |
| `run`, 8B model | 3-5 min |
| `--profile-comm`, 2-4 GPUs | adds 2-8 min |
| `example.sh`, all three | ~10 min with compiled kernels (dense ~8, moe ~1.5, hetero ~1); ~15 min the first time |
| `run-many` | ~1 min per round of models on the GPUs to trace and plan, then measuring (largest share first), then ~10 s per model to write: 8 models of 7-30B on 4 A100s ~5 min, against ~10 min as one `run` after another |
| First run on a new GPU | add several minutes (kernel compilation, cached in `$DOOLY_CACHE`) |

Run anything longer than ~2 minutes in the background and poll its output.

## Success criteria

`run` prints (stderr/stdout of the script):

```
[dooly] traced in Ns: /out/NAME/trace/<model>_<tp>_dooly_trace.json
[dooly] profile exit 0 in Ns: R result rows, 0 ops without a working parent[, collective measurements: ...]
[dooly] kept trace.log, profile.log and the trace in /out/... with run <run_uid> (dooly export writes them ...)
```

A run succeeded only if **all** hold:

1. the script's exit status is 0;
2. `profile exit 0` and `0 ops without a working parent`;
3. `dooly-out/NAME/profile.db` exists and has the run's rows:
   `SELECT COUNT(*) FROM results WHERE run_id = (SELECT MAX(run_id) FROM profile_runs)` is R (> 0).
   R counts the rows this run added: a batch shape measured twice in one run is one row;
4. with `--profile-comm`: the `collective measurements:` part names a count > 0 and no
   `skipped ...-rank groups` (unless you gave fewer GPUs than ranks on purpose).

`run-many` succeeded only if its exit status is 0, its last lines (`[dooly] run-many finished in
Ns:`, then one line per run) say `ok` for every run, and each run printed `[dooly] NAME: wrote R
result rows as run <run_uid>` (R may be 0 when everything it needs was in the database or measured
by another run). Check criterion 3 on the whole database: every `run_id` the runs wrote has
`model_operations` rows.

Verify with Python if `sqlite3` is not installed:

```bash
python3 - dooly-out/NAME/profile.db <<'EOF'
import sqlite3, sys
db = sqlite3.connect(sys.argv[1])
for t in ("signatures", "results", "model_operations", "coll_ops", "coll_op_results"):
    print(t, db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])
EOF
```

## Outputs

`run-many --out /out/NAME` writes `dooly-out/NAME/profile.db` (or the `--db` file) and a folder per
run, `dooly-out/NAME/RUN/` (RUN: the model's base name, parallelism and backend, e.g.
`Qwen3-8B-tp1-flashattn-fa3`, or the line's `--name`) holding `trace/`, `trace.log`, `plan.log`
(resolving and planning), `profile.log` (measuring), `write.log` (writing), `comm.log` (collectives,
with `--profile-comm`) and the stages' files (`plan.pkl`, `plan-in.pkl`, `results.pkl`); the database
keeps the logs and the trace with each run. Each run is written as soon as it is measured, so after a
stop the database holds every run that finished: run the same command again for the rest.

`dooly-out/NAME/`: `trace/*.json` (trace), `trace.log`, `profile.log`, and `profile.db`
(results) with `profile_timings.csv` (profiler bookkeeping, how long each operation took to
measure). With `--db /out/FILE.db` the results go into that file and `profile_timings.csv` next to
it, and the run folder has no `profile.db`.

The database also keeps the run's `trace.log`, `profile.log` and trace, gzipped (table `run_files`,
the `kept ...` line of `run`), and `export` writes them into the deployment's folder as
`runs/<run_uid>/trace.log.gz`, `profile.log.gz` and `trace.json.gz` (for collectives also under
`communication/.../runs/`). They go to DoolyDB with your measurements, so a run can be debugged
later from DoolyDB alone: `zcat .../runs/<run_uid>/profile.log.gz | less`. A run that fails before
the profiler records it keeps its logs only in `dooly-out/NAME/`.

`profile.db` tables:

- `signatures(signature_hash, operation_name, signature_json)`: one row per distinct operation.
- `results(signature_hash, num_tokens, num_requests, is_prefill, kv_cache_size,
  prefill_chunk_size, activated_experts, local_pairs, num_tensor_parallel_workers,
  mean/median/min/max/std_latency_ms, input_shapes)`: one row per operation x batch configuration.
- `profiled_models`, `model_operations(model_id, operation_id, count)`: operations per forward pass.
- `coll_ops(operation_name, topology, tp_degree, dim_param, num_dims)`, `model_collectives`:
  the model's collectives.
- `coll_op_results(operation, topology, backend, tp_size, size_bytes, dtype, dim_param, num_dims,
  latency_ms)`: collective latencies (only with `--profile-comm`).
- `profile_runs(run_uid, device, engine, backend, stack_json)`, `run_files(run_uid, name, data)`:
  each run's versions and command line, and its gzipped logs and trace.

## Failures and what to do

| Symptom (where) | Cause | Action |
|---|---|---|
| `MODEL is not in ... (the image works offline)` (script, exit 2) | Not downloaded | `docker/dooly-docker.sh download MODEL`, then rerun |
| `LocalEntryNotFoundError` / `outgoing traffic has been disabled` (`trace.log`) | Model missing from `$HF_CACHE`, or `HF_CACHE` points elsewhere than at download time | Download again with the same `HF_CACHE` |
| `a Hugging Face token is required` / `HF_TOKEN_FILE=... is not a readable, non-empty file` (script, exit 2) | No token given, or a wrong path | Ask the user for the path of their token file |
| `401` / `gated repo` (download), `download failed (...)` (example.sh), `the Hugging Face token was not accepted` (upload) | Token invalid or expired, or a gated model whose license the account has not accepted | Tell the user; do not look for another token |
| `IMAGE is built for linux/amd64 and this machine is linux/arm64` (script, exit 2); `exec ...: exec format error` (docker) | The image is for another CPU architecture: the published one is amd64 only, GB200 and GH200 are arm64 | Build the image on this machine ([Preflight](#preflight-run-in-order-stop-and-report-on-the-first-failure), Image) and `export DOOLY_IMAGE=doolyprof:local`; do not look for another token: example.sh's `download failed` is this too |
| `not uploaded: dooly verify found problems` (upload) | The folder is not what `dooly export` writes | [docs/how-to-contribute.md, If verify fails](../docs/how-to-contribute.md#if-verify-fails) |
| `waiting for N free GPU(s)` / `waiting for GPU(s) ...` (script, repeats every 60 s) | GPUs in use (4 GB or more used, kernels running, or another user's process) or locked by another run (`/tmp/dooly_gpu<i>.lock`) | Wait, or tell the user. **Never** kill other processes or remove lock dirs you did not create. |
| `waiting for N free GPUs linked by ...` | Only worse-connected GPUs are free | Wait, or `DOOLY_ANY_LINK=1` if the user accepts measurements on those links |
| `trace failed (exit N)` (script) + vLLM error about the attention backend or head size (`trace.log`) | vLLM does not support that backend on this GPU/model | Retry with another `--attention-backend`; report which ones vLLM rejected |
| `trace failed` + `Cannot use FA version N is not supported due to ...` (`trace.log`), or `not profiled: vLLM used FlashAttention X, not the N asked for` (script) | vLLM does not run that FlashAttention version on this GPU, or switched it for this model | Do not use that run; run the versions `flash-attn-versions` lists, and report the ones vLLM refused or switched |
| KV cache cannot hold the trace batch (`trace.log`/`profile.log`) | Not enough memory for the batch | `--gpu-memory-cap 0.95` |
| `token budget N of M (the GPU could not run more ...)` in the summary; `[BUDGET] ... did not start for lack of memory ... trying N` (`profile.log`) | A long `--max-seq-len`: vLLM's start-up pass of M tokens did not fit, so the engine was started with half, and so on ([README: Long contexts](README.md#long-contexts)) | Nothing: steps above N are not measured on this GPU and TP. Report N. If the `[BUDGET]` lines say the KV cache of one `--max-seq-len` sequence did not fit, `--gpu-memory-cap 0.975` keeps a larger budget (ask the user first); a larger `--tp` also raises it |
| `steps of more than N new tokens not measured (its attention-style layers ran out of GPU memory ...)` in the summary; `[BUDGET] <op>: a step of S new tokens runs out of GPU memory in this engine, one of N does not` (`plan.log`) | The engine started with its budget, but an attention or Gated DeltaNet layer's largest steps do not fit in what the KV cache leaves ([README: Long contexts](README.md#long-contexts)) | Nothing: steps above N are not measured on this GPU and TP. Report N and the op. A larger `--tp` raises it |
| `N shapes not measured (out of GPU memory)` in the summary; `[PROFILER] OOM for ... skipping` (`profile.log`) | Those shapes ran out of memory while they were measured; the rest of the run is written | Report N and the ops; running the same command again tries them again (what was written is reused) |
| `the engine did not start for lack of memory with max_num_batched_tokens at any budget down to N` (`profile.log`) | Even the smallest budget does not leave room for one `--max-seq-len` sequence's KV cache | Larger `--tp`, or a smaller `--max-seq-len`; report it |
| CUDA out of memory | Model rank too big for the GPU | Larger `--tp` (still one GPU), or a larger GPU |
| `ops without a working parent` > 0 or `profile exit 1` | Profiler could not run some operation | Keep the run folder; report `profile.log` to the user (lines with `no working parent`) |
| `argument --profiler-args: expected one argument` | Space form | Use `--profiler-args=...` |
| `FILE: line N: ...` (`run-many`, exit 2) | A line of the models file is not `MODEL [run options]`, or two lines get one run name | Fix the line; give one of two same-named runs `--name` |
| `not measured: the runs measured on different GPUs or engines` (`run-many`) | The GPUs it got are of different kinds | Rerun with `--devices` on GPUs of one kind |
| `NAME: failed: ...` in `run-many`'s summary (exit 1) | That run's trace, plan, measuring or writing failed; the other runs were still written | Its folder's logs, as for `run`; then the same command again |
| `profile exit 0 ... 0 result rows` on a rerun | Same `--out`: everything already in its `profile.db` | New `--out`, or `--profiler-args=--overwrite` |
| `[WARN] Calls recorded on K-rank groups are not profiled` (`profile.log`) | Fewer GPUs than group size | Rerun with `--gpus K` if the user wants those measured |
| `[WARN] the K GPUs of this group are not all linked by NVLink` (`profile.log`) | Run got GPUs from different NVLink islands | Results are stored under the `-pcie` label; rerun without `--devices`/`DOOLY_ANY_LINK` for NVLink numbers |
| `Chat template warmup failed` with a traceback, `FlashInfer's precompiled kernels are missing`, `Unknown vLLM environment variable detected: VLLM_FAKE_*` (`trace.log`, `profile.log`) | Harmless: vLLM runs without a tokenizer, compiles the FlashInfer kernels it needs into `$DOOLY_CACHE`, and does not know DoolyProf's own `VLLM_FAKE_*` settings (rank emulation) | Nothing; judge the run by the success criteria |
| `Wrote N results` (`profile.log`) above R of the summary | A batch shape measured twice in one run is stored once | Nothing; R is what the database got |

## Rules

- Do not run on GPUs other users are using; the script checks this (a GPU is free with under 4 GB
  in use, under 5% utilization, no other user's process and no lock), so do not bypass it with raw
  `docker run --gpus`.
- Do not download weights or install system packages; report missing prerequisites to the user.
  Do not change or push the published image; a local image with your own fix is fine (see
  [Tested GPUs](#tested-gpus-and-what-to-do-on-others)).
- Do not use `pkill -f` with broad patterns over SSH; it can match your own session.
- A run into an existing `--out` folder reuses its `profile.db`: batch shapes of operations already
  in it are not profiled again and the summary reports only the new rows (possibly `0 result rows`). Use a new
  `--out` per run, or `--profiler-args=--overwrite` to measure again. `example.sh` clears each
  example's folder itself.
- Before each command the script warns if Docker Hub's image was built later than the machine's
  (`Docker Hub has a newer ... (built DATE from commit C) than this machine (built ...)`). It still
  runs the local copy; tell the user, and pull only if they agree (`DOOLY_UPDATE_CHECK=0` silences
  it). `check-update` says `... is not older than Docker Hub's ...: nothing to update` when the
  copy here was built later (e.g. from a newer commit of main), and `... are builds of the same
  commit: nothing to update` when both come from one commit; neither warns before other commands.
- Results from different GPUs or link types are kept apart by their topology label; do not
  merge databases from different machines unless the user asks.

## Maintainers: publishing a new image

The image is the full build (`docker/Dockerfile`) of a commit of main: its Python packages
(`docker/requirements.txt`) and the `doolyprof/` and `doolysim/` packages, with the commit in the
label `org.opencontainers.image.revision` and in `/opt/dooly/doolyprof/REVISION` (which every
profiling run records as `doolyprof_revision`), both from `--build-arg DOOLY_REVISION`. Rebuild and
push it when main changes (needs `docker login` as the image owner; an agent must not enter
credentials), from a clean copy of the commit:

```bash
SHA=$(git rev-parse main); SRC=$(mktemp -d)
git archive "$SHA" docker doolyprof doolysim | tar -x -C "$SRC"
docker build -f "$SRC/docker/Dockerfile" --build-arg DOOLY_REVISION=$SHA \
  -t jhkjames1110/doolyprof:latest "$SRC"
DOOLY_IMAGE=jhkjames1110/doolyprof:latest docker/dooly-docker.sh test     # every suite must pass
docker push jhkjames1110/doolyprof:latest
```

That publishes an amd64 image only. To publish amd64 and arm64 (GB200, GH200; every package of
`docker/requirements.txt` has an arm64 wheel) under one tag instead, build both into a tag of the
commit, test each, then point `latest` at it. The builder must be able to build arm64: an arm64
machine appended to it, or QEMU (`docker run --privileged --rm tonistiigi/binfmt --install arm64`).

```bash
docker buildx create --use --name dooly-multi     # once
docker buildx build --platform linux/amd64,linux/arm64 -f "$SRC/docker/Dockerfile" \
  --build-arg DOOLY_REVISION=$SHA -t jhkjames1110/doolyprof:$SHA --push "$SRC"
DOOLY_IMAGE=jhkjames1110/doolyprof:$SHA docker/dooly-docker.sh test   # on an amd64 and on an arm64 machine
docker buildx imagetools create -t jhkjames1110/doolyprof:latest jhkjames1110/doolyprof:$SHA
```

Once `latest` holds both, publish only this way: a plain `docker push`, or the thin image below
built with plain `docker build`, would replace it with an amd64-only image. `check-update` compares
a machine's copy with Docker Hub's image for that machine's architecture.

When only `doolyprof/` or `doolysim/` changed, the machine that built the previous image reuses
its cached layers up to `COPY doolyprof`, so the build takes seconds and the push uploads only the
code layers. Elsewhere, a thin image on top of the published one does the same:
`FROM jhkjames1110/doolyprof:latest`, `RUN rm -rf /opt/dooly/doolyprof /opt/dooly/doolysim`,
`COPY` both from the archive, then the `ARG`, `RUN` and `LABEL` lines that follow them in
`docker/Dockerfile`, built with the same `--build-arg`.
