"""``dooly run-many``: profile several models into one database, one GPU per model, each shape once.

    python -m doolyprof.cli run-many --models-file FILE --out DIR [--db DB] [--gpus N] [--plan-only]
                                     [--overwrite] [every line's defaults: --tp N --attention-backend B ...]

FILE holds one run per line: a model, then that run's own options, which override the command
line's (blank lines and text after ``#`` are ignored), e.g.

    Qwen/Qwen3.5-9B
    openai/gpt-oss-20b    --attention-backend TRITON_ATTN
    Qwen/Qwen3-30B-A3B    --gpu-memory-cap 0.95
    Qwen/Qwen2.5-72B      --tp 4 --name qwen2.5-72b-tp4

The options are ``dooly run``'s, plus ``--name`` (the run's folder under DIR; by default the model's
base name, its parallelism and its attention backend, e.g. ``Qwen3.5-9B-tp1-flashinfer``) and
``--split N`` (the run's shapes measured in N parts at once, each on a GPU of its own; by default
the command line's ``--split``, 1), e.g. ``google/gemma-4-31B-it --split 4``. With fewer than N
GPUs free (or given with --gpus or CUDA_VISIBLE_DEVICES), nothing is run.

It runs in four stages:

1. Trace and plan. Each run is traced, then resolved in its engine, which also lists the shapes
   each of its operations' sweeps needs (run-profiler.py --plan-out). Runs are handed to the GPUs
   as they free up, one GPU each (TP is emulated, as in ``dooly run``).
2. Global plan. Per operation signature, the shapes its users need that the database lacks for
   this GPU and engine; each one is measured by a single run: the run needing the most of them
   measures all it needs, the run needing the most of the rest takes those, and so on
   (profiler/shapes.py assign_shapes). Printed as a table; --plan-only stops here.
3. Measure and write. Runs are handed to the GPUs biggest share first (the most shapes to
   measure); each measures only what the plan gave it (--plan-in --results-out), and as soon as it
   is done, its results and operations go into the database as one run, with its logs and trace
   (--plan-in --write-results), one run at a time. A run with ``--split N`` has its shapes dealt
   into N parts (split_plan: about 1/N of every operation's sweep each, big and small shapes alike),
   handed to the GPUs like runs; once its last part is measured, the parts' results go into the
   database together, as one run, as if one GPU had measured them. A model whose sweep takes one
   GPU many hours (long contexts) is measured N times faster on N GPUs.
4. Collectives. With --profile-comm, once every run is measured, each such run's collectives are
   measured on the first GPUs (recorded with its run).

Only the coordinator (stages 2, 3's writes and 4) touches the database, one write at a time, so
the runs never race on it, and the database ends up as if the runs had been profiled one after
another with ``dooly run --db``. What a run measured is in the database as soon as it is done: a
run that fails, or a job stopped midway (a preempted cloud VM), leaves only the shapes not yet
written unmeasured; run the same command again to measure them (what was written is reused). What a
stopped run had measured is saved in its folder as it goes (PARTIAL) and written first (_salvage).
"""
import argparse
import glob
import os
import pickle
import queue
import re
import shlex
import shutil
import threading
import time

from doolyprof import cli

# The options of a run: dooly run's, with its defaults (cli.cmd_run).
RUN_OPTIONS = (
    ("--tp", dict(type=int, default=1)),
    ("--dp", dict(type=int, default=1)),
    ("--enable-expert-parallel", dict(action="store_true")),
    ("--attention-backend", dict(default="FLASH_ATTN")),
    ("--flash-attn-version", dict(type=int, default=None)),
    ("--gpu-memory-cap", dict(type=float, default=None)),
    ("--max-batch-size", dict(type=int, default=2)),
    ("--max-seq-len", dict(type=int, default=128)),
    ("--max-num-batched-tokens", dict(type=int, default=None)),
    ("--dtype", dict(default="bfloat16")),
    ("--tracer-args", dict(default="")),
    ("--profiler-args", dict(default="")),
    ("--profile-comm", dict(action="store_true")),
)


RUN_DESTS = [flag[2:].replace("-", "_") for flag, _ in RUN_OPTIONS]
# What the stages hand each other, in a run's folder (PART_FILES: those of a split run's parts)
STAGE_FILES = ("plan.pkl", "plan.pkl.resolved", "plan-in.pkl", "results.pkl")
PART_FILES = ("plan-in.part*.pkl", "results.part*.pkl", "profile.part*.log")
# Stage 3's measurements so far, saved by run-profiler.py while it measures (next to its results file:
# results.pkl.partial, or results.partK.pkl.partial for a part): each operation's as its sweep ends,
# and a running sweep's every DOOLY_SAVE_EVERY_S seconds (profiler.results_checkpoint_append). A
# rerun writes them, and the results file of every part that finished, before it plans (_salvage).
PARTIAL = ".partial"
SAVED_RESULTS = re.compile(r"results(\.part\d+)?\.pkl(\.partial)?")


def _add_run_options(p):
    for flag, kw in RUN_OPTIONS:
        p.add_argument(flag, **kw)


def _dump(path, data):
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as f:
        pickle.dump(data, f)
    os.replace(tmp, path)


def _load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def _default_name(r):
    base = r.model.rstrip("/").split("/")[-1]
    name = f"{base}-tp{r.tp}" + (f"-dp{r.dp}" if r.dp > 1 else "") + ("-ep" if r.enable_expert_parallel else "")
    name += "-" + r.attention_backend.lower().replace("_", "")
    if r.flash_attn_version is not None and "FLASH_ATTN" in r.attention_backend:
        name += f"-fa{r.flash_attn_version}"
    return re.sub(r"[^A-Za-z0-9._-]+", "-", name)


def parse_models_file(text, defaults):
    """The runs a models file lists: one argparse.Namespace per line (model, name and the run
    options, the line's own over ``defaults``). Raises ValueError for a bad line or two runs of
    one name."""
    runs, names = [], {}
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        try:
            words = shlex.split(line)
        except ValueError as e:
            raise ValueError(f"line {number}: {e}") from None
        if words[0].startswith("-"):
            raise ValueError(f"line {number}: starts with an option, not a model: {raw.strip()!r}")
        p = argparse.ArgumentParser(prog=f"models file line {number}", add_help=False, exit_on_error=False)
        p.add_argument("--name", default=None)
        p.add_argument("--split", type=int, default=getattr(defaults, "split", 1))
        _add_run_options(p)
        p.set_defaults(**{k: getattr(defaults, k) for k in RUN_DESTS})
        try:
            r, unknown = p.parse_known_args(words[1:])
        except (argparse.ArgumentError, SystemExit) as e:
            raise ValueError(f"line {number}: {e}") from None
        if unknown:
            raise ValueError(f"line {number}: unknown option(s) {' '.join(unknown)} (the options are dooly run's, "
                             f"--name and --split)")
        if r.split < 1:
            raise ValueError(f"line {number}: --split {r.split}: a run is measured in at least one part")
        r.model, r.line = words[0], number
        r.name = re.sub(r"[^A-Za-z0-9._-]+", "-", r.name) if r.name else _default_name(r)
        if r.name in names:
            raise ValueError(f"line {number}: run {r.name!r} is also line {names[r.name]} (give one of them --name)")
        names[r.name] = number
        runs.append(r)
    return runs


def lpt_order(shares):
    """Run names, biggest share first: ``shares`` is {name: (shapes to measure, startup seconds)};
    ties keep the given order."""
    names = list(shares)
    return sorted(names, key=lambda n: (-shares[n][0], -shares[n][1], names.index(n)))


def global_plan(plans, db_path, overwrite):
    """Stage 2. ``plans`` is [(run name, model, plan written with --plan-out)], in the models file's
    order. Returns ({run name: plan-in content}, {run name: share}), a share being {"ops": signatures
    measured, "signatures": signatures used, "needed", "in_db", "measured": shape counts, "whole":
    signatures measured over their whole sweep (shapes unknown)}."""
    from doolyprof.profiler.module import ModuleComparator
    from doolyprof.profiler.shapes import existing_shapes
    stacks = {name: plan["stack"] for name, _, plan in plans}
    labels = {(s["device"], s["engine"]) for s in stacks.values()}
    if len(labels) != 1:
        raise ValueError("the runs measured on different GPUs or engines, which one database run cannot mix: "
                         + "; ".join(f"{n}: {s['device']} / {s['engine']}" for n, s in stacks.items()))
    device, engine = labels.pop()
    modules = [plan["models"][model] for _, model, plan in plans]
    names = [name for name, _, _ in plans]
    pruned, all_ops = ModuleComparator().prune_overlaps([[(m, None) for m in mods] for mods in modules], names,
                                                        db_path=db_path, overwrite=overwrite,
                                                        device=device, engine=engine)
    existing = {} if overwrite else existing_shapes(db_path, device, engine)
    plan_in, shares = {}, {}
    for (name, model, plan), mods in zip(plans, modules):
        position = {id(m): i for i, m in enumerate(mods)}
        profile = [(position[id(m)], h, j, getattr(m, "allowed_shapes", None)) for m, _, h, j in pruned[name]]
        every = [(position[id(m)], h, j) for m, _, h, j in all_ops[name]]
        plan_in[name] = {"resolved": plan["resolved"], "models": {model: {"profile": profile, "all": every}},
                         "budgets": plan.get("budgets", {})}
        needed, in_db, sigs = 0, 0, set()
        for m, _, h, _ in all_ops[name]:
            if h in sigs:
                continue
            sigs.add(h)
            planned = getattr(m, "planned_shapes", None)
            if planned is not None:
                needed += len(planned)
                in_db += len(set(planned) & existing.get(h, set()))
        shares[name] = {"ops": len(profile), "signatures": len(sigs), "needed": needed, "in_db": in_db,
                        "measured": sum(len(s) for _, _, _, s in profile if s is not None),
                        "whole": sum(1 for _, _, _, s in profile if s is None),
                        "step_token_cap": plan.get("budgets", {}).get(model, (None, None))[1]}
    return plan_in, shares


def _shape_size(key):
    """How big a shape (shapes.KEY_FIELDS) is, for dealing shapes out (split_plan): its new tokens
    plus the KV cache its requests attend to."""
    tokens, requests, kv = key[0], key[1], key[4]
    return (tokens if isinstance(tokens, int) else 0) + (kv if isinstance(kv, int) else 0) * (
        requests if isinstance(requests, int) else 1)


def split_plan(plan_in, model, n):
    """A run's plan-in (global_plan's) as up to ``n`` plan-ins measuring its shapes between them,
    each shape in exactly one. Every operation's shapes are dealt out largest first (_shape_size),
    back and forth (0..n-1, then n-1..0, ...), so each part gets about 1/n of every operation's
    sweep, as many of its slow shapes as of its fast ones. An operation measured over its whole
    sweep (its shapes unknown) goes whole to one part, in turn. Parts left with nothing to measure
    are dropped (an operation of fewer shapes than parts)."""
    entry = plan_in["models"][model]
    parts = [[] for _ in range(n)]
    whole = 0
    for pos, h, j, shapes in entry["profile"]:
        if shapes is None:
            parts[(n - 1 - whole) % n].append((pos, h, j, None))  # from the last part: the first gets the biggest shapes
            whole += 1
            continue
        mine = [[] for _ in range(n)]
        for i, key in enumerate(sorted(shapes, key=lambda k: (-_shape_size(k), repr(k)))):
            turn, k = divmod(i, n)
            mine[k if turn % 2 == 0 else n - 1 - k].append(key)
        for k in range(n):
            if mine[k]:
                parts[k].append((pos, h, j, frozenset(mine[k])))
    return [dict(plan_in, models={model: dict(entry, profile=profile)}) for profile in parts if profile]


def _plan_shapes(plan_in, model):
    """(shapes measured, operations measured over their whole sweep) of a plan-in."""
    profile = plan_in["models"][model]["profile"]
    return sum(len(s) for _, _, _, s in profile if s is not None), sum(1 for _, _, _, s in profile if s is None)


class _Run:
    """One line of the models file and what its stages left."""

    def __init__(self, r, out, db):
        self.__dict__.update(vars(r))
        self.out = os.path.join(out, self.name)
        self.db = db
        self.trace = None
        self.status = "pending"
        self.plan_seconds = 0.0
        self.rows = None
        self.oom_skipped = 0  # shapes it skipped because they ran out of GPU memory (profile.log)
        self.run_uid = None
        tracer_extra, profiler_extra = cli._stage_args(r)
        self.tracer_extra, self.profiler_extra = tracer_extra, profiler_extra

    def path(self, name):
        return os.path.join(self.out, name)

    def par(self):
        return ["--tp", str(self.tp), "--dp", str(self.dp)] + (
            ["--enable-expert-parallel"] if self.enable_expert_parallel else [])

    def cap(self):
        return ["--gpu-memory-cap", str(self.gpu_memory_cap)] if self.gpu_memory_cap is not None else []

    def profiler_cmd(self, gpu, stage, comm=None):
        """run-profiler.py's arguments for one stage; ``comm`` False leaves --profile-comm out (the
        default: as the run asks)."""
        comm = self.profile_comm if comm is None else comm
        return (["--models", self.model, "--traces", self.trace] + self.par()
                + ["--profile-output", self.path("profile"), "--dtype", self.dtype,
                   "--attention-backend", self.attention_backend, "--max-batch-size", str(self.max_batch_size),
                   "--max-seq-len", str(self.max_seq_len), "--gpu", gpu, "--db-path", self.db] + self.cap()
                + (["--max-num-batched-tokens", str(self.max_num_batched_tokens)]
                   if self.max_num_batched_tokens is not None else [])
                + (["--profile-comm"] if comm else []) + self.profiler_extra + stage)

    def fail(self, why):
        self.status = f"failed: {why}"
        print(f"[dooly] {self.name}: {why}", flush=True)
        return False


class _Part:
    """What one GPU measures of a run in stage 3: the whole run (its plan-in.pkl, results.pkl and
    profile.log), or with --split one of its parts (plan-in.partK.pkl, results.partK.pkl,
    profile.partK.log, K from 1)."""

    def __init__(self, run, index, count):
        self.run, self.index, self.count = run, index, count
        tag = f".part{index + 1}" if count > 1 else ""
        self.plan_in = run.path(f"plan-in{tag}.pkl")
        self.results = run.path(f"results{tag}.pkl")
        self.log = run.path(f"profile{tag}.log")
        self.name = f"{run.name} part {index + 1}/{count}" if count > 1 else run.name
        self.status = "pending"
        self.measured = False
        self.gpu = None

    def fail(self, why):
        self.status = f"failed: {why}"
        return self.run.fail(f"part {self.index + 1} of {self.count}: {why}" if self.count > 1 else why)


def _trace_and_plan(r, gpu):
    """Stage 1 for one run on one GPU: its trace, then its plan (--plan-out). False when it failed."""
    os.makedirs(r.path("trace"), exist_ok=True)
    for name in STAGE_FILES:  # an earlier run-many into this folder left them
        if os.path.exists(r.path(name)):
            os.remove(r.path(name))
    for pattern in PART_FILES:
        for path in glob.glob(r.path(pattern)):
            os.remove(path)
    t0 = time.time()
    rc = cli._script(cli.TRACER, ["--model", r.model] + r.par() + ["--attention-backend", r.attention_backend,
                     "--trace_dir", r.path("trace"), "--gpu", gpu] + r.cap() + r.tracer_extra, log=r.path("trace.log"))
    traces = sorted((t for t in (os.path.join(r.path("trace"), f) for f in os.listdir(r.path("trace")))
                     if t.endswith(".json") and os.path.getmtime(t) >= t0 - 1), key=os.path.getmtime)
    if rc != 0 or not traces:
        return r.fail(f"trace failed (exit {rc}); see {r.path('trace.log')}")
    r.trace = traces[-1]
    if r.flash_attn_version is not None:
        used = cli._flash_attn_versions_used(r.path("trace.log"))
        if used and used != {str(r.flash_attn_version)}:
            return r.fail(f"vLLM used FlashAttention {', '.join(sorted(used))}, not the {r.flash_attn_version} asked "
                          f"for (see {r.path('trace.log')}); its results would be labelled FlashAttention "
                          f"{r.flash_attn_version}")
    print(f"[dooly] {r.name}: traced in {time.time() - t0:.0f}s on GPU {gpu}", flush=True)
    t0 = time.time()
    rc = cli._script(cli.PROFILER, r.profiler_cmd(gpu, ["--plan-out", r.path("plan.pkl")]), log=r.path("plan.log"))
    r.plan_seconds = time.time() - t0
    if rc != 0 or not os.path.exists(r.path("plan.pkl")):
        return r.fail(f"planning failed (exit {rc}); see {r.path('plan.log')}")
    print(f"[dooly] {r.name}: planned in {r.plan_seconds:.0f}s", flush=True)
    return True


def _measure(part, gpu):
    """Stage 3 for one run, or one part of a split run, on one GPU (--plan-in --results-out). False
    when it failed."""
    t0 = time.time()
    part.gpu = gpu
    rc = cli._script(cli.PROFILER, part.run.profiler_cmd(gpu, ["--plan-in", part.plan_in,
                                                                "--results-out", part.results]),
                     log=part.log)
    if rc != 0 or not os.path.exists(part.results):
        return part.fail(f"measuring failed (exit {rc}); see {part.log}")
    print(f"[dooly] {part.name}: measured in {time.time() - t0:.0f}s on GPU {gpu}", flush=True)
    return True


def _merge_parts(r, parts):
    """A split run's parts as the run's own results.pkl and profile.log, for _write: their results
    together, under the first part's stack, which also lists every part (``split``: its GPU, result
    rows and command line), and their logs one after another. Raises ValueError
    when the parts were measured on GPUs or engines of different kinds, which one database run
    cannot mix (the GPUs CUDA_VISIBLE_DEVICES names are of more than one kind)."""
    saved = [_load(p.results) for p in parts]
    labels = {(s["stack"].get("device"), s["stack"].get("engine"), s["stack"].get("backend")) for s in saved}
    if len(labels) != 1:
        raise ValueError("its parts were measured on different GPUs or engines, which one database run cannot mix: "
                         + "; ".join(f"{p.name}: {s['stack'].get('device')} / {s['stack'].get('engine')}"
                                     for p, s in zip(parts, saved)))
    stack = dict(saved[0]["stack"], split=[{"gpu": p.gpu, "rows": len(s["results"]), "argv": s["stack"].get("argv")}
                                           for p, s in zip(parts, saved)])
    _dump(r.path("results.pkl"), {"results": [row for s in saved for row in s["results"]], "stack": stack})
    with open(r.path("profile.log"), "w") as out:
        for p in parts:
            out.write(f"===== {p.name}, on GPU {p.gpu}: {p.log} =====\n")
            with open(p.log, errors="replace") as f:
                shutil.copyfileobj(f, out)
            out.write("\n")


_WRITE_LOCK = threading.Lock()  # one write into the database at a time


def _write(r, gpu, db):
    """Stage 3's write: run ``r``'s results (results.pkl) and operations into the database as one
    run, with its logs and trace, on ``gpu`` (the one it measured on, free now). False when it
    failed. Collectives are left to stage 4, when no run is measuring."""
    with _WRITE_LOCK:
        before = cli._last_run(db)
        rc = cli._script(cli.PROFILER, r.profiler_cmd(gpu, ["--plan-in", r.path("plan-in.pkl"),
                                                            "--write-results", r.path("results.pkl")], comm=False),
                         log=r.path("write.log"))
        r.rows, _ = cli._run_rows(db, before)
        kept = cli._keep_run_files(db, before, {"trace.log": r.path("trace.log"), "plan.log": r.path("plan.log"),
                                                "profile.log": r.path("profile.log"),
                                                "write.log": r.path("write.log"), "trace.json": r.trace})
    if rc != 0:
        return r.fail(f"writing failed (exit {rc}); see {r.path('write.log')}")
    r.run_uid = kept[0] if kept else None
    with open(r.path("plan.log"), errors="replace") as f:
        unresolved = f.read().count("no working parent")
    r.status = "ok" if not unresolved else f"{unresolved} ops without a working parent (see {r.path('plan.log')})"
    print(f"[dooly] {r.name}: wrote {r.rows} result rows as run {r.run_uid or '?'}", flush=True)
    if os.path.exists(r.path("profile.log")):  # none when the run had nothing to measure
        with open(r.path("profile.log"), errors="replace") as f:
            r.oom_skipped = f.read().count(cli.OOM_SKIP)
    if r.oom_skipped:
        print(f"[dooly] {r.name}: {r.oom_skipped} of its shapes were not measured: they ran out of GPU memory "
              f"(`{cli.OOM_SKIP}` in {r.path('profile.log')})", flush=True)
    return True


def _saved_results(r):
    """What a stopped job left in run ``r``'s folder of what it measured: the checkpoints of the run
    or of its parts (PARTIAL), and the results files of parts that finished (a run written into the
    database has none of them left). Names, sorted."""
    if not os.path.isdir(r.out):
        return []
    return sorted(n for n in os.listdir(r.out)
                  if SAVED_RESULTS.fullmatch(n) and n != "results.pkl")


def _salvage(r, gpu, db):
    """What a stopped or failed job measured for run ``r`` and did not write goes into the database
    now, as a run of its own, before stage 1 replaces the files it needs (its plan, plan-in and
    trace); the next plan then leaves those shapes out. That is the run's checkpoint, or for a run
    measured in parts (--split) each part's results file if the part finished, else its checkpoint.
    True when there was nothing to write or it was written."""
    from doolyprof.profiler.profiler import results_checkpoint_read
    names = _saved_results(r)
    if not names:
        return True
    results = []
    for n in names:
        if not n.endswith(PARTIAL):
            results += _load(r.path(n))["results"]
        elif n.removesuffix(PARTIAL) not in names:  # else that part finished: its results file has them all
            results += results_checkpoint_read(r.path(n))
    traces = sorted((os.path.join(r.path("trace"), f) for f in os.listdir(r.path("trace")) if f.endswith(".json"))
                    if os.path.isdir(r.path("trace")) else [], key=os.path.getmtime)
    if not results or not traces or not all(os.path.exists(r.path(f)) for f in ("plan.pkl", "plan-in.pkl")):
        print(f"[dooly] {r.name}: a stopped job left {len(results)} measured result(s) that cannot be written "
              f"(its plan or trace is gone); they are measured again", flush=True)
        for n in names:
            os.remove(r.path(n))
        return True
    r.trace = traces[-1]
    _dump(r.path("results.pkl"), {"results": results, "stack": _load(r.path("plan.pkl"))["stack"]})
    logs = sorted(glob.glob(r.path("profile.part*.log")))
    if logs:  # a split run's parts: their logs as the run's profile.log, as _merge_parts does
        with open(r.path("profile.log"), "w") as out:
            for log in logs:
                out.write(f"===== {os.path.basename(log)} =====\n")
                with open(log, errors="replace") as f:
                    shutil.copyfileobj(f, out)
                out.write("\n")
    print(f"[dooly] {r.name}: writing the {len(results)} result(s) a stopped job measured", flush=True)
    ok = _write(r, gpu, db)
    if ok:
        for n in names:
            os.remove(r.path(n))
        os.remove(r.path("results.pkl"))
    r.status, r.rows, r.run_uid = "pending", None, None  # this job's own run comes next
    return ok


def _collectives(r, gpus, db):
    """Stage 4 for one run: its collectives on real groups of the first GPUs, recorded with its
    run (run-profiler.py --write-results of no results, with the run's own record)."""
    saved = _load(r.path("results.pkl"))
    _dump(r.path("comm.pkl"), {"results": [], "stack": saved.get("stack")})
    rc = cli._script(cli.PROFILER, r.profiler_cmd(",".join(gpus), ["--plan-in", r.path("plan-in.pkl"),
                                                                    "--write-results", r.path("comm.pkl")],
                                                  comm=True), log=r.path("comm.log"))
    coll = _coll_rows(db, r.run_uid)
    if r.run_uid:
        cli._keep_run_files(db, None, {"comm.log": r.path("comm.log")}, uids=[r.run_uid])
    if rc != 0:
        return r.fail(f"measuring the collectives failed (exit {rc}); see {r.path('comm.log')}")
    try:
        note = cli._fi_ar_note(open(r.path("comm.log"), errors="replace").read(), r.path("comm.log"))
    except OSError:
        note = ""
    print(f"[dooly] {r.name}: collectives: " + (", ".join(f"{k} on {topo} x{size}" for topo, size, k in coll)
                                                or "none") + note, flush=True)
    return True


def _coll_rows(db, run_uid):
    """(topology, group size, rows) of the collective measurements recorded with run ``run_uid``."""
    import sqlite3
    try:
        con = sqlite3.connect(db)
        try:
            return con.execute("SELECT topology, tp_size, COUNT(*) FROM coll_op_results WHERE run_id = "
                               "(SELECT run_id FROM profile_runs WHERE run_uid = ?) GROUP BY topology, tp_size "
                               "ORDER BY tp_size", (run_uid,)).fetchall()
        finally:
            con.close()
    except sqlite3.Error:
        return []


def _on_gpus(gpus, runs, work):
    """Hand ``runs`` to ``gpus`` in the given order, one run per GPU at a time; ``work(run, gpu)``
    returns False for a failed run. The runs that did not fail."""
    todo = queue.Queue()
    for r in runs:
        todo.put(r)
    ok, lock = [], threading.Lock()

    def worker(gpu):
        while True:
            try:
                r = todo.get_nowait()
            except queue.Empty:
                return
            try:
                good = work(r, gpu)
            except Exception as e:  # noqa: BLE001 -- one run's crash must not stop the others
                good = r.fail(f"{type(e).__name__}: {e}")
            if good:
                with lock:
                    ok.append(r)

    threads = [threading.Thread(target=worker, args=(g,), daemon=True) for g in gpus]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return [r for r in runs if r in ok]


def _with_retry(gpus, runs, work, what):
    """_on_gpus, then the runs that failed once more: a GPU or driver hiccup (a GPU that briefly
    reports no CUDA device, seen on cloud VMs) fails a run as surely as a real error, and the worker
    on such a GPU would otherwise fail every run left in the queue. A run failing again stays failed."""
    ok = _on_gpus(gpus, runs, work)
    failed = [r for r in runs if r not in ok]
    if failed:
        print(f"[dooly] {what}: trying the {len(failed)} failed run(s) once more", flush=True)
        for r in failed:
            r.status = "pending"
        ok = ok + _on_gpus(gpus, failed, work)
    return [r for r in runs if r in ok]


def _gpus(want, n_parts, split=1):
    """(GPU list, lock dirs, None) or (None, [], why not): the GPUs CUDA_VISIBLE_DEVICES names (the
    first ``want`` of them), else ``want`` free GPUs, or as many free ones as there are runs (parts
    of runs, with --split), at least ``split``. ``split`` is the largest --split: such a run's parts
    are measured at once, a GPU each, so with fewer GPUs than that it is not run (its parts would
    take turns on fewer GPUs, no faster than a smaller --split)."""
    visible = [g.strip() for g in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if g.strip()]
    if visible:
        gpus = visible[:want] if want else visible
        if len(gpus) < split:
            return None, [], (f"--split {split} measures its {split} parts at once, a GPU each, and "
                              f"CUDA_VISIBLE_DEVICES names {len(gpus)} GPU(s) ({','.join(gpus)})")
        return gpus, [], None
    if want is not None and want < split:
        return None, [], f"--split {split} measures its {split} parts at once, a GPU each: --gpus {want} is too few"
    n = want
    if n is None:
        from doolyprof.profiler.utils.gpu_memory import free_gpus
        got = free_gpus()
        n = max(split, min(n_parts, len(got[0]))) if got else split
    gpu, locks, why = cli._choose_gpus(n)
    if gpu is None and split > 1:
        why = f"--split {split} measures its {split} parts at once, a GPU each: {why}"
    return (gpu.split(",") if gpu else None), locks, why


def _plan_table(runs, shares):
    head = ("run", "model", "measures ops", "shapes needed", "in database", "measured here", "by other runs")
    rows = []
    for r in runs:
        s = shares[r.name]
        whole = f" (+{s['whole']} whole)" if s["whole"] else ""
        rows.append((r.name, r.model, f"{s['ops']} of {s['signatures']}", str(s["needed"]), str(s["in_db"]),
                     f"{s['measured']}{whole}", str(max(0, s["needed"] - s["in_db"] - s["measured"]))))
    widths = [max(len(x[i]) for x in [head] + rows) for i in range(len(head))]
    for row in [head] + rows:
        print("  " + "  ".join(c.ljust(w) for c, w in zip(row, widths)), flush=True)


def cmd_run_many(argv):
    p = argparse.ArgumentParser(prog="dooly run-many", description="Profile several models into one database, one "
                                "GPU per model, measuring each shape once (see doolyprof/run_many.py).")
    p.add_argument("--models-file", required=True, help="one run per line: MODEL [dooly run options] [--name NAME]")
    p.add_argument("--out", required=True, help="output folder: a folder per run (trace/, logs) and profile.db")
    p.add_argument("--db", default=None, help="profile database to write and reuse results from (default: "
                                              "OUT/profile.db), e.g. one DoolyDB was imported into")
    p.add_argument("--gpus", type=int, default=None,
                   help="how many GPUs to use (default: the ones CUDA_VISIBLE_DEVICES names, else as many free "
                        "GPUs as there are runs, or fewer when fewer are free, but at least the largest --split)")
    p.add_argument("--plan-only", action="store_true", help="trace and plan, print the plan, and stop")
    p.add_argument("--overwrite", action="store_true",
                   help="measure every shape again (the database's results are not reused)")
    p.add_argument("--split", type=int, default=1,
                   help="measure each run's shapes in N parts at once, each on a GPU of its own, written as one "
                        "run (a line's own --split wins); --gpus is then by default as many free GPUs as there are "
                        "parts, and with fewer than N GPUs free, nothing is run")
    _add_run_options(p)
    a = p.parse_args(argv)
    if a.split < 1:
        print(f"[dooly] --split {a.split}: a run is measured in at least one part", flush=True)
        return 2

    try:
        with open(a.models_file) as f:
            parsed = parse_models_file(f.read(), a)
    except (OSError, ValueError) as e:
        print(f"[dooly] {a.models_file}: {e}", flush=True)
        return 2
    if not parsed:
        print(f"[dooly] {a.models_file} lists no model", flush=True)
        return 2
    out = os.path.abspath(a.out)
    db = os.path.abspath(a.db) if a.db else os.path.join(out, "profile.db")
    runs = [_Run(r, out, db) for r in parsed]
    for r in runs:
        os.makedirs(r.out, exist_ok=True)

    gpus, locks, why = _gpus(a.gpus, sum(r.split for r in runs), max(r.split for r in runs))
    if gpus is None:
        print(f"[dooly] not run: {why}", flush=True)
        return 1
    try:
        return _run_many(a, runs, gpus, db)
    finally:
        cli._release(locks)


def _run_many(a, runs, gpus, db):
    note = cli._nvcc_note()
    if note:
        print(note, flush=True)
    t_start = time.time()
    print(f"[dooly] {len(runs)} run(s) on GPU(s) {','.join(gpus)} into {db}", flush=True)
    for r in runs:  # a stopped job's measurements first, so this plan does not measure them again
        if not _salvage(r, gpus[0], db):
            print(f"[dooly] {r.name}: could not write what a stopped job measured (see {r.path('write.log')}); "
                  f"it is kept for the next try", flush=True)

    print("[dooly] stage 1: trace and plan", flush=True)
    planned = _with_retry(gpus, runs, _trace_and_plan, "trace and plan")
    if not planned:
        print("[dooly] no run could be traced and planned", flush=True)
        return _summary(runs, t_start)

    print("[dooly] stage 2: global plan", flush=True)
    try:
        plans = [(r.name, r.model, _load(r.path("plan.pkl"))) for r in planned]
        plan_in, shares = global_plan(plans, db, a.overwrite)
    except Exception as e:  # noqa: BLE001 -- a plan that cannot be read, runs of different GPUs or engines
        print(f"[dooly] not measured: {type(e).__name__}: {e}", flush=True)
        return 1
    stacks = {name: plan["stack"] for name, _, plan in plans}
    for r in planned:
        _dump(r.path("plan-in.pkl"), plan_in[r.name])
    _plan_table(planned, shares)
    for r in planned:
        if shares[r.name]["step_token_cap"]:
            print(f"[dooly] {r.name}: steps of more than {shares[r.name]['step_token_cap']} new tokens are not "
                  f"measured on this GPU and TP: its engine started with no larger token budget, or its "
                  f"attention-style layers run out of memory in larger steps ({r.path('plan.log')} says which)",
                  flush=True)
    parts, sizes = {}, {}  # run name: its parts; part name: (shapes, whole operations) it measures
    for r in planned:
        pieces = split_plan(plan_in[r.name], r.model, r.split) if r.split > 1 and shares[r.name]["ops"] else []
        if len(pieces) < 2:
            parts[r.name] = [_Part(r, 0, 1)]
            sizes[r.name] = (shares[r.name]["measured"], shares[r.name]["whole"])
            continue
        parts[r.name] = [_Part(r, k, len(pieces)) for k in range(len(pieces))]
        for part, piece in zip(parts[r.name], pieces):
            _dump(part.plan_in, piece)
            sizes[part.name] = _plan_shapes(piece, r.model)
        print(f"[dooly] {r.name}: measured in {len(pieces)} parts, a GPU each: "
              + ", ".join(f"{s}" + (f" (+{w} whole)" if w else "") for s, w in (sizes[p.name] for p in parts[r.name]))
              + " shapes", flush=True)
    if a.plan_only:
        print(f"[dooly] --plan-only: stopping before measuring ({time.time() - t_start:.0f}s)", flush=True)
        return 0

    print("[dooly] stage 3: measure and write", flush=True)
    for r in planned:
        if not shares[r.name]["ops"]:  # every shape it needs is in the database or measured by another run
            _dump(r.path("results.pkl"), {"results": [], "stack": stacks[r.name]})
            print(f"[dooly] {r.name}: nothing to measure", flush=True)

    written, parts_lock = [], threading.Lock()

    def measure_and_write(part, gpu):
        # each run goes into the database as soon as it is measured (a split run: its last part), so a
        # job stopped midway keeps it
        r = part.run
        if shares[r.name]["ops"] and not _measure(part, gpu):
            return False
        with parts_lock:
            part.measured = True
            last = all(p.measured for p in parts[r.name]) and r not in written
            if last:
                written.append(r)  # claimed: no other part of the run writes it
        if not last:
            print(f"[dooly] {part.name}: waiting for the run's other parts", flush=True)
            return True
        try:
            if part.count > 1:
                _merge_parts(r, parts[r.name])
            good = _write(r, gpu, db)
            if good and part.count > 1:
                for p in parts[r.name]:  # in the database now: a rerun must not write them again (_salvage)
                    os.remove(p.results)
        except Exception as e:  # noqa: BLE001 -- a part's results that cannot be read, parts of different GPUs
            good = r.fail(f"writing failed: {type(e).__name__}: {e}")
        if not good:
            with parts_lock:  # a retry measures this part again, then writes the run
                part.measured = False
                written.remove(r)
        return good

    every = [p for r in planned for p in parts[r.name]]
    by_name = {p.name: p for p in every}
    order = lpt_order({p.name: (sum(sizes[p.name]), p.run.plan_seconds)
                       for p in every})  # the runs with nothing to measure last: they only write
    _with_retry(gpus, [by_name[n] for n in order], measure_and_write, "measure and write")

    comm_runs = [r for r in planned if r in written and r.profile_comm and r.status == "ok"]
    if comm_runs:
        print("[dooly] stage 4: collectives", flush=True)
        for r in runs:
            if r in comm_runs:
                _collectives(r, gpus, db)
    return _summary(runs, t_start)


def _summary(runs, t_start):
    print(f"[dooly] run-many finished in {time.time() - t_start:.0f}s:", flush=True)
    width = max(len(r.name) for r in runs)
    for r in runs:
        rows = f"{r.rows} rows" if r.rows is not None else ""
        if r.oom_skipped:
            rows += f", {r.oom_skipped} shapes not measured (out of GPU memory)"
        print(f"  {r.name.ljust(width)}  {r.status}  {rows}", flush=True)
    bad = [r for r in runs if r.status != "ok"]
    if bad:
        print("[dooly] run the same command again to measure what the failed runs were given (what was written is "
              "reused)", flush=True)
    return 1 if bad else 0
