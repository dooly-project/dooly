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
base name, its parallelism and its attention backend, e.g. ``Qwen3.5-9B-tp1-flashinfer``).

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
   (--plan-in --write-results), one run at a time.
4. Collectives. With --profile-comm, once every run is measured, each such run's collectives are
   measured on the first GPUs (recorded with its run).

Only the coordinator (stages 2, 3's writes and 4) touches the database, one write at a time, so
the runs never race on it, and the database ends up as if the runs had been profiled one after
another with ``dooly run --db``. What a run measured is in the database as soon as it is done: a
run that fails, or a job stopped midway (a preempted cloud VM), leaves only the shapes not yet
written unmeasured; run the same command again to measure them (what was written is reused).
"""
import argparse
import os
import pickle
import queue
import re
import shlex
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
# What the stages hand each other, in a run's folder
STAGE_FILES = ("plan.pkl", "plan.pkl.resolved", "plan-in.pkl", "results.pkl")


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
        _add_run_options(p)
        p.set_defaults(**{k: getattr(defaults, k) for k in RUN_DESTS})
        try:
            r, unknown = p.parse_known_args(words[1:])
        except (argparse.ArgumentError, SystemExit) as e:
            raise ValueError(f"line {number}: {e}") from None
        if unknown:
            raise ValueError(f"line {number}: unknown option(s) {' '.join(unknown)} (the options are dooly run's, "
                             f"and --name)")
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


def _trace_and_plan(r, gpu):
    """Stage 1 for one run on one GPU: its trace, then its plan (--plan-out). False when it failed."""
    os.makedirs(r.path("trace"), exist_ok=True)
    for name in STAGE_FILES:  # an earlier run-many into this folder left them
        if os.path.exists(r.path(name)):
            os.remove(r.path(name))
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


def _measure(r, gpu):
    """Stage 3 for one run on one GPU (--plan-in --results-out). False when it failed."""
    t0 = time.time()
    rc = cli._script(cli.PROFILER, r.profiler_cmd(gpu, ["--plan-in", r.path("plan-in.pkl"),
                                                         "--results-out", r.path("results.pkl")]),
                     log=r.path("profile.log"))
    if rc != 0 or not os.path.exists(r.path("results.pkl")):
        return r.fail(f"measuring failed (exit {rc}); see {r.path('profile.log')}")
    print(f"[dooly] {r.name}: measured in {time.time() - t0:.0f}s on GPU {gpu}", flush=True)
    return True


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
    return True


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
    print(f"[dooly] {r.name}: collectives: " + (", ".join(f"{k} on {topo} x{size}" for topo, size, k in coll)
                                                or "none"), flush=True)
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


def _gpus(want, n_runs):
    """(GPU list, lock dirs, None) or (None, [], why not): the GPUs CUDA_VISIBLE_DEVICES names (the
    first ``want`` of them), else ``want`` free GPUs, or as many free ones as there are runs."""
    visible = [g.strip() for g in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if g.strip()]
    if visible:
        return visible[:want] if want else visible, [], None
    n = want
    if n is None:
        from doolyprof.profiler.utils.gpu_memory import free_gpus
        got = free_gpus()
        n = max(1, min(n_runs, len(got[0]))) if got else 1
    gpu, locks, why = cli._choose_gpus(n)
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
                        "GPUs as there are runs, or fewer when fewer are free)")
    p.add_argument("--plan-only", action="store_true", help="trace and plan, print the plan, and stop")
    p.add_argument("--overwrite", action="store_true",
                   help="measure every shape again (the database's results are not reused)")
    _add_run_options(p)
    a = p.parse_args(argv)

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

    gpus, locks, why = _gpus(a.gpus, len(runs))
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
            print(f"[dooly] {r.name}: its engine started only with max_num_batched_tokens="
                  f"{shares[r.name]['step_token_cap']}: steps of more new tokens are not measured on this GPU "
                  f"and TP", flush=True)
    if a.plan_only:
        print(f"[dooly] --plan-only: stopping before measuring ({time.time() - t_start:.0f}s)", flush=True)
        return 0

    print("[dooly] stage 3: measure and write", flush=True)
    for r in planned:
        if not shares[r.name]["ops"]:  # every shape it needs is in the database or measured by another run
            _dump(r.path("results.pkl"), {"results": [], "stack": stacks[r.name]})
            print(f"[dooly] {r.name}: nothing to measure", flush=True)

    def measure_and_write(r, gpu):
        # each run goes into the database as soon as it is measured, so a job stopped midway keeps it
        if shares[r.name]["ops"] and not _measure(r, gpu):
            return False
        return _write(r, gpu, db)

    order = lpt_order({r.name: (shares[r.name]["measured"] + shares[r.name]["whole"], r.plan_seconds)
                       for r in planned})  # the runs with nothing to measure last: they only write
    by_name = {r.name: r for r in planned}
    written = _with_retry(gpus, [by_name[n] for n in order], measure_and_write, "measure and write")

    comm_runs = [r for r in written if r.profile_comm and r.status == "ok"]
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
        print(f"  {r.name.ljust(width)}  {r.status}  {rows}", flush=True)
    bad = [r for r in runs if r.status != "ok"]
    if bad:
        print("[dooly] run the same command again to measure what the failed runs were given (what was written is "
              "reused)", flush=True)
    return 1 if bad else 0
