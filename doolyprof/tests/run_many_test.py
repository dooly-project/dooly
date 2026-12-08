"""dooly run-many (doolyprof/run_many.py): the models file, the global plan over runs, and the
order runs are handed to GPUs in.

The global plan is ModuleComparator.prune_overlaps over runs (shape_reuse_test.py covers its
rule); here: that run-many hands it every run's operations, gives each run back the positions of
its own operations with the shapes it measures, and refuses runs of different GPUs or engines.

Runs directly: ``python doolyprof/tests/run_many_test.py``. CPU only.
"""
import argparse
import contextlib
import os
import sys
import tempfile
import threading
import time
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from doolyprof import run_many  # noqa: E402
from doolyprof.profiler import shapes  # noqa: E402


def _defaults(**over):
    p = argparse.ArgumentParser()
    run_many._add_run_options(p)
    a = p.parse_args([])
    for k, v in over.items():
        setattr(a, k, v)
    return a


def test_models_file_lines_override_the_command_line():
    text = """
    # profile v1
    Qwen/Qwen3.5-9B
    openai/gpt-oss-20b   --attention-backend TRITON_ATTN   # its own backend
    Qwen/Qwen3-30B-A3B   --gpu-memory-cap 0.95 --name moe
    Qwen/Qwen2.5-72B     --tp 4 --flash-attn-version 4 --attention-backend FLASH_ATTN
    """
    runs = run_many.parse_models_file(text, _defaults(attention_backend="FLASHINFER", max_seq_len=4096))
    assert [r.model for r in runs] == ["Qwen/Qwen3.5-9B", "openai/gpt-oss-20b", "Qwen/Qwen3-30B-A3B",
                                       "Qwen/Qwen2.5-72B"]
    assert [r.attention_backend for r in runs] == ["FLASHINFER", "TRITON_ATTN", "FLASHINFER", "FLASH_ATTN"]
    assert all(r.max_seq_len == 4096 for r in runs)  # the command line's, on every line
    assert runs[2].gpu_memory_cap == 0.95 and runs[0].gpu_memory_cap is None
    assert runs[3].tp == 4 and runs[3].flash_attn_version == 4
    assert [r.name for r in runs] == ["Qwen3.5-9B-tp1-flashinfer", "gpt-oss-20b-tp1-tritonattn", "moe",
                                      "Qwen2.5-72B-tp4-flashattn-fa4"]
    assert [r.line for r in runs] == [3, 4, 5, 6]


def test_models_file_rejects_bad_lines():
    d = _defaults()
    for text, words in (("Qwen/Qwen3-8B\nQwen/Qwen3-8B", "also line 1"),       # one run twice
                        ("Qwen/Qwen3-8B --no-such-option 1", "unknown option"),
                        ("--tp 2 Qwen/Qwen3-8B", "starts with an option"),
                        ("Qwen/Qwen3-8B --tp two", "line 1"),
                        ("Qwen/Qwen3-8B --tracer-args='unclosed", "line 1")):
        try:
            run_many.parse_models_file(text, d)
        except ValueError as e:
            assert words in str(e), (text, str(e))
        else:
            raise AssertionError(f"accepted {text!r}")
    # the same model at another TP is another run
    runs = run_many.parse_models_file("Qwen/Qwen3-8B\nQwen/Qwen3-8B --tp 2", d)
    assert [r.name for r in runs] == ["Qwen3-8B-tp1-flashattn", "Qwen3-8B-tp2-flashattn"]


def test_models_file_split():
    runs = run_many.parse_models_file("org/a --split 3\norg/b", _defaults(split=2))
    assert [r.split for r in runs] == [3, 2]  # the line's own, else the command line's
    assert run_many.parse_models_file("org/a", _defaults())[0].split == 1
    try:
        run_many.parse_models_file("org/a --split 0", _defaults())
    except ValueError as e:
        assert "line 1" in str(e) and "at least one part" in str(e)
    else:
        raise AssertionError("accepted --split 0")


def _key(t, kv=None):
    if kv is None:
        return shapes.config_key({"num_tokens": t, "num_requests": 1})
    return shapes.shape_key({"num_tokens": t, "num_requests": 1, "is_prefill": True, "prefill_chunk_size": t,
                             "kv_cache_size": kv})


def test_split_plan_deals_every_shape_to_one_part():
    x = frozenset(_key(t) for t in range(1, 11))
    attn = frozenset(_key(t, kv) for t in (16, 256) for kv in (0, 1024, 4096))
    profile = [(0, "h-x", "jx", x), (1, "h-y", "jy", frozenset([_key(1), _key(2)])), (2, "h-z", "jz", None),
               (3, "h-a", "ja", attn), (4, "h-w", "jw", None)]
    every = [(p, h, j) for p, h, j, _ in profile]
    plan_in = {"resolved": "/r/m", "models": {"m": {"profile": profile, "all": every}}, "budgets": {"m": (8, None)}}
    parts = run_many.split_plan(plan_in, "m", 3)
    assert len(parts) == 3
    for part in parts:  # all but the shapes are the run's
        assert part["resolved"] == "/r/m" and part["budgets"] == {"m": (8, None)}
        assert part["models"]["m"]["all"] == every
    got = [{h: s for _, h, _, s in part["models"]["m"]["profile"]} for part in parts]
    for h, s in (("h-x", x), ("h-a", attn), ("h-y", {_key(1), _key(2)})):
        mine = [g[h] for g in got if h in g]
        assert set().union(*mine) == s and sum(len(m) for m in mine) == len(s)  # each shape in one part
    assert [len(g["h-x"]) for g in got] == [3, 3, 4]  # dealt back and forth: 10 5 4 | 9 6 3 | 8 7 2 1
    assert [sum(k[0] for k in g["h-x"]) for g in got] == [19, 18, 18]
    assert ["h-y" in g for g in got] == [True, True, False]  # two shapes, three parts
    assert [sorted(h for h, s in g.items() if s is None) for g in got] == [[], ["h-w"], ["h-z"]]  # whole, in turn
    # the longest KV first: 256+4096, 16+4096, 256+1024 | 16+1024, 256+0, 16+0
    assert [sorted(run_many._shape_size(k) for k in g["h-a"]) for g in got] == [[16, 4352], [256, 4112], [1040, 1280]]
    # one part: the run's own plan; more parts than shapes: only parts with something to measure
    assert run_many.split_plan(plan_in, "m", 1)[0]["models"]["m"]["profile"] == profile
    small = {"resolved": "/r/m", "models": {"m": {"profile": [(0, "h-y", "jy", frozenset([_key(1)]))], "all": []}}}
    assert len(run_many.split_plan(small, "m", 4)) == 1


def test_stage_commands_of_a_run():
    # a run's options become the stage scripts' arguments, as dooly run passes them; the line's
    # --tracer-args/--profiler-args strings must not hide the run's own methods
    line = ("Qwen/Qwen3-8B --tp 2 --attention-backend FLASH_ATTN --flash-attn-version 3 --gpu-memory-cap 0.95 "
            "--tracer-args='--foo 1' --profiler-args='--test-counts 2' --profile-comm")
    r = run_many._Run(run_many.parse_models_file(line, _defaults())[0], "/o", "/o/p.db")
    r.trace = "/o/t.json"
    assert r.out == "/o/Qwen3-8B-tp2-flashattn-fa3" and r.path("plan.pkl") == r.out + "/plan.pkl"
    assert r.tracer_extra == ["--flash-attn-version", "3", "--foo", "1"]
    cmd = r.profiler_cmd("3", ["--plan-out", "/o/x.pkl"])
    want = ["--models", "Qwen/Qwen3-8B", "--traces", "/o/t.json", "--tp", "2", "--dp", "1",
            "--profile-output", r.out + "/profile", "--dtype", "bfloat16", "--attention-backend", "FLASH_ATTN",
            "--max-batch-size", "2", "--max-seq-len", "128", "--gpu", "3", "--db-path", "/o/p.db",
            "--gpu-memory-cap", "0.95", "--profile-comm", "--flash-attn-version", "3", "--test-counts", "2",
            "--plan-out", "/o/x.pkl"]
    assert cmd == want, cmd


def test_lpt_order_biggest_share_first():
    shares = {"a": (10, 50.0), "b": (300, 40.0), "c": (10, 90.0), "d": (0, 10.0)}
    assert run_many.lpt_order(shares) == ["b", "c", "a", "d"]  # ties: the longer startup first


@contextlib.contextmanager
def _fake_signatures():
    from doolyprof.profiler.module import ModuleComparator
    saved = {k: ModuleComparator.__dict__[k] for k in ("_module_signature", "_hash_signature",
                                                         "_descendant_signature", "_load_existing_signatures")}
    ModuleComparator._module_signature = lambda self, m: ("sig", m.operation_name)
    ModuleComparator._hash_signature = lambda self, sig: "h-" + sig[1]
    ModuleComparator._descendant_signature = lambda self, m: ()
    ModuleComparator._load_existing_signatures = lambda self, *a, **k: set()
    try:
        yield
    finally:
        for k, v in saved.items():
            setattr(ModuleComparator, k, v)


def _op(name, *tokens):
    return types.SimpleNamespace(module_name=name, operation_name=name,
                                 planned_shapes=frozenset(shapes.config_key({"num_tokens": t, "num_requests": 1})
                                                          for t in tokens))


def _plan(model, ops, device="gpu-x", engine="vllm-x"):
    return {"stack": {"device": device, "engine": engine}, "resolved": f"/r/{model}", "models": {model: ops}}


def test_global_plan_gives_each_run_its_share():
    # A uses x (tokens 1, 2) twice and y; B uses x (1, 2, 3, 4) and z: B needs most of x's shapes
    a_ops = [_op("x", 1, 2), _op("y", 1), _op("x", 1, 2)]
    b_ops = [_op("z", 8), _op("x", 1, 2, 3, 4)]
    with _fake_signatures(), tempfile.TemporaryDirectory() as d:
        plan_in, shares = run_many.global_plan([("A", "m/a", _plan("m/a", a_ops)), ("B", "m/b", _plan("m/b", b_ops))],
                                               os.path.join(d, "none.db"), overwrite=False)
    pa, pb = plan_in["A"]["models"]["m/a"], plan_in["B"]["models"]["m/b"]
    assert plan_in["A"]["resolved"] == "/r/m/a"
    # positions index each run's own operations; shapes: what it measures
    assert [(p, h) for p, h, _, _ in pa["profile"]] == [(1, "h-y")]
    assert [(p, h, len(s)) for p, h, _, s in pb["profile"]] == [(0, "h-z", 1), (1, "h-x", 4)]
    # every operation stays listed (model_operations), duplicates included
    assert [(p, h) for p, h, _ in pa["all"]] == [(0, "h-x"), (1, "h-y"), (2, "h-x")]
    assert shares["A"] == {"ops": 1, "signatures": 2, "needed": 3, "in_db": 0, "measured": 1, "whole": 0, "step_token_cap": None}
    assert shares["B"] == {"ops": 2, "signatures": 2, "needed": 5, "in_db": 0, "measured": 5, "whole": 0, "step_token_cap": None}


def test_global_plan_reuses_the_database():
    from shape_reuse_test import _write
    with _fake_signatures(), tempfile.TemporaryDirectory() as d:
        db = os.path.join(d, "p.db")
        _write(db, {"h-x": [{"num_tokens": 1, "num_requests": 1}]}, tp=1)
        plans = [("A", "m/a", _plan("m/a", [_op("x", 1, 2)])), ("B", "m/b", _plan("m/b", [_op("x", 1)]))]
        plan_in, shares = run_many.global_plan(plans, db, overwrite=False)
        assert shares["A"]["in_db"] == 1 and shares["A"]["measured"] == 1 and shares["B"]["ops"] == 0
        plan_in, shares = run_many.global_plan(plans, db, overwrite=True)
        assert shares["A"]["measured"] == 2 and shares["A"]["in_db"] == 0


def test_global_plan_refuses_mixed_gpus_or_engines():
    with _fake_signatures():
        for other in (dict(device="gpu-y"), dict(engine="vllm-y")):
            try:
                run_many.global_plan([("A", "m/a", _plan("m/a", [_op("x", 1)])),
                                      ("B", "m/b", _plan("m/b", [_op("x", 1)], **other))], None, False)
            except ValueError as e:
                assert "different GPUs or engines" in str(e)
            else:
                raise AssertionError(f"accepted runs differing in {other}")


def test_runs_share_gpus_one_at_a_time():
    running, peak, started, lock = {}, {}, [], threading.Lock()

    def work(r, gpu):
        with lock:
            running[gpu] = running.get(gpu, 0) + 1
            peak[gpu] = max(peak.get(gpu, 0), running[gpu])
            started.append(r.name)
        time.sleep(0.05)
        with lock:
            running[gpu] -= 1
        return r.name != "bad"

    runs = [types.SimpleNamespace(name=n) for n in ("big", "bad", "mid", "small", "tiny")]
    ok = run_many._on_gpus(["0", "1"], runs, work)
    assert [r.name for r in ok] == ["big", "mid", "small", "tiny"]  # the failed run is left out, order kept
    assert peak == {"0": 1, "1": 1}
    assert started[:2] == ["big", "bad"] or started[:2] == ["bad", "big"]  # the first two go first


def test_a_crashing_run_does_not_stop_the_others():
    def work(r, gpu):
        if r.name == "boom":
            raise RuntimeError("no")
        return True
    runs = [types.SimpleNamespace(name="boom", fail=lambda why: False), types.SimpleNamespace(name="fine")]
    assert [r.name for r in run_many._on_gpus(["0"], runs, work)] == ["fine"]


# Stands in for run-tracer.py and run-profiler.py in the end-to-end test: the stages exchange the
# same files the real ones do (trace, plan, plan-in, results), and the writer stage writes through
# the real result writer and run record. Operations per model: MODEL_OPS (op name: token counts).
FAKE_STAGES = r'''
import json, os, pickle, sqlite3, sys, types
sys.path.insert(0, os.environ["DOOLY_TEST_ROOT"])
argv = sys.argv[1:]
def arg(name):
    return argv[argv.index(name) + 1] if name in argv else None
MODEL_OPS = json.loads(os.environ["DOOLY_TEST_OPS"])
model = arg("--model") or arg("--models")
log = os.environ["DOOLY_TEST_LOG"]
if arg("--trace_dir"):
    if "fail-trace" in model:
        sys.exit(1)
    open(os.path.join(arg("--trace_dir"), "m_dooly_trace.json"), "w").write("{}")
    sys.exit(0)
from doolyprof.profiler import shapes
stack = {"device": "gpu-x", "engine": "vllm-x", "backend": arg("--attention-backend"), "run_uid": os.urandom(8).hex()}
if arg("--plan-out"):
    ops = [types.SimpleNamespace(module_name=op, operation_name=op, planned_shapes=frozenset(
        shapes.config_key({"num_tokens": t, "num_requests": 1}) for t in tokens))
        for op, tokens in MODEL_OPS[model]]
    resolved = os.path.abspath(arg("--plan-out")) + ".resolved"
    pickle.dump({model: [(op, "callable-" + op.operation_name) for op in ops]}, open(resolved, "wb"))
    pickle.dump({"stack": stack, "resolved": resolved, "models": {model: ops}}, open(arg("--plan-out"), "wb"))
    sys.exit(0)
plan = pickle.load(open(arg("--plan-in"), "rb"))
entry, resolved = plan["models"][model], pickle.load(open(plan["resolved"], "rb"))[model]
if arg("--results-out"):
    if "fail-measure" in model:
        sys.exit(1)
    once = os.path.join(os.path.dirname(log), "failed-once-" + model.replace("/", "_"))
    if "fail-once" in model and not os.path.exists(once):  # a hiccup: fails the first time only
        open(once, "w").close()
        sys.exit(1)
    if "together" in model:  # a split run: finishes only once every part is measuring, each on its GPU
        import glob, time
        here = os.path.dirname(arg("--plan-in"))
        open(os.path.join(here, f"started-{os.path.basename(arg('--plan-in'))}-gpu{arg('--gpu')}"), "w").close()
        for _ in range(300):
            if len(glob.glob(os.path.join(here, "started-*"))) >= len(glob.glob(os.path.join(here, "plan-in.part*"))):
                break
            time.sleep(0.1)
        else:
            sys.exit(2)
    if "wait-for-db" in model:  # finishes only once another run's results are in the database
        import time
        for _ in range(300):
            try:
                if sqlite3.connect(arg("--db-path")).execute("SELECT COUNT(*) FROM profile_runs").fetchone()[0]:
                    break
            except sqlite3.Error:
                pass
            time.sleep(0.1)
        else:
            sys.exit(2)
    results = []
    for pos, sig, sig_json, allowed in entry["profile"]:
        op, callable_obj = resolved[pos]
        assert callable_obj == "callable-" + op.operation_name  # positions index the resolved ops
        for key in sorted(allowed if allowed is not None else op.planned_shapes, key=str):
            if "oom" in model and key[0] >= 4:  # the profiler skips a shape that runs out of memory
                print(f"[PROFILER] OOM for {op.operation_name} with config {{'num_tokens': {key[0]}}}, skipping...")
                continue
            results.append({"signature_hash": sig, "operation_name": op.operation_name,
                            "workload_params": {"num_tokens": key[0], "num_requests": key[1]},
                            "num_tensor_parallel_workers": int(arg("--tp")), "mean_latency_ms": 1.0,
                            "median_latency_ms": 1.0, "max_latency_ms": 1.0, "min_latency_ms": 1.0,
                            "std_latency_ms": 0.0})
    stop = os.environ.get("DOOLY_TEST_STOP")  # "stop" in a model's name: its job is stopped midway
    if stop and "stop" in model and stop in os.path.basename(arg("--plan-in")):
        # what run-profiler.py saves while it measures: here the first operation, then the job is killed
        from doolyprof.profiler.profiler import results_checkpoint_append
        results = [x for x in results if x["signature_hash"] == results[0]["signature_hash"]]
        results_checkpoint_append(arg("--results-out") + ".partial", results)
        for x in results:
            open(log, "a").write(f"{model} {x['signature_hash']} {x['workload_params']['num_tokens']}\n")
        sys.exit(1)
    for x in results:
        open(log, "a").write(f"{model} {x['signature_hash']} {x['workload_params']['num_tokens']}\n")
    pickle.dump({"results": results, "stack": stack}, open(arg("--results-out"), "wb"))
    sys.exit(0)
if arg("--write-results"):
    if "--profile-comm" in argv:
        open(log, "a").write(f"comm {model}\n")
    from doolyprof.profiler import db as profile_db
    from doolyprof.profiler.profiler import Profiler
    saved = pickle.load(open(arg("--write-results"), "rb"))
    conn = sqlite3.connect(arg("--db-path"))
    profile_db.init_schema(conn)
    run_id = profile_db.record_run(conn, saved["stack"])
    conn.close()
    fake = types.SimpleNamespace(db_path=arg("--db-path"), tp_config=int(arg("--tp")), device="gpu-x",
                                 engine="vllm-x", run_id=run_id)
    Profiler.write_to_results_db(fake, saved["results"])
    sys.exit(0)
sys.exit(3)
'''


def test_run_many_end_to_end_with_stand_in_stages():
    import json
    from doolyprof import cli
    ops = {"org/a": [["x", [1, 2]], ["y", [1]], ["x", [1, 2]]],
           "org/b": [["z", [8]], ["x", [1, 2, 3, 4]]],
           "org/c": [["y", [1, 5]]],
           "org/fail-measure": [["w", [7]], ["y", [9]]],
           "org/fail-trace": [["v", [1]]]}
    saved = (cli.TRACER, cli.PROFILER, os.environ.get("CUDA_VISIBLE_DEVICES"))
    with _fake_signatures(), tempfile.TemporaryDirectory() as d:
        stages = os.path.join(d, "stages.py")
        with open(stages, "w") as f:
            f.write(FAKE_STAGES)
        log = os.path.join(d, "measured.txt")
        os.environ.update(DOOLY_TEST_ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."),
                          DOOLY_TEST_OPS=json.dumps(ops), DOOLY_TEST_LOG=log, CUDA_VISIBLE_DEVICES="0,1")
        cli.TRACER = cli.PROFILER = stages
        try:
            models = os.path.join(d, "models.txt")
            with open(models, "w") as f:
                f.write("org/a\norg/b\norg/c\n")
            assert cli.main(["run-many", "--models-file", models, "--out", d]) == 0
            measured = sorted(open(log).read().split("\n")[:-1])
            # x (1-4) by b, which needs most of it; y (1, 5) by c; z by b; nothing by a
            assert measured == ["org/b h-x 1", "org/b h-x 2", "org/b h-x 3", "org/b h-x 4", "org/b h-z 8",
                                "org/c h-y 1", "org/c h-y 5"], measured
            got = shapes.existing_shapes(os.path.join(d, "profile.db"), "gpu-x", "vllm-x")
            assert {h: sorted(k[0] for k in v) for h, v in got.items()} == {"h-x": [1, 2, 3, 4], "h-y": [1, 5],
                                                                            "h-z": [8]}
            assert cli._last_run(os.path.join(d, "profile.db")) == 3  # one database run per model
            # again: everything is in the database, so nothing is measured, and every run is written
            os.remove(log)
            assert cli.main(["run-many", "--models-file", models, "--out", d]) == 0
            assert not os.path.exists(log)
            assert cli._last_run(os.path.join(d, "profile.db")) == 6
            # a run that fails is reported, and the others are still measured and written
            with open(models, "w") as f:
                f.write("org/fail-measure\norg/fail-trace\norg/c --name c2 --max-seq-len 64\n")
            assert cli.main(["run-many", "--models-file", models, "--out", d]) == 1
            # w and y@9 were the failed run's: not measured; y@1, y@5 were in the database already
            assert not os.path.exists(log)
            assert cli._last_run(os.path.join(d, "profile.db")) == 7
        finally:
            cli.TRACER, cli.PROFILER = saved[0], saved[1]
            if saved[2] is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = saved[2]


def test_shapes_that_ran_out_of_memory_are_reported():
    import contextlib
    import io
    import json
    from doolyprof import cli
    ops = {"org/oom": [["x", [1, 2, 4, 8]]]}
    saved = (cli.TRACER, cli.PROFILER, os.environ.get("CUDA_VISIBLE_DEVICES"))
    with _fake_signatures(), tempfile.TemporaryDirectory() as d:
        stages = os.path.join(d, "stages.py")
        with open(stages, "w") as f:
            f.write(FAKE_STAGES)
        log = os.path.join(d, "measured.txt")
        os.environ.update(DOOLY_TEST_ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."),
                          DOOLY_TEST_OPS=json.dumps(ops), DOOLY_TEST_LOG=log, CUDA_VISIBLE_DEVICES="0")
        cli.TRACER = cli.PROFILER = stages
        try:
            models = os.path.join(d, "models.txt")
            with open(models, "w") as f:
                f.write("org/oom\n")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = cli.main(["run-many", "--models-file", models, "--out", d])
            text = out.getvalue()
            assert rc == 0, text  # what was measured is written, and its collectives still run
            assert sorted(open(log).read().split()[2::3]) == ["1", "2"], open(log).read()
            summary = [line for line in text.splitlines() if line.strip().startswith("oom-tp1")]
            assert summary and "ok  2 rows, 2 shapes not measured (out of GPU memory)" in summary[-1], text
            assert "2 of its shapes were not measured: they ran out of GPU memory" in text, text
        finally:
            cli.TRACER, cli.PROFILER = saved[0], saved[1]
            if saved[2] is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = saved[2]


def test_each_run_is_written_as_soon_as_it_is_measured():
    import json
    from doolyprof import cli
    ops = {"org/early": [["x", [1, 2, 3]]], "org/wait-for-db": [["y", [1]]]}
    saved = (cli.TRACER, cli.PROFILER, os.environ.get("CUDA_VISIBLE_DEVICES"))
    with _fake_signatures(), tempfile.TemporaryDirectory() as d:
        stages = os.path.join(d, "stages.py")
        with open(stages, "w") as f:
            f.write(FAKE_STAGES)
        log = os.path.join(d, "measured.txt")
        os.environ.update(DOOLY_TEST_ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."),
                          DOOLY_TEST_OPS=json.dumps(ops), DOOLY_TEST_LOG=log, CUDA_VISIBLE_DEVICES="0,1")
        cli.TRACER = cli.PROFILER = stages
        try:
            models = os.path.join(d, "models.txt")
            with open(models, "w") as f:
                f.write("org/early --profile-comm\norg/wait-for-db\n")
            # wait-for-db measures only once early's results are in the database: with every run
            # written at the end it would give up and fail
            assert cli.main(["run-many", "--models-file", models, "--out", d]) == 0
            db = os.path.join(d, "profile.db")
            assert cli._last_run(db) == 2  # the collectives are recorded with early's own run
            lines = open(log).read().split("\n")
            assert "comm org/early" in lines and not any(l.startswith("comm org/wait") for l in lines), lines
            assert os.path.exists(os.path.join(d, "early-tp1-flashattn", "comm.log"))
            import sqlite3
            names = sorted(r[0] for r in sqlite3.connect(db).execute("SELECT name FROM run_files"))
            assert names.count("comm.log.gz") == 1 and names.count("write.log.gz") == 2, names
        finally:
            cli.TRACER, cli.PROFILER = saved[0], saved[1]
            if saved[2] is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = saved[2]


def test_a_run_that_fails_once_is_retried():
    import json
    from doolyprof import cli
    ops = {"org/fail-once": [["x", [1, 2]]], "org/fine": [["y", [1]]]}
    saved = (cli.TRACER, cli.PROFILER, os.environ.get("CUDA_VISIBLE_DEVICES"))
    with _fake_signatures(), tempfile.TemporaryDirectory() as d:
        stages = os.path.join(d, "stages.py")
        with open(stages, "w") as f:
            f.write(FAKE_STAGES)
        log = os.path.join(d, "measured.txt")
        os.environ.update(DOOLY_TEST_ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."),
                          DOOLY_TEST_OPS=json.dumps(ops), DOOLY_TEST_LOG=log, CUDA_VISIBLE_DEVICES="0")
        cli.TRACER = cli.PROFILER = stages
        try:
            models = os.path.join(d, "models.txt")
            with open(models, "w") as f:
                f.write("org/fail-once\norg/fine\n")
            assert cli.main(["run-many", "--models-file", models, "--out", d]) == 0
            measured = sorted(open(log).read().split("\n")[:-1])
            assert measured == ["org/fail-once h-x 1", "org/fail-once h-x 2", "org/fine h-y 1"], measured
            assert cli._last_run(os.path.join(d, "profile.db")) == 2
        finally:
            cli.TRACER, cli.PROFILER = saved[0], saved[1]
            if saved[2] is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = saved[2]


@contextlib.contextmanager
def _stand_in_stages(ops, gpus):
    """A temporary folder where run-many runs FAKE_STAGES on ``ops`` and CUDA_VISIBLE_DEVICES=gpus;
    yields (folder, models file, log of what was measured)."""
    import json
    from doolyprof import cli
    saved = (cli.TRACER, cli.PROFILER, os.environ.get("CUDA_VISIBLE_DEVICES"))
    with _fake_signatures(), tempfile.TemporaryDirectory() as d:
        stages = os.path.join(d, "stages.py")
        with open(stages, "w") as f:
            f.write(FAKE_STAGES)
        log = os.path.join(d, "measured.txt")
        os.environ.update(DOOLY_TEST_ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."),
                          DOOLY_TEST_OPS=json.dumps(ops), DOOLY_TEST_LOG=log, CUDA_VISIBLE_DEVICES=gpus)
        cli.TRACER = cli.PROFILER = stages
        try:
            yield d, os.path.join(d, "models.txt"), log
        finally:
            cli.TRACER, cli.PROFILER = saved[0], saved[1]
            if saved[2] is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = saved[2]


def test_a_split_run_is_measured_on_several_gpus_and_written_as_one_run():
    import glob
    import json
    import sqlite3
    from doolyprof import cli
    ops = {"org/together": [["x", [1, 2, 3, 4, 5, 6, 7]], ["y", [1, 2]], ["z", [5]]], "org/plain": [["w", [3]]]}
    with _stand_in_stages(ops, "0,1,2") as (d, models, log):
        with open(models, "w") as f:
            f.write("org/together --split 3\norg/plain\n")
        # together's parts finish only once all three are measuring: one after another, they would fail
        assert cli.main(["run-many", "--models-file", models, "--out", d]) == 0
        measured = sorted(open(log).read().split("\n")[:-1])
        assert measured == sorted([f"org/together h-x {t}" for t in range(1, 8)] + ["org/together h-y 1",
                                  "org/together h-y 2", "org/together h-z 5", "org/plain h-w 3"]), measured
        run = os.path.join(d, "together-tp1-flashattn")
        started = sorted(os.path.basename(p) for p in glob.glob(os.path.join(run, "started-*")))
        assert len(started) == 3 and len({s.rsplit("-gpu", 1)[1] for s in started}) == 3, started  # 3 GPUs
        db = os.path.join(d, "profile.db")
        assert cli._last_run(db) == 2  # one database run for the split run, one for plain
        got = shapes.existing_shapes(db, "gpu-x", "vllm-x")
        assert {h: sorted(k[0] for k in v) for h, v in got.items()} == {
            "h-x": list(range(1, 8)), "h-y": [1, 2], "h-z": [5], "h-w": [3]}
        rows = dict(sqlite3.connect(db).execute(
            "SELECT run_id, COUNT(*) FROM results GROUP BY run_id").fetchall())
        assert sorted(rows.values()) == [1, 10], rows
        split_run = max(rows, key=rows.get)
        stack = json.loads(sqlite3.connect(db).execute("SELECT stack_json FROM profile_runs WHERE run_id = ?",
                                                       (split_run,)).fetchone()[0])
        assert sorted(p["gpu"] for p in stack["split"]) == ["0", "1", "2"]  # the run's record lists its parts
        assert sum(p["rows"] for p in stack["split"]) == 10
        log_text = open(os.path.join(run, "profile.log")).read()  # the parts' logs, recorded with the run
        assert all(f"together-tp1-flashattn part {k}/3, on GPU" in log_text for k in (1, 2, 3)), log_text


def test_a_split_run_retries_a_failed_part_and_fails_without_writing():
    from doolyprof import cli
    ops = {"org/fail-once": [["x", [1, 2, 3, 4]]], "org/fail-measure": [["w", [1, 2]]]}
    with _stand_in_stages(ops, "0,1") as (d, models, log):
        with open(models, "w") as f:
            f.write("org/fail-once\n")
        # the first part to measure fails once: measured again, then the run is written once
        assert cli.main(["run-many", "--models-file", models, "--out", d, "--split", "2"]) == 0
        assert sorted(open(log).read().split("\n")[:-1]) == [f"org/fail-once h-x {t}" for t in (1, 2, 3, 4)]
        assert cli._last_run(os.path.join(d, "profile.db")) == 1
        # parts that fail for good: the run is not written
        with open(models, "w") as f:
            f.write("org/fail-measure --split 2\n")
        assert cli.main(["run-many", "--models-file", models, "--out", d]) == 1
        assert cli._last_run(os.path.join(d, "profile.db")) == 1


def test_a_split_run_gets_all_its_gpus_or_is_not_run():
    import io
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from cli_run_test import GiB, OTHER, _machine
    from doolyprof import cli
    other = (6 * GiB, [(1001, 6 * GiB)])  # another user's job
    two_free = [other, (0, []), other, (0, [])]

    def gpus(machine, want, parts, split):
        with machine, contextlib.redirect_stdout(io.StringIO()):
            return run_many._gpus(want, parts, split)

    with tempfile.TemporaryDirectory() as d:
        # 4 free GPUs, one run with --split 2: two of them, locked
        got, locks, why = gpus(_machine([(0, [])] * 4, lock_dir=d), None, 2, 2)
        assert len(got) == 2 and len(locks) == 2 and why is None, (got, locks, why)
        cli._release(locks)
        # 2 free, --split 2 and a plain run (3 parts): the two; the plain run takes its turn
        got, locks, why = gpus(_machine(two_free, users={1001: OTHER}, lock_dir=d), None, 3, 2)
        assert got == ["1", "3"] and why is None, (got, why)
        cli._release(locks)
        # 2 free, --split 4: not run (its parts would take turns), nothing locked, and it says why
        got, locks, why = gpus(_machine(two_free, users={1001: OTHER}, lock_dir=d), None, 4, 4)
        assert got is None and locks == [], got
        assert "--split 4" in why and "4 free GPU(s) needed, 2 free" in why and "GPU 0: processes of other users" in why
        # too few asked for, or named
        got, locks, why = gpus(_machine([(0, [])] * 4, lock_dir=d), 2, 4, 4)
        assert got is None and "--gpus 2 is too few" in why, why
        got, locks, why = gpus(_machine([(0, [])] * 4, visible="2,3", lock_dir=d), None, 4, 4)
        assert got is None and "CUDA_VISIBLE_DEVICES names 2 GPU(s) (2,3)" in why, why
        assert gpus(_machine([(0, [])] * 4, visible="2,3", lock_dir=d), None, 2, 2) == (["2", "3"], [], None)
        assert os.listdir(d) == []
    # run-many itself stops before tracing
    with _stand_in_stages({"org/big": [["x", [1, 2, 3]]]}, "0,1") as (d, models, log):
        with open(models, "w") as f:
            f.write("org/big --split 3\n")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            assert cli.main(["run-many", "--models-file", models, "--out", d]) == 1
        assert "not run: --split 3" in out.getvalue() and not os.path.exists(log), out.getvalue()


def test_a_stopped_run_keeps_what_it_measured():
    import sqlite3
    from doolyprof import cli
    ops = {"org/stop": [["x", [1, 2]], ["y", [3, 4]]]}
    with _stand_in_stages(ops, "0") as (d, models, log):
        with open(models, "w") as f:
            f.write("org/stop\n")
        os.environ["DOOLY_TEST_STOP"] = "plan-in"  # every try is stopped after its first operation
        try:
            assert cli.main(["run-many", "--models-file", models, "--out", d]) == 1
        finally:
            os.environ.pop("DOOLY_TEST_STOP")
        run, db = os.path.join(d, "stop-tp1-flashattn"), os.path.join(d, "profile.db")
        assert os.path.exists(os.path.join(run, "results.pkl.partial"))  # its checkpoint, not yet written
        open(log, "w").close()
        # the same command again: the checkpoint goes into the database first, and only y is measured
        assert cli.main(["run-many", "--models-file", models, "--out", d]) == 0
        assert sorted(open(log).read().split("\n")[:-1]) == ["org/stop h-y 3", "org/stop h-y 4"]
        assert not os.path.exists(os.path.join(run, "results.pkl.partial"))
        got = shapes.existing_shapes(db, "gpu-x", "vllm-x")
        assert {h: sorted(k[0] for k in v) for h, v in got.items()} == {"h-x": [1, 2], "h-y": [3, 4]}
        rows = sorted(n for _, n in sqlite3.connect(db).execute(
            "SELECT run_id, COUNT(*) FROM results GROUP BY run_id").fetchall())
        assert rows == [2, 2], rows  # the stopped job's run, then this one's


def test_a_stopped_split_run_keeps_its_finished_parts_and_checkpoints():
    import glob
    import sqlite3
    from doolyprof import cli
    ops = {"org/stop": [["x", [1, 2, 3, 4]], ["y", [5, 6, 7, 8]]]}
    with _stand_in_stages(ops, "0,1") as (d, models, log):
        with open(models, "w") as f:
            f.write("org/stop --split 2\n")
        os.environ["DOOLY_TEST_STOP"] = "part2"  # part 1 finishes; part 2 is stopped after its first operation
        try:
            assert cli.main(["run-many", "--models-file", models, "--out", d]) == 1
        finally:
            os.environ.pop("DOOLY_TEST_STOP")
        run, db = os.path.join(d, "stop-tp1-flashattn"), os.path.join(d, "profile.db")
        left = sorted(os.path.basename(p) for p in glob.glob(os.path.join(run, "results.part*")))
        assert left == ["results.part1.pkl", "results.part2.pkl.partial"], left
        before = sorted(open(log).read().split("\n")[:-1])
        open(log, "w").close()
        assert cli.main(["run-many", "--models-file", models, "--out", d]) == 0
        again = sorted(open(log).read().split("\n")[:-1])
        assert not set(before) & set(again), (before, again)  # nothing measured twice
        got = shapes.existing_shapes(db, "gpu-x", "vllm-x")
        assert {h: sorted(k[0] for k in v) for h, v in got.items()} == {"h-x": [1, 2, 3, 4], "h-y": [5, 6, 7, 8]}
        assert sum(n for _, n in sqlite3.connect(db).execute(
            "SELECT run_id, COUNT(*) FROM results GROUP BY run_id").fetchall()) == 8
        # written: no part's results are left for a later rerun to write again
        assert not glob.glob(os.path.join(run, "results.part*")), os.listdir(run)
        runs = cli._last_run(db)
        open(log, "w").close()
        assert cli.main(["run-many", "--models-file", models, "--out", d]) == 0
        assert open(log).read() == ""  # every shape is in the database now
        assert sum(n for _, n in sqlite3.connect(db).execute(
            "SELECT run_id, COUNT(*) FROM results GROUP BY run_id").fetchall()) == 8
        assert cli._last_run(db) >= runs


def test_cli_reports_a_bad_models_file():
    from doolyprof import cli
    with tempfile.TemporaryDirectory() as d:
        assert cli.main(["run-many", "--models-file", os.path.join(d, "missing.txt"), "--out", d]) == 2
        path = os.path.join(d, "m.txt")
        with open(path, "w") as f:
            f.write("# nothing\n\n")
        assert cli.main(["run-many", "--models-file", path, "--out", d]) == 2
        with open(path, "w") as f:
            f.write("Qwen/Qwen3-8B --bogus\n")
        assert cli.main(["run-many", "--models-file", path, "--out", d]) == 2


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
