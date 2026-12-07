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
                                 planned_shapes=frozenset(shapes.config_key({"num_tokens": t, "num_requests": 1}, 1)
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
        shapes.config_key({"num_tokens": t, "num_requests": 1}, int(arg("--tp"))) for t in tokens))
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
            results.append({"signature_hash": sig, "operation_name": op.operation_name,
                            "workload_params": {"num_tokens": key[0], "num_requests": key[1]},
                            "num_tensor_parallel_workers": key[-1], "mean_latency_ms": 1.0,
                            "median_latency_ms": 1.0, "max_latency_ms": 1.0, "min_latency_ms": 1.0,
                            "std_latency_ms": 0.0})
            open(log, "a").write(f"{model} {sig} {key[0]}\n")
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
