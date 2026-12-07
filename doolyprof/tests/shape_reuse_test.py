"""Shape-aware reuse (doolyprof/profiler/shapes.py and ModuleComparator.prune_overlaps).

A run measures only the shapes of its sweep that the database lacks for its GPU and engine, and
models (or runs) sharing an operation measure each missing shape once: the user needing the most
of them measures every missing shape it needs, the next takes the rest. The shape key the planner
uses must be the one the result writer stores, or reuse would silently miss.

Runs directly: ``python doolyprof/tests/shape_reuse_test.py``. CPU only.
"""
import os
import sqlite3
import sys
import tempfile
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from doolyprof.profiler import shapes  # noqa: E402
from doolyprof.profiler import db as profile_db  # noqa: E402
from doolyprof.profiler.utils.generate_batch import AttentionBatchConfig  # noqa: E402

PREFILL = AttentionBatchConfig(prefill_chunk_size=16, kv_cache_size=32, batch_size=2, is_prefill=True)
DECODE = AttentionBatchConfig(prefill_chunk_size=0, kv_cache_size=64, batch_size=4, is_prefill=False)
DENSE = {"num_tokens": 8, "num_requests": 1}
MOE = {"num_tokens": 64, "num_requests": 1, "activated_experts": 8, "local_pairs": 32}


def _write(db, configs_by_sig, device="gpu-x", engine="vllm-x", tp=2):
    """Write results through the real result writer, as a profiling run would."""
    from doolyprof.profiler.profiler import Profiler
    conn = sqlite3.connect(db)
    profile_db.init_schema(conn)
    conn.close()
    fake = types.SimpleNamespace(db_path=db, tp_config=tp, device=device, engine=engine, run_id=None)
    results = [{"signature_hash": sig, "operation_name": "op", "workload_params": shapes.workload_params(c),
                "num_tensor_parallel_workers": tp, "mean_latency_ms": 1.0, "median_latency_ms": 1.0,
                "max_latency_ms": 1.0, "min_latency_ms": 1.0, "std_latency_ms": 0.0}
               for sig, configs in configs_by_sig.items() for c in configs]
    Profiler.write_to_results_db(fake, results)


def test_workload_params_match_the_input_generator():
    from doolyprof.profiler.input_generator import InputGenerator
    from doolyprof.profiler.module import ModuleInfo
    gen = InputGenerator(ModuleInfo(module_name="m", operation_name="op", inputs=[]))
    for config in (PREFILL, DECODE, DENSE, [5, 5, 5]):
        _, params = gen._create_tensor_inputs_from_params(config)
        assert shapes.workload_params(config) == params, (config, params)
    # the MoE grid's extra axes are threaded in by the profiler, and stored
    assert shapes.workload_params(MOE)["activated_experts"] == 8
    assert shapes.workload_params(MOE)["local_pairs"] == 32


def test_writer_and_planner_agree_on_shape_keys():
    with tempfile.TemporaryDirectory() as d:
        db = os.path.join(d, "p.db")
        _write(db, {"attn": [PREFILL, DECODE], "lin": [DENSE], "moe": [MOE]})
        got = shapes.existing_shapes(db, "gpu-x", "vllm-x")
        want = {"attn": {shapes.config_key(PREFILL), shapes.config_key(DECODE)},
                "lin": {shapes.config_key(DENSE)}, "moe": {shapes.config_key(MOE)}}
        assert got == want, got
        assert shapes.existing_shapes(db, "gpu-y", "vllm-x") == {}  # another GPU: nothing reused
        assert shapes.existing_shapes(db, "gpu-x", "vllm-y") == {}  # another engine: nothing reused
        # another TP degree is the same shape (the signature holds the per-rank shapes): written
        # again, the rows are updated in place and record the degree of the latest measurement
        _write(db, {"attn": [PREFILL, DECODE], "lin": [DENSE], "moe": [MOE]}, tp=4)
        assert shapes.existing_shapes(db, "gpu-x", "vllm-x") == want
        con = sqlite3.connect(db)
        assert con.execute("SELECT COUNT(*), MIN(num_tensor_parallel_workers), MAX(num_tensor_parallel_workers) "
                           "FROM results").fetchone() == (4, 4, 4)
        con.close()
    assert shapes.existing_shapes(os.path.join(d, "missing.db"), "gpu-x", "vllm-x") == {}


def test_rewriting_shapes_updates_them_in_place_and_fast():
    # the writer finds an existing row through every column of idx_results_lookup_v3 (null-safe
    # IS), also for shapes whose context columns are NULL; the earlier "(col = ? OR both NULL)"
    # form matched the same rows but scanned the signature's every row per lookup
    import time
    configs = [{"num_tokens": n, "num_requests": 1} for n in range(1, 30001)] + [PREFILL, DECODE]
    with tempfile.TemporaryDirectory() as d:
        db = os.path.join(d, "p.db")
        _write(db, {"sig": configs})
        t = time.perf_counter()
        _write(db, {"sig": configs})
        elapsed = time.perf_counter() - t
        n = sqlite3.connect(db).execute("SELECT COUNT(*) FROM results").fetchone()[0]
    assert n == len(configs), n  # updated, not added again
    assert elapsed < 15, f"rewriting {len(configs)} rows of one signature took {elapsed:.1f}s"


def test_a_run_of_another_tp_degree_reuses_the_shapes():
    # Qwen3-30B-A3B at TP 2 and Qwen2.5-72B at TP 4 have one attention signature (the same per-rank
    # heads and KV heads): the second measures nothing the first measured, and only its new shapes
    small = {"num_tokens": 4, "num_requests": 1}
    with tempfile.TemporaryDirectory() as d:
        db = os.path.join(d, "p.db")
        _write(db, {"h-x": [small, DENSE]}, tp=2)
        x = _op("x", small, DENSE)
        pruned, _ = _comparator().prune_overlaps([[(x, None)]], ["A"], db_path=db, device="gpu-x", engine="vllm-x")
        assert pruned["A"] == []
        y = _op("x", small, DENSE, MOE)
        pruned, _ = _comparator().prune_overlaps([[(y, None)]], ["A"], db_path=db, device="gpu-x", engine="vllm-x")
        assert y.allowed_shapes == {shapes.config_key(MOE)}


def test_assign_shapes_rule():
    a, b = frozenset({1, 2, 3}), frozenset({2, 3, 4, 5})
    # missing {1, 2, 4, 5}: B needs most of them (2, 4, 5), A takes what is left (1)
    assert shapes.assign_shapes([("A", a), ("B", b)], existing={3}) == [frozenset({1}), frozenset({2, 4, 5})]
    # ties go to the earlier user; a user with nothing missing measures nothing
    assert shapes.assign_shapes([("A", a), ("B", a)]) == [a, frozenset()]
    assert shapes.assign_shapes([("A", a)], existing={1, 2, 3}) == [frozenset()]
    # unknown needs: the whole sweep by the first user, only when nothing of it is measured or planned
    assert shapes.assign_shapes([("A", None), ("B", None)]) == [None, frozenset()]
    assert shapes.assign_shapes([("A", None)], existing={1}) == [frozenset()]
    assert shapes.assign_shapes([("A", None), ("B", frozenset({7}))]) == [frozenset(), frozenset({7})]


def test_allowed_configs_filter():
    from doolyprof.profiler.profiler import allowed_configs
    configs = [PREFILL, DECODE, DENSE]
    assert allowed_configs(configs, None) == configs
    assert allowed_configs(configs, {shapes.config_key(DECODE)}) == [DECODE]
    assert allowed_configs(configs, frozenset()) == []


def _comparator():
    from doolyprof.profiler.module import ModuleComparator
    comp = ModuleComparator()
    comp._module_signature = lambda m: ("sig", m.operation_name)
    comp._hash_signature = lambda sig: "h-" + sig[1]
    comp._descendant_signature = lambda m: ()
    comp._load_existing_signatures = lambda *a, **k: set()
    return comp


def _op(name, *configs):
    return types.SimpleNamespace(module_name=name, operation_name=name,
                                 planned_shapes=frozenset(shapes.config_key(c) for c in configs))


def test_prune_overlaps_measures_each_missing_shape_once():
    small = {"num_tokens": 4, "num_requests": 1}
    with tempfile.TemporaryDirectory() as d:
        db = os.path.join(d, "p.db")
        _write(db, {"h-x": [small]})  # x is already measured at one shape
        ax, ay = _op("x", small, DENSE), _op("y", DENSE)
        bx = _op("x", small, DENSE, MOE)
        pruned, all_ops = _comparator().prune_overlaps(
            [[(ax, None), (ay, None)], [(bx, None)]], ["A", "B"], db_path=db, device="gpu-x", engine="vllm-x")
    # x lacks DENSE and MOE: B needs both, so B measures both and A none of x; y is A's alone
    assert [e[0].operation_name for e in pruned["A"]] == ["y"]
    assert [e[0].operation_name for e in pruned["B"]] == ["x"]
    assert bx.allowed_shapes == {shapes.config_key(DENSE), shapes.config_key(MOE)}
    assert ay.allowed_shapes == {shapes.config_key(DENSE)}
    # every model still lists all of its operations (its model_operations)
    assert [e[2] for e in all_ops["A"]] == ["h-x", "h-y"] and [e[2] for e in all_ops["B"]] == ["h-x"]


def test_prune_overlaps_larger_sweep_measures_only_new_shapes():
    small = {"num_tokens": 4, "num_requests": 1}
    with tempfile.TemporaryDirectory() as d:
        db = os.path.join(d, "p.db")
        _write(db, {"h-x": [small]})
        x = _op("x", small, DENSE)  # a later run with a larger sweep
        pruned, _ = _comparator().prune_overlaps([[(x, None)]], ["A"], db_path=db, device="gpu-x", engine="vllm-x")
        assert x.allowed_shapes == {shapes.config_key(DENSE)}
        # everything measured: nothing to profile
        y = _op("x", small)
        pruned, _ = _comparator().prune_overlaps([[(y, None)]], ["A"], db_path=db, device="gpu-x", engine="vllm-x")
        assert pruned["A"] == []
        # overwrite measures every planned shape again
        z = _op("x", small, DENSE)
        pruned, _ = _comparator().prune_overlaps([[(z, None)]], ["A"], db_path=db, overwrite=True,
                                                device="gpu-x", engine="vllm-x")
        assert z.allowed_shapes == {shapes.config_key(small), shapes.config_key(DENSE)}


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
