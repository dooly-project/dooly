"""The profiling engine's token budget (doolyprof/profiler/token_budget.py).

The engine starts with max_num_batched_tokens = max_model_len; when vLLM's start-up runs out of
memory it is started again with half the budget, down to a floor, and steps of more new tokens
than the budget it started with are neither planned nor measured (KV-cache sizes are not capped).
The cap on a step's new tokens is lowered further to the largest step the attention-style layers
run in, which vLLM's start-up pass never tried (profiler.fitting_step_cap).

Runs directly: ``python doolyprof/tests/token_budget_test.py``. CPU only.
"""
import os
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from doolyprof.profiler import token_budget as tb  # noqa: E402
from doolyprof.profiler.utils.generate_batch import AttentionBatchConfig  # noqa: E402


def test_memory_failures_are_told_apart_from_other_failures():
    import torch
    assert tb.is_memory_failure(torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 9.00 GiB"))
    try:  # an out-of-memory error re-raised as another error is found through the chain
        try:
            raise torch.OutOfMemoryError("CUDA out of memory")
        except torch.OutOfMemoryError as e:
            raise RuntimeError("Engine core initialization failed") from e
    except RuntimeError as e:
        assert tb.is_memory_failure(e)
    # vLLM's KV-cache errors say memory is short
    assert tb.is_memory_failure(ValueError("No available memory for the cache blocks. Try increasing ..."))
    assert tb.is_memory_failure(ValueError("To serve at least one request with the model's max seq len (262144), "
                                           "(16.00 GiB KV cache is needed, which is larger than the available KV "
                                           "cache memory (4.20 GiB)."))
    assert not tb.is_memory_failure(ValueError("Invalid attention backend for this model"))
    assert not tb.is_memory_failure(RuntimeError("head size 512 is not supported"))


def test_halving_stops_at_the_floor():
    budgets, b = [], 262144
    while b is not None:
        budgets.append(b)
        b = tb.next_budget(b, 521)
    assert budgets == [262144, 131072, 65536, 32768, 16384, 8192, 4096, 2048, 1024, 521], budgets
    assert tb.next_budget(521, 521) is None and tb.next_budget(100, 521) is None


def test_the_largest_budget_that_starts_is_found():
    tried = []

    def engine(budget):  # a GPU whose engine starts with at most 20000 tokens
        tried.append(budget)
        return (True, f"engine@{budget}") if budget <= 20000 else (False, f"OutOfMemoryError at {budget}")

    budget, result = tb.find_budget(engine, 262144, 521, log=lambda _: None)
    assert (budget, result) == (16384, "engine@16384") and tried == [262144, 131072, 65536, 32768, 16384]
    tried.clear()
    assert tb.find_budget(engine, 8192, 521, log=lambda _: None) == (8192, "engine@8192") and tried == [8192]


def test_nothing_starts_or_a_given_budget_fails():
    def never(budget):
        return False, f"no memory at {budget}"
    for kwargs in (dict(), dict(strict=True)):
        try:
            tb.find_budget(never, 4096, 1024, log=lambda _: None, **kwargs)
        except RuntimeError as e:
            assert "no memory at 4096" in str(e) and "--tp" in str(e), str(e)  # the first error, and what helps
        else:
            raise AssertionError("did not raise")
    tried = []

    def counted(budget):
        tried.append(budget)
        return False, "no memory"
    try:
        tb.find_budget(counted, 4096, 1024, strict=True, log=lambda _: None)
    except RuntimeError:
        pass
    assert tried == [4096]  # a budget given on the command line is not halved


def test_other_failures_are_not_retried():
    def broken(budget):
        raise ValueError("unsupported backend")
    try:
        tb.find_budget(broken, 4096, 1024, log=lambda _: None)
    except ValueError as e:
        assert "unsupported backend" in str(e)
    else:
        raise AssertionError("did not raise")


def test_steps_above_the_cap_are_dropped_kv_cache_sizes_are_not():
    prefill_big = AttentionBatchConfig(prefill_chunk_size=8192, kv_cache_size=0, batch_size=1, is_prefill=True)
    prefill_chunk = AttentionBatchConfig(prefill_chunk_size=2048, kv_cache_size=200000, batch_size=1, is_prefill=True)
    decode_long = AttentionBatchConfig(prefill_chunk_size=0, kv_cache_size=262000, batch_size=32, is_prefill=False)
    dense_big, dense = {"num_tokens": 65536, "num_requests": 1}, {"num_tokens": 4096, "num_requests": 1}
    moe = {"num_tokens": 4096, "num_requests": 1, "activated_experts": 8, "local_pairs": 32}
    configs = [prefill_big, prefill_chunk, decode_long, dense_big, dense, moe]
    assert tb.within_budget(configs, None) == configs
    assert tb.within_budget(configs, 4096) == [prefill_chunk, decode_long, dense, moe]


def test_the_cap_applies_only_to_a_reduced_budget():
    assert tb.token_cap(None, 262144) is None
    assert tb.token_cap(262144, 262144) is None  # the default: the sweep is not capped, as before
    assert tb.token_cap(16384, 262144) == 16384
    assert tb.token_cap(300000, 262144) is None


def test_the_floor_keeps_the_traced_engines_buffers():
    from doolyprof.profiler.profiler import engine_batch_limits, engine_budget_floor
    registry = {521: "MAX_NUM_TOKS", 263: "MAX_NUM_REQS"}
    assert engine_budget_floor(registry, 32) == 521
    assert engine_budget_floor({}, 32) == 32
    assert engine_batch_limits(registry, 32, 262144) == (262144, 263)


def test_planned_shapes_follow_the_cap():
    from doolyprof.profiler import profiler
    from doolyprof.profiler.shapes import config_key
    configs = [{"num_tokens": n, "num_requests": 1} for n in (1, 512, 4096, 65536)]
    saved = profiler.raw_op_workloads
    profiler.raw_op_workloads = lambda module, **kw: (None, list(configs))
    try:
        op = types.SimpleNamespace(is_module=False, operation_name="aten::linear", module_name="Linear")
        kw = dict(max_batch_size=2, limit=65536, test_counts=1, dtype=None, workload_mode="vidur")
        assert profiler.planned_shapes(op, None, None, **kw) == {config_key(c) for c in configs}
        assert profiler.planned_shapes(op, None, None, token_cap=4096, **kw) == {config_key(c) for c in configs[:3]}
    finally:
        profiler.raw_op_workloads = saved


def test_the_largest_step_that_fits_is_found_by_bisection():
    steps = [1, 512, 4096, 16384, 30976, 40000, 65536]
    tried = []

    def fits_below(limit):
        def fits(step):
            tried.append(step)
            return step <= limit
        return fits

    assert tb.largest_fitting(steps, fits_below(31000)) == 30976
    assert tried[0] == 65536 and len(tried) <= 4, tried  # the largest first, then bisection
    tried.clear()
    assert tb.largest_fitting(steps, fits_below(10 ** 6)) == 65536 and tried == [65536]  # fits: one try
    assert tb.largest_fitting(steps, fits_below(0)) is None
    assert tb.largest_fitting([], fits_below(1)) is None
    for limit in range(0, 70000, 997):  # every limit, against a plain scan
        assert tb.largest_fitting(steps, fits_below(limit)) == max([s for s in steps if s <= limit], default=None)


def test_attention_layers_that_run_out_of_memory_lower_the_cap():
    from doolyprof.profiler import profiler

    def attn(prefill, kv=0):
        return AttentionBatchConfig(prefill_chunk_size=prefill, kv_cache_size=kv, batch_size=1, is_prefill=True)
    sweeps = {  # largest first, as module_workloads sorts them
        "GatedDeltaNet": [attn(65536), attn(40000, 100000), attn(30976, 200000), attn(30976), attn(16384),
                          attn(1, 262000)],
        "Attention": [attn(65536), attn(50000), attn(20000, 100000), attn(1024)],
        "MLP": [{"num_tokens": 65536, "num_requests": 1}]}
    tried = []

    def fits(module, callable_obj, caller, w, config):  # the Gated DeltaNet core fits up to ~31K tokens
        tried.append((module.module_name, config.num_tokens, config.kv_cache_size))
        return config.num_tokens <= 31000
    caller = types.SimpleNamespace(needs_metadata=lambda m, layer: m.module_name != "MLP",
                                   kv_cache_group_of=lambda layer: 0,
                                   fits_kv_cache=lambda c, gid: c.prefill_chunk_size + c.kv_cache_size <= 262144)
    saved = profiler.module_workloads, profiler._fits_in_memory
    profiler.module_workloads = lambda module, *a, **kw: profiler.ModuleWorkloads(
        None, sweeps[module.module_name], "layers.0." + module.module_name, True, None)
    profiler._fits_in_memory = fits
    try:
        ops = [(types.SimpleNamespace(is_module=True, module_name=n, operation_name=n), object())
               for n in ("GatedDeltaNet", "Attention", "MLP")]
        kw = dict(max_batch_size=1, limit=262144, test_counts=1, dtype=None, workload_mode="vidur",
                  log=lambda _: None)
        assert profiler.fitting_step_cap(ops, caller, token_cap=65536, **kw) == 30976
        # its largest step first; at 30976 new tokens the batch with the most KV cache is the one tried
        assert tried[0] == ("GatedDeltaNet", 65536, 0), tried
        assert ("GatedDeltaNet", 30976, 200000) in tried and ("GatedDeltaNet", 30976, 0) not in tried, tried
        # the next op is tried only up to the lowered cap (its largest such step fits: once); the MLP,
        # which vLLM's start-up pass ran, is not tried
        assert [t for t in tried if t[0] != "GatedDeltaNet"] == [("Attention", 20000, 100000)], tried
        # everything fits: one try per op, and the cap is left as it was (None: not capped)
        tried.clear()
        profiler._fits_in_memory = lambda module, c, caller, w, config: tried.append(config.num_tokens) or True
        assert profiler.fitting_step_cap(ops, caller, token_cap=None, **kw) is None and tried == [65536, 65536]
    finally:
        profiler.module_workloads, profiler._fits_in_memory = saved


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
