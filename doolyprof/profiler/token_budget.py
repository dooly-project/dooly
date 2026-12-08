"""The token budget of a profiling engine: the max_num_batched_tokens it is started with.

The profiler assumes no prefill chunk size, so it starts its engine with a budget of
max_model_len (profiler.engine_batch_limits). vLLM's start-up runs one forward pass of the whole
budget to size the KV cache, so for long contexts (a 262144-token Qwen3.8-27B on one A100) that
pass alone can need more memory than the GPU has, before anything is profiled. Then the engine
is started again, in a fresh process, with half the budget, and so on down to a floor (the traced
engine's own budget and the sweep's batch size): the largest budget vLLM itself accepts on this
GPU and TP. A step with more new tokens than that budget is not planned or measured, since no
deployment there runs one; KV-cache sizes still go up to max_model_len. A budget given on the
command line is used as it is, without halving.

Two limits meet here: the start-up pass of the budget's tokens must fit, and what is left after it
must hold the KV cache of one max_model_len sequence (vLLM refuses to start otherwise). When the
second one is what stops a budget, a larger gpu_memory_cap keeps a larger budget.

The start-up pass does not run the core of attention-style layers (they find no metadata and
return), so an engine that starts with a budget can still run out of memory in their largest
steps. profiler.fitting_step_cap runs each such op once at its largest step in the engine and,
when that does not fit, lowers the cap on a step's new tokens to the largest step that does
(largest_fitting); the cap then drops steps as a reduced budget does.
"""
from typing import Any, Callable, Iterable, List, Optional, Tuple


def is_memory_failure(exc: BaseException) -> bool:
    """Whether an engine failed to start for lack of memory: a CUDA out-of-memory error, or an
    error saying memory is short (vLLM's "No available memory for the cache blocks", "... larger
    than the available KV cache memory ..."), anywhere in the exception's chain."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if type(exc).__name__ == "OutOfMemoryError" or "memory" in str(exc).lower():
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def next_budget(budget: int, floor: int) -> Optional[int]:
    """Half of ``budget``, not below ``floor``; None once ``budget`` is at the floor."""
    budget, floor = int(budget), max(1, int(floor))
    if budget <= floor:
        return None
    return max(floor, budget // 2)


def find_budget(attempt: Callable[[int], Tuple[bool, Any]], budget: int, floor: int, strict: bool = False,
                log: Callable[[str], None] = print) -> Tuple[int, Any]:
    """(budget, result) of the first budget ``attempt`` starts with: ``attempt(budget)`` returns
    (True, result), or (False, error text) when the engine did not start for lack of memory (any
    other failure raises, and is not retried). Halves the budget after each memory failure, down
    to ``floor``; ``strict`` tries ``budget`` only. Raises RuntimeError when nothing started."""
    first = None
    while True:
        ok, value = attempt(budget)
        if ok:
            return budget, value
        first = first or value
        smaller = None if strict else next_budget(budget, floor)
        if smaller is None:
            how = "the given budget" if strict else f"any budget down to {budget}"
            raise RuntimeError(f"the engine did not start for lack of memory with max_num_batched_tokens at {how} "
                               f"(a larger --tp, a smaller --max-seq-len or --gpu-memory-cap may help): {first}")
        log(f"[BUDGET] the engine did not start for lack of memory with max_num_batched_tokens={budget} "
            f"({_first_line(value)}); trying {smaller}")
        budget = smaller


def largest_fitting(steps: List[int], fits: Callable[[int], bool]) -> Optional[int]:
    """The largest of ``steps`` (ascending) for which ``fits(step)`` holds: the largest is tried
    first, and when it does not fit, the rest by bisection, on the premise that a step fits when a
    larger one does (a step's memory grows with its tokens). None when not even the smallest
    fits."""
    if not steps:
        return None
    if fits(steps[-1]):
        return steps[-1]
    lo, hi = -1, len(steps) - 1  # steps[hi] does not fit; steps[lo] does (-1: none found yet)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if fits(steps[mid]):
            lo = mid
        else:
            hi = mid
    return steps[lo] if lo >= 0 else None


def _first_line(text, limit=300) -> str:
    line = str(text).strip().splitlines()[0] if str(text).strip() else ""
    return line if len(line) <= limit else line[:limit] + "..."


def step_tokens(config) -> int:
    """The new tokens one step of a sweep entry runs (its num_tokens)."""
    from doolyprof.profiler.shapes import workload_params
    return int(workload_params(config).get("num_tokens") or 0)


def within_budget(configs: Iterable[Any], cap: Optional[int]) -> List[Any]:
    """The sweep entries whose step runs at most ``cap`` new tokens (None: all of them)."""
    configs = list(configs)
    if cap is None:
        return configs
    return [c for c in configs if step_tokens(c) <= cap]


def token_cap(budget: Optional[int], default: int) -> Optional[int]:
    """The cap on a step's new tokens: the budget when it is below the default one (reduced, or
    a smaller one given), else None (the sweep is not capped, as before)."""
    return int(budget) if budget is not None and int(budget) < int(default) else None
