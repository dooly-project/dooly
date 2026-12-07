"""Shapes of measurements, for reusing results shape by shape.

A result row is one operation (its signature) measured at one batch configuration on one GPU
and engine: the shape key below, the same columns the result writer
(Profiler.write_to_results_db) matches an existing row on. A run measures only the shapes of its
sweep that the database does not have yet for its GPU and engine, so a larger sweep after a
smaller one measures just the new shapes, and models sharing an operation measure each of its
shapes once (assign_shapes).

The tensor-parallel degree is not part of the key: an operation's signature holds the per-rank
shapes and the layer's own configuration (heads and KV heads per rank, the MoE layout, backend,
dtype), so the same signature at another degree does the same work on its GPU, and one
measurement per batch shape serves every degree (export and import already work this way). The
degree of the run that measured a row is recorded with it (num_tensor_parallel_workers).
"""
import sqlite3
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

# The batch-configuration columns of a result row, in key order (device and engine are the
# database query's own filter).
KEY_FIELDS = ("num_tokens", "num_requests", "is_context", "is_prefill", "kv_cache_size",
              "prefill_chunk_size", "activated_experts", "local_pairs")

ShapeKey = Tuple[Any, ...]


def workload_params(config) -> Dict[str, Any]:
    """The parameters a sweep entry stores with its result, without building its tensors: what
    InputGenerator._create_tensor_inputs_from_params returns for it, plus the MoE grid's
    activated_experts and local_pairs that the profiler threads in."""
    if hasattr(config, "batch_size") and hasattr(config, "kv_cache_size"):  # AttentionBatchConfig
        return {"num_tokens": config.num_tokens, "num_requests": config.batch_size,
                "is_prefill": config.is_prefill, "prefill_chunk_size": config.prefill_chunk_size,
                "kv_cache_size": config.kv_cache_size}
    if isinstance(config, list):  # legacy List[int]: num_tokens first, one entry per request
        return {"num_tokens": config[0] if config else 1, "num_requests": len(config)}
    params = {"num_tokens": config.get("num_tokens", 1), "num_requests": config.get("num_requests", 1)}
    for extra in ("activated_experts", "local_pairs"):
        if config.get(extra) is not None:
            params[extra] = config[extra]
    return params


def _norm(v):
    """SQLite stores booleans as 0/1: compare them as ints."""
    return int(v) if isinstance(v, bool) else v


def shape_key(params: Dict[str, Any]) -> ShapeKey:
    """The shape key of a result with these workload parameters, as the result writer derives it
    (is_context: the three context fields are all set)."""
    is_prefill = params.get("is_prefill")
    kv_cache_size = params.get("kv_cache_size")
    prefill_chunk_size = params.get("prefill_chunk_size")
    is_context = is_prefill is not None and kv_cache_size is not None and prefill_chunk_size is not None
    return tuple(_norm(v) for v in (
        params.get("num_tokens"), params.get("num_requests"), is_context, is_prefill, kv_cache_size,
        prefill_chunk_size, params.get("activated_experts"), params.get("local_pairs")))


def config_key(config) -> ShapeKey:
    return shape_key(workload_params(config))


def existing_shapes(db_path: Optional[str], device: Optional[str], engine: Optional[str]) -> Dict[str, Set[ShapeKey]]:
    """{signature_hash: shape keys} of the results the database holds for this device and engine
    (rows of other devices or engines, and rows from before devices were recorded, are not
    reused). Empty when there is no database or no results table yet."""
    out: Dict[str, Set[ShapeKey]] = {}
    if not db_path:
        return out
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=600)
    except sqlite3.OperationalError:
        return out  # no database yet
    try:
        rows = conn.execute(f"SELECT signature_hash, {', '.join(KEY_FIELDS)} FROM results "
                            "WHERE device = ? AND engine = ?", (device, engine))
        for row in rows:
            out.setdefault(row[0], set()).add(tuple(_norm(v) for v in row[1:]))
    except sqlite3.OperationalError:
        pass  # no results table, or one from before devices were recorded
    finally:
        conn.close()
    return out


def assign_shapes(needs: Sequence[Tuple[Any, Optional[FrozenSet[ShapeKey]]]],
                  existing: Iterable[ShapeKey] = ()) -> List[Optional[FrozenSet[ShapeKey]]]:
    """Which shapes of one operation each of its users measures.

    ``needs`` holds one entry per user of the operation (a model, or a run), in the order the
    users were given: (user, the shapes its sweep needs). The shapes still missing are the union
    of the needs minus ``existing``; the user that needs the most of them measures every missing
    shape it needs, the user needing the most of the rest takes those, and so on (ties: the
    earlier user). Returns, per entry, the shapes that user measures (an empty set: none).

    A user whose needs are unknown (None: its shapes could not be planned) measures the operation
    as before shape-aware reuse: the whole sweep (None) when no other user measures anything of
    it and the database has none of it, else nothing.
    """
    existing = set(existing)
    known = [(i, set(n)) for i, (_, n) in enumerate(needs) if n is not None]
    remaining = set().union(*(n for _, n in known)) - existing if known else set()
    out: List[Optional[FrozenSet[ShapeKey]]] = [frozenset() for _ in needs]
    while remaining:
        i, need = max(known, key=lambda e: (len(e[1] & remaining), -e[0]))
        take = need & remaining
        if not take:
            break
        out[i] = frozenset(take)
        remaining -= take
    unknown = [i for i, (_, n) in enumerate(needs) if n is None]
    if unknown and not existing and not any(out[i] for i, _ in known):
        out[unknown[0]] = None
    return out
