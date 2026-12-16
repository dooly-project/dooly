"""Conservative fingerprints of device work attributed to one timed anchor.

No serving-engine imports. CPU wrappers and their names are deliberately absent.
Full device symbols retain precision specializations; exact probe inputs prevent
comparing kernels chosen at different trace workloads. This is an observed-path
guard, not a proof of code identity or of equal performance.
"""
import hashlib
import json
import os


DEVICE_CATEGORIES = frozenset({"kernel", "gpu_memcpy", "gpu_memset"})


def enabled():
    return os.environ.get("DOOLY_EXECUTION_FINGERPRINT", "0") == "1"


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _input_description(inp):
    # Position, not layer/argument names. Never include tensor values or addresses.
    out = {"type": inp.type, "dtype": inp.dtype,
           "shape": list(inp.actual_shape)}
    if inp.type == "Scalar":
        out["value"] = inp.scalar_value
    if inp.type == "TensorList":
        out["elements"] = [_input_description(e) for e in inp.elements or []]
    return out


def _device_description(event):
    kind = event.args.get("execution_kind", event.cat)
    out = {"kind": kind, "name": event.name}
    if kind in ("gpu_memcpy", "gpu_memset"):
        for key in ("bytes", "Bytes"):
            if key in event.args:
                out["bytes"] = event.args[key]
                break
    return out


def describe_execution(anchor, probe):
    """Follow CPU/device parent links, never GPU/CPU timestamp overlap.

    Device streams are compared as a multiset of ordered event sequences:
    arbitrary stream IDs and inter-stream scheduling are not identities. Event
    multiplicity and per-stream order ARE retained. CPU names, timings, launch
    geometry and raw correlation IDs are not hashed. The existing parser must
    have attributed the work; do not silently fall back to an empty fingerprint.
    """
    if anchor is None:
        raise ValueError("Execution fingerprint needs an attributed trace anchor")
    streams = {}
    seen = set()
    stack = [anchor]
    while stack:
        event = stack.pop()
        if id(event) in seen:
            raise ValueError("Repeated/cyclic event in execution hierarchy")
        seen.add(id(event))
        kind = event.args.get("execution_kind", event.cat)
        if kind in DEVICE_CATEGORIES:
            if event.parent is None:
                raise ValueError("Unattributed device event in execution hierarchy")
            stream = (event.pid, event.args.get("device"),
                      event.args.get("stream", event.tid))
            streams.setdefault(stream, []).append(event)
        for child in event.children.values():
            if child.parent is not event:
                raise ValueError("Inconsistent event parent link")
            stack.append(child)
    if not streams:
        raise ValueError("No attributed device events; strict execution reuse is unavailable")
    sequences = [
        [_device_description(e) for e in sorted(events, key=lambda e: e.ts)]
        for events in streams.values()
    ]
    sequences.sort(key=canonical_json)
    record = {"schema_version": 1, "probe": probe, "streams": sequences}
    record["sha256"] = hashlib.sha256(canonical_json(record).encode()).hexdigest()
    return record


def for_module(info):
    anchor = info.anchor
    # Compile anchors are profiled by replaying the containing MODULE, not
    # merely the compiled subrange. Include its siblings, including copies.
    if (info.is_module and info.hierarchy and info.hierarchy.is_compile
            and info.hierarchy.nearest_module is not None):
        anchor = info.hierarchy.nearest_module
    probe = {"inputs": [_input_description(inp) for inp in info.inputs]}
    if anchor is not None:
        # Only use explicitly recorded input layout, never pointers/strides
        # guessed from dimensions. Older traces do not contain this field.
        if "Input Strides" in anchor.args:
            probe["input_strides"] = anchor.args["Input Strides"]
    return describe_execution(anchor, probe)


def from_chrome_trace(trace, marker, probe):
    """Offline validator for one warmed user-annotation probe in a Kineto trace.

    CPU containment is local to (pid, tid); asynchronous device attribution uses
    External id, or runtime correlation when External id is absent. Ambiguous
    launch attribution fails rather than matching a GPU event by wall-clock time.
    Used by the regression matrix without loading vLLM or a GPU.
    """
    from doolyprof.profiler.parser import Event

    raw = trace.get("traceEvents", [])
    markers = [e for e in raw if e.get("cat") == "user_annotation"
               and e.get("name") == marker and "dur" in e]
    if len(markers) != 1:
        raise ValueError(f"Expected one {marker!r} marker, found {len(markers)}")
    scope = markers[0]
    anchor = Event(cat="module", name=marker, ts=scope["ts"], dur=scope["dur"],
                   ev_idx=None, external_id=None, python_id=None,
                   python_parent_id=None, pid=scope.get("pid"), tid=scope.get("tid"))
    inside = [e for e in raw if e.get("cat") == "cpu_op" and "dur" in e
              and (e.get("pid"), e.get("tid")) == (anchor.pid, anchor.tid)
              and anchor.ts <= e.get("ts", -1)
              and e["ts"] + e["dur"] <= anchor.end_ts]
    launches = {}
    for i, e in enumerate(inside):
        args = dict(e.get("args", {}))
        node = Event(cat="cpu_op", name=e["name"], ts=e["ts"], dur=e["dur"],
                     ev_idx=i, external_id=args.get("External id"), python_id=None,
                     python_parent_id=None, args=args, pid=anchor.pid, tid=anchor.tid)
        node.parent = anchor
        anchor.children[i] = node
        if node.external_id is not None:
            launches.setdefault(node.external_id, []).append(node)
    runtimes = {}
    for e in raw:
        if e.get("cat") in ("cuda_runtime", "cuda_driver"):
            args = e.get("args", {})
            if args.get("correlation") is not None and args.get("External id") in launches:
                runtimes.setdefault(args["correlation"], set()).add(args["External id"])
    device_count = 0
    for e in raw:
        kind = e.get("cat")
        if kind not in DEVICE_CATEGORIES:
            continue
        args = dict(e.get("args", {}))
        external = args.get("External id")
        if external is None:
            candidates = runtimes.get(args.get("correlation"), set())
            if len(candidates) > 1:
                raise ValueError("Ambiguous device correlation")
            external = next(iter(candidates), None)
        candidates = launches.get(external, [])
        if not candidates:
            continue  # Work belonging to another CPU scope, not this probe.
        if len(candidates) != 1:
            raise ValueError("Ambiguous External id in probe")
        parent = candidates[0]
        args["execution_kind"] = kind
        node = Event(cat="kernel", name=e["name"], ts=e.get("ts", 0),
                     dur=e.get("dur", 0), ev_idx=None, external_id=external,
                     python_id=None, python_parent_id=None, args=args,
                     pid=e.get("pid"), tid=e.get("tid"))
        node.parent = parent
        parent.children[device_count] = node
        device_count += 1
    return describe_execution(anchor, probe)
