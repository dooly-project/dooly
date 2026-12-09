"""Opt-in timing-only theta alias for a narrowly observed raw RoPE contract.

The semantic state hash is never edited. Missing evidence falls back to it.
"""
import hashlib
import importlib.metadata
import os

from doolyprof.profiler.execution import canonical_json, enabled

POLICY = 'rope-theta-v1'


def requested():
    return os.environ.get('DOOLY_ROPE_THETA_REUSE', '0') == '1'


def source_record(module, state_hash_fn, call_args=(), call_kwargs=None):
    """Capture full and theta-free state for the exact vanilla vLLM class."""
    if not requested() or not enabled():
        return None
    cls = type(module)
    if cls.__name__ != 'RotaryEmbedding' or cls.__module__ not in (
            'vllm.model_executor.layers.rotary_embedding',
            'vllm.model_executor.layers.rotary_embedding.base'):
        return None  # Scaling/subclasses/other operators are outside the policy.
    try:
        engine = 'vllm-' + importlib.metadata.version('vllm')
        if engine != 'vllm-0.31.0':
            return None
        theta = float(module.base)
        cache = module.cos_sin_cache
        shape = list(cache.shape)
        if (theta not in (10000.0, 1000000.0) or int(module.head_size) != 128
                or int(module.rotary_dim) != 128 or not module.is_neox_style
                or shape not in ([32768, 128], [131072, 128])
                or str(cache.dtype) != 'torch.bfloat16' or not cache.is_contiguous()):
            return None
        import torch
        if cache.device.type != 'cuda' or torch.compiler.is_compiling():
            return None
        call_kwargs = call_kwargs or {}
        values = [call_args[i] if len(call_args) > i else call_kwargs.get(name)
                  for i, name in enumerate(('positions', 'query', 'key'))]
        call_inputs = None
        if all(isinstance(v, torch.Tensor) for v in values):
            call_inputs = [dict(shape=[int(n) for n in v.shape],
                                strides=[int(n) for n in v.stride()],
                                dtype=str(v.dtype), device_type=v.device.type)
                           for v in values]
        record = dict(policy=POLICY, theta=theta, engine=engine, cache_shape=shape,
                      call_inputs=call_inputs,
                      cache_dtype=str(cache.dtype), state_hash=state_hash_fn(module),
                      timing_state_hash=state_hash_fn(module, exclude_fields=('base',)))
        record['sha256'] = hashlib.sha256(canonical_json(record).encode()).hexdigest()
        return record
    except (AttributeError, TypeError, ValueError, importlib.metadata.PackageNotFoundError):
        return None


def timing_state(info, semantic_state):
    """Return a distinct timing namespace only with complete scoped evidence."""
    if info.is_module or info.is_collective_op or info.operation_name != '_C::rotary_embedding':
        return semantic_state
    record = info.theta_timing_record
    if record is None:
        if not requested() or not enabled():
            return semantic_state
        parent = info.nearest_module
        record = parent.args.get('theta_timing') if parent else None
        if record is None:
            return semantic_state
    data = dict(record)
    digest = data.pop('sha256', None)
    if digest != hashlib.sha256(canonical_json(data).encode()).hexdigest():
        raise ValueError('Invalid theta timing record')
    if (data.get('policy') != POLICY or data.get('engine') != 'vllm-0.31.0'
            or data.get('theta') not in (10000.0, 1000000.0)
            or not data.get('state_hash') or not data.get('timing_state_hash')):
        raise ValueError('Unsupported theta timing record')
    # After serialization the original parent is absent; retain its semantic
    # state in this record instead of discarding it or fabricating a new one.
    if semantic_state and semantic_state != data['state_hash']:
        raise ValueError('Theta timing record disagrees with semantic parent state')
    semantic_state = semantic_state or data['state_hash']
    tensors = [i for i in info.inputs if i.type == 'Tensor']
    if len(tensors) != 4 or any(i.type == 'TensorList' for i in info.inputs):
        return semantic_state
    pos, q, k, cache = tensors
    tokens = q.actual_shape[0] if len(q.actual_shape) == 2 else None
    if (tokens not in (1, 128, 512) or q.actual_shape != [tokens, 3584]
            or k.actual_shape != [tokens, 512] or pos.actual_shape != [tokens]
            or cache.actual_shape not in ([32768, 128], [131072, 128])
            or list(cache.actual_shape) != data.get('cache_shape')
            or data.get('cache_dtype') != 'torch.bfloat16'):
        return semantic_state
    from doolyprof.profiler.input_generator import trace_dtype_to_torch, canonical_dtype_name
    dtypes = [canonical_dtype_name(trace_dtype_to_torch(i.dtype)) for i in tensors]
    if dtypes != ['int64', 'bfloat16', 'bfloat16', 'bfloat16']:
        return semantic_state
    # Cache layout is checked at capture; exact Q/K strides must be recorded by
    # Kineto too. No theta alias is authorized from older layout-less traces.
    strides = info.execution_fingerprint.get('probe', {}).get('input_strides') if info.execution_fingerprint else None
    tensor_strides = [s for s in strides if s] if isinstance(strides, list) else None
    expected_strides = [[1], [3584, 1], [512, 1], [128, 1]]
    if tensor_strides is None:
        # Vanilla v0.31 forward_cuda passes these same three tensors to the
        # raw op. Capture their actual layout at the module entry when Kineto
        # omits strides. Shapes/dtypes below must agree with the raw probe.
        expected = [dict(shape=list(i.actual_shape), strides=stride,
                         dtype='torch.' + dtype, device_type='cuda')
                    for i, stride, dtype in zip(tensors[:3], expected_strides, dtypes)]
        if data.get('call_inputs') != expected:
            return semantic_state
    elif tensor_strides != expected_strides:
        return semantic_state
    if not info.execution_key():
        return semantic_state
    info.theta_timing_record = dict(record)
    return POLICY + ':' + data['timing_state_hash']
