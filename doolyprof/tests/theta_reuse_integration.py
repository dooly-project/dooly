"""Native RoPE measurement/reuse gate, independent of full-model startup.

Real vLLM cache construction, attributed GPU probes, production comparator and
native profiler/database writes. Test-only fixed workload and copy injection.
Does not claim full-model reconstruction or timing equivalence.
"""
import argparse
import base64
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import traceback
import types
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from doolyprof.tests.native_execution_integration import snapshot, transition, profile_fixed_raw_ops


def probe(theta, capacity, tokens, copied, folder):
    import torch
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding
    from doolyprof.profiler.theta_reuse import source_record
    from doolyprof.tracer.hooks import _extract_module_state_hash
    from doolyprof.profiler.parser import HierarchicalTraceParser, OperationHierarchy
    from doolyprof.profiler.finput import ProfileInput
    from doolyprof.profiler.module import ModuleInfo
    from doolyprof.profiler.taint import DimensionType as D
    with set_current_vllm_config(VllmConfig()):
        rope = RotaryEmbedding(head_size=128, rotary_dim=128, max_position_embeddings=capacity,
                               base=theta, is_neox_style=True, dtype=torch.bfloat16).to('cuda')
    pos = torch.arange(17, 17 + tokens, device='cuda', dtype=torch.int64)
    q0 = torch.randn(tokens, 3584, device='cuda', dtype=torch.bfloat16)
    k0 = torch.randn(tokens, 512, device='cuda', dtype=torch.bfloat16)
    q, k = q0.clone(), k0.clone()
    rec = source_record(rope, _extract_module_state_hash, (pos, q, k))
    if rec is None:
        raise RuntimeError('Actual vLLM RotaryEmbedding is outside the theta policy scope')
    encoded = base64.urlsafe_b64encode(json.dumps(rec).encode()).decode()
    marker = f'MODULE: RotaryEmbedding IN:[] DTYPES:[] TIMING:{encoded} STATE:{rec["state_hash"]}'
    cache = rope.cos_sin_cache
    def call():
        selected_cache = cache.clone() if copied else cache
        torch.ops._C.rotary_embedding(pos, q, k, 128, selected_cache, True)
    records = []
    for repeat in range(2):
        q.copy_(q0); k.copy_(k0)
        for _ in range(10):
            call()
        q.copy_(q0); k.copy_(k0)
        torch.ops._C.rotary_embedding(pos, q, k, 128, cache, True)
        expected_q, expected_k = q.clone(), k.clone()
        q.copy_(q0); k.copy_(k0)
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA], record_shapes=True) as prof:
            with torch.profiler.record_function(marker):
                call()
            torch.cuda.synchronize()
        torch.testing.assert_close(q, expected_q)
        torch.testing.assert_close(k, expected_k)
        path = folder / f'probe-{repeat}.json'
        prof.export_chrome_trace(str(path))
        parser = HierarchicalTraceParser(events=json.loads(path.read_text())['traceEvents'])
        parser.parse_from_events()
        parents = [m for m in parser.modules if m.name == 'RotaryEmbedding']
        if len(parents) != 1:
            raise AssertionError('Missing or ambiguous RoPE probe anchor')
        parent = parents[0]
        def tensor(t):
            return ProfileInput('Tensor', str(t.dtype), [D.MODEL_CONFIG]*t.ndim, list(t.shape))
        inputs = [tensor(pos), tensor(q), tensor(k), ProfileInput('Scalar', '', [], [], '128'),
                  tensor(cache), ProfileInput('Scalar', '', [], [], 'True')]
        # The test profiles a controlled raw callable whose boundary includes
        # the injected cache clone. Both probe and measurement use that wrapper.
        info = ModuleInfo('rotary_embedding', '_C::rotary_embedding', inputs, dtype='bfloat16',
                          count=1, hierarchy=OperationHierarchy(parent, parent, parent))
        from doolyprof.profiler.module import ModuleComparator
        sig = ModuleComparator()._module_signature(info)
        if not str(sig[2]).startswith('rope-theta-v1:'):
            raise AssertionError('Theta alias did not activate; do not count fallback as reuse validation')
        records.append((info, sig))
    if records[0][1] != records[1][1]:
        raise AssertionError('Repeated RoPE execution fingerprints are unstable')
    return records[0][0], rec


def run(a, root):
    import torch
    import vllm._custom_ops
    from doolyprof.profiler.module import ModuleComparator
    from doolyprof.profiler.profiler import Profiler
    from doolyprof.profiler.input_generator import InputGenerator
    from doolyprof.profiler.utils.gpu_memory import free_gpus
    availability = free_gpus()
    if availability is None or a.gpu not in availability[0]:
        raise RuntimeError(f'Need an idle physical GPU: {availability}')
    dbpath = root / 'theta-native.db'
    checks = []
    for cap in (32768, 131072):
        for tokens in (1, 128, 512):
            baseline_hash = None
            baseline_state = None
            for label, theta, copied, should_measure in (
                ('baseline', 10000.0, False, True), ('theta-change', 1000000.0, False, False),
                ('copy', 1000000.0, True, True), ('copy-repeat', 1000000.0, True, False),
                ('restored', 10000.0, False, False)):
                folder = root / f'cap{cap}-t{tokens}-{label}'
                folder.mkdir()
                info, rec = probe(theta, cap, tokens, copied, folder)
                profiler = Profiler(output_path=str(folder / 'profile.csv'), db_path=str(dbpath),
                    workload_mode='vidur', attention_backend='FLASH_ATTN', flash_attn_version=2,
                    max_batch_size=1, max_seq_len=tokens, test_counts=1, dtype=torch.bfloat16,
                    world_config={'tp': 1, 'pp': 1, 'dp': 1, 'ep': 1}, gpu='0')
                before = snapshot(dbpath)
                cmp = ModuleComparator()
                scheduled, all_ops = cmp.prune_overlaps([[(info, None)]], ['theta-native'], str(dbpath),
                                                       device=profiler.device, engine=profiler.engine)
                sig_hash = all_ops['theta-native'][0][2]
                if label == 'baseline':
                    baseline_hash, baseline_state = sig_hash, rec['state_hash']
                elif label == 'theta-change':
                    if baseline_state == rec['state_hash'] or sig_hash != baseline_hash:
                        raise AssertionError('Theta change must preserve timing identity but change full state')
                elif label == 'restored' and sig_hash != baseline_hash:
                    raise AssertionError('Original theta did not restore timing identity')
                selected = scheduled['theta-native']
                if bool(selected) != should_measure:
                    raise AssertionError(f'{label}: wrong native profiling decision')
                model = types.SimpleNamespace(name='theta-native', model_family='rotary-test',
                    to_profile=[m for m, *_ in selected], to_profile_resolved=selected,
                    all_resolved_ops=all_ops['theta-native'], collective_ops=[],
                    get_max_model_len=lambda: tokens)
                original = profiler._profile_single_raw_op
                entries = []
                def profile_raw(module, model, callable_obj, *args, **kwargs):
                    entries.append(module.operation_name)
                    if copied:
                        real = callable_obj
                        def callable_obj(pos, q, k, head, cache, neox):
                            return real(pos, q, k, head, cache.clone(), neox)
                    return original(module, model, callable_obj, *args, **kwargs)
                profiler._profile_single_raw_op = profile_raw
                # Restrict this test to the exact validated workload, using the
                # production tensor generator/timer/writers after selection.
                with patch.object(InputGenerator, 'prepare_inputs', return_value=[dict(num_tokens=tokens, num_requests=1)]):
                    profile_fixed_raw_ops(profiler, model)
                after = snapshot(dbpath)
                added = transition(before, after, {sig_hash} if should_measure else set())
                if len(entries) != int(should_measure):
                    raise AssertionError('Native timing entry count disagrees with scheduling')
                checks.append(dict(capacity=cap, tokens=tokens, stage=label, passed=True,
                                   signature_hash=sig_hash, semantic_state=rec['state_hash'], new_rows=added))
                (root / 'report.json').write_text(json.dumps(dict(passed=False, checks=checks), indent=2))
    (root / 'report.json').write_text(json.dumps(dict(passed=True, checks=checks,
        scope='30 fixed-workload stages: actual vanilla vLLM RoPE source metadata, attributed probes, '
              'comparator, native raw-op measurement and DB reuse. Controlled synthetic model descriptor; '
              'test-local raw-op execution; no production subprocess orchestration, full-model '
              'tracing/resolution, module replay, export or simulator validation.'), indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES=str(a.gpu), DOOLY_EXECUTION_FINGERPRINT='1', DOOLY_ROPE_THETA_REUSE='1')
    root = (a.out or Path.home() / ('dooly-theta-reuse-' + datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S'))).resolve()
    root.mkdir(parents=True, exist_ok=False)
    try:
        with (root / 'native.log').open('w', buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
            run(a, root)
    except Exception:
        (root / 'error.txt').write_text(traceback.format_exc())
        print(f'FAIL: {root / "error.txt"}; log: {root / "native.log"}')
        raise SystemExit(1)
    print(f'PASS: 30 native theta/copy stages. Report: {root / "report.json"}')


if __name__ == '__main__':
    main()
