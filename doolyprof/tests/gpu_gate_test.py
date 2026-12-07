"""The stream gate (doolyprof/profiler/gpu_gate.py) and the timing that uses it (Profiler._profile_gated).

A call whose CPU side takes longer than its GPU side must still be timed at the GPU's speed, however
long the CPU takes; a call that makes the CPU wait for the GPU must not hang the profiler.

Runs directly: ``python doolyprof/tests/gpu_gate_test.py``. Needs a CUDA GPU (says SKIP otherwise).
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

import torch  # noqa: E402


def _events():
    return torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)


def test_the_gate_holds_the_stream_until_released():
    from doolyprof.profiler.gpu_gate import StreamGate
    gate = StreamGate()
    before, after = _events()
    before.record()
    gate.hold()
    after.record()
    time.sleep(0.05)
    gate.release()
    torch.cuda.synchronize()
    assert before.elapsed_time(after) >= 40, before.elapsed_time(after)
    assert not gate.timed_out()


def test_the_gate_gives_up_after_its_timeout():
    from doolyprof.profiler.gpu_gate import StreamGate
    gate = StreamGate(timeout_s=0.2)
    t0 = time.perf_counter()
    gate.hold()
    torch.cuda.synchronize()
    took = time.perf_counter() - t0
    assert gate.timed_out()
    assert 0.05 < took < 2.0, took


def _profiler():
    from doolyprof.profiler.profiler import Profiler
    return Profiler.__new__(Profiler)  # only the timing methods are used


def test_calls_slower_to_queue_than_to_run_are_timed_at_the_gpus_speed():
    x = torch.ones(1024, device="cuda")

    def call():  # 2 ms on the CPU, one tiny kernel on the GPU
        time.sleep(0.002)
        x.mul_(1.0)

    p = _profiler()
    gated = p._profile_gated(call, warmup_runs=3, profile_runs=20)
    assert len(gated) == 20 and max(gated) < 0.5, gated            # GPU time, not 2 ms
    plain = p._profile_standard(call, warmup_runs=1, profile_runs=5)
    assert min(plain) > 1.5, plain                                   # the same call timed eagerly: CPU time


def test_a_call_that_waits_for_the_gpu_falls_back_instead_of_hanging():
    from doolyprof.profiler.gpu_gate import StreamGate
    x = torch.ones(1024, device="cuda")

    def call():
        x.mul_(1.0)
        torch.cuda.synchronize()  # the CPU waits for the GPU

    p = _profiler()
    p._gate = StreamGate(timeout_s=0.2)
    t0 = time.perf_counter()
    timings = p._profile_gated(call, warmup_runs=1, profile_runs=5)
    assert len(timings) == 5 and time.perf_counter() - t0 < 5


if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("SKIP gpu_gate: needs a CUDA GPU")
        sys.exit(0)
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
