"""A gate that holds a CUDA stream until the CPU has queued the calls to be timed.

A call timed with CUDA events around it is measured on the GPU from the start event to the end event.
When the CPU queues the call's kernels more slowly than the GPU runs them, the GPU waits for the CPU in
between, and the measurement is the CPU's queuing speed rather than the GPU's. Timing with background
GPU work first, so that the CPU can queue ahead while the GPU is busy, works only while that work lasts
longer than queuing all the calls takes; a fixed amount of it (three 4096x4096 float32 matmuls, about
8 ms on an H100) is too short for a module that takes about 1 ms of CPU per call (vLLM 0.33's Qwen3.5
GatedDeltaNet prefill), and how long it lasts differs from GPU to GPU.

The gate makes the GPU wait for the CPU instead of guessing how long the CPU needs: one GPU thread spins
on a flag in GPU memory; the calls are queued behind it; then the flag is set from a second stream, which
the gate does not hold, and the GPU runs the calls back to back. The gate gives up after a timeout, so a
call that makes the CPU wait for the GPU (a synchronization, which would otherwise wait for the gate
forever) cannot hang the profiler; timed_out() says whether it gave up.

Every kernel a call behind the gate launches must have run once already (warm-up): CUDA loads a kernel's
module the first time the kernel runs, and loading can wait for the GPU, which the gate holds. The gate's
own kernel and its release are run once when the gate is made.
"""
import torch

_KERNEL = None


def _kernel():
    """The spinning kernel, compiled (Triton) on first use."""
    global _KERNEL
    if _KERNEL is None:
        import triton
        import triton.language as tl

        @triton.jit
        def gate_kernel(flag_ptr, spins_ptr, max_spins):
            spins = 0
            go = tl.load(flag_ptr, volatile=True)
            while (go == 0) & (spins < max_spins):
                go = tl.load(flag_ptr, volatile=True)
                spins += 1
            tl.store(spins_ptr, spins)

        _KERNEL = gate_kernel
    return _KERNEL


class StreamGate:
    """hold() holds the current stream: what is queued on it afterwards waits until release() (or the
    timeout). After the stream has run (e.g. torch.cuda.synchronize()), timed_out() says whether the
    gate gave up waiting."""

    def __init__(self, timeout_s=2.0):
        self.timeout_s = timeout_s
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.flag = torch.zeros(1, dtype=torch.int32, device=self.device)
        self.spins = torch.zeros(1, dtype=torch.int32, device=self.device)
        self.side = torch.cuda.Stream(device=self.device)
        self._reset = torch.cuda.Event()
        # load the gate's kernel and its release now: both run once with the flag already set
        self.flag.fill_(1)
        _kernel()[(1,)](self.flag, self.spins, 1)
        with torch.cuda.stream(self.side):
            self.flag.fill_(1)
        torch.cuda.synchronize(self.device)
        self.max_spins = self._spins_for(timeout_s)

    def _spins_for(self, timeout_s, probe=1 << 16):
        """How many spins take timeout_s on this GPU: a gate nobody releases is timed for `probe` spins."""
        self.flag.zero_()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        _kernel()[(1,)](self.flag, self.spins, probe)
        end.record()
        torch.cuda.synchronize(self.device)
        ms = max(start.elapsed_time(end), 1e-3)
        return int(min(2 ** 31 - 1, max(probe, probe * timeout_s * 1e3 / ms)))

    def hold(self):
        stream = torch.cuda.current_stream(self.device)
        self.flag.zero_()
        self.spins.zero_()
        self._reset.record(stream)  # release() must not set the flag before it is reset
        _kernel()[(1,)](self.flag, self.spins, self.max_spins)

    def release(self):
        self.side.wait_event(self._reset)
        with torch.cuda.stream(self.side):
            self.flag.fill_(1)

    def timed_out(self):
        return int(self.spins.item()) >= self.max_spins
