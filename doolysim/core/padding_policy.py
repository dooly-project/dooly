"""CPU-only execution-size resolution for the audited vLLM 0.17.1 deployment.

Policies belong to operation usages, not timing signatures. No timings are fit.
"""
from bisect import bisect_left
from dataclasses import dataclass

@dataclass(frozen=True)
class PaddingPolicy:
    capture_sizes: tuple
    operation_keys: tuple
    enabled: bool = True

    def __post_init__(self):
        sizes = tuple(sorted(set(self.capture_sizes)))
        if any(type(n) is not int or n <= 0 for n in sizes):
            raise ValueError('Capture sizes must be positive integers')
        object.__setattr__(self, 'capture_sizes', sizes)
        if not self.operation_keys or len(set(self.operation_keys)) != len(self.operation_keys):
            raise ValueError('Explicit verified operation keys required')

    def resolve(self, scheduled_tokens, *, eligible=True):
        if type(scheduled_tokens) is not int or scheduled_tokens <= 0:
            raise ValueError('Scheduled tokens must be a positive integer')
        if not self.enabled or not eligible:
            return scheduled_tokens
        i = bisect_left(self.capture_sizes, scheduled_tokens)
        return self.capture_sizes[i] if i < len(self.capture_sizes) else scheduled_tokens

    def execution_rows(self, scheduled_tokens, *, eligible=True):
        rows = self.resolve(scheduled_tokens, eligible=eligible)
        return {key: rows for key in self.operation_keys}

class PaddingAwarePredictor:
    """Opt-in facade over the preserved execution_rows predictor API.

    The caller supplies graph eligibility from its execution dispatcher. This
    version supports the audited no-speculation, no-LoRA test deployment only.
    """
    def __init__(self, predictor, policy):
        self.predictor, self.policy = predictor, policy
        available = {f'{op}_{sig[:8]}' for op, sig in predictor.model_operations}
        if not set(policy.operation_keys) <= available:
            raise ValueError('Verified operations do not match deployment inventory')

    def estimate_step_latency(self, sched_output, step_id=-1, *, eligible=True):
        n = int(sched_output.total_num_scheduled_tokens)
        if n == 0:
            return self.predictor.estimate_step_latency(sched_output, step_id)
        return self.predictor.estimate_step_latency(
            sched_output, step_id,
            execution_rows=self.policy.execution_rows(n, eligible=eligible))
