# Attention timing versus actual Qwen inference

Production-grid validation used actual Qwen2.5-0.5B-Instruct weights, BF16, TP=1 and graph-enabled in-process vLLM 0.31.0. FlashAttention 2 ran on GPU 0; FlashInfer ran on GPU 1. Each case completed nine request streams with three real repetitions and four practice-generation cases with three real repetitions.

| Backend | Practice error: current | Practice error: graph | Stream end-to-end error: current | Stream end-to-end error: graph |
|---|---:|---:|---:|---:|
| FLASH_ATTN | 7.5% | 11.3% | 24.3% | 29.6% |
| FLASHINFER | 22.0% | 24.5% | 39.6% | 42.9% |

Practice errors are the median across four cases of the paired-repeat absolute relative error. Stream errors are the median across nine streams of the error against the median actual run. These summarize this model and serving configuration; they are not confidence intervals or universal accuracy guarantees.

Current busy-based predictions were closer for all four practice cases and all nine stream end-to-end metrics on both backends. The comparison does not establish that busy measures individual Attention kernels more accurately. Both predictors generally underpredict actual execution, and the larger busy estimates can compensate for costs missing elsewhere in the simulator.

Both arms share unchanged non-Attention timings, 24 identical non-Attention cache files, zero modeled CPU overhead and the same explicit correction that supplies request count to request-shaped logits/Sampler predictors. Actual elapsed times include real host overhead. Only Attention timing rows and Attention prediction models differ. This is a controlled comparison with a shared input correction, not an unmodified stock DoolySim prediction.

Scope: single small dense model, one GPU per job, no HTTP server, TP/EP communication, quantized serving or MoE serving. Production timing is unchanged.

The two production-grid backend cases passed individually. Their parent collection was not an all-four-case pass: the opposite-GPU cases were refused by the idle-GPU guard while a separate compact-grid cross-check occupied the GPUs. Those refusals are resource scheduling failures, not measurement correctness failures.
