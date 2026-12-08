<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/dooly-project/dooly/main/assets/logos/dooly-logo-dark.png">
    <img alt="Dooly" src="https://raw.githubusercontent.com/dooly-project/dooly/main/assets/logos/dooly-logo-light.png" width=55%>
  </picture>
</p>

<h3 align="center">
Configuration-Agnostic, Redundancy-Aware Profiling for LLM Inference Simulation
</h3>

<p align="center">
| <a href="https://dooly-project.github.io"><b>Website</b></a> | <a href="https://arxiv.org/abs/2605.07985"><b>Paper</b></a> | <a href="https://huggingface.co/datasets/dooly-project/DoolyDB"><b>DoolyDB</b></a> |
</p>

Simulating LLM serving needs the latency of every GPU operation a deployment runs. For any
deployment configuration (GPU, attention backend, model, parallelism, data types), Dooly
**finds the set of operations it calls by itself**, and **measures each distinct operation only
once**: operations already measured on the same GPU and engine, by another model, another run or
anyone contributing to [DoolyDB](https://huggingface.co/datasets/dooly-project/DoolyDB), are
reused instead of timed again.

- **DoolyProf** ([`doolyprof/`](doolyprof/README.md)) traces a model served by vLLM, finds its
  operations and how their shapes scale with the batch, and times each one into a database.
- **DoolySim** ([`doolysim/`](doolysim/README.md)) predicts serving performance (latency,
  throughput, TTFT, TPOT) from that database: it runs vLLM's own scheduler on the CPU and
  replaces GPU computation with latency models trained on the measurements.
- **DoolyDB** ([on Hugging Face](https://huggingface.co/datasets/dooly-project/DoolyDB)) is the
  shared collection of DoolyProf measurements, which anyone can import and add to.

The paper: [Dooly: Configuration-Agnostic, Redundancy-Aware Profiling for LLM Inference
Simulation](https://arxiv.org/abs/2605.07985) (NeurIPS 2026).


## Quick start

**Profile a model with Docker** (Linux, an NVIDIA GPU with driver 580 or newer, Docker with the
NVIDIA Container Toolkit, and a Hugging Face token in a file:
[details](docker/README.md#what-you-need)):

```bash
git clone https://github.com/dooly-project/dooly.git && cd dooly
docker pull jhkjames1110/doolyprof
export HF_TOKEN_FILE=~/.hf-token.txt
docker/dooly-docker.sh download Qwen/Qwen3-0.6B                           # config and tokenizer, no weights
docker/dooly-docker.sh run --model Qwen/Qwen3-0.6B --out /out/qwen3-0.6b   # ~3 min; ./dooly-out/qwen3-0.6b/profile.db
```

**Profile natively**, after the [installation](#installation) below:

```bash
python -m doolyprof.cli run --model Qwen/Qwen3-0.6B --out runs/qwen3-0.6b
```

**Simulate serving** from a database profiled at the scale you will simulate:

```bash
python -m doolyprof.cli run --model meta-llama/Llama-3.1-8B --out runs/llama-3.1-8b \
    --attention-backend FLASHINFER --max-batch-size 32 --max-seq-len 8192
export DOOLYSIM_DB_PATH=runs/llama-3.1-8b/profile.db DOOLYSIM_CACHE_DIR=./cache
python -m doolysim.estimator --model meta-llama/Llama-3.1-8B --backend FLASHINFER --tp-size 1
python -m doolysim.cli --model meta-llama/Llama-3.1-8B --backend FLASHINFER \
    --load-dataset examples/workload/openchat-1rps.jsonl
```

## Installation

Requires Linux, Python 3.11 to 3.14, and an NVIDIA GPU with driver 580 or newer (CUDA 13.0).
We test with vLLM 0.33.0, PyTorch 2.14.0 and Python 3.11, the versions `requirements.txt`
installs.

```bash
git clone https://github.com/dooly-project/dooly.git
cd dooly
pip install -r requirements.txt
```

Profiling also needs a CUDA toolkit (nvcc) of the CUDA version PyTorch is built for, with
`CUDA_HOME` pointing at it (e.g. `export CUDA_HOME=/usr/local/cuda-13.0`): FlashInfer, which
vLLM uses, compiles some kernels the first time they are used, and `doolyprof.cli run` prints a
note when the nvcc it finds is of another version. DoolySim runs on the CPU and uses no GPU, but
vLLM's CUDA build still needs the NVIDIA driver to import.

The Docker image `jhkjames1110/doolyprof` has all of this, built from this repository's main
branch ([docker/README.md](docker/README.md)).


## Repository layout

```
dooly/
├── doolyprof/   # DoolyProf: tracer, profiler, command line (doolyprof/README.md)
├── doolysim/    # DoolySim: simulator, estimator, workload tools (doolysim/README.md)
├── docker/      # Docker image recipe, dooly-docker.sh, example.sh, gcp.sh, docs
├── docs/        # how to contribute to DoolyDB
└── examples/
    ├── traces/      # example traces (output of the tracer, input of the profiler)
    └── workload/    # example DoolySim workload: openchat ShareGPT-4 at 1 request/s
```

## Citation

```bibtex
@inproceedings{kim2026dooly,
      title={Dooly: Configuration-Agnostic, Redundancy-Aware Profiling for LLM Inference Simulation},
      author={Joon Ha Kim and Geon-Woo Kim and Anoop Rachakonda and Daehyeok Kim},
      booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
      year={2026},
      url={https://arxiv.org/abs/2605.07985},
}
```

## License

MIT — see [LICENSE](./LICENSE).
