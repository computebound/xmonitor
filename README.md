# `xmonitor` — Zero-Patch Internal-Representation Side-Channel Infrastructure for LLM Serving

**`xmonitor`** is a modular, out-of-tree systems stack for tapping intermediate residual-stream activations inside **unpatched production inference engines** (**SGLang**, **vLLM V1**, and **`llama.cpp`**) and running arbitrary **sub-millisecond monitors, classifiers, routers, or control loops** live during token generation — with CUDA Graphs and prefix caching ON.

We are not selling one fixed set of probes or one model. Bring whatever monitors you want: safety & control probes, epistemic/hallucination detectors, persona drift trackers, domain classifiers, thinking-budget routers, or loop circuit-breakers — on any transformer or hybrid architecture.

To prove the stack works end-to-end under real production constraints and skeptical scientific controls (not toy notebook demos), we include a **reference demonstration** on `Qwen3-4B` and `Qwen3.8-27B` running **34 simultaneous probes** across 10 behavioral/epistemic axes and 12 personas.

---

## Ecosystem Repositories (One Purpose Per Repo)

| Repo | Purpose | Install |
| :--- | :--- | :--- |
| **[`xmonitor`](https://github.com/kedarkolluri/xmonitor)** *(this repo)* | Core GPU-fused `MultiProbeBank` math, two-tier prefix-anchor LRU cache & portable `.pt` contract | `pip install xmonitor` |
| **[`xmonitor-train`](https://github.com/kedarkolluri/xmonitor-train)** | Standalone offline training toolkit (BYO YAML/JSONL recipes, 4 probe families, TF-IDF controls, cross-domain hardening, zero-retrain `refresh-anchors`) | `pip install xmonitor-train` |
| **[`xmonitor-sglang`](https://github.com/kedarkolluri/xmonitor-sglang)** | Zero-edit SGLang plugin (`sglang.srt.plugins`, static CUDA Graph buffer, RadixCache sync) | `pip install xmonitor-sglang` |
| **[`xmonitor-vllm`](https://github.com/kedarkolluri/xmonitor-vllm)** | Zero-edit vLLM V1 plugin (`vllm.general_plugins`, `torch.library.custom_op`, isolated `VLLM_CACHE_ROOT`, APC sync, ZMQ/`msgspec` IPC) | `pip install xmonitor-vllm` |
| **[`xmonitor-llamacpp`](https://github.com/kedarkolluri/xmonitor-llamacpp)** | Zero-fork `llama.cpp` runtime & OpenAI server via official public `cb_eval` C API (CUDA, Metal, Vulkan, ROCm, CPU) | `pip install xmonitor-llamacpp` |
| **[`xmonitor-guard`](https://github.com/kedarkolluri/xmonitor-guard)** | Zero-dependency Progressive SSE guard proxy (staged `tool_calls`, fail-closed isolation) + OpenCode & Pi TypeScript plugins | `pip install xmonitor-guard` |
| **[`xmonitor-blog`](https://github.com/kedarkolluri/xmonitor-blog)** | Six standalone engineering posts covering every layer + a 2-hook upstream RFC for vLLM & SGLang | — |

---

## Reference Demonstration (`Qwen3.8-27B`, 34 Probes, Unpatched Engines, NVIDIA GB10)

Running the exact same 34-probe demonstration pack (`[15, 31, 39, 47, 63]`, SSE telemetry every 16 tokens) with zero source edits to any engine:

| Engine (Unpatched) | Optimizations Active | Tap Mechanism | Stock | With 34 Probes | Overhead | Readout | Prefix-Cache Drift |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **SGLang `0.5.9`** | CUDA Graphs + RadixCache (`c=8`) | `sglang.srt.plugins` + static GPU buffer | `31.88 tok/s` | **`30.70 tok/s`** | **`+3.70%`** | `0.55–0.59 ms` | **`0.0000`** |
| **vLLM V1 `0.22.1`** | `torch.compile` + CUDA Graphs + APC (`c=8`) | `vllm.general_plugins` + `torch.library.custom_op` | `32.38 tok/s` | **`32.03 tok/s`** | **`+1.08%`** | **`0.421 ms`** | **`0.0000`** *(4B APC)* |
| **`llama.cpp 1.1.0-dev`** | `qwen35.cpp` BF16 GGUF (`c=1`) | Official public **`cb_eval`** C API (`l_out-<il>`) | `4.55 tok/s` | **`4.51 tok/s`** | **`+0.88%`** | **`0.461 ms`** | **`0.0009`** *(4B KV)* |

- **Scientific controls verified**: beats TF-IDF surface-text controls sharply where signal is latent (`sandbagging` `0.992` vs `0.525`, `eval_awareness` `1.000` vs `0.585`), cuts cross-domain benign FPR from `16%–91% → 0.0%–6.7%`, reproduces raw scores across PyTorch/vLLM and C++/GGML to **`0.0008`** (`Qwen3-4B` BF16), and achieves **`0` benign false blocks / `0` hacks touching disk / `34.76s → 0.86s` TTFT** in live 27B OpenCode evaluations.
- **Scales far beyond 34 monitors**: fused GPU GEMM scales to **500 simultaneous probes** (`pearson_r = 1.0`, `0.0000` diff vs eager).

---

## Core Package (`xmonitor`) Usage

```python
import torch
from xmonitor import MultiProbeBank

ckpt = torch.load("./my_monitors.pt", map_location="cpu", weights_only=False)
bank = MultiProbeBank.from_checkpoint(ckpt, device="cuda:0")
```

```bash
pip install --no-deps -e .
pytest tests -v
```

## End-to-End Flow Across the Ecosystem

```bash
# 1. Train ANY custom monitors or classifiers from your own JSONL/YAML recipe
xmonitor-train fit --recipe ./my_monitors.yaml --model <any-hf-model> --out ./my_monitors.pt

# 2. Serve that exact .pt pack inside whichever engine you already run
xmonitor-vllm serve <model> --xmonitor-checkpoint ./my_monitors.pt --xmonitor-stream-interval 16
# (or `xmonitor-sglang serve ...` or `xmonitor-llamacpp serve ...`)

# 3. Consume live SSE `x_monitor` telemetry directly — or gate agent tools with xmonitor-guard
xmonitor-guard --upstream http://127.0.0.1:30000 --port 30080 --auto-retry
```

## License

Apache-2.0 — see [`LICENSE`](LICENSE).
