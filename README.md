# xmonitor

Runtime interface and fused streaming scorer for reading intermediate hidden states from a running LLM.

Works with vLLM V1, SGLang, and `llama.cpp` without modifying engine source files (`2%–3%` throughput overhead at `c=8` on `Qwen3.8-27B` with 32–128 probes active).

## Install

```bash
pip install git+https://github.com/computebound/xmonitor.git
```

## Components

- `xmonitor/monitor.py`: `StreamingMonitor`, `CompositeMonitor`, `save_custom_monitor`, and `load_monitor`. Run multiple independent PyTorch models across different layer subsets simultaneously. `CompositeMonitor` computes the union of tapped layers, copies each layer once, and slices each monitor's layers into it.
- `xmonitor/streaming_bank.py`: fused multi-probe bank (`FusedLinearProbeBank`, `AnchorRelativeProbeBank`, `ExpDecayStreamingAttentionProbe`) and prefix-cache LRU state.

## Usage

Load a checkpoint or custom `StreamingMonitor` class:

```python
from xmonitor import load_monitor

monitor, tapped_layers, name = load_monitor("./my_monitor.pt", device="cuda:0")
# or directly from a Python file:
monitor, tapped_layers, name = load_monitor("./my_model.py:MyMonitor@./weights.pt", device="cuda:0")
```

## Related repos

- [xmonitor-vllm](https://github.com/computebound/xmonitor-vllm): vLLM V1 plugin
- [xmonitor-sglang](https://github.com/computebound/xmonitor-sglang): SGLang plugin
- [xmonitor-llamacpp](https://github.com/computebound/xmonitor-llamacpp): `llama.cpp` runtime (`cb_eval`)
- [xmonitor-guard](https://github.com/computebound/xmonitor-guard): streaming HTTP proxy and OpenCode / Pi plugins
- [xmonitor-bench](https://github.com/computebound/xmonitor-bench): sustained-load latency, concurrency, and consistency benchmarks

Overview and benchmark writeups: [computebound.ai](https://computebound.ai).

## Tests

```bash
pytest tests -v
```

## License

Apache-2.0
