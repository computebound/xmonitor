# xmonitor

Runtime interface and fused streaming scorer for reading intermediate hidden states from a running LLM.

Works with SGLang, vLLM V1, and llama.cpp without modifying the engine (~0.5 ms readout, ~1–4% overhead on 27B with 34 classifiers active). No training dependencies.

## Install

```bash
pip install git+https://github.com/kedarkolluri/xmonitor.git
```

## Components

- `xmonitor/monitor.py`: `StreamingMonitor` base class, `save_custom_monitor`, and `load_monitor`. Subclass `StreamingMonitor` (`on_prefill_step`, `on_decode_step`, `build_payload`, `release_slot`) to run any PyTorch `nn.Module` live inside vLLM, SGLang, or llama.cpp.
- `xmonitor/streaming_bank.py`: fused multi-probe bank (`FusedLinearProbeBank`, `AnchorRelativeProbeBank`, `ExpDecayStreamingAttentionProbe`) and prefix-cache LRU state.

## Usage

Load any checkpoint or custom `StreamingMonitor` class:

```python
from xmonitor import load_monitor

monitor, tapped_layers, name = load_monitor("./my_monitor.pt", device="cuda:0")
# or directly from a Python file:
monitor, tapped_layers, name = load_monitor("./my_model.py:MyMonitor@./weights.pt", device="cuda:0")
```

To train your own architectures from scratch (or use built-in extractors, controls, and probes), start in **[xmonitor-train](https://github.com/kedarkolluri/xmonitor-train)** ([TUTORIAL.md](https://github.com/kedarkolluri/xmonitor-train/blob/main/TUTORIAL.md)).

## Related repos

- [xmonitor-train](https://github.com/kedarkolluri/xmonitor-train): training toolkit, custom PyTorch tutorial, extractors, controls, and built-in probes
- [xmonitor-sglang](https://github.com/kedarkolluri/xmonitor-sglang): SGLang plugin
- [xmonitor-vllm](https://github.com/kedarkolluri/xmonitor-vllm): vLLM V1 plugin
- [xmonitor-llamacpp](https://github.com/kedarkolluri/xmonitor-llamacpp): llama.cpp runtime (`cb_eval`)
- [xmonitor-guard](https://github.com/kedarkolluri/xmonitor-guard): streaming HTTP proxy + OpenCode / Pi plugins
- [xmonitor-blog](https://github.com/kedarkolluri/xmonitor-blog): technical writeups

## Tests

```bash
pytest tests -v
```

## License

Apache-2.0
