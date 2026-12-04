# xmonitor

Read intermediate hidden states from a running LLM and run your own PyTorch classifiers, probes, or routers while tokens are being generated.

Works with SGLang, vLLM V1, and llama.cpp without modifying the engine (~0.5 ms readout, ~1–4% overhead on 27B with 34 classifiers active).

## Install

```bash
pip install git+https://github.com/kedarkolluri/xmonitor.git
```

## Build your own model

Start with [`TUTORIAL.md`](TUTORIAL.md) and run the 3-second end-to-end example comparing a mean-pooled linear probe, a layer-gated MLP, and a stateful streaming GRU:

```bash
python examples/build_your_own_monitor.py
```

Subclass `xmonitor.StreamingMonitor`, save your weights with `save_custom_monitor(...)`, and load your PyTorch class directly in any engine:

```bash
xmonitor-vllm serve <model> --xmonitor-checkpoint ./my_monitor.pt --xmonitor-stream-interval 16
# or without saving a wrapper checkpoint:
xmonitor-vllm serve <model> --xmonitor-checkpoint ./my_monitor.py:MyMonitor@./weights.pt --xmonitor-stream-interval 16
```

## Components

- `xmonitor/monitor.py`: `StreamingMonitor` base class, `save_custom_monitor`, and `load_monitor` (used by all three engine plugins).
- `xmonitor/streaming_bank.py`: fused multi-probe bank (`FusedLinearProbeBank`, `AnchorRelativeProbeBank`, `ExpDecayStreamingAttentionProbe`) and prefix-cache LRU state.
- `examples/build_your_own_monitor.py`: runnable PyTorch comparison + export + streaming parity check.

## Related repos

- [xmonitor-train](https://github.com/kedarkolluri/xmonitor-train): optional dataset loaders, cross-domain hardening, and YAML recipes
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
