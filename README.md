# xmonitor

Read intermediate hidden states from a running LLM and score linear, attention, or cosine classifiers while tokens are being generated.

Works with SGLang, vLLM V1, and llama.cpp without modifying the engine. Scoring runs alongside generation (~0.5 ms readout, ~1–4% throughput overhead on a 27B model with 34 classifiers active).

## Install

```bash
pip install git+https://github.com/kedarkolluri/xmonitor.git
```

## What is in this repo

Just the streaming scorer (`xmonitor/streaming_bank.py`) and `.pt` checkpoint format:
- `FusedLinearProbeBank`: packs all linear and difference-of-means classifiers into one matmul per decode step.
- `AnchorRelativeProbeBank`: cosine similarity against stored anchor embeddings (orthogonal-invariant, transferable across fine-tunes without retraining).
- `ExpDecayStreamingAttentionProbe`: $O(K)$-state streaming attention over token hidden states.
- Prefix-cache LRU state: keeps prompt-anchored scores consistent across KV prefix cache hits.

Everything else lives in its own repo:
- [xmonitor-train](https://github.com/kedarkolluri/xmonitor-train): train classifiers from YAML or JSONL recipes
- [xmonitor-sglang](https://github.com/kedarkolluri/xmonitor-sglang): SGLang plugin
- [xmonitor-vllm](https://github.com/kedarkolluri/xmonitor-vllm): vLLM V1 plugin
- [xmonitor-llamacpp](https://github.com/kedarkolluri/xmonitor-llamacpp): llama.cpp runtime (`cb_eval`)
- [xmonitor-guard](https://github.com/kedarkolluri/xmonitor-guard): streaming HTTP proxy + OpenCode / Pi plugins
- [xmonitor-blog](https://github.com/kedarkolluri/xmonitor-blog): technical writeups

## Usage

```python
import torch
from xmonitor import MultiProbeBank

ckpt = torch.load("./pack.pt", map_location="cpu", weights_only=False)
bank = MultiProbeBank.from_checkpoint(ckpt, device="cuda:0")
```

## Tests

```bash
pytest tests -v
```

## License

Apache-2.0
