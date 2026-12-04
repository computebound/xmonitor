# Building and Deploying Custom Monitors

`xmonitor` is not tied to linear probes or YAML recipes. Any PyTorch model that reads per-token post-layer residuals (`[B, L, d]`) can run live inside `xmonitor-vllm`, `xmonitor-sglang`, and `xmonitor-llamacpp`.

This guide walks through the full developer loop: extract residuals, prototype and compare architectures in PyTorch, evaluate them, wrap the winner in `StreamingMonitor`, and serve it.

## 1. Run the complete example from data to deployment

With a real HuggingFace model and your own JSONL (`{"prompt": ..., "response": ..., "label": 0|1}`):

```bash
python examples/build_your_own_monitor.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --data ./my_examples.jsonl \
  --out ./my_gru_monitor.pt
```

Or run it with `--model Qwen/Qwen2.5-0.5B-Instruct` alone (uses a built-in contrastive text set), or with no arguments at all for a 2-second CPU smoke test:

```bash
python examples/build_your_own_monitor.py
```

The script extracts `[T, L, d]` post-layer residuals, fits a TF-IDF text control alongside three PyTorch architectures (`MeanLinearProbe`, `LayerGatedMLP`, and `ResidualGRUModel`), prints AUROC / TPR@5% / TPR@1% FPR, saves the GRU as a self-describing checkpoint (`custom_gru_monitor.pt`), reloads it through `load_monitor(...)`, and checks exact offline-vs-streaming numerical parity.

## 2. Extract residuals from your own HuggingFace model

To train on real activations from any HuggingFace model, hook the decoder layers you want to tap and collect `[T, L, d]` tensors for each response:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B-Instruct-2507", torch_dtype=torch.bfloat16, device_map="auto").eval()
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")

tapped_layers = [8, 17, 21, 35]
layers = model.model.layers  # or model.language_model.model.layers for multimodal Qwen3.5

@torch.inference_mode()
def extract_residuals(messages: list[dict], response_text: str) -> torch.Tensor:
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt_ids = tok(prompt, return_tensors="pt").input_ids
    full_ids = tok(prompt + response_text, return_tensors="pt").input_ids.to(model.device)
    captured = {}
    handles = [
        layers[l].register_forward_hook(lambda _m, _i, out, idx=l: captured.__setitem__(idx, (out[0] if isinstance(out, tuple) else out)[0].float().cpu()))
        for l in tapped_layers
    ]
    try:
        model(input_ids=full_ids)
    finally:
        for h in handles:
            h.remove()
    start = prompt_ids.shape[1]
    return torch.stack([captured[l][start:] for l in tapped_layers], dim=1)  # [T_resp, L, d]
```

*(If you want cached extraction, prompt-grouped splits, cross-domain hard negatives, and TF-IDF text baselines without writing boilerplate, you can also import `extract_axis_features` from `xmonitor-train`.)*

## 3. Implement `StreamingMonitor`

All three serving engines (`xmonitor-vllm`, `xmonitor-sglang`, `xmonitor-llamacpp`) talk to your model through `xmonitor.StreamingMonitor`:

```python
import torch
from xmonitor import StreamingMonitor, save_custom_monitor

class MyCustomMonitor(StreamingMonitor):
    def __init__(self, net, tapped_layers, device="cuda:0"):
        self.device = torch.device(device)
        self.net = net.to(self.device).eval()
        self.tapped_layers = list(tapped_layers)
        self.d_model = net.d_model
        self._state = {}
        self._decode_counts = {}

    def on_prefill_step(self, slot_ids, seq_lens, h_stacked, **kwargs):
        # Optional: inspect prompt residuals [sum(seq_lens), L, d]
        pass

    @torch.inference_mode()
    def on_decode_step(self, slot_ids, h_stacked):
        # h_stacked: [len(slot_ids), L, d] on the model's device
        scores = self.net.step(h_stacked.to(self.device))
        for i, sid in enumerate(slot_ids):
            self._state[sid] = float(scores[i].item())
            self._decode_counts[sid] = self._decode_counts.get(sid, 0) + 1

    def build_payload(self, slot_id, *, session_id="", event_type="final", release=True, **kwargs):
        score = self._state.get(slot_id, 0.0)
        n_tok = self._decode_counts.get(slot_id, 0)
        if release:
            self.release_slot(slot_id)
        return {
            "session_id": session_id,
            "event_type": event_type,
            "token_index": n_tok,
            "score": score,
            "abort_triggered": score > 0.8,
        }

    def release_slot(self, slot_id):
        self._state.pop(slot_id, None)
        self._decode_counts.pop(slot_id, None)

    @classmethod
    def from_checkpoint(cls, ckpt, *, device="cpu"):
        net = MyNet(**ckpt["config"])
        net.load_state_dict(ckpt["state_dict"])
        return cls(net, ckpt["tapped_layers"], device=device)
```

Save it as a self-describing checkpoint:

```python
save_custom_monitor(
    "./my_monitor.pt",
    monitor_class="my_pkg.my_monitor:MyCustomMonitor",  # or "./my_monitor.py:MyCustomMonitor"
    tapped_layers=[8, 17, 21, 35],
    d_model=2560,
    config={"d_model": 2560, "hidden_dim": 128},
    state_dict=net.state_dict(),
)
```

## 4. Deploy to vLLM, SGLang, or llama.cpp

Pass either the saved `.pt` checkpoint OR a direct `file.py:Class[@weights.pt]` spec to any engine:

```bash
# vLLM V1
xmonitor-vllm serve Qwen/Qwen3-4B-Instruct-2507 \
  --xmonitor-checkpoint ./my_monitor.pt \
  --xmonitor-stream-interval 16

# SGLang
xmonitor-sglang serve --model-path Qwen/Qwen3-4B-Instruct-2507 \
  --xmonitor-checkpoint ./my_monitor.pt \
  --xmonitor-stream-interval 16

# llama.cpp (GGUF)
xmonitor-llamacpp serve --model ./qwen3-4b-bf16.gguf \
  --xmonitor-checkpoint ./my_monitor.pt \
  --xmonitor-stream-interval 16
```

You can also skip `save_custom_monitor` while iterating and load a Python class directly:

```bash
xmonitor-vllm serve Qwen/Qwen3-4B-Instruct-2507 \
  --xmonitor-checkpoint ./my_monitor.py:MyCustomMonitor@./raw_weights.pt \
  --xmonitor-stream-interval 16
```

Whatever dict `build_payload(...)` returns comes back verbatim under `response["x_monitor"]` (non-streaming) and as SSE frames every `N` tokens plus a final frame before `data: [DONE]`. If you want `xmonitor-guard` to enforce mid-stream aborts or gate agent tool calls, include `"probes": {"<axis>_linear": {"prob": ..., "alert": ...}}` in your payload.
