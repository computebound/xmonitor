"""Public `StreamingMonitor` interface and unified loader for custom PyTorch monitors.

Implement `StreamingMonitor` to plug any custom PyTorch architecture (MLP, GRU,
SAE, causal transformer, router, etc.) directly into `xmonitor-sglang`,
`xmonitor-vllm`, and `xmonitor-llamacpp` without touching engine internals.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Sequence

import torch

from .streaming_bank import MultiProbeBank, convert_legacy_checkpoint_to_bank

CUSTOM_MONITOR_FORMAT = "xmonitor_custom_monitor"


class StreamingMonitor(ABC):
    """Minimal 5-method contract called by SGLang, vLLM, and llama.cpp runtimes.

    Subclasses receive post-layer residual activations (`h_post = hidden_states + residual`)
    at `tapped_layers` on every prefill and decode step, and return any JSON-serializable
    dict from `build_payload(...)`.
    """

    tapped_layers: list[int] = []
    d_model: int | None = None

    @property
    def total_probes(self) -> int:
        return 1

    def on_prefill_step(
        self,
        slot_ids: Sequence[int],
        seq_lens: Sequence[int],
        h_stacked: torch.Tensor,
        *,
        prefix_lens: Sequence[int] | None = None,
        origin_input_ids_list: Sequence[Sequence[int] | None] | None = None,
    ) -> None:
        """Called after prefill / chunked-prefill / prefix-cache extend.

        Args:
            slot_ids: Integer slot IDs for each request in the batch.
            seq_lens: Number of newly evaluated prompt tokens per request.
            h_stacked: Tensor of shape `[sum(seq_lens), L, d_model]`.
            prefix_lens: Optional count of KV-cached prefix tokens skipped before this chunk.
            origin_input_ids_list: Optional full prompt token IDs per request.
        """

    @abstractmethod
    def on_decode_step(self, slot_ids: Sequence[int], h_stacked: torch.Tensor) -> None:
        """Called after each decode step with `h_stacked` of shape `[len(slot_ids), L, d_model]`."""

    def decode_count(self, slot_id: int) -> int:
        """Return decode steps seen for `slot_id` (used for mid-stream interval triggers)."""
        counts = getattr(self, "_decode_counts", None)
        if isinstance(counts, dict):
            return int(counts.get(int(slot_id), 0))
        return 0

    @abstractmethod
    def build_payload(
        self,
        slot_id: int,
        *,
        session_id: str = "",
        event_type: str = "final",
        release: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Return a JSON-serializable dict emitted as `x_monitor` on HTTP/SSE responses."""

    @abstractmethod
    def release_slot(self, slot_id: int) -> None:
        """Free all per-request state for `slot_id` (called on finish or abort)."""

    def clear_prefix_caches(self) -> None:
        """Clear any cached prefix state when the serving engine flushes its KV cache."""

    @classmethod
    def from_checkpoint(
        cls,
        ckpt: dict[str, Any],
        *,
        device: str | torch.device = "cpu",
    ) -> "StreamingMonitor":
        """Reconstruct a monitor saved via `save_custom_monitor(...)`."""
        raise NotImplementedError(
            f"{cls.__name__} must implement `from_checkpoint(cls, ckpt, device=...)` to load from a checkpoint."
        )


def _import_symbol(spec: str) -> Any:
    """Import `module.path:Attr` or `/path/to/file.py:Attr`."""
    if ":" not in spec:
        raise ValueError(
            f"Invalid monitor class spec {spec!r}; expected 'module.path:ClassName' or 'path/to/file.py:ClassName'."
        )
    mod_part, attr_name = spec.rsplit(":", 1)
    mod_part = mod_part.strip()
    attr_name = attr_name.strip()
    if not mod_part or not attr_name:
        raise ValueError(f"Invalid monitor class spec {spec!r}.")

    if mod_part.endswith(".py") or "/" in mod_part or "\\" in mod_part:
        file_path = Path(mod_part).expanduser().resolve()
        if not file_path.exists():
            raise FileNotFoundError(f"Monitor Python file not found: {file_path}")
        mod_name = f"_xmonitor_user_{abs(hash(str(file_path))) & 0xFFFFFFFF:08x}"
        mod = sys.modules.get(mod_name)
        if mod is None:
            loader_spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
            if loader_spec is None or loader_spec.loader is None:
                raise ImportError(f"Could not load Python module from {file_path}")
            mod = importlib.util.module_from_spec(loader_spec)
            sys.modules[mod_name] = mod
            loader_spec.loader.exec_module(mod)
    else:
        mod = importlib.import_module(mod_part)

    if not hasattr(mod, attr_name):
        raise AttributeError(f"Symbol {attr_name!r} not found in {mod_part!r}")
    return getattr(mod, attr_name)


def save_custom_monitor(
    path: str | Path,
    *,
    monitor_class: str,
    tapped_layers: Sequence[int],
    state_dict: dict[str, Any],
    d_model: int | None = None,
    config: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save a self-describing custom monitor checkpoint loadable by all xmonitor engines."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format": CUSTOM_MONITOR_FORMAT,
        "monitor_class": str(monitor_class),
        "tapped_layers": [int(i) for i in tapped_layers],
        "d_model": int(d_model) if d_model is not None else None,
        "config": dict(config or {}),
        "state_dict": state_dict,
        "metadata": dict(metadata or {}),
    }
    torch.save(payload, out)
    return out


def is_custom_monitor_spec(spec: str | Path | None) -> bool:
    """Return True if `spec` is a `module:Class` or `file.py:Class[@weights.pt]` string."""
    if spec is None or isinstance(spec, Path):
        return False
    s = str(spec).strip()
    if ":" not in s:
        return False
    # Guard against Windows drive letters like C:\foo.pt
    if len(s) >= 2 and s[1] == ":" and s[0].isalpha() and (":" not in s[2:]):
        return False
    return True


def load_monitor(
    checkpoint_or_spec: str | Path,
    *,
    device: str | torch.device = "cpu",
    method: str = "auto",
    abort_probe: str | None = None,
) -> tuple[Any, list[int], str]:
    """Load any monitor into a serving engine.

    Accepts:
      1. `'pkg.mod:MyMonitor'` or `'./my_monitor.py:MyMonitor'`
      2. `'pkg.mod:MyMonitor@./weights.pt'` or `'./my_monitor.py:MyMonitor@./weights.pt'`
      3. Self-describing `.pt` checkpoint saved with `save_custom_monitor(...)`
      4. `xmonitor_v2_multi_probe_bank` `.pt` pack (from `xmonitor-train`)
      5. Legacy v0.1 linear/DoM `.pt` checkpoint

    Returns:
        `(monitor, tapped_layers, method_name)`
    """
    raw = str(checkpoint_or_spec).strip()

    if is_custom_monitor_spec(raw):
        if "@" in raw:
            cls_spec, weights_path = raw.split("@", 1)
            cls_or_fn = _import_symbol(cls_spec.strip())
            wp = Path(weights_path.strip()).expanduser()
            if not wp.exists():
                raise FileNotFoundError(f"Monitor weights not found: {wp}")
            ckpt = torch.load(wp, map_location="cpu", weights_only=False)
            if isinstance(cls_or_fn, type) and hasattr(cls_or_fn, "from_checkpoint"):
                mon = cls_or_fn.from_checkpoint(ckpt, device=device)
            else:
                mon = cls_or_fn(ckpt, device=device)
        else:
            cls_or_fn = _import_symbol(raw)
            try:
                mon = cls_or_fn(device=device)
            except TypeError:
                mon = cls_or_fn()
        layers = [int(i) for i in getattr(mon, "tapped_layers", [])]
        return mon, layers, f"custom:{type(mon).__name__}"

    ckpt_p = Path(raw).expanduser()
    if not ckpt_p.exists():
        raise FileNotFoundError(f"Monitor checkpoint not found: {ckpt_p}")
    ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    fmt = ckpt.get("format") if isinstance(ckpt, dict) else None

    if fmt == CUSTOM_MONITOR_FORMAT:
        cls_spec = ckpt.get("monitor_class")
        if not cls_spec:
            raise ValueError(f"Custom monitor checkpoint {ckpt_p} is missing 'monitor_class'.")
        cls_or_fn = _import_symbol(str(cls_spec))
        if isinstance(cls_or_fn, type) and hasattr(cls_or_fn, "from_checkpoint"):
            mon = cls_or_fn.from_checkpoint(ckpt, device=device)
        else:
            mon = cls_or_fn(ckpt, device=device)
        layers = [int(i) for i in (getattr(mon, "tapped_layers", None) or ckpt.get("tapped_layers", []))]
        return mon, layers, f"custom:{type(mon).__name__}"

    if fmt == "xmonitor_v2_multi_probe_bank":
        bank = MultiProbeBank.from_checkpoint(ckpt, device=device, abort_probe=abort_probe)
        layers = [int(i) for i in ckpt.get("tapped_layers", [])]
        return bank, layers, "xmonitor_v2_multi_probe_bank"

    bank, layers, method_name = convert_legacy_checkpoint_to_bank(
        ckpt, method=method, device=device, abort_probe=abort_probe
    )
    return bank, layers, method_name
