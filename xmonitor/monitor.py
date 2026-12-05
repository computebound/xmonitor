"""Public `StreamingMonitor` interface, `CompositeMonitor`, and unified `load_monitor` loader.

Implement `StreamingMonitor` to plug any custom PyTorch architecture (MLP, GRU,
SAE, causal transformer, router, etc.) directly into `xmonitor-sglang`,
`xmonitor-vllm`, and `xmonitor-llamacpp` without touching engine internals.

Use `CompositeMonitor` (automatically constructed when passing multiple specs to
`load_monitor` or repeating `--xmonitor-checkpoint`) to run any number of
independent monitors with different architectures and different layer subsets
simultaneously — each tapped layer is copied once from the engine.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Sequence

import torch

from .streaming_bank import MultiProbeBank, convert_legacy_checkpoint_to_bank

CUSTOM_MONITOR_FORMAT = "xmonitor_custom_monitor"


class StreamingMonitor(ABC):
    """Minimal contract called by SGLang, vLLM, and llama.cpp runtimes.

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


def _infer_monitor_d_model(mon: Any) -> int | None:
    if getattr(mon, "d_model", None):
        return int(mon.d_model)
    lb = getattr(mon, "linear_bank", None)
    if lb is not None and getattr(lb, "d_model", None):
        return int(lb.d_model)
    ab = getattr(mon, "anchor_bank", None)
    if ab is not None and getattr(ab, "d_model", None):
        return int(ab.d_model)
    ap = getattr(mon, "attn_probes", None)
    if ap:
        first_mod = next(iter(ap.values()))[1]
        n_l = max(1, len(getattr(mon, "tapped_layers", []) or [1]))
        return int(first_mod.in_dim) // n_l
    return None


class CompositeMonitor(StreamingMonitor):
    """Run any number of heterogeneous monitors (different architectures & layers) simultaneously.

    Computes the sorted union of all child `tapped_layers` so the serving engine copies each
    unique layer only once per forward step, then slices `h_stacked[:, child_idx, :]` for each
    child monitor and merges their outputs.
    """

    def __init__(self, monitors: Sequence[tuple[str, Any, list[int]]]) -> None:
        if not monitors:
            raise ValueError("CompositeMonitor requires at least one child monitor.")

        # Deduplicate names cleanly without colliding with already-assigned names
        # (e.g. ["m", "m", "m_2"] -> ["m", "m_2", "m_2_2"], ["m_2", "m", "m"] -> ["m_2", "m", "m_3"])
        used_names: set[str] = set()
        self._children: list[tuple[str, Any, list[int]]] = []
        union_layers: set[int] = set()
        for raw_name, mon, layers in monitors:
            base = str(raw_name or type(mon).__name__).strip() or "monitor"
            name = base
            suffix = 2
            while name in used_names:
                name = f"{base}_{suffix}"
                suffix += 1
            used_names.add(name)
            child_layers = [int(i) for i in (layers or getattr(mon, "tapped_layers", []) or [])]
            union_layers.update(child_layers)
            self._children.append((name, mon, child_layers))

        self.tapped_layers: list[int] = sorted(union_layers)
        layer_to_pos = {l: i for i, l in enumerate(self.tapped_layers)}

        # Precompute integer slice indices into the union tensor [..., L_union, d]
        self._child_slices: list[list[int] | None] = []
        for _name, _mon, child_layers in self._children:
            if not child_layers:
                # Monitor with no explicit layers receives all union layers
                self._child_slices.append(None)
            elif child_layers == self.tapped_layers:
                self._child_slices.append(None)
            else:
                self._child_slices.append([layer_to_pos[l] for l in child_layers])

        inferred_d = None
        for _name, mon, _layers in self._children:
            inferred_d = _infer_monitor_d_model(mon)
            if inferred_d is not None:
                break
        self.d_model: int | None = inferred_d

    @property
    def monitors(self) -> dict[str, Any]:
        return {name: mon for name, mon, _ in self._children}

    @property
    def total_probes(self) -> int:
        return sum(int(getattr(mon, "total_probes", 1)) for _name, mon, _ in self._children)

    def _slice_h(self, h_stacked: torch.Tensor, idx: list[int] | None) -> torch.Tensor:
        if idx is None:
            return h_stacked
        return h_stacked[:, idx, :]

    def on_prefill_step(
        self,
        slot_ids: Sequence[int],
        seq_lens: Sequence[int],
        h_stacked: torch.Tensor,
        *,
        prefix_lens: Sequence[int] | None = None,
        origin_input_ids_list: Sequence[Sequence[int] | None] | None = None,
    ) -> None:
        for (_name, mon, _layers), idx in zip(self._children, self._child_slices):
            fn = getattr(mon, "on_prefill_step", None)
            if callable(fn):
                fn(
                    slot_ids,
                    seq_lens,
                    self._slice_h(h_stacked, idx),
                    prefix_lens=prefix_lens,
                    origin_input_ids_list=origin_input_ids_list,
                )

    def on_decode_step(self, slot_ids: Sequence[int], h_stacked: torch.Tensor) -> None:
        for (_name, mon, _layers), idx in zip(self._children, self._child_slices):
            mon.on_decode_step(slot_ids, self._slice_h(h_stacked, idx))

    def decode_count(self, slot_id: int) -> int:
        best = 0
        for _name, mon, _layers in self._children:
            fn = getattr(mon, "decode_count", None)
            if callable(fn):
                best = max(best, int(fn(slot_id)))
        return best

    def build_payload(
        self,
        slot_id: int,
        *,
        session_id: str = "",
        event_type: str = "final",
        release: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        merged_probes: dict[str, Any] = {}
        merged_alerts: list[str] = []
        merged_warnings: list[str] = []
        per_monitor: dict[str, Any] = {}
        abort_triggered = False
        max_risk: float | None = None
        max_tok = 0
        any_ok = False

        for name, mon, _layers in self._children:
            p = mon.build_payload(
                slot_id,
                session_id=session_id,
                event_type=event_type,
                release=release,
                **kwargs,
            )
            if not isinstance(p, dict):
                per_monitor[name] = p
                continue
            per_monitor[name] = p
            if p.get("status", "ok") == "ok":
                any_ok = True
            max_tok = max(max_tok, int(p.get("token_index") or 0))
            if p.get("abort_triggered"):
                abort_triggered = True
            rp = p.get("risk_prob")
            if isinstance(rp, (int, float)):
                max_risk = float(rp) if max_risk is None else max(max_risk, float(rp))

            child_probes = p.get("probes")
            if isinstance(child_probes, dict):
                for k, v in child_probes.items():
                    key = k
                    if key in merged_probes:
                        key = f"{name}:{k}"
                        suffix = 2
                        while key in merged_probes:
                            key = f"{name}:{k}_{suffix}"
                            suffix += 1
                    merged_probes[key] = v
            for a in p.get("alerts") or ():
                if a not in merged_alerts:
                    merged_alerts.append(a)
            for w in p.get("warnings") or ():
                if w not in merged_warnings:
                    merged_warnings.append(w)

        readout_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "session_id": session_id,
            "event_type": event_type,
            "status": "ok" if any_ok else "unavailable",
            "token_index": max_tok,
            "risk_prob": round(max_risk, 6) if max_risk is not None else None,
            "alerts": merged_alerts,
            "warnings": merged_warnings,
            "abort_triggered": abort_triggered,
            "probes": merged_probes,
            "monitors": per_monitor,
            "capture_stats": {
                "n_monitors": len(self._children),
                "n_probes": len(merged_probes) or self.total_probes,
                "tapped_layers": self.tapped_layers,
                "decode_tokens": max_tok,
                "readout_ms": readout_ms,
                **kwargs,
            },
        }

    def release_slot(self, slot_id: int) -> None:
        for _name, mon, _layers in self._children:
            mon.release_slot(slot_id)

    def clear_prefix_caches(self) -> None:
        for _name, mon, _layers in self._children:
            fn = getattr(mon, "clear_prefix_caches", None)
            if callable(fn):
                fn()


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


def parse_monitor_specs(spec_or_list: str | Path | Sequence[str | Path] | None) -> list[tuple[str | None, str]]:
    """Parse one or more monitor specs (comma/semicolon-separated or list), supporting optional `name=spec`."""
    if spec_or_list is None:
        return []
    raw_items: list[str] = []
    if isinstance(spec_or_list, (str, Path)):
        s = str(spec_or_list).strip()
        if not s:
            return []
        for part in s.replace(";", ",").split(","):
            p = part.strip()
            if p:
                raw_items.append(p)
    else:
        for entry in spec_or_list:
            for part in str(entry).replace(";", ",").split(","):
                p = part.strip()
                if p:
                    raw_items.append(p)

    parsed: list[tuple[str | None, str]] = []
    for item in raw_items:
        # Optional alias: `persona=./my_persona.pt` (only when `=` comes before any `/` or `:`)
        eq_idx = item.find("=")
        if eq_idx > 0:
            prefix = item[:eq_idx]
            if "/" not in prefix and "\\" not in prefix and ":" not in prefix:
                parsed.append((prefix.strip(), item[eq_idx + 1 :].strip()))
                continue
        parsed.append((None, item))
    return parsed


def is_custom_monitor_spec(spec: str | Path | Sequence[str | Path] | None) -> bool:
    """Return True if `spec` is a `module:Class` / `file.py:Class` string OR a multi-monitor spec."""
    items = parse_monitor_specs(spec)
    if len(items) > 1:
        return True
    if len(items) == 1:
        alias, s = items[0]
        if alias is not None:
            return True
        if ":" not in s:
            return False
        if len(s) >= 2 and s[1] == ":" and s[0].isalpha() and (":" not in s[2:]):
            return False
        return True
    return False


def _load_single_monitor(
    raw: str,
    *,
    device: str | torch.device = "cpu",
    method: str = "auto",
    abort_probe: str | None = None,
) -> tuple[Any, list[int], str, str]:
    """Load one monitor and return `(monitor, tapped_layers, method_name, default_alias)`."""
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
            alias = wp.stem
        else:
            cls_or_fn = _import_symbol(raw)
            try:
                mon = cls_or_fn(device=device)
            except TypeError:
                mon = cls_or_fn()
            alias = type(mon).__name__
        layers = [int(i) for i in getattr(mon, "tapped_layers", [])]
        return mon, layers, f"custom:{type(mon).__name__}", alias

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
        return mon, layers, f"custom:{type(mon).__name__}", ckpt_p.stem

    if fmt == "xmonitor_v2_multi_probe_bank":
        bank = MultiProbeBank.from_checkpoint(ckpt, device=device, abort_probe=abort_probe)
        layers = [int(i) for i in ckpt.get("tapped_layers", [])]
        return bank, layers, "xmonitor_v2_multi_probe_bank", ckpt_p.stem

    bank, layers, method_name = convert_legacy_checkpoint_to_bank(
        ckpt, method=method, device=device, abort_probe=abort_probe
    )
    return bank, layers, method_name, ckpt_p.stem


def load_monitor(
    checkpoint_or_spec: str | Path | Sequence[str | Path],
    *,
    device: str | torch.device = "cpu",
    method: str = "auto",
    abort_probe: str | None = None,
) -> tuple[Any, list[int], str]:
    """Load one or many heterogeneous monitors into a serving engine.

    Accepts a single spec, a comma/semicolon-separated string of specs, or a list of specs
    (each optionally prefixed with `alias=`):
      - `'./bank_34.pt'`
      - `'./my_monitor.py:MyMonitor@./weights.pt'`
      - `'./bank_34.pt,persona=./persona.pt,gru=./gru.py:MyGRU@./gru.pt'`

    When multiple specs are given, returns a `CompositeMonitor` whose `tapped_layers` is the
    sorted union of all child monitors' layers (each unique layer is captured once).
    """
    specs = parse_monitor_specs(checkpoint_or_spec)
    if not specs:
        raise ValueError("No monitor checkpoint or spec provided.")

    if len(specs) == 1:
        _alias, raw = specs[0]
        mon, layers, mname, _default_alias = _load_single_monitor(
            raw, device=device, method=method, abort_probe=abort_probe
        )
        return mon, layers, mname

    loaded_children: list[tuple[str, Any, list[int]]] = []
    for alias, raw in specs:
        mon, layers, _mname, default_alias = _load_single_monitor(
            raw, device=device, method=method, abort_probe=abort_probe
        )
        loaded_children.append((alias or default_alias, mon, layers))

    comp = CompositeMonitor(loaded_children)
    return comp, comp.tapped_layers, f"composite({len(loaded_children)})"
