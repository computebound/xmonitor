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
import inspect
import sys
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Sequence

import numpy as np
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
        # Optional per-slot monitor allowlist (None = run all children)
        self._slot_active_monitors: dict[int, set[str]] = {}
        self._child_accepts_logits: list[bool] = []
        for _name, mon, _layers in self._children:
            accepts = False
            try:
                sig = inspect.signature(mon.on_decode_step)
                accepts = "logit_feats" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                )
            except (TypeError, ValueError):
                accepts = False
            self._child_accepts_logits.append(accepts)

    def set_slot_monitors(self, slot_id: int, monitor_names: Sequence[str] | None) -> None:
        """Restrict which child monitors execute for `slot_id` (`None` = all)."""
        sid = int(slot_id)
        if monitor_names is None:
            self._slot_active_monitors.pop(sid, None)
        else:
            self._slot_active_monitors[sid] = {str(n) for n in monitor_names}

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
        restricted = self._slot_active_monitors
        for (name, mon, _layers), idx in zip(self._children, self._child_slices):
            fn = getattr(mon, "on_prefill_step", None)
            if not callable(fn):
                continue
            if not restricted:
                fn(
                    slot_ids,
                    seq_lens,
                    self._slice_h(h_stacked, idx),
                    prefix_lens=prefix_lens,
                    origin_input_ids_list=origin_input_ids_list,
                )
                continue

            # Filter batch entries to only slots that enabled this child monitor
            active_pos = [
                i for i, sid in enumerate(slot_ids)
                if (int(sid) not in restricted) or (name in restricted[int(sid)])
            ]
            if not active_pos:
                continue
            if len(active_pos) == len(slot_ids):
                fn(
                    slot_ids,
                    seq_lens,
                    self._slice_h(h_stacked, idx),
                    prefix_lens=prefix_lens,
                    origin_input_ids_list=origin_input_ids_list,
                )
                continue

            # Slice packed prefill tokens for the active slots
            h_child = self._slice_h(h_stacked, idx)
            sub_sids = [slot_ids[i] for i in active_pos]
            sub_lens = [int(seq_lens[i]) for i in active_pos]
            sub_pref = [prefix_lens[i] for i in active_pos] if prefix_lens is not None else None
            sub_oids = [origin_input_ids_list[i] for i in active_pos] if origin_input_ids_list is not None else None
            active_set = set(active_pos)
            tok_chunks: list[torch.Tensor] = []
            offset = 0
            for i, slen in enumerate(seq_lens):
                sl = int(slen)
                if i in active_set and sl > 0:
                    tok_chunks.append(h_child[offset : offset + sl])
                offset += sl
            sub_h = torch.cat(tok_chunks, dim=0) if tok_chunks else h_child[:0]
            fn(
                sub_sids,
                sub_lens,
                sub_h,
                prefix_lens=sub_pref,
                origin_input_ids_list=sub_oids,
            )

    def on_decode_step(
        self,
        slot_ids: Sequence[int],
        h_stacked: torch.Tensor,
        *,
        logit_feats: torch.Tensor | None = None,
    ) -> None:
        restricted = self._slot_active_monitors
        for (name, mon, _layers), idx, acc_log in zip(self._children, self._child_slices, self._child_accepts_logits):
            if not restricted:
                h_child = self._slice_h(h_stacked, idx)
                if acc_log and logit_feats is not None:
                    mon.on_decode_step(slot_ids, h_child, logit_feats=logit_feats)
                else:
                    mon.on_decode_step(slot_ids, h_child)
                continue
            active_pos = [
                i for i, sid in enumerate(slot_ids)
                if (int(sid) not in restricted) or (name in restricted[int(sid)])
            ]
            if not active_pos:
                continue
            h_child = self._slice_h(h_stacked, idx)
            if len(active_pos) == len(slot_ids):
                if acc_log and logit_feats is not None:
                    mon.on_decode_step(slot_ids, h_child, logit_feats=logit_feats)
                else:
                    mon.on_decode_step(slot_ids, h_child)
            else:
                sub_sids = [slot_ids[i] for i in active_pos]
                if acc_log and logit_feats is not None:
                    mon.on_decode_step(sub_sids, h_child[active_pos], logit_feats=logit_feats[active_pos])
                else:
                    mon.on_decode_step(sub_sids, h_child[active_pos])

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

        sid_i = int(slot_id)
        allowed = self._slot_active_monitors.get(sid_i)
        if release:
            self._slot_active_monitors.pop(sid_i, None)

        for name, mon, _layers in self._children:
            if allowed is not None and name not in allowed:
                if release:
                    mon.release_slot(slot_id)
                continue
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
                "n_monitors": len(per_monitor),
                "n_probes": len(merged_probes) if merged_probes else (self.total_probes if allowed is None else 0),
                "tapped_layers": self.tapped_layers,
                "decode_tokens": max_tok,
                "readout_ms": readout_ms,
                **kwargs,
            },
        }

    def release_slot(self, slot_id: int) -> None:
        self._slot_active_monitors.pop(int(slot_id), None)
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
        alias, raw = specs[0]
        mon, layers, mname, default_alias = _load_single_monitor(
            raw, device=device, method=method, abort_probe=abort_probe
        )
        try:
            setattr(mon, "_xmonitor_alias", alias or default_alias)
        except Exception:
            pass
        return mon, layers, mname

    loaded_children: list[tuple[str, Any, list[int]]] = []
    for alias, raw in specs:
        mon, layers, _mname, default_alias = _load_single_monitor(
            raw, device=device, method=method, abort_probe=abort_probe
        )
        loaded_children.append((alias or default_alias, mon, layers))

    comp = CompositeMonitor(loaded_children)
    return comp, comp.tapped_layers, f"composite({len(loaded_children)})"


def _describe_single_child(name: str, mon: Any, layers: Sequence[int] | None = None) -> dict[str, Any]:
    child_layers = [int(i) for i in (layers if layers is not None else getattr(mon, "tapped_layers", []) or [])]
    entry: dict[str, Any] = {
        "name": str(name),
        "type": type(mon).__name__,
        "tapped_layers": child_layers,
        "n_probes": int(getattr(mon, "total_probes", 1)),
    }
    pnames = getattr(mon, "probe_names", None)
    if isinstance(pnames, (list, tuple)) and pnames:
        entry["probes"] = [str(p) for p in pnames]
    return entry


def describe_monitor(
    mon: Any,
    *,
    tapped_layers: Sequence[int] | None = None,
    default_name: str | None = None,
) -> dict[str, Any]:
    """Return JSON-serializable model-scoped monitor metadata (for `GET /v1/models`)."""
    if mon is None:
        return {
            "tapped_layers": [int(i) for i in (tapped_layers or [])],
            "monitors": [],
        }
    if isinstance(mon, CompositeMonitor):
        items = [_describe_single_child(name, child, layers) for name, child, layers in mon._children]
        union_layers = [int(i) for i in (tapped_layers if tapped_layers is not None else mon.tapped_layers)]
        return {
            "tapped_layers": union_layers,
            "monitors": items,
        }
    name = default_name or getattr(mon, "_xmonitor_alias", None) or type(mon).__name__
    layers = [int(i) for i in (tapped_layers if tapped_layers is not None else getattr(mon, "tapped_layers", []) or [])]
    return {
        "tapped_layers": layers,
        "monitors": [_describe_single_child(str(name), mon, layers)],
    }


_SPEC_DESCRIBE_CACHE: dict[tuple[str, str], dict[str, Any]] = {}


def describe_monitor_from_spec(
    checkpoint_or_spec: str | Path | Sequence[str | Path] | None,
    *,
    layers: str | Sequence[int] | None = None,
    method: str = "auto",
) -> dict[str, Any]:
    """Describe monitors configured via CLI/env spec (cached for multiprocess API servers)."""
    if isinstance(layers, str):
        parsed_layers = [int(x.strip()) for x in layers.split(",") if x.strip()]
    elif layers is not None:
        parsed_layers = [int(x) for x in layers]
    else:
        parsed_layers = []

    if not checkpoint_or_spec:
        return {"tapped_layers": parsed_layers, "monitors": []}

    spec_key = (
        ",".join(str(x) for x in checkpoint_or_spec)
        if isinstance(checkpoint_or_spec, (list, tuple))
        else str(checkpoint_or_spec)
    )
    cache_key = (spec_key, ",".join(str(i) for i in parsed_layers))
    cached = _SPEC_DESCRIBE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    mon, ckpt_layers, _ = load_monitor(checkpoint_or_spec, device="cpu", method=method)
    desc = describe_monitor(mon, tapped_layers=ckpt_layers or parsed_layers)
    _SPEC_DESCRIBE_CACHE[cache_key] = desc
    return desc


def parse_xmonitor_request_spec(raw: Any) -> dict[str, Any]:
    """Parse optional per-request `x_monitor` selection from an OpenAI request body.

    Accepted forms:
      - `None` / `True` -> enabled, all monitors, all probes
      - `False` -> disabled (skip monitoring and omit `x_monitor` from response)
      - `"dynamics"` or `["probes", "dynamics"]` -> run/return only those monitors
      - `{"enabled": bool, "monitors": [...], "probes": [...]}` -> full control
    """
    if raw is None or raw is True:
        return {"enabled": True, "monitors": None, "probes": None}
    if raw is False:
        return {"enabled": False, "monitors": [], "probes": []}
    if isinstance(raw, str):
        name = raw.strip()
        return {"enabled": True, "monitors": [name] if name else [], "probes": None}
    if isinstance(raw, (list, tuple)):
        if not all(isinstance(x, str) for x in raw):
            raise ValueError("x_monitor list must contain monitor name strings.")
        return {"enabled": True, "monitors": [x.strip() for x in raw if x.strip()], "probes": None}
    if isinstance(raw, dict):
        enabled = bool(raw.get("enabled", True))
        if not enabled:
            return {"enabled": False, "monitors": [], "probes": []}
        mons_raw = raw.get("monitors")
        if mons_raw is None:
            mons: list[str] | None = None
        elif isinstance(mons_raw, str):
            mons = [mons_raw.strip()] if mons_raw.strip() else []
        elif isinstance(mons_raw, (list, tuple)) and all(isinstance(x, str) for x in mons_raw):
            mons = [x.strip() for x in mons_raw if x.strip()]
        else:
            raise ValueError("x_monitor.monitors must be a string or list of monitor name strings.")

        probes_raw = raw.get("probes")
        if probes_raw is None:
            probes: list[str] | None = None
        elif isinstance(probes_raw, str):
            probes = [probes_raw.strip()] if probes_raw.strip() else []
        elif isinstance(probes_raw, (list, tuple)) and all(isinstance(x, str) for x in probes_raw):
            probes = [x.strip() for x in probes_raw if x.strip()]
        else:
            raise ValueError("x_monitor.probes must be a string or list of probe name strings.")

        return {"enabled": True, "monitors": mons, "probes": probes}

    raise ValueError("Invalid x_monitor option: expected bool, monitor name/list, or object.")


def filter_xmonitor_payload(
    payload: dict[str, Any] | None,
    spec: Any,
    *,
    known_monitors: Sequence[str] | None = None,
) -> dict[str, Any] | None:
    """Filter an `x_monitor` payload according to a per-request selection spec."""
    parsed = spec if (isinstance(spec, dict) and "enabled" in spec and "monitors" in spec and "probes" in spec) else parse_xmonitor_request_spec(spec)
    if not parsed["enabled"]:
        return None
    if payload is None:
        return None

    req_mons: list[str] | None = parsed["monitors"]
    req_probes: list[str] | None = parsed["probes"]
    if req_mons is None and req_probes is None:
        return payload

    out = dict(payload)
    extra_warnings: list[str] = []

    # 1. Monitor-level selection (for CompositeMonitor payloads with `monitors` dict)
    raw_monitors = payload.get("monitors")
    if req_mons is not None:
        want_mons = set(req_mons)
        if isinstance(raw_monitors, dict):
            kept_monitors: dict[str, Any] = {}
            for mname, mval in raw_monitors.items():
                if mname in want_mons:
                    kept_monitors[mname] = mval
            known_set = set(known_monitors) if known_monitors is not None else set(raw_monitors.keys())
            for req_m in req_mons:
                if req_m not in kept_monitors and req_m not in known_set:
                    extra_warnings.append(f"unknown_monitor:{req_m}")

            # Rebuild top-level merged fields from ONLY kept monitors
            merged_probes: dict[str, Any] = {}
            merged_alerts: list[str] = []
            merged_warnings: list[str] = []
            abort_triggered = False
            max_risk: float | None = None
            any_ok = False
            for mname, mp in kept_monitors.items():
                if not isinstance(mp, dict):
                    continue
                if mp.get("status", "ok") == "ok":
                    any_ok = True
                if mp.get("abort_triggered"):
                    abort_triggered = True
                rp = mp.get("risk_prob")
                if isinstance(rp, (int, float)):
                    max_risk = float(rp) if max_risk is None else max(max_risk, float(rp))
                cp = mp.get("probes")
                if isinstance(cp, dict):
                    for k, v in cp.items():
                        key = k
                        if key in merged_probes:
                            key = f"{mname}:{k}"
                            suffix = 2
                            while key in merged_probes:
                                key = f"{mname}:{k}_{suffix}"
                                suffix += 1
                        merged_probes[key] = v
                for a in mp.get("alerts") or ():
                    if a not in merged_alerts:
                        merged_alerts.append(a)
                for w in mp.get("warnings") or ():
                    if w not in merged_warnings:
                        merged_warnings.append(w)

            out["monitors"] = kept_monitors
            out["probes"] = merged_probes
            out["alerts"] = merged_alerts
            out["warnings"] = merged_warnings
            out["abort_triggered"] = abort_triggered
            out["risk_prob"] = round(max_risk, 6) if max_risk is not None else None
            out["status"] = "ok" if any_ok else ("ok" if kept_monitors else "unavailable")
            stats = dict(payload.get("capture_stats") or {})
            stats["n_monitors"] = len(kept_monitors)
            stats["n_probes"] = len(merged_probes)
            out["capture_stats"] = stats
        elif known_monitors is not None:
            known_set = set(known_monitors)
            if not (want_mons & known_set):
                out["probes"] = {}
                out["alerts"] = []
                out["warnings"] = []
                out["abort_triggered"] = False
                out["risk_prob"] = None
                out["status"] = "unavailable"
                stats = dict(payload.get("capture_stats") or {})
                stats["n_probes"] = 0
                out["capture_stats"] = stats
            for req_m in req_mons:
                if req_m not in known_set:
                    extra_warnings.append(f"unknown_monitor:{req_m}")

    # 2. Probe-level selection
    if req_probes is not None:
        want_probes = set(req_probes)
        probes_dict = out.get("probes")
        if isinstance(probes_dict, dict):
            kept_probes = {
                k: v for k, v in probes_dict.items()
                if k in want_probes or (":" in k and k.split(":", 1)[1] in want_probes)
            }
            out["probes"] = kept_probes
            out["alerts"] = [k for k, v in kept_probes.items() if isinstance(v, dict) and v.get("alert")]
            probe_warns = [k for k, v in kept_probes.items() if isinstance(v, dict) and v.get("warn")]
            # Preserve any non-probe system warnings (e.g. prompt_state_missing)
            existing_probes_all = set(probes_dict.keys())
            non_probe_warns = [w for w in (out.get("warnings") or ()) if w not in existing_probes_all]
            out["warnings"] = list(dict.fromkeys([*non_probe_warns, *probe_warns]))
            probs = [
                float(v["prob"])
                for v in kept_probes.values()
                if isinstance(v, dict) and isinstance(v.get("prob"), (int, float))
            ]
            out["risk_prob"] = round(max(probs), 6) if probs else None
            if not out["alerts"]:
                out["abort_triggered"] = False
            stats = dict(out.get("capture_stats") or {})
            stats["n_probes"] = len(kept_probes)
            out["capture_stats"] = stats

        # Also filter nested monitor probe dicts if present
        if isinstance(out.get("monitors"), dict):
            new_mons: dict[str, Any] = {}
            for mname, mp in out["monitors"].items():
                if isinstance(mp, dict) and isinstance(mp.get("probes"), dict):
                    mp2 = dict(mp)
                    cp = {k: v for k, v in mp["probes"].items() if k in want_probes}
                    mp2["probes"] = cp
                    mp2["alerts"] = [k for k, v in cp.items() if isinstance(v, dict) and v.get("alert")]
                    mp2["warnings"] = [k for k, v in cp.items() if isinstance(v, dict) and v.get("warn")]
                    cprobs = [float(v["prob"]) for v in cp.values() if isinstance(v, dict) and isinstance(v.get("prob"), (int, float))]
                    mp2["risk_prob"] = round(max(cprobs), 6) if cprobs else None
                    new_mons[mname] = mp2
                else:
                    new_mons[mname] = mp
            out["monitors"] = new_mons

    if extra_warnings:
        cur_w = list(out.get("warnings") or [])
        for w in extra_warnings:
            if w not in cur_w:
                cur_w.append(w)
        out["warnings"] = cur_w

    return out


def parse_xsteer_request_spec(spec: Any, *, max_abs_alpha: float = 10.0) -> dict[str, float]:
    """Parse optional per-request `x_steer` dict mapping monitor/concept name -> steering strength `alpha`."""
    if spec is None or spec is False:
        return {}
    if not isinstance(spec, dict):
        raise ValueError("`x_steer` must be a JSON object mapping monitor name to numeric alpha (e.g. {'sycophancy': -1.5}).")
    out: dict[str, float] = {}
    for k, v in spec.items():
        name = str(k).strip()
        if not name:
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"`x_steer[{name!r}]` must be a finite number, got {type(v).__name__}")
        val = float(v)
        if not (-float(max_abs_alpha) <= val <= float(max_abs_alpha)):
            raise ValueError(f"`x_steer[{name!r}]={val}` out of safe range [-{max_abs_alpha}, {max_abs_alpha}]")
        if abs(val) > 1e-8:
            out[name] = val
    return out


def extract_steering_vectors(monitor: Any) -> dict[str, dict[int, np.ndarray]]:
    """Extract `{monitor_name: {layer_idx: unit_vector_f32}}` from a single or `CompositeMonitor`.

    Checks `mon.steer_vectors` first (explicit causal mean-difference directions stored on the
    monitor or loaded from checkpoint metadata), then falls back to per-layer normalized rows of
    `mon.weight` (`[L, d]`) for linear streaming monitors.
    """
    items: list[tuple[str, Any, list[int]]]
    if isinstance(monitor, CompositeMonitor):
        items = list(monitor._children)
    elif monitor is not None:
        mname = str(getattr(monitor, "name", type(monitor).__name__))
        items = [(mname, monitor, [int(l) for l in getattr(monitor, "tapped_layers", [])])]
    else:
        return {}

    out: dict[str, dict[int, np.ndarray]] = {}
    for name, mon, layers in items:
        sv_attr = getattr(mon, "steer_vectors", None)
        if isinstance(sv_attr, dict) and sv_attr:
            per_l: dict[int, np.ndarray] = {}
            for lk, vec in sv_attr.items():
                arr = vec.detach().cpu().float().numpy() if isinstance(vec, torch.Tensor) else np.asarray(vec, dtype=np.float32)
                arr = arr.reshape(-1)
                nrm = float(np.linalg.norm(arr))
                if nrm > 1e-8 and np.isfinite(nrm):
                    # Preserve calibrated CAA magnitude (mu_pos - mu_neg) so alpha=+-1.0 is natural across models
                    per_l[int(lk)] = arr.astype(np.float32)
            if per_l:
                out[name] = per_l
                continue

        # Fallback: unit-normalized per-layer linear weight vectors (e.g. LinearStreamingMonitor)
        w_attr = getattr(mon, "weight", None)
        if isinstance(w_attr, torch.Tensor) and w_attr.ndim == 2 and len(layers) == w_attr.shape[0]:
            w_np = w_attr.detach().cpu().float().numpy()
            per_l = {}
            for li, layer_id in enumerate(layers):
                v = w_np[li]
                nrm = float(np.linalg.norm(v))
                if nrm > 1e-8:
                    per_l[int(layer_id)] = (v / nrm).astype(np.float32)
            if per_l:
                out[name] = per_l
    return out
