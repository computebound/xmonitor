"""Tests for custom `StreamingMonitor` subclasses, `save_custom_monitor`, and `load_monitor`."""

from __future__ import annotations

import pathlib
import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn

from xmonitor import StreamingMonitor, is_custom_monitor_spec, load_monitor, save_custom_monitor


class _TinyMLPMonitor(StreamingMonitor):
    def __init__(self, tapped_layers: list[int], d_model: int, device: str | torch.device = "cpu") -> None:
        self.device = torch.device(device)
        self.tapped_layers = list(tapped_layers)
        self.d_model = int(d_model)
        self.net = nn.Sequential(nn.Linear(len(tapped_layers) * d_model, 16), nn.ReLU(), nn.Linear(16, 1)).to(self.device)
        self._last: dict[int, float] = {}
        self._decode_counts: dict[int, int] = {}

    @torch.inference_mode()
    def on_decode_step(self, slot_ids, h_stacked):
        x = h_stacked.to(self.device, dtype=torch.float32).reshape(len(slot_ids), -1)
        out = self.net(x).squeeze(-1)
        for i, sid in enumerate(slot_ids):
            self._last[int(sid)] = float(out[i].item())
            self._decode_counts[int(sid)] = self._decode_counts.get(int(sid), 0) + 1

    def build_payload(self, slot_id, *, session_id="", event_type="final", release=True, **kwargs):
        s = int(slot_id)
        val = self._last.get(s, 0.0)
        n = self._decode_counts.get(s, 0)
        if release:
            self.release_slot(s)
        return {"session_id": session_id, "event_type": event_type, "token_index": n, "score": val}

    def release_slot(self, slot_id):
        s = int(slot_id)
        self._last.pop(s, None)
        self._decode_counts.pop(s, None)

    @classmethod
    def from_checkpoint(cls, ckpt, *, device="cpu"):
        mon = cls(tapped_layers=ckpt["tapped_layers"], d_model=ckpt["d_model"], device=device)
        mon.net.load_state_dict(ckpt["state_dict"])
        return mon


def test_custom_monitor_save_reload_and_file_spec(tmp_path: pathlib.Path):
    torch.manual_seed(0)
    mon = _TinyMLPMonitor(tapped_layers=[1, 3], d_model=8)
    ckpt_path = tmp_path / "tiny_mlp.pt"
    spec_path = f"{pathlib.Path(__file__).resolve()}:_TinyMLPMonitor"

    assert is_custom_monitor_spec(spec_path)
    assert not is_custom_monitor_spec(str(ckpt_path))

    save_custom_monitor(
        ckpt_path,
        monitor_class=spec_path,
        tapped_layers=[1, 3],
        d_model=8,
        state_dict=mon.net.state_dict(),
    )

    # 1. Self-describing .pt reload
    loaded, layers, mname = load_monitor(ckpt_path, device="cpu")
    assert layers == [1, 3]
    assert mname == "custom:_TinyMLPMonitor"

    # 2. Direct file.py:Class@weights.pt reload
    loaded2, layers2, _ = load_monitor(f"{spec_path}@{ckpt_path}", device="cpu")
    assert layers2 == [1, 3]

    h = torch.randn((2, 2, 8))
    loaded.on_decode_step([10, 11], h)
    loaded2.on_decode_step([10, 11], h)
    assert loaded.decode_count(10) == 1
    p1 = loaded.build_payload(10, session_id="s10", event_type="final", release=True, cuda_graph_captured=True)
    p2 = loaded2.build_payload(10, session_id="s10", event_type="final", release=True)
    assert abs(p1["score"] - p2["score"]) < 1e-6
    assert loaded.decode_count(10) == 0


def test_tutorial_script_end_to_end(tmp_path: pathlib.Path):
    """Verify examples/build_your_own_monitor.py runs cleanly and matches offline scores."""
    import subprocess
    import sys

    script = pathlib.Path(__file__).resolve().parents[1] / "examples" / "build_your_own_monitor.py"
    out_pt = tmp_path / "gru_demo.pt"
    proc = subprocess.run(
        [sys.executable, str(script), "--out", str(out_pt), "--epochs", "10"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out_pt.exists()
    assert "Reloaded custom:StreamingGRUMonitor" in proc.stdout
