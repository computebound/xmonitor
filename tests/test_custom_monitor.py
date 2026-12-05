"""Tests for custom `StreamingMonitor` subclasses, `save_custom_monitor`, and `load_monitor`."""

from __future__ import annotations

import pathlib
import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn

from xmonitor import (
    CompositeMonitor,
    StreamingMonitor,
    describe_monitor,
    filter_xmonitor_payload,
    is_custom_monitor_spec,
    load_monitor,
    parse_xmonitor_request_spec,
    save_custom_monitor,
)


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


def test_composite_monitor_heterogeneous_layers_and_architectures(tmp_path: pathlib.Path):
    """Verify multiple independent monitors with DIFFERENT architectures and DIFFERENT layers
    run together through one union layer capture and receive exact layer slices.
    """
    from xmonitor import CompositeMonitor, FusedLinearProbeBank, MultiProbeBank, ProbeSpec

    torch.manual_seed(7)
    d = 8
    # Monitor A: MultiProbeBank tapping layers [1, 3]
    specs = [ProbeSpec(name="bank_probe", pooling="mean", tau_alert=0.5)]
    lin = FusedLinearProbeBank(specs, torch.randn(2, d, 1) * 0.2, torch.zeros(1))
    bank = MultiProbeBank(tapped_layers=[1, 3], linear_bank=lin, device="cpu")
    bank_path = tmp_path / "bank_1_3.pt"
    torch.save(bank.to_checkpoint(), bank_path)

    # Monitor B: custom MLP tapping layers [0, 2]
    mlp_b = _TinyMLPMonitor(tapped_layers=[0, 2], d_model=d)
    mlp_b_path = tmp_path / "mlp_0_2.pt"
    save_custom_monitor(
        mlp_b_path,
        monitor_class=f"{pathlib.Path(__file__).resolve()}:_TinyMLPMonitor",
        tapped_layers=[0, 2],
        d_model=d,
        state_dict=mlp_b.net.state_dict(),
    )

    # Monitor C: custom MLP tapping single layer [2]
    mlp_c = _TinyMLPMonitor(tapped_layers=[2], d_model=d)
    mlp_c_path = tmp_path / "mlp_2.pt"
    save_custom_monitor(
        mlp_c_path,
        monitor_class=f"{pathlib.Path(__file__).resolve()}:_TinyMLPMonitor",
        tapped_layers=[2],
        d_model=d,
        state_dict=mlp_c.net.state_dict(),
    )

    # Load all three together via aliased comma-separated spec!
    spec = f"safety={bank_path},early_mlp={mlp_b_path},mid_mlp={mlp_c_path}"
    comp, union_layers, mname = load_monitor(spec, device="cpu")
    assert isinstance(comp, CompositeMonitor)
    assert union_layers == [0, 1, 2, 3]
    assert mname == "composite(3)"

    # Feed union tensor [B=1, L_union=4, d=8] where each layer has distinct identifiable values
    h_union = torch.randn(1, 4, d)
    comp.on_prefill_step([0], [2], torch.zeros(2, 4, d))
    comp.on_decode_step([0], h_union)

    # Reference individual forward passes on each monitor's OWN exact layers
    mlp_b.on_decode_step([0], h_union[:, [0, 2], :])
    mlp_c.on_decode_step([0], h_union[:, [2], :])
    ref_b = mlp_b.build_payload(0, release=True)["score"]
    ref_c = mlp_c.build_payload(0, release=True)["score"]

    payload = comp.build_payload(0, session_id="multi-1", event_type="final", release=True)
    assert payload["capture_stats"]["n_monitors"] == 3
    assert payload["capture_stats"]["tapped_layers"] == [0, 1, 2, 3]
    assert set(payload["monitors"].keys()) == {"safety", "early_mlp", "mid_mlp"}
    assert "bank_probe" in payload["probes"]
    assert abs(payload["monitors"]["early_mlp"]["score"] - ref_b) < 1e-6
    assert abs(payload["monitors"]["mid_mlp"]["score"] - ref_c) < 1e-6
    assert comp.decode_count(0) == 0


def test_composite_monitor_deduplicates_colliding_aliases() -> None:
    d = 8
    m1 = _TinyMLPMonitor(tapped_layers=[0], d_model=d)
    m2 = _TinyMLPMonitor(tapped_layers=[1], d_model=d)
    m3 = _TinyMLPMonitor(tapped_layers=[2], d_model=d)

    # ["m", "m", "m_2"] must NOT collapse into ["m", "m_2", "m_2"]
    comp1 = CompositeMonitor([("m", m1, [0]), ("m", m2, [1]), ("m_2", m3, [2])])
    names1 = [name for name, _mon, _layers in comp1._children]
    assert len(set(names1)) == 3
    assert names1 == ["m", "m_2", "m_2_2"]
    assert len(comp1.monitors) == 3

    # Reverse order ["m_2", "m", "m"] must also stay unique
    comp2 = CompositeMonitor([("m_2", m1, [0]), ("m", m2, [1]), ("m", m3, [2])])
    names2 = [name for name, _mon, _layers in comp2._children]
    assert len(set(names2)) == 3
    assert names2 == ["m_2", "m", "m_3"]
    assert len(comp2.monitors) == 3


def test_describe_monitor_and_per_request_selection() -> None:
    from xmonitor import FusedLinearProbeBank, MultiProbeBank, ProbeSpec

    d = 8
    specs = [
        ProbeSpec(name="p_alpha", category="safety", kind="linear", pooling="mean", tau_warn=0.2, tau_alert=0.5),
        ProbeSpec(name="p_beta", category="persona", kind="linear", pooling="mean", tau_warn=0.2, tau_alert=0.5),
    ]
    bank = MultiProbeBank(
        tapped_layers=[1, 3],
        linear_bank=FusedLinearProbeBank(specs, torch.ones(2, d, 2) * 0.25, torch.tensor([0.5, -2.0]), device="cpu"),
        device="cpu",
    )
    mlp = _TinyMLPMonitor(tapped_layers=[0, 2], d_model=d)
    comp = CompositeMonitor([("probes", bank, [1, 3]), ("custom", mlp, [0, 2])])

    # 1. Model-scoped metadata description
    desc = describe_monitor(comp)
    assert desc["tapped_layers"] == [0, 1, 2, 3]
    assert [m["name"] for m in desc["monitors"]] == ["probes", "custom"]
    assert desc["monitors"][0]["probes"] == ["p_alpha", "p_beta"]
    assert desc["monitors"][1]["tapped_layers"] == [0, 2]

    # 2. Execution-time per-slot selection skips unselected child monitors
    comp.set_slot_monitors(7, ["custom"])
    h = torch.ones(1, 4, d)
    comp.on_prefill_step([7], [1], h)
    comp.on_decode_step([7], h)
    assert bank.decode_count(7) == 0
    assert mlp.decode_count(7) == 1
    p_custom = comp.build_payload(7, session_id="s7", event_type="final", release=True)
    assert list(p_custom["monitors"].keys()) == ["custom"]
    assert p_custom["capture_stats"]["n_monitors"] == 1

    # 3. Payload filtering: disable, monitor subset, probe subset, unknown monitor warning
    comp.on_prefill_step([8], [1], h)
    comp.on_decode_step([8], h)
    full = comp.build_payload(8, session_id="s8", event_type="final", release=True)

    assert filter_xmonitor_payload(full, False) is None
    assert filter_xmonitor_payload(full, {"enabled": False}) is None

    only_probes = filter_xmonitor_payload(full, ["probes"])
    assert only_probes is not None
    assert list(only_probes["monitors"].keys()) == ["probes"]
    assert set(only_probes["probes"].keys()) == {"p_alpha", "p_beta"}

    one_probe = filter_xmonitor_payload(full, {"monitors": ["probes"], "probes": ["p_beta"]})
    assert one_probe is not None
    assert list(one_probe["probes"].keys()) == ["p_beta"]
    assert one_probe["capture_stats"]["n_probes"] == 1

    typo = filter_xmonitor_payload(full, ["probes", "does_not_exist"])
    assert typo is not None
    assert "unknown_monitor:does_not_exist" in typo["warnings"]

    with pytest.raises(ValueError):
        parse_xmonitor_request_spec(12345)


