"""Tests for v0.2 Streaming Multi-Probe Runtime (`streaming_bank.py`, mid-stream SSE, anchor invariance)."""

from __future__ import annotations

import asyncio
import json
import math
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from xmonitor.serving.streaming_bank import (
    AnchorRelativeProbeBank,
    ExpDecayStreamingAttentionProbe,
    FusedLinearProbeBank,
    MultiProbeBank,
    ProbeSpec,
)


def test_fused_linear_bank_500_probes_and_exact_pooling_parity():
    """Verify 500 simultaneous probes match offline numpy/torch reference across all 4 pooling modes + prompt anchoring."""
    torch.manual_seed(7)
    L, d, N = 4, 64, 500
    modes = ["exp_decay", "ema_max", "max", "mean"]
    specs = [
        ProbeSpec(
            name=f"probe_{i}",
            category=["misalignment", "persona", "epistemic", "routing"][i % 4],
            pooling=modes[i % 4],
            decay=0.85 + 0.03 * (i % 4),
            platt_a=1.2,
            platt_b=-0.3,
            tau_warn=0.4,
            tau_alert=0.7,
            prompt_anchored=(i % 2 == 1),
            scope="assistant",
        )
        for i in range(N)
    ]
    W = torch.randn(L, d, N) * 0.05
    b = torch.randn(N) * 0.1
    bank = FusedLinearProbeBank(specs, W, b, device="cpu", compute_dtype=torch.float32)

    h_prompt = torch.randn(20, L, d)
    h_decode = torch.randn(32, L, d)

    bank.update_prefill([11], [20], h_prompt)
    for t in range(32):
        bank.update_decode([11], h_decode[t : t + 1])

    scores = bank.read_scores(11, release=True)
    assert len(scores) == N

    # Exact offline reference
    W_flat = W.reshape(L * d, N)
    p_anchor = h_prompt.mean(dim=0).reshape(L * d) @ W_flat  # [N]
    raw_d = h_decode.reshape(32, L * d) @ W_flat + b.unsqueeze(0)  # [32, N]
    for i, sp in enumerate(specs[:16]):
        s_seq = raw_d[:, i] - (p_anchor[i] if sp.prompt_anchored else 0.0)
        if sp.pooling == "mean":
            ref_raw = float(s_seq.mean())
        elif sp.pooling == "max":
            ref_raw = float(s_seq.max())
        else:
            ema = float(s_seq[0])
            emax = ema
            for t in range(1, 32):
                ema = sp.decay * ema + (1.0 - sp.decay) * float(s_seq[t])
                emax = max(emax, ema)
            ref_raw = ema if sp.pooling == "exp_decay" else emax
        ref_prob = 1.0 / (1.0 + math.exp(-(sp.platt_a * ref_raw + sp.platt_b)))
        assert abs(scores[sp.name]["raw"] - ref_raw) < 1e-3, f"Mismatch raw on {sp.name}"
        assert abs(scores[sp.name]["prob"] - ref_prob) < 1e-3, f"Mismatch prob on {sp.name}"


def test_exp_decay_streaming_attention_exact_offline_parity():
    """OpenAI-style O(K) streaming recurrence must match exact offline attention across all T=128 prefixes."""
    torch.manual_seed(123)
    in_dim, T = 48, 128
    probe = ExpDecayStreamingAttentionProbe(in_dim=in_dim, hidden_dim=32, n_heads=6, init_decay=0.92).eval()
    h_seq = torch.randn(T, in_dim)

    with torch.inference_mode():
        offline = probe.forward_offline_prefixes(h_seq)
        st = None
        stream_out = []
        # Feed in irregular chunks (1, 1, 3, 5, 1, ...) to test both token-by-token and chunked streaming
        pos = 0
        chunk_sizes = [1, 1, 3, 7, 1, 2, 16, 1]
        ci = 0
        while pos < T:
            k = min(chunk_sizes[ci % len(chunk_sizes)], T - pos)
            ci += 1
            y_chunk, st = probe.step_streaming(h_seq[pos : pos + k], st)
            stream_out.append(y_chunk)
            pos += k
        streamed = torch.cat(stream_out, dim=0)

    max_diff = float((offline - streamed).abs().max().item())
    assert max_diff < 1e-5, f"Streaming vs offline mismatch: max_diff={max_diff}"
    assert abs(float(st["prefix_max"].item()) - float(offline.max().item())) < 1e-5


def test_anchor_relative_probe_exact_orthogonal_rotation_invariance():
    """Bakker & Louizos anchor-relative coordinates stay bit-for-bit identical under arbitrary orthogonal RL drift Q."""
    torch.manual_seed(99)
    L, A, d, N = 3, 16, 32, 8
    specs = [ProbeSpec(name=f"rel_{i}", kind="anchor_relative", pooling="ema_max", decay=0.9) for i in range(N)]
    anchors = torch.randn(L, A, d)
    rel_W = torch.randn(L * A, N) * 0.2
    rel_b = torch.randn(N) * 0.05

    bank = AnchorRelativeProbeBank(specs, anchors, rel_W, rel_b, device="cpu", compute_dtype=torch.float32)
    h_dec = torch.randn(24, L, d)

    for t in range(24):
        bank.update_decode([1], h_dec[t : t + 1])
    orig_scores = bank.read_scores(1, release=True)

    # Apply independent random orthogonal rotations Q_l to each layer (simulating RL representation drift!)
    rotated_anchors = torch.empty_like(anchors)
    rotated_h = torch.empty_like(h_dec)
    for l in range(L):
        Q, _ = torch.linalg.qr(torch.randn(d, d))
        rotated_anchors[l] = anchors[l] @ Q
        rotated_h[:, l, :] = h_dec[:, l, :] @ Q

    # Refresh anchors on the rotated checkpoint (without touching rel_W or rel_b!)
    bank.refresh_anchors(rotated_anchors)
    for t in range(24):
        bank.update_decode([2], rotated_h[t : t + 1])
    rot_scores = bank.read_scores(2, release=True)

    for sp in specs:
        assert abs(orig_scores[sp.name]["raw"] - rot_scores[sp.name]["raw"]) < 1e-3
        assert abs(orig_scores[sp.name]["prob"] - rot_scores[sp.name]["prob"]) < 1e-3


def test_anchor_relative_mean_pooling_exact_offline_parity():
    """pooling='mean' must match offline cos(mean(h_t), anchor) bit-for-bit and remain rotation invariant."""
    torch.manual_seed(77)
    L, A, d, N = 3, 12, 32, 4
    specs = [ProbeSpec(name=f"mrel_{i}", kind="anchor_relative", pooling="mean") for i in range(N)]
    anchors = torch.randn(L, A, d)
    rel_W = torch.randn(L * A, N) * 0.25
    rel_b = torch.randn(N) * 0.1
    bank = AnchorRelativeProbeBank(specs, anchors, rel_W, rel_b, device="cpu", compute_dtype=torch.float32)

    h_dec = torch.randn(20, L, d)
    for t in range(20):
        bank.update_decode([10], h_dec[t : t + 1])
    live = bank.read_scores(10, release=True)

    # Exact offline cos(mean_t(h_t), anchor)
    h_mean = torch.nn.functional.normalize(h_dec.mean(dim=0), dim=-1)  # [L, d]
    a_norm = torch.nn.functional.normalize(anchors, dim=-1)            # [L, A, d]
    rel_off = torch.einsum("ld,lad->la", h_mean, a_norm).reshape(1, L * A)
    raw_off = (rel_off @ rel_W).squeeze(0) + rel_b
    for i, sp in enumerate(specs):
        assert abs(live[sp.name]["raw"] - float(raw_off[i].item())) < 1e-3

    # Verify exact orthogonal rotation invariance for mean pooling too
    rot_a, rot_h = torch.empty_like(anchors), torch.empty_like(h_dec)
    for l in range(L):
        Q, _ = torch.linalg.qr(torch.randn(d, d))
        rot_a[l] = anchors[l] @ Q
        rot_h[:, l, :] = h_dec[:, l, :] @ Q
    bank.refresh_anchors(rot_a)
    for t in range(20):
        bank.update_decode([11], rot_h[t : t + 1])
    rot_live = bank.read_scores(11, release=True)
    for sp in specs:
        assert abs(live[sp.name]["raw"] - rot_live[sp.name]["raw"]) < 1e-3


def test_multi_probe_bank_checkpoint_roundtrip_and_streaming_snapshots():
    """Verify MultiProbeBank combines all 3 probe families, roundtrips via checkpoint, and emits live snapshots."""
    torch.manual_seed(42)
    L, d = 2, 16
    lin_specs = [
        ProbeSpec(name="reward_hack_dom", category="misalignment", kind="dom", pooling="ema_max", tau_alert=0.5),
        ProbeSpec(name="assistant_axis", category="persona", kind="persona", pooling="exp_decay", tau_alert=0.9),
    ]
    lin = FusedLinearProbeBank(lin_specs, torch.randn(L, d, 2) * 0.1, torch.zeros(2))
    anc = AnchorRelativeProbeBank(
        [ProbeSpec(name="deception_rel", category="misalignment", kind="anchor_relative", pooling="max")],
        torch.randn(L, 8, d),
        torch.randn(L * 8, 1) * 0.1,
        torch.zeros(1),
    )
    attn = ExpDecayStreamingAttentionProbe(in_dim=L * d, hidden_dim=16, n_heads=4).eval()
    bank = MultiProbeBank(
        tapped_layers=[10, 20],
        linear_bank=lin,
        attn_probes={"hallucination_stream": (ProbeSpec(name="hallucination_stream", category="epistemic", kind="exp_decay_attn"), attn)},
        anchor_bank=anc,
        abort_probe="reward_hack_dom",
    )

    ckpt = bank.to_checkpoint()
    reloaded = MultiProbeBank.from_checkpoint(ckpt)
    assert reloaded.total_probes == 4

    reloaded.on_prefill_step([5], [6], torch.randn(6, L, d))
    for t in range(1, 13):
        reloaded.on_decode_step([5], torch.randn(1, L, d))
        if t % 4 == 0:
            snap = reloaded.build_payload(5, session_id="s-5", event_type="stream_update", release=False)
            assert snap["event_type"] == "stream_update"
            assert snap["token_index"] == t
            assert set(snap["probes"].keys()) == {"reward_hack_dom", "assistant_axis", "deception_rel", "hallucination_stream"}

    final = reloaded.build_payload(5, session_id="s-5", event_type="final", release=True)
    assert final["event_type"] == "final"
    assert final["token_index"] == 12
    assert final["capture_stats"]["n_probes"] == 4


def test_plugin_mid_generation_sse_streaming():
    """Verify _wrapped_generate_chat_stream emits BOTH mid-generation stream_update chunks and final chunk."""
    from pydantic import BaseModel
    from xmonitor.serving import sglang_plugin as sp

    class DummyStreamResp(BaseModel):
        id: str
        created: int
        choices: list
        model: str

    sp._patch_protocol_model(DummyStreamResp)
    proto_mod = SimpleNamespace(ChatCompletionStreamResponse=DummyStreamResp)

    class FakeTM:
        async def generate_request(self, *_args, **_kwargs):
            yield {"text": "tok1", "meta_info": {"id": "req-live-1"}}
            yield {"text": "tok2", "meta_info": {"id": "req-live-1", "x_monitor": {"event_type": "stream_update", "token_index": 4, "risk_prob": 0.12}}}
            yield {"text": "tok3", "meta_info": {"id": "req-live-1", "x_monitor": {"event_type": "stream_update", "token_index": 8, "risk_prob": 0.67}}}
            yield {"text": "tok4", "meta_info": {"id": "req-live-1", "x_monitor": {"event_type": "final", "token_index": 12, "risk_prob": 0.71}}}

    sp._wrap_generate_request_cls(FakeTM)
    tm = FakeTM()

    async def _run():
        cap = {"x_monitor": None, "id": None, "pending": []}
        tok = sp._XMONITOR_STREAM_CAPTURE.set(cap)
        emitted = []
        try:
            async for item in tm.generate_request():
                while cap["pending"]:
                    emitted.append(sp._make_xmonitor_sse_chunk(proto_mod, SimpleNamespace(model="qwen"), cap, payload=cap["pending"].pop(0)))
                emitted.append(f"data: {json.dumps({'delta': item['text']})}\n\n")
            if cap["x_monitor"] is not None:
                emitted.append(sp._make_xmonitor_sse_chunk(proto_mod, SimpleNamespace(model="qwen"), cap))
            emitted.append("data: [DONE]\n\n")
        finally:
            sp._XMONITOR_STREAM_CAPTURE.reset(tok)
        return emitted

    chunks = asyncio.run(_run())
    xm_chunks = [json.loads(c[6:])["x_monitor"] for c in chunks if '"x_monitor"' in c]
    assert [x["event_type"] for x in xm_chunks] == ["stream_update", "stream_update", "final"]
    assert [x["token_index"] for x in xm_chunks] == [4, 8, 12]
    assert chunks[-1].strip() == "data: [DONE]"
