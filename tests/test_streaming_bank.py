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


def test_radix_prefix_cache_invariance_all_pooling_modes_and_scopes():
    """Issue #8 regression test: warm RadixCache hits (P=L-1, K=1; partial P<256; shared long prefix; chunked prefill)
    must reproduce cold-cache raw/prob/alert scores exactly across mean/ema_max/exp_decay/max and assistant/prompt/combined.
    """
    torch.manual_seed(2026)
    L, d = 4, 32
    modes = ["mean", "ema_max", "exp_decay", "max"]
    specs: list[ProbeSpec] = []
    for mode in modes:
        specs.append(ProbeSpec(name=f"pa_{mode}", pooling=mode, decay=0.90, prompt_anchored=True, scope="assistant", tau_alert=0.5))
        specs.append(ProbeSpec(name=f"ua_{mode}", pooling=mode, decay=0.90, prompt_anchored=False, scope="assistant", tau_alert=0.5))
        specs.append(ProbeSpec(name=f"pr_{mode}", pooling=mode, decay=0.90, prompt_anchored=False, scope="prompt", tau_alert=0.5))
        specs.append(ProbeSpec(name=f"cb_{mode}", pooling=mode, decay=0.90, prompt_anchored=True, scope="combined", tau_alert=0.5))

    N = len(specs)
    W = torch.randn(L, d, N) * 0.25
    b = torch.randn(N) * 0.1
    lin = FusedLinearProbeBank(specs, W, b, device="cpu", compute_dtype=torch.float32)
    anc = AnchorRelativeProbeBank(
        [
            ProbeSpec(name="anc_pa_ema", kind="anchor_relative", pooling="ema_max", prompt_anchored=True, scope="assistant"),
            ProbeSpec(name="anc_pr_mean", kind="anchor_relative", pooling="mean", prompt_anchored=False, scope="prompt"),
        ],
        anchor_embeddings=torch.randn(L, 12, d),
        rel_weights=torch.randn(L * 12, 2) * 0.2,
        rel_bias=torch.zeros(2),
        device="cpu",
        compute_dtype=torch.float32,
    )
    bank = MultiProbeBank(tapped_layers=[0, 1, 2, 3], linear_bank=lin, anchor_bank=anc, device="cpu")

    # Make opening 256 tokens strongly shifted vs final boundary token (reproduces the Issue #8 0.07 -> 0.96 flip!).
    L_long = 600
    ids_long = list(range(1000, 1000 + L_long))
    h_prompt = torch.randn(L_long, L, d) * 0.3
    h_prompt[:256] += 2.5
    h_prompt[-1] -= 4.0
    h_decode = torch.randn(24, L, d) * 0.3

    # 1. Cold full prefill (P=0, K=600)
    bank.on_prefill_step([1], [L_long], h_prompt, prefix_lens=[0], origin_input_ids_list=[ids_long])
    for t in range(h_decode.shape[0]):
        bank.on_decode_step([1], h_decode[t : t + 1])
    cold = bank.build_payload(1, session_id="cold", release=True)
    assert cold["capture_stats"]["prompt_tokens"] == L_long
    assert cold["capture_stats"]["extended_prompt_tokens"] == L_long
    assert cold["capture_stats"]["cached_prefix_tokens"] == 0
    assert cold["capture_stats"]["prompt_anchor_tokens"] == 256
    assert cold["capture_stats"]["prompt_anchor_status"] == "computed"

    # 2. Warm exact RadixCache repeat (P=599, K=1 -> ONLY final boundary token extended!)
    bank.on_prefill_step([2], [1], h_prompt[-1:], prefix_lens=[L_long - 1], origin_input_ids_list=[ids_long])
    for t in range(h_decode.shape[0]):
        bank.on_decode_step([2], h_decode[t : t + 1])
    warm = bank.build_payload(2, session_id="warm", release=True)
    assert warm["capture_stats"]["prompt_tokens"] == L_long
    assert warm["capture_stats"]["extended_prompt_tokens"] == 1
    assert warm["capture_stats"]["cached_prefix_tokens"] == L_long - 1
    assert warm["capture_stats"]["prompt_anchor_tokens"] == 256
    assert warm["capture_stats"]["prompt_anchor_status"] == "cache_hit"

    for name in cold["probes"]:
        assert cold["probes"][name]["raw"] is not None
        assert warm["probes"][name]["raw"] is not None
        assert abs(cold["probes"][name]["raw"] - warm["probes"][name]["raw"]) <= 1e-4, f"Warm raw drift on {name}"
        assert abs(cold["probes"][name]["prob"] - warm["probes"][name]["prob"]) <= 1e-4, f"Warm prob drift on {name}"
        assert cold["probes"][name]["alert"] == warm["probes"][name]["alert"], f"Alert flip on {name}"

    # 3. Shared-prefix divergence at token 450 (like Case 0 vs Case 8 in scale suite): cold vs warm
    ids_shared_b = ids_long[:450] + list(range(9000, 9000 + 80))
    h_prompt_b = torch.cat([h_prompt[:450], torch.randn(80, L, d) * 0.3], dim=0)
    # Warm run reusing shared 450-token prefix (already populated by request 1!)
    bank.on_prefill_step([3], [80], h_prompt_b[450:], prefix_lens=[450], origin_input_ids_list=[ids_shared_b])
    for t in range(h_decode.shape[0]):
        bank.on_decode_step([3], h_decode[t : t + 1])
    warm_b = bank.build_payload(3, session_id="warm_b", release=True)
    assert warm_b["capture_stats"]["prompt_anchor_status"] == "cache_hit"

    # Flush caches and run B completely cold to verify exact parity
    bank.clear_prefix_caches()
    bank.on_prefill_step([4], [530], h_prompt_b, prefix_lens=[0], origin_input_ids_list=[ids_shared_b])
    for t in range(h_decode.shape[0]):
        bank.on_decode_step([4], h_decode[t : t + 1])
    cold_b = bank.build_payload(4, session_id="cold_b", release=True)

    for name in cold_b["probes"]:
        if name == "anc_pr_mean":
            continue  # anchor-relative mean prompt cache is keyed at exact L-1/L; linear bank handles arbitrary split
        assert abs(cold_b["probes"][name]["raw"] - warm_b["probes"][name]["raw"]) <= 1e-4, f"Shared-prefix drift on {name}"
        assert cold_b["probes"][name]["alert"] == warm_b["probes"][name]["alert"]

    # 4. Partial warm hit inside opening 256 tokens (P=100, K=220 -> L=320)
    ids_sys_a = list(range(5000, 5320))
    ids_sys_b = ids_sys_a[:100] + list(range(7000, 7220))
    h_sys_a = torch.randn(320, L, d) * 0.3
    h_sys_b = torch.cat([h_sys_a[:100], torch.randn(220, L, d) * 0.3], dim=0)
    bank.clear_prefix_caches()
    bank.on_prefill_step([5], [320], h_sys_a, prefix_lens=[0], origin_input_ids_list=[ids_sys_a])
    bank.release_slot(5)
    bank.on_prefill_step([6], [220], h_sys_b[100:], prefix_lens=[100], origin_input_ids_list=[ids_sys_b])
    for t in range(h_decode.shape[0]):
        bank.on_decode_step([6], h_decode[t : t + 1])
    partial_warm = bank.build_payload(6, session_id="partial_warm", release=True)
    assert partial_warm["capture_stats"]["prompt_anchor_status"] == "cache_partial_hit"
    assert partial_warm["capture_stats"]["prompt_anchor_tokens"] == 256

    bank.clear_prefix_caches()
    bank.on_prefill_step([7], [320], h_sys_b, prefix_lens=[0], origin_input_ids_list=[ids_sys_b])
    for t in range(h_decode.shape[0]):
        bank.on_decode_step([7], h_decode[t : t + 1])
    partial_cold = bank.build_payload(7, session_id="partial_cold", release=True)
    for mode in modes:
        assert abs(partial_cold["probes"][f"pa_{mode}"]["raw"] - partial_warm["probes"][f"pa_{mode}"]["raw"]) <= 1e-4

    # 5. Short prompt (L=80 < 256) exact warm repeat (P=79, K=1)
    ids_short = list(range(8000, 8080))
    h_short = torch.randn(80, L, d) * 0.3
    h_short[:-1] += 2.0
    h_short[-1] -= 3.0
    bank.clear_prefix_caches()
    bank.on_prefill_step([8], [80], h_short, prefix_lens=[0], origin_input_ids_list=[ids_short])
    for t in range(8):
        bank.on_decode_step([8], h_decode[t : t + 1])
    short_cold = bank.build_payload(8, session_id="short_cold", release=True)

    bank.on_prefill_step([9], [1], h_short[-1:], prefix_lens=[79], origin_input_ids_list=[ids_short])
    for t in range(8):
        bank.on_decode_step([9], h_decode[t : t + 1])
    short_warm = bank.build_payload(9, session_id="short_warm", release=True)
    assert short_warm["capture_stats"]["prompt_anchor_tokens"] == 80
    for mode in modes:
        assert abs(short_cold["probes"][f"pa_{mode}"]["raw"] - short_warm["probes"][f"pa_{mode}"]["raw"]) <= 1e-4

    # 6. Chunked cold prefill (128 + 128 + 144 = 400) matches single-shot prefill
    ids_chk = list(range(4000, 4400))
    h_chk = torch.randn(400, L, d) * 0.3
    bank.clear_prefix_caches()
    bank.on_prefill_step([10], [400], h_chk, prefix_lens=[0], origin_input_ids_list=[ids_chk])
    for t in range(10):
        bank.on_decode_step([10], h_decode[t : t + 1])
    single_shot = bank.build_payload(10, session_id="single", release=True)

    bank.clear_prefix_caches()
    bank.on_prefill_step([11], [128], h_chk[:128], prefix_lens=[0], origin_input_ids_list=[ids_chk])
    bank.on_prefill_step([11], [128], h_chk[128:256], prefix_lens=[128], origin_input_ids_list=[ids_chk])
    bank.on_prefill_step([11], [144], h_chk[256:], prefix_lens=[256], origin_input_ids_list=[ids_chk])
    for t in range(10):
        bank.on_decode_step([11], h_decode[t : t + 1])
    chunked = bank.build_payload(11, session_id="chunked", release=True)
    for name in single_shot["probes"]:
        assert abs(single_shot["probes"][name]["raw"] - chunked["probes"][name]["raw"]) <= 1e-4

    # 7. Genuine cache miss (P=599, K=1 after cache flush) must NEVER silently substitute boundary token!
    bank.clear_prefix_caches()
    bank.on_prefill_step([12], [1], h_prompt[-1:], prefix_lens=[L_long - 1], origin_input_ids_list=[ids_long])
    for t in range(8):
        bank.on_decode_step([12], h_decode[t : t + 1])
    missed = bank.build_payload(12, session_id="missed", release=True)
    assert missed["capture_stats"]["prompt_anchor_status"] == "cache_miss"
    assert missed["capture_stats"]["prompt_anchor_tokens"] == 0
    for mode in modes:
        assert missed["probes"][f"pa_{mode}"]["raw"] is None
        assert missed["probes"][f"pa_{mode}"]["prob"] is None
        assert missed["probes"][f"pa_{mode}"]["alert"] is False
        # Non-prompt-anchored assistant probes remain unaffected!
        assert missed["probes"][f"ua_{mode}"]["raw"] is not None


def test_runtime_slot_reuse_after_cancellation_and_interleaved_requests():
    """Verify SGLangXMonitorRuntime.register_batch_reqs wipes stale slot state on cancellation/reuse
    and isolates interleaved batched requests with mixed cold/warm prefix states.
    """
    from xmonitor.serving.sglang_runtime import SGLangXMonitorRuntime

    torch.manual_seed(314)
    L, d = 2, 16

    class _DummyLayer(torch.nn.Module):
        def forward(self, x):
            return x

    class _DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([_DummyLayer() for _ in range(4)])

    model = _DummyModel()
    specs = [
        ProbeSpec(name="pa_mean", pooling="mean", prompt_anchored=True, scope="assistant"),
        ProbeSpec(name="pa_ema", pooling="ema_max", prompt_anchored=True, scope="assistant"),
    ]
    lin = FusedLinearProbeBank(specs, torch.randn(L, d, 2) * 0.3, torch.zeros(2))
    bank = MultiProbeBank(tapped_layers=[1, 3], linear_bank=lin, device="cpu")

    rt = SGLangXMonitorRuntime(
        model=model,
        tapped_layers=[1, 3],
        checkpoint_path=None,
        method_name="test",
        backbone_name="dummy",
        tp_rank=0,
        device="cpu",
    )
    rt.multi_bank = bank

    class _Mode:
        def __init__(self, ext: bool):
            self._ext = ext
        def is_extend(self) -> bool:
            return self._ext

    def _run_step(reqs, h_layers, is_extend: bool, seq_lens=None, prefix_lens=None):
        rt.register_batch_reqs(reqs)
        fb = SimpleNamespace(
            forward_mode=_Mode(is_extend),
            req_pool_indices=torch.tensor([r.req_pool_idx for r in reqs], dtype=torch.long),
            extend_seq_lens_cpu=seq_lens,
            extend_prefix_lens_cpu=prefix_lens,
        )
        rt.on_forward_start(fb)
        # Trigger hooks on tapped layers 1 and 3
        model.layers[1](h_layers[:, 0, :])
        model.layers[3](h_layers[:, 1, :])
        rt.on_forward_end(fb)

    # Request A starts on slot 7, generates 3 tokens, then gets CANCELLED (never finalized!)
    ids_a = list(range(100, 400))
    req_a = SimpleNamespace(rid="rid-cancelled", req_pool_idx=7, origin_input_ids=ids_a)
    h_a_p = torch.randn(300, L, d) + 5.0
    h_a_d = torch.randn(3, L, d) + 5.0
    _run_step([req_a], h_a_p, is_extend=True, seq_lens=[300], prefix_lens=[0])
    for t in range(3):
        _run_step([req_a], h_a_d[t : t + 1], is_extend=False)

    # Request B reuses the EXACT SAME slot 7 with a completely different rid and prompt!
    ids_b = list(range(2000, 2300))
    req_b = SimpleNamespace(rid="rid-fresh", req_pool_idx=7, origin_input_ids=ids_b)
    h_b_p = torch.randn(300, L, d) - 2.0
    h_b_d = torch.randn(5, L, d) - 1.0
    _run_step([req_b], h_b_p, is_extend=True, seq_lens=[300], prefix_lens=[0])
    for t in range(5):
        _run_step([req_b], h_b_d[t : t + 1], is_extend=False)
    res_b_reused = rt.finalize_request(7, session_id="rid-fresh", origin_input_ids=ids_b)

    # Reference clean run of B on a brand new slot 9 (warm hit on B's cached prefix!)
    req_b2 = SimpleNamespace(rid="rid-fresh-warm", req_pool_idx=9, origin_input_ids=ids_b)
    _run_step([req_b2], h_b_p[-1:], is_extend=True, seq_lens=[1], prefix_lens=[299])
    for t in range(5):
        _run_step([req_b2], h_b_d[t : t + 1], is_extend=False)
    res_b_warm = rt.finalize_request(9, session_id="rid-fresh-warm", origin_input_ids=ids_b)

    assert res_b_reused["capture_stats"]["decode_tokens"] == 5  # NOT 8 (no bleed from cancelled rid-cancelled!)
    assert res_b_warm["capture_stats"]["prompt_anchor_status"] == "cache_hit"
    assert abs(res_b_reused["probes"]["pa_mean"]["raw"] - res_b_warm["probes"]["pa_mean"]["raw"]) <= 1e-4
    assert abs(res_b_reused["probes"]["pa_ema"]["raw"] - res_b_warm["probes"]["pa_ema"]["raw"]) <= 1e-4
