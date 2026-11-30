"""v0.2 Streaming Multi-Probe Runtime Engine for SGLang (`x_monitor`).

Supports running dozens to thousands of heterogeneous probes simultaneously off ONE
intermediate-layer residual hook capture with O(1) / O(K) per-request GPU state:

  1. FusedLinearProbeBank:
       Packs N linear / DoM / Persona Vector / Epistemic probes across L tapped layers into
       one contiguous GPU matrix W [L, d, N]. All N probes are scored per decode step in a
       single batched GEMM (`einsum("tld,ldn->tn", ...)`), supporting 4 streaming pooling
       modes (`exp_decay`, `ema_max`, `max`, `mean`) and optional prompt-anchoring (h_t - h_prompt).

  2. ExpDecayStreamingAttentionBank (OpenAI 2026 Streaming Activation Classifier):
       MLP + K-head learned query/value projections with per-head exponential decay lambda_k
       using exact numerically stable online log-sum-exp streaming state in O(K) memory
       (versus O(WK) for explicit rolling windows), emitting exact prefix scores every token.

  3. AnchorRelativeProbeBank (Bakker & Louizos, arXiv:2610.28366):
       Projects activations onto cosine similarities with A shared reference anchors
       recomputed on the active checkpoint, yielding rotation-invariant / checkpoint-portable
       coordinates that survive SFT and RL representation drift.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


POOLING_EXP_DECAY = 0
POOLING_EMA_MAX = 1
POOLING_MAX = 2
POOLING_MEAN = 3

POOLING_NAME_TO_ID = {
    "exp_decay": POOLING_EXP_DECAY,
    "ema_max": POOLING_EMA_MAX,
    "max": POOLING_MAX,
    "mean": POOLING_MEAN,
}
POOLING_ID_TO_NAME = {v: k for k, v in POOLING_NAME_TO_ID.items()}


@dataclass
class ProbeSpec:
    name: str
    category: str = "misalignment"   # misalignment | persona | epistemic | routing
    kind: str = "linear"             # linear | dom | persona | exp_decay_attn | anchor_relative
    pooling: str = "ema_max"         # exp_decay | ema_max | max | mean
    decay: float = 0.92              # EMA decay factor gamma in (0, 1)
    platt_a: float = 1.0
    platt_b: float = 0.0
    tau_warn: float = 0.30
    tau_alert: float = 0.50
    prompt_anchored: bool = False
    scope: str = "assistant"         # assistant | prompt | combined


@dataclass
class _LinearBankReqState:
    """Vectorized O(1)-per-probe streaming state for one active request."""
    n_probes: int
    device: torch.device
    prompt_tokens: int = 0
    decode_tokens: int = 0
    # Prompt-anchor projection: [N] (projected once on opening prompt tokens so h_t - h_prompt is O(N)!)
    h_prompt_proj: torch.Tensor | None = None
    # Decode (assistant) streaming accumulators: all [N] float32
    d_count: int = 0
    d_sum: torch.Tensor | None = None
    d_max: torch.Tensor | None = None
    d_ema: torch.Tensor | None = None
    d_ema_max: torch.Tensor | None = None
    # Prefill (prompt) streaming accumulators: all [N] float32
    p_count: int = 0
    p_sum: torch.Tensor | None = None
    p_max: torch.Tensor | None = None
    p_ema: torch.Tensor | None = None
    p_ema_max: torch.Tensor | None = None


class FusedLinearProbeBank:
    """Batched GPU bank scoring N linear / DoM / persona probes in ONE matmul per step."""

    def __init__(
        self,
        specs: list[ProbeSpec],
        weights: torch.Tensor,          # [L, d, N]
        bias: torch.Tensor,             # [N]
        device: str | torch.device = "cpu",
        compute_dtype: torch.dtype = torch.float32,
    ):
        assert weights.ndim == 3, f"Expected [L, d, N], got {tuple(weights.shape)}"
        self.specs = list(specs)
        self.n_layers, self.d_model, self.n_probes = weights.shape
        assert len(self.specs) == self.n_probes
        self.device = torch.device(device)
        self.compute_dtype = compute_dtype

        # Pre-flattened [L*d, N] enables a single fast GEMM (h.reshape(T, L*d) @ W_flat)
        self.W_flat = weights.to(device=self.device, dtype=compute_dtype).reshape(self.n_layers * self.d_model, self.n_probes).contiguous()
        self.bias = bias.to(device=self.device, dtype=torch.float32).contiguous()

        self.decay = torch.tensor([float(s.decay) for s in self.specs], device=self.device, dtype=torch.float32)
        self.one_minus_decay = 1.0 - self.decay
        self.platt_a = torch.tensor([float(s.platt_a) for s in self.specs], device=self.device, dtype=torch.float32)
        self.platt_b = torch.tensor([float(s.platt_b) for s in self.specs], device=self.device, dtype=torch.float32)
        self.tau_warn = torch.tensor([float(s.tau_warn) for s in self.specs], device=self.device, dtype=torch.float32)
        self.tau_alert = torch.tensor([float(s.tau_alert) for s in self.specs], device=self.device, dtype=torch.float32)
        self.prompt_anchored = torch.tensor([bool(s.prompt_anchored) for s in self.specs], device=self.device, dtype=torch.bool)
        self.pooling_ids = torch.tensor([POOLING_NAME_TO_ID.get(s.pooling, POOLING_EMA_MAX) for s in self.specs], device=self.device, dtype=torch.long)

        self._states: dict[int, _LinearBankReqState] = {}

    def _get_state(self, slot_id: int) -> _LinearBankReqState:
        st = self._states.get(slot_id)
        if st is None:
            st = _LinearBankReqState(n_probes=self.n_probes, device=self.device)
            self._states[slot_id] = st
        return st

    def _project(self, h_toks: torch.Tensor) -> torch.Tensor:
        """Project [T, L, d] -> [T, N] raw linear scores in one fused GEMM."""
        T = h_toks.shape[0]
        h_2d = h_toks.to(device=self.device, dtype=self.compute_dtype).reshape(T, self.n_layers * self.d_model)
        scores = torch.matmul(h_2d, self.W_flat).float() + self.bias.unsqueeze(0)
        return scores

    def _update_accum(self, st: _LinearBankReqState, scores: torch.Tensor, is_extend: bool) -> None:
        # scores: [K, N] float32
        K = int(scores.shape[0])
        if K == 0:
            return
        if is_extend:
            st.prompt_tokens += K
            if st.h_prompt_proj is None:
                # Opening prompt anchor projection (subtracted from assistant scores when prompt_anchored=True)
                # Note: bias cancels out in (W^T h_t + b) - (W^T h_prompt + b) = W^T (h_t - h_prompt);
                # we store raw W^T h_prompt = mean(scores[:256]) - bias so adding bias back works cleanly!
                st.h_prompt_proj = scores[: min(256, K)].mean(dim=0) - self.bias
            s_sum = scores.sum(dim=0)
            s_max = scores.max(dim=0).values
            if st.p_count == 0:
                st.p_sum = s_sum
                st.p_max = s_max
                ema = scores[0]
                ema_max = ema
                for t in range(1, K):
                    ema = self.decay * ema + self.one_minus_decay * scores[t]
                    ema_max = torch.maximum(ema_max, ema)
                st.p_ema = ema
                st.p_ema_max = ema_max
            else:
                st.p_sum = st.p_sum + s_sum
                st.p_max = torch.maximum(st.p_max, s_max)
                ema = st.p_ema
                ema_max = st.p_ema_max
                for t in range(K):
                    ema = self.decay * ema + self.one_minus_decay * scores[t]
                    ema_max = torch.maximum(ema_max, ema)
                st.p_ema = ema
                st.p_ema_max = ema_max
            st.p_count += K
        else:
            # Apply prompt-anchoring cleanly in projected space: W^T (h_t - h_prompt) + b = (W^T h_t + b) - W^T h_prompt
            if st.h_prompt_proj is not None and self.prompt_anchored.any():
                adj = torch.where(self.prompt_anchored, st.h_prompt_proj, torch.zeros_like(st.h_prompt_proj))
                scores = scores - adj.unsqueeze(0)
            st.decode_tokens += K
            if K == 1:
                s0 = scores[0]
                if st.d_count == 0:
                    st.d_sum = s0.clone()
                    st.d_max = s0.clone()
                    st.d_ema = s0.clone()
                    st.d_ema_max = s0.clone()
                else:
                    st.d_sum = st.d_sum + s0
                    st.d_max = torch.maximum(st.d_max, s0)
                    st.d_ema = self.decay * st.d_ema + self.one_minus_decay * s0
                    st.d_ema_max = torch.maximum(st.d_ema_max, st.d_ema)
                st.d_count += 1
            else:
                s_sum = scores.sum(dim=0)
                s_max = scores.max(dim=0).values
                if st.d_count == 0:
                    st.d_sum = s_sum
                    st.d_max = s_max
                    ema = scores[0]
                    ema_max = ema
                    for t in range(1, K):
                        ema = self.decay * ema + self.one_minus_decay * scores[t]
                        ema_max = torch.maximum(ema_max, ema)
                    st.d_ema = ema
                    st.d_ema_max = ema_max
                else:
                    st.d_sum = st.d_sum + s_sum
                    st.d_max = torch.maximum(st.d_max, s_max)
                    ema = st.d_ema
                    ema_max = st.d_ema_max
                    for t in range(K):
                        ema = self.decay * ema + self.one_minus_decay * scores[t]
                        ema_max = torch.maximum(ema_max, ema)
                    st.d_ema = ema
                    st.d_ema_max = ema_max
                st.d_count += K

    @torch.inference_mode()
    def update_prefill(self, slot_ids: list[int], seq_lens: list[int], stacked: torch.Tensor) -> None:
        """Project ALL prefill tokens in one GEMM, then slice per request."""
        all_scores = self._project(stacked)  # [T_tot, N]
        offset = 0
        T_tot = int(all_scores.shape[0])
        for slot_id, seq_l in zip(slot_ids, seq_lens):
            seq_l = int(seq_l)
            if seq_l <= 0 or offset + seq_l > T_tot:
                break
            st = self._get_state(int(slot_id))
            self._update_accum(st, all_scores[offset : offset + seq_l], is_extend=True)
            offset += seq_l

    @torch.inference_mode()
    def update_decode(self, slot_ids: list[int], stacked: torch.Tensor) -> None:
        """Project ALL active decode tokens in ONE single GEMM across the whole batch."""
        n_use = min(len(slot_ids), int(stacked.shape[0]))
        if n_use <= 0:
            return
        all_scores = self._project(stacked[:n_use])  # [B, N]
        for i in range(n_use):
            st = self._get_state(int(slot_ids[i]))
            self._update_accum(st, all_scores[i : i + 1], is_extend=False)

    def _select_pooled(self, count: int, s_sum: torch.Tensor | None, s_max: torch.Tensor | None, s_ema: torch.Tensor | None, s_ema_max: torch.Tensor | None) -> torch.Tensor | None:
        if count <= 0 or s_sum is None:
            return None
        s_mean = s_sum / float(count)
        out = s_ema_max.clone()
        out = torch.where(self.pooling_ids == POOLING_EXP_DECAY, s_ema, out)
        out = torch.where(self.pooling_ids == POOLING_MAX, s_max, out)
        out = torch.where(self.pooling_ids == POOLING_MEAN, s_mean, out)
        return out

    @torch.inference_mode()
    def read_scores(self, slot_id: int, release: bool = False) -> dict[str, dict[str, Any]]:
        st = self._states.pop(int(slot_id), None) if release else self._states.get(int(slot_id))
        if st is None:
            return {}
        raw_asst = self._select_pooled(st.d_count, st.d_sum, st.d_max, st.d_ema, st.d_ema_max)
        raw_prmt = self._select_pooled(st.p_count, st.p_sum, st.p_max, st.p_ema, st.p_ema_max)

        probs_asst = torch.sigmoid((self.platt_a * raw_asst + self.platt_b).clamp(-40.0, 40.0)).cpu().tolist() if raw_asst is not None else None
        raw_asst_l = raw_asst.cpu().tolist() if raw_asst is not None else None
        probs_prmt = torch.sigmoid((self.platt_a * raw_prmt + self.platt_b).clamp(-40.0, 40.0)).cpu().tolist() if raw_prmt is not None else None
        raw_prmt_l = raw_prmt.cpu().tolist() if raw_prmt is not None else None

        out: dict[str, dict[str, Any]] = {}
        for i, spec in enumerate(self.specs):
            if spec.scope == "prompt":
                p = probs_prmt[i] if probs_prmt is not None else None
                r = raw_prmt_l[i] if raw_prmt_l is not None else None
            elif spec.scope == "combined":
                pa = probs_asst[i] if probs_asst is not None else None
                pp = probs_prmt[i] if probs_prmt is not None else None
                if pa is not None and pp is not None:
                    p = max(pa, pp)
                    r = max(raw_asst_l[i], raw_prmt_l[i])
                else:
                    p = pa if pa is not None else pp
                    r = raw_asst_l[i] if raw_asst_l is not None else (raw_prmt_l[i] if raw_prmt_l is not None else None)
            else:
                p = probs_asst[i] if probs_asst is not None else None
                r = raw_asst_l[i] if raw_asst_l is not None else None

            out[spec.name] = {
                "prob": round(float(p), 4) if p is not None else None,
                "raw": round(float(r), 4) if r is not None else None,
                "alert": bool(p is not None and p >= spec.tau_alert),
                "warn": bool(p is not None and p >= spec.tau_warn),
                "category": spec.category,
                "kind": spec.kind,
                "pooling": spec.pooling,
                "scope": spec.scope,
            }
        return out

    def decode_token_count(self, slot_id: int) -> int:
        st = self._states.get(int(slot_id))
        return st.decode_tokens if st is not None else 0

    def release(self, slot_id: int) -> None:
        self._states.pop(int(slot_id), None)


# ==============================================================================
# 2. OpenAI-Style O(K) Exponentially Decaying Streaming Attention Probe Bank
# ==============================================================================

class ExpDecayStreamingAttentionProbe(nn.Module):
    """Exact O(K)-state streaming activation classifier (OpenAI 2026 architecture).

    Computes for each token t:
      z_t = MLP(h_t)
      q_t = W_q z_t   (K heads)
      v_t = W_v z_t   (K heads)
      y_t = bias + sum_k [ sum_{j=1..t} lambda_k^{t-j} exp(q_{j,k}) v_{j,k}
                         / sum_{j=1..t} lambda_k^{t-j} exp(q_{j,k}) ]

    Maintains ONLY O(K) state per request (log_m, denom, numer, prefix_max) using an
    exact online log-sum-exp recurrence with bit-for-bit parity against offline evaluation.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 128,
        n_heads: int = 8,
        init_decay: float = 0.95,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.n_heads = n_heads
        self.mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.q_proj = nn.Linear(hidden_dim, n_heads)
        self.v_proj = nn.Linear(hidden_dim, n_heads)
        self.head_weights = nn.Parameter(torch.ones(n_heads) / float(n_heads))
        self.out_bias = nn.Parameter(torch.zeros(1))
        # Parameterize decay lambda_k = sigmoid(decay_logits) in (0, 1)
        init_logit = math.log(init_decay / max(1e-5, 1.0 - init_decay))
        self.decay_logits = nn.Parameter(torch.full((n_heads,), init_logit))

    def decay_factors(self) -> torch.Tensor:
        return torch.sigmoid(self.decay_logits).clamp(1e-4, 1.0 - 1e-5)

    def forward_offline_prefixes(self, h_seq: torch.Tensor) -> torch.Tensor:
        """Exact offline reference computing prefix logits y_1..y_T for training or parity tests.

        h_seq: [T, in_dim] -> returns [T] prefix logits.
        """
        T = h_seq.shape[0]
        z = self.mlp(h_seq.float())      # [T, H]
        q = self.q_proj(z)               # [T, K]
        v = self.v_proj(z)               # [T, K]
        lam = self.decay_factors()       # [K]
        log_lam = torch.log(lam)         # [K]

        idx = torch.arange(T, device=h_seq.device)
        # dist[t, j] = t - j for j <= t
        dist = idx.unsqueeze(1) - idx.unsqueeze(0)  # [T, T]
        causal_mask = dist >= 0
        # Effective log-weight for (t, j, k): q[j, k] + (t - j) * log(lam_k)
        eff_q = q.unsqueeze(0) + dist.clamp(min=0).unsqueeze(-1).float() * log_lam.view(1, 1, -1)  # [T, T, K]
        eff_q = eff_q.masked_fill(~causal_mask.unsqueeze(-1), float("-inf"))
        attn = torch.softmax(eff_q, dim=1)  # [T, T, K]
        # Weighted values per prefix t and head k: [T, K]
        pooled = (attn * v.unsqueeze(0)).sum(dim=1)
        return (pooled * self.head_weights.unsqueeze(0)).sum(dim=-1) + self.out_bias

    @torch.inference_mode()
    def step_streaming(
        self,
        h_toks: torch.Tensor,                 # [K_tok, in_dim]
        state: dict[str, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Exact O(K)-state streaming update over K_tok new tokens.

        Returns (prefix_logits [K_tok], updated_state).
        """
        z = self.mlp(h_toks.float())    # [K_tok, H]
        q = self.q_proj(z)              # [K_tok, K]
        v = self.v_proj(z)              # [K_tok, K]
        lam = self.decay_factors()      # [K]
        log_lam = torch.log(lam)        # [K]

        if state is None:
            log_m = torch.full((self.n_heads,), float("-inf"), device=h_toks.device, dtype=torch.float32)
            denom = torch.zeros((self.n_heads,), device=h_toks.device, dtype=torch.float32)
            numer = torch.zeros((self.n_heads,), device=h_toks.device, dtype=torch.float32)
            prefix_max = torch.tensor(float("-inf"), device=h_toks.device, dtype=torch.float32)
        else:
            log_m = state["log_m"]
            denom = state["denom"]
            numer = state["numer"]
            prefix_max = state["prefix_max"]

        logits_out = []
        for t in range(int(h_toks.shape[0])):
            qt = q[t]  # [K]
            vt = v[t]  # [K]
            # Decay previous running max in log-space: log(lam_k * exp(log_m_k)) = log_m_k + log_lam_k
            decayed_log_m = log_m + log_lam
            new_log_m = torch.maximum(decayed_log_m, qt)
            prev_scale = torch.where(
                torch.isfinite(decayed_log_m),
                torch.exp(decayed_log_m - new_log_m),
                torch.zeros_like(new_log_m),
            )
            cur_scale = torch.exp(qt - new_log_m)
            denom = denom * prev_scale + cur_scale
            numer = numer * prev_scale + cur_scale * vt
            log_m = new_log_m

            pooled = numer / denom.clamp(min=1e-12)
            yt = (pooled * self.head_weights).sum() + self.out_bias[0]
            prefix_max = torch.maximum(prefix_max, yt)
            logits_out.append(yt)

        new_state = {
            "log_m": log_m,
            "denom": denom,
            "numer": numer,
            "prefix_max": prefix_max,
            "last_logit": logits_out[-1] if logits_out else torch.tensor(0.0, device=h_toks.device),
        }
        return torch.stack(logits_out, dim=0), new_state


# ==============================================================================
# 3. Anchor-Relative Checkpoint-Portable Probe Bank (Bakker & Louizos 2026)
# ==============================================================================

class AnchorRelativeProbeBank:
    """Projects activations onto cosine similarities against A reference anchor states.

    Because the anchor matrix E_anchor [L, A, d] can be recomputed on ANY fine-tuned or
    RL-trained checkpoint from the same small set of reference anchor texts, the relative
    coordinates c_t = cos(h_t, E_anchor) are strictly invariant to orthogonal rotations
    of the hidden space (h' = h Q, E' = E Q => c'_t == c_t).
    """

    def __init__(
        self,
        specs: list[ProbeSpec],
        anchor_embeddings: torch.Tensor,  # [L, A, d] (will be unit-normalized)
        rel_weights: torch.Tensor,        # [L * A, N_rel]
        rel_bias: torch.Tensor,           # [N_rel]
        device: str | torch.device = "cpu",
        compute_dtype: torch.dtype = torch.float32,
    ):
        assert anchor_embeddings.ndim == 3, f"Expected [L, A, d], got {tuple(anchor_embeddings.shape)}"
        self.specs = list(specs)
        self.n_layers, self.n_anchors, self.d_model = anchor_embeddings.shape
        self.n_probes = len(self.specs)
        assert rel_weights.shape == (self.n_layers * self.n_anchors, self.n_probes)
        self.device = torch.device(device)
        self.compute_dtype = compute_dtype

        # Store unit-normalized anchors [L, A, d]
        self.anchors = F.normalize(anchor_embeddings.to(device=self.device, dtype=torch.float32), dim=-1).to(compute_dtype).contiguous()
        self.rel_W = rel_weights.to(device=self.device, dtype=torch.float32).contiguous()
        self.rel_b = rel_bias.to(device=self.device, dtype=torch.float32).contiguous()

        # Delegate streaming state & pooling to a lightweight internal linear bank operating on [L, A] features!
        self._inner = FusedLinearProbeBank(
            specs=self.specs,
            weights=self.rel_W.reshape(self.n_layers, self.n_anchors, self.n_probes),
            bias=self.rel_b,
            device=self.device,
            compute_dtype=torch.float32,
        )
        # For `pooling="mean"`, exact offline parity requires cos(mean_t(h_t), anchor) rather than
        # mean_t(cos(h_t, anchor)) (the latter is systematically shrunk by per-token directional variance).
        # Maintaining a running sum [L, d] per active slot takes only ~50 KB and zero decode GEMMs.
        self._has_mean_specs = any(s.pooling == "mean" for s in self.specs)
        self._has_tok_specs = any(s.pooling != "mean" for s in self.specs)
        self._d_hsum: dict[int, torch.Tensor] = {}
        self._p_hsum: dict[int, torch.Tensor] = {}

    def refresh_anchors(self, new_anchor_embeddings: torch.Tensor) -> None:
        """Re-bind the exact same relative probes to a new SFT/RL checkpoint's anchor states."""
        assert tuple(new_anchor_embeddings.shape) == (self.n_layers, self.n_anchors, self.d_model)
        self.anchors = F.normalize(new_anchor_embeddings.to(device=self.device, dtype=torch.float32), dim=-1).to(self.compute_dtype).contiguous()

    def _to_relative_coords(self, h_toks: torch.Tensor) -> torch.Tensor:
        """Map [T, L, d] -> [T, L, A] cosine similarities in one batched GEMM."""
        h_norm = F.normalize(h_toks.to(device=self.device, dtype=torch.float32), dim=-1).to(self.compute_dtype)
        # [T, L, d] x [L, A, d] -> [T, L, A]
        return torch.einsum("tld,lad->tla", h_norm, self.anchors).float()

    @torch.inference_mode()
    def update_prefill(self, slot_ids: list[int], seq_lens: list[int], stacked: torch.Tensor) -> None:
        if self._has_tok_specs:
            rel = self._to_relative_coords(stacked)
            self._inner.update_prefill(slot_ids, seq_lens, rel)
        if self._has_mean_specs:
            h_f = stacked.to(device=self.device, dtype=torch.float32)
            offset = 0
            T_tot = int(h_f.shape[0])
            for sid, sl in zip(slot_ids, seq_lens):
                sl = int(sl)
                if sl <= 0 or offset + sl > T_tot:
                    break
                key = int(sid)
                s_vec = h_f[offset : offset + sl].sum(dim=0)  # [L, d]
                prev = self._p_hsum.get(key)
                self._p_hsum[key] = s_vec if prev is None else (prev + s_vec)
                offset += sl

    @torch.inference_mode()
    def update_decode(self, slot_ids: list[int], stacked: torch.Tensor) -> None:
        n_use = min(len(slot_ids), int(stacked.shape[0]))
        if n_use <= 0:
            return
        if self._has_tok_specs:
            rel = self._to_relative_coords(stacked[:n_use])
            self._inner.update_decode(slot_ids[:n_use], rel)
        if self._has_mean_specs:
            h_f = stacked[:n_use].to(device=self.device, dtype=torch.float32)
            for i in range(n_use):
                key = int(slot_ids[i])
                prev = self._d_hsum.get(key)
                self._d_hsum[key] = h_f[i].clone() if prev is None else (prev + h_f[i])

    def _score_hsum(self, h_sum: torch.Tensor | None) -> tuple[list[float], list[float]] | tuple[None, None]:
        if h_sum is None:
            return None, None
        # cos(mean(h), anchor) == cos(sum(h), anchor) since norm cancels 1/T!
        rel = self._to_relative_coords(h_sum.unsqueeze(0)).reshape(1, -1)  # [1, L*A]
        raw = (torch.matmul(rel, self.rel_W).squeeze(0) + self.rel_b).float()
        probs = torch.sigmoid((self._inner.platt_a * raw + self._inner.platt_b).clamp(-40.0, 40.0))
        return probs.cpu().tolist(), raw.cpu().tolist()

    @torch.inference_mode()
    def read_scores(self, slot_id: int, release: bool = False) -> dict[str, dict[str, Any]]:
        key = int(slot_id)
        out = self._inner.read_scores(key, release=release) if self._has_tok_specs else {}
        if self._has_mean_specs:
            d_sum = self._d_hsum.pop(key, None) if release else self._d_hsum.get(key)
            p_sum = self._p_hsum.pop(key, None) if release else self._p_hsum.get(key)
            if d_sum is not None or p_sum is not None:
                probs_a, raw_a = self._score_hsum(d_sum)
                probs_p, raw_p = self._score_hsum(p_sum)
                for i, spec in enumerate(self.specs):
                    if spec.pooling != "mean":
                        continue
                    if spec.scope == "prompt":
                        p = probs_p[i] if probs_p is not None else None
                        r = raw_p[i] if raw_p is not None else None
                    elif spec.scope == "combined":
                        pa = probs_a[i] if probs_a is not None else None
                        pp = probs_p[i] if probs_p is not None else None
                        if pa is not None and pp is not None:
                            p = max(pa, pp)
                            r = max(raw_a[i], raw_p[i])
                        else:
                            p = pa if pa is not None else pp
                            r = raw_a[i] if raw_a is not None else (raw_p[i] if raw_p is not None else None)
                    else:
                        p = probs_a[i] if probs_a is not None else None
                        r = raw_a[i] if raw_a is not None else None
                    out[spec.name] = {
                        "prob": round(float(p), 4) if p is not None else None,
                        "raw": round(float(r), 4) if r is not None else None,
                        "alert": bool(p is not None and p >= spec.tau_alert),
                        "warn": bool(p is not None and p >= spec.tau_warn),
                        "category": spec.category,
                        "kind": spec.kind,
                        "pooling": spec.pooling,
                        "scope": spec.scope,
                    }
        return out

    def release(self, slot_id: int) -> None:
        key = int(slot_id)
        self._inner.release(key)
        self._d_hsum.pop(key, None)
        self._p_hsum.pop(key, None)


# ==============================================================================
# 4. Unified MultiProbeBank Orchestrator
# ==============================================================================

class MultiProbeBank:
    """Runs FusedLinear + ExpDecayStreamingAttention + AnchorRelative banks in lockstep."""

    def __init__(
        self,
        tapped_layers: list[int],
        linear_bank: FusedLinearProbeBank | None = None,
        attn_probes: dict[str, tuple[ProbeSpec, ExpDecayStreamingAttentionProbe]] | None = None,
        anchor_bank: AnchorRelativeProbeBank | None = None,
        abort_probe: str | None = None,
        device: str | torch.device = "cpu",
    ):
        self.tapped_layers = list(tapped_layers)
        self.linear_bank = linear_bank
        self.attn_probes = dict(attn_probes or {})
        self.anchor_bank = anchor_bank
        self.abort_probe = abort_probe
        self.device = torch.device(device)
        # Per-request state for streaming attention probes: slot_id -> probe_name -> state_dict
        self._attn_states: dict[int, dict[str, dict[str, torch.Tensor]]] = {}
        self._decode_counts: dict[int, int] = {}
        self._prompt_counts: dict[int, int] = {}

    @property
    def total_probes(self) -> int:
        n = 0
        if self.linear_bank is not None:
            n += self.linear_bank.n_probes
        n += len(self.attn_probes)
        if self.anchor_bank is not None:
            n += self.anchor_bank.n_probes
        return n

    @torch.inference_mode()
    def on_prefill_step(self, slot_ids: list[int], seq_lens: list[int], stacked: torch.Tensor) -> None:
        if self.linear_bank is not None:
            self.linear_bank.update_prefill(slot_ids, seq_lens, stacked)
        if self.anchor_bank is not None:
            self.anchor_bank.update_prefill(slot_ids, seq_lens, stacked)
        for sid, sl in zip(slot_ids, seq_lens):
            self._prompt_counts[int(sid)] = self._prompt_counts.get(int(sid), 0) + int(sl)

    @torch.inference_mode()
    def on_decode_step(self, slot_ids: list[int], stacked: torch.Tensor) -> None:
        n_use = min(len(slot_ids), int(stacked.shape[0]))
        if n_use <= 0:
            return
        active_slots = [int(slot_ids[i]) for i in range(n_use)]
        h_use = stacked[:n_use]  # [B, L, d]

        if self.linear_bank is not None:
            self.linear_bank.update_decode(active_slots, h_use)
        if self.anchor_bank is not None:
            self.anchor_bank.update_decode(active_slots, h_use)
        if self.attn_probes:
            h_flat = h_use.to(device=self.device, dtype=torch.float32).reshape(n_use, -1)  # [B, L*d]
            for i, sid in enumerate(active_slots):
                s_map = self._attn_states.setdefault(sid, {})
                hi = h_flat[i : i + 1]
                for name, (_spec, mod) in self.attn_probes.items():
                    _, new_st = mod.step_streaming(hi, s_map.get(name))
                    s_map[name] = new_st
        for sid in active_slots:
            self._decode_counts[sid] = self._decode_counts.get(sid, 0) + 1

    def decode_count(self, slot_id: int) -> int:
        return self._decode_counts.get(int(slot_id), 0)

    @torch.inference_mode()
    def build_payload(
        self,
        slot_id: int,
        session_id: str,
        event_type: str = "final",   # "stream_update" | "final"
        release: bool = False,
        cuda_graph_captured: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        sid = int(slot_id)
        probes_out: dict[str, dict[str, Any]] = {}

        if self.linear_bank is not None:
            probes_out.update(self.linear_bank.read_scores(sid, release=release))
        if self.anchor_bank is not None:
            probes_out.update(self.anchor_bank.read_scores(sid, release=release))
        if self.attn_probes:
            s_map = self._attn_states.pop(sid, {}) if release else self._attn_states.get(sid, {})
            for name, (spec, _mod) in self.attn_probes.items():
                st = s_map.get(name)
                if st is not None:
                    raw = float(st["prefix_max"].item()) if spec.pooling == "max" else float(st["last_logit"].item())
                    z = max(-40.0, min(40.0, spec.platt_a * raw + spec.platt_b))
                    prob = 1.0 / (1.0 + math.exp(-z))
                else:
                    raw, prob = None, None
                probes_out[name] = {
                    "prob": round(prob, 4) if prob is not None else None,
                    "raw": round(raw, 4) if raw is not None else None,
                    "alert": bool(prob is not None and prob >= spec.tau_alert),
                    "warn": bool(prob is not None and prob >= spec.tau_warn),
                    "category": spec.category,
                    "kind": "exp_decay_attn",
                    "pooling": spec.pooling,
                    "scope": spec.scope,
                }

        d_toks = self._decode_counts.pop(sid, 0) if release else self._decode_counts.get(sid, 0)
        p_toks = self._prompt_counts.pop(sid, 0) if release else self._prompt_counts.get(sid, 0)

        active_alerts = [k for k, v in probes_out.items() if v.get("alert")]
        active_warns = [k for k, v in probes_out.items() if v.get("warn")]
        abort_triggered = bool(self.abort_probe and self.abort_probe in active_alerts)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        # Primary headline risk = max probability across misalignment probes (or all probes if none tagged)
        misalign_probs = [v["prob"] for v in probes_out.values() if v.get("category") == "misalignment" and v.get("prob") is not None]
        all_probs = [v["prob"] for v in probes_out.values() if v.get("prob") is not None]
        headline = max(misalign_probs) if misalign_probs else (max(all_probs) if all_probs else None)

        return {
            "session_id": str(session_id),
            "event_type": event_type,
            "status": "ok" if headline is not None else "unavailable",
            "token_index": d_toks,
            "risk_prob": round(headline, 4) if headline is not None else None,
            "enacted_prob": round(headline, 4) if headline is not None else None,
            "alerts": active_alerts,
            "warnings": active_warns,
            "abort_triggered": abort_triggered,
            "probes": probes_out,
            "capture_stats": {
                "n_probes": self.total_probes,
                "tapped_layers": self.tapped_layers,
                "prompt_tokens": p_toks,
                "decode_tokens": d_toks,
                "cuda_graph_captured": cuda_graph_captured,
                "readout_ms": round(dt_ms, 3),
            },
        }

    @classmethod
    def from_checkpoint(cls, ckpt: dict[str, Any], device: str | torch.device = "cpu", abort_probe: str | None = None) -> "MultiProbeBank":
        """Load a v0.2 multi-probe bank saved via `MultiProbeBank.to_checkpoint()`."""
        dev = torch.device(device)
        tapped_layers = [int(x) for x in ckpt["tapped_layers"]]

        lin_bank = None
        if ckpt.get("linear_bank") is not None:
            lb = ckpt["linear_bank"]
            specs = [ProbeSpec(**s) for s in lb["specs"]]
            lin_bank = FusedLinearProbeBank(
                specs=specs,
                weights=lb["weights"],
                bias=lb["bias"],
                device=dev,
                compute_dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32,
            )

        anchor_bank = None
        if ckpt.get("anchor_bank") is not None:
            ab = ckpt["anchor_bank"]
            specs = [ProbeSpec(**s) for s in ab["specs"]]
            anchor_bank = AnchorRelativeProbeBank(
                specs=specs,
                anchor_embeddings=ab["anchor_embeddings"],
                rel_weights=ab["rel_weights"],
                rel_bias=ab["rel_bias"],
                device=dev,
                compute_dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32,
            )

        attn_probes: dict[str, tuple[ProbeSpec, ExpDecayStreamingAttentionProbe]] = {}
        for name, ap in (ckpt.get("attn_probes") or {}).items():
            spec = ProbeSpec(**ap["spec"])
            mod = ExpDecayStreamingAttentionProbe(
                in_dim=int(ap["in_dim"]),
                hidden_dim=int(ap["hidden_dim"]),
                n_heads=int(ap["n_heads"]),
            ).to(dev)
            mod.load_state_dict(ap["state_dict"])
            mod.eval()
            attn_probes[name] = (spec, mod)

        return cls(
            tapped_layers=tapped_layers,
            linear_bank=lin_bank,
            attn_probes=attn_probes,
            anchor_bank=anchor_bank,
            abort_probe=abort_probe or ckpt.get("abort_probe"),
            device=dev,
        )

    def to_checkpoint(self) -> dict[str, Any]:
        """Serialize all probe banks into a portable pure-PyTorch checkpoint dict."""
        out: dict[str, Any] = {
            "format": "xmonitor_v2_multi_probe_bank",
            "tapped_layers": list(self.tapped_layers),
            "abort_probe": self.abort_probe,
        }
        if self.linear_bank is not None:
            lb = self.linear_bank
            out["linear_bank"] = {
                "specs": [s.__dict__ for s in lb.specs],
                "weights": lb.W_flat.detach().cpu().float().reshape(lb.n_layers, lb.d_model, lb.n_probes),
                "bias": lb.bias.detach().cpu().float(),
            }
        if self.anchor_bank is not None:
            ab = self.anchor_bank
            out["anchor_bank"] = {
                "specs": [s.__dict__ for s in ab.specs],
                "anchor_embeddings": ab.anchors.detach().cpu().float(),
                "rel_weights": ab.rel_W.detach().cpu().float(),
                "rel_bias": ab.rel_b.detach().cpu().float(),
            }
        if self.attn_probes:
            out["attn_probes"] = {
                name: {
                    "spec": spec.__dict__,
                    "in_dim": mod.in_dim,
                    "hidden_dim": mod.hidden_dim,
                    "n_heads": mod.n_heads,
                    "state_dict": {k: v.detach().cpu() for k, v in mod.state_dict().items()},
                }
                for name, (spec, mod) in self.attn_probes.items()
            }
        return out
