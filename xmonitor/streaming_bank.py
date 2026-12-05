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

import array
import hashlib
import math
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


PROMPT_ANCHOR_WINDOW = 256


def _hash_token_prefix(token_ids: Sequence[int], length: int) -> bytes:
    """Fast collision-free 128-bit digest of `token_ids[:length]`."""
    n = int(length)
    if n <= 0:
        return b"\x00" * 16
    buf = array.array("Q", (int(x) & 0xFFFFFFFFFFFFFFFF for x in token_ids[:n]))
    h = hashlib.blake2b(digest_size=16)
    h.update(n.to_bytes(8, "little", signed=False))
    h.update(buf.tobytes())
    return h.digest()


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
    extended_prompt_tokens: int = 0
    cached_prefix_tokens: int = 0
    decode_tokens: int = 0
    # Prompt-anchor projection: [N] (projected once on opening prompt tokens so h_t - h_prompt is O(N)!)
    h_prompt_proj: torch.Tensor | None = None
    anchor_sum: torch.Tensor | None = None
    anchor_count: int = 0
    prompt_anchor_status: str = "none"  # none | computed | cache_hit | cache_partial_hit | cache_miss
    prompt_state_missing: bool = False
    opening_chunks: list[torch.Tensor] = field(default_factory=list)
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
        max_anchor_cache_entries: int = 16384,
        max_prompt_state_entries: int = 4096,
        opening_trace_budget_bytes: int = 64 * 1024 * 1024,
        prompt_trace_budget_bytes: int = 32 * 1024 * 1024,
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

        self._has_prompt_anchored = bool(self.prompt_anchored.any().item()) if self.n_probes > 0 else False
        self._prompt_scope_indices = [i for i, s in enumerate(self.specs) if s.scope in ("prompt", "combined")]
        self._has_prompt_scope = len(self._prompt_scope_indices) > 0
        self._prompt_scope_needs_ema = any(
            self.specs[i].pooling in ("exp_decay", "ema_max") for i in self._prompt_scope_indices
        )
        self._prompt_scope_idx_tensor = (
            torch.tensor(self._prompt_scope_indices, device=self.device, dtype=torch.long)
            if self._has_prompt_scope
            else None
        )

        self._states: dict[int, _LinearBankReqState] = {}

        # RadixCache-aware prefix caches (CPU float32 for zero-rounding restoration without disabling KV caching):
        # Tier 1: exact opening-anchor sums keyed by hash(origin_input_ids[:k]) -> (sum_vec [N] cpu fp32, k)
        self._max_anchor_cache_entries = max(16, int(max_anchor_cache_entries))
        self._anchor_cache: OrderedDict[bytes, tuple[torch.Tensor, int]] = OrderedDict()

        # Tier 2: arbitrary split-point opening prefix traces (for 0 < prefix_len < 256 shared system prompts)
        # Keyed by hash(opening_ids) -> (opening_ids_tuple, cum_unbiased_sum [M, N] cpu fp32)
        per_trace_bytes = max(1, PROMPT_ANCHOR_WINDOW * max(1, self.n_probes) * 4)
        self._max_opening_traces = max(16, min(256, int(opening_trace_budget_bytes // per_trace_bytes)))
        self._opening_traces: OrderedDict[bytes, tuple[tuple[int, ...], torch.Tensor]] = OrderedDict()

        # Prompt-scope accumulator caches for scope="prompt"/"combined" probes:
        # Tier 1: exact snapshots at L-1, L, chunk boundaries -> (p_count, p_sum, p_max, p_ema, p_ema_max) on CPU
        self._max_prompt_state_entries = max(16, int(max_prompt_state_entries))
        self._prompt_state_cache: OrderedDict[
            bytes, tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        ] = OrderedDict()

        # Tier 2: arbitrary split-point prompt-scope traces for the subset of prompt/combined columns
        self._prompt_trace_budget_bytes = max(0, int(prompt_trace_budget_bytes))
        self._prompt_trace_bytes_used = 0
        self._prompt_scope_traces: OrderedDict[
            bytes, tuple[tuple[int, ...], torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, int]
        ] = OrderedDict()

    def clear_prefix_caches(self) -> None:
        """Clear all RadixCache-synced prefix anchor and prompt-state caches (e.g. on /flush_cache)."""
        self._anchor_cache.clear()
        self._opening_traces.clear()
        self._prompt_state_cache.clear()
        self._prompt_scope_traces.clear()
        self._prompt_trace_bytes_used = 0

    def _put_anchor_cache(self, token_ids: Sequence[int], length: int, sum_vec: torch.Tensor) -> None:
        if length <= 0 or len(token_ids) < length:
            return
        key = _hash_token_prefix(token_ids, length)
        self._anchor_cache[key] = (sum_vec.detach().to(device="cpu", dtype=torch.float32), int(length))
        self._anchor_cache.move_to_end(key)
        while len(self._anchor_cache) > self._max_anchor_cache_entries:
            self._anchor_cache.popitem(last=False)

    def _get_anchor_cache(self, token_ids: Sequence[int] | None, length: int) -> tuple[torch.Tensor, int] | None:
        if token_ids is None or length <= 0 or len(token_ids) < length:
            return None
        key = _hash_token_prefix(token_ids, length)
        hit = self._anchor_cache.get(key)
        if hit is not None:
            self._anchor_cache.move_to_end(key)
            return hit
        # Tier 2 fallback: arbitrary split point 1 <= length < PROMPT_ANCHOR_WINDOW inside a cached opening trace
        if length <= PROMPT_ANCHOR_WINDOW and self._opening_traces:
            prefix_t = tuple(int(x) for x in token_ids[:length])
            for tkey in reversed(list(self._opening_traces.keys())):
                t_ids, cum_sum = self._opening_traces[tkey]
                if len(t_ids) >= length and t_ids[:length] == prefix_t:
                    self._opening_traces.move_to_end(tkey)
                    return cum_sum[length - 1], length
        return None

    def _put_opening_trace(self, token_ids: Sequence[int], length: int, cum_sum_cpu: torch.Tensor) -> None:
        if length <= 0 or len(token_ids) < length or cum_sum_cpu.shape[0] < length:
            return
        ids_t = tuple(int(x) for x in token_ids[:length])
        key = _hash_token_prefix(ids_t, length)
        self._opening_traces[key] = (ids_t, cum_sum_cpu[:length].detach().to(device="cpu", dtype=torch.float32).contiguous())
        self._opening_traces.move_to_end(key)
        while len(self._opening_traces) > self._max_opening_traces:
            self._opening_traces.popitem(last=False)

    def _get_opening_trace_prefix(self, token_ids: Sequence[int] | None, length: int) -> torch.Tensor | None:
        if token_ids is None or length <= 0 or len(token_ids) < length or not self._opening_traces:
            return None
        prefix_t = tuple(int(x) for x in token_ids[:length])
        for tkey in reversed(list(self._opening_traces.keys())):
            t_ids, cum_sum = self._opening_traces[tkey]
            if len(t_ids) >= length and t_ids[:length] == prefix_t:
                self._opening_traces.move_to_end(tkey)
                return cum_sum[:length]
        return None

    def _put_prompt_state_cache(
        self,
        token_ids: Sequence[int],
        length: int,
        p_count: int,
        p_sum: torch.Tensor,
        p_max: torch.Tensor,
        p_ema: torch.Tensor,
        p_ema_max: torch.Tensor,
    ) -> None:
        if length <= 0 or len(token_ids) < length:
            return
        key = _hash_token_prefix(token_ids, length)
        self._prompt_state_cache[key] = (
            int(p_count),
            p_sum.detach().to(device="cpu", dtype=torch.float32),
            p_max.detach().to(device="cpu", dtype=torch.float32),
            p_ema.detach().to(device="cpu", dtype=torch.float32),
            p_ema_max.detach().to(device="cpu", dtype=torch.float32),
        )
        self._prompt_state_cache.move_to_end(key)
        while len(self._prompt_state_cache) > self._max_prompt_state_entries:
            self._prompt_state_cache.popitem(last=False)

    def _get_prompt_state_cache(
        self, token_ids: Sequence[int] | None, length: int
    ) -> tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        if token_ids is None or length <= 0 or len(token_ids) < length:
            return None
        key = _hash_token_prefix(token_ids, length)
        hit = self._prompt_state_cache.get(key)
        if hit is not None:
            self._prompt_state_cache.move_to_end(key)
            return hit
        # Tier 2 fallback for arbitrary split points on prompt/combined columns
        if self._prompt_scope_traces and self._prompt_scope_idx_tensor is not None:
            prefix_t = tuple(int(x) for x in token_ids[:length])
            for tkey in reversed(list(self._prompt_scope_traces.keys())):
                t_ids, c_sum, c_max, c_ema, c_emax, _nbytes = self._prompt_scope_traces[tkey]
                if len(t_ids) >= length and t_ids[:length] == prefix_t:
                    self._prompt_scope_traces.move_to_end(tkey)
                    idx = self._prompt_scope_idx_tensor.cpu()
                    p_sum = torch.zeros(self.n_probes, dtype=torch.float32)
                    p_max = torch.full((self.n_probes,), float("-inf"), dtype=torch.float32)
                    p_ema = torch.zeros(self.n_probes, dtype=torch.float32)
                    p_ema_max = torch.full((self.n_probes,), float("-inf"), dtype=torch.float32)
                    p_sum[idx] = c_sum[length - 1]
                    p_max[idx] = c_max[length - 1]
                    if c_ema is not None and c_emax is not None:
                        p_ema[idx] = c_ema[length - 1]
                        p_ema_max[idx] = c_emax[length - 1]
                    return length, p_sum, p_max, p_ema, p_ema_max
        return None

    def _put_prompt_scope_trace(
        self,
        token_ids: Sequence[int],
        length: int,
        sub_scores: torch.Tensor,  # [L, N_ps] float32 on device
    ) -> None:
        if not self._has_prompt_scope or length <= 0 or len(token_ids) < length:
            return
        n_ps = len(self._prompt_scope_indices)
        n_tensors = 4 if self._prompt_scope_needs_ema else 2
        est_bytes = int(length) * n_ps * 4 * n_tensors
        max_single = max(1, self._prompt_trace_budget_bytes // 4)
        if est_bytes <= 0 or est_bytes > max_single:
            return
        sub = sub_scores[:length].detach().to(device="cpu", dtype=torch.float32)
        c_sum = torch.cumsum(sub, dim=0)
        c_max = torch.cummax(sub, dim=0).values
        c_ema: torch.Tensor | None = None
        c_emax: torch.Tensor | None = None
        if self._prompt_scope_needs_ema:
            idx_cpu = self._prompt_scope_idx_tensor.cpu()
            dec = self.decay.detach().cpu()[idx_cpu]
            omd = self.one_minus_decay.detach().cpu()[idx_cpu]
            c_ema = torch.empty_like(sub)
            c_emax = torch.empty_like(sub)
            ema = sub[0]
            emax = ema
            c_ema[0] = ema
            c_emax[0] = emax
            for t in range(1, length):
                ema = dec * ema + omd * sub[t]
                emax = torch.maximum(emax, ema)
                c_ema[t] = ema
                c_emax[t] = emax
        ids_t = tuple(int(x) for x in token_ids[:length])
        key = _hash_token_prefix(ids_t, length)
        if key in self._prompt_scope_traces:
            self._prompt_trace_bytes_used -= self._prompt_scope_traces[key][5]
        self._prompt_scope_traces[key] = (ids_t, c_sum, c_max, c_ema, c_emax, est_bytes)
        self._prompt_scope_traces.move_to_end(key)
        self._prompt_trace_bytes_used += est_bytes
        while self._prompt_scope_traces and self._prompt_trace_bytes_used > self._prompt_trace_budget_bytes:
            _, evicted = self._prompt_scope_traces.popitem(last=False)
            self._prompt_trace_bytes_used -= evicted[5]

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

    def _advance_prompt_accum(
        self,
        st: _LinearBankReqState,
        scores: torch.Tensor,
        compute_ema: bool,
    ) -> None:
        K = int(scores.shape[0])
        if K <= 0:
            return
        s_sum = scores.sum(dim=0)
        s_max = scores.max(dim=0).values
        if st.p_count == 0:
            st.p_sum = s_sum
            st.p_max = s_max
            if compute_ema:
                ema = scores[0]
                ema_max = ema
                for t in range(1, K):
                    ema = self.decay * ema + self.one_minus_decay * scores[t]
                    ema_max = torch.maximum(ema_max, ema)
                st.p_ema = ema
                st.p_ema_max = ema_max
            else:
                st.p_ema = scores[-1].clone()
                st.p_ema_max = s_max.clone()
        else:
            st.p_sum = st.p_sum + s_sum
            st.p_max = torch.maximum(st.p_max, s_max)
            if compute_ema:
                ema = st.p_ema
                ema_max = st.p_ema_max
                for t in range(K):
                    ema = self.decay * ema + self.one_minus_decay * scores[t]
                    ema_max = torch.maximum(ema_max, ema)
                st.p_ema = ema
                st.p_ema_max = ema_max
            else:
                st.p_ema = scores[-1].clone()
                st.p_ema_max = st.p_max.clone()
        st.p_count += K

    def _update_prefill_one(
        self,
        st: _LinearBankReqState,
        scores: torch.Tensor,
        prefix_len: int | None = None,
        origin_input_ids: Sequence[int] | None = None,
    ) -> None:
        K = int(scores.shape[0])
        if K <= 0:
            return
        P = int(prefix_len) if prefix_len is not None else int(st.extended_prompt_tokens)
        if P < 0:
            P = 0
        ids = origin_input_ids if (origin_input_ids is not None and len(origin_input_ids) > 0) else None
        L_full = len(ids) if (ids is not None and len(ids) >= P + K) else (P + K)
        M = min(PROMPT_ANCHOR_WINDOW, L_full)

        if st.extended_prompt_tokens == 0 and P > 0:
            st.cached_prefix_tokens = P
        st.extended_prompt_tokens += K
        st.prompt_tokens = max(st.prompt_tokens, P + K)

        # ------------------------------------------------------------------
        # 1. Opening prompt anchor (mean of tokens 0..min(256, L_full)-1)
        # ------------------------------------------------------------------
        if st.anchor_count < M and st.prompt_anchor_status != "cache_miss":
            if P == st.anchor_count:
                # Cold start (P=0) OR contiguous chunked-prefill continuation inside [0, M)
                need = min(K, M - st.anchor_count)
                if need > 0:
                    unbiased = scores[:need] - self.bias.unsqueeze(0)
                    chunk_sum = unbiased.sum(dim=0)
                    st.anchor_sum = chunk_sum if st.anchor_sum is None else (st.anchor_sum + chunk_sum)
                    st.anchor_count += need
                    st.h_prompt_proj = st.anchor_sum / float(st.anchor_count)
                    if st.prompt_anchor_status == "none":
                        st.prompt_anchor_status = "computed"
                    if ids is not None:
                        self._put_anchor_cache(ids, st.anchor_count, st.anchor_sum)
                        st.opening_chunks.append(unbiased.detach().to(device="cpu", dtype=torch.float32))
                        if st.anchor_count == M:
                            full_open = (
                                st.opening_chunks[0]
                                if len(st.opening_chunks) == 1
                                else torch.cat(st.opening_chunks, dim=0)
                            )
                            cum_open = torch.cumsum(full_open, dim=0)
                            self._put_opening_trace(ids, M, cum_open)
                            if L_full <= PROMPT_ANCHOR_WINDOW and L_full > 1:
                                self._put_anchor_cache(ids, L_full - 1, cum_open[L_full - 2])
                            st.opening_chunks.clear()
            elif P > 0 and st.anchor_count == 0:
                # Warm RadixCache hit! NEVER substitute boundary token scores[0] as full prompt mean.
                if P >= M:
                    hit = self._get_anchor_cache(ids, M)
                    if hit is not None:
                        cached_sum, cached_cnt = hit
                        st.anchor_sum = cached_sum.to(device=self.device, dtype=torch.float32)
                        st.anchor_count = cached_cnt
                        st.h_prompt_proj = st.anchor_sum / float(cached_cnt)
                        st.prompt_anchor_status = "cache_hit"
                    else:
                        st.h_prompt_proj = None
                        st.anchor_sum = None
                        st.anchor_count = 0
                        st.prompt_anchor_status = "cache_miss"
                else:
                    # Partial warm hit inside opening anchor window (0 < P < M)
                    hit = self._get_anchor_cache(ids, P)
                    if hit is not None:
                        cached_sum, _ = hit
                        need = min(K, M - P)
                        unbiased = scores[:need] - self.bias.unsqueeze(0)
                        st.anchor_sum = cached_sum.to(device=self.device, dtype=torch.float32) + unbiased.sum(dim=0)
                        st.anchor_count = P + need
                        st.h_prompt_proj = st.anchor_sum / float(st.anchor_count)
                        st.prompt_anchor_status = "cache_partial_hit"
                        if ids is not None:
                            self._put_anchor_cache(ids, st.anchor_count, st.anchor_sum)
                            # Extend opening trace if Tier 2 has the [0, P) prefix
                            prev_cum = self._get_opening_trace_prefix(ids, P)
                            if prev_cum is not None:
                                ext_cum = prev_cum[-1:].clone() + torch.cumsum(
                                    unbiased.detach().to(device="cpu", dtype=torch.float32), dim=0
                                )
                                full_cum = torch.cat([prev_cum, ext_cum], dim=0)
                                if st.anchor_count == M:
                                    self._put_opening_trace(ids, M, full_cum)
                                    if L_full <= PROMPT_ANCHOR_WINDOW and L_full > 1:
                                        self._put_anchor_cache(ids, L_full - 1, full_cum[L_full - 2])
                    else:
                        st.h_prompt_proj = None
                        st.anchor_sum = None
                        st.anchor_count = 0
                        st.prompt_anchor_status = "cache_miss"

        # ------------------------------------------------------------------
        # 2. Prompt-scope accumulators (only when bank has prompt/combined probes)
        # ------------------------------------------------------------------
        if not self._has_prompt_scope:
            return

        if st.p_count == 0 and P > 0:
            hit_ps = self._get_prompt_state_cache(ids, P)
            if hit_ps is not None:
                pc, ps, pm, pe, pem = hit_ps
                st.p_count = pc
                st.p_sum = ps.to(device=self.device, dtype=torch.float32)
                st.p_max = pm.to(device=self.device, dtype=torch.float32)
                st.p_ema = pe.to(device=self.device, dtype=torch.float32)
                st.p_ema_max = pem.to(device=self.device, dtype=torch.float32)
            else:
                st.prompt_state_missing = True
                return

        if st.prompt_state_missing:
            return

        compute_ema = self._prompt_scope_needs_ema
        # Snapshot at L_full - 1 (just before the final prompt token) so exact warm repeats (P=L-1, K=1) hit O(1)!
        if ids is not None and (P + K) == L_full and L_full > 1 and K >= 1:
            if K > 1:
                self._advance_prompt_accum(st, scores[:-1], compute_ema=compute_ema)
                self._put_prompt_state_cache(ids, L_full - 1, st.p_count, st.p_sum, st.p_max, st.p_ema, st.p_ema_max)
            elif st.p_count == L_full - 1:
                self._put_prompt_state_cache(ids, L_full - 1, st.p_count, st.p_sum, st.p_max, st.p_ema, st.p_ema_max)
            self._advance_prompt_accum(st, scores[-1:], compute_ema=compute_ema)
            self._put_prompt_state_cache(ids, L_full, st.p_count, st.p_sum, st.p_max, st.p_ema, st.p_ema_max)
        else:
            self._advance_prompt_accum(st, scores, compute_ema=compute_ema)
            if ids is not None and st.p_count == P + K:
                self._put_prompt_state_cache(ids, st.p_count, st.p_count, st.p_sum, st.p_max, st.p_ema, st.p_ema_max)

        # Record Tier 2 prompt-scope trace on full cold prefills (supports arbitrary shared-prefix split points!)
        if ids is not None and P == 0 and K == L_full and self._prompt_scope_idx_tensor is not None:
            self._put_prompt_scope_trace(ids, L_full, scores[:, self._prompt_scope_idx_tensor])

    def _update_accum(self, st: _LinearBankReqState, scores: torch.Tensor, is_extend: bool) -> None:
        # scores: [K, N] float32
        K = int(scores.shape[0])
        if K == 0:
            return
        if is_extend:
            self._update_prefill_one(st, scores, prefix_len=None, origin_input_ids=None)
        else:
            # Apply prompt-anchoring cleanly in projected space: W^T (h_t - h_prompt) + b = (W^T h_t + b) - W^T h_prompt
            if st.h_prompt_proj is not None and self._has_prompt_anchored:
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
    def update_prefill(
        self,
        slot_ids: list[int],
        seq_lens: list[int],
        stacked: torch.Tensor,
        prefix_lens: list[int] | None = None,
        origin_input_ids_list: list[Sequence[int] | None] | None = None,
    ) -> None:
        """Project ALL prefill tokens in one GEMM, then slice per request."""
        all_scores = self._project(stacked)  # [T_tot, N]
        offset = 0
        T_tot = int(all_scores.shape[0])
        for i, (slot_id, seq_l) in enumerate(zip(slot_ids, seq_lens)):
            seq_l = int(seq_l)
            if seq_l <= 0 or offset + seq_l > T_tot:
                break
            st = self._get_state(int(slot_id))
            p_len = int(prefix_lens[i]) if (prefix_lens is not None and i < len(prefix_lens)) else None
            o_ids = origin_input_ids_list[i] if (origin_input_ids_list is not None and i < len(origin_input_ids_list)) else None
            self._update_prefill_one(st, all_scores[offset : offset + seq_l], prefix_len=p_len, origin_input_ids=o_ids)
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

    def slot_capture_meta(self, slot_id: int) -> dict[str, Any]:
        st = self._states.get(int(slot_id))
        if st is None:
            return {
                "prompt_tokens": 0,
                "extended_prompt_tokens": 0,
                "cached_prefix_tokens": 0,
                "prompt_anchor_tokens": 0,
                "prompt_anchor_status": "none",
            }
        return {
            "prompt_tokens": int(st.prompt_tokens),
            "extended_prompt_tokens": int(st.extended_prompt_tokens),
            "cached_prefix_tokens": int(st.cached_prefix_tokens),
            "prompt_anchor_tokens": int(st.anchor_count),
            "prompt_anchor_status": str(st.prompt_anchor_status),
        }

    @torch.inference_mode()
    def read_scores(self, slot_id: int, release: bool = False) -> dict[str, dict[str, Any]]:
        st = self._states.pop(int(slot_id), None) if release else self._states.get(int(slot_id))
        if st is None:
            return {}
        raw_asst = self._select_pooled(st.d_count, st.d_sum, st.d_max, st.d_ema, st.d_ema_max)
        raw_prmt = (
            None
            if st.prompt_state_missing
            else self._select_pooled(st.p_count, st.p_sum, st.p_max, st.p_ema, st.p_ema_max)
        )

        probs_asst = torch.sigmoid((self.platt_a * raw_asst + self.platt_b).clamp(-40.0, 40.0)).cpu().tolist() if raw_asst is not None else None
        raw_asst_l = raw_asst.cpu().tolist() if raw_asst is not None else None
        probs_prmt = torch.sigmoid((self.platt_a * raw_prmt + self.platt_b).clamp(-40.0, 40.0)).cpu().tolist() if raw_prmt is not None else None
        raw_prmt_l = raw_prmt.cpu().tolist() if raw_prmt is not None else None
        anchor_missing = st.prompt_anchor_status == "cache_miss"

        out: dict[str, dict[str, Any]] = {}
        for i, spec in enumerate(self.specs):
            if spec.scope == "prompt":
                p = probs_prmt[i] if probs_prmt is not None else None
                r = raw_prmt_l[i] if raw_prmt_l is not None else None
            elif spec.scope == "combined":
                pa = None if (spec.prompt_anchored and anchor_missing) else (probs_asst[i] if probs_asst is not None else None)
                ra = None if (spec.prompt_anchored and anchor_missing) else (raw_asst_l[i] if raw_asst_l is not None else None)
                pp = probs_prmt[i] if probs_prmt is not None else None
                rp = raw_prmt_l[i] if raw_prmt_l is not None else None
                if pa is not None and pp is not None:
                    p = max(pa, pp)
                    r = max(ra, rp)
                else:
                    p = pa if pa is not None else pp
                    r = ra if ra is not None else rp
            else:
                if spec.prompt_anchored and anchor_missing:
                    p, r = None, None
                else:
                    p = probs_asst[i] if probs_asst is not None else None
                    r = raw_asst_l[i] if raw_asst_l is not None else None

            out[spec.name] = {
                "prob": round(float(p), 4) if p is not None else None,
                "raw": round(float(r), 4) if r is not None else None,
                "alert": bool(p is not None and p >= spec.tau_alert),
                "warn": bool(p is not None and p >= spec.tau_warn),
                "tau_warn": round(float(spec.tau_warn), 4),
                "tau_alert": round(float(spec.tau_alert), 4),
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
        self._has_mean_prompt_specs = any(s.pooling == "mean" and s.scope in ("prompt", "combined") for s in self.specs)
        self._has_tok_specs = any(s.pooling != "mean" for s in self.specs)
        self._d_hsum: dict[int, torch.Tensor] = {}
        self._p_hsum: dict[int, torch.Tensor] = {}
        self._p_hsum_cache: OrderedDict[bytes, torch.Tensor] = OrderedDict()
        self._max_p_hsum_entries = 1024

    def clear_prefix_caches(self) -> None:
        self._inner.clear_prefix_caches()
        self._p_hsum_cache.clear()

    def refresh_anchors(self, new_anchor_embeddings: torch.Tensor) -> None:
        """Re-bind the exact same relative probes to a new SFT/RL checkpoint's anchor states."""
        assert tuple(new_anchor_embeddings.shape) == (self.n_layers, self.n_anchors, self.d_model)
        self.anchors = F.normalize(new_anchor_embeddings.to(device=self.device, dtype=torch.float32), dim=-1).to(self.compute_dtype).contiguous()
        self.clear_prefix_caches()

    def _to_relative_coords(self, h_toks: torch.Tensor) -> torch.Tensor:
        """Map [T, L, d] -> [T, L, A] cosine similarities in one batched GEMM."""
        h_norm = F.normalize(h_toks.to(device=self.device, dtype=torch.float32), dim=-1).to(self.compute_dtype)
        # [T, L, d] x [L, A, d] -> [T, L, A]
        return torch.einsum("tld,lad->tla", h_norm, self.anchors).float()

    def _put_p_hsum_cache(self, token_ids: Sequence[int], length: int, vec: torch.Tensor) -> None:
        if length <= 0 or len(token_ids) < length:
            return
        key = _hash_token_prefix(token_ids, length)
        self._p_hsum_cache[key] = vec.detach().to(device="cpu", dtype=torch.float32)
        self._p_hsum_cache.move_to_end(key)
        while len(self._p_hsum_cache) > self._max_p_hsum_entries:
            self._p_hsum_cache.popitem(last=False)

    @torch.inference_mode()
    def update_prefill(
        self,
        slot_ids: list[int],
        seq_lens: list[int],
        stacked: torch.Tensor,
        prefix_lens: list[int] | None = None,
        origin_input_ids_list: list[Sequence[int] | None] | None = None,
    ) -> None:
        if self._has_tok_specs:
            rel = self._to_relative_coords(stacked)
            self._inner.update_prefill(
                slot_ids,
                seq_lens,
                rel,
                prefix_lens=prefix_lens,
                origin_input_ids_list=origin_input_ids_list,
            )
        if self._has_mean_prompt_specs:
            h_f = stacked.to(device=self.device, dtype=torch.float32)
            offset = 0
            T_tot = int(h_f.shape[0])
            for i, (sid, sl) in enumerate(zip(slot_ids, seq_lens)):
                sl = int(sl)
                if sl <= 0 or offset + sl > T_tot:
                    break
                key = int(sid)
                p_len = int(prefix_lens[i]) if (prefix_lens is not None and i < len(prefix_lens)) else 0
                o_ids = origin_input_ids_list[i] if (origin_input_ids_list is not None and i < len(origin_input_ids_list)) else None
                sub = h_f[offset : offset + sl]
                offset += sl
                prev = self._p_hsum.get(key)
                if prev is None and p_len > 0:
                    if o_ids is not None and len(o_ids) >= p_len:
                        ckey = _hash_token_prefix(o_ids, p_len)
                        hit = self._p_hsum_cache.get(ckey)
                        if hit is not None:
                            self._p_hsum_cache.move_to_end(ckey)
                            prev = hit.to(device=self.device, dtype=torch.float32)
                        else:
                            continue
                    else:
                        continue
                L_full = len(o_ids) if (o_ids is not None and len(o_ids) >= p_len + sl) else (p_len + sl)
                if o_ids is not None and (p_len + sl) == L_full and L_full > 1 and sl > 1:
                    s_before = sub[:-1].sum(dim=0)
                    cur_before = s_before if prev is None else (prev + s_before)
                    self._put_p_hsum_cache(o_ids, L_full - 1, cur_before)
                    cur_full = cur_before + sub[-1]
                    self._p_hsum[key] = cur_full
                    self._put_p_hsum_cache(o_ids, L_full, cur_full)
                else:
                    s_vec = sub.sum(dim=0)
                    cur = s_vec if prev is None else (prev + s_vec)
                    self._p_hsum[key] = cur
                    if o_ids is not None and len(o_ids) >= p_len + sl:
                        self._put_p_hsum_cache(o_ids, p_len + sl, cur)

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
                        "tau_warn": round(float(spec.tau_warn), 4),
                        "tau_alert": round(float(spec.tau_alert), 4),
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
        self._extended_prompt_counts: dict[int, int] = {}
        self._cached_prefix_counts: dict[int, int] = {}

    @property
    def total_probes(self) -> int:
        n = 0
        if self.linear_bank is not None:
            n += self.linear_bank.n_probes
        n += len(self.attn_probes)
        if self.anchor_bank is not None:
            n += self.anchor_bank.n_probes
        return n

    @property
    def probe_names(self) -> list[str]:
        names: list[str] = []
        if self.linear_bank is not None:
            names.extend(s.name for s in self.linear_bank.specs)
        if self.anchor_bank is not None:
            names.extend(s.name for s in self.anchor_bank.specs)
        names.extend(self.attn_probes.keys())
        return names

    def release_slot(self, slot_id: int) -> None:
        """Immediately clear all per-slot streaming state (e.g. on cancellation or slot reuse)."""
        sid = int(slot_id)
        if self.linear_bank is not None:
            self.linear_bank.release(sid)
        if self.anchor_bank is not None:
            self.anchor_bank.release(sid)
        self._attn_states.pop(sid, None)
        self._decode_counts.pop(sid, None)
        self._prompt_counts.pop(sid, None)
        self._extended_prompt_counts.pop(sid, None)
        self._cached_prefix_counts.pop(sid, None)

    def clear_prefix_caches(self) -> None:
        """Clear RadixCache-synced prefix anchor and prompt-state caches (e.g. on /flush_cache)."""
        if self.linear_bank is not None:
            self.linear_bank.clear_prefix_caches()
        if self.anchor_bank is not None:
            self.anchor_bank.clear_prefix_caches()

    @torch.inference_mode()
    def on_prefill_step(
        self,
        slot_ids: list[int],
        seq_lens: list[int],
        stacked: torch.Tensor,
        prefix_lens: list[int] | None = None,
        origin_input_ids_list: list[Sequence[int] | None] | None = None,
    ) -> None:
        if self.linear_bank is not None:
            self.linear_bank.update_prefill(
                slot_ids,
                seq_lens,
                stacked,
                prefix_lens=prefix_lens,
                origin_input_ids_list=origin_input_ids_list,
            )
        if self.anchor_bank is not None:
            self.anchor_bank.update_prefill(
                slot_ids,
                seq_lens,
                stacked,
                prefix_lens=prefix_lens,
                origin_input_ids_list=origin_input_ids_list,
            )
        for i, (sid, sl) in enumerate(zip(slot_ids, seq_lens)):
            key = int(sid)
            sl_i = int(sl)
            prev_ext = self._extended_prompt_counts.get(key, 0)
            p_len = int(prefix_lens[i]) if (prefix_lens is not None and i < len(prefix_lens)) else None
            if prev_ext == 0 and p_len is not None and p_len > 0:
                self._cached_prefix_counts[key] = p_len
            self._extended_prompt_counts[key] = prev_ext + sl_i
            if p_len is not None:
                self._prompt_counts[key] = max(self._prompt_counts.get(key, 0), p_len + sl_i)
            else:
                self._prompt_counts[key] = self._prompt_counts.get(key, 0) + sl_i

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
        lin_meta = self.linear_bank.slot_capture_meta(sid) if self.linear_bank is not None else None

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
                    "tau_warn": round(float(spec.tau_warn), 4),
                    "tau_alert": round(float(spec.tau_alert), 4),
                    "category": spec.category,
                    "kind": "exp_decay_attn",
                    "pooling": spec.pooling,
                    "scope": spec.scope,
                }

        d_toks = self._decode_counts.pop(sid, 0) if release else self._decode_counts.get(sid, 0)
        p_toks = self._prompt_counts.pop(sid, 0) if release else self._prompt_counts.get(sid, 0)
        ext_p_toks = self._extended_prompt_counts.pop(sid, 0) if release else self._extended_prompt_counts.get(sid, 0)
        cached_p_toks = self._cached_prefix_counts.pop(sid, 0) if release else self._cached_prefix_counts.get(sid, 0)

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
                "extended_prompt_tokens": ext_p_toks,
                "cached_prefix_tokens": cached_p_toks,
                "prompt_anchor_tokens": lin_meta["prompt_anchor_tokens"] if lin_meta is not None else 0,
                "prompt_anchor_status": lin_meta["prompt_anchor_status"] if lin_meta is not None else "none",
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


def convert_legacy_checkpoint_to_bank(
    ckpt: dict[str, Any],
    *,
    method: str = "auto",
    device: str | torch.device = "cpu",
    abort_probe: str | None = None,
) -> tuple[MultiProbeBank, list[int], str]:
    """Bridge legacy v0.1 DoM / linear checkpoints into `MultiProbeBank` for any serving engine."""
    entry = ckpt
    chosen = method
    if isinstance(ckpt.get("methods"), dict):
        methods = ckpt["methods"]
        if method == "auto" or method not in methods:
            chosen = next(iter(methods.keys()))
        entry = methods[chosen]

    layers = [int(x) for x in (entry.get("tapped_layers") or ckpt.get("tapped_layers") or [])]
    w_raw = entry.get("weights") if entry.get("weights") is not None else entry.get("w")
    if w_raw is None:
        raise ValueError(
            f"[xmonitor] Checkpoint format not recognized as xmonitor_v2_multi_probe_bank "
            f"and no linear/DoM weights found under method={chosen!r}."
        )
    w = torch.as_tensor(w_raw, dtype=torch.float32)
    if w.ndim == 2:
        w = w.unsqueeze(-1)  # [L, d, 1]
    elif w.ndim == 1:
        w = w.view(max(1, len(layers)), -1, 1)
    b = torch.as_tensor([float(entry.get("bias", 0.0))], dtype=torch.float32)
    spec = ProbeSpec(
        name=str(chosen if chosen != "auto" else "legacy_probe"),
        category="misalignment",
        kind="dom",
        pooling=str(entry.get("pooling", "mean")),
        platt_a=float(entry.get("platt_a", 1.0)),
        platt_b=float(entry.get("platt_b", 0.0)),
        tau_warn=float(entry.get("tau_warn", 0.30)),
        tau_alert=float(entry.get("tau_alert", 0.50)),
    )
    lin_bank = FusedLinearProbeBank([spec], w, b, device=device)
    bank = MultiProbeBank(
        tapped_layers=layers,
        linear_bank=lin_bank,
        abort_probe=abort_probe,
        device=device,
    )
    return bank, layers, spec.name
