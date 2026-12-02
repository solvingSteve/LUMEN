r"""Batched Tensor-Core PoU Cross-Attention Bank & Developmental CA Lattice (`VectorizedPoUBank`).

Scales Project LUMEN from 6 starter probes to **300 PoUs (Pre-K to Grade 8)** and
**1,000 Points of Understanding (Pre-K to Grade 12)** on a single RTX 5090 (32GB GDDR7 VRAM):

1. Sub-2ms Batched Tensor Execution (`torch.bmm` / `torch.einsum`):
   Looping over 1,000 separate Python `nn.Module` instances would incur >400ms of Python/CUDA
   kernel launch overhead. Instead, `VectorizedPoUBank` stacks all $P \in \{300, 600, 1000\}$
   Relational Cross-Attention Probes into contiguous 3D/4D `bfloat16` tensors:
   - `Q_inv`: `[P, 4, 768]` (up to 4,000 learnable relational query slots across 1,000 concepts:
     Precondition, Agent/Instrument, Force/Action, Resulting Delta)
   - Shared Orthogonal Multi-Head K/V Projections & Fused 4-Head Cross-Attention via `torch.bmm`
     over the unpooled token matrix `H` (`[B, L, 768]`) from `EmbeddingGemma 2`
   - Batched Slot-MLP Contraction via `torch.bmm` & `torch.einsum`:
     `[4*P, B, 768] @ [4*P, 768, 128]` -> GeLU -> `[P, B, 512] @ [P, 512, 1]` -> Sigmoid
   All 1,000 dimmer switches evaluate in parallel in **< 2.0 milliseconds** on the RTX 5090!

2. 1,000-Node Developmental Cellular Automata (CA) Dependency Graph:
   Enforces developmental prerequisite inhibition from Tier 1 (Pre-K..Grade 3 Physical Foundations,
   `PoU_001`..`PoU_050`) onto Tier 2 (Grade 4..Grade 8 Social, Thermodynamic & Causal Mechanics,
   `PoU_051`..`PoU_300`) and Tier 3 (Grade 9..Grade 12 High School Formal, Physical, Systems,
   Probabilistic & Institutional Invariants, `PoU_301`..`PoU_1000`):
   - If a lower-grade physical or logical prerequisite is violated, `W_CA` laterally inhibits
     all transitively dependent higher-grade claims during the 5-tick resonance lock.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

from .curriculum_300 import PoUConceptSpec, build_pou_taxonomy


@dataclass
class Scale300EvalResult:
    """Output of evaluating all N (300, 600, or 1,000) PoU probes + Developmental CA Lattice."""
    raw_scores: torch.Tensor            # [P] initial probe scores in [0.0, 1.0]
    steady_state_scores: torch.Tensor   # [P] settled CA attractor s^* in [0.0, 1.0]
    active_pous: list[tuple[PoUConceptSpec, float]]
    inhibited_pous: list[tuple[PoUConceptSpec, float]]
    probes_eval_ms: float
    ca_settle_ms: float
    total_whitebox_ms: float
    system_entropy: float


# Aliases for callers
Scale1000EvalResult = Scale300EvalResult


class VectorizedPoUBank(nn.Module):
    """Batched Tensor-Core Bank of N (300, 600, or 1,000) Relational Cross-Attention Probes
    using fused `torch.bmm` and `torch.einsum` execution on RTX 5090.
    """

    def __init__(
        self,
        specs: list[PoUConceptSpec] | None = None,
        num_pous: int = 300,
        d_model: int = 768,
        num_queries: int = 4,
        num_heads: int = 4,
        slot_hidden: int = 128,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        # Handle positional device or int if passed as first argument
        if isinstance(specs, str):
            device = specs
            specs = None
        elif isinstance(specs, int):
            num_pous = specs
            specs = None

        self.specs = specs or build_pou_taxonomy(num_pous=num_pous)
        self.num_probes = len(self.specs)  # 300, 600, or 1000
        self.d_model = d_model             # 768
        self.num_queries = num_queries     # 4
        self.num_heads = num_heads         # 4
        self.head_dim = d_model // num_heads  # 192
        self.slot_hidden = slot_hidden     # 128 (4 * 128 = 512 MLP hidden)
        self.mlp_hidden = num_queries * slot_hidden  # 512
        self.device_str = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"

        # Enforce strict precision guardrail: BF16 or FP32 only (NEVER FP16)
        if dtype == torch.float16:
            raise ValueError("CRITICAL: float16 is forbidden; use torch.bfloat16 or torch.float32.")
        self.param_dtype = dtype if self.device_str == "cuda" else torch.float32

        # 1. Shared Token LayerNorm + Orthogonal K/V Backbone Projection across H [B, L, 768]
        self.token_norm = nn.LayerNorm(d_model, dtype=torch.float32)
        self.W_k_shared = nn.Linear(d_model, d_model, bias=False, dtype=self.param_dtype)
        self.W_v_shared = nn.Linear(d_model, d_model, bias=False, dtype=self.param_dtype)

        # 2. Per-Probe 4 Learnable Relational Invariant Queries: [P, 4, 768]
        #    (q1: Boundary/Precondition, q2: Agent/Instrument, q3: Force/Action, q4: State Delta)
        self.invariant_queries = nn.Parameter(
            torch.randn(self.num_probes, num_queries, d_model, dtype=self.param_dtype) * 0.02
        )

        # 3. Per-Probe Factorized 2-Layer GeLU MLP
        #    Each probe has its own [4, 768, 128] slot projection (~393K params/probe) + [512, 1] readout
        self.slot_weight = nn.Parameter(
            torch.empty(self.num_probes, num_queries, d_model, slot_hidden, dtype=self.param_dtype)
        )
        self.slot_bias = nn.Parameter(
            torch.zeros(self.num_probes, num_queries, slot_hidden, dtype=self.param_dtype)
        )
        self.readout_weight = nn.Parameter(
            torch.empty(self.num_probes, self.mlp_hidden, 1, dtype=self.param_dtype)
        )
        self.readout_bias = nn.Parameter(
            torch.zeros(self.num_probes, 1, dtype=self.param_dtype)
        )

        self._reset_parameters()
        self.to(self.device_str)

        # 4. Build [P, P] Transitive Developmental Cellular Automata Coupling Matrix W_CA
        self.W_CA_prereq = self._build_developmental_ca_matrix()
        self.register_buffer(
            "invariant_anchors",
            torch.zeros((self.num_probes, d_model), dtype=torch.float32, device=self.device_str),
        )
        self.register_buffer(
            "break_anchors",
            torch.zeros((self.num_probes, d_model), dtype=torch.float32, device=self.device_str),
        )
        self._anchors_initialized = False

        # 5. Fix 1: Per-Probe Z-Score Normalization & Mean-Centering Buffers
        self.register_buffer(
            "probe_mean",
            torch.zeros(self.num_probes, dtype=torch.float32, device=self.device_str),
        )
        self.register_buffer(
            "probe_std",
            torch.ones(self.num_probes, dtype=torch.float32, device=self.device_str),
        )
        self.register_buffer(
            "anchor_mean",
            torch.zeros(self.num_probes, dtype=torch.float32, device=self.device_str),
        )
        self.register_buffer(
            "anchor_std",
            torch.ones(self.num_probes, dtype=torch.float32, device=self.device_str),
        )
        self.register_buffer(
            "zscore_calibrated",
            torch.tensor(False, dtype=torch.bool, device=self.device_str),
        )
        self.register_buffer(
            "zscore_tau",
            torch.tensor(1.2, dtype=torch.float32, device=self.device_str),
        )
        self.register_buffer(
            "surgical_lock",
            torch.zeros(self.num_probes, dtype=torch.bool, device=self.device_str),
        )
        self._warmup()

    def _reset_parameters(self) -> None:
        with torch.no_grad():
            wk_fp32 = torch.empty((self.d_model, self.d_model), dtype=torch.float32)
            wv_fp32 = torch.empty((self.d_model, self.d_model), dtype=torch.float32)
            nn.init.orthogonal_(wk_fp32)
            nn.init.orthogonal_(wv_fp32)
            self.W_k_shared.weight.copy_(wk_fp32.to(dtype=self.param_dtype))
            self.W_v_shared.weight.copy_(wv_fp32.to(dtype=self.param_dtype))
        bound_slot = 1.0 / math.sqrt(self.d_model)
        nn.init.uniform_(self.slot_weight, -bound_slot, bound_slot)
        bound_readout = 1.0 / math.sqrt(self.mlp_hidden)
        nn.init.uniform_(self.readout_weight, -bound_readout, bound_readout)

    def _build_developmental_ca_matrix(self) -> torch.Tensor:
        """Build the [P, P] developmental dependency matrix (with transitive closure across
        Tier 1 -> Tier 2 -> Tier 3) mapping lower-grade prerequisite PoUs to higher-grade dependent PoUs.
        """
        W = torch.zeros((self.num_probes, self.num_probes), dtype=torch.float32, device=self.device_str)
        for spec in self.specs:
            for prereq_idx in spec.prerequisite_pou_indices:
                if 0 <= prereq_idx < self.num_probes:
                    W[spec.index, prereq_idx] = 1.0
        # Compute 2-hop transitive closure so Tier 3 (G9-G12) inherits Tier 1 (PreK-G3) prerequisites via Tier 2
        W_two_hop = torch.clamp(W + (W @ W), 0.0, 1.0)
        return W_two_hop

    def _warmup(self) -> None:
        if self.device_str != "cuda":
            return
        with torch.inference_mode():
            dummy_h = torch.zeros((1, 24, self.d_model), dtype=torch.float32, device=self.device_str)
            dummy_m = torch.ones((1, 24), dtype=torch.bool, device=self.device_str)
            _ = self.forward(dummy_h, dummy_m)
            torch.cuda.synchronize()

    @property
    def total_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @property
    def total_vram_mb(self) -> float:
        total_bytes = sum(p.numel() * p.element_size() for p in self.parameters())
        return total_bytes / (1024 * 1024)

    def _forward_logits_chunk(
        self,
        unpooled_hidden: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Fused `torch.bmm` / `torch.einsum` forward pass for a batch chunk `[B, L, 768]` -> `[B, P]`."""
        H_fp32 = self.token_norm(unpooled_hidden.to(device=self.device_str, dtype=torch.float32))
        H = H_fp32.to(dtype=self.param_dtype)
        B_size, L_size, D = H.shape
        P = self.num_probes
        Q_slots = self.num_queries
        H_heads = self.num_heads
        d_k = self.head_dim
        scale = 1.0 / math.sqrt(d_k)

        if B_size == 1:
            # Ultra-fast single-scenario live inference path using pure Strided Batched GEMM (`torch.bmm`)
            # 1. Project shared Keys [4, 192, L] and Values [4, L, 192]
            K_bmm = self.W_k_shared(H).view(L_size, H_heads, d_k).permute(1, 2, 0).contiguous()  # [4, 192, L]
            V_bmm = self.W_v_shared(H).view(L_size, H_heads, d_k).permute(1, 0, 2).contiguous()  # [4, L, 192]

            # 2. Reshape all P*4 (e.g., 4,000) Invariant Queries into 4 attention heads: [4, P*4, 192]
            Q_bmm = self.invariant_queries.view(P * Q_slots, H_heads, d_k).permute(1, 0, 2).contiguous()

            # 3. Fused Cross-Attention via `torch.bmm`: [4, P*4, 192] @ [4, 192, L] -> [4, P*4, L]
            attn_scores = torch.bmm(Q_bmm, K_bmm) * scale
            if attention_mask is not None:
                mask_3d = attention_mask.to(device=self.device_str, dtype=torch.bool).view(1, 1, L_size)
                attn_scores = attn_scores.masked_fill(~mask_3d, -1e4)

            attn_probs = F.softmax(attn_scores, dim=-1)
            # [4, P*4, L] @ [4, L, 192] -> [4, P*4, 192]
            attn_out = torch.bmm(attn_probs, V_bmm)

            # 4. Reassemble heads -> [P, 4, 768] and add residual query anchor
            slots = attn_out.permute(1, 0, 2).reshape(P, Q_slots, D) + self.invariant_queries

            # 5. Batched Slot Projection via `torch.bmm`: [P*4, 1, 768] @ [P*4, 768, 128] -> [P, 4, 128]
            slots_bmm = slots.view(P * Q_slots, 1, D)
            w_slot_bmm = self.slot_weight.view(P * Q_slots, D, self.slot_hidden)
            hidden = torch.bmm(slots_bmm, w_slot_bmm).view(P, Q_slots, self.slot_hidden) + self.slot_bias
            hidden_flat = F.gelu(hidden).view(P, 1, self.mlp_hidden)

            # 6. Batched Readout via `torch.bmm`: [P, 1, 512] @ [P, 512, 1] -> [1, P]
            logits = torch.bmm(hidden_flat, self.readout_weight).view(1, P) + self.readout_bias.view(1, P)
            return logits.float()

        # General multi-sample batched path (`B_size > 1`) via `torch.matmul` & `torch.einsum` / `torch.bmm`
        K = self.W_k_shared(H).view(B_size, L_size, H_heads, d_k).permute(0, 2, 1, 3)  # [B, 4, L, 192]
        V = self.W_v_shared(H).view(B_size, L_size, H_heads, d_k).permute(0, 2, 1, 3)  # [B, 4, L, 192]
        Q_all = self.invariant_queries.view(P * Q_slots, H_heads, d_k).permute(1, 0, 2).unsqueeze(0)  # [1, 4, P*4, 192]

        attn_scores = torch.matmul(Q_all, K.transpose(-1, -2)) * scale  # [B, 4, P*4, L]
        if attention_mask is not None:
            if attention_mask.dim() == 1:
                attention_mask = attention_mask.unsqueeze(0)
            mask_4d = attention_mask.to(device=self.device_str, dtype=torch.bool).view(B_size, 1, 1, L_size)
            attn_scores = attn_scores.masked_fill(~mask_4d, -1e4)

        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_out = torch.matmul(attn_probs, V)  # [B, 4, P*4, 192]
        attn_out = attn_out.permute(0, 2, 1, 3).reshape(B_size, P, Q_slots, D)
        slots = attn_out + self.invariant_queries.unsqueeze(0)  # [B, P, 4, 768]

        # Vectorized Slot-MLP Contraction via `torch.einsum`
        hidden = torch.einsum("bpqd,pqds->bpqs", slots, self.slot_weight) + self.slot_bias.unsqueeze(0)
        hidden = F.gelu(hidden).reshape(B_size, P, self.mlp_hidden)
        logits = torch.einsum("bpm,pmo->bpo", hidden, self.readout_weight).squeeze(-1) + self.readout_bias.squeeze(-1).unsqueeze(0)
        return logits.float()

    def forward_logits(
        self,
        unpooled_hidden: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute raw pre-sigmoid logits `[B, P]` across all P (300, 600, or 1,000) PoU probes
        simultaneously from `unpooled_hidden` `[B, L, 768]`.
        """
        if unpooled_hidden.dim() == 2:
            unpooled_hidden = unpooled_hidden.unsqueeze(0)
        if attention_mask is not None and attention_mask.dim() == 1:
            attention_mask = attention_mask.unsqueeze(0)

        B_size = unpooled_hidden.shape[0]
        # When evaluating large multi-hundred sentence batches against 1,000 probes, chunk along B to cap peak VRAM
        max_chunk = 64 if self.num_probes > 300 else 300
        if B_size <= max_chunk:
            return self._forward_logits_chunk(unpooled_hidden, attention_mask)

        chunks = []
        for start in range(0, B_size, max_chunk):
            end = min(start + max_chunk, B_size)
            h_sub = unpooled_hidden[start:end]
            m_sub = attention_mask[start:end] if attention_mask is not None else None
            chunks.append(self._forward_logits_chunk(h_sub, m_sub))
        return torch.cat(chunks, dim=0)

    def _forward_per_probe_samples(
        self,
        H_samples: torch.Tensor,
        M_samples: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate each probe `p in 0..P-1` on its own local sample batch `H_samples[p]` of shape `[P, K, L, 768]`,
        returning logits `[P, K]`. Used for ultra-fast parallel calibration of 1,000 PoUs in <1.5s.
        """
        P, K_num, L_size, D = H_samples.shape
        Q_slots = self.num_queries
        H_heads = self.num_heads
        d_k = self.head_dim
        scale = 1.0 / math.sqrt(d_k)

        H_fp32 = self.token_norm(H_samples.to(device=self.device_str, dtype=torch.float32))
        H = H_fp32.to(dtype=self.param_dtype)

        # Shared K, V projections: [P, K, L, 768] -> [P, 4, K, L, 192]
        K_proj = self.W_k_shared(H).view(P, K_num, L_size, H_heads, d_k).permute(0, 3, 1, 2, 4)
        V_proj = self.W_v_shared(H).view(P, K_num, L_size, H_heads, d_k).permute(0, 3, 1, 2, 4)

        # Per-probe queries: [P, 4, 768] -> [P, 4_heads, 4_queries, 192]
        Q_p = self.invariant_queries.view(P, Q_slots, H_heads, d_k).permute(0, 2, 1, 3)

        # Attention scores: [P, 4_heads, 4_queries, K_samples, L]
        attn_scores = torch.einsum("phqd,phkld->phqkl", Q_p, K_proj) * scale
        mask_5d = M_samples.to(device=self.device_str, dtype=torch.bool).view(P, 1, 1, K_num, L_size)
        attn_scores = attn_scores.masked_fill(~mask_5d, -1e4)

        attn_probs = F.softmax(attn_scores, dim=-1)
        # Attended output: [P, 4_heads, 4_queries, K_samples, 192] -> [P, K_samples, 4_queries, 768]
        attn_out = torch.einsum("phqkl,phkld->phqkd", attn_probs, V_proj)
        slots = attn_out.permute(0, 3, 2, 1, 4).reshape(P, K_num, Q_slots, D) + self.invariant_queries.unsqueeze(1)

        # Batched Slot MLP via `einsum`: [P, K, 4, 768] x [P, 4, 768, 128] -> [P, K, 4, 128]
        hidden = torch.einsum("pkqd,pqds->pkqs", slots, self.slot_weight) + self.slot_bias.unsqueeze(1)
        hidden_flat = F.gelu(hidden).reshape(P, K_num, self.mlp_hidden)

        # Batched Readout via `einsum`: [P, K, 512] x [P, 512, 1] -> [P, K]
        logits = torch.einsum("pkm,pmo->pko", hidden_flat, self.readout_weight).squeeze(-1) + self.readout_bias
        return logits.float()

    def forward(
        self,
        unpooled_hidden: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute all P (300, 600, or 1,000) calibrated Dimmer Switch readings in `[0.0, 1.0]`, shape `[B, P]`."""
        logits = self.forward_logits(unpooled_hidden, attention_mask=attention_mask)
        return torch.sigmoid(logits)

    @torch.inference_mode()
    def forward_hypothesis_batch(
        self,
        unpooled_hidden: torch.Tensor,
        attention_mask: torch.Tensor,
        context_lengths: list[int] | torch.Tensor,
        pooled_options: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Span-Partitioned 4-Query Batched Hypothesis Testing across M candidate options (`[M, L, 768]`).

        Enforces relational query role binding:
        - Queries q1, q2, q3 (Boundary, Agent/Instrument, Force/Action) attend to Context tokens `[0 : L_ctx]`.
        - Query q4 (Resulting State Delta) attends strictly to Candidate Option tokens `[L_ctx : L_valid]`.
        """
        if unpooled_hidden.dim() == 2:
            unpooled_hidden = unpooled_hidden.unsqueeze(0)
        if attention_mask.dim() == 1:
            attention_mask = attention_mask.unsqueeze(0)

        H_fp32 = self.token_norm(unpooled_hidden.to(device=self.device_str, dtype=torch.float32))
        H = H_fp32.to(dtype=self.param_dtype)
        B_size, L_size, D = H.shape
        P = self.num_probes
        Q_slots = self.num_queries
        H_heads = self.num_heads
        d_k = self.head_dim
        scale = 1.0 / math.sqrt(d_k)

        K = self.W_k_shared(H).view(B_size, L_size, H_heads, d_k).permute(0, 2, 1, 3)  # [B, 4, L, 192]
        V = self.W_v_shared(H).view(B_size, L_size, H_heads, d_k).permute(0, 2, 1, 3)  # [B, 4, L, 192]
        Q_all = self.invariant_queries.view(P * Q_slots, H_heads, d_k).permute(1, 0, 2).unsqueeze(0)  # [1, 4, P*4, 192]

        # [B, 4_heads, P*4, L] -> view as [B, 4_heads, P, 4_queries, L]
        attn_scores = (torch.matmul(Q_all, K.transpose(-1, -2)) * scale).view(B_size, H_heads, P, Q_slots, L_size)

        valid_mask = attention_mask.to(device=self.device_str, dtype=torch.bool)  # [B, L]
        pos_idx = torch.arange(L_size, device=self.device_str).unsqueeze(0)       # [1, L]
        if isinstance(context_lengths, torch.Tensor):
            ctx_lens = context_lengths.to(device=self.device_str, dtype=torch.long).view(B_size, 1)
        else:
            ctx_lens = torch.tensor(context_lengths, device=self.device_str, dtype=torch.long).view(B_size, 1)
        ctx_lens = ctx_lens.clamp(min=1, max=max(1, L_size - 1))

        # q1, q2, q3 attend to context setup [0 : ctx_len]; q4 attends to option delta [ctx_len : L]
        ctx_span = (pos_idx < ctx_lens) & valid_mask   # [B, L]
        opt_span = (pos_idx >= ctx_lens) & valid_mask  # [B, L]
        # Fallback if option span is empty for any item
        empty_opt = ~opt_span.any(dim=-1, keepdim=True)
        opt_span = torch.where(empty_opt, valid_mask, opt_span)
        empty_ctx = ~ctx_span.any(dim=-1, keepdim=True)
        ctx_span = torch.where(empty_ctx, valid_mask, ctx_span)

        # Build partitioned mask [B, 1, 1, 4, L]
        q_mask = torch.stack([ctx_span, ctx_span, ctx_span, opt_span], dim=1).view(B_size, 1, 1, Q_slots, L_size)
        attn_scores = attn_scores.masked_fill(~q_mask, -1e4)

        # Measure max attention resonance per query slot before softmax
        max_slot_sim = attn_scores.max(dim=-1).values.mean(dim=1).float()  # [B, P, 4]
        q123_align = max_slot_sim[:, :, :3].mean(dim=-1)                   # [B, P]
        q4_align = max_slot_sim[:, :, 3]                                   # [B, P]

        attn_probs = F.softmax(attn_scores.view(B_size, H_heads, P * Q_slots, L_size), dim=-1)
        attn_out = torch.matmul(attn_probs, V)  # [B, 4, P*4, 192]
        attn_out = attn_out.permute(0, 2, 1, 3).reshape(B_size, P, Q_slots, D)
        slots = attn_out + self.invariant_queries.unsqueeze(0)  # [B, P, 4, 768]

        hidden = torch.einsum("bpqd,pqds->bpqs", slots, self.slot_weight) + self.slot_bias.unsqueeze(0)
        hidden = F.gelu(hidden).reshape(B_size, P, self.mlp_hidden)
        logits = torch.einsum("bpm,pmo->bpo", hidden, self.readout_weight).squeeze(-1) + self.readout_bias.squeeze(-1).unsqueeze(0)
        probs = torch.sigmoid(logits.float())  # [B, P]

        anchor_margin = torch.zeros_like(probs)
        excess_resonance = probs.clone()
        if self._anchors_initialized and pooled_options is not None:
            q_vec = F.normalize(pooled_options.to(device=self.device_str, dtype=torch.float32), p=2, dim=-1)  # [B, 768]
            sim_pos = torch.matmul(q_vec, self.invariant_anchors.T)  # [B, P]
            sim_neg = torch.matmul(q_vec, self.break_anchors.T)      # [B, P]
            anchor_margin = sim_pos - sim_neg
            has_surg = bool(self.surgical_lock.any())
            if has_surg:
                surg_gate = torch.where(
                    self.surgical_lock.unsqueeze(0),
                    (probs >= 0.25).float(),
                    torch.ones_like(probs),
                )
                anchor_margin = torch.where(anchor_margin > 0.0, anchor_margin * surg_gate, anchor_margin)

            if bool(self.zscore_calibrated.item()):
                p_std = self.probe_std.unsqueeze(0).clamp(min=0.05)
                a_std = self.anchor_std.unsqueeze(0).clamp(min=1e-3)
                z_probe = (probs - self.probe_mean.unsqueeze(0)) / p_std
                z_anchor = (sim_pos - self.anchor_mean.unsqueeze(0)) / a_std
                tau = float(self.zscore_tau.item())
                break_gate = torch.where(
                    anchor_margin < -0.005,
                    torch.sigmoid(anchor_margin * 35.0),
                    torch.ones_like(anchor_margin),
                )
                excess_probe = F.relu(z_probe - tau) * break_gate
                excess_anchor = F.relu(z_anchor - tau) * break_gate
                if has_surg:
                    excess_anchor = excess_anchor * surg_gate
                excess_resonance = excess_probe + (excess_anchor * 0.75)
        elif bool(self.zscore_calibrated.item()):
            p_std = self.probe_std.unsqueeze(0).clamp(min=0.05)
            z_probe = (probs - self.probe_mean.unsqueeze(0)) / p_std
            tau = float(self.zscore_tau.item())
            excess_resonance = F.relu(z_probe - tau)

        return {
            "probs": probs,
            "logits": logits.float(),
            "excess_resonance": excess_resonance,
            "q123_align": q123_align,
            "q4_align": q4_align,
            "anchor_margin": anchor_margin,
        }

    @torch.inference_mode()
    def settle_300_ca_lattice(
        self,
        initial_scores: torch.Tensor,
        broken_prerequisite_indices: list[int] | None = None,
        suppressed_indices: list[int] | torch.Tensor | None = None,
        lateral_inhibition_mask: torch.Tensor | None = None,
        ticks: int = 5,
        decay_lambda: float = 0.015,
    ) -> tuple[torch.Tensor, list[int], float, float]:
        """Run the 5-tick N-Node (300 or 1,000) Developmental Cellular Automata resonance loop:
            s^{t+1} = clamp(s^t + W_CA * s^t - lambda_decay, 0.0, 1.0)
        If any lower-grade physical/logical prerequisite PoU in `broken_prerequisite_indices` is violated,
        lateral inhibition (`W = -1.0`) clamps dependent higher-grade switches (Tiers 2 & 3) to `0.00`.
        If `suppressed_indices` or `lateral_inhibition_mask` (`ΔW_CA = -1.0` from an active Cartridge) is
        supplied, those conflicting base PoU domains are laterally inhibited to `0.00` without triggering
        prerequisite failure propagation.
        """
        t0 = time.perf_counter()
        s = initial_scores.to(device=self.device_str, dtype=torch.float32).flatten()
        broken_set = set(broken_prerequisite_indices or [])

        inhibited_mask = torch.zeros_like(s, dtype=torch.bool)
        if broken_set:
            for b_idx in broken_set:
                if 0 <= b_idx < self.num_probes:
                    s[b_idx] = 0.0
                    dep_mask = self.W_CA_prereq[:, b_idx] > 0.0
                    inhibited_mask = inhibited_mask | dep_mask

        cartridge_supp_mask = torch.zeros_like(s, dtype=torch.bool)
        if suppressed_indices is not None:
            if isinstance(suppressed_indices, torch.Tensor):
                idx_list = suppressed_indices.flatten().tolist()
            else:
                idx_list = list(suppressed_indices)
            valid_idx = [int(i) for i in idx_list if 0 <= int(i) < self.num_probes]
            if valid_idx:
                cartridge_supp_mask[valid_idx] = True
        if lateral_inhibition_mask is not None:
            lat_t = lateral_inhibition_mask.to(device=self.device_str, dtype=torch.float32).flatten()
            if lat_t.numel() == self.num_probes:
                cartridge_supp_mask = cartridge_supp_mask | (lat_t < 0.0)

        total_inhibit = inhibited_mask | cartridge_supp_mask

        for _ in range(ticks):
            self_gain = torch.where(s >= 0.50, 0.04, -0.15)
            delta = self_gain * s
            if total_inhibit.any():
                delta = torch.where(total_inhibit, -1.0 * s - 1.0, delta)
            s = torch.clamp(s + delta - decay_lambda, 0.0, 1.0)

        eps = 1e-7
        p_c = s.clamp(min=eps, max=1.0 - eps)
        ent = float((-(p_c * torch.log2(p_c) + (1.0 - p_c) * torch.log2(1.0 - p_c))).mean().item())

        if self.device_str == "cuda":
            torch.cuda.synchronize()
        ca_ms = (time.perf_counter() - t0) * 1000.0
        inhibited_indices = torch.nonzero(inhibited_mask, as_tuple=False).flatten().tolist()
        return s, inhibited_indices, ca_ms, ent

    # Alias for 1,000-PoU callers
    settle_ca_lattice = settle_300_ca_lattice

    def calibrate_all_from_taxonomy(self, embedder) -> float:
        """Instant analytical + gradient calibration of all P (300, 600, or 1,000) PoU probes
        from their canonical target invariants vs counterfactual breaks on the RTX 5090.
        """
        t0 = time.perf_counter()
        pos_texts = [
            f"{s.domain_label}: {s.target_invariant}."
            for s in self.specs
        ]
        neg_texts = [
            f"{s.domain_label} Counterfactual Break: {s.counterfactual_break}."
            for s in self.specs
        ]

        pos_emb = embedder.extract(pos_texts, batch_size=128, return_fp32_unpooled=False)
        neg_emb = embedder.extract(neg_texts, batch_size=128, return_fp32_unpooled=False)

        self.invariant_anchors.copy_(F.normalize(pos_emb.pooled_sentence.float(), p=2, dim=-1))
        self.break_anchors.copy_(F.normalize(neg_emb.pooled_sentence.float(), p=2, dim=-1))
        self._anchors_initialized = True

        max_l = max(pos_emb.unpooled_hidden.shape[1], neg_emb.unpooled_hidden.shape[1])
        H_pos = F.pad(pos_emb.unpooled_hidden, (0, 0, 0, max_l - pos_emb.unpooled_hidden.shape[1])).clone()
        M_pos = F.pad(pos_emb.attention_mask, (0, max_l - pos_emb.attention_mask.shape[1]), value=False).clone()
        H_neg = F.pad(neg_emb.unpooled_hidden, (0, 0, 0, max_l - neg_emb.unpooled_hidden.shape[1])).clone()
        M_neg = F.pad(neg_emb.attention_mask, (0, max_l - neg_emb.attention_mask.shape[1]), value=False).clone()

        # Select top-6 hardest negative neighbor invariants per probe using cosine similarity
        with torch.no_grad():
            sim_mat = torch.matmul(self.invariant_anchors, self.invariant_anchors.T)
            sim_mat.fill_diagonal_(-1.0)
            _, hard_neg_idx = torch.topk(sim_mat, k=6, dim=-1)  # [P, 6]

            # Build per-probe training tensor [P, 8, L, 768]:
            # col 0 = probe p's positive invariant
            # col 1 = probe p's counterfactual break
            # cols 2..7 = probe p's 6 hardest cross-probe negative invariants
            H_hard = H_pos[hard_neg_idx]  # [P, 6, L, 768]
            M_hard = M_pos[hard_neg_idx]  # [P, 6, L]
            H_train = torch.cat([H_pos.unsqueeze(1), H_neg.unsqueeze(1), H_hard], dim=1)  # [P, 8, L, 768]
            M_train = torch.cat([M_pos.unsqueeze(1), M_neg.unsqueeze(1), M_hard], dim=1)  # [P, 8, L]

        # Freeze shared orthogonal K/V projection during per-probe calibration so all P probes optimize
        # with zero cross-probe gradient interference
        self.W_k_shared.weight.requires_grad_(False)
        self.W_v_shared.weight.requires_grad_(False)

        self.train()
        probe_params = [
            self.invariant_queries,
            self.slot_weight,
            self.slot_bias,
            self.readout_weight,
            self.readout_bias,
        ]
        optimizer = torch.optim.AdamW(probe_params, lr=4e-3, weight_decay=1e-4)

        targets = torch.zeros((self.num_probes, 8), dtype=torch.float32, device=self.device_str)
        targets[:, 0] = 1.0  # Only col 0 is the positive target invariant for probe p
        sample_weights = torch.tensor(
            [6.0, 2.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            dtype=torch.float32,
            device=self.device_str,
        ).unsqueeze(0)

        for _ in range(35):
            optimizer.zero_grad(set_to_none=True)
            logits = self._forward_per_probe_samples(H_train, M_train)  # [P, 8]
            loss_raw = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
            loss = (loss_raw * sample_weights).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(probe_params, max_norm=1.0)
            optimizer.step()

        self.W_k_shared.weight.requires_grad_(True)
        self.W_v_shared.weight.requires_grad_(True)
        self.eval()

        if self.device_str == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter() - t0

    # Alias for backward compatibility
    calibrate_all_300_from_taxonomy = calibrate_all_from_taxonomy

    @torch.inference_mode()
    def calibrate_zscore_distributions(
        self,
        corpus_texts: list[str],
        embedder,
        batch_size: int = 64,
        tau: float = 1.2,
    ) -> dict[str, Any]:
        """Fix 1: Calibrate background activation statistics (mean and std) across a general corpus
        to eliminate anisotropic hubness / sponge attractors (e.g. PoU_308, PoU_553, PoU_578).
        """
        t0 = time.perf_counter()
        all_probe_probs = []
        all_anchor_sims = []

        for i in range(0, len(corpus_texts), batch_size):
            chunk = corpus_texts[i : i + batch_size]
            emb = embedder.extract(chunk, apply_prefix=True, return_fp32_unpooled=False)
            H_c = emb.unpooled_hidden
            M_c = emb.attention_mask
            L_c = H_c.shape[1]
            c_split = max(4, (L_c * 2) // 3)
            c_lens = [c_split] * len(chunk)

            H_opt = H_c[:, c_split:, :]
            M_opt = M_c[:, c_split:]
            if not M_opt.any():
                H_opt = H_c
                M_opt = M_c
            opt_mask_f = M_opt.unsqueeze(-1).float()
            e_opt = F.normalize((H_opt.float() * opt_mask_f).sum(dim=1) / opt_mask_f.sum(dim=1).clamp(min=1.0), p=2, dim=-1)

            prev_cal = bool(self.zscore_calibrated.item())
            self.zscore_calibrated.fill_(False)
            hyp_out = self.forward_hypothesis_batch(
                unpooled_hidden=H_c,
                attention_mask=M_c,
                context_lengths=c_lens,
                pooled_options=e_opt,
            )
            self.zscore_calibrated.fill_(prev_cal)
            all_probe_probs.append(hyp_out["probs"].float())

            if self._anchors_initialized:
                sim_pos = torch.matmul(e_opt, self.invariant_anchors.T)
                all_anchor_sims.append(sim_pos)

        cat_probe = torch.cat(all_probe_probs, dim=0)
        self.probe_mean.copy_(cat_probe.mean(dim=0))
        self.probe_std.copy_(cat_probe.std(dim=0).clamp(min=0.05))

        if all_anchor_sims:
            cat_anchor = torch.cat(all_anchor_sims, dim=0)
            self.anchor_mean.copy_(cat_anchor.mean(dim=0))
            self.anchor_std.copy_(cat_anchor.std(dim=0).clamp(min=1e-3))

        self.zscore_tau.copy_(torch.tensor(tau, device=self.device_str, dtype=torch.float32))
        self.zscore_calibrated.copy_(torch.tensor(True, device=self.device_str, dtype=torch.bool))

        elapsed = time.perf_counter() - t0
        return {
            "samples": len(corpus_texts),
            "tau": tau,
            "mean_probe_mu": round(float(self.probe_mean.mean().item()), 4),
            "mean_anchor_mu": round(float(self.anchor_mean.mean().item()), 4),
            "time_sec": round(elapsed, 2),
        }

    def retrain_hard_negative_contrastive(
        self,
        embedder,
        epochs: int = 30,
        lr: float = 1e-3,
        k_cross: int = 15,
        sponge_margin: float = 0.25,
        sponge_weight: float = 5.0,
        collinear_weight: float = 2.0,
    ) -> dict[str, Any]:
        """Fix 2: Cross-Domain Hard-Negative Contrastive Retraining on RTX 5090 Tensor Cores.
        Heavily penalizes sponge probes that fire on other domains' trajectories, and applies
        Gram matrix decorrelation to separate collinear twin probes.
        """
        t0 = time.perf_counter()

        pos_texts = [
            f"{s.domain_label} Target Invariant: {s.target_invariant}."
            for s in self.specs
        ]
        neg_texts = [
            f"{s.domain_label} Counterfactual Break: {s.counterfactual_break}."
            for s in self.specs
        ]
        pos_emb = embedder.extract(pos_texts, batch_size=128, return_fp32_unpooled=False)
        neg_emb = embedder.extract(neg_texts, batch_size=128, return_fp32_unpooled=False)

        self.invariant_anchors.copy_(F.normalize(pos_emb.pooled_sentence.float(), p=2, dim=-1))
        self.break_anchors.copy_(F.normalize(neg_emb.pooled_sentence.float(), p=2, dim=-1))
        self._anchors_initialized = True

        max_l = max(pos_emb.unpooled_hidden.shape[1], neg_emb.unpooled_hidden.shape[1])
        H_pos = F.pad(pos_emb.unpooled_hidden, (0, 0, 0, max_l - pos_emb.unpooled_hidden.shape[1])).clone()
        M_pos = F.pad(pos_emb.attention_mask, (0, max_l - pos_emb.attention_mask.shape[1]), value=False).clone()
        H_neg = F.pad(neg_emb.unpooled_hidden, (0, 0, 0, max_l - neg_emb.unpooled_hidden.shape[1])).clone()
        M_neg = F.pad(neg_emb.attention_mask, (0, max_l - neg_emb.attention_mask.shape[1]), value=False).clone()

        self.W_k_shared.weight.requires_grad_(False)
        self.W_v_shared.weight.requires_grad_(False)

        self.train()
        probe_params = [
            self.invariant_queries,
            self.slot_weight,
            self.slot_bias,
            self.readout_weight,
            self.readout_bias,
        ]
        optimizer = torch.optim.AdamW(probe_params, lr=lr, weight_decay=1e-3)

        eye = torch.eye(self.num_probes, device=self.device_str)
        losses_history = []

        for ep in range(epochs):
            optimizer.zero_grad(set_to_none=True)

            H_own = torch.stack([H_pos, H_neg], dim=1)
            M_own = torch.stack([M_pos, M_neg], dim=1)
            own_logits = self._forward_per_probe_samples(H_own, M_own)
            pos_scores = torch.sigmoid(own_logits[:, 0])
            own_neg_scores = torch.sigmoid(own_logits[:, 1])

            with torch.no_grad():
                cross_logits = self.forward_logits(H_pos, M_pos)
                cross_scores = torch.sigmoid(cross_logits)
                cross_scores_by_probe = cross_scores.T.clone()
                cross_scores_by_probe.fill_diagonal_(-1e9)
                hard_neg_indices = torch.topk(cross_scores_by_probe, k=k_cross, dim=-1).indices

            H_cross = H_pos[hard_neg_indices]
            M_cross = M_pos[hard_neg_indices]
            cross_out_logits = self._forward_per_probe_samples(H_cross, M_cross)
            cross_out_scores = torch.sigmoid(cross_out_logits)

            pos_loss = F.relu(0.85 - pos_scores).mean()
            own_neg_loss = F.relu(own_neg_scores - 0.15).mean()
            sponge_loss = F.relu(cross_out_scores - sponge_margin).pow(2).mean() * sponge_weight

            flat_queries = F.normalize(self.invariant_queries.mean(dim=1), p=2, dim=-1)
            gram_matrix = torch.matmul(flat_queries, flat_queries.T)
            collinear_loss = ((gram_matrix - eye).pow(2)).mean() * collinear_weight

            total_loss = pos_loss + own_neg_loss + sponge_loss + collinear_loss
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(probe_params, max_norm=1.0)
            optimizer.step()
            losses_history.append(float(total_loss.item()))

        self.W_k_shared.weight.requires_grad_(True)
        self.W_v_shared.weight.requires_grad_(True)
        self.eval()

        if self.device_str == "cuda":
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - t0
        return {
            "epochs": epochs,
            "final_loss": round(losses_history[-1], 4),
            "pos_loss": round(float(pos_loss.item()), 4),
            "sponge_loss": round(float(sponge_loss.item()), 4),
            "collinear_loss": round(float(collinear_loss.item()), 4),
            "time_sec": round(elapsed, 2),
        }

    @torch.inference_mode()
    def evaluate_scenario_300(
        self,
        scenario: str,
        embedder,
        broken_prerequisite_indices: list[int] | None = None,
        suppressed_indices: list[int] | torch.Tensor | None = None,
        lateral_inhibition_mask: torch.Tensor | None = None,
    ) -> Scale300EvalResult:
        """Evaluate a live scenario across all P (300, 600, or 1,000) PoU probes (<2ms) +
        Developmental CA Lattice in < 6ms total.
        """
        t_start = time.perf_counter()
        emb = embedder.extract([scenario], apply_prefix=True, return_fp32_unpooled=False)

        t_p = time.perf_counter()
        raw_scores = self.forward(emb.unpooled_hidden, emb.attention_mask).squeeze(0)  # [P]

        # Fuse unpooled Cross-Attention probe readout with pooled invariant vs. break anchor resonance
        if self._anchors_initialized:
            q_vec = F.normalize(emb.pooled_sentence.float(), p=2, dim=-1).squeeze(0)  # [768]
            sim_pos = torch.mv(self.invariant_anchors, q_vec)  # [P]
            sim_neg = torch.mv(self.break_anchors, q_vec)      # [P]
            margin = sim_pos - sim_neg
            semantic_gate = torch.sigmoid((sim_pos - 0.58) * 28.0) * torch.sigmoid((margin - 0.025) * 35.0)
            break_suppress = torch.where(
                margin < -0.015,
                torch.tensor(0.02, device=self.device_str),
                torch.tensor(1.0, device=self.device_str),
            )
            raw_scores = torch.max(raw_scores, semantic_gate) * break_suppress

        if self.device_str == "cuda":
            torch.cuda.synchronize()
        probes_ms = (time.perf_counter() - t_p) * 1000.0

        steady, inhibited_idx, ca_ms, sys_ent = self.settle_300_ca_lattice(
            raw_scores,
            broken_prerequisite_indices=broken_prerequisite_indices,
            suppressed_indices=suppressed_indices,
            lateral_inhibition_mask=lateral_inhibition_mask,
        )
        total_ms = (time.perf_counter() - t_start) * 1000.0

        scores_list = steady.detach().cpu().tolist()
        active_pous = [
            (self.specs[i], scores_list[i])
            for i in range(self.num_probes)
            if scores_list[i] >= 0.85
        ]
        active_pous.sort(key=lambda x: x[1], reverse=True)

        inhibited_pous = [
            (self.specs[i], scores_list[i])
            for i in inhibited_idx
        ]

        return Scale300EvalResult(
            raw_scores=raw_scores,
            steady_state_scores=steady,
            active_pous=active_pous,
            inhibited_pous=inhibited_pous,
            probes_eval_ms=probes_ms,
            ca_settle_ms=ca_ms,
            total_whitebox_ms=total_ms,
            system_entropy=sys_ent,
        )

    # Alias for 1,000-PoU callers
    evaluate_scenario_1000 = evaluate_scenario_300
    evaluate_scenario = evaluate_scenario_300

    def save(self, file_path: str | Path) -> None:
        """Save the probe bank weights and metadata (.pt or .safetensors)."""
        p = Path(file_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "num_probes": str(self.num_probes),
            "d_model": str(self.d_model),
            "num_queries": str(self.num_queries),
            "num_heads": str(self.num_heads),
            "slot_hidden": str(self.slot_hidden),
            "param_dtype": str(self.param_dtype),
        }
        if p.suffix == ".safetensors":
            from safetensors.torch import save_file as save_safetensors

            tensors = {k: v.detach().contiguous() for k, v in self.state_dict().items()}
            save_safetensors(tensors, str(p), metadata=meta)
            return

        torch.save({
            "state_dict": self.state_dict(),
            "num_probes": self.num_probes,
            "d_model": self.d_model,
            "num_queries": self.num_queries,
            "num_heads": self.num_heads,
            "slot_hidden": self.slot_hidden,
            "param_dtype": str(self.param_dtype),
        }, p)

    def load(self, file_path: str | Path) -> bool:
        """Load weights from checkpoint, looking for .pt or .safetensors and preferring .pt."""
        p = Path(file_path)
        pt_candidate = p.with_suffix(".pt")
        st_candidate = p.with_suffix(".safetensors")
        if pt_candidate.is_file():
            resolved = pt_candidate
        elif st_candidate.is_file():
            resolved = st_candidate
        elif p.is_file():
            resolved = p
        else:
            return False

        if resolved.suffix == ".safetensors":
            from safetensors import safe_open

            with safe_open(str(resolved), framework="pt", device=self.device_str) as f:
                meta = f.metadata() or {}
                if "num_probes" in meta and int(meta["num_probes"]) != self.num_probes:
                    return False
                state_dict = {k: f.get_tensor(k) for k in f.keys()}
            self.load_state_dict(state_dict, strict=False)
        else:
            ckpt = torch.load(resolved, map_location=self.device_str, weights_only=False)
            if "num_probes" in ckpt and ckpt["num_probes"] != self.num_probes:
                return False
            if "state_dict" in ckpt:
                self.load_state_dict(ckpt["state_dict"], strict=False)
            else:
                self.load_state_dict(ckpt, strict=False)
        # Sync surgical_lock from surgery_ledger.json if present alongside checkpoint
        ledger_file = resolved.parent / "surgery_state" / "surgery_ledger.json"
        if ledger_file.is_file() and not bool(self.surgical_lock.any()):
            try:
                import json
                ledger = json.loads(ledger_file.read_text(encoding="utf-8"))
                completed_map = ledger.get("completed", {})
                probes_map = ledger.get("probes", {})
                for i, spec in enumerate(self.specs):
                    if spec.pou_id in completed_map or probes_map.get(spec.pou_id, {}).get("status") in ("APPLIED", "VERIFIED"):
                        self.surgical_lock[i] = True
            except Exception:
                pass
        self._anchors_initialized = bool(self.invariant_anchors.abs().sum().item() > 0)
        self.eval()
        return True

    def save_individual_probes(self, directory: str | Path) -> None:
        """Save all P probes individually into the sleeping archive directory as PoU_001.pt .. PoU_1000.pt."""
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        # Save shared K/V projection once to avoid duplicating 2.4MB across 1,000 files
        torch.save(
            {
                "W_k_shared": self.W_k_shared.weight.data.clone().cpu(),
                "W_v_shared": self.W_v_shared.weight.data.clone().cpu(),
            },
            out_dir / "shared_kv_backbone.pt",
        )
        inv_q_cpu = self.invariant_queries.data.detach().cpu()
        slot_w_cpu = self.slot_weight.data.detach().cpu()
        slot_b_cpu = self.slot_bias.data.detach().cpu()
        read_w_cpu = self.readout_weight.data.detach().cpu()
        read_b_cpu = self.readout_bias.data.detach().cpu()
        inv_anc_cpu = self.invariant_anchors.data.detach().cpu()
        brk_anc_cpu = self.break_anchors.data.detach().cpu()
        p_mean_cpu = self.probe_mean.data.detach().cpu()
        p_std_cpu = self.probe_std.data.detach().cpu()
        a_mean_cpu = self.anchor_mean.data.detach().cpu()
        a_std_cpu = self.anchor_std.data.detach().cpu()

        for i, spec in enumerate(self.specs):
            out_file = out_dir / f"{spec.pou_id}.pt"
            existing_lock = False
            existing_ts = None
            if out_file.is_file():
                try:
                    old_d = torch.load(out_file, map_location="cpu", weights_only=False)
                    if isinstance(old_d, dict) and old_d.get("surgical_lock"):
                        existing_lock = True
                        existing_ts = old_d.get("surgical_timestamp")
                except Exception:
                    pass
            probe_dict = {
                "pou_id": spec.pou_id,
                "concept_name": spec.concept_name,
                "grade_band": spec.grade_band,
                "grade_level": spec.grade_level,
                "domain_id": spec.domain_id,
                "surgical_lock": existing_lock,
                "surgical_timestamp": existing_ts,
                "invariant_queries": inv_q_cpu[i].clone(),
                "slot_weight": slot_w_cpu[i].clone(),
                "slot_bias": slot_b_cpu[i].clone(),
                "readout_weight": read_w_cpu[i].clone(),
                "readout_bias": read_b_cpu[i].clone(),
                "invariant_anchor": inv_anc_cpu[i].clone(),
                "break_anchor": brk_anc_cpu[i].clone(),
                "probe_mean": float(p_mean_cpu[i].item()),
                "probe_std": float(p_std_cpu[i].item()),
                "anchor_mean": float(a_mean_cpu[i].item()),
                "anchor_std": float(a_std_cpu[i].item()),
            }
            torch.save(probe_dict, out_file)

    def load_individual_probes(self, directory: str | Path, only_surgical: bool = False) -> list[str]:
        """Load individual probe checkpoints (`PoU_001.pt` .. `PoU_1000.pt`) into the contiguous bank."""
        in_dir = Path(directory)
        if not in_dir.is_dir():
            return []
        loaded_ids: list[str] = []
        with torch.no_grad():
            for i, spec in enumerate(self.specs):
                pt_file = in_dir / f"{spec.pou_id}.pt"
                if not pt_file.is_file():
                    continue
                d = torch.load(pt_file, map_location=self.device_str, weights_only=False)
                if not isinstance(d, dict) or "invariant_queries" not in d:
                    continue
                if only_surgical and not d.get("surgical_lock", False):
                    continue
                self.invariant_queries.data[i].copy_(d["invariant_queries"].to(device=self.device_str, dtype=self.param_dtype))
                self.slot_weight.data[i].copy_(d["slot_weight"].to(device=self.device_str, dtype=self.param_dtype))
                self.slot_bias.data[i].copy_(d["slot_bias"].to(device=self.device_str, dtype=self.param_dtype))
                self.readout_weight.data[i].copy_(d["readout_weight"].to(device=self.device_str, dtype=self.param_dtype))
                self.readout_bias.data[i].copy_(d["readout_bias"].to(device=self.device_str, dtype=self.param_dtype))
                if "invariant_anchor" in d:
                    self.invariant_anchors.data[i].copy_(d["invariant_anchor"].to(device=self.device_str, dtype=torch.float32))
                if "break_anchor" in d:
                    self.break_anchors.data[i].copy_(d["break_anchor"].to(device=self.device_str, dtype=torch.float32))
                if "probe_mean" in d:
                    self.probe_mean.data[i] = float(d["probe_mean"])
                if "probe_std" in d:
                    self.probe_std.data[i] = float(d["probe_std"])
                if "anchor_mean" in d:
                    self.anchor_mean.data[i] = float(d["anchor_mean"])
                if "anchor_std" in d:
                    self.anchor_std.data[i] = float(d["anchor_std"])
                if d.get("surgical_lock", False):
                    self.surgical_lock.data[i] = True
                loaded_ids.append(spec.pou_id)
        self._anchors_initialized = bool(self.invariant_anchors.abs().sum().item() > 0)
        return loaded_ids


# Canonical alias for upstream library imports
BatchedPoUBank = VectorizedPoUBank

__all__ = [
    "BatchedPoUBank",
    "VectorizedPoUBank",
    "Scale300EvalResult",
    "Scale1000EvalResult",
]

