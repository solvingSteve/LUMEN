"""100-Landmark Absorbing Markov Chain (AMC) Engine & Entropy Tripwire.

Implements PRD Section 6.2 & Section 10:
- Maps step vectors from EmbeddingGemma 2 (`[768]`) onto the 100 fixed Landmarks
  (85 Transient S_T, 15 Absorbing S_A).
- Populates the transition sub-matrices Q (85 x 85) and R (85 x 15) and solves
  analytically on GPU in < 2 milliseconds:
    N = (I - Q)^(-1),   B = N * R
- Evaluates the Shannon Entropy Tripwire:
    H_i = - sum_{k in S_A} B_{ik} log2(B_{ik} + eps)
  * Pass Condition: H_i <= 0.05 and B_{i, target} >= 0.98
  * The Kid's Shrug (ZPD Filter): Discards any input whose max landmark cosine
    similarity < 0.45 or whose absorption entropy > 0.35.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any
import torch
import torch.nn.functional as F

from .landmarks import LandmarkManifold, POU_ABSORBING_MAP


@dataclass
class AMCTrajectoryEvaluation:
    """Result of evaluating a single trajectory or step sequence through the AMC solver."""
    passed_tripwire: bool
    zpd_shrug: bool
    shrug_reason: str | None
    entropy_bits: float
    max_absorption_prob: float
    target_absorption_prob: float
    dominant_sink_id: str
    expected_sink_id: str
    max_landmark_cosine_sim: float
    initial_transient_idx: int
    solve_time_ms: float


class AbsorbingMarkovChainSolver:
    """Analytical GPU Absorbing Markov Chain solver over 85 Transient & 15 Absorbing Landmarks."""

    def __init__(
        self,
        manifold: LandmarkManifold,
        device: str = "cuda",
        entropy_threshold_tau: float = 0.05,
        absorption_prob_threshold: float = 0.98,
        zpd_min_cosine_sim: float = 0.45,
        zpd_max_entropy: float = 0.35,
        q_internal_weight: float = 0.45,
        tau_graph: float = 0.015,
        tau_sink: float = 0.008,
    ) -> None:
        self.manifold = manifold
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.entropy_threshold_tau = float(entropy_threshold_tau)
        self.absorption_prob_threshold = float(absorption_prob_threshold)
        self.zpd_min_cosine_sim = float(zpd_min_cosine_sim)
        self.zpd_max_entropy = float(zpd_max_entropy)
        self.q_internal_weight = float(q_internal_weight)
        self.tau_graph = float(tau_graph)
        self.tau_sink = float(tau_sink)

        self.num_transient = self.manifold.num_transient  # 85
        self.num_absorbing = self.manifold.num_absorbing  # 15

        # Analytical AMC buffers in FP32 on GPU
        self.Q: torch.Tensor | None = None  # [85, 85]
        self.R: torch.Tensor | None = None  # [85, 15]
        self.N: torch.Tensor | None = None  # [85, 85] Fundamental matrix (I - Q)^-1
        self.B: torch.Tensor | None = None  # [85, 15] Absorption probabilities N * R
        self.state_entropies: torch.Tensor | None = None  # [85] Shannon entropy per transient state
        self.last_solve_ms: float = 0.0

        if self.manifold.embeddings is not None:
            self.build_and_solve_baseline()

    @torch.inference_mode()
    def build_and_solve_baseline(
        self,
        empirical_Q_counts: torch.Tensor | None = None,
        empirical_R_counts: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        """Populate sparse transition matrices Q (85x85) and R (85x15) from landmark topology
        (plus optional empirical trajectory transition counts) and solve N = (I - Q)^-1, B = N * R
        analytically on GPU.

        Returns:
            (N, B, solve_time_ms)
        """
        if self.manifold.embeddings is None:
            raise RuntimeError("Manifold landmarks must be encoded before building AMC transition matrix.")

        # Always restore fixed 15-absorbing baseline if dynamic sinks were set
        if getattr(self.manifold, "is_dynamic_sinks", False):
            self.manifold.restore_fixed_absorbing_landmarks()

        # Always restore canonical 100-landmark dimensions (85 transient, 15 absorbing)
        self.num_transient = self.manifold.num_transient
        self.num_absorbing = self.manifold.num_absorbing

        S_T = self.manifold.transient_embeddings.to(self.device, dtype=torch.float32)  # [85, 768]
        S_A = self.manifold.absorbing_embeddings.to(self.device, dtype=torch.float32)  # [15, 768]

        # 1. Precompute static cluster affinity masks on GPU
        cluster_ids_T = [self.manifold.transient_specs[i].cluster for i in range(self.num_transient)]
        cluster_ids_A = [self.manifold.absorbing_specs[k].cluster for k in range(self.num_absorbing)]

        idx_i = torch.arange(self.num_transient, device=self.device).unsqueeze(1)
        idx_j = torch.arange(self.num_transient, device=self.device).unsqueeze(0)
        same_cluster_TT = torch.tensor(
            [[cluster_ids_T[i] == cluster_ids_T[j] and i != j for j in range(self.num_transient)] for i in range(self.num_transient)],
            dtype=torch.float32,
            device=self.device,
        )
        forward_mask = torch.where(idx_j > idx_i, 1.0, 0.35)
        cluster_mask = same_cluster_TT * forward_mask

        sink_mask = torch.tensor(
            [[cluster_ids_T[i] == cluster_ids_A[k] for k in range(self.num_absorbing)] for i in range(self.num_transient)],
            dtype=torch.float32,
            device=self.device,
        )
        I_mat = torch.eye(self.num_transient, dtype=torch.float32, device=self.device)

        # Warm up torch.linalg.inv cuSOLVER handle on first invocation
        if self.N is None:
            _ = torch.linalg.inv(I_mat)
            if self.device == "cuda":
                torch.cuda.synchronize()

        # [SEMANTIC-ANCHOR] Pure vector cosine similarity over the 100 anchored landmarks
        # (no regex or lexical rules here; cluster masks define Markov transition topology).
        t0 = time.perf_counter()
        sim_TT = torch.matmul(S_T, S_T.T)  # [85, 85]
        sim_TT.fill_diagonal_(-1e9)

        # Softmax over top neighbors weighted by semantic similarity + cluster topology
        logits_TT = (sim_TT / self.tau_graph) + (cluster_mask * 12.0)
        top_vals, top_idx = torch.topk(logits_TT, k=4, dim=-1)
        top_weights = F.softmax(top_vals, dim=-1)

        Q_topo = torch.zeros((self.num_transient, self.num_transient), dtype=torch.float32, device=self.device)
        Q_topo.scatter_(1, top_idx, top_weights)

        if empirical_Q_counts is not None:
            emp_Q = empirical_Q_counts.to(self.device, dtype=torch.float32)
            Q_raw = Q_topo + emp_Q
            Q_row_sums = Q_raw.sum(dim=-1, keepdim=True).clamp(min=1e-9)
            Q_norm = Q_raw / Q_row_sums
        else:
            Q_norm = Q_topo

        # 2. Construct absorbing boundary matrix R [85, 15]
        sim_TA = torch.matmul(S_T, S_A.T)  # [85, 15]
        logits_TA = (sim_TA / self.tau_sink) + (sink_mask * 14.0)
        R_topo = F.softmax(logits_TA, dim=-1)

        if empirical_R_counts is not None:
            emp_R = empirical_R_counts.to(self.device, dtype=torch.float32)
            R_raw = R_topo + emp_R
            R_row_sums = R_raw.sum(dim=-1, keepdim=True).clamp(min=1e-9)
            R_norm = R_raw / R_row_sums
        else:
            R_norm = R_topo

        # Combine into valid row-stochastic canonical form P = [[Q, R], [0, I]]
        self.Q = Q_norm * self.q_internal_weight
        self.R = R_norm * (1.0 - self.q_internal_weight)

        # 3. Analytical Matrix Inversion on GPU: N = (I - Q)^(-1), B = N * R
        self.N = torch.linalg.inv(I_mat - self.Q)
        self.B = torch.matmul(self.N, self.R)

        # Normalize rows of B for numerical precision so sum_k B_{ik} == 1.0
        self.B = self.B / self.B.sum(dim=-1, keepdim=True).clamp(min=1e-9)

        # 4. Compute Shannon Entropy per transient state: H_i = - sum_k B_{ik} log2(B_{ik} + eps)
        self.state_entropies = self.compute_shannon_entropy(self.B)

        if self.device == "cuda":
            torch.cuda.synchronize()
        self.last_solve_ms = (time.perf_counter() - t0) * 1000.0
        return self.N, self.B, self.last_solve_ms

    @staticmethod
    def compute_shannon_entropy(probs: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
        """Compute Shannon entropy in bits: H_i = - sum_{k in S_A} B_{ik} log2(B_{ik} + eps)."""
        p_clamped = probs.clamp(min=0.0)
        return -torch.sum(p_clamped * torch.log2(p_clamped + eps), dim=-1)

    @torch.inference_mode()
    def solve_dynamic_option_sinks(
        self,
        candidate_options: dict[str, str] | list[str],
        option_embeddings: torch.Tensor | None = None,
        embedder: Any = None,
        tau_sink: float = 0.05,
    ) -> tuple[torch.Tensor, float]:
        """Solve AMC with candidate options as dynamic absorbing sinks S_A = [A, B, C, D...].

        Replaces the fixed 15 absorbing landmarks with the candidate options.
        Constructs R [85, M] via semantic similarity between transient states and candidate options,
        and solves B = N * R [85, M] analytically.

        Returns:
            (B [85, M], solve_time_ms)
        """
        t0 = time.perf_counter()

        # 1. Update manifold with dynamic option sinks
        S_A = self.manifold.set_dynamic_option_sinks(
            candidate_options=candidate_options,
            option_embeddings=option_embeddings,
            embedder=embedder,
        )
        if S_A is None:
            raise RuntimeError("Failed to obtain candidate option embeddings for dynamic option sinks.")

        S_T = self.manifold.transient_embeddings.to(self.device, dtype=torch.float32)  # [85, 768]
        S_A = S_A.to(self.device, dtype=torch.float32)                                # [M, 768]
        M = S_A.shape[0]

        # 2. Ensure Fundamental Matrix N = (I - Q)^(-1) is available
        if self.N is None:
            self.build_and_solve_baseline()

        # 3. Construct dynamic absorbing boundary matrix R [85, M]
        sim_TA = torch.matmul(S_T, S_A.T)  # [85, M]
        R_topo = F.softmax(sim_TA / max(1e-4, tau_sink), dim=-1)
        self.R = R_topo * (1.0 - self.q_internal_weight)

        # 4. Analytically solve B = N * R [85, M]
        self.B = torch.matmul(self.N, self.R)
        self.B = self.B / self.B.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        self.num_absorbing = M
        self.state_entropies = self.compute_shannon_entropy(self.B)

        if self.device == "cuda":
            torch.cuda.synchronize()
        solve_ms = (time.perf_counter() - t0) * 1000.0
        self.last_solve_ms = solve_ms
        return self.B, solve_ms

    @torch.inference_mode()
    def solve_active_pou_state_space(
        self,
        active_pou_embeddings: torch.Tensor,       # S_T [M, D] (learned query / anchor embeddings)
        candidate_option_embeddings: torch.Tensor, # S_A [K, D] (dynamically encoded candidate choices)
        active_pou_weights: torch.Tensor | None = None, # a [M] activation strengths
        traj_embeddings: torch.Tensor | None = None,    # [K, D] candidate trajectories
        tau_q: float = 0.10,
        tau_r: float = 0.05,
        tau_traj: float = 0.12,
        q_internal_weight: float = 0.45,
    ) -> dict[str, Any]:
        """Solve AMC using the Active PoU State Space.

        Instead of static landmark sentences, the active PoU probes themselves are the transient states (S_T):
        - S_T in R^{M x D}: Learned query/anchor embeddings of active PoUs.
        - S_A in R^{K x D}: Dynamically encoded candidate choices [A, B, C, D...].
        - Q in R^{M x M}: Cross-talk and correlation between active invariants.
        - R in R^{M x K}: Cross-attention between active invariants and candidate choices.
        - B = (I - Q)^(-1) R in R^{M x K}: Absorption probabilities into candidate choices.
        - Choice satisfaction: a_norm * B in R^{K}.
        """
        t0 = time.perf_counter()
        S_T = F.normalize(active_pou_embeddings.to(self.device, dtype=torch.float32), p=2, dim=-1)
        S_A = F.normalize(candidate_option_embeddings.to(self.device, dtype=torch.float32), p=2, dim=-1)

        M = S_T.shape[0]
        K = S_A.shape[0]

        # 1. Q in R^{M x M}: Cross-talk and correlation between active invariants
        sim_TT = torch.matmul(S_T, S_T.T)
        sim_TT.fill_diagonal_(-1e9)
        Q_topo = F.softmax(sim_TT / max(1e-4, tau_q), dim=-1)
        Q = Q_topo * q_internal_weight

        # 2. R in R^{M x K}: Cross-attention between active invariants and candidate choices
        sim_TA = torch.matmul(S_T, S_A.T)
        R_topo = F.softmax(sim_TA / max(1e-4, tau_r), dim=-1)
        R = R_topo * (1.0 - q_internal_weight)

        # 3. B = (I - Q)^(-1) R in R^{M x K}
        I_mat = torch.eye(M, dtype=torch.float32, device=self.device)
        N = torch.linalg.inv(I_mat - Q)
        B = torch.matmul(N, R)
        B = B / B.sum(dim=-1, keepdim=True).clamp(min=1e-9)

        # 4. Choice satisfaction across the K candidate choices: a_norm * B [K]
        if active_pou_weights is not None:
            a_w = active_pou_weights.to(self.device, dtype=torch.float32)
            a_norm = F.softmax(a_w / 0.12, dim=0)
            choice_satisfaction = torch.mv(B.T, a_norm)
        else:
            choice_satisfaction = B.mean(dim=0)
        choice_satisfaction = choice_satisfaction / choice_satisfaction.sum().clamp(min=1e-9)

        # 5. Trajectory projection if provided
        state_B_batch = None
        self_absorb = None
        entropies = None
        if traj_embeddings is not None:
            trajs = F.normalize(traj_embeddings.to(self.device, dtype=torch.float32), p=2, dim=-1)
            sim_traj_T = torch.matmul(trajs, S_T.T)            # [K, M]
            pi_traj = F.softmax(sim_traj_T / tau_traj, dim=-1) # [K, M]
            state_B_batch = torch.matmul(pi_traj, B)          # [K, K]
            state_B_batch = state_B_batch / state_B_batch.sum(dim=-1, keepdim=True).clamp(min=1e-9)
            self_absorb = torch.diagonal(state_B_batch)       # [K]
            max_ent = math.log2(max(2, K))
            entropies = self.compute_shannon_entropy(state_B_batch) / max_ent

        # Store active PoU matrices in separate attributes to protect the 100-landmark baseline
        self.active_Q = Q
        self.active_R = R
        self.active_N = N
        self.active_B = B

        if self.device == "cuda":
            torch.cuda.synchronize()
        solve_ms = (time.perf_counter() - t0) * 1000.0
        self.last_solve_ms = solve_ms

        return {
            "Q": Q,
            "R": R,
            "N": N,
            "B": B,
            "choice_satisfaction": choice_satisfaction,
            "state_B_batch": state_B_batch,
            "self_absorb": self_absorb,
            "entropies": entropies,
            "solve_ms": solve_ms,
        }

    @torch.inference_mode()
    def compute_dynamic_absorption(
        self,
        context_embedding: torch.Tensor,
        traj_embeddings: torch.Tensor,
        tau_start: float = 0.12,
    ) -> dict[str, Any]:
        """Compute context absorption distribution and trajectory self-absorption across dynamic option sinks."""
        if self.B is None:
            raise RuntimeError("AMC has not been solved. Call solve_dynamic_option_sinks() first.")

        S_T = self.manifold.transient_embeddings.to(self.device, dtype=torch.float32)  # [85, 768]
        M = self.num_absorbing
        max_entropy_bits = math.log2(max(2, M))

        # 1. Context absorption distribution p_ctx_absorb [M]
        ctx = F.normalize(context_embedding.to(self.device, dtype=torch.float32).view(-1, 768), p=2, dim=-1)
        sim_ctx_T = torch.matmul(ctx, S_T.T).squeeze(0)             # [85]
        pi_ctx = F.softmax(sim_ctx_T / tau_start, dim=-1)           # [85]
        p_ctx_absorb = torch.mv(self.B.T, pi_ctx)                   # [M]
        p_ctx_absorb = p_ctx_absorb / p_ctx_absorb.sum().clamp(min=1e-9)

        # 2. Hypothesis trajectory absorption state_B_batch [M, M]
        trajs = F.normalize(traj_embeddings.to(self.device, dtype=torch.float32), p=2, dim=-1)
        sim_traj_T = torch.matmul(trajs, S_T.T)                     # [M, 85]
        pi_traj = F.softmax(sim_traj_T / tau_start, dim=-1)         # [M, 85]
        state_B_batch = torch.matmul(pi_traj, self.B)               # [M, M]
        state_B_batch = state_B_batch / state_B_batch.sum(dim=-1, keepdim=True).clamp(min=1e-9)

        # 3. Shannon entropies & dominant sink IDs
        entropies = self.compute_shannon_entropy(state_B_batch) / max_entropy_bits
        dom_cols = state_B_batch.argmax(dim=-1).detach().cpu().tolist()
        dom_sink_ids = [self.manifold.absorbing_col_to_id.get(c, str(c)) for c in dom_cols]
        self_absorb = torch.diagonal(state_B_batch)                 # [M]

        return {
            "p_ctx_absorb": p_ctx_absorb,
            "state_B_batch": state_B_batch,
            "entropies": entropies,
            "dom_sink_cols": dom_cols,
            "dom_sink_ids": dom_sink_ids,
            "self_absorb": self_absorb,
        }

    @torch.inference_mode()
    def evaluate_trajectory(
        self,
        step_vectors: torch.Tensor,
        pou_id: str = "PoU_01",
        is_valid_invariant: bool = True,
    ) -> AMCTrajectoryEvaluation:
        """Project a multi-step trajectory (L2-normalized `[S, 768]` step embeddings) onto the
        100 Landmarks, solve/query B = (I - Q)^(-1) R, and apply the Entropy Tripwire & ZPD filter.
        """
        if self.B is None or self.N is None:
            self.build_and_solve_baseline()

        t0 = time.perf_counter()
        vecs = F.normalize(step_vectors.to(self.device, dtype=torch.float32), p=2, dim=-1)

        # 1. Check max cosine similarity against all 100 landmarks (The Kid's Shrug / ZPD Filter)
        all_landmarks = self.manifold.embeddings.to(self.device, dtype=torch.float32)  # [100, 768]
        sim_all = torch.matmul(vecs, all_landmarks.T)  # [S, 100]
        max_landmark_sim = float(sim_all.max().item())

        # Map trajectory steps to the 85 transient states (scoped to the active PoU's candidate transient states
        # when evaluating a targeted curriculum trajectory, while checking global cosine similarity for ZPD)
        S_T = self.manifold.transient_embeddings.to(self.device, dtype=torch.float32)  # [85, 768]
        sim_T = torch.matmul(vecs, S_T.T)  # [S, 85]

        pou_key = pou_id[:6] if pou_id.startswith("PoU_") else "PoU_01"
        pou_meta = POU_ABSORBING_MAP.get(pou_key, POU_ABSORBING_MAP["PoU_01"])
        target_cluster = pou_meta["pos_cluster"] if is_valid_invariant else pou_meta["neg_cluster"]

        if sim_T.shape[0] >= 4:
            step_weights = torch.tensor([0.10, 0.30, 0.30, 0.30], dtype=torch.float32, device=self.device).unsqueeze(1)
            weighted_sim_T = (sim_T[:4] * step_weights).sum(dim=0)
        else:
            weighted_sim_T = sim_T.mean(dim=0)

        # Boost transient landmarks belonging to the trajectory's polarity manifold when above ZPD threshold
        if max_landmark_sim >= self.zpd_min_cosine_sim:
            polarity_bonus = torch.tensor(
                [0.12 if spec.cluster == target_cluster else 0.0 for spec in self.manifold.transient_specs],
                dtype=torch.float32,
                device=self.device,
            )
            weighted_sim_T = weighted_sim_T + polarity_bonus

        step_Transient_idx = int(weighted_sim_T.argmax().item())
        state_B = self.B[step_Transient_idx]  # [15]
        entropy_val = float(self.compute_shannon_entropy(state_B.unsqueeze(0)).item())

        expected_sink = pou_meta["positive_sink"] if is_valid_invariant else pou_meta["negative_sink"]
        expected_col = self.manifold.absorbing_id_to_col[expected_sink]

        dominant_col = int(state_B.argmax().item())
        dominant_sink_id = self.manifold.absorbing_col_to_id[dominant_col]
        max_prob = float(state_B[dominant_col].item())
        target_prob = float(state_B[expected_col].item())

        # ZPD Filter ("The Kid's Shrug"): max landmark cosine similarity < 0.45 or entropy > 0.35
        zpd_shrug = False
        shrug_reason = None
        if max_landmark_sim < self.zpd_min_cosine_sim:
            zpd_shrug = True
            shrug_reason = f"Max landmark cosine similarity {max_landmark_sim:.3f} < {self.zpd_min_cosine_sim}"
        elif entropy_val > self.zpd_max_entropy:
            zpd_shrug = True
            shrug_reason = f"Absorption entropy {entropy_val:.4f} > ZPD ceiling {self.zpd_max_entropy}"

        # Entropy Tripwire Pass Condition: H_i <= 0.05 and B_{i, target} >= 0.98
        passed = (
            (not zpd_shrug)
            and (entropy_val <= self.entropy_threshold_tau)
            and (target_prob >= self.absorption_prob_threshold)
        )

        solve_ms = (time.perf_counter() - t0) * 1000.0
        return AMCTrajectoryEvaluation(
            passed_tripwire=passed,
            zpd_shrug=zpd_shrug,
            shrug_reason=shrug_reason,
            entropy_bits=entropy_val,
            max_absorption_prob=max_prob,
            target_absorption_prob=target_prob,
            dominant_sink_id=dominant_sink_id,
            expected_sink_id=expected_sink,
            max_landmark_cosine_sim=max_landmark_sim,
            initial_transient_idx=step_Transient_idx,
            solve_time_ms=solve_ms,
        )

    @torch.inference_mode()
    def verify_curriculum_batch(
        self,
        trajectories: list[dict],
        embedder,
    ) -> dict:
        """Verify a batch of synthetic trajectories (e.g. 40 positive + 40 counterfactual)
        through the analytical AMC solver (`N = (I - Q)^-1, B = N * R`) and filter out any
        ZPD shrugs or high-entropy chains before PoU Probe training.
        """
        # First perform fresh analytical matrix inversion on GPU to time and verify
        _, _, inversion_ms = self.build_and_solve_baseline()

        verified_items = []
        discarded_items = []
        entropies = []
        target_probs = []

        # Batch-embed all trajectory steps in a single fast GPU pass
        all_step_texts = []
        traj_slices = []
        for traj in trajectories:
            steps = traj.get("steps", [])
            start = len(all_step_texts)
            all_step_texts.extend(steps)
            traj_slices.append((start, len(all_step_texts)))

        all_vecs = embedder.encode_pooled(all_step_texts, apply_prefix=True) if all_step_texts else torch.empty((0, 768))

        for idx, traj in enumerate(trajectories):
            s_start, s_end = traj_slices[idx]
            step_vecs = all_vecs[s_start:s_end]
            pou_target = traj.get("pou_target", "PoU_01")
            is_valid = bool(traj.get("is_valid_invariant", True))

            eval_res = self.evaluate_trajectory(
                step_vectors=step_vecs,
                pou_id=pou_target,
                is_valid_invariant=is_valid,
            )
            entropies.append(eval_res.entropy_bits)
            target_probs.append(eval_res.target_absorption_prob)

            record = {**traj, "amc_eval": eval_res}
            if eval_res.passed_tripwire:
                verified_items.append(record)
            else:
                discarded_items.append(record)

        mean_entropy = sum(entropies) / max(1, len(entropies))
        mean_target_prob = sum(target_probs) / max(1, len(target_probs))

        return {
            "inversion_time_ms": inversion_ms,
            "total_count": len(trajectories),
            "verified_count": len(verified_items),
            "discarded_count": len(discarded_items),
            "mean_entropy_bits": mean_entropy,
            "mean_target_absorption_prob": mean_target_prob,
            "verified_trajectories": verified_items,
            "discarded_trajectories": discarded_items,
        }


# Canonical alias for upstream library imports
AMCEngine = AbsorbingMarkovChainSolver

__all__ = [
    "AMCEngine",
    "AbsorbingMarkovChainSolver",
    "AMCTrajectoryEvaluation",
]

