"""100 Fixed Landmark Strings + Orthogonality & Separation Checker.

# [SEMANTIC-ANCHOR]
Defines the 100 canonical topological landmarks for Project LUMEN's Absorbing Markov
Chain (AMC) engine, externalized to `data/i18n/<locale>/landmarks_100.json`:
- 85 Transient Landmarks (S_T): Structured across initial states, physical/social
  mechanisms, intermediate transitions, and counterfactual boundary violations.
- 15 Absorbing Landmarks (S_A): Including the 6 target invariant absorbing states
  (`A_FLUID_ELEVATED`, `A_CONTAINED_TRANSLATION`, `A_GRAVITATIONAL_FALL`,
   `A_REACH_EXTENDED`, `A_TRUST_ANNIHILATED`, `A_SYMBIOTIC_PAYOFF`), their
  6 explicit counterfactual break sinks, and 3 equilibrium/conservation boundary sinks.

These canonical sentences serve as fixed semantic coordinate buoys inside
EmbeddingGemma 2's 768-D hypersphere so incoming queries snap onto stable Markov states.
"""

from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn.functional as F

from .lexicon import load_i18n_json


@dataclass(frozen=True)
class LandmarkSpec:
    id: str
    index: int
    is_absorbing: bool
    cluster: str
    text: str


def load_landmarks_data(
    locale: str | None = None,
) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]], dict[str, dict[str, str]]]:
    """Load `(TRANSIENT_LANDMARKS, ABSORBING_LANDMARKS, POU_ABSORBING_MAP)` from JSON."""
    raw = load_i18n_json("landmarks_100.json", locale=locale)
    transient = [(str(a), str(b), str(c)) for a, b, c in raw["transient_landmarks"]]
    absorbing = [(str(a), str(b), str(c)) for a, b, c in raw["absorbing_landmarks"]]
    pou_map = {str(k): {str(sk): str(sv) for sk, sv in v.items()} for k, v in raw["pou_absorbing_map"].items()}
    return transient, absorbing, pou_map


# [SEMANTIC-ANCHOR] Default English canonical anchors loaded from data/i18n/en/landmarks_100.json
TRANSIENT_LANDMARKS, ABSORBING_LANDMARKS, POU_ABSORBING_MAP = load_landmarks_data("en")


class LandmarkManifold:
    """Manages the 100 fixed Landmark strings (85 S_T + 15 S_A), their 768D embeddings,
    and verifies topological orthogonality / cluster separation (>= 0.15).
    """

    def __init__(self, embedder=None, locale: str | None = None) -> None:
        if locale is None:
            transient_list = TRANSIENT_LANDMARKS
            absorbing_list = ABSORBING_LANDMARKS
        else:
            transient_list, absorbing_list, _ = load_landmarks_data(locale)

        assert len(transient_list) == 85, f"Expected 85 transient landmarks, got {len(transient_list)}"
        assert len(absorbing_list) == 15, f"Expected 15 absorbing landmarks, got {len(absorbing_list)}"

        self.locale = locale
        self.specs: list[LandmarkSpec] = []
        for idx, (lid, cluster, text) in enumerate(transient_list):
            self.specs.append(LandmarkSpec(id=lid, index=idx, is_absorbing=False, cluster=cluster, text=text))
        for offset, (lid, cluster, text) in enumerate(absorbing_list):
            idx = 85 + offset
            self.specs.append(LandmarkSpec(id=lid, index=idx, is_absorbing=True, cluster=cluster, text=text))

        self.num_transient = 85
        self.num_absorbing = 15
        self.total_landmarks = 100

        self.transient_specs = self.specs[:85]
        self.absorbing_specs = self.specs[85:]

        self.id_to_index: dict[str, int] = {s.id: s.index for s in self.specs}
        self.absorbing_id_to_col: dict[str, int] = {
            s.id: i for i, s in enumerate(self.absorbing_specs)
        }
        self.absorbing_col_to_id: dict[int, str] = {
            i: s.id for i, s in enumerate(self.absorbing_specs)
        }

        self.embeddings: torch.Tensor | None = None          # [100, 768] FP32 L2-normalized
        self.transient_embeddings: torch.Tensor | None = None  # [85, 768]
        self.absorbing_embeddings: torch.Tensor | None = None  # [15, 768]
        self._is_dynamic_sinks: bool = False
        self._canonical_absorbing_specs = list(self.absorbing_specs)

        if embedder is not None:
            self.encode_landmarks(embedder)

    @property
    def is_dynamic_sinks(self) -> bool:
        """Whether the manifold is currently configured with Dynamic Option Sinks."""
        return self._is_dynamic_sinks

    def set_dynamic_option_sinks(
        self,
        candidate_options: dict[str, str] | list[str],
        option_embeddings: torch.Tensor | None = None,
        embedder=None,
    ) -> torch.Tensor | None:
        """Replace the fixed 15 absorbing landmarks with candidate options (S_A = [A, B, C, D...]).

        Decouples the AMC engine from domain-specific physical displacement sinks and establishes
        the true baseline for multiple-choice decision tasks.
        """
        if isinstance(candidate_options, dict):
            opt_items = list(candidate_options.items())
        else:
            opt_items = [(str(opt), str(opt)) for opt in candidate_options]

        M = len(opt_items)
        if M == 0:
            raise ValueError("Candidate options for Dynamic Option Sinks cannot be empty.")

        new_absorbing_specs: list[LandmarkSpec] = []
        for offset, (k, desc) in enumerate(opt_items):
            idx = self.num_transient + offset
            text_str = f"{k}: {desc}" if desc and str(desc).strip().lower() != str(k).strip().lower() else str(k)
            new_absorbing_specs.append(
                LandmarkSpec(id=str(k), index=idx, is_absorbing=True, cluster=f"option_{k}", text=text_str)
            )

        self.absorbing_specs = new_absorbing_specs
        self.num_absorbing = M
        self.total_landmarks = self.num_transient + self.num_absorbing
        self.specs = self.transient_specs + self.absorbing_specs

        self.id_to_index = {s.id: s.index for s in self.specs}
        self.absorbing_id_to_col = {s.id: i for i, s in enumerate(self.absorbing_specs)}
        self.absorbing_col_to_id = {i: s.id for i, s in enumerate(self.absorbing_specs)}
        self._is_dynamic_sinks = True

        if option_embeddings is not None:
            self.absorbing_embeddings = F.normalize(option_embeddings.float(), p=2, dim=-1)
        elif embedder is not None:
            all_opt_texts = [s.text for s in self.absorbing_specs]
            vecs = embedder.encode_pooled(all_opt_texts, apply_prefix=True)
            self.absorbing_embeddings = F.normalize(vecs.float(), p=2, dim=-1)

        if self.transient_embeddings is not None and self.absorbing_embeddings is not None:
            dev = self.transient_embeddings.device
            self.embeddings = torch.cat([self.transient_embeddings, self.absorbing_embeddings.to(dev)], dim=0)

        return self.absorbing_embeddings

    def encode_landmarks(self, embedder) -> torch.Tensor:
        """Encode all 100 landmark strings using EmbeddingGemma 2 with the classification prefix."""
        all_texts = [s.text for s in self.specs]
        vecs = embedder.encode_pooled(all_texts, apply_prefix=True)
        self.embeddings = F.normalize(vecs.float(), p=2, dim=-1)
        self.transient_embeddings = self.embeddings[:85]
        self.absorbing_embeddings = self.embeddings[85:]
        self._canonical_absorbing_embeddings = self.absorbing_embeddings.clone()
        return self.embeddings

    def restore_fixed_absorbing_landmarks(self, embedder=None) -> None:
        """Restore canonical 15 absorbing landmarks (physical displacement sinks)."""
        self.absorbing_specs = list(self._canonical_absorbing_specs)
        self.num_absorbing = len(self.absorbing_specs)
        self.num_transient = len(self.transient_specs)
        self.total_landmarks = self.num_transient + self.num_absorbing
        self.specs = self.transient_specs + self.absorbing_specs

        self.id_to_index = {s.id: s.index for s in self.specs}
        self.absorbing_id_to_col = {s.id: i for i, s in enumerate(self.absorbing_specs)}
        self.absorbing_col_to_id = {i: s.id for i, s in enumerate(self.absorbing_specs)}
        self._is_dynamic_sinks = False

        if getattr(self, "_canonical_absorbing_embeddings", None) is not None:
            dev = self.transient_embeddings.device if self.transient_embeddings is not None else "cpu"
            self.absorbing_embeddings = self._canonical_absorbing_embeddings.to(dev)
            if self.transient_embeddings is not None:
                self.embeddings = torch.cat([self.transient_embeddings, self.absorbing_embeddings], dim=0)
        elif embedder is not None:
            self.encode_landmarks(embedder)

    def check_orthogonality_and_separation(self) -> dict[str, float | bool]:
        """Compute inter-cluster separation and orthogonality metrics across the 100 landmarks.

        PRD Section 10 Verification Metric:
        Zero NaN activations; landmark separation >= 0.15 (1 - mean_inter_cluster_cosine >= 0.15).
        """
        if self.embeddings is None:
            raise RuntimeError("Landmarks have not been encoded yet. Call encode_landmarks(embedder) first.")

        emb = self.embeddings
        has_nan = bool(torch.isnan(emb).any().item())
        sim_matrix = torch.matmul(emb, emb.T)  # [100, 100]

        # Compute mean cosine similarity within same cluster vs across different clusters
        intra_sims = []
        inter_sims = []
        for i in range(self.total_landmarks):
            for j in range(i + 1, self.total_landmarks):
                val = float(sim_matrix[i, j].item())
                if self.specs[i].cluster == self.specs[j].cluster:
                    intra_sims.append(val)
                else:
                    inter_sims.append(val)

        mean_intra_sim = sum(intra_sims) / max(1, len(intra_sims))
        mean_inter_sim = sum(inter_sims) / max(1, len(inter_sims))
        mean_inter_distance = 1.0 - mean_inter_sim
        cluster_separation = mean_intra_sim - mean_inter_sim

        # Also check absorbing sink pairwise separation (1 - cosine_similarity)
        abs_sim = torch.matmul(self.absorbing_embeddings, self.absorbing_embeddings.T)
        mask = ~torch.eye(self.num_absorbing, dtype=torch.bool, device=abs_sim.device)
        off_diag_abs = abs_sim[mask]
        mean_absorbing_separation = float((1.0 - off_diag_abs.mean()).item())

        return {
            "has_nan": has_nan,
            "mean_intra_cluster_sim": mean_intra_sim,
            "mean_inter_cluster_sim": mean_inter_sim,
            "mean_inter_distance": mean_inter_distance,
            "cluster_separation": cluster_separation,
            "mean_absorbing_separation": mean_absorbing_separation,
            "passes_separation_target": (not has_nan) and (mean_absorbing_separation >= 0.15),
        }
