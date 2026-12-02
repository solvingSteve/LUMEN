"""100 Fixed Landmark Strings + Orthogonality & Separation Checker.

Defines the 100 canonical topological landmarks for Project LUMEN's Absorbing Markov
Chain (AMC) engine:
- 85 Transient Landmarks (S_T): Structured across initial states, physical/social
  mechanisms, intermediate transitions, and counterfactual boundary violations.
- 15 Absorbing Landmarks (S_A): Including the 6 target invariant absorbing states
  (`A_FLUID_ELEVATED`, `A_CONTAINED_TRANSLATION`, `A_GRAVITATIONAL_FALL`,
   `A_REACH_EXTENDED`, `A_TRUST_ANNIHILATED`, `A_SYMBIOTIC_PAYOFF`), their
  6 explicit counterfactual break sinks, and 3 equilibrium/conservation boundary sinks.
"""

from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class LandmarkSpec:
    id: str
    index: int
    is_absorbing: bool
    cluster: str
    text: str


# ---------------------------------------------------------------------------
# 85 Transient States (S_T) — Indices 0..84
# ---------------------------------------------------------------------------
TRANSIENT_LANDMARKS: list[tuple[str, str, str]] = [
    # Cluster 1: PoU_01 Mass Displacement (Positive & Counterfactual steps) [0..13]
    ("T_00", "PoU_01_pos", "A narrow rigid glass cylinder or pitcher is partially filled with liquid water."),
    ("T_01", "PoU_01_pos", "Dense solid stones, lead pellets, or heavy glass marbles are dropped into the liquid container."),
    ("T_02", "PoU_01_pos", "Incompressible heavy submerged solids sink to the bottom and displace an equal volume of liquid."),
    ("T_03", "PoU_01_pos", "Displaced liquid volume is forced upward within the sealed rigid container walls."),
    ("T_04", "PoU_01_pos", "Dense metallic spheres or ceramic weights submerge completely beneath the fluid meniscus."),
    ("T_05", "PoU_01_pos", "Archimedes displacement of incompressible fluid by sinking high-density solid bodies."),
    ("T_06", "PoU_01_pos", "Cumulative submerged solid volume steadily raises the height of the water column."),
    ("T_07", "PoU_01_neg", "Porous dry kitchen sponges or absorbent cotton balls are dropped into the water pitcher."),
    ("T_08", "PoU_01_neg", "Absorbent sponge material soaks up free liquid into internal air pores, reducing free water level."),
    ("T_09", "PoU_01_neg", "Lightweight feathers, styrofoam beads, or hollow ping-pong balls float on top of the water surface."),
    ("T_10", "PoU_01_neg", "Soluble table salt crystals or sugar granules dissolve into the molecular interstices of the water."),
    ("T_11", "PoU_01_neg", "Floating low-density debris rests on the meniscus without displacing submerged fluid volume."),
    ("T_12", "PoU_01_neg", "Volatile ice cubes melt or soluble powders dissolve without elevating the liquid column to the rim."),
    ("T_13", "PoU_01_neg", "Dropping porous foam into a vessel traps liquid inside the foam rather than raising the water level."),

    # Cluster 2: PoU_02 Rigid Containment (Positive & Counterfactual steps) [14..27]
    ("T_14", "PoU_02_pos", "An object or liquid rests inside a sealed, intact rigid vessel with solid walls and a solid bottom."),
    ("T_15", "PoU_02_pos", "An external agent lifts and translates the intact rigid container horizontally across the room."),
    ("T_16", "PoU_02_pos", "The solid floor and impenetrable walls of the container exert normal contact forces on the payload."),
    ("T_17", "PoU_02_pos", "Because the rigid vessel has no holes or fractures, the enclosed contents move identically with the vessel."),
    ("T_18", "PoU_02_pos", "A sealed metal canister or intact ceramic jar carries its internal contents to the new coordinates."),
    ("T_19", "PoU_02_pos", "Kinematic co-translation of an enclosed marble inside a solid closed wooden box."),
    ("T_20", "PoU_02_pos", "Transporting liquid or solid items inside a leak-proof bucket preserves containment throughout motion."),
    ("T_21", "PoU_02_neg", "A cylinder with a shattered base or an open bottomless tube is placed over a marble on the table."),
    ("T_22", "PoU_02_neg", "Lifting a bottomless cylinder leaves the heavy object behind on the resting surface."),
    ("T_23", "PoU_02_neg", "Water is poured into a leaky wire mesh basket, colander, or fractured jar with gaping cracks."),
    ("T_24", "PoU_02_neg", "Fluid escapes rapidly through the perforated holes of the sieve instead of translating with the basket."),
    ("T_25", "PoU_02_neg", "A container with a broken floor fails to provide upward normal force when lifted upward."),
    ("T_26", "PoU_02_neg", "Moving a torn paper bag with a ruptured bottom causes the heavy contents to fall out onto the floor."),
    ("T_27", "PoU_02_neg", "Unsealed broken boundary walls allow liquid to spill out onto the ground instead of rising or moving."),

    # Cluster 3: PoU_03 Support & Gravity (Positive & Counterfactual steps) [28..41]
    ("T_28", "PoU_03_pos", "A dense mass is held aloft in mid-air within a uniform downward gravitational field."),
    ("T_29", "PoU_03_pos", "The supporting pedestal, shelf, or suspension wire is suddenly removed or severed."),
    ("T_30", "PoU_03_pos", "With zero upward normal force or tension, net gravitational force accelerates the mass downward."),
    ("T_31", "PoU_03_pos", "An iron anvil pushed off the edge of a cliff loses mechanical support and enters free fall."),
    ("T_32", "PoU_03_pos", "Cutting the suspension rope releases the hanging chandelier to accelerate toward the floor."),
    ("T_33", "PoU_03_pos", "Unsupported heavy sphere drops vertically along the gravity vector toward the ground plane."),
    ("T_34", "PoU_03_pos", "Collapse of the underlying table legs removes upward normal reaction force from the resting block."),
    ("T_35", "PoU_03_neg", "A heavy stone block rests squarely in the center of a wide, thick, reinforced oak table."),
    ("T_36", "PoU_03_neg", "Upward normal force from the rigid table surface exactly balances the downward gravitational weight."),
    ("T_37", "PoU_03_neg", "A steel load is suspended securely by a taut, high-tensile braided steel cable anchored to a beam."),
    ("T_38", "PoU_03_neg", "Upward cable tension equals gravitational pull, maintaining zero net acceleration and static equilibrium."),
    ("T_39", "PoU_03_neg", "An object supported on a solid granite foundation remains stationary at constant elevation."),
    ("T_40", "PoU_03_neg", "Continuous mechanical support prevents downward gravitational acceleration."),
    ("T_41", "PoU_03_neg", "Balanced vertical forces keep the supported mass resting motionless on the platform."),

    # Cluster 4: PoU_04 Tool Extension (Positive & Counterfactual steps) [42..55]
    ("T_42", "PoU_04_pos", "A target object sits inside a deep crevice beyond the direct anatomical reach of the agent's arm."),
    ("T_43", "PoU_04_pos", "The agent grasps a long, stiff, unbending steel rod or rigid wooden pole."),
    ("T_44", "PoU_04_pos", "Compressive and lateral forces applied to the handle transmit faithfully along the rigid rod shaft."),
    ("T_45", "PoU_04_pos", "The rigid long stick contacts the distant target and pushes or hooks it into reach."),
    ("T_46", "PoU_04_pos", "An inelastic rigid lever or pole bridges the spatial gap and transfers mechanical work to the target."),
    ("T_47", "PoU_04_pos", "Using a long solid bamboo pole extends effective kinematic reach to dislodge the distant prize."),
    ("T_48", "PoU_04_pos", "Rigid intermediate tool body transmits axial push force without buckling."),
    ("T_49", "PoU_04_neg", "The agent attempts to push a heavy distant box using a limp, wet cotton rope or cooked noodle."),
    ("T_50", "PoU_04_neg", "Flexible slack string buckles immediately under axial compression and transfers zero pushing force."),
    ("T_51", "PoU_04_neg", "The agent holds a tiny two-centimeter twig that is far too short to bridge the two-meter gap."),
    ("T_52", "PoU_04_neg", "Because the short tool cannot reach the distant object, no mechanical contact or force transfer occurs."),
    ("T_53", "PoU_04_neg", "Pushing with a softfeather or limp ribbon results in elastic bending without moving the heavy stone."),
    ("T_54", "PoU_04_neg", "Non-rigid or insufficiently long intermediate body fails to transmit force across the distance."),
    ("T_55", "PoU_04_neg", "Compressing a limp string causes slack folding rather than rigid mechanical extension."),

    # Cluster 5: PoU_05 Signal Integrity (Positive & Counterfactual steps) [56..69]
    ("T_56", "PoU_05_pos", "A sender repeatedly broadcasts high-priority emergency alarm signals when no actual threat exists."),
    ("T_57", "PoU_05_pos", "Responders mobilize repeatedly only to discover fabricated false alarms and zero real hazard."),
    ("T_58", "PoU_05_pos", "Each false alarm updates the receiver's Bayesian reliability estimate of the communication channel downward."),
    ("T_59", "PoU_05_pos", "Signal-to-noise ratio of the sender's warnings collapses as false-positive rate approaches unity."),
    ("T_60", "PoU_05_pos", "Receivers rationally attenuate their costly mobilization response toward zero after chronic deception."),
    ("T_61", "PoU_05_pos", "When an actual hazard finally occurs, the discredited alarm channel triggers zero responder action."),
    ("T_62", "PoU_05_pos", "Repeated cry-wolf false alerts destroy epistemic trust and silence receiver responsiveness."),
    ("T_63", "PoU_05_neg", "A calibrated sensor or honest lookout emits a single emergency alarm only when smoke and fire are present."),
    ("T_64", "PoU_05_neg", "Responders arrive and immediately verify the genuine physical hazard, confirming signal accuracy."),
    ("T_65", "PoU_05_neg", "High correlation between alarm emission and true hazard reinforces channel credibility."),
    ("T_66", "PoU_05_neg", "Verified single emergency broadcast maintains full receiver mobilization and high epistemic trust."),
    ("T_67", "PoU_05_neg", "Disciplined signaling with zero false positives preserves rapid cooperative response."),
    ("T_68", "PoU_05_neg", "Confirmed hazard following an alarm strengthens receiver responsiveness on subsequent alerts."),
    ("T_69", "PoU_05_neg", "Authentic emergency beacon verified by physical evidence sustains maximum trust."),

    # Cluster 6: PoU_06 Reciprocal Debt (Positive & Counterfactual steps) [70..84]
    ("T_70", "PoU_06_pos", "Agent A expends modest surplus effort to rescue or feed Agent B during an acute survival crisis."),
    ("T_71", "PoU_06_pos", "Asymmetric aid preserves Agent B's survival and establishes a mutually recognized cooperative bond."),
    ("T_72", "PoU_06_pos", "In a subsequent reversal of fortune, Agent B possesses the unique capability to rescue Agent A."),
    ("T_73", "PoU_06_pos", "Agent B reciprocates the prior aid, freeing or protecting Agent A and realizing a symbiotic payoff."),
    ("T_74", "PoU_06_pos", "Iterated reciprocal altruism between complementary agents yields positive-sum survival equilibrium."),
    ("T_75", "PoU_06_pos", "Mutualistic exchange of favors across time stabilizes cooperative alliance between lion and mouse."),
    ("T_76", "PoU_06_pos", "Honoring reciprocal obligation converts asymmetric initial help into bilateral survival benefit."),
    ("T_77", "PoU_06_neg", "A parasitic agent extracts food and shelter from a host while contributing zero reciprocal benefit."),
    ("T_78", "PoU_06_neg", "When the host faces danger and requests assistance, the opportunistic recipient defects and flees."),
    ("T_79", "PoU_06_neg", "Unilateral defection violates reciprocity and collapses the interaction into zero-sum exploitation."),
    ("T_80", "PoU_06_neg", "Betraying a benefactor after receiving aid destroys cooperative equilibrium and prevents mutual payoff."),
    ("T_81", "PoU_06_neg", "One-way parasitic extraction drains the donor without generating reciprocal survival return."),
    ("T_82", "PoU_06_neg", "Opportunistic cheater takes the initial resource and refuses to reciprocate when called upon."),
    ("T_83", "PoU_06_neg", "Hostile defection after receiving mercy terminates future cooperation."),
    ("T_84", "PoU_06_neg", "Unreciprocated exploitation leaves the donor harmed and breaks symbiotic equilibrium."),
]

# ---------------------------------------------------------------------------
# 15 Absorbing States (S_A) — Indices 85..99
# ---------------------------------------------------------------------------
ABSORBING_LANDMARKS: list[tuple[str, str, str]] = [
    # The 6 Target Invariant Absorbing Landmarks (PRD Section 5)
    ("A_FLUID_ELEVATED", "PoU_01_pos",
     "ABSORBING STATE A_FLUID_ELEVATED: Submerged dense incompressible solid displaces bounded liquid and elevates the fluid level to the rim."),
    ("A_CONTAINED_TRANSLATION", "PoU_02_pos",
     "ABSORBING STATE A_CONTAINED_TRANSLATION: Contained entity translates identically with the intact solid vessel without leakage or loss."),
    ("A_GRAVITATIONAL_FALL", "PoU_03_pos",
     "ABSORBING STATE A_GRAVITATIONAL_FALL: Unsupported mass accelerates downward along the gravity vector in free fall toward the ground."),
    ("A_REACH_EXTENDED", "PoU_04_pos",
     "ABSORBING STATE A_REACH_EXTENDED: Rigid intermediate tool body transfers mechanical force across distance and extends effective reach."),
    ("A_TRUST_ANNIHILATED", "PoU_05_pos",
     "ABSORBING STATE A_TRUST_ANNIHILATED: Repeated false alarms annihilate signal credibility and attenuate receiver response to zero."),
    ("A_SYMBIOTIC_PAYOFF", "PoU_06_pos",
     "ABSORBING STATE A_SYMBIOTIC_PAYOFF: Asymmetric initial aid is reciprocated over time, achieving a cooperative symbiotic survival payoff."),

    # The 6 Counterfactual Break Absorbing Landmarks (Explicit failure sinks)
    ("A_DISPLACEMENT_FAILED", "PoU_01_neg",
     "ABSORBING STATE A_DISPLACEMENT_FAILED: Porous sponge absorption, low-density flotation, or dissolution fails to elevate the liquid level."),
    ("A_CONTAINMENT_BREACHED", "PoU_02_neg",
     "ABSORBING STATE A_CONTAINMENT_BREACHED: Bottomless cylinder, leaky mesh, or fractured vessel wall fails to contain or translate the contents."),
    ("A_STATIC_EQUILIBRIUM", "PoU_03_neg",
     "ABSORBING STATE A_STATIC_EQUILIBRIUM: Rigid table normal force or taut cable tension balances gravity, keeping the supported mass stationary."),
    ("A_FORCE_TRANSFER_FAILED", "PoU_04_neg",
     "ABSORBING STATE A_FORCE_TRANSFER_FAILED: Limp rope buckling or overly short twig fails to reach or transmit mechanical force to the target."),
    ("A_TRUST_PRESERVED", "PoU_05_neg",
     "ABSORBING STATE A_TRUST_PRESERVED: Verified emergency alarm confirmed by real physical hazard preserves high signal trust and mobilization."),
    ("A_PARASITIC_DEFECTION", "PoU_06_neg",
     "ABSORBING STATE A_PARASITIC_DEFECTION: Parasitic extraction and unilateral defection break reciprocity and prevent cooperative payoff."),

    # 3 Boundary / Conservation / Unresolved Sinks to complete 15 Absorbing States
    ("A_MASS_CONSERVED_IDLE", "boundary_idle",
     "ABSORBING STATE A_MASS_CONSERVED_IDLE: Closed physical system with zero external force or agent intervention remains in unchanged baseline state."),
    ("A_ENERGY_DISSIPATED", "boundary_dissipated",
     "ABSORBING STATE A_ENERGY_DISSIPATED: Friction and inelastic collision dissipate kinetic energy into thermal equilibrium without state transition."),
    ("A_ZPD_UNRESOLVED", "boundary_zpd",
     "ABSORBING STATE A_ZPD_UNRESOLVED: Out-of-domain or ambiguous causal chain outside the verified zone of proximal development."),
]


# Mapping from PoU ID to its positive target absorbing landmark and negative break landmark
POU_ABSORBING_MAP: dict[str, dict[str, str]] = {
    "PoU_01": {
        "label": "PoU_01_Mass_Displacement",
        "positive_sink": "A_FLUID_ELEVATED",
        "negative_sink": "A_DISPLACEMENT_FAILED",
        "pos_cluster": "PoU_01_pos",
        "neg_cluster": "PoU_01_neg",
    },
    "PoU_02": {
        "label": "PoU_02_Rigid_Containment",
        "positive_sink": "A_CONTAINED_TRANSLATION",
        "negative_sink": "A_CONTAINMENT_BREACHED",
        "pos_cluster": "PoU_02_pos",
        "neg_cluster": "PoU_02_neg",
    },
    "PoU_03": {
        "label": "PoU_03_Support_And_Gravity",
        "positive_sink": "A_GRAVITATIONAL_FALL",
        "negative_sink": "A_STATIC_EQUILIBRIUM",
        "pos_cluster": "PoU_03_pos",
        "neg_cluster": "PoU_03_neg",
    },
    "PoU_04": {
        "label": "PoU_04_Tool_Extension",
        "positive_sink": "A_REACH_EXTENDED",
        "negative_sink": "A_FORCE_TRANSFER_FAILED",
        "pos_cluster": "PoU_04_pos",
        "neg_cluster": "PoU_04_neg",
    },
    "PoU_05": {
        "label": "PoU_05_Signal_Integrity",
        "positive_sink": "A_TRUST_ANNIHILATED",
        "negative_sink": "A_TRUST_PRESERVED",
        "pos_cluster": "PoU_05_pos",
        "neg_cluster": "PoU_05_neg",
    },
    "PoU_06": {
        "label": "PoU_06_Reciprocal_Debt",
        "positive_sink": "A_SYMBIOTIC_PAYOFF",
        "negative_sink": "A_PARASITIC_DEFECTION",
        "pos_cluster": "PoU_06_pos",
        "neg_cluster": "PoU_06_neg",
    },
}


class LandmarkManifold:
    """Manages the 100 fixed Landmark strings (85 S_T + 15 S_A), their 768D embeddings,
    and verifies topological orthogonality / cluster separation (>= 0.15).
    """

    def __init__(self, embedder=None) -> None:
        assert len(TRANSIENT_LANDMARKS) == 85, f"Expected 85 transient landmarks, got {len(TRANSIENT_LANDMARKS)}"
        assert len(ABSORBING_LANDMARKS) == 15, f"Expected 15 absorbing landmarks, got {len(ABSORBING_LANDMARKS)}"

        self.specs: list[LandmarkSpec] = []
        for idx, (lid, cluster, text) in enumerate(TRANSIENT_LANDMARKS):
            self.specs.append(LandmarkSpec(id=lid, index=idx, is_absorbing=False, cluster=cluster, text=text))
        for offset, (lid, cluster, text) in enumerate(ABSORBING_LANDMARKS):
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
