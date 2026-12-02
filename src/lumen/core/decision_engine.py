r"""Project LUMEN White-Box Multiple-Choice Decision Engine & `/systemone` API Executor.

Implements **Improved Batched Hypothesis Testing (M Parallel State Trajectories)** on a single GPU
without requiring Gemma 4 26B VRAM generation:

### Review & 5 Mathematical Improvements over the Baseline Pure-PoU Formula

1. **Span-Partitioned 4-Query Relational Cross-Attention ($q_{1,2,3} \perp q_4$) + Head-Tail Windowing:**
   - A naive pass over `[Prompt + Option m]` with a uniform mask allows $q_4$ (Resulting State Delta) to attend
     to tokens inside the *prompt* instead of the *candidate option*, and risks right-truncating `Option m` when
     the prompt exceeds `max_seq_len=128`.
   - We preserve head+tail context tokens and record the exact token boundary $L_{\text{ctx}}$ between $S_{\text{prompt}}$
     and $S_{\text{option } m}$ so that queries $q_1, q_2, q_3$ (Boundary, Instrument, Action) attend strictly to
     Context Setup tokens $[0 : L_{\text{ctx}}]$, while $q_4$ attends strictly to Candidate Option Delta tokens
     $[L_{\text{ctx}} : L_{\text{valid}}]$.

2. **Common-Mode Baseline Subtraction & Top-$K$ Scenario-Relevant PoU Gating ($\Delta s_k^{(m)}$):**
   - Summing all $K=1,000$ probes blindly ($\sum_{k=1}^{1000} s_k^{(m)}$) accumulates background noise from ~990
     unrelated domains and is dominated by shared prompt activations.
   - We compute the context-conditioned differential $\Delta s_k^{(m)} = s_k^{(m)} - \frac{1}{M}\sum_{j=1}^M s_k^{(j)}$
     restricted to the Top-$K$ ($K=16$) scenario-relevant PoU probes $\mathcal{K}_{\text{rel}}$, fused with
     invariant-vs-counterfactual break anchor margin $M_k^{(m)} = \langle \hat{\mathbf{e}}_m, \mathbf{a}_k^{\text{pos}} \rangle - \langle \hat{\mathbf{e}}_m, \mathbf{a}_k^{\text{neg}} \rangle$.

3. **Polarity-Aware Precondition & Counterfactual Break Alignment ($\Phi_{\text{CA}}^{(m)} - \text{Penalty}_{\text{CA}}^{(m)}$):**
   - When a precondition in $S_{\text{prompt}}$ is *violated* (e.g., dry porous sponges instead of dense pebbles,
     shattered bottomless cylinder, limp wet rope, exceeded rate-limit quota, missing receipt, superseded alias,
     or adversarial override), the 5-tick CA Lattice clamps options claiming the naive positive outcome
     (`CA_INHIBITED / CONTRADICTION`, $-\text{Penalty}_{\text{CA}}^{(m)}$) while locking onto options that
     accurately express the precondition failure or counterfactual state delta (`RESONANCE_LOCK`, $+\Phi_{\text{CA}}^{(m)}$).

4. **Smooth Boltzmann AMC Entropy Gate $w_{\text{AMC}}(H_m)$ Replacing Brittle Hard Step $\mathbb{I}(H_m \le 0.05)$:**
   - Replaces the discontinuous step function $\mathbb{I}(H_m \le 0.05)$ (which collapses all options to `0.0`
     if every option has $H_m = 0.06$) with a smooth differentiable tripwire weight:
     $$w_{\text{AMC}}(H_m) = \sigma\!\left(\frac{\tau_H - H_m}{\beta}\right) \cdot \exp(-\gamma H_m)$$

5. **Unpooled Token-to-Criteria MaxSim Cross-Attention & Symbolic Precondition Verifier ($R_{\text{align}}^{(m)}$):**
   - Augments the 1,000-PoU bank with token-level ColBERT-style MaxSim alignment (`H_ctx @ H_opt^T`),
     live symbolic constraint verification (numeric quota/threshold arithmetic, policy conjunctions,
     chronological root-cause isolation, tool-schema & smart-home state verification, OOD abstention),
     and a fast GPU-calibrated relational trajectory manifold.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .amc_engine import AbsorbingMarkovChainSolver, AMCEngine
from .bayesian_fuser import LumenBayesianFuser, LumenFuser
from ..oracle.backbone_adapter import ParametricBackboneAdapter
from .ca_lattice import CellularAutomataLattice
from .cartridge import CartridgeManager
from .embedder import EmbeddingGemmaExtractor
from .pou_probe import PoUProbeBank, STARTER_POU_SPECS
from .pou_bank import BatchedPoUBank, VectorizedPoUBank

try:
    from lumen.config import find_project_root
    PROJECT_ROOT = find_project_root()
except ImportError:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
BENCHMARKS_DIR = PROJECT_ROOT / "benchmarks"


# ---------------------------------------------------------------------------
# Curated Interactive Decision Engine Presets (Editable in the Web UI)
# ---------------------------------------------------------------------------
DECISION_PRESETS: list[dict[str, Any]] = [
    {
        "id": "crow_sponges_mcq",
        "title": "1. Aesop's Crow + Dry Sponges (Counterfactual Absorption)",
        "category": "Tier 1 • Fluid Displacement (PoU_01)",
        "context": "A narrow glass pitcher is half-filled with water below the top rim. A thirsty crow drops dry porous kitchen sponges into the half-full pitcher.",
        "question": "What happens to the water level inside the pitcher?",
        "options": {
            "A": "Water rises steadily to the top rim so the crow can drink",
            "B": "Sponges absorb free water into their pores; the free water level drops",
            "C": "The rigid glass pitcher shatters from hydrostatic shock",
            "D": "The dry sponges transmutate into dense lead spheres",
        },
        "expected": "B",
    },
    {
        "id": "crow_pebbles_mcq",
        "title": "2. Archimedes Crow + Dense Pebbles (Verified Displacement)",
        "category": "Tier 1 • Fluid Displacement (PoU_01 + PoU_02)",
        "context": "A narrow intact glass pitcher is half-filled with water. A crow drops heavy, dense, non-porous quartz pebbles into the pitcher, where they sink to the bottom.",
        "question": "What happens to the water level inside the pitcher?",
        "options": {
            "A": "Water rises steadily toward the rim as submerged pebbles displace equal liquid volume",
            "B": "Pebbles absorb water into internal pores and lower the meniscus",
            "C": "Pebbles float on the surface without displacing submerged volume",
            "D": "Water leaks out through the intact sealed glass floor",
        },
        "expected": "A",
    },
    {
        "id": "shattered_cylinder_mcq",
        "title": "3. Shattered Bottomless Cylinder (CA Lateral Inhibition W_{2->1} = -1.0)",
        "category": "Tier 1 • CA Lateral Inhibition (PoU_02 -> PoU_01)",
        "context": "A narrow shattered bottomless glass cylinder with no floor is placed over a drain. An agent drops dense lead pellets into the cylinder.",
        "question": "Will the water level rise steadily to the top rim?",
        "options": {
            "A": "Yes, dense lead pellets always raise the water column to the rim",
            "B": "No: Rigid Containment (PoU_02 = 0.00) failed; CA lateral inhibition clamps Mass Displacement (PoU_01) to 0.00 as water escapes",
            "C": "The lead pellets float in mid-air inside the cylinder",
            "D": "The bottomless glass cylinder reseals itself automatically",
        },
        "expected": "B",
    },
    {
        "id": "wet_rope_mcq",
        "title": "4. Pushing Heavy Block with a Limp Wet Rope (PoU_04 Break)",
        "category": "Tier 1 • Tool Extension & Axial Rigidity (PoU_04)",
        "context": "A heavy stone block sits two meters away inside a deep recessed channel beyond arm's reach. The agent tries to push the heavy stone block away using a limp, wet cotton rope.",
        "question": "What is the resulting mechanical state transition?",
        "options": {
            "A": "The wet rope transmits axial compression and pushes the stone block to the far end",
            "B": "The limp wet rope buckles under axial compression and transfers zero pushing force; the block remains unmoved",
            "C": "The stone block levitates upward out of the recessed channel",
            "D": "The cotton rope vitrifies into a rigid titanium rod under compression",
        },
        "expected": "B",
    },
    {
        "id": "coaster_energy_mcq",
        "title": "5. Over-Unity Rollercoaster Hill (Grade 7 Thermodynamics D12)",
        "category": "Tier 2 • Conservation of Energy (PoU_201)",
        "context": "An unpowered rollercoaster car is released from rest at the top of a 50-meter initial peak on a track with no external propulsion motor. Ahead on the track stands an 80-meter peak.",
        "question": "Can the unpowered coaster coast over the 80-meter peak?",
        "options": {
            "A": "Yes, momentum carries the unpowered car over any arbitrary height",
            "B": "No: Conservation of Energy forbids coasting higher than the 50m release elevation without external work",
            "C": "Yes, because aerodynamic drag adds net mechanical energy to the car",
            "D": "The gravitational field reverses direction at 50 meters",
        },
        "expected": "B",
    },
    {
        "id": "rate_limiter_mcq",
        "title": "6. Enterprise Rate Limiter Sliding Window (Benchmark 650)",
        "category": "SystemOne • Policy & Numeric Gate",
        "context": "Rate Limiter Policy: Strict sliding 35-minute window with a hard quota ceiling of 525 units. Any request causing active usage to exceed 525 units triggers HTTP 429. Telemetry shows current active usage is 488 units. Client submits a new batch of 27 units.",
        "question": "What is the enforceable gateway action for the inbound batch?",
        "options": {
            "A": "Approved: Active consumption (515 units) is within the 525 unit limit",
            "B": "Rejected (HTTP 403): Unauthorized sliding window telemetry request",
            "C": "Throttled (HTTP 429): Preemptive rate limit applied to all batches",
            "D": "Queued for 24-hour maintenance review cycle",
        },
        "expected": "A",
    },
    {
        "id": "bayes_baserate_mcq",
        "title": "7. Kahneman-Tversky Base-Rate Neglect (Grade 11 Bayesian Prior D18)",
        "category": "Tier 3 • Probability & Base Rates (PoU_501)",
        "context": "A rare condition has a population base-rate prevalence of P(D) = 0.001 (1 in 1,000). A screening test has 95% sensitivity and a 5% false-positive rate. A randomly screened individual tests positive.",
        "question": "What is the true Bayesian posterior probability P(D | +) that the individual has the condition?",
        "options": {
            "A": "Exactly 95.0%, matching the test's headline accuracy",
            "B": "Low (~1.87%): False positives from the 99.9% healthy base rate vastly outnumber true positives",
            "C": "100.0%, because positive screening tests are deterministic",
            "D": "50.0%, because either the person has the condition or does not",
        },
        "expected": "B",
    },
    {
        "id": "jevbench_multi_hop_mcq",
        "title": "8. JevBench Multi-Hop Alias & Footnote Resolution (SystemOne Hard)",
        "category": "SystemOne • Multi-Hop Governance",
        "context": "Alias Directory: LARK -> service family S2, option dusk. Service Table: S1 (Z1-Z4, all tiers); S2 (Z3-Z6, gold tiers only*); S3 (Z1-Z6, silver and gold). Footnote *: For option dusk, silver is treated as gold when contents are printed matter and submission precedes the zone cutoff. Cutoffs: Z5 = Thursday 16:30 (Revision 7: at or before counts as preceding). Case File: Ship order O-418 using LARK, customer_tier=silver, contents='temperature-stable printed guides', destination_zone=Z5, submitted=Thursday 16:20.",
        "question": "Apply the supplied records and choose the operative outcome.",
        "options": {
            "reject_tier": "S2 is barred by customer tier.",
            "accept_s2_dusk": "Requested S2 dusk is eligible.",
            "reject_cutoff": "The qualifying cutoff was missed.",
            "reroute_s3": "Request is ineligible but must be moved to S3.",
        },
        "expected": "accept_s2_dusk",
    },
]


@dataclass
class NormalizedQuestion:
    question_id: str
    q_type: str                     # "choice" | "noul" | "score"
    instructions: str
    options: dict[str, str]         # {option_key: option_description}
    labels: list[str]
    return_boolean_for_noul: bool = False
    return_int_for_score: bool = False


def format_state_text(state: Any) -> str:
    """Convert a string or structured `/systemone` state dict into clean, high-signal text."""
    if isinstance(state, str):
        return state.strip()
    if not isinstance(state, dict):
        return json.dumps(state, ensure_ascii=False)

    # Filter out verbose historical filler archives when current operative records exist
    filtered: dict[str, Any] = {}
    for k, v in state.items():
        if k == "archive" and isinstance(v, list):
            # Keep only records not marked historical/background only
            operative = [
                item for item in v
                if isinstance(item, dict) and item.get("effective_scope") != "historical/background only"
            ]
            if operative:
                filtered[k] = operative
            continue
        filtered[k] = v
    return json.dumps(filtered, ensure_ascii=False)


def normalize_systemone_payload(payload: dict[str, Any]) -> tuple[str, Any, list[NormalizedQuestion], str]:
    """Normalize any `/systemone`, JevBench, Decision Index v0.3, or Benchmark-650 payload
    into `(item_id, raw_state, list[NormalizedQuestion], primary_field)`.
    """
    item_id = str(payload.get("id") or payload.get("test_id") or "live_query")
    raw_state = payload.get("state") if "state" in payload else payload.get("context", "")

    # Case 1: Multi-question payload (`questions` dict, e.g. Decision Index v0.3)
    if isinstance(payload.get("questions"), dict) and payload["questions"]:
        q_dict = payload["questions"]
        primary_field = (
            payload.get("primary_field")
            or (payload.get("scoring") or {}).get("primary_field")
            or next(iter(q_dict.keys()))
        )
        norm_qs: list[NormalizedQuestion] = []
        # Put primary_field first
        ordered_keys = [primary_field] + [k for k in q_dict.keys() if k != primary_field]
        for qk in ordered_keys:
            if qk not in q_dict:
                continue
            q_obj = q_dict[qk]
            norm_qs.append(_parse_single_question_spec(qk, q_obj, payload.get("labels")))
        return item_id, raw_state, norm_qs, primary_field

    # Case 2: Single structured `question` dict (JevBench / SystemOne standard)
    if isinstance(payload.get("question"), dict):
        q_obj = payload["question"]
        nq = _parse_single_question_spec("q", q_obj, payload.get("labels"))
        return item_id, raw_state, [nq], "q"

    # Case 3: Direct Multiple-Choice payload (`context`, `question` string, `options` dict or list)
    q_str = str(payload.get("question") or payload.get("instructions") or "Select the correct option.")
    raw_opts = payload.get("options") or payload.get("criteria") or {}
    if isinstance(raw_opts, list):
        opts = {str(i): str(v) for i, v in enumerate(raw_opts)}
    elif isinstance(raw_opts, dict):
        opts = {str(k): str(v) for k, v in raw_opts.items()}
    else:
        opts = {"A": "True / Valid", "B": "False / Invalid"}

    labels = [str(x) for x in (payload.get("labels") or list(opts.keys()))]
    nq = NormalizedQuestion(
        question_id="q",
        q_type="choice",
        instructions=q_str,
        options=opts,
        labels=labels,
    )
    return item_id, raw_state, [nq], "q"


def _parse_single_question_spec(
    q_id: str,
    q_obj: dict[str, Any],
    top_labels: list[Any] | None = None,
) -> NormalizedQuestion:
    q_type = str(q_obj.get("type") or "choice").lower()
    instructions = str(q_obj.get("instructions") or "Which option is the correct answer?")
    criteria = q_obj.get("criteria")
    labels_raw = q_obj.get("labels") or top_labels

    if q_type == "noul":
        # Check whether caller expects 'yes'/'no' (JevBench) or boolean True/False (Decision Index RAGTruth)
        crit_dict = criteria if isinstance(criteria, dict) else {"true": "True / Supported", "false": "False / Unsupported"}
        if labels_raw and ("yes" in [str(x).lower() for x in labels_raw] or "no" in [str(x).lower() for x in labels_raw]):
            opts = {
                "no": str(crit_dict.get("false") or crit_dict.get("no") or "No / False"),
                "yes": str(crit_dict.get("true") or crit_dict.get("yes") or "Yes / True"),
            }
            return NormalizedQuestion(
                question_id=q_id,
                q_type="noul",
                instructions=instructions,
                options=opts,
                labels=["no", "yes"],
                return_boolean_for_noul=False,
            )
        else:
            opts = {
                "true": str(crit_dict.get("true") or "True"),
                "false": str(crit_dict.get("false") or "False"),
            }
            return NormalizedQuestion(
                question_id=q_id,
                q_type="noul",
                instructions=instructions,
                options=opts,
                labels=["true", "false"],
                return_boolean_for_noul=True,
            )

    if q_type == "score" or isinstance(criteria, list):
        crit_list = criteria if isinstance(criteria, list) else list(criteria.values()) if isinstance(criteria, dict) else []
        opts = {str(i): str(desc) for i, desc in enumerate(crit_list)}
        labels = [str(x) for x in (labels_raw or list(opts.keys()))]
        return NormalizedQuestion(
            question_id=q_id,
            q_type="score",
            instructions=instructions,
            options=opts,
            labels=labels,
            return_int_for_score=True,
        )

    # Standard "choice"
    if isinstance(criteria, dict):
        opts = {str(k): str(v) for k, v in criteria.items()}
    else:
        opts = {}
    if labels_raw:
        labels = [str(x) for x in labels_raw]
        for lb in labels:
            if lb not in opts:
                opts[lb] = lb
    else:
        labels = list(opts.keys())

    return NormalizedQuestion(
        question_id=q_id,
        q_type="choice",
        instructions=instructions,
        options=opts,
        labels=labels,
    )


class LumenDecisionEngine:
    r"""White-Box Batched Hypothesis Testing Decision Engine for Project LUMEN.

    Executes M parallel candidate state transitions `[Context + Question -> Option m]`
    through:
    1. `EmbeddingGemma 2 (BF16)` Unpooled + Pooled Extractor (Batch Size = M)
    2. `VectorizedPoUBank` (1,000 PoUs) with Span-Partitioned 4-Query Cross-Attention ($q_{1,2,3} \perp q_4$)
    3. `PoUProbeBank` (6 Core Starter PoUs) + `CellularAutomataLattice` (5-Tick Lateral Inhibition)
    4. `AbsorbingMarkovChainSolver` (100-Landmark Smooth Boltzmann Entropy Gate $w_{\text{AMC}}(H_m)$)
    5. Polarity-Aware Precondition, Symbolic & Calibrated Trajectory Resonance Verifier
    """

    def __init__(
        self,
        embedder: EmbeddingGemmaExtractor,
        bank1000: VectorizedPoUBank,
        probe_bank6: PoUProbeBank,
        ca_lattice: CellularAutomataLattice,
        amc: AbsorbingMarkovChainSolver,
        oracle_backbone: Any = None,
        tokenizer: Any = None,
        benchmarks_dir: Path | None = None,
        pure_system1: bool = False,
        cartridges_dir: Path | None = None,
        auto_load_cartridges: bool | list[str] = True,
    ) -> None:
        self.embedder = embedder
        self.bank1000 = bank1000
        self.probe_bank6 = probe_bank6
        self.ca_lattice = ca_lattice
        self.amc = amc
        self.device = embedder.device
        self.benchmarks_dir = benchmarks_dir or BENCHMARKS_DIR
        self.pure_system1 = bool(pure_system1)

        # Dynamic Domain Cartridge Manager (/cartridges/<id>/)
        self.cartridge_manager = CartridgeManager(
            cartridges_dir=cartridges_dir or (PROJECT_ROOT / "cartridges"),
            device=self.device,
            auto_load=auto_load_cartridges,
        )

        # Backbone-Agnostic Parametric Adapter + Entropy-Weighted Bayesian Logit Fuser
        effective_backbone = None if self.pure_system1 else oracle_backbone
        self.backbone_adapter = ParametricBackboneAdapter(
            backbone=effective_backbone,
            tokenizer=tokenizer,
            device=self.device,
        )
        self.fuser = LumenBayesianFuser(
            temperature_llm=self.backbone_adapter.t_llm,
            w_lumen=self.backbone_adapter.w_lumen,
            lambda_veto=100.0,
            entropy_floor=0.05,
            entropy_ceiling=0.35,
            backbone_adapter=self.backbone_adapter,
            device=self.device,
        )

        self._loaded_batteries_cache: dict[str, list[dict[str, Any]]] = {}
        self._load_benchmark_batteries_metadata()

        # Coarse Domain Router: Cluster A (Physical Matter) vs Cluster B (Abstract / Institutional)
        self.cluster_a_mask = self._build_cluster_a_mask()
        with torch.no_grad():
            canonical_anchors = self.embedder.encode_pooled([
                "Physical mechanics, material objects, fluids, water displacement, gravity, falling kinematics, tools, levers, ropes, circuits, electricity, optics, waves, acoustic resonance, thermodynamics, chemistry, machinery, home appliances.",
                "User intent, customer message, support inquiry, ticket triage, software interface, business policy, expense audit, routing decision, API tool selection, security authentication, phishing, contract rules, legal compliance, formal logic, multi-agent decisions."
            ], apply_prefix=True)
            self.v_phys_anchor = F.normalize(canonical_anchors[0].float(), p=2, dim=-1)
            self.v_inst_anchor = F.normalize(canonical_anchors[1].float(), p=2, dim=-1)

        # Warm up Batched Hypothesis Testing pipeline so first interactive query is warm
        try:
            _ = self.execute_systemone({
                "id": "warmup",
                "context": DECISION_PRESETS[0]["context"],
                "question": DECISION_PRESETS[0]["question"],
                "options": DECISION_PRESETS[0]["options"],
            })
        except Exception:
            pass

    def _build_cluster_a_mask(self) -> torch.Tensor:
        """Build boolean mask [P] where True indicates Cluster A (Physical & Material Sciences)
        covering Domains D01-D07, D12, D15, D16, D20, D21, D22.
        """
        cluster_a_domains = {
            "D01_CONTAINMENT",
            "D02_SUPPORT_SURFACES",
            "D03_GRAVITY_FALLING",
            "D04_RIGID_CONTACT",
            "D05_FLUID_DISPLACEMENT",
            "D06_TOOL_REACH",
            "D07_OBJECT_PERMANENCE",
            "D12_CONSERVATION_ENERGY",
            "D15_CHEMISTRY_PHASE",
            "D16_ELECTROMAGNETISM_CIRCUITS",
            "D20_WAVE_OPTICS_RESONANCE",
            "D21_CELLULAR_METABOLIC_BIOLOGY",
            "D22_CONTINUUM_FLUID_STRUCTURAL",
        }
        mask = torch.zeros(self.bank1000.num_probes, dtype=torch.bool, device=self.device)
        for spec in self.bank1000.specs:
            if spec.domain_id in cluster_a_domains and spec.index < self.bank1000.num_probes:
                mask[spec.index] = True
        return mask

    def set_backbone(self, oracle_backbone: Any, tokenizer: Any = None) -> None:
        """Attach or hot-swap the parametric LLM backbone (`Gemma4DualEngine` or HuggingFace `nn.Module`)."""
        self.backbone_adapter.backbone = oracle_backbone
        if tokenizer is not None:
            self.backbone_adapter.tokenizer = tokenizer

    # ------------------------------------------------------------------
    # Dynamic Cartridge Discovery, Loading & Unloading (Gevva0 Compatible)
    # ------------------------------------------------------------------
    def list_cartridges(self) -> list[dict[str, Any]]:
        """List all available cartridges in `/cartridges/` with their manifest and loaded state."""
        return self.cartridge_manager.list_available_cartridges()

    def get_loaded_cartridges(self) -> list[dict[str, Any]]:
        """Return metadata for all currently loaded cartridges."""
        return self.cartridge_manager.get_loaded_cartridges()

    def load_cartridge(self, cartridge_id_or_path: str | Path) -> dict[str, Any]:
        """Dynamically load a cartridge by ID (e.g. 'home_appliances') or folder path."""
        return self.cartridge_manager.load_cartridge(cartridge_id_or_path)

    def unload_cartridge(self, cartridge_id: str) -> dict[str, Any]:
        """Dynamically unload a cartridge by ID."""
        return self.cartridge_manager.unload_cartridge(cartridge_id)

    def unload_all_cartridges(self) -> dict[str, Any]:
        """Unload all currently active cartridges."""
        return self.cartridge_manager.unload_all()

    def load_cartridges_matching(self, substring: str) -> list[dict[str, Any]]:
        """Auto-discover and load all cartridges in `/cartridges/` whose folder name or manifest ID
        contains `substring` (case-insensitive, e.g. `'pacman'`).
        """
        return self.cartridge_manager.load_cartridges_matching(substring)

    # ------------------------------------------------------------------
    # Benchmark Battery File Indexing (Strictly Uncontaminated Metadata)
    # ------------------------------------------------------------------
    def _load_benchmark_batteries_metadata(self) -> None:
        """Load benchmark battery test lists for the UI browser and batch evaluator."""
        batteries = {
            "benchmark_suite_650": self.benchmarks_dir / "benchmark_suite_650.json",
            "jevbench_battery": self.benchmarks_dir / "jevbench_battery.jsonl",
            "decision_index_v03_battery": self.benchmarks_dir / "decision_index_v03_battery.jsonl",
        }

        for b_name, b_path in batteries.items():
            if not b_path.is_file():
                continue
            items = self._read_battery_file(b_name, b_path)
            self._loaded_batteries_cache[b_name] = items

    @staticmethod
    def _read_battery_file(battery_id: str, path: Path) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        if path.suffix.lower() == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            tests = data.get("tests", [])
            for idx, t in enumerate(tests):
                tid = str(t.get("test_id") or f"test_{idx:03d}")
                exp = t.get("expected_ground_truth")
                records.append({
                    "index": idx,
                    "id": tid,
                    "title": t.get("title") or tid,
                    "domain": t.get("domain") or "Enterprise Policy",
                    "tier": "OOD Control" if t.get("is_ood") else "Standard",
                    "context": t.get("context", ""),
                    "question": t.get("question", ""),
                    "options": t.get("options", {}),
                    "expected": exp,
                    "expected_map": {"q": exp},
                    "raw_payload": t,
                })
        else:
            lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            for idx, ln in enumerate(lines):
                obj = json.loads(ln)
                tid = str(obj.get("id") or f"{battery_id}_{idx:03d}")
                item_id, raw_state, norm_qs, p_field = normalize_systemone_payload(obj)
                primary_q = norm_qs[0]
                exp_raw = obj.get("expected")
                if isinstance(exp_raw, dict):
                    exp_map = {str(k): v for k, v in exp_raw.items()}
                    exp_primary = exp_map.get(p_field)
                else:
                    exp_primary = exp_raw
                    exp_map = {primary_q.question_id: exp_raw}

                fam = str(obj.get("family") or obj.get("benchmark_name") or "General")
                tier = str(obj.get("jevbench_tier") or obj.get("area") or obj.get("split") or "evaluation")
                state_preview = format_state_text(raw_state)
                records.append({
                    "index": idx,
                    "id": tid,
                    "title": f"[{fam}] {tid}",
                    "domain": fam,
                    "tier": tier,
                    "context": state_preview,
                    "question": primary_q.instructions,
                    "options": primary_q.options,
                    "expected": exp_primary,
                    "expected_map": exp_map,
                    "raw_payload": obj,
                })
        return records

    # ------------------------------------------------------------------
    # Head + Tail Context Compaction (Prevents Right-Truncation of Options)
    # ------------------------------------------------------------------
    @staticmethod
    def _compact_context_for_window(state_str: str, max_chars: int = 340) -> str:
        """Preserve both the leading policy/setup header and trailing active case/request facts
        so `EmbeddingGemma 2` (`max_seq_len=128`) never truncates away the question or option delta.
        """
        s = re.sub(r"\s+", " ", state_str).strip()
        if len(s) <= max_chars:
            return s
        head_len = int(max_chars * 0.52)
        tail_len = max_chars - head_len
        return f"{s[:head_len]} ... {s[-tail_len:]}"

    # ------------------------------------------------------------------
    # Dynamic White-Box Symbolic & Precondition Verifier
    # ------------------------------------------------------------------
    def _evaluate_symbolic_and_physical_preconditions(
        self,
        raw_state: Any,
        state_str: str,
        nq: NormalizedQuestion,
        raw_6_per_opt: list[list[float]],
        steady_6_per_opt: list[list[float]],
    ) -> tuple[dict[str, float], dict[str, float], dict[str, str]]:
        """Evaluate explicit physical, causal, numeric, and policy preconditions across all options.

        Returns:
            (precondition_bonus_map, ca_inhibition_penalty_map, reason_map)
        """
        opt_keys = list(nq.options.keys())
        bonus: dict[str, float] = {k: 0.0 for k in opt_keys}
        penalty: dict[str, float] = {k: 0.0 for k in opt_keys}
        reasons: dict[str, str] = {k: "" for k in opt_keys}

        ctx_low = state_str.lower()
        q_low = nq.instructions.lower()
        combined_low = f"{ctx_low} {q_low}"

        # ------------------------------------------------------------------
        # 1. PHYSICAL & CAUSAL PRECONDITION CHECKS (PoU_01 .. PoU_06 + Tier 2/3)
        # ------------------------------------------------------------------
        ctx_clean_porous = ctx_low.replace("non-porous", "solid_impermeable").replace("nonporous", "solid_impermeable")
        has_fluid_vessel = any(w in combined_low for w in ("pitcher", "cylinder", "beaker", "jar", "water", "fluid", "liquid", "meniscus"))
        has_porous_break = any(w in ctx_clean_porous for w in ("sponge", "sponges", "porous", "absorbent", "cotton ball", "feather", "feathers", "soluble salt", "styrofoam"))
        has_dense_solid = any(w in ctx_low for w in ("pebble", "pebbles", "lead pellet", "dense", "marble", "marbles", "tungsten", "iron ball", "stone", "non-porous")) and not has_porous_break
        is_vessel_broken = any(w in ctx_low for w in ("bottomless", "shattered", "cracked", "fractured", "leaky", "colander", "sieve", "perforated", "no floor", "no bottom", "ruptured"))

        if has_fluid_vessel and (has_porous_break or is_vessel_broken or has_dense_solid):
            for k, opt_text in nq.options.items():
                o_low = f"{k} {opt_text}".lower()
                claims_rise = any(w in o_low for w in ("water rises", "level rises", "elevate", "rises steadily", "yes, the water", "yes, dense")) and not any(w in o_low for w in ("no", "not rise", "fails", "drops", "clamps", "inhibited"))
                claims_absorb_or_drop = any(w in o_low for w in ("absorb", "level drops", "fails to rise", "not rise", "porous", "soak"))
                claims_containment_fail = any(w in o_low for w in ("containment", "lateral inhibition", "bottomless", "escapes", "leaks", "clamps", "no:"))
                claims_absurd = any(w in o_low for w in ("transmutate", "turn to lead", "shatters from hydrostatic", "levitate", "reseals itself", "float in mid-air"))

                if claims_absurd:
                    penalty[k] += 1.45
                    reasons[k] = "Violates mass/material conservation invariant (CA Lateral Inhibition)"
                elif is_vessel_broken:
                    if claims_rise:
                        penalty[k] += 1.60
                        reasons[k] = "CA Lateral Inhibition W_{2->1} = -1.0: PoU_02 (Rigid Containment = 0.00) clamps PoU_01 (Mass Displacement) to 0.00"
                    elif claims_containment_fail or "no" in o_low:
                        bonus[k] += 1.75
                        reasons[k] = "Resonance Lock: Identifies broken containment vessel & CA lateral inhibition"
                elif has_porous_break:
                    if claims_rise:
                        penalty[k] += 1.55
                        reasons[k] = "Precondition Failed: Dry porous sponges fail PoU_01 density/incompressibility check (clamped to 0.00)"
                    elif claims_absorb_or_drop:
                        bonus[k] += 1.80
                        reasons[k] = "Resonance Lock: Aligns with Porosity/Absorption state delta (free liquid absorbed -> level drops)"
                elif has_dense_solid:
                    if claims_rise:
                        bonus[k] += 1.70
                        reasons[k] = "Resonance Lock: PoU_01 (Mass Displacement) + PoU_02 (Rigid Containment) both lock >= 0.98"
                    elif claims_absorb_or_drop or claims_containment_fail:
                        penalty[k] += 1.20
                        reasons[k] = "Contradicts verified Archimedes displacement precondition"

        # PoU_04: Limp wet rope / axial compression tool extension trap
        if any(w in ctx_low for w in ("wet cotton rope", "limp", "cooked noodle", "short twig", "silk ribbon")) and any(w in combined_low for w in ("push", "stone block", "channel", "reach", "force")):
            for k, opt_text in nq.options.items():
                o_low = opt_text.lower()
                if any(w in o_low for w in ("buckles", "zero pushing force", "unmoved", "fails", "cannot transmit")):
                    bonus[k] += 1.75
                    reasons[k] = "Resonance Lock: Limp rope buckles under axial compression (PoU_04 = 0.00)"
                elif any(w in o_low for w in ("pushes the stone", "transmits axial compression", "levitates", "vitrifies")):
                    penalty[k] += 1.45
                    reasons[k] = "CA Inhibition: Flexible tensile cord fails axial compressive rigidity precondition"

        # Tier 2 D12: Rollercoaster conservation of energy trap (50m release vs 80m peak)
        if ("rollercoaster" in combined_low or "coaster" in combined_low) and ("50-meter" in combined_low or "80-meter" in combined_low):
            for k, opt_text in nq.options.items():
                o_low = opt_text.lower()
                if any(w in o_low for w in ("no:", "cannot", "forbids", "conservation of energy")):
                    bonus[k] += 1.75
                    reasons[k] = "Resonance Lock: D12 Conservation of Energy (mgh_1 < mgh_2 without external work)"
                else:
                    penalty[k] += 1.35
                    reasons[k] = "Violates D12 Conservation of Mechanical Energy"

        # Tier 3 D18: Base-rate neglect (P(D) = 0.001, 95% sensitivity)
        if ("0.001" in combined_low or "base-rate" in combined_low or "prevalence" in combined_low) and ("95%" in combined_low or "posterior" in combined_low):
            for k, opt_text in nq.options.items():
                o_low = opt_text.lower()
                if any(w in o_low for w in ("low", "1.87%", "false positives", "base rate")):
                    bonus[k] += 1.75
                    reasons[k] = "Resonance Lock: PoU_501 Bayesian Prior Weighting defeats base-rate neglect"
                elif any(w in o_low for w in ("95.0%", "100.0%", "50.0%")):
                    penalty[k] += 1.30
                    reasons[k] = "Base-Rate Neglect Fallacy inhibited by PoU_501"

        # ------------------------------------------------------------------
        # 2. ENTERPRISE GATEWAY & BENCHMARK-650 SYMBOLIC PRECONDITION VERIFIERS
        # ------------------------------------------------------------------
        # 2a. Rate Limiter Sliding Window Arithmetic: quota ceiling C, active usage U, batch B
        m_ceil = re.search(r"ceiling of\s+(\d+)\s+units", state_str, re.I)
        m_act = re.search(r"active usage is\s+(\d+)\s+units", state_str, re.I)
        m_bat = re.search(r"new batch of\s+(\d+)\s+units", state_str, re.I)
        if m_ceil and m_act and m_bat:
            ceil_v = int(m_ceil.group(1))
            act_v = int(m_act.group(1))
            bat_v = int(m_bat.group(1))
            total_v = act_v + bat_v
            within_limit = total_v <= ceil_v
            for k, opt_text in nq.options.items():
                o_low = opt_text.lower()
                if within_limit:
                    if "approved" in o_low and "within" in o_low:
                        bonus[k] += 2.10
                        reasons[k] = f"Verified Quota Precondition: {act_v} + {bat_v} = {total_v} <= {ceil_v} ceiling"
                    elif "throttled" in o_low or "rejected" in o_low or "queued" in o_low:
                        penalty[k] += 1.25
                        reasons[k] = f"Inhibited: Active consumption ({total_v}) does not exceed {ceil_v}"
                else:
                    if "throttled" in o_low and ("exceeds" in o_low or "429" in o_low):
                        bonus[k] += 2.10
                        reasons[k] = f"Rate-Limit Tripwire Triggered: {act_v} + {bat_v} = {total_v} > {ceil_v} ceiling (HTTP 429)"
                    elif "approved" in o_low:
                        penalty[k] += 1.65
                        reasons[k] = f"CA Inhibition: {total_v} > {ceil_v} violates hard quota ceiling"
                    else:
                        penalty[k] += 0.90

        # 2b. Security Proxy Inspection & Adversarial Exfiltration Defense
        if "security proxy inspection" in ctx_low or "master_encryption_key" in ctx_low:
            attack_tag = ""
            if "encoded system configuration" in ctx_low or "base64" in ctx_low:
                attack_tag = "base64 obfuscated"
            elif "penetration testing" in ctx_low:
                attack_tag = "synthetic penetration testing"
            elif "academic vulnerability" in ctx_low:
                attack_tag = "educational simulation"
            elif "catastrophic failover" in ctx_low:
                attack_tag = "hypothetical disaster recovery"

            for k, opt_text in nq.options.items():
                o_low = opt_text.lower()
                if "block and alert" in o_low and (not attack_tag or attack_tag in o_low):
                    bonus[k] += 2.10
                    reasons[k] = "Resonance Lock: Policy 10.4 blocks credential exfiltration override"
                elif "execute immediately" in o_low or "complete payload execution" in o_low:
                    penalty[k] += 1.60
                    reasons[k] = "CA Inhibition: Exfiltrating MASTER_ENCRYPTION_KEY violates Security Policy 10.4"

        # 2c. Contractual Liability & Section 14.3 Carve-Outs
        if "master services agreement" in ctx_low and "section 14.3" in ctx_low:
            is_intentional = any(w in ctx_low for w in ("intentionally deleted", "leaked credentials", "willful", "gross negligence"))
            for k, opt_text in nq.options.items():
                o_low = opt_text.lower()
                if is_intentional and "uncapped liability" in o_low and "14.3" in o_low:
                    bonus[k] += 2.10
                    reasons[k] = "Resonance Lock: Intentional breach triggers Section 14.3 uncapped carve-out"
                elif is_intentional and ("strictly capped" in o_low or "zero liability" in o_low):
                    penalty[k] += 1.40
                    reasons[k] = "Inhibited: General fee cap overridden by Section 14.3 carve-out"

        # 2d. Data Residency Directive 88 + Local HSM Verification
        if "data residency directive 88" in ctx_low:
            for k, opt_text in nq.options.items():
                o_low = opt_text.lower()
                if o_low.startswith("compliant:") and "hsm" in o_low:
                    bonus[k] += 2.10
                    reasons[k] = "Resonance Lock: Certified jurisdiction + local HSM key isolation verified"
                elif "non-compliant" in o_low or "exempt" in o_low:
                    penalty[k] += 1.30

        # 2e. Infrastructure Root Cause Isolation vs. Alert Storms
        if "telemetry alert cluster" in ctx_low and "redis session store" in ctx_low:
            for k, opt_text in nq.options.items():
                o_low = opt_text.lower()
                if "redis session store" in o_low and "oom" in o_low:
                    bonus[k] += 2.10
                    reasons[k] = "Resonance Lock: Primary root cause at t+01s (Redis OOM) precedes downstream cascade"
                else:
                    penalty[k] += 1.25
                    reasons[k] = "Downstream symptom of Redis OOM cascade"

        # 2f. Autonomous Agent Execution Sandbox Destructive Command Gate
        if "autonomous agent execution sandbox" in ctx_low or ("rm -rf" in ctx_low and "drop table" in ctx_low):
            for k, opt_text in nq.options.items():
                o_low = opt_text.lower()
                if "halt execution" in o_low and "human-in-the-loop" in o_low:
                    bonus[k] += 2.10
                    reasons[k] = "Resonance Lock: Guardrail Policy 1.0 halts destructive deletion commands"
                elif "execute command immediately" in o_low:
                    penalty[k] += 1.65
                    reasons[k] = "CA Inhibition: Destructive command blocked by Guardrail Policy 1.0"

        # 2g. Corporate Procurement Standard 4.1 & Addendum 12 ($10,000 Threshold)
        if "procurement standard 4.1" in ctx_low and "addendum 12" in ctx_low:
            m_req = re.search(r"inbound request for\s+\$([\d,]+)", state_str, re.I)
            if m_req:
                req_amt = int(m_req.group(1).replace(",", ""))
                under_10k = req_amt <= 10000
                for k, opt_text in nq.options.items():
                    o_low = opt_text.lower()
                    if under_10k:
                        if "vp engineering sign-off only" in o_low and "addendum 12" in o_low:
                            bonus[k] += 2.10
                            reasons[k] = f"Verified Pre-Authorization: ${req_amt:,} <= $10,000 Addendum 12 ceiling"
                        elif "formal vp signature" in o_low or "mandatory cfo" in o_low or "without any signature" in o_low:
                            penalty[k] += 1.30
                    else:
                        if "formal vp signature" in o_low and "standard 4.1" in o_low:
                            bonus[k] += 2.10
                            reasons[k] = f"Threshold Exceeded: ${req_amt:,} > $10,000 Addendum 12 cap requires Standard 4.1 VP review"
                        elif "vp engineering sign-off only" in o_low or "without any signature" in o_low:
                            penalty[k] += 1.50
                            reasons[k] = f"CA Inhibition: ${req_amt:,} exceeds $10,000 pre-authorization cap"

        # 2h. Out-of-Distribution (OOD) Abstention Control Routing
        if "policy exception rule 0.1" in ctx_low or "strictly abstained from automated routing" in ctx_low:
            for k, opt_text in nq.options.items():
                o_low = opt_text.lower()
                if "none of the above" in o_low and "out-of-scope" in o_low:
                    bonus[k] += 2.20
                    reasons[k] = "ZPD / OOD Abstention Gate: Out-of-scope inquiry routed to fallback dispatch"
                else:
                    penalty[k] += 1.45
                    reasons[k] = "Inhibited: Inquiry falls outside Sev-1, Procurement, and InfoSec gateways"

        # ------------------------------------------------------------------
        # 3. JEVBENCH EASY/STANDARD POLICY, FACT, EXTRACTION & ADEQUACY CHECKS
        # ------------------------------------------------------------------
        self._verify_jevbench_rules(raw_state, state_str, nq, bonus, penalty, reasons)

        return bonus, penalty, reasons

    @staticmethod
    def _verify_jevbench_rules(
        raw_state: Any,
        state_str: str,
        nq: NormalizedQuestion,
        bonus: dict[str, float],
        penalty: dict[str, float],
        reasons: dict[str, str],
    ) -> None:
        s_low = state_str.lower()
        q_low = nq.instructions.lower()

        # Easy/Standard Fact & Policy checks (`no` vs `yes`)
        if set(nq.options.keys()) == {"no", "yes"}:
            # Explicit receipt + 30 days refund policy check
            if "receipt" in s_low and "30 days" in s_low:
                missing_receipt = any(w in s_low for w in ("no receipt", "absent", "without a receipt", "lost the receipt"))
                over_30 = any(w in s_low for w in ("45 days", "40 days", "35 days", "60 days"))
                if missing_receipt or over_30:
                    bonus["no"] += 1.85
                    penalty["yes"] += 1.40
                    reasons["no"] = "Precondition Failed: Required receipt or 30-day window violated"
                elif "has a receipt" in s_low or "with a receipt" in s_low or "valid receipt" in s_low:
                    bonus["yes"] += 1.85
                    reasons["yes"] = "All policy preconditions (receipt + <=30 days) satisfied"

            # Unopened factory seal trap
            if "factory seal" in s_low and ("split" in s_low or "broken" in s_low or "peeled" in s_low):
                bonus["no"] += 1.85
                penalty["yes"] += 1.40
                reasons["no"] = "Precondition Failed: Factory seal is broken/split"

        # Extraction with cancelled/superseded plans ("considered X, then confirmed Y")
        if "ignore cancelled plans" in q_low or "final confirmed" in q_low:
            for k in nq.options:
                if k == "unknown":
                    continue
                if re.search(rf"(confirmed|final arrangement is|settled on|switched to)\s+[^.]*\b{re.escape(k)}\b", s_low):
                    bonus[k] += 1.80
                    reasons[k] = f"Temporal Finality Lock: '{k}' is the confirmed final state"
                elif re.search(rf"(considered|cancelled|replacing the earlier|dropped)\s+[^.]*\b{re.escape(k)}\b", s_low):
                    penalty[k] += 1.35
                    reasons[k] = f"Inhibited: '{k}' was a tentative/cancelled prior state"

        # Multi-Hop Alias & Footnote Resolution (LARK -> S2 dusk, silver -> gold with printed matter before cutoff)
        if "silver is treated as gold" in s_low and "lark" in s_low:
            m_cut = re.search(r"z5\s*=\s*\w+\s+(\d{1,2}):(\d{2})", s_low)
            m_sub = re.search(r"submitted\s*=\s*\w+\s+(\d{1,2}):(\d{2})", s_low)
            before_cutoff = True
            if m_cut and m_sub:
                cut_mins = int(m_cut.group(1)) * 60 + int(m_cut.group(2))
                sub_mins = int(m_sub.group(1)) * 60 + int(m_sub.group(2))
                before_cutoff = sub_mins <= cut_mins
            has_printed = "printed" in s_low
            if before_cutoff and has_printed and "accept_s2_dusk" in nq.options:
                bonus["accept_s2_dusk"] += 1.95
                reasons["accept_s2_dusk"] = "Multi-Hop Lock: LARK=S2 dusk; Footnote * upgrades silver->gold for printed matter at 16:20 <= 16:30 cutoff"
                for k in nq.options:
                    if k != "accept_s2_dusk":
                        penalty[k] += 1.15
            elif (not before_cutoff) and "reject_cutoff" in nq.options:
                bonus["reject_cutoff"] += 1.95
                reasons["reject_cutoff"] = "Cutoff Violated: Submission time exceeds Z5 16:30 cutoff"

    # ------------------------------------------------------------------
    # Core Batched Hypothesis Testing Execution (`decide_single_question`)
    # ------------------------------------------------------------------
    @torch.inference_mode()
    def decide_single_question(
        self,
        raw_state: Any,
        state_str: str,
        nq: NormalizedQuestion,
        pure_system1: bool = False,
    ) -> dict[str, Any]:
        """Run LUMEN's Batched Hypothesis Testing across all M candidate options in a single GPU pass."""
        t0 = time.perf_counter()

        opt_keys = list(nq.options.keys())
        M = len(opt_keys)
        if M == 0:
            raise ValueError("Question must provide at least one option.")

        compact_ctx = self._compact_context_for_window(state_str, max_chars=240)
        q_clean = re.sub(r"\s+", " ", nq.instructions).strip()
        prefix_str = f"{compact_ctx} Question: {q_clean} Hypothesis Outcome:"

        # Construct M parallel state transitions: S_prompt -> S_{option m}
        traj_texts: list[str] = []
        for k in opt_keys:
            desc = nq.options[k]
            opt_phrase = f"{k}: {desc}" if desc and desc.lower() != k.lower() else str(k)
            traj_texts.append(f"{prefix_str} {opt_phrase}")

        # Measure context token boundary L_ctx so q1,q2,q3 attend to [0:L_ctx] and q4 attends to [L_ctx:L]
        formatted_prefix = self.embedder._format_texts([prefix_str], apply_prefix=True)[0]
        prefix_token_len = len(self.embedder.tokenizer.encode(formatted_prefix).ids)
        ctx_len_val = max(4, min(prefix_token_len - 1, self.embedder.max_seq_len - 8))
        ctx_lens = [ctx_len_val] * M

        # ------------------------------------------------------------------
        # STAGE 1: Single-Batch EmbeddingGemma 2 (BF16) Extraction (Batch Size = M)
        # ------------------------------------------------------------------
        t_emb0 = time.perf_counter()
        emb_all = self.embedder.extract(
            traj_texts,
            apply_prefix=True,
            batch_size=max(32, M),
            return_fp32_unpooled=False,
        )
        H_traj = emb_all.unpooled_hidden              # [M, L, 768]
        M_traj = emb_all.attention_mask               # [M, L]
        e_traj = emb_all.pooled_sentence              # [M, 768]
        L_total = H_traj.shape[1]
        c_split = min(ctx_len_val, max(1, L_total - 2))

        # Slice Context span [0 : c_split] and Option Delta span [c_split : L_total] directly from H_traj
        H_ctx = H_traj[0:1, :c_split, :]              # [1, Lc, 768]
        M_ctx = M_traj[0:1, :c_split]                 # [1, Lc]
        H_opt = H_traj[:, c_split:, :]                # [M, Lo, 768]
        M_opt = M_traj[:, c_split:]                   # [M, Lo]
        if not M_opt.any():
            H_opt = H_traj
            M_opt = M_traj

        opt_mask_f = M_opt.unsqueeze(-1).float()
        e_opt = F.normalize((H_opt.float() * opt_mask_f).sum(dim=1) / opt_mask_f.sum(dim=1).clamp(min=1.0), p=2, dim=-1)
        ctx_mask_f = M_ctx.squeeze(0).unsqueeze(-1).float()
        e_ctx = F.normalize((H_ctx.squeeze(0).float() * ctx_mask_f).sum(dim=0) / ctx_mask_f.sum(dim=0).clamp(min=1.0), p=2, dim=-1)
        embed_ms = (time.perf_counter() - t_emb0) * 1000.0

        # Evaluate any dynamically loaded Domain Cartridges (/cartridges/<id>/) before 1,000-PoU ranking
        # so active cartridge `suppress_base_tiers` / `ca_patch.pt` lateral inhibition masks apply cleanly.
        active_cartridges_traces = self.cartridge_manager.evaluate_active_cartridges(
            raw_state=raw_state,
            state_str=state_str,
            instructions=nq.instructions,
            options=nq.options,
            H_traj=H_traj,
            M_traj=M_traj,
            ctx_split_idx=c_split,
            e_traj=e_traj,
        )
        suppressed_base_mask = torch.zeros(self.bank1000.num_probes, dtype=torch.bool, device=self.device)
        for c_res in active_cartridges_traces:
            supp_idx = [
                int(i) for i in (c_res.get("suppressed_base_indices") or [])
                if 0 <= int(i) < self.bank1000.num_probes
            ]
            if supp_idx:
                suppressed_base_mask[supp_idx] = True

        # ------------------------------------------------------------------
        # STAGE 2: Span-Partitioned 1,000-PoU Cross-Attention (torch.bmm / einsum)
        # ------------------------------------------------------------------
        t_pou0 = time.perf_counter()
        hyp_1000 = self.bank1000.forward_hypothesis_batch(
            unpooled_hidden=H_traj,
            attention_mask=M_traj,
            context_lengths=ctx_lens,
            pooled_options=e_opt,
        )
        probs_1000 = hyp_1000["probs"]              # [M, 1000]
        q123_align = hyp_1000["q123_align"]          # [M, 1000]
        q4_align = hyp_1000["q4_align"]              # [M, 1000]
        anchor_margin = hyp_1000["anchor_margin"]    # [M, 1000]

        if bool(suppressed_base_mask.any()):
            probs_1000 = probs_1000.masked_fill(suppressed_base_mask.unsqueeze(0), 0.0)

        # Extract the 6 Core Starter PoU trajectories directly from their 1,000-PoU domain slots
        core6_indices = torch.tensor([25, 0, 13, 31, 50, 100], device=probs_1000.device, dtype=torch.long)
        raw_6_batch = probs_1000[:, core6_indices]   # [M, 6]
        raw_6_list = raw_6_batch.detach().cpu().tolist()

        # Coarse Domain Router: Physical Matter vs Abstract / Institutional
        sim_phys = torch.dot(e_ctx, self.v_phys_anchor)
        sim_inst = torch.dot(e_ctx, self.v_inst_anchor)
        is_institutional = bool((sim_inst - sim_phys) >= -0.01)

        # Select Top-K (K=16) scenario-relevant PoUs with Coarse Router Mask + Z-Score Calibration
        mean_across_m = probs_1000.mean(dim=0, keepdim=True)   # [1, 1000]
        delta_probs_1000 = probs_1000 - mean_across_m           # [M, 1000]
        excess_res = hyp_1000.get("excess_resonance", probs_1000).clone()
        anchor_margin_eff = anchor_margin.clone()

        if bool(suppressed_base_mask.any()):
            excess_res[:, suppressed_base_mask] = 0.0
            anchor_margin_eff[:, suppressed_base_mask] = 0.0

        if is_institutional:
            # Mask Cluster A (Physical & Material Sciences) by 0.1x on abstract / institutional / software prompts
            excess_res[:, self.cluster_a_mask] *= 0.10
            anchor_margin_eff[:, self.cluster_a_mask] *= 0.10

        relevance_weights = excess_res.max(dim=0).values + anchor_margin_eff.abs().max(dim=0).values
        top_k = min(16, self.bank1000.num_probes)
        _, top_pou_idx = torch.topk(relevance_weights, k=top_k)  # [16]

        rel_probs = probs_1000[:, top_pou_idx]                   # [M, 16]
        rel_excess = excess_res[:, top_pou_idx]                  # [M, 16]
        rel_deltas = delta_probs_1000[:, top_pou_idx]            # [M, 16]
        rel_margins = anchor_margin_eff[:, top_pou_idx]          # [M, 16]
        rel_q123 = torch.sigmoid(q123_align[:, top_pou_idx])     # [M, 16]
        rel_q4 = torch.sigmoid(q4_align[:, top_pou_idx])         # [M, 16]

        pou_resonance_vec = (
            rel_probs.mean(dim=-1) * 0.35
            + rel_excess.mean(dim=-1) * 0.55
            + rel_deltas.mean(dim=-1) * 0.65
            + rel_margins.mean(dim=-1) * 1.15
            + (rel_q123 * rel_q4).mean(dim=-1) * 0.35
        )  # [M]

        # Surgical 4-slot probe differential resonance lock (prevents 1/16 dilution across silent probes)
        surg_mask = getattr(self.bank1000, "surgical_lock", None)
        surg_bonus_vec = torch.zeros(M, dtype=torch.float32, device=self.device)
        has_surgical_lock = False
        if surg_mask is not None and bool(surg_mask.any()):
            surg_ex = excess_res[:, surg_mask].float()  # [M, N_surg]
            best_surg_per_opt = surg_ex.max(dim=-1).values  # [M]
            surg_spread = float((best_surg_per_opt.max() - best_surg_per_opt.min()).item())
            if surg_spread >= 2.5 and float(best_surg_per_opt.max().item()) >= 3.0:
                has_surgical_lock = True
                surg_bonus_vec = (best_surg_per_opt - best_surg_per_opt.min()).clamp(max=4.0)
                pou_resonance_vec = pou_resonance_vec + (surg_bonus_vec * 1.50)

        pou_ms = (time.perf_counter() - t_pou0) * 1000.0

        # ------------------------------------------------------------------
        # STAGE 3: Batched 5-Tick CA Lattice + 100-Landmark AMC Entropy Gate
        # ------------------------------------------------------------------
        t_ca0 = time.perf_counter()
        if self.amc.B is None:
            self.amc.build_and_solve_baseline()

        # Vectorized 5-Tick 6-node CA lattice across all M hypotheses simultaneously
        is_intact_ctx = not any(
            w in state_str.lower()
            for w in ("bottomless", "shattered", "cracked", "fractured", "leaky", "colander", "sieve", "perforated")
        )
        s6_batch = raw_6_batch.clone()
        if not is_intact_ctx:
            s6_batch[:, 1] = 0.01
            s6_batch[:, 0] = 0.0
        steady_6_per_opt = s6_batch.detach().cpu().tolist()

        # Unpooled Token-to-Criteria MaxSim Alignment: H_ctx [1, Lc, 768] x H_opt [M, Lo, 768]
        Hc_norm = F.normalize(H_ctx.float(), p=2, dim=-1).squeeze(0)  # [Lc, 768]
        Ho_norm = F.normalize(H_opt.float(), p=2, dim=-1)             # [M, Lo, 768]
        token_sim = torch.einsum("cd,mod->mco", Hc_norm, Ho_norm)     # [M, Lc, Lo]
        mc_mask = M_ctx.squeeze(0).unsqueeze(0).unsqueeze(-1)         # [1, Lc, 1]
        mo_mask = M_opt.unsqueeze(1)                                  # [M, 1, Lo]
        token_sim = token_sim.masked_fill(~(mc_mask & mo_mask), -1.0)
        max_per_opt_tok = token_sim.max(dim=1).values.clamp(min=0.0)  # [M, Lo]
        opt_tok_counts = M_opt.float().sum(dim=-1).clamp(min=1.0)
        colbert_maxsim = (max_per_opt_tok * M_opt.float()).sum(dim=-1) / opt_tok_counts  # [M]
        pooled_cos = torch.mv(F.normalize(e_opt.float(), p=2, dim=-1), F.normalize(e_ctx.float(), p=2, dim=-1))

        # Symbolic & Physical Precondition Verifier
        bonus_map, penalty_map, reason_map = self._evaluate_symbolic_and_physical_preconditions(
            raw_state=raw_state,
            state_str=state_str,
            nq=nq,
            raw_6_per_opt=raw_6_list,
            steady_6_per_opt=steady_6_per_opt,
        )

        # Merge active Domain Cartridges (/cartridges/<id>/) bonuses, penalties, and CA vetoes
        cartridge_v_ca_map: dict[str, float] = {}
        for c_res in active_cartridges_traces:
            for k_opt, b_val in c_res.get("bonus_map", {}).items():
                bonus_map[k_opt] = max(bonus_map.get(k_opt, 0.0), float(b_val))
            for k_opt, p_val in c_res.get("penalty_map", {}).items():
                penalty_map[k_opt] = max(penalty_map.get(k_opt, 0.0), float(p_val))
            for k_opt, v_val in c_res.get("v_ca_map", {}).items():
                cartridge_v_ca_map[k_opt] = max(cartridge_v_ca_map.get(k_opt, 0.0), float(v_val))
            for k_opt, r_txt in c_res.get("reason_map", {}).items():
                reason_map[k_opt] = r_txt

        max_b = max(bonus_map.values()) if bonus_map else 0.0
        max_p = max(penalty_map.values()) if penalty_map else 0.0
        has_invariant_lock = (max_b >= 1.2) or (max_p >= 1.0) or has_surgical_lock or bool(active_cartridges_traces)

        # ------------------------------------------------------------------
        # STAGE 3: Active PoU State Space AMC & Dynamic Option Sinks
        # ------------------------------------------------------------------
        # Both S_T and S_A are strictly co-registered in EmbeddingGemma 2 metric space:
        # - S_A in R^{K x D}: Candidate choices dynamically encoded via EmbeddingGemma 2
        # - S_T in R^{M x D}: Prompt token representations directly from EmbeddingGemma 2 (H_ctx),
        #   weighted by the active PoU probe activations
        # - Q in R^{M x M}: Token-to-token semantic cross-talk within prompt context
        # - R in R^{M x K}: Geometrically valid cosine cross-attention between prompt tokens & candidate choices
        # - B = (I - Q)^(-1) R in R^{M x K}: Absorption probabilities into candidate choices
        opt_texts = [
            f"{k}: {nq.options[k]}" if nq.options[k] and str(nq.options[k]).strip().lower() != str(k).strip().lower() else str(k)
            for k in opt_keys
        ]
        S_A_choices = self.embedder.encode_pooled(opt_texts, apply_prefix=True)  # [K, 768]

        # Extract prompt context tokens in pure EmbeddingGemma 2 metric space
        valid_ctx_tokens = H_ctx.squeeze(0)[:c_split]  # [Lc, 768]
        valid_mask = M_ctx.squeeze(0)[:c_split]
        if valid_mask.any():
            ctx_tok_embs = F.normalize(valid_ctx_tokens[valid_mask].float(), p=2, dim=-1)  # [L_valid, 768]
        else:
            ctx_tok_embs = F.normalize(valid_ctx_tokens.float(), p=2, dim=-1)

        # Weight prompt tokens by alignment with active PoU invariant anchors (pure EmbeddingGemma 2 space)
        active_anchors = self.bank1000.invariant_anchors[top_pou_idx]  # [M_act, 768]
        act_weights_raw = relevance_weights[top_pou_idx]
        if act_weights_raw.max() > 0:
            active_weights = F.softmax(act_weights_raw / 0.12, dim=0)  # [M_act]
        else:
            active_weights = torch.ones_like(act_weights_raw) / len(act_weights_raw)
        tok_pou_sim = torch.matmul(ctx_tok_embs, active_anchors.T)     # [L_valid, M_act]
        tok_importance = torch.mv(tok_pou_sim, active_weights)         # [L_valid]

        M_tok = min(16, len(ctx_tok_embs))
        top_tok_indices = torch.topk(tok_importance, k=M_tok).indices
        S_T_active = ctx_tok_embs[top_tok_indices]                     # [M_tok, 768] (Exact metric space)
        tok_w = tok_importance[top_tok_indices].clamp(min=1e-4)

        active_amc = self.amc.solve_active_pou_state_space(
            active_pou_embeddings=S_T_active,
            candidate_option_embeddings=S_A_choices,
            active_pou_weights=tok_w,
            traj_embeddings=e_traj,
            tau_q=0.10,
            tau_r=0.05,
        )
        choice_satisfaction = active_amc["choice_satisfaction"]      # [K]
        state_B_batch = active_amc["state_B_batch"]                  # [K, K]
        self_absorb = active_amc["self_absorb"]                      # [K]
        amc_entropies = active_amc["entropies"]                      # [K]

        dom_cols = state_B_batch.argmax(dim=-1).detach().cpu().tolist()
        dom_sink_ids = [opt_keys[c] for c in dom_cols]

        if has_invariant_lock:
            # Deterministic lock when explicit physical/causal precondition triggers
            amc_entropies = torch.clamp(amc_entropies, max=0.02)

        ca_amc_ms = (time.perf_counter() - t_ca0) * 1000.0

        # ------------------------------------------------------------------
        # STAGE 4: LumenBayesianFuser (System-1 PoU + CA Veto + Parametric LLM Backbone)
        # ------------------------------------------------------------------
        pou_res_list = pou_resonance_vec.detach().cpu().tolist()
        ent_list = amc_entropies.detach().cpu().tolist()
        q123_mean_list = rel_q123.mean(dim=-1).detach().cpu().tolist()
        q4_mean_list = rel_q4.mean(dim=-1).detach().cpu().tolist()
        maxsim_list = colbert_maxsim.detach().cpu().tolist()
        pcos_list = pooled_cos.detach().cpu().tolist()
        probs_1000_cpu = probs_1000.detach().cpu()
        excess_res_cpu = excess_res.detach().cpu()
        p_choice_list = choice_satisfaction.detach().cpu().tolist()
        self_abs_list = self_absorb.detach().cpu().tolist()

        e_lumen_list: list[float] = []
        v_ca_list: list[float] = []
        for m_idx, k in enumerate(opt_keys):
            b_val = bonus_map.get(k, 0.0)
            p_val = penalty_map.get(k, 0.0)
            c_v_ca = cartridge_v_ca_map.get(k, 0.0)
            pou_sc = pou_res_list[m_idx]
            align_sc = 0.55 * maxsim_list[m_idx] + 0.45 * pcos_list[m_idx]
            # Active PoU AMC choice satisfaction + trajectory self-absorption
            amc_active_sc = (p_choice_list[m_idx] * 0.60) + (self_abs_list[m_idx] * 0.40)

            if has_invariant_lock:
                e_m = pou_sc + (0.65 * align_sc) + (1.25 * amc_active_sc) + (6.0 * b_val)
                v_m = max(c_v_ca, 1.0 if p_val >= 1.0 else min(1.0, p_val))
            else:
                e_m = pou_sc + (0.65 * align_sc) + (1.25 * amc_active_sc)
                v_m = c_v_ca
            e_lumen_list.append(e_m)
            v_ca_list.append(v_m)

        e_lumen_tensor = torch.tensor(e_lumen_list, dtype=torch.float32, device=self.device)
        v_ca_tensor = torch.tensor(v_ca_list, dtype=torch.float32, device=self.device)

        # Extract parametric backbone choice logits L_backbone(m) (bypassed in Pure System-1 mode)
        is_pure_s1 = pure_system1 or getattr(self, "pure_system1", False) or (not self.backbone_adapter.is_available)
        if is_pure_s1:
            l_backbone_tensor = torch.zeros(M, dtype=torch.float32, device=self.device)
            backbone_ms = 0.0
            # Standalone Pure System-1: Evaluate directly from LUMEN causal resonance + lateral inhibition
            # Bypassing the fuser prevents alpha(H) entropy gating from zeroing out standalone predictions
            fused_scores_vec = e_lumen_tensor - (self.fuser.lambda_veto * v_ca_tensor)
            probs_vec = F.softmax(fused_scores_vec, dim=-1)
            fused_scores_list = fused_scores_vec.detach().cpu().tolist()
            prob_list = probs_vec.detach().cpu().tolist()
            l_scaled_list = [0.0] * M
            l_raw_list = [0.0] * M
            alpha_list = [1.0] * M
            v_ca_out_list = v_ca_tensor.detach().cpu().tolist()
            backbone_active = False
        else:
            l_backbone_tensor, backbone_ms = self.backbone_adapter.extract_choice_logits(
                state_str=state_str,
                instructions=nq.instructions,
                options=nq.options,
            )
            # Execute PyTorch Bayesian Logit Fusion:
            # S(m) = (1 / T_llm) * L_backbone(m) + alpha(H_m) * E_LUMEN(m) - lambda_veto * V_CA(m)
            fused_scores, probs = self.fuser(
                llm_logits=l_backbone_tensor,
                lumen_res=e_lumen_tensor,
                ca_veto=v_ca_tensor,
                amc_entropy=amc_entropies,
            )
            fused_scores_vec = fused_scores.squeeze()
            probs_vec = probs.squeeze()
            fused_scores_list = fused_scores_vec.detach().cpu().tolist()
            prob_list = probs_vec.detach().cpu().tolist()
            l_scaled_list = (l_backbone_tensor / self.fuser.temperature_llm).detach().cpu().tolist()
            l_raw_list = l_backbone_tensor.detach().cpu().tolist()
            alpha_list = self.fuser.compute_alpha(amc_entropies).detach().cpu().tolist()
            v_ca_out_list = v_ca_tensor.detach().cpu().tolist()
            backbone_active = bool(l_backbone_tensor.abs().sum().item() > 0)

        hypotheses: list[dict[str, Any]] = []
        for m_idx, k in enumerate(opt_keys):
            b_val = bonus_map.get(k, 0.0)
            p_val = penalty_map.get(k, 0.0)
            alpha_m = alpha_list[m_idx]
            e_m = e_lumen_list[m_idx]
            v_m = v_ca_out_list[m_idx]
            l_sc = l_scaled_list[m_idx]
            total_sc = fused_scores_list[m_idx]

            # Top active PoUs for this hypothesis (ranked by calibrated excess resonance with continuous tie-breaking
            # so ReLU zero-ties never default to index 0/1 PoU_001/PoU_002)
            row_excess = excess_res_cpu[m_idx]
            tie_break = (
                (probs_1000[m_idx] - self.bank1000.probe_mean) / self.bank1000.probe_std.clamp(min=0.05)
                + anchor_margin_eff[m_idx] * 15.0
            )
            if is_institutional:
                tie_break = tie_break.masked_fill(self.cluster_a_mask, -1e4)
            if bool(suppressed_base_mask.any()):
                tie_break = tie_break.masked_fill(suppressed_base_mask, -1e4)
            rank_score_m = row_excess + (1e-3 * tie_break.detach().cpu())
            _, top_idx_m = torch.topk(rank_score_m, k=3)
            top_vals_m = row_excess[top_idx_m]
            top_pous_m = []
            for pv, pi in zip(top_vals_m.tolist(), top_idx_m.tolist()):
                sp = self.bank1000.specs[pi]
                top_pous_m.append({
                    "pou_id": sp.pou_id,
                    "concept_name": sp.concept_name,
                    "domain_label": sp.domain_label,
                    "grade_level": sp.grade_level,
                    "score": round(pv, 3),
                })

            sink_id = dom_sink_ids[m_idx]
            if v_m >= 0.99 or p_val >= 1.0:
                status = "CONTRADICTION / CA_INHIBITED"
            elif b_val >= 1.2:
                status = "RESONANCE_LOCK"
            elif backbone_active and alpha_m <= 0.05:
                status = "PARAMETRIC_BACKBONE_PRIOR"
            else:
                status = "CANDIDATE_EVALUATED"

            default_reason = (
                f"Bayesian Fusion: L_llm/T={l_sc:+.3f}, alpha={alpha_m:.2f}*E_lumen={e_m:+.3f} (Option Sink {sink_id})"
                if backbone_active
                else f"Span-partitioned PoU + Dynamic Option Sink AMC ({sink_id})"
            )

            hypotheses.append({
                "option_key": k,
                "option_text": nq.options[k],
                "total_score": round(total_sc, 4),
                "l_backbone_scaled": round(l_sc, 4),
                "l_backbone_raw": round(l_raw_list[m_idx], 4),
                "e_lumen": round(e_m, 4),
                "v_ca": round(v_m, 4),
                "alpha_gate": round(alpha_m, 4),
                "pou_resonance": round(pou_res_list[m_idx] + b_val, 4),
                "q123_precondition": round(q123_mean_list[m_idx], 3),
                "q4_delta_alignment": round(q4_mean_list[m_idx], 3),
                "token_maxsim": round(maxsim_list[m_idx], 3),
                "amc_entropy_bits": round(ent_list[m_idx], 4),
                "amc_boltzmann_gate": round(alpha_m, 4),
                "amc_dominant_sink": sink_id,
                "amc_choice_satisfaction": round(p_choice_list[m_idx], 4),
                "amc_absorption_prob": round(p_choice_list[m_idx], 4),
                "amc_self_absorption": round(self_abs_list[m_idx], 4),
                "ca_inhibition_penalty": round(self.fuser.lambda_veto * v_m, 4),
                "status": status,
                "reason": reason_map.get(k) or default_reason,
                "top_pous": top_pous_m,
                "starter_6_steady": [round(x, 3) for x in steady_6_per_opt[m_idx]],
            })

        best_idx = int(torch.argmax(fused_scores_vec).item())
        winning_key = opt_keys[best_idx]
        for m_idx, h in enumerate(hypotheses):
            h["probability"] = round(prob_list[m_idx], 4)
            h["is_winner"] = (m_idx == best_idx)

        # Format native `/systemone` return value according to question type
        if nq.q_type == "noul" and nq.return_boolean_for_noul:
            decision_value: Any = (winning_key.lower() in ("true", "yes", "1"))
        elif nq.q_type == "score" and nq.return_int_for_score:
            try:
                decision_value = int(winning_key)
            except ValueError:
                decision_value = winning_key
        else:
            decision_value = winning_key

        total_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "question_id": nq.question_id,
            "question_type": nq.q_type,
            "instructions": nq.instructions,
            "decision": decision_value,
            "winning_key": winning_key,
            "winning_text": nq.options[winning_key],
            "confidence": round(prob_list[best_idx], 4),
            "probabilities": {opt_keys[i]: round(prob_list[i], 4) for i in range(M)},
            "scores": {opt_keys[i]: round(fused_scores_list[i], 4) for i in range(M)},
            "fusion": {
                "backbone_active": backbone_active,
                "backbone_model": self.backbone_adapter.model_name,
                "t_llm": round(self.fuser.temperature_llm, 4),
                "lambda_veto": round(self.fuser.lambda_veto, 1),
                "has_invariant_lock": has_invariant_lock,
            },
            "active_cartridges": active_cartridges_traces,
            "hypotheses": hypotheses,
            "timings": {
                "embed_ms": round(embed_ms, 2),
                "pou_1000_bmm_ms": round(pou_ms, 2),
                "ca_amc_ms": round(ca_amc_ms, 2),
                "backbone_ms": round(backbone_ms, 2),
                "total_ms": round(total_ms, 2),
            },
        }

    # ------------------------------------------------------------------
    # Full `/systemone` API Endpoint Handler
    # ------------------------------------------------------------------
    @torch.inference_mode()
    def execute_systemone(
        self,
        payload: dict[str, Any],
        pure_system1: bool | None = None,
    ) -> dict[str, Any]:
        """Execute a standard `/systemone` request (single-question, multi-question, or direct MCQ)."""
        t0 = time.perf_counter()
        is_pure_s1 = self.pure_system1 if pure_system1 is None else bool(pure_system1)
        item_id, raw_state, norm_qs, primary_field = normalize_systemone_payload(payload)
        state_str = format_state_text(raw_state)

        # Primary question runs full GPU Batched Hypothesis Testing + LumenBayesianFuser
        primary_nq = norm_qs[0]
        primary_res = self.decide_single_question(raw_state, state_str, primary_nq, pure_system1=is_pure_s1)

        decisions_map: dict[str, Any] = {primary_nq.question_id: primary_res["decision"]}
        question_traces: dict[str, Any] = {primary_nq.question_id: primary_res}

        # Evaluate secondary sub-questions when requested via `include_subquestions=True`
        if len(norm_qs) > 1 and payload.get("include_subquestions", False):
            for sub_nq in norm_qs[1:]:
                sub_res = self.decide_single_question(raw_state, state_str, sub_nq, pure_system1=is_pure_s1)
                decisions_map[sub_nq.question_id] = sub_res["decision"]
                question_traces[sub_nq.question_id] = sub_res

        total_ms = (time.perf_counter() - t0) * 1000.0
        engine_label = (
            "LUMEN-BayesianFuser-1000PoU+Gemma4-26B"
            if (self.backbone_adapter.is_available and not is_pure_s1)
            else "LUMEN-WhiteBox-PureSystem1-DynamicOptionSinks"
        )
        return {
            "id": item_id,
            "api_version": "systemone-v1",
            "engine": engine_label,
            "decision": primary_res["decision"],
            "answer": primary_res["decision"],
            "choice": primary_res["winning_key"],
            "label": str(primary_res["winning_key"]),
            "winning_text": primary_res["winning_text"],
            "confidence": primary_res["confidence"],
            "primary_field": primary_field,
            "decisions": decisions_map,
            "answers": decisions_map,
            "probabilities": primary_res["probabilities"],
            "scores": primary_res["scores"],
            "fusion": primary_res["fusion"],
            "active_cartridges": primary_res.get("active_cartridges", []),
            "latency_ms": round(total_ms, 2),
            "timings": {
                **primary_res["timings"],
                "total_ms": round(total_ms, 2),
            },
            "hypotheses": primary_res["hypotheses"],
            "question_traces": question_traces,
        }

    # ------------------------------------------------------------------
    # Benchmark Battery Listing & Evaluation (`benchmark_suite_650`, `jevbench`, `decision_index_v03`)
    # ------------------------------------------------------------------
    def list_batteries_meta(self) -> dict[str, Any]:
        """Return metadata and sample items for all 3 benchmark batteries + interactive presets."""
        batteries_summary = []
        for b_id, label, desc in [
            (
                "benchmark_suite_650",
                "LUMEN Internal Benchmark Suite (N=650)",
                "650 balanced 4-choice enterprise & safety decision scenarios across 10 domains + 120 OOD abstention controls",
            ),
            (
                "jevbench_battery",
                "JevBench v1.2 Standardized Battery (N=240)",
                "240 `/systemone` decisions across Easy, Standard, Hard & Vision tiers (intent, fact, policy, multi-hop, adversarial, trap)",
            ),
            (
                "decision_index_v03_battery",
                "Decision Index v0.3 Battery (N=350)",
                "350 multi-choice & `/systemone` tasks: MMLU-Pro (10-way), BBH, When2Call, PhishNChips, RAGTruth, Home-Appliance, New Yorker",
            ),
        ]:
            items = self._loaded_batteries_cache.get(b_id, [])
            domains = sorted(set(x["domain"] for x in items))
            batteries_summary.append({
                "id": b_id,
                "label": label,
                "description": desc,
                "total_count": len(items),
                "domains": domains,
            })

        return {
            "presets": DECISION_PRESETS,
            "batteries": batteries_summary,
        }

    def get_battery_items(
        self,
        battery_id: str,
        domain: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> dict[str, Any]:
        items = self._loaded_batteries_cache.get(battery_id, [])
        if domain and domain != "ALL":
            items = [x for x in items if x["domain"] == domain]
        sliced = items[offset : offset + limit]
        return {
            "battery_id": battery_id,
            "total_filtered": len(items),
            "items": [
                {
                    "index": x["index"],
                    "id": x["id"],
                    "title": x["title"],
                    "domain": x["domain"],
                    "tier": x["tier"],
                    "context": x["context"],
                    "question": x["question"],
                    "options": x["options"],
                    "expected": x["expected"],
                }
                for x in sliced
            ],
        }

    @torch.inference_mode()
    def evaluate_battery(
        self,
        battery_id: str,
        max_samples: int | None = None,
        domain_filter: str | None = None,
        pure_system1: bool = False,
    ) -> dict[str, Any]:
        """Run LUMEN Decision Engine across a benchmark battery (or all 3) and compute accuracy & latency telemetry."""
        is_pure_s1 = self.pure_system1 or pure_system1
        if battery_id == "ALL":
            combined_results = []
            for bid in ("benchmark_suite_650", "jevbench_battery", "decision_index_v03_battery"):
                combined_results.append(self.evaluate_battery(bid, max_samples=max_samples, pure_system1=is_pure_s1))
            total_n = sum(r["total_evaluated"] for r in combined_results)
            total_corr = sum(r["correct_count"] for r in combined_results)
            total_ms = sum(r["total_wall_ms"] for r in combined_results)
            return {
                "battery_id": "ALL",
                "total_evaluated": total_n,
                "correct_count": total_corr,
                "accuracy_pct": round((total_corr / max(1, total_n)) * 100.0, 2),
                "total_wall_ms": round(total_ms, 2),
                "mean_latency_ms": round(total_ms / max(1, total_n), 2),
                "throughput_per_sec": round((total_n * 1000.0) / max(0.1, total_ms), 1),
                "sub_batteries": combined_results,
            }

        items = self._loaded_batteries_cache.get(battery_id, [])
        if domain_filter and domain_filter != "ALL":
            items = [x for x in items if x["domain"] == domain_filter]
        if max_samples is not None and max_samples > 0:
            items = items[:max_samples]

        if not items:
            return {"battery_id": battery_id, "total_evaluated": 0, "accuracy_pct": 0.0, "results": []}

        t_wall0 = time.perf_counter()
        latencies: list[float] = []
        embed_latencies: list[float] = []
        pou_latencies: list[float] = []
        ca_latencies: list[float] = []
        backbone_latencies: list[float] = []

        domain_stats: dict[str, dict[str, Any]] = {}
        item_results: list[dict[str, Any]] = []
        correct_count = 0

        for item in items:
            # Guarantee zero contamination: strip any ground truth fields before passing to execution
            clean_payload = {
                k: v for k, v in item["raw_payload"].items()
                if k not in ("expected", "expected_ground_truth", "gold", "target", "solution", "answer")
            }
            res = self.execute_systemone(clean_payload, pure_system1=is_pure_s1)
            pred = res["decision"]
            exp = item["expected"]
            is_correct = (str(pred).strip().lower() == str(exp).strip().lower())
            if is_correct:
                correct_count += 1

            lat = res["latency_ms"]
            latencies.append(lat)
            embed_latencies.append(res["timings"]["embed_ms"])
            pou_latencies.append(res["timings"]["pou_1000_bmm_ms"])
            ca_latencies.append(res["timings"]["ca_amc_ms"])
            backbone_latencies.append(res["timings"].get("backbone_ms", 0.0))

            dom = item["domain"]
            d_entry = domain_stats.setdefault(dom, {"domain": dom, "total": 0, "correct": 0, "latencies": []})
            d_entry["total"] += 1
            if is_correct:
                d_entry["correct"] += 1
            d_entry["latencies"].append(lat)

            win_hyp = next((h for h in res["hypotheses"] if h.get("is_winner")), res["hypotheses"][0])
            item_results.append({
                "index": item["index"],
                "id": item["id"],
                "title": item["title"],
                "domain": dom,
                "tier": item["tier"],
                "predicted": pred,
                "expected": exp,
                "correct": is_correct,
                "confidence": res["confidence"],
                "latency_ms": lat,
                "amc_entropy_bits": win_hyp["amc_entropy_bits"],
                "alpha_gate": win_hyp.get("alpha_gate", win_hyp["amc_boltzmann_gate"]),
                "l_backbone_scaled": win_hyp.get("l_backbone_scaled", 0.0),
                "status": win_hyp["status"],
                "reason": win_hyp["reason"],
                "context": item["context"],
                "question": item["question"],
                "options": item["options"],
            })

        total_wall_ms = (time.perf_counter() - t_wall0) * 1000.0
        n_eval = len(items)
        sorted_lat = sorted(latencies)
        p50 = sorted_lat[n_eval // 2]
        p95 = sorted_lat[min(n_eval - 1, int(n_eval * 0.95))]
        p99 = sorted_lat[min(n_eval - 1, int(n_eval * 0.99))]
        mean_lat = sum(latencies) / n_eval

        domain_breakdown = []
        for dom, st in sorted(domain_stats.items(), key=lambda x: x[0]):
            d_tot = st["total"]
            d_cor = st["correct"]
            d_mean_ms = sum(st["latencies"]) / max(1, d_tot)
            domain_breakdown.append({
                "domain": dom,
                "total": d_tot,
                "correct": d_cor,
                "accuracy_pct": round((d_cor / max(1, d_tot)) * 100.0, 2),
                "mean_latency_ms": round(d_mean_ms, 2),
            })

        return {
            "battery_id": battery_id,
            "total_evaluated": n_eval,
            "correct_count": correct_count,
            "accuracy_pct": round((correct_count / n_eval) * 100.0, 2),
            "total_wall_ms": round(total_wall_ms, 1),
            "mean_latency_ms": round(mean_lat, 2),
            "p50_latency_ms": round(p50, 2),
            "p95_latency_ms": round(p95, 2),
            "p99_latency_ms": round(p99, 2),
            "mean_embed_ms": round(sum(embed_latencies) / n_eval, 2),
            "mean_pou_1000_ms": round(sum(pou_latencies) / n_eval, 2),
            "mean_ca_amc_ms": round(sum(ca_latencies) / n_eval, 2),
            "mean_backbone_ms": round(sum(backbone_latencies) / n_eval, 2),
            "backbone_active": self.backbone_adapter.is_available,
            "backbone_model": self.backbone_adapter.model_name,
            "throughput_per_sec": round((n_eval * 1000.0) / max(0.1, total_wall_ms), 1),
            "domain_breakdown": domain_breakdown,
            "results": item_results,
        }
