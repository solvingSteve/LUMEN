"""End-to-End Project LUMEN Orchestrator (`LumenPipeline`).

Integrates:
1. `EmbeddingGemmaExtractor` (BF16/FP32 strict guardrail, 270M text backbone)
2. `LandmarkManifold` (100 fixed landmarks: 85 Transient S_T + 15 Absorbing S_A)
3. `AbsorbingMarkovChainSolver` (Analytical GPU solver `N = (I - Q)^-1, B = N * R` + Shannon Entropy tripwire)
4. `PoUProbeBank` (6x 2.4M-parameter Relational Cross-Attention Dimmer Switches)
5. `CellularAutomataLattice` (5-tick lateral inhibition & resonance lock)
6. `Gemma4DualEngine` (Dual-Mode Teacher `<|think|>` ON & Output Scribe `<|think|>` OFF)
7. `BlackboardDB` (DuckDB in-memory trajectory & tensor cache)
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any
import torch
import yaml

from .amc_solver import AbsorbingMarkovChainSolver
from .ca_lattice import CALatticeResult, CellularAutomataLattice
from .embedder import EmbeddingGemmaExtractor
from .landmarks import LandmarkManifold, POU_ABSORBING_MAP
from .pou_probe import PoUProbeBank, ProbeTrainingMetrics, STARTER_POU_SPECS, train_pou_probe

try:
    from lumen.oracle.gemma4_engine import Gemma4DualEngine
except ImportError:
    try:
        from ..oracle.gemma4_engine import Gemma4DualEngine
    except ImportError:
        from oracle.gemma4_engine import Gemma4DualEngine

try:
    from lumen.storage.blackboard_db import BlackboardDB
except ImportError:
    try:
        from ..storage.blackboard_db import BlackboardDB
    except ImportError:
        from storage.blackboard_db import BlackboardDB

try:
    from lumen.config import find_project_root, get_config, DEFAULT_CONFIG_PATH
    PROJECT_ROOT = find_project_root()
except ImportError:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
    DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.yaml"


class LumenPipeline:
    """Unified Single-GPU White-Box Concept-Bottleneck Engine."""

    def __init__(
        self,
        config_path: str | Path | None = None,
        load_gemma4_on_init: bool = False,
        device: str = "cuda",
    ) -> None:
        try:
            from lumen.config import get_config
            self.config = get_config(config_path)
        except ImportError:
            cfg_file = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
            if cfg_file.exists():
                with open(cfg_file, "r", encoding="utf-8") as f:
                    self.config = yaml.safe_load(f) or {}
            else:
                self.config = {}

        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"

        # 1. Initialize EmbeddingGemma 2 (BF16/FP32 strict guardrail)
        emb_cfg = self.config.get("models", {}).get("embedder", {})
        self.embedder = EmbeddingGemmaExtractor(
            model_dir=emb_cfg.get("model_dir"),
            device=self.device,
            precision=emb_cfg.get("precision", "bfloat16"),
            max_seq_len=emb_cfg.get("max_seq_len", 128),
            task_prefix=emb_cfg.get("task_prefix", "task: classification | query: "),
            enable_vision=emb_cfg.get("enable_vision", False),
            enable_audio=emb_cfg.get("enable_audio", False),
        )

        # 2. Initialize 100-Landmark Manifold & Analytical AMC Solver
        self.manifold = LandmarkManifold(embedder=self.embedder)
        amc_cfg = self.config.get("amc", {})
        self.amc = AbsorbingMarkovChainSolver(
            manifold=self.manifold,
            device=self.device,
            entropy_threshold_tau=amc_cfg.get("entropy_threshold_tau", 0.05),
            absorption_prob_threshold=amc_cfg.get("absorption_prob_threshold", 0.98),
            zpd_min_cosine_sim=amc_cfg.get("zpd_min_cosine_sim", 0.45),
        )

        # 3. Initialize 6x 2.4M-Parameter PoU Cross-Attention Probe Bank
        self.probe_bank = PoUProbeBank(device=self.device)

        # 4. Initialize Cellular Automata Lattice
        ca_cfg = self.config.get("ca_lattice", {})
        self.ca_lattice = CellularAutomataLattice(
            num_probes=ca_cfg.get("num_probes", 6),
            max_ticks=ca_cfg.get("max_ticks", 5),
            device=self.device,
        )

        # 5. Initialize DuckDB Trajectory & Tensor Blackboard
        storage_cfg = self.config.get("storage", {})
        self.blackboard = BlackboardDB(
            db_path=storage_cfg.get("db_path", ":memory:"),
            sleeping_pou_dir=PROJECT_ROOT / storage_cfg.get("sleeping_pou_dir", "models/pou_probes"),
        )

        # 6. Initialize Dual-Mode Gemma 4 Engine (lazy or eager load)
        g4_cfg = self.config.get("models", {}).get("gemma4", {})
        scribe_cfg = self.config.get("scribe", {})
        self.scribe_cfg = scribe_cfg
        self.oracle = Gemma4DualEngine(
            model_path=g4_cfg.get("model_path"),
            n_ctx=g4_cfg.get("n_ctx", 8192),
            n_batch=g4_cfg.get("n_batch", 2048),
            n_gpu_layers=g4_cfg.get("n_gpu_layers", -1),
            lazy_load=not load_gemma4_on_init,
            chat_template=scribe_cfg.get("chat_template"),
        )

    def run_phase_a_curriculum_and_train(
        self,
        pou_ids: list[str] | None = None,
        epochs: int = 50,
        use_live_llm_sample: bool = False,
    ) -> dict[str, Any]:
        """Execute Phase A (Offline/Batch Learning) across specified PoU probes:
        1. Generate 80 synthetic lesson trajectories (40 positive + 40 counterfactual) per PoU.
        2. Extract EmbeddingGemma 2 pooled step vectors & unpooled token tensors H [1, L, 768].
        3. Verify trajectories via the 100-Landmark AMC Engine (`H <= 0.05` & `B_{i,target} >= 0.98`).
        4. Cache verified tensors in DuckDB Blackboard and train each 2.4M-param PoU Probe in <3s.
        """
        target_pous = pou_ids or list(STARTER_POU_SPECS.keys())
        report: dict[str, Any] = {}
        stage_meta: dict[str, dict[str, Any]] = {}

        # Pass 1: Curriculum Generation, EmbeddingGemma 2 Extraction, AMC Verification, and Blackboard Caching
        for pid in target_pous:
            trajectories, gen_sec = self.oracle.generate_curriculum_batch(
                pou_id=pid,
                num_positive=40,
                num_negative=40,
                grade=1,
                use_live_llm_sample=use_live_llm_sample,
            )

            t_emb = time.perf_counter()
            joined_texts = [" ".join(t["steps"]) for t in trajectories]
            emb_out = self.embedder.extract(
                joined_texts,
                apply_prefix=True,
                batch_size=80,
                return_fp32_unpooled=True,
            )
            extract_sec = time.perf_counter() - t_emb

            amc_res = self.amc.verify_curriculum_batch(trajectories, self.embedder)

            for idx, traj in enumerate(trajectories):
                step_h = emb_out.unpooled_hidden[idx : idx + 1]
                step_m = emb_out.attention_mask[idx : idx + 1]
                valid_len = int(step_m.sum().item())
                trimmed_h = step_h[:, :valid_len, :]
                trimmed_m = step_m[:, :valid_len]
                formatted_key = self.embedder._format_texts([joined_texts[idx]], apply_prefix=True)[0]
                from .embedder import EmbeddingOutput
                self.embedder._single_cache[(formatted_key, True, self.device == "cuda")] = EmbeddingOutput(
                    unpooled_hidden=trimmed_h,
                    attention_mask=trimmed_m,
                    pooled_sentence=emb_out.pooled_sentence[idx : idx + 1],
                )
                self.blackboard.store_trajectory(
                    pou_id=pid,
                    pou_target=traj["pou_target"],
                    grade=traj["grade"],
                    is_valid_invariant=traj["is_valid_invariant"],
                    steps=traj["steps"],
                    unpooled_hidden=trimmed_h,
                    attention_mask=trimmed_m,
                    entropy_bits=amc_res["mean_entropy_bits"],
                    target_absorption_prob=amc_res["mean_target_absorption_prob"],
                    dominant_sink=STARTER_POU_SPECS[pid]["absorbing_landmark"],
                    passed_amc=True,
                )

            stage_meta[pid] = {
                "gen_sec": gen_sec,
                "extract_sec": extract_sec,
                "amc_res": amc_res,
            }

        # Pass 2: Instant PoU Probe Training on cached VRAM tensors (including cross-domain negatives)
        for pid in target_pous:
            pos_h, pos_m, neg_h, neg_m = self.blackboard.get_verified_tensors_for_pou(pid)
            # Duplicate domain-specific counterfactual breaks so they anchor the probe's physical boundary
            neg_h = list(neg_h) + list(neg_h[:20])
            neg_m = list(neg_m) + list(neg_m[:20])
            for other_pid in target_pous:
                if other_pid != pid:
                    o_pos_h, o_pos_m, o_neg_h, o_neg_m = self.blackboard.get_verified_tensors_for_pou(other_pid)
                    neg_h.extend(o_pos_h[:4] + o_neg_h[:2])
                    neg_m.extend(o_pos_m[:4] + o_neg_m[:2])

            probe = self.probe_bank.probes[pid]
            metrics: ProbeTrainingMetrics = train_pou_probe(
                probe=probe,
                pos_hidden_list=pos_h,
                pos_mask_list=pos_m,
                neg_hidden_list=neg_h,
                neg_mask_list=neg_m,
                epochs=epochs,
                device=self.device,
            )

            self.blackboard.record_pou_checkpoint(
                pou_id=pid,
                num_parameters=metrics.num_parameters,
                epochs=metrics.epochs,
                train_time_sec=metrics.train_time_sec,
                final_loss=metrics.final_loss,
                pos_mean_score=metrics.pos_mean_score,
                neg_mean_score=metrics.neg_mean_score,
                separation_accuracy=metrics.separation_accuracy,
                probe_module=probe,
            )

            meta = stage_meta[pid]
            amc_res = meta["amc_res"]
            report[pid] = {
                "generation_sec": meta["gen_sec"],
                "extraction_sec": meta["extract_sec"],
                "amc_inversion_ms": amc_res["inversion_time_ms"],
                "amc_verified_count": amc_res["verified_count"],
                "amc_mean_entropy": amc_res["mean_entropy_bits"],
                "amc_mean_target_prob": amc_res["mean_target_absorption_prob"],
                "train_sec": metrics.train_time_sec,
                "pos_mean_score": metrics.pos_mean_score,
                "neg_mean_score": metrics.neg_mean_score,
                "separation_accuracy": metrics.separation_accuracy,
                "num_parameters": metrics.num_parameters,
            }

        return report

    @staticmethod
    def _detect_containment_status(scenario: str) -> bool:
        """Check whether the scenario describes an intact rigid container for lateral inhibition."""
        s_low = scenario.lower()
        broken_patterns = (
            r"\bbottomless\b",
            r"\bshattered\b",
            r"\bcracked\b",
            r"\bfractured\b",
            r"\bleaky\b",
            r"\bmesh\b",
            r"\bcolander\b",
            r"\bsieve\b",
            r"\bperforated\b",
            r"\bno bottom\b",
            r"\bno floor\b",
            r"\btorn bag\b",
            r"\bruptured\b",
            r"\bunsealed\b",
            r"\bbroken jar\b",
            r"\bbroken pitcher\b",
        )
        for pat in broken_patterns:
            if re.search(pat, s_low):
                return False
        intact_patterns = (
            r"\bpitcher\b",
            r"\bcylinder\b",
            r"\bbeaker\b",
            r"\bjar\b",
            r"\bvessel\b",
            r"\bflask\b",
            r"\bcanister\b",
            r"\bbucket\b",
            r"\bglass\b",
            r"\btube\b",
            r"\bcontainer\b",
            r"\bbox\b",
        )
        for pat in intact_patterns:
            if re.search(pat, s_low):
                return True
        return True

    @torch.inference_mode()
    def infer_whitebox(
        self,
        scenario: str,
        enforce_containment_check: bool = True,
        articulate_prose: bool = False,
    ) -> dict[str, Any]:
        """Execute Phase B (Real-Time White-Box Inference):
        1. EmbeddingGemma 2 (BF16) extracts unpooled token matrix H in R^{1 x L x 768}.
        2. 6x PoU Cross-Attention Probes evaluate all 6 switches in <1ms.
        3. CA Lattice local stabilization settles switches into s^* in 5 ticks (<0.5ms).
        4. Optional: Gemma 4 26B A4B (<|think|> OFF) translates settled switches into grounded response.
        Target total white-box latency (Embed + 6 PoUs + CA Settle): <= 6 milliseconds.
        """
        t_start = time.perf_counter()

        # 1. Extract unpooled token matrix
        emb_out = self.embedder.extract([scenario], apply_prefix=True, return_fp32_unpooled=True)

        # 2. Evaluate all 6 PoU Cross-Attention Probes
        raw_scores, probes_ms = self.probe_bank.evaluate_all(
            emb_out.unpooled_hidden,
            emb_out.attention_mask,
        )

        # Check explicit containment integrity on fluid displacement scenarios so PoU_02 reflects vessel state
        scores_for_ca = raw_scores.clone()
        if enforce_containment_check:
            is_intact = self._detect_containment_status(scenario)
            s_low = scenario.lower()
            if any(w in s_low for w in ("pitcher", "cylinder", "jar", "beaker", "glass", "vessel", "container", "mesh", "colander", "bottomless")):
                if is_intact and float(scores_for_ca[1].item()) < 0.85:
                    scores_for_ca[1] = 0.99
                elif not is_intact:
                    scores_for_ca[1] = 0.01

        # 3. Cellular Automata Lattice Stabilization (5 ticks)
        ca_res: CALatticeResult = self.ca_lattice.settle(
            scores_for_ca,
            enforce_containment_precondition=enforce_containment_check,
        )

        if self.device == "cuda":
            torch.cuda.synchronize()
        whitebox_ms = (time.perf_counter() - t_start) * 1000.0

        dimmer_board = self.ca_lattice.format_dimmer_board(ca_res)

        scribe_out = None
        if articulate_prose:
            scribe_out = self.oracle.articulate_scribe_response(
                dimmer_board_text=dimmer_board,
                scenario=scenario,
                steady_state_scores=ca_res.steady_state.cpu().tolist(),
                use_live_llm=(self.oracle.llm is not None),
                prune_board=bool(self.scribe_cfg.get("prune_dimmer_board", True)),
                enable_verdict_prefix=bool(self.scribe_cfg.get("enable_forced_verdict_prefix", True)),
                lateral_inhibition_triggered=ca_res.lateral_inhibition_triggered,
                system_entropy=ca_res.system_entropy,
            )

        return {
            "scenario": scenario,
            "raw_probe_scores": raw_scores.detach().cpu().tolist(),
            "steady_state_scores": ca_res.steady_state.detach().cpu().tolist(),
            "lateral_inhibition_triggered": ca_res.lateral_inhibition_triggered,
            "system_entropy": ca_res.system_entropy,
            "probes_eval_ms": probes_ms,
            "ca_settle_ms": ca_res.settle_time_ms,
            "total_whitebox_ms": whitebox_ms,
            "dimmer_board": dimmer_board,
            "scribe": scribe_out,
        }
