"""Backbone-Agnostic Adapter and Telemetry for Parametric Models.

Provides adapters for extracting last-token choice logits from host models
(HuggingFace PreTrainedModel, llama.cpp GGUF, Gemma4DualEngine).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

try:
    from lumen.config import find_project_root, find_models_dir
    PROJECT_ROOT = find_project_root()
    DEFAULT_CALIBRATION_JSON = (
        find_models_dir(PROJECT_ROOT)
        / "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL"
        / "model-calibration.json"
    )
except ImportError:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
    DEFAULT_CALIBRATION_JSON = (
        PROJECT_ROOT
        / "models"
        / "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL"
        / "model-calibration.json"
    )

CANONICAL_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


@dataclass
class FusionTelemetry:
    """Detailed per-decision telemetry from Bayesian logit fusion."""
    fused_scores: torch.Tensor          # [M] S(m)
    probabilities: torch.Tensor         # [M] softmax(S(m))
    l_backbone_scaled: torch.Tensor     # [M] (1 / T_llm) * L_backbone(m)
    l_backbone_raw: torch.Tensor        # [M] raw centered choice logits
    e_lumen: torch.Tensor               # [M] E_LUMEN(m)
    v_ca: torch.Tensor                  # [M] V_CA(m) in [0, 1]
    h_amc: torch.Tensor                 # [M] AMC Shannon entropy H_m
    alpha_gate: torch.Tensor            # [M] alpha(H_m) in [0, 1]
    backbone_ms: float
    backbone_active: bool
    t_llm: float
    lambda_veto: float


class ParametricBackboneAdapter:
    """Backbone-agnostic adapter extracting last-token choice logits as a PyTorch CUDA tensor.

    Supports:
    1. Native HuggingFace PyTorch `PreTrainedModel` (`AutoModelForCausalLM`) + `PreTrainedTokenizer`
    2. `Gemma4DualEngine` (`gemma-4-26B-A4B-it-qat-UD-Q4_K_XL`), wrapping last-token logits
       directly into a PyTorch `torch.Tensor` on `cuda` with zero token generation.
    """

    def __init__(
        self,
        backbone: Any = None,
        tokenizer: Any = None,
        device: str = "cuda",
        calibration_path: Path | None = None,
    ) -> None:
        self.backbone = backbone
        self.tokenizer = tokenizer
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.calibration_path: Path = calibration_path or DEFAULT_CALIBRATION_JSON
        self.t_llm, self.w_lumen = self._load_calibration_params(self.calibration_path)
        self._token_id_cache: dict[str, tuple[int, int]] = {}

    @staticmethod
    def _load_calibration_params(path: Path) -> tuple[float, float]:
        t_val = 4.1451
        w_val = 2.0
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                t_raw = (
                    data.get("temperature_llm")
                    or data.get("temperature")
                    or data.get("metadata", {}).get("empirical_T")
                )
                if t_raw is not None:
                    t_val = float(t_raw)
                if data.get("w_lumen") is not None:
                    w_val = float(data["w_lumen"])
            except Exception:
                pass
        return t_val, w_val

    @staticmethod
    def _load_calibrated_temperature(path: Path) -> float:
        return ParametricBackboneAdapter._load_calibration_params(path)[0]

    @property
    def is_available(self) -> bool:
        if self.backbone is None:
            return False
        # Gemma4DualEngine wrapper
        if hasattr(self.backbone, "llm"):
            return self.backbone.llm is not None
        # Direct Llama instance or PyTorch nn.Module
        return True

    @property
    def model_name(self) -> str:
        if not self.is_available:
            return "None (System-1 White-Box Only)"
        if hasattr(self.backbone, "model_path"):
            return Path(self.backbone.model_path).name
        if hasattr(self.backbone, "config") and hasattr(self.backbone.config, "_name_or_path"):
            return str(self.backbone.config._name_or_path)
        return type(self.backbone).__name__

    def build_choice_prompt(
        self,
        state_str: str,
        instructions: str,
        options: dict[str, str],
    ) -> tuple[str, list[str], list[str]]:
        """Build a canonical single-token choice prompt mapping arbitrary option keys
        to uppercase choice letters `A, B, C, ...`.
        """
        opt_keys = list(options.keys())
        num_opts = len(opt_keys)
        canon_letters = [
            CANONICAL_LETTERS[i] if i < len(CANONICAL_LETTERS) else str(i)
            for i in range(num_opts)
        ]

        opt_lines: list[str] = []
        for c_let, k in zip(canon_letters, opt_keys):
            desc = str(options[k]).strip()
            if desc and desc.lower() != str(k).lower():
                opt_lines.append(f"{c_let}. [{k}] {desc}")
            else:
                opt_lines.append(f"{c_let}. {k}")
        rendered_opts = "\n".join(opt_lines)
        letter_list = ", ".join(canon_letters[:min(8, num_opts)])

        prompt = (
            f"<|turn>user\n"
            f"You are an expert classification, reasoning, and diagnostic decision engine.\n"
            f"- Identify the true primary intent, root cause, or factual answer based strictly on the provided context and rules.\n"
            f"- Base your answer strictly on the facts provided in the context.\n\n"
            f"Context:\n{state_str}\n\n"
            f"Question:\n{instructions}\n\n"
            f"Options:\n{rendered_opts}\n\n"
            f"Which option is correct? Reply with ONLY the letter ({letter_list}) of the correct option.<turn|>\n"
            f"<|turn>model\n"
            f"<|channel>thought\n<channel|>"
        )
        return prompt, opt_keys, canon_letters

    def _get_letter_token_pair(self, llm_or_tok: Any, letter: str, is_hf: bool) -> tuple[int, int]:
        cache_key = f"{'hf' if is_hf else 'gguf'}:{letter}"
        if cache_key in self._token_id_cache:
            return self._token_id_cache[cache_key]

        if is_hf:
            t_sp = int(llm_or_tok.encode(f" {letter}", add_special_tokens=False)[0])
            t_no = int(llm_or_tok.encode(letter, add_special_tokens=False)[0])
        else:
            t_sp = int(llm_or_tok.tokenize(f" {letter}".encode("utf-8"), add_bos=False)[0])
            t_no = int(llm_or_tok.tokenize(letter.encode("utf-8"), add_bos=False)[0])

        self._token_id_cache[cache_key] = (t_sp, t_no)
        return t_sp, t_no

    @torch.inference_mode()
    def extract_choice_logits(
        self,
        state_str: str,
        instructions: str,
        options: dict[str, str],
    ) -> tuple[torch.Tensor, float]:
        """Run a single forward pass on the parametric backbone and return `[M]` choice logits as a PyTorch tensor."""
        M = len(options)
        if not self.is_available or M == 0:
            return torch.zeros(M, dtype=torch.float32, device=self.device), 0.0

        t0 = time.perf_counter()
        prompt, _, canon_letters = self.build_choice_prompt(state_str, instructions, options)

        # Case 1: Native PyTorch HuggingFace PreTrainedModel (`nn.Module`)
        if isinstance(self.backbone, nn.Module) and self.tokenizer is not None:
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096).to(self.device)
            outputs = self.backbone(**inputs, use_cache=False)
            vocab_logits = outputs.logits[0, -1, :].to(dtype=torch.float32)  # [V] on CUDA

            choice_logits = []
            for c_let in canon_letters:
                t_sp, t_no = self._get_letter_token_pair(self.tokenizer, c_let, is_hf=True)
                pair_tensor = torch.stack([vocab_logits[t_sp], vocab_logits[t_no]])
                choice_logits.append(torch.logsumexp(pair_tensor, dim=0))

            raw_vec = torch.stack(choice_logits)  # [M]
            centered_vec = raw_vec - raw_vec.mean()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return centered_vec, elapsed_ms

        # Case 2: Gemma4DualEngine / llama.cpp CUDA Engine -> PyTorch CUDA Tensor
        llm = self.backbone.llm if hasattr(self.backbone, "llm") else self.backbone
        lock = getattr(self.backbone, "_lock", None)

        def _eval_gguf() -> torch.Tensor:
            llm.reset()
            llm._ctx.kv_cache_clear()
            tokens = llm.tokenize(prompt.encode("utf-8"), add_bos=True, special=True)
            max_toks = getattr(self.backbone, "n_ctx", 4096) - 64
            if len(tokens) > max_toks:
                half = max_toks // 2
                tokens = tokens[:half] + tokens[-half:]
            llm.eval(tokens)

            logits_ptr = llm._ctx.get_logits()
            last_logits_np = np.ctypeslib.as_array(logits_ptr, shape=(llm._n_vocab,))

            # Gather the (space, no-space) token pairs into a compact PyTorch tensor on CUDA
            pair_indices: list[list[int]] = []
            for c_let in canon_letters:
                t_sp, t_no = self._get_letter_token_pair(llm, c_let, is_hf=False)
                pair_indices.append([t_sp, t_no])

            flat_idx = [idx for pair in pair_indices for idx in pair]
            gathered_np = last_logits_np[flat_idx].astype(np.float32, copy=True)
            pair_logits_pt = torch.from_numpy(gathered_np).to(self.device).view(M, 2)  # [M, 2]
            raw_vec = torch.logsumexp(pair_logits_pt, dim=-1)                           # [M]
            return raw_vec - raw_vec.mean()

        if lock is not None:
            with lock:
                centered_vec = _eval_gguf()
        else:
            centered_vec = _eval_gguf()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return centered_vec, elapsed_ms
