"""EmbeddingGemma 2 (BF16 / FP32) Unpooled + Pooled Extractor.

CRITICAL PRECISION GUARDRAIL (PRD Section 2):
EmbeddingGemma 2 must NEVER be executed in float16 (fp16), as its internal activation
range exceeds fp16 dynamic range and silently outputs NaN or corrupted vectors.
This module strictly enforces bfloat16 (bf16) and float32 (fp32) execution on RTX 5090,
and initializes ONLY the 270M parameter text backbone (`model.onnx`) unless multimodal
encoders are explicitly requested.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

# Ensure PyTorch's CUDA 12.8 DLL directory is registered before onnxruntime loads CUDAExecutionProvider
if os.name == "nt":
    _torch_lib = Path(torch.__file__).resolve().parent / "lib"
    if _torch_lib.is_dir():
        try:
            os.add_dll_directory(str(_torch_lib))
        except Exception:
            pass

import onnxruntime as ort
import tokenizers

logger = logging.getLogger("lumen.embedder")

try:
    from lumen.config import find_project_root, find_models_dir
    PROJECT_ROOT = find_project_root()
    DEFAULT_MODEL_DIR = find_models_dir(PROJECT_ROOT) / "embeddings" / "embeddinggemma-2-onnx"
except ImportError:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
    DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "embeddings" / "embeddinggemma-2-onnx"

# [SEMANTIC-ANCHOR] Instruction prefix required by EmbeddingGemma 2 so 768-D vectors
# land in classification/clustering geometry rather than generic retrieval geometry.
TASK_PREFIX = "task: classification | query: "


class EmbeddingOutput(NamedTuple):
    """Container for both unpooled token representations and pooled sentence vectors."""
    unpooled_hidden: torch.Tensor   # Shape: [B, L, 768] in BF16 or FP32
    attention_mask: torch.Tensor    # Shape: [B, L] (1 for valid tokens, 0 for pad)
    pooled_sentence: torch.Tensor   # Shape: [B, 768] L2-normalized in FP32


class EmbeddingGemmaExtractor:
    """High-throughput local extractor for EmbeddingGemma 2 (270M Text Backbone).

    Extracts:
    1. Unpooled last hidden states H in R^{B x L x 768} prior to pooling (for PoU Probes)
    2. L2-normalized pooled sentence vectors in R^{B x 768} (for 100-Landmark AMC projection)
    """

    def __init__(
        self,
        model_dir: str | Path | None = None,
        device: str = "cuda",
        precision: str = "bfloat16",
        max_seq_len: int = 128,
        task_prefix: str = TASK_PREFIX,
        enable_vision: bool = False,
        enable_audio: bool = False,
    ) -> None:
        # Enforce strict precision guardrail: NEVER allow float16
        if precision.lower() in ("fp16", "float16", "half"):
            raise ValueError(
                "CRITICAL GUARDRAIL VIOLATION: EmbeddingGemma 2 must NEVER be run in float16 (fp16). "
                "Use 'bfloat16' or 'float32' only."
            )

        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.precision = precision.lower()
        self.torch_dtype = (
            torch.bfloat16
            if (self.precision in ("bf16", "bfloat16") and self.device == "cuda")
            else torch.float32
        )
        self.max_seq_len = int(max_seq_len)
        self.task_prefix = task_prefix
        self.enable_vision = bool(enable_vision)
        self.enable_audio = bool(enable_audio)
        self.embedding_dim = 768

        resolved_dir = Path(model_dir) if model_dir else DEFAULT_MODEL_DIR
        if not resolved_dir.is_absolute():
            resolved_dir = PROJECT_ROOT / resolved_dir
        self.model_dir = resolved_dir

        model_onnx_path = self.model_dir / "model.onnx"
        tokenizer_json_path = self.model_dir / "tokenizer.json"

        if not model_onnx_path.is_file():
            raise FileNotFoundError(f"EmbeddingGemma 2 ONNX model not found at {model_onnx_path}")
        if not tokenizer_json_path.is_file():
            raise FileNotFoundError(f"EmbeddingGemma 2 tokenizer.json not found at {tokenizer_json_path}")

        # Load fast Rust tokenizer directly via `tokenizers`
        self.tokenizer = tokenizers.Tokenizer.from_file(str(tokenizer_json_path))
        self.tokenizer.enable_truncation(max_length=self.max_seq_len)
        self.tokenizer.enable_padding(pad_id=0, pad_token="<pad>")

        # Initialize ONNX Runtime session (strictly avoiding FP16 execution)
        sess_opts = ort.SessionOptions()
        sess_opts.log_severity_level = 3
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        available_providers = ort.get_available_providers()
        if self.device == "cuda" and "CUDAExecutionProvider" in available_providers:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        self.session = ort.InferenceSession(
            str(model_onnx_path),
            sess_options=sess_opts,
            providers=providers,
        )
        self.active_provider = self.session.get_providers()[0]

        # Pre-allocate empty multimodal feature arrays (omitting 170M vision & 300M audio encoders in text-only mode)
        self._empty_features = np.zeros((0, 512), dtype=np.float32)
        if self.device == "cuda":
            self._empty_features_gpu = torch.zeros((0, 512), dtype=torch.float32, device="cuda")
            self._iobinding = self.session.io_binding() if self.active_provider == "CUDAExecutionProvider" else None
        else:
            self._empty_features_gpu = None
            self._iobinding = None
        self._single_cache: dict[tuple[str, bool, bool], EmbeddingOutput] = {}

        self._warmup()

    def _warmup(self) -> None:
        """Warmup pass to initialize buffers and verify zero NaN activations."""
        out = self.extract(["Warmup sentence for EmbeddingGemma 2 white-box probe."])
        if torch.isnan(out.unpooled_hidden).any() or torch.isnan(out.pooled_sentence).any():
            raise RuntimeError("NaN detected during EmbeddingGemma 2 warmup!")

    def _format_texts(self, texts: list[str], apply_prefix: bool = True) -> list[str]:
        if not apply_prefix or not self.task_prefix:
            return [t.strip() for t in texts]
        return [
            t.strip() if t.strip().startswith("task:") else f"{self.task_prefix}{t.strip()}"
            for t in texts
        ]

    @torch.inference_mode()
    def extract(
        self,
        texts: list[str] | str,
        apply_prefix: bool = True,
        batch_size: int = 32,
        return_fp32_unpooled: bool = False,
    ) -> EmbeddingOutput:
        """Extract both unpooled token matrices H [B, L, 768] and pooled sentence vectors [B, 768].

        Args:
            texts: Single string or list of strings to encode.
            apply_prefix: Whether to prepend `"task: classification | query: "`.
            batch_size: Maximum batch size per ONNX pass.
            return_fp32_unpooled: If True, returns `unpooled_hidden` in `float32` (for FP32 PoU probe training);
                otherwise uses `self.torch_dtype` (`bfloat16` on CUDA).
        """
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            raise ValueError("texts list cannot be empty.")

        formatted = self._format_texts(texts, apply_prefix=apply_prefix)

        if len(formatted) == 1:
            cache_key = (formatted[0], bool(return_fp32_unpooled), self.device == "cuda")
            cached_out = self._single_cache.get(cache_key)
            if cached_out is not None:
                return cached_out

        if len(formatted) > batch_size:
            all_unpooled = []
            all_masks = []
            all_pooled = []
            max_len_seen = 0
            chunks = []
            for i in range(0, len(formatted), batch_size):
                chunk_out = self.extract(
                    formatted[i : i + batch_size],
                    apply_prefix=False,
                    batch_size=batch_size,
                    return_fp32_unpooled=return_fp32_unpooled,
                )
                chunks.append(chunk_out)
                max_len_seen = max(max_len_seen, chunk_out.unpooled_hidden.shape[1])

            for c in chunks:
                pad_len = max_len_seen - c.unpooled_hidden.shape[1]
                if pad_len > 0:
                    all_unpooled.append(F.pad(c.unpooled_hidden, (0, 0, 0, pad_len), value=0.0))
                    all_masks.append(F.pad(c.attention_mask, (0, pad_len), value=0))
                else:
                    all_unpooled.append(c.unpooled_hidden)
                    all_masks.append(c.attention_mask)
                all_pooled.append(c.pooled_sentence)

            return EmbeddingOutput(
                unpooled_hidden=torch.cat(all_unpooled, dim=0),
                attention_mask=torch.cat(all_masks, dim=0),
                pooled_sentence=torch.cat(all_pooled, dim=0),
            )

        encodings = self.tokenizer.encode_batch(formatted)
        input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
        B_size, L_size = input_ids.shape

        target_unpooled_dtype = torch.float32 if return_fp32_unpooled else self.torch_dtype
        if target_unpooled_dtype == torch.float16:
            target_unpooled_dtype = torch.bfloat16

        if self._iobinding is not None and self.device == "cuda":
            ids_gpu = torch.from_numpy(input_ids).to(device="cuda", dtype=torch.int64)
            mask_gpu = torch.from_numpy(attention_mask).to(device="cuda", dtype=torch.int64)
            last_hidden_gpu = torch.empty((B_size, L_size, self.embedding_dim), dtype=torch.float32, device="cuda")
            sentence_emb_gpu = torch.empty((B_size, self.embedding_dim), dtype=torch.float32, device="cuda")

            io = self._iobinding
            io.bind_input("input_ids", "cuda", 0, "int64", [B_size, L_size], ids_gpu.data_ptr())
            io.bind_input("attention_mask", "cuda", 0, "int64", [B_size, L_size], mask_gpu.data_ptr())
            io.bind_input("image_features", "cuda", 0, "float32", [0, 512], self._empty_features_gpu.data_ptr())
            io.bind_input("video_features", "cuda", 0, "float32", [0, 512], self._empty_features_gpu.data_ptr())
            io.bind_input("audio_features", "cuda", 0, "float32", [0, 512], self._empty_features_gpu.data_ptr())
            io.bind_output("last_hidden_state", "cuda", 0, "float32", [B_size, L_size, self.embedding_dim], last_hidden_gpu.data_ptr())
            io.bind_output("sentence_embedding", "cuda", 0, "float32", [B_size, self.embedding_dim], sentence_emb_gpu.data_ptr())

            self.session.run_with_iobinding(io)

            if torch.isnan(last_hidden_gpu).any() or torch.isnan(sentence_emb_gpu).any():
                raise RuntimeError("CRITICAL: NaN activation detected in EmbeddingGemma 2 output!")

            mask_tensor = mask_gpu.to(dtype=torch.bool)
            unpooled_tensor = last_hidden_gpu.to(dtype=target_unpooled_dtype) * mask_tensor.unsqueeze(-1).to(target_unpooled_dtype)
            pooled_tensor = F.normalize(sentence_emb_gpu, p=2, dim=-1)

            out_obj = EmbeddingOutput(
                unpooled_hidden=unpooled_tensor,
                attention_mask=mask_tensor,
                pooled_sentence=pooled_tensor,
            )
            if len(formatted) == 1:
                if len(self._single_cache) > 512:
                    self._single_cache.clear()
                self._single_cache[(formatted[0], bool(return_fp32_unpooled), self.device == "cuda")] = out_obj
            return out_obj

        ort_inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "image_features": self._empty_features,
            "video_features": self._empty_features,
            "audio_features": self._empty_features,
        }

        last_hidden_np, sentence_emb_np = self.session.run(None, ort_inputs)

        # Guardrail check: zero NaNs allowed
        if np.isnan(last_hidden_np).any() or np.isnan(sentence_emb_np).any():
            raise RuntimeError("CRITICAL: NaN activation detected in EmbeddingGemma 2 output!")

        unpooled_tensor = torch.from_numpy(last_hidden_np).to(
            device=self.device, dtype=target_unpooled_dtype
        )
        mask_tensor = torch.from_numpy(attention_mask).to(
            device=self.device, dtype=torch.bool
        )
        # Mask out padded positions in unpooled_hidden cleanly
        unpooled_tensor = unpooled_tensor * mask_tensor.unsqueeze(-1).to(unpooled_tensor.dtype)

        pooled_tensor = torch.from_numpy(sentence_emb_np).to(
            device=self.device, dtype=torch.float32
        )
        pooled_tensor = F.normalize(pooled_tensor, p=2, dim=-1)

        return EmbeddingOutput(
            unpooled_hidden=unpooled_tensor,
            attention_mask=mask_tensor,
            pooled_sentence=pooled_tensor,
        )

    @torch.inference_mode()
    def encode_pooled(self, texts: list[str] | str, apply_prefix: bool = True) -> torch.Tensor:
        """Convenience method returning only the L2-normalized [B, 768] pooled vectors in FP32."""
        return self.extract(texts, apply_prefix=apply_prefix).pooled_sentence

    @torch.inference_mode()
    def encode_trajectory_unpooled(
        self,
        steps: list[str],
        apply_prefix: bool = True,
        return_fp32: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a multi-step causal trajectory into a single concatenated unpooled token matrix [1, L, 768]
        or joined step narrative so that relational cross-attention queries (q1..q4) can attend across
        Initial Boundary State (step 1), Agent/Instrument Properties (step 2), Force/Action (step 3),
        and Resulting State Delta (step 4).
        """
        joined = " ".join(s.strip() for s in steps if s.strip())
        out = self.extract([joined], apply_prefix=apply_prefix, return_fp32_unpooled=return_fp32)
        return out.unpooled_hidden, out.attention_mask
