"""Project LUMEN Configuration & Environment Setup.

Provides centralized path resolution, configuration loading from `settings.yaml`,
and default fallback settings for running Project LUMEN as an upstream library.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import yaml


def find_project_root() -> Path:
    """Resolve the Project LUMEN root directory across editable installs or git repos."""
    # 1. Explicit environment variable
    if "LUMEN_PROJECT_ROOT" in os.environ:
        p = Path(os.environ["LUMEN_PROJECT_ROOT"]).resolve()
        if p.exists():
            return p

    # 2. Traverse up from this file (src/lumen/config.py -> src/lumen -> src -> root)
    current = Path(__file__).resolve().parent
    for _ in range(4):
        if (current / "pyproject.toml").exists() or (current / "config" / "settings.yaml").exists():
            return current
        if current.parent == current:
            break
        current = current.parent

    # 3. Fallback to current working directory or package parent
    cwd = Path.cwd().resolve()
    if (cwd / "config" / "settings.yaml").exists() or (cwd / "pyproject.toml").exists():
        return cwd

    return Path(__file__).resolve().parent.parent.parent


def find_models_dir(root: Path | None = None) -> Path:
    """Resolve the shared models directory (e.g., symlink or /shared/models/)."""
    if "LUMEN_MODELS_DIR" in os.environ:
        p = Path(os.environ["LUMEN_MODELS_DIR"]).resolve()
        if p.exists():
            return p

    base = root or find_project_root()
    repo_models = base / "models"
    if repo_models.exists():
        return repo_models

    # Shared default fallback
    shared_models = Path("/shared/models")
    if shared_models.exists():
        return shared_models

    return repo_models


PROJECT_ROOT = find_project_root()
MODELS_DIR = find_models_dir(PROJECT_ROOT)
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.yaml"

DEFAULT_SETTINGS: dict[str, Any] = {
    "project": {
        "name": "Project LUMEN",
        "version": "0.2.0",
        "device": "cuda",
        "locale": "en",
    },
    "hardware": {
        "gpu_target": "NVIDIA GeForce RTX 5090",
        "vram_budget_gb": 32.0,
        "system_ram_budget_gb": 64.0,
        "enforce_bf16_or_fp32": True,
        "forbid_fp16": True,
    },
    "models": {
        "gemma4": {
            "model_path": "models/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf",
            "mmproj_path": "models/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL/mmproj-BF16.gguf",
            "calibration_path": "models/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL/model-calibration.json",
            "n_ctx": 8192,
            "n_batch": 2048,
            "n_gpu_layers": -1,
            "kv_cache_type": "F16",
            "enable_vision": False,
        },
        "embedder": {
            "model_dir": "models/embeddings/embeddinggemma-2-onnx",
            "precision": "bfloat16",
            "embedding_dim": 768,
            "max_seq_len": 128,
            "task_prefix": "task: classification | query: ",
            "enable_vision": False,
            "enable_audio": False,
        },
    },
    "amc": {
        "num_transient": 85,
        "num_absorbing": 15,
        "total_landmarks": 100,
        "entropy_threshold_tau": 0.05,
        "absorption_prob_threshold": 0.98,
        "zpd_min_cosine_sim": 0.45,
        "zpd_max_entropy": 0.35,
        "k_neighbors": 6,
        "tau_graph": 0.04,
        "tau_sink": 0.03,
        "q_internal_weight": 0.50,
    },
    "pou_probe": {
        "d_model": 768,
        "num_queries": 4,
        "num_heads": 4,
        "mlp_hidden": 512,
        "precision": "float32",
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "epochs": 50,
        "batch_size": 16,
        "active_threshold": 0.90,
        "inactive_threshold": 0.10,
        "counterfactual_max_score": 0.05,
    },
    "ca_lattice": {
        "num_probes": 6,
        "max_ticks": 5,
        "decay_lambda": 0.02,
        "lateral_inhibition": {
            "inhibit_pou01_when_pou02_low": -1.0,
        },
    },
    "storage": {
        "db_path": ":memory:",
        "sleeping_pou_dir": "models/pou_probes",
    },
    "scribe": {
        "chat_template": "gemma4",
        "profile": "rich_local",
        "prune_dimmer_board": True,
        "enable_forced_verdict_prefix": True,
    },
}


def load_settings(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load settings from YAML or fall back to default configuration."""
    cfg_file = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if cfg_file.is_file():
        try:
            with open(cfg_file, "r", encoding="utf-8") as f:
                loaded = yaml.safe_load(f)
                if isinstance(loaded, dict):
                    # Shallow/deep merge with default settings
                    merged = dict(DEFAULT_SETTINGS)
                    for k, v in loaded.items():
                        if isinstance(v, dict) and isinstance(merged.get(k), dict):
                            merged[k] = {**merged[k], **v}
                        else:
                            merged[k] = v
                    return merged
        except Exception:
            pass
    return dict(DEFAULT_SETTINGS)


# Singleton cached settings instance
settings = load_settings()


def get_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Return configured settings dictionary."""
    if config_path:
        return load_settings(config_path)
    return settings


def get_locale(locale: str | None = None) -> str:
    """Resolve the active ISO locale code (`LUMEN_LOCALE` env > settings.yaml > `'en'`)."""
    raw = locale or os.environ.get("LUMEN_LOCALE") or settings.get("project", {}).get("locale", "en")
    cleaned = str(raw or "en").strip().lower().replace("_", "-")
    return cleaned or "en"


__all__ = [
    "PROJECT_ROOT",
    "MODELS_DIR",
    "DEFAULT_CONFIG_PATH",
    "DEFAULT_SETTINGS",
    "find_project_root",
    "find_models_dir",
    "load_settings",
    "get_config",
    "get_locale",
    "settings",
]
