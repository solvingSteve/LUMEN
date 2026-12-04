"""Shared I18N JSON Loader & Neuro-Symbolic Lexicon Utilities.

Project LUMEN is a practical neuro-symbolic runtime rather than a standalone foundation model.
Static strings and regular expressions across the core package fall into three explicit roles:

- `[SEMANTIC-ANCHOR]`: Fixed canonical descriptions embedded once via EmbeddingGemma 2 so the
  AMC manifold, 1,000-PoU taxonomy, and coarse domain router operate against stable geometric
  coordinates in 768-D space (`data/i18n/<locale>/landmarks_100.json`, `curriculum_1000.json`).
- `[SYMBOLIC-PARSER]`: Deterministic extractors for exact arithmetic, currency thresholds,
  time cutoffs, and JSON tool schemas where dense vectors cannot perform exact calculation.
- `[EMBEDDING-WORKAROUND]`: Lightweight lexical/negation pre-filters compensating for dense
  embedding lexical overlap and negation blindness on counterfactual scenarios.
"""

from __future__ import annotations

import functools
import json
import re
from pathlib import Path
from typing import Any

try:
    from lumen.config import find_project_root, get_locale
except ImportError:
    from ..config import find_project_root, get_locale

I18N_DIR: Path = find_project_root() / "data" / "i18n"


def _resolve_i18n_path(filename: str, locale: str | None = None) -> Path:
    """Resolve `data/i18n/<locale>/<filename>`, falling back to `'en'` when absent."""
    loc = get_locale(locale)
    candidates = [I18N_DIR / loc / filename]
    if "-" in loc:
        base_lang = loc.split("-", 1)[0]
        candidates.append(I18N_DIR / base_lang / filename)
    candidates.append(I18N_DIR / "en" / filename)

    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"I18N resource '{filename}' not found under {I18N_DIR} (requested locale='{loc}')"
    )


@functools.lru_cache(maxsize=64)
def _load_i18n_json_cached(filename: str, resolved_locale: str) -> Any:
    path = _resolve_i18n_path(filename, resolved_locale)
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def load_i18n_json(filename: str, locale: str | None = None) -> Any:
    """Load an externalized JSON resource for the active or requested locale (with `'en'` fallback)."""
    loc = get_locale(locale)
    return _load_i18n_json_cached(filename, loc)


def norm_text(text: str) -> str:
    """Normalize arbitrary text into lowercase alphanumeric tokens separated by single spaces."""
    return re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).strip()


def get_common_lexicon(locale: str | None = None) -> dict[str, Any]:
    """Return the shared lexicon dictionary (`negation_cues`, `number_words`, etc.)."""
    return dict(load_i18n_json("common_lexicon.json", locale=locale))


@functools.lru_cache(maxsize=16)
def _compile_negation_regex(locale: str) -> re.Pattern[str]:
    lex = get_common_lexicon(locale)
    cues = sorted((str(c) for c in lex.get("negation_cues", []) if c), key=len, reverse=True)
    if not cues:
        return re.compile(r"(?!)")
    # [EMBEDDING-WORKAROUND] Explicit negation boundary pattern for dense-vector negation blindness.
    pattern = r"\b(?:" + "|".join(re.escape(c) for c in cues) + r")\b"
    return re.compile(pattern, flags=re.IGNORECASE)


def get_negation_regex(locale: str | None = None) -> re.Pattern[str]:
    """Return a compiled negation cue regex for the active or requested locale."""
    return _compile_negation_regex(get_locale(locale))


def get_number_words(locale: str | None = None) -> dict[str, int]:
    """Return the integer word map (e.g. `{'five': 5}`) for numeric grounding checks."""
    lex = get_common_lexicon(locale)
    return {str(k): int(v) for k, v in (lex.get("number_words") or {}).items()}


__all__ = [
    "I18N_DIR",
    "load_i18n_json",
    "get_common_lexicon",
    "get_negation_regex",
    "get_number_words",
    "norm_text",
]
