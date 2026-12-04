# Project LUMEN — Externalized I18N Resources (`data/i18n/`)

This directory holds the externalized natural-language anchors, lexicons, presets, and optional symbolic phrase tables used by `lumen.core`.

---

## Locale Resolution & Adding a New Language

Resources are loaded via `lumen.core.lexicon.load_i18n_json(filename, locale=None)` (using `get_locale()` in `src/lumen/config.py`):

1. **Resolution priority:** explicit `locale` argument → `LUMEN_LOCALE` environment variable → `project.locale` in `config/settings.yaml` → `"en"` default.
2. **Automatic fallback:** If `data/i18n/<locale>/<filename>` does not exist, regional subtags are stripped first (e.g., `es-MX` → `es`) and then falls back to `data/i18n/en/<filename>`.

To add a new language (e.g., `es`):
1. Copy `data/i18n/en/` to `data/i18n/es/`.
2. Translate the human-readable prose/phrase values inside the JSON files (see **Translation Gotchas** below).
3. Set `LUMEN_LOCALE=es` (or `project.locale: "es"` in `config/settings.yaml`, or pass `locale="es"` in Python).

---

## Role Tags Used in Code

- **`[SEMANTIC-ANCHOR]`** — Fixed canonical descriptions embedded once via EmbeddingGemma 2 so the AMC manifold, 1,000-PoU bank, and coarse router operate against stable 768-D coordinates.
- **`[SYMBOLIC-PARSER]`** — Exact arithmetic, number-word, currency, time-cutoff, and JSON schema extractors where dense vectors cannot perform exact calculation.
- **`[EMBEDDING-WORKAROUND]`** — Lightweight lexical and negation pre-filters compensating for dense-embedding lexical overlap and negation blindness on counterfactuals.

---

## File-by-File Usage Reference (`data/i18n/en/`)

| File | Role Tag | Loaded By | Consumed By / Purpose |
|---|---|---|---|
| `landmarks_100.json` | `[SEMANTIC-ANCHOR]` | `src/lumen/core/landmarks.py` (`load_landmarks_data`, `TRANSIENT_LANDMARKS`, `ABSORBING_LANDMARKS`, `POU_ABSORBING_MAP`, `LandmarkManifold`) | Supplies the 85 transient (`S_T`) and 15 absorbing (`S_A`) canonical sentences embedded once into 768-D space as coordinate anchors for `AMCEngine` (`src/lumen/core/amc_engine.py`). |
| `curriculum_1000.json` | `[SEMANTIC-ANCHOR]` | `src/lumen/core/curriculum_300.py` (`load_curriculum_data`, `DOMAIN_BLUEPRINTS`, `GRADE_CONTEXT_MODIFIERS`, `HIGH_SCHOOL_ANALYTICAL_LENSES`, `build_pou_taxonomy`) | Builds the 300 / 600 / 1,000 `PoUConceptSpec` taxonomy (27 developmental domains, grade modifiers `4..8`, and 5 analytical lenses) consumed by `VectorizedPoUBank` / `BatchedPoUBank` (`src/lumen/core/pou_bank.py`). |
| `starter_pous.json` | `[SEMANTIC-ANCHOR]` | `src/lumen/core/pou_probe.py` (`STARTER_POU_SPECS`) | Defines the 6 starter PoUs (`PoU_01`..`PoU_06`), absorbing sinks, and break descriptions used by `PoUProbeBank`, `CellularAutomataLattice` (`ca_lattice.py`), `LumenPipeline` (`pipeline.py`), `Gemma4DualEngine` (`oracle/gemma4_engine.py`), and `web/app.py`. |
| `decision_presets.json` | UI / Warmup / Calibration | `src/lumen/core/decision_engine.py` (`get_decision_presets`, `DECISION_PRESETS`) | Provides the 8 curated evaluation scenarios used for `LumenDecisionEngine` startup warmup, Web UI presets, `benchmarks/calibrate_fuser_gemma4.py`, and `tests/test_decision_engine_systemone.py`. |
| `common_lexicon.json` | `[SEMANTIC-ANCHOR]` / `[SYMBOLIC-PARSER]` / `[EMBEDDING-WORKAROUND]` | `src/lumen/core/lexicon.py` (`get_common_lexicon`, `get_number_words`, `get_negation_regex`) | Shared lexicon split across 3 consumers (details below). |
| `symbolic_overlays.json` | `[EMBEDDING-WORKAROUND]` / `[SYMBOLIC-PARSER]` | `src/lumen/core/symbolic_overlays.py` (`evaluate_symbolic_and_physical_preconditions`, `verify_jevbench_rules`) | Holds externalized phrase tables for `LumenDecisionEngine.decide_single_question()` when `enable_symbolic_overlays=True`. Bypassed completely when `enable_symbolic_overlays=False`. |

### Detailed Breakdown of `common_lexicon.json` Keys
- **`coarse_router_anchors`** → Loaded in `LumenDecisionEngine.__init__()` (`src/lumen/core/decision_engine.py`) to compute `v_phys_anchor` (Cluster A: Physical Matter) vs. `v_inst_anchor` (Cluster B: Abstract / Institutional).
- **`number_words`**, **`placeholder_values`**, **`clarification_cues`**, **`refusal_cues`** → Loaded by `evaluate_tool_preconditions_cartridge()` (`src/lumen/core/builtin_evaluators/tool_preconditions.py`) to validate JSON tool-call schemas and prompt argument grounding.
- **`negation_cues`** → Compiled on demand by `get_negation_regex()` in `src/lumen/core/lexicon.py` as a shared helper for custom cartridges and future i18n evaluators.

### Detailed Breakdown of `symbolic_overlays.json` Sections
- **`physical`**: Counterfactual separation cues for fluid displacement vs. porous absorption, broken containment, limp-rope rigidity (`PoU_04`), rollercoaster energy conservation (`D12`), and base-rate neglect (`D18`).
- **`enterprise`**: Benchmark-650 gateway policy phrase tables (security proxy inspection, MSA Section 14.3 liability carve-outs, data residency HSM, Redis OOM root cause, sandbox guardrails, Procurement Standard 4.1 `$10,000` threshold, and OOD abstention).
---

## Translation Gotchas

- **Translate values only—never JSON keys or structural IDs.** Keep keys such as `pou_id`, `domain_id`, `absorbing_sink`, `id`, `expected`, and option keys unchanged.
- **Re-encode geometry after translating anchors.** If you translate `landmarks_100.json` or `curriculum_1000.json`, re-encode `LandmarkManifold` embeddings and recalibrate `VectorizedPoUBank` invariant/break anchors for that locale so cosine similarity aligns with the translated text.
