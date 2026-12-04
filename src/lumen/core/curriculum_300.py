"""1,000-PoU Developmental Curriculum Taxonomy & Generator (Pre-K to Grade 12).

# [SEMANTIC-ANCHOR]
Scales Project LUMEN from the 6 Starter PoUs through the 300-PoU K-8 Ontology all the way
to the full **1,000-PoU Pre-K to Grade 12 Universal Causal Invariant Curriculum**, loaded
from `data/i18n/<locale>/curriculum_1000.json`:

- Tier 1: Pre-K to Grade 3 (Physical Foundations) — PoU_001 to PoU_050 (50 PoUs, Domains 1–8)
- Tier 2: Grade 4 to Grade 8 (Social, Thermodynamic & Causal Mechanics) — PoU_051 to PoU_300 (250 PoUs, Domains 9–13)
- Tier 3: Grade 9 to Grade 12 (High School Universal Causal Invariants) — PoU_301 to PoU_1000 (700 PoUs, Domains 14–27)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .lexicon import load_i18n_json


@dataclass(frozen=True)
class PoUConceptSpec:
    pou_id: str               # e.g., "PoU_001" .. "PoU_1000"
    index: int                # 0 .. 999
    grade_band: str           # "PreK-G3", "G4-G8", or "G9-G12"
    grade_level: int          # 0 (Pre-K) .. 12 (Grade 12)
    domain_id: str            # e.g., "D01_CONTAINMENT" .. "D27_SOCIAL_CHOICE_ALIGNMENT"
    domain_label: str
    concept_name: str
    target_invariant: str
    absorbing_sink: str
    counterfactual_break: str
    prerequisite_pou_indices: tuple[int, ...]  # Lower-grade PoUs that laterally gate this PoU if violated


def load_curriculum_data(
    locale: str | None = None,
) -> tuple[list[dict[str, Any]], dict[int, tuple[str, str]], list[tuple[str, str, int]]]:
    """Load `(DOMAIN_BLUEPRINTS, GRADE_CONTEXT_MODIFIERS, HIGH_SCHOOL_ANALYTICAL_LENSES)` from JSON."""
    raw = load_i18n_json("curriculum_1000.json", locale=locale)

    blueprints: list[dict[str, Any]] = []
    for dom in raw["domain_blueprints"]:
        dom_copy = dict(dom)
        if "concepts" in dom_copy:
            dom_copy["concepts"] = [(str(a), str(b), str(c)) for a, b, c in dom_copy["concepts"]]
        if "sub_concepts_50" in dom_copy:
            dom_copy["sub_concepts_50"] = [(str(a), str(b), str(c)) for a, b, c in dom_copy["sub_concepts_50"]]
        blueprints.append(dom_copy)

    grade_mods: dict[int, tuple[str, str]] = {
        int(k): (str(v[0]), str(v[1]))
        for k, v in raw["grade_context_modifiers"].items()
    }
    hs_lenses: list[tuple[str, str, int]] = [
        (str(a), str(b), int(c)) for a, b, c in raw["high_school_analytical_lenses"]
    ]
    return blueprints, grade_mods, hs_lenses


# [SEMANTIC-ANCHOR] Default English curriculum blueprints loaded from data/i18n/en/curriculum_1000.json
DOMAIN_BLUEPRINTS, GRADE_CONTEXT_MODIFIERS, HIGH_SCHOOL_ANALYTICAL_LENSES = load_curriculum_data("en")


def build_pou_taxonomy(num_pous: int = 1000, locale: str | None = None) -> list[PoUConceptSpec]:
    """Construct the deterministic Developmental PoU Taxonomy for `num_pous` in {300, 600, 1000}:
    - PoU_001 .. PoU_050  (50 PoUs) : Tier 1 — Pre-K to Grade 3 Physical Foundations (Domains 1–8)
    - PoU_051 .. PoU_300  (250 PoUs): Tier 2 — Grade 4 to Grade 8 Social, Thermodynamic & Causal Mechanics (Domains 9–13)
    - PoU_301 .. PoU_600  (300 PoUs): Tier 3A — Grade 9 to Grade 12 Core High School Curriculum (Domains 14–19)
    - PoU_601 .. PoU_1000 (400 PoUs): Tier 3B — Grade 9 to Grade 12 Extended High School Capstone (Domains 20–27)
    """
    if num_pous not in (300, 600, 1000):
        raise ValueError(f"num_pous must be 300, 600, or 1000; got {num_pous}")

    if locale is None:
        blueprints = DOMAIN_BLUEPRINTS
        grade_mods = GRADE_CONTEXT_MODIFIERS
        hs_lenses = HIGH_SCHOOL_ANALYTICAL_LENSES
    else:
        blueprints, grade_mods, hs_lenses = load_curriculum_data(locale)

    specs: list[PoUConceptSpec] = []
    domain_to_indices: dict[str, list[int]] = {}

    # 1. Build Tier 1: Pre-K to Grade 3 (50 PoUs across 8 Physical Foundation domains)
    for dom in blueprints[:8]:
        d_id = dom["domain_id"]
        domain_to_indices[d_id] = []
        prereq_indices: list[int] = []
        for p_dom in dom["prereq_domains"]:
            prereq_indices.extend(domain_to_indices.get(p_dom, [])[:2])

        grades = dom["grades"]
        for c_idx, (c_name, inv_text, break_text) in enumerate(dom["concepts"]):
            idx = len(specs)
            pou_id = f"PoU_{idx + 1:03d}"
            g_lvl = grades[c_idx % len(grades)]
            spec = PoUConceptSpec(
                pou_id=pou_id,
                index=idx,
                grade_band="PreK-G3",
                grade_level=g_lvl,
                domain_id=d_id,
                domain_label=dom["domain_label"],
                concept_name=f"{pou_id}_{c_name}",
                target_invariant=inv_text,
                absorbing_sink=dom["absorbing_sink"],
                counterfactual_break=break_text,
                prerequisite_pou_indices=tuple(prereq_indices),
            )
            specs.append(spec)
            domain_to_indices[d_id].append(idx)

    assert len(specs) == 50, f"Expected 50 PreK-G3 PoUs, got {len(specs)}"

    # 2. Build Tier 2: Grade 4 to Grade 8 (250 PoUs across 5 Social, Thermodynamic & Causal domains)
    for dom in blueprints[8:13]:
        d_id = dom["domain_id"]
        domain_to_indices[d_id] = []
        prereq_indices = []
        for p_dom in dom["prereq_domains"]:
            prereq_indices.extend(domain_to_indices.get(p_dom, [])[:2])

        sub_concepts = dom["sub_concepts_50"]
        for g_lvl in [4, 5, 6, 7, 8]:
            ctx_tag, ctx_phrase = grade_mods[g_lvl]
            for base_name, base_inv, base_break in sub_concepts:
                idx = len(specs)
                pou_id = f"PoU_{idx + 1:03d}"
                spec = PoUConceptSpec(
                    pou_id=pou_id,
                    index=idx,
                    grade_band="G4-G8",
                    grade_level=g_lvl,
                    domain_id=d_id,
                    domain_label=dom["domain_label"],
                    concept_name=f"{pou_id}_G{g_lvl}_{base_name}",
                    target_invariant=f"[{ctx_tag}] {base_inv} ({ctx_phrase})",
                    absorbing_sink=dom["absorbing_sink"],
                    counterfactual_break=f"[{ctx_tag}] {base_break} ({ctx_phrase})",
                    prerequisite_pou_indices=tuple(prereq_indices[:3]),
                )
                specs.append(spec)
                domain_to_indices[d_id].append(idx)

    assert len(specs) == 300, f"Expected 300 K-8 PoUs, got {len(specs)}"
    if num_pous == 300:
        return specs

    # 3. Build Tier 3: Grade 9 to Grade 12 (Domains 14..19 for 600 PoUs; Domains 14..27 for 1,000 PoUs)
    end_domain_idx = 19 if num_pous == 600 else 27
    for dom in blueprints[13:end_domain_idx]:
        d_id = dom["domain_id"]
        domain_to_indices[d_id] = []
        prereq_indices = []
        for p_dom in dom["prereq_domains"]:
            prereq_indices.extend(domain_to_indices.get(p_dom, [])[:2])

        base_grade = dom["primary_grade"]
        sub_concepts = dom["sub_concepts_50"]
        for lens_idx, (lens_code, lens_desc, _) in enumerate(hs_lenses):
            for base_name, base_inv, base_break in sub_concepts:
                idx = len(specs)
                pou_id = f"PoU_{idx + 1:03d}"
                spec = PoUConceptSpec(
                    pou_id=pou_id,
                    index=idx,
                    grade_band="G9-G12",
                    grade_level=base_grade,
                    domain_id=d_id,
                    domain_label=dom["domain_label"],
                    concept_name=f"{pou_id}_G{base_grade}_{base_name}_{lens_code}",
                    target_invariant=f"[Grade {base_grade} • {lens_desc} • {pou_id}] {base_inv}",
                    absorbing_sink=dom["absorbing_sink"],
                    counterfactual_break=f"[Grade {base_grade} • {lens_desc} • {pou_id}] {base_break}",
                    prerequisite_pou_indices=tuple(prereq_indices[:3]),
                )
                specs.append(spec)
                domain_to_indices[d_id].append(idx)

    assert len(specs) == num_pous, f"Expected {num_pous} total PoUs, got {len(specs)}"
    return specs


def build_300_pou_taxonomy(locale: str | None = None) -> list[PoUConceptSpec]:
    """Return the 300-PoU Pre-K to Grade 8 taxonomy (PoU_001 .. PoU_300)."""
    return build_pou_taxonomy(num_pous=300, locale=locale)


def build_600_pou_taxonomy(locale: str | None = None) -> list[PoUConceptSpec]:
    """Return the 600-PoU Pre-K to Grade 12 Core High School taxonomy (PoU_001 .. PoU_600, Domains 1–19)."""
    return build_pou_taxonomy(num_pous=600, locale=locale)


def build_1000_pou_taxonomy(locale: str | None = None) -> list[PoUConceptSpec]:
    """Return the full 1,000-PoU Pre-K to Grade 12 Universal Causal Invariant taxonomy (PoU_001 .. PoU_1000, Domains 1–27)."""
    return build_pou_taxonomy(num_pous=1000, locale=locale)
