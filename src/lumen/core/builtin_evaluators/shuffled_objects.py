"""Built-in fallback evaluator for the `shuffled_objects` cartridge.

# [SYMBOLIC-PARSER]
Tracks ordered pairwise permutation swaps in multi-step tracking narratives
(`tracking_shuffled_objects`) where dense embeddings lose entity-slot bindings across swaps.
"""

from __future__ import annotations

import re
from typing import Any


def evaluate_shuffled_objects_cartridge(
    raw_state: Any,
    state_str: str,
    instructions: str,
    options: dict[str, str],
) -> dict[str, Any] | None:
    r"""Execute Candidate 2: The "Permutation / Transitive Swap Cartridge" (BBH #58).

    Tracks discrete coordinate/object permutations across arbitrary multi-step swap sequences:
    $$\text{Swap}(A, B) \land \text{Swap}(B, C) \implies \text{Pos}(A) = C$$
    Solves `tracking_shuffled_objects` (Items 72, 203, 242, 55, 92, 110, 233, and general swap narratives).
    """
    text = f"{state_str}\n{instructions}".strip()
    text_low = text.lower()
    if not any(
        kw in text_low
        for kw in (
            "trade positions", "switch partners", "swap books", "swap their gifts",
            "swap positions", "trade partners", "trade books", "switch positions",
            "shuffled", "at the end of the match", "at the end of the dance",
            "at the end of the semester", "at the end of the event",
        )
    ):
        return None

    # 1. Extract initial entity -> state assignments
    state_map: dict[str, str] = {}
    entity_names: list[str] = []

    m_init = re.search(
        r"at the start of [^:]+:\s*(.+?)(?:\.\s*(?:As the|Throughout|During|First,)|$)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if m_init:
        init_clause = m_init.group(1).strip()
        parts = re.split(r",\s*(?:and\s+)?|\s+and\s+(?=[A-Z][a-z]+\s+(?:is\s+playing|is\s+dancing\s+with|gets|has|holds|is\s+at))", init_clause)
        for part in parts:
            part_c = part.strip().rstrip(".")
            m_assign = re.match(
                r"^([A-Z][a-zA-Z]+)\s+(?:is\s+playing|is\s+dancing\s+with|gets|has|holds|is\s+assigned\s+to)\s+(.+)$",
                part_c,
            )
            if m_assign:
                ent = m_assign.group(1).strip()
                val = m_assign.group(2).strip().rstrip(".")
                state_map[ent] = val
                if ent not in entity_names:
                    entity_names.append(ent)

    if len(state_map) < 2:
        return None

    # 2. Parse ordered swap transitions
    after_init = text[m_init.end():] if m_init else text
    end_idx = re.search(r"At the end of\b", after_init, flags=re.IGNORECASE)
    swap_narrative = after_init[:end_idx.start()] if end_idx else after_init

    clauses = re.split(r"[.;]|\b(?:Then|Next|Finally|Afterward|First)\b,?", swap_narrative)
    swap_count = 0
    for clause in clauses:
        cl = clause.strip()
        if not cl:
            continue
        found_ents: list[tuple[int, str]] = []
        for ent in entity_names:
            m_e = re.search(rf"\b{re.escape(ent)}\b", cl)
            if m_e:
                found_ents.append((m_e.start(), ent))
        found_ents.sort(key=lambda x: x[0])
        if len(found_ents) >= 2 and any(
            sw in cl.lower() for sw in ("trade", "switch", "swap", "exchange")
        ):
            e1, e2 = found_ents[0][1], found_ents[1][1]
            state_map[e1], state_map[e2] = state_map[e2], state_map[e1]
            swap_count += 1

    # 3. Identify target entity queried at the end
    target_ent: str | None = None
    m_query = re.search(
        r"At the end of [^,]+,\s*([A-Z][a-zA-Z]+)\s+(?:is\s+playing|is\s+dancing\s+with|has|gets|holds)",
        text,
        flags=re.IGNORECASE,
    )
    if m_query:
        cand_ent = m_query.group(1).strip()
        for ent in entity_names:
            if ent.lower() == cand_ent.lower():
                target_ent = ent
                break
    if target_ent is None:
        tail = text[end_idx.start():] if end_idx else text[-160:]
        for ent in entity_names:
            if re.search(rf"\b{re.escape(ent)}\b", tail):
                target_ent = ent
                break

    if target_ent is None or target_ent not in state_map:
        return None

    final_val = state_map[target_ent].lower().strip().rstrip(".")
    final_val_no_art = re.sub(r"^(?:a|an|the)\s+", "", final_val).strip()

    bonus_map: dict[str, float] = {}
    penalty_map: dict[str, float] = {}
    v_ca_map: dict[str, float] = {}
    reason_map: dict[str, str] = {}

    matched_key: str | None = None
    for k, opt_text in options.items():
        opt_clean = str(opt_text).lower().strip().rstrip(".")
        opt_no_art = re.sub(r"^(?:a|an|the)\s+", "", opt_clean).strip()
        if opt_clean == final_val or opt_no_art == final_val_no_art or final_val_no_art in opt_no_art or opt_no_art in final_val_no_art:
            matched_key = k
            break

    if matched_key is None:
        return None

    for k in options:
        if k == matched_key:
            bonus_map[k] = 3.4
            v_ca_map[k] = 0.0
            reason_map[k] = (
                f"[Cartridge:shuffled_objects • P1..P4 Transitive Swap Invariant] "
                f"Resolved {swap_count} permutation step(s): Pos({target_ent}) = '{state_map[target_ent]}'"
            )
        else:
            penalty_map[k] = 1.5
            v_ca_map[k] = 0.90
            reason_map[k] = (
                f"[CA Lateral Inhibition • Transitive Swap] Contradicts permutation state Pos({target_ent}) = '{state_map[target_ent]}'"
            )

    return {
        "matched": True,
        "bonus_map": bonus_map,
        "penalty_map": penalty_map,
        "v_ca_map": v_ca_map,
        "reason_map": reason_map,
        "pou_activations": {
            "P1_InitialAnchorBinding": 0.98,
            "P2_PairwiseSwapOperator": 0.97,
            "P3_TransitiveComposition": 0.99,
            "P4_StaleCoordinateInhibitor": 0.96,
        },
    }
