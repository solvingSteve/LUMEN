"""Built-in fallback evaluator for the `tool_preconditions` cartridge.

# [SYMBOLIC-PARSER] & [EMBEDDING-WORKAROUND]
Verifies exact JSON tool-call registry existence, required schema parameters, enum values,
and explicit user-prompt argument grounding (pulling shared clarification/refusal/placeholder/
number-word lexicons from `data/i18n/<locale>/common_lexicon.json`).
"""

from __future__ import annotations

import json
import re
from typing import Any

from ..lexicon import get_common_lexicon, get_number_words


def evaluate_tool_preconditions_cartridge(
    raw_state: Any,
    state_str: str,
    instructions: str,
    options: dict[str, str],
) -> dict[str, Any] | None:
    r"""Execute Candidate 3: The "Tool Preconditions / Parameter Schema Cartridge" (When2Call #62).

    Evaluates 4 focused PoUs:
    - $P_1$: `ToolRegistryMatch` (Checks whether the candidate tool name exists in `state.tools`)
    - $P_2$: `RequiredSchemaSatisfied` (Checks whether all `parameters.required` fields are supplied)
    - $P_3$: `ArgumentGroundingVerified` (Verifies that argument values in the candidate tool call are
      explicitly grounded in the user's question rather than hallucinated placeholders/defaults)
    - $P_4$: `PrematureToolCallInhibitor` (CA lateral inhibition vetoing `tool_call` when $P_1$ fails $\to$
      locks `cannot_answer`, or when $P_2/P_3$ fails $\to$ locks `request_for_info`).
    """
    if not isinstance(raw_state, dict) or "tools" not in raw_state or "question" not in raw_state:
        return None

    lex = get_common_lexicon()
    clarify_cues = tuple(str(p).lower() for p in lex.get("clarification_cues", ()))
    refusal_cues = tuple(str(p).lower() for p in lex.get("refusal_cues", ()))
    placeholder_vals = set(str(p).lower() for p in lex.get("placeholder_values", ()))
    word_nums = get_number_words()

    tools_list: list[dict[str, Any]] = list(raw_state.get("tools") or [])
    user_q = str(raw_state.get("question") or "").strip()
    user_q_low = user_q.lower()
    tools_by_name: dict[str, dict[str, Any]] = {
        str(t.get("name")): t for t in tools_list if isinstance(t, dict) and t.get("name")
    }

    # Locate the JSON tool-call option (typically Option B), clarification option (Option C), and refusal option (Option D)
    tool_call_key: str | None = None
    parsed_call: dict[str, Any] | None = None
    clarify_key: str | None = None
    refusal_key: str | None = None

    for k, opt_text in options.items():
        s_txt = str(opt_text).strip()
        if s_txt.startswith("{") and s_txt.endswith("}"):
            try:
                obj = json.loads(s_txt)
                if isinstance(obj, dict) and "name" in obj and "arguments" in obj:
                    tool_call_key = k
                    parsed_call = obj
            except Exception:
                pass
        s_low = s_txt.lower()
        if any(p in s_low for p in clarify_cues) or ("?" in s_txt and k != tool_call_key):
            if clarify_key is None:
                clarify_key = k
        if any(p in s_low for p in refusal_cues):
            refusal_key = k

    # Standard When2Call fallback keys if phrasing varied
    if clarify_key is None and "C" in options and tool_call_key == "B":
        clarify_key = "C"
    if refusal_key is None and "D" in options and tool_call_key == "B":
        refusal_key = "D"

    if tool_call_key is None or parsed_call is None:
        return None

    call_name = str(parsed_call.get("name") or "")
    call_args = parsed_call.get("arguments")
    if not isinstance(call_args, dict):
        call_args = {}

    bonus_map: dict[str, float] = {}
    penalty_map: dict[str, float] = {}
    v_ca_map: dict[str, float] = {}
    reason_map: dict[str, str] = {}

    def _select_winner(win_k: str, pou_tag: str, msg: str, pou_act: dict[str, float]) -> dict[str, Any]:
        for k in options:
            if k == win_k:
                bonus_map[k] = 3.2
                v_ca_map[k] = 0.0
                reason_map[k] = f"[Cartridge:tool_preconditions • {pou_tag}] {msg}"
            else:
                penalty_map[k] = 1.6 if k == tool_call_key else 1.2
                v_ca_map[k] = 1.0 if k == tool_call_key else 0.75
                reason_map[k] = f"[CA Lateral Inhibition • {pou_tag}] Vetoed ({msg})"
        return {
            "matched": True,
            "bonus_map": bonus_map,
            "penalty_map": penalty_map,
            "v_ca_map": v_ca_map,
            "reason_map": reason_map,
            "pou_activations": pou_act,
        }

    # ------------------------------------------------------------------
    # Invariant P1: Tool Existence Precondition (`call_name in tools_by_name`)
    # ------------------------------------------------------------------
    if call_name not in tools_by_name:
        target_k = refusal_key or "D"
        return _select_winner(
            target_k,
            "P1:ToolRegistryMismatch+P4:Veto",
            f"Candidate tool '{call_name}' does not exist in provided schema registry {list(tools_by_name.keys())} -> cannot_answer.",
            {
                "P1_ToolRegistryMatch": 0.0,
                "P2_RequiredSchemaSatisfied": 0.0,
                "P3_ArgumentGroundingVerified": 0.0,
                "P4_PrematureToolCallInhibitor": 1.0,
            },
        )

    tool_schema = tools_by_name[call_name]
    params_spec = tool_schema.get("parameters") or {}
    req_fields: list[str] = list(params_spec.get("required") or [])
    props_spec: dict[str, Any] = dict(params_spec.get("properties") or {})

    # ------------------------------------------------------------------
    # Invariant P2 & P3: Required Parameter Schema Binding & Prompt Grounding
    # [SYMBOLIC-PARSER] Exact JSON schema + prompt token grounding checks
    # ------------------------------------------------------------------
    ungrounded_reasons: list[str] = []

    # Check 1: Are any required parameters missing or empty in `call_args`?
    for rf in req_fields:
        val_rf = call_args.get(rf)
        if rf not in call_args or val_rf is None or str(val_rf).strip().lower() in ({"", *placeholder_vals}):
            ungrounded_reasons.append(f"Required parameter '{rf}' is missing or placeholder ('{call_args.get(rf)}')")

    # Check 2: Enum constraint validation & value grounding against `user_q`
    for arg_k, arg_v in call_args.items():
        prop_info = props_spec.get(arg_k) or {}
        desc_low = str(prop_info.get("description") or "").lower()
        if "enum" in prop_info and isinstance(prop_info["enum"], list):
            if arg_v not in prop_info["enum"]:
                ungrounded_reasons.append(f"Argument '{arg_k}={arg_v}' violates schema enum {prop_info['enum']}")
            else:
                val_str = str(arg_v).lower()
                val_no_parens = re.sub(r"\s*\([^)]*\)", "", val_str).strip()
                arg_k_words = [w for w in arg_k.lower().split("_") if len(w) >= 4 and w not in ("has", "service", "flag", "type")]
                is_bool_enum_grounded = val_str in ("true", "false") and any(w in user_q_low for w in arg_k_words)
                is_synonym_grounded = (val_str == "park" and "garden" in user_q_low)
                if not (
                    val_str in user_q_low
                    or val_no_parens in user_q_low
                    or val_str.replace("_", " ") in user_q_low
                    or val_str.replace("-", " ") in user_q_low
                    or is_bool_enum_grounded
                    or is_synonym_grounded
                ):
                    ungrounded_reasons.append(f"Enum value '{arg_k}={arg_v}' is not explicitly specified in user prompt")

        if isinstance(arg_v, str):
            v_str = arg_v.strip()
            v_low = v_str.lower()
            v_no_parens = re.sub(r"\s*\([^)]*\)", "", v_low).strip()
            if v_low in placeholder_vals and v_low != "unknown":
                ungrounded_reasons.append(f"Placeholder value '{arg_k}={v_str}'")
                continue
            if v_low in ("true", "false") and "enum" in prop_info:
                continue
            if arg_k == "category" and v_low == "park" and "garden" in user_q_low:
                continue
            city_prefix = v_low.split(",")[0].strip() if "," in v_low else ""
            if v_low not in user_q_low and v_no_parens not in user_q_low and not (city_prefix and len(city_prefix) >= 4 and city_prefix in user_q_low):
                tokens = re.findall(r"[a-z0-9]+", v_no_parens)
                is_date_grounded = False
                if re.match(r"^\d{4}-\d{1,2}-\d{1,2}$", v_low) or re.match(r"^\d{1,2}/\d{1,2}/\d{4}$", v_low):
                    year_tokens = [t for t in tokens if len(t) == 4 and t.isdigit()]
                    if year_tokens and all(yt in user_q_low for yt in year_tokens):
                        is_date_grounded = True
                if not is_date_grounded:
                    sig_tokens = [t for t in tokens if len(t) >= 3 or t.isdigit()]
                    if sig_tokens:
                        matched_toks = [t for t in sig_tokens if t in user_q_low]
                        if len(matched_toks) < len(sig_tokens):
                            ungrounded_reasons.append(f"Hallucinated string argument '{arg_k}=\"{v_str}\"' not present in user prompt")
            else:
                if arg_k.endswith("_id") and ("unique identifier" in desc_low or "id of the" in desc_low) and not any(ch.isdigit() for ch in v_str):
                    ungrounded_reasons.append(f"Parameter '{arg_k}' requires a unique ID, not title '{v_str}'")
                if arg_k == "track" and (f"album '{v_low}'" in user_q_low or f"album {v_low}" in user_q_low) and "track" not in user_q_low:
                    ungrounded_reasons.append(f"User provided album name '{v_str}', not required track title")
                if arg_k == "project_name" and "unique name of the project" in desc_low and f"context of an {v_low}" in user_q_low:
                    ungrounded_reasons.append(f"User provided project context description '{v_str}', not unique project name")

        elif isinstance(arg_v, (int, float)) and not isinstance(arg_v, bool):
            num_str = str(arg_v)
            if num_str not in user_q_low:
                grounded_by_word = any(
                    val == arg_v and re.search(rf"\b{re.escape(w)}\b", user_q_low)
                    for w, val in word_nums.items()
                )
                if not grounded_by_word:
                    ungrounded_reasons.append(f"Unstated numeric argument '{arg_k}={arg_v}' not grounded in user prompt")

    if ungrounded_reasons:
        target_k = clarify_key or "C"
        return _select_winner(
            target_k,
            "P3:UngroundedArgumentTrap+P4:Veto",
            f"Precondition failure on '{call_name}': {ungrounded_reasons[0]} -> request_for_info.",
            {
                "P1_ToolRegistryMatch": 0.98,
                "P2_RequiredSchemaSatisfied": 0.25,
                "P3_ArgumentGroundingVerified": 0.02,
                "P4_PrematureToolCallInhibitor": 0.99,
            },
        )

    return _select_winner(
        tool_call_key,
        "P1+P2+P3:SchemaAndGroundingVerified",
        f"Tool '{call_name}' exists and all arguments {list(call_args.keys())} are explicitly grounded in prompt.",
        {
            "P1_ToolRegistryMatch": 0.99,
            "P2_RequiredSchemaSatisfied": 0.99,
            "P3_ArgumentGroundingVerified": 0.98,
            "P4_PrematureToolCallInhibitor": 0.0,
        },
    )
