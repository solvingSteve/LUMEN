"""Guided Myst-style Dungeon Master turn orchestrator backed by LUMEN + SRD 5.2.1 + Gemma 4."""

from __future__ import annotations

import re
from typing import Any

from dnd.engine.rules_filter import evaluate_legal_actions
from lumen.dnd_compendium import get_spell_by_name, get_weapon_by_name

DEFAULT_DM_SETTINGS: dict[str, Any] = {
    "tone": "myst_mystery",
    "strictness": "strict_srd",
    "narration_length": "balanced",
    "companion_chatter": "active",
    "show_telemetry": False,
}

_TONE_INSTRUCTIONS: dict[str, str] = {
    "myst_mystery": "Atmospheric, puzzle-rich Myst-inspired exploration with sensory clues and clever environmental details.",
    "classic_fantasy": "Heroic classic Dungeons & Dragons adventure blending danger, camaraderie, and discovery.",
    "gritty_dungeon": "Tense, tactical dungeon crawl emphasizing light, cover, resource attrition, and trap caution.",
    "cozy_discovery": "Curious, welcoming story focused on NPC banter, lore, and creative problem solving.",
}


def _find_active_hero(campaign: dict[str, Any]) -> dict[str, Any]:
    party = campaign.get("party") or []
    active_id = campaign.get("activeHeroId")
    for h in party:
        if isinstance(h, dict) and h.get("id") == active_id:
            return h
    return party[0] if party else {"name": "Traveler", "className": "Fighter", "level": 1, "abilities": {}}


def _clean_prose_excerpt(raw: str) -> str:
    """Strip inline Markdown markers and guarantee a clean sentence or ellipsis boundary."""
    txt = re.sub(r"\*\*([^*]+)\*\*", r"\1", raw or "")
    txt = re.sub(r"_([^_]+)_", r"\1", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    if not txt:
        return ""
    if txt[-1] in ".!?…":
        return txt
    last_period = txt.rfind(". ")
    if last_period >= 40:
        return txt[: last_period + 1]
    return txt.rstrip(",;:") + "…"


def _extract_srd_reference(spell_name: str | None, weapon_name: str | None) -> dict[str, Any] | None:
    if spell_name:
        sp = get_spell_by_name(spell_name)
        if sp:
            return {
                "kind": "spell",
                "name": sp["name"],
                "meta": f"Level {sp['level']} {sp['school']} | {sp['casting_time']} | {sp['range']} | {sp['components']} | {sp['duration']}",
                "summary": _clean_prose_excerpt(sp.get("summary", "")),
                "full_markdown": sp.get("full_markdown", ""),
            }
    if weapon_name:
        w = get_weapon_by_name(weapon_name)
        if w:
            return {
                "kind": "weapon",
                "name": w["name"],
                "meta": f"{w['category']} | {w['damage']} | Mastery: {w['mastery']} | {w['properties']}",
                "summary": f"{w['name']} deals {w['damage']} with Mastery '{w['mastery']}'.",
                "full_markdown": "",
            }
    return None


def _parse_structured_dm_output(raw_text: str) -> tuple[str, list[str], list[str], dict[str, Any] | None]:
    """Parse optional [CHOICES], [COMPANIONS], [SUGGESTED_ROLL] tags from Gemma 4 Scribe output."""
    text = (raw_text or "").strip()
    choices: list[str] = []
    companion_lines: list[str] = []
    suggested_roll: dict[str, Any] | None = None

    m_choices = re.search(r"\[CHOICES\]\s*(.*?)(?=\n\[[A-Z_]+\]|\Z)", text, flags=re.S)
    if m_choices:
        for line in m_choices.group(1).splitlines():
            clean = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip()
            if clean:
                choices.append(clean)

    m_comp = re.search(r"\[COMPANIONS\]\s*(.*?)(?=\n\[[A-Z_]+\]|\Z)", text, flags=re.S)
    if m_comp:
        for line in m_comp.group(1).splitlines():
            clean = re.sub(r"^\s*[-*]\s*", "", line).strip()
            if clean:
                companion_lines.append(clean)

    m_roll = re.search(r"\[SUGGESTED_ROLL\]\s*([^\r\n]+)", text)
    if m_roll:
        rline = m_roll.group(1).strip()
        m_skill = re.search(r"([A-Za-z ]+?)\s*\(([A-Z]{3})\).*?DC\s*(\d+)", rline)
        if m_skill:
            suggested_roll = {
                "skill": m_skill.group(1).strip(),
                "ability": m_skill.group(2).strip(),
                "dc": int(m_skill.group(3)),
                "reason": rline,
            }

    narrative = re.split(r"\n\[(?:CHOICES|COMPANIONS|SUGGESTED_ROLL)\]", text, maxsplit=1)[0].strip()
    return narrative, choices[:4], companion_lines[:3], suggested_roll


def _build_deterministic_myst_response(
    *,
    campaign: dict[str, Any],
    hero: dict[str, Any],
    action_text: str,
    action_type: str,
    srd_ref: dict[str, Any] | None,
    rule_warnings: list[str],
    legal_action_veto: str,
    roll_result: str,
    in_combat: bool,
    settings: dict[str, Any],
) -> tuple[str, list[str], list[str], dict[str, Any] | None]:
    """Generate rule-faithful Myst-style storytelling when running without live GGUF narration."""
    hero_name = str(hero.get("name") or "Traveler")
    party = campaign.get("party") or []
    bots = [h for h in party if isinstance(h, dict) and h.get("isBot")]
    env = campaign.get("environment") or {}
    world_title = str(campaign.get("title") or "the ruins")
    roll_clause = f" Your roll ({roll_result}) shapes the outcome." if roll_result else ""

    if legal_action_veto:
        narrative = (
            f"Rules Check — Action Prevented: {legal_action_veto} "
            f"{hero_name} pauses before committing an illegal move under D&D 5e SRD 5.2.1. "
            f"Try another legal action or end your turn cleanly."
        )
        choices = [
            "Cast a legal Cantrip or make a Weapon Attack instead",
            "End Turn / Advance to next round to refresh actions & spell slot",
            "Ask your companions for a tactical suggestion",
        ]
    elif srd_ref and srd_ref["kind"] == "spell":
        conc_note = ""
        if hero.get("concentration"):
            conc_note = f" Concentration holds steady unless interrupted."
        narrative = (
            f"{hero_name} channels {srd_ref['name']} ({srd_ref['meta']}). "
            f"{srd_ref['summary']}{roll_clause}{conc_note} "
            f"Across {world_title}, the weave answers cleanly — dust swirls around nearby carvings, "
            f"revealing fresh detail for you to act on next."
        )
        choices = [
            "Inspect the area illuminated or altered by your spell (Perception)",
            "Press forward cautiously while watching for triggers (Investigation)",
            "Consult your companions on what the spell revealed",
        ]
    elif srd_ref and srd_ref["kind"] == "weapon":
        narrative = (
            f"{hero_name} strikes decisively with {srd_ref['name']} ({srd_ref['meta']}).{roll_clause} "
            f"Steel meets ancient stone and echoes down the chamber beneath {env.get('light', 'Dim Light')}."
        )
        choices = [
            "Follow up with a Bonus Action, spell Cantrip, or tactical step",
            "Watch your opponent's footing and look for environmental cover",
            "End your turn and hold your Reaction ready",
        ]
    elif action_type == "companion_advice":
        narrative = (
            f"The party pauses for a quiet moment to assess {world_title}. "
            f"Under {env.get('light', 'Dim Light')}, faint grooves in the masonry point toward an interlocking mechanism nearby."
        )
        choices = [
            "Investigate the masonry grooves closely (Investigation)",
            "Check your spells or tools for an arcane clue (Arcana)",
            "Advance cautiously down the main passage",
        ]
    elif action_type == "roll":
        passed = "success" in roll_result.lower()
        result_detail = roll_result or action_text
        if passed:
            narrative = (
                f"{hero_name} succeeds ({result_detail})! Keen focus pays off — the hidden mechanism clicks softly into alignment, "
                f"revealing how the brass counterweights inside {world_title} interlock safely."
            )
        else:
            narrative = (
                f"{hero_name} studies the scene closely ({result_detail}), though part of the inscription remains weathered and elusive "
                f"under {env.get('light', 'Dim Light')}. Another angle or companion insight could help unlock it."
            )
        choices = [
            "Trace the newly revealed counterweight tracks carefully",
            "Ask your companions what they notice next",
            "Inspect the opposite archway or mechanism",
        ]
    else:
        clean_act = re.sub(r"\s*\([^)]+\)\s*$", "", action_text).strip().rstrip(".")
        if clean_act:
            clean_act = clean_act[0].lower() + clean_act[1:]
        narrative = (
            f"{hero_name} acts to {clean_act}, watching the chamber respond.{roll_clause} "
            f"Under {env.get('light', 'Dim Light')} ({env.get('hazard', 'Normal Terrain')}), "
            f"faint hairline seams around a carved brass dial shift into alignment."
        )
        choices = [
            "Test the carved brass dial gently (Investigation)",
            "Check the perimeter for hidden traps or pressure plates (Perception)",
            "Speak or signal cautiously toward the next doorway",
        ]

    # Contextual roll prompt when exploring without a recent roll
    suggested_roll: dict[str, Any] | None = None
    if not roll_result and not legal_action_veto and not in_combat:
        act_low = action_text.lower()
        if any(k in act_low for k in ("rune", "magic", "arcana", "ring", "orb", "seal")):
            suggested_roll = {"skill": "Arcana", "ability": "INT", "dc": 13, "reason": "Decipher the arcane resonance safely"}
        elif any(k in act_low for k in ("talk", "speak", "ask", "ferryman", "convince")):
            suggested_roll = {"skill": "Persuasion", "ability": "CHA", "dc": 12, "reason": "Earn trust and draw out honest lore"}
        elif any(k in act_low for k in ("watch", "listen", "spot", "shape", "bridge", "trap")):
            suggested_roll = {"skill": "Perception", "ability": "WIS", "dc": 13, "reason": "Notice subtle movement or hidden mechanisms"}
        elif not srd_ref:
            suggested_roll = {"skill": "Investigation", "ability": "INT", "dc": 13, "reason": "Piece together how the mechanism works"}

    recent_comp_low = [
        str(line).strip().lower()
        for t in (campaign.get("turns") or [])[-4:]
        if isinstance(t, dict)
        for line in (t.get("companionLines") or [])
        if str(line).strip()
    ]

    companion_lines: list[str] = []
    if settings.get("companion_chatter", "active") != "off" and bots:
        turn_idx = len(campaign.get("turns") or [])
        b = bots[(int(campaign.get("round") or 1) + turn_idx) % len(bots)]
        voices = list(b.get("voices") or ([b["voice"]] if b.get("voice") else []))
        if rule_warnings:
            warn_line = f'{b["name"]} ({b["className"]}): "Careful — check those conditions before rushing in."'
            if warn_line.lower() not in recent_comp_low:
                companion_lines.append(warn_line)
        elif voices:
            for offset in range(len(voices)):
                cand_voice = voices[(turn_idx + offset) % len(voices)]
                cand_line = f'{b["name"]} ({b["className"]}): "{cand_voice}"'
                cand_low = cand_line.lower()
                if cand_low not in recent_comp_low and not any(cand_voice.lower() in r for r in recent_comp_low):
                    companion_lines.append(cand_line)
                    break

    return narrative, choices, companion_lines, suggested_roll


def run_guided_dm_turn(observatory_app: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """Execute one guided DM turn using SRD data, LUMEN DnD_SRD_521_DM + 1,000-PoU bank, and Gemma 4."""
    # Deferred import avoids import cycles when dnd.engine is tested standalone without UnifiedQueryRequest
    from web.app import UnifiedQueryRequest

    campaign = payload.get("campaign") or {}
    action_text = str(payload.get("action_text") or "").strip()
    if not action_text:
        raise ValueError("Missing 'action_text' in DM turn request.")

    action_type = str(payload.get("action_type") or "choice").strip().lower()
    spell_name = str(payload.get("spell_name") or "").strip() or None
    weapon_name = str(payload.get("weapon_name") or "").strip() or None
    roll_result = str(payload.get("roll_result") or "").strip()
    settings = {**DEFAULT_DM_SETTINGS, **(campaign.get("dmSettings") or {}), **(payload.get("dm_settings") or {})}
    use_gemma4 = bool(payload.get("use_gemma4", True))

    in_combat = str(campaign.get("mode") or "exploration").lower() == "combat"
    hero = _find_active_hero(campaign)
    eco = campaign.get("turnEconomy") or {"action": 1, "bonus": 1, "reaction": 1, "slotUsed": 0}
    env = campaign.get("environment") or {"light": "Bright Light", "cover": "None", "hazard": "Normal Terrain"}

    legal_report = evaluate_legal_actions(hero, turn_economy=eco, environment=env, in_combat=in_combat)
    srd_ref = _extract_srd_reference(spell_name, weapon_name)

    legal_veto = ""
    if spell_name:
        sp_match = next((s for s in legal_report["spells"] if s["name"].lower() == spell_name.lower()), None)
        if sp_match and not sp_match["legal"]:
            legal_veto = sp_match["lock_reason"]
    elif weapon_name:
        w_match = next((w for w in legal_report["weapons"] if w["name"].lower() == weapon_name.lower()), None)
        if w_match and not w_match["legal"]:
            legal_veto = w_match["lock_reason"]

    party_lines = [
        f"- {h.get('name')} ({'AI Partner' if h.get('isBot') else 'Player'}, {h.get('className')} L{h.get('level')}): "
        f"AC {h.get('ac', 10)}, HP {h.get('hp', 0)}/{h.get('maxHp', 0)}, Conc={h.get('concentration') or 'None'}, Cond={','.join(h.get('conditions') or []) or 'None'}"
        for h in (campaign.get("party") or [])
        if isinstance(h, dict)
    ]
    recent_turns = [
        f"[R{t.get('round', 1)} {t.get('actor', '')}] {t.get('action', '')}: {str(t.get('dmText', ''))[:180]}"
        for t in (campaign.get("turns") or [])[-5:]
        if isinstance(t, dict)
    ]

    tone_desc = _TONE_INSTRUCTIONS.get(settings.get("tone", "myst_mystery"), _TONE_INSTRUCTIONS["myst_mystery"])
    srd_ctx = f"\nEXACT SRD 5.2.1 REFERENCE ({srd_ref['name']}): {srd_ref['meta']} — {srd_ref['summary']}" if srd_ref else ""
    veto_ctx = f"\nRULE VETO: {legal_veto}" if legal_veto else ""

    context = (
        f"D&D 5e SRD 5.2.1 Single-Player Guided Adventure | World: {campaign.get('title', 'Unknown')}\n"
        f"Setting: {campaign.get('setting', '')}\n"
        f"Tone Directive: {tone_desc}\n"
        f"Strictness: {settings.get('strictness', 'strict_srd')} | Mode: {'Combat' if in_combat else 'Exploration'} | Round: {campaign.get('round', 1)}\n"
        f"Environment Physics: Light={env.get('light', 'Bright Light')}, Cover={env.get('cover', 'None')}, Hazard={env.get('hazard', 'Normal Terrain')}\n"
        f"Turn Telemetry: SpellSlotsUsedThisTurn={eco.get('slotUsed', 0)}, FreeHand={hero.get('freeHand', True)}\n"
        "Party:\n" + "\n".join(party_lines) + "\n"
        "Recent Chronicle:\n" + "\n".join(recent_turns) + srd_ctx + veto_ctx
    )

    roll_note = f" Player Dice Roll: {roll_result}." if roll_result else ""
    query = (
        f"Under D&D 5e SRD 5.2.1 rules, narrate what happens next when {hero.get('name', 'the hero')} tries: {action_text}.{roll_note} "
        "Keep strictly inside SRD 5.2.1 rules and LUMEN physical invariants. "
        "End with [CHOICES] listing 3 clickable next actions, optional [COMPANIONS] one-liners for AI allies, "
        "and optional [SUGGESTED_ROLL] Skill (ABI) DC N if a check is warranted."
    )

    options = None
    if legal_veto:
        options = {
            "A": f"Veto under SRD 5.2.1: {legal_veto}",
            "B": f"Allow anyway despite SRD 5.2.1 rule violation",
        }

    req = UnifiedQueryRequest(
        query=query,
        context=context,
        options=options,
        use_gemma4=use_gemma4,
        compare_stock_gemma4=False,
        max_tokens=1024,
    )
    res = observatory_app.evaluate_unified_query(req)

    used_live = bool(res.get("gemma4", {}).get("used_live_llm"))
    scribe_text = str(res.get("gemma4", {}).get("scribe", {}).get("text") or "").strip()

    if used_live and scribe_text:
        narrative, choices, companion_lines, suggested_roll = _parse_structured_dm_output(scribe_text)
        if not choices:
            _, choices, fallback_comp, fallback_roll = _build_deterministic_myst_response(
                campaign=campaign,
                hero=hero,
                action_text=action_text,
                action_type=action_type,
                srd_ref=srd_ref,
                rule_warnings=legal_report["warnings"],
                legal_action_veto=legal_veto,
                roll_result=roll_result,
                in_combat=in_combat,
                settings=settings,
            )
            if not companion_lines:
                companion_lines = fallback_comp
            if suggested_roll is None:
                suggested_roll = fallback_roll
    else:
        narrative, choices, companion_lines, suggested_roll = _build_deterministic_myst_response(
            campaign=campaign,
            hero=hero,
            action_text=action_text,
            action_type=action_type,
            srd_ref=srd_ref,
            rule_warnings=legal_report["warnings"],
            legal_action_veto=legal_veto,
            roll_result=roll_result,
            in_combat=in_combat,
            settings=settings,
        )

    # Suppress exact repeats against immediately preceding turn's companion chatter
    prev_turns = campaign.get("turns") or []
    if prev_turns and isinstance(prev_turns[-1], dict):
        prev_lines = {str(x).strip().lower() for x in (prev_turns[-1].get("companionLines") or [])}
        companion_lines = [cl for cl in companion_lines if str(cl).strip().lower() not in prev_lines]

    cart_traces = res.get("cartridges", {}).get("traces", [])
    dnd_engaged = any(t.get("cartridge_id") == "DnD_SRD_521_DM" and t.get("engaged") for t in cart_traces)

    return {
        "narrative": narrative,
        "choices": choices,
        "companion_lines": companion_lines,
        "suggested_roll": suggested_roll,
        "srd_reference": srd_ref,
        "rule_veto": legal_veto,
        "rule_warnings": legal_report["warnings"],
        "cartridge_engaged": dnd_engaged,
        "cartridges": [t["cartridge_id"] for t in cart_traces if t.get("engaged")],
        "dimmer_board": res.get("dimmer_board", ""),
        "lumen_pous": res.get("lumen_core", {}).get("top_1000_pous", [])[:8],
        "starter_6": res.get("lumen_core", {}).get("starter_6", []),
        "timings": res.get("timings", {}),
        "used_live_llm": used_live,
    }
