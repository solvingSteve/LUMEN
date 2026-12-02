"""Strict SRD 5.2.1 spell filtering and legal-action evaluator for Guided Single-Player."""

from __future__ import annotations

from typing import Any

from lumen.dnd_compendium import (
    CLASS_BUILD_PRESETS,
    FULL_CASTER_SLOTS,
    HALF_CASTER_SLOTS,
    PROFICIENCY_BONUS_BY_LEVEL,
    WARLOCK_PACT_SLOTS,
    get_spell_by_name,
    get_weapon_by_name,
    load_srd_compendium,
)

HARD_CC_CONDITIONS = {
    "incapacitated",
    "paralyzed",
    "petrified",
    "stunned",
    "unconscious",
}


def compute_proficiency_bonus(level: int) -> int:
    """Return official SRD proficiency bonus (+2 to +6) for level 1-20."""
    idx = max(0, min(19, int(level or 1) - 1))
    return PROFICIENCY_BONUS_BY_LEVEL[idx]


def ability_modifier(score: int | float) -> int:
    """Return D&D 5e ability modifier floor((score - 10) / 2)."""
    return (int(score or 10) - 10) // 2


def compute_spell_slots_max(class_name: str, level: int) -> list[int]:
    """Return a 9-element list of max spell slots [1st..9th] for class & level."""
    lvl = max(1, min(20, int(level or 1)))
    preset = CLASS_BUILD_PRESETS.get(class_name)
    if not preset:
        return [0] * 9
    ctype = preset["caster_type"]
    if ctype == "full":
        return list(FULL_CASTER_SLOTS[lvl])
    if ctype == "half":
        return list(HALF_CASTER_SLOTS[lvl])
    if ctype == "pact":
        pact = WARLOCK_PACT_SLOTS[lvl]
        slots = [0] * 9
        slots[pact["level"] - 1] = pact["count"]
        return slots
    return [0] * 9


def max_spell_level_for_character(class_name: str, level: int) -> int:
    """Return the highest spell level (0..9) a character of class_name & level can cast."""
    slots = compute_spell_slots_max(class_name, level)
    for idx in range(len(slots) - 1, -1, -1):
        if slots[idx] > 0:
            return idx + 1
    return 0


def _recommended_spell_counts(class_name: str, level: int, caster_type: str) -> tuple[int, int]:
    lvl = max(1, min(20, int(level or 1)))
    if caster_type == "none":
        return 0, 0
    if caster_type == "half":
        return 0, min(15, 2 + (lvl // 2) + (1 if lvl >= 9 else 0))
    if caster_type == "pact":
        cantrips = 2 if lvl < 4 else (3 if lvl < 10 else 4)
        prepared = min(15, 2 + lvl)
        return cantrips, prepared
    # Full casters
    cantrips = 3 if lvl < 4 else (4 if lvl < 10 else 5)
    if class_name in ("Bard", "Druid"):
        cantrips = max(2, cantrips - 1) if class_name == "Druid" and lvl < 4 else cantrips
    prepared = min(25, 4 + lvl)
    return cantrips, prepared


def filter_class_spells(class_name: str, level: int) -> dict[str, Any]:
    """Return only SRD 5.2.1 spells legal for class_name at character level."""
    lvl = max(1, min(20, int(level or 1)))
    preset = CLASS_BUILD_PRESETS.get(class_name, {})
    caster_type = str(preset.get("caster_type", "none"))
    ability = preset.get("spellcasting_ability")
    slots_max = compute_spell_slots_max(class_name, lvl)
    max_lvl = max_spell_level_for_character(class_name, lvl)
    rec_cantrips, rec_prepared = _recommended_spell_counts(class_name, lvl, caster_type)

    comp = load_srd_compendium()
    cantrips: list[dict[str, Any]] = []
    leveled: list[dict[str, Any]] = []

    if caster_type != "none":
        cls_low = class_name.strip().lower()
        for sp in comp["spells"]:
            sp_classes = [c.strip().lower() for c in sp.get("classes", [])]
            if cls_low not in sp_classes:
                continue
            sp_lvl = int(sp.get("level", 0))
            if sp_lvl > max_lvl:
                continue
            compact = {
                "name": sp["name"],
                "level": sp_lvl,
                "school": sp.get("school", ""),
                "casting_time": sp.get("casting_time", "Action"),
                "range": sp.get("range", ""),
                "components": sp.get("components", ""),
                "duration": sp.get("duration", ""),
                "has_v": bool(sp.get("has_v", False)),
                "has_s": bool(sp.get("has_s", False)),
                "has_m": bool(sp.get("has_m", False)),
                "costly_or_consumed": bool(sp.get("costly_or_consumed", False)),
                "concentration": bool(sp.get("concentration", False)),
                "ritual": bool(sp.get("ritual", False)),
                "summary": sp.get("summary", ""),
            }
            if sp_lvl == 0:
                cantrips.append(compact)
            else:
                leveled.append(compact)

    return {
        "class_name": class_name,
        "level": lvl,
        "caster_type": caster_type,
        "spellcasting_ability": ability,
        "max_spell_level": max_lvl,
        "spell_slots_max": slots_max,
        "recommended_cantrips": rec_cantrips,
        "recommended_prepared": rec_prepared,
        "cantrips": cantrips,
        "leveled_spells": leveled,
    }


def _evaluate_weapon_action(
    weapon_name: str,
    *,
    abilities: dict[str, int],
    pb: int,
    exh_penalty: int,
    cc_names: list[str],
    in_combat: bool,
    action_avail: int,
    underwater: bool,
) -> dict[str, Any]:
    w = get_weapon_by_name(weapon_name)
    props = str(w.get("properties", "")) if w else ""
    cat = str(w.get("category", "Melee")) if w else "Melee"
    is_ranged = "ranged" in cat.lower() or "bow" in weapon_name.lower() or "crossbow" in weapon_name.lower()
    is_finesse = "finesse" in props.lower()

    str_mod = ability_modifier(abilities.get("STR", 10))
    dex_mod = ability_modifier(abilities.get("DEX", 10))
    used_mod = max(str_mod, dex_mod) if is_finesse else (dex_mod if is_ranged else str_mod)
    atk_bonus = pb + used_mod + exh_penalty
    dmg_expr = str(w.get("damage", "1d6")) if w else "1d4 Bludgeoning"
    mastery = str(w.get("mastery", "")) if w else ""

    legal = True
    lock_reason = ""
    warning = ""

    if cc_names:
        legal = False
        lock_reason = f"Blocked by {', '.join(cc_names)}: cannot take Attack actions."
    elif in_combat and action_avail <= 0:
        legal = False
        lock_reason = "No Action remaining this turn."
    elif underwater and is_ranged and not any(k in weapon_name.lower() for k in ("crossbow", "net", "trident", "spear", "javelin")):
        warning = "Underwater Combat: ranged attacks beyond normal range miss automatically and normal range has Disadvantage."
    elif underwater and not is_ranged and not any(k in props.lower() for k in ("light",)) and not any(k in weapon_name.lower() for k in ("dagger", "javelin", "shortsword", "spear", "trident")):
        warning = "Underwater Combat: melee attacks with non-piercing weapons without a Swim Speed have Disadvantage."

    return {
        "name": w["name"] if w else weapon_name,
        "category": cat,
        "damage": dmg_expr,
        "ability": "DEX" if (is_ranged or (is_finesse and dex_mod >= str_mod)) else "STR",
        "attack_bonus": atk_bonus,
        "damage_mod": used_mod,
        "properties": props,
        "mastery": mastery,
        "legal": legal,
        "lock_reason": lock_reason,
        "warning": warning,
    }


def _evaluate_spell_action(
    spell_name: str,
    *,
    class_name: str,
    level: int,
    slots_max: list[int],
    slots_used: list[int],
    cc_names: list[str],
    in_combat: bool,
    eco: dict[str, Any],
    armor_trained: bool,
    free_hand: bool,
    in_silence: bool,
    underwater: bool,
    active_conc: str | None,
) -> dict[str, Any]:
    sp = get_spell_by_name(spell_name)
    if not sp:
        return {
            "name": spell_name,
            "level": 0,
            "school": "Unknown",
            "casting_time": "Action",
            "range": "",
            "components": "",
            "duration": "",
            "concentration": False,
            "ritual": False,
            "summary": "",
            "castable_levels": [],
            "legal": False,
            "lock_reason": "Spell not found in SRD 5.2.1 compendium.",
            "warning": "",
        }

    sp_lvl = int(sp["level"])
    sp_classes = [c.strip().lower() for c in sp.get("classes", [])]
    max_cast_lvl = max_spell_level_for_character(class_name, level)
    cast_time = str(sp.get("casting_time") or "Action")
    cast_low = cast_time.lower()
    summary_low = str(sp.get("summary") or "").lower()

    if sp_lvl == 0:
        castable_levels = [0]
    else:
        castable_levels = [
            idx + 1
            for idx in range(sp_lvl - 1, 9)
            if (idx < len(slots_max) and (int(slots_max[idx]) - (int(slots_used[idx]) if idx < len(slots_used) else 0)) > 0)
        ]

    legal = True
    lock_reason = ""
    warning = ""

    if cc_names:
        legal = False
        lock_reason = f"Blocked by {', '.join(cc_names)}: cannot take actions or cast spells."
    elif class_name and class_name.strip().lower() not in sp_classes:
        legal = False
        lock_reason = f"{sp['name']} is not on the {class_name} spell list."
    elif sp_lvl > max_cast_lvl:
        legal = False
        lock_reason = f"Requires {class_name} spell level {sp_lvl} (your max at level {level} is level {max_cast_lvl})."
    elif not armor_trained:
        legal = False
        lock_reason = "Cannot cast spells while wearing armor without training."
    elif sp_lvl >= 1 and in_combat and int(eco.get("slotUsed", 0)) >= 1:
        legal = False
        lock_reason = "SRD 5.2.1 permits only 1 spell slot per turn — you can still cast a Cantrip!"
    elif sp_lvl >= 1 and not castable_levels:
        legal = False
        lock_reason = f"No level {sp_lvl}+ spell slots remaining (Long Rest restores slots)."
    elif in_combat and "bonus action" in cast_low and int(eco.get("bonus", 1)) <= 0:
        legal = False
        lock_reason = "No Bonus Action remaining this turn."
    elif in_combat and "reaction" in cast_low and int(eco.get("reaction", 1)) <= 0:
        legal = False
        lock_reason = "No Reaction remaining this round."
    elif in_combat and "bonus action" not in cast_low and "reaction" not in cast_low and int(eco.get("action", 1)) <= 0:
        legal = False
        lock_reason = "No Action remaining this turn."
    elif in_silence and sp.get("has_v"):
        legal = False
        lock_reason = "Magical Silence blocks Verbal (V) components."
    elif not free_hand and sp.get("has_s"):
        legal = False
        lock_reason = "Somatic (S) components require a free hand."

    if legal:
        notes: list[str] = []
        if sp.get("concentration") and active_conc:
            notes.append(f"Replaces active Concentration on {active_conc}.")
        if underwater and ("fire" in summary_low or "fire" in sp["name"].lower()):
            notes.append("Underwater Combat: creatures submerged in water have Resistance to Fire damage.")
        if underwater and sp.get("has_v"):
            notes.append("Underwater note: casting a Verbal spell breaks breath-holding and begins suffocation.")
        if sp.get("costly_or_consumed"):
            notes.append(f"Requires material component: {sp.get('components', '')}")
        warning = " ".join(notes)

    return {
        "name": sp["name"],
        "level": sp_lvl,
        "school": sp.get("school", ""),
        "casting_time": cast_time,
        "range": sp.get("range", ""),
        "components": sp.get("components", ""),
        "duration": sp.get("duration", ""),
        "concentration": bool(sp.get("concentration", False)),
        "ritual": bool(sp.get("ritual", False)),
        "summary": sp.get("summary", ""),
        "castable_levels": castable_levels,
        "legal": legal,
        "lock_reason": lock_reason,
        "warning": warning,
    }


def evaluate_legal_actions(
    character: dict[str, Any],
    turn_economy: dict[str, Any] | None = None,
    environment: dict[str, Any] | None = None,
    in_combat: bool = False,
) -> dict[str, Any]:
    """Evaluate exact SRD 5.2.1 legality for all weapons, spells, and standard actions."""
    char = character or {}
    eco = {"action": 1, "bonus": 1, "reaction": 1, "slotUsed": 0, **(turn_economy or {})}
    env = {"light": "Bright Light", "cover": "None", "hazard": "Normal Terrain", **(environment or {})}

    name = str(char.get("name") or "Adventurer")
    class_name = str(char.get("className") or "")
    lvl = max(1, min(20, int(char.get("level") or 1)))
    pb = compute_proficiency_bonus(lvl)
    abilities = char.get("abilities") or {"STR": 10, "DEX": 10, "CON": 10, "INT": 10, "WIS": 10, "CHA": 10}
    exh = max(0, min(6, int(char.get("exhaustion") or 0)))
    exh_penalty = -2 * exh

    raw_conditions = [str(c).strip() for c in (char.get("conditions") or []) if str(c).strip()]
    cc_names = [c for c in raw_conditions if c.lower() in HARD_CC_CONDITIONS]
    if exh >= 6:
        cc_names.append("Dead (Exhaustion 6)")

    hazard_low = str(env.get("hazard") or "").lower()
    in_silence = "silence" in hazard_low
    underwater = "underwater" in hazard_low
    armor_trained = char.get("armorTrained", True) is not False
    free_hand = char.get("freeHand", True) is not False
    active_conc = char.get("concentration") or None

    slots_max = char.get("spellSlotsMax") or compute_spell_slots_max(class_name, lvl)
    slots_used = char.get("spellSlotsUsed") or [0] * 9

    warnings: list[str] = []
    if cc_names:
        warnings.append(f"Condition lock: {', '.join(cc_names)} prevents taking Actions, Bonus Actions, or Reactions.")
    if exh > 0:
        warnings.append(f"Exhaustion {exh}: {exh_penalty} to all D20 Tests and -{5 * exh} ft Speed.")
    if in_silence:
        warnings.append("Magical Silence: spells with Verbal (V) components are blocked.")
    if not free_hand:
        warnings.append("No free hand: spells with Somatic (S) components are blocked.")
    if not armor_trained:
        warnings.append("Lack Armor Training: Disadvantage on STR/DEX D20 Tests and spellcasting is blocked.")

    raw_weapons = [str(w) for w in (char.get("weapons") or []) if str(w).strip()]
    if not raw_weapons:
        raw_weapons = ["Quarterstaff"]

    weapons_eval = [
        _evaluate_weapon_action(
            wname,
            abilities=abilities,
            pb=pb,
            exh_penalty=exh_penalty,
            cc_names=cc_names,
            in_combat=in_combat,
            action_avail=int(eco.get("action", 1)),
            underwater=underwater,
        )
        for wname in raw_weapons
    ]

    spells_eval = [
        _evaluate_spell_action(
            sname,
            class_name=class_name,
            level=lvl,
            slots_max=slots_max,
            slots_used=slots_used,
            cc_names=cc_names,
            in_combat=in_combat,
            eco=eco,
            armor_trained=armor_trained,
            free_hand=free_hand,
            in_silence=in_silence,
            underwater=underwater,
            active_conc=active_conc,
        )
        for sname in (char.get("spells") or [])
    ]

    action_blocked_reason = (
        f"Blocked by {', '.join(cc_names)}."
        if cc_names
        else ("No Action remaining this turn." if in_combat and int(eco.get("action", 1)) <= 0 else "")
    )

    if in_combat:
        std_actions = [
            {"id": "dash", "name": "Dash", "cost": "Action", "desc": "Gain extra movement equal to your Speed this turn.", "legal": not action_blocked_reason, "lock_reason": action_blocked_reason},
            {"id": "disengage", "name": "Disengage", "cost": "Action", "desc": "Your movement doesn't provoke Opportunity Attacks for the rest of the turn.", "legal": not action_blocked_reason, "lock_reason": action_blocked_reason},
            {"id": "dodge", "name": "Dodge", "cost": "Action", "desc": "Until your next turn, attack rolls against you have Disadvantage and you gain Advantage on DEX saves.", "legal": not action_blocked_reason, "lock_reason": action_blocked_reason},
            {"id": "hide", "name": "Hide", "cost": "Action", "desc": "Make a DC 15 DEX (Stealth) check while out of sight to gain the Invisible condition.", "legal": not action_blocked_reason, "lock_reason": action_blocked_reason},
            {"id": "help", "name": "Help", "cost": "Action", "desc": "Grant an ally Advantage on their next ability check or attack roll against a foe within 5 ft.", "legal": not action_blocked_reason, "lock_reason": action_blocked_reason},
            {"id": "end_turn", "name": "Next Round / End Turn", "cost": "Turn", "desc": "Refresh your Action, Bonus Action, Reaction, and 1-spell-slot-per-turn counter.", "legal": True, "lock_reason": ""},
        ]
    else:
        std_actions = [
            {"id": "explore", "name": "Explore & Look Closer", "cost": "Story", "desc": "Examine mechanisms, runes, passages, or clues in the room.", "legal": True, "lock_reason": ""},
            {"id": "study", "name": "Study / Investigate", "cost": "Action", "desc": "Use INT (Investigation/Arcana/History) or WIS (Perception) to uncover secrets.", "legal": not cc_names, "lock_reason": f"Blocked by {', '.join(cc_names)}." if cc_names else ""},
            {"id": "influence", "name": "Talk / Influence", "cost": "Action", "desc": "Speak with NPCs or spirits using Persuasion, Deception, Insight, or Intimidation.", "legal": not cc_names, "lock_reason": f"Blocked by {', '.join(cc_names)}." if cc_names else ""},
            {"id": "short_rest", "name": "Take Short Rest (1 hr)", "cost": "Rest", "desc": "Spend Hit Dice to heal HP; Warlocks recover Pact Magic slots.", "legal": True, "lock_reason": ""},
            {"id": "long_rest", "name": "Take Long Rest (8 hrs)", "cost": "Rest", "desc": "Restore all HP, Hit Dice, and all Spell Slots.", "legal": True, "lock_reason": ""},
        ]

    return {
        "character_name": name,
        "in_combat": bool(in_combat),
        "incapacitated": bool(cc_names),
        "warnings": warnings,
        "weapons": weapons_eval,
        "spells": spells_eval,
        "actions": std_actions,
    }
