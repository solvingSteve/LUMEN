"""Beginner-friendly character presets, world seeds, and legal AI companion generator."""

from __future__ import annotations

import random
import time
from typing import Any

from dnd.engine.rules_filter import ability_modifier, compute_spell_slots_max, filter_class_spells
from lumen.dnd_compendium import CLASS_BUILD_PRESETS, get_monster_by_name, load_srd_compendium

BEGINNER_CLASS_GUIDE: list[dict[str, Any]] = [
    {
        "name": "Fighter",
        "tagline": "Armored Frontline Warrior",
        "role": "Tank",
        "icon": "🛡️",
        "beginner_friendly": True,
        "plain_summary": "Tough melee or ranged expert with Heavy Armor, Shields, and Weapon Masteries. Great if you just want to swing swords or fire bows reliably.",
        "starter_weapons": ["Longsword", "Longbow", "Javelin"],
        "starter_armor": "Chain Mail",
        "starter_shield": True,
        "curated_cantrips": [],
        "curated_spells": [],
    },
    {
        "name": "Wizard",
        "tagline": "Scholar of Arcane Spells",
        "role": "Arcane",
        "icon": "🔮",
        "beginner_friendly": True,
        "plain_summary": "Commands the largest spellbook in D&D — solve puzzles, summon shields, fly across chasms, or unleash Fireball. Fragile up close!",
        "starter_weapons": ["Quarterstaff", "Dagger"],
        "starter_armor": "",
        "starter_shield": False,
        "curated_cantrips": ["Fire Bolt", "Mage Hand", "Light", "Prestidigitation"],
        "curated_spells": ["Magic Missile", "Shield", "Mage Armor", "Detect Magic", "Misty Step", "Web", "Fireball", "Fly", "Counterspell", "Polymorph"],
    },
    {
        "name": "Rogue",
        "tagline": "Stealthy Scout & Trapbreaker",
        "role": "Scout",
        "icon": "🗡️",
        "beginner_friendly": True,
        "plain_summary": "Agile skill expert who disarms traps, spots hidden doors, sneaks past guards, and strikes with deadly Sneak Attack damage.",
        "starter_weapons": ["Shortsword", "Dagger", "Shortbow"],
        "starter_armor": "Leather Armor",
        "starter_shield": False,
        "curated_cantrips": [],
        "curated_spells": [],
    },
    {
        "name": "Cleric",
        "tagline": "Armored Healer & Radiant Champion",
        "role": "Healer",
        "icon": "✨",
        "beginner_friendly": True,
        "plain_summary": "Wears real armor while casting healing prayers, cleansing curses, and calling down radiant fire. The backbone of any squad.",
        "starter_weapons": ["Mace", "Light Crossbow"],
        "starter_armor": "Chain Mail",
        "starter_shield": True,
        "curated_cantrips": ["Sacred Flame", "Guidance", "Thaumaturgy"],
        "curated_spells": ["Cure Wounds", "Healing Word", "Bless", "Guiding Bolt", "Lesser Restoration", "Aid", "Spirit Guardians", "Revivify", "Banishment"],
    },
    {
        "name": "Barbarian",
        "tagline": "Fearless Primal Brawler",
        "role": "Tank",
        "icon": "🪓",
        "beginner_friendly": True,
        "plain_summary": "Highest Hit Points in the game. Enters a primal Rage to shrug off physical hits and cleave foes with massive weapons.",
        "starter_weapons": ["Greataxe", "Handaxe", "Javelin"],
        "starter_armor": "",
        "starter_shield": False,
        "curated_cantrips": [],
        "curated_spells": [],
    },
    {
        "name": "Paladin",
        "tagline": "Holy Knight with Healing & Smite",
        "role": "Tank",
        "icon": "⚔️",
        "beginner_friendly": False,
        "plain_summary": "Blends Heavy Armor swordplay with emergency Lay on Hands healing and divine smite spells.",
        "starter_weapons": ["Longsword", "Javelin"],
        "starter_armor": "Chain Mail",
        "starter_shield": True,
        "curated_cantrips": [],
        "curated_spells": ["Cure Wounds", "Bless", "Shield of Faith", "Searing Smite", "Aid", "Lesser Restoration", "Revivify"],
    },
    {
        "name": "Ranger",
        "tagline": "Wilderness Tracker & Sharpshooter",
        "role": "Scout",
        "icon": "🏹",
        "beginner_friendly": False,
        "plain_summary": "Keen-eyed hunter combining archery or twin blades with nature magic and survival lore.",
        "starter_weapons": ["Longbow", "Shortsword", "Scimitar"],
        "starter_armor": "Studded Leather Armor",
        "starter_shield": False,
        "curated_cantrips": [],
        "curated_spells": ["Hunter's Mark", "Goodberry", "Cure Wounds", "Pass without Trace", "Spike Growth", "Conjure Animals"],
    },
    {
        "name": "Bard",
        "tagline": "Charismatic Storyteller & Buffer",
        "role": "Support",
        "icon": "🎵",
        "beginner_friendly": False,
        "plain_summary": "Inspires allies, talks past tense encounters, and blends illusion, enchantment, and healing magic.",
        "starter_weapons": ["Rapier", "Dagger"],
        "starter_armor": "Leather Armor",
        "starter_shield": False,
        "curated_cantrips": ["Vicious Mockery", "Minor Illusion", "Mage Hand"],
        "curated_spells": ["Healing Word", "Faerie Fire", "Charm Person", "Invisibility", "Shatter", "Hypnotic Pattern", "Polymorph"],
    },
    {
        "name": "Druid",
        "tagline": "Shapeshifter & Guardian of Nature",
        "role": "Healer",
        "icon": "🌿",
        "beginner_friendly": False,
        "plain_summary": "Commands storms, entangling vines, healing herbs, and transforms into beasts via Wild Shape.",
        "starter_weapons": ["Quarterstaff", "Scimitar"],
        "starter_armor": "Leather Armor",
        "starter_shield": True,
        "curated_cantrips": ["Produce Flame", "Shillelagh", "Guidance"],
        "curated_spells": ["Entangle", "Cure Wounds", "Faerie Fire", "Moonbeam", "Pass without Trace", "Call Lightning", "Polymorph"],
    },
    {
        "name": "Monk",
        "tagline": "Unarmored Martial Artist",
        "role": "Striker",
        "icon": "🥋",
        "beginner_friendly": False,
        "plain_summary": "Dashes across walls, deflects missiles, and strikes faster than the eye with fists and discipline.",
        "starter_weapons": ["Shortsword", "Quarterstaff", "Dart"],
        "starter_armor": "",
        "starter_shield": False,
        "curated_cantrips": [],
        "curated_spells": [],
    },
    {
        "name": "Sorcerer",
        "tagline": "Innate Raw Magic Caster",
        "role": "Arcane",
        "icon": "🔥",
        "beginner_friendly": False,
        "plain_summary": "Channels wild elemental power from draconic bloodlines with Metamagic bursts.",
        "starter_weapons": ["Dagger", "Light Crossbow"],
        "starter_armor": "",
        "starter_shield": False,
        "curated_cantrips": ["Fire Bolt", "Ray of Frost", "Mage Hand", "Light"],
        "curated_spells": ["Magic Missile", "Shield", "Chromatic Orb", "Misty Step", "Web", "Fireball", "Haste"],
    },
    {
        "name": "Warlock",
        "tagline": "Pact Caster of Eldritch Power",
        "role": "Arcane",
        "icon": "🌒",
        "beginner_friendly": False,
        "plain_summary": "Wields devastating Eldritch Blast bolts and short-rest Pact Magic slots forged in an otherworldly pact.",
        "starter_weapons": ["Dagger", "Light Crossbow"],
        "starter_armor": "Leather Armor",
        "starter_shield": False,
        "curated_cantrips": ["Eldritch Blast", "Minor Illusion", "Mage Hand"],
        "curated_spells": ["Hex", "Armor of Agathys", "Hellish Rebuke", "Misty Step", "Hold Person", "Counterspell", "Hunger of Hadar"],
    },
]

_CLASS_GUIDE_MAP: dict[str, dict[str, Any]] = {c["name"]: c for c in BEGINNER_CLASS_GUIDE}

WORLD_PRESETS: list[dict[str, Any]] = [
    {
        "id": "myst_sunken_orrery",
        "title": "The Sunken Orrery of Aethel",
        "tone": "Myst-like Arcane Mystery",
        "tagline": "Tidal clockwork islands, brass astrolabes, and a silent dome rising from obsidian waters.",
        "setting": "A calm twilight lagoon housing three linked sandstone towers and a flooded celestial orrery whose brass rings hum when touched.",
        "opening_scene": (
            "Waves lap gently against a crescent jetty of black basalt. Ahead rises the Sunken Orrery of Aethel: "
            "an open rotunda where three tarnished brass rings hang motionless above a flooded floor inlaid with star runes. "
            "A lantern flickers beside a stone lectern holding an ink-stained astronomer's journal, and an iron sluice wheel "
            "gleams near the north colonnade."
        ),
        "opening_choices": [
            "Read the astronomer's journal on the stone lectern (Investigation)",
            "Inspect the brass rings and star runes above the flooded floor (Arcana)",
            "Examine the iron sluice wheel near the north colonnade",
            "Ask your companion what they notice about the rotunda",
        ],
        "environment": {"light": "Dim Light", "cover": "Half Cover", "hazard": "Normal Terrain", "elevation_ft": 0},
        "suggested_monsters": ["Animated Armor", "Water Elemental"],
    },
    {
        "id": "sunless_abyssal_gate",
        "title": "The Sunless Abyssal Gate",
        "tone": "Classic Dungeon Delve",
        "tagline": "Half-submerged dwarven vaults guarded by ancient traps, gargoyles, and dark waters.",
        "setting": "An ancient dwarven forge-vault flooded up to waist height below collapsing stalactite bridges.",
        "opening_scene": (
            "Your boots splash onto a cold stone causeway descending into the Sunless Abyssal Gate. "
            "Green phosphor moss paints arched pillars across the dark canal, where a cracked stone bridge spans a 40-foot chasm. "
            "Far above, two winged stone shapes crouch motionless on crumbling ledges."
        ),
        "opening_choices": [
            "Check the cracked bridge stones for weight limits or triggers (Perception)",
            "Examine the winged shapes perched on the high ledges",
            "Cast Light or inspect the shallow canal beside the causeway",
            "Coordinate a scouting plan with your companions",
        ],
        "environment": {"light": "Dim Light", "cover": "Half Cover", "hazard": "Normal Terrain", "elevation_ft": 0},
        "suggested_monsters": ["Gargoyle", "Aboleth"],
    },
    {
        "id": "ember_crown_citadel",
        "title": "Ember-Crown Observatory",
        "tone": "High Fantasy Expedition",
        "tagline": "A cliffside mirror tower frozen mid-eclipse, guarding a fallen star-core.",
        "setting": "High alpine flagstones beneath a frozen crimson aurora surrounding a spire of polished copper lenses.",
        "opening_scene": (
            "Thin alpine wind whistles across frost-rimed flagstones outside the Ember-Crown Observatory. "
            "Tall copper mirrors point toward an eclipsed red star suspended motionless overhead. "
            "A crystalline seal bars the front archway, humming softly in three harmonic tones."
        ),
        "opening_choices": [
            "Study the crystalline seal's harmonic runes at the archway (Arcana)",
            "Search the courtyard flagstones for fallen courier satchels (Investigation)",
            "Call out calmly toward the observatory balcony to see if anyone answers",
            "Check the outer cliff trail around the tower",
        ],
        "environment": {"light": "Bright Light", "cover": "None", "hazard": "High Elevation", "elevation_ft": 120},
        "suggested_monsters": ["Manticore", "Fire Elemental"],
    },
    {
        "id": "whispering_fen_village",
        "title": "Lanterns of Hollow Fen",
        "tone": "Folk Mystery & Investigation",
        "tagline": "A misty lantern-lit marsh town where clocks stopped at midnight and travelers vanish into fog.",
        "setting": "Wooden boardwalks threaded through willow reeds and amber paper lanterns hovering over silver mist.",
        "opening_scene": (
            "Paper lanterns sway above slick cedar boardwalks as mist curls around the silent millhouse of Hollow Fen. "
            "At the dock, an old ferryman sits carving a willow whistle beside an empty skiff, glancing toward a locked iron bell tower "
            "whose clapper has been wrapped in soaked linen."
        ),
        "opening_choices": [
            "Speak warmly with the old ferryman on the dock (Persuasion)",
            "Inspect the soaked linen and footprints near the bell tower (Perception)",
            "Look into the mist-shrouded millhouse windows carefully",
            "Consult your companions before making a move",
        ],
        "environment": {"light": "Dim Light", "cover": "Half Cover", "hazard": "Heavy Obscurement (Fog)", "elevation_ft": 0},
        "suggested_monsters": ["Will-o'-Wisp", "Shambling Mound"],
    },
]

_COMPANION_PROFILES: dict[str, dict[str, Any]] = {
    "Fighter": {
        "name": "Ser Rowan",
        "species": "Human",
        "background": "Soldier",
        "personality": "Steady, protective knight who checks sightlines and traps before anyone steps in.",
        "voice": "Shields up — let's check our footing before advancing.",
        "voices": [
            "Shields up — let's check our footing before advancing.",
            "Watch the flanks; that archway looks wide enough to hide a sentry.",
            "Good strike or spell — press the advantage while the opening holds.",
            "Take your time inspecting that mechanism; I'll keep watch behind us.",
            "Notice how cold the stone is here? This vault hasn't seen sunlight in centuries.",
            "Say the word and I'll brace the door while you work the runes.",
        ],
    },
    "Cleric": {
        "name": "Sister Lyra",
        "species": "Dwarf",
        "background": "Acolyte",
        "personality": "Warm, observant healer who carries spare oil and reads ancient temple inscriptions.",
        "voice": "Stay close if things turn ugly; I have healing ready.",
        "voices": [
            "Stay close if things turn ugly; I have healing ready.",
            "The chisel marks here match old dwarven consecration seals.",
            "Steady breaths — check our spell slots before committing deeper.",
            "May the light guide your hand; let's examine those runes safely.",
            "These carvings tell of travelers who rushed ahead without patience.",
            "Whenever you want a quiet moment, we can pause for a Short Rest.",
        ],
    },
    "Wizard": {
        "name": "Theren Vane",
        "species": "Elf",
        "background": "Sage",
        "personality": "Curious arcane scholar fascinated by clockwork puzzles and spell wards.",
        "voice": "Notice how those runes resonate? Do not touch the brass ring blindly.",
        "voices": [
            "Notice how those runes resonate? Do not touch the brass ring blindly.",
            "The weave feels denser near that pedestal — arcane engineering, no doubt.",
            "Clever! Watch how the resonance answers each movement.",
            "Mind your somatic focus and concentration if trouble starts.",
            "Arcane wards like these usually link to a counterweight hidden nearby.",
            "My notes mention a glyph sequence almost identical to this chamber.",
        ],
    },
    "Rogue": {
        "name": "Pip Shadowmend",
        "species": "Halfling",
        "background": "Criminal",
        "personality": "Witty scout who spots hidden pressure plates and asks awkward questions.",
        "voice": "Hold on — I hear clicking inside that wall. Let me peek first.",
        "voices": [
            "Hold on — I hear clicking inside that wall. Let me peek first.",
            "Shiny! Though shiny brass usually connects to a spring trap.",
            "Remember, quiet steps first, fireballs second.",
            "Someone polished this latch recently — we're not the first visitors.",
            "Look at the dust line by the sill — something slid open not long ago.",
            "Wait, wait — let me check that seam before anybody leans on it.",
        ],
    },
    "Paladin": {
        "name": "Vaelia Sunward",
        "species": "Dragonborn",
        "background": "Soldier",
        "personality": "Earnest oath-keeper who balances diplomacy with immovable frontline courage.",
        "voice": "We face this together. Step behind me if the seal breaks.",
        "voices": [
            "We face this together. Step behind me if the seal breaks.",
            "Justice favors patience; let us learn who built this sanctuary.",
            "Hold the line! Watch how our light cuts through the gloom.",
            "If anyone is wounded, say the word and I can share Lay on Hands.",
            "An oath isn't tested in easy halls — stay resolute beside me.",
            "Something watches from ahead, yet it has not struck first.",
        ],
    },
    "Ranger": {
        "name": "Kaelen Briar",
        "species": "Elf",
        "background": "Wayfarer",
        "personality": "Quiet tracker who notices wind shifts, tracks, and ambushes long before combat starts.",
        "voice": "Fresh boot marks by the pillar — whoever came here hurried.",
        "voices": [
            "Fresh boot marks by the pillar — whoever came here hurried.",
            "Smell that? Draft coming from behind the north stonework — another exit.",
            "Keep low near the pillars for Half Cover if trouble flies overhead.",
            "Track the shadows carefully before stepping into the open.",
            "Listen — water drips at an odd rhythm near the far wall.",
            "No animal tracks down here; whatever guards this place doesn't sleep.",
        ],
    },
}


def compute_character_max_hp(class_name: str, level: int, con_score: int) -> int:
    """Calculate SRD fixed-average HP for character class, level, and CON score."""
    preset = CLASS_BUILD_PRESETS.get(class_name, CLASS_BUILD_PRESETS["Fighter"])
    hit_die = int(preset["hit_die"])
    con_mod = ability_modifier(con_score)
    lvl = max(1, min(20, int(level or 1)))
    lvl1 = max(1, hit_die + con_mod)
    per_lvl = max(1, (hit_die // 2 + 1) + con_mod)
    return lvl1 + (lvl - 1) * per_lvl


def compute_character_ac(
    abilities: dict[str, int],
    armor_name: str,
    has_shield: bool,
    class_name: str,
    armors_table: list[dict[str, Any]],
) -> int:
    """Calculate Armor Class following SRD 5.2.1 armor rules + Unarmored Defense."""
    dex_mod = ability_modifier(abilities.get("DEX", 10))
    con_mod = ability_modifier(abilities.get("CON", 10))
    wis_mod = ability_modifier(abilities.get("WIS", 10))
    ac = 10 + dex_mod

    if armor_name:
        armor = next((a for a in armors_table if a["name"].lower() == armor_name.strip().lower()), None)
        if armor:
            cap = int(armor.get("max_dex", 99))
            d_add = min(dex_mod, cap) if armor.get("add_dex") else 0
            ac = int(armor.get("base_ac", 11)) + d_add
    elif class_name == "Barbarian":
        ac = 10 + dex_mod + con_mod
    elif class_name == "Monk" and not has_shield:
        ac = 10 + dex_mod + wis_mod

    if has_shield:
        ac += 2
    return ac


def _select_legal_starter_spells(class_name: str, level: int, requested_spells: list[str] | None = None) -> list[str]:
    legal_data = filter_class_spells(class_name, level)
    if legal_data["caster_type"] == "none":
        return []
    allowed_cantrips = [sp["name"] for sp in legal_data["cantrips"]]
    allowed_leveled = [sp["name"] for sp in legal_data["leveled_spells"]]
    allowed_all = set(allowed_cantrips) | set(allowed_leveled)

    if requested_spells:
        clean = [s for s in requested_spells if s in allowed_all]
        if clean:
            return clean

    guide = _CLASS_GUIDE_MAP.get(class_name, {})
    picked: list[str] = []
    for sp_name in guide.get("curated_cantrips", []):
        if sp_name in allowed_cantrips and sp_name not in picked:
            picked.append(sp_name)
    for sp_name in allowed_cantrips:
        if len([x for x in picked if x in allowed_cantrips]) >= max(1, legal_data["recommended_cantrips"]):
            break
        if sp_name not in picked:
            picked.append(sp_name)

    max_prep = max(2, min(8, legal_data["recommended_prepared"]))
    leveled_picked = 0
    for sp_name in guide.get("curated_spells", []):
        if leveled_picked >= max_prep:
            break
        if sp_name in allowed_leveled and sp_name not in picked:
            picked.append(sp_name)
            leveled_picked += 1
    for sp_name in allowed_leveled:
        if leveled_picked >= min(4, max_prep):
            break
        if sp_name not in picked:
            picked.append(sp_name)
            leveled_picked += 1
    return picked


def build_legal_hero(
    name: str,
    class_name: str = "Fighter",
    level: int = 1,
    species_name: str = "Human",
    background_name: str = "Soldier",
    *,
    abilities: dict[str, int] | None = None,
    weapons: list[str] | None = None,
    armor_name: str | None = None,
    has_shield: bool | None = None,
    spells: list[str] | None = None,
    feat: str | None = None,
    is_bot: bool = False,
    bot_profile: dict[str, str] | None = None,
    apply_background_bonus: bool = True,
) -> dict[str, Any]:
    """Construct a legal SRD 5.2.1 character dictionary compatible with dnd_saves and Workbench."""
    comp = load_srd_compendium()
    cls_name = class_name if class_name in CLASS_BUILD_PRESETS else "Fighter"
    cls_meta = CLASS_BUILD_PRESETS[cls_name]
    guide = _CLASS_GUIDE_MAP.get(cls_name, {})

    sp_obj = next((s for s in comp["species"] if s["name"].lower() == species_name.lower()), comp["species"][0] if comp["species"] else {"name": "Human", "size": "Medium", "speed": 30, "darkvision": 0})
    bg_obj = next((b for b in comp["backgrounds"] if b["name"].lower() == background_name.lower()), comp["backgrounds"][0] if comp["backgrounds"] else {"name": "Soldier", "abilities": ["STR", "DEX", "CON"], "skills": ["Athletics", "Intimidation"], "feat": "Savage Attacker"})

    lvl = max(1, min(20, int(level or 1)))
    if abilities:
        ab_scores = {k: max(3, min(20, int(abilities.get(k, 10)))) for k in ("STR", "DEX", "CON", "INT", "WIS", "CHA")}
    else:
        ab_scores = dict(cls_meta["standard_array"])
        if apply_background_bonus:
            bg_abs = bg_obj.get("abilities") or []
            if len(bg_abs) >= 2:
                ab_scores[bg_abs[0]] = min(20, ab_scores.get(bg_abs[0], 10) + 2)
                ab_scores[bg_abs[1]] = min(20, ab_scores.get(bg_abs[1], 10) + 1)

    max_hp = compute_character_max_hp(cls_name, lvl, ab_scores["CON"])
    slots_max = compute_spell_slots_max(cls_name, lvl)
    chosen_armor = guide.get("starter_armor", "") if armor_name is None else armor_name
    chosen_shield = bool(guide.get("starter_shield", False)) if has_shield is None else bool(has_shield)
    chosen_weapons = list(weapons) if weapons else list(guide.get("starter_weapons", ["Longsword"]))
    chosen_spells = _select_legal_starter_spells(cls_name, lvl, requested_spells=spells)

    skills_prof = list(dict.fromkeys([*(cls_meta.get("default_skills") or []), *(bg_obj.get("skills") or [])]))
    uid_suffix = f"{int(time.time() * 1000) % 100000}_{random.randint(100, 999)}"
    hero_dict: dict[str, Any] = {
        "id": f"hero_{uid_suffix}",
        "name": (name or "").strip() or cls_name,
        "className": cls_name,
        "subclass": cls_meta.get("subclass", ""),
        "level": lvl,
        "species": sp_obj.get("name", "Human"),
        "background": bg_obj.get("name", "Soldier"),
        "feat": feat or bg_obj.get("feat") or "Alert",
        "size": "Medium" if "Small" in str(sp_obj.get("size", "")) else str(sp_obj.get("size", "Medium")),
        "speed": int(sp_obj.get("speed") or 30),
        "darkvision": int(sp_obj.get("darkvision") or 0),
        "abilities": ab_scores,
        "maxHp": max_hp,
        "hp": max_hp,
        "tempHp": 0,
        "hitDiceRemaining": lvl,
        "exhaustion": 0,
        "deathSaves": {"successes": 0, "failures": 0, "stable": False, "dead": False},
        "conditions": [],
        "skillsProf": skills_prof,
        "expertiseSkills": ["Stealth", "Sleight of Hand"] if cls_name == "Rogue" else [],
        "armorName": chosen_armor,
        "hasShield": chosen_shield,
        "armorTrained": True,
        "freeHand": True,
        "weapons": chosen_weapons,
        "spells": chosen_spells,
        "spellSlotsUsed": [0] * 9,
        "spellSlotsMax": slots_max,
        "concentration": None,
        "heroicInspiration": sp_obj.get("name") == "Human",
        "role": guide.get("role", "Adventurer"),
        "isBot": bool(is_bot),
    }
    if bot_profile:
        hero_dict["personality"] = bot_profile.get("personality", "")
        hero_dict["voice"] = bot_profile.get("voice", "")
        hero_dict["voices"] = list(bot_profile.get("voices") or ([bot_profile["voice"]] if bot_profile.get("voice") else []))
    hero_dict["ac"] = compute_character_ac(ab_scores, chosen_armor, chosen_shield, cls_name, comp["armors"])
    return hero_dict


def generate_companions(
    hero: dict[str, Any],
    squad_mode: str = "partner",
    seed: int | None = None,
) -> list[dict[str, Any]]:
    """Generate 0 (solo), 1 (partner), or 3 (squad) complementary legal SRD 5.2.1 AI bots."""
    mode = (squad_mode or "partner").strip().lower()
    if mode == "solo":
        return []

    lvl = max(1, min(20, int((hero or {}).get("level") or 1)))
    hero_cls = str((hero or {}).get("className") or "Fighter")

    # Pick complementary class order tailored to what the human player chose
    if hero_cls in ("Wizard", "Sorcerer", "Warlock", "Bard"):
        pool = ["Fighter", "Cleric", "Rogue", "Paladin", "Ranger"]
    elif hero_cls in ("Fighter", "Barbarian", "Monk", "Paladin"):
        pool = ["Cleric", "Wizard", "Rogue", "Ranger", "Fighter"]
    else:
        pool = ["Fighter", "Wizard", "Rogue", "Cleric", "Paladin"]

    candidates = [c for c in pool if c != hero_cls]
    if seed is not None:
        rng = random.Random(int(seed))
        # Keep top complementary class if partner, otherwise shuffle trailing slots for variety
        if len(candidates) > 1:
            tail = candidates[1:]
            rng.shuffle(tail)
            candidates = [candidates[0], *tail]

    count = 1 if mode == "partner" else 3
    chosen_classes = candidates[:count]

    companions: list[dict[str, Any]] = []
    for cls_name in chosen_classes:
        prof = _COMPANION_PROFILES.get(cls_name, {
            "name": f"Companion {cls_name}",
            "species": "Human",
            "background": "Soldier",
            "personality": "Reliable fellow adventurer.",
            "voice": "Lead the way — I have your back.",
        })
        companions.append(
            build_legal_hero(
                prof["name"],
                class_name=cls_name,
                level=lvl,
                species_name=prof["species"],
                background_name=prof["background"],
                is_bot=True,
                bot_profile=prof,
            )
        )
    return companions


def create_adventure_campaign(
    hero: dict[str, Any],
    world_id: str = "myst_sunken_orrery",
    squad_mode: str = "partner",
    dm_settings: dict[str, Any] | None = None,
    companions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Assemble a complete playable single-player campaign object."""
    comp = load_srd_compendium()
    world = next((w for w in WORLD_PRESETS if w["id"] == world_id), WORLD_PRESETS[0])

    # Normalize human hero to ensure all expected fields exist
    norm_hero = build_legal_hero(
        str(hero.get("name") or "Traveler"),
        class_name=str(hero.get("className") or "Fighter"),
        level=int(hero.get("level") or 1),
        species_name=str(hero.get("species") or "Human"),
        background_name=str(hero.get("background") or "Soldier"),
        abilities=hero.get("abilities"),
        weapons=hero.get("weapons"),
        armor_name=hero.get("armorName"),
        has_shield=hero.get("hasShield"),
        spells=hero.get("spells"),
        feat=hero.get("feat"),
        is_bot=False,
        apply_background_bonus=False if hero.get("abilities") else True,
    )

    bot_list = companions if companions is not None else generate_companions(norm_hero, squad_mode=squad_mode)
    party = [norm_hero, *bot_list]

    combatants: list[dict[str, Any]] = [
        {
            "id": h["id"],
            "kind": "hero",
            "name": h["name"],
            "ac": int(h.get("ac") or compute_character_ac(h["abilities"], h.get("armorName", ""), bool(h.get("hasShield")), h["className"], comp["armors"])),
            "hp": h["hp"],
            "maxHp": h["maxHp"],
            "tempHp": 0,
            "initMod": ability_modifier(h["abilities"].get("DEX", 10)),
            "initiative": None,
            "conditions": [],
            "surprised": False,
        }
        for h in party
    ]
    for m_name in world.get("suggested_monsters", [])[:2]:
        m_info = get_monster_by_name(m_name)
        if m_info:
            combatants.append({
                "id": f"foe_{int(time.time() * 1000) % 100000}_{random.randint(10, 99)}",
                "kind": "monster",
                "name": m_info["name"],
                "cr": m_info["cr"],
                "ac": m_info["ac"],
                "hp": m_info["hp"],
                "maxHp": m_info["hp"],
                "tempHp": 0,
                "initMod": m_info["init_mod"],
                "initiative": None,
                "speed": m_info["speed"],
                "conditions": [],
                "surprised": False,
            })

    camp_id = f"camp_{int(time.time()):x}_{random.randint(1000, 9999)}"
    companion_intro = ""
    if bot_list:
        first_bot = bot_list[0]
        companion_intro = f'{first_bot["name"]}: "{first_bot.get("voice") or "I am right behind you."}"'

    return {
        "id": camp_id,
        "title": world["title"],
        "presetId": world["id"],
        "mode": "exploration",
        "squadMode": squad_mode,
        "setting": world["setting"],
        "openingScene": world["opening_scene"],
        "openingChoices": list(world["opening_choices"]),
        "dmSettings": dict(dm_settings or {}),
        "round": 1,
        "turnIndex": 0,
        "turnEconomy": {"action": 1, "bonus": 1, "reaction": 1, "freeObj": 1, "slotUsed": 0, "moveUsed": 0},
        "environment": {**world["environment"], "range": "<=5ft"},
        "party": party,
        "activeHeroId": norm_hero["id"],
        "combatants": combatants,
        "turns": [
            {
                "id": f"turn_{int(time.time()):x}_0",
                "round": 1,
                "actor": "Dungeon Master",
                "action": "Adventure Begins",
                "dmText": world["opening_scene"],
                "choices": list(world["opening_choices"]),
                "companionLines": [companion_intro] if companion_intro else [],
                "suggestedRoll": None,
                "srdReference": None,
                "matchedCartridges": ["DnD_SRD_521_DM"],
                "pous": [],
                "base1000": [],
                "vCaMap": {},
                "dimmerBoard": "",
                "timings": None,
                "timestamp": time.strftime("%H:%M:%S"),
            }
        ],
    }
