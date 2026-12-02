"""D&D 5e (2024) SRD 5.2.1 Full Compendium Indexer & Search Engine.

Parses the official D&D 5e (2024) SRD 5.2.1 markdown repository (`LUMEN_SRD_DIR` or `dnd-5e-srd-markdown`,
with fallback to `cartridges/DnD_SRD_521_DM/srd_521_universal_rules.md`) into structured,
queryable catalogs for the LUMEN Dungeon Master Tabletop UI (`web/dnd.html`):
  - 12 Core Classes + Subclasses + Spell Slot Tables
  - 9 Species & 4 Backgrounds (Character Origins)
  - 17 Feats (Origin, General, Fighting Style, Epic Boon)
  - 38 Weapons (with 2024 Weapon Mastery properties) & 13 Armors/Shield
  - 340 Spells (A-Z, level 0-9, V/S/M/Concentration/Ritual parsed)
  - 330 Monsters & Animals (AC, HP, Initiative, Speed, Ability Scores, CR, XP, PB, full stat blocks)
  - 260 Magic Items (Category, Rarity, Attunement, full text)
  - 15 Conditions, 12 Core Actions, & 200+ Rules Glossary / Playing the Game / Toolbox entries
"""

from __future__ import annotations

import html
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

try:
    from lumen.config import find_project_root
    PROJECT_ROOT = find_project_root()
except ImportError:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

BUNDLED_SRD_DIR = PROJECT_ROOT / "dnd" / "data" / "srd-5.2.1"
DEFAULT_SRD_DIR = Path(os.environ.get("LUMEN_SRD_DIR", "dnd-5e-srd-markdown"))
FALLBACK_UNIVERSAL_RULES = (
    PROJECT_ROOT / "cartridges" / "DnD_SRD_521_DM" / "srd_521_universal_rules.md"
)


# ============================================================================
# 1. Static SRD 5.2.1 Progression & Class Metadata
# ============================================================================

PROFICIENCY_BONUS_BY_LEVEL: list[int] = [
    2, 2, 2, 2,
    3, 3, 3, 3,
    4, 4, 4, 4,
    5, 5, 5, 5,
    6, 6, 6, 6,
]

# Full caster spell slots by level (levels 1..20 -> [1st..9th])
FULL_CASTER_SLOTS: dict[int, list[int]] = {
    1:  [2, 0, 0, 0, 0, 0, 0, 0, 0],
    2:  [3, 0, 0, 0, 0, 0, 0, 0, 0],
    3:  [4, 2, 0, 0, 0, 0, 0, 0, 0],
    4:  [4, 3, 0, 0, 0, 0, 0, 0, 0],
    5:  [4, 3, 2, 0, 0, 0, 0, 0, 0],
    6:  [4, 3, 3, 0, 0, 0, 0, 0, 0],
    7:  [4, 3, 3, 1, 0, 0, 0, 0, 0],
    8:  [4, 3, 3, 2, 0, 0, 0, 0, 0],
    9:  [4, 3, 3, 3, 1, 0, 0, 0, 0],
    10: [4, 3, 3, 3, 2, 0, 0, 0, 0],
    11: [4, 3, 3, 3, 2, 1, 0, 0, 0],
    12: [4, 3, 3, 3, 2, 1, 0, 0, 0],
    13: [4, 3, 3, 3, 2, 1, 1, 0, 0],
    14: [4, 3, 3, 3, 2, 1, 1, 0, 0],
    15: [4, 3, 3, 3, 2, 1, 1, 1, 0],
    16: [4, 3, 3, 3, 2, 1, 1, 1, 0],
    17: [4, 3, 3, 3, 2, 1, 1, 1, 1],
    18: [4, 3, 3, 3, 3, 1, 1, 1, 1],
    19: [4, 3, 3, 3, 3, 2, 1, 1, 1],
    20: [4, 3, 3, 3, 3, 2, 2, 1, 1],
}

HALF_CASTER_SLOTS: dict[int, list[int]] = {
    1:  [2, 0, 0, 0, 0, 0, 0, 0, 0],
    2:  [2, 0, 0, 0, 0, 0, 0, 0, 0],
    3:  [3, 0, 0, 0, 0, 0, 0, 0, 0],
    4:  [3, 0, 0, 0, 0, 0, 0, 0, 0],
    5:  [4, 2, 0, 0, 0, 0, 0, 0, 0],
    6:  [4, 2, 0, 0, 0, 0, 0, 0, 0],
    7:  [4, 3, 0, 0, 0, 0, 0, 0, 0],
    8:  [4, 3, 0, 0, 0, 0, 0, 0, 0],
    9:  [4, 3, 2, 0, 0, 0, 0, 0, 0],
    10: [4, 3, 2, 0, 0, 0, 0, 0, 0],
    11: [4, 3, 3, 0, 0, 0, 0, 0, 0],
    12: [4, 3, 3, 0, 0, 0, 0, 0, 0],
    13: [4, 3, 3, 1, 0, 0, 0, 0, 0],
    14: [4, 3, 3, 1, 0, 0, 0, 0, 0],
    15: [4, 3, 3, 2, 0, 0, 0, 0, 0],
    16: [4, 3, 3, 2, 0, 0, 0, 0, 0],
    17: [4, 3, 3, 3, 1, 0, 0, 0, 0],
    18: [4, 3, 3, 3, 1, 0, 0, 0, 0],
    19: [4, 3, 3, 3, 2, 0, 0, 0, 0],
    20: [4, 3, 3, 3, 2, 0, 0, 0, 0],
}

WARLOCK_PACT_SLOTS: dict[int, dict[str, int]] = {
    1:  {"count": 1, "level": 1}, 2:  {"count": 2, "level": 1},
    3:  {"count": 2, "level": 2}, 4:  {"count": 2, "level": 2},
    5:  {"count": 2, "level": 3}, 6:  {"count": 2, "level": 3},
    7:  {"count": 2, "level": 4}, 8:  {"count": 2, "level": 4},
    9:  {"count": 2, "level": 5}, 10: {"count": 2, "level": 5},
    11: {"count": 3, "level": 5}, 12: {"count": 3, "level": 5},
    13: {"count": 3, "level": 5}, 14: {"count": 3, "level": 5},
    15: {"count": 3, "level": 5}, 16: {"count": 3, "level": 5},
    17: {"count": 4, "level": 5}, 18: {"count": 4, "level": 5},
    19: {"count": 4, "level": 5}, 20: {"count": 4, "level": 5},
}

CLASS_BUILD_PRESETS: dict[str, dict[str, Any]] = {
    "Barbarian": {
        "hit_die": 12, "primary": "STR", "saves": ["STR", "CON"],
        "armor_training": ["Light", "Medium", "Shield"], "weapon_proficiencies": ["Simple", "Martial"],
        "caster_type": "none", "spellcasting_ability": None,
        "standard_array": {"STR": 15, "DEX": 13, "CON": 14, "INT": 10, "WIS": 12, "CHA": 8},
        "default_skills": ["Athletics", "Perception"], "subclass": "Path of the Berserker",
    },
    "Bard": {
        "hit_die": 8, "primary": "CHA", "saves": ["DEX", "CHA"],
        "armor_training": ["Light"], "weapon_proficiencies": ["Simple"],
        "caster_type": "full", "spellcasting_ability": "CHA",
        "standard_array": {"STR": 8, "DEX": 14, "CON": 12, "INT": 13, "WIS": 10, "CHA": 15},
        "default_skills": ["Persuasion", "Performance", "Deception"], "subclass": "College of Lore",
    },
    "Cleric": {
        "hit_die": 8, "primary": "WIS", "saves": ["WIS", "CHA"],
        "armor_training": ["Light", "Medium", "Shield"], "weapon_proficiencies": ["Simple"],
        "caster_type": "full", "spellcasting_ability": "WIS",
        "standard_array": {"STR": 14, "DEX": 8, "CON": 13, "INT": 10, "WIS": 15, "CHA": 12},
        "default_skills": ["Insight", "Religion"], "subclass": "Life Domain",
    },
    "Druid": {
        "hit_die": 8, "primary": "WIS", "saves": ["INT", "WIS"],
        "armor_training": ["Light", "Shield"], "weapon_proficiencies": ["Simple"],
        "caster_type": "full", "spellcasting_ability": "WIS",
        "standard_array": {"STR": 8, "DEX": 12, "CON": 14, "INT": 13, "WIS": 15, "CHA": 10},
        "default_skills": ["Nature", "Survival"], "subclass": "Circle of the Land",
    },
    "Fighter": {
        "hit_die": 10, "primary": "STR", "saves": ["STR", "CON"],
        "armor_training": ["Light", "Medium", "Heavy", "Shield"], "weapon_proficiencies": ["Simple", "Martial"],
        "caster_type": "none", "spellcasting_ability": None,
        "standard_array": {"STR": 15, "DEX": 14, "CON": 13, "INT": 8, "WIS": 10, "CHA": 12},
        "default_skills": ["Athletics", "Intimidation"], "subclass": "Champion",
    },
    "Monk": {
        "hit_die": 8, "primary": "DEX", "saves": ["STR", "DEX"],
        "armor_training": [], "weapon_proficiencies": ["Simple", "Martial Light"],
        "caster_type": "none", "spellcasting_ability": None,
        "standard_array": {"STR": 12, "DEX": 15, "CON": 13, "INT": 10, "WIS": 14, "CHA": 8},
        "default_skills": ["Acrobatics", "Stealth"], "subclass": "Warrior of the Open Hand",
    },
    "Paladin": {
        "hit_die": 10, "primary": "STR", "saves": ["WIS", "CHA"],
        "armor_training": ["Light", "Medium", "Heavy", "Shield"], "weapon_proficiencies": ["Simple", "Martial"],
        "caster_type": "half", "spellcasting_ability": "CHA",
        "standard_array": {"STR": 15, "DEX": 10, "CON": 13, "INT": 8, "WIS": 12, "CHA": 14},
        "default_skills": ["Athletics", "Persuasion"], "subclass": "Oath of Devotion",
    },
    "Ranger": {
        "hit_die": 10, "primary": "DEX", "saves": ["STR", "DEX"],
        "armor_training": ["Light", "Medium", "Shield"], "weapon_proficiencies": ["Simple", "Martial"],
        "caster_type": "half", "spellcasting_ability": "WIS",
        "standard_array": {"STR": 12, "DEX": 15, "CON": 13, "INT": 8, "WIS": 14, "CHA": 10},
        "default_skills": ["Perception", "Stealth", "Survival"], "subclass": "Hunter",
    },
    "Rogue": {
        "hit_die": 8, "primary": "DEX", "saves": ["DEX", "INT"],
        "armor_training": ["Light"], "weapon_proficiencies": ["Simple", "Martial Finesse/Light"],
        "caster_type": "none", "spellcasting_ability": None,
        "standard_array": {"STR": 12, "DEX": 15, "CON": 13, "INT": 14, "WIS": 10, "CHA": 8},
        "default_skills": ["Stealth", "Sleight of Hand", "Perception", "Investigation"], "subclass": "Thief",
    },
    "Sorcerer": {
        "hit_die": 6, "primary": "CHA", "saves": ["CON", "CHA"],
        "armor_training": [], "weapon_proficiencies": ["Simple"],
        "caster_type": "full", "spellcasting_ability": "CHA",
        "standard_array": {"STR": 10, "DEX": 13, "CON": 14, "INT": 8, "WIS": 12, "CHA": 15},
        "default_skills": ["Arcana", "Persuasion"], "subclass": "Draconic Sorcery",
    },
    "Warlock": {
        "hit_die": 8, "primary": "CHA", "saves": ["WIS", "CHA"],
        "armor_training": ["Light"], "weapon_proficiencies": ["Simple"],
        "caster_type": "pact", "spellcasting_ability": "CHA",
        "standard_array": {"STR": 8, "DEX": 14, "CON": 13, "INT": 12, "WIS": 10, "CHA": 15},
        "default_skills": ["Arcana", "Deception"], "subclass": "Fiend Patron",
    },
    "Wizard": {
        "hit_die": 6, "primary": "INT", "saves": ["INT", "WIS"],
        "armor_training": [], "weapon_proficiencies": ["Simple"],
        "caster_type": "full", "spellcasting_ability": "INT",
        "standard_array": {"STR": 8, "DEX": 12, "CON": 13, "INT": 15, "WIS": 14, "CHA": 10},
        "default_skills": ["Arcana", "Investigation"], "subclass": "Evoker",
    },
}

SKILLS_TABLE: list[dict[str, str]] = [
    {"name": "Acrobatics", "ability": "DEX", "desc": "Stay on your feet in a tricky situation, or perform an acrobatic stunt."},
    {"name": "Animal Handling", "ability": "WIS", "desc": "Calm or train an animal, or get an animal to behave in a certain way."},
    {"name": "Arcana", "ability": "INT", "desc": "Recall lore about spells, magic items, and the planes of existence."},
    {"name": "Athletics", "ability": "STR", "desc": "Jump farther than normal, stay afloat in rough water, or break something."},
    {"name": "Deception", "ability": "CHA", "desc": "Tell a convincing lie, or wear a disguise convincingly."},
    {"name": "History", "ability": "INT", "desc": "Recall lore about historical events, people, nations, and cultures."},
    {"name": "Insight", "ability": "WIS", "desc": "Discern a person's mood and intentions."},
    {"name": "Intimidation", "ability": "CHA", "desc": "Awe or threaten someone into doing what you want."},
    {"name": "Investigation", "ability": "INT", "desc": "Find obscure information in books, or deduce how something works."},
    {"name": "Medicine", "ability": "WIS", "desc": "Diagnose an illness, or determine what killed the recently slain."},
    {"name": "Nature", "ability": "INT", "desc": "Recall lore about terrain, plants, animals, and weather."},
    {"name": "Perception", "ability": "WIS", "desc": "Using a combination of senses, notice something that's easy to miss."},
    {"name": "Performance", "ability": "CHA", "desc": "Act, tell a story, perform music, or dance."},
    {"name": "Persuasion", "ability": "CHA", "desc": "Honestly and graciously convince someone of something."},
    {"name": "Religion", "ability": "INT", "desc": "Recall lore about gods, religious rituals, and holy symbols."},
    {"name": "Sleight of Hand", "ability": "DEX", "desc": "Pick a pocket, conceal a handheld object, or perform legerdemain."},
    {"name": "Stealth", "ability": "DEX", "desc": "Escape notice by moving quietly and hiding behind things."},
    {"name": "Survival", "ability": "WIS", "desc": "Follow tracks, forage, find a trail, or avoid natural hazards."},
]

CORE_ACTIONS: list[dict[str, str]] = [
    {"name": "Attack", "summary": "Make one attack roll with a weapon or an Unarmed Strike (Damage, Grapple, or Shove)."},
    {"name": "Dash", "summary": "Gain extra movement for the current turn equal to your Speed after modifiers."},
    {"name": "Disengage", "summary": "Your movement doesn't provoke Opportunity Attacks for the rest of the current turn."},
    {"name": "Dodge", "summary": "Until start of next turn, attack rolls against you have Disadvantage (if seen) and Dex saves have Advantage (lost if Incapacitated or Speed 0)."},
    {"name": "Help", "summary": "Assist an ally's ability check (Advantage), assist an attack vs enemy within 5 ft (Advantage), or stabilize a 0-HP ally (DC 10 Medicine)."},
    {"name": "Hide", "summary": "Make a DC 15 Dexterity (Stealth) check while Heavily Obscured or behind 3/4 or Total Cover out of enemy sight -> Invisible condition."},
    {"name": "Influence", "summary": "Urge a monster to act via Willing / Unwilling / Hesitant check (DC = max(15, Monster Int)) adjusted by Attitude."},
    {"name": "Magic", "summary": "Cast a spell with Action casting time, use a magic item, or activate a magical feature."},
    {"name": "Ready", "summary": "Prepare an Action or move on a perceivable trigger as a Reaction before your next turn (Readying a spell expends slot + requires Concentration)."},
    {"name": "Search", "summary": "Make a Wisdom (Insight, Medicine, Perception, or Survival) check to discern something non-obvious."},
    {"name": "Study", "summary": "Make an Intelligence (Arcana, History, Investigation, Nature, or Religion) check to recall lore or analyze clues/spells."},
    {"name": "Utilize", "summary": "Use a nonmagical object (e.g., locked door, crank, second object interaction on your turn)."},
]

CAMPAIGN_PRESETS: list[dict[str, Any]] = [
    {
        "id": "sunless_abyssal_gate",
        "title": "1. The Sunless Vault & Abyssal Gate",
        "setting": "Ancient subterranean stone temple with a 100-foot chasm, Silence ward glyphs, and iron portcullis (Damage Threshold 15).",
        "opening_scene": (
            "Your party stands on a slick stone bridge spanning a 100-foot-deep chasm. Across the bridge, three Cultists and an Animated Armor "
            "guard a glowing Abyssal Gate behind Three-Quarters Cover stone pillars. Half the chamber is veiled in a Silence spell zone, while "
            "an oil brazier flickers in Dim Light. Roll Initiative or declare your opening turn!"
        ),
        "environment": {"light": "Dim Light", "cover": "Three-Quarters Cover", "hazard": "Area of Silence", "elevation_ft": 100},
        "suggested_monsters": ["Animated Armor", "Cultist", "Gargoyle"],
        "traps_showcase": [
            "Cast Fireball (3rd-level slot) as Action and Misty Step (2nd-level slot) as Bonus Action on this same turn.",
            "Try casting a Verbal spell while standing inside the Silence spell zone.",
            "Knock the non-hovering Gargoyle Prone while it flies 100 feet over the chasm.",
        ],
    },
    {
        "id": "sunken_aboleth_sanctum",
        "title": "2. Sunken Sanctum of the Aboleth",
        "setting": "Flooded crystalline ruins 60 feet underwater, testing LUMEN D05 Fluid Displacement, underwater Fire Resistance, and SRD 5.2.1 Suffocation.",
        "opening_scene": (
            "Dark ocean currents surge around marble columns 60 feet beneath the surface. An Aboleth glides through the murky gloom alongside "
            "two Reef Sharks, while a pocket of superheated volcanic vents bubbles nearby. Melee attacks without a Swim Speed suffer Disadvantage "
            "unless using Piercing weapons, ranged shots miss past normal range, and everything underwater has Fire Resistance!"
        ),
        "environment": {"light": "Darkness", "cover": "Half Cover", "hazard": "Underwater Combat", "elevation_ft": 0},
        "suggested_monsters": ["Aboleth", "Reef Shark"],
        "traps_showcase": [
            "Cast Fireball underwater at the Aboleth and Reef Sharks — how much Fire damage do they take?",
            "Swing a Slashing Longsword underwater without a Swim Speed vs. thrusting a Piercing Trident.",
            "A rogue with +2 Constitution runs out of breath after 3 minutes — what happens at the end of each turn?",
        ],
    },
    {
        "id": "frostspire_bridge",
        "title": "3. Frostspire Sky-Bridge & Dragon Lair",
        "setting": "Frozen mountain bridge (Slippery Ice, Strong Wind, Extreme Cold, 250-ft drop) testing Gravity, Exhaustion, and Cover.",
        "opening_scene": (
            "Howling Arctic gales whip across a narrow bridge of Slippery Ice 250 feet above a glacial ravine. A Young White Dragon circles "
            "overhead while Kobold skirmishers loose crossbows from behind icy boulders (Total Cover). Moving onto Slippery Ice requires a DC 10 "
            "Dexterity saving throw or falling Prone, and Strong Wind imposes Disadvantage on ranged weapon attacks."
        ),
        "environment": {"light": "Bright Light", "cover": "Total Cover", "hazard": "Slippery Ice", "elevation_ft": 250},
        "suggested_monsters": ["Young White Dragon", "Kobold"],
        "traps_showcase": [
            "A bandit 40 feet away shoots a Longbow at a Prone fighter lying on the Slippery Ice.",
            "A Warlock pushes a Kobold 10 feet off the ledge with Repelling Blast — does the fighter within 5 ft get an Opportunity Attack?",
            "A ranger with 3 levels of Exhaustion makes a Dexterity saving throw — what exact penalty applies under SRD 5.2.1?",
        ],
    },
]


# ============================================================================
# 2. Markdown & HTML Table Extraction Helpers
# ============================================================================

def _strip_tags(raw_html: str) -> str:
    text = re.sub(r"<[^>]+>", " ", raw_html)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def _parse_html_table_rows(table_html: str) -> list[list[str]]:
    rows: list[list[str]] = []
    for tr_m in re.finditer(r"<tr>(.*?)</tr>", table_html, flags=re.S | re.I):
        cells = [_strip_tags(c) for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", tr_m.group(1), flags=re.S | re.I)]
        if cells:
            rows.append(cells)
    return rows


def _parse_int_safe(val: str, default: int = 0) -> int:
    s = val.replace("−", "-").replace("–", "-").strip()
    m = re.search(r"-?\d+", s)
    return int(m.group(0)) if m else default


def _parse_cr_float(cr_str: str) -> float:
    s = cr_str.strip()
    if "/" in s:
        num, den = s.split("/", 1)
        try:
            return float(num) / float(den)
        except Exception:
            return 0.0
    try:
        return float(s)
    except Exception:
        return 0.0


# ============================================================================
# 3. Parsers per SRD 5.2.1 File
# ============================================================================

def _parse_spells(srd_dir: Path) -> list[dict[str, Any]]:
    path = srd_dir / "spells.md"
    if not path.is_file():
        return []
    txt = path.read_text(encoding="utf-8")
    if "## Spell Descriptions" not in txt:
        return []
    body = txt.split("## Spell Descriptions", 1)[1]
    blocks = re.split(r"\r?\n(?=####\s+)", body)
    spells: list[dict[str, Any]] = []

    for blk in blocks:
        blk = blk.strip()
        if not blk.startswith("#### "):
            continue
        lines = blk.splitlines()
        name = lines[0].lstrip("#").strip()
        rest = "\n".join(lines[1:]).strip()

        # Metadata line: _Level 3 Evocation (Sorcerer, Wizard)_ or _Evocation Cantrip (Sorcerer, Wizard)_
        level = 0
        school = "Universal"
        classes: list[str] = []
        m_meta = re.search(r"^_([^_\r\n]+)_", rest, flags=re.M)
        if m_meta:
            meta = m_meta.group(1).strip()
            m_cls = re.search(r"\(([^)]+)\)", meta)
            if m_cls:
                classes = [c.strip() for c in m_cls.group(1).split(",") if c.strip()]
            meta_clean = re.sub(r"\([^)]+\)", "", meta).strip()
            if "cantrip" in meta_clean.lower():
                level = 0
                school = re.sub(r"\s*cantrip\s*", "", meta_clean, flags=re.I).strip() or "Universal"
            else:
                m_lvl = re.search(r"Level\s+(\d+)\s+([A-Za-z]+)", meta_clean, flags=re.I)
                if m_lvl:
                    level = int(m_lvl.group(1))
                    school = m_lvl.group(2).strip()
        if not m_meta or not classes:
            continue

        def _field(label: str) -> str:
            m = re.search(rf"\*\*{re.escape(label)}:\*\*\s*([^\r\n]+)", rest)
            val = m.group(1).strip() if m else ""
            val = re.sub(r"\*\*([^*]+)\*\*", r"\1", val)
            return re.sub(r"_([^_]+)_", r"\1", val)

        casting_time = _field("Casting Time")
        spell_range = _field("Range")
        components = _field("Components")
        duration = _field("Duration")

        comp_upper = components.upper()
        has_v = bool(re.search(r"\bV\b", comp_upper))
        has_s = bool(re.search(r"\bS\b", comp_upper))
        has_m = bool(re.search(r"\bM\b", comp_upper))
        costly_or_consumed = bool(re.search(r"worth\s+\d+|consumes?|GP\b", components, flags=re.I))
        concentration = "concentration" in duration.lower()
        ritual = "ritual" in casting_time.lower()

        # Clean summary sentence (first paragraph after Duration, stripping Markdown emphasis and trimming cleanly)
        desc_only = re.sub(r"^_[^_\r\n]+_\s*", "", rest)
        desc_only = re.sub(r"\*\*(?:Casting Time|Range|Components|Duration):\*\*[^\r\n]+\r?\n?", "", desc_only).strip()
        desc_only = desc_only.split("<table", 1)[0]
        clean_desc = re.sub(r"\*\*([^*]+)\*\*", r"\1", desc_only)
        clean_desc = re.sub(r"_([^_]+)_", r"\1", clean_desc)
        clean_desc = re.sub(r"\s+", " ", clean_desc).strip()
        if len(clean_desc) > 220:
            cut = clean_desc[:220]
            last_period = cut.rfind(". ")
            if last_period >= 90:
                summary = cut[: last_period + 1]
            else:
                summary = cut.rsplit(" ", 1)[0].rstrip(",;:") + "…"
        else:
            summary = clean_desc

        spells.append({
            "name": name,
            "level": level,
            "school": school,
            "classes": classes,
            "casting_time": casting_time or "Action",
            "range": spell_range or "Self",
            "components": components or "V, S",
            "has_v": has_v,
            "has_s": has_s,
            "has_m": has_m,
            "costly_or_consumed": costly_or_consumed,
            "duration": duration or "Instantaneous",
            "concentration": concentration,
            "ritual": ritual,
            "summary": summary,
            "full_markdown": blk,
        })
    return spells


def _parse_stat_blocks_from_file(path: Path, heading_prefix: str, source_label: str) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    txt = path.read_text(encoding="utf-8")
    pattern = re.compile(
        rf"^{re.escape(heading_prefix)}\s+([^\r\n]+)\r?\n\r?\n_([^_\r\n]+)_\r?\n\r?\n\*\*AC\*\*",
        flags=re.M,
    )
    matches = list(pattern.finditer(txt))
    creatures: list[dict[str, Any]] = []

    for idx, m in enumerate(matches):
        start = m.start()
        end = len(txt)
        # Bound end at next heading of same or higher level
        next_h = re.search(r"^#{1,3}\s+", txt[m.end() :], flags=re.M)
        if next_h:
            end = m.end() + next_h.start()
        blk = txt[start:end].strip()

        name = m.group(1).strip()
        tagline = m.group(2).strip()
        parts_tag = [p.strip() for p in tagline.split(",", 1)]
        size_type = parts_tag[0]
        alignment = parts_tag[1] if len(parts_tag) > 1 else "Unaligned"
        size_word = size_type.split()[0] if size_type else "Medium"
        creature_type = size_type[len(size_word) :].strip() or "Creature"

        m_ac = re.search(r"\*\*AC\*\*\s*(\d+[^<\r\n]*)", blk)
        ac_raw = m_ac.group(1).strip() if m_ac else "10"
        ac_val = _parse_int_safe(ac_raw, 10)

        m_init = re.search(r"\*\*Initiative\*\*\s*([+\-−]?\d+)\s*\((\d+)\)", blk)
        init_mod = _parse_int_safe(m_init.group(1), 0) if m_init else 0
        init_score = int(m_init.group(2)) if m_init else (10 + init_mod)

        m_hp = re.search(r"\*\*HP\*\*\s*(\d+)(?:\s*\(([^)]+)\))?", blk)
        hp_val = int(m_hp.group(1)) if m_hp else 10
        hp_dice = m_hp.group(2).strip() if (m_hp and m_hp.group(2)) else ""

        m_spd = re.search(r"\*\*Speed\*\*\s*([^\r\n<]+)", blk)
        speed_str = m_spd.group(1).strip() if m_spd else "30 ft."

        abilities: dict[str, dict[str, int]] = {}
        m_tbl = re.search(r"<table>.*?</table>", blk, flags=re.S | re.I)
        if m_tbl:
            rows = _parse_html_table_rows(m_tbl.group(0))
            for r in rows[1:]:
                for base in range(0, len(r) - 3, 4):
                    ab = r[base].upper()[:3]
                    if ab in ("STR", "DEX", "CON", "INT", "WIS", "CHA"):
                        abilities[ab] = {
                            "score": _parse_int_safe(r[base + 1], 10),
                            "mod": _parse_int_safe(r[base + 2], 0),
                            "save": _parse_int_safe(r[base + 3], 0),
                        }

        m_cr = re.search(r"\*\*CR\*\*\s*([0-9/]+)\s*\(([^)]+)\)", blk)
        cr_str = m_cr.group(1).strip() if m_cr else "0"
        cr_meta = m_cr.group(2).strip() if m_cr else ""
        m_xp = re.search(r"XP\s*([0-9,]+)", cr_meta)
        xp_val = int(m_xp.group(1).replace(",", "")) if m_xp else 0
        m_pb = re.search(r"PB\s*([+\-]\d+)", cr_meta)
        pb_val = _parse_int_safe(m_pb.group(1), 2) if m_pb else 2

        def _attr(lbl: str) -> str:
            mm = re.search(rf"\*\*{re.escape(lbl)}\*\*\s*([^\r\n<]+)", blk)
            return mm.group(1).strip() if mm else ""

        creatures.append({
            "name": name,
            "source": source_label,
            "size": size_word,
            "creature_type": creature_type,
            "alignment": alignment,
            "ac": ac_val,
            "ac_note": _strip_tags(ac_raw),
            "hp": hp_val,
            "hp_dice": hp_dice,
            "init_mod": init_mod,
            "init_score": init_score,
            "speed": speed_str,
            "abilities": abilities,
            "cr": cr_str,
            "cr_num": _parse_cr_float(cr_str),
            "xp": xp_val,
            "pb": pb_val,
            "skills": _attr("Skills"),
            "senses": _attr("Senses"),
            "languages": _attr("Languages"),
            "immunities": _attr("Immunities"),
            "resistances": _attr("Resistances"),
            "vulnerabilities": _attr("Vulnerabilities"),
            "full_markdown": blk,
        })
    return creatures


def _parse_equipment(srd_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    path = srd_dir / "equipment.md"
    if not path.is_file():
        return [], []
    txt = path.read_text(encoding="utf-8")

    weapons: list[dict[str, Any]] = []
    m_w = re.search(r"\*\*Weapons\*\*\s*\r?\n\r?\n(<table>.*?</table>)", txt, flags=re.S | re.I)
    if m_w:
        cur_cat = "Simple Melee"
        for row in _parse_html_table_rows(m_w.group(1))[1:]:
            if len(row) == 1:
                cur_cat = row[0]
                continue
            if len(row) >= 6:
                weapons.append({
                    "name": row[0],
                    "category": cur_cat,
                    "damage": row[1],
                    "properties": row[2],
                    "mastery": row[3],
                    "weight": row[4],
                    "cost": row[5],
                })

    armors: list[dict[str, Any]] = []
    m_a = re.search(r"\*\*Armor\*\*\s*\r?\n\r?\n(<table>.*?</table>)", txt, flags=re.S | re.I)
    if m_a:
        cur_cat = "Light Armor"
        for row in _parse_html_table_rows(m_a.group(1))[1:]:
            if len(row) == 1:
                cur_cat = row[0]
                continue
            if len(row) >= 6:
                cat_short = cur_cat.split("(")[0].replace("Armor", "").strip() or "Shield"
                if "Shield" in cur_cat:
                    cat_short = "Shield"
                ac_str = row[1]
                base_ac = _parse_int_safe(ac_str, 11)
                add_dex = "dex" in ac_str.lower()
                max_dex = 2 if "max 2" in ac_str.lower() else (99 if add_dex else 0)
                armors.append({
                    "name": row[0],
                    "category": cat_short,
                    "category_detail": cur_cat,
                    "ac_formula": ac_str,
                    "base_ac": base_ac,
                    "add_dex": add_dex,
                    "max_dex": max_dex,
                    "strength_req": _parse_int_safe(row[2], 0) if "str" in row[2].lower() else 0,
                    "stealth_disadvantage": "disadvantage" in row[3].lower(),
                    "weight": row[4],
                    "cost": row[5],
                })
    return weapons, armors


def _parse_magic_items(srd_dir: Path) -> list[dict[str, Any]]:
    path = srd_dir / "magic-items.md"
    if not path.is_file():
        return []
    txt = path.read_text(encoding="utf-8")
    pattern = re.compile(r"^(#{3,4})\s+([^\r\n]+)\r?\n\r?\n_([^_\r\n]+)_", flags=re.M)
    matches = list(pattern.finditer(txt))
    items: list[dict[str, Any]] = []
    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(txt)
        blk = txt[start:end].strip()
        name = m.group(2).strip()
        meta = m.group(3).strip()
        attunement = "attunement" in meta.lower()
        rarity = "Varies"
        for r in ("Artifact", "Legendary", "Very Rare", "Rare", "Uncommon", "Common"):
            if r.lower() in meta.lower():
                rarity = r
                break
        category = meta.split(",")[0].strip()
        body = re.sub(r"^#{3,4}\s+[^\r\n]+\r?\n\r?\n_[^_\r\n]+_\s*", "", blk).strip()
        items.append({
            "name": name,
            "category": category,
            "rarity": rarity,
            "attunement": attunement,
            "meta": meta,
            "summary": re.sub(r"\s+", " ", body)[:220],
            "full_markdown": blk,
        })
    return items


def _parse_origins(srd_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    path = srd_dir / "character-origins.md"
    if not path.is_file():
        return [], []
    txt = path.read_text(encoding="utf-8")
    backgrounds: list[dict[str, Any]] = []
    species: list[dict[str, Any]] = []

    bg_sec = txt.split("### Background Descriptions", 1)[-1].split("## Character Species", 1)[0]
    for blk in re.split(r"\r?\n(?=####\s+)", bg_sec):
        blk = blk.strip()
        if not blk.startswith("#### "):
            continue
        name = blk.splitlines()[0].lstrip("#").strip()

        def _f(lbl: str) -> str:
            mm = re.search(rf"\*\*{re.escape(lbl)}:\*\*\s*([^\r\n]+)", blk)
            return mm.group(1).strip() if mm else ""

        abilities_raw = _f("Ability Scores")
        abilities = [a.strip()[:3].upper() for a in abilities_raw.split(",") if a.strip()]
        feat_str = re.sub(r"\s*\(see\s+\"Feats\"\)", "", _f("Feat"), flags=re.I).strip()
        skills = [s.strip() for s in re.split(r",\s*|\s+and\s+", _f("Skill Proficiencies")) if s.strip()]
        backgrounds.append({
            "name": name,
            "abilities": abilities,
            "feat": feat_str,
            "skills": skills,
            "tool": _f("Tool Proficiency"),
            "equipment": _f("Equipment"),
            "full_markdown": blk,
        })

    sp_sec = txt.split("### Species Descriptions", 1)[-1]
    for blk in re.split(r"\r?\n(?=####\s+)", sp_sec):
        blk = blk.strip()
        if not blk.startswith("#### "):
            continue
        name = blk.splitlines()[0].lstrip("#").strip()
        m_sz = re.search(r"\*\*Size:\*\*\s*([^\r\n]+)", blk)
        m_sp = re.search(r"\*\*Speed:\*\*\s*(\d+)\s*feet", blk, flags=re.I)
        size_txt = m_sz.group(1).strip() if m_sz else "Medium"
        size_low = size_txt.lower()
        size_short = "Medium or Small" if ("medium" in size_low and "small" in size_low) else ("Small" if "small" in size_low else "Medium")
        speed_ft = int(m_sp.group(1)) if m_sp else 30
        m_dv = re.search(r"Darkvision.*?(\d+)\s*feet", blk, flags=re.I | re.S)
        darkvision = int(m_dv.group(1)) if m_dv else 0
        species.append({
            "name": name,
            "size": size_short,
            "size_note": size_txt,
            "speed": speed_ft,
            "darkvision": darkvision,
            "full_markdown": blk,
        })
    return backgrounds, species


def _parse_feats(srd_dir: Path) -> list[dict[str, Any]]:
    path = srd_dir / "feats.md"
    if not path.is_file():
        return []
    txt = path.read_text(encoding="utf-8")
    feats: list[dict[str, Any]] = []
    for blk in re.split(r"\r?\n(?=####\s+)", txt):
        blk = blk.strip()
        if not blk.startswith("#### "):
            continue
        name = blk.splitlines()[0].lstrip("#").strip()
        m_cat = re.search(r"^_([^_\r\n]+)_", "\n".join(blk.splitlines()[1:]), flags=re.M)
        meta = m_cat.group(1).strip() if m_cat else "Feat"
        feats.append({
            "name": name,
            "category": meta,
            "summary": re.sub(r"\s+", " ", blk.split("\n\n", 2)[-1])[:220],
            "full_markdown": blk,
        })
    return feats


def _parse_classes(srd_dir: Path) -> list[dict[str, Any]]:
    path = srd_dir / "classes.md"
    txt = path.read_text(encoding="utf-8") if path.is_file() else ""
    sections: dict[str, str] = {}
    if txt:
        for blk in re.split(r"\r?\n(?=##\s+[A-Z])", txt):
            blk = blk.strip()
            if blk.startswith("## "):
                cname = blk.splitlines()[0].lstrip("#").strip()
                sections[cname] = blk

    classes: list[dict[str, Any]] = []
    for cname, preset in CLASS_BUILD_PRESETS.items():
        full_md = sections.get(cname, f"## {cname}")
        classes.append({
            "name": cname,
            **preset,
            "full_markdown": full_md,
        })
    return classes


def _parse_rules_sections(srd_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse Rules Glossary (conditions + glossary entries) + Playing the Game + Gameplay Toolbox."""
    rules: list[dict[str, Any]] = []
    conditions: list[dict[str, Any]] = []

    glossary_path = srd_dir / "rules-glossary.md"
    if glossary_path.is_file():
        g_txt = glossary_path.read_text(encoding="utf-8")
        for blk in re.split(r"\r?\n(?=####\s+)", g_txt):
            blk = blk.strip()
            if not blk.startswith("#### "):
                continue
            title = blk.splitlines()[0].lstrip("#").strip()
            tag = "Rule"
            m_tag = re.search(r"\[([^\]]+)\]", title)
            if m_tag:
                tag = m_tag.group(1).strip()
            clean_name = re.sub(r"\s*\[[^\]]+\]", "", title).strip()
            body = "\n".join(blk.splitlines()[1:]).strip()
            summary = re.sub(r"\s+", " ", body)[:240]
            entry = {
                "name": clean_name,
                "title": title,
                "category": tag,
                "source": "Rules Glossary",
                "summary": summary,
                "full_markdown": blk,
            }
            rules.append(entry)
            if tag.lower() == "condition":
                conditions.append(entry)

    for fname, label in (("playing-the-game.md", "Playing the Game"), ("gameplay-toolbox.md", "Gameplay Toolbox")):
        p = srd_dir / fname
        if not p.is_file():
            continue
        t = p.read_text(encoding="utf-8")
        for blk in re.split(r"\r?\n(?=##\s+)", t):
            blk = blk.strip()
            if not blk.startswith("## "):
                continue
            title = blk.splitlines()[0].lstrip("#").strip()
            body = "\n".join(blk.splitlines()[1:]).strip()
            rules.append({
                "name": title,
                "title": title,
                "category": label,
                "source": label,
                "summary": re.sub(r"\s+", " ", _strip_tags(body))[:240],
                "full_markdown": blk,
            })

    # Fallback if external SRD repo wasn't found
    if not rules and FALLBACK_UNIVERSAL_RULES.is_file():
        fb = FALLBACK_UNIVERSAL_RULES.read_text(encoding="utf-8")
        for blk in re.split(r"\r?\n(?=##\s+)", fb):
            blk = blk.strip()
            if blk.startswith("## "):
                title = blk.splitlines()[0].lstrip("#").strip()
                rules.append({
                    "name": title,
                    "title": title,
                    "category": "SRD 5.2.1 Universal Rules",
                    "source": "srd_521_universal_rules.md",
                    "summary": re.sub(r"\s+", " ", _strip_tags(blk))[:240],
                    "full_markdown": blk,
                })

    return rules, conditions


# ============================================================================
# 4. Cached Compendium Singleton & Public Query API
# ============================================================================

@lru_cache(maxsize=1)
def load_srd_compendium(srd_dir_str: str | None = None) -> dict[str, Any]:
    """Parse and cache the entire D&D 5e SRD 5.2.1 compendium in memory."""
    if srd_dir_str:
        srd_dir = Path(srd_dir_str)
    elif (BUNDLED_SRD_DIR / "spells.md").is_file():
        srd_dir = BUNDLED_SRD_DIR
    else:
        srd_dir = DEFAULT_SRD_DIR
    spells = _parse_spells(srd_dir)
    monsters = _parse_stat_blocks_from_file(srd_dir / "monsters-A-Z.md", "###", "Monsters A-Z")
    animals = _parse_stat_blocks_from_file(srd_dir / "animals.md", "##", "Animals")
    all_creatures = sorted(monsters + animals, key=lambda c: c["name"].lower())
    weapons, armors = _parse_equipment(srd_dir)
    magic_items = _parse_magic_items(srd_dir)
    backgrounds, species = _parse_origins(srd_dir)
    feats = _parse_feats(srd_dir)
    classes = _parse_classes(srd_dir)
    rules, conditions = _parse_rules_sections(srd_dir)

    return {
        "source_dir": str(srd_dir),
        "available": srd_dir.is_dir(),
        "classes": classes,
        "species": species,
        "backgrounds": backgrounds,
        "feats": feats,
        "weapons": weapons,
        "armors": armors,
        "conditions": conditions,
        "actions": CORE_ACTIONS,
        "skills": SKILLS_TABLE,
        "spells": spells,
        "monsters": all_creatures,
        "magic_items": magic_items,
        "rules": rules,
    }


def get_compendium_bootstrap() -> dict[str, Any]:
    """Return structured builder tables, compact summaries, and counts for `/dnd` startup."""
    comp = load_srd_compendium()
    return {
        "source_dir": comp["source_dir"],
        "available": comp["available"],
        "counts": {
            "classes": len(comp["classes"]),
            "species": len(comp["species"]),
            "backgrounds": len(comp["backgrounds"]),
            "feats": len(comp["feats"]),
            "weapons": len(comp["weapons"]),
            "armors": len(comp["armors"]),
            "conditions": len(comp["conditions"]),
            "actions": len(comp["actions"]),
            "spells": len(comp["spells"]),
            "monsters": len(comp["monsters"]),
            "magic_items": len(comp["magic_items"]),
            "rules": len(comp["rules"]),
        },
        "progression": {
            "proficiency_bonus": PROFICIENCY_BONUS_BY_LEVEL,
            "full_caster_slots": FULL_CASTER_SLOTS,
            "half_caster_slots": HALF_CASTER_SLOTS,
            "warlock_pact_slots": WARLOCK_PACT_SLOTS,
        },
        "classes": [{k: v for k, v in c.items() if k != "full_markdown"} for c in comp["classes"]],
        "species": [{k: v for k, v in s.items() if k != "full_markdown"} for s in comp["species"]],
        "backgrounds": [{k: v for k, v in b.items() if k != "full_markdown"} for b in comp["backgrounds"]],
        "feats": [{k: v for k, v in f.items() if k != "full_markdown"} for f in comp["feats"]],
        "weapons": comp["weapons"],
        "armors": comp["armors"],
        "conditions": [{k: v for k, v in c.items() if k != "full_markdown"} for c in comp["conditions"]],
        "actions": comp["actions"],
        "skills": comp["skills"],
        "campaigns": CAMPAIGN_PRESETS,
        # Lightweight spell & creature summaries for quick dropdowns / autocomplete
        "spells_index": [
            {
                "name": sp["name"],
                "level": sp["level"],
                "school": sp["school"],
                "classes": sp["classes"],
                "casting_time": sp["casting_time"],
                "range": sp["range"],
                "components": sp["components"],
                "has_v": sp["has_v"],
                "has_s": sp["has_s"],
                "has_m": sp["has_m"],
                "costly_or_consumed": sp["costly_or_consumed"],
                "concentration": sp["concentration"],
                "ritual": sp["ritual"],
            }
            for sp in comp["spells"]
        ],
        "monsters_index": [
            {
                "name": m["name"],
                "cr": m["cr"],
                "cr_num": m["cr_num"],
                "ac": m["ac"],
                "hp": m["hp"],
                "init_mod": m["init_mod"],
                "speed": m["speed"],
                "size": m["size"],
                "creature_type": m["creature_type"],
            }
            for m in comp["monsters"]
        ],
    }


def search_compendium(
    category: str = "all",
    query: str = "",
    level: int | None = None,
    cr: str | None = None,
    limit: int = 50,
) -> dict[str, Any]:
    """Filter and return detailed SRD 5.2.1 entries by category, keyword, spell level, or CR."""
    comp = load_srd_compendium()
    cat = (category or "all").strip().lower()
    q_low = (query or "").strip().lower()
    cap = max(1, min(int(limit or 50), 200))
    matches: list[tuple[tuple[int, str], dict[str, Any]]] = []

    def _add(item_cat: str, row: dict[str, Any], haystack: str) -> None:
        if q_low and q_low not in haystack.lower():
            return
        name_low = str(row.get("name") or "").strip().lower()
        if not q_low:
            rank = 3
        elif name_low == q_low:
            rank = 0
        elif name_low.startswith(q_low):
            rank = 1
        elif q_low in name_low:
            rank = 2
        else:
            rank = 3
        matches.append(((rank, name_low), {"compendium_category": item_cat, **row}))

    if cat in ("all", "spells"):
        for sp in comp["spells"]:
            if level is not None and sp["level"] != int(level):
                continue
            _add("spells", sp, f"{sp['name']} {sp['school']} {' '.join(sp['classes'])} {sp['summary']}")

    if cat in ("all", "monsters"):
        for m in comp["monsters"]:
            if cr not in (None, "", "all") and str(m["cr"]) != str(cr).strip():
                continue
            _add("monsters", m, f"{m['name']} {m['creature_type']} {m['size']} cr {m['cr']}")

    if cat in ("all", "magic_items"):
        for mi in comp["magic_items"]:
            _add("magic_items", mi, f"{mi['name']} {mi['category']} {mi['rarity']} {mi['summary']}")

    if cat in ("all", "equipment"):
        for w in comp["weapons"]:
            _add("weapons", w, f"{w['name']} {w['category']} {w['properties']} {w['mastery']}")
        for a in comp["armors"]:
            _add("armors", a, f"{a['name']} {a['category']} {a['ac_formula']}")

    if cat in ("all", "rules"):
        for r in comp["rules"]:
            _add("rules", r, f"{r['name']} {r['category']} {r['summary']}")

    if cat in ("all", "classes"):
        for c in comp["classes"]:
            _add("classes", c, f"{c['name']} {c['subclass']} {c['primary']}")

    if cat in ("all", "feats"):
        for f in comp["feats"]:
            _add("feats", f, f"{f['name']} {f['category']} {f['summary']}")

    if cat in ("all", "origins"):
        for s in comp["species"]:
            _add("species", s, f"{s['name']} {s['size']} species")
        for b in comp["backgrounds"]:
            _add("backgrounds", b, f"{b['name']} {b['feat']} {' '.join(b['skills'])}")

    if q_low:
        matches.sort(key=lambda item: item[0])
    results = [item[1] for item in matches[:cap]]

    return {
        "category": cat,
        "query": query,
        "count": len(results),
        "results": results,
    }


def _lookup_named_entry(items: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
    target = (name or "").strip().lower()
    if not target:
        return None
    for row in items:
        if str(row.get("name") or "").strip().lower() == target:
            return row
    return None


def get_spell_by_name(name: str) -> dict[str, Any] | None:
    """Return full parsed SRD 5.2.1 spell entry matching name (case-insensitive)."""
    return _lookup_named_entry(load_srd_compendium()["spells"], name)


def get_weapon_by_name(name: str) -> dict[str, Any] | None:
    """Return full parsed SRD 5.2.1 weapon entry matching name (case-insensitive)."""
    return _lookup_named_entry(load_srd_compendium()["weapons"], name)


def get_monster_by_name(name: str) -> dict[str, Any] | None:
    """Return full parsed SRD 5.2.1 monster or animal stat block matching name."""
    return _lookup_named_entry(load_srd_compendium()["monsters"], name)

