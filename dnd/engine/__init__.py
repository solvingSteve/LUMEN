"""Rules filtering, AI party generation, and guided DM orchestration modules."""

from dnd.engine.dm_orchestrator import DEFAULT_DM_SETTINGS, run_guided_dm_turn
from dnd.engine.party_generator import (
    BEGINNER_CLASS_GUIDE,
    WORLD_PRESETS,
    build_legal_hero,
    create_adventure_campaign,
    generate_companions,
)
from dnd.engine.rules_filter import (
    compute_spell_slots_max,
    evaluate_legal_actions,
    filter_class_spells,
    max_spell_level_for_character,
)

__all__ = [
    "BEGINNER_CLASS_GUIDE",
    "DEFAULT_DM_SETTINGS",
    "WORLD_PRESETS",
    "build_legal_hero",
    "compute_spell_slots_max",
    "create_adventure_campaign",
    "evaluate_legal_actions",
    "filter_class_spells",
    "generate_companions",
    "max_spell_level_for_character",
    "run_guided_dm_turn",
]
