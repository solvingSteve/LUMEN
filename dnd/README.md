# LUMEN D&D 5e (SRD 5.2.1) — Single-Player Adventure & DM Studio

A self-contained, repo-extractable D&D 5e (2024) single-player interactive fiction engine powered by **Project LUMEN**, the **`DnD_SRD_521_DM`** neuro-symbolic cartridge, **Gemma 4 26B A4B**, and the full **SRD 5.2.1** Markdown rules repository.

## Folder Architecture

```text
dnd/
├── README.md                     # Standalone overview & CC-BY-4.0 attribution
├── data/
│   └── srd-5.2.1/                # Bundled official D&D 5e SRD 5.2.1 Markdown files (16 files)
├── engine/
│   ├── rules_filter.py           # Strict SRD spell/weapon/action legality filter
│   ├── party_generator.py        # Guided character math, 4 worlds, AI partner & squad generator
│   └── dm_orchestrator.py        # Guided Myst-style DM turn runner backed by LUMEN + Gemma 4
└── web/
    ├── index.html                # Title & Continue Adventure Hub (/dnd)
    ├── character-creation.html   # Guided 5-step hero & squad builder (/dnd/create)
    ├── singleplayer.html         # Calm Myst-style single-player adventure UI (/dnd/play)
    ├── dm-settings.html          # AI DM settings, Dimmer Board telemetry & compendium (/dnd/dm)
    └── shared/
        ├── dnd-theme.css         # Shared accessible styling (dark obsidian & gold)
        └── dnd-client.js         # Shared state, Save/Load modal, popover toasts, API helpers
```

*(For power-user tabletop control, the multi-column Dungeon Master Workbench remains available at `/dnd.html` and `/dnd/workbench`.)*

## How the 3 Layers Work Together

1. **SRD 5.2.1 Markdown Data (`dnd/data/srd-5.2.1/`)** supplies every exact rule, spell stat block (340 spells), monster/animal stat block (330 creatures), weapon mastery (38 weapons), armor, magic item, feat, class, background, and species.
2. **Project LUMEN + `DnD_SRD_521_DM` Cartridge** compiles the universal D&D rules (`Playing the Game`, `Combat`, `Spellcasting`, `Conditions`, `Hazards`, `Exhaustion`) alongside LUMEN's 1,000 physics Points of Understanding (PoUs) so illegal moves and impossible physics are deterministically vetoed before narration.
3. **Gemma 4 26B A4B (Output Scribe)** narrates the living world, NPCs, puzzles, and AI companions inside those guardrails—or falls back seamlessly to deterministic rule-faithful narration when running with `--skip-gemma4`.

## Launching Inside Project LUMEN

```powershell
# Full mode (with Gemma 4 26B A4B Scribe)
.\.venv\Scripts\python.exe web\app.py

# Deterministic white-box rules/story mode (no GGUF load)
.\.venv\Scripts\python.exe web\app.py --skip-gemma4
```

Then open **http://127.0.0.1:8090/dnd**.

---

## Attribution & License (SRD 5.2.1)

Dungeons & Dragons, D&D, and their respective logos are trademarks of Wizards of the Coast LLC.

`dnd/data/srd-5.2.1/` contains material from the System Reference Document 5.2.1, which is © 2024 Wizards of the Coast LLC and used under the **Creative Commons Attribution 4.0 International License (CC-BY-4.0)**.
