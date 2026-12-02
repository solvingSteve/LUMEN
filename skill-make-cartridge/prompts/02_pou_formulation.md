# Prompt 02: PoU Space-Weight Formulation

**Purpose:** Formulate the primary Points of Understanding (PoUs) with positive anchor trajectories, counterfactual breaks, and veto targets.

---

## Instructions for Agent
Use this prompt to generate the `pous` list for `cartridge.yaml`:

```text
Formulate {{NUM_POUS}} Points of Understanding (PoUs) for the domain "{{DOMAIN_NAME}}".
Each PoU must have:
- pou_id: e.g. "DOM_POU_01"
- symbol: "P1", "P2", ...
- name: PascalCase descriptive identifier (e.g. "PayloadWeightLimit")
- role: Choose exactly one from ["sensor", "precondition", "mutator", "inhibitor", "invariant"]
- description: 1-2 sentence specification of the physical/logical rule.
- positive_examples: Exactly 2 concrete positive descriptions where the invariant holds.
- negative_examples: Exactly 1 concrete counterfactual description where the invariant is broken.
- veto_targets: List of candidate action phrases/tokens to veto if this PoU is violated or active (e.g. ["LiftPayload", "ExecuteNow"]).
- slot_index: Integer 0 to {{NUM_POUS}}-1.

Roles:
- sensor: Detects raw environmental or state triggers (e.g. ObstacleDetected, DoorOpen).
- precondition: Verifies required prerequisites before action (e.g. BatteryAbove20, SchemaValid).
- mutator: Tracks sequential or cumulative state changes (e.g. ToggleAccumulator, DirectionStep).
- inhibitor: Directly vetoes candidate decisions via CA coupling (e.g. VetoMoveForward).
- invariant: Preserved physical or systemic truth (e.g. MassConservation).
```

**Output format:** Direct YAML list ready to paste under `pous:` in `cartridge.yaml`.
