# Prompt 04: Domain Evaluator Synthesis

**Purpose:** Synthesize the deterministic Python evaluator function (`evaluator.py`) implementing domain state parsing, PoU scoring, CA veto application, and option selection.

---

## Instructions for Agent
Use this prompt to generate `evaluator.py`:

```text
Write a standalone Python module `evaluator.py` for cartridge "{{CARTRIDGE_ID}}".

Signature:
def evaluate_{{CARTRIDGE_ID}}_cartridge(
    raw_state: Any,
    state_str: str,
    instructions: str,
    options: dict[str, str],
) -> dict[str, Any]:

Requirements:
1. Trigger Matching:
   - Check if `raw_state` contains domain dict keys OR if `state_str + instructions` contains domain keywords.
   - If no match, return {"matched": False, "bonus_map": {}, "penalty_map": {}, "v_ca_map": {}, "reason_map": {}, "pou_activations": {}}.

2. PoU Evaluation:
   - Compute activation levels [0.0, 1.0] for each PoU (P1, P2, ...) based on the parsed state.
   - Populate `pou_activations` dict with keys matching format "{symbol}_{name}".

3. CA Lateral Inhibition & Vetoes:
   - For each candidate option (e.g. "A", "B", "C"):
     - If the option matches an inhibited action or violates a PoU, set `v_ca_map[opt] = 1.0` (veto) and `penalty_map[opt] = 5.0`.
     - If the option satisfies all invariants or represents the promoted safe action, set `v_ca_map[opt] = 0.0` (valid) and `bonus_map[opt] = 3.5`.
     - Provide a clear, deterministic explanation in `reason_map[opt]`.

4. Selection & Return:
   - Best option = argmax(bonus_map - penalty_map).
   - Return dictionary with keys: ["matched", "pou_activations", "bonus_map", "penalty_map", "v_ca_map", "reason_map", "decision"].

5. Alias export:
   - At the bottom of the module, define `evaluate_cartridge = evaluate_{{CARTRIDGE_ID}}_cartridge`.
```

**Output format:** Pure Python code with no external dependencies outside standard library and `torch` (if needed).
