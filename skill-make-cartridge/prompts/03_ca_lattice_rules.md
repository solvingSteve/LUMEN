# Prompt 03: Cellular Automata Lattice & AMC Formulation

**Purpose:** Formulate the lateral inhibition rules, coupling weights, and Absorbing Markov Chain landmarks.

---

## Instructions for Agent
Use this prompt to generate `ca_rules`, coupling weights for $\Delta W_{\text{CA}}$, and `domain-landmarks.json`:

```text
Given the PoUs:
{{POU_LIST}}

1. Define 2-4 Cellular Automata Lateral Inhibition Rules:
   - rule_id: e.g. "CA_RULE_DOM_01"
   - trigger: Condition on PoU activation (e.g. "P1 (InterlockActive) >= 0.55" or "P2 <= 0.20")
   - inhibit_actions: List of action option strings to clamp to validity 0.00
   - promote_actions: List of safe fallback action strings to lock
   - v_ca_validity: 0.00
   - v_ca_veto: 1.00
   - formula: Explicit logical rule string

2. Define the Delta CA Coupling Matrix (ΔW_CA) couplings:
   - Identify which PoU excites which: [dst, src] = +0.95 (e.g. Sensor P1 excites Inhibitor P4)
   - Identify which PoU inhibits which: [dst, src] = -1.00 (e.g. PolarityFlip P6 inhibits ThreatClamps P1..P4)

3. Define Absorbing Markov Chain Landmarks:
   - 2-4 Transient Landmarks: Intermediate sensor/evaluator verification states.
   - 2-4 Absorbing Landmarks: Terminal decision sinks (e.g. "EXECUTE_NORMAL", "VETO_SAFETY_LOCK", "RETRY_PRECONDITION").
```

**Output format:** Return structured YAML for `ca_rules`, the list of non-zero matrix couplings, and JSON for `domain-landmarks.json`.
