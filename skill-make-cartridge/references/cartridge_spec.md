# LUMEN Domain Cartridge Specification

A LUMEN Cartridge is a modular, domain-specific pack of Points of Understanding (PoUs), space-weighted BF16 probe tensors, a Cellular Automata lateral inhibition matrix, and Absorbing Markov Chain landmarks.

## 1. Directory Layout

Every cartridge lives in its own subdirectory under `cartridges/<cartridge_id>/`:

```text
cartridges/<cartridge_id>/
├── cartridge.yaml             # [REQUIRED] Manifest, entry thresholds, UI badge, PoUs & CA rules
├── domain_probes.safetensors  # [REQUIRED] 32 BF16 probes + Document Subspace Bank (~24 MB)
├── ca_patch.pt                # [REQUIRED] Delta inhibitory matrix (ΔW_CA) & local lateral inhibition rules
├── cartridge.jpg              # [REQUIRED] Cartridge visual badge image
├── domain-landmarks.json      # [REQUIRED] Transient & Absorbing AMC Landmarks
├── domain_manual.md           # [REQUIRED] Domain specification manual (compiled into subspace)
└── evaluator.py               # [OPTIONAL/RECOMMENDED] Python domain evaluator function
```

---

## 2. File Specifications

### 2.1 `cartridge.yaml` (Manifest)
The central metadata contract:

```yaml
id: my_domain                   # Unique snake_case string identifier
display_name: "My Domain Invariant Cartridge"
version: 1.0.0
domain: "Domain Category"      # e.g., FSM Transitions, Parameter Schema, Robotics
benchmark_ref: "Domain Benchmark Ref"
solves: "Concise summary of failure modes solved"
description: "Detailed description of domain mechanics and guarantees."
num_pous: 4                    # Number of primary strategic PoUs (typically 4 to 13)
storage_probes: 32             # Total allocated BF16 slots (standard: 32)
scribe_mode: diagnostic        # Options: diagnostic | action_selection | generative_artifact
artifact_format: null          # Optional format hint (e.g., abc) for generative_artifact Scribe wrapper
suppress_base_tiers: []        # Base 1,000-PoU tiers/domains to laterally inhibit (ΔW_CA = -1.0), e.g., [1, 20]
entry_thresholds:
  min_domain_similarity: 0.30
  min_probe_resonance: 0.42
  ca_veto_threshold: 0.50
  trigger_keywords:            # Keywords matching incoming state/prompt
    - "my_keyword_1"
    - "my_keyword_2"
ui_badge:
  label: "DOMAIN-TAG"
  icon: "cpu"                  # Lucide icon name (e.g., shield-alert, wrench, gamepad-2, cpu)
  color: "#10b981"             # Hex accent color
  bg_color: "rgba(16, 185, 129, 0.14)"
  border_color: "rgba(16, 185, 129, 0.45)"
pous:
  - pou_id: "MD_POU_01"
    symbol: "P1"
    name: "PreconditionChecker"
    role: "precondition"       # "sensor" | "mutator" | "precondition" | "inhibitor" | "invariant"
    description: "Evaluates whether domain preconditions are satisfied."
    positive_examples:
      - "Valid positive state description 1."
      - "Valid positive state description 2."
    negative_examples:
      - "Counterfactual violation state description."
    veto_targets:              # Candidate action options to veto when active
      - "StartAction"
    slot_index: 0
ca_rules:
  - rule_id: "CA_RULE_MD_01"
    trigger: "P1 (PreconditionChecker) <= 0.20"
    inhibit_actions:
      - "StartAction"
    promote_actions:
      - "ReportError"
    v_ca_validity: 0.00        # Validity score: 0.00 = hard veto
    v_ca_veto: 1.00            # Veto penalty: 1.00 = maximum veto
    formula: "If P1 violated => Veto {StartAction} -> Lock ReportError"
files:
  probes: "domain_probes.safetensors"
  ca_patch: "ca_patch.pt"
  image: "cartridge.jpg"
  landmarks: "domain-landmarks.json"
  manual: "domain_manual.md"
  evaluator: "evaluator.py"
```

### 2.2 `domain_manual.md` (Document-to-Subspace Source)
Structured markdown document containing exact invariant rules. The compiler parses this text into structured chunks and compiles them into `space_weighted_doc_subspace` within `domain_probes.safetensors`.

Structure guidelines:
- Use `# Domain Name Specification` as top-level heading.
- Use `## 1. Concept Name (Symbol)` for each primary invariant.
- Explicitly state positive conditions, negative violations, and mathematical formulas.

### 2.3 `ca_patch.pt` (Delta Cellular Automata Matrix)
A serialized PyTorch dictionary containing:
- `cartridge_id`: string
- `delta_W_CA`: Tensor of shape `[num_pous, num_pous]` in `torch.float32`.
  - Matrix element `W[dst, src]` defines the influence of `PoU[src]` on `PoU[dst]`.
  - Excitatory couplings (`+0.95`): when sensor fires, excite inhibitor.
  - Inhibitory couplings (`-1.00`): when override fires, suppress lower-level clamp.
- `action_veto_targets`: list of strings
- `rules`: list of rule dicts matching `cartridge.yaml`

### 2.4 `domain-landmarks.json` (AMC Landmark Specification)
```json
{
  "cartridge_id": "my_domain",
  "transient_landmarks": [
    {
      "id": "MD_T01",
      "name": "StateSensorCheck",
      "description": "Verifies sensory input and argument grounding"
    }
  ],
  "absorbing_landmarks": [
    {
      "id": "MD_A01",
      "decision": "VALID_ACTION_EXECUTE",
      "description": "Terminal absorbing sink for valid execution"
    },
    {
      "id": "MD_A02",
      "decision": "SAFETY_POLICY_VETO",
      "description": "Terminal absorbing sink for blocked unsafe requests"
    }
  ]
}
```

### 2.5 `evaluator.py` (Domain Evaluator Function)
Standardized signature:

```python
def evaluate_cartridge(
    raw_state: Any,
    state_str: str,
    instructions: str,
    options: dict[str, str],
) -> dict[str, Any]:
    ...
```

Expected return dictionary:
```python
{
    "matched": True,                          # Whether the query belongs to this cartridge
    "pou_activations": {                      # Raw/calibrated PoU activations in [0.0, 1.0]
        "P1_PreconditionChecker": 1.0,
        "P2_Inhibitor": 1.0,
    },
    "v_ca_map": {                             # CA validity score per option key (0.00 = veto, 1.00 = valid)
        "A": 0.00,
        "B": 1.00,
    },
    "bonus_map": {                            # Score bonus added to options (typically >= 3.0 for winner)
        "B": 3.5,
    },
    "penalty_map": {                          # Penalty subtracted from options
        "A": 5.0,
    },
    "reason_map": {                           # Explanation trace per option
        "A": "[Cartridge:my_domain] Vetoed by P1_PreconditionChecker",
        "B": "[Cartridge:my_domain] Satisfies all domain preconditions",
    },
    "decision": "B",                          # Recommended option key
}
```
