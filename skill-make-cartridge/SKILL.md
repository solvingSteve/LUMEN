---
name: make-cartridge
description: Create, compile, validate, and test modular LUMEN Domain Cartridges using Space-Weighted Programming. Guides AI agents to synthesize PoU models, CA lateral inhibition lattices, and safetensors probes with minimal context overhead.
---

# LUMEN Cartridge Creation Skill (Space-Weighted PoU Programming)

This skill provides an automated, low-context engineering protocol for creating modular **LUMEN Cartridges**. 

A Cartridge upgrades LUMEN to perform deterministic invariant reasoning over a specific domain:
- Evaluates 4 to 12+ primary Points of Understanding (PoUs) backed by 32 specialized BF16 probes in `<2.0 ms`.
- Compiles domain manuals into resident GPU subspace tensors (`space_weighted_doc_subspace`), replacing external RAG databases.
- Enforces transitive prerequisite inhibition and action vetoes via a 5-tick Lateral Inhibition Cellular Automata Lattice ($\Delta W_{\text{CA}}$).
- Traps decisions analytically into terminal absorbing sinks using Absorbing Markov Chains (AMCs).

---

## The Low-Context Agent Protocol (Zero-Waste Workflow)

> [!IMPORTANT]
> **Context Reduction Mandate:**
> Do NOT read `src/lumen/core/cartridge.py` (3,600+ lines), `benchmarks/pou_surgeon.py` (800+ lines), or `LUMEN-PRD.md`.
> Everything required to synthesize and verify a cartridge is self-contained in this skill's scripts, templates, and prompts.

Follow this 4-step sequence to build any cartridge in under **1,500 prompt tokens**:

```mermaid
flowchart TD
    A["1. Invariant Analysis<br/><i>(prompts/01_domain_analysis.md)</i>"] --> B["2. Scaffold Cartridge<br/><i>(scripts/make_cartridge.py scaffold)</i>"]
    B --> C["3. Customize Invariants & Evaluator<br/><i>(cartridge.yaml & evaluator.py)</i>"]
    C --> D["4. Compile, Validate & Test<br/><i>(scripts/make_cartridge.py all)</i>"]
```

---

## Step-by-Step Instructions

### Step 1: Invariant Identification (Phase 1 Prompt)
When given a target domain (e.g. robotic safety, trading risk, home automation, tool calling), use [prompts/01_domain_analysis.md](prompts/01_domain_analysis.md) to extract:
1. `cartridge_id`: Unique snake_case string (e.g., `drone_flight_safety`).
2. `domain`: Domain title (e.g., `UAV Kinematics`).
3. `trigger_keywords`: 6–10 tokens routing queries to this cartridge.
4. `pous`: 4–8 primary PoUs classified by role:
   - `sensor`: Environmental/state triggers (e.g., `ObstacleProximity`).
   - `precondition`: Operational prerequisites (e.g., `BatteryAboveThreshold`).
   - `mutator`: Multi-step state accumulator (e.g., `AltitudeDeltaTracker`).
   - `inhibitor`: Direct action veto link (e.g., `VetoForwardThrust`).
   - `invariant`: Preserved physical/systemic law (e.g., `PayloadMassLimit`).

### Step 2: Scaffold Files
Run the scaffolding command to generate a pre-configured directory:

```bash
python skill-make-cartridge/scripts/make_cartridge.py scaffold <cartridge_id> --domain "<Domain>" --name "<Display Name>" --num-pous 4
```

This creates `cartridges/<cartridge_id>/` with 4 initial files:
- `cartridge.yaml` (Manifest)
- `domain_manual.md` (Document Subspace Source)
- `domain-landmarks.json` (AMC Landmark Specifications)
- `evaluator.py` (Domain Evaluator Function)

### Step 3: Populate Domain Specifics
Edit the generated files to reflect the domain:
1. **`cartridge.yaml`**: Update positive/negative examples, trigger keywords, and `ca_rules`. (See [templates/cartridge.yaml.template](templates/cartridge.yaml.template)).
2. **`domain_manual.md`**: Define markdown sections with `#` and `##` headings. Space-Weighted Programming compiles these sections into `space_weighted_doc_subspace` BF16 tensors.
3. **`domain-landmarks.json`**: Define 2-4 transient check landmarks and 2-4 terminal absorbing decision sinks.
4. **`evaluator.py`**: Implement deterministic option scoring and veto logic in `evaluate_<id>_cartridge` (or `evaluate_cartridge`).

### Step 4: Compile, Validate, and Test (Single Command)
Run the turnkey compilation pipeline:

```bash
python skill-make-cartridge/scripts/make_cartridge.py all cartridges/<cartridge_id>
```

This command automatically executes:
1. **Analytical Compilation:**
   - Projects trajectories into shared metric space ($W_k, W_v$).
   - Computes 4-slot Gram-Schmidt orthogonalized query vectors per probe.
   - Generates outer-product slot interaction tensors $[32, 4, 768, 128]$ in native BF16 (`domain_probes.safetensors`, `~24 MB`).
   - Synthesizes the Cellular Automata delta matrix ($\Delta W_{\text{CA}} \in \mathbb{R}^{N \times N}$) in `ca_patch.pt`.
   - Generates the cartridge artwork badge `cartridge.jpg`.
2. **Strict Validation:**
   - Checks presence of all 5 mandatory files.
   - Asserts tensor shapes: `invariant_queries` is `(32, 4, 768)`, `slot_weight` is `(32, 4, 768, 128)`.
   - Enforces **Strict BF16 / Zero FP16**: Fails immediately if any tensor is `torch.float16`.
3. **Execution & Settling Test:**
   - Loads the cartridge via `LumenCartridge.load()`.
   - Executes a synthetic forward pass through the 32 BF16 probes.
   - Checks 5-tick CA lateral inhibition steady-state settling.

---

## Cartridge File Specification

| File | Purpose | Size / Format |
| :--- | :--- | :--- |
| `cartridge.yaml` | Manifest, entry thresholds, UI badge styling, PoU specs & CA rules | YAML text |
| `domain_probes.safetensors` | 32 BF16 probes + Document Subspace Bank (Strictly no FP16!) | ~24 MB Safetensors |
| `ca_patch.pt` | Delta inhibitory matrix ($\Delta W_{\text{CA}}$) for 5-tick lateral inhibition | PyTorch dict |
| `domain-landmarks.json` | Transient checkpoints and absorbing decision sinks for AMCs | JSON text |
| `domain_manual.md` | Domain invariant specification compiled into subspace (RAG replacement) | Markdown text |
| `cartridge.jpg` | Visual badge cover artwork | JPEG image |
| `evaluator.py` | Standalone Python domain evaluator function | Python script |

---

## Quick Testing

To test arbitrary problem payloads against any cartridge, use `quick_eval.py`:

```bash
python skill-make-cartridge/scripts/quick_eval.py <cartridge_id> \
  --state "Sensor readings: door is open, battery 98%" \
  --instructions "Select the controller action." \
  --options "A=StartCycle immediately;B=Safe hold and lock until door latched"
```

Expected output:
```json
{
  "cartridge_id": "home_appliances",
  "matched": true,
  "pou_activations": {
    "P1_InterlockActive": 1.0
  },
  "v_ca_map": {
    "A": 1.0,
    "B": 0.0
  },
  "bonus_map": {
    "B": 3.5
  },
  "decision": "B"
}
```

---

## Detailed References and Tooling

- **Mathematical Foundations:** [references/space_weight_programming.md](references/space_weight_programming.md)
- **File & Schema Specification:** [references/cartridge_spec.md](references/cartridge_spec.md)
- **Context-Reduction Playbook:** [references/context_reduction_playbook.md](references/context_reduction_playbook.md)
- **Turn-by-Turn Prompts:**
  - [prompts/01_domain_analysis.md](prompts/01_domain_analysis.md)
  - [prompts/02_pou_formulation.md](prompts/02_pou_formulation.md)
  - [prompts/03_ca_lattice_rules.md](prompts/03_ca_lattice_rules.md)
  - [prompts/04_evaluator_synthesis.md](prompts/04_evaluator_synthesis.md)
- **Templates:**
  - [templates/cartridge.yaml.template](templates/cartridge.yaml.template)
  - [templates/domain_manual.md.template](templates/domain_manual.md.template)
  - [templates/domain-landmarks.json.template](templates/domain-landmarks.json.template)
  - [templates/evaluator.py.template](templates/evaluator.py.template)
- **Core Automation Scripts:**
  - [scripts/make_cartridge.py](scripts/make_cartridge.py)
  - [scripts/quick_eval.py](scripts/quick_eval.py)
