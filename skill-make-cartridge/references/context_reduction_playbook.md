# Context-Reduction Playbook for Cartridge Creation

When agents create LUMEN Cartridges, they often waste tens of thousands of context tokens reading large codebase files (`src/lumen/core/cartridge.py`, `pou_surgeon.py`, `decision_engine.py`, `LUMEN-PRD.md`).

This playbook defines the **Zero-Context Protocol** to synthesize, compile, and verify a complete, production-grade cartridge in fewer than **1,500 prompt tokens**.

---

## 1. The Three Golden Rules of Low-Context Operation

1. **NEVER read large core files:**
   - Do NOT read `src/lumen/core/cartridge.py` (3,600+ lines).
   - Do NOT read `benchmarks/pou_surgeon.py` (800+ lines).
   - Do NOT read `LUMEN-PRD.md` (1,000+ lines).
   - Everything you need is encapsulated in `skill-make-cartridge/templates/` and `scripts/make_cartridge.py`.

2. **Rely on the Compiler Script:**
   - The CLI `python skill-make-cartridge/scripts/make_cartridge.py` handles:
     - Embedding extraction and Gram-Schmidt orthogonalization
     - Safetensors tensor packing and BF16 validation
     - Cellular Automata matrix synthesis
     - Badge image generation (`cartridge.jpg`)
     - Validation against zero-FP16 rules and dimension checks

3. **Follow the 4-Phase Micro-Turn Workflow:**
   - **Phase 1: Invariant Identification** (Low-context prompt)
   - **Phase 2: File Synthesis** (Fill 4 clean template files)
   - **Phase 3: Automated Compilation** (Single shell command)
   - **Phase 4: Validation & Micro-Testing** (Automated pass/fail assertion)

---

## 2. Token Comparison

| Approach | Context Tokens Consumed | Turn Count | Risk of Hallucination |
| :--- | :--- | :--- | :--- |
| **Traditional Ad-Hoc** | 45,000 - 80,000 | 8 - 14 | High (FP16 leakage, CA shape mismatch, broken imports) |
| **Skill-Assisted (This Skill)** | **< 2,500** | **2 - 3** | **Zero (Strict CLI compiler & schema validation)** |

---

## 3. Minimal Information Checklist

To make any cartridge, the agent only needs to answer **5 concise questions**:
1. **Domain & ID:** What is the snake_case ID and category? (e.g. `drone_safety`, `Robotics`)
2. **Trigger Keywords:** What 5-10 terms trigger this domain?
3. **Primary PoUs (4 to 12):**
   - Symbol & Name (e.g. `P1: BatteryDepleted`, `P2: ObstacleProximity`)
   - Role (`sensor`, `precondition`, `inhibitor`, `mutator`)
   - 2 positive examples & 1 negative example
   - Veto targets (which option tokens to block)
4. **CA Coupling Rules:**
   - Which PoU excites another? (e.g., $P_1 \to P_4 = +0.95$)
   - Which PoU inhibits another? (e.g., $P_3 \to P_1 = -1.00$)
5. **AMC Outcomes:**
   - Transient checkpoints and absorbing decision sinks (e.g., `ABORT_LANDING`, `PROCEED_MISSION`).

---

## 4. One-Shot Command Summary

```bash
# 1. Scaffold a fresh cartridge directory with valid template files
python skill-make-cartridge/scripts/make_cartridge.py scaffold my_cartridge --domain "Robotics" --name "Drone Safety"

# 2. Compile BF16 probes, CA patch, and badge image
python skill-make-cartridge/scripts/make_cartridge.py compile cartridges/my_cartridge

# 3. Validate files, tensor dimensions, BF16 strictness, and zero FP16
python skill-make-cartridge/scripts/make_cartridge.py validate cartridges/my_cartridge

# 4. Test execution against sample queries
python skill-make-cartridge/scripts/make_cartridge.py test cartridges/my_cartridge

# OR run all steps in one go:
python skill-make-cartridge/scripts/make_cartridge.py all cartridges/my_cartridge
```
