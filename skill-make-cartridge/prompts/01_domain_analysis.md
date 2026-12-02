# Prompt 01: Low-Context Domain Analysis

**Purpose:** Extract domain invariants, edge-case failure modes, and trigger conditions from user instructions without cluttering context.

---

## Instructions for Agent
Run the following structured reasoning internally or with an LLM prompt when designing a new cartridge:

```text
You are an expert cognitive invariant engineer designing a LUMEN Domain Cartridge.
Given the target domain description:
{{DOMAIN_DESCRIPTION}}

Extract the following minimal specification:
1. Cartridge ID (snake_case, e.g. "robot_arm_safety")
2. Display Name (Human-readable title)
3. Domain Category (e.g. "Robotic Kinematics", "Financial Compliance", "Medical Triage")
4. Solves (1 sentence explaining what critical safety or invariant failure this solves)
5. 6-12 Trigger Keywords (Specific tokens found in state queries that must route to this cartridge)
6. 4-8 Core Invariant Concepts:
   - What preconditions must hold?
   - What physical or logical interlocks exist?
   - What actions must be hard-vetoed when invariants break?
```

**Output format:** Return concise YAML or bullet points matching the questions above. Avoid conversational filler.
