# Project LUMEN: Deterministic Invariant Reasoning Engine

Project LUMEN is an upstream, white-box concept-bottleneck reasoning engine designed for real-time deterministic verification and cognitive invariant checking on NVIDIA GPUs.

LUMEN can be imported cleanly as an independent upstream Python library inside other services, agent frameworks, or decision pipelines.

<p align="center">
  <a href="https://www.youtube.com/watch?v=G0aML-3515c">
    <img src="web/LUMEN-TV.jpg" alt="Watch the LUMEN Walkthrough on YouTube" width="760" />
  </a>
  <br />
  <a href="https://www.youtube.com/watch?v=G0aML-3515c">
    <img src="https://img.shields.io/badge/Watch%20on%20YouTube-LUMEN%20Walkthrough-FF0000?style=for-the-badge&logo=youtube&logoColor=white" alt="Watch on YouTube" />
  </a>
</p>

---

## Key Modules

- **`lumen.core.BatchedPoUBank`** (`from lumen.core import BatchedPoUBank`):
  Evaluates up to 1,000 Points of Understanding (Pre-K to Grade 12) via fused `torch.bmm` and `torch.einsum` relational cross-attention in `<2.0 ms`.
- **`lumen.core.CellularAutomataLattice`** (`from lumen.core import CellularAutomataLattice`):
  5-tick coupled Cellular Automata Mind Loop enforcing transitive developmental prerequisite inhibition ($W_{\text{CA}}$).
- **`lumen.core.AMCEngine`** / **`AbsorbingMarkovChainSolver`** (`from lumen.core import AMCEngine`):
  Analytical GPU Absorbing Markov Chain solver over 85 transient and 15 absorbing landmarks with a smooth Boltzmann entropy tripwire ($w_{\text{AMC}}(H_m)$).
- **`lumen.api.systemone`** (`from lumen.api.systemone import execute_systemone`):
  Pure System 1 invariant decision endpoints for JevBench, Decision Index, and counterfactual hypothesis testing.
- **`lumen.core.CartridgeManager`** (`from lumen.core import CartridgeManager, LumenCartridge`):
  Modular domain cartridges (32 specialized BF16 probes, `ca_patch.pt` lateral inhibition, and AMC landmarks).
- **`lumen.config`** (`from lumen.config import get_config`):
  Centralized path resolution, model symlink detection, and configuration management.

---

## Installation

### Standard Editable Install
Install LUMEN into your active Python environment in editable mode:

```bash
git clone https://github.com/.../project_lumen.git
cd project_lumen
pip install -e .
```

Or using `uv`:
```bash
uv pip install -e .
```

With development dependencies:
```bash
pip install -e ".[dev]"
```

---

## Directory Structure

```
project_lumen/
├── pyproject.toml              # Declares lumen package
├── config/
│   └── settings.yaml           # Model paths, hardware & AMC/CA settings
├── cartridges/                 # Modular domain cartridges (from HF: solvingSteve/LUMEN)
├── models/                     # Local model weights (override root with LUMEN_MODELS_DIR)
│   ├── embeddings/
│   │   └── embeddinggemma-2-onnx/
│   │       ├── model.onnx
│   │       ├── model.onnx_data
│   │       └── tokenizer.json  # (+ config/processor JSONs)
│   ├── gemma-4-26B-A4B-it-qat-UD-Q4_K_XL/   # Optional System 2 oracle (configurable in settings.yaml)
│   │   ├── gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf
│   │   ├── mmproj-BF16.gguf
│   │   └── model-calibration.json
│   └── pou_probes/             # LUMEN 1,000-PoU bank (from HF: solvingSteve/LUMEN)
│       ├── pou_bank_1000.safetensors
│       └── LICENSE
└── src/
    └── lumen/
        ├── __init__.py         # Package root exports
        ├── config.py           # Configuration loader & path resolution
        ├── core/
        │   ├── __init__.py     # Core engine exports (BatchedPoUBank, etc.)
        │   ├── pou_bank.py     # BatchedPoUBank (torch.bmm / einsum)
        │   ├── ca_lattice.py   # 5-Tick Lateral Inhibition Lattice
        │   ├── amc_engine.py   # Absorbing Markov Chain solver
        │   ├── embedder.py     # EmbeddingGemma 2 BF16 extractor
        │   ├── decision_engine.py # Decision Engine & hypothesis tester
        │   └── pipeline.py     # End-to-end LUMEN pipeline
        ├── api/
        │   ├── __init__.py     # API exports
        │   └── systemone.py    # Pure LUMEN /systemone endpoints
        ├── oracle/             # Gemma 4 LLM engine
        └── storage/            # Blackboard DB persistence
```

- **`models/pou_probes/` & `cartridges/`:** Download directly from Hugging Face (`hf download solvingSteve/LUMEN --local-dir .`).
- **`models/embeddings/embeddinggemma-2-onnx/` & `models/gemma-4-.../`:** Third-party base models placed in `models/` (or pointed to via `config/settings.yaml` or the `LUMEN_MODELS_DIR` environment variable). Gemma 4 is optional if running in fast white-box mode (`--skip-gemma4`).

---

## Usage Examples

### 1. Batched PoU Tensor Bank (`torch.bmm`)
```python
import torch
from lumen.core import BatchedPoUBank

# Initialize 1,000-PoU Pre-K to Grade 12 Bank in BF16
bank = BatchedPoUBank(num_pous=1000, device="cuda", dtype=torch.bfloat16)
print(f"Loaded {bank.num_probes} probes ({bank.total_vram_mb:.1f} MB VRAM)")

# Run forward cross-attention across token matrix H: [B, L, 768]
tokens = torch.randn(1, 64, 768, device="cuda", dtype=torch.bfloat16)
mask = torch.ones(1, 64, device="cuda", dtype=torch.bool)
scores = bank(tokens, attention_mask=mask)  # [1, 1000] in < 2ms
```

### 2. Cellular Automata Lateral Inhibition (5-Tick Lock)
```python
import torch
from lumen.core import CellularAutomataLattice

ca = CellularAutomataLattice(num_probes=6, max_ticks=5, device="cuda")
# If PoU_02 (Containment) is broken (0.05), PoU_01 (Displacement) is clamped to 0.00
initial_scores = torch.tensor([0.95, 0.05, 0.0, 0.0, 0.0, 0.0], device="cuda")
result = ca.settle(initial_scores, enforce_containment_precondition=True)
print(f"Settled state: {result.steady_state.tolist()} in {result.settle_time_ms:.2f}ms")
```

### 3. Absorbing Markov Chain Solver & Entropy Tripwire
```python
from lumen.core import AMCEngine, LandmarkManifold

manifold = LandmarkManifold()
amc = AMCEngine(manifold=manifold, device="cuda")
N_mat, B_mat, elapsed_ms = amc.build_and_solve_baseline()
print(f"AMC Solved analytical fundamental matrix in {elapsed_ms:.2f}ms")
```

### 4. Pure `/systemone` Decision API
```python
from lumen.api.systemone import execute_systemone

payload = {
    "id": "crow_pebbles_mcq",
    "context": "A thirsty crow drops solid heavy pebbles into a half-full glass pitcher.",
    "question": "What happens to the water level?",
    "options": {
        "A": "Water rises to the brim so the crow can drink.",
        "B": "Water level stays unchanged or drains away."
    }
}
# res = execute_systemone(payload)
```

### 5. Domain Cartridges & Modular PoU Packs
```python
from lumen.core import LumenCartridge, CartridgeManager

# Load a modular domain cartridge (e.g. Home Appliances #9, Pac-Man Strategy, etc.)
cart = LumenCartridge.load("cartridges/home_appliances", device="cuda")
res = cart.evaluate(
    raw_state={"door_open": True},
    state_str="Front loading door is open (unlatched).",
    instructions="Select the valid controller action.",
    options={"A": "StartCycle immediately", "B": "Safe hold and lock until door latched"},
)
print(f"Cartridge decision: {res['decision']} (Vetoed: {res['v_ca_map']})")
```

---

## Modular Cartridge Creation (`skill-make-cartridge`)

LUMEN includes an automated AI skill in `skill-make-cartridge/` to create domain cartridges using Space-Weighted Programming with minimal context overhead:

```bash
# 1. Scaffold a fresh cartridge
python skill-make-cartridge/scripts/make_cartridge.py scaffold my_cartridge --domain "Robotics" --name "Robot Safety"

# 2. Compile BF16 probes, CA patch, and badge artwork
python skill-make-cartridge/scripts/make_cartridge.py compile cartridges/my_cartridge

# 3. Validate strict BF16 / zero-FP16 compliance
python skill-make-cartridge/scripts/make_cartridge.py validate cartridges/my_cartridge

# 4. Test execution and CA steady-state settling
python skill-make-cartridge/scripts/make_cartridge.py test cartridges/my_cartridge

# Or run all steps in a single command:
python skill-make-cartridge/scripts/make_cartridge.py all cartridges/my_cartridge
```

---

RETRAIN PoUs:
# 1. Recompile and retrain 1,000 PoUs with contrastive hard negative mining & Z-score calibration:
python.exe benchmarks/recompile_pou_bank.py --epochs 30 --lr 0.0015 --tau 1.2

# 2. Evaluate performance in-process on RTX 5090 and generate updated ranking report:
python.exe benchmarks/analyze_failed_benchmarks.py

---

## License & Third-Party Notices

All original Project LUMEN code, PoU probe weights (`models/pou_probes/pou_bank_1000.safetensors`), and original domain cartridges are licensed under **Creative Commons Attribution-NonCommercial 4.0 International ([CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/legalcode))**. See the root [LICENSE](LICENSE) and per-folder `LICENSE` files for details and the standard AS-IS / limitation-of-liability disclaimer.

CC BY-NC 4.0 base license with a commercial path to give programmers displaced by AI a franchise-style opportunity to build, sell, and license LUMEN solutions to Enterprise clients with revenue-sharing going back to the LUMEN project only after crossing a monthly threshold.

LUMEN: Latent Understanding via Markovian Entropic Networks

### Third-Party Exceptions (Separately Licensed)
- **`cartridges/Chess_Leela_BT4/frozen_bt4.safetensors` — GNU GPLv3:** Converted from the official [Leela Chess Zero (Lc0)](https://lczero.org/) BT4 neural network weights. Distributed separately under the [GNU General Public License v3.0 (GPLv3)](https://www.gnu.org/licenses/gpl-3.0.en.html) and not subject to CC BY-NC 4.0 restrictions.
- **`cartridges/DnD_SRD_521_DM/srd_521_universal_rules.md` — CC BY 4.0:** Includes material from the *System Reference Document 5.2.1* ("SRD 5.2.1") by Wizards of the Coast LLC, available at <https://www.dndbeyond.com/srd>, licensed separately under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode).
