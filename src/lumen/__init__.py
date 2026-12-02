"""Project LUMEN: Deterministic Invariant Reasoning Engine.

Unified white-box concept-bottleneck architecture featuring:
- Sub-2ms Batched Tensor Execution (`torch.bmm` / `einsum`) across 1,000 PoUs
- 5-Tick Lateral Inhibition Cellular Automata Lattice
- 100-Landmark Absorbing Markov Chain (AMC) Engine & Smooth Boltzmann Entropy Gate
- Pure `/systemone` Decision API & Fast Hypothesis Testing
"""

from __future__ import annotations

__version__ = "0.2.0"

from .core.pou_bank import BatchedPoUBank, VectorizedPoUBank
from .core.ca_lattice import CellularAutomataLattice
from .core.amc_engine import AbsorbingMarkovChainSolver, AMCEngine
from .core.embedder import EmbeddingGemmaExtractor
from .core.decision_engine import LumenDecisionEngine
from .core.cartridge import (
    CartridgeManifest,
    CartridgePoUSpec,
    LumenCartridge,
    CartridgeManager,
    SpaceWeightedCartridgeTrainer,
    build_default_demo_cartridges,
)
from .core.pipeline import LumenPipeline
from .config import get_config, settings

__all__ = [
    "__version__",
    "BatchedPoUBank",
    "VectorizedPoUBank",
    "CellularAutomataLattice",
    "AbsorbingMarkovChainSolver",
    "AMCEngine",
    "EmbeddingGemmaExtractor",
    "LumenDecisionEngine",
    "CartridgeManifest",
    "CartridgePoUSpec",
    "LumenCartridge",
    "CartridgeManager",
    "SpaceWeightedCartridgeTrainer",
    "build_default_demo_cartridges",
    "LumenPipeline",
    "get_config",
    "settings",
]
