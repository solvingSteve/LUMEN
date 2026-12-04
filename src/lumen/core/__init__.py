"""Project LUMEN Core Package.

Exposes the primary deterministic invariant reasoning engines:
- `BatchedPoUBank` (Sub-2ms `torch.bmm` / `einsum` Relational Cross-Attention Bank)
- `CellularAutomataLattice` (5-Tick Lateral Inhibition Mind Loop)
- `AMCEngine` / `AbsorbingMarkovChainSolver` (100-Landmark Absorbing Markov Chain Engine)
- `EmbeddingGemmaExtractor` (BF16 Unpooled Token Extractor)
- `LumenDecisionEngine` (Batched Hypothesis /systemone Decision Engine)
- `LumenPipeline` (Unified White-Box Invariant Reasoning Pipeline)
"""

from .pou_bank import (
    BatchedPoUBank,
    VectorizedPoUBank,
    Scale300EvalResult,
    Scale1000EvalResult,
)
from .ca_lattice import (
    CellularAutomataLattice,
    CALatticeResult,
)
from .amc_engine import (
    AMCEngine,
    AbsorbingMarkovChainSolver,
    AMCTrajectoryEvaluation,
)
from .embedder import EmbeddingGemmaExtractor
from .curriculum_300 import (
    PoUConceptSpec,
    build_pou_taxonomy,
    build_600_pou_taxonomy,
    build_1000_pou_taxonomy,
)
from .pou_probe import (
    PoUProbeBank,
    RelationalPoUProbe,
    STARTER_POU_SPECS,
)
from .landmarks import (
    LandmarkManifold,
    POU_ABSORBING_MAP,
)
from .bayesian_fuser import (
    LumenBayesianFuser,
    LumenFuser,
)
from ..oracle.backbone_adapter import (
    ParametricBackboneAdapter,
    FusionTelemetry,
)
from .decision_engine import (
    LumenDecisionEngine,
    DECISION_PRESETS,
)
from .cartridge import (
    CartridgeManifest,
    CartridgePoUSpec,
    LumenCartridge,
    CartridgeManager,
    SpaceWeightedCartridgeTrainer,
    build_default_demo_cartridges,
)
from .pipeline import LumenPipeline
from .lexicon import load_i18n_json

__all__ = [
    # Primary Banks and Engines
    "BatchedPoUBank",
    "VectorizedPoUBank",
    "Scale300EvalResult",
    "Scale1000EvalResult",
    "CellularAutomataLattice",
    "CALatticeResult",
    "AMCEngine",
    "AbsorbingMarkovChainSolver",
    "AMCTrajectoryEvaluation",
    "EmbeddingGemmaExtractor",
    "LumenDecisionEngine",
    "LumenBayesianFuser",
    "LumenFuser",
    "ParametricBackboneAdapter",
    "LumenPipeline",
    "load_i18n_json",
    "CartridgeManifest",
    "CartridgePoUSpec",
    "LumenCartridge",
    "CartridgeManager",
    "SpaceWeightedCartridgeTrainer",
    "build_default_demo_cartridges",
    "PoUProbeBank",
    "RelationalPoUProbe",
    "STARTER_POU_SPECS",
    "LandmarkManifold",
    "POU_ABSORBING_MAP",
    "PoUConceptSpec",
    "build_pou_taxonomy",
    "build_600_pou_taxonomy",
    "build_1000_pou_taxonomy",
    "DECISION_PRESETS",
]
