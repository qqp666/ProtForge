"""ProtForge: Structure-aware protein mutation effect prediction & multi-objective rational design."""

from protforge.config import ESM2_MODELS, STANDARD_AAS, ProtForgeConfig
from protforge.design import DesignCandidate, DesignResult, ParetoDesigner
from protforge.eval import compute_all_metrics, run_dms_ablation
from protforge.io import (
    Mutation,
    ProteinStructure,
    fetch_alphafold_structure,
    load_structure,
    parse_mutation_string,
)
from protforge.models import (
    ActiveLearningEngine,
    BLOSUMFallbackScorer,
    ESM2Scorer,
    GeoPLMFusion,
    MutationPrediction,
    simulate_active_learning,
)

__version__ = "0.1.0"

__all__ = [
    "ActiveLearningEngine",
    "BLOSUMFallbackScorer",
    "DesignCandidate",
    "DesignResult",
    "ESM2Scorer",
    "ESM2_MODELS",
    "GeoPLMFusion",
    "Mutation",
    "MutationPrediction",
    "ParetoDesigner",
    "ProtForgeConfig",
    "ProteinStructure",
    "STANDARD_AAS",
    "__version__",
    "compute_all_metrics",
    "fetch_alphafold_structure",
    "load_structure",
    "parse_mutation_string",
    "run_dms_ablation",
    "simulate_active_learning",
]
