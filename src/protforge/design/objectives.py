"""Multi-objective evaluation functions for rational protein engineering."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from protforge.io.sequence import Mutation, apply_mutations, format_mutations
from protforge.models.fusion import GeoPLMFusion
from protforge.models.geometry import compute_developability


@dataclass(frozen=True)
class DesignObjectives:
    """Four competing objectives (all maximized in NSGA-II internal space)."""

    evolutionary_fitness: float  # Higher = stronger evolutionary likelihood (PLM Z-score)
    structural_stability: float  # Higher = better 3D stability + spatial epistasis
    developability: float  # Higher = better solubility / lower aggregation relative to WT
    neg_mutation_count: float  # -k (higher = fewer edits / lower synthesis cost)

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (
            self.evolutionary_fitness,
            self.structural_stability,
            self.developability,
            self.neg_mutation_count,
        )


def evaluate_candidate_objectives(
    fusion: GeoPLMFusion,
    mutations: Sequence[Mutation],
    *,
    wt_developability: float | None = None,
) -> tuple[DesignObjectives, float, dict[str, float]]:
    """Evaluate a candidate multi-mutant on all 4 rational design objectives."""
    pred = fusion.predict_one(mutations, include_developability=False)
    mut_seq = apply_mutations(fusion.structure.sequence, mutations)
    dev_metrics = compute_developability(mut_seq)

    base_dev = (
        wt_developability
        if wt_developability is not None
        else compute_developability(fusion.structure.sequence)["developability_score"]
    )
    delta_dev = float(dev_metrics["developability_score"] - base_dev)

    objectives = DesignObjectives(
        evolutionary_fitness=float(pred.plm_zscore),
        structural_stability=float(pred.structure_zscore + fusion.epistasis_weight * pred.epistasis_score),
        developability=delta_dev,
        neg_mutation_count=float(-len(mutations)),
    )
    meta = {
        "mutation": format_mutations(mutations),
        "total_fused_score": float(pred.total_score),
        "epistasis_score": float(pred.epistasis_score),
        "solubility_index": float(dev_metrics["solubility_index"]),
        "gravy": float(dev_metrics["gravy"]),
        "isoelectric_point": float(dev_metrics["isoelectric_point"]),
    }
    return objectives, float(pred.total_score), meta
