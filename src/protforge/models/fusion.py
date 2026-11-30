"""GeoPLM-Fusion: structure-aware zero-shot mutation predictor with 5-factor attribution."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from protforge.config import STANDARD_AAS
from protforge.io.sequence import (
    Mutation,
    apply_mutations,
    format_mutations,
    parse_mutation_string,
)
from protforge.io.structure import ProteinStructure
from protforge.models.epistasis import EpistasisModel, EpistasisPair
from protforge.models.geometry import (
    BiophysicalBreakdown,
    GeometryMicroenvironment,
    compute_developability,
)
from protforge.models.plm import AA_TO_IDX, PLMScorerProtocol


@dataclass
class MutationPrediction:
    """Comprehensive interpretable prediction for a single or multi-point mutation."""

    mutation_str: str
    mutations: tuple[Mutation, ...]
    total_score: float
    plm_score: float
    plm_zscore: float
    structure_score: float
    structure_zscore: float
    epistasis_score: float
    attribution: dict[str, float]
    epistasis_pairs: list[EpistasisPair] = field(default_factory=list)
    developability: dict[str, float] | None = None

    def to_dict(self) -> dict[str, object]:
        row: dict[str, object] = {
            "mutation": self.mutation_str,
            "num_mutations": len(self.mutations),
            "total_score": self.total_score,
            "plm_score": self.plm_score,
            "plm_zscore": self.plm_zscore,
            "structure_score": self.structure_score,
            "structure_zscore": self.structure_zscore,
            "epistasis_score": self.epistasis_score,
        }
        for k, v in self.attribution.items():
            row[f"attr_{k}"] = v
        if self.developability is not None:
            row["solubility_index"] = self.developability["solubility_index"]
            row["developability_score"] = self.developability["developability_score"]
        return row


class GeoPLMFusion:
    """Rank/Z-calibrated fusion of ESM-2 evolutionary scores, 3D geometry, and spatial epistasis."""

    def __init__(
        self,
        structure: ProteinStructure,
        plm_scorer: PLMScorerProtocol,
        *,
        plm_weight: float = 0.72,
        struct_weight: float = 0.28,
        epistasis_weight: float = 0.35,
        contact_cutoff: float = 8.0,
    ) -> None:
        self.structure = structure
        self.plm_scorer = plm_scorer
        self.plm_weight = plm_weight
        self.struct_weight = struct_weight
        self.epistasis_weight = epistasis_weight
        self.geometry = GeometryMicroenvironment(structure, contact_cutoff=contact_cutoff)
        self.epistasis = EpistasisModel(structure)

        # Precompute full single-mutation landscapes for exact Z-score calibration
        self.llr_matrix: np.ndarray = plm_scorer.score_landscape(structure.sequence)  # (L, 20)
        self.wt_embeddings: np.ndarray = plm_scorer.get_residue_embeddings(structure.sequence)

        self.struct_matrix = np.zeros((structure.length, len(STANDARD_AAS)), dtype=np.float32)
        self._breakdowns: dict[tuple[int, str], BiophysicalBreakdown] = {}
        self._precompute_structure_landscape()

        # Calibration statistics computed over all non-synonymous single substitutions
        non_syn_mask = np.ones((structure.length, len(STANDARD_AAS)), dtype=bool)
        for i, wt in enumerate(structure.sequence):
            non_syn_mask[i, AA_TO_IDX[wt]] = False

        plm_vals = self.llr_matrix[non_syn_mask]
        struct_vals = self.struct_matrix[non_syn_mask]
        self._plm_mean = float(plm_vals.mean())
        self._plm_std = float(plm_vals.std()) + 1e-6
        self._struct_mean = float(struct_vals.mean())
        self._struct_std = float(struct_vals.std()) + 1e-6

        # Precompute fused single-mutation landscape (L, 20)
        self.fused_matrix = np.zeros((structure.length, len(STANDARD_AAS)), dtype=np.float32)
        for i, wt in enumerate(structure.sequence):
            for j, aa in enumerate(STANDARD_AAS):
                if aa == wt:
                    self.fused_matrix[i, j] = 0.0
                else:
                    p_z = (self.llr_matrix[i, j] - self._plm_mean) / self._plm_std
                    s_z = (self.struct_matrix[i, j] - self._struct_mean) / self._struct_std
                    self.fused_matrix[i, j] = self.plm_weight * p_z + self.struct_weight * s_z

    def _precompute_structure_landscape(self) -> None:
        seq = self.structure.sequence
        for i, wt in enumerate(seq):
            pos = i + 1
            for j, aa in enumerate(STANDARD_AAS):
                m = Mutation(pos=pos, wt=wt, mut=aa)
                bd = self.geometry.score_mutation(m)
                self._breakdowns[(pos, aa)] = bd
                self.struct_matrix[i, j] = bd.total_structure_score

    def _validate_mutations(self, mutations: Sequence[Mutation]) -> None:
        seq = self.structure.sequence
        for m in mutations:
            if m.pos < 1 or m.pos > len(seq):
                raise IndexError(f"Mutation {m.code} out of bounds for length {len(seq)}.")
            if seq[m.idx0] != m.wt:
                raise ValueError(
                    f"Wild-type residue mismatch at {m.code}: structure has '{seq[m.idx0]}'."
                )

    def predict_one(
        self,
        spec: str | Sequence[Mutation],
        *,
        include_developability: bool = False,
    ) -> MutationPrediction:
        """Predict fused fitness score, 3D epistasis, and 5-factor attribution for a variant."""
        mutations = parse_mutation_string(spec) if isinstance(spec, str) else tuple(sorted(spec))
        self._validate_mutations(mutations)
        mut_str = format_mutations(mutations)

        if not mutations:
            dev = compute_developability(self.structure.sequence) if include_developability else None
            return MutationPrediction(
                mutation_str="WT",
                mutations=(),
                total_score=0.0,
                plm_score=0.0,
                plm_zscore=0.0,
                structure_score=0.0,
                structure_zscore=0.0,
                epistasis_score=0.0,
                attribution={
                    "evolutionary": 0.0,
                    "burial_packing": 0.0,
                    "electrostatics": 0.0,
                    "backbone_strain": 0.0,
                    "spatial_epistasis": 0.0,
                },
                epistasis_pairs=[],
                developability=dev,
            )

        plm_raw_sum = 0.0
        plm_z_sum = 0.0
        struct_raw_sum = 0.0
        struct_z_sum = 0.0

        attr_burial = 0.0
        attr_elec = 0.0
        attr_backbone = 0.0

        for m in mutations:
            if m.is_synonymous:
                continue
            j = AA_TO_IDX[m.mut]
            p_raw = float(self.llr_matrix[m.idx0, j])
            p_z = (p_raw - self._plm_mean) / self._plm_std
            bd = self._breakdowns[(m.pos, m.mut)]
            s_raw = bd.total_structure_score
            s_z = (s_raw - self._struct_mean) / self._struct_std

            plm_raw_sum += p_raw
            plm_z_sum += p_z
            struct_raw_sum += s_raw
            struct_z_sum += s_z

            # Partition the calibrated structural contribution proportionally across its 3 biophysical axes
            # preserving exact additive consistency with total_score
            denom = abs(bd.burial_packing) + abs(bd.electrostatics) + abs(bd.backbone_strain)
            weighted_sz = self.struct_weight * s_z
            if denom > 1e-8:
                # Center-adjusted component allocation
                scale = self.struct_weight / self._struct_std
                shift = -self.struct_weight * self._struct_mean / self._struct_std
                b_c = bd.burial_packing * scale
                e_c = bd.electrostatics * scale
                k_c = bd.backbone_strain * scale
                # Distribute baseline centering shift evenly across the 3 structural terms
                attr_burial += b_c + shift / 3.0
                attr_elec += e_c + shift / 3.0
                attr_backbone += k_c + shift / 3.0
            else:
                attr_burial += weighted_sz / 3.0
                attr_elec += weighted_sz / 3.0
                attr_backbone += weighted_sz / 3.0

        epi_raw, epi_pairs = self.epistasis.score_mutations(mutations)
        epi_weighted = self.epistasis_weight * epi_raw

        attr_evo = self.plm_weight * plm_z_sum
        total_score = float(attr_evo + self.struct_weight * struct_z_sum + epi_weighted)

        attribution = {
            "evolutionary": float(attr_evo),
            "burial_packing": float(attr_burial),
            "electrostatics": float(attr_elec),
            "backbone_strain": float(attr_backbone),
            "spatial_epistasis": float(epi_weighted),
        }

        dev = None
        if include_developability:
            mut_seq = apply_mutations(self.structure.sequence, mutations)
            dev = compute_developability(mut_seq)

        return MutationPrediction(
            mutation_str=mut_str,
            mutations=mutations,
            total_score=total_score,
            plm_score=float(plm_raw_sum),
            plm_zscore=float(plm_z_sum),
            structure_score=float(struct_raw_sum),
            structure_zscore=float(struct_z_sum),
            epistasis_score=float(epi_raw),
            attribution=attribution,
            epistasis_pairs=epi_pairs,
            developability=dev,
        )

    def predict(
        self,
        mutation_specs: Sequence[str | Sequence[Mutation]],
        *,
        include_developability: bool = False,
    ) -> list[MutationPrediction]:
        """Batch predict a list of single or combinatorial mutations."""
        return [
            self.predict_one(spec, include_developability=include_developability)
            for spec in mutation_specs
        ]

    def scan_single_mutations(self, positions: Sequence[int] | None = None) -> pd.DataFrame:
        """Scan all 19 single-point substitutions across specified (or all) positions."""
        pos_list = (
            list(range(1, self.structure.length + 1)) if positions is None else list(positions)
        )
        rows: list[dict[str, object]] = []
        seq = self.structure.sequence
        for pos in pos_list:
            wt = seq[pos - 1]
            node = self.structure.get_residue(pos)
            for aa in STANDARD_AAS:
                if aa == wt:
                    continue
                pred = self.predict_one((Mutation(pos=pos, wt=wt, mut=aa),))
                row = pred.to_dict()
                row["pos"] = pos
                row["wt"] = wt
                row["mut"] = aa
                row["rsa"] = node.rsa
                row["burial"] = node.burial
                row["secondary_structure"] = node.secondary_structure
                row["contacts"] = int(self.structure.contact_counts[pos - 1])
                rows.append(row)
        return pd.DataFrame(rows)

    def site_sensitivity_profile(self) -> pd.DataFrame:
        """Compute per-residue mutational sensitivity, conservation, and 3D structural profile."""
        rows: list[dict[str, object]] = []
        for res in self.structure.residues:
            wt_idx = AA_TO_IDX[res.aa]
            mask = np.ones(len(STANDARD_AAS), dtype=bool)
            mask[wt_idx] = False
            mean_plm = float(self.llr_matrix[res.index, mask].mean())
            mean_struct = float(self.struct_matrix[res.index, mask].mean())
            mean_fused = float(self.fused_matrix[res.index, mask].mean())
            best_idx = int(np.where(mask, self.fused_matrix[res.index], -1e9).argmax())
            best_aa = STANDARD_AAS[best_idx]
            best_score = float(self.fused_matrix[res.index, best_idx])

            # Mutational intolerance (higher = more conserved / sensitive hotspot)
            sensitivity = float(-mean_fused)
            rows.append(
                {
                    "pos": res.pos,
                    "resseq": res.resseq,
                    "wt": res.aa,
                    "secondary_structure": res.secondary_structure,
                    "rsa": res.rsa,
                    "burial": res.burial,
                    "contacts": int(self.structure.contact_counts[res.index]),
                    "mean_plm_llr": mean_plm,
                    "mean_struct_score": mean_struct,
                    "mean_fused_score": mean_fused,
                    "sensitivity": sensitivity,
                    "best_mut": f"{res.aa}{res.pos}{best_aa}",
                    "best_score": best_score,
                }
            )
        return pd.DataFrame(rows)

    def extract_mutation_features(
        self,
        mutation_specs: Sequence[str | Sequence[Mutation]],
    ) -> np.ndarray:
        """Build rich joint (PLM + Embedding + 3D Geometry + Epistasis) features for Active Learning."""
        emb_dim = self.wt_embeddings.shape[1]
        # Compress high-dimensional WT embeddings to fixed-size positional context via pooled slice/PCA-free projection
        # We include: [plm_z, struct_z, epi_raw, total_score, num_muts, 16-dim pooled geo features, pooled WT emb]
        feats: list[np.ndarray] = []
        for spec in mutation_specs:
            pred = self.predict_one(spec)
            muts = pred.mutations
            summary = np.array(
                [
                    pred.plm_zscore,
                    pred.structure_zscore,
                    pred.epistasis_score,
                    pred.total_score,
                    float(len(muts)),
                    pred.attribution["burial_packing"],
                    pred.attribution["electrostatics"],
                    pred.attribution["backbone_strain"],
                ],
                dtype=np.float32,
            )
            if not muts:
                geo_vec = np.zeros(16, dtype=np.float32)
                emb_vec = np.zeros(emb_dim, dtype=np.float32)
                mut_onehot = np.zeros(len(STANDARD_AAS), dtype=np.float32)
            else:
                geo_stack = np.vstack([self.geometry.extract_single_features(m) for m in muts])
                geo_vec = geo_stack.mean(axis=0)
                emb_vec = np.mean([self.wt_embeddings[m.idx0] for m in muts], axis=0)
                mut_onehot = np.zeros(len(STANDARD_AAS), dtype=np.float32)
                for m in muts:
                    mut_onehot[AA_TO_IDX[m.mut]] += 1.0 / len(muts)
            feats.append(np.concatenate([summary, geo_vec, mut_onehot, emb_vec]))
        return np.vstack(feats).astype(np.float32)
