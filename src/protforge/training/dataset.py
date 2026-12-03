"""Assay-grouped dataset encoding for cross-protein DMS training and evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from protforge.graph.protein_graph import (
    EDGE_FEAT_DIM,
    ProteinGraph,
    build_protein_graph,
    compute_pair_edge_features,
)
from protforge.io.sequence import Mutation, parse_mutation_string
from protforge.io.structure import ProteinStructure
from protforge.models.plm import AA_TO_IDX, PLMScorerProtocol


@dataclass
class ProteinAssaySample:
    """Self-contained protein graph, PLM features, and encoded variant arrays for one DMS assay."""

    name: str
    structure: ProteinStructure
    graph: ProteinGraph
    plm_emb: np.ndarray  # (L, D_plm)
    plm_llr: np.ndarray  # (L, 20)
    wt_aa_idx: np.ndarray  # (L,)
    mutations: list[str]
    fitness: np.ndarray  # (N,)
    num_mutations: np.ndarray  # (N,)
    var_pos_idx: np.ndarray  # (N, M)
    var_wt_idx: np.ndarray  # (N, M)
    var_mut_idx: np.ndarray  # (N, M)
    var_mask: np.ndarray  # (N, M)
    pair_edge_feat: np.ndarray  # (N, M, M, EDGE_FEAT_DIM)

    @property
    def n_variants(self) -> int:
        return len(self.fitness)

    def subset(self, indices: np.ndarray, name_suffix: str = "") -> ProteinAssaySample:
        """Return a sliced ProteinAssaySample sharing the same protein graph and PLM features."""
        idx = np.asarray(indices, dtype=np.int64)
        return ProteinAssaySample(
            name=f"{self.name}{name_suffix}",
            structure=self.structure,
            graph=self.graph,
            plm_emb=self.plm_emb,
            plm_llr=self.plm_llr,
            wt_aa_idx=self.wt_aa_idx,
            mutations=[self.mutations[int(i)] for i in idx],
            fitness=self.fitness[idx],
            num_mutations=self.num_mutations[idx],
            var_pos_idx=self.var_pos_idx[idx],
            var_wt_idx=self.var_wt_idx[idx],
            var_mut_idx=self.var_mut_idx[idx],
            var_mask=self.var_mask[idx],
            pair_edge_feat=self.pair_edge_feat[idx],
        )


def encode_variants(
    graph: ProteinGraph,
    mutation_specs: Sequence[str | Sequence[Mutation]],
    *,
    max_muts: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Encode variable-length single/multi-point variants into padded batch tensors."""
    parsed: list[tuple[Mutation, ...]] = [
        parse_mutation_string(s) if isinstance(s, str) else tuple(s) for s in mutation_specs
    ]
    n = len(parsed)
    m_max = max((len(v) for v in parsed), default=1)
    if max_muts is not None:
        m_max = max(m_max, max_muts)
    m_max = max(1, m_max)

    var_pos_idx = np.zeros((n, m_max), dtype=np.int64)
    var_wt_idx = np.zeros((n, m_max), dtype=np.int64)
    var_mut_idx = np.zeros((n, m_max), dtype=np.int64)
    var_mask = np.zeros((n, m_max), dtype=bool)
    pair_edge_feat = np.zeros((n, m_max, m_max, EDGE_FEAT_DIM), dtype=np.float32)

    # Collect unique pairs to compute pair edge features once cleanly
    pair_cache: dict[tuple[int, int], np.ndarray] = {}
    unique_pairs: list[tuple[int, int]] = []
    for muts in parsed:
        for a in range(len(muts)):
            for b in range(a + 1, len(muts)):
                p1, p2 = muts[a].idx0, muts[b].idx0
                key = (p1, p2) if p1 < p2 else (p2, p1)
                if key not in pair_cache:
                    pair_cache[key] = np.empty(0, dtype=np.float32)
                    unique_pairs.append(key)

    if unique_pairs:
        idx_a = np.array([k[0] for k in unique_pairs], dtype=np.int64)
        idx_b = np.array([k[1] for k in unique_pairs], dtype=np.int64)
        computed = compute_pair_edge_features(graph, idx_a, idx_b)
        for idx_p, key in enumerate(unique_pairs):
            pair_cache[key] = computed[idx_p]

    for row_i, muts in enumerate(parsed):
        for col_j, m in enumerate(muts[:m_max]):
            var_pos_idx[row_i, col_j] = m.idx0
            var_wt_idx[row_i, col_j] = AA_TO_IDX[m.wt]
            var_mut_idx[row_i, col_j] = AA_TO_IDX[m.mut]
            var_mask[row_i, col_j] = True
        k_muts = min(len(muts), m_max)
        for a in range(k_muts):
            for b in range(a + 1, k_muts):
                p1, p2 = muts[a].idx0, muts[b].idx0
                key = (p1, p2) if p1 < p2 else (p2, p1)
                feat = pair_cache[key]
                pair_edge_feat[row_i, a, b] = feat
                pair_edge_feat[row_i, b, a] = feat

    return var_pos_idx, var_wt_idx, var_mut_idx, var_mask, pair_edge_feat


def build_protein_assay_sample(
    name: str,
    structure: ProteinStructure,
    plm_scorer: PLMScorerProtocol,
    mutations: Sequence[str],
    fitness: Sequence[float],
    *,
    k_neighbors: int = 16,
) -> ProteinAssaySample:
    """Build a complete ProteinAssaySample from structure, PLM scorer, and DMS labels."""
    graph = build_protein_graph(structure, k_neighbors=k_neighbors)
    plm_llr = plm_scorer.score_landscape(structure.sequence).astype(np.float32)
    plm_emb = plm_scorer.get_residue_embeddings(structure.sequence).astype(np.float32)
    wt_aa_idx = np.array([AA_TO_IDX[aa] for aa in structure.sequence], dtype=np.int64)

    mut_list = list(mutations)
    fit_arr = np.asarray(fitness, dtype=np.float32)
    num_muts = np.array([len(parse_mutation_string(m)) for m in mut_list], dtype=np.int64)

    vp, vw, vm, mk, pe = encode_variants(graph, mut_list)
    return ProteinAssaySample(
        name=name,
        structure=structure,
        graph=graph,
        plm_emb=plm_emb,
        plm_llr=plm_llr,
        wt_aa_idx=wt_aa_idx,
        mutations=mut_list,
        fitness=fit_arr,
        num_mutations=num_muts,
        var_pos_idx=vp,
        var_wt_idx=vw,
        var_mut_idx=vm,
        var_mask=mk,
        pair_edge_feat=pe,
    )
