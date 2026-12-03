"""3D GeoGAT attention extraction, Integrated Gradients, and biophysical enrichment tests."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from scipy.stats import mannwhitneyu

from protforge.graph.protein_graph import ProteinGraph
from protforge.io.structure import ProteinStructure
from protforge.nn.geoepinet import GeoEpiNet


def extract_3d_attention_edges(
    graph: ProteinGraph,
    attention_maps: Sequence[np.ndarray],
    *,
    top_k_edges: int = 80,
) -> tuple[np.ndarray, list[dict[str, object]]]:
    """Aggregate multi-layer, multi-head GeoGAT attention into per-residue scores & top 3D edges.

    Returns:
      residue_attention_importance: (L,) incoming attention received by each residue
      top_edges: list of {src, dst, weight, ca_distance, cb_distance}
    """
    L = graph.length
    if not attention_maps:
        return np.zeros(L, dtype=np.float32), []

    # Average over layers and attention heads -> (L, K)
    avg_lk = np.mean([np.mean(layer_a, axis=1) for layer_a in attention_maps], axis=0)
    incoming = np.zeros(L, dtype=np.float32)

    # Collect undirected residue pairs with symmetrized attention strength
    pair_weights: dict[tuple[int, int], float] = {}
    for i in range(L):
        for k_pos in range(graph.k_neighbors):
            if not graph.edge_mask[i, k_pos]:
                continue
            j = int(graph.knn_idx[i, k_pos])
            w = float(avg_lk[i, k_pos])
            incoming[j] += w
            a, b = (i, j) if i < j else (j, i)
            pair_weights[(a, b)] = pair_weights.get((a, b), 0.0) + 0.5 * w

    # Normalize incoming attention to [0, 1]
    if incoming.max() > 1e-8:
        incoming = incoming / incoming.max()

    sorted_pairs = sorted(pair_weights.items(), key=lambda kv: kv[1], reverse=True)
    edges_out: list[dict[str, object]] = []
    for (a, b), w in sorted_pairs[:top_k_edges]:
        edges_out.append(
            {
                "pos_a": a + 1,
                "pos_b": b + 1,
                "weight": float(w),
                "ca_distance": float(graph.ca_dist_matrix[a, b]),
                "cb_distance": float(graph.cb_dist_matrix[a, b]),
                "seq_sep": abs(b - a),
            }
        )
    return incoming, edges_out


def compute_mutation_integrated_gradients(
    model: GeoEpiNet,
    graph: ProteinGraph,
    plm_emb: np.ndarray,
    plm_llr: np.ndarray,
    wt_aa_idx: np.ndarray,
    var_pos_idx: np.ndarray,
    var_wt_idx: np.ndarray,
    var_mut_idx: np.ndarray,
    var_mask: np.ndarray,
    pair_edge_feat: np.ndarray,
    *,
    steps: int = 16,
) -> dict[str, np.ndarray]:
    """Compute Integrated Gradients attributing predictions to PLM vs 3D Geometry node inputs."""
    device = next(model.parameters()).device
    model.eval()

    g_t = graph.to_torch(device)
    emb_full = torch.tensor(plm_emb, dtype=torch.float32, device=device)
    geo_full = g_t["node_geo"]
    llr_t = torch.tensor(plm_llr, dtype=torch.float32, device=device)
    wt_t = torch.tensor(wt_aa_idx, dtype=torch.long, device=device)

    vp = torch.tensor(var_pos_idx, dtype=torch.long, device=device)
    vw = torch.tensor(var_wt_idx, dtype=torch.long, device=device)
    vm = torch.tensor(var_mut_idx, dtype=torch.long, device=device)
    mk = torch.tensor(var_mask, dtype=torch.bool, device=device)
    pe = torch.tensor(pair_edge_feat, dtype=torch.float32, device=device)

    emb_acc = torch.zeros_like(emb_full)
    geo_acc = torch.zeros_like(geo_full)

    alphas = torch.linspace(1.0 / steps, 1.0, steps, device=device)
    for alpha in alphas:
        emb_in = (alpha * emb_full).detach().requires_grad_(True)
        geo_in = (alpha * geo_full).detach().requires_grad_(True)
        g_step = dict(g_t)
        g_step["node_geo"] = geo_in
        node_z, _ = model.forward_protein(g_step, emb_in, wt_t)
        mu, _, _, _ = model.score_variants(node_z, llr_t, vp, vw, vm, mk, pe)
        mu.sum().backward()
        if emb_in.grad is not None:
            emb_acc += emb_in.grad.detach()
        if geo_in.grad is not None:
            geo_acc += geo_in.grad.detach()

    ig_emb = (emb_full * emb_acc / steps).abs().sum(dim=-1).cpu().numpy()
    ig_geo = (geo_full * geo_acc / steps).abs().sum(dim=-1).cpu().numpy()
    return {
        "residue_plm_ig": ig_emb,
        "residue_geo_ig": ig_geo,
    }


def evaluate_attention_enrichment(
    structure: ProteinStructure,
    residue_attention: np.ndarray,
    functional_positions: Sequence[int],
    *,
    shell_radius: float = 8.0,
) -> dict[str, float]:
    """Quantify whether GeoGAT attention concentrates on functional/active-site 3D neighborhoods."""
    L = structure.length
    func_mask = np.zeros(L, dtype=bool)
    for pos in functional_positions:
        if 1 <= pos <= L:
            func_mask[pos - 1] = True
            for nbr_pos, _ in structure.get_neighbors(pos, cutoff=shell_radius):
                func_mask[nbr_pos - 1] = True

    buried_mask = np.array([r.burial >= 0.65 for r in structure.residues], dtype=bool)

    def _stats(mask: np.ndarray) -> tuple[float, float]:
        if mask.sum() == 0 or (~mask).sum() == 0:
            return 1.0, 1.0
        top_thr = np.percentile(residue_attention, 80.0)
        top_mask = residue_attention >= top_thr
        rate_in = float(top_mask[mask].mean())
        rate_bg = float(top_mask.mean()) + 1e-8
        fold = rate_in / rate_bg
        _, pval = mannwhitneyu(
            residue_attention[mask], residue_attention[~mask], alternative="greater"
        )
        return float(fold), float(pval)

    func_fold, func_pval = _stats(func_mask)
    core_fold, core_pval = _stats(buried_mask)

    return {
        "functional_shell_n": float(func_mask.sum()),
        "functional_top20_enrichment": func_fold,
        "functional_mwu_pvalue": func_pval,
        "buried_core_n": float(buried_mask.sum()),
        "buried_top20_enrichment": core_fold,
        "buried_mwu_pvalue": core_pval,
    }
