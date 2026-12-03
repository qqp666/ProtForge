"""Strict SE(3) invariance, epistasis permutation symmetry, and ListMLE gradient tests."""

from __future__ import annotations

import numpy as np
import torch

from protforge.graph import build_protein_graph, compute_pair_edge_features
from protforge.io.structure import load_structure
from protforge.models.plm import AA_TO_IDX, BLOSUMFallbackScorer
from protforge.nn.geoepinet import GeoEpiNet, GeoEpiNetConfig
from protforge.nn.losses import CompositeRankingLoss, listmle_loss
from protforge.training.dataset import encode_variants


def _random_so3_matrix(seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(A)
    Q = Q @ np.diag(np.sign(np.diag(R)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1.0
    return Q.astype(np.float64)


def _transform_pdb_text(pdb_text: str, rot: np.ndarray, trans: np.ndarray) -> str:
    """Apply rigid SE(3) transformation x' = R x + t to all ATOM records in PDB text."""
    out_lines: list[str] = []
    for line in pdb_text.splitlines():
        if line.startswith(("ATOM  ", "HETATM")) and len(line) >= 54:
            xyz = np.array(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])],
                dtype=np.float64,
            )
            xyz_t = rot @ xyz + trans
            line = f"{line[:30]}{xyz_t[0]:8.3f}{xyz_t[1]:8.3f}{xyz_t[2]:8.3f}{line[54:]}"
        out_lines.append(line)
    return "\n".join(out_lines) + "\n"


def _rotate_structure_exact(struct, rot: np.ndarray, trans: np.ndarray):
    """Apply exact float64 rigid SE(3) transformation x' = R x + t to residue coordinates."""
    import copy

    s2 = copy.deepcopy(struct)
    for res in s2.residues:
        res.ca_coord = (rot @ res.ca_coord + trans).astype(float)
        res.cb_coord = (rot @ res.cb_coord + trans).astype(float)
        if res.n_coord is not None:
            res.n_coord = (rot @ res.n_coord + trans).astype(float)
        if res.c_coord is not None:
            res.c_coord = (rot @ res.c_coord + trans).astype(float)
    return s2


def test_strict_se3_invariance_under_3d_rotation_and_translation(mini_pdb_text: str) -> None:
    rot = _random_so3_matrix(seed=99)
    trans = np.array([42.5, -18.3, 105.7], dtype=np.float64)

    s_orig = load_structure(mini_pdb_text, name="orig")
    s_exact = _rotate_structure_exact(s_orig, rot, trans)
    s_pdb_rot = load_structure(_transform_pdb_text(mini_pdb_text, rot, trans), name="rot_pdb")

    g_orig = build_protein_graph(s_orig, k_neighbors=12)
    g_exact = build_protein_graph(s_exact, k_neighbors=12)
    g_pdb_rot = build_protein_graph(s_pdb_rot, k_neighbors=12)

    # Exact float coordinate rigid motion: strictly invariant to machine precision (< 1e-5)
    assert np.allclose(g_orig.node_geo, g_exact.node_geo, atol=1e-5)
    assert np.allclose(g_orig.edge_feat, g_exact.edge_feat, atol=1e-5)

    # Full GeoEpiNet end-to-end predictions must remain SE(3) invariant
    torch.manual_seed(0)
    scorer = BLOSUMFallbackScorer(embedding_dim=32)
    plm_emb = scorer.get_residue_embeddings(s_orig.sequence)
    plm_llr = scorer.score_landscape(s_orig.sequence)
    wt_idx = np.array([AA_TO_IDX[aa] for aa in s_orig.sequence], dtype=np.int64)

    cfg = GeoEpiNetConfig(plm_dim=32, hidden_dim=64, num_layers=2, num_heads=4, dropout=0.0)
    model = GeoEpiNet(cfg).eval()

    seq = s_orig.sequence
    muts = [f"{seq[0]}1W", f"{seq[0]}1W:{seq[5]}6K"]
    vp1, vw1, vm1, mk1, pe1 = encode_variants(g_orig, muts)
    vp2, vw2, vm2, mk2, pe2 = encode_variants(g_exact, muts)
    vp3, vw3, vm3, mk3, pe3 = encode_variants(g_pdb_rot, muts)

    with torch.no_grad():
        nz1, _ = model.forward_protein(
            g_orig.to_torch("cpu"),
            torch.tensor(plm_emb),
            torch.tensor(wt_idx),
        )
        mu1, _, _, _ = model.score_variants(
            nz1,
            torch.tensor(plm_llr),
            torch.tensor(vp1),
            torch.tensor(vw1),
            torch.tensor(vm1),
            torch.tensor(mk1),
            torch.tensor(pe1),
        )
        nz2, _ = model.forward_protein(
            g_exact.to_torch("cpu"),
            torch.tensor(plm_emb),
            torch.tensor(wt_idx),
        )
        mu2, _, _, _ = model.score_variants(
            nz2,
            torch.tensor(plm_llr),
            torch.tensor(vp2),
            torch.tensor(vw2),
            torch.tensor(vm2),
            torch.tensor(mk2),
            torch.tensor(pe2),
        )
        nz3, _ = model.forward_protein(
            g_pdb_rot.to_torch("cpu"),
            torch.tensor(plm_emb),
            torch.tensor(wt_idx),
        )
        mu3, _, _, _ = model.score_variants(
            nz3,
            torch.tensor(plm_llr),
            torch.tensor(vp3),
            torch.tensor(vw3),
            torch.tensor(vm3),
            torch.tensor(mk3),
            torch.tensor(pe3),
        )

    assert torch.allclose(mu1, mu2, atol=1e-5)
    # PDB %8.3f text serialization round-trip remains invariant even across symmetric k-NN tie swaps
    assert torch.allclose(mu1, mu3, atol=1e-2)


def test_epistasis_permutation_symmetry_and_pair_features(mini_pdb_text: str) -> None:
    s = load_structure(mini_pdb_text, name="sym")
    g = build_protein_graph(s, k_neighbors=10)
    pe_ab = compute_pair_edge_features(g, np.array([1]), np.array([7]))
    pe_ba = compute_pair_edge_features(g, np.array([7]), np.array([1]))
    assert np.allclose(pe_ab, pe_ba, atol=1e-6)

    torch.manual_seed(11)
    cfg = GeoEpiNetConfig(plm_dim=32, hidden_dim=64, num_layers=2, dropout=0.0)
    model = GeoEpiNet(cfg).eval()
    # Perturb zero-init epistasis output head slightly so non-zero symmetry is actually exercised
    assert model.epistasis_head is not None
    with torch.no_grad():
        model.epistasis_head.out_proj.weight.fill_(0.15)
        model.epistasis_head.out_proj.bias.fill_(0.05)

    scorer = BLOSUMFallbackScorer(embedding_dim=32)
    plm_emb = scorer.get_residue_embeddings(s.sequence)
    plm_llr = scorer.score_landscape(s.sequence)
    wt_idx = np.array([AA_TO_IDX[aa] for aa in s.sequence], dtype=np.int64)

    seq = s.sequence
    m_ab = f"{seq[1]}2W:{seq[7]}8K"
    m_ba = f"{seq[7]}8K:{seq[1]}2W"
    # Encode manually in reverse order without canonical sorting
    from protforge.io.sequence import Mutation

    raw_ab = (Mutation(2, seq[1], "W"), Mutation(8, seq[7], "K"))
    raw_ba = (Mutation(8, seq[7], "K"), Mutation(2, seq[1], "W"))
    vp, vw, vm, mk, pe = encode_variants(g, [raw_ab, raw_ba])
    assert m_ab != m_ba

    with torch.no_grad():
        nz, _ = model.forward_protein(g.to_torch("cpu"), torch.tensor(plm_emb), torch.tensor(wt_idx))
        mu, _, _, epi = model.score_variants(
            nz,
            torch.tensor(plm_llr),
            torch.tensor(vp),
            torch.tensor(vw),
            torch.tensor(vm),
            torch.tensor(mk),
            torch.tensor(pe),
        )
    assert torch.allclose(epi[0], epi[1], atol=1e-5)
    assert torch.allclose(mu[0], mu[1], atol=1e-5)


def test_listmle_and_composite_ranking_loss_gradients() -> None:
    preds = torch.tensor([0.2, 1.5, -0.8, 0.9], requires_grad=True)
    log_var = torch.tensor([-1.0, -0.5, 0.0, -0.2], requires_grad=True)
    targets = torch.tensor([1.0, 4.0, -2.0, 2.5])

    loss_mle = listmle_loss(preds, targets)
    assert torch.isfinite(loss_mle)

    crit = CompositeRankingLoss()
    total, stats = crit(preds, log_var, targets)
    assert torch.isfinite(total)
    assert stats["loss_total"] > 0.0
    total.backward()
    assert preds.grad is not None and torch.all(torch.isfinite(preds.grad))
    assert log_var.grad is not None and torch.all(torch.isfinite(log_var.grad))
