"""SE(3)-invariant local residue frames, RBF distances, quaternions, and k-NN 3D protein graphs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from protforge.io.structure import ProteinStructure

# 16 RBF centers covering 2.0 .. 20.0 Å for CA-CA distances
_CA_RBF_CENTERS = np.linspace(2.0, 20.0, 16, dtype=np.float32)
_CA_RBF_GAMMA = 1.0 / ((18.0 / 15.0) ** 2)

# 12 RBF centers covering 2.0 .. 16.0 Å for CB-CB distances
_CB_RBF_CENTERS = np.linspace(2.0, 16.0, 12, dtype=np.float32)
_CB_RBF_GAMMA = 1.0 / ((14.0 / 11.0) ** 2)

EDGE_FEAT_DIM = 41  # 16 (CA RBF) + 12 (CB RBF) + 3 (local dir) + 4 (quat) + 6 (seq sep)
NODE_GEO_DIM = 18  # 6 (dihedrals) + 3 (burial/rsa/contacts) + 3 (SS) + 3 (local CB) + 3 (bf/pos)


@dataclass
class ProteinGraph:
    """SE(3)-invariant 3D geometric k-NN graph representation of a protein structure."""

    sequence: str
    ca_coords: np.ndarray  # (L, 3)
    cb_coords: np.ndarray  # (L, 3)
    frames: np.ndarray  # (L, 3, 3) local orthonormal SO(3) bases (columns = [b, n, b x n])
    node_geo: np.ndarray  # (L, 18) invariant geometric & dihedral node features
    knn_idx: np.ndarray  # (L, K) neighbor indices
    edge_feat: np.ndarray  # (L, K, 41) SE(3)-invariant directed edge features
    edge_mask: np.ndarray  # (L, K) boolean mask for valid neighbors
    ca_dist_matrix: np.ndarray  # (L, L)
    cb_dist_matrix: np.ndarray  # (L, L)
    k_neighbors: int

    @property
    def length(self) -> int:
        return len(self.sequence)

    def to_torch(self, device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
        """Convert invariant graph tensors to PyTorch tensors on target device."""
        return {
            "node_geo": torch.tensor(self.node_geo, dtype=torch.float32, device=device),
            "knn_idx": torch.tensor(self.knn_idx, dtype=torch.long, device=device),
            "edge_feat": torch.tensor(self.edge_feat, dtype=torch.float32, device=device),
            "edge_mask": torch.tensor(self.edge_mask, dtype=torch.bool, device=device),
            "frames": torch.tensor(self.frames, dtype=torch.float32, device=device),
            "ca_coords": torch.tensor(self.ca_coords, dtype=torch.float32, device=device),
            "cb_coords": torch.tensor(self.cb_coords, dtype=torch.float32, device=device),
        }


def _normalize(vec: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < eps:
        return np.array([1.0, 0.0, 0.0], dtype=np.float64)
    return (vec / norm).astype(np.float64)


def _build_local_frame(n_xyz: np.ndarray, ca_xyz: np.ndarray, c_xyz: np.ndarray) -> np.ndarray:
    """Build right-handed orthonormal frame O_i in SO(3) from backbone (N, CA, C).

    Using Ingraham et al. (NeurIPS 2019) / AlphaFold2 Gram-Schmidt convention:
      u = normalize(C - CA)
      e1 = u
      v = N - CA
      e2 = normalize(v - (u . v) u)
      e3 = e1 x e2
    Under global rigid motion x -> R x + t: O_i -> R O_i (det = +1).
    """
    n64 = np.asarray(n_xyz, dtype=np.float64)
    ca64 = np.asarray(ca_xyz, dtype=np.float64)
    c64 = np.asarray(c_xyz, dtype=np.float64)
    u = _normalize(c64 - ca64)
    v = n64 - ca64
    v_orth = v - float(np.dot(u, v)) * u
    if float(np.linalg.norm(v_orth)) < 1e-6:
        # Degenerate collinear fallback
        cand = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        if abs(float(np.dot(u, cand))) > 0.9:
            cand = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        v_orth = cand - float(np.dot(u, cand)) * u
    e2 = _normalize(v_orth)
    e3 = _normalize(np.cross(u, e2))
    # Columns are basis vectors in global coordinates
    return np.column_stack([u, e2, e3]).astype(np.float64)


def rotation_matrix_to_quaternion(R: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to canonical unit quaternion [w, x, y, z] with w >= 0."""
    m00, m01, m02 = float(R[0, 0]), float(R[0, 1]), float(R[0, 2])
    m10, m11, m12 = float(R[1, 0]), float(R[1, 1]), float(R[1, 2])
    m20, m21, m22 = float(R[2, 0]), float(R[2, 1]), float(R[2, 2])

    trace = m00 + m11 + m22
    if trace > 0.0:
        s = 0.5 / np.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (m21 - m12) * s
        y = (m02 - m20) * s
        z = (m10 - m01) * s
    elif m00 > m11 and m00 > m22:
        s = 2.0 * np.sqrt(max(1.0 + m00 - m11 - m22, 1e-8))
        w = (m21 - m12) / s
        x = 0.25 * s
        y = (m01 + m10) / s
        z = (m02 + m20) / s
    elif m11 > m22:
        s = 2.0 * np.sqrt(max(1.0 + m11 - m00 - m22, 1e-8))
        w = (m02 - m20) / s
        x = (m01 + m10) / s
        y = 0.25 * s
        z = (m12 + m21) / s
    else:
        s = 2.0 * np.sqrt(max(1.0 + m22 - m00 - m11, 1e-8))
        w = (m10 - m01) / s
        x = (m02 + m20) / s
        y = (m12 + m21) / s
        z = 0.25 * s

    q = np.array([w, x, y, z], dtype=np.float32)
    q /= max(float(np.linalg.norm(q)), 1e-8)
    # Canonicalize sign: enforce w >= 0 (or first non-zero component >= 0 if w ~ 0)
    if q[0] < -1e-6 or (abs(q[0]) <= 1e-6 and (q[1] < -1e-6 or (abs(q[1]) <= 1e-6 and q[2] < 0))):
        q = -q
    return q


def _seq_sep_encoding(delta: int) -> np.ndarray:
    """6-dim signed sinusoidal + log-distance encoding of sequence separation (j - i)."""
    sign = float(np.sign(delta))
    log_d = float(np.log1p(abs(delta)) / 5.0)
    freqs = np.array([1.0, 0.25, 0.0625, 0.015], dtype=np.float32)
    return np.array(
        [
            sign,
            log_d,
            np.sin(delta * freqs[0]),
            np.cos(delta * freqs[1]),
            np.sin(delta * freqs[2]),
            np.cos(delta * freqs[3]),
        ],
        dtype=np.float32,
    )


def _directed_edge_feature(
    i: int,
    j: int,
    ca_coords: np.ndarray,
    cb_coords: np.ndarray,
    frames: np.ndarray,
    ca_dist: float,
    cb_dist: float,
) -> np.ndarray:
    """Compute 41-dim strictly SE(3)-invariant directed edge feature e_{i -> j}."""
    ca_rbf = np.exp(-_CA_RBF_GAMMA * ((ca_dist - _CA_RBF_CENTERS) ** 2)).astype(np.float32)
    cb_rbf = np.exp(-_CB_RBF_GAMMA * ((cb_dist - _CB_RBF_CENTERS) ** 2)).astype(np.float32)

    # Local relative direction: O_i^T (x_j - x_i) / ||x_j - x_i||
    diff = ca_coords[j] - ca_coords[i]
    unit_global = diff / max(float(np.linalg.norm(diff)), 1e-6)
    local_dir = (frames[i].T @ unit_global).astype(np.float32)

    # Relative orientation quaternion of O_i^T O_j (invariant under global rotation R!)
    rel_rot = frames[i].T @ frames[j]
    quat = rotation_matrix_to_quaternion(rel_rot)

    seq_enc = _seq_sep_encoding(j - i)
    return np.concatenate([ca_rbf, cb_rbf, local_dir, quat, seq_enc]).astype(np.float32)


def build_protein_graph(
    structure: ProteinStructure,
    *,
    k_neighbors: int = 16,
) -> ProteinGraph:
    """Construct an SE(3)-invariant 3D k-NN protein graph from a ProteinStructure."""
    L = structure.length
    k_eff = min(k_neighbors, max(L - 1, 1))

    ca_coords64 = np.vstack([r.ca_coord for r in structure.residues]).astype(np.float64)
    cb_coords64 = np.vstack([r.cb_coord for r in structure.residues]).astype(np.float64)
    ca_coords = ca_coords64.astype(np.float32)
    cb_coords = cb_coords64.astype(np.float32)
    frames64 = np.zeros((L, 3, 3), dtype=np.float64)
    node_geo = np.zeros((L, NODE_GEO_DIM), dtype=np.float32)

    bf_vals = np.array([r.b_factor for r in structure.residues], dtype=np.float32)
    bf_norm = np.clip(bf_vals / 100.0, 0.0, 1.5)

    for idx, res in enumerate(structure.residues):
        n_c = res.n_coord if res.n_coord is not None else (res.ca_coord + np.array([-1.2, 0.0, 0.0]))
        c_c = res.c_coord if res.c_coord is not None else (res.ca_coord + np.array([1.2, 0.0, 0.0]))
        O_i = _build_local_frame(n_c, res.ca_coord, c_c)
        frames64[idx] = O_i

        # Invariant local C-beta vector in residue frame (computed in float64)
        local_cb = (O_i.T @ (cb_coords64[idx] - ca_coords64[idx])).astype(np.float32)
        ss_h = 1.0 if res.secondary_structure == "H" else 0.0
        ss_e = 1.0 if res.secondary_structure == "E" else 0.0
        ss_c = 1.0 if res.secondary_structure not in {"H", "E"} else 0.0
        pos_frac = idx / max(L - 1, 1)

        node_geo[idx] = np.array(
            [
                np.sin(res.phi),
                np.cos(res.phi),
                np.sin(res.psi),
                np.cos(res.psi),
                np.sin(res.omega),
                np.cos(res.omega),
                res.rsa,
                res.burial,
                min(float(structure.contact_counts[idx]) / 15.0, 1.5),
                ss_h,
                ss_e,
                ss_c,
                local_cb[0],
                local_cb[1],
                local_cb[2],
                bf_norm[idx],
                np.sin(pos_frac * np.pi),
                np.cos(pos_frac * np.pi),
            ],
            dtype=np.float32,
        )

    ca_diff = ca_coords64[:, None, :] - ca_coords64[None, :, :]
    ca_dist_mat = np.linalg.norm(ca_diff, axis=-1).astype(np.float32)
    cb_dist_mat = structure.cb_distance_matrix.astype(np.float32)

    knn_idx = np.zeros((L, k_eff), dtype=np.int64)
    edge_feat = np.zeros((L, k_eff, EDGE_FEAT_DIM), dtype=np.float32)
    edge_mask = np.zeros((L, k_eff), dtype=bool)

    for i in range(L):
        dists = ca_dist_mat[i].copy()
        dists[i] = np.inf  # exclude self
        order = np.argsort(dists)[:k_eff]
        for k_pos, j in enumerate(order):
            if np.isfinite(dists[j]):
                knn_idx[i, k_pos] = int(j)
                edge_mask[i, k_pos] = True
                edge_feat[i, k_pos] = _directed_edge_feature(
                    i,
                    int(j),
                    ca_coords64,
                    cb_coords64,
                    frames64,
                    float(ca_dist_mat[i, j]),
                    float(cb_dist_mat[i, j]),
                )

    return ProteinGraph(
        sequence=structure.sequence,
        ca_coords=ca_coords,
        cb_coords=cb_coords,
        frames=frames64.astype(np.float32),
        node_geo=node_geo,
        knn_idx=knn_idx,
        edge_feat=edge_feat,
        edge_mask=edge_mask,
        ca_dist_matrix=ca_dist_mat,
        cb_dist_matrix=cb_dist_mat,
        k_neighbors=k_eff,
    )


def compute_pair_edge_features(
    graph: ProteinGraph,
    idx_a: np.ndarray,
    idx_b: np.ndarray,
) -> np.ndarray:
    """Compute symmetric SE(3)-invariant pair features for arbitrary residue pairs (a, b)."""
    n_pairs = len(idx_a)
    out = np.zeros((n_pairs, EDGE_FEAT_DIM), dtype=np.float32)
    for k in range(n_pairs):
        a = int(idx_a[k])
        b = int(idx_b[k])
        if a == b:
            continue
        ca_d = float(graph.ca_dist_matrix[a, b])
        cb_d = float(graph.cb_dist_matrix[a, b])
        eab = _directed_edge_feature(a, b, graph.ca_coords, graph.cb_coords, graph.frames, ca_d, cb_d)
        eba = _directed_edge_feature(b, a, graph.ca_coords, graph.cb_coords, graph.frames, ca_d, cb_d)
        # Strict symmetric combination so f(a, b) == f(b, a)
        out[k] = 0.5 * (eab + eba)
    return out
