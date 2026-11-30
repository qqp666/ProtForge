"""3D structural microenvironment features, biophysical stability scoring, and developability."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from protforge.io.sequence import Mutation
from protforge.io.structure import ProteinStructure

# Amino acid biophysical property scales (standard biochemical literature)
# Side-chain/residue volume (Å^3, Zamyatnin 1972)
AA_VOLUME: dict[str, float] = {
    "G": 60.1, "A": 88.6, "S": 89.0, "C": 108.5, "D": 111.1,
    "P": 112.7, "N": 114.1, "T": 116.1, "E": 138.4, "V": 140.0,
    "Q": 143.8, "H": 153.2, "M": 162.9, "I": 166.7, "L": 166.7,
    "K": 168.6, "R": 173.4, "F": 189.9, "Y": 193.6, "W": 227.8,
}

# Kyte-Doolittle hydropathy index (higher = more hydrophobic)
AA_HYDROPATHY: dict[str, float] = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5,
    "M": 1.9, "A": 1.8, "G": -0.4, "T": -0.7, "S": -0.8,
    "W": -0.9, "Y": -1.3, "P": -1.6, "H": -3.2, "E": -3.5,
    "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}

# Net electrostatic charge at physiological pH 7.4
AA_CHARGE: dict[str, float] = {
    "K": 1.0, "R": 1.0, "H": 0.1,
    "D": -1.0, "E": -1.0,
    "A": 0.0, "C": 0.0, "F": 0.0, "G": 0.0, "I": 0.0,
    "L": 0.0, "M": 0.0, "N": 0.0, "P": 0.0, "Q": 0.0,
    "S": 0.0, "T": 0.0, "V": 0.0, "W": 0.0, "Y": 0.0,
}

# Aromaticity indicator
AA_AROMATIC: dict[str, float] = {
    aa: (1.0 if aa in {"F", "W", "Y"} else 0.0) for aa in AA_VOLUME
}

# Alpha-helix propensity (higher = more helix-favorable, inverted Pace-Scholtz scale)
AA_HELIX_PROP: dict[str, float] = {
    "A": 1.00, "L": 0.79, "M": 0.76, "R": 0.79, "K": 0.74,
    "Q": 0.61, "E": 0.60, "I": 0.59, "W": 0.51, "S": 0.50,
    "Y": 0.47, "F": 0.46, "V": 0.39, "H": 0.39, "N": 0.35,
    "T": 0.34, "C": 0.32, "D": 0.31, "G": 0.00, "P": -2.16,
}

# Beta-sheet propensity (Chou-Fasman / Minor-Kim normalized scale)
AA_SHEET_PROP: dict[str, float] = {
    "V": 1.70, "I": 1.60, "Y": 1.47, "F": 1.38, "W": 1.37,
    "L": 1.30, "T": 1.19, "C": 1.19, "Q": 1.10, "M": 1.05,
    "R": 0.93, "N": 0.89, "H": 0.87, "A": 0.83, "S": 0.75,
    "G": 0.75, "K": 0.74, "P": 0.55, "D": 0.54, "E": 0.37,
}

# Intrinsic solubility contribution (higher = more soluble / hydrophilic)
AA_SOLUBILITY: dict[str, float] = {
    "D": 1.0, "E": 1.0, "K": 0.95, "R": 0.85, "Q": 0.70,
    "N": 0.65, "S": 0.55, "T": 0.45, "H": 0.35, "P": 0.30,
    "G": 0.15, "A": 0.05, "C": -0.35, "M": -0.45, "Y": -0.55,
    "V": -0.75, "L": -0.80, "I": -0.85, "F": -0.95, "W": -1.00,
}

# Side-chain pKa values for pI estimation
_PKA_POS = {"K": 10.54, "R": 12.48, "H": 6.04}
_PKA_NEG = {"D": 3.90, "E": 4.07, "C": 8.37, "Y": 10.46}


@dataclass(frozen=True)
class BiophysicalBreakdown:
    """Interpretable 3D structure-aware biophysical stability components for a mutation."""

    burial_packing: float
    electrostatics: float
    backbone_strain: float
    total_structure_score: float
    rsa: float
    burial: float
    contact_count: int
    secondary_structure: str


class GeometryMicroenvironment:
    """Extracts 3D microenvironment features and burial-modulated stability scores."""

    def __init__(self, structure: ProteinStructure, contact_cutoff: float = 8.0) -> None:
        self.structure = structure
        self.contact_cutoff = contact_cutoff
        self._neighbor_charge = np.zeros(structure.length, dtype=float)
        self._neighbor_hydro = np.zeros(structure.length, dtype=float)
        self._neighbor_volume = np.zeros(structure.length, dtype=float)
        self._precompute_local_environments()

    def _precompute_local_environments(self) -> None:
        """Compute local 3D neighborhood electrostatic and hydrophobic microenvironment."""
        for res in self.structure.residues:
            neighbors = self.structure.get_neighbors(res.pos, cutoff=self.contact_cutoff)
            if not neighbors:
                continue
            weights = np.array([np.exp(-((d / 6.0) ** 2)) for _, d in neighbors], dtype=float)
            w_sum = float(weights.sum()) + 1e-8
            charges = np.array([AA_CHARGE[self.structure.sequence[p - 1]] for p, _ in neighbors])
            hydros = np.array([AA_HYDROPATHY[self.structure.sequence[p - 1]] for p, _ in neighbors])
            vols = np.array([AA_VOLUME[self.structure.sequence[p - 1]] for p, _ in neighbors])
            self._neighbor_charge[res.index] = float((weights * charges).sum())
            self._neighbor_hydro[res.index] = float((weights * hydros).sum() / w_sum)
            self._neighbor_volume[res.index] = float((weights * vols).sum() / w_sum)

    def score_mutation(self, mutation: Mutation) -> BiophysicalBreakdown:
        """Compute burial-modulated 3D biophysical stability score and component breakdown."""
        node = self.structure.get_residue(mutation.pos)
        if mutation.is_synonymous:
            return BiophysicalBreakdown(
                burial_packing=0.0,
                electrostatics=0.0,
                backbone_strain=0.0,
                total_structure_score=0.0,
                rsa=node.rsa,
                burial=node.burial,
                contact_count=int(self.structure.contact_counts[node.index]),
                secondary_structure=node.secondary_structure,
            )

        wt, mut = mutation.wt, mutation.mut
        burial = node.burial  # 0 = exposed surface, 1 = deep core
        contacts = int(self.structure.contact_counts[node.index])
        packing_density = min(contacts / 12.0, 1.5)

        # Normalized physicochemical shifts
        d_vol = (AA_VOLUME[mut] - AA_VOLUME[wt]) / 60.0  # ~[-2.8, +2.8]
        d_hydro = (AA_HYDROPATHY[mut] - AA_HYDROPATHY[wt]) / 4.5  # ~[-2.0, +2.0]
        d_charge = AA_CHARGE[mut] - AA_CHARGE[wt]
        d_arom = AA_AROMATIC[mut] - AA_AROMATIC[wt]
        mut_abs_q = abs(AA_CHARGE[mut])
        wt_abs_q = abs(AA_CHARGE[wt])

        # 1. Burial & Core Packing Stability
        # Steric clashes (+d_vol in packed core) are harshly penalized; large cavity creation (-d_vol) also penalized
        if d_vol > 0:
            steric_penalty = -0.95 * (d_vol ** 1.35) * (0.25 + 0.95 * burial) * (0.5 + 0.5 * packing_density)
        else:
            steric_penalty = -0.55 * (abs(d_vol) ** 1.15) * (0.15 + 0.85 * burial) * (0.5 + 0.5 * packing_density)

        # Hydrophobic matching: core prefers hydrophobic, surface prefers polar/hydrophilic
        if burial >= 0.5:
            # Losing hydrophobicity in core destabilizes folding
            hydro_term = 0.65 * d_hydro * burial - 0.45 * max(0.0, -d_hydro) * (burial ** 1.5)
        else:
            # Exposing strong hydrophobicity on surface risks aggregation/destabilization
            surface_exp = 1.0 - burial
            hydro_term = -0.35 * max(0.0, d_hydro) * surface_exp + 0.15 * max(0.0, -d_hydro) * surface_exp

        # Disulfide / Cysteine core sensitivity & aromatic pi-stacking loss
        cys_penalty = -0.55 * burial if (wt == "C" and burial > 0.6) else 0.0
        arom_term = -0.25 * abs(d_arom) * burial
        burial_packing = float(steric_penalty + hydro_term + cys_penalty + arom_term)

        # 2. Electrostatic & Local Polarity Matching
        # Introducing an uncompensated charge inside buried core incurs high desolvation penalty
        desolvation_penalty = -1.25 * max(0.0, mut_abs_q - wt_abs_q) * (burial ** 1.6)
        local_q = float(self._neighbor_charge[node.index])
        # Coulomb interaction with local 3D neighborhood: opposite charge stabilizes, same charge destabilizes
        coulomb_term = -0.30 * (d_charge * local_q) / (1.0 + abs(local_q))
        # Penalty for introducing charge in very hydrophobic local pocket
        local_h = float(self._neighbor_hydro[node.index])
        hydro_charge_clash = -0.25 * max(0.0, mut_abs_q - wt_abs_q) * max(0.0, local_h / 2.5)
        electrostatics = float(desolvation_penalty + coulomb_term + hydro_charge_clash)

        # 3. Backbone Conformation & Secondary Structure Strain
        ss = node.secondary_structure
        if ss == "H":
            ss_delta = AA_HELIX_PROP[mut] - AA_HELIX_PROP[wt]
            pro_gly_pen = -1.35 if mut == "P" else (-0.45 if mut == "G" else 0.0)
            backbone_strain = float(0.45 * ss_delta + pro_gly_pen)
        elif ss == "E":
            ss_delta = AA_SHEET_PROP[mut] - AA_SHEET_PROP[wt]
            pro_gly_pen = -1.10 if mut == "P" else 0.0
            backbone_strain = float(0.45 * ss_delta + pro_gly_pen)
        else:
            # Loops/turns often rely on Gly flexibility or Pro kinks
            turn_pen = -0.50 if (wt == "G" and mut != "G" and burial > 0.4) else 0.0
            pro_kink_pen = -0.35 if (wt == "P" and mut != "P" and burial > 0.4) else 0.0
            backbone_strain = float(turn_pen + pro_kink_pen)

        total_struct = float(burial_packing + electrostatics + backbone_strain)
        return BiophysicalBreakdown(
            burial_packing=burial_packing,
            electrostatics=electrostatics,
            backbone_strain=backbone_strain,
            total_structure_score=total_struct,
            rsa=node.rsa,
            burial=burial,
            contact_count=contacts,
            secondary_structure=ss,
        )

    def extract_single_features(self, mutation: Mutation) -> np.ndarray:
        """Return a 16-dimensional 3D structural + biophysical feature vector for a single mutation."""
        bd = self.score_mutation(mutation)
        node = self.structure.get_residue(mutation.pos)
        wt, mut = mutation.wt, mutation.mut

        d_vol = (AA_VOLUME[mut] - AA_VOLUME[wt]) / 60.0
        d_hydro = (AA_HYDROPATHY[mut] - AA_HYDROPATHY[wt]) / 4.5
        d_charge = AA_CHARGE[mut] - AA_CHARGE[wt]
        d_arom = AA_AROMATIC[mut] - AA_AROMATIC[wt]
        d_helix = AA_HELIX_PROP[mut] - AA_HELIX_PROP[wt]
        d_sheet = AA_SHEET_PROP[mut] - AA_SHEET_PROP[wt]

        return np.array(
            [
                bd.burial,
                bd.rsa,
                bd.contact_count / 15.0,
                1.0 if bd.secondary_structure == "H" else 0.0,
                1.0 if bd.secondary_structure == "E" else 0.0,
                d_vol,
                abs(d_vol) * bd.burial,
                d_hydro,
                d_hydro * bd.burial,
                d_charge,
                d_charge * self._neighbor_charge[node.index],
                d_arom,
                d_helix,
                d_sheet,
                bd.burial_packing,
                bd.electrostatics + bd.backbone_strain,
            ],
            dtype=np.float32,
        )


def estimate_isoelectric_point(sequence: str) -> float:
    """Estimate protein isoelectric point (pI) via bisection on Henderson-Hasselbalch charge."""
    seq = sequence.upper()
    pos_counts = {aa: seq.count(aa) for aa in _PKA_POS}
    neg_counts = {aa: seq.count(aa) for aa in _PKA_NEG}

    def net_charge(ph: float) -> float:
        pos = 1.0 / (1.0 + 10.0 ** (ph - 8.0))  # N-terminus
        neg = 1.0 / (1.0 + 10.0 ** (3.1 - ph))  # C-terminus
        for aa, cnt in pos_counts.items():
            if cnt:
                pos += cnt / (1.0 + 10.0 ** (ph - _PKA_POS[aa]))
        for aa, cnt in neg_counts.items():
            if cnt:
                neg += cnt / (1.0 + 10.0 ** (_PKA_NEG[aa] - ph))
        return pos - neg

    lo, hi = 0.0, 14.0
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        if net_charge(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def compute_developability(sequence: str) -> dict[str, float]:
    """Compute sequence developability metrics: GRAVY, solubility proxy, net charge, pI, aggregation."""
    seq = sequence.strip().upper()
    n = max(len(seq), 1)
    gravy = float(np.mean([AA_HYDROPATHY[aa] for aa in seq]))
    solubility_raw = float(np.mean([AA_SOLUBILITY[aa] for aa in seq]))
    net_charge = float(sum(AA_CHARGE[aa] for aa in seq))
    charge_density = abs(net_charge) / n
    pi = estimate_isoelectric_point(seq)

    # Sliding-window hydrophobic aggregation patch detector (window = 7)
    hydro_arr = np.array([AA_HYDROPATHY[aa] for aa in seq], dtype=float)
    agg_patches = 0
    if n >= 7:
        kernel = np.ones(7, dtype=float) / 7.0
        win_hydro = np.convolve(hydro_arr, kernel, mode="valid")
        agg_patches = int(np.sum(win_hydro > 1.6))

    # Composite developability score (higher = more soluble & well-behaved)
    # Penalizes extreme net charge near neutral pI (low repulsion) or overly high charge density,
    # excessive hydrophobicity, and hydrophobic aggregation patches.
    gravy_score = -max(0.0, gravy + 0.2) * 0.8 + min(0.0, gravy + 1.5) * 0.2
    agg_penalty = -0.15 * agg_patches
    charge_balance = -abs(charge_density - 0.06) * 4.0
    dev_score = float(solubility_raw + gravy_score + agg_penalty + charge_balance)

    return {
        "gravy": gravy,
        "solubility_index": solubility_raw,
        "net_charge_ph74": net_charge,
        "isoelectric_point": pi,
        "aggregation_patches": float(agg_patches),
        "developability_score": dev_score,
    }
