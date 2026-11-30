"""Shared offline test fixtures for ProtForge unit tests."""

from __future__ import annotations

import math

import pytest

from protforge.io.structure import ProteinStructure, load_structure
from protforge.models.fusion import GeoPLMFusion
from protforge.models.plm import BLOSUMFallbackScorer

# 20-residue compact synthetic alpha-helix + turn mini-protein (deterministic 3D coordinates)
MINI_SEQ = "AILVFWYKDEAGPSTNQHRM"

AA3 = {
    "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE",
    "G": "GLY", "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU",
    "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN", "R": "ARG",
    "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR",
}


def build_synthetic_pdb(sequence: str = MINI_SEQ) -> str:
    """Generate a compact folded 2-helix hairpin PDB with realistic backbone & CB geometry."""
    lines: list[str] = []
    atom_id = 1
    half = len(sequence) // 2

    for idx, aa in enumerate(sequence):
        resseq = idx + 1
        res3 = AA3[aa]
        if idx < half:
            # First alpha-helix along +Z
            theta = idx * (100.0 * math.pi / 180.0)
            cx = 2.3 * math.cos(theta)
            cy = 2.3 * math.sin(theta)
            cz = idx * 1.5
            # Side-chain pointing inward for interior residues (indices 2..7)
            r_cb = 0.8 if (2 <= idx <= 7) else 3.8
            cbx = r_cb * math.cos(theta)
            cby = r_cb * math.sin(theta)
            cbz = cz
        else:
            # Antiparallel second helix packed ~5.5 Å away along +X
            j = idx - half
            theta = j * (100.0 * math.pi / 180.0)
            cx = 6.0 + 2.3 * math.cos(theta)
            cy = 2.3 * math.sin(theta)
            cz = (half - 1 - j) * 1.5
            cbx = 6.0 + (0.8 if (2 <= j <= 7) else 3.8) * math.cos(theta)
            cby = (0.8 if (2 <= j <= 7) else 3.8) * math.sin(theta)
            cbz = cz

        # Place N, CA, C, O, (CB)
        atoms = [
            ("N", cx - 0.8, cy - 0.4, cz - 0.5, "N"),
            ("CA", cx, cy, cz, "C"),
            ("C", cx + 0.8, cy + 0.3, cz + 0.6, "C"),
            ("O", cx + 1.4, cy + 0.9, cz + 0.7, "O"),
        ]
        if aa != "G":
            atoms.append(("CB", cbx, cby, cbz, "C"))

        for aname, x, y, z, elem in atoms:
            lines.append(
                f"ATOM  {atom_id:5d}  {aname:<3s} {res3:3s} A{resseq:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 85.00           {elem:>2s}"
            )
            atom_id += 1
    lines.append("END")
    return "\n".join(lines) + "\n"


@pytest.fixture(scope="session")
def mini_pdb_text() -> str:
    return build_synthetic_pdb(MINI_SEQ)


@pytest.fixture(scope="session")
def mini_structure(mini_pdb_text: str) -> ProteinStructure:
    return load_structure(mini_pdb_text, name="mini_hairpin")


@pytest.fixture(scope="session")
def mini_fusion(mini_structure: ProteinStructure) -> GeoPLMFusion:
    scorer = BLOSUMFallbackScorer()
    return GeoPLMFusion(mini_structure, scorer)
