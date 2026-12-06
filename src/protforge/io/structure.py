"""3D protein structure loading, AlphaFold DB fetching, SASA/RSA, and contact graphs."""

from __future__ import annotations

import io
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import requests
from Bio.PDB import MMCIFParser, PDBParser, ShrakeRupley, calc_dihedral
from Bio.PDB.Polypeptide import is_aa
from Bio.PDB.Structure import Structure
from Bio.SeqUtils import seq1

from protforge.config import default_cache_root

# Theoretical maximum solvent accessible surface area (Tien et al., 2013, PLoS ONE, Å^2)
MAX_ASA_TIEN: dict[str, float] = {
    "A": 129.0,
    "R": 274.0,
    "N": 195.0,
    "D": 193.0,
    "C": 167.0,
    "E": 223.0,
    "Q": 225.0,
    "G": 104.0,
    "H": 224.0,
    "I": 197.0,
    "L": 201.0,
    "K": 236.0,
    "M": 224.0,
    "F": 240.0,
    "P": 159.0,
    "S": 155.0,
    "T": 172.0,
    "W": 285.0,
    "Y": 263.0,
    "V": 174.0,
}

ALPHAFOLD_API_TEMPLATE = "https://alphafold.ebi.ac.uk/api/prediction/{uniprot_id}"


@dataclass
class ResidueNode:
    """Structural representation of a single amino acid residue in 3D space."""

    index: int  # 0-based index along parsed chain sequence
    resseq: int  # PDB residue number
    aa: str  # 1-letter amino acid code
    ca_coord: np.ndarray  # shape (3,)
    cb_coord: np.ndarray  # shape (3,) - virtual C-beta for Glycine
    b_factor: float  # B-factor or AlphaFold pLDDT
    sasa: float  # Solvent Accessible Surface Area (Å^2)
    rsa: float  # Relative Solvent Accessibility in [0, 1]
    secondary_structure: str  # 'H' (helix), 'E' (strand), 'C' (coil/loop)
    n_coord: np.ndarray | None = None  # shape (3,) backbone N
    c_coord: np.ndarray | None = None  # shape (3,) backbone C
    phi: float = 0.0  # radians
    psi: float = 0.0  # radians
    omega: float = math.pi  # radians

    @property
    def pos(self) -> int:
        """1-based sequence position."""
        return self.index + 1

    @property
    def burial(self) -> float:
        """Residue burial score in [0, 1], where 1 = completely buried core."""
        return float(np.clip(1.0 - self.rsa, 0.0, 1.0))


@dataclass
class ProteinStructure:
    """Parsed 3D protein structure with precomputed spatial contact graph."""

    name: str
    chain_id: str
    sequence: str
    residues: list[ResidueNode]
    pdb_text: str
    cb_distance_matrix: np.ndarray  # shape (L, L)
    contact_counts: np.ndarray  # shape (L,)
    contact_cutoff: float = 8.0
    mean_plddt: float | None = None

    @property
    def length(self) -> int:
        return len(self.sequence)

    def get_residue(self, pos: int) -> ResidueNode:
        """Return ResidueNode by 1-based sequence position."""
        if pos < 1 or pos > self.length:
            raise IndexError(f"Position {pos} out of range [1, {self.length}].")
        return self.residues[pos - 1]

    def distance(self, pos_a: int, pos_b: int) -> float:
        """Return C-beta Euclidean distance (Å) between two 1-based positions."""
        return float(self.cb_distance_matrix[pos_a - 1, pos_b - 1])

    def get_neighbors(self, pos: int, cutoff: float | None = None) -> list[tuple[int, float]]:
        """Return list of (neighbor_1based_pos, distance_angstrom) within cutoff."""
        thr = self.contact_cutoff if cutoff is None else cutoff
        idx = pos - 1
        dists = self.cb_distance_matrix[idx]
        neighbors = [
            (j + 1, float(d))
            for j, d in enumerate(dists)
            if j != idx and d <= thr
        ]
        neighbors.sort(key=lambda x: x[1])
        return neighbors

    def pdb_with_bfactor(
        self,
        values: Sequence[float],
        *,
        vmin: float | None = None,
        vmax: float | None = None,
    ) -> str:
        """Return PDB text with B-factor column mapped to [0, 100] from per-residue values."""
        if len(values) != self.length:
            raise ValueError(f"Expected {self.length} values, got {len(values)}.")
        arr = np.asarray(values, dtype=float)
        lo = float(np.nanmin(arr)) if vmin is None else vmin
        hi = float(np.nanmax(arr)) if vmax is None else vmax
        span = hi - lo if abs(hi - lo) > 1e-8 else 1.0
        scaled = np.clip((arr - lo) / span * 100.0, 0.0, 100.0)

        resseq_to_val = {
            res.resseq: float(scaled[res.index]) for res in self.residues
        }
        updated_lines: list[str] = []
        for line in self.pdb_text.splitlines():
            if line.startswith(("ATOM  ", "HETATM")) and len(line) >= 66:
                chain = line[21].strip() or self.chain_id
                try:
                    resseq = int(line[22:26].strip())
                except ValueError:
                    updated_lines.append(line)
                    continue
                if chain == self.chain_id and resseq in resseq_to_val:
                    bf = f"{resseq_to_val[resseq]:6.2f}"
                    line = f"{line[:60]}{bf}{line[66:]}"
            updated_lines.append(line)
        return "\n".join(updated_lines) + "\n"


def _virtual_cb(n_coord: np.ndarray, ca_coord: np.ndarray, c_coord: np.ndarray) -> np.ndarray:
    """Construct ideal virtual C-beta coordinates for Glycine from N, CA, C backbone atoms."""
    b = ca_coord - n_coord
    c = c_coord - ca_coord
    a = np.cross(b, c)
    return -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + ca_coord


def _assign_secondary_structure(
    residues_bio: list,
) -> tuple[list[str], list[tuple[float, float, float]]]:
    """Compute backbone (phi, psi, omega) in radians and lightweight 3-state SS (H/E/C)."""
    n = len(residues_bio)
    ss = ["C"] * n
    angles: list[tuple[float, float, float]] = [(0.0, 0.0, math.pi)] * n
    for i, res in enumerate(residues_bio):
        phi_rad = 0.0
        psi_rad = 0.0
        omega_rad = math.pi
        if i > 0:
            prev_res = residues_bio[i - 1]
            if "C" in prev_res and "N" in res and "CA" in res and "C" in res:
                phi_rad = float(
                    calc_dihedral(
                        prev_res["C"].get_vector(),
                        res["N"].get_vector(),
                        res["CA"].get_vector(),
                        res["C"].get_vector(),
                    )
                )
            if "CA" in prev_res and "C" in prev_res and "N" in res and "CA" in res:
                omega_rad = float(
                    calc_dihedral(
                        prev_res["CA"].get_vector(),
                        prev_res["C"].get_vector(),
                        res["N"].get_vector(),
                        res["CA"].get_vector(),
                    )
                )
        if i < n - 1:
            next_res = residues_bio[i + 1]
            if "N" in res and "CA" in res and "C" in res and "N" in next_res:
                psi_rad = float(
                    calc_dihedral(
                        res["N"].get_vector(),
                        res["CA"].get_vector(),
                        res["C"].get_vector(),
                        next_res["N"].get_vector(),
                    )
                )
        angles[i] = (phi_rad, psi_rad, omega_rad)

        if 0 < i < n - 1:
            phi_deg = math.degrees(phi_rad)
            psi_deg = math.degrees(psi_rad)
            if -120.0 <= phi_deg <= -25.0 and -80.0 <= psi_deg <= 10.0:
                ss[i] = "H"
            elif -175.0 <= phi_deg <= -60.0 and (
                70.0 <= psi_deg <= 180.0 or -180.0 <= psi_deg <= -140.0
            ):
                ss[i] = "E"

    # Smooth isolated single-residue assignments
    smoothed = ss.copy()
    for i in range(1, n - 1):
        if ss[i] != ss[i - 1] and ss[i] != ss[i + 1]:
            smoothed[i] = ss[i - 1] if ss[i - 1] == ss[i + 1] else "C"
    return smoothed, angles


def fetch_alphafold_structure(
    uniprot_id: str,
    cache_dir: Path | None = None,
    timeout: float = 30.0,
) -> Path:
    """Fetch the latest AlphaFold DB PDB model dynamically via EBI REST API and cache locally."""
    uid = uniprot_id.strip().upper()
    if not uid or not re.fullmatch(r"[A-Z0-9_-]+", uid):
        raise ValueError(f"Invalid UniProt ID '{uniprot_id}'.")

    base_dir = (cache_dir or default_cache_root()) / "structures"
    base_dir.mkdir(parents=True, exist_ok=True)
    cached_pdb = base_dir / f"AF_{uid}.pdb"
    if cached_pdb.exists() and cached_pdb.stat().st_size > 200:
        return cached_pdb

    api_url = ALPHAFOLD_API_TEMPLATE.format(uniprot_id=uid)
    try:
        resp = requests.get(api_url, timeout=timeout)
    except requests.RequestException as exc:
        raise RuntimeError(f"Failed to contact AlphaFold DB for '{uid}': {exc}") from exc

    if resp.status_code == 404:
        raise RuntimeError(
            f"AlphaFold DB has no structure for UniProt ID '{uid}' (HTTP 404). Check that the accession is active."
        )
    if resp.status_code != 200:
        raise RuntimeError(
            f"AlphaFold DB API request failed for '{uid}' (HTTP {resp.status_code})."
        )
    entries = resp.json()
    if not entries or "pdbUrl" not in entries[0]:
        raise RuntimeError(f"No PDB model URL returned by AlphaFold DB for '{uid}'.")

    pdb_url = entries[0]["pdbUrl"]
    try:
        pdb_resp = requests.get(pdb_url, timeout=timeout)
    except requests.RequestException as exc:
        raise RuntimeError(f"Failed to contact AlphaFold DB for '{uid}': {exc}") from exc

    if pdb_resp.status_code != 200:
        raise RuntimeError(f"Failed to download AlphaFold PDB from {pdb_url}.")

    cached_pdb.write_text(pdb_resp.text, encoding="utf-8")
    return cached_pdb


def _extract_pdb_text(structure: Structure, source_path: Path | None, raw_text: str | None) -> str:
    """Return PDB text representation for 3Dmol visualization."""
    if raw_text is not None and not raw_text.lstrip().startswith("data_"):
        return raw_text
    if source_path is not None and source_path.suffix.lower() in {".pdb", ".ent"}:
        return source_path.read_text(encoding="utf-8", errors="ignore")
    from Bio.PDB import PDBIO

    buf = io.StringIO()
    io_writer = PDBIO()
    io_writer.set_structure(structure)
    io_writer.save(buf)
    return buf.getvalue()


def load_structure(
    source: str | Path,
    *,
    chain_id: str | None = None,
    contact_cutoff: float = 8.0,
    name: str | None = None,
) -> ProteinStructure:
    """Parse a PDB/mmCIF file path or raw PDB text into a ProteinStructure with SASA & contact graph."""
    source_path: Path | None = None
    raw_text: str | None = None

    if isinstance(source, Path) or (
        isinstance(source, str) and "\n" not in source and Path(source).exists()
    ):
        source_path = Path(source)
        struct_name = name or source_path.stem
        is_cif = source_path.suffix.lower() in {".cif", ".mmcif"}
        parser = MMCIFParser(QUIET=True) if is_cif else PDBParser(QUIET=True)
        structure = parser.get_structure(struct_name, str(source_path))
    else:
        raw_text = str(source)
        struct_name = name or "uploaded_structure"
        is_cif = raw_text.lstrip().startswith("data_")
        parser = MMCIFParser(QUIET=True) if is_cif else PDBParser(QUIET=True)
        structure = parser.get_structure(struct_name, io.StringIO(raw_text))

    model = next(structure.get_models())

    # Select requested chain or the longest standard polypeptide chain
    selected_chain = None
    if chain_id is not None:
        if chain_id not in model:
            raise ValueError(f"Chain '{chain_id}' not found in structure '{struct_name}'.")
        selected_chain = model[chain_id]
    else:
        best_len = -1
        for ch in model:
            aa_count = sum(1 for r in ch if is_aa(r, standard=True) and "CA" in r)
            if aa_count > best_len:
                best_len = aa_count
                selected_chain = ch
    if selected_chain is None:
        raise ValueError(f"No valid polypeptide chain found in structure '{struct_name}'.")

    # Compute Shrake-Rupley SASA at residue level on the selected chain
    sr = ShrakeRupley()
    sr.compute(selected_chain, level="R")

    residues_bio = [
        res for res in selected_chain if is_aa(res, standard=True) and "CA" in res
    ]
    if not residues_bio:
        raise ValueError(
            f"Chain '{selected_chain.id}' in '{struct_name}' contains no standard amino acids."
        )

    ss_list, angles_list = _assign_secondary_structure(residues_bio)

    nodes: list[ResidueNode] = []
    seq_chars: list[str] = []
    cb_coords: list[np.ndarray] = []
    bfactors: list[float] = []

    for idx, res in enumerate(residues_bio):
        aa1 = seq1(res.get_resname()).upper()
        if aa1 not in MAX_ASA_TIEN:
            continue
        ca = res["CA"].get_coord().astype(float)
        n_c = res["N"].get_coord().astype(float) if "N" in res else ca + np.array([-1.2, 0.0, 0.0])
        c_c = res["C"].get_coord().astype(float) if "C" in res else ca + np.array([1.2, 0.0, 0.0])
        if "CB" in res:
            cb = res["CB"].get_coord().astype(float)
        elif "N" in res and "C" in res:
            cb = _virtual_cb(n_c, ca, c_c)
        else:
            cb = ca.copy()

        bf = float(res["CA"].get_bfactor())
        sasa = float(getattr(res, "sasa", 0.0))
        rsa = float(np.clip(sasa / MAX_ASA_TIEN[aa1], 0.0, 1.0))
        phi_r, psi_r, omega_r = angles_list[idx]

        nodes.append(
            ResidueNode(
                index=len(nodes),
                resseq=int(res.id[1]),
                aa=aa1,
                ca_coord=ca,
                cb_coord=cb,
                b_factor=bf,
                sasa=sasa,
                rsa=rsa,
                secondary_structure=ss_list[idx],
                n_coord=n_c,
                c_coord=c_c,
                phi=phi_r,
                psi=psi_r,
                omega=omega_r,
            )
        )
        seq_chars.append(aa1)
        cb_coords.append(cb)
        bfactors.append(bf)

    coords_arr = np.vstack(cb_coords)  # (L, 3)
    diff = coords_arr[:, None, :] - coords_arr[None, :, :]
    dist_mat = np.linalg.norm(diff, axis=-1)
    contact_mask = (dist_mat <= contact_cutoff) & (dist_mat > 1e-6)
    contact_counts = contact_mask.sum(axis=1).astype(int)

    bf_arr = np.asarray(bfactors, dtype=float)
    mean_plddt = float(bf_arr.mean()) if (bf_arr.size > 0 and bf_arr.max() <= 100.0) else None

    pdb_text = _extract_pdb_text(structure, source_path, raw_text)
    return ProteinStructure(
        name=struct_name,
        chain_id=str(selected_chain.id),
        sequence="".join(seq_chars),
        residues=nodes,
        pdb_text=pdb_text,
        cb_distance_matrix=dist_mat,
        contact_counts=contact_counts,
        contact_cutoff=contact_cutoff,
        mean_plddt=mean_plddt,
    )
