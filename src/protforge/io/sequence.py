"""Protein sequence parsing, mutation notation utilities, and BLOSUM62 baseline."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from protforge.config import AA_SET, STANDARD_AAS

_MUT_PATTERN = re.compile(r"^([A-Za-z])(\d+)([A-Za-z])$")

# Standard BLOSUM62 substitution matrix (order: ARNDCQEGHILKMFPSTWYV)
_BLOSUM62_ORDER = "ARNDCQEGHILKMFPSTWYV"
_BLOSUM62_ROWS = [
    [4, -1, -2, -2, 0, -1, -1, 0, -2, -1, -1, -1, -1, -2, -1, 1, 0, -3, -2, 0],
    [-1, 5, 0, -2, -3, 1, 0, -2, 0, -3, -2, 2, -1, -3, -2, -1, -1, -3, -2, -3],
    [-2, 0, 6, 1, -3, 0, 0, 0, 1, -3, -3, 0, -2, -3, -2, 1, 0, -4, -2, -3],
    [-2, -2, 1, 6, -3, 0, 2, -1, -1, -3, -4, -1, -3, -3, -1, 0, -1, -4, -3, -3],
    [0, -3, -3, -3, 9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1],
    [-1, 1, 0, 0, -3, 5, 2, -2, 0, -3, -2, 1, 0, -3, -1, 0, -1, -2, -1, -2],
    [-1, 0, 0, 2, -4, 2, 5, -2, 0, -3, -3, 1, -2, -3, -1, 0, -1, -3, -2, -2],
    [0, -2, 0, -1, -3, -2, -2, 6, -2, -4, -4, -2, -3, -3, -2, 0, -2, -2, -3, -3],
    [-2, 0, 1, -1, -3, 0, 0, -2, 8, -3, -3, -1, -2, -1, -2, -1, -2, -2, 2, -3],
    [-1, -3, -3, -3, -1, -3, -3, -4, -3, 4, 2, -3, 1, 0, -3, -2, -1, -3, -1, 3],
    [-1, -2, -3, -4, -1, -2, -3, -4, -3, 2, 4, -2, 2, 0, -3, -2, -1, -2, -1, 1],
    [-1, 2, 0, -1, -3, 1, 1, -2, -1, -3, -2, 5, -1, -3, -1, 0, -1, -3, -2, -2],
    [-1, -1, -2, -3, -1, 0, -2, -3, -2, 1, 2, -1, 5, 0, -2, -1, -1, -1, -1, 1],
    [-2, -3, -3, -3, -2, -3, -3, -3, -1, 0, 0, -3, 0, 6, -4, -2, -2, 1, 3, -1],
    [-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4, 7, -1, -1, -4, -3, -2],
    [1, -1, 1, 0, -1, 0, 0, 0, -1, -2, -2, 0, -1, -2, -1, 4, 1, -3, -2, -2],
    [0, -1, 0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1, 1, 5, -2, -2, 0],
    [-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1, 1, -4, -3, -2, 11, 2, -3],
    [-2, -2, -2, -3, -2, -1, -2, -3, 2, -1, -1, -2, -1, 3, -3, -2, -2, 2, 7, -1],
    [0, -3, -3, -3, -1, -2, -2, -3, -3, 3, 1, -2, 1, -1, -2, -2, 0, -3, -1, 4],
]

BLOSUM62: dict[tuple[str, str], int] = {
    (a, b): _BLOSUM62_ROWS[i][j]
    for i, a in enumerate(_BLOSUM62_ORDER)
    for j, b in enumerate(_BLOSUM62_ORDER)
}


@dataclass(frozen=True, order=True)
class Mutation:
    """Single amino acid substitution using 1-based sequence numbering."""

    pos: int
    wt: str
    mut: str

    def __post_init__(self) -> None:
        wt_u = self.wt.upper()
        mut_u = self.mut.upper()
        if self.pos < 1:
            raise ValueError(f"Mutation position must be >= 1, got {self.pos}")
        if wt_u not in AA_SET or mut_u not in AA_SET:
            raise ValueError(f"Invalid amino acid in mutation {wt_u}{self.pos}{mut_u}")
        object.__setattr__(self, "wt", wt_u)
        object.__setattr__(self, "mut", mut_u)

    @property
    def idx0(self) -> int:
        """0-based sequence index."""
        return self.pos - 1

    @property
    def code(self) -> str:
        """Standard HGVS-like single-letter substitution string (e.g., A42W)."""
        return f"{self.wt}{self.pos}{self.mut}"

    @property
    def is_synonymous(self) -> bool:
        """Return True if mutant residue equals wild-type residue."""
        return self.wt == self.mut

    def __str__(self) -> str:
        return self.code


def parse_mutation(token: str) -> Mutation:
    """Parse a single substitution token such as 'A42W'."""
    cleaned = token.strip()
    match = _MUT_PATTERN.match(cleaned)
    if not match:
        raise ValueError(f"Cannot parse mutation token '{token}'. Expected format like 'A42W'.")
    wt, pos_str, mut = match.groups()
    return Mutation(pos=int(pos_str), wt=wt.upper(), mut=mut.upper())


def parse_mutation_string(spec: str) -> tuple[Mutation, ...]:
    """Parse single or multi-point mutation notation (e.g., 'A42W:G85K' or 'WT')."""
    cleaned = spec.strip()
    if not cleaned or cleaned.upper() in {"WT", "WILDTYPE", "WILD-TYPE"}:
        return ()
    tokens = [tok for tok in re.split(r"[:;+/,|\s]+", cleaned) if tok]
    mutations = tuple(sorted(parse_mutation(tok) for tok in tokens))
    positions = [m.pos for m in mutations]
    if len(positions) != len(set(positions)):
        raise ValueError(f"Duplicate positions found in mutation specification: '{spec}'")
    return mutations


def format_mutations(mutations: Sequence[Mutation]) -> str:
    """Format a sequence of mutations into canonical colon-separated notation."""
    if not mutations:
        return "WT"
    return ":".join(m.code for m in sorted(mutations, key=lambda x: x.pos))


def apply_mutations(
    wt_sequence: str,
    mutations: Sequence[Mutation],
    *,
    strict_wt: bool = True,
) -> str:
    """Apply substitutions to a wild-type sequence with bounds and WT residue checks."""
    seq_chars = list(wt_sequence.strip().upper())
    n = len(seq_chars)
    seen_positions: set[int] = set()
    for m in mutations:
        if m.pos > n:
            raise IndexError(
                f"Mutation {m.code} exceeds sequence length {n}."
            )
        if m.pos in seen_positions:
            raise ValueError(f"Duplicate mutation at position {m.pos}.")
        seen_positions.add(m.pos)
        if strict_wt and seq_chars[m.idx0] != m.wt:
            raise ValueError(
                f"Wild-type mismatch at position {m.pos}: expected '{m.wt}', "
                f"found '{seq_chars[m.idx0]}'."
            )
        seq_chars[m.idx0] = m.mut
    return "".join(seq_chars)


def read_fasta(path_or_text: str | Path) -> tuple[str, str]:
    """Read the first protein record from a FASTA file path or raw FASTA text."""
    candidate = Path(path_or_text)
    if isinstance(path_or_text, Path) or (
        "\n" not in str(path_or_text) and candidate.exists() and candidate.is_file()
    ):
        text = candidate.read_text(encoding="utf-8")
        default_name = candidate.stem
    else:
        text = str(path_or_text)
        default_name = "query_protein"

    header = default_name
    seq_parts: list[str] = []
    started = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if started and seq_parts:
                break
            header = line[1:].strip().split()[0] or default_name
            started = True
        else:
            seq_parts.append(line.upper())
            started = True

    sequence = "".join(seq_parts)
    if not sequence:
        raise ValueError("No amino acid sequence found in FASTA input.")
    invalid = sorted(set(sequence) - AA_SET)
    if invalid:
        raise ValueError(f"Sequence contains non-standard amino acids: {invalid}")
    return header, sequence


def all_single_mutations(
    wt_sequence: str,
    positions: Sequence[int] | None = None,
) -> list[Mutation]:
    """Generate all 19 non-synonymous single substitutions for specified (or all) positions."""
    seq = wt_sequence.strip().upper()
    pos_list = list(range(1, len(seq) + 1)) if positions is None else list(positions)
    out: list[Mutation] = []
    for pos in pos_list:
        if pos < 1 or pos > len(seq):
            raise IndexError(f"Position {pos} out of range for sequence of length {len(seq)}.")
        wt = seq[pos - 1]
        for aa in STANDARD_AAS:
            if aa != wt:
                out.append(Mutation(pos=pos, wt=wt, mut=aa))
    return out


def blosum62_delta(wt: str, mut: str) -> float:
    """Return relative BLOSUM62 substitution log-odds delta: S(wt, mut) - S(wt, wt)."""
    wt_u = wt.upper()
    mut_u = mut.upper()
    return float(BLOSUM62[(wt_u, mut_u)] - BLOSUM62[(wt_u, wt_u)])
