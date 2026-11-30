"""Unit tests for sequence I/O, mutation notation, and 3D structure parsing."""

from __future__ import annotations

import numpy as np
import pytest

from protforge.io.sequence import (
    Mutation,
    all_single_mutations,
    apply_mutations,
    blosum62_delta,
    format_mutations,
    parse_mutation,
    parse_mutation_string,
    read_fasta,
)
from protforge.io.structure import ProteinStructure


def test_mutation_parsing_and_formatting() -> None:
    m = parse_mutation("a42w")
    assert m == Mutation(pos=42, wt="A", mut="W")
    assert m.code == "A42W"
    assert m.idx0 == 41

    multi = parse_mutation_string("G85K:A42W")
    assert [x.code for x in multi] == ["A42W", "G85K"]
    assert format_mutations(multi) == "A42W:G85K"
    assert parse_mutation_string("WT") == ()

    with pytest.raises(ValueError):
        parse_mutation_string("A10W:A10K")


def test_apply_mutations_and_fasta() -> None:
    name, seq = read_fasta(">demo_prot\nACDEF\nGHIKL\n")
    assert name == "demo_prot"
    assert seq == "ACDEFGHIKL"

    muts = parse_mutation_string("A1W:L10K")
    mut_seq = apply_mutations(seq, muts)
    assert mut_seq == "WCDEFGHIKK"

    with pytest.raises(ValueError):
        apply_mutations(seq, parse_mutation_string("G1W"))

    assert len(all_single_mutations(seq)) == 19 * len(seq)
    assert blosum62_delta("W", "W") == 0.0
    assert blosum62_delta("W", "G") < 0.0


def test_structure_loading_and_contact_graph(mini_structure: ProteinStructure) -> None:
    assert mini_structure.length == 20
    assert mini_structure.chain_id == "A"
    assert mini_structure.cb_distance_matrix.shape == (20, 20)
    assert np.allclose(mini_structure.cb_distance_matrix, mini_structure.cb_distance_matrix.T)
    assert np.allclose(np.diag(mini_structure.cb_distance_matrix), 0.0)

    for res in mini_structure.residues:
        assert 0.0 <= res.rsa <= 1.0
        assert 0.0 <= res.burial <= 1.0
        assert res.secondary_structure in {"H", "E", "C"}

    # B-factor remapping preserves PDB length and valid ATOM records
    vals = np.linspace(-2.0, 2.0, mini_structure.length)
    remapped = mini_structure.pdb_with_bfactor(vals)
    assert "ATOM  " in remapped
    assert "100.00" in remapped
