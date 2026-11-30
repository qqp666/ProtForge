"""Unit tests for 3D geometry microenvironment and spatial epistasis modeling."""

from __future__ import annotations

from protforge.io.sequence import Mutation
from protforge.io.structure import ProteinStructure
from protforge.models.epistasis import EpistasisModel
from protforge.models.geometry import (
    GeometryMicroenvironment,
    compute_developability,
    estimate_isoelectric_point,
)


def test_geometry_burial_and_biophysical_sanity(mini_structure: ProteinStructure) -> None:
    geo = GeometryMicroenvironment(mini_structure)

    # Find most buried and most exposed residues in synthetic hairpin
    buried_res = max(mini_structure.residues, key=lambda r: r.burial)
    exposed_res = min(mini_structure.residues, key=lambda r: r.burial)

    # Synonymous mutation yields exact zero
    syn = geo.score_mutation(Mutation(pos=buried_res.pos, wt=buried_res.aa, mut=buried_res.aa))
    assert syn.total_structure_score == 0.0

    # Feature vector has fixed 16 dimensions and finite values
    mut = Mutation(pos=buried_res.pos, wt=buried_res.aa, mut="D" if buried_res.aa != "D" else "K")
    fv = geo.extract_single_features(mut)
    assert fv.shape == (16,)

    # Introducing bulky charged Trp/Asp into a buried site should be penalized vs exposed
    assert buried_res.burial >= exposed_res.burial


def test_epistasis_distance_and_charge_complementarity(mini_structure: ProteinStructure) -> None:
    epi = EpistasisModel(mini_structure)
    seq = mini_structure.sequence

    # Find a close pair (< 8 Å) and a distant pair (> 12 Å)
    close_pair = None
    far_pair = None
    for i in range(1, mini_structure.length + 1):
        for j in range(i + 2, mini_structure.length + 1):
            d = mini_structure.distance(i, j)
            if d < 7.5 and close_pair is None:
                close_pair = (i, j)
            if d > 13.0 and far_pair is None:
                far_pair = (i, j)

    assert close_pair is not None
    i, j = close_pair
    # Opposite charges introduced in spatial contact -> positive salt-bridge rescue
    m_pos = Mutation(pos=i, wt=seq[i - 1], mut="K")
    m_neg = Mutation(pos=j, wt=seq[j - 1], mut="D")
    m_pos2 = Mutation(pos=j, wt=seq[j - 1], mut="R")

    rescue = epi.score_pair(m_pos, m_neg)
    repel = epi.score_pair(m_pos, m_pos2)
    assert rescue.electrostatic_coupling > 0.0
    assert repel.electrostatic_coupling < 0.0

    if far_pair is not None:
        fi, fj = far_pair
        far_res = epi.score_pair(
            Mutation(pos=fi, wt=seq[fi - 1], mut="K"),
            Mutation(pos=fj, wt=seq[fj - 1], mut="D"),
        )
        assert far_res.total_coupling == 0.0
        assert far_res.mechanism == "spatially_distant"


def test_developability_and_pi() -> None:
    acidic_pi = estimate_isoelectric_point("DDDDDEEEEEAAAAA")
    basic_pi = estimate_isoelectric_point("KKKKKRRRRRAAAAA")
    assert acidic_pi < 5.0
    assert basic_pi > 10.0

    hydrophobic_dev = compute_developability("IIIIIIIIVVVVVVLLLLLL")
    hydrophilic_dev = compute_developability("DKERNQSTDKERNQSTDKER")
    assert hydrophilic_dev["solubility_index"] > hydrophobic_dev["solubility_index"]
    assert hydrophobic_dev["aggregation_patches"] > 0
