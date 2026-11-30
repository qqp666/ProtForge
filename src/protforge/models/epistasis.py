"""3D spatial epistasis modeling for combinatorial multi-point protein mutations."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from protforge.io.sequence import Mutation
from protforge.io.structure import ProteinStructure
from protforge.models.geometry import AA_CHARGE, AA_HYDROPATHY, AA_VOLUME


@dataclass(frozen=True)
class EpistasisPair:
    """Pairwise 3D spatial epistatic interaction between two co-occurring mutations."""

    mut_a: str
    mut_b: str
    distance_angstrom: float
    kernel_weight: float
    electrostatic_coupling: float
    steric_coupling: float
    hydrophobic_coupling: float
    total_coupling: float
    mechanism: str


class EpistasisModel:
    """Models non-additive pairwise epistatic coupling from 3D spatial proximity."""

    def __init__(
        self,
        structure: ProteinStructure,
        *,
        d0: float = 4.5,
        sigma: float = 3.0,
        max_distance: float = 12.0,
    ) -> None:
        self.structure = structure
        self.d0 = d0
        self.sigma = sigma
        self.max_distance = max_distance

    def _spatial_kernel(self, distance: float) -> float:
        """Smooth distance decay kernel in [0, 1] peaking for direct contacts <= d0."""
        if distance > self.max_distance:
            return 0.0
        excess = max(0.0, distance - self.d0)
        return float(math.exp(-((excess ** 2) / (2.0 * (self.sigma ** 2)))))

    def score_pair(self, m_a: Mutation, m_b: Mutation) -> EpistasisPair:
        """Compute physical 3D epistatic interaction between two mutations."""
        dist = self.structure.distance(m_a.pos, m_b.pos)
        k_w = self._spatial_kernel(dist)
        if k_w <= 1e-6 or m_a.is_synonymous or m_b.is_synonymous:
            return EpistasisPair(
                mut_a=m_a.code,
                mut_b=m_b.code,
                distance_angstrom=dist,
                kernel_weight=k_w,
                electrostatic_coupling=0.0,
                steric_coupling=0.0,
                hydrophobic_coupling=0.0,
                total_coupling=0.0,
                mechanism="spatially_distant",
            )

        node_a = self.structure.get_residue(m_a.pos)
        node_b = self.structure.get_residue(m_b.pos)
        avg_burial = 0.5 * (node_a.burial + node_b.burial)

        dq_a = AA_CHARGE[m_a.mut] - AA_CHARGE[m_a.wt]
        dq_b = AA_CHARGE[m_b.mut] - AA_CHARGE[m_b.wt]
        dv_a = (AA_VOLUME[m_a.mut] - AA_VOLUME[m_a.wt]) / 60.0
        dv_b = (AA_VOLUME[m_b.mut] - AA_VOLUME[m_b.wt]) / 60.0
        dh_a = (AA_HYDROPATHY[m_a.mut] - AA_HYDROPATHY[m_a.wt]) / 4.5
        dh_b = (AA_HYDROPATHY[m_b.mut] - AA_HYDROPATHY[m_b.wt]) / 4.5

        # 1. Electrostatic coupling: opposite charges compensate (salt bridge), same charges repel
        elec_prod = dq_a * dq_b
        if elec_prod < 0:
            elec_coupling = 0.85 * abs(elec_prod) * k_w
        elif elec_prod > 0:
            elec_coupling = -1.10 * elec_prod * k_w
        else:
            elec_coupling = 0.0

        # 2. Steric volume coupling: opposite volume shifts compensate (knobs-into-holes),
        # while simultaneous bulky insertions clash strongly in buried cores
        vol_prod = dv_a * dv_b
        if dv_a > 0 and dv_b > 0:
            steric_coupling = -1.05 * vol_prod * (0.35 + 0.85 * avg_burial) * k_w
        elif vol_prod < 0:
            steric_coupling = 0.55 * min(abs(vol_prod), 1.5) * (0.3 + 0.7 * avg_burial) * k_w
        else:
            # Double cavity creation in core is weakly negative
            steric_coupling = -0.35 * vol_prod * avg_burial * k_w

        # 3. Cooperative hydrophobic core disruption (both losing hydrophobicity in buried contact)
        if dh_a < 0 and dh_b < 0 and avg_burial > 0.45:
            hydro_coupling = -0.75 * (abs(dh_a) * abs(dh_b)) * avg_burial * k_w
        elif dh_a > 0 and dh_b > 0 and avg_burial > 0.55:
            hydro_coupling = 0.25 * (dh_a * dh_b) * avg_burial * k_w
        else:
            hydro_coupling = 0.0

        # 4. Local sequence backbone cooperativity (adjacent Proline disruption)
        local_pen = 0.0
        if abs(m_a.pos - m_b.pos) <= 2 and (m_a.mut == "P" and m_b.mut == "P"):
            local_pen = -0.80 * k_w

        total = float(elec_coupling + steric_coupling + hydro_coupling + local_pen)

        # Human-readable dominant mechanism label
        terms = {
            "salt_bridge_rescue" if elec_coupling > 0 else "electrostatic_repulsion": abs(elec_coupling),
            "cavity_compensation" if steric_coupling > 0 else "steric_clash": abs(steric_coupling),
            "core_hydrophobic_cooperativity": abs(hydro_coupling),
        }
        dom_mech = max(terms, key=terms.get) if max(terms.values()) > 0.05 else "weak_contact_coupling"

        return EpistasisPair(
            mut_a=m_a.code,
            mut_b=m_b.code,
            distance_angstrom=dist,
            kernel_weight=k_w,
            electrostatic_coupling=float(elec_coupling),
            steric_coupling=float(steric_coupling),
            hydrophobic_coupling=float(hydro_coupling),
            total_coupling=total,
            mechanism=dom_mech,
        )

    def score_mutations(
        self,
        mutations: Sequence[Mutation],
    ) -> tuple[float, list[EpistasisPair]]:
        """Compute total 3D spatial epistasis score and detailed pairwise interactions."""
        if len(mutations) < 2:
            return 0.0, []
        pairs: list[EpistasisPair] = []
        total = 0.0
        for i in range(len(mutations)):
            for j in range(i + 1, len(mutations)):
                pair = self.score_pair(mutations[i], mutations[j])
                pairs.append(pair)
                total += pair.total_coupling
        return float(total), pairs
