"""NSGA-II multi-objective Pareto rational protein design engine with site protection."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from protforge.config import STANDARD_AAS
from protforge.design.objectives import DesignObjectives, evaluate_candidate_objectives
from protforge.io.sequence import Mutation, format_mutations
from protforge.models.fusion import GeoPLMFusion
from protforge.models.geometry import compute_developability


@dataclass
class DesignCandidate:
    """Single candidate variant discovered by ParetoDesigner."""

    mutations: tuple[Mutation, ...]
    mutation_str: str
    objectives: DesignObjectives
    total_fused_score: float
    epistasis_score: float
    solubility_index: float
    gravy: float
    isoelectric_point: float
    pareto_rank: int = 0
    crowding_distance: float = 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "mutation": self.mutation_str,
            "num_mutations": len(self.mutations),
            "pareto_rank": self.pareto_rank,
            "total_fused_score": self.total_fused_score,
            "evolutionary_fitness": self.objectives.evolutionary_fitness,
            "structural_stability": self.objectives.structural_stability,
            "delta_developability": self.objectives.developability,
            "epistasis_score": self.epistasis_score,
            "solubility_index": self.solubility_index,
            "gravy": self.gravy,
            "isoelectric_point": self.isoelectric_point,
            "crowding_distance": self.crowding_distance,
        }


@dataclass
class DesignResult:
    """Output of NSGA-II multi-objective design run."""

    pareto_frontier: list[DesignCandidate]
    final_population: list[DesignCandidate]
    history: pd.DataFrame

    def to_dataframe(self, pareto_only: bool = True) -> pd.DataFrame:
        items = self.pareto_frontier if pareto_only else self.final_population
        df = pd.DataFrame([c.to_dict() for c in items])
        if not df.empty:
            df = df.sort_values(
                by=["pareto_rank", "total_fused_score"], ascending=[True, False]
            ).reset_index(drop=True)
        return df


def _dominates(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    """Return True if objective vector a Pareto-dominates b (all objectives maximized)."""
    ge_all = all(x >= y for x, y in zip(a, b, strict=True))
    gt_any = any(x > y for x, y in zip(a, b, strict=True))
    return ge_all and gt_any


def fast_non_dominated_sort(obj_vectors: list[tuple[float, ...]]) -> list[list[int]]:
    """Standard Deb et al. (2002) O(M N^2) fast non-dominated sorting."""
    n = len(obj_vectors)
    S: list[list[int]] = [[] for _ in range(n)]
    n_dom = [0] * n
    fronts: list[list[int]] = [[]]

    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if _dominates(obj_vectors[p], obj_vectors[q]):
                S[p].append(q)
            elif _dominates(obj_vectors[q], obj_vectors[p]):
                n_dom[p] += 1
        if n_dom[p] == 0:
            fronts[0].append(p)

    i = 0
    while i < len(fronts) and fronts[i]:
        next_front: list[int] = []
        for p in fronts[i]:
            for q in S[p]:
                n_dom[q] -= 1
                if n_dom[q] == 0:
                    next_front.append(q)
        i += 1
        if next_front:
            fronts.append(next_front)
    return [f for f in fronts if f]


def compute_crowding_distances(
    front: list[int],
    obj_vectors: list[tuple[float, ...]],
) -> dict[int, float]:
    """Compute NSGA-II crowding distance for diversity preservation along a front."""
    if not front:
        return {}
    m = len(obj_vectors[0])
    dist = {idx: 0.0 for idx in front}
    if len(front) <= 2:
        for idx in front:
            dist[idx] = float("inf")
        return dist

    for obj_i in range(m):
        sorted_f = sorted(front, key=lambda idx: obj_vectors[idx][obj_i])
        dist[sorted_f[0]] = float("inf")
        dist[sorted_f[-1]] = float("inf")
        f_min = obj_vectors[sorted_f[0]][obj_i]
        f_max = obj_vectors[sorted_f[-1]][obj_i]
        span = f_max - f_min
        if span <= 1e-12:
            continue
        for k in range(1, len(sorted_f) - 1):
            if dist[sorted_f[k]] == float("inf"):
                continue
            prev_v = obj_vectors[sorted_f[k - 1]][obj_i]
            next_v = obj_vectors[sorted_f[k + 1]][obj_i]
            dist[sorted_f[k]] += (next_v - prev_v) / span
    return dist


class ParetoDesigner:
    """NSGA-II multi-objective combinatorial protein mutant designer."""

    def __init__(
        self,
        fusion: GeoPLMFusion,
        *,
        protected_positions: Sequence[int] = (),
        allowed_positions: Sequence[int] | None = None,
        min_mutations: int = 1,
        max_mutations: int = 4,
        top_single_pool: int = 120,
        random_state: int = 42,
    ) -> None:
        self.fusion = fusion
        self.protected_positions = set(int(p) for p in protected_positions)
        self.min_mutations = max(1, min_mutations)
        self.max_mutations = max(self.min_mutations, max_mutations)
        self.random_state = random_state

        all_pos = (
            list(range(1, fusion.structure.length + 1))
            if allowed_positions is None
            else [int(p) for p in allowed_positions]
        )
        self.mutable_positions = [
            p for p in all_pos if 1 <= p <= fusion.structure.length and p not in self.protected_positions
        ]
        if not self.mutable_positions:
            raise ValueError("No mutable positions remain after applying protected_positions.")

        self._wt_dev = compute_developability(fusion.structure.sequence)["developability_score"]
        self._candidate_pool = self._build_smart_single_pool(top_single_pool)
        self._eval_cache: dict[str, DesignCandidate] = {}

    def _build_smart_single_pool(self, top_k: int) -> list[Mutation]:
        """Build a high-potential single-mutation pool guided by zero-shot fused scores."""
        scored: list[tuple[float, Mutation]] = []
        seq = self.fusion.structure.sequence
        for pos in self.mutable_positions:
            wt = seq[pos - 1]
            for j, aa in enumerate(STANDARD_AAS):
                if aa == wt:
                    continue
                s = float(self.fusion.fused_matrix[pos - 1, j])
                scored.append((s, Mutation(pos=pos, wt=wt, mut=aa)))
        scored.sort(key=lambda x: x[0], reverse=True)
        # Keep top-K high-fitness mutations plus a small diverse tail for exploration
        limit = min(len(scored), max(top_k, len(self.mutable_positions) * 2))
        return [m for _, m in scored[:limit]]

    def _evaluate(self, mutations: tuple[Mutation, ...]) -> DesignCandidate:
        canonical = tuple(sorted(mutations, key=lambda m: m.pos))
        key = format_mutations(canonical)
        if key in self._eval_cache:
            return self._eval_cache[key]

        obj, fused, meta = evaluate_candidate_objectives(
            self.fusion, canonical, wt_developability=self._wt_dev
        )
        cand = DesignCandidate(
            mutations=canonical,
            mutation_str=key,
            objectives=obj,
            total_fused_score=fused,
            epistasis_score=float(meta["epistasis_score"]),
            solubility_index=float(meta["solubility_index"]),
            gravy=float(meta["gravy"]),
            isoelectric_point=float(meta["isoelectric_point"]),
        )
        self._eval_cache[key] = cand
        return cand

    def _random_individual(self, rng: np.random.Generator) -> tuple[Mutation, ...]:
        max_k = min(self.max_mutations, len(self.mutable_positions))
        k = int(rng.integers(self.min_mutations, max_k + 1))
        chosen: dict[int, Mutation] = {}
        pool_n = len(self._candidate_pool)
        attempts = 0
        while len(chosen) < k and attempts < k * 15:
            attempts += 1
            m = self._candidate_pool[int(rng.integers(0, pool_n))]
            if m.pos not in chosen:
                chosen[m.pos] = m
        if not chosen:
            chosen[self._candidate_pool[0].pos] = self._candidate_pool[0]
        return tuple(sorted(chosen.values(), key=lambda x: x.pos))

    def _crossover(
        self,
        p1: tuple[Mutation, ...],
        p2: tuple[Mutation, ...],
        rng: np.random.Generator,
    ) -> tuple[Mutation, ...]:
        combined: dict[int, Mutation] = {}
        for m in p1:
            combined[m.pos] = m
        for m in p2:
            if m.pos not in combined or rng.random() < 0.5:
                combined[m.pos] = m
        items = list(combined.values())
        rng.shuffle(items)
        max_k = min(self.max_mutations, len(items))
        min_k = min(self.min_mutations, max_k)
        k = int(rng.integers(min_k, max_k + 1))
        return tuple(sorted(items[:k], key=lambda x: x.pos))

    def _mutate(
        self,
        ind: tuple[Mutation, ...],
        rng: np.random.Generator,
    ) -> tuple[Mutation, ...]:
        mut_map = {m.pos: m for m in ind}
        op = float(rng.random())
        # Add a mutation
        if op < 0.35 and len(mut_map) < min(self.max_mutations, len(self.mutable_positions)):
            for _ in range(10):
                cand = self._candidate_pool[int(rng.integers(0, len(self._candidate_pool)))]
                if cand.pos not in mut_map:
                    mut_map[cand.pos] = cand
                    break
        # Drop a mutation
        elif op < 0.65 and len(mut_map) > self.min_mutations:
            drop_pos = int(rng.choice(list(mut_map.keys())))
            del mut_map[drop_pos]
        # Substitute one mutation with another from pool or same position
        else:
            replace_pos = int(rng.choice(list(mut_map.keys())))
            if rng.random() < 0.5:
                # Change amino acid at the same position
                wt = self.fusion.structure.sequence[replace_pos - 1]
                choices = [aa for aa in STANDARD_AAS if aa != wt]
                new_aa = choices[int(rng.integers(0, len(choices)))]
                mut_map[replace_pos] = Mutation(pos=replace_pos, wt=wt, mut=new_aa)
            else:
                del mut_map[replace_pos]
                for _ in range(10):
                    cand = self._candidate_pool[int(rng.integers(0, len(self._candidate_pool)))]
                    if cand.pos not in mut_map:
                        mut_map[cand.pos] = cand
                        break
        if not mut_map:
            return self._random_individual(rng)
        return tuple(sorted(mut_map.values(), key=lambda x: x.pos))

    def _assign_ranks_and_crowding(self, pop: list[DesignCandidate]) -> list[list[int]]:
        obj_vecs = [c.objectives.as_tuple() for c in pop]
        fronts = fast_non_dominated_sort(obj_vecs)
        for rank, front in enumerate(fronts):
            cd = compute_crowding_distances(front, obj_vecs)
            for idx in front:
                pop[idx].pareto_rank = rank
                pop[idx].crowding_distance = cd[idx]
        return fronts

    def run(
        self,
        *,
        population_size: int = 50,
        generations: int = 25,
        mutation_rate: float = 0.65,
    ) -> DesignResult:
        """Run NSGA-II multi-objective optimization and return Pareto frontier variants."""
        rng = np.random.default_rng(self.random_state)

        # Seed initial population with top single mutants + random multi-mutants
        seen_keys: set[str] = set()
        pop: list[DesignCandidate] = []
        for m in self._candidate_pool[: min(population_size // 3, len(self._candidate_pool))]:
            c = self._evaluate((m,))
            if c.mutation_str not in seen_keys:
                pop.append(c)
                seen_keys.add(c.mutation_str)

        attempts = 0
        while len(pop) < population_size and attempts < population_size * 20:
            attempts += 1
            ind = self._random_individual(rng)
            c = self._evaluate(ind)
            if c.mutation_str not in seen_keys:
                pop.append(c)
                seen_keys.add(c.mutation_str)

        self._assign_ranks_and_crowding(pop)
        history_rows: list[dict[str, float]] = []

        for gen in range(generations):
            offspring: list[DesignCandidate] = []
            pop_keys = {c.mutation_str for c in pop}

            def tournament(current_pop: list[DesignCandidate]) -> DesignCandidate:
                i = int(rng.integers(0, len(current_pop)))
                j = int(rng.integers(0, len(current_pop)))
                a, b = current_pop[i], current_pop[j]
                if a.pareto_rank != b.pareto_rank:
                    return a if a.pareto_rank < b.pareto_rank else b
                return a if a.crowding_distance >= b.crowding_distance else b

            gen_attempts = 0
            while len(offspring) < population_size and gen_attempts < population_size * 10:
                gen_attempts += 1
                p1, p2 = tournament(pop), tournament(pop)
                child_muts = self._crossover(p1.mutations, p2.mutations, rng)
                if rng.random() < mutation_rate:
                    child_muts = self._mutate(child_muts, rng)
                child = self._evaluate(child_muts)
                if child.mutation_str not in pop_keys:
                    offspring.append(child)
                    pop_keys.add(child.mutation_str)

            combined = pop + offspring
            fronts = self._assign_ranks_and_crowding(combined)

            # Elitist environmental selection
            next_pop: list[DesignCandidate] = []
            for front in fronts:
                if len(next_pop) + len(front) <= population_size:
                    next_pop.extend(combined[i] for i in front)
                else:
                    rem = population_size - len(next_pop)
                    sorted_front = sorted(
                        front, key=lambda idx: combined[idx].crowding_distance, reverse=True
                    )
                    next_pop.extend(combined[i] for i in sorted_front[:rem])
                    break
            pop = next_pop
            fronts = self._assign_ranks_and_crowding(pop)
            pareto_0 = [pop[i] for i in fronts[0]]
            history_rows.append(
                {
                    "generation": float(gen + 1),
                    "pareto_size": float(len(pareto_0)),
                    "best_fused": float(max(c.total_fused_score for c in pareto_0)),
                    "best_evo": float(max(c.objectives.evolutionary_fitness for c in pareto_0)),
                    "best_struct": float(max(c.objectives.structural_stability for c in pareto_0)),
                    "best_dev": float(max(c.objectives.developability for c in pareto_0)),
                }
            )

        final_fronts = self._assign_ranks_and_crowding(pop)
        pareto_frontier = sorted(
            [pop[i] for i in final_fronts[0]],
            key=lambda c: c.total_fused_score,
            reverse=True,
        )
        return DesignResult(
            pareto_frontier=pareto_frontier,
            final_population=pop,
            history=pd.DataFrame(history_rows),
        )
