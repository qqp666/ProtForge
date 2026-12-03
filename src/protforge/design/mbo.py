"""Conservative Offline Model-Based Optimization (LCB-NSGA-II & LCB-Gibbs-MCMC) + Oracle Eval."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from protforge.config import STANDARD_AAS
from protforge.design.nsga2 import compute_crowding_distances, fast_non_dominated_sort
from protforge.io.sequence import Mutation, apply_mutations, format_mutations
from protforge.models.geometry import compute_developability
from protforge.nn.geoepinet import GeoEpiEnsemble
from protforge.training.dataset import ProteinAssaySample, encode_variants


@dataclass
class MBOCandidate:
    """Candidate variant produced by Conservative Offline MBO."""

    mutations: tuple[Mutation, ...]
    mutation_str: str
    pred_mean: float
    pred_std: float
    lcb_score: float
    epistasis_effect: float
    delta_developability: float
    num_mutations: int
    pareto_rank: int = 0
    crowding_distance: float = 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "mutation": self.mutation_str,
            "num_mutations": self.num_mutations,
            "pred_mean": self.pred_mean,
            "pred_std": self.pred_std,
            "lcb_score": self.lcb_score,
            "epistasis_effect": self.epistasis_effect,
            "delta_developability": self.delta_developability,
            "pareto_rank": self.pareto_rank,
        }


@dataclass
class MBOResult:
    """Output of Conservative Offline MBO containing Pareto frontier and generation trajectories."""

    mode: str
    lcb_lambda: float
    pareto_frontier: list[MBOCandidate]
    final_population: list[MBOCandidate]
    trajectory_frames: list[dict[str, object]]  # Per-generation particles for UI comet animation

    def to_dataframe(self, pareto_only: bool = True) -> pd.DataFrame:
        items = self.pareto_frontier if pareto_only else self.final_population
        df = pd.DataFrame([c.to_dict() for c in items])
        if not df.empty:
            df = df.sort_values(
                by=["pareto_rank", "lcb_score"], ascending=[True, False]
            ).reset_index(drop=True)
        return df


class ConservativeMBODesigner:
    """Offline MBO protein designer penalizing high-uncertainty OOD regions via LCB (μ̂ - λσ̂)."""

    def __init__(
        self,
        sample: ProteinAssaySample,
        ensemble: GeoEpiEnsemble,
        *,
        lcb_lambda: float = 1.0,
        protected_positions: Sequence[int] = (),
        min_mutations: int = 1,
        max_mutations: int = 3,
        top_single_pool: int = 100,
        random_state: int = 42,
    ) -> None:
        self.sample = sample
        self.ensemble = ensemble
        self.lcb_lambda = lcb_lambda
        self.protected_positions = set(int(p) for p in protected_positions)
        self.min_mutations = max(1, min_mutations)
        self.max_mutations = max(self.min_mutations, max_mutations)
        self.random_state = random_state

        seq = sample.structure.sequence
        self.mutable_positions = [
            p for p in range(1, len(seq) + 1) if p not in self.protected_positions
        ]
        if not self.mutable_positions:
            raise ValueError("No mutable positions left after applying protected_positions.")

        self._wt_dev = compute_developability(seq)["developability_score"]
        self._eval_cache: dict[str, MBOCandidate] = {}
        self._single_pool = self._build_single_pool(top_single_pool)

    def _build_single_pool(self, top_k: int) -> list[Mutation]:
        seq = self.sample.structure.sequence
        candidates: list[Mutation] = []
        for pos in self.mutable_positions:
            wt = seq[pos - 1]
            for aa in STANDARD_AAS:
                if aa != wt:
                    candidates.append(Mutation(pos=pos, wt=wt, mut=aa))
        scored = self._evaluate_batch([tuple([m]) for m in candidates])
        scored.sort(key=lambda c: c.lcb_score, reverse=True)
        limit = min(len(scored), max(top_k, len(self.mutable_positions) * 2))
        return [c.mutations[0] for c in scored[:limit]]

    def _evaluate_batch(
        self, individuals: Sequence[tuple[Mutation, ...]]
    ) -> list[MBOCandidate]:
        results: dict[str, MBOCandidate] = {}
        missing: list[tuple[Mutation, ...]] = []
        missing_keys: list[str] = []

        for ind in individuals:
            can = tuple(sorted(ind, key=lambda m: m.pos))
            key = format_mutations(can)
            if key in self._eval_cache:
                results[key] = self._eval_cache[key]
            elif key not in results:
                missing.append(can)
                missing_keys.append(key)
                results[key] = None  # type: ignore[assignment]

        if missing:
            vp, vw, vm, mk, pe = encode_variants(self.sample.graph, missing)
            out = self.ensemble.predict_batch(
                self.sample.graph,
                self.sample.plm_emb,
                self.sample.plm_llr,
                self.sample.wt_aa_idx,
                vp,
                vw,
                vm,
                mk,
                pe,
            )
            means = out["mean"]  # type: ignore[assignment]
            stds = out["total_std"]  # type: ignore[assignment]
            epis = out["epistasis_effect"]  # type: ignore[assignment]

            for i, can in enumerate(missing):
                key = missing_keys[i]
                mut_seq = apply_mutations(self.sample.structure.sequence, can)
                dev = compute_developability(mut_seq)["developability_score"] - self._wt_dev
                mu = float(means[i])
                sd = float(stds[i])
                cand = MBOCandidate(
                    mutations=can,
                    mutation_str=key,
                    pred_mean=mu,
                    pred_std=sd,
                    lcb_score=float(mu - self.lcb_lambda * sd),
                    epistasis_effect=float(epis[i]),
                    delta_developability=float(dev),
                    num_mutations=len(can),
                )
                self._eval_cache[key] = cand
                results[key] = cand

        return [results[format_mutations(tuple(sorted(ind, key=lambda m: m.pos)))] for ind in individuals]

    def _random_ind(self, rng: np.random.Generator) -> tuple[Mutation, ...]:
        max_k = min(self.max_mutations, len(self.mutable_positions))
        k = int(rng.integers(self.min_mutations, max_k + 1))
        chosen: dict[int, Mutation] = {}
        for _ in range(k * 12):
            if len(chosen) >= k:
                break
            m = self._single_pool[int(rng.integers(0, len(self._single_pool)))]
            if m.pos not in chosen:
                chosen[m.pos] = m
        if not chosen:
            chosen[self._single_pool[0].pos] = self._single_pool[0]
        return tuple(sorted(chosen.values(), key=lambda x: x.pos))

    def _mutate(self, ind: tuple[Mutation, ...], rng: np.random.Generator) -> tuple[Mutation, ...]:
        mut_map = {m.pos: m for m in ind}
        op = float(rng.random())
        if op < 0.35 and len(mut_map) < min(self.max_mutations, len(self.mutable_positions)):
            for _ in range(10):
                c = self._single_pool[int(rng.integers(0, len(self._single_pool)))]
                if c.pos not in mut_map:
                    mut_map[c.pos] = c
                    break
        elif op < 0.65 and len(mut_map) > self.min_mutations:
            del mut_map[int(rng.choice(list(mut_map.keys())))]
        else:
            pos = int(rng.choice(list(mut_map.keys())))
            wt = self.sample.structure.sequence[pos - 1]
            choices = [aa for aa in STANDARD_AAS if aa != wt]
            mut_map[pos] = Mutation(pos=pos, wt=wt, mut=choices[int(rng.integers(0, len(choices)))])
        return tuple(sorted(mut_map.values(), key=lambda x: x.pos))

    def _crossover(
        self, p1: tuple[Mutation, ...], p2: tuple[Mutation, ...], rng: np.random.Generator
    ) -> tuple[Mutation, ...]:
        comb = {m.pos: m for m in p1}
        for m in p2:
            if m.pos not in comb or rng.random() < 0.5:
                comb[m.pos] = m
        items = list(comb.values())
        rng.shuffle(items)
        max_k = min(self.max_mutations, len(items))
        min_k = min(self.min_mutations, max_k)
        k = int(rng.integers(min_k, max_k + 1))
        return tuple(sorted(items[:k], key=lambda x: x.pos))

    @staticmethod
    def _assign_fronts(pop: list[MBOCandidate]) -> list[list[int]]:
        objs = [
            (
                c.lcb_score,
                c.epistasis_effect,
                c.delta_developability,
                float(-c.num_mutations),
            )
            for c in pop
        ]
        fronts = fast_non_dominated_sort(objs)
        for rank, f in enumerate(fronts):
            cd = compute_crowding_distances(f, objs)
            for idx in f:
                pop[idx].pareto_rank = rank
                pop[idx].crowding_distance = cd[idx]
        return fronts

    def run(
        self,
        *,
        mode: Literal["lcb_nsga2", "naive_nsga2", "lcb_gibbs_mcmc"] = "lcb_nsga2",
        population_size: int = 48,
        generations: int = 20,
    ) -> MBOResult:
        """Execute Conservative Offline MBO and capture trajectory snapshots."""
        if mode == "naive_nsga2":
            self.lcb_lambda = 0.0
            self._eval_cache.clear()

        rng = np.random.default_rng(self.random_state)
        trajectory: list[dict[str, object]] = []

        if mode == "lcb_gibbs_mcmc":
            # Parallel simulated annealing / Gibbs chains guided by LCB score
            chains = [self._random_ind(rng) for _ in range(population_size)]
            chain_cands = self._evaluate_batch(chains)
            best_pool: dict[str, MBOCandidate] = {c.mutation_str: c for c in chain_cands}

            for gen in range(1, generations + 1):
                temp = max(0.08, 1.0 - gen / generations)
                proposals = [self._mutate(c.mutations, rng) for c in chain_cands]
                prop_cands = self._evaluate_batch(proposals)
                for idx, (cur, prop) in enumerate(zip(chain_cands, prop_cands, strict=True)):
                    best_pool[prop.mutation_str] = prop
                    delta = prop.lcb_score - cur.lcb_score
                    if delta >= 0 or rng.random() < np.exp(delta / temp):
                        chain_cands[idx] = prop
                fronts = self._assign_fronts(chain_cands)
                trajectory.append(
                    {
                        "generation": gen,
                        "points": [
                            {
                                "mutation": c.mutation_str,
                                "x": round(c.pred_mean, 4),
                                "y": round(c.delta_developability, 4),
                                "std": round(c.pred_std, 4),
                                "lcb": round(c.lcb_score, 4),
                                "rank": c.pareto_rank,
                                "k": c.num_mutations,
                            }
                            for c in chain_cands
                        ],
                    }
                )
            all_cands = list(best_pool.values())
            fronts = self._assign_fronts(all_cands)
            pareto = sorted([all_cands[i] for i in fronts[0]], key=lambda c: c.lcb_score, reverse=True)
            return MBOResult(
                mode=mode,
                lcb_lambda=self.lcb_lambda,
                pareto_frontier=pareto,
                final_population=sorted(all_cands, key=lambda c: c.lcb_score, reverse=True)[:population_size],
                trajectory_frames=trajectory,
            )

        # NSGA-II (either LCB or Naive)
        seed_inds: list[tuple[Mutation, ...]] = [(m,) for m in self._single_pool[: population_size // 3]]
        seen = {format_mutations(x) for x in seed_inds}
        while len(seed_inds) < population_size:
            ind = self._random_ind(rng)
            k_str = format_mutations(ind)
            if k_str not in seen:
                seed_inds.append(ind)
                seen.add(k_str)

        pop = self._evaluate_batch(seed_inds)
        self._assign_fronts(pop)

        for gen in range(1, generations + 1):
            off_inds: list[tuple[Mutation, ...]] = []
            pop_keys = {c.mutation_str for c in pop}

            def pick(cur_pop: list[MBOCandidate]) -> MBOCandidate:
                i, j = int(rng.integers(0, len(cur_pop))), int(rng.integers(0, len(cur_pop)))
                a, b = cur_pop[i], cur_pop[j]
                if a.pareto_rank != b.pareto_rank:
                    return a if a.pareto_rank < b.pareto_rank else b
                return a if a.crowding_distance >= b.crowding_distance else b

            attempts = 0
            while len(off_inds) < population_size and attempts < population_size * 10:
                attempts += 1
                child = self._crossover(pick(pop).mutations, pick(pop).mutations, rng)
                if rng.random() < 0.65:
                    child = self._mutate(child, rng)
                c_key = format_mutations(child)
                if c_key not in pop_keys:
                    off_inds.append(child)
                    pop_keys.add(c_key)

            off_cands = self._evaluate_batch(off_inds)
            combined = pop + off_cands
            fronts = self._assign_fronts(combined)
            next_pop: list[MBOCandidate] = []
            for f in fronts:
                if len(next_pop) + len(f) <= population_size:
                    next_pop.extend(combined[i] for i in f)
                else:
                    rem = population_size - len(next_pop)
                    sf = sorted(f, key=lambda idx: combined[idx].crowding_distance, reverse=True)
                    next_pop.extend(combined[i] for i in sf[:rem])
                    break
            pop = next_pop
            self._assign_fronts(pop)

            trajectory.append(
                {
                    "generation": gen,
                    "points": [
                        {
                            "mutation": c.mutation_str,
                            "x": round(c.pred_mean, 4),
                            "y": round(c.delta_developability, 4),
                            "std": round(c.pred_std, 4),
                            "lcb": round(c.lcb_score, 4),
                            "rank": c.pareto_rank,
                            "k": c.num_mutations,
                        }
                        for c in pop
                    ],
                }
            )

        fronts = self._assign_fronts(pop)
        pareto = sorted([pop[i] for i in fronts[0]], key=lambda c: c.lcb_score, reverse=True)
        return MBOResult(
            mode=mode,
            lcb_lambda=self.lcb_lambda,
            pareto_frontier=pareto,
            final_population=pop,
            trajectory_frames=trajectory,
        )


def evaluate_offline_mbo_oracle(
    full_sample: ProteinAssaySample,
    ensemble: GeoEpiEnsemble,
    *,
    train_max_fitness: float,
    lcb_lambdas: Sequence[float] = (0.0, 1.0, 2.0),
    top_k: int = 30,
    random_state: int = 42,
) -> pd.DataFrame:
    """Design-Bench style evaluation: optimize over the observed DMS pool (no hallucination)."""
    oracle_map = {m: float(y) for m, y in zip(full_sample.mutations, full_sample.fitness, strict=True)}
    n_total = full_sample.n_variants

    # Predict over all Oracle-verified variants in the assay pool
    out = ensemble.predict_batch(
        full_sample.graph,
        full_sample.plm_emb,
        full_sample.plm_llr,
        full_sample.wt_aa_idx,
        full_sample.var_pos_idx,
        full_sample.var_wt_idx,
        full_sample.var_mut_idx,
        full_sample.var_mask,
        full_sample.pair_edge_feat,
    )
    mu = np.asarray(out["mean"], dtype=float)
    sd = np.asarray(out["total_std"], dtype=float)
    y_true = full_sample.fitness.astype(float)

    rows: list[dict[str, object]] = []
    # Random selection baseline
    rng = np.random.default_rng(random_state)
    rand_idx = rng.choice(n_total, size=min(top_k, n_total), replace=False)
    rand_y = y_true[rand_idx]
    rows.append(
        {
            "dataset": full_sample.name,
            "method": "Random Search",
            "lcb_lambda": 0.0,
            "oracle_top1": float(rand_y.max()),
            "oracle_top10_mean": float(np.sort(rand_y)[-min(10, len(rand_y)) :].mean()),
            "oracle_all_mean": float(rand_y.mean()),
            "discovery_rate": float((rand_y > train_max_fitness).mean()),
            "ood_failure_rate": float((rand_y < np.percentile(y_true, 50)).mean()),
        }
    )

    for lam in lcb_lambdas:
        score = mu - lam * sd
        order = np.argsort(-score)[: min(top_k, n_total)]
        sel_y = y_true[order]
        label = "Naive Optimization (λ=0)" if lam == 0.0 else f"Conservative LCB (λ={lam:g})"
        rows.append(
            {
                "dataset": full_sample.name,
                "method": label,
                "lcb_lambda": float(lam),
                "oracle_top1": float(sel_y.max()),
                "oracle_top10_mean": float(np.sort(sel_y)[-min(10, len(sel_y)) :].mean()),
                "oracle_all_mean": float(sel_y.mean()),
                "discovery_rate": float((sel_y > train_max_fitness).mean()),
                "ood_failure_rate": float((sel_y < np.percentile(y_true, 50)).mean()),
                "best_variant": full_sample.mutations[int(order[int(np.argmax(sel_y))])],
                "best_oracle_val": float(oracle_map[full_sample.mutations[int(order[int(np.argmax(sel_y))])]]),
            }
        )
    return pd.DataFrame(rows)
