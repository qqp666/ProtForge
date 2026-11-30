"""Few-shot active learning with uncertainty-aware ensembles (UCB / EI acquisition)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from protforge.models.fusion import GeoPLMFusion


@dataclass
class ActiveLearningPrediction:
    """Posterior mean, epistemic uncertainty, and acquisition scores over a candidate pool."""

    mutations: list[str]
    mean: np.ndarray
    std: np.ndarray
    acquisition: np.ndarray
    strategy: str

    def top_k(self, k: int = 10) -> pd.DataFrame:
        order = np.argsort(-self.acquisition)[:k]
        return pd.DataFrame(
            {
                "rank": np.arange(1, len(order) + 1),
                "mutation": [self.mutations[i] for i in order],
                "pred_mean": self.mean[order],
                "pred_std": self.std[order],
                "acquisition_score": self.acquisition[order],
            }
        )


class BootstrapRidgeEnsemble:
    """Regularized PCA + Ridge bootstrap ensemble providing fast calibrated (mean, std)."""

    def __init__(
        self,
        *,
        n_estimators: int = 20,
        alpha: float = 10.0,
        max_pca_components: int = 32,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.alpha = alpha
        self.max_pca_components = max_pca_components
        self.random_state = random_state
        self._models: list[Pipeline] = []
        self._y_best: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> BootstrapRidgeEnsemble:
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32)
        n_samples, n_features = X_arr.shape
        if n_samples < 3:
            raise ValueError(f"Need at least 3 labeled samples to fit ensemble, got {n_samples}.")

        self._y_best = float(np.max(y_arr))
        rng = np.random.default_rng(self.random_state)
        self._models = []

        for _ in range(self.n_estimators):
            # Bootstrap resample ensuring at least 2 distinct points
            idx = rng.integers(0, n_samples, size=n_samples)
            if len(np.unique(idx)) < 2:
                idx = np.arange(n_samples)
            n_comp = min(self.max_pca_components, n_samples - 1, n_features)
            steps: list[tuple[str, object]] = [("scaler", StandardScaler())]
            if n_comp >= 2 and n_features > n_comp:
                steps.append(("pca", PCA(n_components=n_comp, random_state=self.random_state)))
            steps.append(("ridge", Ridge(alpha=self.alpha)))
            pipe = Pipeline(steps)
            pipe.fit(X_arr[idx], y_arr[idx])
            self._models.append(pipe)
        return self

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (mean, std) arrays across bootstrap ensemble members."""
        if not self._models:
            raise RuntimeError("Model has not been fitted yet.")
        X_arr = np.asarray(X, dtype=np.float32)
        preds = np.vstack([m.predict(X_arr) for m in self._models])  # (E, N)
        mean = preds.mean(axis=0)
        std = preds.std(axis=0, ddof=1) + 1e-6
        return mean.astype(np.float64), std.astype(np.float64)

    @property
    def y_best(self) -> float:
        return self._y_best


def compute_acquisition(
    mean: np.ndarray,
    std: np.ndarray,
    *,
    strategy: Literal["ucb", "ei", "greedy", "random"] = "ucb",
    beta: float = 1.5,
    y_best: float | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Compute Bayesian optimization acquisition scores for candidate selection."""
    if strategy == "ucb":
        return mean + beta * std
    if strategy == "greedy":
        return mean.copy()
    if strategy == "ei":
        best = float(np.max(mean)) if y_best is None else y_best
        imp = mean - best
        z = imp / np.maximum(std, 1e-8)
        return imp * norm.cdf(z) + std * norm.pdf(z)
    if strategy == "random":
        gen = rng if rng is not None else np.random.default_rng(0)
        return gen.random(len(mean))
    raise ValueError(f"Unknown acquisition strategy: '{strategy}'")


class ActiveLearningEngine:
    """Few-shot supervised adapter & experimental batch recommender built on GeoPLM features."""

    def __init__(
        self,
        fusion: GeoPLMFusion,
        *,
        n_estimators: int = 20,
        alpha: float = 15.0,
        beta: float = 1.5,
        random_state: int = 42,
    ) -> None:
        self.fusion = fusion
        self.beta = beta
        self.random_state = random_state
        self.ensemble = BootstrapRidgeEnsemble(
            n_estimators=n_estimators,
            alpha=alpha,
            random_state=random_state,
        )

    def fit_and_recommend(
        self,
        labeled_mutations: Sequence[str],
        labeled_fitness: Sequence[float],
        candidate_mutations: Sequence[str],
        *,
        strategy: Literal["ucb", "ei", "greedy", "random"] = "ucb",
    ) -> ActiveLearningPrediction:
        """Fit ensemble on wet-lab measurements and score unlabeled candidate variants."""
        X_train = self.fusion.extract_mutation_features(labeled_mutations)
        y_train = np.asarray(labeled_fitness, dtype=np.float32)
        self.ensemble.fit(X_train, y_train)

        X_cand = self.fusion.extract_mutation_features(candidate_mutations)
        mean, std = self.ensemble.predict(X_cand)
        rng = np.random.default_rng(self.random_state)
        acq = compute_acquisition(
            mean,
            std,
            strategy=strategy,
            beta=self.beta,
            y_best=self.ensemble.y_best,
            rng=rng,
        )
        return ActiveLearningPrediction(
            mutations=list(candidate_mutations),
            mean=mean,
            std=std,
            acquisition=acq,
            strategy=strategy,
        )


def simulate_active_learning(
    X_all: np.ndarray,
    y_all: np.ndarray,
    *,
    strategies: Sequence[Literal["ucb", "ei", "greedy", "random"]] = ("ucb", "ei", "greedy", "random"),
    initial_size: int = 12,
    batch_size: int = 10,
    n_rounds: int = 6,
    n_seeds: int = 5,
    beta: float = 1.5,
    alpha: float = 15.0,
    top_fraction: float = 0.05,
) -> pd.DataFrame:
    """Simulate multi-round wet-lab active learning loops on precomputed DMS features."""
    X_arr = np.asarray(X_all, dtype=np.float32)
    y_arr = np.asarray(y_all, dtype=np.float64)
    n_total = len(y_arr)
    if n_total < initial_size + batch_size:
        raise ValueError("Dataset too small for requested initial_size and batch_size.")

    top_k_count = max(1, int(np.ceil(n_total * top_fraction)))
    top_threshold = float(np.sort(y_arr)[-top_k_count])
    oracle_top_set = set(np.where(y_arr >= top_threshold)[0].tolist())
    global_best = float(np.max(y_arr))

    records: list[dict[str, object]] = []
    for seed in range(n_seeds):
        init_rng = np.random.default_rng(1000 + seed)
        init_indices = init_rng.choice(n_total, size=initial_size, replace=False).tolist()

        for strat in strategies:
            strat_rng = np.random.default_rng(2000 + seed)
            observed = list(init_indices)
            observed_set = set(observed)

            for round_idx in range(n_rounds + 1):
                obs_y = y_arr[observed]
                hits = len(observed_set & oracle_top_set)
                records.append(
                    {
                        "seed": seed,
                        "strategy": strat,
                        "round": round_idx,
                        "n_labeled": len(observed),
                        "best_fitness": float(np.max(obs_y)),
                        "mean_top5_fitness": float(np.mean(np.sort(obs_y)[-min(5, len(obs_y)) :])),
                        "top_hits": hits,
                        "top_recall": hits / len(oracle_top_set),
                        "regret": global_best - float(np.max(obs_y)),
                    }
                )
                if round_idx == n_rounds:
                    break

                unlabeled = [i for i in range(n_total) if i not in observed_set]
                if not unlabeled:
                    break

                if strat == "random":
                    choose_n = min(batch_size, len(unlabeled))
                    chosen = strat_rng.choice(unlabeled, size=choose_n, replace=False).tolist()
                else:
                    ens = BootstrapRidgeEnsemble(
                        n_estimators=15,
                        alpha=alpha,
                        random_state=seed * 31 + round_idx,
                    )
                    ens.fit(X_arr[observed], y_arr[observed])
                    mean, std = ens.predict(X_arr[unlabeled])
                    acq = compute_acquisition(
                        mean,
                        std,
                        strategy=strat,
                        beta=beta,
                        y_best=ens.y_best,
                        rng=strat_rng,
                    )
                    order = np.argsort(-acq)[:batch_size]
                    chosen = [unlabeled[i] for i in order]

                observed.extend(chosen)
                observed_set.update(chosen)

    return pd.DataFrame(records)
