"""Unified benchmarking and ablation evaluation runner on DMS datasets."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from protforge.eval.metrics import compute_all_metrics
from protforge.io.sequence import blosum62_delta, parse_mutation_string
from protforge.models.active_learning import BootstrapRidgeEnsemble
from protforge.models.fusion import GeoPLMFusion


def run_dms_ablation(
    fusion: GeoPLMFusion,
    mutations: Sequence[str],
    fitness: Sequence[float],
    *,
    dataset_name: str = "DMS",
    run_few_shot_cv: bool = True,
    n_splits: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Evaluate baselines, zero-shot ablations, and supervised few-shot CV on a DMS dataset."""
    y_true = np.asarray(fitness, dtype=float)
    preds = fusion.predict(mutations)

    # 1. Baselines & Zero-shot Ablation components
    blosum_scores = np.array(
        [
            sum(blosum62_delta(m.wt, m.mut) for m in parse_mutation_string(spec))
            for spec in mutations
        ],
        dtype=float,
    )
    struct_only = np.array([p.structure_zscore for p in preds], dtype=float)
    plm_only = np.array([p.plm_zscore for p in preds], dtype=float)
    fusion_no_epi = np.array(
        [
            fusion.plm_weight * p.plm_zscore + fusion.struct_weight * p.structure_zscore
            for p in preds
        ],
        dtype=float,
    )
    fusion_full = np.array([p.total_score for p in preds], dtype=float)

    method_scores: list[tuple[str, str, np.ndarray]] = [
        ("BLOSUM62", "Zero-Shot Baseline", blosum_scores),
        ("3D-Geometry Only", "Ablation (No PLM)", struct_only),
        ("ESM-2 Only", "Ablation (No 3D Structure)", plm_only),
        ("GeoPLM-Fusion (No Epistasis)", "Ablation (Additive)", fusion_no_epi),
        ("GeoPLM-Fusion (Full)", "Proposed Zero-Shot", fusion_full),
    ]

    rows: list[dict[str, object]] = []
    for method_name, category, y_pred in method_scores:
        m = compute_all_metrics(y_true, y_pred)
        rows.append(
            {
                "dataset": dataset_name,
                "n_variants": len(y_true),
                "method": method_name,
                "category": category,
                **m,
            }
        )

    # 2. Supervised CV evaluation comparing PLM-only features vs. Joint GeoPLM features
    if run_few_shot_cv and len(y_true) >= max(20, n_splits * 4):
        X_joint = fusion.extract_mutation_features(mutations)
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        oof_preds = np.zeros_like(y_true)
        for train_idx, test_idx in kf.split(X_joint):
            ens = BootstrapRidgeEnsemble(
                n_estimators=10,
                alpha=20.0,
                random_state=random_state,
            )
            ens.fit(X_joint[train_idx], y_true[train_idx])
            mean_p, _ = ens.predict(X_joint[test_idx])
            oof_preds[test_idx] = mean_p
        m_cv = compute_all_metrics(y_true, oof_preds)
        rows.append(
            {
                "dataset": dataset_name,
                "n_variants": len(y_true),
                "method": f"ProtForge-AL ({n_splits}-Fold CV)",
                "category": "Supervised Adapter",
                **m_cv,
            }
        )

    return pd.DataFrame(rows)
