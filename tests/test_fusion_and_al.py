"""Unit tests for GeoPLM-Fusion attribution consistency and Active Learning."""

from __future__ import annotations

import numpy as np

from protforge.models.active_learning import (
    ActiveLearningEngine,
    simulate_active_learning,
)
from protforge.models.fusion import GeoPLMFusion


def test_fusion_attribution_consistency_and_scan(mini_fusion: GeoPLMFusion) -> None:
    seq = mini_fusion.structure.sequence
    m1 = f"{seq[0]}1W"
    m2 = f"{seq[1]}2K"
    double = f"{m1}:{m2}"

    for spec in ["WT", m1, double]:
        pred = mini_fusion.predict_one(spec, include_developability=True)
        attr_sum = sum(pred.attribution.values())
        assert np.isclose(attr_sum, pred.total_score, atol=1e-5)
        assert pred.developability is not None

    site_df = mini_fusion.site_sensitivity_profile()
    assert len(site_df) == mini_fusion.structure.length
    assert {"pos", "wt", "rsa", "sensitivity", "best_mut"}.issubset(site_df.columns)

    scan_df = mini_fusion.scan_single_mutations(positions=[1, 2])
    assert len(scan_df) == 38


def test_active_learning_engine_and_simulation(mini_fusion: GeoPLMFusion) -> None:
    scan_df = mini_fusion.scan_single_mutations(positions=[1, 2, 3, 4, 5])
    muts = scan_df["mutation"].tolist()
    rng = np.random.default_rng(7)
    y_true = scan_df["total_score"].to_numpy(dtype=float) + rng.normal(0.0, 0.2, len(muts))

    # Fit & recommend on a few-shot split
    engine = ActiveLearningEngine(mini_fusion, n_estimators=8)
    rec = engine.fit_and_recommend(muts[:15], y_true[:15], muts[15:], strategy="ucb")
    top5 = rec.top_k(5)
    assert len(top5) == 5
    assert np.all(rec.std > 0.0)

    # Multi-round closed-loop simulation
    X_all = mini_fusion.extract_mutation_features(muts)
    al_df = simulate_active_learning(
        X_all,
        y_true,
        strategies=("ucb", "random"),
        initial_size=10,
        batch_size=8,
        n_rounds=3,
        n_seeds=2,
    )
    assert not al_df.empty
    assert set(al_df["strategy"]) == {"ucb", "random"}
