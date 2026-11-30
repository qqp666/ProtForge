"""Unit tests for NSGA-II Pareto Designer and ProteinGym-style evaluation runner."""

from __future__ import annotations

import numpy as np

from protforge.design.nsga2 import (
    ParetoDesigner,
    compute_crowding_distances,
    fast_non_dominated_sort,
)
from protforge.eval.metrics import compute_all_metrics
from protforge.eval.runner import run_dms_ablation
from protforge.models.fusion import GeoPLMFusion


def test_fast_non_dominated_sort_and_crowding() -> None:
    # (2, 1) and (1, 2) are non-dominated; (1, 1) is dominated by both
    objs = [(2.0, 1.0), (1.0, 2.0), (1.0, 1.0), (0.5, 0.5)]
    fronts = fast_non_dominated_sort(objs)
    assert set(fronts[0]) == {0, 1}
    assert fronts[1] == [2]
    assert fronts[2] == [3]

    cd = compute_crowding_distances(fronts[0], objs)
    assert cd[0] == float("inf")
    assert cd[1] == float("inf")


def test_pareto_designer_respects_protected_sites_and_budget(mini_fusion: GeoPLMFusion) -> None:
    protected = [1, 2, 3, 4, 5]
    designer = ParetoDesigner(
        mini_fusion,
        protected_positions=protected,
        min_mutations=1,
        max_mutations=3,
        random_state=123,
    )
    res = designer.run(population_size=24, generations=8)
    assert len(res.pareto_frontier) >= 1
    assert len(res.history) == 8

    for cand in res.final_population:
        assert 1 <= len(cand.mutations) <= 3
        for m in cand.mutations:
            assert m.pos not in protected


def test_eval_metrics_and_ablation_runner(mini_fusion: GeoPLMFusion) -> None:
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    m = compute_all_metrics(y, y)
    assert np.isclose(m["spearman"], 1.0)
    assert np.isclose(m["ndcg_10"], 1.0)
    assert np.isclose(m["top10_recall"], 1.0)
    assert np.isclose(m["auroc"], 1.0)

    scan_df = mini_fusion.scan_single_mutations(positions=[1, 2, 3])
    muts = scan_df["mutation"].tolist()
    y_syn = scan_df["total_score"].to_numpy(dtype=float)
    ab_df = run_dms_ablation(mini_fusion, muts, y_syn, dataset_name="SyntheticMini", n_splits=3)
    assert len(ab_df) == 6
    assert "GeoPLM-Fusion (Full)" in set(ab_df["method"])
