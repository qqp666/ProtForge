"""End-to-end smoke tests for GeoEpiTrainer, calibration, Conservative MBO, and explainability."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from protforge.design.mbo import ConservativeMBODesigner, evaluate_offline_mbo_oracle
from protforge.io.sequence import Mutation
from protforge.io.structure import ProteinStructure
from protforge.models.fusion import GeoPLMFusion
from protforge.models.plm import BLOSUMFallbackScorer
from protforge.nn.explain import evaluate_attention_enrichment, extract_3d_attention_edges
from protforge.nn.geoepinet import GeoEpiEnsemble, GeoEpiNetConfig
from protforge.training import (
    GeoEpiTrainer,
    TrainConfig,
    build_protein_assay_sample,
    compute_calibration_metrics,
)


def test_trainer_checkpoint_explain_and_conservative_mbo(
    mini_structure: ProteinStructure,
    mini_fusion: GeoPLMFusion,
    tmp_path: Path,
) -> None:
    scan_df = mini_fusion.scan_single_mutations(positions=[1, 2, 3, 4, 5, 6])
    muts = scan_df["mutation"].tolist()
    seq = mini_structure.sequence
    # Add some synthetic double mutants
    doubles = [
        f"{seq[0]}1W:{seq[3]}4K",
        f"{seq[1]}2A:{seq[4]}5D",
        f"{seq[2]}3V:{seq[5]}6L",
    ]
    all_muts = muts + doubles
    y = np.array(
        [mini_fusion.predict_one(m).total_score for m in all_muts],
        dtype=np.float32,
    )

    scorer = BLOSUMFallbackScorer(embedding_dim=32)
    sample = build_protein_assay_sample("mini", mini_structure, scorer, all_muts, y, k_neighbors=10)

    cfg = GeoEpiNetConfig(plm_dim=32, hidden_dim=64, num_layers=2, num_heads=4, dropout=0.0)
    tcfg = TrainConfig(epochs=6, batch_size=32, lr=2e-3, use_amp=False, seed=7)
    trainer = GeoEpiTrainer(cfg, tcfg, device="cpu")
    ensemble, histories = trainer.train_ensemble([sample], val_samples=[sample], n_members=2)
    assert len(histories) == 2
    assert histories[0][-1]["val_spearman"] > 0.6

    ckpt_path = tmp_path / "test_ckpt.pt"
    ensemble.save_checkpoint(ckpt_path, metadata={"test": True})
    loaded_ens, meta = GeoEpiEnsemble.load_checkpoint(ckpt_path, device="cpu")
    assert meta["test"] is True

    out = loaded_ens.predict_batch(
        sample.graph,
        sample.plm_emb,
        sample.plm_llr,
        sample.wt_aa_idx,
        sample.var_pos_idx,
        sample.var_wt_idx,
        sample.var_mut_idx,
        sample.var_mask,
        sample.pair_edge_feat,
    )
    cal = compute_calibration_metrics(sample.fitness, out["mean"], out["total_std"])
    assert "err_unc_spearman" in cal and "interval_ece" in cal

    # 3D GeoGAT attention extraction & enrichment stats
    res_attn, top_edges = extract_3d_attention_edges(sample.graph, out["attention_maps"], top_k_edges=15)
    assert res_attn.shape == (mini_structure.length,)
    assert len(top_edges) == 15
    enrich = evaluate_attention_enrichment(mini_structure, res_attn, functional_positions=[3, 4])
    assert "functional_top20_enrichment" in enrich

    # Conservative MBO designer (LCB-NSGA-II + protected sites)
    designer = ConservativeMBODesigner(
        sample,
        loaded_ens,
        lcb_lambda=1.0,
        protected_positions=[1, 2],
        max_mutations=2,
    )
    mbo_res = designer.run(mode="lcb_nsga2", population_size=18, generations=4)
    assert len(mbo_res.pareto_frontier) >= 1
    assert len(mbo_res.trajectory_frames) == 4
    for cand in mbo_res.pareto_frontier:
        assert all(isinstance(m, Mutation) and m.pos not in {1, 2} for m in cand.mutations)

    # Offline Oracle evaluation
    oracle_df = evaluate_offline_mbo_oracle(
        sample,
        loaded_ens,
        train_max_fitness=float(np.percentile(sample.fitness, 70)),
        top_k=15,
    )
    assert len(oracle_df) == 4
