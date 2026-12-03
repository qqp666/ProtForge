"""12-Protein Leave-One-Protein-Out (LOPO) cross-protein zero-shot generalization benchmark."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.stats import wilcoxon

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.download_proteingym12 import prepare_proteingym12  # noqa: E402
from protforge.config import configure_local_hf_cache  # noqa: E402
from protforge.eval.metrics import compute_all_metrics  # noqa: E402
from protforge.io.sequence import blosum62_delta, parse_mutation_string  # noqa: E402
from protforge.io.structure import load_structure  # noqa: E402
from protforge.models.fusion import GeoPLMFusion  # noqa: E402
from protforge.models.plm import ESM2Scorer  # noqa: E402
from protforge.nn.geoepinet import GeoEpiNetConfig  # noqa: E402
from protforge.training import (  # noqa: E402
    GeoEpiTrainer,
    ProteinAssaySample,
    TrainConfig,
    build_protein_assay_sample,
)

matplotlib.use("Agg")
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _paired_bootstrap_pvalue(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 42) -> float:
    """One-sided paired bootstrap test H1: mean(a) > mean(b)."""
    rng = np.random.default_rng(seed)
    diff = a - b
    n = len(diff)
    if n < 2:
        return 1.0
    means = np.empty(n_boot, dtype=float)
    for k in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means[k] = diff[idx].mean()
    return float(np.mean(means <= 0.0))


def _plot_lopo_figures(df_all: pd.DataFrame, summary_df: pd.DataFrame) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. Macro-average bar chart across 12 proteins
    fig, ax = plt.subplots(figsize=(9.0, 4.6), dpi=200)
    methods = summary_df["method"].tolist()
    x = np.arange(len(methods))
    w = 0.25
    ax.bar(x - w, summary_df["spearman_mean"], width=w, label="Spearman ρ", color="#10B981")
    ax.bar(x, summary_df["ndcg10_mean"], width=w, label="NDCG@10%", color="#3B82F6")
    ax.bar(x + w, summary_df["auroc_mean"], width=w, label="AUROC", color="#8B5CF6")
    for idx, row in summary_df.iterrows():
        ax.text(idx - w, row["spearman_mean"] + 0.015, f"{row['spearman_mean']:.3f}", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=16, ha="right", fontsize=9)
    ax.set_ylim(0.0, 0.98)
    ax.set_ylabel("Macro Average across 12 Proteins", fontweight="bold")
    ax.set_title("12-Protein Leave-One-Protein-Out (LOPO) Zero-Shot Generalization", fontsize=12, fontweight="bold")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "lopo_bar_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 2. Per-protein Spearman heatmap
    piv = df_all.pivot(index="protein", columns="method", values="spearman")[methods]
    fig2, ax2 = plt.subplots(figsize=(10.0, 6.0), dpi=200)
    im = ax2.imshow(piv.to_numpy(dtype=float), cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=0.75)
    ax2.set_xticks(np.arange(len(methods)))
    ax2.set_xticklabels(methods, rotation=22, ha="right", fontsize=9)
    ax2.set_yticks(np.arange(len(piv.index)))
    ax2.set_yticklabels(piv.index, fontsize=9)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            val = float(piv.iloc[i, j])
            ax2.text(j, i, f"{val:.3f}", ha="center", va="center", color="white" if val > 0.45 else "#111827", fontsize=8)
    fig2.colorbar(im, ax=ax2, label="Spearman ρ")
    ax2.set_title("Per-Protein Zero-Shot LOPO Spearman Correlation (12 ProteinGym Assays)", fontsize=11.5, fontweight="bold")
    fig2.tight_layout()
    fig2.savefig(RESULTS_DIR / "lopo_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close(fig2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 12-protein LOPO cross-protein generalization benchmark.")
    parser.add_argument("--config", type=Path, default=_REPO_ROOT / "configs" / "geoepinet_lopo_12proteins.yaml")
    args = parser.parse_args()

    cfg_yaml = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cache_root = configure_local_hf_cache()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    plm_model = str(cfg_yaml["plm_model"])
    strategy = str(cfg_yaml["scoring_strategy"])
    k_nbr = int(cfg_yaml["k_neighbors"])
    max_eval = int(cfg_yaml["eval"]["max_variants_per_protein"])

    manifest = prepare_proteingym12(extract_plm=True, model_name=plm_model, strategy=strategy)
    scorer = ESM2Scorer(model_name=plm_model, strategy=strategy, cache_dir=cache_root)  # type: ignore[arg-type]

    samples: list[ProteinAssaySample] = []
    fusions: dict[str, GeoPLMFusion] = {}
    for entry in manifest:
        name = str(entry["display_name"])
        struct = load_structure(Path(str(entry["pdb_path"])), name=name)
        df = pd.read_csv(str(entry["aligned_csv"]))
        # Evaluate on single mutants for apples-to-apples LOPO comparison across all 12 proteins
        singles = df[df["num_mutations"] == 1]
        if len(singles) > max_eval:
            singles = singles.sample(max_eval, random_state=42)
        sample = build_protein_assay_sample(
            name,
            struct,
            scorer,
            singles["mutation"].tolist(),
            singles["fitness"].to_numpy(dtype=float),
            k_neighbors=k_nbr,
        )
        samples.append(sample)
        fusions[name] = GeoPLMFusion(struct, scorer)

    m_cfg = cfg_yaml["model"]
    t_cfg_dict = cfg_yaml["training"]
    train_cfg = TrainConfig(
        epochs=int(t_cfg_dict["epochs"]),
        batch_size=int(t_cfg_dict["batch_size"]),
        lr=float(t_cfg_dict["lr"]),
        weight_decay=float(t_cfg_dict["weight_decay"]),
        grad_clip=float(t_cfg_dict["grad_clip"]),
        use_amp=bool(t_cfg_dict["use_amp"]),
        max_variants_per_assay_epoch=int(t_cfg_dict["max_variants_per_assay_epoch"]),
        seed=int(t_cfg_dict["seed"]),
    )
    n_ens = int(t_cfg_dict["n_ensemble"])

    rows: list[dict[str, object]] = []
    for test_idx, test_s in enumerate(samples):
        print(f"\n[LOPO Fold {test_idx + 1}/{len(samples)}] Held-out Test Protein: {test_s.name} (n={test_s.n_variants})")
        y_true = test_s.fitness.astype(float)

        # 1. BLOSUM62
        bl_pred = np.array(
            [sum(blosum62_delta(m.wt, m.mut) for m in parse_mutation_string(s)) for s in test_s.mutations],
            dtype=float,
        )
        rows.append({"protein": test_s.name, "n_variants": test_s.n_variants, "method": "BLOSUM62", **compute_all_metrics(y_true, bl_pred)})

        # 2. v0.1 3D-Biophysics Rules
        fus = fusions[test_s.name]
        rule_pred = np.array([fus.predict_one(m).structure_zscore for m in test_s.mutations], dtype=float)
        rows.append({"protein": test_s.name, "n_variants": test_s.n_variants, "method": "3D-Biophysics Rules", **compute_all_metrics(y_true, rule_pred)})

        # 3. ESM-2 150M Masked-Marginal
        esm_pred = np.array([fus.predict_one(m).plm_score for m in test_s.mutations], dtype=float)
        rows.append({"protein": test_s.name, "n_variants": test_s.n_variants, "method": "ESM-2 150M (Zero-Shot)", **compute_all_metrics(y_true, esm_pred)})

        # Train neural models strictly on the remaining 11 proteins
        train_pool = [s for j, s in enumerate(samples) if j != test_idx]
        for mode, label in [
            ("plm_mlp", "PLM-MLP (No 3D Graph)"),
            ("geognn_only", "GeoGNN-Only (No PLM)"),
            ("full", "GeoEpiNet (Full)"),
        ]:
            net_cfg = GeoEpiNetConfig(
                plm_dim=int(m_cfg["plm_dim"]),
                hidden_dim=int(m_cfg["hidden_dim"]),
                num_layers=int(m_cfg["num_layers"]),
                num_heads=int(m_cfg["num_heads"]),
                dropout=float(m_cfg["dropout"]),
                ablation_mode=mode,  # type: ignore[arg-type]
            )
            trainer = GeoEpiTrainer(net_cfg, train_cfg, device="auto")
            ens, _ = trainer.train_ensemble(train_pool, n_members=n_ens if mode == "full" else 1)
            out = ens.predict_batch(
                test_s.graph,
                test_s.plm_emb,
                test_s.plm_llr,
                test_s.wt_aa_idx,
                test_s.var_pos_idx,
                test_s.var_wt_idx,
                test_s.var_mut_idx,
                test_s.var_mask,
                test_s.pair_edge_feat,
            )
            met = compute_all_metrics(y_true, out["mean"])
            rows.append({"protein": test_s.name, "n_variants": test_s.n_variants, "method": label, **met})
            print(f"  {label:<24s} | Spearman={met['spearman']:.4f} | NDCG@10%={met['ndcg_10']:.4f} | AUROC={met['auroc']:.4f}")

    df_all = pd.DataFrame(rows)
    df_all.to_csv(RESULTS_DIR / "lopo_12proteins.csv", index=False)

    method_order = [
        "BLOSUM62",
        "3D-Biophysics Rules",
        "ESM-2 150M (Zero-Shot)",
        "GeoGNN-Only (No PLM)",
        "PLM-MLP (No 3D Graph)",
        "GeoEpiNet (Full)",
    ]
    summary_rows: list[dict[str, object]] = []
    full_rhos = df_all[df_all["method"] == "GeoEpiNet (Full)"].sort_values("protein")["spearman"].to_numpy()
    for m_name in method_order:
        sub = df_all[df_all["method"] == m_name].sort_values("protein")
        rhos = sub["spearman"].to_numpy()
        p_boot = _paired_bootstrap_pvalue(full_rhos, rhos) if m_name != "GeoEpiNet (Full)" else 1.0
        try:
            _, p_wil = wilcoxon(full_rhos, rhos, alternative="greater") if m_name != "GeoEpiNet (Full)" else (0.0, 1.0)
        except Exception:
            p_wil = 1.0
        summary_rows.append(
            {
                "method": m_name,
                "spearman_mean": float(sub["spearman"].mean()),
                "spearman_std": float(sub["spearman"].std()),
                "ndcg10_mean": float(sub["ndcg_10"].mean()),
                "top10_recall_mean": float(sub["top10_recall"].mean()),
                "auroc_mean": float(sub["auroc"].mean()),
                "p_bootstrap_vs_full": float(p_boot),
                "p_wilcoxon_vs_full": float(p_wil),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(RESULTS_DIR / "lopo_summary.csv", index=False)
    print("\n=== 12-Protein LOPO Macro Summary ===")
    print(summary_df.to_string(index=False))

    _plot_lopo_figures(df_all, summary_df)

    # Train final universal 3-member GeoEpiNet checkpoint on all 12 proteins for out-of-the-box inference
    print("\nTraining final universal GeoEpiNet v2 checkpoint on all 12 proteins...")
    final_cfg = GeoEpiNetConfig(
        plm_dim=int(m_cfg["plm_dim"]),
        hidden_dim=int(m_cfg["hidden_dim"]),
        num_layers=int(m_cfg["num_layers"]),
        num_heads=int(m_cfg["num_heads"]),
        dropout=float(m_cfg["dropout"]),
        ablation_mode="full",
    )
    final_trainer = GeoEpiTrainer(final_cfg, train_cfg, device="auto")
    final_ens, _ = final_trainer.train_ensemble(samples, n_members=n_ens)
    ckpt_path = _REPO_ROOT / str(cfg_yaml["checkpoint_out"])
    final_ens.save_checkpoint(
        ckpt_path,
        metadata={
            "plm_model": plm_model,
            "scoring_strategy": strategy,
            "trained_proteins": [s.name for s in samples],
            "lopo_macro_spearman": float(full_rhos.mean()),
        },
    )
    print(f"Saved universal checkpoint to {ckpt_path} ({ckpt_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
