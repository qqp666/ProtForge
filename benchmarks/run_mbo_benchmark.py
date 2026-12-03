"""Conservative Offline Model-Based Optimization (MBO) Oracle benchmark (Design-Bench style)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.download_proteingym12 import prepare_proteingym12  # noqa: E402
from protforge.config import configure_local_hf_cache  # noqa: E402
from protforge.design.mbo import evaluate_offline_mbo_oracle  # noqa: E402
from protforge.io.structure import load_structure  # noqa: E402
from protforge.models.plm import ESM2Scorer  # noqa: E402
from protforge.nn.geoepinet import GeoEpiNetConfig  # noqa: E402
from protforge.training import GeoEpiTrainer, TrainConfig, build_protein_assay_sample  # noqa: E402

matplotlib.use("Agg")
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Conservative Offline MBO Oracle benchmark.")
    parser.add_argument("--config", type=Path, default=_REPO_ROOT / "configs" / "conservative_mbo.yaml")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cache_root = configure_local_hf_cache()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    manifest = prepare_proteingym12(
        extract_plm=True,
        model_name=str(cfg["plm_model"]),
        strategy=str(cfg["scoring_strategy"]),
    )
    by_key = {str(e["key"]): e for e in manifest}
    scorer = ESM2Scorer(
        model_name=str(cfg["plm_model"]),
        strategy=str(cfg["scoring_strategy"]),  # type: ignore[arg-type]
        cache_dir=cache_root,
    )

    t_cfg_d = cfg["training"]
    train_cfg = TrainConfig(
        epochs=int(t_cfg_d["epochs"]),
        batch_size=int(t_cfg_d["batch_size"]),
        lr=float(t_cfg_d["lr"]),
        use_amp=bool(t_cfg_d["use_amp"]),
        seed=int(t_cfg_d["seed"]),
    )
    n_ens = int(t_cfg_d["n_ensemble"])
    pct_cut = float(cfg["offline_percentile_cutoff"])
    lcb_lams = [float(x) for x in cfg["lcb_lambdas"]]
    top_k = int(cfg["top_k_evaluate"])

    frames: list[pd.DataFrame] = []
    for k in cfg["datasets"]:
        if k not in by_key:
            continue
        ent = by_key[k]
        struct = load_structure(Path(str(ent["pdb_path"])), name=str(ent["display_name"]))
        df = pd.read_csv(str(ent["aligned_csv"]))
        if len(df) > 3500:
            df = df.sample(3500, random_state=42)

        full_sample = build_protein_assay_sample(
            str(ent["display_name"]),
            struct,
            scorer,
            df["mutation"].tolist(),
            df["fitness"].to_numpy(dtype=float),
        )
        # Hide the top (100 - pct_cut)% highest-fitness variants from the surrogate ensemble!
        cutoff_val = float(np.percentile(full_sample.fitness, pct_cut))
        train_idx = np.where(full_sample.fitness <= cutoff_val)[0]
        train_sub = full_sample.subset(train_idx, "_offline_train")

        print(
            f"\n[Offline MBO: {full_sample.name}] Total Oracle={full_sample.n_variants}, "
            f"Exposed <= {pct_cut:.0f}th pct ({len(train_idx)} variants, max_seen={cutoff_val:.3f}, "
            f"true_global_max={full_sample.fitness.max():.3f})"
        )
        net_cfg = GeoEpiNetConfig(plm_dim=640, hidden_dim=128, num_layers=3, num_heads=4)
        trainer = GeoEpiTrainer(net_cfg, train_cfg, device="auto")
        ens, _ = trainer.train_ensemble([train_sub], n_members=n_ens)

        oracle_df = evaluate_offline_mbo_oracle(
            full_sample,
            ens,
            train_max_fitness=cutoff_val,
            lcb_lambdas=lcb_lams,
            top_k=top_k,
        )
        frames.append(oracle_df)
        print(oracle_df[["method", "oracle_top1", "oracle_top10_mean", "discovery_rate", "ood_failure_rate"]].to_string(index=False))

    all_mbo = pd.concat(frames, ignore_index=True)
    all_mbo.to_csv(RESULTS_DIR / "mbo_oracle_results.csv", index=False)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=200)
    datasets = list(all_mbo["dataset"].unique())
    methods = list(all_mbo["method"].unique())
    x = np.arange(len(datasets))
    w = 0.16
    palette = ["#94A3B8", "#EF4444", "#F59E0B", "#10B981", "#059669"]

    for ax_i, (col, title) in enumerate(
        [("oracle_top10_mean", "Top-10 Oracle Fitness (Higher = Better)"), ("ood_failure_rate", "OOD Hallucination Rate (Lower = Safer)")]
    ):
        ax = axes[ax_i]
        for idx, m in enumerate(methods):
            sub = all_mbo[all_mbo["method"] == m].set_index("dataset")
            vals = [float(sub.loc[d, col]) if d in sub.index else 0.0 for d in datasets]
            ax.bar(x + (idx - (len(methods) - 1) / 2) * w, vals, width=w * 0.9, label=m, color=palette[idx % len(palette)])
        ax.set_xticks(x)
        ax.set_xticklabels(datasets, fontsize=9, fontweight="bold")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
    axes[0].legend(frameon=True, fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "mbo_oracle_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
