"""Single-to-Multi Epistasis Extrapolation & 3D spatial distance stratification benchmark."""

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

from benchmarks.download_proteingym12 import PROTEINGYM_12_SPECS, prepare_proteingym12  # noqa: E402
from protforge.config import configure_local_hf_cache  # noqa: E402
from protforge.eval.metrics import compute_all_metrics  # noqa: E402
from protforge.io.sequence import parse_mutation_string  # noqa: E402
from protforge.io.structure import load_structure  # noqa: E402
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


def _min_mutation_cb_distance(sample: ProteinAssaySample) -> np.ndarray:
    """For multi-point variants, compute minimum pairwise C-beta 3D distance between mutated sites."""
    dists = np.full(sample.n_variants, 999.0, dtype=float)
    cb_mat = sample.structure.cb_distance_matrix
    for idx, mut_str in enumerate(sample.mutations):
        muts = parse_mutation_string(mut_str)
        if len(muts) < 2:
            continue
        pair_d = [
            float(cb_mat[muts[a].idx0, muts[b].idx0])
            for a in range(len(muts))
            for b in range(a + 1, len(muts))
        ]
        dists[idx] = min(pair_d) if pair_d else 999.0
    return dists


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Single-to-Multi Epistasis Extrapolation benchmark.")
    parser.add_argument("--config", type=Path, default=_REPO_ROOT / "configs" / "epistasis_extrapolation.yaml")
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

    # Load all single-mutant datasets + multi-mutant datasets for epistasis targets
    target_keys = [str(k) for k in cfg["datasets"]]
    all_single_samples: dict[str, ProteinAssaySample] = {}
    multi_samples: dict[str, ProteinAssaySample] = {}

    for spec in PROTEINGYM_12_SPECS:
        k = str(spec["key"])
        if k not in by_key:
            continue
        ent = by_key[k]
        struct = load_structure(Path(str(ent["pdb_path"])), name=str(ent["display_name"]))
        df = pd.read_csv(str(ent["aligned_csv"]))
        s_df = df[df["num_mutations"] == 1]
        if len(s_df) >= 20:
            all_single_samples[k] = build_protein_assay_sample(
                str(ent["display_name"]),
                struct,
                scorer,
                s_df["mutation"].tolist(),
                s_df["fitness"].to_numpy(dtype=float),
                k_neighbors=int(cfg["k_neighbors"]),
            )
        if k in target_keys:
            m_df = df[df["num_mutations"] >= 2]
            if len(m_df) > 2500:
                m_df = m_df.sample(2500, random_state=42)
            if len(m_df) >= 30:
                multi_samples[k] = build_protein_assay_sample(
                    str(ent["display_name"]),
                    struct,
                    scorer,
                    m_df["mutation"].tolist(),
                    m_df["fitness"].to_numpy(dtype=float),
                    k_neighbors=int(cfg["k_neighbors"]),
                )

    rows: list[dict[str, object]] = []
    for k in target_keys:
        if k not in multi_samples:
            continue
        test_multi = multi_samples[k]
        # Train on single mutants of other proteins + a mix of multi-mutants from OTHER epistasis proteins (zero-leakage!)
        other_singles = [s for sk, s in all_single_samples.items() if sk != k]
        other_multis = [ms for mk, ms in multi_samples.items() if mk != k]
        train_pool = other_singles + other_multis

        # Also include target protein's own single mutants (Low-Order -> High-Order Extrapolation setting)
        if k in all_single_samples:
            train_pool_low_order = train_pool + [all_single_samples[k]]
        else:
            train_pool_low_order = train_pool

        cb_dists = _min_mutation_cb_distance(test_multi)
        contact_mask = cb_dists < float(cfg["contact_threshold_angstrom"])
        distant_mask = cb_dists > float(cfg["distant_threshold_angstrom"])
        y_true = test_multi.fitness.astype(float)

        print(
            f"\n[Epistasis Extrapolation: {test_multi.name}] "
            f"total_multi={test_multi.n_variants}, contact(<8Å)={int(contact_mask.sum())}, distant(>12Å)={int(distant_mask.sum())}"
        )

        # Additive ESM-2 baseline
        esm_add = np.array(
            [
                sum(
                    float(test_multi.plm_llr[m.idx0, ["ACDEFGHIKLMNPQRSTVWY".index(m.mut)]][0])
                    for m in parse_mutation_string(ms)
                )
                for ms in test_multi.mutations
            ],
            dtype=float,
        )
        rows.append(
            {
                "dataset": test_multi.name,
                "regime": "All Multi-Mutants",
                "method": "ESM-2 150M (Additive)",
                "n_variants": test_multi.n_variants,
                **compute_all_metrics(y_true, esm_add),
            }
        )

        for mode, label in [
            ("no_epistasis", "GeoEpiNet (Additive / No EpiHead)"),
            ("full", "GeoEpiNet (Full + Bilinear EpiHead)"),
        ]:
            net_cfg = GeoEpiNetConfig(plm_dim=640, hidden_dim=128, num_layers=3, num_heads=4, ablation_mode=mode)  # type: ignore[arg-type]
            trainer = GeoEpiTrainer(net_cfg, train_cfg, device="auto")
            ens, _ = trainer.train_ensemble(train_pool_low_order, n_members=n_ens if mode == "full" else 1)
            out = ens.predict_batch(
                test_multi.graph,
                test_multi.plm_emb,
                test_multi.plm_llr,
                test_multi.wt_aa_idx,
                test_multi.var_pos_idx,
                test_multi.var_wt_idx,
                test_multi.var_mut_idx,
                test_multi.var_mask,
                test_multi.pair_edge_feat,
            )
            preds = np.asarray(out["mean"], dtype=float)
            rows.append(
                {
                    "dataset": test_multi.name,
                    "regime": "All Multi-Mutants",
                    "method": label,
                    "n_variants": test_multi.n_variants,
                    **compute_all_metrics(y_true, preds),
                }
            )
            if contact_mask.sum() >= 25:
                rows.append(
                    {
                        "dataset": test_multi.name,
                        "regime": "3D Contact Pairs (<8 Å)",
                        "method": label,
                        "n_variants": int(contact_mask.sum()),
                        **compute_all_metrics(y_true[contact_mask], preds[contact_mask]),
                    }
                )
            if distant_mask.sum() >= 25:
                rows.append(
                    {
                        "dataset": test_multi.name,
                        "regime": "Distant Pairs (>12 Å)",
                        "method": label,
                        "n_variants": int(distant_mask.sum()),
                        **compute_all_metrics(y_true[distant_mask], preds[distant_mask]),
                    }
                )

    res_df = pd.DataFrame(rows)
    res_df.to_csv(RESULTS_DIR / "epistasis_extrapolation.csv", index=False)
    print("\n=== Single-to-Multi Epistasis Extrapolation Summary ===")
    print(res_df[res_df["regime"] == "All Multi-Mutants"][["dataset", "method", "spearman", "ndcg_10", "auroc"]].to_string(index=False))

    # Plot comparison on All Multi-Mutants
    all_sub = res_df[res_df["regime"] == "All Multi-Mutants"]
    if not all_sub.empty:
        plt.style.use("seaborn-v0_8-whitegrid")
        fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=200)
        datasets = list(all_sub["dataset"].unique())
        methods = list(all_sub["method"].unique())
        x = np.arange(len(datasets))
        w = 0.25
        colors = ["#64748B", "#3B82F6", "#10B981"]
        for i, m in enumerate(methods):
            sub = all_sub[all_sub["method"] == m].set_index("dataset")
            vals = [float(sub.loc[d, "spearman"]) if d in sub.index else 0.0 for d in datasets]
            bars = ax.bar(x + (i - 1) * w, vals, width=w * 0.92, label=m, color=colors[i % len(colors)])
            for b, v in zip(bars, vals, strict=True):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(datasets, fontsize=9.5, fontweight="bold")
        ax.set_ylabel("Spearman Rank Correlation (ρ)", fontweight="bold")
        ax.set_title("Low-Order to Combinatorial Multi-Mutant Epistasis Extrapolation", fontsize=11.5, fontweight="bold")
        ax.set_ylim(min(0.0, float(all_sub["spearman"].min()) - 0.05), min(1.0, float(all_sub["spearman"].max()) + 0.14))
        ax.legend(frameon=True, fontsize=8.5)
        fig.tight_layout()
        fig.savefig(RESULTS_DIR / "epistasis_distance_ablation.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    main()
