"""Reproducible benchmark & ablation study script for ProtForge (ProteinGym DMS)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from protforge.eval.runner import run_dms_ablation
from protforge.io.structure import load_structure
from protforge.models.active_learning import simulate_active_learning
from protforge.models.fusion import GeoPLMFusion
from protforge.models.plm import BLOSUMFallbackScorer, ESM2Scorer
from protforge.viz.plots import plot_ablation_bar_mpl, plot_active_learning_curves_mpl

# Allow running directly via `python benchmarks/run_ablation.py` or `python -m benchmarks.run_ablation`
_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from benchmarks.download_datasets import BENCHMARK_SPECS, DATA_DIR, RAW_DIR, prepare_all  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ProtForge ProteinGym ablation & active learning benchmarks.")
    parser.add_argument("--model", type=str, default="esm2_35m", help="esm2_8m | esm2_35m | esm2_150m | esm2_650m | blosum")
    parser.add_argument("--strategy", type=str, default="masked-marginal", choices=["masked-marginal", "wt-marginal"])
    parser.add_argument("--max-eval", type=int, default=3000, help="Max variants sampled per DMS assay for speed.")
    parser.add_argument("--al-seeds", type=int, default=5, help="Random seeds for active learning simulation.")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    prepare_all()

    scorer = (
        BLOSUMFallbackScorer()
        if args.model.lower() in {"blosum", "blosum62"}
        else ESM2Scorer(model_name=args.model, strategy=args.strategy)  # type: ignore[arg-type]
    )

    ablation_frames: list[pd.DataFrame] = []
    al_done = False

    for spec in BENCHMARK_SPECS:
        key = spec["key"]
        pdb_path = DATA_DIR / f"{spec['pdb_id'].lower()}_{key.split('_')[0]}.pdb"
        dms_path = RAW_DIR / f"{key}_aligned.csv"
        if not pdb_path.exists() or not dms_path.exists():
            print(f"[SKIP] Missing data for {spec['display_name']}")
            continue

        print(f"\n=== Evaluating {spec['display_name']} ({args.model}, {args.strategy}) ===")
        structure = load_structure(pdb_path, chain_id=spec["chain_id"], name=spec["display_name"])
        fusion = GeoPLMFusion(structure, scorer)

        df_dms = pd.read_csv(dms_path)
        singles = df_dms[df_dms["num_mutations"] == 1]
        multis = df_dms[df_dms["num_mutations"] >= 2]

        # Evaluate Single-Mutant DMS
        if len(singles) >= 30:
            sub_s = singles.sample(min(args.max_eval, len(singles)), random_state=42)
            res_s = run_dms_ablation(
                fusion,
                sub_s["mutation"].tolist(),
                sub_s["fitness"].to_numpy(dtype=float),
                dataset_name=f"{spec['display_name']}\n(Singles)",
                run_few_shot_cv=True,
            )
            ablation_frames.append(res_s)
            print(res_s[["method", "spearman", "ndcg_10", "top10_recall", "auroc"]].to_string(index=False))

        # Evaluate Combinatorial Multi-Mutant Epistasis subset when available (e.g. GB1 Olson 2014)
        if len(multis) >= 50:
            sub_m = multis.sample(min(args.max_eval, len(multis)), random_state=42)
            res_m = run_dms_ablation(
                fusion,
                sub_m["mutation"].tolist(),
                sub_m["fitness"].to_numpy(dtype=float),
                dataset_name=f"{spec['display_name']}\n(Epistasis 2+)",
                run_few_shot_cv=True,
            )
            ablation_frames.append(res_m)
            print("\n--- Combinatorial Epistasis Subset ---")
            print(res_m[["method", "spearman", "ndcg_10", "top10_recall", "auroc"]].to_string(index=False))

        # Run Active Learning closed-loop simulation on GB1 (first available dataset)
        if not al_done and len(singles) >= 120:
            print(f"\n=== Running Active Learning Simulation on {spec['display_name']} ===")
            al_sub = singles.sample(min(800, len(singles)), random_state=42)
            X_all = fusion.extract_mutation_features(al_sub["mutation"].tolist())
            y_all = al_sub["fitness"].to_numpy(dtype=float)
            al_df = simulate_active_learning(
                X_all,
                y_all,
                strategies=("ucb", "ei", "greedy", "random"),
                initial_size=15,
                batch_size=12,
                n_rounds=7,
                n_seeds=args.al_seeds,
            )
            al_df.to_csv(RESULTS_DIR / "active_learning_sim.csv", index=False)
            plot_active_learning_curves_mpl(
                al_df,
                metric="top_recall",
                title=f"Active Learning on {spec['display_name']} (Top-5% Variant Recall)",
                save_path=RESULTS_DIR / "active_learning_curves.png",
            )
            print(
                al_df[al_df["round"] == 7]
                .groupby("strategy")[["top_recall", "best_fitness", "mean_top5_fitness"]]
                .mean()
                .to_string()
            )
            al_done = True

    if ablation_frames:
        all_ablation = pd.concat(ablation_frames, ignore_index=True)
        all_ablation.to_csv(RESULTS_DIR / "ablation_results.csv", index=False)
        plot_ablation_bar_mpl(
            all_ablation,
            metric="spearman",
            save_path=RESULTS_DIR / "ablation_spearman.png",
        )
        plot_ablation_bar_mpl(
            all_ablation,
            metric="ndcg_10",
            save_path=RESULTS_DIR / "ablation_ndcg10.png",
        )
        print(f"\nSaved all benchmark tables and figures to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
