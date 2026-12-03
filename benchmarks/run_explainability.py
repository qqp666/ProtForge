"""3D GeoGAT attention physical enrichment & Integrated Gradients explainability benchmark."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.download_proteingym12 import DATA12_DIR, PROTEINGYM_12_SPECS, RAW12_DIR  # noqa: E402
from protforge.config import configure_local_hf_cache  # noqa: E402
from protforge.io.structure import load_structure  # noqa: E402
from protforge.models.plm import ESM2Scorer  # noqa: E402
from protforge.nn.explain import evaluate_attention_enrichment, extract_3d_attention_edges  # noqa: E402
from protforge.nn.geoepinet import GeoEpiEnsemble  # noqa: E402
from protforge.training import build_protein_assay_sample  # noqa: E402

matplotlib.use("Agg")
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 3D GeoGAT attention enrichment on functional sites.")
    parser.add_argument("--checkpoint", type=Path, default=_REPO_ROOT / "checkpoints" / "geoepinet_v2_esm150m.pt")
    args = parser.parse_args()

    cache_root = configure_local_hf_cache()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    ensemble, meta = GeoEpiEnsemble.load_checkpoint(args.checkpoint, device=device)
    scorer = ESM2Scorer(
        model_name=str(meta.get("plm_model", "esm2_150m")),
        strategy=str(meta.get("scoring_strategy", "masked-marginal")),  # type: ignore[arg-type]
        cache_dir=cache_root,
    )

    rows: list[dict[str, object]] = []
    for spec in PROTEINGYM_12_SPECS:
        func_sites = spec.get("functional_sites") or []
        if not func_sites:
            continue
        key = str(spec["key"])
        pdb_path = DATA12_DIR / f"{key}.pdb"
        csv_path = RAW12_DIR / f"{key}_aligned12.csv"
        if not pdb_path.exists() or not csv_path.exists():
            continue

        struct = load_structure(pdb_path, name=str(spec["display_name"]))
        df = pd.read_csv(csv_path).head(250)
        sample = build_protein_assay_sample(
            struct.name,
            struct,
            scorer,
            df["mutation"].tolist(),
            df["fitness"].to_numpy(dtype=float),
        )
        out = ensemble.predict_batch(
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
        res_attn, _ = extract_3d_attention_edges(sample.graph, out["attention_maps"], top_k_edges=60)
        stats = evaluate_attention_enrichment(struct, res_attn, func_sites)  # type: ignore[arg-type]
        rows.append({"protein": struct.name, **stats})

    res_df = pd.DataFrame(rows)
    res_df.to_csv(RESULTS_DIR / "attention_enrichment.csv", index=False)
    print("\n=== 3D GeoGAT Attention Physical Enrichment ===")
    print(res_df.to_string(index=False))

    if not res_df.empty:
        plt.style.use("seaborn-v0_8-whitegrid")
        fig, ax = plt.subplots(figsize=(8.0, 4.0), dpi=200)
        x = np.arange(len(res_df))
        w = 0.34
        ax.bar(x - w / 2, res_df["functional_top20_enrichment"], width=w, label="Active / Functional Shell (<8 Å)", color="#8B5CF6")
        ax.bar(x + w / 2, res_df["buried_top20_enrichment"], width=w, label="Buried Hydrophobic Core", color="#10B981")
        ax.axhline(1.0, color="#64748B", linestyle="--", linewidth=1.2, label="Random Baseline (1.0×)")
        ax.set_xticks(x)
        ax.set_xticklabels(res_df["protein"], rotation=15, ha="right", fontsize=9, fontweight="bold")
        ax.set_ylabel("Top-20% Attention Enrichment Fold", fontweight="bold")
        ax.set_title("Learned GeoGAT 3D Attention Enrichment on Functional & Core Residues", fontsize=11, fontweight="bold")
        ax.legend(frameon=True, fontsize=8.5)
        fig.tight_layout()
        fig.savefig(RESULTS_DIR / "attention_enrichment.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    main()
