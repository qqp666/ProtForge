"""Publication-grade Matplotlib figures, interactive Plotly charts, and 3Dmol HTML viewer."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from protforge.config import STANDARD_AAS
from protforge.design.nsga2 import DesignResult
from protforge.models.fusion import GeoPLMFusion, MutationPrediction

matplotlib.use("Agg")


def plot_mutation_heatmap_plotly(
    fusion: GeoPLMFusion,
    *,
    start_pos: int = 1,
    end_pos: int | None = None,
    score_type: str = "fused",
) -> go.Figure:
    """Create an interactive 20 x L mutational landscape heatmap."""
    seq = fusion.structure.sequence
    L = len(seq)
    s = max(1, start_pos)
    e = L if end_pos is None else min(L, end_pos)

    if score_type == "plm":
        mat = fusion.llr_matrix[s - 1 : e].T
        title = "Evolutionary Mutation Landscape (ESM-2 LLR)"
        cbar_title = "LLR"
    elif score_type == "structure":
        mat = fusion.struct_matrix[s - 1 : e].T
        title = "3D Biophysical Stability Landscape"
        cbar_title = "Struct Score"
    else:
        mat = fusion.fused_matrix[s - 1 : e].T
        title = "GeoPLM-Fusion Zero-Shot Mutation Landscape"
        cbar_title = "Fused Score"

    x_labels = [f"{seq[p - 1]}{p}" for p in range(s, e + 1)]
    y_labels = list(STANDARD_AAS)

    vmax = float(np.percentile(np.abs(mat), 98)) or 1.0
    fig = go.Figure(
        data=go.Heatmap(
            z=mat,
            x=x_labels,
            y=y_labels,
            colorscale="RdBu",
            zmid=0.0,
            zmin=-vmax,
            zmax=vmax,
            colorbar={"title": cbar_title},
            hovertemplate="Site: %{x}<br>Mutant AA: %{y}<br>Score: %{z:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Wild-Type Residue & Position",
        yaxis_title="Mutant Amino Acid",
        height=460,
        margin={"l": 50, "r": 20, "t": 50, "b": 50},
    )
    return fig


def plot_attribution_plotly(pred: MutationPrediction) -> go.Figure:
    """Plot 5-factor interpretable attribution breakdown for a mutation prediction."""
    labels = {
        "evolutionary": "Evolutionary (ESM-2)",
        "burial_packing": "3D Burial & Packing",
        "electrostatics": "Electrostatics & Polarity",
        "backbone_strain": "Backbone & SS Strain",
        "spatial_epistasis": "3D Spatial Epistasis",
    }
    keys = list(labels.keys())
    names = [labels[k] for k in keys]
    vals = [float(pred.attribution.get(k, 0.0)) for k in keys]
    colors = ["#2E86AB" if v >= 0 else "#D64550" for v in vals]

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=names,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.3f}" for v in vals],
            textposition="outside",
        )
    )
    fig.add_vline(x=0.0, line_width=1.2, line_color="#555555")
    fig.update_layout(
        title=f"5-Factor Attribution: {pred.mutation_str}  (Total = {pred.total_score:+.3f})",
        xaxis_title="Contribution to Calibrated Fitness Score",
        yaxis={"autorange": "reversed"},
        height=340,
        margin={"l": 160, "r": 50, "t": 50, "b": 45},
    )
    return fig


def plot_pareto_frontier_plotly(result: DesignResult) -> go.Figure:
    """Interactive Pareto frontier scatter plot across competing design objectives."""
    df = result.to_dataframe(pareto_only=False)
    if df.empty:
        return go.Figure()
    df["Front"] = np.where(df["pareto_rank"] == 0, "Pareto Frontier (Rank 0)", "Dominated Population")

    fig = px.scatter(
        df,
        x="evolutionary_fitness",
        y="structural_stability",
        color="delta_developability",
        symbol="Front",
        size="num_mutations",
        size_max=16,
        color_continuous_scale="Viridis",
        hover_data={
            "mutation": True,
            "num_mutations": True,
            "total_fused_score": ":.3f",
            "epistasis_score": ":.3f",
            "solubility_index": ":.3f",
            "delta_developability": ":.3f",
        },
        title="Multi-Objective Pareto Frontier (NSGA-II Rational Design)",
        labels={
            "evolutionary_fitness": "Evolutionary Fitness (ESM-2 Z-Score)",
            "structural_stability": "3D Stability + Epistasis",
            "delta_developability": "Δ Developability",
        },
    )
    fig.update_layout(height=480, margin={"l": 50, "r": 30, "t": 55, "b": 45})
    return fig


def plot_ablation_bar_mpl(
    ablation_df: pd.DataFrame,
    *,
    metric: str = "spearman",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Publication-ready grouped bar chart comparing baselines and ablations across DMS datasets."""
    plt.style.use("seaborn-v0_8-whitegrid")
    datasets = list(ablation_df["dataset"].unique())
    methods = list(ablation_df["method"].unique())
    n_ds = len(datasets)
    n_m = len(methods)

    fig, ax = plt.subplots(figsize=(max(7.5, 2.8 * n_ds), 4.6), dpi=180)
    x = np.arange(n_ds)
    width = 0.78 / max(n_m, 1)
    palette = ["#9AA5B1", "#E09F3E", "#5C80BC", "#4EA8DE", "#1D6F63", "#8338EC"]

    for idx, method in enumerate(methods):
        sub = ablation_df[ablation_df["method"] == method].set_index("dataset")
        vals = [float(sub.loc[ds, metric]) if ds in sub.index else 0.0 for ds in datasets]
        offset = (idx - (n_m - 1) / 2.0) * width
        bars = ax.bar(
            x + offset,
            vals,
            width=width * 0.92,
            label=method,
            color=palette[idx % len(palette)],
            edgecolor="white",
            linewidth=0.7,
        )
        for bar, v in zip(bars, vals, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.012,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                rotation=45 if n_m >= 5 else 0,
            )

    metric_label = {
        "spearman": "Spearman Rank Correlation (ρ)",
        "ndcg_10": "NDCG@10%",
        "top10_recall": "Top-10% Recall",
        "auroc": "Binary AUROC",
    }.get(metric, metric)

    ax.set_xticks(x)
    ax.set_xticklabels(datasets, fontsize=10, fontweight="bold")
    ax.set_ylabel(metric_label, fontsize=10, fontweight="bold")
    ax.set_title(f"ProtForge Ablation & Baseline Benchmark ({metric_label})", fontsize=12, fontweight="bold", pad=12)
    ymax = float(ablation_df[metric].max()) if not ablation_df.empty else 1.0
    ax.set_ylim(min(0.0, float(ablation_df[metric].min()) - 0.05), min(1.08, ymax + 0.14))
    ax.legend(frameon=True, fontsize=8.5, ncol=min(3, n_m), loc="upper center", bbox_to_anchor=(0.5, -0.14))
    fig.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_active_learning_curves_mpl(
    al_df: pd.DataFrame,
    *,
    metric: str = "top_recall",
    title: str = "Active Learning Efficiency: UCB / EI vs. Random Sampling",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot mean ± std active learning curves across experimental rounds."""
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=180)
    colors = {
        "ucb": "#1D6F63",
        "ei": "#2E86AB",
        "greedy": "#E09F3E",
        "random": "#8D99AE",
    }
    labels = {
        "ucb": "ProtForge-AL (UCB)",
        "ei": "ProtForge-AL (EI)",
        "greedy": "ProtForge-AL (Greedy)",
        "random": "Random Sampling",
    }

    for strat in al_df["strategy"].unique():
        sub = al_df[al_df["strategy"] == strat]
        agg = sub.groupby("n_labeled")[metric].agg(["mean", "std"]).reset_index()
        agg["std"] = agg["std"].fillna(0.0)
        c = colors.get(strat, "#333333")
        ax.plot(
            agg["n_labeled"],
            agg["mean"],
            marker="o",
            linewidth=2.2,
            markersize=5,
            color=c,
            label=labels.get(strat, strat),
        )
        ax.fill_between(
            agg["n_labeled"],
            agg["mean"] - agg["std"],
            agg["mean"] + agg["std"],
            color=c,
            alpha=0.16,
        )

    ylabel = {
        "top_recall": "Top-5% High-Fitness Variant Recall",
        "best_fitness": "Best Discovered Experimental Fitness",
        "mean_top5_fitness": "Mean Top-5 Discovered Fitness",
    }.get(metric, metric)

    ax.set_xlabel("Number of Labeled Experimental Variants", fontsize=10, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=10, fontweight="bold")
    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
    ax.legend(frameon=True, fontsize=9, loc="lower right")
    fig.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def render_3dmol_html(
    pdb_text: str,
    *,
    highlight_resseqs: Sequence[int] = (),
    neighbor_resseqs: Sequence[int] = (),
    color_by_bfactor: bool = True,
    width: int = 680,
    height: int = 470,
) -> str:
    """Render an interactive 3Dmol.js HTML snippet for embedding in Streamlit or notebooks."""
    import py3Dmol

    view = py3Dmol.view(width=width, height=height)
    view.addModel(pdb_text, "pdb")

    if color_by_bfactor:
        view.setStyle(
            {},
            {
                "cartoon": {
                    "colorscheme": {
                        "prop": "b",
                        "gradient": "rwb",
                        "min": 0,
                        "max": 100,
                    }
                }
            },
        )
    else:
        view.setStyle({}, {"cartoon": {"color": "spectrum"}})

    if neighbor_resseqs:
        view.addStyle(
            {"resi": [int(r) for r in neighbor_resseqs]},
            {"stick": {"colorscheme": "cyanCarbon", "radius": 0.16}},
        )

    if highlight_resseqs:
        view.addStyle(
            {"resi": [int(r) for r in highlight_resseqs]},
            {"stick": {"color": "#E63946", "radius": 0.28}, "sphere": {"color": "#E63946", "radius": 0.45}},
        )

    view.setBackgroundColor("#FFFFFF")
    view.zoomTo()
    return view._make_html()
