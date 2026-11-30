"""Unit tests for visualization builders and Typer CLI commands."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from typer.testing import CliRunner

from protforge.cli import app
from protforge.design.nsga2 import ParetoDesigner
from protforge.models.fusion import GeoPLMFusion
from protforge.viz.plots import (
    plot_ablation_bar_mpl,
    plot_active_learning_curves_mpl,
    plot_attribution_plotly,
    plot_mutation_heatmap_plotly,
    plot_pareto_frontier_plotly,
    render_3dmol_html,
)

runner = CliRunner()


def test_plotly_matplotlib_and_3dmol_renderers(
    mini_fusion: GeoPLMFusion, tmp_path: Path
) -> None:
    fig_hm = plot_mutation_heatmap_plotly(mini_fusion, start_pos=1, end_pos=10)
    assert len(fig_hm.data) == 1

    seq = mini_fusion.structure.sequence
    pred = mini_fusion.predict_one(f"{seq[0]}1W:{seq[1]}2K")
    fig_attr = plot_attribution_plotly(pred)
    assert len(fig_attr.data) == 1

    designer = ParetoDesigner(mini_fusion, max_mutations=2, random_state=1)
    res = designer.run(population_size=16, generations=4)
    fig_pf = plot_pareto_frontier_plotly(res)
    assert len(fig_pf.data) >= 1

    html = render_3dmol_html(
        mini_fusion.structure.pdb_text,
        highlight_resseqs=[1],
        neighbor_resseqs=[2, 3],
    )
    assert "3Dmol" in html or "viewer" in html.lower()

    # Matplotlib benchmark figures save cleanly to disk
    ab_df = pd.DataFrame(
        [
            {"dataset": "Demo", "method": "BLOSUM62", "spearman": 0.40},
            {"dataset": "Demo", "method": "GeoPLM-Fusion (Full)", "spearman": 0.72},
        ]
    )
    ab_png = tmp_path / "ab.png"
    plot_ablation_bar_mpl(ab_df, metric="spearman", save_path=ab_png)
    assert ab_png.exists() and ab_png.stat().st_size > 1000

    al_df = pd.DataFrame(
        [
            {"strategy": "ucb", "n_labeled": 10, "top_recall": 0.2},
            {"strategy": "ucb", "n_labeled": 20, "top_recall": 0.5},
            {"strategy": "random", "n_labeled": 10, "top_recall": 0.1},
            {"strategy": "random", "n_labeled": 20, "top_recall": 0.2},
        ]
    )
    al_png = tmp_path / "al.png"
    plot_active_learning_curves_mpl(al_df, save_path=al_png)
    assert al_png.exists() and al_png.stat().st_size > 1000


def test_cli_scan_predict_and_design(mini_pdb_text: str, tmp_path: Path) -> None:
    pdb_file = tmp_path / "mini.pdb"
    pdb_file.write_text(mini_pdb_text, encoding="utf-8")

    scan_csv = tmp_path / "scan.csv"
    r1 = runner.invoke(
        app,
        ["scan", "--pdb", str(pdb_file), "--model", "blosum", "--out", str(scan_csv)],
    )
    assert r1.exit_code == 0, r1.output
    assert scan_csv.exists()

    r2 = runner.invoke(
        app,
        ["predict", "--pdb", str(pdb_file), "--mutations", "A1W,A1W:I2K", "--model", "blosum"],
    )
    assert r2.exit_code == 0, r2.output

    design_csv = tmp_path / "design.csv"
    r3 = runner.invoke(
        app,
        [
            "design",
            "--pdb",
            str(pdb_file),
            "--max-muts",
            "2",
            "--protect",
            "1,2",
            "--pop",
            "16",
            "--gen",
            "4",
            "--model",
            "blosum",
            "--out",
            str(design_csv),
        ],
    )
    assert r3.exit_code == 0, r3.output
    assert design_csv.exists()
