"""Typer CLI entry point for ProtForge."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

from protforge.config import ProtForgeConfig
from protforge.design.nsga2 import ParetoDesigner
from protforge.eval.runner import run_dms_ablation
from protforge.io.structure import ProteinStructure, fetch_alphafold_structure, load_structure
from protforge.models.active_learning import simulate_active_learning
from protforge.models.fusion import GeoPLMFusion
from protforge.models.plm import BLOSUMFallbackScorer, ESM2Scorer, PLMScorerProtocol
from protforge.viz.plots import plot_ablation_bar_mpl, plot_active_learning_curves_mpl

app = typer.Typer(
    name="protforge",
    help="ProtForge: Structure-aware protein mutation effect prediction, epistasis modeling & multi-objective rational design.",
    add_completion=False,
)
console = Console()


def _load_target_structure(
    pdb: Path | None,
    uniprot: str | None,
    chain: str | None,
    cfg: ProtForgeConfig,
) -> ProteinStructure:
    if pdb is None and uniprot is None:
        raise typer.BadParameter("Provide either --pdb <path> or --uniprot <UniProt ID>.")
    if pdb is not None:
        console.print(f"[cyan]Loading local structure:[/cyan] {pdb}")
        return load_structure(pdb, chain_id=chain, contact_cutoff=cfg.contact_cutoff)
    assert uniprot is not None
    console.print(f"[cyan]Fetching AlphaFold DB structure for UniProt:[/cyan] {uniprot}")
    pdb_path = fetch_alphafold_structure(uniprot, cache_dir=cfg.cache_dir)
    return load_structure(pdb_path, chain_id=chain, contact_cutoff=cfg.contact_cutoff, name=uniprot)


def _build_scorer(
    model_name: str,
    strategy: str,
    device: str,
    cfg: ProtForgeConfig,
) -> PLMScorerProtocol:
    if model_name.lower() in {"blosum", "blosum62", "offline"}:
        console.print("[yellow]Using offline BLOSUM62 fallback scorer.[/yellow]")
        return BLOSUMFallbackScorer()
    scorer = ESM2Scorer(
        model_name=model_name,
        device=device,  # type: ignore[arg-type]
        use_fp16=cfg.use_fp16,
        strategy=strategy,  # type: ignore[arg-type]
        cache_dir=cfg.cache_dir,
    )
    console.print(
        f"[cyan]Using ESM-2 backbone:[/cyan] {scorer.model_id} "
        f"(device={scorer.resolved_device}, strategy={strategy})"
    )
    return scorer


@app.command()
def scan(
    pdb: Path | None = typer.Option(None, "--pdb", help="Path to local PDB or mmCIF structure."),
    uniprot: str | None = typer.Option(None, "--uniprot", help="UniProt ID to auto-fetch from AlphaFold DB."),
    chain: str | None = typer.Option(None, "--chain", help="Chain ID (defaults to longest chain)."),
    model: str = typer.Option("esm2_35m", "--model", help="esm2_8m | esm2_35m | esm2_150m | esm2_650m | blosum."),
    strategy: str = typer.Option("masked-marginal", "--strategy", help="masked-marginal | wt-marginal."),
    device: str = typer.Option("auto", "--device", help="auto | cuda | cpu."),
    out: Path = typer.Option(Path("protforge_scan.csv"), "--out", help="Output CSV path."),
) -> None:
    """Run full-sequence saturation mutagenesis scan with GeoPLM-Fusion."""
    cfg = ProtForgeConfig(model_name=model, device=device, scoring_strategy=strategy)  # type: ignore[arg-type]
    struct = _load_target_structure(pdb, uniprot, chain, cfg)
    scorer = _build_scorer(model, strategy, device, cfg)
    fusion = GeoPLMFusion(struct, scorer)

    df = fusion.scan_single_mutations()
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    top_df = df.sort_values("total_score", ascending=False).head(10)
    table = Table(title=f"Top 10 Predicted Favorable Mutations ({struct.name}, L={struct.length})")
    for col in ["mutation", "total_score", "plm_zscore", "structure_zscore", "rsa", "secondary_structure"]:
        table.add_column(col)
    for _, r in top_df.iterrows():
        table.add_row(
            str(r["mutation"]),
            f"{r['total_score']:+.3f}",
            f"{r['plm_zscore']:+.3f}",
            f"{r['structure_zscore']:+.3f}",
            f"{r['rsa']:.2f}",
            str(r["secondary_structure"]),
        )
    console.print(table)
    console.print(f"[green]Saved {len(df)} single-mutation predictions to {out}[/green]")


@app.command()
def predict(
    mutations: str = typer.Option(..., "--mutations", help="Comma-separated mutations (e.g. 'A42W,A42W:G85K')."),
    pdb: Path | None = typer.Option(None, "--pdb", help="Path to local PDB/mmCIF structure."),
    uniprot: str | None = typer.Option(None, "--uniprot", help="UniProt ID for AlphaFold DB."),
    chain: str | None = typer.Option(None, "--chain", help="Chain ID."),
    model: str = typer.Option("esm2_35m", "--model", help="ESM-2 alias or 'blosum'."),
    strategy: str = typer.Option("masked-marginal", "--strategy", help="masked-marginal | wt-marginal."),
    device: str = typer.Option("auto", "--device", help="auto | cuda | cpu."),
    out: Path | None = typer.Option(None, "--out", help="Optional CSV output path."),
) -> None:
    """Predict fused scores, 3D epistasis, and 5-factor attribution for specific variants."""
    cfg = ProtForgeConfig(model_name=model, device=device, scoring_strategy=strategy)  # type: ignore[arg-type]
    struct = _load_target_structure(pdb, uniprot, chain, cfg)
    scorer = _build_scorer(model, strategy, device, cfg)
    fusion = GeoPLMFusion(struct, scorer)

    specs = [m.strip() for m in mutations.split(",") if m.strip()]
    preds = fusion.predict(specs, include_developability=True)

    table = Table(title=f"ProtForge Variant Predictions ({struct.name})")
    for col in ["Variant", "Total", "Evo", "Burial", "Elec", "Backbone", "Epistasis", "SolIdx"]:
        table.add_column(col)
    for p in preds:
        a = p.attribution
        sol = p.developability["solubility_index"] if p.developability else 0.0
        table.add_row(
            p.mutation_str,
            f"{p.total_score:+.3f}",
            f"{a['evolutionary']:+.3f}",
            f"{a['burial_packing']:+.3f}",
            f"{a['electrostatics']:+.3f}",
            f"{a['backbone_strain']:+.3f}",
            f"{a['spatial_epistasis']:+.3f}",
            f"{sol:+.3f}",
        )
    console.print(table)

    for p in preds:
        if p.epistasis_pairs:
            console.print(f"\n[bold]3D Epistasis Pairs for {p.mutation_str}:[/bold]")
            for ep in p.epistasis_pairs:
                console.print(
                    f"  {ep.mut_a} <-> {ep.mut_b} | d={ep.distance_angstrom:.2f} Å | "
                    f"coupling={ep.total_coupling:+.3f} ({ep.mechanism})"
                )

    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([p.to_dict() for p in preds]).to_csv(out, index=False)
        console.print(f"[green]Saved predictions to {out}[/green]")


@app.command()
def design(
    pdb: Path | None = typer.Option(None, "--pdb", help="Path to local PDB/mmCIF structure."),
    uniprot: str | None = typer.Option(None, "--uniprot", help="UniProt ID for AlphaFold DB."),
    chain: str | None = typer.Option(None, "--chain", help="Chain ID."),
    max_muts: int = typer.Option(3, "--max-muts", help="Maximum mutations per designed variant."),
    protect: str = typer.Option("", "--protect", help="Comma-separated 1-based protected residue positions."),
    pop: int = typer.Option(50, "--pop", help="NSGA-II population size."),
    gen: int = typer.Option(25, "--gen", help="NSGA-II generations."),
    model: str = typer.Option("esm2_35m", "--model", help="ESM-2 alias or 'blosum'."),
    strategy: str = typer.Option("wt-marginal", "--strategy", help="masked-marginal | wt-marginal."),
    device: str = typer.Option("auto", "--device", help="auto | cuda | cpu."),
    out: Path = typer.Option(Path("protforge_pareto_designs.csv"), "--out", help="Output CSV path."),
) -> None:
    """Run NSGA-II multi-objective Pareto rational protein design."""
    cfg = ProtForgeConfig(model_name=model, device=device, scoring_strategy=strategy)  # type: ignore[arg-type]
    struct = _load_target_structure(pdb, uniprot, chain, cfg)
    scorer = _build_scorer(model, strategy, device, cfg)
    fusion = GeoPLMFusion(struct, scorer)

    protected_pos = [int(x.strip()) for x in protect.split(",") if x.strip()]
    designer = ParetoDesigner(
        fusion,
        protected_positions=protected_pos,
        max_mutations=max_muts,
    )
    res = designer.run(population_size=pop, generations=gen)
    df = res.to_dataframe(pareto_only=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    table = Table(title=f"Pareto Frontier Variants ({len(df)} non-dominated designs)")
    for col in ["mutation", "num_mutations", "total_fused_score", "evolutionary_fitness", "structural_stability", "delta_developability"]:
        table.add_column(col)
    for _, r in df.head(15).iterrows():
        table.add_row(
            str(r["mutation"]),
            str(int(r["num_mutations"])),
            f"{r['total_fused_score']:+.3f}",
            f"{r['evolutionary_fitness']:+.3f}",
            f"{r['structural_stability']:+.3f}",
            f"{r['delta_developability']:+.3f}",
        )
    console.print(table)
    console.print(f"[green]Saved Pareto frontier designs to {out}[/green]")


@app.command(name="al-sim")
def al_sim(
    dms: Path = typer.Option(..., "--dms", help="CSV with 'mutation' and 'fitness' columns."),
    pdb: Path | None = typer.Option(None, "--pdb", help="Path to local PDB/mmCIF structure."),
    uniprot: str | None = typer.Option(None, "--uniprot", help="UniProt ID for AlphaFold DB."),
    chain: str | None = typer.Option(None, "--chain", help="Chain ID."),
    model: str = typer.Option("esm2_35m", "--model", help="ESM-2 alias or 'blosum'."),
    rounds: int = typer.Option(6, "--rounds", help="Active learning rounds."),
    batch: int = typer.Option(10, "--batch", help="Variants selected per round."),
    seeds: int = typer.Option(5, "--seeds", help="Random seeds to average."),
    out: Path = typer.Option(Path("protforge_al_sim.csv"), "--out", help="Output CSV path."),
    plot_out: Path | None = typer.Option(None, "--plot", help="Optional output PNG figure path."),
) -> None:
    """Simulate multi-round Active Learning (UCB/EI/Greedy vs. Random) on a DMS dataset."""
    cfg = ProtForgeConfig(model_name=model)
    struct = _load_target_structure(pdb, uniprot, chain, cfg)
    scorer = _build_scorer(model, "wt-marginal", "auto", cfg)
    fusion = GeoPLMFusion(struct, scorer)

    df_dms = pd.read_csv(dms)
    X_all = fusion.extract_mutation_features(df_dms["mutation"].tolist())
    y_all = df_dms["fitness"].to_numpy(dtype=float)

    al_df = simulate_active_learning(
        X_all, y_all, batch_size=batch, n_rounds=rounds, n_seeds=seeds
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    al_df.to_csv(out, index=False)

    final_r = al_df[al_df["round"] == rounds].groupby("strategy")[["top_recall", "best_fitness"]].mean()
    console.print(final_r)
    if plot_out is not None:
        plot_active_learning_curves_mpl(al_df, save_path=plot_out)
        console.print(f"[green]Saved Active Learning plot to {plot_out}[/green]")


@app.command()
def benchmark(
    dms: Path = typer.Option(..., "--dms", help="CSV with 'mutation' and 'fitness' columns."),
    pdb: Path | None = typer.Option(None, "--pdb", help="Path to local PDB/mmCIF structure."),
    uniprot: str | None = typer.Option(None, "--uniprot", help="UniProt ID for AlphaFold DB."),
    chain: str | None = typer.Option(None, "--chain", help="Chain ID."),
    model: str = typer.Option("esm2_35m", "--model", help="ESM-2 alias or 'blosum'."),
    strategy: str = typer.Option("masked-marginal", "--strategy", help="masked-marginal | wt-marginal."),
    out: Path = typer.Option(Path("protforge_benchmark.csv"), "--out", help="Output CSV path."),
    plot_out: Path | None = typer.Option(None, "--plot", help="Optional output PNG figure path."),
) -> None:
    """Run baseline comparison and ablation study on a DMS dataset."""
    cfg = ProtForgeConfig(model_name=model, scoring_strategy=strategy)  # type: ignore[arg-type]
    struct = _load_target_structure(pdb, uniprot, chain, cfg)
    scorer = _build_scorer(model, strategy, "auto", cfg)
    fusion = GeoPLMFusion(struct, scorer)

    df_dms = pd.read_csv(dms)
    res_df = run_dms_ablation(
        fusion,
        df_dms["mutation"].tolist(),
        df_dms["fitness"].to_numpy(dtype=float),
        dataset_name=dms.stem,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(out, index=False)

    table = Table(title=f"Ablation Benchmark Results ({dms.stem})")
    for col in ["method", "spearman", "ndcg_10", "top10_recall", "auroc"]:
        table.add_column(col)
    for _, r in res_df.iterrows():
        table.add_row(
            str(r["method"]),
            f"{r['spearman']:.4f}",
            f"{r['ndcg_10']:.4f}",
            f"{r['top10_recall']:.4f}",
            f"{r['auroc']:.4f}",
        )
    console.print(table)
    if plot_out is not None:
        plot_ablation_bar_mpl(res_df, save_path=plot_out)
        console.print(f"[green]Saved benchmark figure to {plot_out}[/green]")


@app.command(name="app")
def launch_app(
    port: int = typer.Option(8501, "--port", help="Streamlit server port."),
) -> None:
    """Launch the interactive ProtForge 3D Streamlit Workbench."""
    repo_app = Path(__file__).resolve().parents[2] / "app" / "streamlit_app.py"
    if not repo_app.exists():
        repo_app = Path.cwd() / "app" / "streamlit_app.py"
    if not repo_app.exists():
        raise typer.BadParameter(f"Cannot locate Streamlit app at {repo_app}")
    console.print(f"[green]Launching ProtForge Workbench on http://localhost:{port}[/green]")
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", str(repo_app), "--server.port", str(port)],
        check=False,
    )


if __name__ == "__main__":
    app()
