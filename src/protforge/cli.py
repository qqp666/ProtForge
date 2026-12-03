"""Typer CLI entry point for ProtForge v2.0."""

from __future__ import annotations

import subprocess
import sys
import webbrowser
from pathlib import Path

import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

from protforge.config import ProtForgeConfig, configure_local_hf_cache
from protforge.design.nsga2 import ParetoDesigner
from protforge.eval.runner import run_dms_ablation
from protforge.io.structure import ProteinStructure, fetch_alphafold_structure, load_structure
from protforge.models.active_learning import simulate_active_learning
from protforge.models.fusion import GeoPLMFusion
from protforge.models.plm import BLOSUMFallbackScorer, ESM2Scorer, PLMScorerProtocol
from protforge.viz.plots import plot_ablation_bar_mpl, plot_active_learning_curves_mpl

app = typer.Typer(
    name="protforge",
    help="ProtForge v2.0: SE(3)-invariant geometric deep learning, epistasis modeling & conservative MBO.",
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
    model: str = typer.Option("esm2_150m", "--model", help="esm2_8m | esm2_35m | esm2_150m | esm2_650m | blosum."),
    strategy: str = typer.Option("masked-marginal", "--strategy", help="masked-marginal | wt-marginal."),
    device: str = typer.Option("auto", "--device", help="auto | cuda | cpu."),
    out: Path = typer.Option(Path("protforge_scan.csv"), "--out", help="Output CSV path."),
) -> None:
    """Run full-sequence saturation mutagenesis scan."""
    configure_local_hf_cache()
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
    model: str = typer.Option("esm2_150m", "--model", help="ESM-2 alias or 'blosum'."),
    strategy: str = typer.Option("masked-marginal", "--strategy", help="masked-marginal | wt-marginal."),
    device: str = typer.Option("auto", "--device", help="auto | cuda | cpu."),
    out: Path | None = typer.Option(None, "--out", help="Optional CSV output path."),
) -> None:
    """Predict mutation scores, 3D epistasis, and 5-factor attribution."""
    configure_local_hf_cache()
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
    model: str = typer.Option("esm2_150m", "--model", help="ESM-2 alias or 'blosum'."),
    strategy: str = typer.Option("masked-marginal", "--strategy", help="masked-marginal | wt-marginal."),
    device: str = typer.Option("auto", "--device", help="auto | cuda | cpu."),
    out: Path = typer.Option(Path("protforge_pareto_designs.csv"), "--out", help="Output CSV path."),
) -> None:
    """Run multi-objective Pareto rational protein design."""
    configure_local_hf_cache()
    cfg = ProtForgeConfig(model_name=model, device=device, scoring_strategy=strategy)  # type: ignore[arg-type]
    struct = _load_target_structure(pdb, uniprot, chain, cfg)
    scorer = _build_scorer(model, strategy, device, cfg)
    fusion = GeoPLMFusion(struct, scorer)

    protected_pos = [int(x.strip()) for x in protect.split(",") if x.strip()]
    designer = ParetoDesigner(fusion, protected_positions=protected_pos, max_mutations=max_muts)
    res = designer.run(population_size=pop, generations=gen)
    df = res.to_dataframe(pareto_only=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    console.print(f"[green]Saved {len(df)} Pareto frontier designs to {out}[/green]")


@app.command(name="al-sim")
def al_sim(
    dms: Path = typer.Option(..., "--dms", help="CSV with 'mutation' and 'fitness' columns."),
    pdb: Path | None = typer.Option(None, "--pdb", help="Path to local PDB/mmCIF structure."),
    uniprot: str | None = typer.Option(None, "--uniprot", help="UniProt ID for AlphaFold DB."),
    chain: str | None = typer.Option(None, "--chain", help="Chain ID."),
    model: str = typer.Option("esm2_150m", "--model", help="ESM-2 alias or 'blosum'."),
    rounds: int = typer.Option(6, "--rounds", help="Active learning rounds."),
    batch: int = typer.Option(10, "--batch", help="Variants selected per round."),
    seeds: int = typer.Option(5, "--seeds", help="Random seeds to average."),
    out: Path = typer.Option(Path("protforge_al_sim.csv"), "--out", help="Output CSV path."),
    plot_out: Path | None = typer.Option(None, "--plot", help="Optional output PNG figure path."),
) -> None:
    """Simulate multi-round Active Learning (UCB/EI/Greedy vs. Random) on a DMS dataset."""
    configure_local_hf_cache()
    cfg = ProtForgeConfig(model_name=model)
    struct = _load_target_structure(pdb, uniprot, chain, cfg)
    scorer = _build_scorer(model, "masked-marginal", "auto", cfg)
    fusion = GeoPLMFusion(struct, scorer)

    df_dms = pd.read_csv(dms)
    X_all = fusion.extract_mutation_features(df_dms["mutation"].tolist())
    y_all = df_dms["fitness"].to_numpy(dtype=float)

    al_df = simulate_active_learning(X_all, y_all, batch_size=batch, n_rounds=rounds, n_seeds=seeds)
    out.parent.mkdir(parents=True, exist_ok=True)
    al_df.to_csv(out, index=False)
    if plot_out is not None:
        plot_active_learning_curves_mpl(al_df, save_path=plot_out)


@app.command()
def benchmark(
    dms: Path = typer.Option(..., "--dms", help="CSV with 'mutation' and 'fitness' columns."),
    pdb: Path | None = typer.Option(None, "--pdb", help="Path to local PDB/mmCIF structure."),
    uniprot: str | None = typer.Option(None, "--uniprot", help="UniProt ID for AlphaFold DB."),
    chain: str | None = typer.Option(None, "--chain", help="Chain ID."),
    model: str = typer.Option("esm2_150m", "--model", help="ESM-2 alias or 'blosum'."),
    strategy: str = typer.Option("masked-marginal", "--strategy", help="masked-marginal | wt-marginal."),
    out: Path = typer.Option(Path("protforge_benchmark.csv"), "--out", help="Output CSV path."),
    plot_out: Path | None = typer.Option(None, "--plot", help="Optional output PNG figure path."),
) -> None:
    """Run baseline comparison and ablation study on a single DMS dataset."""
    configure_local_hf_cache()
    cfg = ProtForgeConfig(model_name=model, scoring_strategy=strategy)  # type: ignore[arg-type]
    struct = _load_target_structure(pdb, uniprot, chain, cfg)
    scorer = _build_scorer(model, strategy, "auto", cfg)
    fusion = GeoPLMFusion(struct, scorer)

    df_dms = pd.read_csv(dms)
    res_df = run_dms_ablation(
        fusion, df_dms["mutation"].tolist(), df_dms["fitness"].to_numpy(dtype=float), dataset_name=dms.stem
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(out, index=False)
    if plot_out is not None:
        plot_ablation_bar_mpl(res_df, save_path=plot_out)


@app.command(name="eval-lopo")
def eval_lopo(
    config: Path = typer.Option(Path("configs/geoepinet_lopo_12proteins.yaml"), "--config", help="YAML config path."),
) -> None:
    """Run the 12-protein Leave-One-Protein-Out (LOPO) GeoEpiNet GPU benchmark."""
    script = Path(__file__).resolve().parents[2] / "benchmarks" / "run_lopo_benchmark.py"
    subprocess.run([sys.executable, str(script), "--config", str(config)], check=True)


@app.command(name="eval-epistasis")
def eval_epistasis(
    config: Path = typer.Option(Path("configs/epistasis_extrapolation.yaml"), "--config", help="YAML config path."),
) -> None:
    """Run the Single-to-Multi Epistasis Extrapolation benchmark."""
    script = Path(__file__).resolve().parents[2] / "benchmarks" / "run_epistasis_benchmark.py"
    subprocess.run([sys.executable, str(script), "--config", str(config)], check=True)


@app.command(name="eval-mbo")
def eval_mbo(
    config: Path = typer.Option(Path("configs/conservative_mbo.yaml"), "--config", help="YAML config path."),
) -> None:
    """Run the Conservative Offline MBO Oracle benchmark."""
    script = Path(__file__).resolve().parents[2] / "benchmarks" / "run_mbo_benchmark.py"
    subprocess.run([sys.executable, str(script), "--config", str(config)], check=True)


@app.command(name="app")
def launch_app(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host."),
    port: int = typer.Option(8000, "--port", help="FastAPI server port."),
    no_browser: bool = typer.Option(False, "--no-browser", help="Do not auto-open browser."),
) -> None:
    """Launch the ProtForge Studio FastAPI + Three.js 3D Liquid-Glass Workbench."""
    import uvicorn

    configure_local_hf_cache()
    url = f"http://{host}:{port}"
    console.print(f"[green]Launching ProtForge Studio at {url}[/green]")
    if not no_browser:
        webbrowser.open(url)
    uvicorn.run("protforge.web.api:app", host=host, port=port, log_level="info")


if __name__ == "__main__":
    app()
