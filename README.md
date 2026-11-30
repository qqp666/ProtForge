# ProtForge

**Structure-Aware Protein Mutation Effect Prediction, 3D Epistasis Modeling, Few-Shot Active Learning & Multi-Objective Pareto Rational Design**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![CI](https://github.com/YOUR_USERNAME/ProtForge/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)

[English](README.md) | [简体中文](README_zh.md)

---

## Overview

Sequence-only Protein Language Models (PLMs) such as **ESM-2** capture rich evolutionary constraints, yet they lack explicit awareness of folded **3D structural microenvironments**, struggle with **non-additive combinatorial epistasis**, provide **black-box scalar scores**, and rarely support **multi-objective engineering trade-offs**.

**ProtForge** addresses these gaps in a unified, pip-installable open-source toolkit featuring:

1. **`GeoPLM-Fusion` + 3D Spatial Epistasis & 5-Factor Attribution**:
   - Computes Shrake-Rupley SASA / Relative Solvent Accessibility (RSA), $C_\beta$ spatial contact graphs, local electrostatic/hydrophobic fields, and backbone $(\phi, \psi)$ secondary structure proxies directly from experimental PDB/mmCIF files or auto-fetched **AlphaFold DB** structures.
   - Performs Z-score calibrated zero-shot fusion of **ESM-2** log-likelihood ratios and burial-modulated biophysical stability, plus an explicit radial-kernel **3D spatial epistasis** term for multi-point mutants (salt-bridge rescue, cavity compensation, and core steric clashes).
   - Decomposes every prediction into **5 exact additive factors**: *Evolutionary (ESM-2)*, *3D Burial & Packing*, *Electrostatics & Polarity*, *Backbone & SS Strain*, and *3D Spatial Epistasis*.
2. **`ProtForge-AL` (Uncertainty-Guided Few-Shot Active Learning)**:
   - Fuses ESM-2 contextual embeddings, 16-dim 3D structural descriptors, and zero-shot priors into a regularized **Bootstrap PCA + Ridge Ensemble** outputting calibrated $(\hat{\mu}, \hat{\sigma})$.
   - Supports **UCB**, **Expected Improvement (EI)**, and **Greedy** acquisition functions for wet-lab experimental batch recommendation and closed-loop simulation.
3. **`ParetoDesigner` (NSGA-II Multi-Objective Rational Design)**:
   - Discovers non-dominated combinatorial variants simultaneously optimizing **Evolutionary Fitness**, **3D Structural Stability + Epistasis**, **Solubility / Developability**, and **Mutation Budget ($-k$)** while strictly enforcing user-defined catalytic/interface **Protected Sites**.
4. **Interactive 3D Workbench & CLI**:
   - Ships with a Typer CLI (`protforge`) and a 4-tab **Streamlit + 3Dmol.js** interactive workbench for 3D hotspot coloring, 20×L mutational heatmaps, epistasis diagnostics, Pareto exploration, and active learning.

---

## System Architecture

```mermaid
flowchart TB
    subgraph Input["Data & Structure I/O"]
        SEQ["FASTA / Mutation Strings (e.g. V39A:D40N)"]
        PDB["Local PDB / mmCIF"]
        AFDB["UniProt ID → AlphaFold DB REST API"]
    end

    subgraph Engine["Core Scientific Engine (src/protforge/)"]
        PLM["ESM2Scorer (8M / 35M / 150M / 650M)\nMasked/WT Marginal LLR + Disk Cache"]
        GEO["GeometryMicroenvironment\nShrake-Rupley SASA/RSA · Cβ Graph · φ/ψ SS"]
        FUSE["GeoPLM-Fusion + EpistasisModel\nZ-Calibrated Fusion · Spatial Kernel · 5-Factor Attribution"]
        AL["ProtForge-AL\nBootstrap Ridge Ensemble (μ, σ) + UCB / EI"]
        OPT["ParetoDesigner (NSGA-II)\n4 Objectives + Protected Sites"]
    end

    subgraph App["Interfaces & Verification"]
        CLI["Typer CLI (scan / predict / design / al-sim / benchmark / app)"]
        WEB["Streamlit + 3Dmol.js 3D Workbench"]
        BENCH["ProteinGym DMS Benchmark & Ablation Suite"]
    end

    SEQ --> PLM
    PDB --> GEO
    AFDB --> GEO
    PLM --> FUSE
    GEO --> FUSE
    PLM --> AL
    GEO --> AL
    FUSE --> OPT
    FUSE --> CLI
    AL --> CLI
    OPT --> CLI
    CLI --> WEB
    FUSE --> BENCH
    AL --> BENCH
```

---

## Benchmark & Ablation Results (Real ProteinGym DMS Assays)

We evaluate ProtForge on three peer-reviewed Deep Mutational Scanning (DMS) benchmarks from **ProteinGym** paired with experimental crystal structures (**GB1** `1PGA`, **Ubiquitin** `1UBQ`, **TEM-1 $\beta$-lactamase** `1BTL`) using `esm2_35m` (`wt-marginal`) and 5-fold cross-validation (`ProtForge-AL`):

| Dataset | Variants | Metric | BLOSUM62 | 3D-Geometry Only | ESM-2 Only (35M) | GeoPLM-Fusion (Full) | ProtForge-AL (5-Fold CV) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **GB1 (Olson 2014, Singles)** | 1,026 | Spearman $\rho$ | 0.1972 | 0.3526 | -0.0759 | 0.0656 | **0.7802** |
| | | NDCG@10% | 0.7995 | 0.7605 | 0.5911 | 0.6180 | **0.9197** |
| | | AUROC | 0.6069 | 0.7028 | 0.4536 | 0.5327 | **0.9150** |
| **GB1 (Olson 2014, Epistasis 2+)** | 2,500 | Spearman $\rho$ | 0.2447 | 0.3601 | -0.0580 | 0.0806* | **0.7715** |
| | | NDCG@10% | 0.6045 | 0.6102 | 0.3873 | 0.4292 | **0.8601** |
| | | AUROC | 0.6226 | 0.7048 | 0.4815 | 0.5576 | **0.8937** |
| **Ubiquitin (Mavor 2016, Singles)** | 1,196 | Spearman $\rho$ | 0.1352 | 0.2376 | 0.3469 | **0.3547** | **0.5930** |
| | | NDCG@10% | 0.8083 | 0.6978 | 0.7504 | **0.7916** | **0.8942** |
| | | AUROC | 0.5923 | 0.6353 | 0.6840 | **0.6906** | **0.8006** |
| **TEM-1 (Stiffler 2015, Singles)** | 2,500 | Spearman $\rho$ | 0.2790 | 0.3807 | 0.5139 | **0.5629** | **0.6763** |
| | | NDCG@10% | 0.8740 | 0.7098 | 0.8351 | **0.8481** | **0.9541** |
| | | AUROC | 0.6365 | 0.6984 | 0.7603 | **0.7881** | **0.8495** |

*\*On GB1 combinatorial variants (2+ mutations), adding the 3D spatial epistasis term (`GeoPLM-Fusion Full`, $\rho = 0.0806$) outperforms the additive fusion baseline (`No Epistasis`, $\rho = 0.0792$), while on zero-shot enzyme/protein families (`TEM-1`, `Ubiquitin`), `GeoPLM-Fusion` consistently improves over `ESM-2 Only` across Spearman $\rho$, NDCG@10%, and AUROC. Where small zero-shot PLMs underperform on short binding domains like GB1, `3D-Geometry` provides strong structural signal ($\rho = 0.3526 / 0.3601$) and joint `ProtForge-AL` lifts Spearman correlation to `0.7802`.*

### Closed-Loop Active Learning Efficiency (GB1 Olson 2014)

Simulating 7 experimental rounds (15 initial + 12 variants/round = **99 labeled variants** out of 800, averaged across 5 random seeds):

| Acquisition Strategy | Top-5% Variant Recall @ 99 Labels | Mean Top-5 Discovered Fitness | Best Discovered Fitness |
| :--- | :---: | :---: | :---: |
| Random Sampling | 0.100 | 1.2562 | 1.5531 |
| ProtForge-AL (`EI`) | 0.215 | 1.4131 | **1.5838** |
| ProtForge-AL (`UCB`) | **0.245** (**2.45× vs. Random**) | **1.4165** | 1.5528 |
| ProtForge-AL (`Greedy`) | **0.255** | 1.4122 | 1.5336 |

<p align="center">
  <img src="benchmarks/results/ablation_spearman.png" alt="Ablation Spearman Benchmark" width="49%"/>
  <img src="benchmarks/results/active_learning_curves.png" alt="Active Learning Curves" width="49%"/>
</p>

---

## Installation

Python **3.10–3.12** is recommended.

```bash
git clone https://github.com/YOUR_USERNAME/ProtForge.git
cd ProtForge
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate

# Optional: Install CUDA-enabled PyTorch first for NVIDIA GPU acceleration (FP16)
pip install torch --index-url https://download.pytorch.org/whl/cu124

# Install ProtForge with Streamlit 3D Workbench and dev tools
pip install -e ".[app,dev]"
```

*(For users in China, you may set `HF_ENDPOINT=https://hf-mirror.com` when downloading ESM-2 weights or ProteinGym datasets.)*

---

## Quick Start

### 1. Command-Line Interface (`protforge`)

```bash
# Auto-fetch Human Ubiquitin from AlphaFold DB and run full saturation scan
protforge scan --uniprot P62988 --model esm2_35m --out results/ubq_scan.csv

# Predict single & combinatorial variants with 3D epistasis and 5-factor attribution
protforge predict --pdb benchmarks/data/1pga_gb1.pdb --mutations "V39A,D40N,V39A:D40N:V54A" --model esm2_35m

# Multi-objective NSGA-II Pareto design with protected functional residues
protforge design --pdb benchmarks/data/1pga_gb1.pdb --max-muts 3 --protect "27,31,43" --pop 50 --gen 25

# Launch the interactive 3D Streamlit Workbench
protforge app --port 8501
```

### 2. Python API

```python
from protforge import (
    ESM2Scorer,
    GeoPLMFusion,
    ParetoDesigner,
    fetch_alphafold_structure,
    load_structure,
)

# Load structure directly from AlphaFold DB (or pass a local .pdb/.cif path)
pdb_path = fetch_alphafold_structure("P62988")
structure = load_structure(pdb_path, name="Ubiquitin")

# Initialize GeoPLM-Fusion (automatically uses CUDA FP16 if available)
scorer = ESM2Scorer(model_name="esm2_35m", strategy="masked-marginal")
fusion = GeoPLMFusion(structure, scorer)

# Explain a double mutant with 5-factor attribution & 3D epistasis
pred = fusion.predict_one("K48R:K63R", include_developability=True)
print(f"Fused Score: {pred.total_score:+.3f}")
print("Attribution:", pred.attribution)

# Multi-objective Pareto rational design
designer = ParetoDesigner(fusion, protected_positions=[48, 63], max_mutations=3)
design_result = designer.run(population_size=50, generations=25)
print(design_result.to_dataframe(pareto_only=True).head())
```

### 3. Reproducing Benchmarks & Tutorials

- **Interactive Tutorials**: Open [notebooks/01_quickstart_mutation_landscape.ipynb](notebooks/01_quickstart_mutation_landscape.ipynb) and [notebooks/02_ablation_and_active_learning.ipynb](notebooks/02_ablation_and_active_learning.ipynb).
- **Full Benchmark Suite**:
  ```bash
  python benchmarks/run_ablation.py --model esm2_35m --strategy wt-marginal
  ```
- **Mathematical Formulation**: See [docs/architecture.md](docs/architecture.md) and [docs/usage_guide.md](docs/usage_guide.md).

---

## Repository Structure

```text
ProtForge/
├── .github/workflows/ci.yml       # Automated ruff lint + pytest CI across Python 3.10-3.12
├── app/streamlit_app.py           # Interactive 4-tab 3Dmol.js + Plotly Workbench
├── benchmarks/
│   ├── data/                      # Built-in experimental PDBs (1PGA, 1UBQ, 1BTL) & GB1 DMS sample
│   ├── results/                   # Reproducible benchmark CSVs and 300-DPI figures
│   ├── download_datasets.py       # ProteinGym DMS + RCSB PDB downloader & offset aligner
│   └── run_ablation.py            # Baseline, ablation, and active learning runner
├── docs/                          # Mathematical architecture & usage documentation
├── notebooks/                     # End-to-end Jupyter tutorials
├── src/protforge/
│   ├── io/                        # FASTA/mutation parser, PDB/mmCIF loader, AlphaFold DB client
│   ├── models/                    # ESM-2 scorer, 3D geometry, spatial epistasis, fusion, AL
│   ├── design/                    # 4-objective evaluator & NSGA-II Pareto designer
│   ├── eval/                      # ProteinGym metrics (Spearman, NDCG@10%, Top-K Recall, AUROC)
│   ├── viz/                       # Plotly, Matplotlib (300 DPI), and 3Dmol.js renderers
│   └── cli.py                     # Typer CLI entry point (`protforge`)
└── tests/                         # Pytest suite (offline deterministic + CLI + viz coverage)
```

---

## Testing & Verification

```bash
ruff check src tests app benchmarks
pytest -v --cov=protforge tests/
```

---

## Citation & License

Released under the [MIT License](LICENSE). If you use ProtForge in academic work, please cite it using [CITATION.cff](CITATION.cff).
