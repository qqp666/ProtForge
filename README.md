# ProtForge v2.0

**SE(3)-Invariant 3D Geometric Deep Learning for Protein Mutation Effect Prediction, Epistasis Extrapolation, Conservative Offline MBO & Spatial 3D Neural Studio**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B%20CUDA-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![CI](https://github.com/qqp666/ProtForge/actions/workflows/ci.yml/badge.svg)](https://github.com/qqp666/ProtForge/actions/workflows/ci.yml)

[English](README.md) | [简体中文](README_zh.md)

<p align="center">
  <img src="docs/assets/studio-demo-en.gif" alt="ProtForge Studio 3D Neural Workbench Walkthrough" width="100%"/>
</p>

---

## Overview

Sequence-only Protein Language Models (PLMs) such as **ESM-2** capture evolutionary conservation, yet they remain blind to folded **3D stereochemistry**, fail to extrapolate **non-additive combinatorial epistasis**, output **uncalibrated black-box scores**, and suffer from **out-of-distribution (OOD) surrogate exploitation** during rational protein design.

**ProtForge v2.0** introduces an end-to-end pure-PyTorch geometric deep learning and conservative offline optimization framework, bundled with a full-viewport **Three.js + Liquid-Glass 3D Neural Studio** and pretrained universal checkpoint (`checkpoints/geoepinet_v2_esm150m.pt`):

1. **`GeoEpiNet` (SE(3)-Invariant 3D Geometric Graph Attention Network)**:
   - Builds local right-handed SO(3) residue frames O<sub>i</sub> from backbone (N, C<sub>α</sub>, C) coordinates, encoding **41-dim strictly SE(3)-invariant edge features** (16 C<sub>α</sub> RBFs, 12 C<sub>β</sub> RBFs, local relative direction O<sub>i</sub><sup>T</sup> d̂<sub>ij</sub>, relative rotation quaternion q<sub>ij</sub>, and sinusoidal sequence separation) and **18-dim invariant node geometry**.
   - Fuses **ESM-2 150M (`masked-marginal`)** embeddings with 3 layers of edge-conditioned multi-head **`GeoGATLayer`** message passing, a zero-shot residual-gated main effect head, and a **strictly permutation-invariant, distance-gated bilinear `EpistasisAttentionHead`**.
   - Trained end-to-end across heterogeneous DMS assays via a **scale-invariant `CompositeRankingLoss`** (ListMLE + Pairwise Margin Ranking + Heteroscedastic Huber NLL) and a **Deep Ensemble** outputting decomposed epistemic + aleatoric uncertainty (μ̂, σ̂).
2. **Conservative Offline Model-Based Optimization (`ConservativeMBODesigner`)**:
   - Penalizes high-uncertainty OOD regions using **Lower Confidence Bound (`LCB`: μ̂ − λσ̂)** inside multi-objective **NSGA-II** and **Gibbs-MCMC** samplers while enforcing functional-site protection.
3. **Physical 3D Interpretability (`GeoGAT` Attention & Integrated Gradients)**:
   - Extracts learned 3D residue-contact attention weights directly from `GeoEpiNet` and quantifies enrichment over catalytic active-site shells and buried hydrophobic cores via Mann-Whitney U tests.
4. **ProtForge Studio (Spatial Liquid-Glass × 3D Neural Pulse Mesh UI)**:
   - Full-bleed **FastAPI + React + TypeScript + Three.js + Framer Motion** 3D workbench featuring live synaptic light pulses streaming along learned 3D `GeoGAT` edges, clickable residue hotspots with spring camera fly-to, animated MBO Pareto convergence comet trails, and one-click **EN / 中文** switching. Ships pre-compiled inside the Python package (`protforge app` requires **zero Node.js** for end users).

---

## ProtForge Studio Showcase

### 40s Walkthrough Video (Chinese Subtitles)

https://github.com/user-attachments/assets/238092ab-2b90-4d4b-9fab-db8fbd7aed97

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/studio-en-graph.png" alt="3D Neural Pulse Graph & Residue Hotspot Inspector" width="100%"/>
      <br/><sub><b>3D Neural Pulse Graph</b>: Live GeoGAT attention pulses, residue hotspot inspector, and 20-AA saturation spectrum.</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/studio-en-epistasis.png" alt="Combinatorial Variant & 3D Epistasis Attribution" width="100%"/>
      <br/><sub><b>3D Epistasis & Attribution</b>: Multi-mutant prediction with 5-factor mechanistic attribution and spatial coupling pairs.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/studio-en-mbo.png" alt="Conservative Offline MBO Pareto Frontier" width="100%"/>
      <br/><sub><b>Conservative MBO Stream</b>: LCB-penalized NSGA-II Pareto frontier trajectory and uncertainty-screened candidates.</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/studio-en-benchmarks.png" alt="12-Protein ProteinGym LOPO & Oracle Benchmarks" width="100%"/>
      <br/><sub><b>Research Benchmarks</b>: Built-in 12-protein LOPO zero-shot summary and Conservative Offline MBO Oracle tables.</sub>
    </td>
  </tr>
</table>

---

## Architecture

```mermaid
flowchart TB
    subgraph Graph["1. SE(3)-Invariant 3D Protein Graph"]
        COORD["Backbone (N, Cα, C, O, Cβ)"] --> FRAME["Local SO(3) Residue Frame O_i"]
        FRAME --> EDGE["41-dim Invariant Edge Features\n16-RBF(Cα) · 12-RBF(Cβ) · Local Dir · Quaternion q_ij · SeqSep"]
        COORD --> NODEG["18-dim Invariant Node Geometry\nsin/cos(φ,ψ,ω) · RSA · Contact Density · Local Cβ"]
    end

    subgraph Backbone["2. Cross-Modal GeoGAT Encoder"]
        ESM["ESM-2 150M (FP16 Masked-Marginal)\nContextual Embeddings h_i + LLR Δℓ"] --> PROJ["Cross-Modal Projection"]
        NODEG --> PROJ
        PROJ --> GAT["3-Layer SE(3) GeoGAT\nEdge-Conditioned Attention α_ij^(h) + Residual FFN"]
        EDGE --> GAT
    end

    subgraph Heads["3. Main + Neural Epistasis + Uncertainty"]
        GAT --> MUT["Mutation Embedding u_m"]
        MUT --> MAIN["Gated PLM Residual Main Head\nγ·Δℓ_ESM(m) + MLP_main(u_m)"]
        MUT --> EPI["Symmetric Bilinear Epistasis Head\ng(e_ab) · MLP_epi([u_a⊙u_b || u_a+u_b || e_ab])"]
        EDGE --> EPI
        MAIN --> OUT["Deep Ensemble Output (μ̂, σ̂_epistemic, σ̂_aleatoric)"]
        EPI --> OUT
    end

    subgraph Design["4. Conservative Offline MBO & 3D Studio"]
        OUT --> LOSS["ListMLE + Pairwise Margin + Huber NLL"]
        OUT --> MBO["LCB-NSGA-II / LCB-Gibbs-MCMC (μ̂ - λσ̂)"]
        GAT --> WEB["FastAPI + Three.js Spatial Neural Pulse Studio"]
    end
```

---

## Research Benchmarks (RTX 4060 GPU · 12 ProteinGym Assays)

### Experiment 1: 12-Protein Leave-One-Protein-Out (LOPO) Zero-Shot Generalization

Each held-out protein family is evaluated **zero-shot** by models trained strictly on the remaining 11 heterogeneous ProteinGym assays (`esm2_150m`, `masked-marginal`, 3-member `GeoEpiNet` ensemble):

| Method | Spearman ρ (Mean ± Std) | NDCG@10% | Top-10% Recall | AUROC | Paired Bootstrap p vs. Full | Wilcoxon p vs. Full |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `BLOSUM62` | 0.1957 ± 0.0477 | 0.7474 | 0.1535 | 0.5925 | < 0.0001 | 0.00024 |
| `3D-Biophysics Rules` (v0.1 baseline) | 0.3166 ± 0.0710 | 0.6641 | 0.1076 | 0.6508 | < 0.0001 | 0.00024 |
| `GeoGNN-Only` (Ablation: No PLM) | 0.3803 ± 0.0929 | 0.7328 | 0.1311 | 0.6877 | < 0.0001 | 0.00464 |
| `ESM-2 150M` (Zero-Shot Masked-Marginal) | 0.4235 ± 0.2070 | 0.7107 | 0.1652 | 0.6976 | 0.1045 | 0.23486 |
| `PLM-MLP` (Ablation: No 3D Graph) | 0.4511 ± 0.0872 | **0.7723** | 0.1658 | 0.7168 | < 0.0001 | 0.00464 |
| **`GeoEpiNet (Full)` (Proposed)** | **0.4802 ± 0.1010** | 0.7660 | **0.1724** | **0.7295** | — | — |

*Key finding: `GeoEpiNet (Full)` cuts cross-protein variance in half compared to raw `ESM-2 150M` (std `0.1010` vs. `0.2070`) and achieves statistically significant gains over `PLM-MLP` (p<sub>boot</sub> < 0.0001, p<sub>Wilcoxon</sub> = 0.00464)—delivering strong improvements on structurally constrained proteins such as `YAP1 WW` (`0.5261` vs. `0.4257`), `PABP RRM2` (`0.6111` vs. `0.5466`), and `TEM-1` (`0.6938` vs. `0.6338`).*

<p align="center">
  <img src="benchmarks/results/lopo_bar_comparison.png" alt="12-Protein LOPO Macro Comparison" width="49%"/>
  <img src="benchmarks/results/lopo_heatmap.png" alt="Per-Protein LOPO Spearman Heatmap" width="49%"/>
</p>

---

### Experiment 2: Low-Order to Combinatorial Epistasis Extrapolation

Models are trained on single mutants plus out-of-protein assays and evaluated on **unseen combinatorial multi-mutants** (2,500 variants per target):

| Dataset | ESM-2 150M (Additive) | GeoEpiNet (Additive / No EpiHead) | GeoEpiNet (Full + Bilinear EpiHead) |
| :--- | :---: | :---: | :---: |
| **GB1 (Olson 2014)** | -0.0128 | **0.8678** (NDCG@10% 0.9415) | 0.8640 (**NDCG@10% 0.9460**) |
| **avGFP (Sarkisyan 2016)** | 0.1160 | **0.7683** (NDCG@10% 0.9435) | 0.6584 (NDCG@10% 0.9331) |
| **PABP RRM2 (Melamed 2013)** | 0.5684 | 0.8095 | **0.8261** (Contact < 8 Å: **0.8488**) |
| **YAP1 WW (Araya 2012)** | 0.4598 | 0.5680 | **0.5917** (Contact < 8 Å Top-10% Recall: **0.3721**) |

---

### Experiment 3: Conservative Offline MBO vs. Naive Optimization (Oracle Benchmark)

Following the Design-Bench protocol, surrogate ensembles observe **only variants ≤ 70th percentile** (`GB1 max_seen = 0.090`; `avGFP max_seen = 3.627`) and select Top-30 candidates evaluated against the hidden experimental DMS Oracle:

| Dataset | Method | Oracle Top-1 | Oracle Top-10 Mean | Discovery Rate (> Train Max) | OOD Failure Rate |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **GB1 (Olson 2014)** | Random Search | 0.9543 | 0.1504 | 20.0% | 60.0% |
| | Naive Optimization (λ = 0) | **1.6350** | 1.1453 | **86.7%** | **0.0%** |
| | **Conservative LCB (λ = 0.5)** | **1.6350** | **1.1487** | **86.7%** | **0.0%** |
| **avGFP (Sarkisyan 2016)** | Random Search | 3.8037 | 3.6678 | 20.0% | 60.0% |
| | Naive Optimization (λ = 0) | **4.0080** | 3.7690 | 73.3% | **0.0%** |
| | **Conservative LCB (λ = 1.0)** | **4.0080** | **3.7707** | **76.7%** | **0.0%** |

---

### Experiment 4: Unsupervised 3D GeoGAT Attention Enrichment

Without any active-site supervision during training, learned 3D `GeoGAT` attention concentrates significantly on **catalytic/binding shells (< 8 Å)** and **buried hydrophobic cores**:
- **TEM-1 catalytic shell (S70/K73/S130/E166)**: **2.02×** Top-20% enrichment (Mann-Whitney U p = 8.65 × 10<sup>-4</sup>).
- **GB1 IgG-binding shell**: **1.33×** enrichment (p = 0.0325); buried core **1.51×** (p = 7.52 × 10<sup>-7</sup>).
- **Buried hydrophobic cores**: p = 1.04 × 10<sup>-34</sup> (PTEN), 7.02 × 10<sup>-21</sup> (avGFP), 7.05 × 10<sup>-16</sup> (TEM-1), 5.03 × 10<sup>-13</sup> (UBC9), 3.42 × 10<sup>-7</sup> (H-Ras).

<p align="center">
  <img src="benchmarks/results/epistasis_distance_ablation.png" alt="Epistasis Extrapolation" width="32%"/>
  <img src="benchmarks/results/mbo_oracle_comparison.png" alt="Conservative MBO Oracle" width="32%"/>
  <img src="benchmarks/results/attention_enrichment.png" alt="3D Attention Physical Enrichment" width="32%"/>
</p>

---

## Installation & Quick Start

Python **3.10–3.12** is recommended. End users do **not** need Node.js to launch ProtForge Studio.

```bash
git clone https://github.com/qqp666/ProtForge.git
cd ProtForge
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate

# Optional: Install CUDA PyTorch for NVIDIA GPU acceleration (FP16)
pip install torch --index-url https://download.pytorch.org/whl/cu124

# Install ProtForge + FastAPI Studio + Dev tools
pip install -e ".[dev]"
```

*(For users in China, set `HF_ENDPOINT=https://hf-mirror.com` when downloading ESM-2 weights or ProteinGym datasets.)*

### Launch ProtForge 3D Neural Studio

```bash
protforge app --port 8000
```

Open `http://127.0.0.1:8000` in any modern WebGL browser. ProtForge Studio automatically loads `checkpoints/geoepinet_v2_esm150m.pt` when running with ESM-2 150M, or gracefully runs offline with the built-in BLOSUM62 + 3D biophysics engine.

### Command-Line Interface (`protforge`)

```bash
# Auto-fetch AlphaFold DB structure and run saturation scan
protforge scan --uniprot P62987 --model esm2_150m --out results/ubq_scan.csv

# Predict combinatorial variants with 3D epistasis & 5-factor attribution
protforge predict --pdb benchmarks/data/1pga_gb1.pdb --mutations "V39A,D40N,V39A:D40N:V54A" --model esm2_150m

# Reproduce all 4 GPU benchmarks from YAML configs
protforge eval-lopo --config configs/geoepinet_lopo_12proteins.yaml
protforge eval-epistasis --config configs/epistasis_extrapolation.yaml
protforge eval-mbo --config configs/conservative_mbo.yaml
```

### Verification

```bash
ruff check src tests benchmarks
pytest -v --cov=protforge tests/
```

---

## License & Citation

Released under the [MIT License](LICENSE). Please cite [CITATION.cff](CITATION.cff) if ProtForge contributes to your research.
