<div align="center">

<img src="docs/assets/hero-banner-en.svg" alt="ProtForge v2.0 Hero Banner" width="100%"/>

<br/>

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B%20CUDA-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Studio%20API-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Three.js](https://img.shields.io/badge/Three.js-3D%20Neural%20UI-000000?style=for-the-badge&logo=threedotjs&logoColor=white)](https://threejs.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981?style=for-the-badge)](LICENSE)
[![CI](https://github.com/qqp666/ProtForge/actions/workflows/ci.yml/badge.svg?style=for-the-badge)](https://github.com/qqp666/ProtForge/actions/workflows/ci.yml)

<br/>

**English** | [简体中文](README_zh.md)

<br/>

**[Key Results](#-key-results-at-a-glance)** · **[Video & 3D Studio](#-walkthrough-video--3d-neural-studio)** · **[Motivation](#-1-research-motivation--capability-matrix)** · **[Architecture](#-2-system-architecture--mathematical-formulation)** · **[Benchmarks](#-3-experimental-validation-5-benchmarks)** · **[Engineering](#-4-repository-structure-tech-stack--testing)** · **[Quick Start](#-5-installation--quick-start)**

</div>

---

## 📊 Key Results at a Glance

> **In One Sentence**: **ProtForge v2.0** unifies an **SE(3)-invariant 3D geometric protein graph network (`GeoEpiNet`)**, **ESM-2 150M** contextual embeddings, **uncertainty-aware conservative offline MBO (`LCB-NSGA-II` / `Gibbs-MCMC`)**, and a full-viewport **Three.js Liquid-Glass 3D Neural Studio** into a single end-to-end protein engineering workbench.

| Benchmark Dimension | ProtForge v2.0 Result | Baseline Comparison & Key Gain |
| :--- | :---: | :--- |
| **12-Protein LOPO Zero-Shot** | **Spearman ρ = 0.4802 ± 0.1010** | Cuts cross-protein std by **51%** vs. raw `ESM-2 150M` (0.2070); outperforms `PLM-MLP` significantly (p<sub>boot</sub> < 0.0001) |
| **Combinatorial Epistasis** | **GB1 NDCG@10% = 0.9460** / **PABP < 8 Å ρ = 0.8488** | Trained only on single mutants + out-of-protein assays, extrapolating cleanly to 2,500 multi-mutants (additive ESM-2 on GB1: -0.0128) |
| **Conservative Offline MBO** | **0.0% OOD Failure** / **GB1 Top-1 = 1.6350** | Observes only variants ≤ 70th percentile yet discovers superior designs (**86.7%** discovery rate on GB1; random search suffers 60.0% OOD failures) |
| **Unsupervised 3D Attention** | **2.02× TEM-1 Catalytic Enrichment** (p = 8.65×10<sup>-4</sup>) | Trained with zero active-site labels; attention spontaneously concentrates on catalytic shells & buried cores (PTEN core p = 1.04×10<sup>-34</sup>) |

---

## 🎬 Walkthrough Video & 3D Neural Studio

### Narrated Project Walkthrough Video (Chinese Narration & Subtitles)

> **Note**: Covers the research motivation, SE(3) geometric architecture, live ProtForge Studio 3D tour, ProteinGym benchmark results, and full installation workflow.

https://github.com/user-attachments/assets/e361b6f7-b3ca-4f7b-8add-4ecbeab0223d

### Spatial Liquid-Glass × 3D Neural Pulse Mesh Preview

<p align="center">
  <img src="docs/assets/studio-demo-en.gif" alt="ProtForge Studio 3D Neural Workbench Walkthrough" width="100%"/>
</p>

### 4 Interactive Studio Modules & Capabilities

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/studio-en-graph.png" alt="3D Neural Pulse Graph & Residue Hotspot Inspector" width="100%"/>
      <br/><sub><b>① 3D Neural Pulse Graph</b>: Live synaptic light pulses along learned 3D GeoGAT edges, spring camera fly-to on residue click, 20-AA substitution spectrum, and one-click AlphaFold DB fetch (e.g. <code>P62987</code>) or PDB/mmCIF upload.</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/studio-en-epistasis.png" alt="Combinatorial Variant & 3D Epistasis Attribution" width="100%"/>
      <br/><sub><b>② 3D Epistasis & Attribution</b>: Evaluates arbitrary multi-point variants (e.g. <code>V39A:D40N:V54A</code>), returning ensemble mean μ̂, uncertainty σ̂, LCB score, spatial coupling pairs, and 5-factor mechanistic attribution bars.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/studio-en-mbo.png" alt="Conservative Offline MBO Pareto Frontier" width="100%"/>
      <br/><sub><b>③ Conservative MBO Stream</b>: Configures LCB pessimism λ, mutation budget, and protected functional sites; animates 16 generations of Pareto frontier convergence and ranks candidates by OOD risk.</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/studio-en-benchmarks.png" alt="12-Protein ProteinGym LOPO & Oracle Benchmarks" width="100%"/>
      <br/><sub><b>④ Research Benchmarks</b>: Live 12-protein LOPO zero-shot table and Conservative Offline MBO Oracle comparison, plus one-click <b>EN / 中文</b> toggle and high-res 3D snapshot export.</sub>
    </td>
  </tr>
</table>

| Studio Tab | Inputs | Real-Time Outputs | Engineering & Research Purpose |
| :--- | :--- | :--- | :--- |
| **3D Graph** | Built-in PDB / UniProt ID / Uploaded PDB | `19 × L` saturation scan heatmap, per-residue attention, Top-64 3D pulse edges | Locate sensitive structural hotspots and inspect learned 3D residue contacts |
| **Epistasis** | Multi-mutation code (`A1W:I2K`) & λ | Ensemble mean μ̂, epistemic σ̂<sub>epi</sub>, LCB, 5-factor attribution, pairwise distances | Distinguish synergistic vs. clashing multi-mutants with physical breakdown |
| **MBO Stream** | Pessimism λ, max mutations, protected sites | 16-generation trajectory frames, Pareto frontier, OOD-screened variants | Discover high-fitness multi-mutants while protecting catalytic residues |
| **Benchmarks** | Auto-loaded `benchmarks/results/*.csv` | LOPO summary & Oracle Top-10 metrics | Inspect cross-protein generalization & OOD safety directly in the UI |

---

## 🔬 1. Research Motivation & Capability Matrix

Sequence-only Protein Language Models (PLMs) such as **ESM-2** capture evolutionary conservation across millions of sequences, yet still face four fundamental bottlenecks in rational protein engineering:

1. **Blind to 3D Stereochemistry**: Residues far apart in 1D sequence often form tight contacts (< 8 Å) in 3D space; sequence-only models miss local backbone strain, relative solvent accessibility (RSA), and hydrophobic core burial.
2. **Additive Assumption Breaks on Epistasis**: Zero-shot log-likelihood ratios (LLRs) assume mutations combine additively, failing sharply when non-additive spatial coupling or steric clashes dominate (e.g. GB1 multi-mutants).
3. **Incommensurable DMS Scales & Uncalibrated Scores**: Heterogeneous deep mutational scanning (DMS) assays report incompatible fitness scales, complicating joint cross-protein training and confidence estimation.
4. **OOD Surrogate Exploitation in Offline Design**: Optimizing a naive point-estimate surrogate on limited historical data drives search into high-uncertainty out-of-distribution (OOD) sequences that fail wet-lab validation.

| Capability | `BLOSUM62` | `ESM-2 150M` (Zero-Shot) | `3D-Biophysics Rules` (v0.1) | **ProtForge v2.0 (`GeoEpiNet`)** |
| :--- | :---: | :---: | :---: | :---: |
| Evolutionary Sequence Prior | ⚠️ Static matrix | ✅ Contextual masked-marginal | ❌ No PLM prior | ✅ Gated PLM residual fusion |
| Strict SE(3) 3D Geometry | ❌ Sequence only | ❌ 1D sequence only | ⚠️ Handcrafted rules | ✅ Local SO(3) frames + 41-dim invariant edges |
| Non-Additive Epistasis Modeling | ❌ Additive | ❌ Additive | ⚠️ Simple distance term | ✅ Permutation-invariant bilinear EpiHead |
| Scale-Invariant Multi-Protein Training | ❌ Untrained | ❌ Zero-shot only | ❌ Fixed weights | ✅ ListMLE + Margin + Heteroscedastic Huber |
| Decomposed Uncertainty (σ̂<sub>epi</sub>, σ̂<sub>ale</sub>) | ❌ Point score | ❌ No uncertainty | ❌ Point score | ✅ Deep Ensemble (μ̂, σ̂<sub>epi</sub>, σ̂<sub>ale</sub>) |
| Conservative MBO & Interactive 3D UI | ❌ None | ❌ None | ⚠️ Basic NSGA-II | ✅ LCB-NSGA-II / MCMC + 3D Neural Studio |

---

## 🏛️ 2. System Architecture & Mathematical Formulation

### 1. Model Computation Graph

```mermaid
flowchart TB
    subgraph Graph["1. SE(3)-Invariant 3D Protein Graph · protein_graph.py"]
        COORD["Backbone (N, Cα, C, O, Cβ)\nVirtual Gly Cβ + Shrake-Rupley SASA"] --> FRAME["Local Right-Handed SO(3) Frame O_i"]
        FRAME --> EDGE["41-dim Invariant Edge Features e_{i→j}\n16-RBF(Cα) · 12-RBF(Cβ) · O_i^T d̂_{ij} · Quaternion q_{ij} · SeqSep"]
        COORD --> NODEG["18-dim Invariant Node Geometry v_i^geo\nsin/cos(φ,ψ,ω) · RSA/Burial/Contacts · SS · Local Cβ · pLDDT"]
    end

    subgraph Backbone["2. Cross-Modal GeoGAT Encoder · geo_gat.py"]
        ESM["ESM-2 150M (FP16 Masked-Marginal)\nEmbeddings h_i^ESM + LLR Δℓ_ESM"] --> PROJ["Cross-Modal Projection → z_i^(0) ∈ R^128"]
        NODEG --> PROJ
        PROJ --> GAT["3-Layer Pre-LN Edge-Conditioned GeoGAT (H=4)\nOutputs z_i^(L) & Spatial Attention α_{ij}^(h)"]
        EDGE --> GAT
    end

    subgraph Heads["3. Main + Bilinear Epistasis + Ensemble · geoepinet.py"]
        GAT --> MUT["Mutation Embedding u_m = MLP([z_i^(L) || ΔE || E_a⊙E_w || Δℓ_ESM])"]
        MUT --> MAIN["Gated PLM Residual Main Head\nγ·Δℓ_ESM(m) + MLP_main(u_m)"]
        MUT --> EPI["Permutation-Invariant Distance-Gated Bilinear Epistasis Head\ng(e_ab^sym) · MLP_epi([u_a⊙u_b || u_a+u_b || e_ab^sym])"]
        EDGE --> EPI
        MAIN --> OUT["3-Member Deep Ensemble Output\n(μ̂, σ̂_epistemic, σ̂_aleatoric)"]
        EPI --> OUT
    end

    subgraph Design["4. Scale-Invariant Training · Conservative MBO · 3D Studio"]
        OUT --> LOSS["CompositeRankingLoss\nListMLE + Pairwise Margin + Heteroscedastic Huber NLL"]
        OUT --> MBO["ConservativeMBODesigner\nLCB(M) = μ̂ - λσ̂ (NSGA-II / Gibbs-MCMC)"]
        GAT --> WEB["FastAPI + React + Three.js Liquid-Glass Studio"]
    end
```

### 2. End-to-End Research & Studio Workflow

```mermaid
flowchart LR
    A["Input Structure\nBuilt-in PDB / AlphaFold ID / Upload"] --> B["3D Parsing\nBiopython + Shrake-Rupley SASA + Dihedrals"]
    B --> C["Graph & Embeddings\nSE(3) k-NN Graph + Cached ESM-2 150M"]
    C --> D["GeoEpiNet Inference\n19×L Scan + Epistasis + 3D Attention"]
    D --> E["Conservative Design\nProtected Sites + LCB-NSGA-II Frontier"]
    E --> F["Visual Analytics\nThree.js Neural Pulses / 5-Factor Attribution / CSV"]
```

### 3. Mathematical Details (Expand to Inspect)

<details>
<summary><b>📐 Deep Dive 1: Local SO(3) Residue Frames & Strict SE(3)-Invariant Features (41-dim Edge + 18-dim Node)</b></summary>

For each residue i, backbone coordinates (N<sub>i</sub>, C<sub>α,i</sub>, C<sub>i</sub>) define a local right-handed orthonormal frame O<sub>i</sub> ∈ SO(3) via Gram-Schmidt orthogonalization:

1. u<sub>i</sub> = (C<sub>i</sub> − C<sub>α,i</sub>) / ‖C<sub>i</sub> − C<sub>α,i</sub>‖<sub>2</sub>
2. e<sub>i,2</sub> = normalize((N<sub>i</sub> − C<sub>α,i</sub>) − ⟨u<sub>i</sub>, N<sub>i</sub> − C<sub>α,i</sub>⟩ u<sub>i</sub>)
3. O<sub>i</sub> = [u<sub>i</sub>, e<sub>i,2</sub>, u<sub>i</sub> × e<sub>i,2</sub>]

Under any global 3D rigid motion x ↦ Rx + t (R ∈ SO(3)), frames transform equivariantly (O<sub>i</sub> ↦ RO<sub>i</sub>), keeping all relative node and edge descriptors strictly invariant (verified to machine tolerance < 10<sup>-5</sup> under random rotations and translations in [test_se3_invariance.py](tests/test_se3_invariance.py)):

| Feature Group | Dim | Exact Composition |
| :--- | :---: | :--- |
| **41-dim Directed Edge** e<sub>i→j</sub> (K=16) | 16 + 12 | 16 C<sub>α</sub> Gaussian RBFs (2–20 Å) + 12 C<sub>β</sub> Gaussian RBFs (2–16 Å) |
| | 3 + 4 | Local relative direction O<sub>i</sub><sup>T</sup> d̂<sub>ij</sub> + canonical unit quaternion q<sub>ij</sub> (q<sub>w</sub> ≥ 0) from O<sub>i</sub><sup>T</sup> O<sub>j</sub> |
| | 6 | Signed sinusoidal + log-distance sequence separation encoding |
| **18-dim Node Geometry** v<sub>i</sub><sup>geo</sup> | 6 + 3 | Backbone dihedrals sin/cos(φ<sub>i</sub>, ψ<sub>i</sub>, ω<sub>i</sub>) + Shrake-Rupley RSA / burial / normalized contact density |
| | 3 + 3 + 3 | 3-state SS one-hot (H/E/C) + local C<sub>β</sub> vector O<sub>i</sub><sup>T</sup>(C<sub>β,i</sub> − C<sub>α,i</sub>) + normalized pLDDT & sequence position |

</details>

<details>
<summary><b>🧠 Deep Dive 2: GeoGAT Encoder, Gated Main Head & Bilinear Epistasis Head</b></summary>

1. **Cross-Modal GeoGAT**: Concatenated ESM-2 150M embeddings h<sub>i</sub><sup>ESM</sup> and 18-dim geometry v<sub>i</sub><sup>geo</sup> project into 128 dims and pass through 3 Pre-LayerNorm edge-conditioned attention layers (H = 4 heads), producing refined residue representations z<sub>i</sub><sup>(L)</sup> and attention maps α<sub>ij</sub><sup>(h)</sup>.
2. **Gated Residual Main Effect Head**: Each single substitution m = (i, w → a) forms u<sub>m</sub> = MLP([z<sub>i</sub><sup>(L)</sup> ‖ E<sub>a</sub> − E<sub>w</sub> ‖ E<sub>a</sub> ⊙ E<sub>w</sub> ‖ Δℓ<sub>ESM</sub>(m)]) and predicts y<sub>main</sub>(m) = γ · Δℓ<sub>ESM</sub>(m) + MLP<sub>main</sub>(u<sub>m</sub>).
3. **Permutation-Invariant Distance-Gated Bilinear Epistasis Head**: Every unordered pair {a, b} ⊂ M receives symmetrized edge features e<sub>ab</sub><sup>sym</sup> = 0.5(e<sub>a→b</sub> + e<sub>b→a</sub>) and symmetric interaction score Δy<sub>epi</sub>(a, b) = σ(MLP<sub>gate</sub>(e<sub>ab</sub><sup>sym</sup>)) · MLP<sub>epi</sub>([u<sub>a</sub> ⊙ u<sub>b</sub> ‖ u<sub>a</sub> + u<sub>b</sub> ‖ e<sub>ab</sub><sup>sym</sup>]), with zero-initialized output weights preserving the additive prior at epoch 0.

</details>

<details>
<summary><b>⚖️ Deep Dive 3: Scale-Invariant CompositeRankingLoss & Deep Ensemble Uncertainty</b></summary>

To train jointly across heterogeneous DMS assays without scale bias, `CompositeRankingLoss` combines over mini-batches (B = 768):

1. **ListMLE Loss**: Maximizes Plackett-Luce ranking likelihood, invariant to arbitrary monotone affine fitness transformations.
2. **Pairwise Softplus Margin Loss**: Penalizes inverted relative orderings within each assay.
3. **Within-Assay Z-Scored Heteroscedastic Huber NLL**: Supervises both normalized predictions and log aleatoric variance log σ̂<sub>ale</sub><sup>2</sup>(M).

An ensemble of E = 3 independently trained models decomposes predictive uncertainty into epistemic disagreement σ̂<sub>epi</sub> and aleatoric noise σ̂<sub>ale</sub>, with total uncertainty σ̂<sub>total</sub> = √(σ̂<sub>epi</sub><sup>2</sup> + σ̂<sub>ale</sub><sup>2</sup>).

</details>

<details>
<summary><b>🛡️ Deep Dive 4: Conservative Offline MBO (LCB-NSGA-II & Site Protection)</b></summary>

`ConservativeMBODesigner` replaces naive mean maximization with the Lower Confidence Bound objective LCB(M) = μ̂(M) − λ · σ̂<sub>total</sub>(M) inside multi-objective **NSGA-II** (jointly optimizing LCB fitness, Δ developability, and −\|M\|) and **Gibbs-MCMC** samplers, while strictly locking user-protected catalytic and binding positions.

</details>

---

## 📈 3. Experimental Validation (5 Benchmarks)

All experiments were executed on an NVIDIA RTX 4060 Laptop GPU across 12 ProteinGym DMS assays. Full scripts and CSV outputs live in [`benchmarks/`](benchmarks/).

### Experiment 1: 12-Protein Leave-One-Protein-Out (LOPO) Zero-Shot Generalization

Each held-out protein is evaluated **strictly zero-shot** by models trained on the remaining **11 heterogeneous assays** (`esm2_150m`, `masked-marginal`, 3-member ensemble):

| Method | Spearman ρ (Mean ± Std) | NDCG@10% | Top-10% Recall | AUROC | Paired Bootstrap p vs. Full | Wilcoxon p vs. Full |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `BLOSUM62` | 0.1957 ± 0.0477 | 0.7474 | 0.1535 | 0.5925 | < 0.0001 | 0.00024 |
| `3D-Biophysics Rules` (v0.1 baseline) | 0.3166 ± 0.0710 | 0.6641 | 0.1076 | 0.6508 | < 0.0001 | 0.00024 |
| `GeoGNN-Only` (Ablation: No PLM) | 0.3803 ± 0.0929 | 0.7328 | 0.1311 | 0.6877 | < 0.0001 | 0.00464 |
| `ESM-2 150M` (Zero-Shot Masked-Marginal) | 0.4235 ± 0.2070 | 0.7107 | 0.1652 | 0.6976 | 0.1045 | 0.23486 |
| `PLM-MLP` (Ablation: No 3D Graph) | 0.4511 ± 0.0872 | **0.7723** | 0.1658 | 0.7168 | < 0.0001 | 0.00464 |
| **`GeoEpiNet (Full)` (Proposed)** | **0.4802 ± 0.1010** | 0.7660 | **0.1724** | **0.7295** | — | — |

<p align="center">
  <img src="benchmarks/results/lopo_bar_comparison.png" alt="12-Protein LOPO Macro Comparison" width="49%"/>
  <img src="benchmarks/results/lopo_heatmap.png" alt="Per-Protein LOPO Spearman Heatmap" width="49%"/>
</p>

<details>
<summary><b>📋 Expand Full Per-Protein LOPO Spearman ρ Breakdown (12 Assays · lopo_12proteins.csv)</b></summary>

| Target Assay | Variants | `BLOSUM62` | `3D-Biophysics` | `ESM-2 150M` | `GeoGNN-Only` | `PLM-MLP` | **`GeoEpiNet (Full)`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `GB1 (Olson 2014)` | 1,026 | 0.1972 | 0.3526 | -0.0419 | 0.3796 | 0.4014 | **0.4083** |
| `avGFP (Sarkisyan 2016)` | 1,081 | 0.2286 | 0.2815 | 0.0536 | **0.4388** | 0.2828 | 0.3215 |
| `PABP RRM2 (Melamed 2013)` | 1,187 | 0.1800 | 0.4442 | 0.4823 | 0.4627 | 0.5466 | **0.6111** |
| `YAP1 WW (Araya 2012)` | 362 | 0.1477 | 0.1631 | **0.5758** | 0.4153 | 0.4257 | 0.5261 |
| `TEM-1 (Stiffler 2015)` | 2,500 | 0.2790 | 0.3807 | 0.6621 | 0.5063 | 0.6338 | **0.6938** |
| `Ubiquitin (Mavor 2016)` | 1,196 | 0.1352 | 0.2376 | **0.5278** | 0.2090 | 0.3831 | 0.4019 |
| `CcdB (Tripathi 2016)` | 1,663 | 0.1847 | 0.3511 | 0.4623 | 0.2381 | 0.4687 | **0.5092** |
| `H-Ras (Bandaru 2017)` | 2,500 | 0.1926 | 0.3325 | **0.5063** | 0.4302 | 0.4603 | 0.4582 |
| `SUMO1 (Weile 2017)` | 1,700 | 0.2168 | 0.3045 | **0.5325** | 0.4243 | 0.4368 | 0.4322 |
| `UBC9 (Weile 2017)` | 2,500 | 0.2743 | 0.3075 | 0.4028 | 0.2716 | **0.4337** | 0.4244 |
| `NUDT15 (Suiter 2020)` | 2,500 | 0.1353 | 0.3444 | 0.4637 | 0.4203 | 0.5121 | **0.5321** |
| `PTEN (Matreyek 2021)` | 2,500 | 0.1771 | 0.2989 | **0.4552** | 0.3674 | 0.4278 | 0.4440 |

</details>

---

### Experiment 2: Low-Order to Combinatorial Epistasis Extrapolation

Models trained on single mutants + out-of-protein assays are evaluated on **2,500 unseen multi-mutants** per protein:

| Dataset | ESM-2 150M (Additive) | GeoEpiNet (No EpiHead) | GeoEpiNet (Full + Bilinear EpiHead) | 3D Contact Pairs (< 8 Å) |
| :--- | :---: | :---: | :---: | :--- |
| **GB1 (Olson 2014)** | -0.0128 | **0.8678** (NDCG@10% 0.9415) | 0.8640 (**NDCG@10% 0.9460**) | Top-10% Recall improves 0.605 → **0.632** |
| **avGFP (Sarkisyan 2016)** | 0.1160 | **0.7683** (NDCG@10% 0.9435) | 0.6584 (NDCG@10% 0.9331) | Massive gain over additive ESM-2 |
| **PABP RRM2 (Melamed 2013)** | 0.5684 | 0.8095 | **0.8261** (AUROC 0.9216) | Contact < 8 Å reaches **ρ = 0.8488** (AUROC 0.9292) |
| **YAP1 WW (Araya 2012)** | 0.4598 | 0.5680 | **0.5917** (AUROC 0.8091) | Contact < 8 Å Top-10% Recall **0.3721** |

---

### Experiment 3: Conservative Offline MBO vs. Naive Optimization (Oracle Benchmark)

Following the Design-Bench protocol, surrogates observe **only variants ≤ 70th percentile** (`GB1 max_seen = 0.090`; `avGFP max_seen = 3.627`) and propose Top-30 variants evaluated against the hidden experimental DMS Oracle:

| Dataset | Method | Oracle Top-1 | Oracle Top-10 Mean | Discovery Rate (> Train Max) | OOD Failure Rate | Best Variant Discovered |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **GB1 (Olson 2014)** | Random Search | 0.9543 | 0.1504 | 20.0% | 60.0% | — |
| | Naive Optimization (λ = 0) | **1.6350** | 1.1453 | **86.7%** | **0.0%** | `T25M:D36M` (1.6350) |
| | **Conservative LCB (λ = 0.5)** | **1.6350** | **1.1487** | **86.7%** | **0.0%** | `T25M:D36M` (1.6350) |
| **avGFP (Sarkisyan 2016)** | Random Search | 3.8037 | 3.6678 | 20.0% | 60.0% | — |
| | Naive Optimization (λ = 0) | **4.0080** | 3.7690 | 73.3% | **0.0%** | `S175T` (4.0080) |
| | **Conservative LCB (λ = 1.0)** | **4.0080** | **3.7707** | **76.7%** | **0.0%** | `S175T` (4.0080) |

---

### Experiment 4: Unsupervised 3D GeoGAT Attention Physical Enrichment

Without any active-site supervision during training, learned `GeoGAT` attention concentrates on **catalytic/binding shells (< 8 Å)** and **buried hydrophobic cores**:

| Protein System | Functional Shell n | Shell Top-20% Enrichment | Shell MWU p-value | Buried Core n | Core Top-20% Enrichment | Core MWU p-value |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **TEM-1 (Stiffler 2015)** | 32 | **2.02×** | **8.65 × 10<sup>-4</sup>** | 228 | 1.15× | 7.05 × 10<sup>-16</sup> |
| **UBC9 (Weile 2017)** | 11 | **1.82×** | 0.1674 | 121 | 1.32× | 5.03 × 10<sup>-13</sup> |
| **Ubiquitin (Mavor 2016)** | 27 | 1.41× | 0.2789 | 57 | 1.08× | 0.0246 |
| **GB1 (Olson 2014)** | 35 | **1.33×** | **0.0325** | 37 | **1.51×** | **7.52 × 10<sup>-7</sup>** |
| **H-Ras (Bandaru 2017)** | 28 | 1.22× | **0.0336** | 150 | 1.11× | 3.42 × 10<sup>-7</sup> |
| **avGFP (Sarkisyan 2016)** | 49 | 1.01× | 0.0848 | 166 | **1.43×** | **7.02 × 10<sup>-21</sup>** |
| **PTEN (Matreyek 2021)** | 25 | 0.80× | 0.0244 | 238 | **1.53×** | **1.04 × 10<sup>-34</sup>** |

<p align="center">
  <img src="benchmarks/results/epistasis_distance_ablation.png" alt="Epistasis Distance Ablation" width="32%"/>
  <img src="benchmarks/results/mbo_oracle_comparison.png" alt="Conservative MBO Oracle" width="32%"/>
  <img src="benchmarks/results/attention_enrichment.png" alt="3D Attention Physical Enrichment" width="32%"/>
</p>

---

### Experiment 5: Component Ablations & Closed-Loop Active Learning Simulation

- **Supervised Adapter Ablations** (5-fold CV): Reaches **ρ = 0.7802** (AUROC **0.9150**) on `GB1 (Singles)`, **ρ = 0.7715** (Top-10% Recall **0.404**) on `GB1 (Epistasis 2+)`, and **ρ = 0.6763** (NDCG@10% **0.9541**) on `TEM-1`.
- **Active Learning Loop** (7 rounds from 15 → 99 labeled variants, 5 seeds): At round 7, `UCB` (Mean Top-5 **1.4165**, Top Recall **24.5%**), `Greedy` (Top Recall **25.5%**, **10.2** hits), and `EI` (Best Fitness **1.5838**) more than **double** discovery efficiency over random screening (Mean Top-5 **1.2562**, Top Recall **10.0%**, **4.0** hits).

<p align="center">
  <img src="benchmarks/results/ablation_spearman.png" alt="Ablation Spearman Comparison" width="32%"/>
  <img src="benchmarks/results/ablation_ndcg10.png" alt="Ablation NDCG@10 Comparison" width="32%"/>
  <img src="benchmarks/results/active_learning_curves.png" alt="Active Learning Closed-Loop Curves" width="32%"/>
</p>

---

## 🛠️ 4. Repository Structure, Tech Stack & Testing

```text
ProtForge/
├── src/protforge/                  # Core Python package & `protforge` CLI
│   ├── graph/protein_graph.py      # Local SO(3) frames + 41-dim edge + 18-dim node geometry
│   ├── io/                         # Mutation parser, PDB/mmCIF parser, AlphaFold DB REST fetcher
│   ├── models/                     # ESM-2 150M wrapper, BLOSUM62 fallback, biophysics & active learning
│   ├── nn/                         # GeoGATLayer, GeoEpiNet, bilinear EpiHead, ListMLE loss & explainers
│   ├── training/                   # Multi-assay DMS dataset loader, ensemble trainer & calibration
│   ├── design/                     # Conservative LCB-NSGA-II & Gibbs-MCMC multi-objective designers
│   └── web/                        # FastAPI backend (api.py) + pre-built frontend bundle (static/)
├── frontend/                       # React 18 + TypeScript + Three.js + Tailwind + Framer Motion source
├── benchmarks/                     # ProteinGym 12-protein downloader, GPU benchmark runners & plotting
├── checkpoints/                    # Pretrained 3-member universal ensemble (geoepinet_v2_esm150m.pt)
├── configs/                        # YAML experiment configs
├── docs/                           # Architecture math (architecture.md), usage guide & media assets
└── tests/                          # 8 unit & integration test suites
```

| Layer | Technologies & Verification |
| :--- | :--- |
| **Deep Learning** | PyTorch 2.2+ (CUDA FP16), HuggingFace Transformers (`facebook/esm2_t30_150M_UR50D`), pure-PyTorch `GeoGATLayer` |
| **Bioinformatics** | Biopython (PDB/mmCIF, Shrake-Rupley SASA, backbone dihedrals), NumPy, SciPy, Pandas, Scikit-learn |
| **Web & 3D Studio** | FastAPI + Uvicorn, React 18 + TypeScript, Three.js / `@react-three/fiber` / `@react-three/drei`, Framer Motion |
| **Test Suite (`tests/`)** | Verifies strict SE(3) rotation/translation invariance & epistasis permutation symmetry (`test_se3_invariance.py`), I/O parsing (`test_io.py`), FastAPI error handling & endpoints (`test_web_api.py`), and NSGA-II / MBO / active learning (`test_nsga2_design.py`, `test_fusion_and_al.py`, `test_trainer_and_mbo.py`) |

---

## ⚡ 5. Installation & Quick Start

Python **3.10–3.12** is recommended. End users do **not** need Node.js to launch ProtForge Studio.

```bash
git clone https://github.com/qqp666/ProtForge.git
cd ProtForge
python -m venv .venv
# Windows PowerShell: .venv\Scripts\activate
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

Open `http://127.0.0.1:8000` in any modern WebGL browser. ProtForge Studio automatically loads `checkpoints/geoepinet_v2_esm150m.pt` when running with ESM-2 150M, or falls back offline to the built-in BLOSUM62 + 3D biophysics engine.

### Command-Line Interface & Reproducing Benchmarks

```bash
# Auto-fetch AlphaFold DB structure and run saturation scan (e.g. Ubiquitin UBA52: P62987)
protforge scan --uniprot P62987 --model esm2_150m --out results/ubq_scan.csv

# Predict combinatorial variants with 3D epistasis & 5-factor attribution
protforge predict --pdb benchmarks/data/1pga_gb1.pdb --mutations "V39A,D40N,V39A:D40N:V54A" --model esm2_150m

# Reproduce GPU benchmarks from YAML configs
protforge eval-lopo --config configs/geoepinet_lopo_12proteins.yaml
protforge eval-epistasis --config configs/epistasis_extrapolation.yaml
protforge eval-mbo --config configs/conservative_mbo.yaml

# Lint & test suite
ruff check src tests benchmarks
pytest -v --cov=protforge tests/
```

---

## 🔭 6. Limitations & Roadmap

1. **Current Scope**: The pretrained checkpoint targets single-chain substitutions; indel variants and multi-chain protein-protein complex interfaces require extending graph construction and training assays.
2. **Backbone Scaling**: `ESM-2 150M` enables fast inference on 8 GB GPUs (e.g., RTX 4060); larger backbones (`ESM-2 650M`) and generative backbone scorers can be plugged in via the `PLMScorerProtocol`.
3. **Wet-Lab CSV Fine-Tuning in UI**: Future Studio updates will allow uploading custom wet-lab assay CSVs directly in the browser for one-click adapter fine-tuning and active-learning acquisition.

---

## 📄 Further Reading, License & Citation

- Mathematical formulation: [docs/architecture.md](docs/architecture.md)
- Detailed usage & reproduction guide: [docs/usage_guide.md](docs/usage_guide.md)
- License: [MIT License](LICENSE)
- Citation: [CITATION.cff](CITATION.cff)
