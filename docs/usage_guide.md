# ProtForge Usage Guide

## 1. Installation

### Standard Installation (Recommended: Python 3.10–3.12)
```bash
git clone https://github.com/YOUR_USERNAME/ProtForge.git
cd ProtForge
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

# Install PyTorch (with CUDA if NVIDIA GPU is available, e.g., cu124)
pip install torch --index-url https://download.pytorch.org/whl/cu124

# Install ProtForge with Streamlit 3D Workbench & dev tools
pip install -e ".[app,dev]"
```

For CPU-only environments:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[app]"
```

---

## 2. Command-Line Interface (CLI)

### 2.1 Full-Sequence Saturation Mutagenesis Scan
Automatically fetch a structure from AlphaFold DB via UniProt ID (or pass `--pdb local.pdb`):
```bash
protforge scan --uniprot P62988 --model esm2_35m --strategy masked-marginal --out results/ubq_scan.csv
```

### 2.2 Single & Multi-Point Mutation Diagnostics (with 3D Epistasis)
```bash
protforge predict --pdb benchmarks/data/1pga_gb1.pdb --mutations "V39A,D40N,V39A:D40N:V54A" --model esm2_35m
```

### 2.3 Multi-Objective Pareto Rational Design (NSGA-II)
Protect catalytic or binding-interface residues with `--protect`:
```bash
protforge design --pdb benchmarks/data/1pga_gb1.pdb --max-muts 3 --protect "27,31,43" --pop 60 --gen 30 --out results/gb1_pareto.csv
```

### 2.4 Benchmark & Ablation Study on Experimental DMS Data
```bash
protforge benchmark --dms benchmarks/data/gb1_dms_sample.csv --pdb benchmarks/data/1pga_gb1.pdb --model esm2_35m --out results/ablation.csv --plot results/ablation.png
```

### 2.5 Active Learning Closed-Loop Simulation
```bash
protforge al-sim --dms benchmarks/data/gb1_dms_sample.csv --pdb benchmarks/data/1pga_gb1.pdb --rounds 6 --batch 10 --seeds 5 --out results/al_sim.csv --plot results/al_curves.png
```

### 2.6 Launch the 3D Interactive Workbench
```bash
protforge app --port 8501
```

---

## 3. Python API Quickstart

```python
from protforge import (
    ESM2Scorer,
    GeoPLMFusion,
    ParetoDesigner,
    fetch_alphafold_structure,
    load_structure,
)

# 1. Load 3D structure (local PDB/mmCIF or AlphaFold DB)
pdb_path = fetch_alphafold_structure("P62988")  # Human Ubiquitin
structure = load_structure(pdb_path, name="Ubiquitin")

# 2. Initialize GeoPLM-Fusion with ESM-2 backbone
scorer = ESM2Scorer(model_name="esm2_35m", strategy="masked-marginal")
fusion = GeoPLMFusion(structure, scorer)

# 3. Predict & explain a combinatorial variant
pred = fusion.predict_one("K48R:K63R", include_developability=True)
print("Total Score:", pred.total_score)
print("5-Factor Attribution:", pred.attribution)

# 4. Run NSGA-II Multi-Objective Rational Design
designer = ParetoDesigner(fusion, protected_positions=[48, 63], max_mutations=3)
result = designer.run(population_size=50, generations=25)
print(result.to_dataframe(pareto_only=True).head())
```

---

## 4. Reproducing Paper-Style Benchmarks

```bash
python benchmarks/download_datasets.py
python benchmarks/run_ablation.py --model esm2_35m
```
All tables and high-resolution (300 DPI) figures are saved to `benchmarks/results/`.
