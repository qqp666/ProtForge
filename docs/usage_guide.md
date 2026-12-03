# ProtForge v2.0 Usage Guide

## 1. Installation & D-Drive Cache Isolation

Python **3.10–3.12** is recommended. End users do **not** need Node.js to run ProtForge Studio.

```bash
git clone https://github.com/qqp666/ProtForge.git
cd ProtForge
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate

# Optional: Install CUDA PyTorch for RTX GPUs (FP16 acceleration)
pip install torch --index-url https://download.pytorch.org/whl/cu124

# Install ProtForge + FastAPI Studio + Dev dependencies
pip install -e ".[dev]"
```

To keep all HuggingFace, PyTorch, and ProtForge caches inside the repository directory (e.g., on Windows D drive):
```powershell
$env:HF_HOME = "d:\Antigravity\生物信息\.cache\huggingface"
$env:TORCH_HOME = "d:\Antigravity\生物信息\.cache\torch"
$env:PROTFORGE_CACHE_DIR = "d:\Antigravity\生物信息\.cache\protforge"
$env:HF_ENDPOINT = "https://hf-mirror.com"
```

---

## 2. Launching ProtForge 3D Neural Studio

```bash
protforge app --port 8000
```
Open `http://127.0.0.1:8000`. Features include:
- **3D Graph View**: Metallic-glass ribbon, toggleable k-NN geometric mesh, animated synaptic light pulses streaming along top learned `GeoGAT` 3D edges, clickable residues with concentric ripples, and spring camera fly-to.
- **Epistasis Diagnostics**: Combinatorial mutation predictions with uncertainty intervals ($\hat{\mu} \pm \hat{\sigma}$), 5-factor attribution bars, and 3D spatial contact distances.
- **Conservative MBO Stream**: Interactive LCB pessimism slider ($\lambda$), functional-site protection, live animated Pareto convergence comet trails, and candidate filtering.
- **Benchmarks**: Live view of the 12-protein LOPO, epistasis extrapolation, and MBO Oracle tables, plus one-click **EN / 中文** switching.

---

## 3. Command-Line Interface & Reproducing GPU Benchmarks

```bash
# Single/combinatorial mutation diagnostics
protforge predict --pdb benchmarks/data/1pga_gb1.pdb --mutations "V39A,D40N,V39A:D40N:V54A" --model esm2_150m

# Full saturation scan with AlphaFold DB auto-fetch
protforge scan --uniprot P62988 --model esm2_150m --out results/ubq_scan.csv

# Reproduce all 4 GPU benchmarks from configs/
python -u benchmarks/download_proteingym12.py --model esm2_150m --strategy masked-marginal
python -u benchmarks/run_lopo_benchmark.py --config configs/geoepinet_lopo_12proteins.yaml
python -u benchmarks/run_epistasis_benchmark.py --config configs/epistasis_extrapolation.yaml
python -u benchmarks/run_mbo_benchmark.py --config configs/conservative_mbo.yaml
python -u benchmarks/run_explainability.py --checkpoint checkpoints/geoepinet_v2_esm150m.pt
```
