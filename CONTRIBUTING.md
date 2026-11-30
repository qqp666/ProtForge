# Contributing to ProtForge

Thank you for your interest in contributing to **ProtForge**! Contributions from computational biologists, machine learning researchers, and software engineers are warmly welcome.

## Development Setup

```bash
git clone https://github.com/YOUR_USERNAME/ProtForge.git
cd ProtForge
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -e ".[app,dev]"
```

## Code Quality & Testing

Before opening a pull request, please ensure linting and all unit tests pass:

```bash
ruff check src tests app benchmarks
pytest -v --cov=protforge tests/
```

## Areas for Contribution

- Additional protein language model backends (e.g., ESM-C, SaProt, ProstT5)
- Expanded ProteinGym DMS benchmark assays and clinical variant (ClinVar) evaluation scripts
- Learned neural epistasis interaction heads trained on double-mutant libraries
- Structure-conditioned inverse folding priors (e.g., ProteinMPNN / ESM-IF1) integrated into `GeoPLMFusion`
