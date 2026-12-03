# Contributing to ProtForge

Thank you for your interest in contributing to **ProtForge**!

## Development Setup

```bash
git clone https://github.com/qqp666/ProtForge.git
cd ProtForge
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -e ".[dev]"
```

### Frontend Development (Optional)

If modifying the React + Three.js studio under `frontend/`:

```bash
cd frontend
npm install
npm run build   # outputs compiled assets into src/protforge/web/static/
```

## Code Quality & Testing

Before opening a pull request, verify linting and all unit tests pass:

```bash
ruff check src tests benchmarks
pytest -v --cov=protforge tests/
```
