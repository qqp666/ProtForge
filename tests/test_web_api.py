"""Integration tests for ProtForge Studio FastAPI backend."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from protforge.web.api import AnalyzeRequest, create_app


def test_fastapi_health_analyze_predict_mbo_and_benchmarks(mini_pdb_text: str) -> None:
    app = create_app()
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_prots = client.get("/api/proteins")
    assert r_prots.status_code == 200
    assert "proteins" in r_prots.json()

    r_analyze = client.post(
        "/api/analyze",
        json={"source": "pdb_text", "pdb_text": mini_pdb_text, "model_mode": "blosum"},
    )
    assert r_analyze.status_code == 200
    data = r_analyze.json()
    ctx_key = data["context_key"]
    assert data["protein"]["length"] == 20
    assert len(data["residues"]) == 20
    assert len(data["knn_edges"]) > 10

    r_pred = client.post(
        "/api/predict",
        json={"context_key": ctx_key, "mutation": "A1W:I2K", "lcb_lambda": 1.0},
    )
    assert r_pred.status_code == 200
    pdata = r_pred.json()
    assert pdata["mutation"] == "A1W:I2K"
    assert len(pdata["epistasis_pairs"]) == 1

    r_mbo = client.post(
        "/api/design/mbo",
        json={
            "context_key": ctx_key,
            "mode": "lcb_nsga2",
            "lcb_lambda": 1.0,
            "max_mutations": 2,
            "protected_positions": [1, 2],
            "population_size": 16,
            "generations": 5,
        },
    )
    assert r_mbo.status_code == 200
    mdata = r_mbo.json()
    assert len(mdata["pareto_frontier"]) >= 1
    assert len(mdata["trajectory_frames"]) == 5

    r_bench = client.get("/api/benchmarks")
    assert r_bench.status_code == 200
    assert "lopo_summary" in r_bench.json()


def test_analyze_uniprot_and_pdb_error_handling(monkeypatch: pytest.MonkeyPatch) -> None:
    assert AnalyzeRequest().uniprot_id == "P62987"

    app = create_app()
    client = TestClient(app)

    def raise_not_found(uniprot_id: str, cache_dir: object = None) -> object:
        raise RuntimeError(
            f"AlphaFold DB has no structure for UniProt ID '{uniprot_id}' (HTTP 404). Check that the accession is active."
        )

    monkeypatch.setattr("protforge.web.api.fetch_alphafold_structure", raise_not_found)
    r_404 = client.post(
        "/api/analyze",
        json={"source": "uniprot", "uniprot_id": "P62988", "model_mode": "blosum"},
    )
    assert r_404.status_code == 404
    assert "P62988" in r_404.json()["detail"]

    def raise_network_error(uniprot_id: str, cache_dir: object = None) -> object:
        raise RuntimeError(f"Failed to contact AlphaFold DB for '{uniprot_id}': connection timed out")

    monkeypatch.setattr("protforge.web.api.fetch_alphafold_structure", raise_network_error)
    r_502 = client.post(
        "/api/analyze",
        json={"source": "uniprot", "uniprot_id": "P62987", "model_mode": "blosum"},
    )
    assert r_502.status_code == 502
    assert "AlphaFold DB" in r_502.json()["detail"]

    r_empty = client.post(
        "/api/analyze",
        json={"source": "uniprot", "uniprot_id": "   ", "model_mode": "blosum"},
    )
    assert r_empty.status_code == 400
    assert "detail" in r_empty.json()

    def raise_invalid_id(uniprot_id: str, cache_dir: object = None) -> object:
        raise ValueError(f"Invalid UniProt ID '{uniprot_id}'.")

    monkeypatch.setattr("protforge.web.api.fetch_alphafold_structure", raise_invalid_id)
    r_bad_id = client.post(
        "/api/analyze",
        json={"source": "uniprot", "uniprot_id": "../bad", "model_mode": "blosum"},
    )
    assert r_bad_id.status_code == 400
    assert "Invalid UniProt ID" in r_bad_id.json()["detail"]

    r_bad_pdb = client.post(
        "/api/analyze",
        json={"source": "pdb_text", "pdb_text": "NOT A PDB", "model_mode": "blosum"},
    )
    assert r_bad_pdb.status_code == 400
    assert "Invalid PDB structure" in r_bad_pdb.json()["detail"]
