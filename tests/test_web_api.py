"""Integration tests for ProtForge Studio FastAPI backend."""

from __future__ import annotations

from fastapi.testclient import TestClient

from protforge.web.api import create_app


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
