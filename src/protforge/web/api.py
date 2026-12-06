"""FastAPI backend powering ProtForge Studio (3D Neural Pulse & Liquid-Glass Workbench)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from protforge.config import STANDARD_AAS, configure_local_hf_cache
from protforge.design.mbo import ConservativeMBODesigner
from protforge.design.nsga2 import ParetoDesigner
from protforge.graph import ProteinGraph, build_protein_graph
from protforge.io.sequence import apply_mutations, parse_mutation_string
from protforge.io.structure import ProteinStructure, fetch_alphafold_structure, load_structure
from protforge.models.epistasis import EpistasisModel
from protforge.models.fusion import GeoPLMFusion
from protforge.models.geometry import compute_developability
from protforge.models.plm import AA_TO_IDX, BLOSUMFallbackScorer, ESM2Scorer, PLMScorerProtocol
from protforge.nn.explain import extract_3d_attention_edges
from protforge.nn.geoepinet import GeoEpiEnsemble
from protforge.training.dataset import ProteinAssaySample, encode_variants

REPO_ROOT = Path(__file__).resolve().parents[3]
CHECKPOINT_PATH = REPO_ROOT / "checkpoints" / "geoepinet_v2_esm150m.pt"
STATIC_DIR = Path(__file__).resolve().parent / "static"
BENCHMARK_DATA_DIR = REPO_ROOT / "benchmarks" / "data"
BENCHMARK_DATA12_DIR = REPO_ROOT / "benchmarks" / "data12"
RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"


@dataclass
class CachedProteinContext:
    context_key: str
    structure: ProteinStructure
    graph: ProteinGraph
    plm_emb: np.ndarray
    plm_llr: np.ndarray
    wt_aa_idx: np.ndarray
    fusion: GeoPLMFusion
    assay_sample: ProteinAssaySample
    engine_label: str
    ensemble_loaded: bool
    site_scores: np.ndarray  # (L, 20)
    site_stds: np.ndarray  # (L, 20)
    residue_attention: np.ndarray  # (L,)
    attention_edges: list[dict[str, object]]


class AnalyzeRequest(BaseModel):
    source: Literal["builtin", "uniprot", "pdb_text"] = "builtin"
    protein_id: str = "gb1"
    uniprot_id: str = "P62987"
    pdb_text: str | None = None
    model_mode: Literal["auto", "geoepinet", "blosum"] = "auto"


class PredictRequest(BaseModel):
    context_key: str
    mutation: str
    lcb_lambda: float = Field(default=1.0, ge=0.0, le=5.0)


class MBORequest(BaseModel):
    context_key: str
    mode: Literal["lcb_nsga2", "naive_nsga2", "lcb_gibbs_mcmc"] = "lcb_nsga2"
    lcb_lambda: float = Field(default=1.0, ge=0.0, le=5.0)
    max_mutations: int = Field(default=3, ge=1, le=5)
    protected_positions: list[int] = Field(default_factory=list)
    population_size: int = Field(default=40, ge=16, le=100)
    generations: int = Field(default=16, ge=5, le=40)


class _EngineState:
    def __init__(self) -> None:
        self.cache_root = configure_local_hf_cache()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.ensemble: GeoEpiEnsemble | None = None
        self.ensemble_meta: dict[str, object] = {}
        self.esm_scorer: ESM2Scorer | None = None
        self.contexts: dict[str, CachedProteinContext] = {}

    def ensure_ensemble(self) -> GeoEpiEnsemble | None:
        if self.ensemble is None and CHECKPOINT_PATH.exists():
            try:
                self.ensemble, self.ensemble_meta = GeoEpiEnsemble.load_checkpoint(
                    CHECKPOINT_PATH, device=self.device
                )
            except Exception:
                self.ensemble = None
        return self.ensemble

    def get_scorer(self, model_mode: str) -> tuple[PLMScorerProtocol, str]:
        if model_mode == "blosum":
            return BLOSUMFallbackScorer(), "BLOSUM62 + 3D Biophysics (Offline)"
        ens = self.ensure_ensemble()
        if ens is not None or model_mode == "geoepinet":
            if self.esm_scorer is None:
                self.esm_scorer = ESM2Scorer(
                    model_name="esm2_150m",
                    strategy="masked-marginal",
                    cache_dir=self.cache_root,
                )
            label = "GeoEpiNet v2 + ESM-2 150M" if ens is not None else "GeoPLM-Fusion + ESM-2 150M"
            return self.esm_scorer, label
        return BLOSUMFallbackScorer(), "GeoPLM-Fusion (Offline BLOSUM62)"


def _discover_builtin_proteins() -> list[dict[str, object]]:
    catalog: list[dict[str, object]] = []
    preferred = [
        ("gb1", "GB1 · 1PGA (56 aa)", BENCHMARK_DATA_DIR / "1pga_gb1.pdb", [25, 27, 31, 43]),
        ("ubq", "Ubiquitin · 1UBQ (76 aa)", BENCHMARK_DATA_DIR / "1ubq_ubq.pdb", [8, 44, 48, 63]),
        ("tem1", "TEM-1 · 1BTL (263 aa)", BENCHMARK_DATA_DIR / "1btl_tem1.pdb", [45, 48, 105, 141]),
    ]
    seen_ids: set[str] = set()
    for pid, label, path, sites in preferred:
        if path.exists():
            catalog.append({"id": pid, "label": label, "path": str(path), "suggested_protected": sites})
            seen_ids.add(pid)
    if BENCHMARK_DATA12_DIR.exists():
        for p in sorted(BENCHMARK_DATA12_DIR.glob("*.pdb")):
            pid = p.stem
            if pid not in seen_ids:
                catalog.append({"id": pid, "label": pid.upper(), "path": str(p), "suggested_protected": []})
    return catalog


def _analyze_structure(state: _EngineState, req: AnalyzeRequest) -> CachedProteinContext:
    norm_uniprot = req.uniprot_id.strip().upper()
    cache_key = f"{req.source}|{req.protein_id}|{norm_uniprot}|{req.model_mode}|{hash(req.pdb_text or '')}"
    if cache_key in state.contexts:
        return state.contexts[cache_key]

    if req.source == "builtin":
        catalog = {str(x["id"]): str(x["path"]) for x in _discover_builtin_proteins()}
        if req.protein_id not in catalog:
            # Fall back to first available builtin PDB
            if not catalog:
                raise HTTPException(status_code=404, detail="No built-in PDB structures found.")
            pdb_path = Path(next(iter(catalog.values())))
        else:
            pdb_path = Path(catalog[req.protein_id])
        structure = load_structure(pdb_path, name=req.protein_id.upper())
    elif req.source == "uniprot":
        if not norm_uniprot:
            raise HTTPException(status_code=400, detail="UniProt ID cannot be empty.")
        try:
            pdb_path = fetch_alphafold_structure(norm_uniprot, cache_dir=state.cache_root)
            structure = load_structure(pdb_path, name=norm_uniprot)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except StopIteration as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Failed to parse structure for '{norm_uniprot}': no model found.",
            ) from exc
        except RuntimeError as exc:
            msg = str(exc)
            status = 404 if ("HTTP 404" in msg or "No PDB model" in msg) else 502
            raise HTTPException(status_code=status, detail=msg) from exc
    else:
        if not req.pdb_text or not req.pdb_text.strip():
            raise HTTPException(status_code=400, detail="Empty PDB text provided.")
        try:
            structure = load_structure(req.pdb_text, name="Uploaded PDB")
        except (ValueError, StopIteration) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid PDB structure: {exc}") from exc

    scorer, engine_label = state.get_scorer(req.model_mode)
    graph = build_protein_graph(structure, k_neighbors=16)
    plm_llr = scorer.score_landscape(structure.sequence).astype(np.float32)
    plm_emb = scorer.get_residue_embeddings(structure.sequence).astype(np.float32)
    wt_aa_idx = np.array([AA_TO_IDX[aa] for aa in structure.sequence], dtype=np.int64)
    fusion = GeoPLMFusion(structure, scorer)

    # Evaluate full 19L saturation scan
    seq = structure.sequence
    L = structure.length
    all_muts = [
        f"{seq[i]}{i + 1}{aa}"
        for i in range(L)
        for aa in STANDARD_AAS
        if aa != seq[i]
    ]
    vp, vw, vm, mk, pe = encode_variants(graph, all_muts)
    assay_sample = ProteinAssaySample(
        name=structure.name,
        structure=structure,
        graph=graph,
        plm_emb=plm_emb,
        plm_llr=plm_llr,
        wt_aa_idx=wt_aa_idx,
        mutations=all_muts,
        fitness=np.zeros(len(all_muts), dtype=np.float32),
        num_mutations=np.ones(len(all_muts), dtype=np.int64),
        var_pos_idx=vp,
        var_wt_idx=vw,
        var_mut_idx=vm,
        var_mask=mk,
        pair_edge_feat=pe,
    )

    site_scores = np.zeros((L, 20), dtype=np.float32)
    site_stds = np.zeros((L, 20), dtype=np.float32)

    ens = state.ensure_ensemble()
    if ens is not None and req.model_mode != "blosum" and plm_emb.shape[1] == ens.config.plm_dim:
        out = ens.predict_batch(
            graph, plm_emb, plm_llr, wt_aa_idx, vp, vw, vm, mk, pe
        )
        means = np.asarray(out["mean"], dtype=np.float32)
        stds = np.asarray(out["total_std"], dtype=np.float32)
        idx_c = 0
        for i in range(L):
            for j, aa in enumerate(STANDARD_AAS):
                if aa == seq[i]:
                    continue
                site_scores[i, j] = means[idx_c]
                site_stds[i, j] = stds[idx_c]
                idx_c += 1
        res_attn, top_edges = extract_3d_attention_edges(graph, out["attention_maps"], top_k_edges=64)  # type: ignore[arg-type]
        ens_loaded = True
    else:
        site_scores = fusion.fused_matrix.astype(np.float32)
        site_stds = np.full_like(site_scores, 0.25)
        # Fallback spatial importance from contact density & burial
        res_attn = np.array(
            [0.5 * r.burial + 0.5 * min(structure.contact_counts[r.index] / 12.0, 1.0) for r in structure.residues],
            dtype=np.float32,
        )
        # Top short-range 3D contact edges
        pairs: list[tuple[int, int, float]] = []
        for i in range(L):
            for j in range(i + 3, L):
                d = float(structure.cb_distance_matrix[i, j])
                if d <= 8.0:
                    pairs.append((i + 1, j + 1, float(np.exp(-((d - 4.5) ** 2) / 18.0))))
        pairs.sort(key=lambda x: x[2], reverse=True)
        top_edges = [
            {
                "pos_a": a,
                "pos_b": b,
                "weight": w,
                "ca_distance": float(graph.ca_dist_matrix[a - 1, b - 1]),
                "cb_distance": float(graph.cb_dist_matrix[a - 1, b - 1]),
                "seq_sep": abs(b - a),
            }
            for a, b, w in pairs[:64]
        ]
        ens_loaded = False

    ctx = CachedProteinContext(
        context_key=cache_key,
        structure=structure,
        graph=graph,
        plm_emb=plm_emb,
        plm_llr=plm_llr,
        wt_aa_idx=wt_aa_idx,
        fusion=fusion,
        assay_sample=assay_sample,
        engine_label=engine_label,
        ensemble_loaded=ens_loaded,
        site_scores=site_scores,
        site_stds=site_stds,
        residue_attention=res_attn,
        attention_edges=top_edges,
    )
    if len(state.contexts) > 8:
        state.contexts.clear()
    state.contexts[cache_key] = ctx
    return ctx


def create_app() -> FastAPI:
    api = FastAPI(title="ProtForge Studio API", version="2.0.0")
    api.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    state = _EngineState()

    @api.get("/api/health")
    def health() -> dict[str, object]:
        ens = state.ensure_ensemble()
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        return {
            "status": "ok",
            "version": "2.0.0",
            "device": state.device,
            "gpu_name": gpu_name,
            "checkpoint_loaded": ens is not None,
            "checkpoint_path": str(CHECKPOINT_PATH.name) if ens is not None else None,
        }

    @api.get("/api/proteins")
    def list_proteins() -> dict[str, object]:
        items = _discover_builtin_proteins()
        return {"proteins": [{k: v for k, v in item.items() if k != "path"} for item in items]}

    @api.post("/api/analyze")
    def analyze(req: AnalyzeRequest) -> dict[str, object]:
        t0 = time.perf_counter()
        ctx = _analyze_structure(state, req)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        s = ctx.structure
        L = s.length
        # Center coordinates at centroid for clean Three.js camera framing
        ca_all = np.vstack([r.ca_coord for r in s.residues])
        centroid = ca_all.mean(axis=0)

        residues_out: list[dict[str, object]] = []
        for r in s.residues:
            wt_idx = AA_TO_IDX[r.aa]
            mask = np.ones(20, dtype=bool)
            mask[wt_idx] = False
            row_scores = ctx.site_scores[r.index]
            mean_score = float(row_scores[mask].mean())
            best_j = int(np.where(mask, row_scores, -1e9).argmax())
            ca_c = (r.ca_coord - centroid).round(3).tolist()
            cb_c = (r.cb_coord - centroid).round(3).tolist()
            residues_out.append(
                {
                    "pos": r.pos,
                    "resseq": r.resseq,
                    "aa": r.aa,
                    "ca": ca_c,
                    "cb": cb_c,
                    "rsa": round(float(r.rsa), 3),
                    "burial": round(float(r.burial), 3),
                    "ss": r.secondary_structure,
                    "contacts": int(s.contact_counts[r.index]),
                    "mean_score": round(mean_score, 4),
                    "sensitivity": round(float(-mean_score), 4),
                    "attention": round(float(ctx.residue_attention[r.index]), 4),
                    "best_mut": f"{r.aa}{r.pos}{STANDARD_AAS[best_j]}",
                    "best_score": round(float(row_scores[best_j]), 4),
                }
            )

        # Build deduplicated k-NN mesh edges (up to 6 nearest neighbors per residue for crisp Three.js visual)
        knn_seen: set[tuple[int, int]] = set()
        knn_edges: list[dict[str, object]] = []
        for i in range(L):
            for k_pos in range(min(6, ctx.graph.k_neighbors)):
                if not ctx.graph.edge_mask[i, k_pos]:
                    continue
                j = int(ctx.graph.knn_idx[i, k_pos])
                a, b = (i + 1, j + 1) if i < j else (j + 1, i + 1)
                if (a, b) not in knn_seen:
                    knn_seen.add((a, b))
                    knn_edges.append(
                        {
                            "pos_a": a,
                            "pos_b": b,
                            "dist": round(float(ctx.graph.ca_dist_matrix[a - 1, b - 1]), 2),
                        }
                    )

        return {
            "context_key": ctx.context_key,
            "latency_ms": round(elapsed_ms, 2),
            "protein": {
                "name": s.name,
                "chain_id": s.chain_id,
                "length": L,
                "sequence": s.sequence,
                "engine": ctx.engine_label,
                "ensemble_active": ctx.ensemble_loaded,
                "device": state.device,
            },
            "residues": residues_out,
            "knn_edges": knn_edges,
            "attention_edges": ctx.attention_edges,
            "heatmap": {
                "aa_order": list(STANDARD_AAS),
                "scores": np.round(ctx.site_scores, 3).tolist(),  # (L, 20)
                "stds": np.round(ctx.site_stds, 3).tolist(),
            },
        }

    @api.post("/api/predict")
    def predict(req: PredictRequest) -> dict[str, object]:
        if req.context_key not in state.contexts:
            raise HTTPException(status_code=404, detail="Protein context expired; please re-analyze structure.")
        ctx = state.contexts[req.context_key]
        try:
            muts = parse_mutation_string(req.mutation)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        seq = ctx.structure.sequence
        for m in muts:
            if m.pos < 1 or m.pos > len(seq) or seq[m.idx0] != m.wt:
                raise HTTPException(
                    status_code=400,
                    detail=f"Mutation {m.code} invalid for {ctx.structure.name} (WT at {m.pos} is {seq[m.idx0] if 1 <= m.pos <= len(seq) else '?'}).",
                )

        # Evaluate physical 5-factor breakdown & developability
        phys_pred = ctx.fusion.predict_one(muts, include_developability=True)
        mut_seq = apply_mutations(seq, muts)
        dev = phys_pred.developability or compute_developability(mut_seq)

        ens = state.ensure_ensemble()
        if ens is not None and ctx.ensemble_loaded and muts:
            vp, vw, vm, mk, pe = encode_variants(ctx.graph, [muts])
            out = ens.predict_batch(
                ctx.graph,
                ctx.plm_emb,
                ctx.plm_llr,
                ctx.wt_aa_idx,
                vp,
                vw,
                vm,
                mk,
                pe,
            )
            pred_mean = float(out["mean"][0])  # type: ignore[index]
            pred_std = float(out["total_std"][0])  # type: ignore[index]
            epi_std = float(out["epistemic_std"][0])  # type: ignore[index]
            main_eff = float(out["main_effect"][0])  # type: ignore[index]
            epi_eff = float(out["epistasis_effect"][0])  # type: ignore[index]
        else:
            pred_mean = float(phys_pred.total_score)
            pred_std = 0.22 * max(1, len(muts))
            epi_std = 0.14 * max(1, len(muts))
            main_eff = float(phys_pred.total_score - ctx.fusion.epistasis_weight * phys_pred.epistasis_score)
            epi_eff = float(ctx.fusion.epistasis_weight * phys_pred.epistasis_score)

        # Pairwise spatial coupling info
        epi_model = EpistasisModel(ctx.structure)
        _, epi_pairs = epi_model.score_mutations(muts)
        pairs_out = [
            {
                "mut_a": p.mut_a,
                "mut_b": p.mut_b,
                "pos_a": int(parse_mutation_string(p.mut_a)[0].pos),
                "pos_b": int(parse_mutation_string(p.mut_b)[0].pos),
                "distance_angstrom": round(float(p.distance_angstrom), 2),
                "coupling": round(float(p.total_coupling), 4),
                "electrostatic": round(float(p.electrostatic_coupling), 4),
                "steric": round(float(p.steric_coupling), 4),
                "mechanism": p.mechanism,
            }
            for p in epi_pairs
        ]

        return {
            "mutation": phys_pred.mutation_str,
            "positions": [m.pos for m in muts],
            "pred_mean": round(pred_mean, 4),
            "pred_std": round(pred_std, 4),
            "epistemic_std": round(epi_std, 4),
            "lcb_score": round(pred_mean - req.lcb_lambda * pred_std, 4),
            "main_effect": round(main_eff, 4),
            "epistasis_effect": round(epi_eff, 4),
            "attribution": {k: round(float(v), 4) for k, v in phys_pred.attribution.items()},
            "epistasis_pairs": pairs_out,
            "developability": {k: round(float(v), 4) for k, v in dev.items()},
        }

    @api.post("/api/design/mbo")
    def design_mbo(req: MBORequest) -> dict[str, object]:
        if req.context_key not in state.contexts:
            raise HTTPException(status_code=404, detail="Protein context expired; please re-analyze structure.")
        ctx = state.contexts[req.context_key]
        t0 = time.perf_counter()

        ens = state.ensure_ensemble()
        if ens is not None and ctx.ensemble_loaded:
            designer = ConservativeMBODesigner(
                ctx.assay_sample,
                ens,
                lcb_lambda=req.lcb_lambda,
                protected_positions=req.protected_positions,
                max_mutations=req.max_mutations,
            )
            res = designer.run(
                mode=req.mode,
                population_size=req.population_size,
                generations=req.generations,
            )
            frontier = [c.to_dict() for c in res.pareto_frontier[:25]]
            trajectories = res.trajectory_frames
        else:
            # Offline fallback using ParetoDesigner + synthetic trajectory snapshots
            p_des = ParetoDesigner(
                ctx.fusion,
                protected_positions=req.protected_positions,
                max_mutations=req.max_mutations,
            )
            p_res = p_des.run(population_size=req.population_size, generations=req.generations)
            frontier = [
                {
                    "mutation": c.mutation_str,
                    "num_mutations": len(c.mutations),
                    "pred_mean": round(c.total_fused_score, 4),
                    "pred_std": round(0.22 * len(c.mutations), 4),
                    "lcb_score": round(c.total_fused_score - req.lcb_lambda * 0.22 * len(c.mutations), 4),
                    "epistasis_effect": round(c.epistasis_score, 4),
                    "delta_developability": round(c.objectives.developability, 4),
                    "pareto_rank": c.pareto_rank,
                }
                for c in p_res.pareto_frontier[:25]
            ]
            trajectories = [
                {
                    "generation": int(row["generation"]),
                    "points": [
                        {
                            "mutation": c["mutation"],
                            "x": round(float(c["pred_mean"]) * (0.6 + 0.4 * row["generation"] / req.generations), 4),
                            "y": round(float(c["delta_developability"]), 4),
                            "std": c["pred_std"],
                            "lcb": c["lcb_score"],
                            "rank": c["pareto_rank"],
                            "k": c["num_mutations"],
                        }
                        for c in frontier[:20]
                    ],
                }
                for _, row in p_res.history.iterrows()
            ]

        return {
            "mode": req.mode,
            "lcb_lambda": req.lcb_lambda,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "pareto_frontier": frontier,
            "trajectory_frames": trajectories,
        }

    @api.get("/api/benchmarks")
    def get_benchmarks() -> dict[str, object]:
        payload: dict[str, object] = {}
        files = {
            "lopo_summary": RESULTS_DIR / "lopo_summary.csv",
            "lopo_12proteins": RESULTS_DIR / "lopo_12proteins.csv",
            "epistasis_extrapolation": RESULTS_DIR / "epistasis_extrapolation.csv",
            "mbo_oracle": RESULTS_DIR / "mbo_oracle_results.csv",
            "attention_enrichment": RESULTS_DIR / "attention_enrichment.csv",
        }
        for key, path in files.items():
            if path.exists():
                df = pd.read_csv(path)
                payload[key] = df.astype(object).where(pd.notna(df), "").to_dict(orient="records")
            else:
                payload[key] = []
        return payload

    if STATIC_DIR.exists() and (STATIC_DIR / "index.html").exists():
        api.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")

    return api


app = create_app()
