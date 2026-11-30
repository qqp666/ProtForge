"""Interactive 3D Streamlit Workbench for ProtForge."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

from protforge.design.nsga2 import ParetoDesigner
from protforge.io.sequence import parse_mutation_string
from protforge.io.structure import ProteinStructure, fetch_alphafold_structure, load_structure
from protforge.models.active_learning import ActiveLearningEngine, simulate_active_learning
from protforge.models.fusion import GeoPLMFusion
from protforge.models.plm import BLOSUMFallbackScorer, ESM2Scorer
from protforge.viz.plots import (
    plot_attribution_plotly,
    plot_mutation_heatmap_plotly,
    plot_pareto_frontier_plotly,
    render_3dmol_html,
)

st.set_page_config(
    page_title="ProtForge — 3D Protein Engineering Workbench",
    page_icon="🧬",
    layout="wide",
)

DEMO_DIR = Path(__file__).resolve().parents[1] / "benchmarks" / "data"


@st.cache_resource(show_spinner="Loading Protein Structure...")
def cached_load_structure(
    mode: str,
    uniprot_id: str,
    uploaded_text: str | None,
    uploaded_name: str,
) -> ProteinStructure:
    if mode == "Built-in Demo (GB1 1PGA)":
        demo_pdb = DEMO_DIR / "1pga_gb1.pdb"
        if demo_pdb.exists():
            return load_structure(demo_pdb, name="GB1 (1PGA)")
        # Auto-fetch GB1 from RCSB or AlphaFold if local file missing
        path = fetch_alphafold_structure("P06654")
        return load_structure(path, name="Protein G (P06654)")
    if mode == "AlphaFold DB (UniProt ID)":
        path = fetch_alphafold_structure(uniprot_id)
        return load_structure(path, name=uniprot_id.upper())
    assert uploaded_text is not None
    return load_structure(uploaded_text, name=uploaded_name)


@st.cache_resource(show_spinner="Running ESM-2 & GeoPLM-Fusion Calibration...")
def cached_build_fusion(
    pdb_text: str,
    struct_name: str,
    model_choice: str,
    strategy: str,
    plm_weight: float,
    struct_weight: float,
    epistasis_weight: float,
) -> GeoPLMFusion:
    struct = load_structure(pdb_text, name=struct_name)
    if model_choice == "blosum62 (Instant Offline)":
        scorer = BLOSUMFallbackScorer()
    else:
        alias = model_choice.split()[0]
        scorer = ESM2Scorer(model_name=alias, strategy=strategy)  # type: ignore[arg-type]
    return GeoPLMFusion(
        struct,
        scorer,
        plm_weight=plm_weight,
        struct_weight=struct_weight,
        epistasis_weight=epistasis_weight,
    )


def main() -> None:
    st.title("🧬 ProtForge: Structure-Aware Protein Engineering Workbench")
    st.caption(
        "GeoPLM-Fusion (ESM-2 + 3D Microenvironment) · 3D Spatial Epistasis · "
        "Multi-Objective NSGA-II Pareto Design · Few-Shot Active Learning"
    )

    # Sidebar Controls
    with st.sidebar:
        st.header("1. Target Protein Input")
        input_mode = st.radio(
            "Structure Source",
            ["Built-in Demo (GB1 1PGA)", "AlphaFold DB (UniProt ID)", "Upload PDB / mmCIF"],
        )
        uniprot_id = "P0CG48"
        uploaded_text = None
        uploaded_name = "uploaded.pdb"
        if input_mode == "AlphaFold DB (UniProt ID)":
            uniprot_id = st.text_input("UniProt Accession", value="P62988", help="e.g. P62988 (Ubiquitin), P04637 (p53)")
        elif input_mode == "Upload PDB / mmCIF":
            up = st.file_uploader("Upload .pdb or .cif file", type=["pdb", "cif", "mmcif", "ent"])
            if up is not None:
                uploaded_text = up.read().decode("utf-8", errors="ignore")
                uploaded_name = up.name
            else:
                st.info("Upload a PDB/mmCIF file or switch to Built-in Demo.")
                st.stop()

        st.header("2. Model & Fusion Config")
        model_choice = st.selectbox(
            "Evolutionary Backbone",
            [
                "esm2_35m (Recommended, GPU/CPU)",
                "esm2_8m (Fast CPU)",
                "esm2_150m (High Accuracy, GPU)",
                "blosum62 (Instant Offline)",
            ],
        )
        strategy = st.selectbox("PLM Scoring Mode", ["masked-marginal", "wt-marginal"])
        plm_w = st.slider("PLM Weight (Evolution)", 0.0, 1.0, 0.72, 0.02)
        struct_w = round(1.0 - plm_w, 2)
        st.caption(f"3D Structure Weight: **{struct_w:.2f}**")
        epi_w = st.slider("3D Epistasis Coupling Weight", 0.0, 1.0, 0.35, 0.05)

    try:
        structure = cached_load_structure(input_mode, uniprot_id, uploaded_text, uploaded_name)
        fusion = cached_build_fusion(
            structure.pdb_text,
            structure.name,
            model_choice,
            strategy,
            plm_w,
            struct_w,
            epi_w,
        )
    except Exception as exc:
        st.error(f"Failed to load structure or run model: {exc}")
        st.stop()

    # Summary KPI strip
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Protein", structure.name)
    c2.metric("Length (aa)", structure.length)
    c3.metric("Chain", structure.chain_id)
    buried_pct = float(np.mean([r.burial > 0.75 for r in structure.residues]) * 100.0)
    c4.metric("Buried Core Residues", f"{buried_pct:.1f}%")

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🔬 3D Structure & Landscape",
            "🧭 Mutation Diagnostics & Epistasis",
            "🎯 Pareto Rational Designer (NSGA-II)",
            "🧪 Few-Shot Active Learning Lab",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: 3D Structure & Full Mutational Landscape
    # ------------------------------------------------------------------
    with tab1:
        site_df = fusion.site_sensitivity_profile()
        col_left, col_right = st.columns([1.15, 1.0])
        with col_left:
            st.subheader("Interactive 3D Mutational Sensitivity Map")
            st.caption("Red = tolerant/mutable sites · Blue = highly conserved/sensitive structural hotspots")
            colored_pdb = structure.pdb_with_bfactor(site_df["mean_fused_score"].to_numpy())
            html_3d = render_3dmol_html(colored_pdb, color_by_bfactor=True, width=640, height=440)
            components.html(html_3d, height=455)

        with col_right:
            st.subheader("Per-Residue Sensitivity & Structural Profile")
            st.dataframe(
                site_df[
                    ["pos", "wt", "secondary_structure", "rsa", "contacts", "sensitivity", "best_mut", "best_score"]
                ].style.format({"rsa": "{:.2f}", "sensitivity": "{:.3f}", "best_score": "{:+.3f}"}),
                height=390,
                use_container_width=True,
            )
            st.download_button(
                "Download Full Saturation Scan CSV",
                data=fusion.scan_single_mutations().to_csv(index=False).encode("utf-8"),
                file_name=f"{structure.name}_saturation_scan.csv",
                mime="text/csv",
            )

        st.divider()
        st.subheader("20 × L Saturation Mutagenesis Heatmap")
        h_col1, h_col2 = st.columns([1, 2])
        score_mode = h_col1.radio("Score Layer", ["fused", "plm", "structure"], horizontal=True)
        win_range = h_col2.slider(
            "Residue Window",
            1,
            structure.length,
            (1, min(structure.length, 80)),
        )
        fig_hm = plot_mutation_heatmap_plotly(
            fusion, start_pos=win_range[0], end_pos=win_range[1], score_type=score_mode
        )
        st.plotly_chart(fig_hm, use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 2: Mutation Diagnostics & 3D Epistasis
    # ------------------------------------------------------------------
    with tab2:
        st.subheader("Single & Combinatorial Mutation Diagnostics")
        # Build a valid default double mutation for the loaded protein
        p1 = min(10, structure.length)
        p2 = min(20, structure.length)
        wt1 = structure.sequence[p1 - 1]
        wt2 = structure.sequence[p2 - 1]
        alt1 = "A" if wt1 != "A" else "V"
        alt2 = "K" if wt2 != "K" else "E"
        default_mut = f"{wt1}{p1}{alt1}:{wt2}{p2}{alt2}" if p1 != p2 else f"{wt1}{p1}{alt1}"

        mut_input = st.text_input(
            "Enter Mutation (Single e.g. A10V or Multi-point e.g. V39A:D40K)",
            value=default_mut,
        )
        try:
            muts = parse_mutation_string(mut_input)
            pred = fusion.predict_one(muts, include_developability=True)
        except Exception as exc:
            st.error(f"Invalid mutation for this protein: {exc}")
            pred = None

        if pred is not None:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total GeoPLM Score", f"{pred.total_score:+.3f}")
            m2.metric("Evolutionary (PLM Z)", f"{pred.plm_zscore:+.3f}")
            m3.metric("3D Structure Z", f"{pred.structure_zscore:+.3f}")
            m4.metric("3D Epistasis", f"{pred.epistasis_score:+.3f}")

            d_left, d_right = st.columns([1.05, 1.0])
            with d_left:
                st.plotly_chart(plot_attribution_plotly(pred), use_container_width=True)
                if pred.epistasis_pairs:
                    st.markdown("**Pairwise 3D Spatial Epistasis Breakdown**")
                    epi_df = pd.DataFrame(
                        [
                            {
                                "Pair": f"{ep.mut_a} ↔ {ep.mut_b}",
                                "Cβ Dist (Å)": round(ep.distance_angstrom, 2),
                                "Elec": round(ep.electrostatic_coupling, 3),
                                "Steric": round(ep.steric_coupling, 3),
                                "Hydro": round(ep.hydrophobic_coupling, 3),
                                "Total": round(ep.total_coupling, 3),
                                "Mechanism": ep.mechanism,
                            }
                            for ep in pred.epistasis_pairs
                        ]
                    )
                    st.dataframe(epi_df, use_container_width=True)
                if pred.developability:
                    st.markdown("**Mutant Developability Profile**")
                    dev_df = pd.DataFrame([pred.developability]).T.rename(columns={0: "Value"})
                    st.dataframe(dev_df.style.format("{:.3f}"), use_container_width=True)

            with d_right:
                st.markdown("**3D Local Microenvironment (Red = Mutated, Cyan = 8 Å Contact Shell)**")
                hl_resseqs = [structure.get_residue(m.pos).resseq for m in pred.mutations]
                nb_pos: set[int] = set()
                for m in pred.mutations:
                    for p, _ in structure.get_neighbors(m.pos, cutoff=8.0):
                        nb_pos.add(p)
                nb_resseqs = [
                    structure.get_residue(p).resseq
                    for p in nb_pos
                    if structure.get_residue(p).resseq not in hl_resseqs
                ]
                html_mut = render_3dmol_html(
                    structure.pdb_text,
                    highlight_resseqs=hl_resseqs,
                    neighbor_resseqs=nb_resseqs,
                    color_by_bfactor=False,
                    width=580,
                    height=440,
                )
                components.html(html_mut, height=455)

    # ------------------------------------------------------------------
    # TAB 3: Multi-Objective Pareto Rational Design (NSGA-II)
    # ------------------------------------------------------------------
    with tab3:
        st.subheader("NSGA-II Multi-Objective Combinatorial Design")
        st.markdown(
            "Simultaneously optimizes **Evolutionary Fitness**, **3D Structural Stability + Epistasis**, "
            "**Solubility / Developability**, and **Mutation Budget** while protecting functional sites."
        )
        p_col1, p_col2, p_col3, p_col4 = st.columns(4)
        max_muts = p_col1.slider("Max Mutations (k)", 1, 6, 3)
        pop_size = p_col2.slider("Population Size", 20, 120, 50, 10)
        n_gen = p_col3.slider("Generations", 10, 60, 25, 5)
        protect_str = p_col4.text_input("Protected Sites (1-based)", value="", help="e.g. 25,27,31")

        if st.button("🚀 Run Multi-Objective Pareto Optimization", type="primary"):
            protected = [int(x.strip()) for x in protect_str.split(",") if x.strip().isdigit()]
            with st.spinner("Running NSGA-II non-dominated sorting..."):
                designer = ParetoDesigner(
                    fusion,
                    protected_positions=protected,
                    max_mutations=max_muts,
                )
                res = designer.run(population_size=pop_size, generations=n_gen)
            st.session_state["pareto_result"] = res

        if "pareto_result" in st.session_state:
            res = st.session_state["pareto_result"]
            pf_df = res.to_dataframe(pareto_only=True)
            st.success(f"Discovered **{len(pf_df)}** Pareto-optimal variants on Front 0!")
            st.plotly_chart(plot_pareto_frontier_plotly(res), use_container_width=True)
            st.dataframe(
                pf_df.style.format(
                    {
                        "total_fused_score": "{:+.3f}",
                        "evolutionary_fitness": "{:+.3f}",
                        "structural_stability": "{:+.3f}",
                        "delta_developability": "{:+.3f}",
                        "epistasis_score": "{:+.3f}",
                        "solubility_index": "{:+.3f}",
                    }
                ),
                use_container_width=True,
            )
            st.download_button(
                "Download Pareto Frontier CSV",
                data=pf_df.to_csv(index=False).encode("utf-8"),
                file_name=f"{structure.name}_pareto_designs.csv",
                mime="text/csv",
            )

    # ------------------------------------------------------------------
    # TAB 4: Few-Shot Active Learning Lab
    # ------------------------------------------------------------------
    with tab4:
        st.subheader("Uncertainty-Guided Few-Shot Active Learning")
        st.markdown(
            "Upload a small wet-lab CSV (`mutation,fitness`) to train the **Bootstrap Ridge Ensemble** "
            "on joint GeoPLM features and recommend the next experimental batch via **UCB / EI**, "
            "or run a live closed-loop simulation on the built-in DMS benchmark."
        )
        al_mode = st.radio(
            "Lab Mode",
            ["Closed-Loop Active Learning Simulation (Demo DMS)", "Recommend Next Wet-Lab Batch (Upload CSV)"],
            horizontal=True,
        )

        if al_mode.startswith("Closed-Loop"):
            demo_dms = DEMO_DIR / "gb1_dms_sample.csv"
            if demo_dms.exists() and structure.length == 56:
                dms_df = pd.read_csv(demo_dms)
                st.info(f"Loaded built-in GB1 DMS dataset ({len(dms_df)} experimental variants).")
            else:
                st.info(
                    "Synthesizing a biophysical fitness oracle for the currently loaded structure "
                    "(switch to Built-in Demo GB1 1PGA to use real experimental DMS data)."
                )
                scan_df = fusion.scan_single_mutations().sample(
                    min(220, 19 * structure.length), random_state=42
                )
                rng = np.random.default_rng(42)
                dms_df = pd.DataFrame(
                    {
                        "mutation": scan_df["mutation"].tolist(),
                        "fitness": scan_df["total_score"].to_numpy() + rng.normal(0, 0.35, len(scan_df)),
                    }
                )

            sc1, sc2, sc3 = st.columns(3)
            al_rounds = sc1.slider("Rounds", 3, 10, 6)
            al_batch = sc2.slider("Batch Size / Round", 5, 20, 10)
            al_seeds = sc3.slider("Replicate Seeds", 2, 8, 3)

            if st.button("▶ Run Active Learning Simulation"):
                with st.spinner("Extracting joint GeoPLM features and simulating AL rounds..."):
                    X_all = fusion.extract_mutation_features(dms_df["mutation"].tolist())
                    y_all = dms_df["fitness"].to_numpy(dtype=float)
                    al_res = simulate_active_learning(
                        X_all,
                        y_all,
                        initial_size=12,
                        batch_size=al_batch,
                        n_rounds=al_rounds,
                        n_seeds=al_seeds,
                    )
                agg = (
                    al_res.groupby(["strategy", "n_labeled"])["top_recall"]
                    .mean()
                    .reset_index()
                )
                fig_al = px.line(
                    agg,
                    x="n_labeled",
                    y="top_recall",
                    color="strategy",
                    markers=True,
                    title="Active Learning Efficiency: Top-5% Variant Recall vs. Experimental Budget",
                    labels={"n_labeled": "Labeled Experimental Variants", "top_recall": "Top-5% Recall"},
                )
                st.plotly_chart(fig_al, use_container_width=True)
                st.dataframe(
                    al_res[al_res["round"] == al_rounds]
                    .groupby("strategy")[["top_recall", "best_fitness", "mean_top5_fitness"]]
                    .mean()
                    .style.format("{:.4f}"),
                    use_container_width=True,
                )
        else:
            up_csv = st.file_uploader("Upload Labeled CSV (columns: mutation, fitness)", type=["csv"])
            strat = st.selectbox("Acquisition Function", ["ucb", "ei", "greedy"])
            top_n = st.slider("Variants to Recommend", 5, 30, 10)
            if up_csv is not None:
                user_df = pd.read_csv(up_csv)
                if not {"mutation", "fitness"}.issubset(user_df.columns):
                    st.error("CSV must contain 'mutation' and 'fitness' columns.")
                elif st.button("✨ Fit & Recommend Next Batch"):
                    labeled_set = set(user_df["mutation"].astype(str))
                    all_singles = [
                        m for m in fusion.scan_single_mutations()["mutation"].tolist()
                        if m not in labeled_set
                    ]
                    engine = ActiveLearningEngine(fusion)
                    pred_al = engine.fit_and_recommend(
                        user_df["mutation"].astype(str).tolist(),
                        user_df["fitness"].to_numpy(dtype=float),
                        all_singles,
                        strategy=strat,  # type: ignore[arg-type]
                    )
                    st.dataframe(pred_al.top_k(top_n), use_container_width=True)


if __name__ == "__main__":
    main()
