import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  Activity,
  BarChart3,
  Cpu,
  Dna,
  GitBranch,
  Globe,
  Play,
  Sparkles,
  Upload,
  Zap,
} from "lucide-react";
import { ProteinCanvas3D } from "./components/ProteinCanvas3D";
import { ParetoTrajectoryPlot } from "./components/ParetoTrajectoryPlot";
import { SequenceWaveDock } from "./components/SequenceWaveDock";
import { COPY, type Lang } from "./i18n";
import type {
  AnalyzeResponse,
  BenchmarksResponse,
  MBOResponse,
  PredictResponse,
} from "./types";

type TabId = "graph" | "epistasis" | "mbo" | "bench";

export default function App() {
  const [lang, setLang] = useState<Lang>("en");
  const t = COPY[lang];

  const [tab, setTab] = useState<TabId>("graph");
  const [proteins, setProteins] = useState<
    Array<{ id: string; label: string; suggested_protected: number[] }>
  >([]);
  const [selectedProteinId, setSelectedProteinId] = useState("gb1");
  const [uniprotInput, setUniprotInput] = useState("P62987");

  const [analysis, setAnalysis] = useState<AnalyzeResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [selectedPos, setSelectedPos] = useState<number>(39);
  const [autoOrbit, setAutoOrbit] = useState(true);
  const [showPulses, setShowPulses] = useState(true);
  const [showKnnMesh, setShowKnnMesh] = useState(true);
  const [showCoreGlow, setShowCoreGlow] = useState(true);

  const [mutQuery, setMutQuery] = useState("V39A:D40N:V54A");
  const [prediction, setPrediction] = useState<PredictResponse | null>(null);

  const [lcbLambda, setLcbLambda] = useState(1.0);
  const [maxMuts, setMaxMuts] = useState(3);
  const [protectText, setProtectText] = useState("27,31,43");
  const [mboResult, setMboResult] = useState<MBOResponse | null>(null);
  const [mboLoading, setMboLoading] = useState(false);
  const [activeGenIdx, setActiveGenIdx] = useState(0);

  const [benchmarks, setBenchmarks] = useState<BenchmarksResponse | null>(null);
  const snapshotRef = useRef<() => void>(() => {});
  const fileInputRef = useRef<HTMLInputElement>(null);

  const analyzeTarget = useCallback(
    async (payload: Record<string, unknown>) => {
      setLoading(true);
      setErrorMsg(null);
      try {
        const res = await fetch("/api/analyze", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          throw new Error(err.detail || `HTTP ${res.status}`);
        }
        const data: AnalyzeResponse = await res.json();
        setAnalysis(data);
        const firstHot =
          data.residues.reduce(
            (best, r) => (r.attention > best.attention ? r : best),
            data.residues[0]
          )?.pos || 1;
        setSelectedPos(Math.min(firstHot, data.protein.length));

        // Build a valid default combinatorial probe for this protein
        const p1 = Math.min(10, data.protein.length);
        const p2 = Math.min(20, data.protein.length);
        const r1 = data.residues[p1 - 1];
        const r2 = data.residues[p2 - 1];
        if (r1 && r2 && p1 !== p2) {
          setMutQuery(`${r1.best_mut}:${r2.best_mut}`);
        } else if (r1) {
          setMutQuery(r1.best_mut);
        }
      } catch (err: any) {
        setErrorMsg(err.message || "Analysis failed");
      } finally {
        setLoading(false);
      }
    },
    []
  );

  useEffect(() => {
    fetch("/api/proteins")
      .then((r) => r.json())
      .then((d) => {
        if (d.proteins?.length) {
          setProteins(d.proteins);
          const first = d.proteins[0];
          setSelectedProteinId(first.id);
          if (first.suggested_protected?.length) {
            setProtectText(first.suggested_protected.join(","));
          }
        }
      })
      .catch(() => {});

    fetch("/api/benchmarks")
      .then((r) => r.json())
      .then((d) => setBenchmarks(d))
      .catch(() => {});

    analyzeTarget({ source: "builtin", protein_id: "gb1", model_mode: "auto" });
  }, [analyzeTarget]);

  const runPrediction = useCallback(
    async (mutStr?: string) => {
      if (!analysis) return;
      const targetMut = mutStr ?? mutQuery;
      setErrorMsg(null);
      try {
        const res = await fetch("/api/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            context_key: analysis.context_key,
            mutation: targetMut,
            lcb_lambda: lcbLambda,
          }),
        });
        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          throw new Error(err.detail || "Prediction failed");
        }
        const data: PredictResponse = await res.json();
        setPrediction(data);
        if (data.positions.length > 0) {
          setSelectedPos(data.positions[0]);
        }
      } catch (err: any) {
        setErrorMsg(err.message);
      }
    },
    [analysis, mutQuery, lcbLambda]
  );

  useEffect(() => {
    if (analysis && tab === "epistasis") {
      runPrediction();
    }
  }, [analysis, tab]);

  const runMBO = useCallback(async () => {
    if (!analysis) return;
    setMboLoading(true);
    setErrorMsg(null);
    const protList = protectText
      .split(",")
      .map((s) => parseInt(s.trim(), 10))
      .filter((n) => !Number.isNaN(n) && n >= 1);
    try {
      const res = await fetch("/api/design/mbo", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          context_key: analysis.context_key,
          mode: lcbLambda > 0 ? "lcb_nsga2" : "naive_nsga2",
          lcb_lambda: lcbLambda,
          max_mutations: maxMuts,
          protected_positions: protList,
          population_size: 40,
          generations: 16,
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || "MBO failed");
      }
      const data: MBOResponse = await res.json();
      setMboResult(data);
      setActiveGenIdx(0);
    } catch (err: any) {
      setErrorMsg(err.message);
    } finally {
      setMboLoading(false);
    }
  }, [analysis, lcbLambda, maxMuts, protectText]);

  // Animate MBO trajectory playback automatically when MBO finishes
  useEffect(() => {
    if (!mboResult || mboResult.trajectory_frames.length === 0) return;
    if (activeGenIdx >= mboResult.trajectory_frames.length - 1) return;
    const timer = setTimeout(() => {
      setActiveGenIdx((prev) => Math.min(prev + 1, mboResult.trajectory_frames.length - 1));
    }, 110);
    return () => clearTimeout(timer);
  }, [mboResult, activeGenIdx]);

  const selectedResidue = useMemo(() => {
    if (!analysis) return null;
    return analysis.residues.find((r) => r.pos === selectedPos) ?? analysis.residues[0] ?? null;
  }, [analysis, selectedPos]);

  const selectedRowScores = useMemo(() => {
    if (!analysis || !selectedResidue) return [];
    const row = analysis.heatmap.scores[selectedResidue.pos - 1] || [];
    return analysis.heatmap.aa_order.map((aa, j) => ({
      aa,
      score: row[j] ?? 0,
      isWt: aa === selectedResidue.aa,
    }));
  }, [analysis, selectedResidue]);

  const handleUploadPDB = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === "string") {
        analyzeTarget({ source: "pdb_text", pdb_text: reader.result, model_mode: "auto" });
      }
    };
    reader.readAsText(file);
  };

  return (
    <div className="spatial-canvas-bg relative h-screen w-screen overflow-hidden font-sans text-slate-100">
      {/* FULL-BLEED 3D NEURAL PULSE MOLECULAR VIEWPORT */}
      <div className="absolute inset-0 z-0">
        {analysis && (
          <ProteinCanvas3D
            residues={analysis.residues}
            knnEdges={analysis.knn_edges}
            attentionEdges={analysis.attention_edges}
            selectedPos={selectedPos}
            highlightPositions={prediction?.positions ?? []}
            onSelectResidue={(pos) => {
              setSelectedPos(pos);
            }}
            autoOrbit={autoOrbit}
            showPulses={showPulses}
            showKnnMesh={showKnnMesh}
            showCoreGlow={showCoreGlow}
            onRegisterSnapshot={(fn) => {
              snapshotRef.current = fn;
            }}
          />
        )}
      </div>

      {/* FLOATING LIQUID-GLASS OVERLAYS */}
      <div className="pointer-events-none relative z-10 flex h-full w-full flex-col justify-between p-4">
        {/* TOP FLOATING PILL NAVIGATION & TELEMETRY */}
        <header className="flex flex-wrap items-center justify-between gap-3">
          <div className="liquid-glass pointer-events-auto flex items-center gap-3 rounded-full px-4 py-2">
            <div className="flex items-center gap-2">
              <div className="flex h-7 w-7 items-center justify-center rounded-full bg-gradient-to-br from-emerald-400 to-violet-500 shadow-[0_0_16px_rgba(16,185,129,0.5)]">
                <Dna className="h-4 w-4 text-slate-950" />
              </div>
              <div>
                <div className="text-xs font-bold tracking-wider text-white">{t.brand}</div>
                <div className="text-[10px] text-cyan-300/80">{t.subtitle}</div>
              </div>
            </div>

            <div className="h-5 w-px bg-white/15" />

            {/* Target Selector */}
            <select
              value={selectedProteinId}
              onChange={(e) => {
                const pid = e.target.value;
                setSelectedProteinId(pid);
                const found = proteins.find((p) => p.id === pid);
                if (found?.suggested_protected) {
                  setProtectText(found.suggested_protected.join(","));
                }
                analyzeTarget({ source: "builtin", protein_id: pid, model_mode: "auto" });
              }}
              className="rounded-full border border-white/15 bg-slate-900/70 px-3 py-1 text-xs text-slate-100 focus:border-cyan-400 focus:outline-none"
            >
              {(proteins.length ? proteins : [{ id: "gb1", label: "GB1 · 1PGA (56 aa)" }]).map(
                (p) => (
                  <option key={p.id} value={p.id}>
                    {p.label}
                  </option>
                )
              )}
            </select>

            {/* AlphaFold UniProt Quick Fetch */}
            <div className="hidden items-center gap-1 rounded-full border border-white/10 bg-slate-900/60 pl-2.5 pr-1 py-0.5 md:flex">
              <input
                value={uniprotInput}
                onChange={(e) => setUniprotInput(e.target.value.toUpperCase())}
                placeholder="P62987"
                className="w-16 bg-transparent font-mono text-[11px] text-cyan-200 focus:outline-none"
              />
              <button
                type="button"
                onClick={() =>
                  analyzeTarget({ source: "uniprot", uniprot_id: uniprotInput.trim(), model_mode: "auto" })
                }
                className="rounded-full bg-white/10 px-2 py-0.5 text-[10px] text-slate-200 hover:bg-cyan-500/30"
              >
                {t.fetchUniprot}
              </button>
            </div>

            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="flex items-center gap-1 rounded-full border border-white/15 bg-white/5 px-2.5 py-1 text-[11px] text-slate-200 hover:bg-white/15"
            >
              <Upload className="h-3 w-3" />
              <span className="hidden sm:inline">{t.uploadPdb}</span>
            </button>
            <input
              ref={fileInputRef}
              type="file"
              accept=".pdb,.cif,.ent"
              onChange={handleUploadPDB}
              className="hidden"
            />
          </div>

          {/* Center Navigation Tabs */}
          <nav className="liquid-glass pointer-events-auto flex items-center gap-1 rounded-full p-1">
            {[
              { id: "graph" as TabId, label: t.tabGraph, icon: Activity },
              { id: "epistasis" as TabId, label: t.tabEpistasis, icon: GitBranch },
              { id: "mbo" as TabId, label: t.tabMbo, icon: Zap },
              { id: "bench" as TabId, label: t.tabBench, icon: BarChart3 },
            ].map((item) => {
              const Icon = item.icon;
              const active = tab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setTab(item.id)}
                  className={`relative flex items-center gap-1.5 rounded-full px-3.5 py-1.5 text-xs font-medium transition ${
                    active ? "text-white" : "text-slate-400 hover:text-slate-100"
                  }`}
                >
                  {active && (
                    <motion.span
                      layoutId="navPill"
                      className="absolute inset-0 rounded-full border border-cyan-300/35 bg-gradient-to-r from-emerald-500/25 to-violet-500/25"
                      transition={{ type: "spring", stiffness: 380, damping: 30 }}
                    />
                  )}
                  <Icon className="relative z-10 h-3.5 w-3.5" />
                  <span className="relative z-10">{item.label}</span>
                </button>
              );
            })}
          </nav>

          {/* Right GPU Telemetry + EN/中文 Toggle */}
          <div className="liquid-glass pointer-events-auto flex items-center gap-2.5 rounded-full px-3.5 py-1.5 text-[11px]">
            <span className="flex items-center gap-1.5 font-mono text-emerald-300">
              <span className="h-2 w-2 animate-pulse rounded-full bg-emerald-400 shadow-[0_0_8px_#10B981]" />
              <Cpu className="h-3.5 w-3.5" />
              <span>{analysis?.protein.device.toUpperCase() || "CUDA"}</span>
              {analysis && (
                <span className="text-slate-400">· {analysis.latency_ms.toFixed(0)} ms</span>
              )}
            </span>
            <div className="h-4 w-px bg-white/15" />
            <button
              type="button"
              onClick={() => setLang((l) => (l === "en" ? "zh" : "en"))}
              className="flex items-center gap-1 rounded-full bg-white/10 px-2.5 py-0.5 text-[11px] font-medium text-cyan-200 hover:bg-cyan-500/25"
            >
              <Globe className="h-3 w-3" />
              <span>{t.langBtn}</span>
            </button>
          </div>
        </header>

        {/* MIDDLE AREA: OPEN 3D CANVAS ON LEFT + FLOATING LIQUID-GLASS INSPECTOR ON RIGHT */}
        <div className="my-3 flex flex-1 items-stretch justify-between gap-4 overflow-hidden">
          {/* Left canvas status badge */}
          <div className="flex flex-col justify-between">
            {loading && (
              <div className="liquid-glass pointer-events-auto flex items-center gap-2 rounded-full px-3.5 py-1.5 text-xs text-cyan-200">
                <Sparkles className="h-3.5 w-3.5 animate-spin text-emerald-400" />
                <span>{t.loadingModel}</span>
              </div>
            )}
            {errorMsg && (
              <div className="pointer-events-auto rounded-xl border border-rose-400/40 bg-rose-950/80 px-3 py-2 text-xs text-rose-200 backdrop-blur-md">
                {errorMsg}
              </div>
            )}
            <div className="mt-auto hidden lg:block">
              {analysis && (
                <div className="liquid-glass-subtle inline-flex items-center gap-3 rounded-2xl px-3.5 py-2 text-[11px] text-slate-300">
                  <span className="font-semibold text-white">{analysis.protein.name}</span>
                  <span className="font-mono text-cyan-300">{analysis.protein.length} aa</span>
                  <span className="text-slate-400">·</span>
                  <span className="text-emerald-300">{analysis.protein.engine}</span>
                </div>
              )}
            </div>
          </div>

          {/* RIGHT FLOATING LIQUID-GLASS INSPECTOR PANEL */}
          <aside className="liquid-glass pointer-events-auto flex w-full max-w-[430px] flex-col overflow-hidden rounded-3xl p-4">
            <AnimatePresence mode="wait">
              {tab === "graph" && selectedResidue && (
                <motion.div
                  key="tab-graph"
                  initial={{ opacity: 0, y: 8 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -8 }}
                  className="flex h-full flex-col gap-3 overflow-y-auto pr-1"
                >
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold uppercase tracking-wider text-cyan-300">
                      {t.siteInspector}
                    </span>
                    <span className="rounded-full border border-emerald-400/30 bg-emerald-500/15 px-2.5 py-0.5 font-mono text-[11px] text-emerald-200">
                      {selectedResidue.aa}
                      {selectedResidue.pos} · SS:{selectedResidue.ss}
                    </span>
                  </div>

                  {/* 4 compact KPIs */}
                  <div className="grid grid-cols-4 gap-2">
                    {[
                      { k: "Attn", v: selectedResidue.attention.toFixed(2), c: "text-cyan-300" },
                      { k: "Burial", v: selectedResidue.burial.toFixed(2), c: "text-emerald-300" },
                      { k: "Contacts", v: String(selectedResidue.contacts), c: "text-violet-300" },
                      { k: "Best", v: selectedResidue.best_mut, c: "text-rose-300" },
                    ].map((box) => (
                      <div
                        key={box.k}
                        className="rounded-xl border border-white/10 bg-white/5 px-2.5 py-2 text-center"
                      >
                        <div className="text-[10px] text-slate-400">{box.k}</div>
                        <div className={`font-mono text-xs font-semibold ${box.c}`}>{box.v}</div>
                      </div>
                    ))}
                  </div>

                  {/* 20-AA Spectrum Bars */}
                  <div className="rounded-2xl border border-white/10 bg-slate-950/50 p-3">
                    <div className="mb-2 flex items-center justify-between text-[11px] text-slate-300">
                      <span>{t.saturationSlice}</span>
                      <span className="font-mono text-[10px] text-slate-400">
                        Best: {selectedResidue.best_score >= 0 ? "+" : ""}
                        {selectedResidue.best_score.toFixed(2)}
                      </span>
                    </div>
                    <div className="grid grid-cols-2 gap-x-3 gap-y-1.5">
                      {selectedRowScores.map((item) => {
                        const pct = Math.min(100, Math.max(6, (Math.abs(item.score) / 3.0) * 100));
                        const pos = item.score >= 0;
                        return (
                          <button
                            key={item.aa}
                            type="button"
                            onClick={() => {
                              if (!item.isWt) {
                                const m = `${selectedResidue.aa}${selectedResidue.pos}${item.aa}`;
                                setMutQuery(m);
                                setTab("epistasis");
                                runPrediction(m);
                              }
                            }}
                            className="flex items-center gap-2 text-left hover:opacity-100"
                          >
                            <span
                              className={`w-4 font-mono text-[11px] font-semibold ${
                                item.isWt ? "text-amber-300" : "text-slate-300"
                              }`}
                            >
                              {item.aa}
                            </span>
                            <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-white/10">
                              <div
                                style={{ width: `${pct}%` }}
                                className={`h-full rounded-full ${
                                  item.isWt
                                    ? "bg-amber-400"
                                    : pos
                                    ? "bg-gradient-to-r from-emerald-500 to-cyan-300"
                                    : "bg-gradient-to-r from-rose-500/80 to-violet-500/70"
                                }`}
                              />
                            </div>
                            <span className="w-10 text-right font-mono text-[10px] text-slate-400">
                              {item.isWt ? "WT" : item.score.toFixed(2)}
                            </span>
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  {/* Top 3D Attention Edges */}
                  <div className="rounded-2xl border border-white/10 bg-slate-950/50 p-3">
                    <div className="mb-2 text-[11px] font-medium text-slate-300">
                      Top 3D GeoGAT Attention Contacts
                    </div>
                    <div className="space-y-1.5">
                      {analysis?.attention_edges.slice(0, 5).map((e, i) => (
                        <button
                          key={i}
                          type="button"
                          onClick={() => setSelectedPos(e.pos_a)}
                          className="flex w-full items-center justify-between rounded-lg bg-white/5 px-2.5 py-1 text-[11px] hover:bg-white/10"
                        >
                          <span className="font-mono text-cyan-200">
                            Res {e.pos_a} ↔ Res {e.pos_b}
                          </span>
                          <span className="font-mono text-slate-400">{e.cb_distance.toFixed(1)} Å</span>
                          <span className="font-mono text-emerald-300">w={e.weight.toFixed(3)}</span>
                        </button>
                      ))}
                    </div>
                  </div>
                </motion.div>
              )}

              {tab === "epistasis" && (
                <motion.div
                  key="tab-epi"
                  initial={{ opacity: 0, y: 8 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -8 }}
                  className="flex h-full flex-col gap-3 overflow-y-auto pr-1"
                >
                  <div className="text-xs font-semibold uppercase tracking-wider text-violet-300">
                    {t.epistasisTitle}
                  </div>
                  <div className="flex gap-2">
                    <input
                      value={mutQuery}
                      onChange={(e) => setMutQuery(e.target.value.toUpperCase())}
                      placeholder={t.epistasisHint}
                      className="flex-1 rounded-xl border border-white/15 bg-slate-950/70 px-3 py-1.5 font-mono text-xs text-white focus:border-cyan-400 focus:outline-none"
                    />
                    <button
                      type="button"
                      onClick={() => runPrediction()}
                      className="rounded-xl bg-gradient-to-r from-emerald-500 to-cyan-500 px-3.5 py-1.5 text-xs font-semibold text-slate-950 hover:opacity-90"
                    >
                      {t.analyzeMut}
                    </button>
                  </div>

                  {prediction && (
                    <>
                      <div className="rounded-2xl border border-cyan-400/25 bg-gradient-to-br from-emerald-500/10 to-violet-500/10 p-3">
                        <div className="flex items-baseline justify-between">
                          <span className="font-mono text-sm font-bold text-white">
                            {prediction.mutation}
                          </span>
                          <span className="font-mono text-base font-bold text-emerald-300">
                            {prediction.pred_mean >= 0 ? "+" : ""}
                            {prediction.pred_mean.toFixed(3)}{" "}
                            <span className="text-xs text-slate-400">
                              ± {prediction.pred_std.toFixed(2)}
                            </span>
                          </span>
                        </div>
                        <div className="mt-1.5 flex justify-between font-mono text-[11px] text-slate-300">
                          <span>Main: {prediction.main_effect.toFixed(3)}</span>
                          <span className="text-violet-300">
                            Epistasis: {prediction.epistasis_effect >= 0 ? "+" : ""}
                            {prediction.epistasis_effect.toFixed(3)}
                          </span>
                          <span className="text-cyan-300">LCB: {prediction.lcb_score.toFixed(3)}</span>
                        </div>
                      </div>

                      <div className="rounded-2xl border border-white/10 bg-slate-950/50 p-3">
                        <div className="mb-2 text-[11px] font-medium text-slate-300">
                          {t.attributionTitle}
                        </div>
                        <div className="space-y-2">
                          {Object.entries(prediction.attribution).map(([key, val]) => {
                            const pct = Math.min(100, Math.max(5, Math.abs(val) * 42));
                            return (
                              <div key={key} className="space-y-0.5">
                                <div className="flex justify-between text-[11px]">
                                  <span className="capitalize text-slate-300">
                                    {key.replace("_", " ")}
                                  </span>
                                  <span
                                    className={`font-mono ${
                                      val >= 0 ? "text-emerald-300" : "text-rose-300"
                                    }`}
                                  >
                                    {val >= 0 ? "+" : ""}
                                    {val.toFixed(3)}
                                  </span>
                                </div>
                                <div className="h-1.5 w-full overflow-hidden rounded-full bg-white/10">
                                  <div
                                    style={{ width: `${pct}%` }}
                                    className={`h-full rounded-full ${
                                      val >= 0
                                        ? "bg-gradient-to-r from-emerald-400 to-cyan-400"
                                        : "bg-gradient-to-r from-rose-500 to-amber-400"
                                    }`}
                                  />
                                </div>
                              </div>
                            );
                          })}
                        </div>
                      </div>

                      {prediction.epistasis_pairs.length > 0 && (
                        <div className="rounded-2xl border border-white/10 bg-slate-950/50 p-3">
                          <div className="mb-1.5 text-[11px] font-medium text-slate-300">
                            3D Spatial Coupling Pairs
                          </div>
                          <div className="space-y-1.5 text-[11px]">
                            {prediction.epistasis_pairs.map((ep, i) => (
                              <div
                                key={i}
                                className="flex items-center justify-between rounded-lg bg-white/5 px-2.5 py-1.5"
                              >
                                <span className="font-mono text-white">
                                  {ep.mut_a} ↔ {ep.mut_b}
                                </span>
                                <span className="font-mono text-cyan-300">
                                  {ep.distance_angstrom} Å
                                </span>
                                <span
                                  className={`font-mono ${
                                    ep.coupling >= 0 ? "text-emerald-300" : "text-rose-300"
                                  }`}
                                >
                                  {ep.coupling >= 0 ? "+" : ""}
                                  {ep.coupling.toFixed(3)}
                                </span>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}
                    </>
                  )}
                </motion.div>
              )}

              {tab === "mbo" && (
                <motion.div
                  key="tab-mbo"
                  initial={{ opacity: 0, y: 8 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -8 }}
                  className="flex h-full flex-col gap-3 overflow-y-auto pr-1"
                >
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold uppercase tracking-wider text-emerald-300">
                      {t.mboTitle}
                    </span>
                    {mboResult && (
                      <button
                        type="button"
                        onClick={() => setActiveGenIdx(0)}
                        className="flex items-center gap-1 rounded-full bg-white/10 px-2.5 py-0.5 text-[10px] text-cyan-200 hover:bg-white/20"
                      >
                        <Play className="h-2.5 w-2.5" />
                        <span>{t.replayGen}</span>
                      </button>
                    )}
                  </div>

                  {/* Controls */}
                  <div className="space-y-2 rounded-2xl border border-white/10 bg-slate-950/50 p-3 text-[11px]">
                    <div className="flex items-center justify-between">
                      <span className="text-slate-300">
                        {t.lcbRisk}: <strong className="font-mono text-cyan-300">{lcbLambda.toFixed(1)}</strong>
                      </span>
                      <input
                        type="range"
                        min={0}
                        max={2.5}
                        step={0.5}
                        value={lcbLambda}
                        onChange={(e) => setLcbLambda(parseFloat(e.target.value))}
                        className="w-32 accent-emerald-400"
                      />
                    </div>
                    <div className="grid grid-cols-2 gap-2">
                      <label className="flex flex-col gap-1">
                        <span className="text-slate-400">{t.maxMuts}</span>
                        <input
                          type="number"
                          min={1}
                          max={4}
                          value={maxMuts}
                          onChange={(e) => setMaxMuts(parseInt(e.target.value || "3", 10))}
                          className="rounded-lg border border-white/10 bg-white/5 px-2 py-1 font-mono text-white"
                        />
                      </label>
                      <label className="flex flex-col gap-1">
                        <span className="text-slate-400">{t.protectedSites}</span>
                        <input
                          value={protectText}
                          onChange={(e) => setProtectText(e.target.value)}
                          className="rounded-lg border border-white/10 bg-white/5 px-2 py-1 font-mono text-white"
                        />
                      </label>
                    </div>
                    <button
                      type="button"
                      disabled={mboLoading}
                      onClick={runMBO}
                      className="w-full rounded-xl bg-gradient-to-r from-emerald-500 via-cyan-500 to-violet-500 py-2 text-xs font-bold text-slate-950 shadow-lg transition hover:opacity-95 disabled:opacity-50"
                    >
                      {mboLoading ? "..." : t.runMbo}
                    </button>
                  </div>

                  {/* Animated Convergence Plot */}
                  {mboResult && mboResult.trajectory_frames.length > 0 && (
                    <div className="rounded-2xl border border-white/10 bg-slate-950/60 p-2.5">
                      <div className="mb-1 flex justify-between px-1 font-mono text-[10px] text-slate-400">
                        <span>
                          Gen {mboResult.trajectory_frames[activeGenIdx]?.generation ?? 1} /{" "}
                          {mboResult.trajectory_frames.length}
                        </span>
                        <span className="text-emerald-300">
                          {mboResult.pareto_frontier.length} Pareto Designs
                        </span>
                      </div>
                      <ParetoTrajectoryPlot
                        frames={mboResult.trajectory_frames}
                        activeGenIndex={activeGenIdx}
                      />
                    </div>
                  )}

                  {/* Top Candidates */}
                  {mboResult && (
                    <div className="space-y-1.5">
                      {mboResult.pareto_frontier.slice(0, 6).map((c) => {
                        const lowRisk = c.pred_std < 0.65;
                        return (
                          <button
                            key={c.mutation}
                            type="button"
                            onClick={() => {
                              setMutQuery(c.mutation);
                              setTab("epistasis");
                              runPrediction(c.mutation);
                            }}
                            className="flex w-full items-center justify-between rounded-xl border border-white/10 bg-white/5 px-3 py-2 text-left text-[11px] hover:border-cyan-400/40 hover:bg-white/10"
                          >
                            <div>
                              <div className="font-mono font-semibold text-white">{c.mutation}</div>
                              <div className="mt-0.5 flex items-center gap-1.5 text-[10px]">
                                <span
                                  className={`h-1.5 w-1.5 rounded-full ${
                                    lowRisk ? "bg-emerald-400" : "bg-amber-400"
                                  }`}
                                />
                                <span className={lowRisk ? "text-emerald-300" : "text-amber-300"}>
                                  {lowRisk ? t.lowOodRisk : t.medOodRisk}
                                </span>
                              </div>
                            </div>
                            <div className="text-right font-mono">
                              <div className="text-cyan-200">
                                {c.pred_mean >= 0 ? "+" : ""}
                                {c.pred_mean.toFixed(2)} ± {c.pred_std.toFixed(2)}
                              </div>
                              <div className="text-[10px] text-slate-400">
                                LCB {c.lcb_score.toFixed(2)}
                              </div>
                            </div>
                          </button>
                        );
                      })}
                    </div>
                  )}
                </motion.div>
              )}

              {tab === "bench" && (
                <motion.div
                  key="tab-bench"
                  initial={{ opacity: 0, y: 8 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -8 }}
                  className="flex h-full flex-col gap-3 overflow-y-auto pr-1 text-[11px]"
                >
                  <div className="text-xs font-semibold uppercase tracking-wider text-cyan-300">
                    {t.benchTitle}
                  </div>
                  {!benchmarks || benchmarks.lopo_summary.length === 0 ? (
                    <div className="rounded-2xl border border-white/10 bg-white/5 p-4 text-slate-400">
                      {t.benchEmpty}
                    </div>
                  ) : (
                    <>
                      <div className="rounded-2xl border border-white/10 bg-slate-950/60 p-3">
                        <div className="mb-2 font-medium text-slate-200">
                          12-Protein LOPO Zero-Shot Summary
                        </div>
                        <div className="space-y-1.5">
                          {benchmarks.lopo_summary.map((row, idx) => {
                            const isBest = String(row.method).includes("GeoEpiNet");
                            return (
                              <div
                                key={idx}
                                className={`flex items-center justify-between rounded-lg px-2.5 py-1.5 ${
                                  isBest
                                    ? "border border-emerald-400/35 bg-emerald-500/15 text-emerald-100"
                                    : "bg-white/5 text-slate-300"
                                }`}
                              >
                                <span className="truncate pr-2 font-medium">{String(row.method)}</span>
                                <span className="font-mono text-cyan-200">
                                  ρ={Number(row.spearman_mean).toFixed(3)}
                                </span>
                              </div>
                            );
                          })}
                        </div>
                      </div>

                      {benchmarks.mbo_oracle.length > 0 && (
                        <div className="rounded-2xl border border-white/10 bg-slate-950/60 p-3">
                          <div className="mb-2 font-medium text-slate-200">
                            Conservative Offline MBO Oracle
                          </div>
                          <div className="space-y-1.5">
                            {benchmarks.mbo_oracle.slice(0, 8).map((row, idx) => (
                              <div
                                key={idx}
                                className="flex items-center justify-between rounded-lg bg-white/5 px-2.5 py-1"
                              >
                                <span className="truncate pr-2 text-slate-300">
                                  {String(row.dataset).split(" ")[0]} · {String(row.method)}
                                </span>
                                <span className="font-mono text-emerald-300">
                                  Top10={Number(row.oracle_top10_mean).toFixed(2)}
                                </span>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}
                    </>
                  )}
                </motion.div>
              )}
            </AnimatePresence>
          </aside>
        </div>

        {/* BOTTOM FLOATING LIQUID-GLASS SEQUENCE WAVEFORM DOCK */}
        {analysis && (
          <SequenceWaveDock
            residues={analysis.residues}
            selectedPos={selectedPos}
            onSelectPos={setSelectedPos}
            autoOrbit={autoOrbit}
            onToggleOrbit={() => setAutoOrbit((v) => !v)}
            showPulses={showPulses}
            onTogglePulses={() => setShowPulses((v) => !v)}
            showKnnMesh={showKnnMesh}
            onToggleKnnMesh={() => setShowKnnMesh((v) => !v)}
            showCoreGlow={showCoreGlow}
            onToggleCoreGlow={() => setShowCoreGlow((v) => !v)}
            onSnapshot={() => snapshotRef.current()}
            labels={{
              orbit: t.orbit,
              pulses: t.pulses,
              knnMesh: t.knnMesh,
              surface: t.surface,
              snapshot: t.snapshot,
              mutSensitivity: t.mutSensitivity,
            }}
          />
        )}
      </div>
    </div>
  );
}
