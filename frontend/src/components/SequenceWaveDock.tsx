import React from "react";
import { Camera, Eye, Network, Play, Sparkles } from "lucide-react";
import type { ResidueInfo } from "../types";

interface Props {
  residues: ResidueInfo[];
  selectedPos: number;
  onSelectPos: (pos: number) => void;
  autoOrbit: boolean;
  onToggleOrbit: () => void;
  showPulses: boolean;
  onTogglePulses: () => void;
  showKnnMesh: boolean;
  onToggleKnnMesh: () => void;
  showCoreGlow: boolean;
  onToggleCoreGlow: () => void;
  onSnapshot: () => void;
  labels: {
    orbit: string;
    pulses: string;
    knnMesh: string;
    surface: string;
    snapshot: string;
    mutSensitivity: string;
  };
}

export const SequenceWaveDock: React.FC<Props> = ({
  residues,
  selectedPos,
  onSelectPos,
  autoOrbit,
  onToggleOrbit,
  showPulses,
  onTogglePulses,
  showKnnMesh,
  onToggleKnnMesh,
  showCoreGlow,
  onToggleCoreGlow,
  onSnapshot,
  labels,
}) => {
  const maxSens = Math.max(0.5, ...residues.map((r) => Math.abs(r.sensitivity)));

  return (
    <div className="liquid-glass pointer-events-auto flex flex-col gap-2 rounded-2xl px-4 py-2.5">
      <div className="flex items-center justify-between gap-4">
        <div className="flex items-center gap-2 text-[11px] font-medium tracking-wide text-slate-300">
          <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-emerald-400" />
          <span>{labels.mutSensitivity}</span>
          <span className="font-mono text-[10px] text-slate-400">
            (1–{residues.length})
          </span>
        </div>

        <div className="flex items-center gap-1.5">
          {[
            { active: autoOrbit, onClick: onToggleOrbit, icon: Play, text: labels.orbit },
            { active: showPulses, onClick: onTogglePulses, icon: Sparkles, text: labels.pulses },
            { active: showKnnMesh, onClick: onToggleKnnMesh, icon: Network, text: labels.knnMesh },
            { active: showCoreGlow, onClick: onToggleCoreGlow, icon: Eye, text: labels.surface },
          ].map((btn, i) => {
            const Icon = btn.icon;
            return (
              <button
                key={i}
                type="button"
                onClick={btn.onClick}
                className={`flex items-center gap-1 rounded-full px-2.5 py-1 text-[11px] transition ${
                  btn.active
                    ? "border border-emerald-400/45 bg-emerald-500/20 text-emerald-200"
                    : "border border-white/10 bg-white/5 text-slate-400 hover:text-slate-200"
                }`}
              >
                <Icon className="h-3 w-3" />
                <span>{btn.text}</span>
              </button>
            );
          })}
          <button
            type="button"
            onClick={onSnapshot}
            className="flex items-center gap-1 rounded-full border border-cyan-400/35 bg-cyan-500/15 px-2.5 py-1 text-[11px] text-cyan-200 transition hover:bg-cyan-500/25"
          >
            <Camera className="h-3 w-3" />
            <span>{labels.snapshot}</span>
          </button>
        </div>
      </div>

      {/* Interactive Sequence Waveform Bars */}
      <div className="flex h-10 items-end gap-[2px] overflow-x-auto pb-0.5">
        {residues.map((r) => {
          const norm = Math.min(1, Math.max(0.14, (Math.abs(r.sensitivity) + r.attention * 0.5) / (maxSens * 1.15)));
          const isSel = r.pos === selectedPos;
          const barColor = isSel
            ? "bg-rose-400 shadow-[0_0_12px_rgba(244,63,94,0.85)]"
            : r.attention > 0.6
            ? "bg-gradient-to-t from-violet-500/80 to-cyan-300"
            : "bg-gradient-to-t from-emerald-600/70 to-emerald-300/90";
          return (
            <button
              key={r.pos}
              type="button"
              onMouseEnter={() => onSelectPos(r.pos)}
              onClick={() => onSelectPos(r.pos)}
              title={`${r.aa}${r.pos} · Attn ${r.attention.toFixed(2)} · Best ${r.best_mut} (${r.best_score.toFixed(2)})`}
              className="group relative flex h-full min-w-[6px] flex-1 items-end focus:outline-none"
            >
              <div
                style={{ height: `${Math.round(norm * 100)}%` }}
                className={`w-full rounded-t-sm transition-all duration-150 ${barColor} ${
                  isSel ? "scale-x-125" : "opacity-75 group-hover:opacity-100"
                }`}
              />
            </button>
          );
        })}
      </div>
    </div>
  );
};
