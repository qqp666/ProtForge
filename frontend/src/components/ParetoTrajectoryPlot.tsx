import React, { useMemo } from "react";
import type { MBOTrajectoryFrame } from "../types";

interface Props {
  frames: MBOTrajectoryFrame[];
  activeGenIndex: number;
}

export const ParetoTrajectoryPlot: React.FC<Props> = ({ frames, activeGenIndex }) => {
  const { width, height, pad, xMin, xMax, yMin, yMax, currentPoints, trails } = useMemo(() => {
    const w = 380;
    const h = 190;
    const p = 26;
    const allPts = frames.flatMap((f) => f.points);
    if (allPts.length === 0) {
      return {
        width: w,
        height: h,
        pad: p,
        xMin: -1,
        xMax: 1,
        yMin: -1,
        yMax: 1,
        currentPoints: [],
        trails: [],
      };
    }
    const xs = allPts.map((pt) => pt.x);
    const ys = allPts.map((pt) => pt.y);
    const xLo = Math.min(...xs);
    const xHi = Math.max(...xs);
    const yLo = Math.min(...ys);
    const yHi = Math.max(...ys);

    const frame = frames[Math.min(activeGenIndex, frames.length - 1)] ?? frames[frames.length - 1];
    const prevFrame = activeGenIndex > 0 ? frames[activeGenIndex - 1] : null;
    const prevMap = new Map(prevFrame ? prevFrame.points.map((pt) => [pt.mutation, pt]) : []);

    const tList = frame.points
      .map((pt) => {
        const prev = prevMap.get(pt.mutation);
        return prev ? { from: prev, to: pt } : null;
      })
      .filter(Boolean) as Array<{ from: any; to: any }>;

    return {
      width: w,
      height: h,
      pad: p,
      xMin: xLo - 0.15,
      xMax: xHi + 0.15,
      yMin: yLo - 0.08,
      yMax: yHi + 0.08,
      currentPoints: frame.points,
      trails: tList,
    };
  }, [frames, activeGenIndex]);

  const mapX = (x: number) =>
    pad + ((x - xMin) / Math.max(xMax - xMin, 1e-4)) * (width - 2 * pad);
  const mapY = (y: number) =>
    height - pad - ((y - yMin) / Math.max(yMax - yMin, 1e-4)) * (height - 2 * pad);

  const frontierPts = useMemo(() => {
    const f = currentPoints
      .filter((pt) => pt.rank === 0)
      .sort((a, b) => a.x - b.x);
    return f.map((pt) => `${mapX(pt.x)},${mapY(pt.y)}`).join(" ");
  }, [currentPoints, xMin, xMax, yMin, yMax]);

  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="w-full overflow-visible">
      <defs>
        <linearGradient id="paretoLine" x1="0%" y1="0%" x2="100%" y2="0%">
          <stop offset="0%" stopColor="#8B5CF6" />
          <stop offset="100%" stopColor="#10B981" />
        </linearGradient>
      </defs>

      {/* Grid lines */}
      {[0.25, 0.5, 0.75].map((frac) => (
        <line
          key={`gx-${frac}`}
          x1={pad + frac * (width - 2 * pad)}
          y1={pad}
          x2={pad + frac * (width - 2 * pad)}
          y2={height - pad}
          stroke="rgba(148,163,184,0.12)"
          strokeDasharray="2 3"
        />
      ))}
      {[0.25, 0.5, 0.75].map((frac) => (
        <line
          key={`gy-${frac}`}
          x1={pad}
          y1={pad + frac * (height - 2 * pad)}
          x2={width - pad}
          y2={pad + frac * (height - 2 * pad)}
          stroke="rgba(148,163,184,0.12)"
          strokeDasharray="2 3"
        />
      ))}

      {/* Comet trails from previous generation */}
      {trails.map((tr, i) => (
        <line
          key={`trail-${i}`}
          x1={mapX(tr.from.x)}
          y1={mapY(tr.from.y)}
          x2={mapX(tr.to.x)}
          y2={mapY(tr.to.y)}
          stroke="rgba(34,211,238,0.35)"
          strokeWidth={1.3}
        />
      ))}

      {/* Rank 0 Pareto curve */}
      {frontierPts && (
        <polyline
          fill="none"
          stroke="url(#paretoLine)"
          strokeWidth={2}
          strokeOpacity={0.85}
          points={frontierPts}
        />
      )}

      {/* Candidate particles */}
      {currentPoints.map((pt, i) => {
        const cx = mapX(pt.x);
        const cy = mapY(pt.y);
        const isFront = pt.rank === 0;
        return (
          <g key={`${pt.mutation}-${i}`}>
            {isFront && (
              <circle cx={cx} cy={cy} r={7.5} fill="rgba(16,185,129,0.22)" />
            )}
            <circle
              cx={cx}
              cy={cy}
              r={isFront ? 4.2 : 2.8}
              fill={isFront ? "#10B981" : "#8B5CF6"}
              fillOpacity={isFront ? 0.98 : 0.58}
            >
              <title>{`${pt.mutation} | μ=${pt.x.toFixed(2)} ± ${pt.std.toFixed(2)} | LCB=${pt.lcb.toFixed(2)}`}</title>
            </circle>
          </g>
        );
      })}

      {/* Axes labels */}
      <text x={width / 2} y={height - 4} textAnchor="middle" fill="#94A3B8" fontSize={9}>
        Predicted Fitness (μ̂)
      </text>
      <text
        x={10}
        y={height / 2}
        textAnchor="middle"
        fill="#94A3B8"
        fontSize={9}
        transform={`rotate(-90 10 ${height / 2})`}
      >
        Δ Developability
      </text>
    </svg>
  );
};
