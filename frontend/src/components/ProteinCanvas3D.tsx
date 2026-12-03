import React, { useEffect, useMemo, useRef } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { Html, Line, OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import type { AttentionEdge, KNNEdge, ResidueInfo } from "../types";

interface ProteinCanvas3DProps {
  residues: ResidueInfo[];
  knnEdges: KNNEdge[];
  attentionEdges: AttentionEdge[];
  selectedPos: number;
  highlightPositions: number[];
  onSelectResidue: (pos: number) => void;
  autoOrbit: boolean;
  showPulses: boolean;
  showKnnMesh: boolean;
  showCoreGlow: boolean;
  onRegisterSnapshot: (fn: () => void) => void;
}

function getResidueColor(r: ResidueInfo, isSelected: boolean, isHighlighted: boolean): string {
  if (isHighlighted || isSelected) return "#F43F5E";
  // Map GeoGAT attention + sensitivity into deep-indigo -> cyan -> emerald-amber palette
  const t = Math.min(1, Math.max(0, 0.55 * r.attention + 0.45 * (r.burial ?? 0.5)));
  if (t > 0.72) return "#22D3EE";
  if (t > 0.45) return "#10B981";
  return "#6366F1";
}

function CameraSpringFocus({
  targetPos,
  controlsRef,
}: {
  targetPos: THREE.Vector3 | null;
  controlsRef: React.RefObject<any>;
}) {
  useFrame((_, delta) => {
    if (!targetPos || !controlsRef.current) return;
    controlsRef.current.target.lerp(targetPos, Math.min(1, delta * 3.2));
    controlsRef.current.update();
  });
  return null;
}

function SynapticPulseParticles({
  edges,
  posMap,
  active,
}: {
  edges: AttentionEdge[];
  posMap: Map<number, THREE.Vector3>;
  active: boolean;
}) {
  const topEdges = useMemo(() => edges.slice(0, 36), [edges]);
  const meshRef = useRef<THREE.InstancedMesh>(null);
  const dummy = useMemo(() => new THREE.Object3D(), []);
  const colorA = useMemo(() => new THREE.Color("#22D3EE"), []);
  const colorB = useMemo(() => new THREE.Color("#A855F7"), []);

  useFrame(({ clock }) => {
    const mesh = meshRef.current;
    if (!mesh || !active || topEdges.length === 0) return;
    const t = clock.getElapsedTime();

    for (let i = 0; i < topEdges.length; i++) {
      const e = topEdges[i];
      const pA = posMap.get(e.pos_a);
      const pB = posMap.get(e.pos_b);
      if (!pA || !pB) continue;

      // Two pulses per high-attention edge flowing continuously
      for (let p = 0; p < 2; p++) {
        const idx = i * 2 + p;
        const speed = 0.35 + (e.weight || 0.5) * 0.65;
        const phase = ((t * speed + i * 0.13 + p * 0.5) % 1.0 + 1.0) % 1.0;
        dummy.position.lerpVectors(pA, pB, phase);
        const pulseScale = (0.14 + 0.14 * Math.sin(phase * Math.PI)) * (0.8 + e.weight);
        dummy.scale.setScalar(pulseScale);
        dummy.updateMatrix();
        mesh.setMatrixAt(idx, dummy.matrix);
        mesh.setColorAt(idx, i % 3 === 0 ? colorB : colorA);
      }
    }
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  });

  if (!active || topEdges.length === 0) return null;
  return (
    <instancedMesh ref={meshRef} args={[undefined, undefined, topEdges.length * 2]}>
      <sphereGeometry args={[1, 10, 10]} />
      <meshBasicMaterial toneMapped={false} transparent opacity={0.95} />
    </instancedMesh>
  );
}

function SelectionRippleRings({ center }: { center: THREE.Vector3 | null }) {
  const ring1 = useRef<THREE.Mesh>(null);
  const ring2 = useRef<THREE.Mesh>(null);

  useFrame(({ clock }) => {
    const t = clock.getElapsedTime();
    [ring1.current, ring2.current].forEach((mesh, idx) => {
      if (!mesh) return;
      const phase = ((t * 0.65 + idx * 0.5) % 1.0);
      const s = 0.9 + phase * 2.4;
      mesh.scale.setScalar(s);
      mesh.rotation.x = t * 0.4 + idx;
      mesh.rotation.y = t * 0.55;
      const mat = mesh.material as THREE.MeshBasicMaterial;
      mat.opacity = (1 - phase) * 0.72;
    });
  });

  if (!center) return null;
  return (
    <group position={center}>
      <mesh ref={ring1}>
        <torusGeometry args={[1.1, 0.04, 12, 48]} />
        <meshBasicMaterial color="#22D3EE" transparent opacity={0.7} />
      </mesh>
      <mesh ref={ring2}>
        <torusGeometry args={[1.1, 0.035, 12, 48]} />
        <meshBasicMaterial color="#A855F7" transparent opacity={0.5} />
      </mesh>
    </group>
  );
}

function ProteinScene({
  residues,
  knnEdges,
  attentionEdges,
  selectedPos,
  highlightPositions,
  onSelectResidue,
  autoOrbit,
  showPulses,
  showKnnMesh,
  showCoreGlow,
  onRegisterSnapshot,
}: ProteinCanvas3DProps) {
  const controlsRef = useRef<any>(null);
  const { gl, scene, camera } = useThree();

  useEffect(() => {
    onRegisterSnapshot(() => {
      gl.render(scene, camera);
      const url = gl.domElement.toDataURL("image/png");
      const link = document.createElement("a");
      link.download = `protforge_3d_${Date.now()}.png`;
      link.href = url;
      link.click();
    });
  }, [gl, scene, camera, onRegisterSnapshot]);

  const posMap = useMemo(() => {
    const m = new Map<number, THREE.Vector3>();
    residues.forEach((r) => m.set(r.pos, new THREE.Vector3(...r.ca)));
    return m;
  }, [residues]);

  const ribbonGeometry = useMemo(() => {
    if (residues.length < 2) return null;
    const pts = residues.map((r) => new THREE.Vector3(...r.ca));
    const curve = new THREE.CatmullRomCurve3(pts);
    return new THREE.TubeGeometry(curve, Math.min(residues.length * 6, 900), 0.36, 12, false);
  }, [residues]);

  const selectedRes = useMemo(
    () => residues.find((r) => r.pos === selectedPos) ?? residues[0] ?? null,
    [residues, selectedPos]
  );

  const selectedVec = useMemo(
    () => (selectedRes ? new THREE.Vector3(...selectedRes.ca) : null),
    [selectedRes]
  );

  // Deduplicate k-NN lines for crisp Three.js performance
  const knnSegments = useMemo(() => {
    if (!showKnnMesh) return [];
    return knnEdges.slice(0, 320).flatMap((e) => {
      const a = posMap.get(e.pos_a);
      const b = posMap.get(e.pos_b);
      return a && b ? [[a, b] as [THREE.Vector3, THREE.Vector3]] : [];
    });
  }, [knnEdges, posMap, showKnnMesh]);

  const attnSegments = useMemo(() => {
    return attentionEdges.slice(0, 36).flatMap((e) => {
      const a = posMap.get(e.pos_a);
      const b = posMap.get(e.pos_b);
      return a && b ? [{ pts: [a, b] as [THREE.Vector3, THREE.Vector3], weight: e.weight }] : [];
    });
  }, [attentionEdges, posMap]);

  return (
    <>
      <ambientLight intensity={0.55} />
      <directionalLight position={[18, 24, 22]} intensity={1.55} color="#E0F2FE" />
      <pointLight position={[-18, -14, 14]} intensity={1.15} color="#10B981" />
      <pointLight position={[14, -18, -16]} intensity={0.95} color="#8B5CF6" />

      {/* Metallic + Translucent Ribbon Backbone */}
      {ribbonGeometry && (
        <mesh geometry={ribbonGeometry}>
          <meshPhysicalMaterial
            color="#64748B"
            metalness={0.58}
            roughness={0.22}
            clearcoat={0.85}
            clearcoatRoughness={0.18}
            transparent
            opacity={0.86}
          />
        </mesh>
      )}

      {/* Optional Translucent Core Molecular Glow Envelope */}
      {showCoreGlow &&
        residues
          .filter((r) => r.burial > 0.65)
          .map((r) => (
            <mesh key={`glow-${r.pos}`} position={r.ca}>
              <sphereGeometry args={[1.35, 14, 14]} />
              <meshBasicMaterial color="#10B981" transparent opacity={0.075} depthWrite={false} />
            </mesh>
          ))}

      {/* Clickable Residue C-alpha Nodes */}
      {residues.map((r) => {
        const isSel = r.pos === selectedPos;
        const isHl = highlightPositions.includes(r.pos);
        const col = getResidueColor(r, isSel, isHl);
        const radius = isSel || isHl ? 0.72 : 0.44 + r.attention * 0.2;
        return (
          <mesh
            key={r.pos}
            position={r.ca}
            onClick={(ev) => {
              ev.stopPropagation();
              onSelectResidue(r.pos);
            }}
            onPointerOver={(ev) => {
              ev.stopPropagation();
              document.body.style.cursor = "pointer";
            }}
            onPointerOut={() => {
              document.body.style.cursor = "auto";
            }}
          >
            <sphereGeometry args={[radius, 16, 16]} />
            <meshStandardMaterial
              color={col}
              emissive={col}
              emissiveIntensity={isSel || isHl ? 1.4 : 0.35 + r.attention * 0.55}
              roughness={0.25}
              metalness={0.35}
            />
          </mesh>
        );
      })}

      {/* 3D k-NN Geometric Graph Mesh */}
      {knnSegments.map((seg, idx) => (
        <Line
          key={`knn-${idx}`}
          points={seg}
          color="#38BDF8"
          transparent
          opacity={0.16}
          lineWidth={1}
        />
      ))}

      {/* Top Learned GeoGAT 3D Attention Contact Edges */}
      {attnSegments.map((seg, idx) => (
        <Line
          key={`attn-${idx}`}
          points={seg.pts}
          color={idx % 3 === 0 ? "#A855F7" : "#10B981"}
          transparent
          opacity={0.42 + Math.min(0.48, seg.weight * 0.5)}
          lineWidth={1.6}
        />
      ))}

      {/* Flowing Neural Synaptic Pulses */}
      <SynapticPulseParticles edges={attentionEdges} posMap={posMap} active={showPulses} />

      {/* Concentric Selection Ripple + Floating Glass Callout */}
      <SelectionRippleRings center={selectedVec} />
      {selectedRes && (
        <Html position={[selectedRes.ca[0], selectedRes.ca[1] + 1.8, selectedRes.ca[2]]} center>
          <div className="pointer-events-none select-none whitespace-nowrap rounded-full border border-cyan-300/35 bg-slate-950/80 px-3 py-1 text-[11px] font-mono text-cyan-100 shadow-lg backdrop-blur-md">
            <span className="font-semibold text-emerald-300">
              {selectedRes.aa}
              {selectedRes.pos}
            </span>
            <span className="mx-1.5 text-slate-400">·</span>
            <span>Best {selectedRes.best_mut}</span>
            <span className="mx-1.5 text-slate-400">·</span>
            <span className="text-violet-300">Attn {selectedRes.attention.toFixed(2)}</span>
          </div>
        </Html>
      )}

      <OrbitControls
        ref={controlsRef}
        enableDamping
        dampingFactor={0.07}
        autoRotate={autoOrbit}
        autoRotateSpeed={0.85}
      />
      <CameraSpringFocus targetPos={selectedVec} controlsRef={controlsRef} />
    </>
  );
}

export const ProteinCanvas3D: React.FC<ProteinCanvas3DProps> = (props) => {
  return (
    <Canvas
      gl={{ preserveDrawingBuffer: true, antialias: true, alpha: true }}
      camera={{ position: [0, 6, 36], fov: 44 }}
      className="h-full w-full"
    >
      <ProteinScene {...props} />
    </Canvas>
  );
};
