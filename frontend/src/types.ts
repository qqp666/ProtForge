export interface ResidueInfo {
  pos: number;
  resseq: number;
  aa: string;
  ca: [number, number, number];
  cb: [number, number, number];
  rsa: number;
  burial: number;
  ss: string;
  contacts: number;
  mean_score: number;
  sensitivity: number;
  attention: number;
  best_mut: string;
  best_score: number;
}

export interface KNNEdge {
  pos_a: number;
  pos_b: number;
  dist: number;
}

export interface AttentionEdge {
  pos_a: number;
  pos_b: number;
  weight: number;
  ca_distance: number;
  cb_distance: number;
  seq_sep: number;
}

export interface AnalyzeResponse {
  context_key: string;
  latency_ms: number;
  protein: {
    name: string;
    chain_id: string;
    length: number;
    sequence: string;
    engine: string;
    ensemble_active: boolean;
    device: string;
  };
  residues: ResidueInfo[];
  knn_edges: KNNEdge[];
  attention_edges: AttentionEdge[];
  heatmap: {
    aa_order: string[];
    scores: number[][];
    stds: number[][];
  };
}

export interface PredictResponse {
  mutation: string;
  positions: number[];
  pred_mean: number;
  pred_std: number;
  epistemic_std: number;
  lcb_score: number;
  main_effect: number;
  epistasis_effect: number;
  attribution: Record<string, number>;
  epistasis_pairs: Array<{
    mut_a: string;
    mut_b: string;
    pos_a: number;
    pos_b: number;
    distance_angstrom: number;
    coupling: number;
    electrostatic: number;
    steric: number;
    mechanism: string;
  }>;
  developability: Record<string, number>;
}

export interface MBOCandidate {
  mutation: string;
  num_mutations: number;
  pred_mean: number;
  pred_std: number;
  lcb_score: number;
  epistasis_effect: number;
  delta_developability: number;
  pareto_rank: number;
}

export interface MBOTrajectoryFrame {
  generation: number;
  points: Array<{
    mutation: string;
    x: number;
    y: number;
    std: number;
    lcb: number;
    rank: number;
    k: number;
  }>;
}

export interface MBOResponse {
  mode: string;
  lcb_lambda: number;
  elapsed_ms: number;
  pareto_frontier: MBOCandidate[];
  trajectory_frames: MBOTrajectoryFrame[];
}

export interface BenchmarksResponse {
  lopo_summary: Array<Record<string, string | number>>;
  lopo_12proteins: Array<Record<string, string | number>>;
  epistasis_extrapolation: Array<Record<string, string | number>>;
  mbo_oracle: Array<Record<string, string | number>>;
  attention_enrichment: Array<Record<string, string | number>>;
}
