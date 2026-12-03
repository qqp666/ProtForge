"""GeoEpiNet: SE(3)-invariant 3D geometric graph attention + neural epistasis model."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn as nn

from protforge.graph.protein_graph import EDGE_FEAT_DIM, NODE_GEO_DIM, ProteinGraph
from protforge.nn.epistasis_head import EpistasisAttentionHead
from protforge.nn.geo_gat import GeoGATLayer


@dataclass
class GeoEpiNetConfig:
    """Architecture hyperparameters and ablation mode configuration."""

    plm_dim: int = 640  # ESM-2 150M = 640, ESM-2 650M = 1280, ESM-2 35M = 480
    node_geo_dim: int = NODE_GEO_DIM
    edge_dim: int = EDGE_FEAT_DIM
    hidden_dim: int = 128
    num_layers: int = 3
    num_heads: int = 4
    dropout: float = 0.1
    ablation_mode: Literal["full", "no_epistasis", "plm_mlp", "geognn_only"] = "full"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> GeoEpiNetConfig:
        return cls(**data)  # type: ignore[arg-type]


class GeoEpiNet(nn.Module):
    """Cross-modal SE(3) 3D GeoGAT + gated PLM residual + bilinear epistasis network."""

    def __init__(self, config: GeoEpiNetConfig) -> None:
        super().__init__()
        self.config = config
        D = config.hidden_dim

        # Amino acid chemical embedding table (20 standard AAs)
        self.aa_embed = nn.Embedding(20, 32)

        # Input node projection (supports PLM + 3D Geo, or ablation variants)
        if config.ablation_mode == "geognn_only":
            in_dim = 32 + config.node_geo_dim
        elif config.ablation_mode == "plm_mlp":
            in_dim = config.plm_dim
        else:
            in_dim = config.plm_dim + config.node_geo_dim

        self.node_proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, D),
            nn.SiLU(),
            nn.Dropout(config.dropout),
            nn.Linear(D, D),
        )

        # 3D Geometric Graph Attention layers (skipped in plm_mlp ablation)
        self.gat_layers = nn.ModuleList(
            [
                GeoGATLayer(
                    hidden_dim=D,
                    edge_dim=config.edge_dim,
                    num_heads=config.num_heads,
                    dropout=config.dropout,
                )
                for _ in range(0 if config.ablation_mode == "plm_mlp" else config.num_layers)
            ]
        )

        # Mutation representation projection: [z_i (D) || E_mut - E_wt (32) || E_mut * E_wt (32) || llr (1)]
        mut_in_dim = D + 32 + 32 + 1
        self.mut_proj = nn.Sequential(
            nn.LayerNorm(mut_in_dim),
            nn.Linear(mut_in_dim, D),
            nn.SiLU(),
            nn.Dropout(config.dropout),
        )

        # Main effect residual head anchored on zero-shot PLM LLR
        self.main_mlp = nn.Sequential(
            nn.Linear(D, D // 2),
            nn.SiLU(),
            nn.Linear(D // 2, 1),
        )
        # Learnable gate for PLM zero-shot prior (0 in geognn_only)
        self.plm_gate = nn.Parameter(torch.tensor(1.0))

        # Distance-gated bilinear epistasis head (active in full and geognn_only)
        self.use_epistasis = config.ablation_mode in {"full", "geognn_only"}
        if self.use_epistasis:
            self.epistasis_head = EpistasisAttentionHead(mut_dim=D, edge_dim=config.edge_dim)
        else:
            self.epistasis_head = None

        # Heteroscedastic aleatoric log-variance head
        self.var_head = nn.Sequential(
            nn.LayerNorm(D),
            nn.Linear(D, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def forward_protein(
        self,
        graph_tensors: dict[str, torch.Tensor],
        plm_emb: torch.Tensor,
        wt_aa_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Encode a protein's 3D structural + evolutionary representation once per forward step."""
        mode = self.config.ablation_mode
        if mode == "geognn_only":
            x_in = torch.cat([self.aa_embed(wt_aa_idx), graph_tensors["node_geo"]], dim=-1)
        elif mode == "plm_mlp":
            x_in = plm_emb
        else:
            x_in = torch.cat([plm_emb, graph_tensors["node_geo"]], dim=-1)

        node_z = self.node_proj(x_in)
        edge_h = graph_tensors["edge_feat"]
        knn_idx = graph_tensors["knn_idx"]
        edge_mask = graph_tensors["edge_mask"]

        attn_maps: list[torch.Tensor] = []
        for layer in self.gat_layers:
            node_z, edge_h, attn = layer(node_z, edge_h, knn_idx, edge_mask)
            attn_maps.append(attn)

        return node_z, attn_maps

    def score_variants(
        self,
        node_z: torch.Tensor,
        plm_llr: torch.Tensor,
        var_pos_idx: torch.Tensor,
        var_wt_idx: torch.Tensor,
        var_mut_idx: torch.Tensor,
        var_mask: torch.Tensor,
        pair_edge_feat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Score a batch of single or combinatorial variants given encoded protein nodes.

        Args:
          node_z: (L, D) encoded residue states
          plm_llr: (L, 20) zero-shot PLM LLR matrix
          var_pos_idx: (B, M) 0-based sequence position indices (clamped to >=0)
          var_wt_idx: (B, M) wild-type AA indices in [0..19]
          var_mut_idx: (B, M) mutant AA indices in [0..19]
          var_mask: (B, M) boolean mask
          pair_edge_feat: (B, M, M, E) symmetric pair geometry
        Returns:
          pred_mean: (B,)
          log_var: (B,)
          main_effect: (B,)
          epi_effect: (B,)
        """
        z_site = node_z[var_pos_idx]  # (B, M, D)
        e_wt = self.aa_embed(var_wt_idx)  # (B, M, 32)
        e_mut = self.aa_embed(var_mut_idx)  # (B, M, 32)

        if self.config.ablation_mode == "geognn_only":
            llr_site = torch.zeros_like(var_pos_idx, dtype=node_z.dtype)
        else:
            llr_site = plm_llr[var_pos_idx, var_mut_idx]  # (B, M)

        mut_in = torch.cat(
            [z_site, e_mut - e_wt, e_mut * e_wt, llr_site.unsqueeze(-1)], dim=-1
        )
        mut_repr = self.mut_proj(mut_in)  # (B, M, D)

        mask_f = var_mask.to(node_z.dtype)
        per_mut_delta = self.main_mlp(mut_repr).squeeze(-1)  # (B, M)

        if self.config.ablation_mode == "geognn_only":
            per_mut_score = per_mut_delta
        else:
            per_mut_score = self.plm_gate * llr_site + per_mut_delta

        main_effect = (per_mut_score * mask_f).sum(dim=1)  # (B,)

        if self.epistasis_head is not None:
            epi_effect = self.epistasis_head(mut_repr, pair_edge_feat, var_mask)
        else:
            epi_effect = torch.zeros_like(main_effect)

        pred_mean = main_effect + epi_effect

        # Pool mutation representations for uncertainty prediction
        denom = mask_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        pooled_mut = (mut_repr * mask_f.unsqueeze(-1)).sum(dim=1) / denom
        log_var = torch.clamp(self.var_head(pooled_mut).squeeze(-1), min=-6.0, max=4.0)

        return pred_mean, log_var, main_effect, epi_effect


class GeoEpiEnsemble:
    """Deep Ensemble of E GeoEpiNet models yielding calibrated epistemic + aleatoric uncertainty."""

    def __init__(self, models: list[GeoEpiNet], device: str | torch.device = "cpu") -> None:
        self.models = models
        self.device = torch.device(device)
        for m in self.models:
            m.to(self.device)
            m.eval()

    @property
    def config(self) -> GeoEpiNetConfig:
        return self.models[0].config

    def save_checkpoint(self, path: str | Path, metadata: dict[str, object] | None = None) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": self.config.to_dict(),
            "n_members": len(self.models),
            "state_dicts": [
                {k: v.detach().cpu() for k, v in m.state_dict().items()} for m in self.models
            ],
            "metadata": metadata or {},
        }
        torch.save(payload, out_path)
        return out_path

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        device: str | torch.device = "cpu",
    ) -> tuple[GeoEpiEnsemble, dict[str, object]]:
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        cfg = GeoEpiNetConfig.from_dict(payload["config"])
        models: list[GeoEpiNet] = []
        for sd in payload["state_dicts"]:
            m = GeoEpiNet(cfg)
            m.load_state_dict(sd)
            models.append(m)
        return cls(models, device=device), payload.get("metadata", {})

    @torch.no_grad()
    def predict_batch(
        self,
        graph: ProteinGraph,
        plm_emb: np.ndarray,
        plm_llr: np.ndarray,
        wt_aa_idx: np.ndarray,
        var_pos_idx: np.ndarray,
        var_wt_idx: np.ndarray,
        var_mut_idx: np.ndarray,
        var_mask: np.ndarray,
        pair_edge_feat: np.ndarray,
        *,
        batch_size: int = 512,
    ) -> dict[str, object]:
        """Run ensemble inference and decompose epistemic vs aleatoric uncertainty."""
        g_t = graph.to_torch(self.device)
        emb_t = torch.tensor(plm_emb, dtype=torch.float32, device=self.device)
        llr_t = torch.tensor(plm_llr, dtype=torch.float32, device=self.device)
        wt_t = torch.tensor(wt_aa_idx, dtype=torch.long, device=self.device)

        n_total = len(var_pos_idx)
        member_means: list[np.ndarray] = []
        member_vars: list[np.ndarray] = []
        member_mains: list[np.ndarray] = []
        member_epis: list[np.ndarray] = []
        avg_attn: list[np.ndarray] | None = None

        for model in self.models:
            node_z, attn_list = model.forward_protein(g_t, emb_t, wt_t)
            if avg_attn is None:
                avg_attn = [a.detach().cpu().numpy() for a in attn_list]
            else:
                for i, a in enumerate(attn_list):
                    avg_attn[i] += a.detach().cpu().numpy()

            means_b, vars_b, mains_b, epis_b = [], [], [], []
            for start in range(0, n_total, batch_size):
                end = min(start + batch_size, n_total)
                vp = torch.tensor(var_pos_idx[start:end], dtype=torch.long, device=self.device)
                vw = torch.tensor(var_wt_idx[start:end], dtype=torch.long, device=self.device)
                vm = torch.tensor(var_mut_idx[start:end], dtype=torch.long, device=self.device)
                mk = torch.tensor(var_mask[start:end], dtype=torch.bool, device=self.device)
                pe = torch.tensor(pair_edge_feat[start:end], dtype=torch.float32, device=self.device)

                mu, lv, main_e, epi_e = model.score_variants(node_z, llr_t, vp, vw, vm, mk, pe)
                means_b.append(mu.cpu().numpy())
                vars_b.append(torch.exp(lv).cpu().numpy())
                mains_b.append(main_e.cpu().numpy())
                epis_b.append(epi_e.cpu().numpy())

            member_means.append(np.concatenate(means_b))
            member_vars.append(np.concatenate(vars_b))
            member_mains.append(np.concatenate(mains_b))
            member_epis.append(np.concatenate(epis_b))

        means_arr = np.vstack(member_means)  # (E, N)
        vars_arr = np.vstack(member_vars)  # (E, N)
        mains_arr = np.vstack(member_mains)
        epis_arr = np.vstack(member_epis)

        mean = means_arr.mean(axis=0)
        epistemic_var = means_arr.var(axis=0, ddof=1) if len(self.models) > 1 else np.zeros_like(mean)
        aleatoric_var = vars_arr.mean(axis=0)
        total_std = np.sqrt(epistemic_var + aleatoric_var + 1e-8)

        if avg_attn is not None and len(self.models) > 1:
            avg_attn = [a / len(self.models) for a in avg_attn]

        return {
            "mean": mean,
            "epistemic_std": np.sqrt(epistemic_var + 1e-8),
            "aleatoric_std": np.sqrt(aleatoric_var + 1e-8),
            "total_std": total_std,
            "main_effect": mains_arr.mean(axis=0),
            "epistasis_effect": epis_arr.mean(axis=0),
            "attention_maps": avg_attn or [],
        }
