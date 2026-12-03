"""SE(3)-invariant 3D Geometric Multi-Head Graph Attention layer (pure PyTorch)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class GeoGATLayer(nn.Module):
    """Edge-conditioned k-NN Graph Attention layer with residual FFN and edge updates.

    Inputs:
      node_h: (L, D)
      edge_h: (L, K, E)
      knn_idx: (L, K)
      edge_mask: (L, K) boolean mask
    Returns:
      node_out: (L, D)
      edge_out: (L, K, E)
      attn_weights: (L, H, K) interpretable spatial attention distribution per residue
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        edge_dim: int = 41,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads}).")
        self.hidden_dim = hidden_dim
        self.edge_dim = edge_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.node_norm = nn.LayerNorm(hidden_dim)
        self.edge_norm = nn.LayerNorm(edge_dim)

        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)

        # Edge-conditioned attention bias and value modulation
        self.edge_k_proj = nn.Linear(edge_dim, hidden_dim)
        self.edge_v_proj = nn.Linear(edge_dim, hidden_dim)
        self.edge_gate = nn.Linear(edge_dim, num_heads)

        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

        # Node Pre-LN Feed-Forward Network
        self.ffn_norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

        # Residual Edge Update MLP
        self.edge_update = nn.Sequential(
            nn.Linear(hidden_dim * 2 + edge_dim, edge_dim),
            nn.SiLU(),
            nn.Linear(edge_dim, edge_dim),
        )

    def forward(
        self,
        node_h: torch.Tensor,
        edge_h: torch.Tensor,
        knn_idx: torch.Tensor,
        edge_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        L, D = node_h.shape
        _, K, _ = edge_h.shape
        H, Hd = self.num_heads, self.head_dim

        h_norm = self.node_norm(node_h)
        e_norm = self.edge_norm(edge_h)

        # Gather neighbor node features: (L, K, D)
        nbr_h = h_norm[knn_idx]

        q = self.q_proj(h_norm).view(L, H, Hd).unsqueeze(2)  # (L, H, 1, Hd)
        k = (self.k_proj(nbr_h) + self.edge_k_proj(e_norm)).view(L, K, H, Hd).permute(0, 2, 1, 3)  # (L, H, K, Hd)
        v = (self.v_proj(nbr_h) + self.edge_v_proj(e_norm)).view(L, K, H, Hd).permute(0, 2, 1, 3)  # (L, H, K, Hd)

        # Scaled dot-product attention + SE(3) edge logit bias
        scores = (q * k).sum(dim=-1) / math.sqrt(Hd)  # (L, H, K)
        scores = scores + self.edge_gate(e_norm).permute(0, 2, 1)  # (L, H, K)
        scores = scores.masked_fill(~edge_mask.unsqueeze(1), -1e9)

        attn_weights = F.softmax(scores, dim=-1)  # (L, H, K)
        attn_probs = self.attn_drop(attn_weights)

        agg = (attn_probs.unsqueeze(-1) * v).sum(dim=2)  # (L, H, Hd)
        agg = agg.reshape(L, D)
        node_mid = node_h + self.resid_drop(self.out_proj(agg))

        # Pre-LN FFN residual
        node_out = node_mid + self.resid_drop(self.ffn(self.ffn_norm(node_mid)))

        # Edge update using updated node states
        src_exp = node_out.unsqueeze(1).expand(L, K, D)
        dst_exp = node_out[knn_idx]
        edge_in = torch.cat([src_exp, dst_exp, e_norm], dim=-1)
        edge_out = edge_h + self.resid_drop(self.edge_update(edge_in))

        return node_out, edge_out, attn_weights
