"""Permutation-invariant, distance-gated bilinear neural epistasis interaction head."""

from __future__ import annotations

import torch
import torch.nn as nn


class EpistasisAttentionHead(nn.Module):
    """Models non-additive pairwise epistatic interactions between co-occurring mutations.

    For every unordered pair {a, b} in a variant, constructs strictly symmetric representations:
      [u_a * u_b || u_a + u_b || sym_edge_ab]
    modulated by a learned spatial/orientational gate g(sym_edge_ab) in (0, 1).
    The output projection is zero-initialized so training starts smoothly from additive priors.
    """

    def __init__(self, mut_dim: int = 128, edge_dim: int = 41, hidden_dim: int = 96) -> None:
        super().__init__()
        in_dim = mut_dim * 2 + edge_dim
        self.spatial_gate = nn.Sequential(
            nn.Linear(edge_dim, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        self.pair_mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
        )
        self.out_proj = nn.Linear(hidden_dim // 2, 1)
        # Zero-init final layer so initial predictions equal additive main effects
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        mut_repr: torch.Tensor,
        pair_edge_feat: torch.Tensor,
        mut_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute total pairwise epistasis correction for a batch of combinatorial variants.

        Args:
          mut_repr: (B, M, D) mutation representations
          pair_edge_feat: (B, M, M, E) symmetric SE(3)-invariant pair features
          mut_mask: (B, M) boolean mask (True for valid mutations in variant)
        Returns:
          epi_score: (B,) total non-additive epistatic coupling per variant
        """
        B, M, D = mut_repr.shape
        if M < 2:
            return torch.zeros(B, dtype=mut_repr.dtype, device=mut_repr.device)

        u_a = mut_repr.unsqueeze(2).expand(B, M, M, D)
        u_b = mut_repr.unsqueeze(1).expand(B, M, M, D)

        sym_prod = u_a * u_b
        sym_sum = u_a + u_b
        pair_in = torch.cat([sym_prod, sym_sum, pair_edge_feat], dim=-1)  # (B, M, M, 2D + E)

        gate = torch.sigmoid(self.spatial_gate(pair_edge_feat)).squeeze(-1)  # (B, M, M)
        pair_hidden = self.pair_mlp(pair_in)
        raw_pair = self.out_proj(pair_hidden).squeeze(-1)  # (B, M, M)
        pair_score = gate * raw_pair

        # Strictly sum over upper triangle (i < j) where both mutations are active
        triu_mask = torch.triu(
            torch.ones((M, M), dtype=torch.bool, device=mut_repr.device), diagonal=1
        ).unsqueeze(0)
        valid_pairs = mut_mask.unsqueeze(2) & mut_mask.unsqueeze(1) & triu_mask
        return (pair_score * valid_pairs.to(pair_score.dtype)).sum(dim=(1, 2))
