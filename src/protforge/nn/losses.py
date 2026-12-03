"""Scale-invariant ranking and uncertainty losses for cross-protein DMS training."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def listmle_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    *,
    temperature: float = 1.0,
) -> torch.Tensor:
    """ListMLE listwise ranking loss (Xia et al., ICML 2008).

    Maximizes the Plackett-Luce likelihood of the ground-truth permutation sorted descending.
    Invariant to arbitrary affine rescaling of experimental DMS fitness values across assays.
    """
    if preds.numel() < 2:
        return preds.sum() * 0.0
    order = torch.argsort(targets, descending=True)
    sorted_preds = preds[order] / max(temperature, 1e-4)
    # Numerical stability: shift by max prediction
    sorted_preds = sorted_preds - sorted_preds.max().detach()
    # Reverse cumulative logsumexp: log(sum_{j=i}^{n} exp(s_j))
    rev_lse = torch.logcumsumexp(sorted_preds.flip(0), dim=0).flip(0)
    return torch.mean(rev_lse - sorted_preds)


def pairwise_margin_ranking_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    *,
    max_pairs: int = 512,
    margin: float = 0.2,
) -> torch.Tensor:
    """Sampled pairwise hinge/logistic ranking loss over within-assay variant pairs."""
    n = preds.numel()
    if n < 2:
        return preds.sum() * 0.0

    idx_a = torch.randint(0, n, (max_pairs,), device=preds.device)
    idx_b = torch.randint(0, n, (max_pairs,), device=preds.device)
    dy = targets[idx_a] - targets[idx_b]
    valid = torch.abs(dy) > 1e-4
    if valid.sum() == 0:
        return preds.sum() * 0.0

    sign = torch.sign(dy[valid])
    dp = (preds[idx_a[valid]] - preds[idx_b[valid]]) * sign
    # Smooth softplus margin loss
    return F.softplus(margin - dp).mean()


def heteroscedastic_huber_nll(
    preds: torch.Tensor,
    log_var: torch.Tensor,
    targets_z: torch.Tensor,
) -> torch.Tensor:
    """Calibrated heteroscedastic Gaussian-Huber NLL on within-assay Z-scored targets."""
    inv_var = torch.exp(-log_var)
    err = torch.abs(preds - targets_z)
    # Huberize squared error to remain robust to DMS assay outliers
    huber_sq = torch.where(err <= 2.0, err ** 2, 4.0 * err - 4.0)
    return 0.5 * torch.mean(inv_var * huber_sq + log_var)


class CompositeRankingLoss(nn.Module):
    """Combines ListMLE, Pairwise Margin Ranking, and Heteroscedastic Z-Score NLL."""

    def __init__(
        self,
        *,
        w_listmle: float = 1.0,
        w_pairwise: float = 0.6,
        w_nll: float = 0.25,
    ) -> None:
        super().__init__()
        self.w_listmle = w_listmle
        self.w_pairwise = w_pairwise
        self.w_nll = w_nll

    def forward(
        self,
        preds: torch.Tensor,
        log_var: torch.Tensor,
        targets_raw: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        # Standardize predictions & targets within the assay for the NLL calibration term
        t_mean = targets_raw.mean()
        t_std = targets_raw.std().clamp(min=1e-4)
        targets_z = (targets_raw - t_mean) / t_std

        p_mean = preds.mean()
        p_std = preds.std().clamp(min=1e-4)
        preds_z = (preds - p_mean) / p_std

        l_mle = listmle_loss(preds, targets_raw)
        l_pair = pairwise_margin_ranking_loss(preds, targets_raw)
        l_nll = heteroscedastic_huber_nll(preds_z, log_var, targets_z)

        total = self.w_listmle * l_mle + self.w_pairwise * l_pair + self.w_nll * l_nll
        stats = {
            "loss_total": float(total.detach().item()),
            "loss_listmle": float(l_mle.detach().item()),
            "loss_pairwise": float(l_pair.detach().item()),
            "loss_nll": float(l_nll.detach().item()),
        }
        return total, stats
