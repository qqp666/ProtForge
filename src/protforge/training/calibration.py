"""Uncertainty calibration diagnostics (Error-Uncertainty Spearman & quantile ECE)."""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr


def compute_calibration_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_std: np.ndarray,
    *,
    n_bins: int = 10,
) -> dict[str, float]:
    """Evaluate uncertainty calibration after linear affine alignment inside an assay."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    ys = np.maximum(np.asarray(y_std, dtype=float), 1e-6)
    if len(yt) < 5:
        return {"err_unc_spearman": 0.0, "z_nll": 0.0, "interval_ece": 0.0}

    # Align prediction scale via within-assay Z-score so calibration reflects ranking + relative scale
    yt_z = (yt - yt.mean()) / (yt.std() + 1e-8)
    yp_z = (yp - yp.mean()) / (yp.std() + 1e-8)
    abs_err = np.abs(yt_z - yp_z)

    rho, _ = spearmanr(abs_err, ys)
    err_unc_rho = float(0.0 if np.isnan(rho) else rho)

    # Rescale std by median ratio to test relative interval calibration
    scale_ratio = float(np.median(abs_err) / (np.median(ys) * 0.6745 + 1e-8))
    ys_cal = np.maximum(ys * max(scale_ratio, 1e-3), 1e-4)

    # Expected vs observed coverage across Gaussian confidence quantiles
    z_levels = np.linspace(0.2, 2.2, n_bins)
    from scipy.stats import norm

    ece = 0.0
    for z in z_levels:
        expected_cov = float(2.0 * norm.cdf(z) - 1.0)
        observed_cov = float(np.mean(abs_err <= z * ys_cal))
        ece += abs(observed_cov - expected_cov)
    ece /= n_bins

    z_nll = float(0.5 * np.mean(((yt_z - yp_z) / ys_cal) ** 2 + 2.0 * np.log(ys_cal)))
    return {
        "err_unc_spearman": err_unc_rho,
        "z_nll": z_nll,
        "interval_ece": float(ece),
    }
