"""Standard ProteinGym mutation-effect prediction evaluation metrics."""

from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score


def spearman_correlation(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Spearman rank correlation rho between experimental fitness and predictions."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if len(yt) < 3 or np.std(yt) < 1e-12 or np.std(yp) < 1e-12:
        return 0.0
    rho, _ = spearmanr(yt, yp)
    return float(0.0 if np.isnan(rho) else rho)


def pearson_correlation(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Pearson linear correlation r."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if len(yt) < 3 or np.std(yt) < 1e-12 or np.std(yp) < 1e-12:
        return 0.0
    r, _ = pearsonr(yt, yp)
    return float(0.0 if np.isnan(r) else r)


def ndcg_at_fraction(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    fraction: float = 0.10,
) -> float:
    """Compute NDCG over the top `fraction` predicted variants (ProteinGym convention)."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    n = len(yt)
    if n == 0:
        return 0.0
    k = max(1, int(np.ceil(n * fraction)))
    # Shift relevance to non-negative values so DCG is well-defined
    rel = yt - np.min(yt)
    if np.max(rel) <= 1e-12:
        return 1.0

    pred_order = np.argsort(-yp)[:k]
    ideal_order = np.argsort(-rel)[:k]
    discounts = np.log2(np.arange(2, k + 2))
    dcg = float(np.sum(rel[pred_order] / discounts))
    idcg = float(np.sum(rel[ideal_order] / discounts))
    return float(dcg / idcg) if idcg > 1e-12 else 0.0


def top_k_recall(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    fraction: float = 0.10,
) -> float:
    """Compute overlap recall between top `fraction` predicted and top `fraction` true variants."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    n = len(yt)
    if n == 0:
        return 0.0
    k = max(1, int(np.ceil(n * fraction)))
    true_top = set(np.argsort(-yt)[:k].tolist())
    pred_top = set(np.argsort(-yp)[:k].tolist())
    return float(len(true_top & pred_top) / len(true_top))


def binary_auroc(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float | None = None,
) -> float:
    """Compute AUROC separating beneficial/functional variants above median (or threshold)."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    thr = float(np.median(yt)) if threshold is None else threshold
    labels = (yt > thr).astype(int)
    if len(np.unique(labels)) < 2:
        return 0.5
    return float(roc_auc_score(labels, yp))


def compute_all_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Return full ProteinGym-style metric dictionary."""
    return {
        "spearman": spearman_correlation(y_true, y_pred),
        "pearson": pearson_correlation(y_true, y_pred),
        "ndcg_10": ndcg_at_fraction(y_true, y_pred, fraction=0.10),
        "top10_recall": top_k_recall(y_true, y_pred, fraction=0.10),
        "auroc": binary_auroc(y_true, y_pred),
    }
