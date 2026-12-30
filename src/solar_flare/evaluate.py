"""Solar flare forecasting metrics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_auc_score


def compute_solar_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    tpr = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    tss = tpr - fpr
    denom = ((tp + fn) * (fn + tn)) + ((tp + fp) * (fp + tn))
    hss = (2.0 * ((tp * tn) - (fp * fn)) / denom) if denom else 0.0
    auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan")
    brier = brier_score_loss(y_true, y_prob)
    return {
        "threshold": threshold,
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
        "TPR": tpr,
        "FPR": fpr,
        "TSS": tss,
        "HSS": hss,
        "AUC": auc,
        "Brier": brier,
    }


def find_best_tss_threshold(y_true, y_prob, num_steps: int = 101) -> tuple[float, float]:
    thresholds = np.linspace(0.0, 1.0, num_steps)
    scores = [compute_solar_metrics(y_true, y_prob, t)["TSS"] for t in thresholds]
    best_idx = int(np.argmax(scores))
    return float(thresholds[best_idx]), float(scores[best_idx])