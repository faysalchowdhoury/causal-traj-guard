"""
CausalTraj-Guard -- evaluation metrics.

Authors: Faysal A. Chowdhoury and Lu Sun (Rochester Institute of Technology)

Frame-level metrics compare benign test frames (t >= EVAL_FROM) against
adversarial frames (t >= attack onset).  Detection delay is episode-level:
time from onset (frame 40) to the first frame whose score exceeds the
detector's conformal threshold at alpha = 0.01, at the 10 Hz BSM rate.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

EVAL_FROM = 20
ONSET = 40


def frame_sets(score_benign, score_attack):
    neg = score_benign[:, EVAL_FROM:].ravel()
    pos = score_attack[:, ONSET:].ravel()
    return neg, pos


def tpr_at_fpr(neg, pos, fpr=0.01):
    thr = np.quantile(neg, 1 - fpr)
    return float((pos > thr).mean())


def detection_metrics(neg, pos, thr):
    y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
    s = np.r_[neg, pos]
    s = np.nan_to_num(s, nan=0.0, posinf=1e12)
    pred = s > thr
    tp = (pred & (y == 1)).sum()
    fp = (pred & (y == 0)).sum()
    fn = (~pred & (y == 1)).sum()
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    return dict(
        auroc=float(roc_auc_score(y, s)),
        auprc=float(average_precision_score(y, s)),
        f1=float(f1),
        tpr_at_1fpr=tpr_at_fpr(neg, pos, 0.01),
        fpr_at_thr=float(fp / max(len(neg), 1)),
        tpr_at_thr=float(tp / max(len(pos), 1)),
    )


def detection_delay(score_attack, thr):
    alarm = score_attack[:, ONSET:] > thr
    hit = alarm.any(1)
    first = np.where(hit, alarm.argmax(1), -1)
    delays = first[hit] * 100.0  # ms at 10 Hz
    return dict(
        detect_rate=float(hit.mean()),
        delay_ms_median=float(np.median(delays)) if hit.any() else float("nan"),
        delay_ms_mean=float(np.mean(delays)) if hit.any() else float("nan"),
        delays_ms=delays.tolist(),
    )


def roc_points(neg, pos, n=200):
    y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
    s = np.nan_to_num(np.r_[neg, pos], nan=0.0, posinf=1e12)
    fpr, tpr, _ = roc_curve(y, s)
    grid = np.logspace(-4, 0, n)
    return grid, np.interp(grid, fpr, tpr)


def pr_points(neg, pos, n=200):
    from sklearn.metrics import precision_recall_curve
    y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
    s = np.nan_to_num(np.r_[neg, pos], nan=0.0, posinf=1e12)
    p, r, _ = precision_recall_curve(y, s)
    grid = np.linspace(0, 1, n)
    order = np.argsort(r)
    return grid, np.interp(grid, r[order], p[order])


def empirical_fpr(score_benign, thr):
    s = score_benign[:, EVAL_FROM:]
    t = thr[:, EVAL_FROM:] if np.ndim(thr) == 2 else thr
    return float((s > t).mean())
