"""
CausalTraj-Guard -- split conformal calibration of nonconformity scores.

Authors: Faysal A. Chowdhoury and Lu Sun (Rochester Institute of Technology)

Given benign calibration scores s_1..s_n, the split-conformal threshold
    q_alpha = s_(k),  k = ceil((n + 1)(1 - alpha))
guarantees P(s_test > q_alpha | H0) <= alpha for a test score exchangeable
with the calibration scores.  The Mondrian variant calibrates one threshold
per traffic regime (free-flow / transitional / congested, assigned from the
reported mean speed over the past 5 s), giving regime-conditional control.

Calibration frames from the same episode are temporally dependent, so the
guarantee is stated for exchangeable episodes; empirical FPR is reported to
verify it on held-out benign data.
"""
from __future__ import annotations

import numpy as np

REGIMES = ("congested", "transitional", "free-flow")
V_CONG, V_FREE = 7.0, 14.0


def regime_of(v_recent: np.ndarray) -> np.ndarray:
    return np.where(v_recent < V_CONG, 0, np.where(v_recent < V_FREE, 1, 2))


def recent_speed(rep: np.ndarray, k: int = 50) -> np.ndarray:
    v = rep[..., 2]
    c = np.cumsum(np.pad(v, ((0, 0), (k, 0)), mode="edge"), axis=1)
    return (c[:, k:] - c[:, :-k]) / k


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    s = np.sort(np.asarray(scores).ravel())
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:
        return float("inf")
    return float(s[k - 1])


class SplitConformal:
    def __init__(self, mondrian: bool = False):
        self.mondrian = mondrian

    def fit(self, scores, regimes, alphas):
        self.alphas = list(alphas)
        self.q = {}
        for a in self.alphas:
            if self.mondrian:
                self.q[a] = {}
                for g in range(3):
                    m = regimes == g
                    src = scores[m] if m.sum() >= 50 else scores
                    self.q[a][g] = conformal_quantile(src, a)
            else:
                self.q[a] = conformal_quantile(scores, a)
        return self

    def threshold(self, alpha, regimes):
        if self.mondrian:
            q = self.q[alpha]
            return np.vectorize(lambda g: q[int(g)])(regimes).astype(float)
        return np.full(np.shape(regimes), self.q[alpha], float)

    def alarm(self, scores, regimes, alpha):
        return scores > self.threshold(alpha, regimes)
