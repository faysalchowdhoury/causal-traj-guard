"""
CausalTraj-Guard -- baseline misbehaviour detectors.

Authors: Faysal A. Chowdhoury and Lu Sun (Rochester Institute of Technology)

1. RuleBased   SAE J2945/1-style per-message plausibility bounds (speed,
               acceleration envelope, position jump vs reported speed,
               speed-derivative vs reported acceleration).  Continuous score =
               sum of normalised bound violations.
2. EKF-only    handled by mamba_ekf.MambaEKF(mode='ekf').
3. LSTM-AE     unsupervised sequence autoencoder on 20-frame windows of the
               shared single-vehicle features; score = reconstruction MSE.
4. Supervised  HistGradientBoosting on 10-frame window statistics, trained on
               benign vs *Attack 1 (position offset)* only, evaluated
               zero-shot on attacks 2-5.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier

DT = 0.1


def rule_based_score(rep):
    x, y, v, a = (rep[..., i] for i in range(4))
    dp = np.hypot(np.diff(x, axis=1, prepend=x[:, :1]), np.diff(y, axis=1, prepend=y[:, :1]))
    jump = np.maximum(0.0, dp - (v * DT + 2.0)) / 2.0
    acc = (np.maximum(0, a - 4.5) + np.maximum(0, -8.0 - a)) / 1.0
    dvdt = np.diff(v, axis=1, prepend=v[:, :1]) / DT
    acc_fd = (np.maximum(0, dvdt - 4.5) + np.maximum(0, -8.0 - dvdt)) / 1.0
    spd = np.maximum(0, v - 70.0) + np.maximum(0, -v)
    s = jump + acc + acc_fd + spd
    s[:, 0] = 0.0
    return s


class _LSTMAE(nn.Module):
    def __init__(self, d_in=8, h=32):
        super().__init__()
        self.enc = nn.LSTM(d_in, h, batch_first=True)
        self.dec = nn.LSTM(h, h, batch_first=True)
        self.out = nn.Linear(h, d_in)

    def forward(self, x):
        _, (hT, _) = self.enc(x)
        rep = hT[-1].unsqueeze(1).repeat(1, x.shape[1], 1)
        y, _ = self.dec(rep)
        return self.out(y)


class LSTMAE:
    W = 20

    def fit(self, feats, seed, epochs=6, batch=256, lr=2e-3, max_windows=60_000):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        f = feats.reshape(-1, feats.shape[-1])
        self.mu, self.sd = f.mean(0), f.std(0) + 1e-3
        fn = (feats - self.mu) / self.sd
        n, T, d = fn.shape
        starts = [(e, t) for e in range(n) for t in range(0, T - self.W + 1, 5)]
        sel = rng.choice(len(starts), min(max_windows, len(starts)), replace=False)
        X = np.stack([fn[starts[i][0], starts[i][1]:starts[i][1] + self.W] for i in sel])
        X = torch.from_numpy(X.astype(np.float32))
        self.net = _LSTMAE(d)
        opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        for _ in range(epochs):
            perm = torch.randperm(len(X))
            for i in range(0, len(X), batch):
                xb = X[perm[i:i + batch]]
                loss = ((self.net(xb) - xb) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        self.net.eval()
        return self

    @torch.no_grad()
    def score(self, feats, t_from=19):
        fn = ((feats - self.mu) / self.sd).astype(np.float32)
        n, T, d = fn.shape
        out = np.zeros((n, T), np.float32)
        ts = list(range(t_from, T))
        for e0 in range(0, n, 256):
            blk = torch.from_numpy(fn[e0:e0 + 256])
            wins = torch.stack([blk[:, t - self.W + 1:t + 1] for t in ts], 1)  # b,nt,W,d
            b, nt = wins.shape[:2]
            rec = self.net(wins.reshape(b * nt, self.W, d))
            err = ((rec - wins.reshape(b * nt, self.W, d)) ** 2).mean((1, 2))
            out[e0:e0 + b, t_from:] = err.reshape(b, nt).numpy()
        return out


def window_stats(feats, w=10):
    """Causal window mean / std / last / max|diff| of each feature."""
    n, T, d = feats.shape
    pad = np.concatenate([np.repeat(feats[:, :1], w - 1, 1), feats], 1)
    win = np.lib.stride_tricks.sliding_window_view(pad, w, axis=1)  # n,T,d,w
    mean = win.mean(-1)
    std = win.std(-1)
    dmax = np.abs(np.diff(win, axis=-1)).max(-1)
    return np.concatenate([feats, mean, std, dmax], -1).astype(np.float32)


class SupervisedGBM:
    def fit(self, X_benign, X_attack, seed, max_rows=150_000):
        rng = np.random.default_rng(seed)
        Xb = X_benign[rng.choice(len(X_benign), min(max_rows, len(X_benign)), replace=False)]
        Xa = X_attack[rng.choice(len(X_attack), min(max_rows, len(X_attack)), replace=False)]
        X = np.concatenate([Xb, Xa])
        y = np.r_[np.zeros(len(Xb)), np.ones(len(Xa))]
        self.clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1,
                                                  random_state=seed)
        self.clf.fit(X, y)
        return self

    def score(self, feats_ws):
        n, T, d = feats_ws.shape
        p = self.clf.predict_proba(feats_ws.reshape(-1, d))[:, 1]
        return p.reshape(n, T)
