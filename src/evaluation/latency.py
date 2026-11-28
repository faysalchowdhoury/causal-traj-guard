"""
CausalTraj-Guard -- RSU streaming latency benchmark.

Authors: Faysal A. Chowdhoury and Lu Sun (Rochester Institute of Technology)

Times one 10 Hz RSU update for N simultaneous vehicles taken from real NGSIM
frames: recurrent Mamba step (all vehicles batched), EKF predict/update,
all-to-all pairwise geometry (O(N^2)) for leader/follower and visibility,
residuals r2-r4 and the conformal decision.  CPU only, single process.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from ..models.mamba_ekf import H, _f_jac
from ..models.causal_verifier import cf_accel


@torch.no_grad()
def rsu_frame_latency(model, states_hist, feats_hist, theta, n_rep=30, warm=5):
    """states_hist (N, W, 4) recent BSMs, feats_hist (N, W, 8) features.
    Returns per-frame latency samples in ms for one RSU update of N vehicles."""
    N = states_hist.shape[0]
    cache = model.enc.init_cache(N)
    f_mu, f_sd = model.f_mu, model.f_sd
    W = feats_hist.shape[1]
    # warm the recurrent state with real history (not timed)
    for t in range(W - 1):
        z, cache = model.enc.step((torch.from_numpy(feats_hist[:, t]) - f_mu) / f_sd, cache)
    x = torch.zeros(N, 5)
    x[:, 2] = torch.from_numpy(states_hist[:, -2, 2])
    x[:, 4] = torch.from_numpy(states_hist[:, -2, 3])
    P = torch.eye(5).repeat(N, 1, 1)
    q0 = torch.exp(model.log_q0)
    R = torch.diag_embed(torch.exp(model.log_r)).expand(N, 4, 4)
    Hm = H.expand(N, 4, 5)
    cur = states_hist[:, -1]
    times = []
    for rep in range(n_rep + warm):
        t0 = time.perf_counter()
        # 1) Mamba streaming step + Q_t from z_kin
        f = (torch.from_numpy(feats_hist[:, -1]) - f_mu) / f_sd
        z, c2 = model.enc.step(f, cache)
        zk = model.sub.Uk(z)
        qs = torch.exp(torch.clamp(model.q_head(zk), -4, 4))
        # 2) EKF predict / update -> r1
        xp, Fm = _f_jac(x)
        Pp = Fm @ P @ Fm.transpose(1, 2) + torch.diag_embed(q0 * qs)
        meas = torch.from_numpy(cur).float()
        nu = meas - xp @ H.T
        S = Hm @ Pp @ Hm.transpose(1, 2) + R
        sol = torch.linalg.solve(S, nu.unsqueeze(-1)).squeeze(-1)
        r1 = torch.sqrt((nu * sol).sum(-1).clamp(min=0)).numpy()
        # 3) all-to-all geometry: pairwise offsets, leader/follower, visibility
        px, py, v, a = cur[:, 0], cur[:, 1], cur[:, 2], cur[:, 3]
        dx = px[None, :] - px[:, None]
        dy = py[None, :] - py[:, None]
        dist = np.hypot(dx, dy)
        np.fill_diagonal(dist, np.inf)
        within = dist <= 150.0
        same = within & (np.abs(dy) < 1.8)
        ahead = np.where(same & (dx > 0), dx, np.inf)
        li = ahead.argmin(1)
        has_l = np.isfinite(ahead[np.arange(N), li])
        adj = within & (np.abs(dy) >= 1.8) & (np.abs(dy) < 5.5)
        vis_cost = np.where(same | adj, np.abs(dx), np.inf)
        k = min(6, N - 1)
        vis = np.argpartition(vis_cost, k - 1, axis=1)[:, :k]
        # 4) r2 envelope, r3 IDM (vectorised), r4 graph residual
        r2 = np.maximum(0, a - 4.5) + np.maximum(0, -8 - a)
        s = np.where(has_l, ahead[np.arange(N), li] - 4.5, 1e6)
        r3 = np.abs(a - np.where(has_l, cf_accel(theta, v, v - v[li], s), 0.0))
        det = cur[vis, :2] + 0.0
        r4 = np.minimum(np.hypot(det[..., 0] - px[:, None], det[..., 1] - py[:, None]).min(1), 8.0)
        r = np.stack([r1, r2, r3, r4], 1)
        score = np.linalg.norm(r, axis=1)
        _ = score > 1.0
        elapsed = (time.perf_counter() - t0) * 1000.0
        if rep >= warm:
            times.append(elapsed)
    return np.asarray(times)
