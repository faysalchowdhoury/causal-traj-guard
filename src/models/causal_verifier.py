"""
CausalTraj-Guard -- kinematic-causal and all-to-all consistency engine.

Authors: Faysal A. Chowdhoury and Lu Sun (Rochester Institute of Technology)

Residual vector r_t = [r1, r2, r3, r4] for every target BSM:
  r1  EKF innovation Mahalanobis distance (from mamba_ekf, z_kin-conditioned)
  r2  single-vehicle physical envelope: longitudinal acceleration outside
      [-8.0, +4.5] m/s^2, speed-derivative vs reported acceleration, reported
      speed vs displacement-implied speed, lateral jerk and yaw-rate /
      curvature consistency
  r3  car-following causal residual: linearised Intelligent Driver Model
      (Helly form) with fitted reaction delay tau, evaluated (i) for the target against its reported leader
      and (ii) for the target's real follower against the target as leader,
      plus a physical overlap (negative-gap) term
  r4  RSU visibility-graph residual: for every neighbour that should see the
      target given the *reported* geometry, distance from the claimed
      position to the nearest return of that neighbour's ranging sensor
      (capped at G); colluding Sybil neighbours return perfect agreement.

Neighbour ranging returns are NOT part of NGSIM.  They are generated from
the true NGSIM positions of the vehicles each neighbour can see
(src/data/ngsim.py visibility table) with additive Gaussian noise
(sigma = 0.3 m per axis) and a 2 % miss probability.  This is a stated
modelling assumption of the paper.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from ..data.scenes import leader_follower, gather_slot

DT = 0.1
A_MIN, A_MAX = -8.0, 4.5
SIGMA_RANGE = 0.3
P_MISS = 0.02
GATE = 8.0


def _hinge(x, lo, hi):
    return np.maximum(0.0, x - hi) + np.maximum(0.0, lo - x)


def _smooth(x, k=5):
    """Causal moving average along axis 1."""
    c = np.cumsum(np.pad(x, ((0, 0), (k, 0)), mode="edge"), axis=1)
    return (c[:, k:] - c[:, :-k]) / k


# ------------------------------------------------------------------ r2 ----
def envelope_components(rep):
    x, y, v, a = (rep[..., i] for i in range(4))
    k = 5
    dvdt = np.diff(v, axis=1, prepend=v[:, :1]) / DT
    e_acc = _hinge(a, A_MIN, A_MAX) + _hinge(_smooth(dvdt, 3), A_MIN, A_MAX)
    e_va = np.abs(_smooth(dvdt, 3) - _smooth(a, 3))
    xp = np.pad(x, ((0, 0), (k, 0)), mode="edge")[:, :-k]
    yp = np.pad(y, ((0, 0), (k, 0)), mode="edge")[:, :-k]
    disp_speed = np.hypot(x - xp, y - yp) / (k * DT)
    e_sd = np.abs(disp_speed - _smooth(v, k))
    vy = _smooth(np.diff(y, axis=1, prepend=y[:, :1]) / DT, k)
    ay = np.diff(vy, axis=1, prepend=vy[:, :1]) / DT
    jy = np.diff(_smooth(ay, k), axis=1, prepend=ay[:, :1]) / DT
    e_jerk = np.abs(jy)
    vx = np.maximum((x - xp) / (k * DT), 0.1)
    psi = np.arctan2(y - yp, np.maximum(x - xp, 1e-3))
    yaw = np.diff(psi, axis=1, prepend=psi[:, :1]) / DT
    kappa = np.where(vx > 3.0, np.abs(yaw) / vx, 0.0)
    e_curv = _hinge(kappa, -np.inf, 0.02)
    comps = np.stack([e_acc, e_va, e_sd, e_jerk, e_curv], -1)
    comps[:, :k + 2] = 0.0
    return comps


# ------------------------------------------------------------------ r3 ----
def smooth_acc(v, k=5):
    """Causal velocity-derived acceleration (v_t - v_{t-k}) / (k dt).  The raw
    NGSIM v_Acc field is clipped at +-3.41 m/s^2 and too noisy for IDM."""
    vp = np.pad(v, [(0, 0)] * (v.ndim - 1) + [(k, 0)], mode="edge")
    return (v - vp[..., :-k]) / (k * DT) if v.ndim == 2 else None


def idm_accel(theta, v, dv, s):
    a_max, b, v0, T, s0 = theta
    s_star = s0 + np.maximum(0.0, v * T + v * dv / (2 * np.sqrt(a_max * b)))
    s = np.maximum(s, 0.5)
    return a_max * (1 - (np.maximum(v, 0) / v0) ** 4 - (s_star / s) ** 2)


def _pairs(scene):
    """Target-as-follower relation per frame (reported geometry)."""
    rep = scene["rep"]
    li, fi = leader_follower(rep, scene["nb"], scene["nb_vid"])
    lead = gather_slot(scene["nb"], li)
    llen = gather_slot(scene["nb_len"], li)
    s = lead[..., 0] - llen - rep[..., 0]
    dv = rep[..., 2] - lead[..., 2]
    return li, fi, s, dv


def cf_accel(coef, v, dv, s):
    """Linearised IDM (Helly stimulus-response) car-following law:
    a = c_dv * (v_lead - v) + c_s * s + c_v * v + c_0.
    It is the first-order expansion of the IDM acceleration around the
    equilibrium gap s_e(v); a globally fitted nonlinear IDM did not beat a
    zero predictor on NGSIM 10 Hz data (see fit_idm diagnostics)."""
    c_dv, c_s, c_v, c0 = coef
    return c_dv * (-dv) + c_s * np.clip(s, -10, 100) + c_v * v + c0


def fit_idm(scene, max_points=300_000, seed=0):
    """Fit the reaction delay tau and the linearised IDM on benign train pairs
    (OLS), and record the nonlinear-IDM and zero-predictor RMS for reference."""
    rep = scene["rep"]
    li, _, s, dv = _pairs(scene)
    A = smooth_acc(rep[..., 2])
    rng = np.random.default_rng(seed)
    best, diag = None, []
    T = rep.shape[1]
    for tau in range(0, 16):
        m = (li[:, :T - tau] >= 0) & (s[:, :T - tau] > 0.5) & (s[:, :T - tau] < 80)
        idx = np.flatnonzero(m.ravel())
        if len(idx) > max_points:
            idx = rng.choice(idx, max_points, replace=False)
        V, DV, G = (q[:, :T - tau].ravel()[idx] for q in (rep[..., 2], dv, s))
        Y = A[:, tau:].ravel()[idx]
        X = np.c_[-DV, np.clip(G, -10, 100), V, np.ones_like(G)]
        coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
        rms = float(np.sqrt(((X @ coef - Y) ** 2).mean()))
        diag.append(dict(tau_frames=tau, rms=rms))
        if best is None or rms < best["rms"]:
            best = dict(coef=coef.tolist(), tau_frames=tau, rms=rms,
                        rms_zero=float(np.sqrt((Y ** 2).mean())), n_points=int(len(idx)))
    # reference: nonlinear IDM least squares at the selected delay
    tau = best["tau_frames"]
    m = (li[:, :T - tau] >= 0) & (s[:, :T - tau] > 3) & (s[:, :T - tau] < 60) & (rep[:, :T - tau, 2] > 2)
    V, DV, G = (q[:, :T - tau][m] for q in (rep[..., 2], dv, s))
    Y = A[:, tau:][m]
    r = least_squares(lambda th: idm_accel(th, V, DV, G) - Y, x0=[1.0, 1.5, 30.0, 1.2, 2.0],
                      bounds=([0.1, 0.1, 10.0, 0.1, 0.5], [6.0, 8.0, 45.0, 3.0, 8.0]))
    best["nonlinear_idm"] = dict(theta=r.x.tolist(), rms=float(np.sqrt((r.fun ** 2).mean())),
                                 rms_zero=float(np.sqrt((Y ** 2).mean())))
    best["tau_scan"] = diag
    return best


def idm_residual(scene, idm):
    th, tau = np.asarray(idm["coef"]), idm["tau_frames"]
    rep, nb, nb_vid, nb_len = scene["rep"], scene["nb"], scene["nb_vid"], scene["nb_len"]
    n, T, _ = rep.shape
    li, fi, s, dv = _pairs(scene)
    free = (li < 0)
    pred_self = np.where(free, 0.0, cf_accel(th, rep[..., 2], dv, s))
    e_lead = np.zeros((n, T))
    a_self = smooth_acc(rep[..., 2])
    e_lead[:, tau:] = a_self[:, tau:] - pred_self[:, :T - tau]
    # follower-side: does the real follower react to the claimed target?
    fol = gather_slot(nb, fi)
    fvid = gather_slot(nb_vid[..., None], fi, fill=-1)[..., 0]
    s_f = rep[..., 0] - scene["tgt_len"][:, None] - fol[..., 0]
    pred_f = cf_accel(th, fol[..., 2], fol[..., 2] - rep[..., 2], s_f)
    e_fol = np.zeros((n, T))
    if tau > 0:
        vid_then = fvid[:, :T - tau]
        match = (nb_vid[:, tau:] == vid_then[..., None]) & (vid_then[..., None] >= 0)
        has = match.any(-1)
        a_now = np.take_along_axis(scene["nb_acc"][:, tau:], match.argmax(-1)[..., None], -1)[..., 0]
        e_fol[:, tau:] = np.where(has, a_now - pred_f[:, :T - tau], 0.0)
    else:
        e_fol = np.where(fi >= 0, gather_slot(scene["nb_acc"], fi) - pred_f, 0.0)
    overlap = np.where(li >= 0, np.maximum(0.0, -s), 0.0) + \
        np.where(fi >= 0, np.maximum(0.0, -s_f), 0.0)
    r3 = np.maximum(np.abs(e_lead), np.abs(e_fol)) + overlap
    r3[:, :tau + 1] = 0.0
    return np.clip(r3, 0, 50.0)


# ------------------------------------------------------------------ r4 ----
def visible_slots(rep, nb, nb_vid, rng_max=100.0):
    """Up to 6 neighbour slots that should observe the target (reported geometry)."""
    dx = nb[..., 0] - rep[..., None, 0]
    dy = nb[..., 1] - rep[..., None, 1]
    present = nb_vid != -1
    adx = np.abs(dy)
    out = []
    for lane_mask, sign in [
        (adx < 1.8, 1), (adx < 1.8, -1),
        ((adx >= 1.8) & (adx < 5.5) & (dy > 0), 1),
        ((adx >= 1.8) & (adx < 5.5) & (dy > 0), -1),
        ((adx >= 1.8) & (adx < 5.5) & (dy < 0), 1),
        ((adx >= 1.8) & (adx < 5.5) & (dy < 0), -1),
    ]:
        ok = present & lane_mask & (sign * dx > 0) & (np.abs(dx) <= rng_max)
        cost = np.where(ok, np.abs(dx), np.inf)
        j = np.argmin(cost, -1)
        has = np.isfinite(np.take_along_axis(cost, j[..., None], -1)[..., 0])
        out.append(np.where(has, j, -1))
    return np.stack(out, -1)  # n,T,6


def graph_residual(scene, rng):
    b = scene["block"]
    rep = scene["rep"]
    vs = visible_slots(rep, scene["nb"], scene["nb_vid"])       # n,T,6
    n, T, _ = vs.shape
    row = np.take_along_axis(scene["nb_row"], np.maximum(vs, 0), -1)
    vid = np.take_along_axis(scene["nb_vid"], np.maximum(vs, 0), -1)
    used = vs >= 0
    fake = used & (vid == -2)
    real = used & (row >= 0)
    det_rows = b.vis[np.maximum(row, 0)]                      # n,T,6,6
    det_ok = (det_rows >= 0) & real[..., None]
    det_ok &= rng.random(det_ok.shape) >= P_MISS
    dxy = np.stack([b.x[np.maximum(det_rows, 0)], b.y[np.maximum(det_rows, 0)]], -1)
    dxy = dxy + rng.normal(0, SIGMA_RANGE, dxy.shape)
    d = np.hypot(dxy[..., 0] - rep[:, :, None, None, 0],
                 dxy[..., 1] - rep[:, :, None, None, 1])
    d = np.where(det_ok, d, np.inf).min(-1)
    res = np.where(real, np.minimum(d, GATE), 0.0)
    res = np.where(fake, 0.0, res)
    cnt = used.sum(-1)
    return np.where(cnt > 0, res.sum(-1) / np.maximum(cnt, 1), 0.0)


# ------------------------------------------------------- full residual ----
def residuals(scene, r1, idm, env_scale, rng):
    comps = envelope_components(scene["rep"])
    r2 = (comps / env_scale).sum(-1)
    r3 = idm_residual(scene, idm)
    r4 = graph_residual(scene, rng)
    return np.stack([r1, r2, r3, r4], -1).astype(np.float32)


def envelope_scale(train_scene):
    comps = envelope_components(train_scene["rep"])[:, 20:]
    return np.percentile(comps.reshape(-1, comps.shape[-1]), 99, axis=0) + 1e-3


class ResidualCombiner:
    """S_t = || Sigma^{-1/2} r_t ||_2 with Sigma the (shrunk) second-moment
    matrix of benign calibration residuals; smoothed by a causal 5-frame mean."""

    def __init__(self, dims=(0, 1, 2, 3), shrink=0.1, window=5):
        self.dims, self.shrink, self.window = list(dims), shrink, window

    def fit(self, r, mask):
        x = r[..., self.dims][mask]
        M = x.T @ x / len(x)
        M = (1 - self.shrink) * M + self.shrink * np.diag(np.diag(M))
        w, V = np.linalg.eigh(M)
        self.W = V @ np.diag(1 / np.sqrt(np.maximum(w, 1e-9))) @ V.T
        return self

    def score(self, r):
        s = np.linalg.norm(r[..., self.dims] @ self.W.T, axis=-1)
        return _smooth(s, self.window)
