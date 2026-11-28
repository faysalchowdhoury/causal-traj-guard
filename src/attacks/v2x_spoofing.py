"""
CausalTraj-Guard -- zero-shot V2X misbehaviour injection on real NGSIM traces.

Authors: Faysal A. Chowdhoury and Lu Sun (Rochester Institute of Technology)

All attacks act on the *reported* BSM stream of one target per episode;
neighbour BSMs and neighbour ranging returns stay physically true.  The
onset is frame T0 = 40 (4 s of benign history).  Attacks are never seen by
the unsupervised detectors during training or calibration.

  1 offset   constant or ramped position offset, |dp| ~ U[2, 15] m
  2 kinematic phantom braking / acceleration injected into (v, a) only
  3 replay   the vehicle's own BSMs from L ~ U[2, 4] s earlier, re-anchored
             so the onset is position-continuous
  4 ghost    non-existent vehicle (copy of a real host's kinematics) inserted
             as leader / follower / adjacent; optionally a colluding Sybil
  5 creep    slow self-consistent drift (position and velocity agree) that
             reaches a final magnitude M over 6 s
"""
from __future__ import annotations

import numpy as np

from ..data.scenes import leader_follower, gather_slot

T0 = 40
ATTACKS = ["offset", "kinematic", "replay", "ghost", "creep"]
ATTACK_NAMES = {
    "offset": "Position offset",
    "kinematic": "Vel./acc. falsification",
    "replay": "Trajectory replay",
    "ghost": "Ghost / Sybil",
    "creep": "Stealthy creep",
}


def _copy(scene):
    out = dict(scene)
    for k in ("rep", "label", "nb", "nb_len", "nb_acc", "nb_vid", "nb_row"):
        out[k] = scene[k].copy()
    return out


def _unit(rng, n):
    """Random direction: 1/3 longitudinal, 1/3 lateral, 1/3 oblique."""
    kind = rng.integers(0, 3, n)
    ang = rng.uniform(0, 2 * np.pi, n)
    ux = np.where(kind == 0, rng.choice([-1.0, 1.0], n),
                  np.where(kind == 1, 0.0, np.cos(ang)))
    uy = np.where(kind == 0, 0.0,
                  np.where(kind == 1, rng.choice([-1.0, 1.0], n), np.sin(ang)))
    return ux, uy


def offset(scene, rng, mag=None):
    s = _copy(scene)
    n, T, _ = s["rep"].shape
    m = rng.uniform(2.0, 15.0, n) if mag is None else np.full(n, mag)
    ux, uy = _unit(rng, n)
    ramp = rng.random(n) < 0.5
    dur = rng.integers(20, 51, n)
    t = np.arange(T)[None, :] - T0
    prof = np.where(ramp[:, None], np.clip((t + 1) / dur[:, None], 0, 1),
                    (t >= 0).astype(float))
    prof = np.where(t >= 0, prof, 0.0)
    s["rep"][..., 0] += (m * ux)[:, None] * prof
    s["rep"][..., 1] += (m * uy)[:, None] * prof
    s["label"][:, T0:] = True
    s["params"] = dict(mag=m)
    return s


def kinematic(scene, rng):
    s = _copy(scene)
    n, T, _ = s["rep"].shape
    brake = rng.random(n) < 0.5
    a_ph = np.where(brake, rng.uniform(-6.0, -3.0, n), rng.uniform(2.0, 4.0, n))
    dur = rng.integers(10, 31, n)  # 1-3 s
    t = np.arange(T)[None, :] - T0
    active = (t >= 0) & (t < dur[:, None])
    da = np.where(active, a_ph[:, None], 0.0)
    dv = np.cumsum(da, axis=1) * 0.1
    v_new = s["rep"][..., 2] + dv
    v_new = np.maximum(v_new, 0.0)
    s["rep"][..., 2] = v_new
    s["rep"][..., 3] += da
    s["label"][:, T0:] = True
    s["params"] = dict(a_ph=a_ph)
    return s


def replay(scene, rng):
    s = _copy(scene)
    n, T, _ = s["rep"].shape
    L = rng.integers(20, 41, n)
    true = scene["rep"]
    i = np.arange(n)
    for t in range(T0, T):
        src = t - L
        s["rep"][i, t, 2:] = true[i, src, 2:]
        for d in (0, 1):
            anchor = true[i, T0, d] - true[i, T0 - L, d]
            s["rep"][i, t, d] = true[i, src, d] + anchor
    s["label"][:, T0:] = True
    s["params"] = dict(lag=L)
    return s


def creep(scene, rng, mag=None):
    s = _copy(scene)
    n, T, _ = s["rep"].shape
    m = rng.uniform(1.5, 5.0, n) if mag is None else np.full(n, mag)
    ux, uy = _unit(rng, n)
    horizon = 60
    t = np.arange(T)[None, :] - T0
    prof = np.clip(t / horizon, 0, 1)
    rate = np.where((t >= 0) & (t < horizon), 1.0 / (horizon * 0.1), 0.0)
    s["rep"][..., 0] += (m * ux)[:, None] * prof
    s["rep"][..., 1] += (m * uy)[:, None] * prof
    # self-consistent: reported speed carries the longitudinal drift rate
    s["rep"][..., 2] += (m * ux)[:, None] * rate
    s["label"][:, T0:] = True
    s["params"] = dict(mag=m)
    return s


def ghost(scene, rng):
    """Turn each episode's target (the *host*) into a ghost injection."""
    s = _copy(scene)
    n, T, _ = s["rep"].shape
    K = s["nb"].shape[2]
    host = scene["rep"]
    L = scene["tgt_len"]
    li, fi = leader_follower(host, scene["nb"], scene["nb_vid"])
    lead = gather_slot(scene["nb"], li)
    llen = gather_slot(scene["nb_len"], li)
    fol = gather_slot(scene["nb"], fi)
    g_lead = np.where(li >= 0, lead[..., 0] - llen - host[..., 0], -1.0).min(1)
    g_fol = np.where(fi >= 0, host[..., 0] - L[:, None] - fol[..., 0], -1.0).min(1)
    mode = np.empty(n, object)
    dx1 = np.zeros(n)
    dy1 = np.zeros(n)
    dx2 = np.full(n, np.nan)
    sybil_coin = rng.random(n) < 0.5
    side = rng.choice([-1.0, 1.0], n)
    for e in range(n):
        if g_lead[e] >= 2 * L[e] + 12 and sybil_coin[e]:
            g = g_lead[e]
            dx1[e] = L[e] + (g - 2 * L[e]) / 3
            dx2[e] = 2 * L[e] + 2 * (g - 2 * L[e]) / 3
            mode[e] = "sybil_leader"
        elif g_lead[e] >= L[e] + 8:
            dx1[e] = (g_lead[e] + L[e]) / 2
            mode[e] = "leader"
        elif g_fol[e] >= L[e] + 8:
            dx1[e] = -(L[e] + (g_fol[e] - L[e]) / 2)
            mode[e] = "follower"
        else:
            dx1[e] = rng.uniform(-3, 3)
            dy1[e] = side[e] * 3.66
            mode[e] = "adjacent"
    s["rep"] = host.copy()
    s["rep"][..., 0] += dx1[:, None]
    s["rep"][..., 1] += dy1[:, None]
    # the real host becomes an ordinary neighbour (slot K-2)
    s["nb"][:, :, K - 2] = host
    s["nb_len"][:, :, K - 2] = L[:, None]
    s["nb_acc"][:, :, K - 2] = scene["block"].acc_s[scene["tgt_row"]]
    s["nb_vid"][:, :, K - 2] = scene["block"].vid[scene["tgt_row"]]
    s["nb_row"][:, :, K - 2] = scene["tgt_row"]
    syb = ~np.isnan(dx2)
    if syb.any():
        g2 = host[syb].copy()
        g2[..., 0] += dx2[syb][:, None]
        s["nb"][syb, :, K - 1] = g2
        s["nb_len"][syb, :, K - 1] = L[syb][:, None]
        s["nb_vid"][syb, :, K - 1] = -2
        s["nb_row"][syb, :, K - 1] = -1
    s["label"][:] = True
    s["ghost"] = True
    s["params"] = dict(mode=mode)
    return s


def apply(name, scene, rng, **kw):
    return dict(offset=offset, kinematic=kinematic, replay=replay,
                ghost=ghost, creep=creep)[name](scene, rng, **kw)
