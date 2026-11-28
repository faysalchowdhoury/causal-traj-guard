"""
CausalTraj-Guard -- per-episode RSU scene tensors.

Authors: Faysal A. Chowdhoury and Lu Sun (Rochester Institute of Technology)

A *scene* holds, for n episodes of T frames, what an RSU observes about one
target message stream and its neighbourhood:

  rep      (n,T,4)  reported BSM of the target  [x, y, v, a]  (SI units)
  tgt_len  (n,)     target length (m)
  nb       (n,T,K,4) neighbour BSMs (benign, = NGSIM ground truth)
  nb_len   (n,T,K)
  nb_acc   (n,T,K)  neighbour velocity-derived acceleration (per track)
  nb_vid   (n,T,K)  track ids (-1 empty, -2 colluding Sybil)
  nb_row   (n,T,K)  row in the source Block (-1 for empty / Sybil); used to
                    look up the neighbour's own ranging detections
  label    (n,T)    1 where the target's message is adversarial

Two extra neighbour slots are reserved so a ghost attack can insert the
(real) host vehicle and a colluding Sybil without reallocating.
"""
from __future__ import annotations

import numpy as np

from .ngsim import Block

EXTRA = 2


def build_scene(b: Block, E: np.ndarray) -> dict:
    n, T = E.shape
    S = np.stack([b.x, b.y, b.v, b.a], 1).astype(np.float32)
    nr = b.nbr[E]
    K = nr.shape[-1] + EXTRA
    nb_row = -np.ones((n, T, K), np.int64)
    nb_row[..., :nr.shape[-1]] = nr
    ok = nb_row >= 0
    nb = np.zeros((n, T, K, 4), np.float32)
    nb[ok] = S[nb_row[ok]]
    nb_len = np.zeros((n, T, K), np.float32)
    nb_len[ok] = b.l[nb_row[ok]]
    nb_acc = np.zeros((n, T, K), np.float32)
    nb_acc[ok] = b.acc_s[nb_row[ok]]
    nb_vid = -np.ones((n, T, K), np.int64)
    nb_vid[ok] = b.vid[nb_row[ok]]
    return dict(
        rep=S[E].copy(), tgt_len=b.l[E[:, 0]].astype(np.float32),
        tgt_row=E, nb=nb, nb_len=nb_len, nb_acc=nb_acc, nb_vid=nb_vid, nb_row=nb_row,
        label=np.zeros((n, T), bool), block=b,
    )


def subset(scene: dict, idx: np.ndarray) -> dict:
    out = {}
    for k, v in scene.items():
        if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(scene["rep"]):
            out[k] = v[idx]
        else:
            out[k] = v
    return out


def leader_follower(rep: np.ndarray, nb: np.ndarray, nb_vid: np.ndarray,
                    max_gap: float = 100.0, same_lane: float = 1.8):
    """Leader/follower slot index (-1 if none) in *reported* geometry."""
    dx = nb[..., 0] - rep[..., None, 0]
    dy = nb[..., 1] - rep[..., None, 1]
    valid = (nb_vid != -1) & (np.abs(dy) < same_lane)
    ahead = np.where(valid & (dx > 0) & (dx < max_gap), dx, np.inf)
    behind = np.where(valid & (dx <= 0) & (dx > -max_gap), -dx, np.inf)
    li = np.argmin(ahead, -1)
    fi = np.argmin(behind, -1)
    li = np.where(np.isfinite(np.take_along_axis(ahead, li[..., None], -1)[..., 0]), li, -1)
    fi = np.where(np.isfinite(np.take_along_axis(behind, fi[..., None], -1)[..., 0]), fi, -1)
    return li, fi


def gather_slot(arr: np.ndarray, idx: np.ndarray, fill=0.0):
    """arr (n,T,K,...) , idx (n,T) -> (n,T,...) with fill where idx<0."""
    safe = np.maximum(idx, 0)
    ex = safe.reshape(safe.shape + (1,) * (arr.ndim - 2))
    out = np.take_along_axis(arr, ex, axis=2)[:, :, 0]
    mask = (idx < 0).reshape(idx.shape + (1,) * (arr.ndim - 3))
    return np.where(mask, fill, out)


def frame_features(scene: dict) -> np.ndarray:
    """Per-frame single-vehicle features shared by Mamba-EKF, LSTM-AE, GBM.

    [vx_fd - v, vy_fd, v, a, dv/dt - a, gap/10, dv_lead, has_leader]
    computed only from the reported target stream and its reported leader.
    """
    rep = scene["rep"]
    x, y, v, a = (rep[..., i] for i in range(4))
    vx = np.diff(x, axis=1, prepend=x[:, :1]) / 0.1
    vy = np.diff(y, axis=1, prepend=y[:, :1]) / 0.1
    dvdt = np.diff(v, axis=1, prepend=v[:, :1]) / 0.1
    vx[:, 0] = v[:, 0]
    dvdt[:, 0] = a[:, 0]
    li, _ = leader_follower(rep, scene["nb"], scene["nb_vid"])
    lead = gather_slot(scene["nb"], li)
    llen = gather_slot(scene["nb_len"], li)
    has = (li >= 0).astype(np.float32)
    gap = np.where(has > 0, lead[..., 0] - llen - x, 60.0)
    gap = np.clip(gap, -10.0, 60.0)
    dvl = np.where(has > 0, lead[..., 2] - v, 0.0)
    f = np.stack([vx - v, vy, v, a, dvdt - a, gap / 10.0, dvl, has], -1)
    return np.clip(f, -50, 50).astype(np.float32)
