"""
CausalTraj-Guard -- NGSIM preprocessing, scene graph and leakage-free splits.

Authors: Faysal A. Chowdhoury and Lu Sun (Rochester Institute of Technology)

Raw NGSIM rows are converted to SI units (x = longitudinal = Local_Y,
y = lateral = Local_X, metres).  Tracks are re-segmented whenever the 10 Hz
frame sequence or the position is discontinuous, so that vehicle-ID reuse
across NGSIM time periods can never merge two physical vehicles.

For every row (vehicle i at frame t) we precompute
  * nbr[r, :K]  -- row indices of the K nearest other vehicles (<= 150 m),
  * vis[r, :6]  -- row indices of the vehicles that i's own forward/rear
                   ranging sensor can see (same-lane immediate leader and
                   follower, nearest front/rear vehicle in each adjacent lane,
                   all within SENSOR_RANGE).  This is the visibility graph used
                   by the all-to-all RSU consistency residual r4.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

FT = 0.3048
DT = 0.1
K_NBR = 20
RSU_RADIUS = 150.0
SENSOR_RANGE = 100.0
SAME_LANE = 1.8          # |dy| < 1.8 m  -> same lane (12 ft lanes)
ADJ_LANE = 5.5           # 1.8 <= |dy| < 5.5 m -> adjacent lane
T_EP = 100               # 10 s episodes at 10 Hz


@dataclass
class Block:
    name: str
    t: np.ndarray        # frame index (int)
    vid: np.ndarray      # re-segmented track id (int)
    x: np.ndarray
    y: np.ndarray
    v: np.ndarray
    a: np.ndarray
    l: np.ndarray        # vehicle length (m)
    acc_s: np.ndarray    # causal velocity-derived accel per track (m/s^2)
    nbr: np.ndarray      # (N, K) row idx, -1 pad
    vis: np.ndarray      # (N, 6) row idx, -1 pad
    first_t: np.ndarray  # (N,) first frame of the row's track

    @property
    def n(self) -> int:
        return len(self.t)


def _segment_tracks(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["vehicle_id", "t"]).reset_index(drop=True)
    new = (df["vehicle_id"].diff() != 0) | (df["t"].diff() != 1) | \
          (df["x"].diff().abs() > 5.0)
    df["vid"] = np.cumsum(new.values) - 1
    return df


def load_block(csv: Path, name: str) -> Block:
    df = pd.read_csv(csv)
    df = df.drop_duplicates(["vehicle_id", "global_time"])
    t0 = df["global_time"].min()
    df["t"] = np.round((df["global_time"] - t0) / 100.0).astype(np.int64)
    df["x"] = df["local_y"] * FT
    df["y"] = df["local_x"] * FT
    df["v"] = df["v_vel"] * FT
    df["a"] = df["v_acc"] * FT
    df = _segment_tracks(df)
    vprev = df.groupby("vid")["v"].shift(5)
    vprev = vprev.fillna(df.groupby("vid")["v"].transform("first"))
    df["acc_s"] = (df["v"] - vprev) / 0.5
    df = df.sort_values(["t", "vid"]).reset_index(drop=True)
    first_t = df.groupby("vid")["t"].transform("min").values

    t = df["t"].values
    x, y = df["x"].values, df["y"].values
    n = len(df)
    nbr = -np.ones((n, K_NBR), np.int64)
    vis = -np.ones((n, 6), np.int64)
    bounds = np.flatnonzero(np.diff(t)) + 1
    starts = np.r_[0, bounds]
    ends = np.r_[bounds, n]
    for s, e in zip(starts, ends):
        m = e - s
        if m < 2:
            continue
        xs, ys = x[s:e], y[s:e]
        dx = xs[None, :] - xs[:, None]        # j relative to i
        dy = ys[None, :] - ys[:, None]
        d = np.hypot(dx, dy)
        np.fill_diagonal(d, np.inf)
        d = np.where(d <= RSU_RADIUS, d, np.inf)
        k = min(K_NBR, m - 1)
        idx = np.argpartition(d, k - 1, axis=1)[:, :k] if k < m - 1 else \
            np.argsort(d, axis=1)[:, :k]
        dd = np.take_along_axis(d, idx, 1)
        order = np.argsort(dd, axis=1)
        idx = np.take_along_axis(idx, order, 1)
        dd = np.take_along_axis(dd, order, 1)
        nbr[s:e, :k] = np.where(np.isfinite(dd), idx + s, -1)
        # sensor visibility (true geometry)
        adx = np.abs(dy)
        inrange = (np.abs(dx) <= SENSOR_RANGE) & np.isfinite(d)
        for col, (lane_mask, sign) in enumerate([
            (adx < SAME_LANE, 1), (adx < SAME_LANE, -1),
            ((adx >= SAME_LANE) & (adx < ADJ_LANE) & (dy > 0), 1),
            ((adx >= SAME_LANE) & (adx < ADJ_LANE) & (dy > 0), -1),
            ((adx >= SAME_LANE) & (adx < ADJ_LANE) & (dy < 0), 1),
            ((adx >= SAME_LANE) & (adx < ADJ_LANE) & (dy < 0), -1),
        ]):
            ok = lane_mask & inrange & (sign * dx > 0)
            cost = np.where(ok, np.abs(dx), np.inf)
            j = np.argmin(cost, axis=1)
            has = np.isfinite(cost[np.arange(m), j])
            vis[s:e, col] = np.where(has, j + s, -1)
    return Block(name, t, df["vid"].values, x, y, df["v"].values,
                 df["a"].values, df["v_length"].values * FT,
                 df["acc_s"].values, nbr, vis, first_t)


def make_episodes(b: Block, t_lo: int, t_hi: int, first_lo: int,
                  first_hi: int, stride: int, T: int = T_EP) -> np.ndarray:
    """Return (E, T) row-index windows for tracks whose first frame lies in
    [first_lo, first_hi) and whose window lies fully inside [t_lo, t_hi)."""
    order = np.lexsort((b.t, b.vid))
    vids = b.vid[order]
    bounds = np.flatnonzero(np.diff(vids)) + 1
    eps = []
    for rows in np.split(order, bounds):
        ft = b.first_t[rows[0]]
        if not (first_lo <= ft < first_hi):
            continue
        ts = b.t[rows]
        for s in range(0, len(rows) - T + 1, stride):
            w = rows[s:s + T]
            if ts[s] >= t_lo and ts[s + T - 1] < t_hi:
                eps.append(w)
    return np.asarray(eps, np.int64).reshape(-1, T)


# Chronological, vehicle-disjoint splits of the 21-min US-101 block (frames).
MIN = 600
US101_SPLITS = {
    "train": dict(t_lo=0, t_hi=9 * MIN, first_lo=0, first_hi=9 * MIN, stride=50),
    "cal": dict(t_lo=10 * MIN, t_hi=int(14.5 * MIN), first_lo=9 * MIN,
                first_hi=int(14.5 * MIN), stride=100),
    "test": dict(t_lo=int(15.5 * MIN), t_hi=21 * MIN,
                 first_lo=int(14.5 * MIN), first_hi=10 ** 9, stride=100),
}
# I-80 (congested, cross-corridor): first 2 min reserved for the optional
# corridor re-calibration study, remaining 5 min are the zero-shot test.
I80_SPLITS = {
    "recal": dict(t_lo=0, t_hi=2 * MIN, first_lo=0, first_hi=2 * MIN, stride=100),
    "test": dict(t_lo=int(2.5 * MIN), t_hi=10 ** 9, first_lo=2 * MIN,
                 first_hi=10 ** 9, stride=100),
}
