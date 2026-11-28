"""
CausalTraj-Guard -- full 5-seed experimental protocol on real NGSIM data.

Authors: Faysal A. Chowdhoury and Lu Sun
         Department of Civil Engineering Technology, Environmental Management
         and Safety, Rochester Institute of Technology, Rochester, NY, USA

Every number written to results/ is computed here from real NGSIM US-101 and
I-80 trajectories (data/raw, hashed in data/MANIFEST.json).  Training and
calibration use benign data only; attacks are injected exclusively into
held-out test episodes.

Usage:  python run_all_experiments.py [--quick]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.attacks.v2x_spoofing import ATTACKS, apply as attack_apply
from src.data.ngsim import I80_SPLITS, US101_SPLITS, load_block, make_episodes
from src.data.scenes import (build_scene, frame_features, gather_slot,
                             leader_follower, subset)
from src.evaluation import metrics as M
from src.evaluation.latency import rsu_frame_latency
from src.models.baselines import LSTMAE, SupervisedGBM, rule_based_score, window_stats
from src.models.causal_verifier import (ResidualCombiner, envelope_components,
                                        envelope_scale, fit_idm, graph_residual,
                                        idm_residual)
from src.models.conformal import SplitConformal, recent_speed, regime_of
from src.models.mamba_ekf import infer, train_mamba_ekf

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
SEEDS = [42, 102, 202, 302, 402]
ALPHAS = [0.005, 0.01, 0.05]
ALPHA_GRID = [0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10]
CREEP_MAGS = [0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0]
METHODS = ["Rule-based (J2945/1)", "EKF-only", "LSTM-AE", "Supervised GBM",
           "CTG (No Orthogonal)", "CTG (No IDM)", "CTG (No Graph)", "CTG (Full)"]
CORRIDORS = {"us101": "US-101 (in-corridor)", "i80": "I-80 (cross-corridor)"}
CAPS = dict(train=4000, cal=1500, test=1500, i80_test=1500, i80_recal=600)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _cap(E, n, seed=0):
    if len(E) <= n:
        return E
    return E[np.sort(np.random.default_rng(seed).choice(len(E), n, replace=False))]


def style_descriptors(scene):
    rep = scene["rep"]
    li, _ = leader_follower(rep, scene["nb"], scene["nb_vid"])
    lead = gather_slot(scene["nb"], li)
    llen = gather_slot(scene["nb_len"], li)
    gap = lead[..., 0] - llen - rep[..., 0]
    th = np.where((li >= 0) & (rep[..., 2] > 1.0), np.clip(gap / np.maximum(rep[..., 2], 1.0), 0, 10), np.nan)
    has_th = np.isfinite(th).any(1)
    th_mean = np.where(has_th, np.nanmean(np.where(np.isfinite(th), th, 0), 1) * th.shape[1] / np.maximum(np.isfinite(th).sum(1), 1), 5.0)
    a_std = rep[..., 3].std(1)
    lat = np.abs(np.diff(rep[..., 1], axis=1)).mean(1) / 0.1
    return np.stack([th_mean, a_std, lat], 1)


def smooth(x, k=5):
    c = np.cumsum(np.pad(x, ((0, 0), (k, 0)), mode="edge"), axis=1)
    return (c[:, k:] - c[:, :-k]) / k


class Detectors:
    """Holds all trained detectors for one seed and scores a scene."""

    def __init__(self, seed, train, idm, env_scale, quick):
        self.seed, self.idm, self.env_scale = seed, idm, env_scale
        ep = 2 if quick else 6
        ftr = frame_features(train)
        sty = style_descriptors(train)
        self.sty_mu, self.sty_sd = sty.mean(0), sty.std(0) + 1e-6
        styn = (sty - self.sty_mu) / self.sty_sd
        self.models, self.hist = {}, {}
        for mode in ("full", "noorth", "ekf"):
            log(f"  training Mamba-EKF [{mode}]")
            self.models[mode], self.hist[mode] = train_mamba_ekf(
                mode, train["rep"], ftr, styn, seed, epochs=ep,
                log=lambda s: log(s))
        log("  training LSTM-AE")
        self.lstm = LSTMAE().fit(ftr, seed, epochs=2 if quick else 6)
        log("  training supervised GBM on attack type 1 only")
        rng = np.random.default_rng(seed + 7)
        atk = attack_apply("offset", train, rng)
        Xb = window_stats(ftr)[:, M.EVAL_FROM:].reshape(-1, 32)
        Xa = window_stats(frame_features(atk))[:, M.ONSET:].reshape(-1, 32)
        self.gbm = SupervisedGBM().fit(Xb, Xa, seed)

    def score(self, scene, rng):
        f = frame_features(scene)
        out = {}
        lat = {}
        for mode, m in self.models.items():
            o = infer(m, scene["rep"], f)
            out[f"r1_{mode}"] = o["r1"]
            if "zd" in o:
                lat[mode] = (o["zd"], o["zk"])
        comps = envelope_components(scene["rep"])
        out["r2"] = (comps / self.env_scale).sum(-1)
        out["r3"] = idm_residual(scene, self.idm)
        out["r4"] = graph_residual(scene, rng)
        out["rule"] = rule_based_score(scene["rep"])
        out["lstm"] = self.lstm.score(f)
        out["gbm"] = self.gbm.score(window_stats(f))
        out["regime"] = regime_of(recent_speed(scene["rep"]))
        return out, lat


def residual_stack(o, r1key):
    return np.stack([o[r1key], o["r2"], o["r3"], o["r4"]], -1)


class ScoreBank:
    """Turns raw detector outputs into per-method scores (fit on calibration)."""
    SPEC = {
        "CTG (Full)": ("r1_full", [0, 1, 2, 3]),
        "CTG (No Orthogonal)": ("r1_noorth", [0, 1, 2, 3]),
        "CTG (No IDM)": ("r1_full", [0, 1, 3]),
        "CTG (No Graph)": ("r1_full", [0, 1, 2]),
    }

    def fit(self, cal):
        self.comb = {}
        mask = np.zeros(cal["r2"].shape, bool)
        mask[:, M.EVAL_FROM:] = True
        for name, (k, dims) in self.SPEC.items():
            self.comb[name] = ResidualCombiner(dims).fit(residual_stack(cal, k), mask)
        return self

    def scores(self, o):
        s = {
            "Rule-based (J2945/1)": o["rule"],
            "EKF-only": smooth(o["r1_ekf"]),
            "LSTM-AE": o["lstm"],
            "Supervised GBM": o["gbm"],
        }
        for name, (k, dims) in self.SPEC.items():
            s[name] = self.comb[name].score(residual_stack(o, k))
        return s


def cal_frames(x):
    return x[:, M.EVAL_FROM:]


def subspace_stats(zd, zk, model):
    """Mean |cross-correlation| between z_driver and z_kin coordinates and
    per-sample |cos| between their lifts in R^32."""
    a = zd[:, M.EVAL_FROM:].reshape(-1, zd.shape[-1])
    b = zk[:, M.EVAL_FROM:].reshape(-1, zk.shape[-1])
    a0 = (a - a.mean(0)) / (a.std(0) + 1e-9)
    b0 = (b - b.mean(0)) / (b.std(0) + 1e-9)
    C = a0.T @ b0 / len(a0)
    with torch.no_grad():
        la, lb = model.sub.lifted(torch.from_numpy(zd), torch.from_numpy(zk))
    la, lb = la.numpy(), lb.numpy()
    cos = np.abs((la * lb).sum(-1)) / (np.linalg.norm(la, axis=-1) * np.linalg.norm(lb, axis=-1) + 1e-9)
    return float(np.abs(C).mean()), C, cos  # cos: (n,T)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    args = ap.parse_args()
    quick = args.quick
    caps = {k: (v // 10 if quick else v) for k, v in CAPS.items()}
    RES.mkdir(exist_ok=True)
    t_start = time.time()

    # ---------------------------------------------------------------- data
    log("loading real NGSIM blocks")
    us = load_block(ROOT / "data/raw/us101_p1.csv", "us101")
    i80 = load_block(ROOT / "data/raw/i80_p3.csv", "i80")
    E = {k: make_episodes(us, **v) for k, v in US101_SPLITS.items()}
    E["i80_recal"] = make_episodes(i80, **I80_SPLITS["recal"])
    E["i80_test"] = make_episodes(i80, **I80_SPLITS["test"])
    # leakage audit: vehicles (track ids) must be disjoint across US-101 splits
    vids = {k: set(us.vid[E[k][:, 0]]) for k in ("train", "cal", "test")}
    assert not (vids["train"] & vids["cal"]) and not (vids["train"] & vids["test"]) \
        and not (vids["cal"] & vids["test"]), "vehicle leakage across splits"
    t_rng = {k: (int(us.t[E[k]].min()), int(us.t[E[k]].max())) for k in ("train", "cal", "test")}
    assert t_rng["train"][1] < t_rng["cal"][0] and t_rng["cal"][1] < t_rng["test"][0]
    split_info = {k: dict(episodes_available=int(len(E[k]))) for k in E}
    E = {k: _cap(E[k], caps[k if k in caps else k]) for k in E}
    for k in E:
        split_info[k]["episodes_used"] = int(len(E[k]))
    for k in ("train", "cal", "test"):
        split_info[k]["frame_range"] = t_rng[k]
        split_info[k]["vehicles"] = len(set(us.vid[E[k][:, 0]]))
    for k in ("i80_recal", "i80_test"):
        split_info[k]["vehicles"] = len(set(i80.vid[E[k][:, 0]]))
    log("splits", json.dumps(split_info))

    S = {"train": build_scene(us, E["train"]), "cal": build_scene(us, E["cal"]),
         "us101": build_scene(us, E["test"]), "i80": build_scene(i80, E["i80_test"]),
         "i80_recal": build_scene(i80, E["i80_recal"])}

    sweep_idx = {c: np.sort(np.random.default_rng(11).choice(len(S[c]["rep"]), min(600, len(S[c]["rep"])), replace=False))
                 for c in ("us101", "i80")}
    sweep_scene = {c: subset(S[c], sweep_idx[c]) for c in ("us101", "i80")}

    data_stats = {}
    for k in ("train", "cal", "us101", "i80"):
        rep = S[k]["rep"]
        reg = regime_of(recent_speed(rep))[:, M.EVAL_FROM:]
        data_stats[k] = dict(mean_speed_mps=float(rep[..., 2].mean()),
                             frac_congested=float((reg == 0).mean()),
                             frac_transitional=float((reg == 1).mean()),
                             frac_freeflow=float((reg == 2).mean()))
    log("data stats", json.dumps(data_stats))

    log("fitting IDM car-following model on benign train pairs")
    idm = fit_idm(S["train"])
    log("IDM", idm)
    env_scale = envelope_scale(S["train"])

    # aggressive-driver label (thresholds from train only)
    sty_tr = style_descriptors(S["train"])
    a_thr = np.percentile(sty_tr[:, 1], 80)
    th_thr = np.percentile(sty_tr[:, 0], 20)
    aggressive = {k: (style_descriptors(S[k])[:, 1] >= a_thr) | (style_descriptors(S[k])[:, 0] <= th_thr)
                  for k in ("cal", "us101", "i80", "i80_recal")}

    per_seed_rows, fpr_rows, creep_rows, delay_rows, sub_rows = [], [], [], [], []
    roc_acc, pr_acc = {}, {}
    phase_rows = []
    sub_summary = {"full": [], "noorth": []}
    train_hist = {}
    lat_model = None

    for seed in args.seeds:
        log(f"=== seed {seed} ===")
        torch.manual_seed(seed)
        det = Detectors(seed, S["train"], idm, env_scale, quick)
        train_hist[seed] = det.hist
        if lat_model is None:
            lat_model = det.models["full"]
        rng = np.random.default_rng(seed)
        log("  scoring calibration set")
        cal_o, _ = det.score(S["cal"], rng)
        bank = ScoreBank().fit(cal_o)
        cal_s = bank.scores(cal_o)
        cal_reg = cal_frames(cal_o["regime"]).ravel()
        conf = {}
        for mth in METHODS:
            conf[mth] = SplitConformal(False).fit(cal_frames(cal_s[mth]).ravel(), cal_reg, ALPHA_GRID)
        conf_mond = {m: SplitConformal(True).fit(cal_frames(cal_s[m]).ravel(), cal_reg, ALPHA_GRID)
                     for m in ("CTG (Full)", "CTG (No Orthogonal)")}

        for corr in ("us101", "i80"):
            log(f"  scoring {corr} benign")
            ben_o, lat = det.score(S[corr], rng)
            ben_s = bank.scores(ben_o)
            reg = ben_o["regime"]
            # --- subspace geometry on benign test frames
            for mode in ("full", "noorth"):
                zd, zk = lat[mode]
                mc, C, cos = subspace_stats(zd, zk, det.models[mode])
                ag = aggressive[corr]
                sub_rows.append(dict(seed=seed, corridor=corr, model=mode,
                                     mean_abs_crosscorr=mc,
                                     mean_abs_cos=float(cos[:, M.EVAL_FROM:].mean()),
                                     cos_aggressive=float(cos[ag, M.EVAL_FROM:].mean()),
                                     cos_nominal=float(cos[~ag, M.EVAL_FROM:].mean())))
                if seed == args.seeds[0] and corr == "us101":
                    np.save(RES / f"crosscorr_{mode}.npy", C)
            # --- FPR calibration study (benign only)
            for mth in ("CTG (Full)", "CTG (No Orthogonal)", "EKF-only"):
                for mond in (False, True):
                    if mond and mth == "EKF-only":
                        continue
                    cobj = conf_mond[mth] if mond else conf[mth]
                    for a in ALPHA_GRID:
                        thr = cobj.threshold(a, reg)
                        alarm = (ben_s[mth] > thr)[:, M.EVAL_FROM:]
                        rg = reg[:, M.EVAL_FROM:]
                        ag = np.repeat(aggressive[corr][:, None], alarm.shape[1], 1)
                        row = dict(seed=seed, corridor=corr, method=mth,
                                   conformal="mondrian" if mond else "global",
                                   alpha=a, fpr_all=float(alarm.mean()),
                                   fpr_aggressive=float(alarm[ag].mean()),
                                   fpr_nominal=float(alarm[~ag].mean()))
                        for g, gname in enumerate(("congested", "transitional", "free-flow")):
                            mk = rg == g
                            row[f"fpr_{gname}"] = float(alarm[mk].mean()) if mk.any() else np.nan
                            row[f"n_{gname}"] = int(mk.sum())
                        fpr_rows.append(row)
            # benign-episode false-alarm rate over the same post-onset window
            # (reference level for the episode detection rate)
            ben_far = {m: float((ben_s[m][:, M.ONSET:] > conf[m].q[0.01]).any(1).mean()) for m in METHODS}
            # --- attacks
            pooled = {m: [] for m in METHODS}
            for atk in ATTACKS:
                arng = np.random.default_rng(seed * 1000 + ATTACKS.index(atk) + (0 if corr == "us101" else 500))
                a_scene = attack_apply(atk, S[corr], arng)
                a_o, _ = det.score(a_scene, rng)
                a_s = bank.scores(a_o)
                if seed == args.seeds[0] and atk in ("offset", "replay", "ghost"):
                    sel = np.random.default_rng(1).choice(len(a_o["r2"]), min(150, len(a_o["r2"])), replace=False)
                    for e in sel:
                        for t in range(M.ONSET, 100, 10):
                            phase_rows.append(dict(corridor=corr, cls=atk, r1=a_o["r1_full"][e, t],
                                                   r3=a_o["r3"][e, t], r4=a_o["r4"][e, t],
                                                   score=a_s["CTG (Full)"][e, t]))
                for mth in METHODS:
                    neg, pos = M.frame_sets(ben_s[mth], a_s[mth])
                    pooled[mth].append(pos)
                    thr = conf[mth].q[0.01]
                    met = M.detection_metrics(neg, pos, thr)
                    dl = M.detection_delay(a_s[mth], thr)
                    per_seed_rows.append(dict(seed=seed, corridor=corr, attack=atk, method=mth,
                                              **met, detect_rate=dl["detect_rate"],
                                              delay_ms_median=dl["delay_ms_median"],
                                              delay_ms_mean=dl["delay_ms_mean"],
                                              benign_episode_alarm_rate=ben_far[mth]))
                    for d in dl["delays_ms"]:
                        delay_rows.append(dict(seed=seed, corridor=corr, attack=atk, method=mth, delay_ms=d))
                    g, tpr = M.roc_points(neg, pos)
                    roc_acc.setdefault((corr, atk, mth), []).append(tpr)
                    rg_, prec = M.pr_points(neg, pos)
                    pr_acc.setdefault((corr, atk, mth), []).append(prec)
            if seed == args.seeds[0]:
                sel = np.random.default_rng(2).choice(len(ben_o["r2"]), min(300, len(ben_o["r2"])), replace=False)
                for e in sel:
                    for t in range(M.ONSET, 100, 10):
                        phase_rows.append(dict(corridor=corr,
                                               cls="benign-" + ("congested" if reg[e, t] == 0 else "other"),
                                               r1=ben_o["r1_full"][e, t], r3=ben_o["r3"][e, t],
                                               r4=ben_o["r4"][e, t], score=ben_s["CTG (Full)"][e, t]))
            for mth in METHODS:
                neg = ben_s[mth][:, M.EVAL_FROM:].ravel()
                pos = np.concatenate(pooled[mth])
                met = M.detection_metrics(neg, pos, conf[mth].q[0.01])
                per_seed_rows.append(dict(seed=seed, corridor=corr, attack="all", method=mth, **met,
                                          benign_episode_alarm_rate=ben_far[mth]))

            # --- stealthy-creep magnitude sweep
            for mag in CREEP_MAGS:
                crng = np.random.default_rng(seed * 7 + int(mag * 10) + (0 if corr == "us101" else 3))
                c_scene = attack_apply("creep", sweep_scene[corr], crng, mag=mag)
                c_o, _ = det.score(c_scene, rng)
                c_s = bank.scores(c_o)
                for mth in METHODS:
                    thr = conf[mth].q[0.01]
                    dl = M.detection_delay(c_s[mth], thr)
                    far_sw = float((ben_s[mth][sweep_idx[corr]][:, M.ONSET:] > thr).any(1).mean())
                    neg, pos = M.frame_sets(ben_s[mth][sweep_idx[corr]], c_s[mth])
                    creep_rows.append(dict(seed=seed, corridor=corr, magnitude_m=mag, method=mth,
                                           detect_rate=dl["detect_rate"],
                                           benign_episode_alarm_rate=far_sw,
                                           tpr_at_1fpr=M.tpr_at_fpr(neg, pos, 0.01)))

        # --- corridor re-calibration (I-80 benign recal block, Full only)
        rc_o, _ = det.score(S["i80_recal"], rng)
        rc_s = bank.scores(rc_o)
        i80_o, _ = det.score(S["i80"], rng)
        i80_s = bank.scores(i80_o)
        for mth in ("CTG (Full)", "CTG (No Orthogonal)"):
            cobj = SplitConformal(False).fit(cal_frames(rc_s[mth]).ravel(),
                                             cal_frames(rc_o["regime"]).ravel(), ALPHA_GRID)
            for a in ALPHA_GRID:
                alarm = (i80_s[mth] > cobj.q[a])[:, M.EVAL_FROM:]
                ag = np.repeat(aggressive["i80"][:, None], alarm.shape[1], 1)
                fpr_rows.append(dict(seed=seed, corridor="i80", method=mth, conformal="recalibrated-i80",
                                     alpha=a, fpr_all=float(alarm.mean()),
                                     fpr_aggressive=float(alarm[ag].mean()),
                                     fpr_nominal=float(alarm[~ag].mean())))
        pd.DataFrame(per_seed_rows).to_csv(RES / "per_seed_metrics.csv", index=False)
        log(f"  seed {seed} done ({(time.time() - t_start) / 60:.1f} min elapsed)")

    # ------------------------------------------------------------ latency
    log("latency benchmark")
    lat_rows = []
    # densest real I-80 frame whose vehicles all have >= 20 frames of history
    order = np.lexsort((i80.t, i80.vid))
    pos_in_track = np.empty(i80.n, np.int64)
    vs = i80.vid[order]
    starts = np.r_[0, np.flatnonzero(np.diff(vs)) + 1]
    run = np.arange(i80.n) - np.repeat(starts, np.diff(np.r_[starts, i80.n]))
    pos_in_track[order] = run
    rank_of = np.empty(i80.n, np.int64)
    rank_of[order] = np.arange(i80.n)
    ok_rows = pos_in_track >= 19
    counts = np.bincount(i80.t[ok_rows])
    t_star = int(counts.argmax())
    frame_rows = np.flatnonzero((i80.t == t_star) & ok_rows)
    log(f"  real I-80 frame {t_star}: {len(frame_rows)} vehicles with 2 s history")
    hist_rows = order[rank_of[frame_rows][:, None] + np.arange(-19, 1)[None, :]]
    lat_scene = build_scene(i80, hist_rows)
    f_all = frame_features(lat_scene)
    torch.set_num_threads(1)
    for N in (10, 25, 50, 100, 150, 200):
        N = min(N, len(frame_rows))
        idx = np.sort(np.random.default_rng(N).choice(len(frame_rows), N, replace=False))
        tms = rsu_frame_latency(lat_model, lat_scene["rep"][idx], f_all[idx], idm["coef"])
        lat_rows.append(dict(n_vehicles=N, ms_per_frame_median=float(np.median(tms)),
                             ms_per_frame_p95=float(np.percentile(tms, 95)),
                             ms_per_vehicle=float(np.median(tms) / N), frame=t_star))
        log(f"  N={N}: {np.median(tms):.2f} ms/frame")
    torch.set_num_threads(torch.get_num_threads())

    # ------------------------------------------------------------ save
    per = pd.DataFrame(per_seed_rows)
    per.to_csv(RES / "per_seed_metrics.csv", index=False)
    fpr = pd.DataFrame(fpr_rows)
    fpr.to_csv(RES / "fpr_calibration.csv", index=False)
    creep = pd.DataFrame(creep_rows)
    creep.to_csv(RES / "creep_sweep.csv", index=False)
    pd.DataFrame(delay_rows).to_csv(RES / "detection_delays.csv", index=False)
    subdf = pd.DataFrame(sub_rows)
    subdf.to_csv(RES / "subspace.csv", index=False)
    pd.DataFrame(lat_rows).to_csv(RES / "latency.csv", index=False)
    pd.DataFrame(phase_rows).to_csv(RES / "phase_space.csv", index=False)
    grid_roc = np.logspace(-4, 0, 200)
    grid_pr = np.linspace(0, 1, 200)
    roc_rows = []
    for (corr, atk, mth), v in roc_acc.items():
        mt = np.mean(v, 0)
        mp = np.mean(pr_acc[(corr, atk, mth)], 0)
        for i in range(200):
            roc_rows.append(dict(corridor=corr, attack=atk, method=mth, fpr=grid_roc[i], tpr=mt[i],
                                 recall=grid_pr[i], precision=mp[i]))
    pd.DataFrame(roc_rows).to_csv(RES / "roc_pr_curves.csv", index=False)

    def agg(df, keys, cols):
        g = df.groupby(keys)[cols]
        mean, std = g.mean(), g.std(ddof=1)
        out = {}
        for idx in mean.index:
            key = "|".join(map(str, idx)) if isinstance(idx, tuple) else str(idx)
            out[key] = {c: {"mean": float(mean.loc[idx, c]), "std": float(std.loc[idx, c])} for c in cols}
        return out

    cols = ["auroc", "auprc", "f1", "tpr_at_1fpr", "fpr_at_thr", "detect_rate", "delay_ms_median",
            "benign_episode_alarm_rate"]
    summary = {
        "meta": dict(seeds=args.seeds, quick=quick, alphas=ALPHAS, onset_frame=M.ONSET,
                     eval_from_frame=M.EVAL_FROM, bsm_rate_hz=10, episode_frames=100,
                     runtime_min=(time.time() - t_start) / 60,
                     torch=torch.__version__, threads=torch.get_num_threads()),
        "data": dict(splits=split_info, stats=data_stats,
                     manifest=json.loads((ROOT / "data/MANIFEST.json").read_text())),
        "idm": idm,
        "aggressive_thresholds": dict(accel_std_p80=float(a_thr), time_headway_p20=float(th_thr)),
        "detection": agg(per, ["corridor", "attack", "method"], cols),
        "fpr_calibration": agg(fpr[fpr.alpha.isin(ALPHAS)],
                               ["corridor", "method", "conformal", "alpha"],
                               [c for c in fpr.columns if c.startswith("fpr_")]),
        "subspace": agg(subdf, ["corridor", "model"],
                        ["mean_abs_crosscorr", "mean_abs_cos", "cos_aggressive", "cos_nominal"]),
        "creep_sweep": agg(creep, ["corridor", "method", "magnitude_m"], ["detect_rate", "tpr_at_1fpr", "benign_episode_alarm_rate"]),
        "latency": lat_rows,
        "training_history": {str(k): v for k, v in train_hist.items()},
    }
    (RES / "metrics_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    log(f"done in {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
