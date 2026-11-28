"""
CausalTraj-Guard -- publication figures (IEEE T-ITS).

Authors: Faysal A. Chowdhoury and Lu Sun (Rochester Institute of Technology)

Provenance: every data-driven panel reads only files written by
run_all_experiments.py:
  results/subspace.csv, results/phase_space.csv, results/crosscorr_full.npy,
  results/roc_pr_curves.csv, results/fpr_calibration.csv,
  results/detection_delays.csv, results/per_seed_metrics.csv,
  results/creep_sweep.csv, results/latency.csv
Fig. 1 is a schematic (no data).  Outputs: figures/*.pdf and 300-DPI *.png,
plus figures/critic_report.json from the scholar-viz layout / style critic.
"""
from __future__ import annotations

import json
from pathlib import Path

import warnings

import matplotlib

matplotlib.use("Agg")
warnings.filterwarnings("ignore", message="The figure layout has changed")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from scholar_viz import journal_styles as js
from scholar_viz import viz_critic as vc

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
OI = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]
COL = {
    "Rule-based (J2945/1)": "#000000", "EKF-only": "#56B4E9", "LSTM-AE": "#E69F00",
    "Supervised GBM": "#CC79A7", "CTG (No Orthogonal)": "#F0E442",
    "CTG (No IDM)": "#009E73", "CTG (No Graph)": "#0072B2", "CTG (Full)": "#D55E00",
}
SHORT = {
    "Rule-based (J2945/1)": "Rule", "EKF-only": "EKF", "LSTM-AE": "LSTM-AE",
    "Supervised GBM": "Sup. GBM", "CTG (No Orthogonal)": "No-Orth",
    "CTG (No IDM)": "No-IDM", "CTG (No Graph)": "No-Graph", "CTG (Full)": "CTG Full",
}
METHODS = list(COL)
ATTACKS = ["offset", "kinematic", "replay", "ghost", "creep"]
ATT_NAME = {"offset": "Position offset", "kinematic": "Vel./acc. falsif.",
            "replay": "Replay", "ghost": "Ghost / Sybil", "creep": "Stealthy creep"}
STYLE = js.get_style("ieee")
REPORT = {}


def save(fig, name):
    lay = vc.layout_check(fig)
    sc = vc.score_figure(fig, "ieee")
    REPORT[name] = dict(layout_ok=bool(lay.ok), score=float(sc.score),
                        overlaps=[list(map(str, o)) for o in lay.overlaps][:10], clipped=[str(c) for c in lay.clipped][:10])
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"{name}: layout_ok={lay.ok} score={sc.score:.1f}")


# ------------------------------------------------------------------ fig 1
def fig1():
    fig, ax = plt.subplots(figsize=(STYLE.double_col_in, 3.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 42)
    ax.axis("off")

    def box(x, y, w, h, text, fc, fs=6.0, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=0.8",
                                    fc=fc, ec="#333333", lw=0.6))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal", linespacing=1.15)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7,
                                     lw=0.7, color="#333333"))

    # (A) RSU visibility graph (schematic of 3 lanes)
    ax.text(12, 40.5, "RSU all-to-all visibility graph", ha="center", fontsize=6.5, fontweight="bold")
    for yl in (24, 30, 36):
        ax.plot([1, 23], [yl, yl], color="#BBBBBB", lw=0.5, ls="--")
    pts = {"a": (4, 33), "b": (11, 33), "c": (19, 33), "d": (7, 27), "e": (15, 27), "t": (12, 27)}
    pts = {"a": (4, 33), "b": (12, 33), "c": (20, 33), "d": (5, 27), "t": (12.5, 27), "e": (20, 27)}
    for k, (x, y) in pts.items():
        ax.add_patch(FancyBboxPatch((x - 1.6, y - 0.9), 3.2, 1.8, boxstyle="round,pad=0.1",
                                    fc="#D55E00" if k == "t" else "#56B4E9", ec="#333333", lw=0.4))
    for u, v in [("t", "d"), ("t", "e"), ("t", "a"), ("t", "b"), ("t", "c"), ("a", "b"), ("b", "c"), ("d", "a"), ("e", "c")]:
        ax.plot([pts[u][0], pts[v][0]], [pts[u][1], pts[v][1]], color="#666666", lw=0.45, zorder=0)
    ax.text(12, 21.3, "target BSM/CPM (orange) and\nneighbour ranging returns, R = 150 m",
            ha="center", va="top", fontsize=5.5)
    box(2, 4, 20, 9, "Real NGSIM corridors\nUS-101 (train / cal / test)\nI-80 (zero-shot test)", "#F2F2F2")

    # (B) Hybrid Mamba-EKF
    ax.text(43, 40.5, "Hybrid Mamba-EKF forecaster", ha="center", fontsize=6.5, fontweight="bold")
    box(27, 30, 14, 7, "Selective SSM\n(Mamba) encoder\n$z_t\\in\\mathbb{R}^{32}$", "#E8F1FA")
    box(45, 34.6, 14, 4.0, "$z_{driver}\\in\\mathbb{R}^{16}$\n(style head)", "#FCEBD9", fs=5.8)
    box(45, 25.8, 14, 4.0, "$z_{kin}\\in\\mathbb{R}^{16}$\n(drives $Q_t$)", "#DDF2EA", fs=5.8)
    ax.text(52, 32.2, "$\\perp$  $\\mathcal{L}_{orth}=\\|\\hat Z_d^{\\top}\\hat Z_k\\|_F^2$", ha="center",
            va="center", fontsize=5.6)
    box(27, 15, 32, 8, "EKF on $[x, y, v, \\psi, a]^{\\top}$, Jacobians $F_t, H_t$\n"
        "$Q_t=\\mathrm{diag}(q_0\\odot e^{W z_{kin,t-1}})$  $\\rightarrow$  innovation $\\nu_t, S_t$", "#E8F1FA")
    arrow(41, 35, 45, 36.4)
    arrow(41, 32, 45, 28.2)
    arrow(52, 25.6, 47, 23.3)
    arrow(23, 33, 27, 33.5)
    arrow(23, 9, 30, 15)

    # (C) residual engine
    ax.text(72, 40.5, "Causal residual engine", ha="center", fontsize=6.5, fontweight="bold")
    rs = ["$r^{(1)}$ EKF innovation Mahalanobis",
          "$r^{(2)}$ physical envelope ($-8$ to $+4.5$ m/s$^2$)",
          "$r^{(3)}$ car-following causal residual",
          "$r^{(4)}$ visibility-graph consistency"]
    for i, t in enumerate(rs):
        box(62, 33 - i * 6.2, 21, 4.6, t, ["#E8F1FA", "#F2F2F2", "#DDF2EA", "#FCEBD9"][i], fs=5.4)
    arrow(59, 19, 62, 15.3)
    arrow(59, 19, 62, 34.8)
    ax.plot([23, 25, 25, 60.5], [27.5, 27.5, 11, 11], color="#333333", lw=0.7)
    arrow(60.5, 11, 62, 14.6)
    ax.text(42, 10.2, "neighbour ranging returns + neighbour BSMs", ha="center", va="top", fontsize=5.4,
            style="italic")

    # (D) conformal
    ax.text(93, 40.5, "Split conformal", ha="center", fontsize=6.5, fontweight="bold")
    box(86, 27, 13, 9, "$S_t=\\|\\Sigma^{-1/2} r_t\\|_2$\n5-frame causal\nmean", "#F2F2F2", fs=5.8)
    box(86, 12, 13, 11, "threshold $q_\\alpha$ from\nbenign calibration\n(per traffic regime)\n"
        "$P(\\mathrm{FA}\\,|\\,H_0)\\leq\\alpha$", "#DDF2EA", fs=5.6)
    box(86, 2, 13, 6, "alarm if $S_t>q_\\alpha$", "#FCEBD9", fs=5.8, bold=True)
    for i in range(4):
        arrow(83, 35.3 - i * 6.2, 86, 31.5)
    arrow(92.5, 27, 92.5, 23)
    arrow(92.5, 12, 92.5, 8)
    save(fig, "fig1_architecture")


# ------------------------------------------------------------------ fig 2
def fig2():
    sub = pd.read_csv(RES / "subspace.csv")
    ph = pd.read_csv(RES / "phase_space.csv")
    fig, axes = plt.subplots(1, 2, figsize=(STYLE.double_col_in, 2.5),
                             gridspec_kw=dict(width_ratios=[1, 1.25]))
    ax = axes[0]
    groups = [("full", "cos_nominal"), ("full", "cos_aggressive"),
              ("noorth", "cos_nominal"), ("noorth", "cos_aggressive")]
    labels = ["Orthogonal\nnominal", "Orthogonal\naggressive", "No-Orth\nnominal", "No-Orth\naggressive"]
    rng = np.random.default_rng(0)
    for i, (mdl, col) in enumerate(groups):
        for j, corr in enumerate(["us101", "i80"]):
            v = sub[(sub.model == mdl) & (sub.corridor == corr)][col].values
            x = i + (j - 0.5) * 0.36
            ax.bar(x, v.mean(), 0.32, yerr=v.std(ddof=1) if len(v) > 1 else 0,
                   color=["#0072B2", "#E69F00"][j], alpha=0.85, capsize=1.5,
                   error_kw=dict(lw=0.6), label=["US-101", "I-80"][j] if i == 0 else None)
            ax.scatter(x + rng.uniform(-0.06, 0.06, len(v)), v, s=4, color="k", zorder=3, lw=0)
    ax.set_xticks(range(4))
    ax.set_xticklabels(labels)
    ax.set_ylabel(r"Mean $|\cos(z_{driver}, z_{kin})|$")
    ax.legend(frameon=False, loc="upper left")
    ax.set_ylim(0, None)
    ax = axes[1]
    d = ph[ph.corridor == "i80"]
    cls_style = {"benign-congested": ("#999999", "o", "Benign (congested)"),
                 "benign-other": ("#000000", "o", "Benign (other)"),
                 "offset": ("#D55E00", "^", "Position offset"),
                 "replay": ("#0072B2", "s", "Replay"),
                 "ghost": ("#009E73", "D", "Ghost / Sybil")}
    for c, (colr, mk, lab) in cls_style.items():
        q = d[d.cls == c]
        if len(q) == 0:
            continue
        ax.scatter(np.log10(q.r1 + 1e-2), q.r4, s=3, color=colr, marker=mk, alpha=0.5, lw=0, label=lab)
    ax.set_xlabel(r"$\log_{10}$ EKF innovation $r^{(1)}$ (Mahalanobis)")
    ax.set_ylabel(r"Graph residual $r^{(4)}$ (m)")
    ax.legend(frameon=False, markerscale=2.5, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              ncol=3, fontsize=5.5, columnspacing=0.8, handletextpad=0.2)
    js.add_panel_labels(list(axes), "ieee")
    fig.tight_layout()
    save(fig, "fig2_orthogonal_subspace_geometry")


# ------------------------------------------------------------------ fig 3
def fig3():
    rc = pd.read_csv(RES / "roc_pr_curves.csv")
    rc = rc[rc.corridor == "i80"]
    show = ["Rule-based (J2945/1)", "EKF-only", "LSTM-AE", "Supervised GBM", "CTG (Full)"]
    fig, axes = plt.subplots(2, 5, figsize=(STYLE.double_col_in, 3.3), sharey="row")
    for j, atk in enumerate(ATTACKS):
        for m in show:
            q = rc[(rc.attack == atk) & (rc.method == m)]
            lw = 1.0 if m == "CTG (Full)" else 0.7
            axes[0, j].plot(q.fpr, q.tpr, color=COL[m], lw=lw, label=SHORT[m])
            axes[1, j].plot(q.recall, q.precision, color=COL[m], lw=lw)
        axes[0, j].plot([1e-4, 1], [1e-4, 1], color="#BBBBBB", lw=0.5, ls=":")
        axes[0, j].set_xscale("log")
        axes[0, j].set_xlim(1e-3, 1)
        axes[0, j].set_title(ATT_NAME[atk], fontsize=6.5)
        axes[0, j].axvline(0.01, color="#BBBBBB", lw=0.5, ls="--")
        axes[1, j].set_xlabel("Recall")
        axes[0, j].set_xlabel("FPR (log)")
        axes[1, j].set_ylim(0, 1.02)
        axes[0, j].set_ylim(0, 1.02)
    axes[0, 0].set_ylabel("TPR")
    axes[1, 0].set_ylabel("Precision")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "fig3_roc_cross_attack")


# ------------------------------------------------------------------ fig 4
def fig4():
    f = pd.read_csv(RES / "fpr_calibration.csv")
    f = f[f.conformal == "mondrian"]
    fig, axes = plt.subplots(1, 2, figsize=(STYLE.double_col_in, 2.4), sharey=True)
    for ax, corr, title in zip(axes, ["us101", "i80"], ["US-101 (in-corridor)", "I-80 (cross-corridor, zero-shot)"]):
        for m, ls in [("CTG (Full)", "-"), ("CTG (No Orthogonal)", "--")]:
            for reg, c in [("free-flow", "#0072B2"), ("congested", "#D55E00")]:
                q = f[(f.corridor == corr) & (f.method == m)].groupby("alpha")[f"fpr_{reg}"]
                mu, sd = q.mean(), q.std(ddof=1).fillna(0)
                lab = f"{'Orthogonal' if m == 'CTG (Full)' else 'No-Orth'}, {reg}"
                ax.plot(mu.index, mu.values, ls=ls, color=c, lw=0.9, marker="o" if ls == "-" else "s",
                        ms=2, label=lab)
                ax.fill_between(mu.index, mu - sd, mu + sd, color=c, alpha=0.12, lw=0)
        ax.plot([0, 0.1], [0, 0.1], color="#666666", lw=0.6, ls=":", label=r"target $\alpha$")
        ax.set_xlabel(r"Target conformal level $\alpha$")
        ax.set_title(title, fontsize=6.5)
        ax.set_xlim(0, 0.102)
    axes[0].set_ylabel("Empirical benign FPR")
    axes[0].legend(frameon=False, fontsize=5.3, loc="upper left")
    js.add_panel_labels(list(axes), "ieee")
    fig.tight_layout()
    save(fig, "fig4_conformal_calibration")


# ------------------------------------------------------------------ fig 5
def fig5():
    dl = pd.read_csv(RES / "detection_delays.csv")
    per = pd.read_csv(RES / "per_seed_metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(STYLE.double_col_in, 2.6))
    ax = axes[0]
    data = [dl[dl.method == m].delay_ms.values for m in METHODS]
    pos = np.arange(len(METHODS))
    ok = [i for i, d in enumerate(data) if len(d) > 1]
    vp = ax.violinplot([data[i] for i in ok], positions=pos[ok], widths=0.8, showextrema=False)
    for b, i in zip(vp["bodies"], ok):
        b.set_facecolor(COL[METHODS[i]])
        b.set_alpha(0.55)
        b.set_edgecolor("#333333")
        b.set_linewidth(0.4)
    for i in ok:
        q1, med, q3 = np.percentile(data[i], [25, 50, 75])
        ax.plot([i, i], [q1, q3], color="k", lw=1.6)
        ax.scatter(i, med, color="white", s=6, zorder=3, edgecolor="k", lw=0.4)
    ax.set_xticks(pos)
    ax.set_xticklabels([SHORT[m] for m in METHODS], rotation=50, ha="right", rotation_mode="anchor", fontsize=5.6)
    ax.set_ylabel(r"Detection delay at $\alpha=0.01$ (ms)")
    ax = axes[1]
    q = per[per.attack == "all"]
    for i, m in enumerate(METHODS):
        for j, (corr, mk) in enumerate([("us101", "o"), ("i80", "s")]):
            v = q[(q.method == m) & (q.corridor == corr)].tpr_at_1fpr.values
            x = i + (j - 0.5) * 0.36
            ax.boxplot([v], positions=[x], widths=0.28, patch_artist=True, showfliers=False,
                       boxprops=dict(facecolor=COL[m], alpha=0.6, lw=0.5),
                       medianprops=dict(color="k", lw=0.7), whiskerprops=dict(lw=0.5),
                       capprops=dict(lw=0.5))
            ax.scatter(np.full(len(v), x), v, s=3, color="k", marker=mk, zorder=3, lw=0,
                       label=["US-101", "I-80"][j] if i == 0 else None)
    ax.set_xticks(pos)
    ax.set_xticklabels([SHORT[m] for m in METHODS], rotation=50, ha="right", rotation_mode="anchor", fontsize=5.6)
    ax.set_ylabel(r"TPR @ 1% FPR (all attacks, 5 seeds)")
    ax.legend(frameon=False, loc="upper left", markerscale=2)
    js.add_panel_labels(list(axes), "ieee")
    fig.tight_layout()
    save(fig, "fig5_detection_delay_ablation")


# ------------------------------------------------------------------ fig 6
def fig6():
    cr = pd.read_csv(RES / "creep_sweep.csv")
    lat = pd.read_csv(RES / "latency.csv")
    fig, axes = plt.subplots(1, 2, figsize=(STYLE.double_col_in, 2.4))
    ax = axes[0]
    for m in ["Rule-based (J2945/1)", "EKF-only", "LSTM-AE", "Supervised GBM", "CTG (No Graph)", "CTG (Full)"]:
        for corr, ls in [("us101", "-"), ("i80", "--")]:
            q = cr[(cr.method == m) & (cr.corridor == corr)].groupby("magnitude_m").detect_rate
            mu, sd = q.mean(), q.std(ddof=1).fillna(0)
            ax.plot(mu.index, mu.values, ls=ls, color=COL[m], lw=0.9, marker="o", ms=2,
                    label=SHORT[m] if corr == "us101" else None)
            ax.fill_between(mu.index, mu - sd, mu + sd, color=COL[m], alpha=0.12, lw=0)
    if "benign_episode_alarm_rate" in cr:
        for corr, ls in [("us101", "-"), ("i80", "--")]:
            fa = cr[(cr.method == "CTG (Full)") & (cr.corridor == corr)].benign_episode_alarm_rate.mean()
            ax.axhline(fa, color="#999999", lw=0.7, ls=ls, zorder=0,
                       label="CTG benign FA" if corr == "us101" else None)
    ax.set_xlabel("Final creep offset magnitude (m)")
    ax.set_ylabel(r"Episode detection rate ($\alpha=0.01$)")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize=5.3, loc="upper left", title="solid: US-101, dashed: I-80",
              title_fontsize=5.3)
    ax = axes[1]
    ax.plot(lat.n_vehicles, lat.ms_per_frame_median, color="#D55E00", marker="o", ms=2.5, lw=0.9,
            label="median per frame")
    ax.plot(lat.n_vehicles, lat.ms_per_frame_p95, color="#D55E00", ls="--", lw=0.7, label="95th percentile")
    ax.set_xlabel("Simultaneous vehicles in RSU graph")
    ax.set_ylabel("RSU latency per 10 Hz frame (ms)")
    ax2 = ax.twinx()
    ax2.plot(lat.n_vehicles, lat.ms_per_vehicle * 1000, color="#0072B2", marker="s", ms=2.5, lw=0.8,
             label="per vehicle")
    ax2.set_ylabel(r"Latency per vehicle ($\mu$s)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, loc="upper center", fontsize=5.5)
    ax.set_ylim(0, None)
    ax2.set_ylim(0, None)
    js.add_panel_labels(list(axes), "ieee")
    fig.tight_layout()
    save(fig, "fig6_stealth_boundary_latency")


if __name__ == "__main__":
    with js.journal_context("ieee"):
        plt.rcParams.update({"font.size": 6.5, "axes.titlesize": 6.5, "axes.labelsize": 6.5,
                             "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 5.8,
                             "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
        for f in (fig1, fig2, fig3, fig4, fig5, fig6):
            f()
    (FIG / "critic_report.json").write_text(json.dumps(REPORT, indent=1))
