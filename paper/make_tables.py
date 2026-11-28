"""
CausalTraj-Guard -- LaTeX tables and number macros generated from
results/metrics_summary.json (no hand-typed results).

Authors: Faysal A. Chowdhoury and Lu Sun (Rochester Institute of Technology)
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "tables"
OUT.mkdir(exist_ok=True)
J = json.loads((ROOT / "results/metrics_summary.json").read_text())
D = J["detection"]

METHODS = ["Rule-based (J2945/1)", "EKF-only", "LSTM-AE", "Supervised GBM",
           "CTG (No Orthogonal)", "CTG (No IDM)", "CTG (No Graph)", "CTG (Full)"]
LABEL = {"Rule-based (J2945/1)": "Rule-based (J2945/1)", "EKF-only": "EKF-only",
         "LSTM-AE": "LSTM-AE", "Supervised GBM": "Supervised GBM$^\\dagger$",
         "CTG (No Orthogonal)": "CTG w/o orthogonal split", "CTG (No IDM)": "CTG w/o car-following",
         "CTG (No Graph)": "CTG w/o visibility graph", "CTG (Full)": "\\textbf{CTG (full)}"}
ATTACKS = ["offset", "kinematic", "replay", "ghost", "creep"]
ATT = {"offset": "Offset", "kinematic": "Kinem.", "replay": "Replay", "ghost": "Ghost", "creep": "Creep"}


def get(corr, atk, m, k):
    return D[f"{corr}|{atk}|{m}"][k]


def fmt(ms, nd=3, best=False, second=False):
    s = f"{ms['mean']:.{nd}f}{{\\scriptsize$\\pm${ms['std']:.{nd}f}}}"
    if best:
        return "\\textbf{" + s + "}"
    if second:
        return "\\underline{" + s + "}"
    return s


def ranks(vals, higher=True):
    order = sorted(range(len(vals)), key=lambda i: -vals[i] if higher else vals[i])
    return order[0], order[1]


def detection_table(corr, caption, label):
    cols = [("auroc", a) for a in ATTACKS] + [("auroc", "all"), ("auprc", "all"), ("tpr_at_1fpr", "all"), ("f1", "all")]
    head = " & ".join([f"{ATT[a]}" for a in ATTACKS] + ["All", "All", "All", "All"])
    cells = {}
    for c in cols:
        vals = [get(corr, c[1], m, c[0])["mean"] for m in METHODS]
        b, s = ranks(vals)
        for i, m in enumerate(METHODS):
            cells[(m, c)] = fmt(get(corr, c[1], m, c[0]), 3, i == b, i == s)
    lines = [
        "\\begin{table*}[!t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
        "\\setlength{\\tabcolsep}{2.6pt}", "\\footnotesize",
        "\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
        " & \\multicolumn{6}{c}{AUROC $\\uparrow$} & AUPRC $\\uparrow$ & TPR@1\\%FPR $\\uparrow$ & F1 $\\uparrow$ \\\\",
        "\\cmidrule(lr){2-7}\\cmidrule(lr){8-8}\\cmidrule(lr){9-9}\\cmidrule(lr){10-10}",
        "Method & " + head + " \\\\", "\\midrule",
    ]
    for i, m in enumerate(METHODS):
        if i == 4:
            lines.append("\\midrule")
        lines.append(LABEL[m] + " & " + " & ".join(cells[(m, c)] for c in cols) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    (OUT / f"{label.replace('tab:', 'tab_')}.tex").write_text("\n".join(lines))


def delay_table():
    import numpy as np
    lines = [r"\begin{table}[!t]", r"\centering",
             r"\caption{Episode-level operation at the calibrated threshold $\alpha=0.01$ "
             r"(mean over five seeds and the five attack families). DR: fraction of attacked episodes "
             r"with at least one alarm in the 6\,s after onset; FA: fraction of \emph{benign} episodes "
             r"with at least one alarm in the same window (chance reference for DR); Delay: median "
             r"onset-to-first-alarm time of detected episodes (ms).}",
             r"\label{tab:delay}", r"\setlength{\tabcolsep}{2.2pt}", r"\footnotesize",
             r"\begin{tabular}{lcccccc}", r"\toprule",
             r" & \multicolumn{3}{c}{US-101} & \multicolumn{3}{c}{I-80 (zero-shot)} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             r"Method & DR$\uparrow$ & FA$\downarrow$ & Delay$\downarrow$ & DR$\uparrow$ & FA$\downarrow$ & Delay$\downarrow$ \\", r"\midrule"]
    for i, m in enumerate(METHODS):
        if i == 4:
            lines.append(r"\midrule")
        row = [LABEL[m]]
        for corr in ("us101", "i80"):
            dr = np.mean([get(corr, a, m, "detect_rate")["mean"] for a in ATTACKS])
            dl = np.nanmean([get(corr, a, m, "delay_ms_median")["mean"] for a in ATTACKS])
            fa = get(corr, "all", m, "benign_episode_alarm_rate")["mean"]
            row += [f"{dr:.3f}", f"{fa:.3f}", f"{dl:.0f}"]
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "tab_delay.tex").write_text("\n".join(lines))


def fpr_table():
    F = J["fpr_calibration"]
    rows = [("us101", "CTG (Full)", "global"), ("us101", "CTG (Full)", "mondrian"),
            ("us101", "CTG (No Orthogonal)", "mondrian"), ("us101", "EKF-only", "global"),
            ("i80", "CTG (Full)", "global"), ("i80", "CTG (Full)", "mondrian"),
            ("i80", "CTG (No Orthogonal)", "mondrian"), ("i80", "EKF-only", "global"),
            ("i80", "CTG (Full)", "recalibrated-i80")]
    name = {"global": "global", "mondrian": "Mondrian", "recalibrated-i80": "re-cal. (2 min)"}
    lines = ["\\begin{table*}[!t]", "\\centering",
             "\\caption{Empirical false-positive rate on held-out benign frames versus the conformal "
             "target $\\alpha$ (mean$\\pm$std, five seeds). Thresholds are calibrated on the US-101 "
             "calibration block only; the last row re-calibrates on the first two minutes of I-80. "
             "Aggressive drivers: top-quintile acceleration spread or bottom-quintile time headway "
             "(train-set thresholds). Values above $\\alpha$ indicate violated control.}",
             "\\label{tab:fpr}", "\\setlength{\\tabcolsep}{2.4pt}", "\\footnotesize",
             "\\begin{tabular}{lll" + "c" * 6 + "}", "\\toprule",
             "Corridor & Detector & Conformal & $\\alpha$ & All & Aggressive & Nominal & Congested & Free-flow \\\\",
             "\\midrule"]
    for corr, m, conf in rows:
        for a in (0.005, 0.01, 0.05):
            k = f"{corr}|{m}|{conf}|{a}"
            if k not in F:
                continue
            r = F[k]

            def c(col):
                if col not in r or r[col]["mean"] != r[col]["mean"]:
                    return "--"
                return f"{r[col]['mean']:.4f}{{\\scriptsize$\\pm${r[col]['std']:.4f}}}"
            lines.append(" & ".join([
                {"us101": "US-101", "i80": "I-80"}[corr] if a == 0.005 else "",
                LABEL[m].replace("\\textbf{", "").replace("}", "") if a == 0.005 else "",
                name[conf] if a == 0.005 else "", f"{a}",
                c("fpr_all"), c("fpr_aggressive"), c("fpr_nominal"), c("fpr_congested"), c("fpr_free-flow")]) + " \\\\")
        lines.append("\\addlinespace[1pt]")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    (OUT / "tab_fpr.tex").write_text("\n".join(lines))


def subspace_table():
    S = J["subspace"]
    lines = ["\\begin{table}[!t]", "\\centering",
             "\\caption{Empirical driver--kinematic subspace coupling on benign test frames "
             "(mean$\\pm$std, five seeds). Lower is more orthogonal.}",
             "\\label{tab:subspace}", "\\setlength{\\tabcolsep}{2.5pt}", "\\footnotesize",
             "\\begin{tabular}{llcccc}", "\\toprule",
             "Corridor & Model & $\\overline{|\\rho|}$ & $\\overline{|\\cos|}$ & Aggr. & Nominal \\\\", "\\midrule"]
    for corr in ("us101", "i80"):
        for mdl, nm in (("full", "Orthogonal"), ("noorth", "No-Orth")):
            r = S[f"{corr}|{mdl}"]
            lines.append(" & ".join([{"us101": "US-101", "i80": "I-80"}[corr] if mdl == "full" else "", nm] +
                                    [f"{r[k]['mean']:.3f}{{\\scriptsize$\\pm${r[k]['std']:.3f}}}" for k in
                                     ("mean_abs_crosscorr", "mean_abs_cos", "cos_aggressive", "cos_nominal")]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (OUT / "tab_subspace.tex").write_text("\n".join(lines))


def data_table():
    sp, st = J["data"]["splits"], J["data"]["stats"]
    man = J["data"]["manifest"]
    rows = [("Train (benign)", "US-101 07:50--07:59", "train", "train"),
            ("Calibration (benign)", "US-101 08:00--08:04", "cal", "cal"),
            ("Test, in-corridor", "US-101 08:05--08:11", "test", "us101"),
            ("Re-calibration (study)", "I-80 17:16--17:18", "i80_recal", None),
            ("Test, cross-corridor", "I-80 17:18--17:23", "i80_test", "i80")]
    lines = ["\\begin{table}[!t]", "\\centering",
             "\\caption{Chronological, vehicle-disjoint splits of real NGSIM data (10\\,s episodes at 10\\,Hz). "
             "Speed regimes from the 5\\,s mean reported speed: congested $<7$, free-flow $\\geq 14$\\,m/s.}",
             "\\label{tab:data}", "\\setlength{\\tabcolsep}{2pt}", "\\footnotesize",
             "\\resizebox{\\columnwidth}{!}{%", "\\begin{tabular}{llrrccc}", "\\toprule",
             "Split & Window (local time) & Episodes & Veh. & $\\bar v$ (m/s) & Cong. & Free \\\\", "\\midrule"]
    for nm, win, k, sk in rows:
        s = sp[k]
        if sk:
            q = st[sk]
            tail = [f"{q['mean_speed_mps']:.1f}", f"{q['frac_congested']:.2f}", f"{q['frac_freeflow']:.2f}"]
        else:
            tail = ["--", "--", "--"]
        lines.append(" & ".join([nm, win, f"{s['episodes_used']:,}", f"{s['vehicles']:,}"] + tail) + " \\\\")
    lines += ["\\midrule",
              f"\\multicolumn{{7}}{{l}}{{\\scriptsize Raw rows: US-101 {man['us101_p1']['rows']:,} "
              f"(SHA-256 \\texttt{{{man['us101_p1']['sha256'][:12]}}}\\ldots), I-80 {man['i80_p3']['rows']:,} "
              f"(\\texttt{{{man['i80_p3']['sha256'][:12]}}}\\ldots).}} \\\\",
              "\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    (OUT / "tab_data.tex").write_text("\n".join(lines))


def macros():
    m = {}
    idm = J["idm"]
    m["idmTau"] = f"{idm['tau_frames'] * 0.1:.1f}"
    m["idmCdv"] = f"{idm['coef'][0]:.3f}"
    m["idmCs"] = f"{idm['coef'][1]:.4f}"
    m["idmCv"] = f"{idm['coef'][2]:.4f}"
    m["idmCz"] = f"{idm['coef'][3]:.3f}"
    m["idmRms"] = f"{idm['rms']:.3f}"
    m["idmRmsZero"] = f"{idm['rms_zero']:.3f}"
    m["idmNonlinRms"] = f"{idm['nonlinear_idm']['rms']:.3f}"
    m["idmNonlinRmsZero"] = f"{idm['nonlinear_idm']['rms_zero']:.3f}"
    m["idmPoints"] = f"{idm['n_points']:,}"
    man = J["data"]["manifest"]
    m["rowsUS"] = f"{man['us101_p1']['rows']:,}"
    m["rowsIeighty"] = f"{man['i80_p3']['rows']:,}"
    m["dupUS"] = f"{man['us101_p1']['duplicate_vehicle_time_rows']:,}"
    for corr, cn in (("us101", "US"), ("i80", "Ieighty")):
        for mth, mn in (("CTG (Full)", "Full"), ("Supervised GBM", "GBM"), ("LSTM-AE", "LSTM"),
                        ("EKF-only", "EKF"), ("Rule-based (J2945/1)", "Rule"),
                        ("CTG (No Graph)", "NoGraph"), ("CTG (No IDM)", "NoIDM"),
                        ("CTG (No Orthogonal)", "NoOrth")):
            for key, kn in (("auroc", "Auroc"), ("tpr_at_1fpr", "Tpr"), ("auprc", "Auprc")):
                m[f"{kn}{mn}{cn}"] = f"{get(corr, 'all', mth, key)['mean']:.3f}"
            for a in ATTACKS:
                m[f"Auroc{mn}{cn}{a.capitalize()}"] = f"{get(corr, a, mth, 'auroc')['mean']:.3f}"
                m[f"Tpr{mn}{cn}{a.capitalize()}"] = f"{get(corr, a, mth, 'tpr_at_1fpr')['mean']:.3f}"
    F = J["fpr_calibration"]
    for corr, cn in (("us101", "US"), ("i80", "Ieighty")):
        for a, an in ((0.01, "One"), (0.05, "Five"), (0.005, "Half")):
            for conf, ccn in (("global", "Glob"), ("mondrian", "Mond")):
                k = f"{corr}|CTG (Full)|{conf}|{a}"
                if k in F:
                    m[f"Fpr{ccn}{cn}{an}"] = f"{F[k]['fpr_all']['mean']:.4f}"
                    m[f"FprAgg{ccn}{cn}{an}"] = f"{F[k]['fpr_aggressive']['mean']:.4f}"
                    m[f"FprNom{ccn}{cn}{an}"] = f"{F[k]['fpr_nominal']['mean']:.4f}"
            k = f"i80|CTG (Full)|recalibrated-i80|{a}"
            if corr == "i80" and k in F:
                m[f"FprRecal{an}"] = f"{F[k]['fpr_all']['mean']:.4f}"
    S = J["subspace"]
    for corr, cn in (("us101", "US"), ("i80", "Ieighty")):
        for mdl, mn in (("full", "Full"), ("noorth", "NoOrth")):
            m[f"Cos{mn}{cn}"] = f"{S[f'{corr}|{mdl}']['mean_abs_cos']['mean']:.3f}"
            m[f"Rho{mn}{cn}"] = f"{S[f'{corr}|{mdl}']['mean_abs_crosscorr']['mean']:.3f}"
    lat = {r["n_vehicles"]: r for r in J["latency"]}
    nmax = max(lat)
    m["latNmax"] = str(nmax)
    m["latMax"] = f"{lat[nmax]['ms_per_frame_median']:.2f}"
    m["latMaxPnf"] = f"{lat[nmax]['ms_per_frame_p95']:.2f}"
    m["latPerVeh"] = f"{lat[nmax]['ms_per_vehicle'] * 1000:.0f}"
    m["latTen"] = f"{lat[10]['ms_per_frame_median']:.2f}"
    m["runtime"] = f"{J['meta']['runtime_min']:.0f}"
    C = J["creep_sweep"]
    for corr, cn in (("us101", "US"), ("i80", "Ieighty")):
        for mth, mn in (("CTG (Full)", "Full"), ("Supervised GBM", "GBM"), ("LSTM-AE", "LSTM"), ("CTG (No Graph)", "NoGraph")):
            for mag, gn in ((2.0, "Two"), (4.0, "Four"), (10.0, "Ten"), (0.5, "Half")):
                m[f"Creep{mn}{cn}{gn}"] = f"{C[f'{corr}|{mth}|{mag}']['detect_rate']['mean']:.2f}"
    for corr, cn in (("us101", "US"), ("i80", "Ieighty")):
        for mag, gn in ((4.0, "Four"), (10.0, "Ten")):
            m[f"CreepNoIDM{cn}{gn}"] = f"{C[f'{corr}|CTG (No IDM)|{mag}']['detect_rate']['mean']:.2f}"
        for mth, mn in (("CTG (Full)", "Full"), ("CTG (No IDM)", "NoIDM"), ("Supervised GBM", "GBM")):
            m[f"Fone{mn}{cn}"] = f"{get(corr, 'all', mth, 'f1')['mean']:.3f}"
            m[f"Fa{mn}{cn}"] = f"{get(corr, 'all', mth, 'benign_episode_alarm_rate')['mean']:.3f}"
    import numpy as np
    import pandas as pd
    H = J["training_history"]
    for mode, mn in (("full", "Full"), ("noorth", "NoOrth"), ("ekf", "EKF")):
        m[f"Nll{mn}"] = f"{np.mean([H[s][mode][-1]['nll'] for s in H]):.2f}"
    m["StyleFull"] = f"{np.mean([H[s]['full'][-1]['style'] for s in H]):.2f}"
    m["StyleNoOrth"] = f"{np.mean([H[s]['noorth'][-1]['style'] for s in H]):.2f}"
    ph = pd.read_csv(ROOT / "results/phase_space.csv")
    for corr, cn in (("us101", "US"), ("i80", "Ieighty")):
        q = ph[(ph.corridor == corr) & ph.cls.str.startswith("benign")]
        m[f"RthreeNN{cn}"] = f"{np.percentile(q.r3, 99):.2f}"
        m[f"RfourNN{cn}"] = f"{np.percentile(q.r4, 99):.2f}"
    txt = "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items())
    (OUT / "numbers.tex").write_text(txt + "\n")


if __name__ == "__main__":
    detection_table("us101", "Zero-shot detection on held-out US-101 test episodes (in-corridor). "
                    "Frame-level metrics, mean$\\pm$std over five seeds; best in bold, second underlined. "
                    "$^\\dagger$Trained on Offset attacks only, so its Offset column is not zero-shot. "
                    "F1 at the conformal threshold $\\alpha=0.01$ calibrated on benign US-101 data.",
                    "tab:us101")
    detection_table("i80", "Zero-shot cross-corridor detection on congested I-80 (no I-80 data used in "
                    "training or calibration). Same protocol and notation as Table~\\ref{tab:us101}.",
                    "tab:i80")
    delay_table()
    fpr_table()
    subspace_table()
    data_table()
    macros()
    print("tables written to", OUT)
