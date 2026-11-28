"""Render README.md; the results table is filled from results/metrics_summary.json."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
J = json.loads((ROOT / "results/metrics_summary.json").read_text())
D, F, S = J["detection"], J["fpr_calibration"], J["subspace"]
METHODS = ["Rule-based (J2945/1)", "EKF-only", "LSTM-AE", "Supervised GBM",
           "CTG (No Orthogonal)", "CTG (No IDM)", "CTG (No Graph)", "CTG (Full)"]


def ms(d):
    return f"{d['mean']:.3f} ± {d['std']:.3f}"


rows = []
for m in METHODS:
    r = [m]
    for c in ("us101", "i80"):
        r += [ms(D[f"{c}|all|{m}"]["auroc"]), ms(D[f"{c}|all|{m}"]["tpr_at_1fpr"])]
    rows.append("| " + " | ".join(r) + " |")
table = "\n".join(rows)
man = J["data"]["manifest"]
lat = {r["n_vehicles"]: r for r in J["latency"]}
nmax = max(lat)

readme = f"""# CausalTraj-Guard

**Orthogonal Kinematic-Causal Trajectory Consistency and Mamba-EKF State-Space Attestation for Cooperative V2X Corridors**

Faysal A. Chowdhoury<sup>1,*</sup> and Lu Sun<sup>2</sup>

<sup>1</sup>*Department of Civil Engineering Technology, Environmental Management and Safety, Rochester Institute of Technology, 78 Lomb Memorial Dr., Rochester, NY 14623, USA; smcite@rit.edu*<br>
<sup>2</sup>*Center for Cognitive Science, Personalized Health Technology Research Center of Excellence, Department of Computing and Information Sciences, Department of Civil Engineering Technology, Environmental Management and Safety; Rochester Institute of Technology, 78 Lomb Memorial Dr., Rochester, NY 14623, USA; lxsite@rit.edu*<br>
<sup>*</sup>*Correspondence: smcite@rit.edu*

CausalTraj-Guard (CTG) is an unsupervised roadside-unit (RSU) misbehaviour detector for V2X
Basic Safety Messages. It is trained and calibrated on **benign real NGSIM trajectories only** and
evaluated **zero-shot** against five attack families on held-out US-101 traffic and on a different,
congested corridor (I-80).

* **Hybrid Mamba-EKF** (`src/models/mamba_ekf.py`): a pure-PyTorch selective state-space encoder produces
  `z_t ∈ R^32`, split into `z_driver ∈ R^16` and `z_kin ∈ R^16` (`OrthogonalCausalSubspace`, Frobenius
  orthogonality penalty, weight 0.05). Only `z_kin` scales the EKF process covariance `Q_t`. No PINNs.
* **Four-witness causal residual** (`src/models/causal_verifier.py`): EKF innovation Mahalanobis,
  physical envelope ([-8, +4.5] m/s², lateral jerk, curvature), leader- and follower-side car-following
  residual (linearised IDM with fitted reaction delay), and an all-to-all RSU visibility-graph residual (R = 150 m).
* **Split / Mondrian conformal calibration** (`src/models/conformal.py`) for finite-sample false-alarm control.

## Data (real, hashed)

| Window | Rows | SHA-256 |
|---|---|---|
| US-101 07:50–08:11 (train / calibration / test, chronological, vehicle-disjoint) | {man['us101_p1']['rows']:,} | `{man['us101_p1']['sha256']}` |
| I-80 17:16–17:23 (congested, zero-shot test) | {man['i80_p3']['rows']:,} | `{man['i80_p3']['sha256']}` |

Source: USDOT ITS DataHub NGSIM (`8ect-6jqj`), fetched by `data/download_ngsim.py`; see `data/MANIFEST.json`.
{man['us101_p1']['duplicate_vehicle_time_rows']:,} exact duplicate rows served by the API are removed.
**Modelling assumption:** neighbour ranging returns used by the graph residual are not in NGSIM; they are
generated from true NGSIM positions (σ = 0.3 m, 2 % miss). Everything else is real trajectory data.

## Results (5 seeds, mean ± std; generated from `results/metrics_summary.json`)

Pooled over the five zero-shot attack families:

| Method | US-101 AUROC | US-101 TPR@1%FPR | I-80 AUROC | I-80 TPR@1%FPR |
|---|---|---|---|---|
{table}

Conformal FPR at α = 0.01 (CTG full): US-101 {F['us101|CTG (Full)|global|0.01']['fpr_all']['mean']:.4f};
I-80 zero-shot {F['i80|CTG (Full)|global|0.01']['fpr_all']['mean']:.4f} (guarantee violated under corridor shift);
I-80 after 2-min re-calibration {F['i80|CTG (Full)|recalibrated-i80|0.01']['fpr_all']['mean']:.4f}.
Subspace |cos(z_driver, z_kin)|: {S['us101|full']['mean_abs_cos']['mean']:.3f} with orthogonality vs
{S['us101|noorth']['mean_abs_cos']['mean']:.3f} without; the split did **not** reduce aggressive-driver false alarms.
RSU latency: {lat[nmax]['ms_per_frame_median']:.1f} ms per 10 Hz frame for {nmax} real vehicles (laptop CPU, 1 thread).

Main findings, including negative ones, are discussed in `paper/main.pdf`.

## Reproduce

```bash
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt   # Linux/macOS: .venv/bin/pip
python data/download_ngsim.py          # real NGSIM windows -> data/raw, hashes -> data/MANIFEST.json
python run_all_experiments.py          # 5 seeds, ~90 min on a laptop CPU -> results/
python generate_figures.py             # figures/*.pdf, *.png (300 DPI)
python paper/make_tables.py            # LaTeX tables + number macros from results/
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

`python run_all_experiments.py --quick --seeds 42` runs a 2-minute smoke test.

## Layout

```
data/download_ngsim.py, data/MANIFEST.json
src/data/        NGSIM preprocessing, scene graph, leakage-free splits
src/models/      mamba_ekf.py, causal_verifier.py, conformal.py, baselines.py
src/attacks/     v2x_spoofing.py (offset, kinematic, replay, ghost/Sybil, creep)
src/evaluation/  metrics.py, latency.py
results/         metrics_summary.json and per-seed CSVs (all generated)
figures/         fig1-fig6 (PDF + PNG), critic_report.json
paper/           main.tex, references.bib, main.pdf, make_tables.py
```

## Citation

See `CITATION.cff`. License: MIT.
"""
(ROOT / "README.md").write_text(readme, encoding="utf-8")
print("README.md written")
