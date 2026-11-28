# CausalTraj-Guard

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
| US-101 07:50–08:11 (train / calibration / test, chronological, vehicle-disjoint) | 2,056,569 | `eab7bed082b37fb827b0bb9021abef33d1f6c2525143e65cdebf515b0b567113` |
| I-80 17:16–17:23 (congested, zero-shot test) | 704,811 | `a3be054c37196a74edec0c03b9a3bfa73965df54ccb199e7e7b4c3de2ded8e04` |

Source: USDOT ITS DataHub NGSIM (`8ect-6jqj`), fetched by `data/download_ngsim.py`; see `data/MANIFEST.json`.
345,356 exact duplicate rows served by the API are removed.
**Modelling assumption:** neighbour ranging returns used by the graph residual are not in NGSIM; they are
generated from true NGSIM positions (σ = 0.3 m, 2 % miss). Everything else is real trajectory data.

## Results (5 seeds, mean ± std; generated from `results/metrics_summary.json`)

Pooled over the five zero-shot attack families:

| Method | US-101 AUROC | US-101 TPR@1%FPR | I-80 AUROC | I-80 TPR@1%FPR |
|---|---|---|---|---|
| Rule-based (J2945/1) | 0.506 ± 0.000 | 0.019 ± 0.000 | 0.506 ± 0.000 | 0.015 ± 0.000 |
| EKF-only | 0.640 ± 0.000 | 0.180 ± 0.001 | 0.636 ± 0.000 | 0.149 ± 0.002 |
| LSTM-AE | 0.743 ± 0.002 | 0.346 ± 0.003 | 0.730 ± 0.002 | 0.284 ± 0.003 |
| Supervised GBM | 0.811 ± 0.003 | 0.408 ± 0.002 | 0.795 ± 0.003 | 0.387 ± 0.008 |
| CTG (No Orthogonal) | 0.899 ± 0.001 | 0.561 ± 0.001 | 0.870 ± 0.001 | 0.191 ± 0.020 |
| CTG (No IDM) | 0.895 ± 0.002 | 0.542 ± 0.004 | 0.864 ± 0.003 | 0.202 ± 0.010 |
| CTG (No Graph) | 0.729 ± 0.005 | 0.317 ± 0.004 | 0.727 ± 0.006 | 0.162 ± 0.015 |
| CTG (Full) | 0.896 ± 0.002 | 0.559 ± 0.004 | 0.865 ± 0.003 | 0.164 ± 0.016 |

Conformal FPR at α = 0.01 (CTG full): US-101 0.0023;
I-80 zero-shot 0.0191 (guarantee violated under corridor shift);
I-80 after 2-min re-calibration 0.0151.
Subspace |cos(z_driver, z_kin)|: 0.120 with orthogonality vs
0.679 without; the split did **not** reduce aggressive-driver false alarms.
RSU latency: 26.8 ms per 10 Hz frame for 199 real vehicles (laptop CPU, 1 thread).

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
