# PINN-FGM-Sandwich_structures
# Symmetric & Asymmetric FGM Sandwich Plates with Cut-Outs — FEA + Mindlin-PINN

Automated ANSYS Mechanical APDL (`SHELL281` via PyMAPDL) and Physics-Informed Neural Network (PINN) framework for static bending, free vibration, and multi-objective design of perforated SFGM plates.

## Key Results
- **Models Studied:** Model A (Homo Al/PE-Wax), Model B1 (Sym FGM Al/PE-Wax), Model B2 (Sym FGM Al/Al₂O₃), and Model C (Asym Al₂O₃ / 20-layer Graded Core / Al).
- **Dataset:** 1,440 verified Fine-24 ANSYS simulations (360 per model across 6 BCs) + 0.5 mm ultra-fine validation (41,571 elements, 125,621 nodes).
- **Asymmetric Model C Mindlin-PINN:** Mean $R^2 = 0.9968$, MAPE $= 4.89\%$ (vs. $9.14\%$ for Plain ANN), $1.30 \times 10^6\times$ speedup over ANSYS.
- **2D Mindlin-PDE Reconstruction:** Static deflection $R^2 = 0.9942$ and Mode-1 shape $R^2 = 0.9983$ from 15% sparse nodes.

## Folder Structure
- `*.py` — Automated PyMAPDL simulation, PINN training, validation, and figure scripts.
- `results/` — All CSV datasets, 0.5 mm 6-BC validation tables, trained `.pt` PINN bundles, and 3D ANSYS PNG renders.
- `paper_figures/` — All 15 publication-ready figures (300 DPI, Times New Roman).
- `main.tex` & `references.bib` — Elsevier (*Thin-Walled Structures*) two-column LaTeX manuscript.
## Ultra-Fine 0.5 mm Modal & Uniaxial Buckling Validation (Model C)

Baseline geometry: asymmetric FGM sandwich plate ($100 \times 100 \times 5\text{ mm}$, $60\%$ graded core, $n = 2.0$, central cut-out $D = 20\text{ mm}$, 22-layer `SHELL281` stack, 41,571 elements / 125,621 nodes).

### 3D Free-Vibration Modes (SSSS) — `29_export_modelC_modes.py`

| Mode | Mode Type | Intact FSDT (Hz) | ANSYS 0.5 mm w/ 20 mm Hole (Hz) | Cut-Out Shift | Figure |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Mode 1** | $(1,1)$ Fundamental | 3226.43 | **3143.12** | $-2.58\%$ | `paper_figures/fig13_modelC_0p5mm_mode1.png` |
| **Mode 2** | $(1,2)$ Orthogonal | 8003.13 | **7733.01** | $-3.38\%$ | `paper_figures/fig13_modelC_0p5mm_mode2.png` |
| **Mode 3** | $(2,1)$ Degenerate | 8003.13 | **7733.01** | $-3.38\%$ | `paper_figures/fig13_modelC_0p5mm_mode3.png` |
| **Mode 4** | $(2,2)$ Antisymmetric | 12706.60 | **12267.67** | $-3.45\%$ | `paper_figures/fig13_modelC_0p5mm_mode4.png` |

### Linear Uniaxial Buckling (SSSS & CCCC) — `30_buckling_modelC_0p5mm.py`

Solved via two-step prestressed eigenvalue buckling (`PSTRES,ON` + `BUCOPT,LANB,4`) under consistent compressive edge pressure $N_{\mathrm{ref}} = 1000\text{ N/m}$, verified for zero transverse load contamination ($|\sum F_z| = 0.0000\text{ N}$). Summary CSV: `results/ansys_buckling_modelC_0p5mm/modelC_0p5mm_buckling_summary.csv`.

| Boundary Condition | Mode 1 $N_{\mathrm{cr}}$ (kN/m) | Mode 2 $N_{\mathrm{cr}}$ (kN/m) | Mode 3 $N_{\mathrm{cr}}$ (kN/m) | Mode 4 $N_{\mathrm{cr}}$ (kN/m) | Mode 1 Total $F_{\mathrm{cr}}$ (kN) | $\bar{N}_{\mathrm{cr},1}$ | Shift vs. Intact FSDT |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SSSS** | **5951.70** | 10376.05 | 16628.43 | 22258.10 | **595.17** | 6.8019 | $-9.08\%$ (vs. 6545.85 kN/m) |
| **CCCC** | **14133.73** | 17837.29 | 26358.28 | 29307.46 | **1413.37** | 16.1528 | $-13.18\%$ (vs. 16279.89 kN/m) |

* **Prestress verification:** SSSS shows $u_{x,\min} = -0.1372\,\mu\text{m}$ and a pure bending–extension coupling deflection of $|w_{\mathrm{pre}}|_{\max} = 0.2226\,\mu\text{m}$ due to Model C's upward neutral-axis shift ($z_0 = +0.878\text{ mm}$); CCCC suppresses curvature completely ($|w_{\mathrm{pre}}|_{\max} = 0.0000\,\mu\text{m}$, $u_{x,\min} = -0.1195\,\mu\text{m}$).
* **Clamping gain:** $\text{CCCC}/\text{SSSS}$ Mode-1 ratio $= 2.375$ (intact FSDT reference: $2.487$).

| SSSS Mode 1 ($5951.70\text{ kN/m}$) | CCCC Mode 1 ($14133.73\text{ kN/m}$) |
| :---: | :---: |
| ![SSSS Mode 1](paper_figures/fig14_modelC_0p5mm_buckle_SSSS_mode1.png) | ![CCCC Mode 1](paper_figures/fig14_modelC_0p5mm_buckle_CCCC_mode1.png) |

### Forced Vibration Analysis (0.5 mm Mesh, SSSS) — Scripts `31`–`33`

All forced dynamic simulations use the verified 20-mode `LANB` modal basis (`3143.12 Hz` to `40157.95 Hz`) with Mode-Superposition (`MSUP`) across damping ratios $\zeta = 1\%, 2\%, 5\%$ and verified static load equilibrium ($|\sum F_z| = 500.00\text{ N}$).

#### 1. Uniform Harmonic Pressure FRF ($F_0 = 500\text{ N}$, $0$–$18\text{ kHz}$) — `31_harmonic_modelC_0p5mm.py`

Uniform pressure $p_0 = 51621.74\text{ Pa}$ over the net perforated area ($96.86\text{ cm}^2$), monitored at peak hole-rim Node `1762` (`57.07, 42.93 mm`, static $w_{\max} = 14.1140\,\mu\text{m}$). Summary CSVs: `results/ansys_harmonic_modelC_0p5mm/`.

| Damping $\zeta$ | Quasi-Static $w(100\text{ Hz})$ ($\mu\text{m}$) | Peak 1 Freq (Hz) | Peak 1 $|w|_{\max}$ ($\mu\text{m}$) | ANSYS DAF | SDOF DAF Ref. | Peak 2 (Mode 6, $\sim 16\text{ kHz}$) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1.0%** | 14.132 ($+0.13\%$) | 3143.12 | **722.48** | **51.19** | 50.00 | 18.14 $\mu\text{m}$ |
| **2.0%** | 14.132 ($+0.13\%$) | 3143.12 | **361.24** | **25.59** | 25.01 | 9.25 $\mu\text{m}$ |
| **5.0%** | 14.132 ($+0.13\%$) | 3138.12 | **144.63** | **10.25** | 10.01 | 3.78 $\mu\text{m}$ |

* **Modal participation check:** $\mathrm{DAF}_{\mathrm{ANSYS}} / \mathrm{DAF}_{\mathrm{SDOF}} = 1.0237$ across all damping ratios, matching exact 22-layer intact plate theory (`1.0251`) to within `0.14%`.

#### 2. Transient Step-Load Response (Sudden $500\text{ N}$ Pressure, $0$–$2.0\text{ ms}$) — `32_transient_modelC_0p5mm.py`

Solved via two-step `TRNOPT,MSUP` transient integration ($\Delta t = 5.0\,\mu\text{s} \approx T_1/64$, 401 points) from rest ($w(0) = \dot{w}(0) = 0$) and extracted directly from `file.rdsp` via `/POST26`. Summary CSVs: `results/ansys_transient_modelC_0p5mm/`.

| Damping $\zeta$ | First Peak $w_{\max}$ ($\mu\text{m}$) | Peak Time $t_{\mathrm{pk}}$ (ms) | ANSYS DLF ($w_{\max}/w_{\mathrm{stat}}$) | SDOF DLF Ref. | Late Mean ($t \ge 1.36\text{ ms}$) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1.0%** | **27.792** | 0.1600 | **1.9691** | 1.9691 | 14.228 $\mu\text{m}$ (SDOF: 14.225) |
| **2.0%** | **27.400** | 0.1600 | **1.9414** | 1.9391 | 14.270 $\mu\text{m}$ (SDOF: 14.265) |
| **5.0%** | **26.273** | 0.1600 | **1.8615** | 1.8545 | 14.257 $\mu\text{m}$ (SDOF: 14.251) |

#### 3. Off-Centre Multi-Mode Harmonic Point-Load FRF ($500\text{ N}$ at `25.04, 31.82 mm`) — `33_harmonic_offcenter_modelC_0p5mm.py`

Concentrated harmonic force positioned off all interior nodal lines and diagonals to excite Modes 1–6 simultaneously, monitored at Driving Point **DP** (`25.04, 31.82 mm`, static $23.7761\,\mu\text{m}$) and opposite-quadrant Transfer Point **TP** (`75.02, 68.13 mm`, static $8.4231\,\mu\text{m}$). Summary CSVs: `results/ansys_harmonic_offcenter_modelC_0p5mm/`.

| Mode | Resonance $f$ ($\zeta = 1\%$) | DP Peak $\zeta = 1\%$ ($\mu\text{m}$) | DP Peak $\zeta = 2\%$ ($\mu\text{m}$) | DP Peak $\zeta = 5\%$ ($\mu\text{m}$) | Ratio $1\% / 2\%$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Mode 1** $(1,1)$ | 3143.1 Hz | **623.56** | **312.36** | **126.58** | 1.996 |
| **Modes 2/3** $(1,2)/(2,1)$ | 7733.0 Hz | **292.13** | **146.31** | **59.14** | 1.997 |
| **Mode 4** $(2,2)$ | 12267.7 Hz | **88.05** | **44.31** | **18.49** | 1.987 |
| **Mode 5** $(1,3)-(3,1)$ | 15160.6 Hz | **9.19** | **5.87** | **4.96** | 1.566 |
| **Mode 6** $(1,3)+(3,1)$ | 16076.8 Hz | **14.37** | **8.61** | **5.45** | 1.669 |

| Uniform Harmonic FRF (`fig15`) | 3D Mode-1 Resonance Contour (`fig15b`) |
| :---: | :---: |
| ![Harmonic FRF](paper_figures/fig15_modelC_0p5mm_harmonic_frf.png) | ![Mode 1 Resonance](paper_figures/fig15b_modelC_0p5mm_resonance_mode1.png) |

| Transient Step-Load Response (`fig16`) | Off-Centre Multi-Mode FRF (`fig17`) |
| :---: | :---: |
| ![Transient Step](paper_figures/fig16_modelC_0p5mm_transient_step.png) | ![Off-Centre FRF](paper_figures/fig17_modelC_0p5mm_harmonic_offcenter_frf.png) |
## Physics-Informed Neural Networks for Buckling & Forced Dynamics (Model C) — Scripts `34`–`36`

### 1. Harmonic Transfer-Function PINN (`34_pinn_forced_vibration_modelC.py`)

Embeds the complex modal transfer function $H(f,\zeta) = c_{\mathrm{res}} + \sum_m \alpha_m / [1 - (f/f_m)^2 + i\,2\zeta(f/f_m)]$ directly in PyTorch with intact 22-layer FSDT frequency priors and a static-asymptote constraint. Trained strictly on $\zeta = 1\%$ and $5\%$, then evaluated **zero-shot on the unseen $\zeta = 2\%$ FRF** across $0$–$18\text{ kHz}$. Summary CSV: `results/pinn_forced_vibration_modelC/pinn_harmonic_unseen2pct_verification.csv`.

| Load Case (Unseen $\zeta = 2\%$) | Model | $R^2$ (Linear) | $R^2$ (Log) | MAPE (%) | Peak-1 Err (%) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Uniform 500 N Pressure** | **Transfer-Function PINN** | **1.000000** | **1.000000** | **0.046%** | **+0.007%** |
| **Uniform 500 N Pressure** | Plain MLP (64–64–32) | 0.201176 | 0.916694 | 35.369% | $-7.250\%$ |
| **Off-Centre 500 N Point Load (DP)** | **Transfer-Function PINN** | **0.999999** | **0.999999** | **0.081%** | **+0.047%** |
| **Off-Centre 500 N Point Load (DP)** | Plain MLP (64–64–32) | $-774.18$ | $-1.5379$ | 983.369% | $+2240.95\%$ |

* **Modal frequency identification:** Recovers all five off-centre resonances (`3143.15, 7733.06, 12267.50, 15140.23, 16036.89 Hz`) within **`0.38 Hz` (`0.0025%`)** of the 0.5 mm ANSYS modal basis (`3143.12, 7733.01, 12267.67, 15140.61, 16036.83 Hz`).

### 2. Pure Physics Hard-IC Transient ODE-PINN (`34_pinn_forced_vibration_modelC.py`)

Solves $y''(\tau) + 2\zeta y'(\tau) + y(\tau) = 1$ with exact hard initial conditions $w(0) = \dot{w}(0) = 0$ via $(1 - e^{-\tau})^2$ in `10.53 s` on CPU using **zero ANSYS transient training points**, validated across all 401 time steps ($0$–$2.0\text{ ms}$) of the 0.5 mm ANSYS step-load trace. Summary CSV: `results/pinn_forced_vibration_modelC/pinn_transient_ode_verification.csv`.

| Damping $\zeta$ | $R^2$ vs. 0.5 mm ANSYS | RMSE ($\mu\text{m}$) | Peak PINN vs. ANSYS ($\mu\text{m}$) | PINN DLF vs. ANSYS DLF | DLF Error | Peak Time $t_{\mathrm{pk}}$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1.0%** | **0.99368** | 0.672 | 27.752 vs. 27.792 | 1.9663 vs. 1.9691 | **$-0.14\%$** | `0.1600 ms` (exact) |
| **2.0%** | **0.99474** | 0.525 | 27.371 vs. 27.400 | 1.9393 vs. 1.9413 | **$-0.11\%$** | `0.1600 ms` (exact) |
| **5.0%** | **0.99654** | 0.303 | 26.172 vs. 26.273 | 1.8543 vs. 1.8615 | **$-0.39\%$** | `0.1600 ms` (exact) |

### 3. Buckling Mindlin-PINN (`35_generate_buckling_dataset_modelC.py` & `36_pinn_buckling_modelC.py`)

Trained on 240 verified Fine-24 LHS Model C plates (120 SSSS + 120 CCCC; Fine-24 vs. 0.5 mm baseline audit: `+0.001%` SSSS, `-0.014%` CCCC, $|\sum F_z| = 0.0000\text{ N}$). Uses rectangular FSDT shear-corrected buckling and frequency priors (`5.78%` and `2.01%` MAPE at 0 training plates) plus an aspect-ratio-invariant vibration–buckling residual on 320 unlabelled collocation plates. Summary CSVs: `results/pinn_buckling_modelC/`.

| Training Plates $N_{\mathrm{train}}$ | PINN $N_{\mathrm{cr}}$ $R^2$ / MAPE | Plain ANN $N_{\mathrm{cr}}$ $R^2$ / MAPE | Error Reduction | PINN $f_1$ MAPE vs. ANN |
| :---: | :---: | :---: | :---: | :---: |
| **20** | **0.9968 / 4.65%** | 0.9258 / 16.58% | **$3.57\times$** | **1.88%** vs. 9.03% |
| **40** | **0.9965 / 4.02%** | 0.9054 / 16.63% | **$4.14\times$** | **1.91%** vs. 7.96% |
| **80** | **0.9973 / 2.92%** | 0.9773 / 7.66% | **$2.62\times$** | **1.57%** vs. 4.34% |
| **192** | **0.9982 / 1.80%** | 0.9929 / 2.99% | **$1.66\times$** | **1.09%** vs. 1.29% |

* **Zero-shot 0.5 mm benchmark ($c_f = 0.60$, unseen in training):**
  * **SSSS:** PINN `5939.12` vs. ANSYS `5951.70 kN/m` (**`-0.21%`**); $f_1$ `3130.58` vs. `3143.12 Hz` (**`-0.40%`**).
  * **CCCC:** PINN `14269.42` vs. ANSYS `14133.73 kN/m` (**`+0.96%`**); $f_1$ `5863.34` vs. `5844.37 Hz` (**`+0.32%`**).
  * **Inference speedup:** `0.27 ms` for 48 plates vs. `473.8 s` in Fine-24 ANSYS (**$1.75 \times 10^6\times$**).

| Harmonic Transfer-Function PINN (`fig18`) | Pure Physics Transient ODE-PINN (`fig19`) |
| :---: | :---: |
| ![Harmonic PINN](paper_figures/fig18_pinn_harmonic_uniform_offcenter.png) | ![Transient ODE-PINN](paper_figures/fig19_pinn_transient_step.png) |

![Buckling Mindlin-PINN](paper_figures/fig20_pinn_buckling_modelC.png)