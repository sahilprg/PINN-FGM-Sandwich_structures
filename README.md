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
