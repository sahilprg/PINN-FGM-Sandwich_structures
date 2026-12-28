# Physics-Informed Digital Twin for Asymmetric Perforated FGM Sandwich Plates

Automated ANSYS Mechanical APDL (`SHELL281` & 3D `SOLID186`) benchmarking paired with **Mindlin-prior residual surrogates**, **calibrated split-conformal UQ**, **zero-data Variational Deep Energy Method (DEM) PINNs**, and a **real-time interactive Digital Twin** for perforated Al / FGM-core / Al2O3 sandwich plates (Model C).

> **Linear-Elastic Benchmark Scope:** All static, modal, linear-buckling, thermomechanical, and von Karman large-deflection solves assume linear-elastic, intact constituent behaviour. Nominal stresses at elastic buckling (~1.19 GPa on stocky a/h = 20 plates), high-temperature sweeps (1.8-5.0 GPa, elastic dT_cr > 933 K Al melting point), and deep large deflection (7-11 GPa at w/h ~ 1) represent elastic bifurcation/geometric verification benchmarks rather than survivable service loads. Practical inverse design (`45`, `46`) enforces explicit elastic strength limits and sub-melting aluminium temperatures (T_Al_max <= 400 K << 933 K).

## Audited Phase 1-5 Results Summary

| Phase | Script(s) | Method & Honest Framing | Live ANSYS Verification Highlights |
| :--- | :--- | :--- | :--- |
| **Phase 1.1** | `37`, `37b` | 3D 20-node `SOLID186` shell-validity audit | `f1`: **+0.04%** (SSSS) / **+0.33%** (CCCC) vs. `SHELL281`; max `|sigma_zz|/sigma_eqv = 1.97%` |
| **Phase 1.2** | `31`, `33`, `34`, `38` | `RESVEC,ON` MSUP FRF, Modal-Param ID & Zero-Data Hard-IC ODE-PINNs | DP static truncation fixed (**+0.06%**); Mode 6 resolved (`16,037 Hz`, `18.46 um`); Modal-Param ID `0.045%`/`0.306%` unseen `zeta=2%` MAPE; zero-data ODE-PINN `R^2 = 0.9937-0.9965` (`DLF err <= 0.39%`) |
| **Phase 1.3** | `39` | Controlled ablation & 5-seed split-conformal UQ | **Honest ablation:** Mindlin prior drives the gain (`3.43%` prior-only vs. `3.46%` + soft losses vs. `7.66%` fair Plain ANN on 288 static-modal plates; `1.49%` vs. `1.93%` vs. `3.61%` on 192 buckling plates). Split-conformal 95% coverage: **96.7%** aggregate (`88.9%` on `f1`, `94.4%` on `w`, `100%` stresses/strain); **3.05x** OOD separation |
| **Phase 2.1** | `40` | Zero-data `D4`-symmetric Variational DEM-PINN (`M_nn=M_nt=Q_n=0`) | **0% FEA data:** SSSS `w -0.028%`, `f1 +0.025%`, `s_top +0.286%` (`R^2 >= 0.99975`), `|s_rr|/|s_tt| = 0.24%`, 4-fold sym `3.55e-14 MPa`; CCCC `f1 +0.460%`, `|s_rr|/|s_tt| = 0.46%`; same-plate Fig 28(b) |
| **Phase 2.2** | `41` | Zero-data DEM on arbitrary cutouts (Kirchhoff-compatible `M_nn=0`) | **0% FEA data:** 30 deg ellipse (`f1 +0.18%`, `s_top -5.19%`), off-centre hole (`f1 +0.08%`, `s_top +0.29%`), twin holes (`f1 -0.08%`, `s_top +5.06%`); `w R^2 >= 0.99994` |
| **Phase 3.1** | `42` | Zero-data 4-field Lame-enriched Thermo-DEM (28-layer Touloukian) | Prestressed `f1(dT)` within **+0.03% to +0.73%** (SSSS uniform) & **+0.00% to +0.24%** (SSSS gradient, 2D `R^2 = 0.99973`); `dT_cr +0.33%` |
| **Phase 3.2** | `43` | 96-plate Parametric Thermo-PINN (20 unseen plates) | `f1(dT) 1.97%` (`R^2 = 0.9968`), `dT_cr 3.44%` (`R^2 = 0.9968`), exact `0.00 um` intact CCCC bowing & `16.58%` MAPE (`R^2 = 0.9615`) on bowed plates (2.22x-3.48x better mean MAPE than Plain ANN; at N=76 ANN has slightly higher `s_top R^2` `0.868` vs. `0.858` while PINN wins MAPE `16.77%` vs. `19.62%`) |
| **Phase 4** | `44` | Zero-data 4-field von Karman nonlinear DEM vs. `NLGEOM,ON` | **0% FEA data** up to `w/h ~ 1.0`: 2D `R^2 >= 0.9983` across 20 `+/-Z` steps; captures **+58.33%** ANSYS (`+55.74%` DEM) asymmetric load-direction deflection |
| **Phase 5.1** | `45` | Physical-constraint UQ Pareto & closed-loop inverse design | `1,495 plates/s`; enforces `T_Al_max <= 400 K`, elastic strength & buckling SF >= 4-5; 4000 Hz inverse hit verified live in ANSYS at **3975.8 Hz (-0.60%)**, `5/5` inside 95% CI, `4/4` UQ-Safe (conservative `11.7-13.0%` `dT_cr` margin) |
| **Phase 5.2** | `46` | Real-time local web Digital Twin (`http://127.0.0.1:8050`) | Loads all 3 PyTorch bundles in `0.02 s`; **15.2 ms** inference latency; live split-conformal OOD gauge + `0.46 s` in-browser inverse design |

## Quick Start (Interactive Digital Twin)

```powershell
# 1. Verify all 3 PyTorch bundles, OOD gauge & inverse API
.\venv\Scripts\python.exe 46_digital_twin_app.py --self-test

# 2. Launch the browser Digital Twin at http://127.0.0.1:8050
.\venv\Scripts\python.exe 46_digital_twin_app.py
```

## Key Repository Structure

- `main.tex`: Audited technical manuscript synchronized with all Phase 1-5 CSVs and figures.
- `31`--`36`: 0.5 mm buckling, `RESVEC,ON` forced harmonic/transient benchmarks, modal-parameter ID, and transient ODE-PINN.
- `37`--`46`: Full Phase 1-5 pipeline (3D audit, parametric ODE-PINNs, ablation/conformal UQ, zero-data DEM, thermomechanics, von Karman nonlinearity, inverse design, and Digital Twin app).
- `paper_figures/`: 54 high-DPI (300 DPI) publication figures (`fig01`--`fig36`).
- `results/`: Verified CSV datasets and benchmark tables.

---

## ASME V&V 10 Audit (Phases U1-U5) & ANSYS-Free Reproducibility

Following a critical V&V audit of physical realism, soft-core shell validity, statistical rigor, and portability, five upgrade phases (`47`--`50`, `config.py`, `tests/`, `make_bundles.py`) were executed and verified against live ANSYS Mechanical APDL (v24.1):

| Phase | Script / File | Key Verified Outcome |
| :--- | :--- | :--- |
| **U1 (Foundation)** | `config.py`, `requirements.txt`, `tests/test_section_integrals.py` | Portable `BASE_DIR`, pinned packages, `5/5` physics unit tests passing, explicit `SSSS-M` vs. `SSSS-I` definitions. |
| **U2 (3D Validity & GCI)** | `47_vv_shell_validity_and_gci.py` (`fig37`) | Mapped `< 2%` `SHELL281` vs. `SOLID186` boundary (Model C valid down to $a/h=10$; soft Model A fails below $a/h=20$ at $E_c=250$ MPa). Hole-rim interlaminar $|\tau_{rz}|$ relief: `-26%` B1, `-90%` C. Stage-1 `n=10` gap vs. 3D solid: `-0.63%` / `-0.65%` (3D sits `-6.2%` / `-12.9%` below Singh et al. Table 3). 4-corner Richardson GCI: `0.000%` on $f_1, w$ and `<= 2.85%` on rim stresses. |
| **U3 (Clean CV & OOD)** | `48_vv_clean_stress_cv_and_ood.py` (`fig38`) | $2h$ corner exclusion cut `CFCF`/`CFFF` stress error from `-36%`/`-19%` to `-0.83%`/`-0.05%`. Unified 4-model 5x5 CV (25 folds, mean +/- SD): Model C Clean `3.13 +/- 0.50%` ($f_1: 0.80\%, w: 1.72\%$), paired $p=0.377$ for soft losses. 10-member bootstrap conformal UQ: `97.2%` ID coverage on $f_1, w$, plus 15 live ANSYS OOD plates (`4.61%` $f_1$, `66.7%` cov, `3.0x` $\sigma$). |
| **U4 (Physical Realism)** | `49_vv_strength_buckling_nonlinear_thermal.py` (`fig39`) | Strength-vs-buckling crossover (uniaxial `a/h=80`, biaxial `a/h=60`), admissible `a/h=80` von Karman +/-Z asymmetry (`-37.0%` `SSSS-I` vs. `-0.1%` `SSSS-M`), convective $k(T)$ thermal feasibility (`50 K` elastic, `>=100 K` Al yield), and `30 deg` ellipse tip mesh sensitivity (`+11.8%` at `0.4 mm`). |
| **U5 (Physical Inverse)** | `50_vv_physical_inverse_design.py` (`fig40`), `make_bundles.py` | 5-fold $\Delta T_{\mathrm{cr}}$ OOF MAPE `5.66%` (`+1.54%` mean bias). Screened 6,000 strict-interior panels under combined `1000 N` + `50 K` convective (`h=1000 W/m^2K`): `5/5` live ANSYS picks pass inside 95% CI (`f1` within `+/-0.53%`) and within constituent limits (`Al = 230-269/275 MPa`, `T_Al = 346-347 K`). |

### ANSYS-Free Quickstart
```bash
pip install -r requirements.txt
python tests/test_section_integrals.py   # 5/5 analytical & section-integral unit tests
python make_bundles.py                   # Verifies portable bundles (<600 KB) & Digital Twin self-test
python 46_digital_twin_app.py            # Launches local web Digital Twin (uses 39/38/43 bundles; 50 uses 48's clean 10-boot bundle)
```
