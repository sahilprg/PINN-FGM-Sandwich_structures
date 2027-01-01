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

### ANSYS-Free Quickstart (`v2.0-ansys-free-emulator`)
```bash
pip install -r requirements-inference.txt  # Pure NumPy/SciPy/PyTorch (zero ANSYS / PyMAPDL)
python run_all_tests.py                    # Runs make_bundles.py + all 56/56 PyMAPDL-free tests
python run_all_tests.py --quick            # Fast ~35 s smoke verification
python 46_digital_twin_app.py              # Launches Hybrid Emulator + live fgmplate solver at [http://127.0.0.1:8050](http://127.0.0.1:8050)
```

## Script-to-Artifact Reproducibility Map

All 56 numbered scripts resolve directories via `config.py` (zero hard-coded local paths). Solver environment: **Python 3.12.2** + **ANSYS Mechanical APDL 2024 R1 (v24.1)** via `ansys-mapdl-core==0.74.1`.

| Scripts | Role & Status | Key Output CSVs / Bundles | Figures |
| :--- | :--- | :--- | :--- |
| `01`--`03` | Stage-1 literature verification (Nguyen 2015 / Singh 2024) & baseline ANN | `01_paper_validation.csv`, `02_paper_dataset.csv` | `fig01`--`fig02` |
| `04`--`14` | **Legacy coarse-mesh prototypes** (600-plate coarse datasets & mesh sweeps; superseded by Fine-24 `15`--`21`) | `05_modelA_*.csv` .. `14_ultrafine_*.csv` | `fig03`--`fig05` |
| `15`--`21` | Fine-24 (`a/24`) datasets & baseline Mindlin-PINN surrogates (Models A, B1, B2, C) | `15_modelA_fine24_*.csv`, `17_modelB1/B2_*.csv`, `20_modelC_fine24_*.csv` | `fig06`--`fig12` |
| `22`--`29` | 0.5 mm 125k-node Model C audit, 6-BC baselines & report figures | `24_modelC_0p5mm_6BC_baseline.csv` | `fig13`--`fig16` |
| `30`--`36`, `38` | 0.5 mm linear buckling, harmonic/transient forced vibration & dynamic/buckling surrogates | `modelC_fine24_buckling_dataset.csv`, `parametric_dynamic_twin_bundle.pt` | `fig17`--`fig24` |
| `37`, `39`--`45` | 3D `SOLID186` check, controlled physics ablation, zero-data DEM (circle/arbitrary/thermal/von Karman), Thermo-PINN & prototype inverse design (`45` superseded by `50`/`53`) | `pinn_ablation_uq_modelC/`, `pinn_dem_arbitrary_cutouts_modelC/`, `pinn_thermomechanical_modelC/` | `fig25`--`fig36` |
| `46` | Hybrid Simulation-Based Structural Design Emulator: fast mechanical PGRS (legacy thermal surrogate FROZEN — D5) + live ANSYS-free `fgmplate` `/api/confirm` & `/api/inverse` (modal, Layerwise, buckling, 8-mode FRF/shock, nonlinear $k(T)$ thermomechanics + Mori–Tanaka phase SF) | `results/safe_bundles/` + live `fgmplate/` | Live UI |
| `47`--`50` | ASME V&V 10 Phases U2--U5: 3D soft-core validity map, 4-corner GCI, clean Model C 5x5 CV + 15 OOD plates, strength/buckling/thermal envelope, interior inverse design | `results/vv_phase_u2_audit/` .. `results/vv_phase_u5_audit/`, `modelC_clean_10boot_conformal_bundle.pt` | `fig37`--`fig40` |
| `51` | **Phase U7:** True interior/edge 3D interlaminar shear, expanded `CCCC`/`CFFF`/`D/a=0.35` validity map + 10% stress gate, exact Script `41` (`28x14 mm` ellipse) convergence, analytical porous Navier + Kirsch SCF, live 10-plate ANSYS Mori--Tanaka | `results/vv_phase_u7_audit/*.csv` | `fig41` |
| `52` | **Phase U8:** Clean `2h`-excluded stresses for A/B1/B2, shell-valid filtered 5x5 CV, Model B2 outer-skin stress-prior fix, Nadeau--Bengio corrected t-tests, per-plate 15-plate OOD CSV & +12 large-hole active learning | `results/vv_phase_u8_audit/*.csv`, `modelC_clean_al_10boot_conformal_bundle.pt` | `fig42` |
| `53` | **Phase U9:** Repaired pure-shear & masked post-buckling thermal CSVs, 60-plate feasible-window Thermo-PINN (`dT = 10-65 K`), admissible `a/h=80` von Karman DEM, `SF >= 1.5` inverse design & tensor-superposition ANSYS check | `results/vv_phase_u9_audit/*.csv`, `modelC_feasible_thermo_pinn_bundle.pt` | `fig43` |
| `54`, `emulator_core.py` | **Phase U12:** Thick Model C (`a/h=7`) & B2 (`a/h=8.5`) 3D checks, live `NLGEOM,ON` audit of `w/h>0.2` cantilevers, all-22-layer core failure check, `V1-V4` taxonomy, LOCO grouped CV, 5-target OOD coverage & SHA-256 `weights_only=True` safe emulator (`16/16` unit tests) | `results/vv_phase_u12_audit/*.csv`, `results/safe_bundles/` | `fig44` |
| `55`, `.gitattributes`, `legacy/` | **Phase U13:** True 22-layer `KEYOPT(8)=2` core thermal audit (L09-L11 core amplification + Weibull $P_f$), fresh untouched 15-plate OOD holdout, exact Pagano (1970) 3D & Goodier (1936) bending SCF, soft-core GCI, fixed `V1-V4` taxonomy (`V2=0`, `V4=4`), stress-tail forensics, MC+Sobol input UQ, joint Mahalanobis gate (`1.1%` FRR), LF-safe SHA-256 manifest, `20/20` PyMAPDL-free tests & `legacy/` archive | `results/vv_phase_u13_audit/*.csv`, `results/safe_bundles/` | `fig45` |
| `56`, `46`, `config.py`, `requirements-inference.txt` | **Phase U14:** Live signed pure-shear buckling (`+tau`/`-tau`, zero `abs()`), 2 extra thick 3D checks (`a/h=7.0`), $T$-updated thermal buckling (`-0.31%`), explicit ceramic $\sigma_1$ conformal head (`8.10%` MAPE, `0%` true false-safe), hardened emulator (enforced `min_dT_cr_K`, strict `SCREENED_FEASIBLE`/`INFEASIBLE_CANDIDATE`, BC refusal, `w_th_um=None`, max-$\sigma$ gate, analytical 2-mode FRF), smooth allowables & `34/34` PyMAPDL-free tests | `results/vv_phase_u14_audit/*.csv`, `results/safe_bundles/` | `fig46` |
| `benchmarks/`, `CLAIMS_LEDGER.md`, `29`, `30`, `46`, `emulator_core.py` | **Phase 0 (`v0.9-audit`):** Independent exact-3D elasticity verification (`<=0.15%` vs. Li 2008 / Brischetto 2009 / Nguyen 2014 / Srinivas 1970; intact `SSSS` Model C `<=0.24%`), D2 canonical split-invariant `S_eq` fix (5 files), D1 fail-closed gate (`NaN`/missing-manifold refusal), D3 non-duplicated `0.5 mm` mode/buckling PNGs (MAC + SHA-256), D4 frozen disjoint split-conformal bundles (`214/73/73`, zero refit), D5 thermal safety freeze, D7 Model A/B1 exact-3D shell indicators & `34/34` PyMAPDL-free tests | `results/vv_phase_p0_audit/*.csv`, `results/safe_bundles/` | `fig13`--`fig14` (re-verified) |
| `fgmplate/`, `46`, `run_all_tests.py`, `tests/test_fgmplate_*.py`, `tests/test_phase2_emulator_solver.py` | **Phases 1–5 (`v2.0-ansys-free-emulator`):** Standalone NumPy/SciPy `fgmplate` solver replacing legacy ANSYS/PyMAPDL workflows — Tier 0 exact-3D, Tier 1a Ritz & Q8 SRI FSDT-$S_{\mathrm{eq}}$ (`0.007–0.045%` vs. `0.5 mm` ANSYS 6-BC), Tier 1b soft-core Layerwise (`+0.06%`/`+0.44%` vs. exact 3D), linear buckling (`-0.018%` to `-0.375%` across 8 `SSSS`/`CCCC` modes), 8-mode modal FRF/shock (`99.76%` static capture), nonlinear $k(T)$ thermomechanics (`<=0.087%` across 60 convective ANSYS plates, `-0.042%` updated-$T$ buckling) + Mori–Tanaka phase-level localisation, wired live into `/api/confirm` & `/api/inverse` (**56/56 PyMAPDL-free tests green**) | `results/vv_phase_p1_audit/`, `p3_audit/`, `p4_audit/` | Live UI & CSVs |

### Verified Validity Envelope & Phase 0 Audit Guardrails (`v0.9-audit`)
- **Terminology & Positioning:** The fast tabular model is a **Physics-Guided Residual Surrogate (PGRS)**; **PINN** refers strictly to the zero-data Variational DEM field solver and Hard-IC ODE-PINNs. At `15.72 kg/m^2`, Model C is not a lightweight honeycomb replacement—its equal-mass value is reducing the metal–ceramic interface $\sigma_{xx}$ discontinuity by ~98% (`15.11 -> 0.26 q0`) and keeping brittle $\mathrm{Al_2O_3}$ in compression under top pressure.
- **Model C (`SHELL281` / FSDT-$S_{\mathrm{eq}}$):** Exact 3D elasticity confirms intact `SSSS` Model C shell error is `<= 0.81%` ($f_1$) and `<= 1.32%` ($w$) down to `a/h = 5`, and all 7 intact `SSSS` FE rows agree with exact 3D within `0.24%`.
- **Soft-Core Models A & B1:** Single-rotation shell theory breaks down at low `a/h` (up to `-30% f1` / `+108% w` at `a/h = 7`); exact-3D intact-SS indicators flag `63/279` Model A `V1` rows and `36/284` Model B1 `V1` rows above `5%` deflection error. Soft-core panels require a layerwise/zig-zag solver (Phase 1b).
- **Thermal Safety Module (FROZEN — D5):** Thermal `SF >= 1.5` / `PASS` / Weibull $P_f$ claims from earlier prototypes (`50`, `53`) are **frozen and retracted** pending Phase 6 phase-level failure modeling, because `KEYOPT(8)=2` 22-layer auditing shows graded-core compressive `SF = 0.82–0.86` under immovable `SSSS-I`. Emulator `46` screens room-temperature mechanical faces only (pure-Al von Mises and pure-$\mathrm{Al_2O_3}$ $\sigma_1$).
- **Frozen Split-Conformal UQ & OOD:** Production bundles (`mech_al_10boot`, `ceramic_s1_10boot`) are fit strictly on `214` plates, calibrated once on disjoint `73` plates (zero refit), and achieve `95.9%–98.6%` one-sided coverage on the untouched `73`-plate blind split. On the independent 15-plate fresh OOD holdout, earlier active learning degraded $f_1$ MAPE (`1.59% -> 2.34%`) and $w$ MAPE (`4.83% -> 5.88%`, `w` coverage `12/15 = 80.0%`).
- **Fail-Closed Domain Gate:** `emulator_core.check_validity_gate` rejects `NaN`/`Inf`, negative or oversized holes, out-of-range parameters, and missing Mahalanobis manifold files without silent clipping (`56/56` PyMAPDL-free tests green via `python run_all_tests.py`). See `CLAIMS_LEDGER.md`.

## ANSYS-Free `fgmplate` Physics Suite (`v2.0-ansys-free-emulator`)

All core plate physics previously requiring ANSYS Mechanical APDL are now implemented natively in `fgmplate/` (pure NumPy/SciPy, zero PyMAPDL) and cross-verified against exact 3D elasticity and the archived ANSYS `SHELL281` baselines:

| Module | Physics & Formulation | Verified Accuracy (Zero ANSYS) |
| :--- | :--- | :--- |
| `fgmplate/exact.py`, `section.py`, `materials.py` | Tier 0 exact 3D Pagano/state-space elasticity, split-invariant $S_{\mathrm{eq}}$, Voigt & Mori–Tanaka | `0.04%–0.15%` vs. published 3D benchmarks; `4.4e-16` split invariance |
| `fgmplate/fsdt_ritz.py`, `fsdt_fe.py` | Tier 1a Legendre–Ritz (intact) & Q8 SRI 5-field FSDT-$S_{\mathrm{eq}}$ FE (holed, Barlow nodal stresses) | `0.007%–0.045%` $f_1$, `0.010%–0.103%` $w$ vs. `0.5 mm` 125k-node ANSYS (all 6 BCs, `~1.8 s`) |
| `fgmplate/layerwise.py`, `solver.py` | Tier 1b Layerwise Q8 zig-zag FE with automatic soft-core regime routing | Closes `ModelA_ah7_Ec200` FSDT breakdown (`-18.3%`/`+50.7%`) to **`+0.06%` $f_1$ / `+0.44%` $w$** vs. exact 3D |
| `fgmplate/buckling.py` | Linear uniaxial eigenvalue buckling via geometric stiffness $K_g$ (`SSSS`, `CCCC`) | **`-0.018%` to `-0.375%`** across all 8 `SSSS` + `CCCC` modes vs. `0.5 mm` ANSYS (`~2.0 s`) |
| `fgmplate/dynamics.py` | Multi-mode modal superposition harmonic FRF $|H(f)|$ & exact Duhamel half-sine shock | `99.764%` 8-mode static capture (`H(0) = 0.9976`); live emerald chart overlays in `46` |
| `fgmplate/thermo.py` | 1D nonlinear $k(z,T)$ conduction, Q8 SRI thermomechanical bending/prestress/modal, fixed-point $T$-updated buckling & Benveniste–Levin–Mori–Tanaka phase localisation | Max `0.039%` $f_1(T)$, `0.087%` $\Delta T_{\mathrm{cr}}$, `0.0070 K` $T_{\mathrm{Al,max}}$ vs. 60 convective ANSYS plates; **`-0.042%`** (`262.58 K` vs. `262.69 K`) updated-$T$ buckling; exposes core Al-matrix yield |

> **Honest Surrogate vs. Live Solver Boundary:** The fast tabular PGRS thermal surrogate in `predict()` remains **FROZEN (D5)**. Thermal and combined thermomechanical verification (`dT_K > 0`) runs exclusively through live `fgmplate/thermo.py` in `/api/confirm` and `/api/inverse` (`use_thermo_solver=True`), reporting explicit edge restraint (`SSSS-I` vs. `SSSS-M`) and through-thickness Mori–Tanaka constituent phase safety factors.
