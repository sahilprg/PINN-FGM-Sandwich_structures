# Claims Ledger (Phase 0–5 — `v2.0-ansys-free-emulator`)

Every quantitative claim in the manuscript, README, code, and presentations must trace to a verified artifact in this repository.

## Allowed Claims (Verified Evidence On Disk)

1. **Independent Exact 3D Elasticity Verification (`benchmarks/fgm_sandwich_exact.py`, `tests/test_exact_3d_benchmarks.py`):**
   - Our analytical 3D transfer-matrix solver reproduces published 3D benchmarks (Li, Iu & Kou 2008; Brischetto 2009; Nguyen et al. 2014; Natarajan & Manickam 2012; Srinivas et al. 1970) within **0.04%–0.15%**.
   - All 7 intact simply-supported (`SSSS`) Model C ANSYS `SHELL281` rows in the dataset agree with exact 3D elasticity within **0.24%** on $f_1$ and $w$.
2. **`SHELL281` Equivalence & Model C Shell-Validity Range (`benchmarks/validity_map_modelC_fsdtSeq_vs_3D.csv`):**
   - `SHELL281` reproduces FSDT with energy-consistent (equilibrium) transverse shear stiffness ($S_{\mathrm{eq}}$) to $\le 0.01\%$ across all 15 checked intact `SSSS` rows (Models A and C).
   - For Model C (intact `SSSS`), FSDT-$S_{\mathrm{eq}}$ shell-vs-3D model-form error is $\le 0.81\%$ on $f_1$ and $\le 1.32\%$ on $w$ down to $a/h = 5$.
3. **Soft-Core Model-Form Breakdown (`results/vv_phase_p0_audit/ModelA_rows_with_shell_modelform_indicator.csv`, `ModelB1_rows_with_shell_modelform_indicator.csv`):**
   - For wax-core sandwiches, single-rotation FSDT fails at low $a/h$ (reaching $-30\%$ $f_1$ and $+108\%$ $w$ at $a/h = 7$ on Model A).
   - Exact-3D intact-SS shell indicators flag **129 / 63** of 279 Model A `V1` rows ($>2\%$ / $>5\%$ deflection error) and **82 / 36** of 284 Model B1 `V1` rows ($>2\%$ / $>5\%$); soft-core panels require a layerwise/zig-zag solver (resolved in Phase 1c via `fgmplate/layerwise.py`).
4. **Equal-Mass Physical Value of Grading (`benchmarks/fgm_benefit_interface_stress_3D.csv`):**
   - Model C ($15.72\ \mathrm{kg/m^2}$) is **not** a lightweight aerospace sandwich (~$5\times$ heavier than an equal-$D$ Al-honeycomb panel).
   - Under top-side sinusoidal pressure ($a/h = 10$, `SSSS`, exact 3D), equal-mass grading ($c_f = 0.6, n = 1$) reduces the metal–ceramic interface $\sigma_{xx}$ discontinuity by **~98%** ($15.11\,q_0 \to 0.26\,q_0$), keeps the brittle $\mathrm{Al_2O_3}$ top face in compression ($-13.84\,q_0$ vs. $+18.43\,q_0$ tension in an abrupt bilayer), and increases stiffness by 12%.
5. **Frozen Disjoint Split-Conformal UQ (`results/vv_phase_p0_audit/frozen_conformal_blind_eval.csv`):**
   - Model C Physics-Guided Residual Surrogate (PGRS) trained strictly on $n_{\mathrm{train}} = 214$, calibrated once on disjoint $n_{\mathrm{cal}} = 73$ (frozen, zero refit), and evaluated on untouched $n_{\mathrm{blind}} = 73$ achieves one-sided nominal 95% coverage:
     - $f_1$ (lower): MAPE `0.73%`, P95 `2.36%`, coverage `72/73` (`98.6%`, Clopper–Pearson 95% CI `[92.6%, 100.0%]`).
     - $w_{\max}$ (upper): MAPE `2.23%`, P95 `6.18%`, coverage `70/73` (`95.9%`, CP95 `[88.5%, 99.1%]`).
     - Bottom Al $\sigma_{\mathrm{vM}}$ (upper): MAPE `4.61%`, P95 `15.21%`, coverage `72/73` (`98.6%`, CP95 `[92.6%, 100.0%]`).
     - Top $\mathrm{Al_2O_3}$ $\sigma_1$ (upper): MAPE `12.55%`, P95 `42.68%`, coverage `72/73` (`98.6%`, CP95 `[92.6%, 100.0%]`).
6. **Honest Active-Learning & Baseline Reporting:**
   - On the original 15-plate OOD set (near-duplicate AL cohort), $f_1$ MAPE drops `4.03% -> 1.90%` (`93.3%` coverage); on an independent 15-plate fresh OOD holdout, active learning degrades $f_1$ MAPE `1.59% -> 2.34%` and $w$ MAPE `4.83% -> 5.88%` (`w` coverage `12/15 = 80.0%`, CP95 `[51.9%, 95.7%]`).
   - Simple residual Extra-Trees come within ~`0.5%–1%` of the neural PGRS on grouped leave-one-core-family-out CV; the analytical prior drives the primary gain.
7. **Software Safety & Verification (`tests/`, `make_bundles.py`, `run_all_tests.py`):**
   - `config.compute_layered_section` and scripts `40/41/42/44` implement split-invariant equilibrium shear stiffness matching exact 3D reference to $4.4\times 10^{-16}$.
   - `emulator_core.check_validity_gate` fails closed on `NaN`/`Inf`, negative/oversized holes, and missing Mahalanobis manifold files.
   - All 12 `0.5 mm` modal and buckling figures (`fig13`, `fig14`) are verified non-duplicated via active `SET` eigenvalues, eigenvector MAC, and distinct SHA-256 hashes.
8. **ANSYS-Free Static & Modal Solver (`fgmplate/fsdt_ritz.py`, `fgmplate/fsdt_fe.py`, `results/vv_phase_p1_audit/`):**
   - Tier 1a Legendre–Ritz reproduces all 43 intact Model C ANSYS rows across all 6 BCs within `<= 0.020%` ($f_1$) and `<= 0.126%` ($w$).
   - Tier 1a Q8 SRI FSDT-$S_{\mathrm{eq}}$ FE reproduces the `0.5 mm` 125k-node 6-BC holed Model C ANSYS baseline (`D = 20 mm`) within **`0.007%–0.045%`** ($f_1$) and **`0.010%–0.103%`** ($w$) in `~1.8 s` per plate with zero ANSYS/PyMAPDL dependency, and cross-verifies the 360-plate Model C archive within `<= 0.134%` ($f_1$) and `<= 0.268%` ($w$).
9. **Soft-Core Zig-Zag Layerwise FE (`fgmplate/layerwise.py`, `results/vv_phase_p1_audit/tier1b_layerwise_vs_exact3d.csv`):**
   - Tier 1b Layerwise Q8 FE eliminates single-rotation FSDT breakdown on soft-core panels (`ModelA_ah7_Ec200`: FSDT `-18.27%` $f_1$ / `+50.69%` $w$ $\to$ Layerwise **`+0.06%` $f_1$ / `+0.44%` $w$** vs. exact 3D elasticity in `0.21–0.83 s`), automatically engaged by `fgmplate.solve_plate()`.
10. **ANSYS-Free Linear Buckling & Multi-Mode Modal Dynamics (`fgmplate/buckling.py`, `fgmplate/dynamics.py`, `results/vv_phase_p3_audit/tier1a_buckling_vs_0p5mm_ansys.csv`):**
    - Linear uniaxial eigenvalue buckling ($K_g$) reproduces all 8 `0.5 mm` ANSYS `SSSS` + `CCCC` buckling modes (`Modes 1–4`, Model C `D = 20 mm`) within **`-0.018%` to `-0.375%`** (`~2.0 s` per BC).
    - True 8-mode modal superposition dynamics (`fgmplate/dynamics.py`) captures `99.764%` of static deflection (`H(0) = 0.9976`) and computes per-plate FRF $|H(f)|$ and exact Duhamel half-sine shock transients without fixed baseline modal-participation ratios.
11. **ANSYS-Free Thermomechanical FE & Mori–Tanaka Phase-Level Localisation (`fgmplate/thermo.py`, `results/vv_phase_p4_audit/tier1a_thermo_vs_ansys_60plates.csv`):**
    - Across all 60 convective ANSYS `SHELL281` plates (`SSSS-I`, `h_conv = 464–3646 W/m^2K`), `fgmplate.solve_thermo_fe` matches $T_{\mathrm{Al,max}}$ within **`0.0070 K`**, prestressed $f_1(T)$ within **`0.039%`** max (`+0.015%` median), and $\Delta T_{\mathrm{cr}}$ within **`0.087%`** max (`-0.028%` median).
    - Fixed-point $T$-updated thermal buckling (`solve_updated_thermal_buckling`) converges in 3 iterations to **`262.58 K`** vs. U14 ANSYS `262.69 K` (**`-0.042%`**).
    - Exact Benveniste–Levin–Mori–Tanaka thermoelastic localisation satisfies $(1-v_c)\boldsymbol{\sigma}_{\mathrm{Al}} + v_c\boldsymbol{\sigma}_{\mathrm{Cer}} = \bar{\boldsymbol{\sigma}}$ to `1e-12` and exposes core Al-matrix yield hidden by face-only checks (`2 / 25` face-safe plates in the 60-plate set fall below core `MT_Al_SF < 1.50`; baseline `SSSS-I` at `35 K` gives face `SF = 1.444` vs. core `MT_Al_SF = 1.283`).
12. **Hybrid Emulator + Live Solver Loop (`46_digital_twin_app.py`, `tests/test_phase2_emulator_solver.py`, `run_all_tests.py`):**
    - `46_digital_twin_app.py` combines millisecond PGRS screening with live ANSYS-free `fgmplate` confirmation (`/api/confirm`) and closed-loop `/api/inverse` (including live thermomechanical inverse design with `use_thermo_solver=True` enforcing Mori–Tanaka phase safety factors). The legacy PyTorch thermal surrogate in `predict()` remains explicitly **FROZEN (D5)**. All **60/60 PyMAPDL-free tests** pass via `python run_all_tests.py`.

---

## Forbidden Claims (Strictly Prohibited Until New Evidence Exists)

- **"1,440 verified simulations"** $\rightarrow$ Use *"1,440 archived FE runs audited against exact 3D elasticity, shell-validity screens, and `fgmplate`."*
- **"PINN"** for the tabular residual regressor $\rightarrow$ Call it a **Physics-Guided Residual Surrogate (PGRS)**; reserve **PINN** strictly for the zero-data Variational DEM field solver and ODE-PINNs.
- **"Thermally safe"**, **"SF $\ge$ 1.5"**, or **"$P_f \approx 0$ / $P_f \le 2.1\times 10^{-10}$"** from the legacy PGRS thermal surrogate (`50`, `53`, `predict()`) $\rightarrow$ Surrogate thermal claims remain **FROZEN (D5)**. Live thermomechanical screening via `fgmplate/thermo.py` must state explicit edge restraint (`SSSS-I` vs. `SSSS-M`), $(\Delta T, h_{\mathrm{conv}})$, and through-thickness Mori–Tanaka constituent phase SF (computational verification only, not experimental qualification).
- **"Digital twin"** without live physical sensor/state updating $\rightarrow$ Call it a **Simulation-Based Structural Design Emulator**.
- **"Validated"**, **"certified"**, or **"industry-ready"** without physical coupon/modal/DIC experiments $\rightarrow$ Call it a **verified computational tool**.
- **"Active learning fixed OOD"** without also stating the fresh-OOD degradation (`f1: 1.59% -> 2.34%`, `w: 4.83% -> 5.88%`, `w` coverage `12/15`).
- **"Valid for $a/h \ge 10$"** for soft-core Models A/B1 under single-rotation FSDT (soft-core panels require Tier 1b Layerwise FE).
- **"Weibull allowable"** when computed as mean/2, or averaging MAPE across collinear top/bottom stress and strain targets.

---

## Revision January 2027 (independent re-verification before release)

Allowed (evidence: `benchmarks/`, `results/vv_phase_p1_audit/`, `results/vv_phase_p3_audit/`, `tests/test_app_public_hardening.py`):
- `fgmplate` Q8 FE and Ritz reproduce published homogeneous Mindlin plate frequencies (CCCC t/L = 0.1: 1.5910 / 3.0388 / 4.2624; CCCC and SSSS t/L = 0.01) within 0.02 % from a 16 x 16 mesh.
- Buckling element: thin-plate k = 3.998 (SSSS) and 10.05-10.06 (CCCC) against classical 4.00 and 10.07.
- The D = 20 mm hole lowers Model C uniaxial buckling by **10.6 % (SSSS) and 11.1 % (CCCC)** relative to the same plate without the hole solved with the same verified element (intact 6660.2 and 15904.7 kN/m).
- Face stresses from `fgmplate` vs the 360-plate ANSYS archive: median 0.34 %, P95 4.7 %, max 14.2 % (regenerated `tier1a_fe_vs_ansys_modelC_360.csv`; the earlier file pre-dated Barlow recovery).
- Layerwise element vs exact 3D on six further wax-core cases (a/h 7-30): <= 0.06 % f1, <= 0.57 % w. Automatic routing now sends every section with modulus contrast > 10 to the layerwise element below a/h = 50 (was 25).
- Public web app: malformed/oversized requests return 400/413, out-of-range solver requests are refused before solving, solver concurrency is bounded; 60/60 PyMAPDL-free tests.

Forbidden (superseded):
- "The hole lowers buckling by 9.08 % (SSSS) / 13.18 % (CCCC)" (compared against a closed-form intact estimate with Voigt shear and no in-plane coupling).
- Intact modal references 3226.43 / 8003.13 / 12706.60 Hz (use FSDT-S_eq 3215.6 / 7938.3 / 12547.4 Hz; exact 3D f1 = 3216.5 Hz).

