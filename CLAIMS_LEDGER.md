# Claims Ledger (Phase 0 — `v0.9-audit`)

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
   - Exact-3D intact-SS shell indicators flag **129 / 63** of 279 Model A `V1` rows ($>2\%$ / $>5\%$ deflection error) and **82 / 36** of 284 Model B1 `V1` rows ($>2\%$ / $>5\%$); soft-core panels require a layerwise/zig-zag solver (Phase 1b).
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
7. **Software Safety & Verification (`tests/`, `make_bundles.py`):**
   - `config.compute_layered_section` and scripts `40/41/42/44` implement split-invariant equilibrium shear stiffness matching exact 3D reference to $4.4\times 10^{-16}$.
   - `emulator_core.check_validity_gate` fails closed on `NaN`/`Inf`, negative/oversized holes, and missing Mahalanobis manifold files.
   - All 12 `0.5 mm` modal and buckling figures (`fig13`, `fig14`) are verified non-duplicated via active `SET` eigenvalues, eigenvector MAC, and distinct SHA-256 hashes.

---

## Forbidden Claims (Strictly Prohibited Until New Evidence Exists)

- **"1,440 verified simulations"** $\rightarrow$ Use *"1,440 FE runs audited against exact 3D elasticity and shell-validity screens."*
- **"PINN"** for the tabular residual regressor $\rightarrow$ Call it a **Physics-Guided Residual Surrogate (PGRS)**; reserve **PINN** strictly for the zero-data Variational DEM field solver and ODE-PINNs.
- **"Thermally safe"**, **"SF $\ge$ 1.5"**, or **"$P_f \approx 0$ / $P_f \le 2.1\times 10^{-10}$"** $\rightarrow$ Thermal safety/inverse claims are **FROZEN** pending Phase 6 rebuild (22-layer `KEYOPT(8)=2` core reaches `SF = 0.82–0.86` under `SSSS-I`).
- **"Digital twin"** without live physical sensor/state updating $\rightarrow$ Call it a **Simulation-Based Structural Design Emulator**.
- **"Validated"**, **"certified"**, or **"industry-ready"** without physical coupon/modal/DIC experiments $\rightarrow$ Call it a **verified computational tool**.
- **"Active learning fixed OOD"** without also stating the fresh-OOD degradation (`f1: 1.59% -> 2.34%`, `w: 4.83% -> 5.88%`, `w` coverage `12/15`).
- **"Valid for $a/h \ge 10$"** for soft-core Models A/B1.
- **"Weibull allowable"** when computed as mean/2, or averaging MAPE across collinear top/bottom stress and strain targets.
