# benchmarks/ — independent reference solutions for FG sandwich plates (no ANSYS, no Torch)

`fgm_sandwich_exact.py`
* exact 3D linear elasticity for simply supported (diaphragm) plates: state-space transfer matrix, 4th-order Magnus per sub-layer
* FSDT Navier with full A-B-D coupling and I0/I1/I2 inertia, with k = 5/6 or with the energy-consistent (equilibrium) shear stiffness `shear_stiffness_equilibrium` (this is what SHELL281 uses — reproduces the repo's intact SSSS labels to <= 0.01 %)
* profiles: `profile_fgm_core` (Model C convention: Al bottom face, core V_c = s^n with s = 0 at the Al side, Al2O3 top face) and `profile_fgm_faces` (Zenkour / Li hard-core sandwich)

Verification already run (scripts in this folder, outputs alongside):
| Script | Reference | Result |
|---|---|---|
| verify_vs_literature.py | Srinivas 3D homogeneous (0.0932); Li, Iu & Kou 2008 3D (24 values via Natarajan & Manickam 2012 Table 8) | 0.09315; max 0.15 % (<= 0.04 % for a/h >= 10) |
| verify_brischetto.py | Brischetto 2009 JoMMS Table 5 LM4, 1-8-1 FGM core (= Model C cf 0.8) | <= 0.04 % (and shows the "global z" reading of the law is wrong) |
| verify_brischetto_stress.py | Brischetto 2009 Tables 6-7 | kappa=1 exact to 4 digits; kappa>=5 transverse stresses differ <= 5 % — LM4 is the one off (independent CLPT-equilibrium check = 0.21550 vs mine 0.21549 vs LM4 0.2055) |
| verify_typeB_natarajan.py | Natarajan & Manickam 2012 Table 9 | only matches after using THEIR complement grading law (see trap below); then FSDT <= 0.05 % |
| check_repo_labels.py | repo intact SSSS Model C ANSYS labels (7 rows) | f1 within -0.21..-0.02 %, w within -0.03..+0.24 % of exact 3D |
| check_modelA_labels.py | repo intact SSSS Model A labels (8 rows) | shell vs 3D: f1 -5.9..0 %, w 0..+10 % (soft-core FSDT model-form error) |
| validity_map_modelC.py | — | SHELL281-equivalent FSDT vs 3D, Model C intact SSSS: max 0.8 % f1 / 1.3 % w even at a/h = 5 |
| validity_map_modelA.py / modelA_row_indicator.py | — | wax core: up to +108 % w / -30 % f1 at a/h 7; 63 of 279 "V1 valid" Model A rows have >5 % shell w error |
| fgm_benefit_3d.py | — | equal-mass graded core vs abrupt bilayer: interface in-plane stress jump 15.1 q0 -> 0.26 q0 |

Convention trap: "Type B / FGM core" in Natarajan & Manickam (2012) uses ceramic fraction 1 - s^n (complement of Model C) — identical only at n = 1; their n = 0 core is all metal, Model C's n = 0 core is all ceramic.

Tests: copy `fgm_sandwich_exact.py` to `<repo>/benchmarks/` and `test_exact_3d_benchmarks.py` to `<repo>/tests/`. The strict-xfail test turns red once `fix_shear_flow_bug.patch` is applied — then delete the xfail marker.
After applying the patch, retrain/re-export any bundle whose input features use S_exact (emulator_core mech features), otherwise frozen weights see shifted features.
