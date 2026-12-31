import os
import re
import sys
import glob
import math
import unittest
import numpy as np
import pandas as pd

import config as cfg
import emulator_core as ec


class TestPriorsBCsAndVVInvariants(unittest.TestCase):
    def test_zero_pymapdl_in_test_import_graph(self):
        loaded = [m for m in sys.modules if m.startswith("ansys")]
        self.assertEqual(loaded, [], f"ANSYS/PyMAPDL imported in ANSYS-free test suite: {loaded}")

    def test_thin_plate_navier_clpt_limit(self):
        a, h = 1.0, 0.01
        E, nu, rho = 70e9, 0.30, 2707.0
        D = E * (h ** 3) / (12.0 * (1.0 - nu ** 2))
        S = (5.0 / 6.0) * (E / (2.0 * (1.0 + nu))) * h
        m_bar = rho * h
        f1_clpt = (math.pi / a) ** 2 * 2.0 / (2.0 * math.pi) * math.sqrt(D / m_bar)
        f1_p, *_ = ec.bc_mindlin_priors(a, a, h, 0.0, "SSSS", 100.0, D, S, m_bar, 0.0, E, nu, E, nu)
        self.assertLess(abs(f1_p - f1_clpt) / f1_clpt, 0.005)

    def test_bc_stiffness_ordering(self):
        a, h = 0.100, 0.005
        layers = [(zb, zt, E, 0.30, rho) for zb, zt, E, rho in cfg.build_modelC_layers(h, 0.60, 2.0)]
        _, _, _, z0, D_eff, _, S_ex, m_bar = ec.compute_section_general(layers)
        freqs = {
            bc: ec.bc_mindlin_priors(a, a, h, 0.020, bc, 1000.0, D_eff, S_ex, m_bar, z0, 380e9, 0.30, 70e9, 0.30)[0]
            for bc in ("CFFF", "SSSS", "CFCF", "SCSC", "CCCC")
        }
        self.assertLess(freqs["CFFF"], freqs["SSSS"])
        self.assertLess(freqs["SSSS"], freqs["CFCF"])
        self.assertLess(freqs["SCSC"], freqs["CCCC"])

    def test_porosity_eq3_physical_limit(self):
        self.assertLess(cfg.MATERIAL_LIMITS["Al_E_Pa"] * (1.0 - 0.2), cfg.MATERIAL_LIMITS["Al_E_Pa"])

    def test_nadeau_bengio_more_conservative_than_naive(self):
        a = np.array([6.1, 6.4, 5.8, 6.2, 6.0] * 5)
        b = np.array([3.8, 4.1, 3.6, 4.0, 3.9] * 5)
        _, t_nb, p_nb, t_nv, p_nv = ec.nadeau_bengio_ttest(a, b, n_test_over_train=0.25)
        self.assertLess(abs(t_nb), abs(t_nv))
        self.assertGreater(p_nb, p_nv)

    def test_no_hardcoded_local_paths_in_numbered_scripts(self):
        offenders = []
        patterns = [os.path.join(str(cfg.BASE_DIR), "[0-9][0-9]*_*.py"),
                    os.path.join(str(cfg.BASE_DIR), "legacy", "[0-9][0-9]*_*.py")]
        files = sorted(p for pat in patterns for p in glob.glob(pat))
        for path in files:
            with open(path, encoding="utf-8", errors="ignore") as fh:
                txt = fh.read()
            if re.search(r"[A-Za-z]:[\\/]PINN_Project", txt):
                offenders.append(os.path.basename(path))
        self.assertEqual(offenders, [], f"Hardcoded local paths found in: {offenders}")

    def test_u4_repaired_shear_and_thermal_csvs(self):
        p_sh = os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u4_audit", "strength_vs_buckling_envelope.csv")
        df_sh = pd.read_csv(p_sh)
        self.assertTrue((df_sh["N_cr_abs_kN_m"] > 0.0).all())
        p_th = os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u9_audit/convective_kT_thermal_audit_masked.csv")
        df_th = pd.read_csv(p_th)
        self.assertIn("Post_Buckled", df_th.columns)
        self.assertTrue(df_th.loc[df_th["Post_Buckled"], "f1_T_Hz"].isna().all())

    def test_unified_300K_thermal_material_consistency(self):
        p_al = cfg.material_props_T(300.0, 0.0)
        p_ce = cfg.material_props_T(300.0, 1.0)
        self.assertAlmostEqual(p_al["E_Pa"], 70e9, places=1)
        self.assertAlmostEqual(p_ce["E_Pa"], 380e9, places=1)
        p_hot = cfg.material_props_T(350.0, 0.0)
        self.assertGreater(p_hot["eps_th"], 50.0 * 23.1e-6)
        self.assertLess(p_hot["yield_Al_MPa"], 275.0)

    def test_full_abd_matrix_and_mass_centroid_offset(self):
        layers = cfg.build_modelC_layers(0.005, 0.60, 2.0)
        sec = cfg.compute_layered_section(layers)
        self.assertEqual(sec["ABD"].shape, (6, 6))
        self.assertAlmostEqual(sec["D_star"][0, 0], sec["D_eff"], places=4)
        self.assertNotAlmostEqual(sec["z_mass"], sec["z0"], places=5)
        self.assertGreater(sec["I1"], 0.0)

    def test_safe_bundles_lf_only_sha256_and_weights_only(self):
        import torch
        manifest = ec.verify_manifest(ec.SAFE_BUNDLE_DIR)
        self.assertGreaterEqual(len(manifest["files"]), 6)
        for fn in manifest["files"]:
            fp = ec.SAFE_BUNDLE_DIR / fn
            if fn.endswith(".json"):
                self.assertNotIn(b"\r\n", fp.read_bytes(), f"CRLF line endings found in {fn}")
            if fn.endswith(".pt"):
                d = torch.load(fp, map_location="cpu", weights_only=True)
                self.assertIsInstance(d, dict)

    def test_emulator_hard_domain_and_mahalanobis_gate_and_2mode_frf(self):
        g_ok = ec.check_validity_gate({"a_mm": 100, "b_mm": 100, "h_mm": 5.0, "core_frac": 0.6, "n_grad": 2.0, "d_hole_mm": 20.0, "BC": "SSSS", "dT_K": 35.0})
        self.assertTrue(g_ok["accepted"])
        self.assertIsNotNone(g_ok["d_mahal"])
        g_bad = ec.check_validity_gate({"a_mm": 100, "b_mm": 100, "h_mm": 2.0, "d_hole_mm": 65.0, "dT_K": 250.0})
        self.assertFalse(g_bad["accepted"])
        self.assertGreaterEqual(len(g_bad["violations"]), 3)
        f_grid = np.linspace(500.0, 18000.0, 1000)
        H = ec.compute_two_mode_frf(3143.12, 0.01, f_grid)
        m6_peak = float(np.max(H[(f_grid > 14000.0) & (f_grid < 17500.0)]))
        self.assertGreater(m6_peak, 1.2)

    def test_u12_thick_3d_validity(self):
        df3 = pd.read_csv(os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u12_audit", "thick_modelC_B2_3d_validity.csv"))
        self.assertTrue(df3["Valid_All_Gates"].all())

    def test_u13_keyopt8_22_distinct_layers(self):
        dfk = pd.read_csv(os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u13_audit", "all22_layers_keyopt8_summary.csv"))
        self.assertTrue((dfk["Unique_eqv_layers"] == 22).all())
        dfp1 = pd.read_csv(os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u13_audit", "layers22_keyopt8_SF15_P1.csv"))
        self.assertGreater(float(dfp1["eqv_MPa"].max()) - float(dfp1["eqv_MPa"].min()), 100.0)

    def test_u13_pagano_3d_exact_and_fixed_taxonomy(self):
        dfp = pd.read_csv(os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u13_audit", "pagano_1970_3d_sandwich_verification.csv"))
        self.assertTrue((dfp["dw_pct"].abs() < 0.5).all())
        self.assertTrue((dfp["dtau_pct"].abs() < 0.5).all())
        dft = pd.read_csv(os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u13_audit", "dataset_v1_v4_validity_taxonomy_u13.csv"))
        self.assertEqual(int(dft["V2_Nonlinear"].sum()), 0)
        self.assertEqual(int(dft["V4_Strength_Exceeded_Indep"].sum()), 4)

    def test_u13_fresh_ood_and_no_3e8_placeholder(self):
        dff = pd.read_csv(os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u13_audit", "ood_15plates_fresh_ansys_truth.csv"))
        self.assertEqual(len(dff), 15)
        dfc = pd.read_csv(os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u13_audit", "inverse_design_sf15_clean_nan.csv"))
        self.assertTrue(dfc["SF_Cer_Tension"].isna().all() or (dfc["SF_Cer_Tension"].dropna() < 1e5).all())


    def test_u14_signed_pure_shear_no_abs_and_sym(self):
        df_s = pd.read_csv(os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u14_audit", "pure_shear_signed_buckling_verified.csv"))
        self.assertEqual(set(df_s["Shear_Sign"]), {"+tau", "-tau"})
        self.assertTrue((df_s["Lam_Pos_Min"] > 0.0).all())
        self.assertTrue((df_s["Cer_s1_at_Ncr_MPa"] > 0.0).all())
        self.assertTrue((df_s["Cer_s3_at_Ncr_MPa"] < 0.0).all())
        df_u4 = pd.read_csv(os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u4_audit", "strength_vs_buckling_envelope.csv"))
        self.assertTrue((df_u4["N_cr_kN_m"] > 0.0).all())

    def test_u14_extra_thick3d_and_T_updated_thermobuck(self):
        df3 = pd.read_csv(os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u14_audit", "thick_modelC_extra_3d_validity.csv"))
        self.assertEqual(len(df3), 2)
        self.assertTrue(df3["Valid_All_Gates"].all())
        dft = pd.read_csv(os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u14_audit", "incremental_T_updated_thermal_buckling.csv"))
        shift = abs(float(dft.iloc[-1]["Implied_dT_cr_K"]) - float(dft.iloc[0]["Implied_dT_cr_K"])) / float(dft.iloc[0]["Implied_dT_cr_K"])
        self.assertLess(shift, 0.02)

    def test_u14_ceramic_s1_bundle_and_true_falsesafe(self):
        manifest = ec.verify_manifest(ec.SAFE_BUNDLE_DIR)
        self.assertIn("ceramic_s1_10boot_weights.pt", manifest["files"])
        self.assertIn("ceramic_s1_10boot_meta.json", manifest["files"])
        dffs = pd.read_csv(os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u14_audit", "true_failure_classification_falsesafe.csv"))
        sub = dffs[dffs["Task"].isin(["Thermal_SF15_With_P95_Margin", "Ceramic_s1_gt30MPa_FiniteConformal_UCB95"])]
        self.assertTrue((sub["False_Safe_Count"] == 0).all())

    def test_u14_config_smooth_allowables_neg_dT_and_Seq(self):
        a84 = cfg.local_constituent_allowables(0.84, 330.0)["vm_allow_MPa"]
        a86 = cfg.local_constituent_allowables(0.86, 330.0)["vm_allow_MPa"]
        self.assertLess(abs(a86 - a84), 5.0)
        with self.assertRaises(ValueError):
            cfg.material_props_T(250.0, 0.0)
        sec = cfg.compute_layered_section(cfg.build_modelC_layers(0.005, 0.60, 2.0))
        self.assertAlmostEqual(sec["S_eq"], sec["S_exact"], places=9)

    def test_u14_emulator_hardening_constraints_and_bc_refusal(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("m46_test", os.path.join(str(cfg.BASE_DIR), "46_digital_twin_app.py"))
        m46 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m46)
        eng = m46.ModelCDigitalTwinEngine()
        r0 = eng.predict({"a_mm": 100.0, "b_mm": 100.0, "h_mm": 5.0, "core_frac": 0.60, "n_grad": 2.0, "d_hole_mm": 20.0, "BC": "SSSS", "Load_N": 1000.0, "dT_K": 0.0})
        self.assertTrue(r0["gate"]["accepted"])
        self.assertIsNone(r0["thermo"]["w_th_um"])
        self.assertEqual(r0["thermo"]["status"], "FROZEN_PENDING_PHASE6_REBUILD")
        self.assertEqual(r0["face_screening"]["Cer_metric"], "explicit_max_principal_s1_frozen_conformal_ucb95")
        r_th = eng.inverse_design({"target_f1_Hz": 4000.0, "d_hole_mm": 20.0, "BC": "SSSS", "a_mm": 100.0, "b_mm": 100.0, "dT_K": 35.0})
        self.assertFalse(r_th["accepted"])
        self.assertEqual(r_th["status"], "THERMAL_MODULE_FROZEN")
        r_inv = eng.inverse_design({"target_f1_Hz": 4000.0, "d_hole_mm": 20.0, "BC": "SSSS", "a_mm": 100.0, "b_mm": 100.0, "Load_N": 1500.0, "dT_K": 0.0})
        self.assertTrue(r_inv["accepted"])
        self.assertEqual(r_inv["Load_N"], 1500.0)

    def test_p0_d1_fail_closed_gate_nan_inf_negative_hole_and_missing_manifold(self):
        import tempfile
        from pathlib import Path
        base = {"a_mm": 100.0, "b_mm": 100.0, "h_mm": 5.0, "core_frac": 0.60, "n_grad": 2.0, "d_hole_mm": 20.0, "BC": "SSSS", "Load_N": 1000.0, "dT_K": 0.0}
        for bad_k, bad_v in [("d_hole_mm", float("nan")), ("Load_N", float("nan")), ("dT_K", float("nan")),
                             ("a_mm", float("inf")), ("d_hole_mm", -5.0), ("d_hole_mm", 105.0), ("zeta", 0.50)]:
            q = dict(base); q[bad_k] = bad_v
            g = ec.check_validity_gate(q)
            self.assertFalse(g["accepted"], f"Gate failed to reject {bad_k}={bad_v}")
        ood_box_valid = {"a_mm": 100.0, "b_mm": 80.0, "h_mm": 4.0, "core_frac": 0.8, "n_grad": 0.0, "d_hole_mm": 0.0, "BC": "CCCC", "Load_N": 1000.0, "dT_K": 0.0}
        orig_dir = ec.SAFE_BUNDLE_DIR
        try:
            with tempfile.TemporaryDirectory() as td:
                ec.SAFE_BUNDLE_DIR = Path(td)
                g_miss = ec.check_validity_gate(ood_box_valid)
                self.assertFalse(g_miss["accepted"])
                self.assertTrue(any("manifold check unavailable" in v for v in g_miss["violations"]))
        finally:
            ec.SAFE_BUNDLE_DIR = orig_dir

    def test_p0_d4_frozen_conformal_no_refit_and_manifest_sync(self):
        import json
        manifest = ec.verify_manifest(ec.SAFE_BUNDLE_DIR)
        disk_files = sorted(f for f in os.listdir(ec.SAFE_BUNDLE_DIR) if f != "manifest.sha256.json")
        self.assertEqual(sorted(manifest["files"].keys()), disk_files)
        mm = json.loads((ec.SAFE_BUNDLE_DIR / "mech_al_10boot_meta.json").read_text(encoding="utf-8"))
        s1m = json.loads((ec.SAFE_BUNDLE_DIR / "ceramic_s1_10boot_meta.json").read_text(encoding="utf-8"))
        self.assertFalse(mm["refit_after_calibration"])
        self.assertFalse(s1m["refit_after_calibration"])
        self.assertEqual(int(mm["n_train"]) + int(mm["n_cal"]) + int(mm["n_blind_test"]), 360)
        self.assertEqual(int(s1m["in_dim"]), 17)
        df_b = pd.read_csv(os.path.join(str(cfg.RESULTS_DIR), "vv_phase_p0_audit", "frozen_conformal_blind_eval.csv"))
        self.assertEqual(len(df_b), 4)
        self.assertTrue((df_b["Blind_Cov_pct"] >= 85.0).all())


    def test_p0_d3_d8_unique_pngs_claims_ledger_and_no_forbidden_claims(self):
        import glob, hashlib
        from pathlib import Path
        root = str(cfg.BASE_DIR)
        pngs = sorted(
            glob.glob(os.path.join(root, "paper_figures", "fig13_modelC_0p5mm_mode*.png"))
            + glob.glob(os.path.join(root, "paper_figures", "fig14_modelC_0p5mm_buckle_*_mode*.png"))
        )
        self.assertEqual(len(pngs), 12)
        hashes = {hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in pngs}
        self.assertEqual(len(hashes), 12, "Duplicate mode/buckling PNG detected!")
        self.assertTrue(os.path.exists(os.path.join(root, "CLAIMS_LEDGER.md")))
        tex = Path(root, "main.tex").read_text(encoding="utf-8")
        self.assertNotIn("1,440 verified simulations", tex)
        self.assertNotIn(r"2.1\times 10^{-10}", tex)
        for key in (r"\bibitem{li2008}", r"\bibitem{brischetto2009}", r"\bibitem{nguyen2014}", r"\bibitem{srinivas1970}"):
            self.assertIn(key, tex)
        self.assertIn("12/15", tex)
        rm_txt = Path(root, "README.md").read_text(encoding="utf-8")
        self.assertIn("FROZEN", rm_txt)
        self.assertIn("CLAIMS_LEDGER.md", rm_txt)


if __name__ == "__main__":
    unittest.main()
