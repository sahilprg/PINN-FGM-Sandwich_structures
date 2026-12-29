import os
import re
import glob
import math
import unittest
from importlib.machinery import SourceFileLoader
import numpy as np
import pandas as pd

import config as cfg

m48 = SourceFileLoader("m48", os.path.join(str(cfg.BASE_DIR), "48_vv_clean_stress_cv_and_ood.py")).load_module()
m52 = SourceFileLoader("m52", os.path.join(str(cfg.BASE_DIR), "52_vv_clean_ab1b2_b2prior_stats_ood_al.py")).load_module()


class TestPriorsBCsAndVVInvariants(unittest.TestCase):
    def test_thin_plate_navier_clpt_limit(self):
        a, h = 1.0, 0.01
        E, nu, rho = 70e9, 0.30, 2707.0
        D = E * (h ** 3) / (12.0 * (1.0 - nu ** 2))
        S = (5.0 / 6.0) * (E / (2.0 * (1.0 + nu))) * h
        m_bar = rho * h
        f1_clpt = (math.pi / a) ** 2 * 2.0 / (2.0 * math.pi) * math.sqrt(D / m_bar)
        f1_p, *_ = m48.bc_mindlin_priors(a, a, h, 0.0, "SSSS", 100.0, D, S, m_bar, 0.0, E, nu, E, nu)
        self.assertLess(abs(f1_p - f1_clpt) / f1_clpt, 0.005)

    def test_bc_stiffness_ordering(self):
        a, h = 0.100, 0.005
        layers = [(zb, zt, E, 0.30, rho) for zb, zt, E, rho in cfg.build_modelC_layers(h, 0.60, 2.0)]
        _, _, _, z0, D_eff, _, S_ex, m_bar = m48.compute_section_general(layers)
        freqs = {
            bc: m48.bc_mindlin_priors(a, a, h, 0.020, bc, 1000.0, D_eff, S_ex, m_bar, z0, 380e9, 0.30, 70e9, 0.30)[0]
            for bc in ("CFFF", "SSSS", "CFCF", "SCSC", "CCCC")
        }
        self.assertLess(freqs["CFFF"], freqs["SSSS"])
        self.assertLess(freqs["SSSS"], freqs["CFCF"])
        self.assertLess(freqs["CFCF"], freqs["SCSC"])
        self.assertLess(freqs["SCSC"], freqs["CCCC"])

    def test_porosity_eq3_physical_limit(self):
        E_m, E_c = 70.0, 380.0
        self.assertGreater(E_m - (E_c + E_m) * math.log(1.0 + 0.2 / 2.0), 25.0)
        self.assertLess(E_m - (E_c + E_m) * math.log(1.0 + 0.4 / 2.0), -10.0)

    def test_nadeau_bengio_more_conservative_than_naive(self):
        rng = np.random.default_rng(0)
        a = 5.0 + rng.normal(0.0, 0.5, size=25)
        b = a - 0.35 + rng.normal(0.0, 0.25, size=25)
        _, t_nb, p_nb, t_nv, p_nv = m52.nadeau_bengio_ttest(a, b, n_test_over_train=0.25)
        self.assertLess(abs(t_nb), abs(t_nv))
        self.assertGreater(p_nb, p_nv)

    def test_u4_repaired_shear_and_thermal_csvs(self):
        df_sb = pd.read_csv(os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u4_audit", "strength_vs_buckling_envelope.csv"))
        sh = df_sb[df_sb["LoadCase"] == "pure_shear"]
        self.assertTrue((sh["Governing"] == "Strength").all())
        self.assertTrue((sh["Ratio_Ncr_to_Nfail"] > 1.0).all())
        df_th = pd.read_csv(os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u4_audit", "convective_kT_thermal_audit.csv"))
        pb = df_th[df_th["Post_Buckled"] == True]
        self.assertGreaterEqual(len(pb), 2)
        self.assertTrue(pb["f1_T_Hz"].isna().all())

    def test_no_hardcoded_local_paths_in_numbered_scripts(self):
        for p in sorted(glob.glob(os.path.join(str(cfg.BASE_DIR), "[0-9][0-9]_*.py"))):
            with open(p, encoding="utf-8") as fh:
                t = fh.read()
            self.assertIsNone(re.search(r"D:[\\/]PINN_Project", t), f"Hardcoded path left in {p}")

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

    def test_safe_bundles_sha256_and_weights_only(self):
        import torch, emulator_core as ec
        manifest = ec.verify_manifest(ec.SAFE_BUNDLE_DIR)
        self.assertGreaterEqual(len(manifest["files"]), 6)
        for fn in manifest["files"]:
            if fn.endswith(".pt"):
                d = torch.load(ec.SAFE_BUNDLE_DIR / fn, map_location="cpu", weights_only=True)
                self.assertIsInstance(d, dict)

    def test_emulator_hard_domain_rejection_and_2mode_frf(self):
        import emulator_core as ec
        g_bad = ec.check_validity_gate({"a_mm": 100, "b_mm": 100, "h_mm": 2.0, "d_hole_mm": 65.0, "dT_K": 250.0})
        self.assertFalse(g_bad["accepted"])
        self.assertGreaterEqual(len(g_bad["violations"]), 3)
        f_grid = np.linspace(500.0, 18000.0, 1000)
        H = ec.compute_two_mode_frf(3143.12, 0.01, f_grid)
        m6_peak = float(np.max(H[(f_grid > 14000.0) & (f_grid < 17500.0)]))
        self.assertGreater(m6_peak, 1.2)

    def test_u12_thick_3d_and_all22_core_invariants(self):
        df3 = pd.read_csv(os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u12_audit", "thick_modelC_B2_3d_validity.csv"))
        self.assertTrue(df3["Valid_All_Gates"].all())
        dfc = pd.read_csv(os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u12_audit", "all22_layers_core_failure_audit.csv"))
        sf_picks = dfc[dfc["Design"].str.startswith("SF15_")]
        self.assertEqual(len(sf_picks), 3)
        self.assertTrue((sf_picks["Min_SF_All22"] >= 1.5).all())
        self.assertFalse(dfc["Core_Governs_Over_Skins"].any())


if __name__ == "__main__":
    unittest.main()
