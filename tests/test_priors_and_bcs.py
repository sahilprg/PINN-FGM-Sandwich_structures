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


if __name__ == "__main__":
    unittest.main()
