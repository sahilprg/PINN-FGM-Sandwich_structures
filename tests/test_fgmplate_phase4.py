"""Phase 4 verification: nonlinear k(T) conduction, Q8 SRI thermomechanical FE, updated-T buckling & Mori-Tanaka localisation."""
import os
import unittest
import numpy as np
import pandas as pd

import fgmplate as fp


class TestFgmplatePhase4(unittest.TestCase):
    def test_mori_tanaka_thermoelastic_localisation_invariants(self):
        # Exact macro-stress equilibrium: (1-vc)*sig_Al + vc*sig_Cer == sig_macro to machine precision
        sig_macro = np.array([[120e6, -85e6, 35e6], [-200e6, -150e6, 0.0], [0.0, 0.0, 0.0]])
        for vc in (0.0, 0.25, 0.50, 0.75, 1.0):
            loc = fp.localize_phase_stresses_mt(sig_macro, vc=vc, T_K=400.0, strain_mode="integral")
            vm = 1.0 - vc
            for comp, idx in (("sxx_Pa", 0), ("syy_Pa", 1), ("sxy_Pa", 2)):
                avg = vm * loc["Al"][comp] + vc * loc["Cer"][comp]
                np.testing.assert_allclose(avg, sig_macro[:, idx], rtol=1e-12, atol=1e-6)
            # Macro out-of-plane szz must also average to zero identically
            avg_zz = vm * loc["Al"]["szz_Pa"] + vc * loc["Cer"]["szz_Pa"]
            np.testing.assert_allclose(avg_zz, 0.0, atol=1e-6)

        # Free thermal expansion (sig_macro=0, T=400 K): Al matrix must be in compression (<0), Al2O3 in tension (>0)
        loc_free = fp.localize_phase_stresses_mt(np.zeros((1, 3)), vc=0.50, T_K=400.0)
        self.assertLess(loc_free["sig_h_res_Al_MPa"], -10.0)
        self.assertGreater(loc_free["sig_h_res_Cer_MPa"], 10.0)
        self.assertAlmostEqual(loc_free["sig_h_res_Al_MPa"] + loc_free["sig_h_res_Cer_MPa"], 0.0, places=9)

        # Fail-closed below 300 K
        with self.assertRaises(ValueError):
            fp.props_constituents_T(250.0)

    def test_convective_thermo_fe_matches_ansys_u9_subset(self):
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        df = pd.read_csv(os.path.join(root, "results", "vv_phase_u9_audit", "feasible_convective_thermo_60plates_ansys.csv"))
        # Test 6 diverse plates spanning low/high dT and low/high h_conv
        idxs = [0, 2, 4, 15, 30, 55]
        for i in idxs:
            r = df.iloc[i]
            res = fp.solve_thermo_fe(
                a_m=float(r["a_mm"]) * 1e-3, b_m=float(r["b_mm"]) * 1e-3, h_m=float(r["h_mm"]) * 1e-3,
                core_frac=float(r["core_frac"]), n_grad=float(r["n_grad"]),
                d_hole_m=float(r["d_hole_mm"]) * 1e-3, bc="SSSS", inplane_restraint="immovable",
                dT_K=float(r["dT_hot_K"]), thermal_mode="convective", h_conv=float(r["h_conv_Wm2K"]),
                law="voigt", strain_mode="instantaneous", n_sector=8, n_radial=6, n_modes=2, run_buckle=True,
            )
            self.assertLess(abs(res["T_Al_max_K"] - float(r["T_Al_max_K"])), 0.15)
            self.assertLess(abs(res["f1_T_Hz"] / float(r["f1_T_Hz"]) - 1.0), 0.008)
            self.assertLess(abs(res["dT_cr_implied_K"] / float(r["dT_cr_K"]) - 1.0), 0.015)

    def test_updated_T_thermal_buckling_matches_u14_audit(self):
        # Baseline Model C (100x100x5 mm, cf=0.60, n=2.0, D=20 mm, SSSS-I, h_conv=1000 W/m^2K)
        # U14 ANSYS incremental audit: Iter0 (35 K) -> 263.50 K; Iter1 (263.5 K) -> 262.69 K
        upd = fp.solve_updated_thermal_buckling(
            a_m=0.10, b_m=0.10, h_m=0.005, core_frac=0.60, n_grad=2.0, d_hole_m=0.020,
            bc="SSSS", inplane_restraint="immovable", dT_init_K=35.0,
            thermal_mode="convective", h_conv=1000.0, strain_mode="integral",
            n_sector=8, n_radial=6,
        )
        self.assertTrue(upd["converged"], f"Updated-T buckling failed to converge: {upd}")
        self.assertLess(abs(upd["dT_cr_K"] / 262.69 - 1.0), 0.005, f"dT_cr={upd['dT_cr_K']} vs 262.69 K")
        print(f"\n  [T-Updated Thermal Buckling, Model C SSSS-I] converged in {upd['n_iter']} iters -> dT_cr = {upd['dT_cr_K']} K (ANSYS U14 ref: 262.69 K)")

    def test_ssss_movable_vs_immovable_and_core_phase_yield_exposure(self):
        # Immovable SSSS-I starts stiffer at 300 K due to asymmetric B11 restraint, but softens
        # >2x faster under heating and drives >2x higher Al compressive stress than movable SSSS-M.
        r_imm0 = fp.solve_thermo_fe(
            0.10, 0.10, 0.005, 0.60, 2.0, d_hole_m=0.020, bc="SSSS", inplane_restraint="immovable",
            dT_K=0.0, thermal_mode="convective", h_conv=1000.0, strain_mode="integral", run_buckle=False,
        )
        r_mov0 = fp.solve_thermo_fe(
            0.10, 0.10, 0.005, 0.60, 2.0, d_hole_m=0.020, bc="SSSS", inplane_restraint="movable",
            dT_K=0.0, thermal_mode="convective", h_conv=1000.0, strain_mode="integral", run_buckle=False,
        )
        r_imm = fp.solve_thermo_fe(
            0.10, 0.10, 0.005, 0.60, 2.0, d_hole_m=0.020, bc="SSSS", inplane_restraint="immovable",
            dT_K=35.0, thermal_mode="convective", h_conv=1000.0, strain_mode="integral",
        )
        r_mov = fp.solve_thermo_fe(
            0.10, 0.10, 0.005, 0.60, 2.0, d_hole_m=0.020, bc="SSSS", inplane_restraint="movable",
            dT_K=35.0, thermal_mode="convective", h_conv=1000.0, strain_mode="integral",
        )
        drop_imm = 1.0 - (r_imm["f1_T_Hz"] / r_imm0["f1_T_Hz"])
        drop_mov = 1.0 - (r_mov["f1_T_Hz"] / r_mov0["f1_T_Hz"])
        self.assertGreater(drop_imm, 2.0 * drop_mov)
        self.assertGreater(r_imm["stresses"]["Al_bot_clean_vm_MPa"], r_mov["stresses"]["Al_bot_clean_vm_MPa"] * 1.5)
        # Under SSSS-I at dT=35 K, Mori-Tanaka core Al-matrix SF must be strictly tighter than pure-Al bottom face SF
        self.assertLess(r_imm["stresses"]["phase_mt"]["min_SF_Al_matrix"], r_imm["stresses"]["Al_face_SF"])
        print(
            f"  [SSSS-I vs SSSS-M @ dT=35 K] f1_T: {r_imm['f1_T_Hz']} vs {r_mov['f1_T_Hz']} Hz | "
            f"SSSS-I Al_face_SF={r_imm['stresses']['Al_face_SF']} vs Core MT Al_matrix_SF={r_imm['stresses']['phase_mt']['min_SF_Al_matrix']}"
        )


if __name__ == "__main__":
    unittest.main()
