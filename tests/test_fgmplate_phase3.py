"""Phase 3 verification: Linear buckling (vs analytical & 0.5 mm ANSYS) and multi-mode modal dynamics."""
import math
import os
import time
import unittest
import pandas as pd

import fgmplate as fp


class TestFgmplatePhase3(unittest.TestCase):
    def test_intact_ssss_buckling_matches_analytical_fsdt(self):
        # Square intact isotropic plate: exact FSDT uniaxial buckling N_cr = (4*pi^2*D/a^2) / (1 + 2*pi^2*D/(a^2*S))
        h = 0.005
        a = b = 0.10
        layers = [(-0.5 * h, 0.5 * h, 70e9, 0.30, 2707.0)]
        sec = fp.compute_section(layers)
        D = sec.D[0, 0]
        S = sec.S_eq
        n_clpt = 4.0 * (math.pi ** 2) * D / (a * a)
        n_fsdt_exact_kN_m = (n_clpt / (1.0 + 2.0 * (math.pi ** 2) * D / (a * a * S))) / 1000.0

        res = fp.solve_buckling_fe(sec, a, b, d_hole_m=0.0, bc="SSSS", nx_intact=10, ny_intact=10, n_modes=2)
        err_pct = (res["N_cr1_kN_per_m"] / n_fsdt_exact_kN_m - 1.0) * 100.0
        self.assertLess(abs(err_pct), 0.15, f"Intact SSSS buckling err={err_pct:.4f}%")

    def test_holed_modelC_buckling_matches_0p5mm_ansys_ssss_and_cccc(self):
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        ref_df = pd.read_csv(os.path.join(root, "results", "ansys_buckling_modelC_0p5mm", "modelC_0p5mm_buckling_summary.csv"))

        layers = fp.build_modelC_layers(0.005, 0.60, 2.0, n_core=20, law="voigt", fixed_nu=0.30)
        sec = fp.compute_section(layers)

        print("\n=== PHASE 3 LINEAR BUCKLING vs 0.5 mm 125k-NODE ANSYS BASELINE (Model C, D=20 mm) ===")
        out_rows = []
        for bc_name in ("SSSS", "CCCC"):
            t0 = time.time()
            res = fp.solve_buckling_fe(sec, 0.10, 0.10, d_hole_m=0.020, bc=bc_name, n_ref_per_m=1000.0, n_modes=4, n_sector=10, n_radial=7)
            dt = time.time() - t0
            self.assertAlmostEqual(res["fx_applied_N"], 100.0, places=3)

            sub = ref_df[ref_df["BC"] == bc_name].sort_values("Mode")
            for m_idx, (_, r) in enumerate(sub.iterrows()):
                ncr_a = float(r["N_cr_kN_per_m"])
                ncr_fe = res["N_cr_kN_per_m"][m_idx]
                err = (ncr_fe / ncr_a - 1.0) * 100.0
                out_rows.append({
                    "BC": bc_name, "Mode": m_idx + 1, "time_s": round(dt, 3),
                    "Ncr_ANSYS_kN_m": ncr_a, "Ncr_FE_kN_m": round(ncr_fe, 2), "dNcr_pct": round(err, 4),
                })
                print(f"  {bc_name} Mode {m_idx+1} ({dt:.2f}s) | N_cr = {ncr_fe:9.2f} vs {ncr_a:9.2f} kN/m ({err:+.3f}%)")
                # Tight verification gate: <= 0.6% on Modes 1-4 against 0.5 mm ANSYS
                self.assertLess(abs(err), 0.60, f"{bc_name} Mode {m_idx+1} buckling error {err:.3f}% too large")

        out_dir = os.path.join(root, "results", "vv_phase_p3_audit")
        os.makedirs(out_dir, exist_ok=True)
        pd.DataFrame(out_rows).to_csv(os.path.join(out_dir, "tier1a_buckling_vs_0p5mm_ansys.csv"), index=False)

    def test_modal_dynamics_frf_and_half_sine_shock(self):
        layers = fp.build_modelC_layers(0.005, 0.60, 2.0, n_core=20)
        sec = fp.compute_section(layers)
        dyn = fp.solve_modal_dynamics(sec, 0.10, 0.10, d_hole_m=0.020, bc="SSSS", load_N=1000.0, zeta=0.02, td_ratio=0.50, n_modes=8)
        # Static limit H(0) ~ 1.0 (8 modes capture >98% of static deflection)
        self.assertGreater(dyn["modal_static_capture_pct"], 98.0)
        self.assertLess(abs(dyn["frf_H0"] - 1.0), 0.02)
        # Half-sine shock at td/T1 = 0.50, zeta = 0.02 -> classic DAF ~ 1.65 - 1.80
        self.assertGreater(dyn["daf_peak"], 1.55)
        self.assertLess(dyn["daf_peak"], 1.85)
        # Resonance peak at f1 with zeta=0.02 -> Q ~ 1/(2*zeta) = 25 (slightly lower on discrete grid)
        self.assertGreater(dyn["frf_peak_H"], 15.0)
        print(
            f"\n  [Modal Dynamics, Model C D=20 mm SSSS] 8-mode static capture={dyn['modal_static_capture_pct']}% | "
            f"H(0)={dyn['frf_H0']} | Peak |H|={dyn['frf_peak_H']} at {dyn['frf_peak_f_Hz']} Hz | "
            f"Half-sine DAF={dyn['daf_peak']} (w_peak={dyn['w_dyn_peak_um']} um)"
        )


if __name__ == "__main__":
    unittest.main()
