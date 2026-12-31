"""Phase 1A verification: fgmplate Tier 0 & Tier 1a Ritz vs exact 3D and all 43 intact ANSYS rows."""
import os
import unittest
import numpy as np
import pandas as pd

import fgmplate as fp


class TestFgmplatePhase1A(unittest.TestCase):
    def test_section_split_invariance_and_mori_tanaka(self):
        L1 = fp.build_modelC_layers(0.005, 0.60, 2.0, n_core=20, law="voigt")
        L2 = fp.build_modelC_layers(0.005, 0.60, 2.0, n_core=40, law="voigt")
        s1 = fp.compute_section(L1)
        s2 = fp.compute_section(L2)
        # Discretization converges cleanly; exact layer-splitting of identical layers is machine-exact
        L_split = []
        for za, zb, E, nu, rho in L1:
            zm = 0.5 * (za + zb)
            L_split.extend([(za, zm, E, nu, rho), (zm, zb, E, nu, rho)])
        s_sp = fp.compute_section(L_split)
        self.assertLess(abs(s1.S_eq / s_sp.S_eq - 1.0), 1e-12)
        self.assertLess(abs(s1.D_eff / s_sp.D_eff - 1.0), 1e-12)
        # Mori-Tanaka produces lower stiffness than Voigt at 50% ceramic
        E_v, _, _ = fp.homogenize(0.5, law="voigt")
        E_mt, nu_mt, _ = fp.homogenize(0.5, law="mori_tanaka")
        self.assertLess(E_mt, E_v)
        self.assertAlmostEqual(nu_mt, 0.2872, places=3)

    def test_tier1a_ritz_matches_tier0_navier_ssss_movable(self):
        layers = fp.build_modelC_layers(0.005, 0.60, 2.0, n_core=20)
        sec = fp.compute_section(layers)
        t0 = fp.solve_navier_fsdt(layers, 0.10, 0.10, q0_Pa=1.0, shear="eq")
        t1 = fp.solve_ritz_fsdt(sec, 0.10, 0.10, bc="SSSS", inplane_restraint="movable", load_N=1.0, load_type="sinusoidal", n_terms=10)
        self.assertLess(abs(t1["f1_Hz"] / t0["f1_Hz"] - 1.0), 5e-4)
        self.assertLess(abs(t1["w_center_m"] / t0["w_sin_m"] - 1.0), 5e-4)
        t3d = fp.solve_exact_3d(layers, 0.10, 0.10, q0_Pa=1.0, nsub=4)
        self.assertLess(abs(t1["f1_Hz"] / t3d["f1_Hz"] - 1.0), 2e-3)
        self.assertLess(abs(t1["w_center_m"] / t3d["w_sin_m"] - 1.0), 2e-3)

    def test_tier1a_ritz_reproduces_all_43_intact_ansys_modelC_rows(self):
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        df = pd.read_csv(os.path.join(root, "results", "vv_phase_u13_audit", "ModelC_validity_tagged_u13.csv"))
        intact = df[df["d_hole_mm"] == 0.0].copy()
        self.assertEqual(len(intact), 43)

        rows = []
        for _, r in intact.iterrows():
            layers = fp.build_modelC_layers(r.h_mm * 1e-3, r.core_frac, r.n_grad, n_core=20, law="voigt", fixed_nu=0.30)
            sec = fp.compute_section(layers)
            res = fp.solve_ritz_fsdt(sec, r.a_mm * 1e-3, r.b_mm * 1e-3, bc=r.BC, inplane_restraint="movable", load_N=r.Load_N, load_type="uniform", n_terms=10)
            df1_pct = (res["f1_Hz"] / r.f1_Hz - 1.0) * 100.0
            dw_pct = ((res["w_max_m"] * 1e3) / r.w_max_mm - 1.0) * 100.0
            rows.append({
                "BC": r.BC, "a_mm": r.a_mm, "b_mm": r.b_mm, "h_mm": r.h_mm,
                "core_frac": r.core_frac, "n_grad": r.n_grad,
                "f1_ANSYS_Hz": r.f1_Hz, "f1_Ritz_Hz": round(res["f1_Hz"], 3), "df1_pct": round(df1_pct, 4),
                "w_ANSYS_mm": r.w_max_mm, "w_Ritz_mm": round(res["w_max_m"] * 1e3, 6), "dw_pct": round(dw_pct, 4),
            })

        out_dir = os.path.join(root, "results", "vv_phase_p1_audit")
        os.makedirs(out_dir, exist_ok=True)
        out_df = pd.DataFrame(rows)
        out_df.to_csv(os.path.join(out_dir, "tier1a_ritz_vs_ansys_intact.csv"), index=False)

        # Print per-BC signed-error summary
        print("\n=== TIER 1a FSDT-S_eq RITZ vs ALL 43 INTACT ANSYS MODEL C ROWS ===")
        for bc_name, grp in out_df.groupby("BC", sort=True):
            print(
                f"  {bc_name:4s} (n={len(grp):2d}) | "
                f"f1 max|err|={grp['df1_pct'].abs().max():.3f}% (median={grp['df1_pct'].median():+.3f}%) | "
                f"w max|err|={grp['dw_pct'].abs().max():.3f}% (median={grp['dw_pct'].median():+.3f}%)"
            )

        # Tight verification gate: <= 0.5% across all 43 intact plates & all 6 BCs
        self.assertLess(out_df["df1_pct"].abs().max(), 0.50)
        self.assertLess(out_df["dw_pct"].abs().max(), 0.50)


if __name__ == "__main__":
    unittest.main()
