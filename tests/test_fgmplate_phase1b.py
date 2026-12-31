"""Phase 1B verification: Q8 SRI FSDT-S_eq FE vs Tier 0, locking check (a/h=100), convergence & 0.5 mm 6-BC ANSYS baseline."""
import os
import time
import unittest
import pandas as pd

import fgmplate as fp


class TestFgmplatePhase1B(unittest.TestCase):
    def test_q8_sri_matches_tier0_and_zero_shear_locking_at_ah100(self):
        # Moderately thick (a/h = 20) & ultra-thin locking stress-test (a/h = 100)
        for ah in (20.0, 100.0):
            with self.subTest(ah=ah):
                h = 0.005
                a = b = ah * h
                layers = fp.build_modelC_layers(h, 0.60, 2.0, n_core=20)
                sec = fp.compute_section(layers)
                t0 = fp.solve_navier_fsdt(layers, a, b, q0_Pa=1.0, shear="eq")
                fe = fp.solve_fe_fsdt(sec, layers, a, b, d_hole_m=0.0, bc="SSSS", load_N=1.0, load_type="sinusoidal", nx_intact=10, ny_intact=10)
                self.assertLess(abs(fe["f1_Hz"] / t0["f1_Hz"] - 1.0), 1e-3)
                self.assertLess(abs(fe["w_max_m"] / t0["w_sin_m"] - 1.0), 1e-3)

    def test_q8_sri_holed_mesh_convergence_and_0p5mm_6bc_ansys_baseline(self):
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        base_csv = os.path.join(root, "results", "24_modelC_0p5mm_6BC_baseline.csv")
        df_base = pd.read_csv(base_csv)

        layers = fp.build_modelC_layers(0.005, 0.60, 2.0, n_core=20, law="voigt", fixed_nu=0.30)
        sec = fp.compute_section(layers)

        # Mesh convergence check on SSSS holed baseline (500 N uniform)
        ref_ssss = df_base[df_base["BC"] == "SSSS"].iloc[0]
        print("\n=== Q8 SRI MESH CONVERGENCE (Model C 100x100x5 mm, D=20 mm, SSSS, 500 N vs 0.5 mm 125k-node ANSYS) ===")
        errs_f1 = []
        for ns, nr in ((4, 3), (8, 6), (12, 8)):
            t0 = time.time()
            res = fp.solve_fe_fsdt(sec, layers, 0.10, 0.10, d_hole_m=0.020, bc="SSSS", load_N=500.0, n_sector=ns, n_radial=nr)
            dt = time.time() - t0
            ef1 = (res["f1_Hz"] / float(ref_ssss["f1_Hz"]) - 1.0) * 100.0
            ew = ((res["w_max_m"] * 1e3) / float(ref_ssss["w_max_mm"]) - 1.0) * 100.0
            errs_f1.append(abs(ef1))
            print(f"  mesh ({ns:2d}x{nr}, {res['n_elems']:3d} Q8, {res['n_nodes']:4d} nodes) | {dt:.2f}s | f1={res['f1_Hz']:.2f} Hz ({ef1:+.4f}%) | w={res['w_max_m']*1e6:.3f} um ({ew:+.4f}%)")
        self.assertLess(errs_f1[-1], errs_f1[0])

        # All 6 BCs at production mesh (n_sector=10, n_radial=7 -> 280 Q8 elems, 40 around hole)
        print("\n=== TIER 1a Q8 SRI FE vs 0.5 mm 125k-NODE ANSYS BASELINE (ALL 6 BCs, D=20 mm) ===")
        out_rows = []
        for _, r in df_base.iterrows():
            bc_name = str(r["BC"])
            t0 = time.time()
            res = fp.solve_fe_fsdt(sec, layers, 0.10, 0.10, d_hole_m=0.020, bc=bc_name, load_N=500.0, n_sector=10, n_radial=7)
            dt = time.time() - t0
            ef1 = (res["f1_Hz"] / float(r["f1_Hz"]) - 1.0) * 100.0
            ew = ((res["w_max_m"] * 1e3) / float(r["w_max_mm"]) - 1.0) * 100.0
            out_rows.append({
                "BC": bc_name, "time_s": round(dt, 3),
                "f1_ANSYS_Hz": float(r["f1_Hz"]), "f1_FE_Hz": round(res["f1_Hz"], 3), "df1_pct": round(ef1, 4),
                "w_ANSYS_mm": float(r["w_max_mm"]), "w_FE_mm": round(res["w_max_m"] * 1e3, 6), "dw_pct": round(ew, 4),
            })
            print(f"  {bc_name:4s} | {dt:.2f}s | f1={res['f1_Hz']:8.2f} vs {float(r['f1_Hz']):8.2f} ({ef1:+.4f}%) | w={res['w_max_m']*1e6:7.3f} vs {float(r['w_max_mm'])*1e3:7.3f} um ({ew:+.4f}%)")

        out_dir = os.path.join(root, "results", "vv_phase_p1_audit")
        os.makedirs(out_dir, exist_ok=True)
        out_df = pd.DataFrame(out_rows)
        out_df.to_csv(os.path.join(out_dir, "tier1a_fe_vs_0p5mm_6bc.csv"), index=False)

        self.assertLess(out_df["df1_pct"].abs().max(), 0.25)
        self.assertLess(out_df["dw_pct"].abs().max(), 0.35)


if __name__ == "__main__":
    unittest.main()
