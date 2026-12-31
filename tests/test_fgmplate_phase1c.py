"""Phase 1C verification: Tier 1b Layerwise FE closes soft-core FSDT breakdown vs Exact 3D Elasticity."""
import os
import sys
import time
import math
import unittest
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))

import fgmplate as fp
import fgm_sandwich_exact as fx


def _exact3d_var_nu(layers, a, b, q0=1.0, nsub=6):
    """Exact 3D transfer-matrix frequency & mid-plane deflection supporting piecewise nu(z)."""
    bnds = [layers[0][0]] + [l[1] for l in layers]
    def _lookup(z, idx):
        for l in layers:
            if l[0] - 1e-12 <= z <= l[1] + 1e-12:
                return l[idx]
        return layers[-1][idx]
    E_fn = lambda z: _lookup(z, 2)
    nu_fn = lambda z: _lookup(z, 3)
    rho_fn = lambda z: _lookup(z, 4)

    orig_amat = fx._Amat
    try:
        fx._Amat = lambda z, E_, rho_, nu_, p, q, om2: orig_amat(z, E_, rho_, nu_fn(z), p, q, om2)
        sec = fp.compute_section(layers)
        # Initial frequency guess from Navier FSDT-S_eq
        al, be = math.pi / a, math.pi / b
        w_guess = math.sqrt((sec.D_eff * (al**2 + be**2)**2) / sec.I0) * 0.65
        om3 = fx.exact3d_freq(E_fn, rho_fn, bnds, a, b, w_guess=w_guess, nsub=nsub)
        w3 = abs(fx.exact3d_bending(E_fn, rho_fn, bnds, a, b, q0, z_out=0.0, nsub=nsub)[2])
        return om3 / (2.0 * math.pi), w3
    finally:
        fx._Amat = orig_amat


class TestFgmplatePhase1C(unittest.TestCase):
    def test_layerwise_closes_soft_core_modelA_and_modelB1_vs_exact_3d(self):
        cases = [
            ("ModelA_ah7_Ec200",  fp.build_modelA_layers(0.010, 0.60, e_core_pa=200e6),         0.070, 0.070),
            ("ModelA_ah7_Ec500",  fp.build_modelA_layers(0.010, 0.60, e_core_pa=500e6),         0.070, 0.070),
            ("ModelA_ah10_Ec500", fp.build_modelA_layers(0.010, 0.60, e_core_pa=500e6),         0.100, 0.100),
            ("ModelB1_ah8_Ec500", fp.build_modelB1_layers(0.010, 0.60, 2.0, e_wax_pa=500e6),    0.080, 0.080),
            ("ModelC_ah5_thick",  fp.build_modelC_layers(0.010, 0.60, 2.0, n_core=20),          0.050, 0.050),
        ]

        rows = []
        print("\n=== TIER 1b LAYERWISE Q8 FE vs TIER 1a FSDT-S_eq vs EXACT 3D ELASTICITY (SSSS, sinusoidal) ===")
        for label, layers, a, b in cases:
            f3, w3 = _exact3d_var_nu(layers, a, b, q0=1.0, nsub=6)
            sec = fp.compute_section(layers)
            t1a = fp.solve_fe_fsdt(sec, layers, a, b, d_hole_m=0.0, bc="SSSS", load_N=1.0, load_type="sinusoidal", nx_intact=8, ny_intact=8)
            t0 = time.time()
            t1b = fp.solve_layerwise_fe(layers, a, b, d_hole_m=0.0, bc="SSSS", load_N=1.0, load_type="sinusoidal", nx_intact=8, ny_intact=8, n_slices_graded=5)
            dt = time.time() - t0

            ef_a = (t1a["f1_Hz"] / f3 - 1.0) * 100.0
            ew_a = (t1a["w_max_m"] / w3 - 1.0) * 100.0
            ef_b = (t1b["f1_Hz"] / f3 - 1.0) * 100.0
            ew_b = (t1b["w_max_m"] / w3 - 1.0) * 100.0
            rows.append({
                "Case": label, "n_slices": t1b["n_slices"], "time_s": round(dt, 3),
                "f1_Exact3D_Hz": round(f3, 2), "FSDT_df1_pct": round(ef_a, 3), "LW_df1_pct": round(ef_b, 3),
                "FSDT_dw_pct": round(ew_a, 3), "LW_dw_pct": round(ew_b, 3),
            })
            print(
                f"  {label:18s} ({t1b['n_slices']} slices, {dt:.2f}s) | "
                f"FSDT err: f1={ef_a:+7.2f}%, w={ew_a:+7.2f}%  -->  "
                f"LAYERWISE err: f1={ef_b:+6.2f}%, w={ew_b:+6.2f}%"
            )

            # Tier 1b Layerwise must stay within <= 2.0% of exact 3D even where FSDT fails by >100%!
            self.assertLess(abs(ef_b), 2.0, f"Layerwise f1 error too high on {label}: {ef_b:.2f}%")
            self.assertLess(abs(ew_b), 2.5, f"Layerwise w error too high on {label}: {ew_b:.2f}%")

        out_dir = os.path.join(ROOT, "results", "vv_phase_p1_audit")
        os.makedirs(out_dir, exist_ok=True)
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, "tier1b_layerwise_vs_exact3d.csv"), index=False)

    def test_holed_soft_core_layerwise_and_auto_router(self):
        # 1. Holed soft-core Model A (a/h=10, D=20 mm) -> auto router MUST pick Tier 1b Layerwise
        layers_a = fp.build_modelA_layers(0.010, 0.60, e_core_pa=500e6)
        res_auto_a = fp.solve_plate(layers_a, 0.10, 0.10, d_hole_m=0.020, bc="SSSS", load_N=500.0, n_sector=6, n_radial=4)
        self.assertEqual(res_auto_a["tier"], "tier1b_layerwise_q8_sri")

        # Compare against FSDT on the same holed soft-core plate: Layerwise must be stiffer (higher f1, lower w)
        res_fsdt_a = fp.solve_plate(layers_a, 0.10, 0.10, d_hole_m=0.020, bc="SSSS", load_N=500.0, tier="fsdt_fe", n_sector=6, n_radial=4)
        self.assertGreater(res_auto_a["f1_Hz"], res_fsdt_a["f1_Hz"] * 1.03)
        self.assertLess(res_auto_a["w_max_m"], res_fsdt_a["w_max_m"] * 0.98)
        print(
            f"\n  [Holed Soft-Core Model A, a/h=10, D=20 mm, SSSS] "
            f"FSDT: f1={res_fsdt_a['f1_Hz']:.1f} Hz, w={res_fsdt_a['w_max_m']*1e6:.2f} um  -->  "
            f"Auto-Routed Layerwise: f1={res_auto_a['f1_Hz']:.1f} Hz, w={res_auto_a['w_max_m']*1e6:.2f} um"
        )

        # 2. Stiff-core Model C (a/h=20) -> auto router picks Ritz (intact, no stress) or Q8 FE (holed)
        layers_c = fp.build_modelC_layers(0.005, 0.60, 2.0, n_core=20)
        res_c_int = fp.solve_plate(layers_c, 0.10, 0.10, d_hole_m=0.0, bc="CCCC", load_N=1000.0, need_stresses=False)
        res_c_hole = fp.solve_plate(layers_c, 0.10, 0.10, d_hole_m=0.020, bc="SSSS", load_N=500.0, n_sector=6, n_radial=4)
        self.assertEqual(res_c_int["tier"], "tier1a_ritz_fsdt_seq")
        self.assertEqual(res_c_hole["tier"], "tier1a_fe_q8_sri_fsdt_seq")


if __name__ == "__main__":
    unittest.main()
