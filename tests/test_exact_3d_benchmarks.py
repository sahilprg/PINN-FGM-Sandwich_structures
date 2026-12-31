"""
Independent published 3D-elasticity & FSDT benchmark regression tests (zero ANSYS, zero Torch).
Compatible with both `python -m unittest` and `pytest`.
"""
import os
import sys
import math
import unittest
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
sys.path.insert(0, ROOT)

from fgm_sandwich_exact import (
    profile_fgm_core, profile_fgm_faces, props, fsdt_navier,
    exact3d_freq, exact3d_bending, shear_stiffness_equilibrium,
)


def _Om(om, a, h):
    return om * a * a / h / math.sqrt(1e9)


class TestExact3DBenchmarks(unittest.TestCase):
    def test_li_iu_kou_2008_3d_frequency(self):
        """Li, Iu & Kou (2008) J. Sound Vib. 311:498 (Natarajan & Manickam 2012, Table 8)."""
        cases = [(10, (1, 1, 1), 0, 1.8268), (10, (1, 1, 1), 1, 1.3552),
                 (10, (2, 2, 1), 1, 1.3976), (5, (1, 2, 1), 0.5, 1.4694)]
        for ah, sch, n, ref in cases:
            with self.subTest(ah=ah, sch=sch, n=n):
                h = 1.0; a = b = ah * h
                Vc, bn = profile_fgm_faces(h, *sch, n); E, rho = props(Vc)
                om = exact3d_freq(E, rho, bn, a, b, w_guess=fsdt_navier(E, rho, bn, a, b)["omega"], nsub=30)
                self.assertLess(abs(_Om(om, a, h) / ref - 1.0), 2e-3)

    def test_brischetto_2009_fgm_core_deflection(self):
        """Brischetto (2009) JoMMS 4(1):13, Table 5, LM4 (0.1h Al / 0.8h graded / 0.1h Al2O3)."""
        for ah, k, ref in [(4, 1, 0.7629), (4, 5, 1.1329), (100, 10, 0.8077)]:
            with self.subTest(ah=ah, k=k):
                h = 1.0; a = b = ah * h
                Vc, bn = profile_fgm_core(h, 1, 8, 1, k); E, rho = props(Vc)
                w = exact3d_bending(E, rho, bn, a, b, 1.0, z_out=0.0, nsub=40)[2]
                self.assertLess(abs(abs(w) * 10 * 380e9 * h**3 / a**4 / ref - 1.0), 1e-3)

    def test_fsdt_code_vs_published_fsdt_1_8_1(self):
        """Nguyen, Nguyen, Thai & Vo (2014) Compos. B, Table 3, FSDT column (Type B 1-8-1, a/h=10)."""
        for p, ref in [(1, 0.6337), (4, 0.8191), (10, 0.8556)]:
            with self.subTest(p=p):
                h = 1.0; a = b = 10.0
                Vc, bn = profile_fgm_core(h, 1, 8, 1, p); E, rho = props(Vc)
                w = fsdt_navier(E, rho, bn, a, b)["w"]
                self.assertLess(abs(abs(w) * 10 * 380e9 * h**3 / a**4 / ref - 1.0), 5e-4)

    def test_equilibrium_shear_is_split_invariant_reference(self):
        h = 0.005; E2 = lambda z: 70e9 if z < 0 else 380e9
        s1 = shear_stiffness_equilibrium(E2, [-h/2, 0, h/2], ng=12)
        s4 = shear_stiffness_equilibrium(E2, list(np.linspace(-h/2, 0, 5)) + list(np.linspace(0, h/2, 5))[1:], ng=12)
        self.assertLess(abs(s1 / s4 - 1.0), 1e-9)

    def test_repo_config_shear_is_split_invariant_and_matches_exact(self):
        """D2 regression test (xfail removed: config.compute_layered_section is exact & split-invariant)."""
        import config as cfg
        import emulator_core as ec
        h = 0.005; L = [(-h/2, 0.0, 70e9, 2700.0), (0.0, h/2, 380e9, 3800.0)]
        def split(L_in, k):
            out = []
            for za, zb, E, r in L_in:
                zs = np.linspace(za, zb, k + 1)
                out += [(float(zs[i]), float(zs[i+1]), E, r) for i in range(k)]
            return out
        s1 = cfg.compute_layered_section(split(L, 1))["S_exact"]
        s16 = cfg.compute_layered_section(split(L, 16))["S_exact"]
        s_ref = shear_stiffness_equilibrium(lambda z: 70e9 if z < 0 else 380e9, [-h/2, 0.0, h/2], ng=12)
        L5 = [(za, zb, E, 0.30, r) for za, zb, E, r in L]
        s_ec = ec.compute_section_general(L5)[6]
        self.assertLess(abs(s1 / s16 - 1.0), 1e-9)
        self.assertLess(abs(s1 / s_ref - 1.0), 1e-9)
        self.assertLess(abs(s1 / s_ec - 1.0), 1e-9)

    def test_intact_ssss_modelC_labels_match_exact_3d(self):
        """Every intact SSSS Model C label in the dataset matches exact 3D elasticity within 0.3%."""
        path = os.path.join(ROOT, "results", "vv_phase_u13_audit", "ModelC_validity_tagged_u13.csv")
        d = pd.read_csv(path); d = d[(d.d_hole_mm == 0) & (d.BC == "SSSS")]
        self.assertGreaterEqual(len(d), 7)
        for _, r in d.iterrows():
            a, b, h = r.a_mm/1e3, r.b_mm/1e3, r.h_mm/1e3; cf, n = r.core_frac, r.n_grad
            t2, t3 = -0.5*cf*h, 0.5*cf*h; zs = np.linspace(t2, t3, 21)
            def Vc(z, t2=t2, t3=t3, zs=zs, n=n):
                if z < t2: return 0.0
                if z > t3: return 1.0
                i = min(int((z - t2)/(t3 - t2)*20), 19); zm = 0.5*(zs[i] + zs[i+1])
                return 1.0 if n <= 0 else ((zm - t2)/(t3 - t2))**n
            bn = sorted(set([-h/2, t2, t3, h/2] + list(zs)))
            E, rho = props(Vc)
            om = exact3d_freq(E, rho, bn, a, b, w_guess=fsdt_navier(E, rho, bn, a, b)["omega"], nsub=4)
            self.assertLess(abs(r.f1_Hz / (om / (2.0 * math.pi)) - 1.0), 3e-3)


if __name__ == "__main__":
    unittest.main()
