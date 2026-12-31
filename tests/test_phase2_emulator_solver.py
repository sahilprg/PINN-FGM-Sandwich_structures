"""Phase 2 verification: live fgmplate solver confirmation, OOD & soft-core fallback, closed-loop inverse design, and HTTP API."""
import json
import os
import threading
import unittest
import urllib.request
from importlib.machinery import SourceFileLoader
from http.server import ThreadingHTTPServer

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_m46 = SourceFileLoader("twin_app_p2", os.path.join(ROOT, "46_digital_twin_app.py")).load_module()


class TestPhase2EmulatorSolver(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = _m46.ModelCDigitalTwinEngine()

    def test_baseline_confirm_matches_0p5mm_and_lies_in_conformal_bounds(self):
        res = self.engine.confirm_with_solver({
            "model": "ModelC", "a_mm": 100.0, "b_mm": 100.0, "h_mm": 5.0,
            "core_frac": 0.60, "n_grad": 2.0, "d_hole_mm": 20.0, "BC": "SSSS",
            "Load_N": 1000.0, "dT_K": 0.0,
        })
        self.assertTrue(res["accepted"])
        self.assertEqual(res["tier"], "tier1a_fe_q8_sri_fsdt_seq")
        sv = res["solver"]
        # True 0.5 mm ANSYS baseline f1 is 3143.12 Hz; w at 1000 N is 28.22 um
        self.assertLess(abs(sv["f1_Hz"] / 3143.12 - 1.0), 0.002)
        self.assertLess(abs(sv["w_um"] / 28.22 - 1.0), 0.005)
        self.assertEqual(len(sv["modes_Hz"]), 4)
        self.assertTrue(all(sv["modes_Hz"][i] <= sv["modes_Hz"][i + 1] + 1e-6 for i in range(3)))

        cmp = res["pgrs_comparison"]
        self.assertTrue(cmp["available"])
        self.assertTrue(cmp["inside_f1_lcb95"])
        self.assertTrue(cmp["inside_w_ucb95"])
        self.assertTrue(cmp["inside_al_ucb95"])
        self.assertTrue(cmp["inside_cer_s1_ucb95"])

    def test_ood_modelC_fallback_and_soft_core_layerwise_routing(self):
        # 1. OOD Model C plate rejected by PGRS domain gate -> solved directly by fgmplate
        r_ood = self.engine.confirm_with_solver({
            "model": "ModelC", "a_mm": 100.0, "b_mm": 100.0, "h_mm": 2.5,
            "core_frac": 0.60, "n_grad": 2.0, "d_hole_mm": 45.0, "BC": "CCCC",
            "Load_N": 500.0, "dT_K": 0.0,
        })
        self.assertTrue(r_ood["accepted"])
        self.assertEqual(r_ood["pgrs_comparison"]["fallback_mode"], "OOD_SOLVER_FALLBACK")
        self.assertGreater(r_ood["solver"]["f1_Hz"], 1000.0)

        # 2. Soft-core Model A plate (a/h=8, Ec=400 MPa) -> auto-routed to Tier 1b Layerwise FE
        r_soft = self.engine.confirm_with_solver({
            "model": "ModelA", "a_mm": 80.0, "b_mm": 80.0, "h_mm": 10.0,
            "core_frac": 0.60, "d_hole_mm": 16.0, "e_core_mpa": 400.0,
            "BC": "SSSS", "Load_N": 500.0, "dT_K": 0.0, "n_sector": 6, "n_radial": 4,
        })
        self.assertTrue(r_soft["accepted"])
        self.assertEqual(r_soft["tier"], "tier1b_layerwise_q8_sri")
        self.assertGreater(r_soft["solver"]["f1_Hz"], 1000.0)

    def test_confirm_refuses_thermal_freeze_and_invalid_inputs(self):
        r_th = self.engine.confirm_with_solver({"a_mm": 100.0, "b_mm": 100.0, "h_mm": 5.0, "dT_K": 35.0})
        self.assertFalse(r_th["accepted"])
        self.assertEqual(r_th["status"], "THERMAL_MODULE_FROZEN")

        r_nan = self.engine.confirm_with_solver({"a_mm": 100.0, "b_mm": 100.0, "h_mm": float("nan"), "dT_K": 0.0})
        self.assertFalse(r_nan["accepted"])
        self.assertEqual(r_nan["status"], "REJECTED_INPUT")

        r_hole = self.engine.confirm_with_solver({"a_mm": 100.0, "b_mm": 100.0, "h_mm": 5.0, "d_hole_mm": 95.0, "dT_K": 0.0})
        self.assertFalse(r_hole["accepted"])

    def test_closed_loop_inverse_design_solver_confirmed(self):
        r_inv = self.engine.inverse_design({
            "target_f1_Hz": 4000.0, "d_hole_mm": 20.0, "BC": "SSSS",
            "a_mm": 100.0, "b_mm": 100.0, "Load_N": 1500.0, "dT_K": 0.0,
            "confirm_solver": True,
        })
        self.assertTrue(r_inv["accepted"])
        self.assertEqual(r_inv["status"], "SOLVER_CONFIRMED")
        sc = r_inv["solver_confirmation"]
        self.assertIsNotNone(sc)
        self.assertTrue(sc["passed"])
        self.assertLess(abs(sc["f1_Hz"] - 4000.0) / 4000.0, 0.05)

        # Also check opt-out confirm_solver=False preserves screened-only status
        r_scr = self.engine.inverse_design({
            "target_f1_Hz": 4000.0, "d_hole_mm": 20.0, "BC": "SSSS",
            "a_mm": 100.0, "b_mm": 100.0, "Load_N": 1500.0, "dT_K": 0.0,
            "confirm_solver": False,
        })
        self.assertEqual(r_scr["status"], "SCREENED_CANDIDATE_REQUIRES_SOLVER_CONFIRMATION")
        self.assertIsNone(r_scr["solver_confirmation"])

    def test_live_http_api_endpoints(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), _m46.make_handler(self.engine))
        port = server.server_address[1]
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        try:
            def _post(path, payload):
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}{path}",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=30) as resp:
                    self.assertEqual(resp.status, 200)
                    return json.loads(resp.read().decode("utf-8"))

            d_pred = _post("/api/predict", {"a_mm": 100, "b_mm": 100, "h_mm": 5, "core_frac": 0.6, "n_grad": 2.0, "d_hole_mm": 20, "BC": "SSSS", "Load_N": 1000, "dT_K": 0})
            self.assertTrue(d_pred["gate"]["accepted"])

            d_conf = _post("/api/confirm", {"a_mm": 100, "b_mm": 100, "h_mm": 5, "core_frac": 0.6, "n_grad": 2.0, "d_hole_mm": 20, "BC": "SSSS", "Load_N": 1000, "dT_K": 0})
            self.assertEqual(d_conf["status"], "SOLVER_CONFIRMED")
            self.assertEqual(len(d_conf["solver"]["modes_Hz"]), 4)
            self.assertTrue(d_conf["buckling"]["available"])
            self.assertLess(abs(d_conf["buckling"]["N_cr1_kN_per_m"] / 5951.70 - 1.0), 0.01)
            self.assertTrue(d_conf["dynamics"]["available"])
            self.assertEqual(len(d_conf["dynamics"]["modes_Hz"]), 8)
            self.assertGreater(d_conf["dynamics"]["modal_static_capture_pct"], 98.0)

            d_inv = _post("/api/inverse", {"target_f1_Hz": 4000, "d_hole_mm": 20, "BC": "SSSS", "a_mm": 100, "b_mm": 100, "Load_N": 1500, "dT_K": 0})
            self.assertEqual(d_inv["status"], "SOLVER_CONFIRMED")
        finally:
            server.shutdown()
            server.server_close()
            th.join(timeout=5)


    def test_phase3_confirm_buckling_dynamics_and_scope_guards(self):
        # 1. Model C CCCC baseline: buckling matches 0.5 mm ANSYS (14133.73 kN/m) + 8-mode dynamics
        r_cccc = self.engine.confirm_with_solver({
            "model": "ModelC", "a_mm": 100.0, "b_mm": 100.0, "h_mm": 5.0,
            "core_frac": 0.60, "n_grad": 2.0, "d_hole_mm": 20.0, "BC": "CCCC",
            "Load_N": 1000.0, "zeta": 0.02, "td_ratio": 0.50, "dT_K": 0.0,
        })
        self.assertTrue(r_cccc["accepted"])
        self.assertTrue(r_cccc["buckling"]["available"])
        self.assertLess(abs(r_cccc["buckling"]["N_cr1_kN_per_m"] / 14133.73 - 1.0), 0.01)
        self.assertTrue(r_cccc["dynamics"]["available"])
        self.assertGreater(r_cccc["dynamics"]["modal_static_capture_pct"], 98.0)
        self.assertGreater(r_cccc["dynamics"]["daf_peak"], 1.40)
        self.assertLess(r_cccc["dynamics"]["daf_peak"], 1.90)
        self.assertEqual(len(r_cccc["dynamics"]["frf_f_Hz"]), 180)
        self.assertEqual(len(r_cccc["dynamics"]["w_dyn_um"]), 180)

        # 2. Non-buckling BC (CFCF): buckling cleanly unavailable, 8-mode dynamics still runs
        r_cfcf = self.engine.confirm_with_solver({
            "model": "ModelC", "a_mm": 100.0, "b_mm": 100.0, "h_mm": 5.0,
            "core_frac": 0.60, "n_grad": 2.0, "d_hole_mm": 20.0, "BC": "CFCF",
            "Load_N": 500.0, "dT_K": 0.0,
        })
        self.assertTrue(r_cfcf["accepted"])
        self.assertFalse(r_cfcf["buckling"]["available"])
        self.assertTrue(r_cfcf["dynamics"]["available"])

        # 3. Soft-core Layerwise plate: honestly marks FSDT-only buckling/dynamics unavailable
        r_soft = self.engine.confirm_with_solver({
            "model": "ModelA", "a_mm": 80.0, "b_mm": 80.0, "h_mm": 10.0,
            "core_frac": 0.60, "d_hole_mm": 16.0, "e_core_mpa": 400.0,
            "BC": "SSSS", "Load_N": 500.0, "dT_K": 0.0, "n_sector": 6, "n_radial": 4,
        })
        self.assertTrue(r_soft["accepted"])
        self.assertEqual(r_soft["tier"], "tier1b_layerwise_q8_sri")
        self.assertFalse(r_soft["buckling"]["available"])
        self.assertFalse(r_soft["dynamics"]["available"])

        # 4. Invalid damping / pulse ratio fails closed
        r_bad_z = self.engine.confirm_with_solver({"a_mm": 100.0, "b_mm": 100.0, "h_mm": 5.0, "zeta": 1.2, "dT_K": 0.0})
        self.assertFalse(r_bad_z["accepted"])
        self.assertEqual(r_bad_z["status"], "REJECTED_INPUT")


if __name__ == "__main__":
    unittest.main()
