"""Public-deployment hardening of 46_digital_twin_app.py (malformed JSON, oversized bodies,
out-of-range solver requests, soft-core routing). Zero ANSYS."""
import json
import os
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from importlib.machinery import SourceFileLoader

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("FGM_QUIET_LOG", "1")
_m46 = SourceFileLoader("twin_app_hardening", os.path.join(ROOT, "46_digital_twin_app.py")).load_module()


def _post(url, body: bytes):
    req = urllib.request.Request(url, data=body, method="POST", headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode())


class TestPublicHardening(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = _m46.ModelCDigitalTwinEngine()
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), _m46.make_handler(cls.engine))
        cls.base = f"http://127.0.0.1:{cls.srv.server_address[1]}"
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def test_malformed_json_returns_400_not_dropped_connection(self):
        for body in (b"garbage", b"[1, 2]", b"{\"a_mm\": "):
            code, js = _post(self.base + "/api/predict", body)
            self.assertEqual(code, 400)
            self.assertFalse(js["accepted"])

    def test_oversized_body_rejected(self):
        code, js = _post(self.base + "/api/confirm", b"{" + b" " * (_m46.MAX_BODY_BYTES + 10) + b"}")
        self.assertEqual(code, 413)

    def test_out_of_range_solver_requests_rejected_before_solving(self):
        bad = [{"a_mm": 1e9}, {"h_mm": 0.01}, {"a_mm": 100, "b_mm": 100, "h_mm": 40},   # a/h = 2.5
               {"a_mm": 1000, "b_mm": 100, "h_mm": 5}, {"n_sector": 500}, {"n_dyn_modes": 100}]
        for extra in bad:
            payload = {"a_mm": 100, "b_mm": 100, "h_mm": 5, "core_frac": 0.6, "n_grad": 2, "d_hole_mm": 20, "BC": "SSSS", "Load_N": 1000}
            payload.update(extra)
            code, js = _post(self.base + "/api/confirm", json.dumps(payload).encode())
            self.assertEqual(code, 200)
            self.assertFalse(js["accepted"], msg=str(extra))
            self.assertEqual(js["status"], "REJECTED_INPUT")

    def test_soft_core_routes_to_layerwise_up_to_ah50(self):
        import fgmplate as fp
        h = 0.005
        layers = [(-h / 2, -0.001, 70e9, 0.3, 2707.0), (-0.001, 0.001, 250e6, 0.4, 940.0), (0.001, h / 2, 70e9, 0.3, 2707.0)]
        self.assertEqual(fp.assess_shell_regime(layers, 30 * h, 30 * h)["recommended_tier"], "tier1b_layerwise")
        self.assertEqual(fp.assess_shell_regime(layers, 60 * h, 60 * h)["recommended_tier"], "tier1a_fsdt_seq")


if __name__ == "__main__":
    unittest.main()
