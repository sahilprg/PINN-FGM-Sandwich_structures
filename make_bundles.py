"""
100% ANSYS-Free Reproducibility & Integrity Verifier (make_bundles.py).
Verifies SHA-256 hashes and weights_only=True loading of all committed safe inference bundles,
then runs the Simulation-Based Structural Design Emulator self-test without requiring ANSYS.
"""
import sys
import subprocess
import torch
import config as cfg
import emulator_core as ec

if __name__ == "__main__":
    print(f"=== 100% ANSYS-FREE SAFE BUNDLE INTEGRITY VERIFICATION (BASE_DIR = {cfg.BASE_DIR}) ===")
    manifest = ec.verify_manifest(ec.SAFE_BUNDLE_DIR)
    for fn, hx in manifest["files"].items():
        fp = ec.SAFE_BUNDLE_DIR / fn
        if fn.endswith(".pt"):
            _ = torch.load(fp, map_location="cpu", weights_only=True)
        print(f"  [OK] {fn:32s} ({fp.stat().st_size/1024:5.1f} KB) | sha256={hx[:12]}...")

    print("\nRunning Simulation-Based Structural Design Emulator self-test...")
    subprocess.run([sys.executable, str(cfg.BASE_DIR / "46_digital_twin_app.py"), "--self-test"], check=True)
    print("=== ALL SAFE BUNDLES & EMULATOR VERIFIED (ZERO ANSYS DEPENDENCY) ===")
