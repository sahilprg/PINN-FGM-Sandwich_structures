"""
ANSYS-Free Reproducibility Helper (make_bundles.py)
Verifies or regenerates all lightweight PyTorch inference bundles strictly from committed CSVs
without requiring an ANSYS Mechanical APDL license.
"""
import os
import sys
import subprocess
import config as cfg

BUNDLES = [
    ("5-seed UQ ensemble (39)",
     cfg.RESULTS_DIR / "pinn_ablation_uq_modelC" / "modelC_5seed_uq_ensemble_bundle.pt",
     "39_ablation_and_uq_ensemble_modelC.py"),
    ("Clean 10-bootstrap conformal UQ (48)",
     cfg.RESULTS_DIR / "vv_phase_u3_audit" / "modelC_clean_10boot_conformal_bundle.pt",
     "48_vv_clean_stress_cv_and_ood.py"),
    ("Universal dynamic ODE-PINNs (38)",
     cfg.RESULTS_DIR / "pinn_parametric_dynamics_modelC" / "parametric_dynamic_twin_bundle.pt",
     "38_parametric_dynamic_pinn_modelC.py"),
    ("Parametric Thermo-PINN (43)",
     cfg.RESULTS_DIR / "pinn_thermomechanical_modelC" / "modelC_parametric_thermomechanical_pinn_bundle.pt",
     "43_parametric_thermomechanical_pinn_modelC.py"),
]

if __name__ == "__main__":
    rebuild = "--rebuild" in sys.argv
    print(f"=== ANSYS-FREE BUNDLE VERIFICATION (BASE_DIR = {cfg.BASE_DIR}) ===")
    missing = []
    for label, path, script in BUNDLES:
        if path.exists() and not rebuild:
            print(f"  [OK] {label:38s} -> {path.relative_to(cfg.BASE_DIR)} ({path.stat().st_size/1024:.1f} KB)")
        else:
            missing.append((label, path, script))
            print(f"  [REBUILD] {label:34s} via {script}")

    for label, path, script in missing:
        subprocess.run([sys.executable, str(cfg.BASE_DIR / script)], check=True)
        assert path.exists(), f"Failed to build {path}"

    print("\nRunning Digital Twin self-test...")
    subprocess.run([sys.executable, str(cfg.BASE_DIR / "46_digital_twin_app.py"), "--self-test"], check=True)
    print("=== ALL INFERENCE BUNDLES & DIGITAL TWIN VERIFIED (ANSYS-FREE) ===")
