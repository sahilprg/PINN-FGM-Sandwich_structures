"""
Single-command 100% ANSYS-free verification runner for the FGM Sandwich Plate
Physics Suite (fgmplate/) and Simulation-Based Structural Design Emulator (46_digital_twin_app.py).

Usage:
    python run_all_tests.py           # Full verification: make_bundles.py + all 60 tests
    python run_all_tests.py --quick   # Fast smoke check (~35 s): bundles + invariants + Phase 3/4
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable

FULL_STAGES = [
    ("Safe Bundles & Emulator Self-Test", [PY, "make_bundles.py"]),
    ("Section Integrals & Priors (5 tests)", [PY, "tests/test_section_integrals.py"]),
    ("Repo V&V Invariants & Guards (23 tests)", [PY, "-m", "unittest", "tests/test_priors_and_bcs.py", "-v"]),
    ("Exact 3D Elasticity Benchmarks (6 tests)", [PY, "-m", "unittest", "tests/test_exact_3d_benchmarks.py", "-v"]),
    ("fgmplate Physics Suite P1-P4 (14 tests)", [PY, "-m", "unittest", "discover", "-s", "tests", "-p", "test_fgmplate_*.py", "-v"]),
    ("Hybrid Emulator & Live HTTP API (8 tests)", [PY, "-m", "unittest", "tests/test_phase2_emulator_solver.py", "-v"]),
    ("Public Web-App Hardening (4 tests)", [PY, "-m", "unittest", "tests/test_app_public_hardening.py", "-v"]),
]

QUICK_STAGES = [
    ("Safe Bundles & Emulator Self-Test", [PY, "make_bundles.py"]),
    ("Section Integrals & Priors (5 tests)", [PY, "tests/test_section_integrals.py"]),
    ("Repo V&V Invariants & Guards (23 tests)", [PY, "-m", "unittest", "tests/test_priors_and_bcs.py", "-v"]),
    ("fgmplate Phase 3 Buckling & Dynamics (3 tests)", [PY, "-m", "unittest", "tests/test_fgmplate_phase3.py", "-v"]),
    ("fgmplate Phase 4 Thermo & MT Phase SF (4 tests)", [PY, "-m", "unittest", "tests/test_fgmplate_phase4.py", "-v"]),
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run all PyMAPDL-free verification suites.")
    parser.add_argument("--quick", action="store_true", help="Run fast smoke subset (~35 s).")
    args = parser.parse_args()

    stages = QUICK_STAGES if args.quick else FULL_STAGES
    mode_lbl = "QUICK SMOKE" if args.quick else "FULL SUITE (60 TESTS + BUNDLE SELF-TEST)"
    print(f"=== FGMPLATE & EMULATOR PYMAPDL-FREE VERIFICATION: {mode_lbl} ===\n")

    t_all = time.time()
    summary = []
    for name, cmd in stages:
        print(f"--- [{len(summary) + 1}/{len(stages)}] {name} ---")
        t0 = time.time()
        proc = subprocess.run(cmd, cwd=ROOT)
        dt = time.time() - t0
        ok = (proc.returncode == 0)
        summary.append((name, ok, dt))
        if not ok:
            print(f"\n[FAIL] Stage '{name}' exited with code {proc.returncode} after {dt:.1f}s.")
            return proc.returncode
        print(f"[PASS] {name} ({dt:.1f}s)\n")

    total_s = time.time() - t_all
    print("=" * 78)
    print(f"VERIFICATION SUMMARY ({mode_lbl}) — ZERO ANSYS / ZERO PYMAPDL")
    print("=" * 78)
    for name, ok, dt in summary:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:50s} {dt:6.1f} s")
    print("-" * 78)
    print(f"  ALL {len(summary)}/{len(summary)} STAGES PASSED in {total_s:.1f} s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
