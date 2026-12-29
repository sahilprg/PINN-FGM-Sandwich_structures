import os
import config as _cfg
import time
import shutil
from ansys.mapdl.core import launch_mapdl

BASE = str(_cfg.BASE_DIR)
DB_PATH = os.path.join(BASE, r"results\ansys_visuals_modelC_asym\sandwich_modelC_asym_fine24.db")
ANSYS_TEMP = os.path.join(BASE, "ansys_temp", f"audit_layers_{int(time.time())}")
os.makedirs(ANSYS_TEMP, exist_ok=True)

print("=== 1. SCRIPT LAYER DEFINITIONS ===")
for script in [
    "20_modelC_fine24_dataset.py",
    "22_modelC_3D_visuals.py",
    "23_modelC_0p5mm_3D_visuals.py",
    "24_modelC_0p5mm_6BC_baseline.py",
]:
    p = os.path.join(BASE, script)
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8", errors="ignore") as f:
            hits = [f"L{i+1}: {line.strip()}" for i, line in enumerate(f)
                    if any(k in line for k in ["z_bounds", "linspace", "n_core", "N_CORE"])]
        print(f"\n[{script}]")
        for h in hits[:6]:
            print("  ", h)

print("\n=== 2. GROUND-TRUTH ANSYS SLIST FROM SAVED .db ===")
if not os.path.exists(DB_PATH):
    print(f"Missing DB: {DB_PATH}")
else:
    shutil.copy2(DB_PATH, os.path.join(ANSYS_TEMP, "check.db"))
    mapdl = launch_mapdl(
        run_location=ANSYS_TEMP,
        nproc=2,
        additional_switches="-smp -m 512 -db 256",
        start_timeout=90,
        override=True,
        cleanup_on_exit=True,
    )
    try:
        mapdl.resume("check", "db")
        mapdl.prep7()
        print(mapdl.slist(1, 1, "", "FULL"))
    finally:
        mapdl.exit()