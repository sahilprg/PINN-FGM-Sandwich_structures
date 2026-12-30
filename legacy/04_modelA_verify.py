import os
import config as _cfg
import time
import math
import numpy as np
import pandas as pd
from ansys.mapdl.core import launch_mapdl

# Unique scratch folder on D: drive so file locks never happen
ANSYS_TEMP = os.path.join(str(_cfg.WORK_DIR), f"modelA_ver_{int(time.time())}")
RESULTS_DIR = str(_cfg.RESULTS_DIR)
os.makedirs(ANSYS_TEMP, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# --- Isotropic Material Properties (SI Units: Pa, kg/m^3) ---
# Top & Bottom Face Sheets: Aluminium
E_FACE, NU_FACE, RHO_FACE = 70e9, 0.30, 2707.0
# Middle Core: Polyethylene Wax
E_CORE, NU_CORE, RHO_CORE = 500e6, 0.40, 940.0

BC_LIST = ["CCCC", "SCSC", "CSCS", "SSSS", "CFCF", "CFFF"]


def apply_bc(mapdl, bc_type: str, a: float, b: float, tol: float = 1e-6):
    """Apply exact SHELL281 edge BCs (6 types, zero Weak Springs)."""
    edges = {
        "x0": ("X", 0.0),
        "y0": ("Y", 0.0),
        "xa": ("X", a),
        "yb": ("Y", b),
    }
    bc_map = {
        "SSSS": ("S", "S", "S", "S"),
        "CCCC": ("C", "C", "C", "C"),
        "SCSC": ("S", "C", "S", "C"),
        "CSCS": ("C", "S", "C", "S"),
        "CFCF": ("C", "F", "C", "F"),
        "CFFF": ("C", "F", "F", "F"),  # Cantilever plate
    }
    for edge_key, cond in zip(["x0", "y0", "xa", "yb"], bc_map[bc_type]):
        if cond == "F":
            continue
        axis, coord = edges[edge_key]
        mapdl.nsel("S", "LOC", axis, coord - tol, coord + tol)
        if cond == "C":
            mapdl.d("ALL", "ALL", 0.0)
        elif cond == "S":
            if axis == "X":
                mapdl.d("ALL", "UY", 0.0)
                mapdl.d("ALL", "UZ", 0.0)
                mapdl.d("ALL", "ROTX", 0.0)
            else:
                mapdl.d("ALL", "UX", 0.0)
                mapdl.d("ALL", "UZ", 0.0)
                mapdl.d("ALL", "ROTY", 0.0)
    mapdl.nsel("ALL")


def solve_homogeneous_sandwich(
    mapdl,
    bc: str = "SSSS",
    a_mm: float = 100.0,
    b_mm: float = 100.0,
    h_mm: float = 5.0,
    core_frac: float = 0.60,     # 60% core (3 mm), 20% top face (1 mm), 20% bottom face (1 mm)
    d_hole_mm: float = 20.0,     # Central hole diameter (mm)
    load_n: float = 500.0,       # Static top-face load (N)
    e_core_mpa: float = 500.0,   # PE-Wax modulus (MPa)
    n_mesh_div: int = 16,
):
    a = a_mm / 1000.0
    b = b_mm / 1000.0
    h = h_mm / 1000.0
    t_core = h * core_frac
    t_face = 0.5 * (h - t_core)
    r_hole = (d_hole_mm / 1000.0) / 2.0

    mapdl.clear()
    mapdl.prep7()
    mapdl.et(1, "SHELL281")

    # Material 1: Aluminium Face | Material 2: PE-Wax Core
    mapdl.mp("EX", 1, E_FACE)
    mapdl.mp("PRXY", 1, NU_FACE)
    mapdl.mp("DENS", 1, RHO_FACE)

    mapdl.mp("EX", 2, e_core_mpa * 1e6)
    mapdl.mp("PRXY", 2, NU_CORE)
    mapdl.mp("DENS", 2, RHO_CORE)

    # 3-Layer Homogeneous Sandwich Section
    mapdl.sectype(1, "SHELL", "", "HOMO_SANDWICH")
    mapdl.secdata(t_face, 1, 0.0, 3)   # Bottom Al face
    mapdl.secdata(t_core, 2, 0.0, 5)   # Middle PE-Wax core
    mapdl.secdata(t_face, 1, 0.0, 3)   # Top Al face
    mapdl.secoffset("MID")

    # Geometry: Rectangular plate with optional central circular hole
    mapdl.rectng(0.0, a, 0.0, b)
    if r_hole > 0.0:
        mapdl.cyl4(a / 2.0, b / 2.0, r_hole)
        mapdl.asba(1, 2)

    # Mesh
    mapdl.esize(min(a, b) / n_mesh_div)
    mapdl.mshape(0, "2D")
    mapdl.mshkey(0)
    mapdl.amesh("ALL")
    apply_bc(mapdl, bc, a, b)
    mapdl.finish()

    # --- 1. MODAL ANALYSIS (Free Vibration: First 3 Frequencies) ---
    mapdl.slashsolu()
    mapdl.antype("MODAL")
    mapdl.modopt("LANB", 4, 1.0)
    mapdl.mxpand(4)
    mapdl.solve()
    mapdl.finish()

    mapdl.post1()
    f1 = mapdl.get("f1", "MODE", 1, "FREQ")
    f2 = mapdl.get("f2", "MODE", 2, "FREQ")
    f3 = mapdl.get("f3", "MODE", 3, "FREQ")
    mapdl.finish()

    # --- 2. STATIC ANALYSIS (Uniform 500 N Pressure on Top Face) ---
    net_area = (a * b) - (math.pi * r_hole ** 2)
    pressure_pa = load_n / net_area  # Uniform downward pressure

    mapdl.slashsolu()
    mapdl.antype("STATIC")
    mapdl.sfa("ALL", "", "PRES", pressure_pa)
    mapdl.solve()
    mapdl.finish()

    mapdl.post1()
    mapdl.set(1, 1)

    # Max out-of-plane deflection (mm)
    mapdl.nsort("U", "Z", 0, 1)
    w_max_mm = abs(mapdl.get("wmax", "SORT", "", "MAX")) * 1000.0

    # Max von Mises stress (MPa) & elastic strain on outer face sheet
    mapdl.shell("TOP")
    mapdl.nsort("S", "EQV")
    s_top_mpa = mapdl.get("stop", "SORT", "", "MAX") / 1e6
    mapdl.nsort("EPEL", "EQV")
    e_top = mapdl.get("etop", "SORT", "", "MAX")

    mapdl.shell("BOT")
    mapdl.nsort("S", "EQV")
    s_bot_mpa = mapdl.get("sbot", "SORT", "", "MAX") / 1e6
    mapdl.nsort("EPEL", "EQV")
    e_bot = mapdl.get("ebot", "SORT", "", "MAX")

    stress_max_mpa = max(s_top_mpa, s_bot_mpa)
    strain_max = max(e_top, e_bot)

    # Cross-check: Total Vertical Reaction Force at supports (should equal ~500 N)
    mapdl.nsel("S", "LOC", "X", -1e-6, 1e-6)
    mapdl.nsel("A", "LOC", "X", a - 1e-6, a + 1e-6)
    mapdl.nsel("A", "LOC", "Y", -1e-6, 1e-6)
    mapdl.nsel("A", "LOC", "Y", b - 1e-6, b + 1e-6)
    mapdl.fsum()
    rfz_n = mapdl.get("rfz", "FSUM", "", "ITEM", "FZ")
    mapdl.nsel("ALL")

    return {
        "BC": bc,
        "f1_Hz": round(f1, 2),
        "f2_Hz": round(f2, 2),
        "f3_Hz": round(f3, 2),
        "w_max_mm": round(w_max_mm, 5),
        "Stress_MPa": round(stress_max_mpa, 3),
        "Strain_max": f"{strain_max:.3e}",
        "Reaction_FZ_N": round(rfz_n, 2),
    }


if __name__ == "__main__":
    print("Launching ANSYS (-smp mode) for Model A Homogeneous Sandwich Verification...")
    mapdl = launch_mapdl(
        run_location=ANSYS_TEMP,
        nproc=2,
        additional_switches="-smp",
        start_timeout=60,
        override=True,
        cleanup_on_exit=True,
    )

    rows = []
    try:
        print("\n=== MODEL A VERIFICATION: Homogeneous Al / PE-Wax Sandwich (100x100x5 mm, D=20 mm, 500 N) ===")
        print(f"{'BC':<6} {'f1 (Hz)':<10} {'f2 (Hz)':<10} {'f3 (Hz)':<10} {'w_max (mm)':<12} {'Stress (MPa)':<13} {'Strain':<11} {'React FZ (N)'}")
        print("-" * 92)
        for bc in BC_LIST:
            res = solve_homogeneous_sandwich(mapdl, bc=bc)
            rows.append(res)
            print(
                f"{res['BC']:<6} {res['f1_Hz']:<10.2f} {res['f2_Hz']:<10.2f} {res['f3_Hz']:<10.2f} "
                f"{res['w_max_mm']:<12.5f} {res['Stress_MPa']:<13.3f} {res['Strain_max']:<11} {res['Reaction_FZ_N']:<+10.2f}"
            )

        out_csv = os.path.join(RESULTS_DIR, "04_modelA_verification.csv")
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(f"\nVerification table saved to: {out_csv}")
    finally:
        mapdl.exit()