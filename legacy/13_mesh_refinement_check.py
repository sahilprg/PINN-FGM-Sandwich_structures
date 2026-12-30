import os
import config as _cfg
import glob
import time
import math
import shutil
import numpy as np
import pandas as pd
from ansys.mapdl.core import launch_mapdl

ANSYS_TEMP = os.path.join(str(_cfg.WORK_DIR), f"mesh_ref_{int(time.time())}")
RESULTS_DIR = str(_cfg.RESULTS_DIR)
FINE_VIS_DIR = os.path.join(RESULTS_DIR, "ansys_visuals_fine")
os.makedirs(ANSYS_TEMP, exist_ok=True)
os.makedirs(FINE_VIS_DIR, exist_ok=True)

# Model B1 Baseline: 100x100x5 mm, Core=60%, n=2.0, D=20 mm, SSSS, 500 N
E_AL, NU_AL, RHO_AL = 70e9, 0.30, 2707.0
E_WAX, NU_WAX, RHO_WAX = 500e6, 0.40, 940.0
A, B, H = 0.100, 0.100, 0.005
R_HOLE = 0.010
LOAD_N = 500.0

MESH_DIVS = [8, 12, 16, 24, 32]


def capture_ansys_png(mapdl, plot_cmd: str, filename: str, show_bc: bool = False):
    for old in glob.glob(os.path.join(ANSYS_TEMP, "*.png")):
        os.remove(old)

    mapdl.run("/SHOW,PNG,,0")
    mapdl.run("/GFILE,1400")
    mapdl.run("/RGB,INDEX,100,100,100,0")
    mapdl.run("/RGB,INDEX,80,80,80,13")
    mapdl.run("/RGB,INDEX,60,60,60,14")
    mapdl.run("/RGB,INDEX,0,0,0,15")
    mapdl.run(f"/PBC,U,,{1 if show_bc else 0}")
    mapdl.run("/ESHAPE,1")
    mapdl.run("/VIEW,1,1,1,1")
    mapdl.run("/VUP,1,Z")
    mapdl.run("/AUTO,1")
    mapdl.run(plot_cmd)
    mapdl.run("/SHOW,CLOSE")
    mapdl.run("/PBC,ALL,,0")

    pngs = sorted(glob.glob(os.path.join(ANSYS_TEMP, "*.png")), key=os.path.getmtime)
    if pngs:
        shutil.move(pngs[-1], os.path.join(FINE_VIS_DIR, filename))


def run_at_mesh_div(mapdl, n_div: int, export_fine_visuals: bool = False):
    t0 = time.perf_counter()
    mapdl.clear()
    mapdl.prep7()
    mapdl.et(1, "SHELL281")

    t1, t2, t3, t4 = -0.0025, -0.0015, 0.0015, 0.0025
    z_bounds = (
        list(np.linspace(t1, t2, 11)[:-1])
        + list(np.linspace(t2, t3, 3)[:-1])
        + list(np.linspace(t3, t4, 11))
    )

    mapdl.sectype(1, "SHELL", "", "MODEL_B1_GRADED")
    for idx in range(len(z_bounds) - 1):
        zb, zt = z_bounds[idx], z_bounds[idx + 1]
        thick, z_mid = zt - zb, 0.5 * (zb + zt)
        if z_mid < t2:
            v = ((z_mid - t1) / (t2 - t1)) ** 2.0
        elif z_mid <= t3:
            v = 1.0
        else:
            v = ((t4 - z_mid) / (t4 - t3)) ** 2.0
        mapdl.mp("EX", idx + 1, E_AL + (E_WAX - E_AL) * v)
        mapdl.mp("PRXY", idx + 1, NU_AL + (NU_WAX - NU_AL) * v)
        mapdl.mp("DENS", idx + 1, RHO_AL + (RHO_WAX - RHO_AL) * v)
        mapdl.secdata(thick, idx + 1, 0.0, 3)
    mapdl.secoffset("MID")

    mapdl.rectng(0.0, A, 0.0, B)
    mapdl.cyl4(A / 2.0, B / 2.0, R_HOLE)
    mapdl.asba(1, 2)

    mapdl.esize(min(A, B) / n_div)
    mapdl.mshape(0, "2D")
    mapdl.mshkey(0)
    mapdl.amesh("ALL")

    # SSSS edge BCs
    for axis, coord in [("X", 0.0), ("X", A)]:
        mapdl.nsel("S", "LOC", axis, coord - 1e-6, coord + 1e-6)
        mapdl.d("ALL", "UY", 0.0); mapdl.d("ALL", "UZ", 0.0); mapdl.d("ALL", "ROTX", 0.0)
    for axis, coord in [("Y", 0.0), ("Y", B)]:
        mapdl.nsel("S", "LOC", axis, coord - 1e-6, coord + 1e-6)
        mapdl.d("ALL", "UX", 0.0); mapdl.d("ALL", "UZ", 0.0); mapdl.d("ALL", "ROTY", 0.0)
    mapdl.nsel("ALL")

    n_elem = int(mapdl.get("ne", "ELEM", 0, "COUNT"))
    n_node = int(mapdl.get("nn", "NODE", 0, "COUNT"))

    if export_fine_visuals:
        capture_ansys_png(mapdl, "EPLOT", "01_FINE32_3D_mesh_and_BCs.png", show_bc=True)
    mapdl.finish()

    # 1. Modal
    mapdl.slashsolu()
    mapdl.antype("MODAL")
    mapdl.modopt("LANB", 4, 1.0)
    mapdl.mxpand(4)
    mapdl.solve()
    mapdl.finish()

    mapdl.post1()
    f1 = mapdl.get("f1", "MODE", 1, "FREQ")
    if export_fine_visuals:
        mapdl.set(1, 1)
        mapdl.run("/DSCALE,1,AUTO")
        capture_ansys_png(mapdl, "PLNSOL,U,Z,2", "02_FINE32_3D_Mode1.png")
    mapdl.finish()

    # 2. Static (500 N)
    net_area = (A * B) - math.pi * (R_HOLE ** 2)
    mapdl.slashsolu()
    mapdl.antype("STATIC")
    mapdl.sfa("ALL", "", "PRES", LOAD_N / net_area)
    mapdl.solve()
    mapdl.finish()

    mapdl.post1()
    mapdl.set(1, 1)
    mapdl.nsort("U", "Z", 0, 1)
    w_max_mm = abs(mapdl.get("wmax", "SORT", "", "MAX")) * 1000.0

    mapdl.shell("TOP")
    mapdl.nsort("S", "EQV")
    s_top = mapdl.get("stop", "SORT", "", "MAX") / 1e6
    mapdl.shell("BOT")
    mapdl.nsort("S", "EQV")
    s_bot = mapdl.get("sbot", "SORT", "", "MAX") / 1e6
    stress_mpa = max(s_top, s_bot)

    if export_fine_visuals:
        mapdl.run("/DSCALE,1,AUTO")
        capture_ansys_png(mapdl, "PLNSOL,U,Z,2", "03_FINE32_3D_static_deflection.png")
        mapdl.shell("TOP")
        capture_ansys_png(mapdl, "PLNSOL,S,EQV,0", "04_FINE32_3D_vonMises_stress.png")
        mapdl.save("sandwich_modelB1_fine32", "db")
        for ext in [".db", ".rst"]:
            for f in glob.glob(os.path.join(ANSYS_TEMP, f"*{ext}")):
                shutil.copy2(f, os.path.join(FINE_VIS_DIR, f"sandwich_modelB1_fine32{ext}"))

    elapsed = time.perf_counter() - t0
    return {
        "Mesh_Div": n_div,
        "Elements": n_elem,
        "Nodes": n_node,
        "f1_Hz": round(f1, 2),
        "w_max_mm": round(w_max_mm, 5),
        "Stress_MPa": round(stress_mpa, 3),
        "Solve_s": round(elapsed, 2),
    }


if __name__ == "__main__":
    print("Launching ANSYS (-smp -m 512 -db 256) for Holed-Plate Mesh Convergence Study...")
    mapdl = launch_mapdl(
        run_location=ANSYS_TEMP,
        nproc=2,
        additional_switches="-smp -m 512 -db 256",
        start_timeout=90,
        override=True,
        cleanup_on_exit=True,
    )

    rows = []
    try:
        for d in MESH_DIVS:
            rows.append(run_at_mesh_div(mapdl, d, export_fine_visuals=(d == 32)))
    finally:
        mapdl.exit()

    df = pd.DataFrame(rows)
    ref = df.iloc[-1]  # 32x32 finest reference
    df["f1_diff_pct"] = ((df["f1_Hz"] - ref["f1_Hz"]) / ref["f1_Hz"] * 100.0).round(3)
    df["w_diff_pct"] = ((df["w_max_mm"] - ref["w_max_mm"]) / ref["w_max_mm"] * 100.0).round(3)
    df["Stress_diff_pct"] = ((df["Stress_MPa"] - ref["Stress_MPa"]) / ref["Stress_MPa"] * 100.0).round(3)

    out_csv = os.path.join(RESULTS_DIR, "13_modelB1_hole_mesh_convergence.csv")
    df.to_csv(out_csv, index=False)

    print("\n=== HOLED SANDWICH MESH CONVERGENCE (Model B1, SSSS, D=20 mm, n=2.0) ===")
    print(df.to_string(index=False))
    print(f"\nConvergence CSV saved to : {out_csv}")
    print(f"Fine 32x32 visuals & .db : {FINE_VIS_DIR}")