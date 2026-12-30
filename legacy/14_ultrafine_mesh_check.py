import os
import config as _cfg
import glob
import time
import math
import shutil
import numpy as np
import pandas as pd
from ansys.mapdl.core import launch_mapdl

ANSYS_TEMP = os.path.join(str(_cfg.WORK_DIR), f"ultrafine_{int(time.time())}")
RESULTS_DIR = str(_cfg.RESULTS_DIR)
ULTRAFINE_DIR = os.path.join(RESULTS_DIR, "ansys_visuals_ultrafine64")
os.makedirs(ANSYS_TEMP, exist_ok=True)
os.makedirs(ULTRAFINE_DIR, exist_ok=True)

# Model B1 Baseline: 100x100x5 mm, Core=60%, n=2.0, D=20 mm, SSSS, 500 N
E_AL, NU_AL, RHO_AL = 70e9, 0.30, 2707.0
E_WAX, NU_WAX, RHO_WAX = 500e6, 0.40, 940.0
A, B, H = 0.100, 0.100, 0.005
R_HOLE = 0.010
LOAD_N = 500.0

# Progressive refinement up to 64x64 global + 128 quadratic edges on the hole rim
MESH_DIVS = [16, 24, 32, 48, 64]


def capture_ansys_png(mapdl, plot_cmd: str, filename: str, show_bc: bool = False, hide_edges: bool = False):
    for old in glob.glob(os.path.join(ANSYS_TEMP, "*.png")):
        os.remove(old)

    mapdl.run("/SHOW,PNG,,0")
    mapdl.run("/GFILE,1600")
    mapdl.run("/RGB,INDEX,100,100,100,0")
    mapdl.run("/RGB,INDEX,80,80,80,13")
    mapdl.run("/RGB,INDEX,60,60,60,14")
    mapdl.run("/RGB,INDEX,0,0,0,15")
    mapdl.run(f"/PBC,U,,{1 if show_bc else 0}")
    mapdl.run(f"/EDGE,1,{1 if hide_edges else 0}")  # 1 = outline only so fine mesh lines don't darken contours
    mapdl.run("/ESHAPE,1")
    mapdl.run("/VIEW,1,1,1,1")
    mapdl.run("/VUP,1,Z")
    mapdl.run("/AUTO,1")
    mapdl.run(plot_cmd)
    mapdl.run("/SHOW,CLOSE")
    mapdl.run("/EDGE,1,0")
    mapdl.run("/PBC,ALL,,0")

    pngs = sorted(glob.glob(os.path.join(ANSYS_TEMP, "*.png")), key=os.path.getmtime)
    if pngs:
        shutil.move(pngs[-1], os.path.join(ULTRAFINE_DIR, filename))


def run_at_mesh_div(mapdl, n_div: int, export_visuals: bool = False):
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

    # Explicit local refinement on the 4 circular arcs of the central hole
    hole_divs_per_arc = max(8, n_div // 2)  # 4 arcs -> 2 * n_div elements around circle
    mapdl.lsel("S", "LOC", "X", A / 2.0 - R_HOLE - 1e-4, A / 2.0 + R_HOLE + 1e-4)
    mapdl.lsel("R", "LOC", "Y", B / 2.0 - R_HOLE - 1e-4, B / 2.0 + R_HOLE + 1e-4)
    mapdl.lesize("ALL", "", "", hole_divs_per_arc)
    mapdl.lsel("ALL")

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
    mapdl.finish()

    # 1. Modal Analysis
    mapdl.slashsolu()
    mapdl.antype("MODAL")
    mapdl.modopt("LANB", 4, 1.0)
    mapdl.mxpand(4)
    mapdl.solve()
    mapdl.finish()

    mapdl.post1()
    f1 = mapdl.get("f1", "MODE", 1, "FREQ")
    mapdl.finish()

    # 2. Static Analysis (500 N)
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

    # Stop pure FEA solve timer BEFORE image/file exports
    solve_s = time.perf_counter() - t0

    if export_visuals:
        print(f"  Exporting ultra-fine {n_div}x{n_div} visuals & .db file...")
        mapdl.finish()
        mapdl.prep7()
        capture_ansys_png(mapdl, "EPLOT", "01_ULTRA64_3D_mesh.png", show_bc=True, hide_edges=False)
        mapdl.finish()

        mapdl.post1()
        mapdl.set(1, 1)
        mapdl.run("/DSCALE,1,AUTO")
        capture_ansys_png(mapdl, "PLNSOL,U,Z,2", "02_ULTRA64_3D_static_deflection.png", hide_edges=True)
        mapdl.shell("TOP")
        capture_ansys_png(mapdl, "PLNSOL,S,EQV,0", "03_ULTRA64_3D_vonMises_stress.png", hide_edges=True)

        mapdl.save("sandwich_modelB1_ultrafine64", "db")
        for ext in [".db", ".rst"]:
            for f in glob.glob(os.path.join(ANSYS_TEMP, f"*{ext}")):
                shutil.copy2(f, os.path.join(ULTRAFINE_DIR, f"sandwich_modelB1_ultrafine64{ext}"))

    return {
        "Mesh_Div": n_div,
        "Hole_Elems": hole_divs_per_arc * 4,
        "Elements": n_elem,
        "Nodes": n_node,
        "f1_Hz": round(f1, 2),
        "w_max_mm": round(w_max_mm, 5),
        "Stress_MPa": round(stress_mpa, 3),
        "Pure_Solve_s": round(solve_s, 2),
    }


if __name__ == "__main__":
    print("Launching ANSYS (-smp -m 512 -db 256) for Ultra-Fine Mesh & Hole-Rim Convergence...")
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
            print(f"  Solving Mesh_Div = {d} (Hole rim elements = {max(8, d // 2) * 4})...")
            rows.append(run_at_mesh_div(mapdl, d, export_visuals=(d == 64)))
    finally:
        mapdl.exit()

    df = pd.DataFrame(rows)
    ref = df.iloc[-1]  # 64x64 finest reference
    df["f1_diff_pct"] = ((df["f1_Hz"] - ref["f1_Hz"]) / ref["f1_Hz"] * 100.0).round(3)
    df["w_diff_pct"] = ((df["w_max_mm"] - ref["w_max_mm"]) / ref["w_max_mm"] * 100.0).round(3)
    df["Stress_diff_pct"] = ((df["Stress_MPa"] - ref["Stress_MPa"]) / ref["Stress_MPa"] * 100.0).round(3)

    out_csv = os.path.join(RESULTS_DIR, "14_modelB1_ultrafine_convergence.csv")
    df.to_csv(out_csv, index=False)

    print("\n=== ULTRA-FINE HOLED SANDWICH CONVERGENCE (Model B1, SSSS, D=20 mm, n=2.0) ===")
    print(df.to_string(index=False))
    print(f"\nConvergence CSV saved to     : {out_csv}")
    print(f"Ultra-fine 64x64 PNGs & .db  : {ULTRAFINE_DIR}")