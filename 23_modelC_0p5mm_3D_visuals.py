import os
import config as _cfg
import glob
import time
import math
import shutil
import numpy as np
from ansys.mapdl.core import launch_mapdl

ANSYS_TEMP = os.path.join(str(_cfg.WORK_DIR), f"modelC_0p5_{int(time.time())}")
VIS_DIR = os.path.join(str(_cfg.RESULTS_DIR), "ansys_visuals_modelC_0p5mm")
os.makedirs(ANSYS_TEMP, exist_ok=True)
os.makedirs(VIS_DIR, exist_ok=True)

# Model C Asymmetric Baseline: 100 x 100 x 5 mm, Core = 60% (3 mm), Faces = 1 mm each, D = 20 mm, n = 2.0
E_AL, NU_AL, RHO_AL = 70e9, 0.30, 2707.0
E_CER, NU_CER, RHO_CER = 380e9, 0.30, 3800.0
A, B, H = 0.100, 0.100, 0.005
CORE_FRAC = 0.60
N_GRAD = 2.0
R_HOLE = 0.010
ELEM_SIZE_M = 0.0005  # 0.5 mm uniform mesh
LOAD_N = 500.0


def capture_png(mapdl, plot_cmd: str, filename: str, is_3d: bool = True):
    for old in glob.glob(os.path.join(ANSYS_TEMP, "*.png")):
        os.remove(old)

    mapdl.run("/SHOW,PNG,,0")
    mapdl.run("/GFILE,1600")
    mapdl.run("/RGB,INDEX,100,100,100,0")
    mapdl.run("/RGB,INDEX,80,80,80,13")
    mapdl.run("/RGB,INDEX,60,60,60,14")
    mapdl.run("/RGB,INDEX,0,0,0,15")
    if is_3d:
        mapdl.run("/ESHAPE,1")
        mapdl.run("/VIEW,1,1,1,1")
        mapdl.run("/VUP,1,Z")
        mapdl.run("/AUTO,1")
    mapdl.run(plot_cmd)
    mapdl.run("/SHOW,CLOSE")

    pngs = sorted(glob.glob(os.path.join(ANSYS_TEMP, "*.png")), key=os.path.getmtime)
    if pngs:
        shutil.move(pngs[-1], os.path.join(VIS_DIR, filename))


if __name__ == "__main__":
    print("Launching ANSYS (-smp -m 2048 -db 1024) for Model C Asymmetric 0.5 mm Mesh...")
    mapdl = launch_mapdl(
        run_location=ANSYS_TEMP,
        nproc=2,
        additional_switches="-smp -m 2048 -db 1024",
        start_timeout=90,
        override=True,
        cleanup_on_exit=True,
    )

    t0 = time.perf_counter()
    try:
        mapdl.clear()
        mapdl.prep7()
        mapdl.et(1, "SHELL281")

        # 22 layers: Bottom Al (1 mm) + 20 Graded Core (0.15 mm each) + Top Al2O3 (1 mm)
        t_core = H * CORE_FRAC
        t1, t2, t3, t4 = -H / 2.0, -t_core / 2.0, t_core / 2.0, H / 2.0
        z_bounds = [t1, t2] + list(np.linspace(t2, t3, 21)[1:]) + [t4]

        mapdl.sectype(1, "SHELL", "", "MODEL_C_0P5MM")
        for idx in range(len(z_bounds) - 1):
            zb, zt = z_bounds[idx], z_bounds[idx + 1]
            thick, z_mid = zt - zb, 0.5 * (zb + zt)
            if z_mid < t2:
                v = 0.0
            elif z_mid > t3:
                v = 1.0
            else:
                v = ((z_mid - t2) / (t3 - t2)) ** N_GRAD
            mapdl.mp("EX", idx + 1, E_AL + (E_CER - E_AL) * v)
            mapdl.mp("PRXY", idx + 1, NU_AL)
            mapdl.mp("DENS", idx + 1, RHO_AL + (RHO_CER - RHO_AL) * v)
            mapdl.secdata(thick, idx + 1, 0.0, 3)
        mapdl.secoffset("MID")

        # Geometry + 0.5 mm uniform mesh (128 quadratic elements around 20 mm hole rim)
        mapdl.rectng(0.0, A, 0.0, B)
        mapdl.cyl4(A / 2.0, B / 2.0, R_HOLE)
        mapdl.asba(1, 2)

        mapdl.lsel("S", "LOC", "X", A / 2.0 - R_HOLE - 1e-4, A / 2.0 + R_HOLE + 1e-4)
        mapdl.lsel("R", "LOC", "Y", B / 2.0 - R_HOLE - 1e-4, B / 2.0 + R_HOLE + 1e-4)
        mapdl.lesize("ALL", "", "", 32)  # 32 per quarter-arc -> 128 elements (~0.49 mm)
        mapdl.lsel("ALL")

        mapdl.esize(ELEM_SIZE_M)
        mapdl.mshape(0, "2D")
        mapdl.mshkey(0)
        mapdl.amesh("ALL")

        # SSSS boundary conditions
        for axis, coord in [("X", 0.0), ("X", A)]:
            mapdl.nsel("S", "LOC", axis, coord - 1e-6, coord + 1e-6)
            mapdl.d("ALL", "UY", 0.0); mapdl.d("ALL", "UZ", 0.0); mapdl.d("ALL", "ROTX", 0.0)
        for axis, coord in [("Y", 0.0), ("Y", B)]:
            mapdl.nsel("S", "LOC", axis, coord - 1e-6, coord + 1e-6)
            mapdl.d("ALL", "UX", 0.0); mapdl.d("ALL", "UZ", 0.0); mapdl.d("ALL", "ROTY", 0.0)
        mapdl.nsel("ALL")

        n_elem = int(mapdl.get("ne", "ELEM", 0, "COUNT"))
        n_node = int(mapdl.get("nn", "NODE", 0, "COUNT"))
        print(f"Meshed successfully: {n_elem:,} SHELL281 elements | {n_node:,} nodes")

        capture_png(mapdl, "EPLOT", "01_ModelC_0p5mm_3D_mesh.png", is_3d=True)
        mapdl.finish()

        # 1. Modal Analysis
        mapdl.slashsolu()
        mapdl.antype("MODAL")
        mapdl.modopt("LANB", 2, 1.0)
        mapdl.mxpand(2)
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

        mapdl.nsel("S", "LOC", "X", -1e-6, 1e-6)
        mapdl.nsel("A", "LOC", "X", A - 1e-6, A + 1e-6)
        mapdl.nsel("A", "LOC", "Y", -1e-6, 1e-6)
        mapdl.nsel("A", "LOC", "Y", B - 1e-6, B + 1e-6)
        mapdl.fsum()
        rfz = mapdl.get("rfz", "FSUM", "", "ITEM", "FZ")
        mapdl.nsel("ALL")

        # Export 3D Contour Visuals (turn off element edges so contours stay crisp on 40k+ elements)
        mapdl.run("/EDGE,1,0")
        mapdl.run("/DSCALE,1,AUTO")
        capture_png(mapdl, "PLNSOL,U,Z,2", "02_ModelC_0p5mm_3D_deflection.png", is_3d=True)

        mapdl.shell("TOP")
        capture_png(mapdl, "PLNSOL,S,EQV,0", "03_ModelC_0p5mm_3D_Top_Al2O3_stress.png", is_3d=True)

        mapdl.shell("BOT")
        capture_png(mapdl, "PLNSOL,S,EQV,0", "04_ModelC_0p5mm_3D_Bot_Al_stress.png", is_3d=True)

        # Save interactive .db and .rst
        mapdl.save("sandwich_modelC_asym_0p5mm", "db")
        for ext in [".db", ".rst"]:
            for f in glob.glob(os.path.join(ANSYS_TEMP, f"*{ext}")):
                shutil.copy2(f, os.path.join(VIS_DIR, f"sandwich_modelC_asym_0p5mm{ext}"))

        dt = time.perf_counter() - t0
        print("\n=== MODEL C ASYMMETRIC 0.5 mm ULTRA-FINE RESULT ===")
        print(f"Elements         : {n_elem:,} | Nodes: {n_node:,}")
        print(f"f1_Hz            : {f1:.2f} Hz")
        print(f"w_max_mm         : {w_max_mm:.5f} mm")
        print(f"Top Al2O3 Stress : {s_top:.3f} MPa")
        print(f"Bot Al Stress    : {s_bot:.3f} MPa")
        print(f"Reaction FZ      : {rfz:.2f} N")
        print(f"Total Runtime    : {dt:.1f} s")
        print(f"Saved visuals/db : {VIS_DIR}")
    finally:
        mapdl.exit()