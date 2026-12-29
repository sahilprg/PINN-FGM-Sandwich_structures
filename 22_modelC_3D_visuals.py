import os
import config as _cfg
import glob
import time
import math
import shutil
import numpy as np
from ansys.mapdl.core import launch_mapdl

ANSYS_TEMP = os.path.join(str(_cfg.WORK_DIR), f"modelC_3d_{int(time.time())}")
VIS_DIR = os.path.join(str(_cfg.RESULTS_DIR), "ansys_visuals_modelC_asym")
os.makedirs(ANSYS_TEMP, exist_ok=True)
os.makedirs(VIS_DIR, exist_ok=True)

# Model C Baseline: 100 x 100 x 5 mm, Core = 60% (3 mm), Faces = 1 mm each, D = 20 mm, n = 2.0, SSSS, 500 N
E_AL, NU_AL, RHO_AL = 70e9, 0.30, 2707.0
E_CER, NU_CER, RHO_CER = 380e9, 0.30, 3800.0
A, B, H = 0.100, 0.100, 0.005
CORE_FRAC = 0.60
N_GRAD = 2.0
R_HOLE = 0.010
LOAD_N = 500.0


def capture_png(mapdl, plot_cmd: str, filename: str, show_bc: bool = False, is_3d: bool = True):
    for old in glob.glob(os.path.join(ANSYS_TEMP, "*.png")):
        os.remove(old)

    mapdl.run("/SHOW,PNG,,0")
    mapdl.run("/GFILE,1600")
    mapdl.run("/RGB,INDEX,100,100,100,0")
    mapdl.run("/RGB,INDEX,80,80,80,13")
    mapdl.run("/RGB,INDEX,60,60,60,14")
    mapdl.run("/RGB,INDEX,0,0,0,15")
    if is_3d:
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
        shutil.move(pngs[-1], os.path.join(VIS_DIR, filename))


if __name__ == "__main__":
    print("Launching ANSYS (-smp -m 512 -db 256) to export Model C 3D visuals & .db...")
    mapdl = launch_mapdl(
        run_location=ANSYS_TEMP,
        nproc=2,
        additional_switches="-smp -m 512 -db 256",
        start_timeout=90,
        override=True,
        cleanup_on_exit=True,
    )

    try:
        mapdl.clear()
        mapdl.prep7()
        mapdl.et(1, "SHELL281")

        # Build 22 layers: 1 Bottom Al (1 mm) + 20 Graded Core (0.15 mm each) + 1 Top Al2O3 (1 mm)
        t_core = H * CORE_FRAC
        t1, t2, t3, t4 = -H / 2.0, -t_core / 2.0, t_core / 2.0, H / 2.0
        z_bounds = [t1, t2] + list(np.linspace(t2, t3, 21)[1:]) + [t4]

        mapdl.sectype(1, "SHELL", "", "MODEL_C_ASYM")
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

        # 1. Capture 22-layer asymmetric stacking cross-section
        capture_png(mapdl, "SECPLOT,1", "01_ModelC_22layer_stack_SECPLOT.png", is_3d=False)

        # Geometry + Fine-24 mesh (48 hole-rim elements)
        mapdl.rectng(0.0, A, 0.0, B)
        mapdl.cyl4(A / 2.0, B / 2.0, R_HOLE)
        mapdl.asba(1, 2)
        mapdl.lsel("S", "LOC", "X", A / 2.0 - R_HOLE - 1e-4, A / 2.0 + R_HOLE + 1e-4)
        mapdl.lsel("R", "LOC", "Y", B / 2.0 - R_HOLE - 1e-4, B / 2.0 + R_HOLE + 1e-4)
        mapdl.lesize("ALL", "", "", 12)
        mapdl.lsel("ALL")
        mapdl.esize(min(A, B) / 24.0)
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

        # 2. Capture 3D extruded mesh + BCs
        capture_png(mapdl, "EPLOT", "02_ModelC_3D_mesh_and_BCs.png", show_bc=True, is_3d=True)
        mapdl.finish()

        # Static Solve (500 N)
        net_area = (A * B) - math.pi * (R_HOLE ** 2)
        mapdl.slashsolu()
        mapdl.antype("STATIC")
        mapdl.sfa("ALL", "", "PRES", LOAD_N / net_area)
        mapdl.solve()
        mapdl.finish()

        # 3. Capture 3D Deflection + Top Al2O3 Stress + Bottom Al Stress
        mapdl.post1()
        mapdl.set(1, 1)
        mapdl.run("/DSCALE,1,AUTO")
        capture_png(mapdl, "PLNSOL,U,Z,2", "03_ModelC_3D_static_deflection.png", is_3d=True)

        mapdl.shell("TOP")
        capture_png(mapdl, "PLNSOL,S,EQV,0", "04_ModelC_3D_Top_Al2O3_stress.png", is_3d=True)

        mapdl.shell("BOT")
        capture_png(mapdl, "PLNSOL,S,EQV,0", "05_ModelC_3D_Bot_Al_stress.png", is_3d=True)

        # Save interactive .db and .rst for ANSYS Mechanical APDL GUI
        mapdl.save("sandwich_modelC_asym_fine24", "db")
        for ext in [".db", ".rst"]:
            for f in glob.glob(os.path.join(ANSYS_TEMP, f"*{ext}")):
                shutil.copy2(f, os.path.join(VIS_DIR, f"sandwich_modelC_asym_fine24{ext}"))

        print(f"\nModel C 3D visuals and interactive .db saved to:\n  {VIS_DIR}")
    finally:
        mapdl.exit()