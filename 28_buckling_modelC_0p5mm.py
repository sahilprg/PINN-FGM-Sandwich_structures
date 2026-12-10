import os
import glob
import time
import shutil
import numpy as np
from ansys.mapdl.core import launch_mapdl

BASE_DIR = r"D:\PINN_Project"
SRC_DB = os.path.join(
    BASE_DIR, "results", "ansys_visuals_modelC_0p5mm", "sandwich_modelC_asym_0p5mm.db"
)
WORK_DIR = os.path.join(BASE_DIR, "ansys_temp", f"modelC_0p5_buckle_{int(time.time())}")
OUT_DIR = os.path.join(BASE_DIR, "results", "ansys_buckling_modelC_0p5mm")
FIG_DIR = os.path.join(BASE_DIR, "paper_figures")

os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

# Copy 0.5 mm .db to an isolated run directory so DVC-tracked originals stay untouched
shutil.copy2(SRC_DB, os.path.join(WORK_DIR, "modelC_0p5mm.db"))

# Reference uniaxial compressive load along edge x = xmax (N/m)
# Using N_ref = 1000.0 N/m (1.0 N/mm) makes BLF (lambda_cr) equal to N_cr in N/mm!
N_REF_PER_M = 1000.0

mapdl = launch_mapdl(
    run_location=WORK_DIR,
    nproc=2,
    additional_switches="-smp -m 2048 -db 1024",
    start_timeout=90,
    override=True,
    cleanup_on_exit=True,
)

try:
    mapdl.resume("modelC_0p5mm", "db")
    mapdl.prep7()

    # Clear prior loads/constraints from static/modal runs
    mapdl.ddele("ALL", "ALL")
    mapdl.sfdele("ALL", "ALL")
    mapdl.sfadele("ALL", "ALL")
    mapdl.fdele("ALL", "ALL")

    nodes = mapdl.mesh.nodes
    xmin, xmax = float(nodes[:, 0].min()), float(nodes[:, 0].max())
    ymin, ymax = float(nodes[:, 1].min()), float(nodes[:, 1].max())
    lx = xmax - xmin
    ly = ymax - ymin
    tol_x = lx * 1e-4
    tol_y = ly * 1e-4

    # 1. Out-of-plane & rotational SSSS boundary conditions + in-plane x-compression setup
    # Edge x = xmin: UX = 0 (reactive loaded edge), UZ = 0, ROTY = 0
    mapdl.nsel("S", "LOC", "X", xmin - tol_x, xmin + tol_x)
    mapdl.d("ALL", "UX", 0.0)
    mapdl.d("ALL", "UZ", 0.0)
    mapdl.d("ALL", "ROTY", 0.0)

    # Edge x = xmax: UZ = 0, ROTY = 0 (UX free to compress under applied load)
    mapdl.nsel("S", "LOC", "X", xmax - tol_x, xmax + tol_x)
    mapdl.d("ALL", "UZ", 0.0)
    mapdl.d("ALL", "ROTY", 0.0)

    # Edges y = ymin and y = ymax: UZ = 0, ROTX = 0 (UX, UY free for Poisson expansion)
    mapdl.nsel("S", "LOC", "Y", ymin - tol_y, ymin + tol_y)
    mapdl.nsel("A", "LOC", "Y", ymax - tol_y, ymax + tol_y)
    mapdl.d("ALL", "UZ", 0.0)
    mapdl.d("ALL", "ROTX", 0.0)

    # Suppress rigid-body in-plane Y translation at one corner node (xmin, ymin)
    mapdl.nsel("S", "LOC", "X", xmin - tol_x, xmin + tol_x)
    mapdl.nsel("R", "LOC", "Y", ymin - tol_y, ymin + tol_y)
    mapdl.d("ALL", "UY", 0.0)
    mapdl.nsel("ALL")

    # 2. Apply uniform compressive nodal force along edge x = xmax (-FX)
    mapdl.nsel("S", "LOC", "X", xmax - tol_x, xmax + tol_x)
    n_edge_x = int(mapdl.get("N_EDGEX", "NODE", 0, "COUNT"))
    total_fx_ref = N_REF_PER_M * ly
    nodal_fx = -total_fx_ref / max(n_edge_x, 1)
    mapdl.f("ALL", "FX", nodal_fx)
    mapdl.nsel("ALL")
    mapdl.finish()

    # Step A: Static prestress solve
    mapdl.slashsolu()
    mapdl.antype("STATIC")
    mapdl.pstres("ON")
    mapdl.solve()
    mapdl.finish()

    # Check static reaction sum on x = xmin
    mapdl.post1()
    mapdl.set(1, 1)
    mapdl.nsel("S", "LOC", "X", xmin - tol_x, xmin + tol_x)
    mapdl.fsum()
    rx_sum = float(mapdl.get("RX_SUM", "FSUM", 0, "ITEM", "FX"))
    mapdl.nsel("ALL")
    print(f"Prestress check -> Applied FX = {-total_fx_ref:.2f} N | Reaction RX at x=xmin = {rx_sum:.2f} N")

    # Step B: Eigenvalue buckling solve
    mapdl.slashsolu()
    mapdl.antype("BUCKLE")
    mapdl.bucopt("LANB", 4)
    mapdl.mxpand(4)
    mapdl.solve()
    mapdl.finish()

    # Extract buckling load factors (BLFs) and export buckling mode contours
    mapdl.post1()
    mapdl.run("/SHOW,PNG,,0")
    mapdl.run("/GFILE,1200")
    mapdl.run("/RGB,INDEX,100,100,100,0")
    mapdl.run("/RGB,INDEX,80,80,80,13")
    mapdl.run("/RGB,INDEX,60,60,60,14")
    mapdl.run("/RGB,INDEX,0,0,0,15")
    mapdl.run("/EDGE,1,0")
    mapdl.run("/VIEW,1,1,1,1")
    mapdl.run("/VUP,1,Z")
    mapdl.run("/DSCALE,1,AUTO")

    blfs = []
    for m in range(1, 5):
        mapdl.set(1, m)
        blf_m = float(mapdl.get(f"BLF{m}", "MODE", m, "FREQ"))
        ncr_per_m = blf_m * N_REF_PER_M
        ncr_per_mm = ncr_per_m / 1000.0
        blfs.append((m, blf_m, ncr_per_m, ncr_per_mm))
        print(
            f"Buckling Mode {m}: BLF = {blf_m:.4f} | "
            f"N_cr = {ncr_per_m:.2f} N/m ({ncr_per_mm:.3f} N/mm)"
        )
        mapdl.run("PLNSOL,U,Z,0,1.0")

    mapdl.run("/SHOW,CLOSE")

    pngs = sorted(glob.glob(os.path.join(WORK_DIR, "*.png")))
    for m, src_png in enumerate(pngs[:4], start=1):
        dst_png = os.path.join(FIG_DIR, f"fig14_modelC_0p5mm_buckle{m}.png")
        shutil.copy2(src_png, dst_png)
        print(f"Saved -> {dst_png}")

    # Save numerical summary to CSV
    csv_path = os.path.join(OUT_DIR, "modelC_0p5mm_buckling_summary.csv")
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("Mode,BLF,N_cr_N_per_m,N_cr_N_per_mm\n")
        for m, blf_m, ncr_m, ncr_mm in blfs:
            f.write(f"{m},{blf_m:.6f},{ncr_m:.4f},{ncr_mm:.5f}\n")
    print(f"Saved summary -> {csv_path}")

finally:
    mapdl.exit()