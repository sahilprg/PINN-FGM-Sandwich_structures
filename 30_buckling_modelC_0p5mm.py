import os
import config as _cfg
import glob
import time
import shutil
import numpy as np
from ansys.mapdl.core import launch_mapdl

BASE_DIR = str(_cfg.BASE_DIR)
SRC_DB = os.path.join(
    BASE_DIR, "results", "ansys_visuals_modelC_0p5mm", "sandwich_modelC_asym_0p5mm.db"
)
WORK_DIR = os.path.join(BASE_DIR, "ansys_temp", f"modelC_0p5_buckle_{int(time.time())}")
OUT_DIR = os.path.join(BASE_DIR, "results", "ansys_buckling_modelC_0p5mm")
FIG_DIR = os.path.join(BASE_DIR, "paper_figures")

os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

shutil.copy2(SRC_DB, os.path.join(WORK_DIR, "modelC_0p5mm.db"))

# Reference uniaxial compressive load per unit length along x = xmax (N/m)
N_REF_PER_M = 1000.0


def run_uniaxial_buckling(mapdl, bc_name: str, export_figs: bool = True):
    mapdl.resume("modelC_0p5mm", "db")
    mapdl.prep7()

    # WIPE ALL prior solid-model AND element-level loads (including SFE 500 N pressure!)
    mapdl.lsclear("ALL")
    mapdl.ddele("ALL", "ALL")
    mapdl.fdele("ALL", "ALL")
    mapdl.sfdele("ALL", "ALL")
    mapdl.sfadele("ALL", "ALL")
    mapdl.sfldele("ALL", "ALL")
    mapdl.sfedele("ALL", "ALL", "ALL")

    nodes = mapdl.mesh.nodes
    xmin, xmax = float(nodes[:, 0].min()), float(nodes[:, 0].max())
    ymin, ymax = float(nodes[:, 1].min()), float(nodes[:, 1].max())
    lx = xmax - xmin
    ly = ymax - ymin
    tol_x = lx * 1e-4
    tol_y = ly * 1e-4

    # ------------------------------------------------------------------
    # Exact SHELL281 Buckling Boundary Conditions
    # ------------------------------------------------------------------
    if bc_name == "SSSS":
        # Edge x = xmin (parallel to Y): UX = 0, UZ = 0, ROTX = 0 (ROTY FREE)
        mapdl.nsel("S", "LOC", "X", xmin - tol_x, xmin + tol_x)
        mapdl.d("ALL", "UX", 0.0)
        mapdl.d("ALL", "UZ", 0.0)
        mapdl.d("ALL", "ROTX", 0.0)

        # Edge x = xmax (parallel to Y): UZ = 0, ROTX = 0 (UX & ROTY FREE)
        mapdl.nsel("S", "LOC", "X", xmax - tol_x, xmax + tol_x)
        mapdl.d("ALL", "UZ", 0.0)
        mapdl.d("ALL", "ROTX", 0.0)

        # Edges y = ymin, ymax (parallel to X): UZ = 0, ROTY = 0 (UX, UY & ROTX FREE)
        mapdl.nsel("S", "LOC", "Y", ymin - tol_y, ymin + tol_y)
        mapdl.nsel("A", "LOC", "Y", ymax - tol_y, ymax + tol_y)
        mapdl.d("ALL", "UZ", 0.0)
        mapdl.d("ALL", "ROTY", 0.0)

    elif bc_name == "CCCC":
        # Edge x = xmin: UX = 0, UZ = ROTX = ROTY = ROTZ = 0
        mapdl.nsel("S", "LOC", "X", xmin - tol_x, xmin + tol_x)
        for dof in ("UX", "UZ", "ROTX", "ROTY", "ROTZ"):
            mapdl.d("ALL", dof, 0.0)

        # Edge x = xmax: UZ = ROTX = ROTY = ROTZ = 0 (UX FREE to compress)
        mapdl.nsel("S", "LOC", "X", xmax - tol_x, xmax + tol_x)
        for dof in ("UZ", "ROTX", "ROTY", "ROTZ"):
            mapdl.d("ALL", dof, 0.0)

        # Edges y = ymin, ymax: UZ = ROTX = ROTY = ROTZ = 0 (UX, UY FREE for Poisson expansion)
        mapdl.nsel("S", "LOC", "Y", ymin - tol_y, ymin + tol_y)
        mapdl.nsel("A", "LOC", "Y", ymax - tol_y, ymax + tol_y)
        for dof in ("UZ", "ROTX", "ROTY", "ROTZ"):
            mapdl.d("ALL", dof, 0.0)
    else:
        raise ValueError(f"Unsupported BC: {bc_name}")

    # Suppress rigid-body Y translation at single corner node (xmin, ymin)
    mapdl.nsel("S", "LOC", "X", xmin - tol_x, xmin + tol_x)
    mapdl.nsel("R", "LOC", "Y", ymin - tol_y, ymin + tol_y)
    mapdl.d("ALL", "UY", 0.0)
    mapdl.nsel("ALL")

    # Apply consistent in-plane compressive edge load (N/m) on line(s) at x = xmax
    mapdl.lsel("S", "LOC", "X", xmax - tol_x, xmax + tol_x)
    n_lines = int(mapdl.get("N_LINEX", "LINE", 0, "COUNT"))
    if n_lines == 0:
        raise RuntimeError("No geometry lines found at x = xmax for SFL load.")
    mapdl.sfl("ALL", "PRES", N_REF_PER_M)
    mapdl.lsel("ALL")
    mapdl.sftran()
    mapdl.finish()

    # Step A: Static prestress solve
    mapdl.slashsolu()
    mapdl.antype("STATIC")
    mapdl.pstres("ON")
    mapdl.solve()
    mapdl.finish()

    # Prestress verification: BOTH in-plane FX and transverse FZ must be exact!
    mapdl.post1()
    mapdl.set(1, 1)

    mapdl.nsel("S", "LOC", "X", xmin - tol_x, xmin + tol_x)
    mapdl.fsum()
    fx_edge = float(mapdl.get("FX_EDGE", "FSUM", 0, "ITEM", "FX"))

    mapdl.nsel("S", "LOC", "X", xmin - tol_x, xmin + tol_x)
    mapdl.nsel("A", "LOC", "X", xmax - tol_x, xmax + tol_x)
    mapdl.nsel("A", "LOC", "Y", ymin - tol_y, ymin + tol_y)
    mapdl.nsel("A", "LOC", "Y", ymax - tol_y, ymax + tol_y)
    mapdl.fsum()
    fz_all_edges = float(mapdl.get("FZ_ALL", "FSUM", 0, "ITEM", "FZ"))
    mapdl.nsel("ALL")

    uz_vals = mapdl.post_processing.nodal_displacement("Z")
    ux_vals = mapdl.post_processing.nodal_displacement("X")

    print(f"\n=== {bc_name} UNIAXIAL BUCKLING (0.5 mm Mesh, N_ref = {N_REF_PER_M:.1f} N/m) ===")
    print(
        f"Prestress check -> Expected FX = {N_REF_PER_M * ly:.2f} N | "
        f"|FSUM FX| = {abs(fx_edge):.2f} N | "
        f"|FSUM FZ| = {abs(fz_all_edges):.4f} N (must be 0.0000)"
    )
    print(
        f"Displacements   -> min(UX) = {ux_vals.min()*1e6:.4f} um (expected ~-0.10 to -0.18 um) | "
        f"max|UZ_pre| = {np.abs(uz_vals).max()*1e6:.4f} um"
    )

    if abs(fz_all_edges) > 1e-2:
        raise RuntimeError(
            f"Contaminated prestress! Non-zero transverse reaction FZ = {fz_all_edges:.4f} N."
        )
    if abs(abs(fx_edge) - N_REF_PER_M * ly) > 1e-2:
        raise RuntimeError(
            f"In-plane load mismatch! Expected {N_REF_PER_M * ly:.2f} N, got {abs(fx_edge):.2f} N."
        )

    # Step B: Eigenvalue buckling solve (first 4 positive modes)
    mapdl.slashsolu()
    mapdl.antype("BUCKLE")
    mapdl.bucopt("LANB", 4, 0.0)
    mapdl.mxpand(4)
    mapdl.solve()
    mapdl.finish()

    mapdl.post1()
    for old_png in glob.glob(os.path.join(WORK_DIR, "*.png")):
        os.remove(old_png)

    if export_figs:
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

    rows = []
    for m in range(1, 5):
        mapdl.set(1, m)
        blf_m = float(mapdl.get(f"BLF{m}", "MODE", m, "FREQ"))
        ncr_m = blf_m * N_REF_PER_M
        ncr_kn_m = ncr_m / 1000.0
        total_kn = (ncr_m * ly) / 1000.0
        rows.append((bc_name, m, blf_m, ncr_m, ncr_kn_m, total_kn))
        print(
            f"  {bc_name} Mode {m}: BLF = {blf_m:10.4f} | "
            f"N_cr = {ncr_kn_m:9.2f} kN/m | Total F_cr = {total_kn:7.2f} kN"
        )
        if export_figs:
            mapdl.run("PLNSOL,U,Z,0,1.0")

    if export_figs:
        mapdl.run("/SHOW,CLOSE")
        pngs = sorted(glob.glob(os.path.join(WORK_DIR, "*.png")))
        for m, src_png in enumerate(pngs[:4], start=1):
            dst_png = os.path.join(FIG_DIR, f"fig14_modelC_0p5mm_buckle_{bc_name}_mode{m}.png")
            shutil.copy2(src_png, dst_png)
            print(f"  Saved -> {dst_png}")

    return rows


mapdl = launch_mapdl(
    run_location=WORK_DIR,
    nproc=2,
    additional_switches="-smp -m 2048 -db 1024",
    start_timeout=90,
    override=True,
    cleanup_on_exit=True,
)

try:
    all_rows = []
    all_rows.extend(run_uniaxial_buckling(mapdl, "SSSS", export_figs=True))
    all_rows.extend(run_uniaxial_buckling(mapdl, "CCCC", export_figs=True))

    csv_path = os.path.join(OUT_DIR, "modelC_0p5mm_buckling_summary.csv")
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("BC,Mode,BLF,N_cr_N_per_m,N_cr_kN_per_m,Total_F_cr_kN\n")
        for bc_name, m, blf_m, ncr_m, ncr_kn_m, total_kn in all_rows:
            f.write(f"{bc_name},{m},{blf_m:.6f},{ncr_m:.4f},{ncr_kn_m:.4f},{total_kn:.4f}\n")
    print(f"\nSaved verified summary -> {csv_path}")

finally:
    mapdl.exit()