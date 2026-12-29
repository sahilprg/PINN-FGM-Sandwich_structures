import os
import config as _cfg
import glob
import time
import shutil
from ansys.mapdl.core import launch_mapdl

BASE_DIR = str(_cfg.BASE_DIR)
SRC_DB = os.path.join(
    BASE_DIR, "results", "ansys_visuals_modelC_0p5mm", "sandwich_modelC_asym_0p5mm.db"
)
WORK_DIR = os.path.join(BASE_DIR, "ansys_temp", f"modelC_modes_{int(time.time())}")
OUT_DIR = os.path.join(BASE_DIR, "paper_figures")

os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

# Copy .db to fresh temp dir so DVC-tracked originals stay untouched
shutil.copy2(SRC_DB, os.path.join(WORK_DIR, "modelC_0p5mm.db"))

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

    # Clear prior BCs/loads and apply exact SSSS boundary conditions
    mapdl.ddele("ALL", "ALL")
    mapdl.sfdele("ALL", "ALL")
    mapdl.sfadele("ALL", "ALL")

    nodes = mapdl.mesh.nodes
    xmin, xmax = float(nodes[:, 0].min()), float(nodes[:, 0].max())
    ymin, ymax = float(nodes[:, 1].min()), float(nodes[:, 1].max())
    tol = (xmax - xmin) * 1e-4

    mapdl.nsel("S", "LOC", "X", xmin - tol, xmin + tol)
    mapdl.nsel("A", "LOC", "X", xmax - tol, xmax + tol)
    for dof in ("UY", "UZ", "ROTX"):
        mapdl.d("ALL", dof, 0.0)

    mapdl.nsel("S", "LOC", "Y", ymin - tol, ymin + tol)
    mapdl.nsel("A", "LOC", "Y", ymax - tol, ymax + tol)
    for dof in ("UX", "UZ", "ROTY"):
        mapdl.d("ALL", dof, 0.0)
    mapdl.nsel("ALL")
    mapdl.finish()

    # Solve first 4 bending/torsion modes on the 0.5 mm mesh
    mapdl.slashsolu()
    mapdl.antype("MODAL")
    mapdl.modopt("LANB", 4, 1.0)
    mapdl.mxpand(4)
    mapdl.solve()
    mapdl.finish()

    # Export white-background 3D mode contours matching Fig. 7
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

    for m in range(1, 5):
        mapdl.set(1, m)
        fm = float(mapdl.get(f"F{m}", "MODE", m, "FREQ"))
        print(f"Mode {m}: f_{m} = {fm:.2f} Hz")
        mapdl.run("PLNSOL,U,Z,0,1.0")

    mapdl.run("/SHOW,CLOSE")

    pngs = sorted(glob.glob(os.path.join(WORK_DIR, "*.png")))
    for m, src_png in enumerate(pngs[:4], start=1):
        dst_png = os.path.join(OUT_DIR, f"fig13_modelC_0p5mm_mode{m}.png")
        shutil.copy2(src_png, dst_png)
        print(f"Saved -> {dst_png}")

finally:
    mapdl.exit()