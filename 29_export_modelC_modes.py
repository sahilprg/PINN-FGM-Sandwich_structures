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

    # Export white-background 3D mode contours (D3: isolated per-mode PNG + ACTIVE SET FREQ + MAC + SHA-256)
    import hashlib
    import numpy as np

    mapdl.post1()
    mode_vecs, mode_hashes, audit_rows = [], set(), []
    for m in range(1, 5):
        mapdl.set(1, m)
        fm = float(mapdl.get(f"F{m}", "MODE", m, "FREQ"))
        f_act = float(mapdl.get("FACT", "ACTIVE", 0, "SET", "FREQ"))
        assert abs(fm - f_act) < 1e-2, f"SET frequency mismatch on mode {m}: MODE={fm} vs ACTIVE={f_act}"

        uz_m = np.asarray(mapdl.post_processing.nodal_displacement("Z"), dtype=np.float64)
        max_mac = 0.0
        for u_prev in mode_vecs:
            num = float(np.dot(uz_m, u_prev)) ** 2
            den = float(np.dot(uz_m, uz_m) * np.dot(u_prev, u_prev)) + 1e-30
            max_mac = max(max_mac, num / den)
        assert max_mac < 0.90, f"Duplicate eigenvector detected on Mode {m}: max MAC={max_mac:.4f}"
        mode_vecs.append(uz_m)

        for old_png in glob.glob(os.path.join(WORK_DIR, "*.png")):
            os.remove(old_png)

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
        mapdl.run("PLNSOL,U,Z,0,1.0")
        mapdl.run("/SHOW,CLOSE")

        new_pngs = sorted(glob.glob(os.path.join(WORK_DIR, "*.png")), key=os.path.getmtime)
        assert len(new_pngs) >= 1, f"No PNG generated for Mode {m}"
        src_png = new_pngs[-1]
        data = open(src_png, "rb").read()
        assert len(data) > 5000, f"PNG too small ({len(data)} B) for Mode {m}"
        h_hex = hashlib.sha256(data).hexdigest()
        assert h_hex not in mode_hashes, f"Duplicate PNG SHA-256 on Mode {m}: {h_hex[:12]}"
        mode_hashes.add(h_hex)

        dst_png = os.path.join(OUT_DIR, f"fig13_modelC_0p5mm_mode{m}.png")
        shutil.copy2(src_png, dst_png)
        audit_rows.append(("MODAL_SSSS", m, round(fm, 3), round(max_mac, 6), h_hex[:16], os.path.basename(dst_png)))
        print(f"Mode {m}: f_{m} = {fm:.2f} Hz (ACTIVE={f_act:.2f}) | max_MAC_prev={max_mac:.4f} | sha256={h_hex[:12]} -> {dst_png}")

    p0_dir = os.path.join(BASE_DIR, "results", "vv_phase_p0_audit")
    os.makedirs(p0_dir, exist_ok=True)
    with open(os.path.join(p0_dir, "d3_modal_png_audit.csv"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("Case,Mode,Eigenvalue,Max_MAC_vs_Prev,SHA256_16,Filename\n")
        for r in audit_rows:
            fh.write(",".join(map(str, r)) + "\n")

finally:
    mapdl.exit()