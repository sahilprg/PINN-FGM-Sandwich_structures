import os
import glob
import time
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from importlib.machinery import SourceFileLoader
from ansys.mapdl.core import launch_mapdl

import config as _cfg
BASE_DIR = str(_cfg.BASE_DIR)
m37 = SourceFileLoader("m37", os.path.join(BASE_DIR, "37_solid186_3d_audit_modelC.py")).load_module()

WORK_DIR = os.path.join(BASE_DIR, "ansys_temp", f"modelC_3d_vis_{int(time.time())}")
OUT_DIR = m37.OUT_DIR
FIG_DIR = m37.FIG_DIR
os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)


def make_comparison_chart():
    """fig21b: Quantitative SSSS + CCCC 3D SOLID186 vs 0.5 mm SHELL281 comparison chart."""
    sum_csv = os.path.join(OUT_DIR, "modelC_solid186_vs_shell281_summary.csv")
    df = pd.read_csv(sum_csv).set_index("BC")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))

    # Panel (a): % deviation of 3D SOLID186 relative to 0.5 mm SHELL281
    metrics = ["f1_diff_pct", "w_diff_pct", "s_top_diff_pct", "s_bot_diff_pct"]
    labels = [r"$f_1$", r"$w_{\max}$", r"$\sigma_{\mathrm{top}}$ ($\mathrm{Al_2O_3}$)", r"$\sigma_{\mathrm{bot}}$ (Al)"]
    x = np.arange(len(metrics))
    w = 0.34
    ssss_vals = [df.loc["SSSS", k] for k in metrics]
    cccc_vals = [df.loc["CCCC", k] for k in metrics]

    b1 = ax1.bar(x - w / 2, ssss_vals, width=w, color="#1f77b4", edgecolor="k", lw=0.6, label="SSSS (peak at hole rim)")
    b2 = ax1.bar(x + w / 2, cccc_vals, width=w, color="#d62728", edgecolor="k", lw=0.6, label="CCCC (peak at clamped edge)")
    ax1.axhline(0.0, color="k", lw=0.9)
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            va = "bottom" if v >= 0 else "top"
            off = 0.08 if v >= 0 else -0.10
            ax1.text(bar.get_x() + bar.get_width() / 2, v + off, f"{v:+.2f}%", ha="center", va=va, fontsize=8.0)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.5)
    ax1.set_ylabel("3D SOLID186 vs. 0.5 mm SHELL281 (%)", fontsize=9.8)
    ax1.set_ylim(-4.2, 1.5)
    ax1.set_title("(a) Global & Skin-Stress Agreement (3D vs. Shell)", fontsize=10.2)
    ax1.grid(True, axis="y", ls=":", alpha=0.5)
    ax1.legend(loc="lower left", fontsize=8.5)

    # Panel (b): 3D Stress Hierarchy (log scale) proving negligible delamination peel at hole rim
    s_cols = ["s_top_3D_MPa", "s_bot_3D_MPa", "int_tau_trans_MPa", "rim_t_tz_MPa", "rim_s_zz_peel_MPa", "rim_s_rr_chk_MPa"]
    s_lbls = [r"Top $\sigma_{\mathrm{eqv}}$", r"Bot $\sigma_{\mathrm{eqv}}$", r"Interior $\tau_{\mathrm{trans}}$",
              r"Rim $\tau_{\theta z}$", r"Rim Peel $\sigma_{zz}$", r"Rim $\sigma_{rr}$ (BC chk)"]
    x2 = np.arange(len(s_cols))
    v_s = [df.loc["SSSS", k] for k in s_cols]
    v_c = [df.loc["CCCC", k] for k in s_cols]

    ax2.bar(x2 - w / 2, v_s, width=w, color="#1f77b4", edgecolor="k", lw=0.6, label="SSSS")
    ax2.bar(x2 + w / 2, v_c, width=w, color="#d62728", edgecolor="k", lw=0.6, label="CCCC")
    ax2.set_yscale("log")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(s_lbls, rotation=18, ha="right", fontsize=8.5)
    ax2.set_ylabel("Peak 3D Stress Magnitude (MPa, log)", fontsize=9.8)
    ax2.set_ylim(0.01, 40.0)
    ax2.set_title("(b) 3D Stress Hierarchy & Free-Rim Verification", fontsize=10.2)
    ax2.grid(True, which="both", axis="y", ls=":", alpha=0.45)
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.suptitle(
        "Phase 1.1: 3D Continuum (SOLID186, 70,080 Nodes) vs. 0.5 mm SHELL281 Verification (Model C, 500 N)",
        fontsize=10.8, y=0.99
    )
    plt.tight_layout()
    out_png = os.path.join(FIG_DIR, "fig21b_solid186_vs_shell281_comparison.png")
    plt.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"Saved quantitative comparison chart -> {out_png}")


def capture_mapdl_png(mapdl, dst_path: str, plot_fn):
    """Render a high-res white-background PNG from ANSYS MAPDL and copy cleanly to dst_path."""
    for old_png in glob.glob(os.path.join(WORK_DIR, "*.png")):
        os.remove(old_png)

    mapdl.run("/SHOW,PNG,,0")
    mapdl.run("/GFILE,1600")
    mapdl.run("PNGR,COMP,1,-1")
    mapdl.run("PNGR,ORIENT,HORIZ")
    mapdl.run("/RGB,INDEX,100,100,100,0")
    mapdl.run("/RGB,INDEX,80,80,80,13")
    mapdl.run("/RGB,INDEX,60,60,60,14")
    mapdl.run("/RGB,INDEX,0,0,0,15")
    mapdl.run("/PLOPTS,INFO,3")
    mapdl.run("/PLOPTS,DATE,0")
    mapdl.run("/TRIAD,LBOT")
    plot_fn()
    mapdl.run("/SHOW,CLOSE")

    pngs = sorted(glob.glob(os.path.join(WORK_DIR, "*.png")), key=os.path.getmtime)
    if not pngs:
        raise RuntimeError(f"ANSYS MAPDL did not generate a PNG for {dst_path}")
    shutil.copy2(pngs[-1], dst_path)
    print(f"  Saved 3D ANSYS screenshot -> {dst_path} ({os.path.getsize(dst_path)/1024:.1f} KB)")


if __name__ == "__main__":
    # 1. Quantitative SSSS + CCCC summary chart from verified CSV
    make_comparison_chart()

    # 2. Rebuild identical SSSS 3D SOLID186 model, cross-check numbers, archive .db, export 3D screenshots
    cdb_path = os.path.join(WORK_DIR, "modelC_solid186_ogrid.cdb")
    m37.write_solid186_ogrid_cdb(cdb_path)

    mapdl = launch_mapdl(
        run_location=WORK_DIR,
        nproc=2,
        additional_switches="-smp -m 2048 -db 1024",
        start_timeout=90,
        override=True,
        cleanup_on_exit=True,
    )
    try:
        mapdl.clear()
        mapdl.input(cdb_path)
        mapdl.prep7()
        tol = 1e-5
        m37.apply_3d_bcs(mapdl, "SSSS", tol=tol)
        mapdl.nsel("S", "LOC", "Z", m37.H_PLATE / 2.0 - tol, m37.H_PLATE / 2.0 + tol)
        mapdl.sf("ALL", "PRES", m37.P0_PA)
        mapdl.nsel("ALL")
        mapdl.finish()

        # Solve SSSS static
        t0 = time.time()
        mapdl.slashsolu()
        mapdl.antype("STATIC")
        mapdl.eqslv("SPARSE")
        mapdl.solve()
        mapdl.finish()

        # Cross-check exact numbers against verified script 37 before taking any screenshot
        mapdl.post1()
        mapdl.set(1, 1)
        mapdl.nsel("S", "LOC", "X", -tol, tol)
        mapdl.nsel("A", "LOC", "X", m37.A_PLATE - tol, m37.A_PLATE + tol)
        mapdl.nsel("A", "LOC", "Y", -tol, tol)
        mapdl.nsel("A", "LOC", "Y", m37.B_PLATE - tol, m37.B_PLATE + tol)
        mapdl.fsum()
        fz = abs(float(mapdl.get("FZR", "FSUM", 0, "ITEM", "FZ")))

        mapdl.nsel("S", "LOC", "Z", -tol, tol)
        w_um = float(np.max(np.abs(mapdl.post_processing.nodal_displacement("Z"))) * 1e6)

        mapdl.nsel("S", "LOC", "Z", m37.H_PLATE / 2.0 - tol, m37.H_PLATE / 2.0 + tol)
        s_top = float(np.max(mapdl.post_processing.nodal_eqv_stress()) / 1e6)
        mapdl.nsel("ALL")

        print(f"\nVerified SSSS re-solve ({time.time()-t0:.1f} s): |FZ|={fz:.2f} N | w={w_um:.4f} um | s_top={s_top:.3f} MPa")
        if abs(fz - 500.0) > 0.1 or abs(w_um - 14.1128) > 0.01 or abs(s_top - 17.281) > 0.05:
            raise RuntimeError("Re-solve mismatch against verified script 37 benchmark! Aborting screenshots.")

        # Save .db archive for future re-plotting without re-solving
        db_dst = os.path.join(OUT_DIR, "modelC_solid186_3d_SSSS.db")
        mapdl.save("modelC_solid186_3d_SSSS", "db")
        shutil.copy2(os.path.join(WORK_DIR, "modelC_solid186_3d_SSSS.db"), db_dst)
        print(f"Archived 3D ANSYS database -> {db_dst}")

        # --- Visual 1: 24-Layer Graded O-Grid Mesh Cutaway Zoom at Hole Rim ---
        def plot_cutaway_mesh():
            mapdl.prep7()
            mapdl.title("Model C 3D SOLID186: 24-Layer Graded O-Grid Cutaway (Al to Al2O3)")
            mapdl.esel("S", "CENT", "X", 0.025, 0.075)
            mapdl.esel("R", "CENT", "Y", 0.025, 0.050)
            mapdl.run("/NUMBER,1")
            mapdl.run("/PNUM,MAT,1")
            mapdl.run("/EDGE,1,1")
            mapdl.run("/VIEW,1,0.35,-1.0,0.42")
            mapdl.run("/ANG,1")
            mapdl.run("/AUTO,1")
            mapdl.run("/ZOOM,1,OFF")
            mapdl.run("EPLOT")
            mapdl.esel("ALL")
            mapdl.run("/PNUM,MAT,0")
            mapdl.run("/NUMBER,0")

        capture_mapdl_png(mapdl, os.path.join(FIG_DIR, "fig21c_solid186_24layer_hole_cutaway.png"), plot_cutaway_mesh)

        # --- Visual 2: Full 3D Isometric von Mises Stress Contour (17.281 MPa Peak) ---
        def plot_3d_vonmises():
            mapdl.post1()
            mapdl.set(1, 1)
            mapdl.title("Model C 3D SOLID186 (SSSS, 500 N): von Mises Stress (Pa)")
            mapdl.esel("ALL")
            mapdl.nsel("ALL")
            mapdl.run("/EFACET,2")
            mapdl.run("/EDGE,1,0")
            mapdl.run("/DSCALE,1,OFF")
            mapdl.run("/VIEW,1,1,-1.1,0.85")
            mapdl.run("/ANG,1")
            mapdl.run("/AUTO,1")
            mapdl.run("PLNSOL,S,EQV,0,1.0")

        capture_mapdl_png(mapdl, os.path.join(FIG_DIR, "fig21d_solid186_3d_vonmises_contour.png"), plot_3d_vonmises)

        # --- Visual 3: 3D Cutaway Interlaminar Peel Stress sigma_zz around Hole Rim ---
        def plot_3d_peel_cutaway():
            mapdl.post1()
            mapdl.set(1, 1)
            mapdl.title("Model C 3D SOLID186 Cutaway (y<=50mm): Peel Stress SZZ (Pa)")
            mapdl.esel("S", "CENT", "X", 0.025, 0.075)
            mapdl.esel("R", "CENT", "Y", 0.025, 0.050)
            mapdl.nsle("S")
            mapdl.run("/EFACET,2")
            mapdl.run("/EDGE,1,0")
            mapdl.run("/DSCALE,1,OFF")
            mapdl.run("/VIEW,1,0.35,-1.0,0.42")
            mapdl.run("/ANG,1")
            mapdl.run("/AUTO,1")
            mapdl.run("PLNSOL,S,Z,0,1.0")
            mapdl.esel("ALL")
            mapdl.nsel("ALL")

        capture_mapdl_png(mapdl, os.path.join(FIG_DIR, "fig21e_solid186_3d_peel_szz_cutaway.png"), plot_3d_peel_cutaway)

    finally:
        mapdl.exit()