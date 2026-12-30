import os
import config as _cfg
import glob
import time
import math
import shutil
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from ansys.mapdl.core import launch_mapdl

ANSYS_TEMP = os.path.join(str(_cfg.WORK_DIR), f"vis_{int(time.time())}")
VIS_DIR = os.path.join(str(_cfg.RESULTS_DIR), "ansys_visuals")
os.makedirs(ANSYS_TEMP, exist_ok=True)
os.makedirs(VIS_DIR, exist_ok=True)

# Material Constants (SI)
E_AL, NU_AL, RHO_AL = 70e9, 0.30, 2707.0
E_WAX, NU_WAX, RHO_WAX = 500e6, 0.40, 940.0
E_CER, NU_CER, RHO_CER = 380e9, 0.30, 3800.0


def capture_ansys_png(mapdl, plot_cmd: str, filename: str, is_3d: bool = True, show_bc: bool = False):
    """Render a crisp 1200px white-background image natively from ANSYS MAPDL."""
    for old in glob.glob(os.path.join(ANSYS_TEMP, "*.png")):
        os.remove(old)

    mapdl.run("/SHOW,PNG,,0")
    mapdl.run("/GFILE,1200")
    mapdl.run("/RGB,INDEX,100,100,100,0")   # White background
    mapdl.run("/RGB,INDEX,80,80,80,13")
    mapdl.run("/RGB,INDEX,60,60,60,14")
    mapdl.run("/RGB,INDEX,0,0,0,15")        # Black labels/axes
    mapdl.run(f"/PBC,U,,{1 if show_bc else 0}")

    if is_3d:
        mapdl.run("/ESHAPE,1")              # Render true 3D thickness of SHELL281
        mapdl.run("/VIEW,1,1,1,1")          # 3D isometric angle
        mapdl.run("/VUP,1,Z")
        mapdl.run("/AUTO,1")
    else:
        mapdl.run("/ESHAPE,0")
        mapdl.run("/VIEW,1,0,0,1")
        mapdl.run("/AUTO,1")

    mapdl.run(plot_cmd)
    mapdl.run("/SHOW,CLOSE")
    mapdl.run("/PBC,ALL,,0")

    pngs = sorted(glob.glob(os.path.join(ANSYS_TEMP, "*.png")), key=os.path.getmtime)
    out_path = os.path.join(VIS_DIR, filename)
    if pngs:
        shutil.move(pngs[-1], out_path)
        print(f"  [OK] Saved: {out_path}")
    else:
        print(f"  [Warn] Could not capture PNG for {plot_cmd}")


def save_cross_section_schematic():
    """Draw exact cross-section schematic & E(z) grading profiles for Models A, B1, and B2."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Left panel: Side cross-section through plate center (100 mm wide x 5 mm thick, D=20 mm hole)
    ax = axes[0]
    # Left & right halves separated by the 20 mm central cut-out (x = 40 to 60 mm)
    for x0, width in [(0, 40), (60, 40)]:
        # Middle PE-Wax core (-1.5 to +1.5 mm)
        ax.add_patch(Rectangle((x0, -1.5), width, 3.0, facecolor="#f4c27f", edgecolor="black", lw=1.0))
        # Bottom & top faces (-2.5 to -1.5 mm and +1.5 to +2.5 mm) with gradient shading
        for k in range(10):
            frac = k / 10.0
            color_top = plt.cm.Blues(0.25 + 0.65 * frac)
            ax.add_patch(Rectangle((x0, 1.5 + k * 0.1), width, 0.1, facecolor=color_top, edgecolor="none"))
            ax.add_patch(Rectangle((x0, -1.5 - (k + 1) * 0.1), width, 0.1, facecolor=color_top, edgecolor="none"))
        ax.add_patch(Rectangle((x0, 1.5), width, 1.0, facecolor="none", edgecolor="black", lw=1.0))
        ax.add_patch(Rectangle((x0, -2.5), width, 1.0, facecolor="none", edgecolor="black", lw=1.0))

    # Dashed hole indicator
    ax.axvline(40, color="red", ls="--", lw=1.2)
    ax.axvline(60, color="red", ls="--", lw=1.2)
    ax.annotate("Central Hole\nD = 20 mm", xy=(50, 0), ha="center", va="center",
                fontsize=9, fontweight="bold", color="darkred",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="red", alpha=0.9))
    ax.text(20, 2.0, "Top Al / FGM Face (1.0 mm)", ha="center", va="center", fontsize=8.5, color="white", fontweight="bold")
    ax.text(20, 0.0, "Middle Core (3.0 mm)\nPE-Wax (A, B1) or Al2O3 (B2)", ha="center", va="center", fontsize=8.5, fontweight="bold")
    ax.text(20, -2.0, "Bottom Al / FGM Face (1.0 mm)", ha="center", va="center", fontsize=8.5, color="white", fontweight="bold")

    ax.set_xlim(-3, 103)
    ax.set_ylim(-3.2, 3.2)
    ax.set_xlabel("Plate Width x (mm)  [Total Plate: 100 × 100 × 5 mm]")
    ax.set_ylabel("Thickness Coordinate z (mm)")
    ax.set_title("Actual Sandwich Plate Cross-Section (Baseline 60% Core)")
    ax.grid(True, alpha=0.25)

    # Right panel: Exact through-thickness E(z) profiles
    ax2 = axes[1]
    z = np.linspace(-2.5, 2.5, 500)
    E_modelA, E_modelB1, E_modelB2 = [], [], []
    for zv in z:
        if abs(zv) <= 1.5:
            E_modelA.append(0.5)       # 500 MPa = 0.5 GPa
            E_modelB1.append(0.5)
            E_modelB2.append(380.0)
        else:
            v = ((2.5 - abs(zv)) / 1.0) ** 2.0  # n = 2.0 power law
            E_modelA.append(70.0)
            E_modelB1.append(70.0 + (0.5 - 70.0) * v)
            E_modelB2.append(70.0 + (380.0 - 70.0) * v)

    ax2.plot(E_modelA, z, "--", lw=2.2, color="#4c78a8", label="Model A: Homogeneous Al / PE-Wax (Sharp jump)")
    ax2.plot(E_modelB1, z, "-", lw=2.5, color="#54a24b", label="Model B1: Graded Al / PE-Wax (n = 2.0)")
    ax2.plot(E_modelB2, z, "-", lw=2.5, color="#e45756", label="Model B2: Graded Al / Al2O3 (n = 2.0)")
    ax2.axhline(1.5, color="grey", ls=":", lw=1)
    ax2.axhline(-1.5, color="grey", ls=":", lw=1)
    ax2.set_xlabel("Young's Modulus E(z) (GPa)")
    ax2.set_ylabel("Thickness Coordinate z (mm)")
    ax2.set_title("Through-Thickness Stiffness Profile E(z)")
    ax2.legend(fontsize=8.5, loc="center right")
    ax2.grid(True, alpha=0.3)

    plt.suptitle("Actual Sandwich Plate Architecture: Geometry, Cut-Out & Material Grading", fontweight="bold")
    plt.tight_layout()
    out_img = os.path.join(VIS_DIR, "00_sandwich_cross_section_and_Ez.png")
    plt.savefig(out_img, dpi=220)
    plt.close()
    print(f"  [OK] Saved: {out_img}")


if __name__ == "__main__":
    print("1. Drawing engineering cross-section & E(z) schematic...")
    save_cross_section_schematic()

    print("\n2. Launching ANSYS (-smp -m 512 -db 256) to render real 3D sandwich visuals...")
    mapdl = launch_mapdl(
        run_location=ANSYS_TEMP,
        nproc=2,
        additional_switches="-smp -m 512 -db 256",
        start_timeout=90,
        override=True,
        cleanup_on_exit=True,
    )

    try:
        a, b, h = 0.100, 0.100, 0.005     # 100 x 100 x 5 mm
        r_hole = 0.010                     # D = 20 mm central hole

        # --- First capture Model A (3-layer Homogeneous) layer stack diagram ---
        mapdl.clear()
        mapdl.prep7()
        mapdl.et(1, "SHELL281")
        mapdl.mp("EX", 1, E_AL);  mapdl.mp("PRXY", 1, NU_AL);  mapdl.mp("DENS", 1, RHO_AL)
        mapdl.mp("EX", 2, E_WAX); mapdl.mp("PRXY", 2, NU_WAX); mapdl.mp("DENS", 2, RHO_WAX)
        mapdl.sectype(1, "SHELL", "", "MODEL_A_HOMO")
        mapdl.secdata(0.001, 1, 0.0, 3)   # 1 mm Bottom Al
        mapdl.secdata(0.003, 2, 0.0, 5)   # 3 mm PE-Wax Core
        mapdl.secdata(0.001, 1, 0.0, 3)   # 1 mm Top Al
        mapdl.secoffset("MID")
        capture_ansys_png(mapdl, "SECPLOT,1", "01_ANSYS_ModelA_3layer_stack.png", is_3d=False)

        # --- Now build Model B1 (22-sub-layer Graded Al/PE-Wax, n=2.0, SSSS) ---
        mapdl.clear()
        mapdl.prep7()
        mapdl.et(1, "SHELL281")

        t1, t2, t3, t4 = -0.0025, -0.0015, 0.0015, 0.0025
        z_bounds = list(np.linspace(t1, t2, 11)[:-1]) + list(np.linspace(t2, t3, 3)[:-1]) + list(np.linspace(t3, t4, 11))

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

        # Capture ANSYS 22-layer FGM stack diagram
        capture_ansys_png(mapdl, "SECPLOT,1", "02_ANSYS_ModelB1_22sublayer_FGM_stack.png", is_3d=False)

        # Build 100x100 mm plate with 20 mm central hole & mesh
        mapdl.rectng(0.0, a, 0.0, b)
        mapdl.cyl4(a / 2.0, b / 2.0, r_hole)
        mapdl.asba(1, 2)
        mapdl.esize(a / 16.0)
        mapdl.mshape(0, "2D")
        mapdl.mshkey(0)
        mapdl.amesh("ALL")

        # Apply SSSS Boundary Conditions on all 4 edges
        for axis, coord in [("X", 0.0), ("X", a)]:
            mapdl.nsel("S", "LOC", axis, coord - 1e-6, coord + 1e-6)
            mapdl.d("ALL", "UY", 0.0); mapdl.d("ALL", "UZ", 0.0); mapdl.d("ALL", "ROTX", 0.0)
        for axis, coord in [("Y", 0.0), ("Y", b)]:
            mapdl.nsel("S", "LOC", axis, coord - 1e-6, coord + 1e-6)
            mapdl.d("ALL", "UX", 0.0); mapdl.d("ALL", "UZ", 0.0); mapdl.d("ALL", "ROTY", 0.0)
        mapdl.nsel("ALL")

        # Capture 3D Meshed Sandwich Plate with Thickness, Hole & Edge BCs
        capture_ansys_png(mapdl, "EPLOT", "03_ANSYS_3D_mesh_and_BCs.png", is_3d=True, show_bc=True)
        mapdl.finish()

        # 1. Modal Analysis -> Capture 3D Fundamental Mode-1 Vibration Shape
        mapdl.slashsolu()
        mapdl.antype("MODAL")
        mapdl.modopt("LANB", 4, 1.0)
        mapdl.mxpand(4)
        mapdl.solve()
        mapdl.finish()

        mapdl.post1()
        mapdl.set(1, 1)
        mapdl.run("/DSCALE,1,AUTO")
        capture_ansys_png(mapdl, "PLNSOL,U,Z,2", "04_ANSYS_3D_Mode1_vibration.png", is_3d=True)
        mapdl.finish()

        # 2. Static Analysis (500 N uniform top load) -> Capture Deflection & Stress
        net_area = (a * b) - math.pi * (r_hole ** 2)
        mapdl.slashsolu()
        mapdl.antype("STATIC")
        mapdl.sfa("ALL", "", "PRES", 500.0 / net_area)
        mapdl.solve()
        mapdl.finish()

        mapdl.post1()
        mapdl.set(1, 1)
        mapdl.run("/DSCALE,1,AUTO")
        capture_ansys_png(mapdl, "PLNSOL,U,Z,2", "05_ANSYS_3D_static_deflection.png", is_3d=True)

        mapdl.shell("TOP")
        capture_ansys_png(mapdl, "PLNSOL,S,EQV,0", "06_ANSYS_3D_top_vonMises_stress.png", is_3d=True)

        # Save interactive ANSYS database (.db + .rst) so you can inspect it live in Mechanical APDL GUI
        mapdl.save("sandwich_modelB1", "db")
        for ext in [".db", ".rst"]:
            for f in glob.glob(os.path.join(ANSYS_TEMP, f"*{ext}")):
                shutil.copy2(f, os.path.join(VIS_DIR, f"sandwich_modelB1{ext}"))
        print(f"\n  [OK] Interactive ANSYS files saved in: {VIS_DIR}")
    finally:
        mapdl.exit()

    print(f"\nAll visuals ready! Open this folder in File Explorer:\n  {VIS_DIR}")