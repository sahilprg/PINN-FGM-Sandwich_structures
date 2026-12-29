import os
import config as _cfg
import time
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ansys.mapdl.core import launch_mapdl

ANSYS_TEMP = os.path.join(str(_cfg.WORK_DIR), f"modelC_ver_{int(time.time())}")
RESULTS_DIR = str(_cfg.RESULTS_DIR)
BASE_F24_CSV = os.path.join(RESULTS_DIR, "17_fine24_baseline_comparison.csv")
os.makedirs(ANSYS_TEMP, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# Constituents: Bottom = Pure Aluminium (Y) | Top = Pure Alumina Al2O3 (X)
E_AL, NU_AL, RHO_AL = 70e9, 0.30, 2707.0
E_CER, NU_CER, RHO_CER = 380e9, 0.30, 3800.0
LOAD_N = 500.0

BC_LIST = ["CCCC", "SCSC", "CSCS", "SSSS", "CFCF", "CFFF"]


def asymmetric_fgm_props(z: float, h: float, core_frac: float, n: float):
    """Continuous Type-B Asymmetric FGM: Bottom=Al (V=0), Core graded Al->Al2O3, Top=Al2O3 (V=1)."""
    t_core = h * core_frac
    t2 = -t_core / 2.0
    t3 = +t_core / 2.0

    if z < t2:
        v_cer = 0.0
    elif z > t3:
        v_cer = 1.0
    else:
        if t3 <= t2:
            v_cer = 1.0 if z >= 0.0 else 0.0
        elif n <= 0.0:
            v_cer = 1.0
        else:
            v_cer = ((z - t2) / (t3 - t2)) ** n

    E = E_AL + (E_CER - E_AL) * v_cer
    nu = NU_AL + (NU_CER - NU_AL) * v_cer
    rho = RHO_AL + (RHO_CER - RHO_AL) * v_cer
    return E, nu, rho


def build_layer_bounds(h: float, core_frac: float, n_core_sublayers: int = 20):
    t_core = h * core_frac
    t1, t2, t3, t4 = -h / 2.0, -t_core / 2.0, t_core / 2.0, h / 2.0
    z_bounds = [t1]
    if t2 > t1 + 1e-12:
        z_bounds.append(t2)
    if t3 > t2 + 1e-12:
        z_bounds.extend(np.linspace(t2, t3, n_core_sublayers + 1)[1:])
    if t4 > t3 + 1e-12:
        z_bounds.append(t4)
    return z_bounds


def compute_asymmetric_integrals(h_mm: float, core_frac: float, n: float, n_core_sublayers: int = 20):
    h = h_mm / 1000.0
    z_bounds = build_layer_bounds(h, core_frac, n_core_sublayers)
    A_m, B_m, D_m, m_bar, shear_comp = 0.0, 0.0, 0.0, 0.0, 0.0
    for idx in range(len(z_bounds) - 1):
        zb, zt = z_bounds[idx], z_bounds[idx + 1]
        thick, z_mid = zt - zb, 0.5 * (zb + zt)
        E, nu, rho = asymmetric_fgm_props(z_mid, h, core_frac, n)
        Q = E / (1.0 - nu ** 2)
        G = E / (2.0 * (1.0 + nu))
        A_m += Q * (zt - zb)
        B_m += 0.5 * Q * (zt ** 2 - zb ** 2)
        D_m += (1.0 / 3.0) * Q * (zt ** 3 - zb ** 3)
        m_bar += rho * thick
        shear_comp += thick / G

    z0_m = B_m / A_m
    D_eff = D_m - (B_m ** 2) / A_m
    S_eff = (5.0 / 6.0) * (h ** 2) / shear_comp
    return A_m, B_m, D_m, D_eff, S_eff, m_bar, z0_m


def apply_bc(mapdl, bc_type: str, a: float, b: float, tol: float = 1e-6):
    edges = {"x0": ("X", 0.0), "y0": ("Y", 0.0), "xa": ("X", a), "yb": ("Y", b)}
    bc_map = {
        "SSSS": ("S", "S", "S", "S"),
        "CCCC": ("C", "C", "C", "C"),
        "SCSC": ("S", "C", "S", "C"),
        "CSCS": ("C", "S", "C", "S"),
        "CFCF": ("C", "F", "C", "F"),
        "CFFF": ("C", "F", "F", "F"),
    }
    for edge_key, cond in zip(["x0", "y0", "xa", "yb"], bc_map[bc_type]):
        if cond == "F":
            continue
        axis, coord = edges[edge_key]
        mapdl.nsel("S", "LOC", axis, coord - tol, coord + tol)
        if cond == "C":
            mapdl.d("ALL", "ALL", 0.0)
        elif cond == "S":
            if axis == "X":
                mapdl.d("ALL", "UY", 0.0)
                mapdl.d("ALL", "UZ", 0.0)
                mapdl.d("ALL", "ROTX", 0.0)
            else:
                mapdl.d("ALL", "UX", 0.0)
                mapdl.d("ALL", "UZ", 0.0)
                mapdl.d("ALL", "ROTY", 0.0)
    mapdl.nsel("ALL")


def solve_asymmetric_fine24(
    mapdl, bc="SSSS", n_grad=2.0, a_mm=100.0, b_mm=100.0, h_mm=5.0, core_frac=0.60, d_hole_mm=20.0, load_n=500.0
):
    a, b, h = a_mm / 1000.0, b_mm / 1000.0, h_mm / 1000.0
    r_hole = (d_hole_mm / 1000.0) / 2.0
    z_bounds = build_layer_bounds(h, core_frac, n_core_sublayers=20)

    mapdl.clear()
    mapdl.prep7()
    mapdl.et(1, "SHELL281")

    mapdl.sectype(1, "SHELL", "", "ASYM_FGM")
    for idx in range(len(z_bounds) - 1):
        zb, zt = z_bounds[idx], z_bounds[idx + 1]
        thick, z_mid = zt - zb, 0.5 * (zb + zt)
        E_val, nu_val, rho_val = asymmetric_fgm_props(z_mid, h, core_frac, n_grad)
        mapdl.mp("EX", idx + 1, E_val)
        mapdl.mp("PRXY", idx + 1, nu_val)
        mapdl.mp("DENS", idx + 1, rho_val)
        mapdl.secdata(thick, idx + 1, 0.0, 3)
    mapdl.secoffset("MID")

    mapdl.rectng(0.0, a, 0.0, b)
    if r_hole > 0.0:
        mapdl.cyl4(a / 2.0, b / 2.0, r_hole)
        mapdl.asba(1, 2)
        mapdl.lsel("S", "LOC", "X", a / 2.0 - r_hole - 1e-4, a / 2.0 + r_hole + 1e-4)
        mapdl.lsel("R", "LOC", "Y", b / 2.0 - r_hole - 1e-4, b / 2.0 + r_hole + 1e-4)
        mapdl.lesize("ALL", "", "", 12)  # 48 quadratic hole-rim elements (Fine-24 standard)
        mapdl.lsel("ALL")

    mapdl.esize(min(a, b) / 24.0)
    mapdl.mshape(0, "2D")
    mapdl.mshkey(0)
    mapdl.amesh("ALL")
    apply_bc(mapdl, bc, a, b)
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
    f2 = mapdl.get("f2", "MODE", 2, "FREQ")
    mapdl.finish()

    # 2. Static Analysis (uniform top pressure)
    net_area = (a * b) - (math.pi * r_hole ** 2)
    mapdl.slashsolu()
    mapdl.antype("STATIC")
    mapdl.sfa("ALL", "", "PRES", load_n / net_area)
    mapdl.solve()
    mapdl.finish()

    mapdl.post1()
    mapdl.set(1, 1)

    mapdl.nsort("U", "Z", 0, 1)
    w_max_mm = abs(mapdl.get("wmax", "SORT", "", "MAX")) * 1000.0

    mapdl.shell("TOP")
    mapdl.nsort("S", "EQV")
    s_top = mapdl.get("stop", "SORT", "", "MAX") / 1e6
    mapdl.nsort("EPEL", "EQV")
    e_top = mapdl.get("etop", "SORT", "", "MAX")

    mapdl.shell("BOT")
    mapdl.nsort("S", "EQV")
    s_bot = mapdl.get("sbot", "SORT", "", "MAX") / 1e6
    mapdl.nsort("EPEL", "EQV")
    e_bot = mapdl.get("ebot", "SORT", "", "MAX")

    mapdl.nsel("S", "LOC", "X", -1e-6, 1e-6)
    mapdl.nsel("A", "LOC", "X", a - 1e-6, a + 1e-6)
    mapdl.nsel("A", "LOC", "Y", -1e-6, 1e-6)
    mapdl.nsel("A", "LOC", "Y", b - 1e-6, b + 1e-6)
    mapdl.fsum()
    rfz_n = mapdl.get("rfz", "FSUM", "", "ITEM", "FZ")
    mapdl.nsel("ALL")

    _, B_m, _, D_eff, S_eff, m_bar, z0_m = compute_asymmetric_integrals(h_mm, core_frac, n_grad)

    return {
        "BC": bc,
        "n_grad": n_grad,
        "z0_mm": round(z0_m * 1000.0, 3),
        "D_eff_Nm": round(D_eff, 1),
        "m_bar_kg_m2": round(m_bar, 3),
        "f1_Hz": round(f1, 2),
        "f2_Hz": round(f2, 2),
        "w_max_mm": round(w_max_mm, 5),
        "Top_Al2O3_MPa": round(s_top, 3),
        "Bot_Al_MPa": round(s_bot, 3),
        "Strain_max": f"{max(e_top, e_bot):.3e}",
        "Reaction_FZ_N": round(rfz_n, 2),
    }


def save_asymmetric_profile_plot():
    z_mm = np.linspace(-2.5, 2.5, 500)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    for n_val, col in [(0.5, "#e45756"), (1.0, "#f58518"), (2.0, "#54a24b"), (5.0, "#4c78a8"), (10.0, "#b279a2")]:
        E_gpa = [asymmetric_fgm_props(zv / 1000.0, 0.005, 0.60, n_val)[0] / 1e9 for zv in z_mm]
        axes[0].plot(E_gpa, z_mm, lw=2.2, color=col, label=f"n = {n_val}")
    axes[0].axhline(1.5, color="grey", ls=":", lw=1)
    axes[0].axhline(-1.5, color="grey", ls=":", lw=1)
    axes[0].text(200, 2.0, "Top Face: Pure Al2O3 (380 GPa)", fontsize=8.5, ha="center", fontweight="bold")
    axes[0].text(200, -2.0, "Bottom Face: Pure Al (70 GPa)", fontsize=8.5, ha="center", fontweight="bold")
    axes[0].set_xlabel("Young's Modulus E(z) (GPa)")
    axes[0].set_ylabel("Thickness Coordinate z (mm)")
    axes[0].set_title("Model C Continuous Asymmetric Grading Profile")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(True, alpha=0.3)

    n_grid = np.logspace(-1, 2, 120)
    z0_vals, deff_vals = [], []
    for nv in n_grid:
        _, _, _, deff, _, _, z0m = compute_asymmetric_integrals(5.0, 0.60, nv)
        z0_vals.append(z0m * 1000.0)
        deff_vals.append(deff)

    ax2 = axes[1]
    l1 = ax2.semilogx(n_grid, z0_vals, lw=2.3, color="#e45756", label="Neutral Axis Shift $z_0$ (mm)")
    ax2.set_xlabel("Power-Law Exponent $n$ (log scale)")
    ax2.set_ylabel("Neutral Axis Shift $z_0 = B/A$ (mm)", color="#e45756")
    ax2.tick_params(axis="y", labelcolor="#e45756")
    ax2.grid(True, alpha=0.3)

    ax3 = ax2.twinx()
    l2 = ax3.semilogx(n_grid, deff_vals, lw=2.3, ls="--", color="#4c78a8", label="Reduced Stiffness $D_{eff} = D - B^2/A$")
    ax3.set_ylabel("Reduced Bending Stiffness $D_{eff}$ (N·m)", color="#4c78a8")
    ax3.tick_params(axis="y", labelcolor="#4c78a8")
    ax2.set_title("Shifted Neutral Axis & Reduced Stiffness vs $n$")
    lines = l1 + l2
    ax2.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=8.2)

    plt.suptitle("Model C Asymmetric FGM-Core Physics (h = 5 mm, Core = 60%)", fontweight="bold")
    plt.tight_layout()
    out_img = os.path.join(RESULTS_DIR, "19_modelC_asymmetric_Ez.png")
    plt.savefig(out_img, dpi=200)
    plt.close()
    print(f"Asymmetric grading profile plot saved to: {out_img}")


if __name__ == "__main__":
    save_asymmetric_profile_plot()
    print("\nLaunching ANSYS (-smp -m 512 -db 256) for Model C Asymmetric Fine-24 Verification...")
    mapdl = launch_mapdl(
        run_location=ANSYS_TEMP,
        nproc=2,
        additional_switches="-smp -m 512 -db 256",
        start_timeout=90,
        override=True,
        cleanup_on_exit=True,
    )

    try:
        # Check 1: Power-law sweep on SSSS
        print("\n=== CHECK 1: MODEL C ASYMMETRIC n-SWEEP (SSSS, 100x100x5 mm, Core=60%, D=20 mm, 500 N) ===")
        print(f"{'n':<6} {'z0(mm)':<8} {'D_eff':<8} {'m_bar':<7} {'f1(Hz)':<9} {'w_max(mm)':<11} {'Top_Al2O3':<10} {'Bot_Al':<9} {'React FZ'}")
        print("-" * 88)
        n_rows = []
        for nv in [0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 100.0]:
            r = solve_asymmetric_fine24(mapdl, bc="SSSS", n_grad=nv)
            n_rows.append(r)
            print(
                f"{r['n_grad']:<6.1f} {r['z0_mm']:+<8.3f} {r['D_eff_Nm']:<8.1f} {r['m_bar_kg_m2']:<7.3f} "
                f"{r['f1_Hz']:<9.2f} {r['w_max_mm']:<11.5f} {r['Top_Al2O3_MPa']:<10.3f} {r['Bot_Al_MPa']:<9.3f} {r['Reaction_FZ_N']:+<8.2f}"
            )

        # Check 2: All 6 BCs at n = 2.0 compared against Symmetric Model B2 Fine-24
        sym_b2 = {}
        if os.path.exists(BASE_F24_CSV):
            bdf = pd.read_csv(BASE_F24_CSV)
            sub = bdf[bdf["Model"] == "ModelB2_Graded_Alumina"].set_index("BC")
            sym_b2 = sub.to_dict("index")

        print("\n=== CHECK 2: MODEL C ASYMMETRIC (n=2.0) vs SYMMETRIC MODEL B2 ACROSS ALL 6 BCs ===")
        print(f"{'BC':<5} | {'Asym f1':<9} {'SymB2 f1':<9} | {'Asym w':<9} {'SymB2 w':<9} | {'Top_Al2O3':<10} {'Bot_Al':<8} {'React FZ'}")
        print("-" * 86)
        bc_rows = []
        for bc in BC_LIST:
            r = solve_asymmetric_fine24(mapdl, bc=bc, n_grad=2.0)
            bc_rows.append(r)
            sf1 = f"{sym_b2[bc]['f1_Hz']:.2f}" if bc in sym_b2 else "-"
            sw = f"{sym_b2[bc]['w_max_mm']:.5f}" if bc in sym_b2 else "-"
            print(
                f"{bc:<5} | {r['f1_Hz']:<9.2f} {sf1:<9} | {r['w_max_mm']:<9.5f} {sw:<9} | "
                f"{r['Top_Al2O3_MPa']:<10.3f} {r['Bot_Al_MPa']:<8.3f} {r['Reaction_FZ_N']:+<8.2f}"
            )

        out_csv = os.path.join(RESULTS_DIR, "19_modelC_verification.csv")
        pd.DataFrame(n_rows + bc_rows).to_csv(out_csv, index=False)
        print(f"\nModel C verification saved to: {out_csv}")
    finally:
        mapdl.exit()