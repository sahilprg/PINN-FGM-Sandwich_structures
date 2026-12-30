import os
import config as _cfg
import time
import math
import numpy as np
import pandas as pd
from ansys.mapdl.core import launch_mapdl

# Unique scratch folder on D: drive
ANSYS_TEMP = os.path.join(str(_cfg.WORK_DIR), f"modelB_ver_{int(time.time())}")
RESULTS_DIR = str(_cfg.RESULTS_DIR)
os.makedirs(ANSYS_TEMP, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# Constituent Properties: Aluminium (outer) -> PE-Wax (core)
E_AL, NU_AL, RHO_AL = 70e9, 0.30, 2707.0
NU_WAX, RHO_WAX = 0.40, 940.0
LOAD_N = 500.0

BC_LIST = ["CCCC", "SCSC", "CSCS", "SSSS", "CFCF", "CFFF"]


def fgm_layer_properties(z: float, h: float, core_frac: float, n: float, e_wax_pa: float):
    """Power-law graded properties from pure Al at z=±h/2 to pure PE-Wax in core."""
    t_core = h * core_frac
    t1 = -h / 2.0
    t2 = -t_core / 2.0
    t3 = +t_core / 2.0
    t4 = +h / 2.0

    if n <= 0.0:
        v_wax = 1.0
    elif z < t2 and (t2 > t1):
        v_wax = ((z - t1) / (t2 - t1)) ** n
    elif z <= t3:
        v_wax = 1.0
    elif t4 > t3:
        v_wax = ((t4 - z) / (t4 - t3)) ** n
    else:
        v_wax = 1.0

    E = E_AL + (e_wax_pa - E_AL) * v_wax
    nu = NU_AL + (NU_WAX - NU_AL) * v_wax
    rho = RHO_AL + (RHO_WAX - RHO_AL) * v_wax
    return E, nu, rho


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


def solve_graded_sandwich(
    mapdl,
    bc: str = "SSSS",
    n_grad: float = 2.0,
    a_mm: float = 100.0,
    b_mm: float = 100.0,
    h_mm: float = 5.0,
    core_frac: float = 0.60,
    d_hole_mm: float = 20.0,
    e_wax_mpa: float = 500.0,
    n_face_sublayers: int = 10,
    n_mesh_div: int = 14,
):
    a = a_mm / 1000.0
    b = b_mm / 1000.0
    h = h_mm / 1000.0
    t_core = h * core_frac
    t1, t2, t3, t4 = -h / 2.0, -t_core / 2.0, t_core / 2.0, h / 2.0
    r_hole = (d_hole_mm / 1000.0) / 2.0
    e_wax_pa = e_wax_mpa * 1e6

    mapdl.clear()
    mapdl.prep7()
    mapdl.et(1, "SHELL281")

    # Build discrete through-thickness sub-layer stack
    z_bounds = []
    if t2 > t1:
        z_bounds.extend(np.linspace(t1, t2, n_face_sublayers + 1)[:-1])
    if t3 > t2:
        z_bounds.extend(np.linspace(t2, t3, 3)[:-1])
    if t4 > t3:
        z_bounds.extend(np.linspace(t3, t4, n_face_sublayers + 1))
    else:
        z_bounds.append(t4)

    mapdl.sectype(1, "SHELL", "", "FGM_WAX")
    D_eff = 0.0
    m_bar = 0.0
    for idx in range(len(z_bounds) - 1):
        zb, zt = z_bounds[idx], z_bounds[idx + 1]
        thick = zt - zb
        z_mid = 0.5 * (zb + zt)
        mat_id = idx + 1
        E_val, nu_val, rho_val = fgm_layer_properties(z_mid, h, core_frac, n_grad, e_wax_pa)
        mapdl.mp("EX", mat_id, E_val)
        mapdl.mp("PRXY", mat_id, nu_val)
        mapdl.mp("DENS", mat_id, rho_val)
        mapdl.secdata(thick, mat_id, 0.0, 3)

        # Exact integrated bending stiffness D_eff and areal mass m_bar
        D_eff += (E_val / (1.0 - nu_val ** 2)) * ((zt ** 3 - zb ** 3) / 3.0)
        m_bar += rho_val * thick
    mapdl.secoffset("MID")

    mapdl.rectng(0.0, a, 0.0, b)
    if r_hole > 0.0:
        mapdl.cyl4(a / 2.0, b / 2.0, r_hole)
        mapdl.asba(1, 2)

    mapdl.esize(min(a, b) / n_mesh_div)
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
    f3 = mapdl.get("f3", "MODE", 3, "FREQ")
    mapdl.finish()

    # 2. Static Analysis (500 N top-face uniform pressure)
    net_area = (a * b) - (math.pi * r_hole ** 2)
    pressure_pa = LOAD_N / net_area

    mapdl.slashsolu()
    mapdl.antype("STATIC")
    mapdl.sfa("ALL", "", "PRES", pressure_pa)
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

    return {
        "BC": bc,
        "n_grad": n_grad,
        "D_eff_Nm": round(D_eff, 2),
        "m_bar_kg_m2": round(m_bar, 3),
        "f1_Hz": round(f1, 2),
        "f2_Hz": round(f2, 2),
        "w_max_mm": round(w_max_mm, 5),
        "Stress_MPa": round(max(s_top, s_bot), 3),
        "Strain_max": f"{max(e_top, e_bot):.3e}",
        "Reaction_FZ_N": round(rfz_n, 2),
    }


if __name__ == "__main__":
    print("Launching ANSYS (-smp -m 512 -db 256) for Model B1 Power-Law FGM Verification...")
    mapdl = launch_mapdl(
        run_location=ANSYS_TEMP,
        nproc=2,
        additional_switches="-smp -m 512 -db 256",
        start_timeout=90,
        override=True,
        cleanup_on_exit=True,
    )

    try:
        # Check 1: Power-law exponent sweep (SSSS) — must converge to Model A (1865.48 Hz, 0.07001 mm) as n -> 100
        print("\n=== CHECK 1: POWER-LAW CONVERGENCE vs MODEL A (SSSS, 100x100x5 mm, D=20 mm, Core=60%) ===")
        print(f"{'n':<6} {'D_eff (N*m)':<12} {'m_bar':<8} {'f1 (Hz)':<10} {'w_max (mm)':<12} {'Stress (MPa)':<13} {'React FZ (N)'}")
        print("-" * 78)
        n_rows = []
        for n_val in [0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 100.0]:
            r = solve_graded_sandwich(mapdl, bc="SSSS", n_grad=n_val)
            n_rows.append(r)
            print(
                f"{r['n_grad']:<6.1f} {r['D_eff_Nm']:<12.2f} {r['m_bar_kg_m2']:<8.3f} "
                f"{r['f1_Hz']:<10.2f} {r['w_max_mm']:<12.5f} {r['Stress_MPa']:<13.3f} {r['Reaction_FZ_N']:<+10.2f}"
            )
        print("  -> Reference Homogeneous Model A (SSSS): f1 = 1865.48 Hz | w_max = 0.07001 mm | Stress = 13.309 MPa")

        # Check 2: All 6 Boundary Conditions at n = 2.0
        print("\n=== CHECK 2: ALL 6 BOUNDARY CONDITIONS FOR GRADED MODEL B1 (n = 2.0) ===")
        print(f"{'BC':<6} {'f1 (Hz)':<10} {'f2 (Hz)':<10} {'w_max (mm)':<12} {'Stress (MPa)':<13} {'Strain':<11} {'React FZ (N)'}")
        print("-" * 80)
        bc_rows = []
        for bc in BC_LIST:
            r = solve_graded_sandwich(mapdl, bc=bc, n_grad=2.0)
            bc_rows.append(r)
            print(
                f"{r['BC']:<6} {r['f1_Hz']:<10.2f} {r['f2_Hz']:<10.2f} "
                f"{r['w_max_mm']:<12.5f} {r['Stress_MPa']:<13.3f} {r['Strain_max']:<11} {r['Reaction_FZ_N']:<+10.2f}"
            )

        out_csv = os.path.join(RESULTS_DIR, "07_modelB_verification.csv")
        pd.DataFrame(n_rows + bc_rows).to_csv(out_csv, index=False)
        print(f"\nVerification results saved to: {out_csv}")
    finally:
        mapdl.exit()