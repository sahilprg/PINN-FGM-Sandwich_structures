import os
import config as _cfg
import math
import numpy as np
import pandas as pd

# Keep ANSYS scratch files and saved CSV outputs on D: drive
ANSYS_TEMP = str(_cfg.WORK_DIR)
RESULTS_DIR = str(_cfg.RESULTS_DIR)
os.makedirs(ANSYS_TEMP, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

from ansys.mapdl.core import launch_mapdl

# --- Material constants from Singh, Rai & Gupta (2024), Table 1 ---
E_M, RHO_M, NU = 70e9, 2707.0, 0.3    # Aluminium (Al)
E_C, RHO_C     = 380e9, 3800.0        # Alumina (Al2O3)

# Reference scaling used for Non-Dimensional Frequency Parameter (NDFP)
E_0, RHO_0 = 1e9, 1.0

# Layer thickness ratios: (bottom FGM, ceramic core, top FGM)
CONFIG_RATIOS = {
    "101": (1, 0, 1),
    "111": (1, 1, 1),
    "212": (2, 1, 2),
    "121": (1, 2, 1),
    "161": (1, 6, 1),
    "181": (1, 8, 1),
}


def layer_interfaces(config: str, h: float):
    b, c, t = CONFIG_RATIOS[config]
    total = b + c + t
    t1 = -h / 2.0
    t2 = t1 + (b / total) * h
    t3 = t2 + (c / total) * h
    t4 = h / 2.0
    return t1, t2, t3, t4


def sfgm_properties(z: float, config: str, h: float, n: float, e_por: float = 0.0, beta: float = 0.0):
    t1, t2, t3, t4 = layer_interfaces(config, h)
    if z < t2:
        v = ((z - t1) / (t2 - t1)) ** n if n > 0 else 1.0
    elif z <= t3:
        v = 1.0
    else:
        v = ((z - t4) / (t3 - t4)) ** n if n > 0 else 1.0

    # Porosity model: Eqs. (3) and (4)
    por_term = math.log(1.0 + e_por / 2.0) * (1.0 - (2.0 * beta * abs(z)) / h)
    E = (E_C - E_M) * v + E_M - (E_C + E_M) * por_term
    rho = (RHO_C - RHO_M) * v + RHO_M - (RHO_C + RHO_M) * por_term
    return max(E, 1e6), max(rho, 1.0)


def apply_bc(mapdl, bc_type: str, a: float, tol: float = 1e-6):
    """Apply exact SHELL281 edge BCs (no Weak Springs required)."""
    edges = {"x0": ("X", 0.0), "y0": ("Y", 0.0), "xa": ("X", a), "ya": ("Y", a)}
    bc_map = {
        "SSSS": ("S", "S", "S", "S"),
        "CCCC": ("C", "C", "C", "C"),
        "SCSC": ("S", "C", "S", "C"),
        "CSCS": ("C", "S", "C", "S"),
    }
    for edge_key, cond in zip(["x0", "y0", "xa", "ya"], bc_map[bc_type]):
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


def run_sfgm_modal(
    mapdl,
    config: str = "111",
    n: float = 0.5,
    bc: str = "CCCC",
    a: float = 1.0,
    a_over_h: float = 10.0,
    r_ratio: float = 0.0,       # cut-out radius / plate side (r/a)
    e_por: float = 0.0,
    beta: float = 0.0,
    n_face_sublayers: int = 12,
    n_mesh_div: int = 16,
):
    h = a / a_over_h
    mapdl.clear()
    mapdl.prep7()
    mapdl.et(1, "SHELL281")

    t1, t2, t3, t4 = layer_interfaces(config, h)
    z_bounds = []
    if t2 > t1:
        z_bounds.extend(np.linspace(t1, t2, n_face_sublayers + 1)[:-1])
    if t3 > t2:
        z_bounds.extend(np.linspace(t2, t3, 3)[:-1])
    if t4 > t3:
        z_bounds.extend(np.linspace(t3, t4, n_face_sublayers + 1))
    else:
        z_bounds.append(t4)

    mapdl.sectype(1, "SHELL", "", "SFGM")
    for idx in range(len(z_bounds) - 1):
        z_bot, z_top = z_bounds[idx], z_bounds[idx + 1]
        thick = z_top - z_bot
        z_mid = 0.5 * (z_bot + z_top)
        mat_id = idx + 1
        E_val, rho_val = sfgm_properties(z_mid, config, h, n, e_por, beta)
        mapdl.mp("EX", mat_id, E_val)
        mapdl.mp("PRXY", mat_id, NU)
        mapdl.mp("DENS", mat_id, rho_val)
        mapdl.secdata(thick, mat_id, 0.0, 3)
    mapdl.secoffset("MID")

    # Geometry: square plate with optional central circular hole
    mapdl.rectng(0.0, a, 0.0, a)
    if r_ratio > 0.0:
        mapdl.cyl4(a / 2.0, a / 2.0, r_ratio * a)
        mapdl.asba(1, 2)

    # Free quad mesh (works cleanly with or without a hole)
    mapdl.esize(a / n_mesh_div)
    mapdl.mshape(0, "2D")
    mapdl.mshkey(0)
    mapdl.amesh("ALL")

    apply_bc(mapdl, bc, a)
    mapdl.finish()

    mapdl.slashsolu()
    mapdl.antype("MODAL")
    mapdl.modopt("LANB", 6, 1.0)
    mapdl.mxpand(6)
    mapdl.solve()
    mapdl.finish()

    mapdl.post1()
    f1_hz = mapdl.get("f1", "MODE", 1, "FREQ")
    omega_nf = 2.0 * math.pi * f1_hz
    ndfp = omega_nf * (a ** 2 / h) * math.sqrt(RHO_0 / E_0)
    return f1_hz, ndfp


if __name__ == "__main__":
    print("Launching ANSYS Mechanical APDL on D: drive (takes ~20-30 sec)...")
    mapdl = launch_mapdl(
    run_location=ANSYS_TEMP,
    nproc=2,
    additional_switches="-smp",
    start_timeout=60,
    override=True,
    cleanup_on_exit=True,
)
    try:
        # 1. Mesh convergence study (Fig. 4 setup: 111, CCCC, a/h=10, n=0.5)
        print("\n=== 1. MESH CONVERGENCE CHECK (111, CCCC, n=0.5) ===")
        conv_rows = []
        for div in [8, 12, 16, 20]:
            f1, ndfp = run_sfgm_modal(mapdl, config="111", n=0.5, bc="CCCC", n_mesh_div=div)
            conv_rows.append({"Mesh": f"{div}x{div}", "f1_Hz": round(f1, 2), "ANSYS_NDFP": round(ndfp, 4)})
            print(f"Mesh {div:2d}x{div:<2d} -> f1 = {f1:8.2f} Hz | NDFP = {ndfp:.4f}")
        pd.DataFrame(conv_rows).to_csv(os.path.join(RESULTS_DIR, "01_mesh_convergence.csv"), index=False)

        # 2. Paper benchmark validation (Fig. 4 & Table 3 intact plates)
        print("\n=== 2. BENCHMARK VALIDATION vs PAPER ===")
        benchmarks = [
            ("111", "CCCC", 0.5,   2.5700, "Fig. 4 (Nguyen et al. 2015)"),
            ("111", "CCCC", 5.0,   1.8000, "Fig. 4 (Nguyen et al. 2015)"),
            ("101", "CCCC", 0.0,   3.1564, "Table 3"),
            ("101", "CCCC", 10.0,  1.7201, "Table 3"),
            ("101", "CCCC", 100.0, 1.6204, "Table 3"),
            ("111", "CCCC", 10.0,  2.0235, "Table 3"),
            ("161", "CCCC", 10.0,  2.7014, "Table 3"),
            ("181", "CCCC", 10.0,  2.8095, "Table 3"),
            ("111", "SSSS", 0.0,   1.6305, "Table 3 (paper SSSS)"),
        ]

        val_rows = []
        print(f"{'Cfg':<5} {'BC':<5} {'n':<6} {'f1 (Hz)':<10} {'ANSYS':<9} {'Target':<9} {'Err (%)':<8} Source")
        print("-" * 82)
        for cfg, bc, n_val, target, note in benchmarks:
            f1, ndfp = run_sfgm_modal(mapdl, config=cfg, n=n_val, bc=bc, n_mesh_div=16)
            err = 100.0 * (ndfp - target) / target
            print(f"{cfg:<5} {bc:<5} {n_val:<6.1f} {f1:<10.2f} {ndfp:<9.4f} {target:<9.4f} {err:+7.2f}%  {note}")
            val_rows.append({
                "Config": cfg, "BC": bc, "n": n_val,
                "f1_Hz": round(f1, 2), "ANSYS_NDFP": round(ndfp, 4),
                "Target_NDFP": target, "Error_pct": round(err, 2), "Source": note,
            })
        pd.DataFrame(val_rows).to_csv(os.path.join(RESULTS_DIR, "02_paper_validation.csv"), index=False)

        # 3. Trend sanity check: cut-out size, boundary conditions, and porosity
        print("\n=== 3. TREND SANITY CHECK (Cut-out, BCs, Porosity) ===")
        trend_cases = [
            ("Cut-out r/a=0.0", "111", "SSSS", 1.0, 0.0,  0.0, 0.0),
            ("Cut-out r/a=0.1", "111", "SSSS", 1.0, 0.1,  0.0, 0.0),
            ("Cut-out r/a=0.2", "111", "SSSS", 1.0, 0.2,  0.0, 0.0),
            ("BC SSSS (r/a=0.1)", "111", "SSSS", 1.0, 0.1, 0.2, 0.0),
            ("BC SCSC (r/a=0.1)", "111", "SCSC", 1.0, 0.1, 0.2, 0.0),
            ("BC CCCC (r/a=0.1)", "111", "CCCC", 1.0, 0.1, 0.2, 0.0),
            ("Even porosity (e=0.2, beta=0)",   "111", "SSSS", 1.0, 0.1, 0.2, 0.0),
            ("Uneven porosity (e=0.2, beta=1)", "111", "SSSS", 1.0, 0.1, 0.2, 1.0),
        ]
        for label, cfg, bc, n_val, r_rat, e_p, b_p in trend_cases:
            f1, ndfp = run_sfgm_modal(
                mapdl, config=cfg, n=n_val, bc=bc, r_ratio=r_rat, e_por=e_p, beta=b_p, n_mesh_div=16
            )
            print(f"{label:<35} -> f1 = {f1:8.2f} Hz | NDFP = {ndfp:.4f}")

        print(f"\nDone! CSV files saved in: {RESULTS_DIR}")
    finally:
        mapdl.exit()