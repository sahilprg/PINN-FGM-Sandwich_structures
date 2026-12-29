import os
import config as _cfg
import time
import math
import numpy as np
import pandas as pd
from scipy.stats import qmc
from ansys.mapdl.core import launch_mapdl

ANSYS_TEMP = os.path.join(str(_cfg.WORK_DIR), f"run_{int(time.time())}")
RESULTS_DIR = str(_cfg.RESULTS_DIR)
OUT_CSV = os.path.join(RESULTS_DIR, "02_paper_300_dataset.csv")
os.makedirs(ANSYS_TEMP, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# Material constants (Singh, Rai & Gupta 2024, Table 1)
E_M, RHO_M, NU = 70e9, 2707.0, 0.3
E_C, RHO_C     = 380e9, 3800.0
E_0, RHO_0     = 1e9, 1.0

CONFIG_LIST = ["101", "111", "212", "121", "161", "181"]
CONFIG_RATIOS = {
    "101": (1, 0, 1),
    "111": (1, 1, 1),
    "212": (2, 1, 2),
    "121": (1, 2, 1),
    "161": (1, 6, 1),
    "181": (1, 8, 1),
}
BC_LIST = ["SSSS", "SCSC", "CSCS", "CCCC"]


def layer_interfaces(config: str, h: float):
    b, c, t = CONFIG_RATIOS[config]
    total = b + c + t
    t1 = -h / 2.0
    t2 = t1 + (b / total) * h
    t3 = t2 + (c / total) * h
    t4 = h / 2.0
    return t1, t2, t3, t4


def sfgm_properties(z: float, config: str, h: float, n: float, e_por: float, beta: float):
    t1, t2, t3, t4 = layer_interfaces(config, h)
    if z < t2:
        v = ((z - t1) / (t2 - t1)) ** n if n > 0 else 1.0
    elif z <= t3:
        v = 1.0
    else:
        v = ((z - t4) / (t3 - t4)) ** n if n > 0 else 1.0

    por_term = math.log(1.0 + e_por / 2.0) * (1.0 - (2.0 * beta * abs(z)) / h)
    E = (E_C - E_M) * v + E_M - (E_C + E_M) * por_term
    rho = (RHO_C - RHO_M) * v + RHO_M - (RHO_C + RHO_M) * por_term
    return max(E, 1e6), max(rho, 1.0)


def apply_bc(mapdl, bc_type: str, a: float, tol: float = 1e-6):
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
        else:
            if axis == "X":
                mapdl.d("ALL", "UY", 0.0)
                mapdl.d("ALL", "UZ", 0.0)
                mapdl.d("ALL", "ROTX", 0.0)
            else:
                mapdl.d("ALL", "UX", 0.0)
                mapdl.d("ALL", "UZ", 0.0)
                mapdl.d("ALL", "ROTY", 0.0)
    mapdl.nsel("ALL")


def solve_case(mapdl, config, bc, n, e_por, beta, r_ratio, a=1.0, a_over_h=10.0):
    h = a / a_over_h
    mapdl.clear()
    mapdl.prep7()
    mapdl.et(1, "SHELL281")

    t1, t2, t3, t4 = layer_interfaces(config, h)
    z_bounds = []
    if t2 > t1:
        z_bounds.extend(np.linspace(t1, t2, 11)[:-1])  # 10 sub-layers per face
    if t3 > t2:
        z_bounds.extend(np.linspace(t2, t3, 3)[:-1])   # 2 core sub-layers
    if t4 > t3:
        z_bounds.extend(np.linspace(t3, t4, 11))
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

    mapdl.rectng(0.0, a, 0.0, a)
    if r_ratio > 0.0:
        mapdl.cyl4(a / 2.0, a / 2.0, r_ratio * a)
        mapdl.asba(1, 2)

    mapdl.esize(a / 12.0)  # Validated converged 12x12 mesh
    mapdl.mshape(0, "2D")
    mapdl.mshkey(0)
    mapdl.amesh("ALL")

    apply_bc(mapdl, bc, a)
    mapdl.finish()

    mapdl.slashsolu()
    mapdl.antype("MODAL")
    mapdl.modopt("LANB", 4, 1.0)
    mapdl.mxpand(4)
    mapdl.solve()
    mapdl.finish()

    mapdl.post1()
    f1_hz = mapdl.get("f1", "MODE", 1, "FREQ")
    ndfp = (2.0 * math.pi * f1_hz) * (a ** 2 / h) * math.sqrt(RHO_0 / E_0)
    return f1_hz, ndfp


def build_lhs_plan(n_samples=300, seed=42):
    rng = np.random.default_rng(seed)
    sampler = qmc.LatinHypercube(d=3, seed=seed)
    u = sampler.random(n=n_samples)

    # Smooth log coverage of n in [0, 100], porosity e in [0, 0.30], cut-out r/a in [0.0, 0.25]
    n_vals = np.round(10.0 ** (2.0 * u[:, 0]) - 1.0, 3)
    n_vals[u[:, 0] < 0.08] = 0.0  # ensure clean n=0 (pure ceramic) points

    e_vals = np.round(0.30 * u[:, 1], 4)
    e_vals[u[:, 1] < 0.12] = 0.0  # ensure clean non-porous points

    r_vals = np.round(0.05 + 0.20 * u[:, 2], 4)
    r_vals[u[:, 2] < 0.15] = 0.0  # ensure clean intact plate points

    # Balanced categorical choices
    bcs = np.resize(BC_LIST, n_samples)
    cfgs = np.resize(CONFIG_LIST, n_samples)
    betas = np.resize([0.0, 1.0], n_samples)
    rng.shuffle(bcs)
    rng.shuffle(cfgs)
    rng.shuffle(betas)

    rows = []
    for i in range(n_samples):
        rows.append({
            "BC": bcs[i],
            "Config": cfgs[i],
            "VFI_n": float(n_vals[i]),
            "PVF_e": float(e_vals[i]),
            "PDF_beta": float(betas[i]),
            "Cutout_r_over_a": float(r_vals[i]),
        })
    return rows


if __name__ == "__main__":
    plan = build_lhs_plan(n_samples=300, seed=42)
    print("Launching ANSYS (-smp mode) for 300 real SFGM modal runs...")
    mapdl = launch_mapdl(
        run_location=ANSYS_TEMP,
        nproc=2,
        additional_switches="-smp",
        start_timeout=60,
        override=True,
        cleanup_on_exit=True,
    )

    results = []
    t0 = time.time()
    try:
        for i, row in enumerate(plan, start=1):
            try:
                f1, ndfp = solve_case(
                    mapdl,
                    config=row["Config"],
                    bc=row["BC"],
                    n=row["VFI_n"],
                    e_por=row["PVF_e"],
                    beta=row["PDF_beta"],
                    r_ratio=row["Cutout_r_over_a"],
                )
                b, c, t = CONFIG_RATIOS[row["Config"]]
                row["Core_Frac"] = round(c / (b + c + t), 4)
                row["Clamped_Edges"] = row["BC"].count("C")
                row["f1_Hz"] = round(f1, 4)
                row["NDFP"] = round(ndfp, 6)
                results.append(row)
            except Exception as err:
                print(f"  [Skip #{i}] {row} -> {err}")

            if i % 25 == 0 or i == len(plan):
                elapsed = time.time() - t0
                pd.DataFrame(results).to_csv(OUT_CSV, index=False)
                print(f"Completed {i:3d}/{len(plan)} | Saved {len(results)} rows | Elapsed: {elapsed:.1f}s")
    finally:
        mapdl.exit()

    print(f"\nDataset ready: {OUT_CSV}")