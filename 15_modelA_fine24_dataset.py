import os
import config as _cfg
import time
import math
import numpy as np
import pandas as pd
from scipy.stats import qmc
from ansys.mapdl.core import launch_mapdl

ANSYS_TEMP = os.path.join(str(_cfg.WORK_DIR), f"modelA_f24_{int(time.time())}")
RESULTS_DIR = str(_cfg.RESULTS_DIR)
NODAL_DIR = os.path.join(RESULTS_DIR, "modelA_fine24_nodal")
OUT_CSV = os.path.join(RESULTS_DIR, "15_modelA_fine24_dataset.csv")
os.makedirs(ANSYS_TEMP, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(NODAL_DIR, exist_ok=True)

# Isotropic Material Properties: Aluminium Faces + Polyethylene-Wax Core
E_FACE, NU_FACE, RHO_FACE = 70e9, 0.30, 2707.0
NU_CORE, RHO_CORE = 0.40, 940.0
LOAD_N = 500.0

BC_LIST = ["CCCC", "SCSC", "CSCS", "SSSS", "CFCF", "CFFF"]


def analytical_sandwich_physics(h_m: float, core_frac: float, e_core_pa: float):
    t_core = h_m * core_frac
    t_face = 0.5 * (h_m - t_core)
    I_core = (t_core ** 3) / 12.0
    I_faces = (h_m ** 3 - t_core ** 3) / 12.0
    D_eff = (E_FACE / (1.0 - NU_FACE ** 2)) * I_faces + (e_core_pa / (1.0 - NU_CORE ** 2)) * I_core
    m_bar = (2.0 * t_face * RHO_FACE) + (t_core * RHO_CORE)
    return D_eff, m_bar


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


def solve_case(mapdl, bc, a_mm, b_mm, h_mm, core_frac, d_hole_mm, e_core_mpa, n_mesh_div=24, save_nodal_path=None):
    a = a_mm / 1000.0
    b = b_mm / 1000.0
    h = h_mm / 1000.0
    t_core = h * core_frac
    t_face = 0.5 * (h - t_core)
    r_hole = (d_hole_mm / 1000.0) / 2.0

    mapdl.clear()
    mapdl.prep7()
    mapdl.et(1, "SHELL281")

    mapdl.mp("EX", 1, E_FACE)
    mapdl.mp("PRXY", 1, NU_FACE)
    mapdl.mp("DENS", 1, RHO_FACE)

    mapdl.mp("EX", 2, e_core_mpa * 1e6)
    mapdl.mp("PRXY", 2, NU_CORE)
    mapdl.mp("DENS", 2, RHO_CORE)

    mapdl.sectype(1, "SHELL", "", "HOMO_SANDWICH")
    mapdl.secdata(t_face, 1, 0.0, 3)
    mapdl.secdata(t_core, 2, 0.0, 5)
    mapdl.secdata(t_face, 1, 0.0, 3)
    mapdl.secoffset("MID")

    mapdl.rectng(0.0, a, 0.0, b)
    if r_hole > 0.0:
        mapdl.cyl4(a / 2.0, b / 2.0, r_hole)
        mapdl.asba(1, 2)
        # Explicit hole-rim seeding: 12 elements per arc -> 48 quadratic elements around cut-out
        mapdl.lsel("S", "LOC", "X", a / 2.0 - r_hole - 1e-4, a / 2.0 + r_hole + 1e-4)
        mapdl.lsel("R", "LOC", "Y", b / 2.0 - r_hole - 1e-4, b / 2.0 + r_hole + 1e-4)
        mapdl.lesize("ALL", "", "", max(8, n_mesh_div // 2))
        mapdl.lsel("ALL")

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

    mode1_uz = None
    if save_nodal_path is not None:
        mapdl.set(1, 1)
        mode1_uz = mapdl.post_processing.nodal_displacement("Z").copy()
    mapdl.finish()

    # 2. Static Analysis (500 N uniform top load)
    net_area_m2 = (a * b) - (math.pi * r_hole ** 2)
    pressure_pa = LOAD_N / net_area_m2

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

    if save_nodal_path is not None:
        coords = mapdl.mesh.nodes
        uz_static_mm = mapdl.post_processing.nodal_displacement("Z") * 1000.0
        mapdl.shell("TOP")
        seqv_top_mpa = mapdl.post_processing.nodal_eqv_stress() / 1e6
        pd.DataFrame({
            "x_mm": np.round(coords[:, 0] * 1000.0, 4),
            "y_mm": np.round(coords[:, 1] * 1000.0, 4),
            "w_static_mm": np.round(uz_static_mm, 6),
            "stress_top_MPa": np.round(seqv_top_mpa, 4),
            "mode1_phi": np.round(mode1_uz, 6),
        }).to_csv(save_nodal_path, index=False)

    mapdl.nsel("S", "LOC", "X", -1e-6, 1e-6)
    mapdl.nsel("A", "LOC", "X", a - 1e-6, a + 1e-6)
    mapdl.nsel("A", "LOC", "Y", -1e-6, 1e-6)
    mapdl.nsel("A", "LOC", "Y", b - 1e-6, b + 1e-6)
    mapdl.fsum()
    rfz_n = mapdl.get("rfz", "FSUM", "", "ITEM", "FZ")
    mapdl.nsel("ALL")

    D_eff, m_bar = analytical_sandwich_physics(h, core_frac, e_core_mpa * 1e6)

    return {
        "D_eff_Nm": round(D_eff, 4),
        "m_bar_kg_m2": round(m_bar, 4),
        "net_area_mm2": round(net_area_m2 * 1e6, 2),
        "f1_Hz": round(f1, 3),
        "f2_Hz": round(f2, 3),
        "f3_Hz": round(f3, 3),
        "w_max_mm": round(w_max_mm, 6),
        "Stress_MPa": round(max(s_top, s_bot), 4),
        "Strain_max": float(f"{max(e_top, e_bot):.6e}"),
        "Reaction_FZ_N": round(rfz_n, 2),
    }


def build_lhs_plan(n_samples=360, seed=101):
    rng = np.random.default_rng(seed)
    sampler = qmc.LatinHypercube(d=5, seed=seed)
    u = sampler.random(n=n_samples)

    a_vals = np.round(80.0 + 40.0 * u[:, 0], 2)
    b_vals = np.round(60.0 + 60.0 * u[:, 1], 2)
    h_vals = np.round(3.0 + 7.0 * u[:, 2], 2)
    cf_vals = np.round(0.40 + 0.40 * u[:, 3], 3)
    ec_vals = np.round(250.0 + 750.0 * u[:, 4], 1)

    u_hole = qmc.LatinHypercube(d=1, seed=seed + 1).random(n=n_samples)[:, 0]
    d_ratios = np.round(0.06 + 0.44 * u_hole, 3)
    d_ratios[u_hole < 0.12] = 0.0

    bcs = np.resize(BC_LIST, n_samples)
    rng.shuffle(bcs)

    rows = []
    for i in range(n_samples):
        d_mm = round(d_ratios[i] * min(a_vals[i], b_vals[i]), 2)
        t_core_mm = round(h_vals[i] * cf_vals[i], 3)
        t_face_mm = round(0.5 * (h_vals[i] - t_core_mm), 3)
        rows.append({
            "BC": bcs[i],
            "a_mm": float(a_vals[i]),
            "b_mm": float(b_vals[i]),
            "h_mm": float(h_vals[i]),
            "core_frac": float(cf_vals[i]),
            "t_face_mm": float(t_face_mm),
            "t_core_mm": float(t_core_mm),
            "d_hole_mm": float(d_mm),
            "d_over_min_ab": float(d_ratios[i]),
            "e_core_mpa": float(ec_vals[i]),
        })
    return rows


if __name__ == "__main__":
    # 360 balanced plates (60 per BC) @ ~5.5s each (~33 min). Change to 600 if desired.
    plan = build_lhs_plan(n_samples=360, seed=101)
    print("Launching ANSYS (-smp -m 512 -db 256) for Model A Fine-24 (48 Hole-Rim Elems)...")
    mapdl = launch_mapdl(
        run_location=ANSYS_TEMP,
        nproc=2,
        additional_switches="-smp -m 512 -db 256",
        start_timeout=90,
        override=True,
        cleanup_on_exit=True,
    )

    results = []
    saved_nodal_bcs = set()
    t0 = time.time()
    try:
        for i, row in enumerate(plan, start=1):
            nodal_file = None
            if row["BC"] not in saved_nodal_bcs and 0.15 <= row["d_over_min_ab"] <= 0.30:
                nodal_file = os.path.join(NODAL_DIR, f"nodal_f24_{row['BC']}_D{int(row['d_hole_mm'])}mm.csv")
                saved_nodal_bcs.add(row["BC"])

            try:
                out = solve_case(
                    mapdl,
                    bc=row["BC"],
                    a_mm=row["a_mm"],
                    b_mm=row["b_mm"],
                    h_mm=row["h_mm"],
                    core_frac=row["core_frac"],
                    d_hole_mm=row["d_hole_mm"],
                    e_core_mpa=row["e_core_mpa"],
                    n_mesh_div=24,
                    save_nodal_path=nodal_file,
                )
                row.update(out)
                results.append(row)
            except Exception as err:
                print(f"  [Skip #{i}] {row['BC']} D={row['d_hole_mm']} -> {err}")

            if i % 20 == 0 or i == len(plan):
                elapsed = time.time() - t0
                pd.DataFrame(results).to_csv(OUT_CSV, index=False)
                print(f"Completed {i:3d}/{len(plan)} | Saved {len(results)} rows | Elapsed: {elapsed:.1f}s")
    finally:
        mapdl.exit()

    print(f"\nModel A Fine-24 dataset saved to: {OUT_CSV}")
    print(f"Fine-24 spatial nodal CSVs saved in: {NODAL_DIR}")