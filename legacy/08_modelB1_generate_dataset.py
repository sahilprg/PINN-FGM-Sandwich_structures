import os
import config as _cfg
import time
import math
import numpy as np
import pandas as pd
from scipy.stats import qmc
from ansys.mapdl.core import launch_mapdl

# Unique scratch folder on D: drive
ANSYS_TEMP = os.path.join(str(_cfg.WORK_DIR), f"modelB1_600_{int(time.time())}")
RESULTS_DIR = str(_cfg.RESULTS_DIR)
NODAL_DIR = os.path.join(RESULTS_DIR, "modelB1_nodal_fields")
OUT_CSV = os.path.join(RESULTS_DIR, "08_modelB1_600_dataset.csv")
os.makedirs(ANSYS_TEMP, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(NODAL_DIR, exist_ok=True)

# Constituents: Aluminium outer faces -> PE-Wax core
E_AL, NU_AL, RHO_AL = 70e9, 0.30, 2707.0
NU_WAX, RHO_WAX = 0.40, 940.0
LOAD_N = 500.0

BC_LIST = ["CCCC", "SCSC", "CSCS", "SSSS", "CFCF", "CFFF"]
CONFIG_LIST = ["101", "212", "111", "121", "161", "181"]
CONFIG_CORE_FRAC = {
    "101": 0.0 / 2.0,   # 0.000
    "212": 1.0 / 5.0,   # 0.200
    "111": 1.0 / 3.0,   # 0.333
    "121": 2.0 / 4.0,   # 0.500
    "161": 6.0 / 8.0,   # 0.750
    "181": 8.0 / 10.0,  # 0.800
}


def fgm_layer_properties(z: float, h: float, core_frac: float, n: float, e_wax_pa: float):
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


def solve_graded_case(
    mapdl, bc, config, n_grad, a_mm, b_mm, h_mm, d_hole_mm, e_wax_mpa,
    n_face_sublayers=8, n_mesh_div=12, save_nodal_path=None
):
    a = a_mm / 1000.0
    b = b_mm / 1000.0
    h = h_mm / 1000.0
    core_frac = CONFIG_CORE_FRAC[config]
    t_core = h * core_frac
    t1, t2, t3, t4 = -h / 2.0, -t_core / 2.0, t_core / 2.0, h / 2.0
    r_hole = (d_hole_mm / 1000.0) / 2.0
    e_wax_pa = e_wax_mpa * 1e6

    mapdl.clear()
    mapdl.prep7()
    mapdl.et(1, "SHELL281")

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
    shear_compliance = 0.0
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

        G_val = E_val / (2.0 * (1.0 + nu_val))
        D_eff += (E_val / (1.0 - nu_val ** 2)) * ((zt ** 3 - zb ** 3) / 3.0)
        m_bar += rho_val * thick
        shear_compliance += thick / G_val
    mapdl.secoffset("MID")

    # Unified Mindlin shear stiffness S_eff (N/m): works seamlessly from config 101 to 181
    S_eff = (5.0 / 6.0) * (h ** 2) / shear_compliance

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

    # 1. Modal Analysis (Free Vibration)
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

    return {
        "D_eff_Nm": round(D_eff, 4),
        "S_eff_Nm": round(S_eff, 2),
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


def build_lhs_plan(n_samples=600, seed=202):
    rng = np.random.default_rng(seed)
    sampler = qmc.LatinHypercube(d=6, seed=seed)
    u = sampler.random(n=n_samples)

    a_vals = np.round(80.0 + 40.0 * u[:, 0], 2)       # 80 to 120 mm
    b_vals = np.round(60.0 + 60.0 * u[:, 1], 2)       # 60 to 120 mm
    h_vals = np.round(3.0 + 7.0 * u[:, 2], 2)         # 3 to 10 mm
    ec_vals = np.round(250.0 + 750.0 * u[:, 3], 1)    # 250 to 1000 MPa wax modulus

    # Log-uniform grading index n in [0.25, 50.0] (+ ~6% near-homogeneous n=100)
    n_vals = np.round(0.25 * (200.0 ** u[:, 4]), 3)
    n_vals[u[:, 4] > 0.94] = 100.0

    # Hole ratio D / min(a, b) in [0.06, 0.50] (+ ~12% intact D=0 plates)
    d_ratios = np.round(0.06 + 0.44 * u[:, 5], 3)
    d_ratios[u[:, 5] < 0.12] = 0.0

    bcs = np.resize(BC_LIST, n_samples)
    cfgs = np.resize(CONFIG_LIST, n_samples)
    rng.shuffle(bcs)
    rng.shuffle(cfgs)

    rows = []
    for i in range(n_samples):
        cfg = str(cfgs[i])
        cf = CONFIG_CORE_FRAC[cfg]
        d_mm = round(d_ratios[i] * min(a_vals[i], b_vals[i]), 2)
        rows.append({
            "BC": str(bcs[i]),
            "Config": cfg,
            "core_frac": round(cf, 4),
            "n_grad": float(n_vals[i]),
            "a_mm": float(a_vals[i]),
            "b_mm": float(b_vals[i]),
            "h_mm": float(h_vals[i]),
            "d_hole_mm": float(d_mm),
            "d_over_min_ab": float(d_ratios[i]),
            "e_wax_mpa": float(ec_vals[i]),
        })
    return rows


if __name__ == "__main__":
    plan = build_lhs_plan(n_samples=600, seed=202)
    print("Launching ANSYS (-smp -m 512 -db 256) for 600 real Model B1 Graded Al/PE-Wax runs...")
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
            if (
                row["BC"] not in saved_nodal_bcs
                and 0.15 <= row["d_over_min_ab"] <= 0.30
                and 0.5 <= row["n_grad"] <= 5.0
            ):
                nodal_file = os.path.join(
                    NODAL_DIR, f"nodal_B1_{row['BC']}_n{row['n_grad']:.1f}_D{int(row['d_hole_mm'])}mm.csv"
                )
                saved_nodal_bcs.add(row["BC"])

            try:
                out = solve_graded_case(
                    mapdl,
                    bc=row["BC"],
                    config=row["Config"],
                    n_grad=row["n_grad"],
                    a_mm=row["a_mm"],
                    b_mm=row["b_mm"],
                    h_mm=row["h_mm"],
                    d_hole_mm=row["d_hole_mm"],
                    e_wax_mpa=row["e_wax_mpa"],
                    save_nodal_path=nodal_file,
                )
                row.update(out)
                results.append(row)
            except Exception as err:
                print(f"  [Skip #{i}] {row['BC']} {row['Config']} n={row['n_grad']} -> {err}")

            if i % 25 == 0 or i == len(plan):
                elapsed = time.time() - t0
                pd.DataFrame(results).to_csv(OUT_CSV, index=False)
                print(f"Completed {i:3d}/{len(plan)} | Saved {len(results)} rows | Elapsed: {elapsed:.1f}s")
    finally:
        mapdl.exit()

    print(f"\nModel B1 600-sample graded dataset saved to: {OUT_CSV}")
    print(f"Real graded spatial nodal CSVs saved in: {NODAL_DIR}")