import os
import config as _cfg
import time
import math
import numpy as np
import pandas as pd
from scipy.stats import qmc
from ansys.mapdl.core import launch_mapdl

# Unique scratch folder on D: drive
ANSYS_TEMP = os.path.join(str(_cfg.WORK_DIR), f"modelB2_alu_{int(time.time())}")
RESULTS_DIR = str(_cfg.RESULTS_DIR)
NODAL_DIR = os.path.join(RESULTS_DIR, "modelB2_nodal_fields")
VER_CSV = os.path.join(RESULTS_DIR, "10_modelB2_verification.csv")
OUT_CSV = os.path.join(RESULTS_DIR, "10_modelB2_360_dataset.csv")
os.makedirs(ANSYS_TEMP, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(NODAL_DIR, exist_ok=True)

# Constituent Properties: Aluminium outer skins -> Alumina (Al2O3) Ceramic Core
E_AL, NU_AL, RHO_AL = 70e9, 0.30, 2707.0
E_CER, NU_CER, RHO_CER = 380e9, 0.30, 3800.0

BC_LIST = ["CCCC", "SCSC", "CSCS", "SSSS", "CFCF", "CFFF"]
CONFIG_LIST = ["101", "212", "111", "121", "161", "181"]
CONFIG_CORE_FRAC = {
    "101": 0.0 / 2.0,
    "212": 1.0 / 5.0,
    "111": 1.0 / 3.0,
    "121": 2.0 / 4.0,
    "161": 6.0 / 8.0,
    "181": 8.0 / 10.0,
}


def fgm_alumina_properties(z: float, h: float, core_frac: float, n: float):
    """Power-law graded properties from pure Al at z=±h/2 to pure Al2O3 in core."""
    t_core = h * core_frac
    t1, t2, t3, t4 = -h / 2.0, -t_core / 2.0, t_core / 2.0, h / 2.0

    if n <= 0.0:
        v_cer = 1.0
    elif z < t2 and (t2 > t1):
        v_cer = ((z - t1) / (t2 - t1)) ** n
    elif z <= t3:
        v_cer = 1.0
    elif t4 > t3:
        v_cer = ((t4 - z) / (t4 - t3)) ** n
    else:
        v_cer = 1.0

    E = E_AL + (E_CER - E_AL) * v_cer
    nu = NU_AL + (NU_CER - NU_AL) * v_cer
    rho = RHO_AL + (RHO_CER - RHO_AL) * v_cer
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


def solve_alumina_case(
    mapdl, bc, core_frac, n_grad, a_mm, b_mm, h_mm, d_hole_mm, load_n=1000.0,
    n_face_sublayers=8, n_mesh_div=12, save_nodal_path=None
):
    a = a_mm / 1000.0
    b = b_mm / 1000.0
    h = h_mm / 1000.0
    t_core = h * core_frac
    t1, t2, t3, t4 = -h / 2.0, -t_core / 2.0, t_core / 2.0, h / 2.0
    r_hole = (d_hole_mm / 1000.0) / 2.0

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

    mapdl.sectype(1, "SHELL", "", "FGM_ALUMINA")
    D_eff, m_bar, shear_comp = 0.0, 0.0, 0.0
    for idx in range(len(z_bounds) - 1):
        zb, zt = z_bounds[idx], z_bounds[idx + 1]
        thick = zt - zb
        z_mid = 0.5 * (zb + zt)
        mat_id = idx + 1
        E_val, nu_val, rho_val = fgm_alumina_properties(z_mid, h, core_frac, n_grad)
        mapdl.mp("EX", mat_id, E_val)
        mapdl.mp("PRXY", mat_id, nu_val)
        mapdl.mp("DENS", mat_id, rho_val)
        mapdl.secdata(thick, mat_id, 0.0, 3)

        G_val = E_val / (2.0 * (1.0 + nu_val))
        D_eff += (E_val / (1.0 - nu_val ** 2)) * ((zt ** 3 - zb ** 3) / 3.0)
        m_bar += rho_val * thick
        shear_comp += thick / G_val
    mapdl.secoffset("MID")

    S_eff = (5.0 / 6.0) * (h ** 2) / shear_comp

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

    mode1_uz = None
    if save_nodal_path is not None:
        mapdl.set(1, 1)
        mode1_uz = mapdl.post_processing.nodal_displacement("Z").copy()
    mapdl.finish()

    # 2. Static Analysis
    net_area_m2 = (a * b) - (math.pi * r_hole ** 2)
    pressure_pa = load_n / net_area_m2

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
        "Load_N": load_n,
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


def build_lhs_plan(n_samples=360, seed=303):
    rng = np.random.default_rng(seed)
    sampler = qmc.LatinHypercube(d=5, seed=seed)
    u = sampler.random(n=n_samples)

    # Larger structural panel dimensions (distinct from Model A & Model B1)
    a_vals = np.round(120.0 + 80.0 * u[:, 0], 2)      # 120 to 200 mm
    b_vals = np.round(100.0 + 80.0 * u[:, 1], 2)      # 100 to 180 mm
    h_vals = np.round(4.0 + 8.0 * u[:, 2], 2)         # 4 to 12 mm

    # Grading exponent n in [0.0, 100.0] (with ~8% pure ceramic n=0 points)
    n_vals = np.round(0.25 * (400.0 ** u[:, 3]), 3)
    n_vals[u[:, 3] < 0.08] = 0.0

    # Cut-out ratio D / min(a, b) up to 0.50 (+ ~12% intact D=0 plates)
    d_ratios = np.round(0.06 + 0.44 * u[:, 4], 3)
    d_ratios[u[:, 4] < 0.12] = 0.0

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
        })
    return rows


if __name__ == "__main__":
    print("Launching ANSYS (-smp -m 512 -db 256) for Model B2 (Graded Al / Al2O3 Alumina)...")
    mapdl = launch_mapdl(
        run_location=ANSYS_TEMP,
        nproc=2,
        additional_switches="-smp -m 512 -db 256",
        start_timeout=90,
        override=True,
        cleanup_on_exit=True,
    )

    try:
        # 1. Apples-to-Apples Cross-Material Baseline (matches Model A & B1: 100x100x5 mm, D=20 mm, Core=60%, n=2.0, 500 N)
        print("\n=== STEP 1: APPLES-TO-APPLES CHECK vs MODEL A & B1 (100x100x5 mm, Core=60%, n=2.0, D=20 mm, 500 N) ===")
        print(f"{'BC':<6} {'f1 (Hz)':<10} {'f2 (Hz)':<10} {'w_max (mm)':<12} {'Stress (MPa)':<13} {'React FZ (N)'}")
        print("-" * 68)
        ver_rows = []
        for bc in BC_LIST:
            r = solve_alumina_case(
                mapdl, bc=bc, core_frac=0.60, n_grad=2.0,
                a_mm=100.0, b_mm=100.0, h_mm=5.0, d_hole_mm=20.0, load_n=500.0, n_mesh_div=14
            )
            r["BC"] = bc
            ver_rows.append(r)
            print(f"{bc:<6} {r['f1_Hz']:<10.2f} {r['f2_Hz']:<10.2f} {r['w_max_mm']:<12.5f} {r['Stress_MPa']:<13.3f} {r['Reaction_FZ_N']:<+10.2f}")
        pd.DataFrame(ver_rows).to_csv(VER_CSV, index=False)
        print(f"Baseline table saved to: {VER_CSV}")

        # 2. Generate 360-Sample Larger-Panel Al/Al2O3 Dataset (120-200 mm x 100-180 mm x 4-12 mm, Load = 1000 N)
        print("\n=== STEP 2: GENERATING 360 REAL MODEL B2 GRADED Al/Al2O3 RUNS (Load = 1000 N) ===")
        plan = build_lhs_plan(n_samples=360, seed=303)
        results = []
        saved_nodal_bcs = set()
        t0 = time.time()

        for i, row in enumerate(plan, start=1):
            nodal_file = None
            if row["BC"] not in saved_nodal_bcs and 0.15 <= row["d_over_min_ab"] <= 0.30 and 0.5 <= row["n_grad"] <= 5.0:
                nodal_file = os.path.join(
                    NODAL_DIR, f"nodal_B2_{row['BC']}_n{row['n_grad']:.1f}_D{int(row['d_hole_mm'])}mm.csv"
                )
                saved_nodal_bcs.add(row["BC"])

            try:
                out = solve_alumina_case(
                    mapdl,
                    bc=row["BC"],
                    core_frac=row["core_frac"],
                    n_grad=row["n_grad"],
                    a_mm=row["a_mm"],
                    b_mm=row["b_mm"],
                    h_mm=row["h_mm"],
                    d_hole_mm=row["d_hole_mm"],
                    load_n=1000.0,
                    save_nodal_path=nodal_file,
                )
                row.update(out)
                results.append(row)
            except Exception as err:
                print(f"  [Skip #{i}] {row['BC']} {row['Config']} -> {err}")

            if i % 30 == 0 or i == len(plan):
                elapsed = time.time() - t0
                pd.DataFrame(results).to_csv(OUT_CSV, index=False)
                print(f"Completed {i:3d}/{len(plan)} | Saved {len(results)} rows | Elapsed: {elapsed:.1f}s")
    finally:
        mapdl.exit()

    print(f"\nModel B2 360-sample dataset saved to: {OUT_CSV}")
    print(f"Real Alumina nodal CSVs saved in: {NODAL_DIR}")