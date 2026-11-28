import os
import time
import math
import numpy as np
import pandas as pd
from scipy.stats import qmc
from ansys.mapdl.core import launch_mapdl

RESULTS_DIR = r"D:\PINN_Project\results"
BASE_CSV = os.path.join(RESULTS_DIR, "17_fine24_baseline_comparison.csv")
B1_CSV = os.path.join(RESULTS_DIR, "17_modelB1_fine24_dataset.csv")
B2_CSV = os.path.join(RESULTS_DIR, "17_modelB2_fine24_dataset.csv")
B1_NODAL_DIR = os.path.join(RESULTS_DIR, "modelB1_fine24_nodal")
B2_NODAL_DIR = os.path.join(RESULTS_DIR, "modelB2_fine24_nodal")

for d in [RESULTS_DIR, B1_NODAL_DIR, B2_NODAL_DIR]:
    os.makedirs(d, exist_ok=True)

# Material Constants (SI)
E_AL, NU_AL, RHO_AL = 70e9, 0.30, 2707.0
NU_WAX, RHO_WAX = 0.40, 940.0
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


def mesh_and_solve_fine24(
    mapdl, bc, a_m, b_m, r_hole_m, load_n, n_mesh_div=24, save_nodal_path=None
):
    """Shared Fine-24 geometry, hole-rim seeding (48 elems), Modal + Static solver."""
    mapdl.rectng(0.0, a_m, 0.0, b_m)
    if r_hole_m > 0.0:
        mapdl.cyl4(a_m / 2.0, b_m / 2.0, r_hole_m)
        mapdl.asba(1, 2)
        mapdl.lsel("S", "LOC", "X", a_m / 2.0 - r_hole_m - 1e-4, a_m / 2.0 + r_hole_m + 1e-4)
        mapdl.lsel("R", "LOC", "Y", b_m / 2.0 - r_hole_m - 1e-4, b_m / 2.0 + r_hole_m + 1e-4)
        mapdl.lesize("ALL", "", "", max(8, n_mesh_div // 2))
        mapdl.lsel("ALL")

    mapdl.esize(min(a_m, b_m) / n_mesh_div)
    mapdl.mshape(0, "2D")
    mapdl.mshkey(0)
    mapdl.amesh("ALL")
    apply_bc(mapdl, bc, a_m, b_m)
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
    net_area_m2 = (a_m * b_m) - (math.pi * r_hole_m ** 2)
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
    mapdl.nsel("A", "LOC", "X", a_m - 1e-6, a_m + 1e-6)
    mapdl.nsel("A", "LOC", "Y", -1e-6, 1e-6)
    mapdl.nsel("A", "LOC", "Y", b_m - 1e-6, b_m + 1e-6)
    mapdl.fsum()
    rfz_n = mapdl.get("rfz", "FSUM", "", "ITEM", "FZ")
    mapdl.nsel("ALL")

    return {
        "net_area_mm2": round(net_area_m2 * 1e6, 2),
        "f1_Hz": round(f1, 3),
        "f2_Hz": round(f2, 3),
        "f3_Hz": round(f3, 3),
        "w_max_mm": round(w_max_mm, 6),
        "Stress_MPa": round(max(s_top, s_bot), 4),
        "Strain_max": float(f"{max(e_top, e_bot):.6e}"),
        "Reaction_FZ_N": round(rfz_n, 2),
    }


def solve_homo_baseline(mapdl, bc, a_mm=100.0, b_mm=100.0, h_mm=5.0, core_frac=0.60, d_hole_mm=20.0, e_wax_mpa=500.0, load_n=500.0):
    a, b, h = a_mm / 1000.0, b_mm / 1000.0, h_mm / 1000.0
    t_core = h * core_frac
    t_face = 0.5 * (h - t_core)
    r_hole = (d_hole_mm / 1000.0) / 2.0

    mapdl.clear()
    mapdl.prep7()
    mapdl.et(1, "SHELL281")
    mapdl.mp("EX", 1, E_AL); mapdl.mp("PRXY", 1, NU_AL); mapdl.mp("DENS", 1, RHO_AL)
    mapdl.mp("EX", 2, e_wax_mpa * 1e6); mapdl.mp("PRXY", 2, NU_WAX); mapdl.mp("DENS", 2, RHO_WAX)
    mapdl.sectype(1, "SHELL", "", "HOMO_BASE")
    mapdl.secdata(t_face, 1, 0.0, 3)
    mapdl.secdata(t_core, 2, 0.0, 5)
    mapdl.secdata(t_face, 1, 0.0, 3)
    mapdl.secoffset("MID")

    D_eff = (E_AL / (1.0 - NU_AL ** 2)) * ((h ** 3 - t_core ** 3) / 12.0) + (e_wax_mpa * 1e6 / (1.0 - NU_WAX ** 2)) * ((t_core ** 3) / 12.0)
    m_bar = 2.0 * t_face * RHO_AL + t_core * RHO_WAX
    out = mesh_and_solve_fine24(mapdl, bc, a, b, r_hole, load_n, n_mesh_div=24)
    out.update({"Model": "ModelA_Homo_Wax", "BC": bc, "D_eff_Nm": round(D_eff, 4), "m_bar_kg_m2": round(m_bar, 4)})
    return out


def solve_graded_plate(
    mapdl, material_mode, bc, core_frac, n_grad, a_mm, b_mm, h_mm, d_hole_mm,
    e_wax_mpa=500.0, load_n=500.0, n_face_sublayers=8, save_nodal_path=None
):
    a, b, h = a_mm / 1000.0, b_mm / 1000.0, h_mm / 1000.0
    t_core = h * core_frac
    t1, t2, t3, t4 = -h / 2.0, -t_core / 2.0, t_core / 2.0, h / 2.0
    r_hole = (d_hole_mm / 1000.0) / 2.0

    if material_mode == "WAX":
        E_c, nu_c, rho_c = e_wax_mpa * 1e6, NU_WAX, RHO_WAX
    else:
        E_c, nu_c, rho_c = E_CER, NU_CER, RHO_CER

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

    mapdl.sectype(1, "SHELL", "", f"FGM_{material_mode}")
    D_eff, m_bar, shear_comp = 0.0, 0.0, 0.0
    for idx in range(len(z_bounds) - 1):
        zb, zt = z_bounds[idx], z_bounds[idx + 1]
        thick, z_mid = zt - zb, 0.5 * (zb + zt)
        if n_grad <= 0.0:
            v = 1.0
        elif z_mid < t2 and (t2 > t1):
            v = ((z_mid - t1) / (t2 - t1)) ** n_grad
        elif z_mid <= t3:
            v = 1.0
        else:
            v = ((t4 - z_mid) / (t4 - t3)) ** n_grad

        E_val = E_AL + (E_c - E_AL) * v
        nu_val = NU_AL + (nu_c - NU_AL) * v
        rho_val = RHO_AL + (rho_c - RHO_AL) * v
        mapdl.mp("EX", idx + 1, E_val)
        mapdl.mp("PRXY", idx + 1, nu_val)
        mapdl.mp("DENS", idx + 1, rho_val)
        mapdl.secdata(thick, idx + 1, 0.0, 3)

        G_val = E_val / (2.0 * (1.0 + nu_val))
        D_eff += (E_val / (1.0 - nu_val ** 2)) * ((zt ** 3 - zb ** 3) / 3.0)
        m_bar += rho_val * thick
        shear_comp += thick / G_val
    mapdl.secoffset("MID")

    S_eff = (5.0 / 6.0) * (h ** 2) / shear_comp
    out = mesh_and_solve_fine24(mapdl, bc, a, b, r_hole, load_n, n_mesh_div=24, save_nodal_path=save_nodal_path)
    out.update({
        "Load_N": load_n,
        "D_eff_Nm": round(D_eff, 4),
        "S_eff_Nm": round(S_eff, 2),
        "m_bar_kg_m2": round(m_bar, 4),
    })
    return out


def build_b1_lhs_plan(n_samples=360, seed=202):
    rng = np.random.default_rng(seed)
    u = qmc.LatinHypercube(d=6, seed=seed).random(n=n_samples)
    a_vals = np.round(80.0 + 40.0 * u[:, 0], 2)
    b_vals = np.round(60.0 + 60.0 * u[:, 1], 2)
    h_vals = np.round(3.0 + 7.0 * u[:, 2], 2)
    ec_vals = np.round(250.0 + 750.0 * u[:, 3], 1)
    n_vals = np.round(0.25 * (200.0 ** u[:, 4]), 3)
    n_vals[u[:, 4] > 0.94] = 100.0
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
            "BC": str(bcs[i]), "Config": cfg, "core_frac": round(cf, 4),
            "n_grad": float(n_vals[i]), "a_mm": float(a_vals[i]), "b_mm": float(b_vals[i]),
            "h_mm": float(h_vals[i]), "d_hole_mm": float(d_mm),
            "d_over_min_ab": float(d_ratios[i]), "e_wax_mpa": float(ec_vals[i]),
        })
    return rows


def build_b2_lhs_plan(n_samples=360, seed=303):
    rng = np.random.default_rng(seed)
    u = qmc.LatinHypercube(d=5, seed=seed).random(n=n_samples)
    a_vals = np.round(120.0 + 80.0 * u[:, 0], 2)
    b_vals = np.round(100.0 + 80.0 * u[:, 1], 2)
    h_vals = np.round(4.0 + 8.0 * u[:, 2], 2)
    n_vals = np.round(0.25 * (400.0 ** u[:, 3]), 3)
    n_vals[u[:, 3] < 0.08] = 0.0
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
            "BC": str(bcs[i]), "Config": cfg, "core_frac": round(cf, 4),
            "n_grad": float(n_vals[i]), "a_mm": float(a_vals[i]), "b_mm": float(b_vals[i]),
            "h_mm": float(h_vals[i]), "d_hole_mm": float(d_mm),
            "d_over_min_ab": float(d_ratios[i]),
        })
    return rows


if __name__ == "__main__":
    # =========================================================================
    # SESSION 1: 3-MODEL FINE-24 BASELINE TABLE + MODEL B1 (360 GRADED WAX)
    # =========================================================================
    temp_1 = os.path.join(r"D:\PINN_Project\ansys_temp", f"f24_base_B1_{int(time.time())}")
    os.makedirs(temp_1, exist_ok=True)
    print("Launching ANSYS Session 1 (-smp -m 512 -db 256) for Fine-24 Baselines + Model B1...")
    mapdl = launch_mapdl(
        run_location=temp_1,
        nproc=2,
        additional_switches="-smp -m 512 -db 256",
        start_timeout=90,
        override=True,
        cleanup_on_exit=True,
    )

    try:
        # 1. Apples-to-apples 6-BC comparison across A, B1, B2 on exact Fine-24 mesh
        print("\n=== STEP 1: FINE-24 3-MODEL BASELINE (100x100x5 mm, Core=60%, D=20 mm, n=2.0, 500 N) ===")
        base_rows = []
        for bc in BC_LIST:
            base_rows.append(solve_homo_baseline(mapdl, bc))
            r_b1 = solve_graded_plate(mapdl, "WAX", bc, 0.60, 2.0, 100.0, 100.0, 5.0, 20.0, 500.0, 500.0)
            r_b1.update({"Model": "ModelB1_Graded_Wax", "BC": bc})
            base_rows.append(r_b1)
            r_b2 = solve_graded_plate(mapdl, "CER", bc, 0.60, 2.0, 100.0, 100.0, 5.0, 20.0, 500.0, 500.0)
            r_b2.update({"Model": "ModelB2_Graded_Alumina", "BC": bc})
            base_rows.append(r_b2)

        bdf = pd.DataFrame(base_rows)
        bdf.to_csv(BASE_CSV, index=False)
        print(bdf[["Model", "BC", "f1_Hz", "w_max_mm", "Stress_MPa", "Reaction_FZ_N"]].to_string(index=False))
        print(f"Fine-24 baseline comparison saved to: {BASE_CSV}")

        # 2. Model B1: 360 Real Fine-24 Graded Al/PE-Wax Plates
        print("\n=== STEP 2: MODEL B1 FINE-24 DATASET (360 GRADED Al/PE-WAX PLATES, 500 N) ===")
        plan_b1 = build_b1_lhs_plan(n_samples=360, seed=202)
        res_b1 = []
        saved_b1_bcs = set()
        t0 = time.time()
        for i, row in enumerate(plan_b1, start=1):
            nodal_file = None
            if row["BC"] not in saved_b1_bcs and 0.15 <= row["d_over_min_ab"] <= 0.30 and 0.5 <= row["n_grad"] <= 5.0:
                nodal_file = os.path.join(B1_NODAL_DIR, f"nodal_f24_B1_{row['BC']}_n{row['n_grad']:.1f}_D{int(row['d_hole_mm'])}mm.csv")
                saved_b1_bcs.add(row["BC"])
            try:
                out = solve_graded_plate(
                    mapdl, "WAX", row["BC"], row["core_frac"], row["n_grad"],
                    row["a_mm"], row["b_mm"], row["h_mm"], row["d_hole_mm"],
                    e_wax_mpa=row["e_wax_mpa"], load_n=500.0, save_nodal_path=nodal_file
                )
                row.update(out)
                res_b1.append(row)
            except Exception as err:
                print(f"  [Skip B1 #{i}] {row['BC']} {row['Config']} -> {err}")

            if i % 20 == 0 or i == len(plan_b1):
                pd.DataFrame(res_b1).to_csv(B1_CSV, index=False)
                print(f"[B1] Completed {i:3d}/{len(plan_b1)} | Saved {len(res_b1)} rows | Elapsed: {time.time()-t0:.1f}s")
    finally:
        mapdl.exit()

    print(f"Model B1 Fine-24 saved to: {B1_CSV}\n")

    # =========================================================================
    # SESSION 2: MODEL B2 (360 GRADED Al/Al2O3 ALUMINA PANELS, 1000 N)
    # =========================================================================
    temp_2 = os.path.join(r"D:\PINN_Project\ansys_temp", f"f24_B2_{int(time.time())}")
    os.makedirs(temp_2, exist_ok=True)
    print("Launching ANSYS Session 2 (-smp -m 512 -db 256) for Model B2 Fine-24 (Al/Al2O3)...")
    mapdl2 = launch_mapdl(
        run_location=temp_2,
        nproc=2,
        additional_switches="-smp -m 512 -db 256",
        start_timeout=90,
        override=True,
        cleanup_on_exit=True,
    )

    try:
        print("\n=== STEP 3: MODEL B2 FINE-24 DATASET (360 GRADED Al/Al2O3 PANELS, 1000 N) ===")
        plan_b2 = build_b2_lhs_plan(n_samples=360, seed=303)
        res_b2 = []
        saved_b2_bcs = set()
        t1 = time.time()
        for i, row in enumerate(plan_b2, start=1):
            nodal_file = None
            if row["BC"] not in saved_b2_bcs and 0.15 <= row["d_over_min_ab"] <= 0.30 and 0.5 <= row["n_grad"] <= 5.0:
                nodal_file = os.path.join(B2_NODAL_DIR, f"nodal_f24_B2_{row['BC']}_n{row['n_grad']:.1f}_D{int(row['d_hole_mm'])}mm.csv")
                saved_b2_bcs.add(row["BC"])
            try:
                out = solve_graded_plate(
                    mapdl2, "CER", row["BC"], row["core_frac"], row["n_grad"],
                    row["a_mm"], row["b_mm"], row["h_mm"], row["d_hole_mm"],
                    load_n=1000.0, save_nodal_path=nodal_file
                )
                row.update(out)
                res_b2.append(row)
            except Exception as err:
                print(f"  [Skip B2 #{i}] {row['BC']} {row['Config']} -> {err}")

            if i % 20 == 0 or i == len(plan_b2):
                pd.DataFrame(res_b2).to_csv(B2_CSV, index=False)
                print(f"[B2] Completed {i:3d}/{len(plan_b2)} | Saved {len(res_b2)} rows | Elapsed: {time.time()-t1:.1f}s")
    finally:
        mapdl2.exit()

    print(f"\nALL FINE-24 DATASETS COMPLETE!")
    print(f"  Baselines : {BASE_CSV}")
    print(f"  Model A   : {os.path.join(RESULTS_DIR, '15_modelA_fine24_dataset.csv')} (already done)")
    print(f"  Model B1  : {B1_CSV}")
    print(f"  Model B2  : {B2_CSV}")