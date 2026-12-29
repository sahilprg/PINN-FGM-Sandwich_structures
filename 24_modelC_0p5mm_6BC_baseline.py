import os
import config as _cfg
import time
import math
import numpy as np
import pandas as pd
from ansys.mapdl.core import launch_mapdl

ANSYS_TEMP = os.path.join(str(_cfg.WORK_DIR), f"modelC_0p5_6bc_{int(time.time())}")
RESULTS_DIR = str(_cfg.RESULTS_DIR)
OUT_CSV = os.path.join(RESULTS_DIR, "24_modelC_0p5mm_6BC_baseline.csv")
FINE24_CSV = os.path.join(RESULTS_DIR, "19_modelC_verification.csv")
os.makedirs(ANSYS_TEMP, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# Model C Asymmetric Baseline: 100 x 100 x 5 mm, Core = 60% (3 mm), Faces = 1 mm each, D = 20 mm, n = 2.0
E_AL, NU_AL, RHO_AL = 70e9, 0.30, 2707.0
E_CER, NU_CER, RHO_CER = 380e9, 0.30, 3800.0
A, B, H = 0.100, 0.100, 0.005
CORE_FRAC = 0.60
N_GRAD = 2.0
R_HOLE = 0.010
ELEM_SIZE_M = 0.0005  # 0.5 mm uniform mesh
LOAD_N = 500.0

BC_LIST = ["CCCC", "SCSC", "CSCS", "SSSS", "CFCF", "CFFF"]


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
    mapdl.nsel("ALL")
    mapdl.ddele("ALL", "ALL")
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


if __name__ == "__main__":
    print("Launching ANSYS (-smp -m 2048 -db 1024) for Model C 0.5 mm 6-BC Baseline...")
    mapdl = launch_mapdl(
        run_location=ANSYS_TEMP,
        nproc=2,
        additional_switches="-smp -m 2048 -db 1024",
        start_timeout=90,
        override=True,
        cleanup_on_exit=True,
    )

    rows = []
    t_total = time.perf_counter()
    try:
        # Build geometry, 22-layer asymmetric section, and 0.5 mm mesh ONCE
        mapdl.clear()
        mapdl.prep7()
        mapdl.et(1, "SHELL281")

        t_core = H * CORE_FRAC
        t1, t2, t3, t4 = -H / 2.0, -t_core / 2.0, t_core / 2.0, H / 2.0
        z_bounds = [t1, t2] + list(np.linspace(t2, t3, 21)[1:]) + [t4]

        mapdl.sectype(1, "SHELL", "", "MODEL_C_0P5MM")
        for idx in range(len(z_bounds) - 1):
            zb, zt = z_bounds[idx], z_bounds[idx + 1]
            thick, z_mid = zt - zb, 0.5 * (zb + zt)
            if z_mid < t2:
                v = 0.0
            elif z_mid > t3:
                v = 1.0
            else:
                v = ((z_mid - t2) / (t3 - t2)) ** N_GRAD
            mapdl.mp("EX", idx + 1, E_AL + (E_CER - E_AL) * v)
            mapdl.mp("PRXY", idx + 1, NU_AL)
            mapdl.mp("DENS", idx + 1, RHO_AL + (RHO_CER - RHO_AL) * v)
            mapdl.secdata(thick, idx + 1, 0.0, 3)
        mapdl.secoffset("MID")

        mapdl.rectng(0.0, A, 0.0, B)
        mapdl.cyl4(A / 2.0, B / 2.0, R_HOLE)
        mapdl.asba(1, 2)

        mapdl.lsel("S", "LOC", "X", A / 2.0 - R_HOLE - 1e-4, A / 2.0 + R_HOLE + 1e-4)
        mapdl.lsel("R", "LOC", "Y", B / 2.0 - R_HOLE - 1e-4, B / 2.0 + R_HOLE + 1e-4)
        mapdl.lesize("ALL", "", "", 32)  # 128 elements around 20 mm hole (~0.49 mm)
        mapdl.lsel("ALL")

        mapdl.esize(ELEM_SIZE_M)
        mapdl.mshape(0, "2D")
        mapdl.mshkey(0)
        mapdl.amesh("ALL")

        n_elem = int(mapdl.get("ne", "ELEM", 0, "COUNT"))
        n_node = int(mapdl.get("nn", "NODE", 0, "COUNT"))
        mapdl.finish()
        print(f"Mesh locked once: {n_elem:,} SHELL281 elements | {n_node:,} nodes\n")

        net_area = (A * B) - math.pi * (R_HOLE ** 2)
        pressure_pa = LOAD_N / net_area

        for i, bc in enumerate(BC_LIST, start=1):
            t_bc = time.perf_counter()
            print(f"[{i}/6] Solving BC = {bc} on 0.5 mm mesh...")

            # Reset edge constraints and surface pressure cleanly
            mapdl.prep7()
            mapdl.sfadele("ALL", "", "PRES")
            apply_bc(mapdl, bc, A, B)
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

            # 2. Static Analysis (500 N uniform top load)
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
            mapdl.nsel("A", "LOC", "X", A - 1e-6, A + 1e-6)
            mapdl.nsel("A", "LOC", "Y", -1e-6, 1e-6)
            mapdl.nsel("A", "LOC", "Y", B - 1e-6, B + 1e-6)
            mapdl.fsum()
            rfz = mapdl.get("rfz", "FSUM", "", "ITEM", "FZ")
            mapdl.nsel("ALL")
            mapdl.finish()

            dt_bc = time.perf_counter() - t_bc
            row = {
                "BC": bc,
                "Elements": n_elem,
                "Nodes": n_node,
                "f1_Hz": round(f1, 2),
                "f2_Hz": round(f2, 2),
                "f3_Hz": round(f3, 2),
                "w_max_mm": round(w_max_mm, 5),
                "Top_Al2O3_MPa": round(s_top, 3),
                "Bot_Al_MPa": round(s_bot, 3),
                "Stress_Ratio": round(s_top / s_bot, 3),
                "Strain_max": float(f"{max(e_top, e_bot):.4e}"),
                "Reaction_FZ_N": round(rfz, 2),
                "Solve_s": round(dt_bc, 1),
            }
            rows.append(row)
            pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
            print(
                f"      Done in {dt_bc:.1f}s | f1={f1:.2f} Hz | w={w_max_mm:.5f} mm | "
                f"Top={s_top:.3f} MPa | Bot={s_bot:.3f} MPa | FZ={rfz:.2f} N"
            )
    finally:
        mapdl.exit()

    df_0p5 = pd.DataFrame(rows)
    print(f"\n=== MODEL C ASYMMETRIC 0.5 mm 6-BC BASELINE COMPLETE ({(time.perf_counter()-t_total)/60:.1f} min) ===")
    print(df_0p5[["BC", "f1_Hz", "w_max_mm", "Top_Al2O3_MPa", "Bot_Al_MPa", "Reaction_FZ_N", "Solve_s"]].to_string(index=False))

    # Compare directly against Fine-24 6-BC baseline
    if os.path.exists(FINE24_CSV):
        f24 = pd.read_csv(FINE24_CSV)
        f24_6bc = f24.tail(6).set_index("BC")
        print("\n=== FINE-24 vs 0.5 mm ULTRA-FINE ACCURACY AUDIT (ALL 6 BCs) ===")
        print(f"{'BC':<5} | {'f1 Diff%':<9} {'w Diff%':<9} {'Top_s Diff%':<12} {'Bot_s Diff%':<12}")
        print("-" * 54)
        for _, r in df_0p5.iterrows():
            bc = r["BC"]
            if bc in f24_6bc.index:
                ref = f24_6bc.loc[bc]
                df1 = 100.0 * (ref["f1_Hz"] - r["f1_Hz"]) / r["f1_Hz"]
                dw = 100.0 * (ref["w_max_mm"] - r["w_max_mm"]) / r["w_max_mm"]
                dst = 100.0 * (ref["Top_Al2O3_MPa"] - r["Top_Al2O3_MPa"]) / r["Top_Al2O3_MPa"]
                dsb = 100.0 * (ref["Bot_Al_MPa"] - r["Bot_Al_MPa"]) / r["Bot_Al_MPa"]
                print(f"{bc:<5} | {df1:+8.3f}% {dw:+8.3f}% {dst:+11.3f}% {dsb:+11.3f}%")

    print(f"\nSaved to: {OUT_CSV}")