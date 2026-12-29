import os
import config as _cfg
import math
import time
import numpy as np
import pandas as pd
from scipy.stats import qmc
from ansys.mapdl.core import launch_mapdl

BASE_DIR = str(_cfg.BASE_DIR)
WORK_DIR = os.path.join(BASE_DIR, "ansys_temp", f"modelC_fine24_buck_{int(time.time())}")
OUT_CSV = os.path.join(BASE_DIR, "results", "modelC_fine24_buckling_dataset.csv")
AUDIT_CSV = os.path.join(BASE_DIR, "results", "modelC_fine24_vs_0p5mm_buckling_audit.csv")
os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)

# Material constants (Model C: Al bottom, 20-layer graded core, Al2O3 top)
E_AL, NU_AL, RHO_AL = 70e9, 0.30, 2707.0
E_CER, NU_CER, RHO_CER = 380e9, 0.30, 3800.0
N_REF = 1000.0  # Consistent compressive edge load (N/m)

CONFIG_CF = {
    "101": 0.00,
    "212": 0.20,
    "111": 1.0 / 3.0,
    "121": 0.50,
    "161": 0.75,
    "181": 0.80,
}


def solve_modelC_modal_and_buckling(mapdl, a: float, b: float, h: float, cf: float, n: float, D_hole: float, bc: str):
    mapdl.clear()
    mapdl.prep7()
    mapdl.et(1, "SHELL281")

    # Build exact 22-layer asymmetric Model C stack (or 2-layer bilayer when cf == 0)
    t1 = -h / 2.0
    t2 = -cf * h / 2.0
    t3 = +cf * h / 2.0
    t4 = +h / 2.0

    layers = []
    if t2 > t1 + 1e-9:
        layers.append((t2 - t1, E_AL, RHO_AL))
    if cf > 1e-6:
        zs = np.linspace(t2, t3, 21)
        for i in range(20):
            zm = 0.5 * (zs[i] + zs[i + 1])
            vc = ((zm - t2) / (t3 - t2)) ** n if n > 0 else 1.0
            Ei = E_AL + (E_CER - E_AL) * vc
            rhoi = RHO_AL + (RHO_CER - RHO_AL) * vc
            layers.append((zs[i + 1] - zs[i], Ei, rhoi))
    if t4 > t3 + 1e-9:
        layers.append((t4 - t3, E_CER, RHO_CER))

    mapdl.sectype(1, "SHELL", "", "MODELC")
    for idx, (thick, Ei, rhoi) in enumerate(layers, start=1):
        mapdl.mp("EX", idx, Ei)
        mapdl.mp("PRXY", idx, NU_AL)
        mapdl.mp("DENS", idx, rhoi)
        mapdl.secdata(thick, idx, 0.0, 3)
    mapdl.secoffset("MID")

    # Geometry: a x b plate with optional central circular cut-out D_hole
    mapdl.rectng(0.0, a, 0.0, b)
    if D_hole > 1e-6:
        mapdl.cyl4(a / 2.0, b / 2.0, D_hole / 2.0)
        mapdl.asba(1, 2)

    # Fine-24 mesh: esize = min(a,b)/24 + 48 quadratic elements around hole rim
    tol = min(a, b) * 1e-4
    mapdl.esize(min(a, b) / 24.0)
    if D_hole > 1e-6:
        mapdl.lsel("ALL")
        mapdl.lsel("U", "LOC", "X", -tol, tol)
        mapdl.lsel("U", "LOC", "X", a - tol, a + tol)
        mapdl.lsel("U", "LOC", "Y", -tol, tol)
        mapdl.lsel("U", "LOC", "Y", b - tol, b + tol)
        mapdl.lesize("ALL", "", "", 12)
        mapdl.lsel("ALL")

    mapdl.mshape(0, "2D")
    mapdl.mshkey(0)
    mapdl.amesh("ALL")

    # ------------------------------------------------------------------
    # Pass 1: Standard SSSS / CCCC Free Vibration (f1_Hz)
    # ------------------------------------------------------------------
    if bc == "CCCC":
        mapdl.nsel("S", "LOC", "X", -tol, tol)
        mapdl.nsel("A", "LOC", "X", a - tol, a + tol)
        mapdl.nsel("A", "LOC", "Y", -tol, tol)
        mapdl.nsel("A", "LOC", "Y", b - tol, b + tol)
        mapdl.d("ALL", "ALL", 0.0)
    else:  # SSSS
        mapdl.nsel("S", "LOC", "X", -tol, tol)
        mapdl.nsel("A", "LOC", "X", a - tol, a + tol)
        for dof in ("UY", "UZ", "ROTX"):
            mapdl.d("ALL", dof, 0.0)
        mapdl.nsel("S", "LOC", "Y", -tol, tol)
        mapdl.nsel("A", "LOC", "Y", b - tol, b + tol)
        for dof in ("UX", "UZ", "ROTY"):
            mapdl.d("ALL", dof, 0.0)
    mapdl.nsel("ALL")
    mapdl.finish()

    mapdl.slashsolu()
    mapdl.antype("MODAL")
    mapdl.modopt("LANB", 3, 1.0)
    mapdl.mxpand(3, "", "", "NO")
    mapdl.solve()
    mapdl.finish()

    mapdl.post1()
    f1_hz = float(mapdl.get("F1HZ", "MODE", 1, "FREQ"))

    # ------------------------------------------------------------------
    # Pass 2: Prestressed Uniaxial Linear Buckling (N_ref = 1000 N/m at x = a)
    # ------------------------------------------------------------------
    mapdl.prep7()
    mapdl.lsclear("ALL")
    mapdl.ddele("ALL", "ALL")
    mapdl.fdele("ALL", "ALL")
    mapdl.sfdele("ALL", "ALL")
    mapdl.sfadele("ALL", "ALL")
    mapdl.sfldele("ALL", "ALL")
    mapdl.sfedele("ALL", "ALL", "ALL")

    if bc == "SSSS":
        # x = 0: UX=0, UZ=0, ROTX=0
        mapdl.nsel("S", "LOC", "X", -tol, tol)
        for dof in ("UX", "UZ", "ROTX"):
            mapdl.d("ALL", dof, 0.0)
        # x = a: UZ=0, ROTX=0 (UX free for compression)
        mapdl.nsel("S", "LOC", "X", a - tol, a + tol)
        for dof in ("UZ", "ROTX"):
            mapdl.d("ALL", dof, 0.0)
        # y = 0, b: UZ=0, ROTY=0 (UX, UY free for Poisson expansion)
        mapdl.nsel("S", "LOC", "Y", -tol, tol)
        mapdl.nsel("A", "LOC", "Y", b - tol, b + tol)
        for dof in ("UZ", "ROTY"):
            mapdl.d("ALL", dof, 0.0)
    else:  # CCCC
        # x = 0: UX=0, UZ=0, ROTX=ROTY=ROTZ=0
        mapdl.nsel("S", "LOC", "X", -tol, tol)
        for dof in ("UX", "UZ", "ROTX", "ROTY", "ROTZ"):
            mapdl.d("ALL", dof, 0.0)
        # x = a: UZ=0, ROTX=ROTY=ROTZ=0 (UX free)
        mapdl.nsel("S", "LOC", "X", a - tol, a + tol)
        for dof in ("UZ", "ROTX", "ROTY", "ROTZ"):
            mapdl.d("ALL", dof, 0.0)
        # y = 0, b: UZ=0, ROTX=ROTY=ROTZ=0 (UX, UY free)
        mapdl.nsel("S", "LOC", "Y", -tol, tol)
        mapdl.nsel("A", "LOC", "Y", b - tol, b + tol)
        for dof in ("UZ", "ROTX", "ROTY", "ROTZ"):
            mapdl.d("ALL", dof, 0.0)

    # Suppress rigid-body y-translation at corner (0, 0)
    mapdl.nsel("S", "LOC", "X", -tol, tol)
    mapdl.nsel("R", "LOC", "Y", -tol, tol)
    mapdl.d("ALL", "UY", 0.0)
    mapdl.nsel("ALL")

    # Apply consistent compressive line pressure along x = a
    mapdl.lsel("S", "LOC", "X", a - tol, a + tol)
    mapdl.sfl("ALL", "PRES", N_REF)
    mapdl.lsel("ALL")
    mapdl.sftran()
    mapdl.finish()

    # Static prestress solve
    mapdl.slashsolu()
    mapdl.antype("STATIC")
    mapdl.pstres("ON")
    mapdl.solve()
    mapdl.finish()

    # Equilibrium & compression sanity checks
    mapdl.post1()
    mapdl.set(1, 1)
    mapdl.nsel("S", "LOC", "X", -tol, tol)
    mapdl.fsum()
    fx_rxn = abs(float(mapdl.get("FXR", "FSUM", 0, "ITEM", "FX")))

    mapdl.nsel("S", "LOC", "X", -tol, tol)
    mapdl.nsel("A", "LOC", "X", a - tol, a + tol)
    mapdl.nsel("A", "LOC", "Y", -tol, tol)
    mapdl.nsel("A", "LOC", "Y", b - tol, b + tol)
    mapdl.fsum()
    fz_rxn = abs(float(mapdl.get("FZR", "FSUM", 0, "ITEM", "FZ")))

    mapdl.nsel("S", "LOC", "X", a - tol, a + tol)
    ux_edge = float(np.mean(mapdl.post_processing.nodal_displacement("X")))
    mapdl.nsel("ALL")

    expected_fx = N_REF * b
    if abs(fx_rxn - expected_fx) > 0.01 * expected_fx:
        raise RuntimeError(f"FX mismatch: got {fx_rxn:.2f} N vs expected {expected_fx:.2f} N")
    if fz_rxn > 1e-2:
        raise RuntimeError(f"Transverse load contamination: |FSUM FZ| = {fz_rxn:.4f} N")
    if ux_edge >= 0.0:
        raise RuntimeError(f"Edge load is tension, not compression! mean u_x(a) = {ux_edge:.3e} m")

    # Eigenvalue buckling solve
    mapdl.slashsolu()
    mapdl.antype("BUCKLE")
    mapdl.bucopt("LANB", 4, 0.0)
    mapdl.mxpand(4, "", "", "NO")
    mapdl.solve()
    mapdl.finish()

    mapdl.post1()
    mapdl.set(1, 1)
    blf1 = float(mapdl.get("BLF1", "ACTIVE", 0, "SET", "FREQ"))
    mapdl.set(1, 2)
    blf2 = float(mapdl.get("BLF2", "ACTIVE", 0, "SET", "FREQ"))
    if blf1 <= 0.0:
        raise RuntimeError(f"Non-positive BLF1 = {blf1}")

    n_cr1_kn_m = blf1 * N_REF / 1000.0
    n_cr2_kn_m = blf2 * N_REF / 1000.0
    return f1_hz, n_cr1_kn_m, n_cr2_kn_m, fx_rxn, fz_rxn


def build_lhs_plan(n_per_bc=120, seed=42):
    rng = np.random.default_rng(seed)
    cfg_names = list(CONFIG_CF.keys())
    rows = []
    for bc_idx, bc in enumerate(["SSSS", "CCCC"]):
        sampler = qmc.LatinHypercube(d=5, seed=seed + bc_idx * 17)
        u = sampler.random(n=n_per_bc)
        a_vals = np.round(0.08 + 0.08 * u[:, 0], 5)
        b_vals = np.round(0.08 + 0.08 * u[:, 1], 5)
        h_vals = np.round(0.003 + 0.006 * u[:, 2], 5)
        # Log-uniform n in [0.2, 10.0]
        n_vals = np.round(0.2 * (50.0 ** u[:, 3]), 4)
        # Cut-out ratio D/min(a,b) in [0, 0.30] with ~15% clean intact plates
        d_ratio = np.where(u[:, 4] < 0.15, 0.0, np.round(0.06 + 0.24 * (u[:, 4] - 0.15) / 0.85, 4))
        cfgs = np.resize(cfg_names, n_per_bc)
        rng.shuffle(cfgs)
        for i in range(n_per_bc):
            D_val = round(float(d_ratio[i] * min(a_vals[i], b_vals[i])), 5)
            rows.append({
                "BC": bc,
                "Config": str(cfgs[i]),
                "Core_Frac": round(CONFIG_CF[str(cfgs[i])], 6),
                "a_m": float(a_vals[i]),
                "b_m": float(b_vals[i]),
                "h_m": float(h_vals[i]),
                "n": float(n_vals[i]),
                "D_m": D_val,
                "D_over_minab": float(d_ratio[i]),
            })
    return rows


if __name__ == "__main__":
    mapdl = launch_mapdl(
        run_location=WORK_DIR,
        nproc=2,
        additional_switches="-smp -m 2048 -db 1024",
        start_timeout=90,
        override=True,
        cleanup_on_exit=True,
    )
    try:
        # 1. Mesh independence audit on exact 0.5 mm baseline (100x100x5 mm, cf=0.60, D=20 mm, n=2.0)
        print("=== 1. FINE-24 vs 0.5 mm BUCKLING AUDIT (Model C Baseline) ===")
        ref_0p5 = {"SSSS": 5951.7028, "CCCC": 14133.7282}
        audit_rows = []
        for bc in ["SSSS", "CCCC"]:
            f1_b, ncr1_b, ncr2_b, fx_b, fz_b = solve_modelC_modal_and_buckling(
                mapdl, a=0.100, b=0.100, h=0.005, cf=0.60, n=2.0, D_hole=0.020, bc=bc
            )
            diff_pct = (ncr1_b - ref_0p5[bc]) / ref_0p5[bc] * 100.0
            print(
                f"  {bc}: Fine-24 N_cr1 = {ncr1_b:9.2f} kN/m vs 0.5 mm = {ref_0p5[bc]:9.2f} kN/m "
                f"(diff = {diff_pct:+.3f}%) | f1 = {f1_b:.2f} Hz | |FZ| = {fz_b:.4f} N"
            )
            audit_rows.append({
                "BC": bc, "Fine24_Ncr1_kN_m": ncr1_b, "Ref_0p5mm_Ncr1_kN_m": ref_0p5[bc],
                "Diff_pct": diff_pct, "Fine24_f1_Hz": f1_b, "Fine24_Ncr2_kN_m": ncr2_b
            })
        pd.DataFrame(audit_rows).to_csv(AUDIT_CSV, index=False)

        # 2. Generate 240 verified LHS Fine-24 plates (120 SSSS + 120 CCCC)
        print("\n=== 2. GENERATING 240 FINE-24 MODEL C BUCKLING + MODAL PLATES ===")
        plan = build_lhs_plan(n_per_bc=120, seed=42)
        results = []
        start_idx = 0
        if os.path.exists(OUT_CSV):
            prev_df = pd.read_csv(OUT_CSV)
            results = prev_df.to_dict("records")
            start_idx = len(results)
            print(f"Resuming from existing checkpoint: {start_idx}/{len(plan)} completed.")

        t0 = time.time()
        for idx in range(start_idx, len(plan)):
            row = dict(plan[idx])
            f1_hz, ncr1, ncr2, fx_r, fz_r = solve_modelC_modal_and_buckling(
                mapdl,
                a=row["a_m"], b=row["b_m"], h=row["h_m"],
                cf=row["Core_Frac"], n=row["n"], D_hole=row["D_m"], bc=row["BC"],
            )
            row["f1_Hz"] = round(f1_hz, 4)
            row["N_cr1_kN_m"] = round(ncr1, 4)
            row["N_cr2_kN_m"] = round(ncr2, 4)
            row["FSUM_FX_N"] = round(fx_r, 4)
            row["FSUM_FZ_N"] = round(fz_r, 6)
            results.append(row)

            done = idx + 1
            if done % 15 == 0 or done == len(plan):
                pd.DataFrame(results).to_csv(OUT_CSV, index=False)
                el = time.time() - t0
                rate = el / max(1, done - start_idx)
                eta_min = rate * (len(plan) - done) / 60.0
                print(
                    f"  [{done:3d}/{len(plan)}] {row['BC']} Cfg={row['Config']} "
                    f"f1={f1_hz:7.1f} Hz | N_cr1={ncr1:8.2f} kN/m | {rate:.2f} s/plate | ETA {eta_min:.1f} min"
                )

        print(f"\nSaved verified dataset ({len(results)} rows) -> {OUT_CSV}")
    finally:
        mapdl.exit()