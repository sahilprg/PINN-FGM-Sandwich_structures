"""
Phase 1C-1 Full Archive Cross-Verification:
Tier 1a Q8 SRI FSDT-S_eq FE vs ALL 1,440 ANSYS SHELL281 rows (Models A, B1, B2, C).
Includes Barlow-to-node stress extrapolation audit. Zero ANSYS dependency.
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd
import fgmplate as fp


def _solve_any(task: tuple[str, dict]) -> dict:
    model_name, r = task
    a_m = float(r["a_mm"]) * 1e-3
    b_m = float(r["b_mm"]) * 1e-3
    h_m = float(r["h_mm"]) * 1e-3
    d_m = float(r["d_hole_mm"]) * 1e-3
    cf = float(r["core_frac"])
    bc = str(r["BC"])

    if model_name == "ModelA":
        load_N = 500.0
        layers = fp.build_modelA_layers(h_m, cf, e_core_pa=float(r["e_core_mpa"]) * 1e6)
    elif model_name == "ModelB1":
        load_N = float(r.get("Load_N", 500.0))
        layers = fp.build_modelB1_layers(h_m, cf, float(r["n_grad"]), e_wax_pa=float(r["e_wax_mpa"]) * 1e6, n_face=10)
    elif model_name == "ModelB2":
        load_N = float(r.get("Load_N", 1000.0))
        layers = fp.build_modelB2_layers(h_m, cf, float(r["n_grad"]), n_face=10, law="voigt", fixed_nu=0.30)
    elif model_name == "ModelC":
        load_N = float(r.get("Load_N", 1000.0))
        layers = fp.build_modelC_layers(h_m, cf, float(r["n_grad"]), n_core=20, law="voigt", fixed_nu=0.30)
    else:
        raise ValueError(model_name)

    sec = fp.compute_section(layers)
    res = fp.solve_fe_fsdt(
        sec, layers, a_m, b_m, d_hole_m=d_m, bc=bc,
        inplane_restraint="movable", load_N=load_N, load_type="uniform",
        n_sector=8, n_radial=6, nx_intact=10, ny_intact=10, n_modes=3, shear="eq",
    )

    f1_a, f2_a, f3_a = float(r["f1_Hz"]), float(r["f2_Hz"]), float(r["f3_Hz"])
    w_a = float(r["w_max_mm"])
    f1_fe, f2_fe, f3_fe = res["modes_Hz"][0], res["modes_Hz"][1], res["modes_Hz"][2]
    w_fe = res["w_max_m"] * 1e3

    out = {
        "Model": model_name, "row_idx": int(r["row_idx"]), "BC": bc,
        "a_mm": r["a_mm"], "b_mm": r["b_mm"], "h_mm": r["h_mm"],
        "core_frac": cf, "d_hole_mm": r["d_hole_mm"],
        "f1_ANSYS_Hz": f1_a, "f1_FE_Hz": round(f1_fe, 3), "df1_pct": round((f1_fe / f1_a - 1.0) * 100.0, 4),
        "f2_ANSYS_Hz": f2_a, "f2_FE_Hz": round(f2_fe, 3), "df2_pct": round((f2_fe / f2_a - 1.0) * 100.0, 4),
        "f3_ANSYS_Hz": f3_a, "f3_FE_Hz": round(f3_fe, 3), "df3_pct": round((f3_fe / f3_a - 1.0) * 100.0, 4),
        "w_ANSYS_mm": w_a, "w_FE_mm": round(w_fe, 6), "dw_pct": round((w_fe / w_a - 1.0) * 100.0, 4),
        "top_vm_clean_FE_MPa": round(res["stresses"]["top_vm_clean_MPa"], 4),
        "bot_vm_clean_FE_MPa": round(res["stresses"]["bot_vm_clean_MPa"], 4),
        "top_s1_clean_FE_MPa": round(res["stresses"]["top_s1_clean_MPa"], 4),
    }

    if model_name == "ModelC":
        st_a = float(r["Top_Al2O3_clean_MPa"])
        sb_a = float(r["Bot_Al_clean_MPa"])
        s1_a = float(r["Top_Al2O3_s1_clean_MPa"])
        out["ds_top_pct"] = round((res["stresses"]["top_vm_clean_MPa"] / max(st_a, 1e-9) - 1.0) * 100.0, 3)
        out["ds_bot_pct"] = round((res["stresses"]["bot_vm_clean_MPa"] / max(sb_a, 1e-9) - 1.0) * 100.0, 3)
        out["ds1_top_pct"] = round((res["stresses"]["top_s1_clean_MPa"] / max(s1_a, 1e-9) - 1.0) * 100.0, 3)
    return out


def main():
    t0 = time.time()
    tasks = []
    for name in ("ModelA", "ModelB1", "ModelB2", "ModelC"):
        df = pd.read_csv(os.path.join(ROOT, "results", "vv_phase_u13_audit", f"{name}_validity_tagged_u13.csv"))
        df["row_idx"] = np.arange(len(df))
        for rec in df.to_dict(orient="records"):
            tasks.append((name, rec))

    n_workers = max(1, min(8, (os.cpu_count() or 2) - 1))
    print(f"Running Tier 1a Q8 SRI FE across ALL {len(tasks)} ANSYS archive rows ({n_workers} workers)...")
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        results = list(ex.map(_solve_any, tasks, chunksize=8))

    out_df = pd.DataFrame(results).sort_values(["Model", "row_idx"]).reset_index(drop=True)
    out_dir = os.path.join(ROOT, "results", "vv_phase_p1_audit")
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, "tier1a_fe_vs_ansys_all_1440.csv")
    out_df.to_csv(out_csv, index=False)

    dt = time.time() - t0
    print(f"Completed {len(out_df)} plates in {dt:.1f}s ({dt/len(out_df)*1000:.0f} ms/plate wall). Saved -> {out_csv}\n")

    print("=== FULL 1,440-ROW TIER 1a Q8 SRI FE vs ANSYS SHELL281 SUMMARY ===")
    for name, g in out_df.groupby("Model", sort=True):
        out_cnt = int(((g["df1_pct"].abs() > 0.5) | (g["dw_pct"].abs() > 0.5)).sum())
        print(
            f"  {name:7s} (n={len(g):3d}) | "
            f"f1 med={g['df1_pct'].median():+.3f}% P95={g['df1_pct'].abs().quantile(0.95):.3f}% max={g['df1_pct'].abs().max():.3f}% | "
            f"w med={g['dw_pct'].median():+.3f}% P95={g['dw_pct'].abs().quantile(0.95):.3f}% max={g['dw_pct'].abs().max():.3f}% | "
            f"outliers(>0.5%)={out_cnt}"
        )

    mc = out_df[out_df["Model"] == "ModelC"]
    print("\n=== MODEL C BARLOW-TO-NODE CLEAN STRESS RECOVERY vs ANSYS SHELL281 (n=360) ===")
    for col, lbl in [("ds_top_pct", "Top_Al2O3_clean"), ("ds_bot_pct", "Bot_Al_clean"), ("ds1_top_pct", "Top_Al2O3_s1_clean")]:
        a = mc[col].abs()
        print(f"  {lbl:20s} | median={mc[col].median():+.3f}% | P95|err|={a.quantile(0.95):.3f}% | max|err|={a.max():.3f}%")

    # Print worst 8 rows across all 1,440 if any exceed 0.5%
    bad = out_df[(out_df["df1_pct"].abs() > 0.5) | (out_df["dw_pct"].abs() > 0.5)]
    if len(bad) > 0:
        print(f"\nRows with |df1|>0.5% or |dw|>0.5%: {len(bad)} / {len(out_df)} (showing top 10 by |dw|):")
        cols = ["Model", "row_idx", "BC", "a_mm", "b_mm", "h_mm", "core_frac", "d_hole_mm", "df1_pct", "dw_pct"]
        print(bad.reindex(bad["dw_pct"].abs().sort_values(ascending=False).index)[cols].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
