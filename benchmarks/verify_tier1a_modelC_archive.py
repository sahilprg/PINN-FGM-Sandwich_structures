"""
Phase 1B Archive Cross-Verification: Tier 1a Q8 SRI FSDT-S_eq FE vs all 360 Model C ANSYS rows.
Runs parallel CPU workers with BLAS threads pinned to 1 per worker (zero ANSYS dependency).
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


def _solve_row(row_dict: dict) -> dict:
    a_m = float(row_dict["a_mm"]) * 1e-3
    b_m = float(row_dict["b_mm"]) * 1e-3
    h_m = float(row_dict["h_mm"]) * 1e-3
    d_m = float(row_dict["d_hole_mm"]) * 1e-3
    cf = float(row_dict["core_frac"])
    n_g = float(row_dict["n_grad"])
    bc = str(row_dict["BC"])
    load_N = float(row_dict["Load_N"])

    layers = fp.build_modelC_layers(h_m, cf, n_g, n_core=20, law="voigt", fixed_nu=0.30)
    sec = fp.compute_section(layers)
    res = fp.solve_fe_fsdt(
        sec, layers, a_m, b_m, d_hole_m=d_m, bc=bc,
        inplane_restraint="movable", load_N=load_N, load_type="uniform",
        n_sector=8, n_radial=6, nx_intact=10, ny_intact=10, n_modes=3, shear="eq",
    )

    f1_a, f2_a, f3_a = float(row_dict["f1_Hz"]), float(row_dict["f2_Hz"]), float(row_dict["f3_Hz"])
    w_a = float(row_dict["w_max_mm"])
    st_a = float(row_dict["Top_Al2O3_clean_MPa"])
    sb_a = float(row_dict["Bot_Al_clean_MPa"])
    s1_a = float(row_dict["Top_Al2O3_s1_clean_MPa"])

    f1_fe, f2_fe, f3_fe = res["modes_Hz"][0], res["modes_Hz"][1], res["modes_Hz"][2]
    w_fe = res["w_max_m"] * 1e3
    st_fe = res["stresses"]["top_vm_clean_MPa"]
    sb_fe = res["stresses"]["bot_vm_clean_MPa"]
    s1_fe = res["stresses"]["top_s1_clean_MPa"]

    return {
        "row_idx": int(row_dict["row_idx"]),
        "BC": bc, "Config": str(row_dict["Config"]),
        "a_mm": row_dict["a_mm"], "b_mm": row_dict["b_mm"], "h_mm": row_dict["h_mm"],
        "core_frac": cf, "n_grad": n_g, "d_hole_mm": row_dict["d_hole_mm"],
        "f1_ANSYS_Hz": f1_a, "f1_FE_Hz": round(f1_fe, 3), "df1_pct": round((f1_fe / f1_a - 1.0) * 100.0, 4),
        "f2_ANSYS_Hz": f2_a, "f2_FE_Hz": round(f2_fe, 3), "df2_pct": round((f2_fe / f2_a - 1.0) * 100.0, 4),
        "f3_ANSYS_Hz": f3_a, "f3_FE_Hz": round(f3_fe, 3), "df3_pct": round((f3_fe / f3_a - 1.0) * 100.0, 4),
        "w_ANSYS_mm": w_a, "w_FE_mm": round(w_fe, 6), "dw_pct": round((w_fe / w_a - 1.0) * 100.0, 4),
        "s_top_ANSYS_MPa": st_a, "s_top_FE_MPa": round(st_fe, 4), "ds_top_pct": round((st_fe / max(st_a, 1e-9) - 1.0) * 100.0, 3),
        "s_bot_ANSYS_MPa": sb_a, "s_bot_FE_MPa": round(sb_fe, 4), "ds_bot_pct": round((sb_fe / max(sb_a, 1e-9) - 1.0) * 100.0, 3),
        "s1_top_ANSYS_MPa": s1_a, "s1_top_FE_MPa": round(s1_fe, 4),
    }


def main():
    t0 = time.time()
    src_csv = os.path.join(ROOT, "results", "vv_phase_u13_audit", "ModelC_validity_tagged_u13.csv")
    df = pd.read_csv(src_csv)
    df["row_idx"] = np.arange(len(df))
    records = df.to_dict(orient="records")

    n_workers = max(1, min(8, (os.cpu_count() or 2) - 1))
    print(f"Running Tier 1a Q8 SRI FE across all {len(records)} Model C ANSYS rows ({n_workers} workers)...")
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        results = list(ex.map(_solve_row, records, chunksize=4))

    out_df = pd.DataFrame(results).sort_values("row_idx").reset_index(drop=True)
    out_dir = os.path.join(ROOT, "results", "vv_phase_p1_audit")
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, "tier1a_fe_vs_ansys_modelC_360.csv")
    out_df.to_csv(out_csv, index=False)

    dt = time.time() - t0
    print(f"Completed 360 plates in {dt:.1f}s ({dt/len(out_df)*1000:.0f} ms/plate wall). Saved -> {out_csv}\n")

    print("=== TIER 1a Q8 SRI FE vs 360 MODEL C ANSYS ROWS (SIGNED-ERROR SUMMARY BY BC) ===")
    for bc_name, g in out_df.groupby("BC", sort=True):
        print(
            f"  {bc_name:4s} (n={len(g):2d}) | "
            f"f1 med={g['df1_pct'].median():+.3f}% P95={g['df1_pct'].abs().quantile(0.95):.3f}% max={g['df1_pct'].abs().max():.3f}% | "
            f"w med={g['dw_pct'].median():+.3f}% P95={g['dw_pct'].abs().quantile(0.95):.3f}% max={g['dw_pct'].abs().max():.3f}% | "
            f"f2 max={g['df2_pct'].abs().max():.3f}% | f3 max={g['df3_pct'].abs().max():.3f}%"
        )

    print("\n=== OVERALL MODEL C 360-ROW ARCHIVE SUMMARY ===")
    for col, lbl in [("df1_pct", "f1"), ("df2_pct", "f2"), ("df3_pct", "f3"), ("dw_pct", "w_max"), ("ds_bot_pct", "Bot_Al_clean"), ("ds_top_pct", "Top_Al2O3_clean")]:
        a = out_df[col].abs()
        print(f"  {lbl:16s} | median={out_df[col].median():+.3f}% | P95|err|={a.quantile(0.95):.3f}% | max|err|={a.max():.3f}%")

    outliers = out_df[(out_df["df1_pct"].abs() > 0.5) | (out_df["dw_pct"].abs() > 0.5)]
    print(f"\nOutliers (|df1|>0.5% or |dw|>0.5%): {len(outliers)} / {len(out_df)}")
    if len(outliers) > 0:
        cols = ["row_idx", "BC", "a_mm", "b_mm", "h_mm", "d_hole_mm", "core_frac", "n_grad", "df1_pct", "dw_pct"]
        print(outliers[cols].head(15).to_string(index=False))


if __name__ == "__main__":
    main()
