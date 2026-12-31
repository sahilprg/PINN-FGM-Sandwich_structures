"""
Phase 4 Cross-Verification: fgmplate.solve_thermo_fe vs ALL 60 Convective ANSYS SHELL281 Plates
(results/vv_phase_u9_audit/feasible_convective_thermo_60plates_ansys.csv). Zero ANSYS dependency.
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


def _solve_row(r: dict) -> dict:
    res = fp.solve_thermo_fe(
        a_m=float(r["a_mm"]) * 1e-3,
        b_m=float(r["b_mm"]) * 1e-3,
        h_m=float(r["h_mm"]) * 1e-3,
        core_frac=float(r["core_frac"]),
        n_grad=float(r["n_grad"]),
        d_hole_m=float(r["d_hole_mm"]) * 1e-3,
        bc="SSSS", inplane_restraint="immovable",
        dT_K=float(r["dT_hot_K"]),
        thermal_mode="convective", h_conv=float(r["h_conv_Wm2K"]),
        mech_load_N=0.0, law="voigt", strain_mode="instantaneous",
        n_core=20, n_sector=8, n_radial=6, n_modes=2, run_buckle=True,
    )
    f1_a = float(r["f1_T_Hz"])
    dtcr_a = float(r["dT_cr_K"])
    tal_a = float(r["T_Al_max_K"])
    al_a = float(r["Al_th_eqv_MPa"])
    cer_a = float(r["Cer_th_comp_MPa"])

    f1_fe = res["f1_T_Hz"]
    dtcr_fe = res["dT_cr_implied_K"]
    tal_fe = res["T_Al_max_K"]
    al_fe = res["stresses"]["Al_bot_clean_vm_MPa"]
    cer_fe = res["stresses"]["Cer_top_clean_comp_MPa"]
    mt = res["stresses"]["phase_mt"]

    return {
        "row_idx": int(r["row_idx"]),
        "dT_hot_K": r["dT_hot_K"], "h_conv_Wm2K": r["h_conv_Wm2K"],
        "T_Al_ANSYS_K": tal_a, "T_Al_FE_K": tal_fe, "dT_Al_K": round(tal_fe - tal_a, 4),
        "f1_T_ANSYS_Hz": f1_a, "f1_T_FE_Hz": f1_fe, "df1_T_pct": round((f1_fe / f1_a - 1.0) * 100.0, 4),
        "dTcr_ANSYS_K": dtcr_a, "dTcr_FE_K": dtcr_fe, "ddTcr_pct": round((dtcr_fe / dtcr_a - 1.0) * 100.0, 4),
        "Al_ANSYS_MPa": al_a, "Al_FE_MPa": al_fe, "dAl_pct": round((al_fe / max(al_a, 1e-9) - 1.0) * 100.0, 3),
        "Cer_comp_ANSYS_MPa": cer_a, "Cer_comp_FE_MPa": cer_fe, "dCer_pct": round((cer_fe / max(cer_a, 1e-9) - 1.0) * 100.0, 3),
        "Al_face_SF": res["stresses"]["Al_face_SF"],
        "MT_min_SF_Al_matrix": mt["min_SF_Al_matrix"],
        "MT_max_Al_phase_MPa": mt["max_Al_phase_vm_MPa"],
        "MT_gov_Al_vc": mt["governing_Al"].get("vc", 0.0),
    }


def main():
    t0 = time.time()
    src = os.path.join(ROOT, "results", "vv_phase_u9_audit", "feasible_convective_thermo_60plates_ansys.csv")
    df = pd.read_csv(src)
    df["row_idx"] = np.arange(len(df))
    records = df.to_dict(orient="records")

    n_workers = max(1, min(8, (os.cpu_count() or 2) - 1))
    print(f"Running Phase 4 fgmplate.solve_thermo_fe across ALL {len(records)} Convective ANSYS rows ({n_workers} workers)...")
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        results = list(ex.map(_solve_row, records, chunksize=3))

    out_df = pd.DataFrame(results).sort_values("row_idx").reset_index(drop=True)
    out_dir = os.path.join(ROOT, "results", "vv_phase_p4_audit")
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, "tier1a_thermo_vs_ansys_60plates.csv")
    out_df.to_csv(out_csv, index=False)

    dt = time.time() - t0
    print(f"Completed 60 convective thermo plates in {dt:.1f}s ({dt/len(out_df)*1000:.0f} ms/plate wall). Saved -> {out_csv}\n")

    print("=== PHASE 4 THERMOMECHANICAL FE vs 60 CONVECTIVE ANSYS SHELL281 PLATES (SSSS-I) ===")
    for col, lbl in [
        ("df1_T_pct", "f1_T (prestressed)"),
        ("ddTcr_pct", "dT_cr (thermal buck)"),
        ("dAl_pct", "Al_bot_clean_vm"),
        ("dCer_pct", "Cer_top_clean_comp"),
    ]:
        a = out_df[col].abs()
        print(f"  {lbl:22s} | median={out_df[col].median():+.3f}% | P95|err|={a.quantile(0.95):.3f}% | max|err|={a.max():.3f}%")
    print(f"  {'T_Al_max (abs diff)':22s} | max|err|={out_df['dT_Al_K'].abs().max():.4f} K")

    # Expose how Mori-Tanaka phase localisation reveals core Al-matrix yield even when face SF >= 1.5
    face_ok = out_df[out_df["Al_face_SF"] >= 1.5]
    mt_fail_in_face_ok = face_ok[face_ok["MT_min_SF_Al_matrix"] < 1.5]
    print(
        f"\n=== MORI-TANAKA PHASE-LEVEL STRESS LOCALISATION AUDIT ===\n"
        f"  Plates passing bottom-Al face SF >= 1.5 : {len(face_ok)} / {len(out_df)}\n"
        f"  Of those, core Al-matrix MT SF < 1.5    : {len(mt_fail_in_face_ok)} / {len(face_ok)} "
        f"(min MT Al SF = {face_ok['MT_min_SF_Al_matrix'].min():.3f}, worst face SF = {face_ok['Al_face_SF'].min():.3f})"
    )


if __name__ == "__main__":
    main()
