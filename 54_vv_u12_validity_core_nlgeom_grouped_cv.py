import os
import math
import time
from importlib.machinery import SourceFileLoader
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import r2_score
import torch
from ansys.mapdl.core import launch_mapdl

import config as cfg

WORK_DIR = os.path.join(str(cfg.WORK_DIR), f"vv_phase_u12_{int(time.time())}")
OUT_DIR = os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u12_audit")
FIG_DIR = str(cfg.FIG_DIR)
os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

m47 = SourceFileLoader("m47", os.path.join(str(cfg.BASE_DIR), "47_vv_shell_validity_and_gci.py")).load_module()
m48 = SourceFileLoader("m48", os.path.join(str(cfg.BASE_DIR), "48_vv_clean_stress_cv_and_ood.py")).load_module()
m51 = SourceFileLoader("m51", os.path.join(str(cfg.BASE_DIR), "51_vv_interlaminar_validity_and_cutout_audit.py")).load_module()
m52 = SourceFileLoader("m52", os.path.join(str(cfg.BASE_DIR), "52_vv_clean_ab1b2_b2prior_stats_ood_al.py")).load_module()


def _extract_shell_solid_metrics(res):
    """Safely unpack (f1_Hz, w_um, s_rim_MPa) from m51 dict/tuple return."""
    if isinstance(res, dict):
        kl = {k.lower(): v for k, v in res.items()}
        f1 = next(v for k, v in kl.items() if "f1" in k)
        if any("w_um" in k for k in kl):
            w_um = next(v for k, v in kl.items() if "w_um" in k)
        elif any("w_mm" in k for k in kl):
            w_um = next(v for k, v in kl.items() if "w_mm" in k) * 1e3
        else:
            w_um = next(v for k, v in kl.items() if k.startswith("w")) * 1e6
        s_rim = next(v for k, v in kl.items() if ("rim" in k or "s_top" in k or "stress" in k))
        return float(f1), float(w_um), float(s_rim)
    # Fallback tuple: (f1, w_mm_or_um, s_rim, ...)
    f1, w_v, s_rim = float(res[0]), float(res[1]), float(res[2])
    w_um = w_v * 1e3 if w_v < 1.0 else w_v
    return f1, w_um, s_rim


def solve_nlgeom_comparison(mapdl, bc, a_mm, b_mm, h_mm, d_hole_mm, layers5, load_n):
    """Compare linear (NLGEOM,OFF) vs geometrically nonlinear (NLGEOM,ON) SHELL281 static solve."""
    a, b, h, r = a_mm * 1e-3, b_mm * 1e-3, h_mm * 1e-3, 0.5 * d_hole_mm * 1e-3
    mapdl.clear(); mapdl.prep7()
    mapdl.et(1, "SHELL281")
    mapdl.sectype(1, "SHELL", "", "SNL")
    for idx, (zb, zt, E, nu, rho) in enumerate(layers5, 1):
        mapdl.mp("EX", idx, E); mapdl.mp("PRXY", idx, nu); mapdl.mp("DENS", idx, rho)
        mapdl.secdata(zt - zb, idx, 0.0, 3)
    mapdl.secoffset("MID")

    mapdl.rectng(0.0, a, 0.0, b)
    if r > 1e-6:
        mapdl.cyl4(0.5 * a, 0.5 * b, r)
        mapdl.asba(1, 2)
        mapdl.lsel("S", "LOC", "X", 0.5 * a - r - 1e-4, 0.5 * a + r + 1e-4)
        mapdl.lsel("R", "LOC", "Y", 0.5 * b - r - 1e-4, 0.5 * b + r + 1e-4)
        mapdl.lesize("ALL", "", "", 12)
        mapdl.lsel("ALL")
    mapdl.esize(min(a, b) / 24.0)
    mapdl.mshape(0, "2D"); mapdl.mshkey(0); mapdl.amesh("ALL")
    mapdl.nsel("ALL")
    m48.apply_bc_shell(mapdl, bc, a, b)
    mapdl.finish()

    coords = mapdl.mesh.nodes
    r_ex = min(2.0 * h, 0.15 * min(a, b))
    in_mask = np.ones(len(coords), dtype=bool)
    for cx0, cy0 in ((0.0, 0.0), (a, 0.0), (0.0, b), (a, b)):
        in_mask &= (np.hypot(coords[:, 0] - cx0, coords[:, 1] - cy0) > r_ex)
    p0 = load_n / (a * b - math.pi * r * r)

    def _run(nl_on):
        mapdl.slashsolu(); mapdl.antype("STATIC")
        mapdl.nlgeom("ON" if nl_on else "OFF")
        if nl_on:
            mapdl.autots("ON"); mapdl.nsubst(10, 60, 4)
        else:
            mapdl.nsubst(1, 1, 1)
        mapdl.sfa("ALL", "", "PRES", p0)
        mapdl.solve(); mapdl.finish()
        mapdl.post1(); mapdl.set("LAST")
        w_mm = float(np.max(np.abs(mapdl.post_processing.nodal_displacement("Z")))) * 1e3
        s_top_all = []
        for lay_i, sh in [(len(layers5), "TOP"), (1, "BOT")]:
            mapdl.layer(lay_i); mapdl.shell(sh)
            s_top_all.append(float(np.max(mapdl.post_processing.nodal_eqv_stress()[in_mask])) / 1e6)
        mapdl.finish()
        return w_mm, max(s_top_all)

    w_lin, s_lin = _run(False)
    w_nl, s_nl = _run(True)
    return w_lin, w_nl, s_lin, s_nl


def solve_all22_layers_thermo_mech(mapdl, a_mm, b_mm, h_mm, cf, n_grad, d_hole_mm, dT_hot, h_conv, load_n=1000.0):
    """
    Coupled convective k(T) + mechanical SHELL281 solve using unified 300 K-anchored cfg.material_props_T,
    checking EVERY single layer (1..22, TOP and BOT) against local volume-fraction allowables.
    """
    a, b, h, r = a_mm * 1e-3, b_mm * 1e-3, h_mm * 1e-3, 0.5 * d_hole_mm * 1e-3
    t_skin = 0.5 * (1.0 - cf) * h
    t_core = cf * h
    z_bot, z1, z2, z_top = -0.5 * h, -0.5 * h + t_skin, 0.5 * h - t_skin, 0.5 * h
    raw = [(z_bot, z1, 0.0)]
    for i in range(20):
        za = z1 + i * (t_core / 20.0)
        zb = za + (t_core / 20.0)
        vc = ((0.5 * (za + zb) - z1) / max(t_core, 1e-12)) ** n_grad
        raw.append((za, zb, float(vc)))
    raw.append((z2, z_top, 1.0))

    # 1D steady nonlinear k(T) conduction with unified config.material_props_T
    T_mid = np.full(len(raw), cfg.T_REF_K + 0.5 * dT_hot, dtype=float)
    for _ in range(15):
        R_l = np.array([(zt - zb) / cfg.material_props_T(T_mid[i], vc)["k_WmK"] for i, (zb, zt, vc) in enumerate(raw)])
        q_flux = dT_hot / (float(R_l.sum()) + 1.0 / max(h_conv, 1e-6))
        T_curr = cfg.T_REF_K + q_flux / max(h_conv, 1e-6)
        for i in range(len(raw)):
            dTi = q_flux * R_l[i]
            T_mid[i] = T_curr + 0.5 * dTi
            T_curr += dTi

    mapdl.clear(); mapdl.prep7()
    mapdl.et(1, "SHELL281")
    mapdl.sectype(1, "SHELL", "", "MC22")
    mapdl.tref(cfg.T_REF_K)
    layer_meta = []
    for idx, (zb, zt, vc) in enumerate(raw, 1):
        mp = cfg.material_props_T(T_mid[idx - 1], vc)
        # Exact integral thermal strain: eps_th / dT_hot
        alpx_eff = mp["eps_th"] / max(dT_hot, 1e-6)
        mapdl.mp("EX", idx, mp["E_Pa"]); mapdl.mp("PRXY", idx, mp["nu"]); mapdl.mp("DENS", idx, mp["rho_kgm3"])
        mapdl.mp("ALPX", idx, alpx_eff)
        mapdl.secdata(zt - zb, idx, 0.0, 3)
        layer_meta.append({"layer": idx, "vc": vc, "T_K": float(T_mid[idx - 1]), "allow": cfg.local_constituent_allowables(vc, T_mid[idx - 1])})
    mapdl.secoffset("MID")

    mapdl.rectng(0.0, a, 0.0, b)
    mapdl.cyl4(0.5 * a, 0.5 * b, r)
    mapdl.asba(1, 2)
    mapdl.lsel("S", "LOC", "X", 0.5 * a - r - 1e-4, 0.5 * a + r + 1e-4)
    mapdl.lsel("R", "LOC", "Y", 0.5 * b - r - 1e-4, 0.5 * b + r + 1e-4)
    mapdl.lesize("ALL", "", "", 12)
    mapdl.lsel("ALL")
    mapdl.esize(min(a, b) / 24.0)
    mapdl.mshape(0, "2D"); mapdl.mshkey(0); mapdl.amesh("ALL")
    mapdl.nsel("ALL")

    # Immovable SSSS-I
    tol = 1e-6
    mapdl.nsel("S", "LOC", "X", -tol, tol); mapdl.nsel("A", "LOC", "X", a - tol, a + tol)
    mapdl.d("ALL", "UX", 0.0); mapdl.d("ALL", "UY", 0.0); mapdl.d("ALL", "UZ", 0.0); mapdl.d("ALL", "ROTX", 0.0)
    mapdl.nsel("S", "LOC", "Y", -tol, tol); mapdl.nsel("A", "LOC", "Y", b - tol, b + tol)
    mapdl.d("ALL", "UX", 0.0); mapdl.d("ALL", "UY", 0.0); mapdl.d("ALL", "UZ", 0.0); mapdl.d("ALL", "ROTY", 0.0)
    mapdl.nsel("ALL"); mapdl.finish()

    p0 = load_n / (a * b - math.pi * r * r)
    mapdl.slashsolu(); mapdl.antype("STATIC")
    mapdl.bf("ALL", "TEMP", cfg.T_REF_K + dT_hot)
    mapdl.sfa("ALL", "", "PRES", p0)
    mapdl.solve(); mapdl.finish()

    mapdl.post1(); mapdl.set(1, 1)
    coords = mapdl.mesh.nodes
    r_ex = min(2.0 * h, 0.15 * min(a, b))
    in_mask = np.ones(len(coords), dtype=bool)
    for cx0, cy0 in ((0.0, 0.0), (a, 0.0), (0.0, b), (a, b)):
        in_mask &= (np.hypot(coords[:, 0] - cx0, coords[:, 1] - cy0) > r_ex)

    per_layer = []
    for meta in layer_meta:
        li = meta["layer"]
        alw = meta["allow"]
        eqv_max = s1_max = sc_max = 0.0
        for sh in ("BOT", "TOP"):
            mapdl.layer(li); mapdl.shell(sh)
            eqv_max = max(eqv_max, float(np.max(mapdl.post_processing.nodal_eqv_stress()[in_mask])) / 1e6)
            s1_max = max(s1_max, float(np.max(mapdl.post_processing.nodal_principal_stress("1")[in_mask])) / 1e6)
            sc_max = max(sc_max, float(np.max(-mapdl.post_processing.nodal_principal_stress("3")[in_mask])) / 1e6)
        # Local utilization: metal/graded layers check von Mises & tension; ceramic-rich layers check tension & compression
        if meta["vc"] <= 0.85:
            util_vm = eqv_max / alw["vm_allow_MPa"]
            util_t = max(s1_max, 0.0) / alw["tens_allow_MPa"]
            util_c = sc_max / alw["comp_allow_MPa"]
            util = max(util_vm, util_t, util_c)
        else:
            util_t = max(s1_max, 0.0) / alw["tens_allow_MPa"]
            util_c = sc_max / alw["comp_allow_MPa"]
            util = max(util_t, util_c)
        per_layer.append({
            "layer": li, "vc": round(meta["vc"], 4), "T_K": round(meta["T_K"], 2),
            "eqv_MPa": round(eqv_max, 2), "s1_MPa": round(s1_max, 2), "comp_MPa": round(sc_max, 2),
            "allow_vm_MPa": round(alw["vm_allow_MPa"], 1), "util": round(util, 4),
            "SF_layer": round(1.0 / max(util, 1e-6), 3),
        })
    mapdl.finish()
    return pd.DataFrame(per_layer)


def richardson_unclipped_audit():
    """Recompute exact unclipped observed convergence orders p_obs & monotonicity flags on U2 GCI CSV."""
    p_gci = os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u2_audit", "mesh_gci_4corners_modelC.csv")
    df = pd.read_csv(p_gci)
    r = 1.5
    rows = []
    for _, row in df.iterrows():
        for qty, c1, c2, c3 in [
            ("f1_Hz", "f1_16", "f1_24", "f1_36"),
            ("w_um", "w_16", "w_24", "w_36"),
            ("rim_eqv_MPa", "rim_eqv_16", "rim_eqv_24", "rim_eqv_36"),
            ("rim_s1_MPa", "rim_s1_16", "rim_s1_24", "rim_s1_36"),
        ]:
            f1, f2, f3 = float(row[c1]), float(row[c2]), float(row[c3])
            e21 = f2 - f1
            e32 = f3 - f2
            rel_32 = abs(e32) / max(abs(f3), 1e-12) * 100.0
            if abs(e32) < 1e-12:
                regime, p_obs = "Grid_Converged_ZeroDiff", np.nan
            elif e21 * e32 < 0.0:
                regime, p_obs = "Oscillatory", np.nan
            elif abs(e21) < abs(e32):
                regime, p_obs = "Diverging_Monotonic", math.log(abs(e21 / e32)) / math.log(r)
            else:
                regime, p_obs = "Monotonic_Convergent", math.log(abs(e21 / e32)) / math.log(r)
            rows.append({
                "Corner": row["Corner"], "Quantity": qty,
                "f16": f1, "f24": f2, "f36": f3,
                "Rel_Step_24_to_36_pct": round(rel_32, 5),
                "Regime": regime,
                "p_obs_unclipped": round(p_obs, 3) if not np.isnan(p_obs) else np.nan,
            })
    return pd.DataFrame(rows)


def compute_tail_metrics(y_true, y_pred):
    rel = (y_pred - y_true) / np.maximum(np.abs(y_true), 1e-12) * 100.0
    abs_rel = np.abs(rel)
    return {
        "MAPE_pct": round(float(np.mean(abs_rel)), 2),
        "P95_err_pct": round(float(np.percentile(abs_rel, 95)), 2),
        "Max_err_pct": round(float(np.max(abs_rel)), 2),
        "Signed_Bias_pct": round(float(np.mean(rel)), 2),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
    }


if __name__ == "__main__":
    t_start = time.time()
    print("=== PHASE U12-A: THICK C/B2 3D CHECK, NLGEOM AUDIT, 22-LAYER CORE CHECK, V1-V4 TAXONOMY & GROUPED/OOD AUDIT ===", flush=True)

    p_3d_cb2 = os.path.join(OUT_DIR, "thick_modelC_B2_3d_validity.csv")
    p_nlgeom = os.path.join(OUT_DIR, "nlgeom_audit_worst_wh02_rows.csv")
    p_core22 = os.path.join(OUT_DIR, "all22_layers_core_failure_audit.csv")

    need_ansys = not (os.path.exists(p_3d_cb2) and os.path.exists(p_nlgeom) and os.path.exists(p_core22))
    if need_ansys:
        mapdl = launch_mapdl(
            run_location=WORK_DIR, nproc=2, additional_switches="-smp -m 2048 -db 1024",
            start_timeout=90, override=True, cleanup_on_exit=True,
        )
        try:
            # ------------------------------------------------------------------
            # PART 1: THICK MODEL C (a/h=7.0) & MODEL B2 (a/h=8.5) 3D CHECK
            # ------------------------------------------------------------------
            print("\n=== PART 1: THICK MODEL C (a/h=7.0) & MODEL B2 (a/h=8.5) 3D SOLID186 VALIDITY CHECK ===", flush=True)
            rows_3d = []
            cases_3d = [
                ("ModelC_ah7p0", 0.070, 0.070, 0.010, 0.014, "SSSS-M", m51.to_5tuple_layers(cfg.build_modelC_layers(0.010, 0.60, 2.0), 0.010)),
                ("ModelC_ah7p0", 0.070, 0.070, 0.010, 0.014, "CCCC",   m51.to_5tuple_layers(cfg.build_modelC_layers(0.010, 0.60, 2.0), 0.010)),
                ("ModelB2_ah8p5", 0.085, 0.085, 0.010, 0.017, "SSSS-M", m52.build_layers_modelB2(0.010, 0.60, 2.0)),
                ("ModelB2_ah8p5", 0.085, 0.085, 0.010, 0.017, "CCCC",   m52.build_layers_modelB2(0.010, 0.60, 2.0)),
            ]
            for tag, am, bm, hm, dm, bc, lay5 in cases_3d:
                rs = m51.solve_shell281_u7(mapdl, am, bm, 0.5 * dm, lay5, bc=bc, load_n=1000.0, n_div=24)
                r3 = m51.solve_solid186_u7(mapdl, am, bm, 0.5 * dm, lay5, bc=bc, load_n=1000.0, n_th_q=8, n_rad=10)
                f1_s, w_s, sr_s = _extract_shell_solid_metrics(rs)
                f1_3, w_3, sr_3 = _extract_shell_solid_metrics(r3)
                ef = (f1_s - f1_3) / f1_3 * 100.0
                ew = (w_s - w_3) / w_3 * 100.0
                es = (sr_s - sr_3) / sr_3 * 100.0
                ok_all = (abs(ef) <= 2.0) and (abs(ew) <= 2.0) and (abs(es) <= 10.0)
                rows_3d.append({
                    "Case": tag, "BC": bc, "a_over_h": round(am / hm, 2),
                    "f1_SHELL_Hz": round(f1_s, 2), "f1_3D_Hz": round(f1_3, 2), "df1_pct": round(ef, 3),
                    "w_SHELL_um": round(w_s, 3), "w_3D_um": round(w_3, 3), "dw_pct": round(ew, 3),
                    "sRim_SHELL_MPa": round(sr_s, 3), "sRim_3D_MPa": round(sr_3, 3), "dsRim_pct": round(es, 2),
                    "Valid_All_Gates": bool(ok_all),
                })
                print(f"  [{tag:13s} {bc:6s}] df1={ef:+6.3f}% | dw={ew:+6.3f}% | dsRim={es:+6.2f}% | PASS={ok_all}", flush=True)
            df_3d_cb2 = pd.DataFrame(rows_3d)
            df_3d_cb2.to_csv(p_3d_cb2, index=False)

            # ------------------------------------------------------------------
            # PART 2: LIVE NLGEOM,ON AUDIT OF WORST w/h > 0.2 LINEAR LABELS
            # ------------------------------------------------------------------
            print("\n=== PART 2: LIVE NLGEOM,ON AUDIT OF WORST w/h > 0.2 LINEAR TRAINING ROWS ===", flush=True)
            ds_map = [
                ("ModelA",  os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u8_audit", "15_modelA_fine24_clean_stress_dataset.csv")),
                ("ModelB1", os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u8_audit", "17_modelB1_fine24_clean_stress_dataset.csv")),
                ("ModelB2", os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u8_audit", "17_modelB2_fine24_clean_stress_dataset.csv")),
                ("ModelC",  os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u3_audit", "20_modelC_fine24_clean_stress_dataset.csv")),
            ]
            nl_rows = []
            for mtag, dpath in ds_map:
                df_d = pd.read_csv(dpath)
                df_d["wh"] = df_d["w_max_mm"] / df_d["h_mm"]
                top2 = df_d.sort_values("wh", ascending=False).head(2)
                for rank_i, (orig_idx, r) in enumerate(top2.iterrows(), 1):
                    hm = float(r["h_mm"]) * 1e-3
                    if mtag == "ModelA":
                        lay5 = m47.build_layers_modelA(hm, float(r["core_frac"]), float(r["e_core_mpa"]))
                        ld = 500.0
                    elif mtag == "ModelB1":
                        lay5 = m47.build_layers_modelB1(hm, float(r["core_frac"]), float(r["n_grad"]), float(r["e_wax_mpa"]))
                        ld = float(r.get("Load_N", 500.0))
                    elif mtag == "ModelB2":
                        lay5 = m52.build_layers_modelB2(hm, float(r["core_frac"]), float(r["n_grad"]))
                        ld = float(r.get("Load_N", 1000.0))
                    else:
                        lay5 = m51.to_5tuple_layers(cfg.build_modelC_layers(hm, float(r["core_frac"]), float(r["n_grad"])), hm)
                        ld = float(r.get("Load_N", 1000.0))
                    w_lin, w_nl, s_lin, s_nl = solve_nlgeom_comparison(
                        mapdl, str(r["BC"]), float(r["a_mm"]), float(r["b_mm"]), float(r["h_mm"]), float(r["d_hole_mm"]), lay5, ld
                    )
                    dw_nl = (w_lin - w_nl) / max(w_nl, 1e-9) * 100.0
                    ds_nl = (s_lin - s_nl) / max(s_nl, 1e-9) * 100.0
                    nl_rows.append({
                        "Model": mtag, "Row_Idx": int(orig_idx), "BC": r["BC"],
                        "a_mm": round(float(r["a_mm"]), 1), "h_mm": round(float(r["h_mm"]), 2),
                        "w_over_h_Lin": round(w_lin / float(r["h_mm"]), 3),
                        "w_Lin_mm": round(w_lin, 3), "w_NLGEOM_mm": round(w_nl, 3), "Lin_vs_NL_w_pct": round(dw_nl, 2),
                        "s_Lin_MPa": round(s_lin, 2), "s_NLGEOM_MPa": round(s_nl, 2), "Lin_vs_NL_s_pct": round(ds_nl, 2),
                    })
                    print(f"  [{mtag:7s} #{rank_i} {r['BC']} w/h={w_lin/r['h_mm']:.2f}] w: Lin={w_lin:.2f} vs NL={w_nl:.2f} mm ({dw_nl:+6.2f}%) | "
                          f"s: Lin={s_lin:.1f} vs NL={s_nl:.1f} MPa ({ds_nl:+6.2f}%)", flush=True)
            df_nl = pd.DataFrame(nl_rows)
            df_nl.to_csv(p_nlgeom, index=False)

            # ------------------------------------------------------------------
            # PART 3: ALL-22-LAYER THROUGH-CORE FAILURE AUDIT (UNIFIED 300K T-LAW)
            # ------------------------------------------------------------------
            print("\n=== PART 3: FULL 22-LAYER THROUGH-CORE FAILURE AUDIT (BASE 50K + 3 SF>=1.5 PICKS AT 35K) ===", flush=True)
            df_u9_ver = pd.read_csv(os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u9_audit", "inverse_design_sf15_ansys_tensor_verification.csv"))
            core_cases = [
                ("Baseline_50K", 100.0, 100.0, 5.0, 0.60, 2.0, 20.0, 50.0, 1000.0),
                ("Baseline_35K", 100.0, 100.0, 5.0, 0.60, 2.0, 20.0, 35.0, 1000.0),
            ]
            for _, r in df_u9_ver.iterrows():
                core_cases.append((
                    str(r["Pick"]), float(r["a_mm"]), float(r["b_mm"]), float(r["h_mm"]),
                    float(r["core_frac"]), float(r["n_grad"]), float(r["d_hole_mm"]),
                    float(r["dT_hot_K"]), float(r["h_conv_Wm2K"])
                ))

            all22_summary = []
            for cname, am, bm, hm, cf, ng, dm, dT_h, h_cv in core_cases:
                df_l = solve_all22_layers_thermo_mech(mapdl, am, bm, hm, cf, ng, dm, dT_h, h_cv, load_n=1000.0)
                df_l.to_csv(os.path.join(OUT_DIR, f"layers22_{cname}.csv"), index=False)
                u_bot = float(df_l.iloc[0]["util"])
                u_top = float(df_l.iloc[-1]["util"])
                core_df = df_l.iloc[1:-1]
                worst_core = core_df.loc[core_df["util"].idxmax()]
                worst_all = df_l.loc[df_l["util"].idxmax()]
                core_exceeds_skin = float(worst_core["util"]) > max(u_bot, u_top)
                all22_summary.append({
                    "Design": cname, "dT_hot_K": dT_h,
                    "Bot_Al_L1_eqv_MPa": float(df_l.iloc[0]["eqv_MPa"]), "Bot_Al_L1_util": round(u_bot, 4),
                    "Max_Core_Layer": int(worst_core["layer"]), "Max_Core_vc": float(worst_core["vc"]),
                    "Max_Core_eqv_MPa": float(worst_core["eqv_MPa"]), "Max_Core_util": float(worst_core["util"]),
                    "Top_Cer_L22_s1_MPa": float(df_l.iloc[-1]["s1_MPa"]), "Top_Cer_L22_util": round(u_top, 4),
                    "Governing_Layer": int(worst_all["layer"]), "Min_SF_All22": float(worst_all["SF_layer"]),
                    "Core_Governs_Over_Skins": bool(core_exceeds_skin),
                })
                print(f"  [{cname:12s} dT={dT_h:2.0f}K] L1(Al)={u_bot*100:5.1f}% | MaxCore(L{int(worst_core['layer']):02d}, vc={worst_core['vc']:.3f})={worst_core['util']*100:5.1f}% | "
                      f"L22(Cer)={u_top*100:4.1f}% | MinSF_All22={worst_all['SF_layer']:.2f} | CoreGov={core_exceeds_skin}", flush=True)
            df_core22 = pd.DataFrame(all22_summary)
            df_core22.to_csv(p_core22, index=False)
        finally:
            mapdl.exit()
    else:
        print("[Resume] Loaded Parts 1-3 ANSYS audit CSVs from disk.", flush=True)
        df_3d_cb2 = pd.read_csv(p_3d_cb2)
        df_nl = pd.read_csv(p_nlgeom)
        df_core22 = pd.read_csv(p_core22)

    # --------------------------------------------------------------------------
    # PART 4A: V1-V4 DATASET VALIDITY TAXONOMY (ALL 1,440 PLATES) & UNCLIPPED GCI
    # --------------------------------------------------------------------------
    print("\n=== PART 4A: V1-V4 DATASET VALIDITY TAXONOMY & UNCLIPPED RICHARDSON ORDERS ===", flush=True)
    df_gci_obs = richardson_unclipped_audit()
    df_gci_obs.to_csv(os.path.join(OUT_DIR, "richardson_unclipped_p_obs_audit.csv"), index=False)
    print(f"  [Richardson Unclipped Audit] Regimes across 16 corner-qty pairs: {df_gci_obs['Regime'].value_counts().to_dict()}", flush=True)

    # Check if thick Model C (a/h=7) & Model B2 (a/h=8.5) passed 3D check
    c_thick_ok = bool(df_3d_cb2[df_3d_cb2["Case"] == "ModelC_ah7p0"]["Valid_All_Gates"].all())
    b2_thick_ok = bool(df_3d_cb2[df_3d_cb2["Case"] == "ModelB2_ah8p5"]["Valid_All_Gates"].all())

    tax_summary = []
    tagged_dfs = {}
    for mtag, dpath, s_col, s_lim in [
        ("ModelA",  os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u8_audit", "15_modelA_fine24_clean_stress_dataset.csv"),  "Stress_clean_MPa", 275.0),
        ("ModelB1", os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u8_audit", "17_modelB1_fine24_clean_stress_dataset.csv"), "Stress_clean_MPa", 275.0),
        ("ModelB2", os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u8_audit", "17_modelB2_fine24_clean_stress_dataset.csv"), "Stress_clean_MPa", 300.0),
        ("ModelC",  os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u3_audit", "20_modelC_fine24_clean_stress_dataset.csv"),  "Top_Al2O3_clean_MPa", 300.0),
    ]:
        df_t = pd.read_csv(dpath)
        ah = np.minimum(df_t["a_mm"], df_t["b_mm"]) / df_t["h_mm"]
        wh = df_t["w_max_mm"] / df_t["h_mm"]
        if mtag in ("ModelA", "ModelB1"):
            need_3d = ah < 10.0
        elif mtag == "ModelB2":
            need_3d = (ah < 10.0) if not b2_thick_ok else np.zeros(len(df_t), dtype=bool)
        else:
            need_3d = (ah < 10.0) if not c_thick_ok else np.zeros(len(df_t), dtype=bool)
        need_nl = wh > 0.20
        if mtag == "ModelC":
            str_exc = (df_t["Top_Al2O3_s1_clean_MPa"] > 300.0) | (df_t["Bot_Al_clean_MPa"] > 275.0)
        else:
            str_exc = df_t[s_col] > s_lim

        v_class = np.where(
            need_3d, "V3_3D_Solid_Required",
            np.where(need_nl, "V2_Nonlinear_Required",
                     np.where(str_exc, "V4_Strength_Exceeded", "V1_Verified_Linear"))
        )
        df_t["min_ab_over_h"] = np.round(ah, 3)
        df_t["w_over_h"] = np.round(wh, 4)
        df_t["Validity_Class"] = v_class
        df_t.to_csv(os.path.join(OUT_DIR, f"{mtag}_validity_tagged.csv"), index=False)
        tagged_dfs[mtag] = df_t
        vc_cnt = pd.Series(v_class).value_counts().to_dict()
        tax_summary.append({
            "Model": mtag, "Total": len(df_t),
            "V1_Verified_Linear": vc_cnt.get("V1_Verified_Linear", 0),
            "V2_Nonlinear_Required": vc_cnt.get("V2_Nonlinear_Required", 0),
            "V3_3D_Solid_Required": vc_cnt.get("V3_3D_Solid_Required", 0),
            "V4_Strength_Exceeded": vc_cnt.get("V4_Strength_Exceeded", 0),
        })
        print(f"  [{mtag:7s}] V1={vc_cnt.get('V1_Verified_Linear',0):3d} | V2(w/h>0.2)={vc_cnt.get('V2_Nonlinear_Required',0):2d} | "
              f"V3(3D req)={vc_cnt.get('V3_3D_Solid_Required',0):2d} | V4(str>lim)={vc_cnt.get('V4_Strength_Exceeded',0):2d}", flush=True)
    df_tax = pd.DataFrame(tax_summary)
    df_tax.to_csv(os.path.join(OUT_DIR, "dataset_v1_v4_validity_taxonomy.csv"), index=False)

    # --------------------------------------------------------------------------
    # PART 4B: MODEL C V1-ONLY CV, GROUPED (LOCO / LOBO) CV & TAIL/FALSE-SAFE METRICS
    # --------------------------------------------------------------------------
    print("\n=== PART 4B: MODEL C V1-ONLY CV, LEAVE-ONE-CONFIG-OUT & TAIL/FALSE-SAFE METRICS ===", flush=True)
    df_c = tagged_dfs["ModelC"]
    df_c_v1 = df_c[df_c["Validity_Class"] == "V1_Verified_Linear"].reset_index(drop=True)
    X_v1, P_v1, _, _ = m48.build_features_and_priors(df_c_v1, "C")
    Y_v1 = m52.get_targets(df_c_v1, "C")

    # 1. V1-only 5x5 CV (no large-deflection CFFF rows!)
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
    v1_ann_all, v1_pr_all = [], []
    y_true_v1_cat, y_pred_v1_cat = [], []
    for k, (tr, te) in enumerate(rskf.split(X_v1, df_c_v1["BC"].values)):
        _, _, _, fa = m48.train_surrogate(X_v1[tr], P_v1[tr], Y_v1[tr], use_priors=False, seed=300 + k, epochs=750)
        _, _, _, fp = m48.train_surrogate(X_v1[tr], P_v1[tr], Y_v1[tr], use_priors=True,  seed=300 + k, epochs=750)
        pa = fa(X_v1[te], P_v1[te])[1]
        pp = fp(X_v1[te], P_v1[te])[1]
        v1_ann_all.append(float(np.mean([np.mean(np.abs(pa[:, j] - Y_v1[te, j]) / Y_v1[te, j]) * 100.0 for j in range(5)])))
        v1_pr_all.append(float(np.mean([np.mean(np.abs(pp[:, j] - Y_v1[te, j]) / Y_v1[te, j]) * 100.0 for j in range(5)])))
        if k < 5:  # First repeat covers every V1 plate exactly once for tail/false-safe stats
            y_true_v1_cat.append(Y_v1[te]); y_pred_v1_cat.append(pp)

    _, t_nb_v1, p_nb_v1, _, _ = m52.nadeau_bengio_ttest(v1_ann_all, v1_pr_all, n_test_over_train=0.25)
    Yt_v1 = np.vstack(y_true_v1_cat); Yp_v1 = np.vstack(y_pred_v1_cat)
    print(f"  [ModelC V1-Only 5x5 CV (N={len(df_c_v1)})] ANN={np.mean(v1_ann_all):.2f}+-{np.std(v1_ann_all,ddof=1):.2f}% | "
          f"Prior={np.mean(v1_pr_all):.2f}+-{np.std(v1_pr_all,ddof=1):.2f}% | NB p={p_nb_v1:.4g}", flush=True)

    # 2. Grouped CV: Leave-One-Config-Out (6 core_frac groups held out completely!)
    X_c_all, P_c_all, _, _ = m48.build_features_and_priors(df_c, "C")
    Y_c_all = m52.get_targets(df_c, "C")
    loco_rows = []
    for cfg_val in sorted(df_c["Config"].unique()):
        te = np.where(df_c["Config"].values == cfg_val)[0]
        tr = np.where(df_c["Config"].values != cfg_val)[0]
        _, _, _, fp = m48.train_surrogate(X_c_all[tr], P_c_all[tr], Y_c_all[tr], use_priors=True,  seed=404, epochs=750)
        _, _, _, fa = m48.train_surrogate(X_c_all[tr], P_c_all[tr], Y_c_all[tr], use_priors=False, seed=404, epochs=750)
        pp = fp(X_c_all[te], P_c_all[te])[1]
        pa = fa(X_c_all[te], P_c_all[te])[1]
        m_p = [float(np.mean(np.abs(pp[:, j] - Y_c_all[te, j]) / Y_c_all[te, j]) * 100.0) for j in range(5)]
        m_a = [float(np.mean(np.abs(pa[:, j] - Y_c_all[te, j]) / Y_c_all[te, j]) * 100.0) for j in range(5)]
        loco_rows.append({
            "HeldOut_Config": cfg_val, "Core_Frac": float(df_c.iloc[te[0]]["core_frac"]), "N_test": len(te),
            "ANN_Mean_MAPE_pct": round(float(np.mean(m_a)), 2),
            "Prior_Mean_MAPE_pct": round(float(np.mean(m_p)), 2),
            "Prior_f1_MAPE_pct": round(m_p[0], 2), "Prior_w_MAPE_pct": round(m_p[1], 2),
            "Prior_sTop_MAPE_pct": round(m_p[2], 2),
            "Prior_f1_P95_pct": round(float(np.percentile(np.abs(pp[:, 0] - Y_c_all[te, 0]) / Y_c_all[te, 0] * 100.0, 95)), 2),
        })
        print(f"  [LOCO Held-Out {str(cfg_val):10s} (cf={df_c.iloc[te[0]]['core_frac']:.2f})] ANN={np.mean(m_a):5.2f}% | "
              f"Prior={np.mean(m_p):5.2f}% (f1={m_p[0]:.2f}%, w={m_p[1]:.2f}%, sTop={m_p[2]:.2f}%)", flush=True)
    df_loco = pd.DataFrame(loco_rows)
    df_loco.to_csv(os.path.join(OUT_DIR, "grouped_loco_cv_modelC.csv"), index=False)

    # Tail & False-Safe metrics on V1-only out-of-fold predictions
    t_names = ["f1_Hz", "w_max_mm", "Top_Al2O3_clean_MPa", "Bot_Al_clean_MPa", "Strain_clean_max"]
    tail_rows = []
    for j, tn in enumerate(t_names):
        tm = compute_tail_metrics(Yt_v1[:, j], Yp_v1[:, j])
        # False-safe rate on high-stress/high-deflection top quartile: underprediction > 10%
        q75 = np.percentile(Yt_v1[:, j], 75)
        hi = Yt_v1[:, j] >= q75
        fsr = float(np.mean(((Yp_v1[hi, j] - Yt_v1[hi, j]) / Yt_v1[hi, j]) < -0.10) * 100.0) if j >= 1 else np.nan
        tail_rows.append({"Target": tn, **tm, "HighQuartile_FalseSafe_gt10pct": round(fsr, 2) if not np.isnan(fsr) else np.nan})
    df_tail = pd.DataFrame(tail_rows)
    df_tail.to_csv(os.path.join(OUT_DIR, "modelC_v1_tail_and_falsesafe_metrics.csv"), index=False)
    print("  [V1 Tail & False-Safe Summary]:", flush=True)
    print(df_tail.to_string(index=False), flush=True)

    # --------------------------------------------------------------------------
    # PART 4C: FULL 5-TARGET OOD COVERAGE, CI WIDTH & ABSTENTION GATE AUDIT
    # --------------------------------------------------------------------------
    print("\n=== PART 4C: FULL 5-TARGET OOD COVERAGE, RELATIVE CI WIDTH & ABSTENTION ROUTING ===", flush=True)
    df_ood = pd.read_csv(os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u3_audit", "ood_15plates_ansys_truth.csv"))
    df_al = pd.read_csv(os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u8_audit", "al_12_largehole_plates_ansys.csv"))
    X_ood, P_ood, _, _ = m48.build_features_and_priors(df_ood, "C")
    Y_ood = m52.get_targets(df_ood, "C")

    # Load saved AL 10-bootstrap conformal bundle from Phase U8 & evaluate all 5 targets
    b_al = torch.load(os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u8_audit", "modelC_clean_al_10boot_conformal_bundle.pt"),
                      map_location="cpu", weights_only=False)
    q_al = np.asarray(b_al["q_conf"], dtype=np.float64)
    al_preds = []
    lP_ood = np.log(np.clip(P_ood, 1e-12, None))
    with torch.no_grad():
        for mem in b_al["members"]:
            net = m48.ResMLP(X_ood.shape[1], 5)
            net.load_state_dict(mem["state_dict"]); net.eval()
            xn = torch.tensor((X_ood - mem["mu"]) / mem["sd"], dtype=torch.float32)
            al_preds.append(np.exp(lP_ood + net(xn).numpy()))
    al_preds = np.stack(al_preds, axis=0)  # (10, 15, 5)
    mu_ood = np.mean(al_preds, axis=0)
    sd_ood = np.std(al_preds, axis=0, ddof=1)
    hw_ood = q_al[None, :] * sd_ood

    ood5_rows = []
    for j, tn in enumerate(t_names):
        rel_err = np.abs(mu_ood[:, j] - Y_ood[:, j]) / Y_ood[:, j] * 100.0
        cov95 = float(np.mean(np.abs(mu_ood[:, j] - Y_ood[:, j]) <= hw_ood[:, j]) * 100.0)
        rel_w = float(np.mean((2.0 * hw_ood[:, j]) / mu_ood[:, j]) * 100.0)
        # Abstention check: flag any plate with relative ensemble sigma > 8% OR outside VERIFIED_DOMAIN_MODELC
        rel_sig = sd_ood[:, j] / mu_ood[:, j] * 100.0
        ood5_rows.append({
            "Target": tn, "OOD_AL_MAPE_pct": round(float(np.mean(rel_err)), 2),
            "OOD_AL_P95_pct": round(float(np.percentile(rel_err, 95)), 2),
            "OOD_AL_95Cov_pct": round(cov95, 1),
            "OOD_AL_Mean_Rel_CI_Width_pct": round(rel_w, 1),
            "Mean_Epistemic_Sigma_pct": round(float(np.mean(rel_sig)), 2),
        })
        print(f"  [OOD AL 5-Target {tn:20s}] MAPE={np.mean(rel_err):5.2f}% | P95={np.percentile(rel_err,95):5.2f}% | "
              f"95% Cov={cov95:5.1f}% | Rel CI Width={rel_w:5.1f}%", flush=True)
    df_ood5 = pd.DataFrame(ood5_rows)
    df_ood5.to_csv(os.path.join(OUT_DIR, "ood_15plates_all5targets_al_coverage_width.csv"), index=False)

    # Check hard domain-gate abstention on the 15 OOD plates (all 15 violate ID bounds!)
    gate_flags = []
    vd = cfg.VERIFIED_DOMAIN_MODELC
    for _, r in df_ood.iterrows():
        dr = float(r["d_hole_mm"]) / min(float(r["a_mm"]), float(r["b_mm"]))
        ar = max(float(r["a_mm"]) / float(r["b_mm"]), float(r["b_mm"]) / float(r["a_mm"]))
        out_id = not (vd["a_mm"][0] <= r["a_mm"] <= vd["a_mm"][1] and vd["h_mm"][0] <= r["h_mm"] <= vd["h_mm"][1]
                      and dr <= vd["d_over_min_ab"][1] and ar <= vd["aspect_ratio_max"])
        gate_flags.append(out_id)
    print(f"  [Hard Domain Abstention Gate] Caught {sum(gate_flags)}/15 ({100*np.mean(gate_flags):.1f}%) OOD plates before prediction!", flush=True)

    # --------------------------------------------------------------------------
    # FIGURE 44: PHASE U12 AUDIT SUMMARY
    # --------------------------------------------------------------------------
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.4, 4.7))

    # (a) V1-V4 Validity Taxonomy across all 1,440 Fine-24 plates
    xm = np.arange(len(df_tax))
    v1v = df_tax["V1_Verified_Linear"].values
    v2v = df_tax["V2_Nonlinear_Required"].values
    v3v = df_tax["V3_3D_Solid_Required"].values
    v4v = df_tax["V4_Strength_Exceeded"].values
    ax1.bar(xm, v1v, color="#2ca02c", edgecolor="k", lw=0.6, label="V1 Verified Linear")
    ax1.bar(xm, v2v, bottom=v1v, color="#ff7f0e", edgecolor="k", lw=0.6, label="V2 Nonlinear (w/h>0.2)")
    ax1.bar(xm, v3v, bottom=v1v+v2v, color="#d62728", edgecolor="k", lw=0.6, label="V3 3D Solid Required")
    ax1.bar(xm, v4v, bottom=v1v+v2v+v3v, color="#9467bd", edgecolor="k", lw=0.6, label="V4 Strength Exceeded")
    ax1.set_xticks(xm); ax1.set_xticklabels(df_tax["Model"], fontsize=8.8)
    ax1.set_ylabel("Number of Plates (out of 360)", fontsize=9.2)
    ax1.set_title("(a) V1-V4 Dataset Validity Taxonomy (1,440 Plates)", fontsize=9.7)
    ax1.legend(loc="lower right", fontsize=7.2); ax1.grid(True, axis="y", ls=":", alpha=0.5)

    # (b) Full 22-Layer Through-Core Utilization (L1 Al vs Worst Graded Core vs L22 Al2O3)
    xc = np.arange(len(df_core22)); wc = 0.27
    ax2.bar(xc - wc, df_core22["Bot_Al_L1_util"]*100, width=wc, color="#1f77b4", edgecolor="k", lw=0.6, label="Layer 1 (Bottom Al)")
    ax2.bar(xc,      df_core22["Max_Core_util"]*100,  width=wc, color="#ff7f0e", edgecolor="k", lw=0.6, label="Peak Graded Core (L2-21)")
    ax2.bar(xc + wc, df_core22["Top_Cer_L22_util"]*100, width=wc, color="#2ca02c", edgecolor="k", lw=0.6, label="Layer 22 (Top Al2O3)")
    ax2.axhline(100.0/1.5, color="#d62728", ls="--", lw=1.2, label="SF=1.5 Limit (66.7%)")
    ax2.axhline(100.0, color="k", ls=":", lw=1.0, label="100% Failure Limit")
    ax2.set_xticks(xc); ax2.set_xticklabels(df_core22["Design"], fontsize=7.4, rotation=18)
    ax2.set_ylabel("Peak Local Utilization (%)", fontsize=9.2)
    ax2.set_title("(b) All-22-Layer Through-Core Failure Audit", fontsize=9.7)
    ax2.set_ylim(0, 112); ax2.legend(loc="upper right", fontsize=6.9); ax2.grid(True, axis="y", ls=":", alpha=0.5)

    # (c) Grouped Leave-One-Config-Out (LOCO) CV on Model C
    xl = np.arange(len(df_loco)); wl = 0.36
    ax3.bar(xl - wl/2, df_loco["ANN_Mean_MAPE_pct"],   width=wl, color="#aaaaaa", edgecolor="k", lw=0.6, label="Fair Plain ANN")
    ax3.bar(xl + wl/2, df_loco["Prior_Mean_MAPE_pct"], width=wl, color="#1f77b4", edgecolor="k", lw=0.6, label="Mindlin-Prior")
    ax3.set_xticks(xl); ax3.set_xticklabels([f"{c}\n(cf={cf:.2f})" for c, cf in zip(df_loco["HeldOut_Config"], df_loco["Core_Frac"])], fontsize=7.3)
    ax3.set_ylabel("Held-Out Config Mean MAPE (%)", fontsize=9.2)
    ax3.set_title("(c) Grouped Leave-One-Config-Out CV (Model C)", fontsize=9.7)
    ax3.legend(fontsize=7.6); ax3.grid(True, axis="y", ls=":", alpha=0.5)

    fig.suptitle("Phase U12 (ASME V&V 10): Dataset V1-V4 Taxonomy, 22-Layer Core Failure & Grouped Generalization", fontsize=10.3, y=0.99)
    plt.tight_layout()
    fig44 = os.path.join(FIG_DIR, "fig44_vv_phase_u12_taxonomy_core_grouped_ood.png")
    plt.savefig(fig44, dpi=300)
    plt.close(fig)

    print(f"\nCompleted Phase U12-A in {(time.time() - t_start)/60.0:.1f} min.", flush=True)
    print(f"Saved CSVs   -> {OUT_DIR}", flush=True)
    print(f"Saved figure -> {fig44}", flush=True)