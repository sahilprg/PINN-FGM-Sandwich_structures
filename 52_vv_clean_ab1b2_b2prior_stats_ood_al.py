import os
import math
import time
from importlib.machinery import SourceFileLoader
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import r2_score
import torch
from ansys.mapdl.core import launch_mapdl

import config as cfg

WORK_DIR = os.path.join(str(cfg.WORK_DIR), f"vv_phase_u8_{int(time.time())}")
OUT_DIR = os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u8_audit")
FIG_DIR = str(cfg.FIG_DIR)
os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

m47 = SourceFileLoader("m47", os.path.join(str(cfg.BASE_DIR), "47_vv_shell_validity_and_gci.py")).load_module()
m48 = SourceFileLoader("m48", os.path.join(str(cfg.BASE_DIR), "48_vv_clean_stress_cv_and_ood.py")).load_module()

E_AL, NU_AL, RHO_AL = 70e9, 0.30, 2707.0
E_CER, NU_CER, RHO_CER = 380e9, 0.30, 3800.0


def build_layers_modelB2(h_m, cf=0.60, n_grad=2.0, n_face=8):
    """Symmetric Al/Al2O3 FGM sandwich matching m48: outer Al graded to pure Al2O3 core."""
    t_core = cf * h_m
    t_face = 0.5 * (1.0 - cf) * h_m
    layers = []
    for i in range(n_face):
        z0 = -0.5 * h_m + i * (t_face / n_face)
        z1 = z0 + (t_face / n_face)
        zm = 0.5 * (z0 + z1)
        vc = ((zm + 0.5 * h_m) / max(t_face, 1e-9)) ** n_grad
        layers.append((z0, z1, E_AL + (E_CER - E_AL) * vc, NU_AL, RHO_AL + (RHO_CER - RHO_AL) * vc))
    layers.append((-0.5 * t_core, 0.0, E_CER, NU_CER, RHO_CER))
    layers.append((0.0, 0.5 * t_core, E_CER, NU_CER, RHO_CER))
    for i in range(n_face):
        z0 = 0.5 * t_core + i * (t_face / n_face)
        z1 = z0 + (t_face / n_face)
        zm = 0.5 * (z0 + z1)
        vc = ((0.5 * h_m - zm) / max(t_face, 1e-9)) ** n_grad
        layers.append((z0, z1, E_AL + (E_CER - E_AL) * vc, NU_AL, RHO_AL + (RHO_CER - RHO_AL) * vc))
    return layers


def solve_clean_stress_generic(mapdl, bc, a_mm, b_mm, h_mm, d_hole_mm, layers, load_n=500.0, outer_only=False):
    """Solve Fine-24 SHELL281 static plate (perforated or intact) and extract 2h corner-excluded peak stress."""
    a, b, h, r = a_mm * 1e-3, b_mm * 1e-3, h_mm * 1e-3, 0.5 * d_hole_mm * 1e-3
    mapdl.clear(); mapdl.prep7()
    mapdl.et(1, "SHELL281")
    mapdl.sectype(1, "SHELL", "", "S8")
    for idx, (zb, zt, E, nu, rho) in enumerate(layers, 1):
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

    p0 = load_n / (a * b - math.pi * r * r)
    mapdl.slashsolu(); mapdl.antype("STATIC")
    mapdl.sfa("ALL", "", "PRES", p0)
    mapdl.solve(); mapdl.finish()

    mapdl.post1(); mapdl.set(1, 1)
    coords = mapdl.mesh.nodes
    in_mask = np.ones(len(coords), dtype=bool)
    for cx0, cy0 in ((0.0, 0.0), (a, 0.0), (0.0, b), (a, b)):
        in_mask &= (np.hypot(coords[:, 0] - cx0, coords[:, 1] - cy0) > 2.0 * h)

    if outer_only:
        checks = [(len(layers), "TOP"), (1, "BOT")]
    else:
        nL = len(layers)
        checks = [(nL, "TOP"), (1, "BOT"), (nL // 2, "BOT"), (nL // 2, "TOP"), (nL // 2 + 1, "TOP")]

    s_max = 0.0
    for lay_i, sh in checks:
        mapdl.layer(lay_i); mapdl.shell(sh)
        sv = float(np.max(mapdl.post_processing.nodal_eqv_stress()[in_mask])) / 1e6
        if sv > s_max:
            s_max = sv
    mapdl.finish()
    return s_max


def nadeau_bengio_ttest(a_scores, b_scores, n_test_over_train=0.25):
    """Nadeau & Bengio (2003) corrected resampled paired t-test for overlapping K-fold CV."""
    d = np.asarray(a_scores, dtype=float) - np.asarray(b_scores, dtype=float)
    K = len(d)
    d_bar = float(np.mean(d))
    var_d = float(np.var(d, ddof=1))
    se_nb = math.sqrt((1.0 / K + n_test_over_train) * max(var_d, 1e-18))
    t_nb = d_bar / se_nb
    p_nb = float(2.0 * stats.t.sf(abs(t_nb), df=K - 1))
    t_naive, p_naive = stats.ttest_rel(a_scores, b_scores)
    return d_bar, float(t_nb), p_nb, float(t_naive), float(p_naive)


def get_targets(df, kind):
    if kind == "C":
        return df[["f1_Hz", "w_max_mm", "Top_Al2O3_clean_MPa", "Bot_Al_clean_MPa", "Strain_clean_max"]].values.astype(np.float32)
    return df[["f1_Hz", "w_max_mm", "Stress_MPa", "Strain_max"]].values.astype(np.float32)


def make_b2_outerskin_prior(df_b2, P_b2_old):
    """Undo m48's max_Qz/outer_Qz ceramic-core jump so stress prior matches outer-skin bending stress."""
    P_out = P_b2_old.copy()
    for i, r in df_b2.iterrows():
        h_m = float(r["h_mm"]) * 1e-3
        lay = build_layers_modelB2(h_m, float(r["core_frac"]), float(r["n_grad"]))
        max_Qz = max(max(abs(za), abs(zb)) * (Ei / (1.0 - nui ** 2)) for za, zb, Ei, nui, _ in lay)
        outer_Qz = (E_AL / (1.0 - NU_AL ** 2)) * (0.5 * h_m)
        ratio = max_Qz / max(outer_Qz, 1e-12)
        P_out[i, 2] = P_b2_old[i, 2] / ratio
        P_out[i, 3] = (P_out[i, 2] * 1e6) / (E_AL / (1.0 - NU_AL ** 2))
    return P_out


def run_5x5_cv(X, P, Y, bc_labels, use_priors=True, epochs=750):
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
    fold_mape, fold_r2, per_out_mapes = [], [], []
    for k, (tr, te) in enumerate(rskf.split(X, bc_labels)):
        _, _, _, pred_fn = m48.train_surrogate(
            X[tr], P[tr], Y[tr], use_priors=use_priors, seed=100 + k, epochs=epochs
        )
        _, pred = pred_fn(X[te], P[te])
        mapes = [float(np.mean(np.abs(pred[:, j] - Y[te, j]) / np.maximum(np.abs(Y[te, j]), 1e-12)) * 100.0)
                 for j in range(Y.shape[1])]
        r2s = [float(r2_score(Y[te, j], pred[:, j])) for j in range(Y.shape[1])]
        fold_mape.append(float(np.mean(mapes)))
        fold_r2.append(float(np.mean(r2s)))
        per_out_mapes.append(mapes)
    return np.array(fold_mape), np.array(fold_r2), np.array(per_out_mapes)


def eval_ensemble(pred_fns, q_conf, X_eval, P_eval):
    preds = np.stack([fn(X_eval, P_eval)[1] for fn in pred_fns], axis=0)  # (B, N, D)
    mean_p = np.mean(preds, axis=0)
    std_p = np.std(preds, axis=0, ddof=1)
    half_w = q_conf[None, :] * std_p
    return mean_p, std_p, half_w


def fit_10boot_conformal(X_all, P_all, Y_all, bc_all, seed0=700, epochs=750):
    rng = np.random.default_rng(seed0)
    cal_idx, tr_pool = [], []
    for bc_v in np.unique(bc_all):
        ii = np.where(bc_all == bc_v)[0]
        rng.shuffle(ii)
        n_cal = max(2, int(round(0.20 * len(ii))))
        cal_idx.extend(ii[:n_cal].tolist())
        tr_pool.extend(ii[n_cal:].tolist())
    cal_idx = np.array(cal_idx); tr_pool = np.array(tr_pool)

    models_state, pred_fns = [], []
    for b in range(10):
        b_idx = rng.choice(tr_pool, size=len(tr_pool), replace=True)
        mdl, mu, sd, fn = m48.train_surrogate(
            X_all[b_idx], P_all[b_idx], Y_all[b_idx], use_priors=True, seed=seed0 + b, epochs=epochs
        )
        models_state.append({"state_dict": {k: v.cpu() for k, v in mdl.state_dict().items()}, "mu": mu, "sd": sd})
        pred_fns.append(fn)

    m_cal, s_cal, _ = eval_ensemble(pred_fns, np.ones(Y_all.shape[1]), X_all[cal_idx], P_all[cal_idx])
    scores = np.abs(Y_all[cal_idx] - m_cal) / np.maximum(s_cal, 1e-12)
    n_c = len(cal_idx)
    q_lvl = min(1.0, math.ceil((n_c + 1) * 0.95) / n_c)
    q_conf = np.quantile(scores, q_lvl, axis=0)
    return models_state, pred_fns, q_conf


if __name__ == "__main__":
    t_start = time.time()
    print("=== PHASE U8: CLEAN A/B1/B2 STRESSES, SHELL-VALID CV, B2 PRIOR FIX, NADEAU-BENGIO STATS & OOD ACTIVE LEARNING ===", flush=True)

    p_a_clean = os.path.join(OUT_DIR, "15_modelA_fine24_clean_stress_dataset.csv")
    p_b1_clean = os.path.join(OUT_DIR, "17_modelB1_fine24_clean_stress_dataset.csv")
    p_b2_clean = os.path.join(OUT_DIR, "17_modelB2_fine24_clean_stress_dataset.csv")
    p_al_csv = os.path.join(OUT_DIR, "al_12_largehole_plates_ansys.csv")

    need_ansys = not (os.path.exists(p_a_clean) and os.path.exists(p_b1_clean)
                      and os.path.exists(p_b2_clean) and os.path.exists(p_al_csv))

    if need_ansys:
        mapdl = launch_mapdl(
            run_location=WORK_DIR, nproc=2, additional_switches="-smp -m 2048 -db 1024",
            start_timeout=90, override=True, cleanup_on_exit=True,
        )
        try:
            print("\n=== PART 1A: EXTRACTING CLEAN 2h-EXCLUDED CFCF/CFFF STRESSES FOR MODELS A, B1, B2 ===", flush=True)
            specs_clean = [
                ("ModelA",  os.path.join(str(cfg.RESULTS_DIR), "15_modelA_fine24_dataset.csv"),  p_a_clean),
                ("ModelB1", os.path.join(str(cfg.RESULTS_DIR), "17_modelB1_fine24_dataset.csv"), p_b1_clean),
                ("ModelB2", os.path.join(str(cfg.RESULTS_DIR), "17_modelB2_fine24_dataset.csv"), p_b2_clean),
            ]
            for mtag, src_p, dst_p in specs_clean:
                if os.path.exists(dst_p):
                    print(f"  [Skip] {mtag} clean CSV already exists.", flush=True)
                    continue
                df = pd.read_csv(src_p)
                df["Stress_clean_MPa"] = df["Stress_MPa"].astype(float)
                df["min_ab_over_h"] = np.minimum(df["a_mm"], df["b_mm"]) / df["h_mm"]
                df["Shell_Valid_ah10"] = (df["min_ab_over_h"] >= 10.0) if mtag in ("ModelA", "ModelB1") else True

                def make_lay(r):
                    hm = float(r["h_mm"]) * 1e-3
                    if mtag == "ModelA":
                        return m47.build_layers_modelA(hm, float(r["core_frac"]), float(r["e_core_mpa"])), 500.0
                    elif mtag == "ModelB1":
                        return m47.build_layers_modelB1(hm, float(r["core_frac"]), float(r["n_grad"]), float(r["e_wax_mpa"])), float(r.get("Load_N", 500.0))
                    else:
                        return build_layers_modelB2(hm, float(r["core_frac"]), float(r["n_grad"])), float(r.get("Load_N", 1000.0))

                # Auto-verify outer_only vs all_layers against an SSSS plate in the original CSV
                r_chk = df[(df["BC"] == "SSSS") & (df["d_hole_mm"] > 1.0)].iloc[0]
                lay_c, ld_c = make_lay(r_chk)
                s_out = solve_clean_stress_generic(mapdl, "SSSS", float(r_chk["a_mm"]), float(r_chk["b_mm"]),
                                                   float(r_chk["h_mm"]), float(r_chk["d_hole_mm"]), lay_c, load_n=ld_c, outer_only=True)
                s_all = solve_clean_stress_generic(mapdl, "SSSS", float(r_chk["a_mm"]), float(r_chk["b_mm"]),
                                                   float(r_chk["h_mm"]), float(r_chk["d_hole_mm"]), lay_c, load_n=ld_c, outer_only=False)
                s_ref = float(r_chk["Stress_MPa"])
                outer_flag = abs(s_out - s_ref) <= abs(s_all - s_ref)
                print(f"  [{mtag}] SSSS convention check: CSV={s_ref:.3f} | outer={s_out:.3f} | all={s_all:.3f} -> outer_only={outer_flag}", flush=True)

                cf_idx = df.index[df["BC"].isin(["CFCF", "CFFF"])].tolist()
                print(f"  [{mtag}] Cleaning {len(cf_idx)} CFCF/CFFF plates in ANSYS...", flush=True)
                for k_i, idx in enumerate(cf_idx, 1):
                    r = df.loc[idx]
                    lay, ld = make_lay(r)
                    sc = solve_clean_stress_generic(mapdl, str(r["BC"]), float(r["a_mm"]), float(r["b_mm"]),
                                                    float(r["h_mm"]), float(r["d_hole_mm"]), lay, load_n=ld, outer_only=outer_flag)
                    df.at[idx, "Stress_clean_MPa"] = sc
                    if k_i % 40 == 0 or k_i == len(cf_idx):
                        print(f"    {mtag}: {k_i}/{len(cf_idx)} done", flush=True)
                df.to_csv(dst_p, index=False)
                print(f"  [Saved] {dst_p} | Shell-invalid (<10): {int((~df['Shell_Valid_ah10']).sum())}/360", flush=True)

            print("\n=== PART 1B: GENERATING 12 ACTIVE-LEARNING LARGE-HOLE PLATES (CCCC/SSSS, D/a=0.42..0.65) ===", flush=True)
            if not os.path.exists(p_al_csv):
                al_specs = [
                    ("CCCC", 100.0, 100.0, 5.0, 0.60, 2.0, 44.0),
                    ("CCCC", 100.0, 100.0, 5.0, 0.60, 2.0, 52.0),
                    ("CCCC", 100.0, 100.0, 5.0, 0.60, 2.0, 60.0),
                    ("CCCC", 120.0, 120.0, 6.0, 0.50, 1.0, 58.0),
                    ("CCCC", 120.0, 120.0, 6.0, 0.70, 3.0, 72.0),
                    ("CCCC", 140.0, 100.0, 5.5, 0.60, 2.0, 50.0),
                    ("CCCC", 100.0, 140.0, 5.5, 0.60, 2.0, 58.0),
                    ("CCCC", 110.0, 110.0, 4.5, 0.40, 1.5, 62.0),
                    ("SSSS", 100.0, 100.0, 5.0, 0.60, 2.0, 48.0),
                    ("SSSS", 100.0, 100.0, 5.0, 0.60, 2.0, 60.0),
                    ("SSSS", 120.0, 120.0, 6.0, 0.50, 1.0, 66.0),
                    ("SCSC", 110.0, 110.0, 5.5, 0.60, 2.0, 56.0),
                ]
                al_rows = []
                for idx_a, (bc_a, am, bm, hm, cf, ng, dm) in enumerate(al_specs, 1):
                    res = m48.solve_modelC_clean_stress(mapdl, bc_a, am, bm, hm, cf, ng, dm, load_n=1000.0, run_modal=True)
                    al_rows.append({
                        "BC": bc_a, "Config": "ModelC_AL", "core_frac": cf, "n_grad": ng,
                        "a_mm": am, "b_mm": bm, "h_mm": hm, "d_hole_mm": dm,
                        "d_over_min_ab": dm / min(am, bm), "Load_N": 1000.0,
                        "f1_Hz": res["f1_Hz"], "w_max_mm": res["w_max_mm"],
                        "Top_Al2O3_clean_MPa": res["Top_Al2O3_clean_MPa"],
                        "Top_Al2O3_s1_clean_MPa": res["Top_Al2O3_s1_clean_MPa"],
                        "Bot_Al_clean_MPa": res["Bot_Al_clean_MPa"],
                        "Strain_clean_max": res["Strain_clean_max"],
                    })
                    print(f"    AL {idx_a:2d}/12 [{bc_a} D/a={dm/min(am,bm):.2f}]: f1={res['f1_Hz']:8.1f} Hz | w={res['w_max_mm']:.5f} mm", flush=True)
                pd.DataFrame(al_rows).to_csv(p_al_csv, index=False)
                print(f"  [Saved] {p_al_csv}", flush=True)
        finally:
            mapdl.exit()
    else:
        print("[Resume] Loaded Part 1 clean A/B1/B2 & 12 AL CSVs from disk.", flush=True)

    # --------------------------------------------------------------------------
    # PART 2: SHELL-VALID 5x5 CV, MODEL B2 PRIOR FIX & NADEAU-BENGIO T-TESTS
    # --------------------------------------------------------------------------
    print("\n=== PART 2: UNIFIED 5x5 CV (CLEAN A/B1/B2/C, SHELL-VALID FILTER, B2 PRIOR FIX & NADEAU-BENGIO STATS) ===", flush=True)
    df_a = pd.read_csv(p_a_clean)
    df_b1 = pd.read_csv(p_b1_clean)
    df_b2 = pd.read_csv(p_b2_clean)
    df_c = pd.read_csv(os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u3_audit", "20_modelC_fine24_clean_stress_dataset.csv"))

    for df_x in (df_a, df_b1, df_b2):
        df_x["Stress_MPa"] = df_x["Stress_clean_MPa"]

    cv_rows = []

    def log_cv(label, m_ann, r_ann, po_ann, m_pr, r_pr, po_pr, n_plates, note=""):
        _, t_nb, p_nb, _, p_nv = nadeau_bengio_ttest(m_ann, m_pr, n_test_over_train=0.25)
        cv_rows.append({
            "Dataset": label, "N_Plates": n_plates,
            "ANN_MAPE_mean": round(float(m_ann.mean()), 2), "ANN_MAPE_sd": round(float(m_ann.std(ddof=1)), 2),
            "ANN_R2_mean": round(float(r_ann.mean()), 4),
            "Prior_MAPE_mean": round(float(m_pr.mean()), 2), "Prior_MAPE_sd": round(float(m_pr.std(ddof=1)), 2),
            "Prior_R2_mean": round(float(r_pr.mean()), 4),
            "ANN_Stress_MAPE": round(float(po_ann[:, 2].mean()), 2),
            "Prior_Stress_MAPE": round(float(po_pr[:, 2].mean()), 2),
            "NB_t": round(t_nb, 3), "NB_p": round(p_nb, 5), "Naive_p": round(p_nv, 6), "Note": note,
        })
        print(f"  [{label:30s} N={n_plates:3d}] ANN={m_ann.mean():5.2f}+-{m_ann.std(ddof=1):.2f}% (s={po_ann[:,2].mean():5.2f}%) | "
              f"Prior={m_pr.mean():5.2f}+-{m_pr.std(ddof=1):.2f}% (s={po_pr[:,2].mean():5.2f}%) | NB p={p_nb:.4g} (naive {p_nv:.4g})", flush=True)

    # Model A: Full Clean vs Shell-Valid (a/h >= 10)
    for lbl, sub_df in [("ModelA_Clean_Full", df_a), ("ModelA_Clean_ShellValid_ah10", df_a[df_a["Shell_Valid_ah10"]].reset_index(drop=True))]:
        X, P, _, _ = m48.build_features_and_priors(sub_df, "A")
        Y = get_targets(sub_df, "A")
        ma, ra, poa = run_5x5_cv(X, P, Y, sub_df["BC"].values, use_priors=False)
        mp, rp, pop = run_5x5_cv(X, P, Y, sub_df["BC"].values, use_priors=True)
        log_cv(lbl, ma, ra, poa, mp, rp, pop, len(sub_df))

    # Model B1: Full Clean vs Shell-Valid (a/h >= 10)
    for lbl, sub_df in [("ModelB1_Clean_Full", df_b1), ("ModelB1_Clean_ShellValid_ah10", df_b1[df_b1["Shell_Valid_ah10"]].reset_index(drop=True))]:
        X, P, _, _ = m48.build_features_and_priors(sub_df, "B1")
        Y = get_targets(sub_df, "B1")
        ma, ra, poa = run_5x5_cv(X, P, Y, sub_df["BC"].values, use_priors=False)
        mp, rp, pop = run_5x5_cv(X, P, Y, sub_df["BC"].values, use_priors=True)
        log_cv(lbl, ma, ra, poa, mp, rp, pop, len(sub_df))

    # Model B2: Diagnose Prior-Only stress error (m48 max_Qz vs Outer-Skin Qz) and compare in 5x5 CV
    X_b2, P_b2_old, _, _ = m48.build_features_and_priors(df_b2, "B2")
    Y_b2 = get_targets(df_b2, "B2")
    P_b2_out = make_b2_outerskin_prior(df_b2, P_b2_old)
    err_old_only = float(np.mean(np.abs(P_b2_old[:, 2] - Y_b2[:, 2]) / Y_b2[:, 2]) * 100.0)
    err_out_only = float(np.mean(np.abs(P_b2_out[:, 2] - Y_b2[:, 2]) / Y_b2[:, 2]) * 100.0)
    print(f"  [ModelB2 Prior-Only Stress Diagnosis] m48 max_Qz prior MAPE={err_old_only:.1f}% | Outer-skin prior MAPE={err_out_only:.1f}%", flush=True)

    ma_b2, ra_b2, poa_b2 = run_5x5_cv(X_b2, P_b2_old, Y_b2, df_b2["BC"].values, use_priors=False)
    mp_b2_old, rp_b2_old, pop_b2_old = run_5x5_cv(X_b2, P_b2_old, Y_b2, df_b2["BC"].values, use_priors=True)
    mp_b2_out, rp_b2_out, pop_b2_out = run_5x5_cv(X_b2, P_b2_out, Y_b2, df_b2["BC"].values, use_priors=True)
    log_cv("ModelB2_Clean_OldMaxQzPrior", ma_b2, ra_b2, poa_b2, mp_b2_old, rp_b2_old, pop_b2_old, len(df_b2), "m48 max_Qz prior")
    log_cv("ModelB2_Clean_OuterSkinPrior", ma_b2, ra_b2, poa_b2, mp_b2_out, rp_b2_out, pop_b2_out, len(df_b2), "Outer-skin stress prior")

    # Model C Clean (2h) + Nadeau-Bengio check vs Raw target
    X_c, P_c, _, _ = m48.build_features_and_priors(df_c, "C")
    Y_c = get_targets(df_c, "C")
    Y_c_raw = df_c[["f1_Hz", "w_max_mm", "Top_Al2O3_MPa", "Bot_Al_MPa", "Strain_max"]].values.astype(np.float32)
    ma_c, ra_c, poa_c = run_5x5_cv(X_c, P_c, Y_c, df_c["BC"].values, use_priors=False)
    mp_c, rp_c, pop_c = run_5x5_cv(X_c, P_c, Y_c, df_c["BC"].values, use_priors=True)
    mp_c_raw, _, _ = run_5x5_cv(X_c, P_c, Y_c_raw, df_c["BC"].values, use_priors=True)
    log_cv("ModelC_Clean_2h", ma_c, ra_c, poa_c, mp_c, rp_c, pop_c, len(df_c))
    d_rc, t_rc_nb, p_rc_nb, t_rc_nv, p_rc_nv = nadeau_bengio_ttest(mp_c_raw, mp_c, n_test_over_train=0.25)
    print(f"  [ModelC Raw vs Clean Target Difficulty] diff={d_rc:+.2f}% | NB t={t_rc_nb:+.3f}, p={p_rc_nb:.4g} (naive t={t_rc_nv:+.3f}, p={p_rc_nv:.4g})", flush=True)

    df_cv = pd.DataFrame(cv_rows)
    df_cv.to_csv(os.path.join(OUT_DIR, "unified_clean_shellvalid_5x5_cv_nadeau_bengio.csv"), index=False)

    # --------------------------------------------------------------------------
    # PART 3: PER-PLATE 15-PLATE OOD AUDIT + ACTIVE LEARNING RECOVERY
    # --------------------------------------------------------------------------
    print("\n=== PART 3: PER-PLATE 15-PLATE OOD AUDIT (BEFORE vs. AFTER +12 LARGE-HOLE ACTIVE LEARNING) ===", flush=True)
    df_ood = pd.read_csv(os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u3_audit", "ood_15plates_ansys_truth.csv"))
    X_ood, P_ood, _, _ = m48.build_features_and_priors(df_ood, "C")

    # 3A. Baseline 360-plate 10-boot conformal ensemble
    _, fns_b, q_b = fit_10boot_conformal(X_c, P_c, Y_c, df_c["BC"].values, seed0=700, epochs=750)
    mu_b, sd_b, hw_b = eval_ensemble(fns_b, q_b, X_ood, P_ood)

    # 3B. Active-Learning 372-plate (360 + 12 large-hole) 10-boot conformal ensemble
    df_al = pd.read_csv(p_al_csv)
    common_cols = ["BC", "a_mm", "b_mm", "h_mm", "core_frac", "n_grad", "d_hole_mm", "Load_N",
                   "f1_Hz", "w_max_mm", "Top_Al2O3_clean_MPa", "Bot_Al_clean_MPa", "Strain_clean_max"]
    df_c_al = pd.concat([df_c[common_cols], df_al[common_cols]], ignore_index=True)
    X_cal, P_cal, _, _ = m48.build_features_and_priors(df_c_al, "C")
    Y_cal = get_targets(df_c_al, "C")
    states_a, fns_a, q_a = fit_10boot_conformal(X_cal, P_cal, Y_cal, df_c_al["BC"].values, seed0=800, epochs=750)
    mu_a, sd_a, hw_a = eval_ensemble(fns_a, q_a, X_ood, P_ood)

    # Save upgraded AL bundle
    al_bundle_path = os.path.join(OUT_DIR, "modelC_clean_al_10boot_conformal_bundle.pt")
    torch.save({"members": states_a, "q_conf": q_a, "n_train_total": len(df_c_al)}, al_bundle_path)

    ood_rows = []
    for i, r in df_ood.iterrows():
        f1_true = float(r["f1_Hz"]); w_true = float(r["w_max_mm"]); st_true = float(r["Top_Al2O3_clean_MPa"])
        ef_b = (mu_b[i, 0] - f1_true) / f1_true * 100.0
        ef_a = (mu_a[i, 0] - f1_true) / f1_true * 100.0
        ew_b = (mu_b[i, 1] - w_true) / w_true * 100.0
        ew_a = (mu_a[i, 1] - w_true) / w_true * 100.0
        es_b = (mu_b[i, 2] - st_true) / st_true * 100.0
        es_a = (mu_a[i, 2] - st_true) / st_true * 100.0
        cov_fb = abs(mu_b[i, 0] - f1_true) <= hw_b[i, 0]
        cov_fa = abs(mu_a[i, 0] - f1_true) <= hw_a[i, 0]
        ood_rows.append({
            "Plate_ID": i + 1, "OOD_Regime": r["OOD_Regime"], "BC": r["BC"],
            "a_mm": r["a_mm"], "b_mm": r["b_mm"], "h_mm": r["h_mm"],
            "D_over_minab": round(float(r["d_hole_mm"]) / min(float(r["a_mm"]), float(r["b_mm"])), 3),
            "f1_ANSYS_Hz": round(f1_true, 2),
            "f1_Base_Hz": round(float(mu_b[i, 0]), 2), "f1_Base_sd_Hz": round(float(sd_b[i, 0]), 2),
            "f1_Base_err_pct": round(ef_b, 2), "f1_Base_in95CI": bool(cov_fb),
            "f1_AL_Hz": round(float(mu_a[i, 0]), 2), "f1_AL_sd_Hz": round(float(sd_a[i, 0]), 2),
            "f1_AL_err_pct": round(ef_a, 2), "f1_AL_in95CI": bool(cov_fa),
            "w_Base_err_pct": round(ew_b, 2), "w_AL_err_pct": round(ew_a, 2),
            "sTop_Base_err_pct": round(es_b, 2), "sTop_AL_err_pct": round(es_a, 2),
        })
        print(f"  P{i+1:02d} [{r['OOD_Regime']:13s} {r['BC']:4s} D/a={r['d_hole_mm']/min(r['a_mm'],r['b_mm']):.2f}] "
              f"f1 err: Base={ef_b:+6.2f}% (CI={str(cov_fb):5s}) -> AL={ef_a:+6.2f}% (CI={str(cov_fa):5s})", flush=True)

    df_ood_out = pd.DataFrame(ood_rows)
    df_ood_out.to_csv(os.path.join(OUT_DIR, "ood_15plates_per_plate_predictions.csv"), index=False)

    lh_cccc = df_ood_out[(df_ood_out["OOD_Regime"] == "OOD_LargeHole") & (df_ood_out["BC"] == "CCCC")]
    print(f"\n  [OOD Summary — All 15 plates]  f1 MAPE: {df_ood_out['f1_Base_err_pct'].abs().mean():.2f}% -> {df_ood_out['f1_AL_err_pct'].abs().mean():.2f}% | "
          f"95% Cov: {df_ood_out['f1_Base_in95CI'].mean()*100:.1f}% -> {df_ood_out['f1_AL_in95CI'].mean()*100:.1f}%", flush=True)
    print(f"  [OOD Large-Hole CCCC (3 plt)] f1 MAPE: {lh_cccc['f1_Base_err_pct'].abs().mean():.2f}% -> {lh_cccc['f1_AL_err_pct'].abs().mean():.2f}% | "
          f"95% Cov: {lh_cccc['f1_Base_in95CI'].mean()*100:.1f}% -> {lh_cccc['f1_AL_in95CI'].mean()*100:.1f}%", flush=True)

    # --------------------------------------------------------------------------
    # FIGURE 42: CLEAN SHELL-VALID CV, B2 PRIOR FIX & OOD ACTIVE-LEARNING RECOVERY
    # --------------------------------------------------------------------------
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.4, 4.7))

    lbls_a = ["Model A\n(Valid)", "Model B1\n(Valid)", "Model B2\n(max_Qz)", "Model B2\n(Outer Pr.)", "Model C\n(Clean 2h)"]
    keys_a = ["ModelA_Clean_ShellValid_ah10", "ModelB1_Clean_ShellValid_ah10",
              "ModelB2_Clean_OldMaxQzPrior", "ModelB2_Clean_OuterSkinPrior", "ModelC_Clean_2h"]
    df_cv_i = df_cv.set_index("Dataset")
    x1 = np.arange(len(keys_a)); w1 = 0.35
    ax1.bar(x1 - w1/2, [df_cv_i.loc[k, "ANN_MAPE_mean"] for k in keys_a], width=w1,
            yerr=[df_cv_i.loc[k, "ANN_MAPE_sd"] for k in keys_a], capsize=3, color="#aaaaaa", edgecolor="k", lw=0.6, label="Fair Plain ANN")
    ax1.bar(x1 + w1/2, [df_cv_i.loc[k, "Prior_MAPE_mean"] for k in keys_a], width=w1,
            yerr=[df_cv_i.loc[k, "Prior_MAPE_sd"] for k in keys_a], capsize=3, color="#1f77b4", edgecolor="k", lw=0.6, label="Mindlin-Prior")
    ax1.set_xticks(x1); ax1.set_xticklabels(lbls_a, fontsize=7.8)
    ax1.set_ylabel("5x5 CV Mean MAPE (%)", fontsize=9.3)
    ax1.set_title("(a) Clean & Shell-Valid 5x5 CV (25 Folds)", fontsize=9.8)
    ax1.grid(True, axis="y", ls=":", alpha=0.5); ax1.legend(fontsize=7.8)

    b2_cats = ["Fair Plain ANN", "Old max_Qz\nPrior", "Fixed Outer-Skin\nPrior"]
    b2_vals = [df_cv_i.loc["ModelB2_Clean_OldMaxQzPrior", "ANN_Stress_MAPE"],
               df_cv_i.loc["ModelB2_Clean_OldMaxQzPrior", "Prior_Stress_MAPE"],
               df_cv_i.loc["ModelB2_Clean_OuterSkinPrior", "Prior_Stress_MAPE"]]
    bars = ax2.bar(np.arange(3), b2_vals, width=0.52, color=["#aaaaaa", "#d62728", "#2ca02c"], edgecolor="k", lw=0.7)
    for b_rect, v in zip(bars, b2_vals):
        ax2.text(b_rect.get_x() + b_rect.get_width()/2, v + 0.3, f"{v:.2f}%", ha="center", fontsize=8.8, fontweight="bold")
    ax2.set_xticks(np.arange(3)); ax2.set_xticklabels(b2_cats, fontsize=8.3)
    ax2.set_ylabel("Model B2 Stress-Target MAPE (%)", fontsize=9.3)
    ax2.set_title("(b) Model B2 Stress-Prior Diagnosis & Fix", fontsize=9.8)
    ax2.grid(True, axis="y", ls=":", alpha=0.5)

    x3 = np.arange(len(df_ood_out))
    ax3.bar(x3 - 0.19, df_ood_out["f1_Base_err_pct"], width=0.38, color="#d62728", alpha=0.85, label="Base (360 plates)")
    ax3.bar(x3 + 0.19, df_ood_out["f1_AL_err_pct"],   width=0.38, color="#2ca02c", alpha=0.90, label="+12 Large-Hole AL")
    ax3.axhline(0.0, color="k", lw=0.8)
    ax3.axhline(3.0, color="gray", ls="--", lw=0.8); ax3.axhline(-3.0, color="gray", ls="--", lw=0.8)
    ax3.set_xticks(x3)
    ax3.set_xticklabels([f"P{i+1}\n{r['BC']}" for i, r in df_ood_out.iterrows()], fontsize=6.5, rotation=45)
    ax3.set_ylabel("OOD Frequency Error (%)", fontsize=9.3)
    ax3.set_title("(c) 15 Live OOD Plates: Base vs. Active Learning", fontsize=9.8)
    ax3.grid(True, axis="y", ls=":", alpha=0.5); ax3.legend(loc="lower left", fontsize=7.6)

    fig.suptitle("Phase U8 (ASME V&V 10): Clean Shell-Valid CV, Model B2 Prior Fix & Large-Hole OOD Active Learning", fontsize=10.4, y=0.99)
    plt.tight_layout()
    fig42 = os.path.join(FIG_DIR, "fig42_vv_phase_u8_clean_cv_b2prior_ood_al.png")
    plt.savefig(fig42, dpi=300)
    plt.close(fig)

    print(f"\nCompleted Phase U8 in {(time.time() - t_start)/60.0:.1f} min.", flush=True)
    print(f"Saved CSVs   -> {OUT_DIR}", flush=True)
    print(f"Saved bundle -> {al_bundle_path}", flush=True)
    print(f"Saved figure -> {fig42}", flush=True)