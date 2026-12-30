import os
import math
import time
from importlib.machinery import SourceFileLoader
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold
from ansys.mapdl.core import launch_mapdl

import config as cfg
import emulator_core as ec

WORK_DIR = os.path.join(str(cfg.WORK_DIR), f"vv_phase_u14_{int(time.time())}")
OUT_DIR = os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u14_audit")
FIG_DIR = str(cfg.FIG_DIR)
os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

m48 = SourceFileLoader("m48", os.path.join(str(cfg.BASE_DIR), "48_vv_clean_stress_cv_and_ood.py")).load_module()
m49 = SourceFileLoader("m49", os.path.join(str(cfg.BASE_DIR), "49_vv_strength_buckling_nonlinear_thermal.py")).load_module()
m51 = SourceFileLoader("m51", os.path.join(str(cfg.BASE_DIR), "51_vv_interlaminar_validity_and_cutout_audit.py")).load_module()


def _unpack_u7(res):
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




def solve_signed_pure_shear_buckling(mapdl, a_over_h, sign_load=+1.0, h_m=0.005, cf=0.60, n_pow=2.0):
    """
    Live ANSYS SHELL281 signed pure-shear buckling verification (NO abs() hack!).
    Applies signed edge shear N0 = sign_load * 1000 N/m, extracts 6 signed buckling modes
    closest to 0, selects the smallest STRICTLY POSITIVE critical multiplier lam_pos > 0,
    and reads signed reference skin stresses (no abs on principal stresses).
    """
    a_m = a_over_h * h_m
    b_m = a_m
    r_m = 0.10 * a_m  # D/a = 0.20
    N0_mag = 1000.0
    N0_signed = sign_load * N0_mag

    m49.setup_modelC_shell(mapdl, a_m, b_m, h_m, r_m, cf=cf, n_pow=n_pow, n_div=24)
    mapdl.prep7()
    mapdl.keyopt(1, 8, 2)
    m49.setup_buckling_bcs_and_load(mapdl, "SSSS-M", "pure_shear", a_m, b_m, N0_signed)
    mapdl.finish()

    # Step 1: Prestressed linear static at signed N0
    mapdl.slashsolu()
    mapdl.antype("STATIC")
    mapdl.pstres("ON")
    mapdl.solve()
    mapdl.finish()

    # Read exact signed reference stresses (excluding 2h corners)
    mapdl.post1(); mapdl.set(1, 1); mapdl.rsys(0)
    coords = mapdl.mesh.nodes
    r_ex = min(2.0 * h_m, 0.15 * min(a_m, b_m))
    in_mask = np.ones(len(coords), dtype=bool)
    for cx0, cy0 in ((0.0, 0.0), (a_m, 0.0), (0.0, b_m), (a_m, b_m)):
        in_mask &= (np.hypot(coords[:, 0] - cx0, coords[:, 1] - cy0) > r_ex)

    mapdl.layer(22); mapdl.shell("TOP")
    s1_cer_ref = float(np.max(mapdl.post_processing.nodal_principal_stress("1")[in_mask])) / 1e6
    s3_cer_ref = float(np.min(mapdl.post_processing.nodal_principal_stress("3")[in_mask])) / 1e6  # negative = comp
    mapdl.layer(1); mapdl.shell("BOT")
    eqv_al_ref = float(np.max(mapdl.post_processing.nodal_eqv_stress()[in_mask])) / 1e6
    mapdl.finish()

    # First-failure load under signed shear (using positive tension s1 > 0, comp -s3 > 0, Al eqv > 0)
    f_cer_t = max(s1_cer_ref, 0.0) / cfg.MATERIAL_LIMITS["Al2O3_tensile_MPa"]
    f_cer_c = max(-s3_cer_ref, 0.0) / cfg.MATERIAL_LIMITS["Al2O3_comp_MPa"]
    f_al_y = max(eqv_al_ref, 0.0) / cfg.MATERIAL_LIMITS["Al_yield_MPa"]
    f_max = max(f_cer_t, f_cer_c, f_al_y, 1e-12)
    N_fail_kN_m = (N0_mag / f_max) / 1e3
    fail_mode = "Cer_Tension" if f_cer_t == f_max else ("Al_Yield" if f_al_y == f_max else "Cer_Comp")

    # Step 2: Extract 6 signed buckling modes closest to 0 (finds both -lam and +lam pairs)
    mapdl.slashsolu()
    mapdl.antype("BUCKLE")
    mapdl.bucopt("LANB", 6, 0.0)
    mapdl.mxpand(6)
    mapdl.solve()
    mapdl.finish()

    mapdl.post1()
    lams = []
    for m_i in range(1, 7):
        lams.append(float(mapdl.get(f"LM{m_i}", "MODE", m_i, "FREQ")))
    mapdl.finish()

    pos_lams = sorted([v for v in lams if v > 0.0])
    neg_lams = sorted([v for v in lams if v < 0.0], reverse=True)
    assert len(pos_lams) >= 1, f"No positive pure-shear buckling eigenvalue found! modes={lams}"
    lam_pos = pos_lams[0]
    lam_neg = neg_lams[0] if neg_lams else np.nan
    N_cr_pos_kN_m = (lam_pos * N0_mag) / 1e3

    # Signed stresses scaled linearly to strictly positive buckling load +lam_pos * N0
    cer_s1_at_ncr = s1_cer_ref * lam_pos
    cer_s3_at_ncr = s3_cer_ref * lam_pos
    al_eqv_at_ncr = eqv_al_ref * lam_pos

    return {
        "BC": "SSSS-M", "LoadCase": "pure_shear", "Shear_Sign": "+tau" if sign_load > 0 else "-tau",
        "a_over_h": a_over_h, "a_mm": round(a_m * 1e3, 1),
        "All_6_Modes": ";".join(f"{v:.2f}" for v in lams),
        "Lam_Pos_Min": round(lam_pos, 3), "Lam_Neg_Max": round(lam_neg, 3) if not np.isnan(lam_neg) else np.nan,
        "N_cr_pos_kN_m": round(N_cr_pos_kN_m, 2),
        "N_fail_kN_m": round(N_fail_kN_m, 2),
        "N_allow_kN_m": round(min(N_cr_pos_kN_m, N_fail_kN_m), 2),
        "Ratio_Ncr_to_Nfail": round(N_cr_pos_kN_m / N_fail_kN_m, 3),
        "Fail_Mode": fail_mode,
        "Governing": "Buckling" if N_cr_pos_kN_m < N_fail_kN_m else "Strength",
        "Cer_s1_at_Ncr_MPa": round(cer_s1_at_ncr, 1),
        "Cer_s3_at_Ncr_MPa": round(cer_s3_at_ncr, 1),
        "Al_eqv_at_Ncr_MPa": round(al_eqv_at_ncr, 1),
    }


def solve_thermal_buckling_at_dT(mapdl, dT_hot, a_mm=100.0, b_mm=100.0, h_mm=5.0, cf=0.60, n_grad=2.0, d_hole_mm=20.0, h_conv=1000.0):
    """
    Build unified 300 K-anchored convective k(T) SHELL281 model at dT_hot and return
    (lam_1_pos, dT_eff_est = lam_1 * dT_hot, T_Al_max_K, s_Al_eqv_MPa).
    """
    a, b, h, r = a_mm * 1e-3, b_mm * 1e-3, h_mm * 1e-3, 0.5 * d_hole_mm * 1e-3
    t_skin, t_core = 0.5 * (1.0 - cf) * h, cf * h
    z_bot, z1, z2, z_top = -0.5 * h, -0.5 * h + t_skin, 0.5 * h - t_skin, 0.5 * h
    raw = [(z_bot, z1, 0.0)]
    for i in range(20):
        za = z1 + i * (t_core / 20.0)
        zb = za + (t_core / 20.0)
        vc = ((0.5 * (za + zb) - z1) / max(t_core, 1e-12)) ** n_grad
        raw.append((za, zb, float(vc)))
    raw.append((z2, z_top, 1.0))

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
    mapdl.et(1, "SHELL281"); mapdl.keyopt(1, 8, 2)
    mapdl.sectype(1, "SHELL", "", "TB22")
    mapdl.tref(cfg.T_REF_K)
    for idx, (zb, zt, vc) in enumerate(raw, 1):
        mp = cfg.material_props_T(T_mid[idx - 1], vc)
        alpx_eff = mp["eps_th"] / max(dT_hot, 1e-6)
        mapdl.mp("EX", idx, mp["E_Pa"]); mapdl.mp("PRXY", idx, mp["nu"]); mapdl.mp("DENS", idx, mp["rho_kgm3"])
        mapdl.mp("ALPX", idx, alpx_eff)
        mapdl.secdata(zt - zb, idx, 0.0, 3)
    mapdl.secoffset("MID")

    mapdl.rectng(0.0, a, 0.0, b); mapdl.cyl4(0.5 * a, 0.5 * b, r); mapdl.asba(1, 2)
    mapdl.lsel("S", "LOC", "X", 0.5 * a - r - 1e-4, 0.5 * a + r + 1e-4)
    mapdl.lsel("R", "LOC", "Y", 0.5 * b - r - 1e-4, 0.5 * b + r + 1e-4)
    mapdl.lesize("ALL", "", "", 12); mapdl.lsel("ALL")
    mapdl.esize(min(a, b) / 24.0)
    mapdl.mshape(0, "2D"); mapdl.mshkey(0); mapdl.amesh("ALL"); mapdl.nsel("ALL")

    tol = 1e-6
    mapdl.nsel("S", "LOC", "X", -tol, tol); mapdl.nsel("A", "LOC", "X", a - tol, a + tol)
    mapdl.d("ALL", "UX", 0.0); mapdl.d("ALL", "UY", 0.0); mapdl.d("ALL", "UZ", 0.0); mapdl.d("ALL", "ROTX", 0.0)
    mapdl.nsel("S", "LOC", "Y", -tol, tol); mapdl.nsel("A", "LOC", "Y", b - tol, b + tol)
    mapdl.d("ALL", "UX", 0.0); mapdl.d("ALL", "UY", 0.0); mapdl.d("ALL", "UZ", 0.0); mapdl.d("ALL", "ROTY", 0.0)
    mapdl.nsel("ALL"); mapdl.finish()

    mapdl.slashsolu(); mapdl.antype("STATIC"); mapdl.pstres("ON")
    mapdl.bf("ALL", "TEMP", cfg.T_REF_K + dT_hot)
    mapdl.solve(); mapdl.finish()

    mapdl.post1(); mapdl.set(1, 1); mapdl.rsys(0); mapdl.layer(1); mapdl.shell("BOT")
    coords = mapdl.mesh.nodes
    r_ex = min(2.0 * h, 0.15 * min(a, b))
    in_mask = np.ones(len(coords), dtype=bool)
    for cx0, cy0 in ((0.0, 0.0), (a, 0.0), (0.0, b), (a, b)):
        in_mask &= (np.hypot(coords[:, 0] - cx0, coords[:, 1] - cy0) > r_ex)
    s_al = float(np.max(mapdl.post_processing.nodal_eqv_stress()[in_mask])) / 1e6
    mapdl.finish()

    mapdl.slashsolu(); mapdl.antype("BUCKLE"); mapdl.bucopt("LANB", 2, 0.0); mapdl.solve(); mapdl.finish()
    mapdl.post1()
    lams = [float(mapdl.get(f"TB{k}", "MODE", k, "FREQ")) for k in (1, 2)]
    mapdl.finish()
    lam1 = min([v for v in lams if v > 0.0])
    return lam1, lam1 * dT_hot, float(T_mid[0]), s_al


def train_s1_head_10boot_and_cv(df_c):
    """
    Train explicit ceramic principal tensile stress (Top_Al2O3_s1_clean_MPa) surrogate:
    - 5-fold BC-stratified CV vs Plain ANN (using finite-sample conformal order statistic)
    - 10-bootstrap ensemble exported in weights_only=True format + JSON metadata
    """
    X, P = ec.build_mech_features_and_priors_modelC(df_c.to_dict(orient="records"))
    y_s1 = df_c["Top_Al2O3_s1_clean_MPa"].values.astype(np.float32).reshape(-1, 1)
    p_s1 = np.clip(P[:, 2:3], 1e-6, None).astype(np.float32)  # outer ceramic bending stress prior

    class S1Net(nn.Module):
        def __init__(self, in_d):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_d, 64), nn.SiLU(),
                nn.Linear(64, 64), nn.SiLU(),
                nn.Linear(64, 1),
            )
        def forward(self, x):
            return self.net(x)

    def _fit_one(Xtr, Ptr, Ytr, use_prior=True, seed=42, epochs=800):
        torch.manual_seed(seed); np.random.seed(seed)
        mu = Xtr.mean(axis=0, keepdims=True); sd = Xtr.std(axis=0, keepdims=True) + 1e-6
        xn = torch.tensor((Xtr - mu) / sd, dtype=torch.float32)
        lP = torch.tensor(np.log(np.clip(Ptr, 1e-12, None)), dtype=torch.float32)
        lY = torch.tensor(np.log(np.clip(Ytr, 1e-12, None)), dtype=torch.float32)
        net = S1Net(Xtr.shape[1])
        opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
        for _ in range(epochs):
            opt.zero_grad()
            pred = (lP + net(xn)) if use_prior else net(xn)
            loss = ((pred - lY) ** 2).mean()
            loss.backward(); opt.step()
        net.eval()
        def _pred(Xe, Pe):
            with torch.no_grad():
                xte = torch.tensor((Xe - mu) / sd, dtype=torch.float32)
                lpe = torch.tensor(np.log(np.clip(Pe, 1e-12, None)), dtype=torch.float32)
                return np.exp(((lpe + net(xte)) if use_prior else net(xte)).numpy())
        return net, mu, sd, _pred

    # 1. 5-fold CV (PINN prior vs Plain ANN)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_pinn = np.zeros_like(y_s1); oof_ann = np.zeros_like(y_s1)
    for k, (tr, te) in enumerate(skf.split(X, df_c["BC"].values)):
        _, _, _, fp = _fit_one(X[tr], p_s1[tr], y_s1[tr], use_prior=True, seed=500 + k)
        _, _, _, fa = _fit_one(X[tr], p_s1[tr], y_s1[tr], use_prior=False, seed=500 + k)
        oof_pinn[te] = fp(X[te], p_s1[te])
        oof_ann[te] = fa(X[te], p_s1[te])

    err_p = (oof_pinn[:, 0] - y_s1[:, 0]) / y_s1[:, 0] * 100.0
    err_a = (oof_ann[:, 0] - y_s1[:, 0]) / y_s1[:, 0] * 100.0
    r2_p = 1.0 - np.sum((oof_pinn[:, 0] - y_s1[:, 0]) ** 2) / np.sum((y_s1[:, 0] - y_s1[:, 0].mean()) ** 2)
    r2_a = 1.0 - np.sum((oof_ann[:, 0] - y_s1[:, 0]) ** 2) / np.sum((y_s1[:, 0] - y_s1[:, 0].mean()) ** 2)

    # 2. 10-bootstrap conformal ensemble with EXACT finite-sample order statistic (method='higher')
    # Hold out 60 stratified calibration plates, fit 10 bootstraps on 300, calibrate q_fin, then refit on all 360
    skf_cal = StratifiedKFold(n_splits=6, shuffle=True, random_state=77)
    tr_idx, cal_idx = next(skf_cal.split(X, df_c["BC"].values))
    rng = np.random.default_rng(202614)
    cal_preds = []
    for b_i in range(10):
        boot = rng.choice(tr_idx, size=len(tr_idx), replace=True)
        _, _, _, fb = _fit_one(X[boot], p_s1[boot], y_s1[boot], use_prior=True, seed=600 + b_i, epochs=750)
        cal_preds.append(fb(X[cal_idx], p_s1[cal_idx])[:, 0])
    cal_preds = np.stack(cal_preds, axis=0)
    cal_mu = np.mean(cal_preds, axis=0)
    cal_sd = np.maximum(np.std(cal_preds, axis=0, ddof=1), 1e-4)
    scores = np.abs(y_s1[cal_idx, 0] - cal_mu) / cal_sd
    n_cal = len(cal_idx)
    q_level = min(1.0, math.ceil((n_cal + 1) * 0.95) / n_cal)
    q_fin = float(np.quantile(scores, q_level, method="higher"))

    # Refit final 10-bootstrap production ensemble on all 360 plates
    members_w = {}
    members_meta = []
    for b_i in range(10):
        boot = rng.choice(np.arange(len(X)), size=len(X), replace=True)
        net, mu, sd, _ = _fit_one(X[boot], p_s1[boot], y_s1[boot], use_prior=True, seed=700 + b_i, epochs=800)
        for k_w, v_w in net.state_dict().items():
            members_w[f"m{b_i}.{k_w}"] = v_w.cpu()
        members_meta.append({"mu": [float(v) for v in mu.ravel()], "sd": [float(v) for v in sd.ravel()]})

    cv_summary = {
        "PINN_MAPE_pct": round(float(np.mean(np.abs(err_p))), 2),
        "PINN_P95_pct": round(float(np.percentile(np.abs(err_p), 95)), 2),
        "PINN_R2": round(float(r2_p), 4),
        "ANN_MAPE_pct": round(float(np.mean(np.abs(err_a))), 2),
        "ANN_P95_pct": round(float(np.percentile(np.abs(err_a), 95)), 2),
        "ANN_R2": round(float(r2_a), 4),
        "n_cal": n_cal, "q_level_finite": round(q_level, 4), "q_conf_finite_higher": round(q_fin, 4),
    }
    return cv_summary, oof_pinn[:, 0], y_s1[:, 0], cal_mu, cal_sd, y_s1[cal_idx, 0], q_fin, members_w, members_meta


if __name__ == "__main__":
    t0 = time.time()
    print("=== PHASE U14-A: SIGNED PURE-SHEAR BUCKLING, EXTRA THICK 3D, T-UPDATED THERMAL BUCKLING & EXPLICIT s1 CONFORMAL HEAD ===", flush=True)

    p_sh = os.path.join(OUT_DIR, "pure_shear_signed_buckling_verified.csv")
    p_t3 = os.path.join(OUT_DIR, "thick_modelC_extra_3d_validity.csv")
    p_tb = os.path.join(OUT_DIR, "incremental_T_updated_thermal_buckling.csv")

    if not all(os.path.exists(p) for p in (p_sh, p_t3, p_tb)):
        mapdl = launch_mapdl(
            run_location=WORK_DIR, nproc=2, additional_switches="-smp -m 2048 -db 1024",
            start_timeout=90, override=True, cleanup_on_exit=True,
        )
        try:
            # ------------------------------------------------------------------
            # PART 1: U14-1 — LIVE SIGNED PURE-SHEAR BUCKLING (+tau AND -tau)
            # ------------------------------------------------------------------
            if not os.path.exists(p_sh):
                print("\n=== PART 1: LIVE SIGNED PURE-SHEAR BUCKLING (+tau AND -tau, ZERO abs() HACK) ===", flush=True)
                sh_rows = []
                for ah in (20, 60):
                    for sgn in (+1.0, -1.0):
                        res = solve_signed_pure_shear_buckling(mapdl, ah, sign_load=sgn)
                        sh_rows.append(res)
                        print(f"  [a/h={ah:2d} {res['Shear_Sign']:4s}] lam_pos={res['Lam_Pos_Min']:8.2f} | lam_neg={res['Lam_Neg_Max']:8.2f} | "
                              f"N_cr+={res['N_cr_pos_kN_m']:8.2f} vs N_fail={res['N_fail_kN_m']:6.2f} kN/m -> Ratio={res['Ratio_Ncr_to_Nfail']:.3f} ({res['Governing']}) | "
                              f"s1={res['Cer_s1_at_Ncr_MPa']:7.1f} / s3={res['Cer_s3_at_Ncr_MPa']:8.1f} MPa", flush=True)
                df_sh = pd.DataFrame(sh_rows)
                df_sh.to_csv(p_sh, index=False)

                # Update U4 strength_vs_buckling_envelope.csv cleanly with true positive signed +tau eigenvalues
                p_u4_sb = os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u4_audit", "strength_vs_buckling_envelope.csv")
                df_u4 = pd.read_csv(p_u4_sb)
                for ah in (20, 60):
                    rw = df_sh[(df_sh["a_over_h"] == ah) & (df_sh["Shear_Sign"] == "+tau")].iloc[0]
                    mask = (df_u4["LoadCase"] == "pure_shear") & (df_u4["a_over_h"] == ah)
                    df_u4.loc[mask, "N_cr_kN_m"] = rw["N_cr_pos_kN_m"]
                    df_u4.loc[mask, "N_cr_abs_kN_m"] = rw["N_cr_pos_kN_m"]
                    df_u4.loc[mask, "N_fail_kN_m"] = rw["N_fail_kN_m"]
                    df_u4.loc[mask, "N_allow_kN_m"] = rw["N_allow_kN_m"]
                    df_u4.loc[mask, "Ratio_Ncr_to_Nfail"] = rw["Ratio_Ncr_to_Nfail"]
                    df_u4.loc[mask, "Fail_Mode"] = rw["Fail_Mode"]
                    df_u4.loc[mask, "Governing"] = rw["Governing"]
                    df_u4.loc[mask, "Al_eqv_at_Ncr_MPa"] = rw["Al_eqv_at_Ncr_MPa"]
                    df_u4.loc[mask, "Cer_s1_at_Ncr_MPa"] = rw["Cer_s1_at_Ncr_MPa"]
                    df_u4.loc[mask, "Cer_comp_at_Ncr_MPa"] = round(-float(rw["Cer_s3_at_Ncr_MPa"]), 1)
                df_u4.to_csv(p_u4_sb, index=False)
                print("  [Updated] strength_vs_buckling_envelope.csv with verified positive signed pure-shear eigenvalues.", flush=True)

            # ------------------------------------------------------------------
            # PART 2: U14-9 — TWO EXTRA THICK MODEL C (a/h=7.0) 3D SOLID186 CHECKS
            # ------------------------------------------------------------------
            if not os.path.exists(p_t3):
                print("\n=== PART 2: EXTRA THICK MODEL C (a/h=7.0) 3D SOLID186 CHECKS (CFFF & D/a=0.35) ===", flush=True)
                lay_c7 = m51.to_5tuple_layers(cfg.build_modelC_layers(0.010, 0.60, 2.0), 0.010)
                t3_specs = [
                    ("ModelC_ah7p0_CFFF",       0.070, 0.070, 0.010, 0.014, "CFFF"),
                    ("ModelC_ah7p0_Da035_SSSS", 0.070, 0.070, 0.010, 0.0245, "SSSS-M"),
                ]
                t3_rows = []
                for lbl, am, bm, hm, dm, bc in t3_specs:
                    f_s, w_s, s_s = _unpack_u7(m51.solve_shell281_u7(mapdl, am, bm, 0.5 * dm, lay_c7, bc=bc, load_n=1000.0, n_div=24))
                    f_3, w_3, s_3 = _unpack_u7(m51.solve_solid186_u7(mapdl, am, bm, 0.5 * dm, lay_c7, bc=bc, load_n=1000.0, n_th_q=8, n_rad=10))
                    ef = (f_s - f_3) / f_3 * 100.0
                    ew = (w_s - w_3) / w_3 * 100.0
                    es = (s_s - s_3) / s_3 * 100.0
                    ok = (abs(ef) <= 2.0) and (abs(ew) <= 2.0) and (abs(es) <= 10.0)
                    t3_rows.append({
                        "Case": lbl, "BC": bc, "a_over_h": 7.0, "d_over_a": round(dm / am, 3),
                        "f1_SHELL": round(f_s, 1), "f1_3D": round(f_3, 1), "df1_pct": round(ef, 2),
                        "w_SHELL_um": round(w_s, 3), "w_3D_um": round(w_3, 3), "dw_pct": round(ew, 2),
                        "s_SHELL_MPa": round(s_s, 2), "s_3D_MPa": round(s_3, 2), "ds_pct": round(es, 2),
                        "Valid_All_Gates": ok,
                    })
                    print(f"  [{lbl:24s}] df1={ef:+.2f}% | dw={ew:+.2f}% | ds_rim={es:+.2f}% | PASS={ok}", flush=True)
                pd.DataFrame(t3_rows).to_csv(p_t3, index=False)

            # ------------------------------------------------------------------
            # PART 3: U14-12 — INCREMENTAL T-UPDATED THERMAL BUCKLING CONTINUATION
            # ------------------------------------------------------------------
            if not os.path.exists(p_tb):
                print("\n=== PART 3: LINEAR PROPORTIONAL vs T-UPDATED INCREMENTAL THERMAL BUCKLING ===", flush=True)
                tb_rows = []
                # Evaluate proportional linear estimate from dT=35 K, then iterate dT_est until lam(dT_est) -> 1.0
                dT_curr = 35.0
                lam_lin35 = None
                for it in range(6):
                    lam_i, dT_next, T_al_i, s_al_i = solve_thermal_buckling_at_dT(mapdl, dT_curr)
                    if it == 0:
                        lam_lin35 = dT_next
                    tb_rows.append({
                        "Iter": it, "Eval_dT_hot_K": round(dT_curr, 2), "Lambda_1": round(lam_i, 4),
                        "Implied_dT_cr_K": round(dT_next, 2), "T_Al_max_K": round(T_al_i, 2),
                        "Al_eqv_at_Eval_MPa": round(s_al_i, 1),
                    })
                    print(f"  [Iter {it}] Eval dT={dT_curr:6.2f} K -> lam1={lam_i:.4f} -> dT_cr_est={dT_next:6.2f} K | T_Al={T_al_i:5.1f} K | s_Al={s_al_i:6.1f} MPa", flush=True)
                    if abs(lam_i - 1.0) < 0.005:
                        break
                    dT_curr = min(dT_next, 600.0)
                df_tb = pd.DataFrame(tb_rows)
                df_tb.to_csv(p_tb, index=False)
                dT_lin = float(df_tb.iloc[0]["Implied_dT_cr_K"])
                dT_upd = float(df_tb.iloc[-1]["Implied_dT_cr_K"])
                print(f"  [Summary] Proportional from 35K: {dT_lin:.1f} K vs T-updated tangent: {dT_upd:.1f} K (shift {(dT_upd-dT_lin)/dT_lin*100:+.2f}%; note Al already yields ~50 K << dT_cr)", flush=True)
        finally:
            mapdl.exit()
    else:
        print("[Resume] Loaded Parts 1-3 ANSYS U14 audit CSVs from disk.", flush=True)

    df_sh = pd.read_csv(p_sh)
    df_t3 = pd.read_csv(p_t3)
    df_tb = pd.read_csv(p_tb)

    # --------------------------------------------------------------------------
    # PART 4: U14-5 & U14-10 — EXPLICIT s1 SURROGATE + FINITE-SAMPLE CONFORMAL + TRUE FALSE-SAFE RATE
    # --------------------------------------------------------------------------
    print("\n=== PART 4: EXPLICIT CERAMIC s1 SURROGATE (FINITE-SAMPLE CONFORMAL) & TRUE FAILURE FALSE-SAFE RATE ===", flush=True)
    df_c = pd.read_csv(os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u13_audit", "ModelC_validity_tagged_u13.csv"))
    s1_sum, oof_s1, y_s1_true, cal_mu, cal_sd, cal_y, q_fin, s1_weights, s1_meta = train_s1_head_10boot_and_cv(df_c)
    pd.DataFrame([s1_sum]).to_csv(os.path.join(OUT_DIR, "ceramic_s1_cv_and_finite_conformal.csv"), index=False)
    print(f"  [Ceramic s1 5-fold CV] PINN MAPE={s1_sum['PINN_MAPE_pct']:.2f}% (P95={s1_sum['PINN_P95_pct']:.2f}%, R2={s1_sum['PINN_R2']:.4f}) "
          f"vs Plain ANN MAPE={s1_sum['ANN_MAPE_pct']:.2f}% (R2={s1_sum['ANN_R2']:.4f})", flush=True)
    print(f"  [Finite-Sample Conformal] n_cal={s1_sum['n_cal']} | order-stat level={s1_sum['q_level_finite']:.4f} | q_higher={s1_sum['q_conf_finite_higher']:.4f}", flush=True)

    # Save weights_only=True s1 head & metadata (for Step U14-B bundling into results/safe_bundles/)
    torch.save(s1_weights, os.path.join(OUT_DIR, "ceramic_s1_10boot_weights.pt"))
    import json
    with open(os.path.join(OUT_DIR, "ceramic_s1_10boot_meta.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump({
            "in_dim": int(s1_weights["m0.net.0.weight"].shape[1]), "target": "Top_Al2O3_s1_clean_MPa", "n_members": 10,
            "q_conf_finite_higher": s1_sum["q_conf_finite_higher"],
            "n_cal": s1_sum["n_cal"], "cv_mape_pct": s1_sum["PINN_MAPE_pct"],
            "members": s1_meta,
        }, fh, indent=2, sort_keys=True)

    # True failure-classification false-safe rate on:
    # (A) Feasible 60-plate thermal dataset (SF_Al >= 1.5 classification using T-dependent yield)
    df_th = pd.read_csv(os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u9_audit", "feasible_convective_thermo_60plates_ansys.csv")).dropna(subset=["f1_T_Hz", "Al_th_eqv_MPa"]).reset_index(drop=True)
    rows_th = df_th.to_dict(orient="records")
    Xt, Pt, _ = ec.build_feasible_thermo_features_and_priors(rows_th)
    Yt = df_th[["f1_T_Hz", "Al_th_eqv_MPa", "Cer_th_comp_MPa", "dT_cr_K"]].values.astype(np.float32)
    skf_t = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_al_th = np.zeros(len(df_th))
    strat_t = (df_th["dT_hot_K"] > 35.0).astype(int).values
    for k, (tr, te) in enumerate(skf_t.split(Xt, strat_t)):
        torch.manual_seed(800 + k); np.random.seed(800 + k)
        mu = Xt[tr].mean(axis=0, keepdims=True); sd = Xt[tr].std(axis=0, keepdims=True) + 1e-6
        xn = torch.tensor((Xt[tr] - mu) / sd, dtype=torch.float32)
        lP = torch.tensor(np.log(np.clip(Pt[tr], 1e-12, None)), dtype=torch.float32)
        lY = torch.tensor(np.log(np.clip(Yt[tr], 1e-12, None)), dtype=torch.float32)
        net = ec.make_feasible_thermo_net(Xt.shape[1], 4)
        opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
        for _ in range(900):
            opt.zero_grad()
            loss = ((lP + net(xn) - lY) ** 2).mean()
            loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            xte = torch.tensor((Xt[te] - mu) / sd, dtype=torch.float32)
            lpe = torch.tensor(np.log(np.clip(Pt[te], 1e-12, None)), dtype=torch.float32)
            oof_al_th[te] = np.exp((lpe + net(xte)).numpy())[:, 1]

    # T-dependent Al allowable for SF >= 1.5
    al_allow_15 = np.array([cfg.material_props_T(float(T), 0.0)["yield_Al_MPa"] / 1.5 for T in df_th["T_Al_max_K"]])
    true_unsafe_th = Yt[:, 1] > al_allow_15
    n_unsafe_th = int(true_unsafe_th.sum())
    pred_safe_raw = oof_al_th <= al_allow_15
    pred_safe_p95 = (oof_al_th * 1.0536) <= al_allow_15  # 5.36% OOF P95 safety buffer from U13
    fs_raw_th = int((pred_safe_raw & true_unsafe_th).sum())
    fs_p95_th = int((pred_safe_p95 & true_unsafe_th).sum())

    # (B) Ceramic s1 calibration set: true unsafe = s1 > 30 MPa (high-stress screening gate)
    thr_s1 = 30.0
    true_unsafe_s1 = cal_y > thr_s1
    n_unsafe_s1 = int(true_unsafe_s1.sum())
    fs_s1_mean = int(((cal_mu <= thr_s1) & true_unsafe_s1).sum())
    fs_s1_ucb = int((((cal_mu + q_fin * cal_sd) <= thr_s1) & true_unsafe_s1).sum())

    fs_rows = [
        {"Task": "Thermal_SF15_Raw_Mean", "N_total": len(df_th), "N_true_unsafe": n_unsafe_th,
         "False_Safe_Count": fs_raw_th, "False_Safe_Rate_pct": round(100.0 * fs_raw_th / max(n_unsafe_th, 1), 2)},
        {"Task": "Thermal_SF15_With_P95_Margin", "N_total": len(df_th), "N_true_unsafe": n_unsafe_th,
         "False_Safe_Count": fs_p95_th, "False_Safe_Rate_pct": round(100.0 * fs_p95_th / max(n_unsafe_th, 1), 2)},
        {"Task": "Ceramic_s1_gt30MPa_Mean", "N_total": len(cal_y), "N_true_unsafe": n_unsafe_s1,
         "False_Safe_Count": fs_s1_mean, "False_Safe_Rate_pct": round(100.0 * fs_s1_mean / max(n_unsafe_s1, 1), 2)},
        {"Task": "Ceramic_s1_gt30MPa_FiniteConformal_UCB95", "N_total": len(cal_y), "N_true_unsafe": n_unsafe_s1,
         "False_Safe_Count": fs_s1_ucb, "False_Safe_Rate_pct": round(100.0 * fs_s1_ucb / max(n_unsafe_s1, 1), 2)},
    ]
    df_fs = pd.DataFrame(fs_rows)
    df_fs.to_csv(os.path.join(OUT_DIR, "true_failure_classification_falsesafe.csv"), index=False)
    print(df_fs.to_string(index=False), flush=True)

    # --------------------------------------------------------------------------
    # FIGURE 46: PHASE U14 SUMMARY
    # --------------------------------------------------------------------------
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(13.6, 9.2))

    # (a) Signed pure-shear buckling (+tau vs -tau) vs first-failure load
    x1 = np.arange(len(df_sh))
    ax1.bar(x1 - 0.18, df_sh["N_cr_pos_kN_m"], width=0.36, color="#1f77b4", edgecolor="k", lw=0.6, label="Signed +N_cr (kN/m)")
    ax1.bar(x1 + 0.18, df_sh["N_fail_kN_m"], width=0.36, color="#d62728", edgecolor="k", lw=0.6, label="First-Failure N_fail (kN/m)")
    ax1.set_yscale("log")
    ax1.set_xticks(x1); ax1.set_xticklabels([f"a/h={int(r.a_over_h)}\n({r.Shear_Sign})" for r in df_sh.itertuples()], fontsize=8.5)
    ax1.set_ylabel("In-Plane Shear Load (kN/m, log)", fontsize=9.2)
    ax1.set_title("(a) Signed Pure-Shear Buckling (+tau / -tau, Zero abs())", fontsize=9.8)
    ax1.legend(fontsize=7.8); ax1.grid(True, axis="y", ls=":", alpha=0.5)

    # (b) Thick Model C (a/h=7.0) 3D SOLID186 errors across 4 cases (U12 + U14)
    df_u12_3d = pd.read_csv(os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u12_audit", "thick_modelC_B2_3d_validity.csv"))
    df_u12_c = df_u12_3d[df_u12_3d["Case"].str.contains("ModelC")].copy()
    lbls_3d = [f"SSSS-M\n(D/a=0.20)", f"CCCC\n(D/a=0.20)", "CFFF\n(D/a=0.20)", "SSSS-M\n(D/a=0.35)"]
    df1_v = [abs(float(df_u12_c.iloc[0]["df1_pct"])), abs(float(df_u12_c.iloc[1]["df1_pct"])), abs(float(df_t3.iloc[0]["df1_pct"])), abs(float(df_t3.iloc[1]["df1_pct"]))]
    dw_v = [abs(float(df_u12_c.iloc[0]["dw_pct"])), abs(float(df_u12_c.iloc[1]["dw_pct"])), abs(float(df_t3.iloc[0]["dw_pct"])), abs(float(df_t3.iloc[1]["dw_pct"]))]
    ds_v = [abs(float(df_u12_c.iloc[0]["dsRim_pct"])), abs(float(df_u12_c.iloc[1]["dsRim_pct"])), abs(float(df_t3.iloc[0]["ds_pct"])), abs(float(df_t3.iloc[1]["ds_pct"]))]
    x2 = np.arange(4); w2 = 0.25
    ax2.bar(x2 - w2, df1_v, width=w2, color="#1f77b4", edgecolor="k", lw=0.5, label="|df1| (%)")
    ax2.bar(x2,      dw_v,  width=w2, color="#2ca02c", edgecolor="k", lw=0.5, label="|dw| (%)")
    ax2.bar(x2 + w2, ds_v,  width=w2, color="#ff7f0e", edgecolor="k", lw=0.5, label="|ds_rim| (%)")
    ax2.axhline(2.0, color="#1f77b4", ls="--", lw=0.9, label="2% f1/w gate")
    ax2.axhline(10.0, color="#d62728", ls=":", lw=0.9, label="10% stress gate")
    ax2.set_xticks(x2); ax2.set_xticklabels(lbls_3d, fontsize=8.2)
    ax2.set_ylabel("SHELL281 vs SOLID186 |Error| (%)", fontsize=9.2)
    ax2.set_title("(b) Thick Model C (a/h = 7.0) 3D Audit (4 BCs/Cut-Outs)", fontsize=9.8)
    ax2.legend(fontsize=7.2, ncol=2); ax2.grid(True, axis="y", ls=":", alpha=0.5)

    # (c) Incremental T-updated thermal buckling continuation
    ax3.plot(df_tb["Iter"], df_tb["Implied_dT_cr_K"], "-o", lw=1.8, color="#9467bd", label="T-updated dT_cr estimate (K)")
    ax3.axhline(float(df_tb.iloc[0]["Implied_dT_cr_K"]), color="#ff7f0e", ls="--", lw=1.2, label=f"Proportional from 35K ({df_tb.iloc[0]['Implied_dT_cr_K']:.1f} K)")
    ax3.set_xlabel("Temperature-Update Continuation Iteration", fontsize=9.2)
    ax3.set_ylabel("Critical Thermal Buckling dT_cr (K)", fontsize=9.2)
    ax3.set_title("(c) Proportional vs. T-Updated Thermal Buckling", fontsize=9.8)
    ax3.legend(fontsize=7.8); ax3.grid(True, ls=":", alpha=0.5)

    # (d) Explicit Ceramic s1 (max principal tension) 5-fold CV parity
    ax4.scatter(y_s1_true, oof_s1, s=18, alpha=0.72, color="#1f77b4", edgecolors="none",
                label=f"PINN s1 head (MAPE={s1_sum['PINN_MAPE_pct']:.2f}%, R2={s1_sum['PINN_R2']:.4f})")
    lim_s1 = max(float(y_s1_true.max()), float(oof_s1.max())) * 1.05
    ax4.plot([0, lim_s1], [0, lim_s1], "k--", lw=1.1, label="Exact parity")
    ax4.set_xlabel("ANSYS Clean Ceramic s1 (MPa)", fontsize=9.2)
    ax4.set_ylabel("Out-of-Fold Predicted Ceramic s1 (MPa)", fontsize=9.2)
    ax4.set_title("(d) Explicit Brittle Ceramic s1 Surrogate (5-Fold CV)", fontsize=9.8)
    ax4.legend(fontsize=7.8); ax4.grid(True, ls=":", alpha=0.5)

    fig.suptitle("Phase U14 (ASME V&V 10): Signed Pure Shear, Thick 3D, T-Updated Buckling & Explicit s1 Head", fontsize=10.5, y=0.99)
    plt.tight_layout()
    fig46 = os.path.join(FIG_DIR, "fig46_vv_phase_u14_signed_shear_s1_thermobuck.png")
    plt.savefig(fig46, dpi=300)
    plt.close(fig)

    print(f"\nCompleted Phase U14-A in {(time.time() - t0)/60.0:.1f} min.", flush=True)
    print(f"Saved CSVs   -> {OUT_DIR}", flush=True)
    print(f"Saved figure -> {fig46}", flush=True)