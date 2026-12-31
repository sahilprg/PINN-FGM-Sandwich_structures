# [PHASE 0 AUDIT — SUPERSEDED / THERMAL SAFETY FROZEN]
# Retained for historical audit traceability only. The face-only SF>=1.5 thermal claims
# produced here are superseded because 22-layer KEYOPT(8)=2 auditing revealed graded-core
# compressive stresses with SF=0.82-0.86 under SSSS-I. See CLAIMS_LEDGER.md.

import os
import math
import time
from importlib.machinery import SourceFileLoader
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import qmc
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import r2_score, mean_absolute_percentage_error
import matplotlib.pyplot as plt
from ansys.mapdl.core import launch_mapdl

import config as cfg

WORK_DIR = os.path.join(str(cfg.WORK_DIR), f"vv_phase_u5_{int(time.time())}")
OUT_DIR = os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u5_audit")
FIG_DIR = str(cfg.FIG_DIR)
os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

m48 = SourceFileLoader("m48", os.path.join(str(cfg.BASE_DIR), "48_vv_clean_stress_cv_and_ood.py")).load_module()
m49 = SourceFileLoader("m49", os.path.join(str(cfg.BASE_DIR), "49_vv_strength_buckling_nonlinear_thermal.py")).load_module()

E_AL, E_CER = 70e9, 380e9
RHO_AL, RHO_CER = 2707.0, 3800.0
NU = 0.30
T_REF = 300.0
SIG_AL_Y = cfg.MATERIAL_LIMITS["Al_yield_MPa"]         # 275 MPa
SIG_CER_T = cfg.MATERIAL_LIMITS["Al2O3_tensile_MPa"]   # 300 MPa
SIG_CER_C = cfg.MATERIAL_LIMITS["Al2O3_comp_MPa"]      # 2200 MPa


def pick_col(df, cands):
    for c in cands:
        if c in df.columns:
            return c
    raise KeyError(f"None of {cands} in {list(df.columns)}")


def compute_mass_g(a_mm, b_mm, h_mm, cf, n_g, d_mm):
    a_m, b_m, h_m, d_m = a_mm * 1e-3, b_mm * 1e-3, h_mm * 1e-3, d_mm * 1e-3
    area_net = max(a_m * b_m - 0.25 * math.pi * (d_m ** 2), 1e-9)
    t_skin = 0.5 * (1.0 - cf) * h_m
    t_core = cf * h_m
    s_mids = (np.arange(20) + 0.5) / 20.0
    rho_core = float(np.mean(RHO_AL + (RHO_CER - RHO_AL) * (s_mids ** n_g)))
    m_bar = RHO_AL * t_skin + rho_core * t_core + RHO_CER * t_skin
    return area_net * m_bar * 1000.0


# ==============================================================================
# PART 1: BIAS-CORRECTED THERMAL BUCKLING (dT_cr) 5-FOLD STRATIFIED CV AUDIT
# ==============================================================================
def run_thermal_bias_audit():
    print("\n=== PART 1: BIAS-CORRECTED THERMAL dT_cr SURROGATE AUDIT (96 Plates, 5-Fold BC x Mode CV) ===", flush=True)
    p43 = os.path.join(str(cfg.RESULTS_DIR), "pinn_thermomechanical_modelC", "modelC_parametric_thermomechanical_dataset.csv")
    df = pd.read_csv(p43)
    ca = pick_col(df, ["a_mm", "a_m", "a"])
    cb = pick_col(df, ["b_mm", "b_m", "b"])
    ch = pick_col(df, ["h_mm", "h_m", "h"])
    cd = pick_col(df, ["d_hole_mm", "D_mm", "d_mm", "D_m", "d_m"])
    ccf = pick_col(df, ["core_frac", "cf", "Core_Frac"])
    cn = pick_col(df, ["n_grad", "n_pow", "n"])
    sa = 1e-3 if "mm" in ca.lower() else 1.0
    sb = 1e-3 if "mm" in cb.lower() else 1.0
    sh = 1e-3 if "mm" in ch.lower() else 1.0
    sd = 1e-3 if "mm" in cd.lower() else 1.0

    X_l, P_l, grp_l, y_l = [], [], [], []
    grp_names = sorted((df["BC"].astype(str) + "_" + df["Mode"].astype(str)).unique())
    g2i = {g: i for i, g in enumerate(grp_names)}

    for _, r in df.iterrows():
        a_m, b_m, h_m, d_m = float(r[ca]) * sa, float(r[cb]) * sb, float(r[ch]) * sh, float(r[cd]) * sd
        cf, n_g = float(r[ccf]), float(r[cn])
        bc, mode = str(r["BC"]), str(r["Mode"])
        g_id = g2i[f"{bc}_{mode}"]
        sec = cfg.compute_layered_section(cfg.build_modelC_layers(h_m, cf, n_g))
        # Analytical thermal buckling prior: N_th_unit ~ integral(E*alpha/(1-nu)) -> dT_cr_prior ~ k_bc*pi^2*D_eff/(b^2 * N_th_unit)
        # Approximate N_th_unit for unit uniform dT=1 K (and ~2x larger dT_cr for gradient)
        layers_1 = m49.solve_1d_convective_profile(h_m, cf, n_g, T_REF + 1.0, T_inf=T_REF, h_conv=1e9)[0]
        N_th_u = sum((zb - za) * Ei * ai / (1.0 - NU) * (Ti - T_REF) for za, zb, Ei, ai, _, _, Ti in layers_1)
        if mode == "uniform":
            N_th_u = sum((zb - za) * Ei * ai / (1.0 - NU) for za, zb, Ei, ai, _, _, _ in layers_1)
        k_bc = 2.0 if bc == "SSSS" else 5.3
        N_cr_th = k_bc * (math.pi ** 2) * sec["D_eff"] / (min(a_m, b_m) ** 2)
        dT_pr = max(N_cr_th / max(N_th_u, 1e-6), 10.0)
        dr = d_m / min(a_m, b_m)
        g_oh = [1.0 if g_id == j else 0.0 for j in range(len(grp_names))]
        X_l.append([math.log(a_m), math.log(b_m), math.log(h_m), a_m / b_m, h_m / min(a_m, b_m),
                    cf, math.log1p(n_g), dr, sec["z0"] / h_m] + g_oh)
        P_l.append(dT_pr)
        grp_l.append(g_id)
        y_l.append(float(r["dT_cr_K"]))

    X = np.asarray(X_l, dtype=np.float32)
    P = np.asarray(P_l, dtype=np.float32)
    grp = np.asarray(grp_l, dtype=np.int64)
    y = np.asarray(y_l, dtype=np.float32)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_raw = np.zeros_like(y)
    oof_cor = np.zeros_like(y)

    for fold, (tr, te) in enumerate(skf.split(X, grp)):
        torch.manual_seed(700 + fold)
        mu, sd_x = X[tr].mean(0, keepdims=True), X[tr].std(0, keepdims=True) + 1e-6
        xt = torch.tensor((X[tr] - mu) / sd_x, dtype=torch.float32)
        xe = torch.tensor((X[te] - mu) / sd_x, dtype=torch.float32)
        lpt = torch.tensor(np.log(P[tr]), dtype=torch.float32)
        lpe = torch.tensor(np.log(P[te]), dtype=torch.float32)
        lyt = torch.tensor(np.log(y[tr]), dtype=torch.float32)

        net = nn.Sequential(nn.Linear(X.shape[1], 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=4e-3, weight_decay=5e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=900, eta_min=1e-4)
        for _ in range(900):
            opt.zero_grad()
            loss = torch.mean((lpt + net(xt).squeeze(-1) - lyt) ** 2)
            loss.backward(); opt.step(); sch.step()
        net.eval()
        with torch.no_grad():
            tr_pred = (lpt + net(xt).squeeze(-1)).numpy()
            te_pred = (lpe + net(xe).squeeze(-1)).numpy()
        oof_raw[te] = np.exp(te_pred)

        # Out-of-fold per-group (BC x Mode) additive log-bias correction fit ONLY on training fold
        bias_g = np.zeros(len(grp_names))
        for g in range(len(grp_names)):
            m_g = (grp[tr] == g)
            bias_g[g] = float(np.mean(np.log(y[tr][m_g]) - tr_pred[m_g]))
        oof_cor[te] = np.exp(te_pred + bias_g[grp[te]])

    rows_b = []
    for g_id, gname in enumerate(grp_names):
        m = (grp == g_id)
        mape_r = mean_absolute_percentage_error(y[m], oof_raw[m]) * 100.0
        bias_r = float(np.mean((oof_raw[m] - y[m]) / y[m]) * 100.0)
        mape_c = mean_absolute_percentage_error(y[m], oof_cor[m]) * 100.0
        bias_c = float(np.mean((oof_cor[m] - y[m]) / y[m]) * 100.0)
        rows_b.append({"Group": gname, "N": int(m.sum()), "Raw_MAPE_pct": round(mape_r, 2),
                       "Raw_Signed_Bias_pct": round(bias_r, 2), "BiasCor_MAPE_pct": round(mape_c, 2),
                       "BiasCor_Signed_Bias_pct": round(bias_c, 2)})
        print(f"  [{gname:14s}] 5-fold OOF dT_cr: Raw MAPE={mape_r:5.2f}% (bias={bias_r:+6.2f}%) -> "
              f"Bias-Corrected MAPE={mape_c:5.2f}% (bias={bias_c:+6.2f}%)", flush=True)
    tot_r2 = r2_score(y, oof_cor)
    tot_mape = mean_absolute_percentage_error(y, oof_cor) * 100.0
    print(f"  [Overall 96-plate 5-fold OOF] R2={tot_r2:.5f} | MAPE={tot_mape:.2f}% | "
          f"Mean signed bias={np.mean((oof_cor - y)/y)*100.0:+.2f}%", flush=True)
    pd.DataFrame(rows_b).to_csv(os.path.join(OUT_DIR, "thermal_dTcr_bias_audit_5fold.csv"), index=False)


# ==============================================================================
# ANALYTICAL CONVECTIVE k(T) THERMAL STRESS SCREEN (CALIBRATED TO PHASE U4)
# ==============================================================================
def fast_convective_thermal_screen(h_mm, cf, n_g, d_over_ab, dT_hot=50.0, h_conv=1000.0):
    """
    Fast 1D nonlinear convective k(T) profile + Kirsch-concentrated immovable-edge thermal stress estimate.
    Returns genuine T_Al_max (K) output and estimated SSSS-I thermal Al_eqv, Cer_|s3| (MPa).
    """
    layers, T_bot, T_Al_max, q_flux = m49.solve_1d_convective_profile(
        h_mm * 1e-3, cf, n_g, T_REF + dT_hot, T_inf=T_REF, h_conv=h_conv
    )
    # Bottom Al layer (index 0) and Top Al2O3 layer (index -1)
    _, _, E_al_T, a_al_T, _, _, T_al = layers[0]
    _, _, E_ce_T, a_ce_T, _, _, T_ce = layers[-1]
    sig_al_nom = E_al_T * a_al_T * (T_al - T_REF) / (1.0 - NU) / 1e6
    sig_ce_nom = E_ce_T * a_ce_T * (T_ce - T_REF) / (1.0 - NU) / 1e6
    # Hole concentration + asymmetric bowing multiplier (conservative vs Phase U4 Kt=2.38 at D/a=0.20)
    kt_al = 2.25 + 1.10 * d_over_ab
    kt_ce = 1.15 + 0.50 * d_over_ab
    return T_Al_max, sig_al_nom * kt_al, sig_ce_nom * kt_ce, q_flux / 1e3


# ==============================================================================
# LOAD CLEAN 10-BOOTSTRAP CONFORMAL ENSEMBLE (PHASE U3)
# ==============================================================================
class CleanConformalEvaluator:
    def __init__(self):
        bpath = os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u3_audit", "modelC_clean_10boot_conformal_bundle.pt")
        b = torch.load(bpath, map_location="cpu", weights_only=False)
        self.cal_scale = np.asarray(b["cal_scale"], dtype=np.float64)
        self.targets = list(b["targets"])
        self.members = []
        for mem in b["members"]:
            net = m48.ResMLP(int(b["in_dim"]), len(self.targets))
            net.load_state_dict(mem["state_dict"])
            net.eval()
            self.members.append((net, np.asarray(mem["mu"], dtype=np.float32), np.asarray(mem["sd"], dtype=np.float32)))

    def predict(self, df):
        X, P, _, _ = m48.build_features_and_priors(df, "C")
        lp_all = []
        lP = np.log(np.clip(P, 1e-12, None))
        with torch.no_grad():
            for net, mu, sd in self.members:
                xn = torch.tensor((X - mu) / sd, dtype=torch.float32)
                lp_all.append(lP + net(xn).numpy())
        lp = np.stack(lp_all, axis=0)  # (10, N, 5)
        lmu = lp.mean(axis=0)
        lsd = (lp.std(axis=0, ddof=1) + 1e-6) * self.cal_scale[None, :]
        return {
            "mean": np.exp(lmu),
            "lcb95": np.exp(lmu - 1.96 * lsd),
            "ucb95": np.exp(lmu + 1.96 * lsd),
            "sig_pct": lsd * 100.0,
        }


# ==============================================================================
# MAIN PHASE U5 EXECUTION
# ==============================================================================
if __name__ == "__main__":
    t_all = time.time()
    print("=== PHASE U5: BIAS-CORRECTED THERMAL AUDIT & PHYSICALLY REALIZABLE INVERSE DESIGN ===", flush=True)

    run_thermal_bias_audit()

    # --------------------------------------------------------------------------
    # PART 2: 6,000-PLATE INTERIOR UQ PARETO & 4000 Hz INVERSE DESIGN
    # --------------------------------------------------------------------------
    print("\n=== PART 2: 6,000-PLATE INTERIOR-DOMAIN PHYSICAL-CONSTRAINT SCREEN (1000 N + 50 K Convective h=1000) ===", flush=True)
    ev = CleanConformalEvaluator()

    # Strict interior box (>=10% away from training LHS edges so split-conformal coverage holds!)
    # Training bounds: a,b in [70,200], h in [3,9], cf in [0,0.8], n in [0.2,10], dr in [0.06,0.40]
    DTHOT_OP = 50.0     # Realistic hot-side delta-T = 50 K (T_hot = 350 K)
    HCONV_OP = 1000.0   # Forced-air / liquid-cooled bottom face (W/m^2K)

    t_scr = time.time()
    N_CAND = 6000
    sampler = qmc.LatinHypercube(d=6, seed=2027)
    u = sampler.random(n=N_CAND)
    cand_rows = []
    for i in range(N_CAND):
        a_mm = 90.0 + 60.0 * u[i, 0]     # [90, 150] mm (strict interior)
        b_mm = 90.0 + 60.0 * u[i, 1]
        h_mm = 3.8 + 3.4 * u[i, 2]       # [3.8, 7.2] mm (strict interior)
        cf   = 0.25 + 0.47 * u[i, 3]     # [0.25, 0.72] (strict interior)
        n_g  = 0.5 + 5.0 * u[i, 4]       # [0.5, 5.5] (strict interior)
        dr   = 0.10 + 0.22 * u[i, 5]     # [0.10, 0.32] (strict interior)
        d_mm = dr * min(a_mm, b_mm)
        cand_rows.append({"BC": "SSSS", "a_mm": a_mm, "b_mm": b_mm, "h_mm": h_mm,
                          "core_frac": cf, "n_grad": n_g, "d_hole_mm": d_mm, "Load_N": 1000.0})
    df_cand = pd.DataFrame(cand_rows)
    pred_c = ev.predict(df_cand)

    # Evaluate genuine convective T_Al_max + thermal stresses for every candidate
    mass_l, tal_l, sal_th_l, sce_th_l = [], [], [], []
    for idx, r in df_cand.iterrows():
        dr = r["d_hole_mm"] / min(r["a_mm"], r["b_mm"])
        mass_l.append(compute_mass_g(r["a_mm"], r["b_mm"], r["h_mm"], r["core_frac"], r["n_grad"], r["d_hole_mm"]))
        tal, sal_t, sce_t, _ = fast_convective_thermal_screen(r["h_mm"], r["core_frac"], r["n_grad"], dr, DTHOT_OP, HCONV_OP)
        tal_l.append(tal); sal_th_l.append(sal_t); sce_th_l.append(sce_t)

    df_cand["Mass_g"] = mass_l
    df_cand["f1_mean_Hz"] = pred_c["mean"][:, 0]
    df_cand["f1_lcb95_Hz"] = pred_c["lcb95"][:, 0]
    df_cand["w_ucb95_um"] = pred_c["ucb95"][:, 1] * 1e3
    df_cand["s_top_mech_ucb95_MPa"] = pred_c["ucb95"][:, 2]
    df_cand["s_bot_mech_ucb95_MPa"] = pred_c["ucb95"][:, 3]
    df_cand["T_Al_max_K"] = tal_l
    df_cand["s_Al_th_est_MPa"] = sal_th_l
    df_cand["s_Cer_th_comp_est_MPa"] = sce_th_l
    # Conservative linear superposition UCB95 bound on combined Al & Al2O3 stresses
    df_cand["s_Al_comb_ub_MPa"] = df_cand["s_bot_mech_ucb95_MPa"] + df_cand["s_Al_th_est_MPa"]
    df_cand["s_Cer_tens_ub_MPa"] = df_cand["s_top_mech_ucb95_MPa"]
    df_cand["s_Cer_comp_ub_MPa"] = df_cand["s_top_mech_ucb95_MPa"] + df_cand["s_Cer_th_comp_est_MPa"]

    # Physically realizable multi-constraint feasibility filter:
    # 1. Mechanical deflection UCB95 <= 40 um
    # 2. Combined Al stress <= 275 MPa (yield)
    # 3. Ceramic max tension <= 250 MPa (< 300 MPa brittle limit) & comp <= 2000 MPa (< 2200 MPa)
    # 4. Convective Al temperature output <= 360 K (<< 600 K softening & 933 K melt)
    # 5. Stiff enough: f1_lcb95 >= 2800 Hz
    feas = (
        (df_cand["w_ucb95_um"] <= 40.0) &
        (df_cand["s_Al_comb_ub_MPa"] <= SIG_AL_Y) &
        (df_cand["s_Cer_tens_ub_MPa"] <= 250.0) &
        (df_cand["s_Cer_comp_ub_MPa"] <= 2000.0) &
        (df_cand["T_Al_max_K"] <= 360.0) &
        (df_cand["f1_lcb95_Hz"] >= 2800.0)
    )
    df_feas = df_cand[feas].copy().reset_index(drop=True)
    dt_scr = time.time() - t_scr
    print(f"  Screened {N_CAND:,d} interior plates in {dt_scr:.2f}s ({N_CAND/dt_scr:,.0f} plates/s) | "
          f"Physically Feasible: {len(df_feas):,d} ({100.0*len(df_feas)/N_CAND:.1f}%)", flush=True)

    # Extract Pareto front: minimize Mass_g, maximize f1_lcb95_Hz
    vals = df_feas[["Mass_g", "f1_lcb95_Hz"]].values
    is_par = np.ones(len(df_feas), dtype=bool)
    for i in range(len(df_feas)):
        if is_par[i]:
            dom = (vals[:, 0] <= vals[i, 0]) & (vals[:, 1] >= vals[i, 1]) & ((vals[:, 0] < vals[i, 0]) | (vals[:, 1] > vals[i, 1]))
            if np.any(dom):
                is_par[i] = False
    df_par = df_feas[is_par].sort_values("Mass_g").reset_index(drop=True)
    print(f"  Pareto front size: {len(df_par)} non-dominated physically realizable designs.", flush=True)

    # Pick 3 Pareto designs: Lightest, Knee (balanced), Highest-f1
    p_light = df_par.iloc[0].to_dict()
    f_norm = (df_par["f1_lcb95_Hz"] - df_par["f1_lcb95_Hz"].min()) / max(df_par["f1_lcb95_Hz"].max() - df_par["f1_lcb95_Hz"].min(), 1e-6)
    m_norm = (df_par["Mass_g"] - df_par["Mass_g"].min()) / max(df_par["Mass_g"].max() - df_par["Mass_g"].min(), 1e-6)
    p_knee = df_par.iloc[int(np.argmax(f_norm - m_norm))].to_dict()
    p_stiff = df_par.iloc[-1].to_dict()

    # Inverse Design Target: 100x100 mm SSSS plate hitting f1* = 4000 Hz at minimum mass inside interior bounds
    t_inv = time.time()
    rng_i = np.random.default_rng(2028)
    inv_cands = []
    for _ in range(3000):
        h_i = float(rng_i.uniform(4.2, 7.2))
        cf_i = float(rng_i.uniform(0.25, 0.72))
        n_i = float(rng_i.uniform(0.5, 5.5))
        d_i = 20.0  # D/a = 0.20 (strict interior)
        inv_cands.append({"BC": "SSSS", "a_mm": 100.0, "b_mm": 100.0, "h_mm": h_i,
                          "core_frac": cf_i, "n_grad": n_i, "d_hole_mm": d_i, "Load_N": 1000.0})
    df_inv = pd.DataFrame(inv_cands)
    pi = ev.predict(df_inv)
    df_inv["f1_mean_Hz"] = pi["mean"][:, 0]
    df_inv["s_bot_mech_ucb95_MPa"] = pi["ucb95"][:, 3]
    df_inv["s_top_mech_ucb95_MPa"] = pi["ucb95"][:, 2]
    df_inv["Mass_g"] = [compute_mass_g(100.0, 100.0, r["h_mm"], r["core_frac"], r["n_grad"], 20.0) for _, r in df_inv.iterrows()]
    t_info = [fast_convective_thermal_screen(r["h_mm"], r["core_frac"], r["n_grad"], 0.20, DTHOT_OP, HCONV_OP) for _, r in df_inv.iterrows()]
    df_inv["T_Al_max_K"] = [x[0] for x in t_info]
    df_inv["s_Al_comb_ub_MPa"] = df_inv["s_bot_mech_ucb95_MPa"] + np.array([x[1] for x in t_info])

    inv_ok = df_inv[
        (np.abs(df_inv["f1_mean_Hz"] - 4000.0) <= 20.0) &
        (df_inv["s_Al_comb_ub_MPa"] <= SIG_AL_Y) &
        (df_inv["s_top_mech_ucb95_MPa"] <= 250.0) &
        (df_inv["T_Al_max_K"] <= 360.0)
    ].sort_values("Mass_g")
    p_inv = inv_ok.iloc[0].to_dict()
    print(f"  Inverse Design (f1*=4000 Hz, 100x100 mm, interior box) solved in {time.time()-t_inv:.2f}s: "
          f"h={p_inv['h_mm']:.2f} mm, cf={p_inv['core_frac']:.2f}, n={p_inv['n_grad']:.2f}, Mass={p_inv['Mass_g']:.1f} g, "
          f"f1_pred={p_inv['f1_mean_Hz']:.1f} Hz, T_Al={p_inv['T_Al_max_K']:.1f} K", flush=True)

    # 5 designs to audit live in ANSYS
    audit_list = [
        ("1_Baseline_ModelC", {"BC": "SSSS", "a_mm": 100.0, "b_mm": 100.0, "h_mm": 5.0, "core_frac": 0.60, "n_grad": 2.0, "d_hole_mm": 20.0, "Load_N": 1000.0}),
        ("2_Pareto_Lightest", {k: p_light[k] for k in ("BC", "a_mm", "b_mm", "h_mm", "core_frac", "n_grad", "d_hole_mm", "Load_N")}),
        ("3_Pareto_Knee",     {k: p_knee[k]  for k in ("BC", "a_mm", "b_mm", "h_mm", "core_frac", "n_grad", "d_hole_mm", "Load_N")}),
        ("4_Pareto_Stiffest", {k: p_stiff[k] for k in ("BC", "a_mm", "b_mm", "h_mm", "core_frac", "n_grad", "d_hole_mm", "Load_N")}),
        ("5_Inverse_4000Hz",  {k: p_inv[k]   for k in ("BC", "a_mm", "b_mm", "h_mm", "core_frac", "n_grad", "d_hole_mm", "Load_N")}),
    ]
    df_aud_in = pd.DataFrame([d for _, d in audit_list])
    pred_aud = ev.predict(df_aud_in)

    # --------------------------------------------------------------------------
    # PART 3: LIVE ANSYS CLOSED-LOOP VERIFICATION (MECHANICAL + CONVECTIVE THERMAL)
    # --------------------------------------------------------------------------
    print(f"\n=== PART 3: LIVE ANSYS VERIFICATION (SSSS-M 1000 N Mech + SSSS-I Combined 1000 N & {DTHOT_OP:.0f} K Convective h={HCONV_OP:.0f}) ===", flush=True)
    mapdl = launch_mapdl(
        run_location=WORK_DIR, nproc=2, additional_switches="-smp -m 2048 -db 1024",
        start_timeout=90, override=True, cleanup_on_exit=True,
    )
    ver_rows = []
    try:
        for i, (name, d) in enumerate(audit_list):
            a_m, b_m, h_m, r_m = d["a_mm"] * 1e-3, d["b_mm"] * 1e-3, d["h_mm"] * 1e-3, 0.5 * d["d_hole_mm"] * 1e-3
            cf, n_g = d["core_frac"], d["n_grad"]
            mass_g = compute_mass_g(d["a_mm"], d["b_mm"], d["h_mm"], cf, n_g, d["d_hole_mm"])

            # (A) Isothermal SSSS-M Modal + 1000 N Clean-Stress Static (direct comparison to 10-boot conformal UQ)
            res_m = m48.solve_modelC_clean_stress(mapdl, "SSSS", d["a_mm"], d["b_mm"], d["h_mm"], cf, n_g, d["d_hole_mm"],
                                                  load_n=1000.0, n_div=24, run_modal=True)

            # (B) Combined SSSS-I 1000 N Mechanical + Realistic Convective k(T) Thermal (dT_hot=50 K, h_conv=1000)
            layers_t, T_bot, T_Al_max, q_flux = m49.solve_1d_convective_profile(h_m, cf, n_g, T_REF + DTHOT_OP, T_inf=T_REF, h_conv=HCONV_OP)
            m49.setup_modelC_shell(mapdl, a_m, b_m, h_m, r_m, n_div=24, layers_thermo=layers_t)
            m49.apply_bc_explicit(mapdl, "SSSS-I", a_m, b_m)
            mapdl.finish()

            p0 = 1000.0 / (a_m * b_m - math.pi * (r_m ** 2))
            mapdl.slashsolu()
            mapdl.antype("STATIC")
            mapdl.pstres("ON")
            mapdl.bf("ALL", "TEMP", 1.0)
            mapdl.sfa("ALL", "", "PRES", p0)
            mapdl.solve()
            mapdl.finish()

            mapdl.post1(); mapdl.set(1, 1)
            c_s1, c_s3, c_eq, a_eq = m49.read_skin_stresses(mapdl)
            sf_comb, gov_mode, util_comb = m49.first_failure_factor(c_s1, c_s3, a_eq)
            mapdl.finish()

            mapdl.slashsolu(); mapdl.antype("MODAL"); mapdl.modopt("LANB", 2, 1.0); mapdl.pstres("ON"); mapdl.solve(); mapdl.finish()
            mapdl.post1(); f1_th = float(mapdl.get("FTH", "MODE", 1, "FREQ")); mapdl.finish()

            # Check 95% CI coverage for mechanical SSSS-M f1
            f1_lo, f1_m, f1_hi = pred_aud["lcb95"][i, 0], pred_aud["mean"][i, 0], pred_aud["ucb95"][i, 0]
            in_ci = (f1_lo <= res_m["f1_Hz"] <= f1_hi)
            f1_err = (f1_m - res_m["f1_Hz"]) / res_m["f1_Hz"] * 100.0
            phys_ok = (a_eq <= SIG_AL_Y) and (c_s1 <= SIG_CER_T) and (c_s3 <= SIG_CER_C) and (T_Al_max <= 400.0)

            ver_rows.append({
                "Design": name, "a_mm": round(d["a_mm"], 1), "b_mm": round(d["b_mm"], 1), "h_mm": round(d["h_mm"], 2),
                "cf": round(cf, 3), "n": round(n_g, 2), "D_mm": round(d["d_hole_mm"], 1), "Mass_g": round(mass_g, 1),
                "f1_Pred_Hz": round(f1_m, 1), "f1_ANSYS_SSSSM_Hz": round(res_m["f1_Hz"], 1), "f1_Err_pct": round(f1_err, 2),
                "In_95CI": in_ci, "f1_ANSYS_SSSSI_50K_Hz": round(f1_th, 1),
                "w_mech_ANSYS_um": round(res_m["w_max_mm"] * 1e3, 2),
                "T_Al_max_K": round(T_Al_max, 2),
                "Comb_Al_eqv_MPa": round(a_eq, 1), "Comb_Cer_s1_MPa": round(c_s1, 1), "Comb_Cer_comp_MPa": round(c_s3, 1),
                "Safety_Factor": round(sf_comb, 2), "Physically_Realizable": phys_ok,
            })
            print(f"  [{name:17s}] Mass={mass_g:5.1f}g | f1(SSSS-M): {f1_m:6.1f} vs {res_m['f1_Hz']:6.1f}Hz ({f1_err:+5.2f}%, 95CI={in_ci}) | "
                  f"f1(SSSS-I,50K)={f1_th:6.1f}Hz | T_Al={T_Al_max:5.1f}K | Comb: Al={a_eq:5.1f}/275, Cer_s1={c_s1:4.1f}/300, |s3|={c_s3:5.1f}/2200 -> {'PASS' if phys_ok else 'FAIL'}", flush=True)
    finally:
        mapdl.exit()

    df_ver = pd.DataFrame(ver_rows)
    df_ver.to_csv(os.path.join(OUT_DIR, "physical_inverse_design_ansys_verification.csv"), index=False)
    df_par.to_csv(os.path.join(OUT_DIR, "physical_pareto_front_6000.csv"), index=False)

    # --------------------------------------------------------------------------
    # FIGURE 40: PHYSICALLY REALIZABLE PARETO FRONT & COMBINED STRENGTH AUDIT
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8))

    ax1.scatter(df_cand["Mass_g"], df_cand["f1_lcb95_Hz"], s=5, color="#cccccc", alpha=0.35, label="Infeasible / High Stress")
    ax1.scatter(df_feas["Mass_g"], df_feas["f1_lcb95_Hz"], s=9, color="#1f77b4", alpha=0.45, label="Physically Feasible (Convective+Mech)")
    ax1.plot(df_par["Mass_g"], df_par["f1_lcb95_Hz"], "r-", lw=2.2, label=f"Interior Pareto Front ({len(df_par)} picks)")
    for _, r in df_ver.iterrows():
        mk = "*" if "Inverse" in r["Design"] else ("D" if "Baseline" in r["Design"] else "o")
        col = "#d62728" if "Inverse" in r["Design"] else ("k" if "Baseline" in r["Design"] else "#2ca02c")
        ax1.scatter(r["Mass_g"], r["f1_ANSYS_SSSSM_Hz"], s=110 if mk == "*" else 55, marker=mk, color=col, edgecolor="k", zorder=6)
        ax1.annotate(r["Design"].split("_", 1)[1], (r["Mass_g"], r["f1_ANSYS_SSSSM_Hz"]), xytext=(5, 4),
                     textcoords="offset points", fontsize=7.8, fontweight="bold")
    ax1.set_xlabel("Perforated Panel Mass (g)", fontsize=9.8)
    ax1.set_ylabel("Fundamental Frequency f1 (Hz, SSSS-M)", fontsize=9.8)
    ax1.set_title("(a) Interior-Domain Physical Pareto Front (6,000 Plates)", fontsize=10.3)
    ax1.grid(True, ls=":", alpha=0.5)
    ax1.legend(loc="upper left", fontsize=8.0)

    # Panel (b): Live ANSYS Combined Mechanical + 50 K Convective Thermal Stress Utilization (%)
    names = [n.split("_", 1)[1] for n in df_ver["Design"]]
    x = np.arange(len(names))
    w = 0.26
    u_al = df_ver["Comb_Al_eqv_MPa"] / SIG_AL_Y * 100.0
    u_c1 = df_ver["Comb_Cer_s1_MPa"] / SIG_CER_T * 100.0
    u_c3 = df_ver["Comb_Cer_comp_MPa"] / SIG_CER_C * 100.0
    ax2.bar(x - w, u_al, width=w, color="#1f77b4", edgecolor="k", lw=0.6, label="Al Yield Util (% of 275 MPa)")
    ax2.bar(x,     u_c1, width=w, color="#ff7f0e", edgecolor="k", lw=0.6, label="Al2O3 Tension s1 (% of 300 MPa)")
    ax2.bar(x + w, u_c3, width=w, color="#2ca02c", edgecolor="k", lw=0.6, label="Al2O3 Comp |s3| (% of 2200 MPa)")
    ax2.axhline(100.0, color="#d62728", ls="--", lw=1.4, label="100% Constituent Failure Limit")
    ax2.set_xticks(x); ax2.set_xticklabels(names, rotation=15, ha="right", fontsize=8.5)
    ax2.set_ylabel("Live ANSYS Stress Utilization (%)", fontsize=9.8)
    ax2.set_title("(b) Live ANSYS Combined 1000 N + 50 K Convective Audit", fontsize=10.3)
    ax2.set_ylim(0, 115)
    ax2.grid(True, axis="y", ls=":", alpha=0.5)
    ax2.legend(loc="upper right", fontsize=7.6)

    fig.suptitle("Phase U5 (ASME V&V 10): Physically Realizable Inverse Design & Combined Thermomechanical Verification", fontsize=10.8, y=0.99)
    plt.tight_layout()
    fig40 = os.path.join(FIG_DIR, "fig40_vv_physical_inverse_design.png")
    plt.savefig(fig40, dpi=300)
    plt.close(fig)

    print(f"\nCompleted Phase U5 in {(time.time() - t_all)/60.0:.1f} min.", flush=True)
    print(f"Saved CSVs   -> {OUT_DIR}", flush=True)
    print(f"Saved figure -> {fig40}", flush=True)
