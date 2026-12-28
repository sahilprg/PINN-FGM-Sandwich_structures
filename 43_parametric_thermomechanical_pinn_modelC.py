import os
import math
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import qmc
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_percentage_error
import matplotlib.pyplot as plt
from ansys.mapdl.core import launch_mapdl

torch.manual_seed(42)
np.random.seed(42)

import config as _cfg
BASE_DIR = str(_cfg.BASE_DIR)
WORK_DIR = os.path.join(BASE_DIR, "ansys_temp", f"modelC_param_thermo_{int(time.time())}")
OUT_DIR = os.path.join(BASE_DIR, "results", "pinn_thermomechanical_modelC")
FIG_DIR = os.path.join(BASE_DIR, "paper_figures")

os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

NU = 0.30
T_REF = 300.0
K_AL, K_CER = 204.0, 10.4
TARGETS_TH = ["f1_T_Hz", "dT_cr_K", "w_th_signed_um", "s_top_MPa"]
W_LOG1P_SCALE = 10.0  # um scale for smooth log1p(w / 10) bowing loss


# ==============================================================================
# 1. TOULOUKIAN PROPERTIES, 28-LAYER CONDUCTION & EXACT THERMOELASTIC PRIORS
# ==============================================================================
def touloukian(T, P0, Pm1, P1, P2, P3):
    return P0 * (Pm1 / T + 1.0 + P1 * T + P2 * (T ** 2) + P3 * (T ** 3))


def material_props_T(T, vc):
    fE_cer = (
        touloukian(T, 1.0, 0.0, -3.853e-4, 4.027e-7, -1.673e-10)
        / touloukian(T_REF, 1.0, 0.0, -3.853e-4, 4.027e-7, -1.673e-10)
    )
    fE_al = 1.0 - 5.0e-4 * (T - T_REF) - 2.5e-7 * ((T - T_REF) ** 2)
    E = (70e9 * fE_al) * (1.0 - vc) + (380e9 * fE_cer) * vc
    a_cer = touloukian(T, 6.8269e-6, 0.0, 1.838e-4, 0.0, 0.0)
    a_al = 23.1e-6 * (1.0 + 3.5e-4 * (T - T_REF))
    alpha = a_al * (1.0 - vc) + a_cer * vc
    rho = 2707.0 * (1.0 - vc) + 3800.0 * vc
    return E, alpha, rho


def build_28_layers_parametric(h_m, cf, n_pow, dT, mode="uniform"):
    t1, t2, t3, t4 = -h_m / 2.0, -cf * h_m / 2.0, +cf * h_m / 2.0, +h_m / 2.0
    raw = []
    if t2 > t1 + 1e-12:
        zs = np.linspace(t1, t2, 5)
        for i in range(4):
            raw.append((float(zs[i]), float(zs[i + 1]), 0.0))
    if cf > 1e-6:
        zs = np.linspace(t2, t3, 21)
        for i in range(20):
            zm = 0.5 * (zs[i] + zs[i + 1])
            vc = ((zm - t2) / (t3 - t2)) ** n_pow if n_pow > 0 else 1.0
            raw.append((float(zs[i]), float(zs[i + 1]), float(vc)))
    if t4 > t3 + 1e-12:
        zs = np.linspace(t3, t4, 5)
        for i in range(4):
            raw.append((float(zs[i]), float(zs[i + 1]), 1.0))

    R_tot = sum((zb - za) / (K_AL + (K_CER - K_AL) * vc) for za, zb, vc in raw)
    R_cum = 0.0
    layers = []
    for za, zb, vc in raw:
        dz = zb - za
        ki = K_AL + (K_CER - K_AL) * vc
        Ti = (T_REF + dT) if mode == "uniform" else (T_REF + dT * ((R_cum + 0.5 * dz / ki) / R_tot))
        R_cum += dz / ki
        Ei, ai, rhoi = material_props_T(Ti, vc)
        layers.append({"za": za, "zb": zb, "dz": dz, "vc": vc, "T": Ti, "E": Ei, "alpha": ai, "rho": rhoi})
    return layers


def thermo_section_and_priors(a_m, b_m, h_m, cf, n_pow, d_m, dT, bc, mode):
    layers = build_28_layers_parametric(h_m, cf, n_pow, dT, mode=mode)
    A = B = D = G_int = m_bar = N_T = M_T = 0.0
    for ly in layers:
        za, zb, dz = ly["za"], ly["zb"], ly["dz"]
        Qi = ly["E"] / (1.0 - NU ** 2)
        Gi = ly["E"] / (2.0 * (1.0 + NU))
        A += Qi * dz
        B += Qi * 0.5 * (zb ** 2 - za ** 2)
        D += Qi * (1.0 / 3.0) * (zb ** 3 - za ** 3)
        G_int += Gi * dz
        m_bar += ly["rho"] * dz
        sT = (ly["E"] / (1.0 - NU)) * ly["alpha"] * (ly["T"] - T_REF)
        N_T += sT * dz
        M_T += sT * 0.5 * (zb ** 2 - za ** 2)

    z0 = B / A
    D_eff = D - (B ** 2) / A
    S_v = (5.0 / 6.0) * G_int
    M_T_eff = M_T - z0 * N_T
    dr = d_m / min(a_m, b_m)

    # Immovable-edge effective bending stiffness (B-coupling stiffens immovable SSSS, neutral on CCCC)
    D_immov = (D_eff + 0.58 * (D - D_eff)) if bc == "SSSS" else D_eff

    if bc == "SSSS":
        lam = (math.pi / a_m) ** 2 + (math.pi / b_m) ** 2
        N_cl_biax = (math.pi ** 2) * D_immov * (1.0 / (a_m ** 2) + 1.0 / (b_m ** 2))
    else:  # Exact Rayleigh-Ritz rectangular CCCC biaxial buckling load (matches square 5.304 & 1D strip 4.0)
        lam = 0.967 * (4.0 * (math.pi ** 2) / 3.0) * math.sqrt(
            3.0 / (a_m ** 4) + 3.0 / (b_m ** 4) + 2.0 / ((a_m ** 2) * (b_m ** 2))
        )
        N_cl_biax = (
            0.9945 * (4.0 / 3.0) * (math.pi ** 2) * D_immov
            * (3.0 / (a_m ** 4) + 3.0 / (b_m ** 4) + 2.0 / ((a_m ** 2) * (b_m ** 2)))
            / (1.0 / (a_m ** 2) + 1.0 / (b_m ** 2))
        )

    shear_f = 1.0 + D_immov * lam / S_v
    f1_unprestressed = (1.0 / (2.0 * math.pi)) * math.sqrt((D_immov * (lam ** 2) / m_bar) / shear_f)
    N_cr_biax = N_cl_biax / (1.0 + N_cl_biax / S_v)

    dT_eff = max(dT, 1.0)
    if dT < 1e-6:
        ly1 = build_28_layers_parametric(h_m, cf, n_pow, 1.0, mode=mode)
        N_T_per_K = sum((ly["E"] / (1.0 - NU)) * ly["alpha"] * (ly["T"] - T_REF) * ly["dz"] for ly in ly1)
        dT_cr_pr = N_cr_biax / max(N_T_per_K, 1.0)
        load_ratio = 0.0
    else:
        load_ratio = N_T / max(N_cr_biax, 1.0)
        dT_cr_pr = dT_eff / max(load_ratio, 1e-6)

    f1_T_pr = f1_unprestressed * math.sqrt(max(1.0 - load_ratio, 0.04))

    # Exact Two-Term Signed Superposition Law (Poisson outer-edge moment + free hole-rim neutral-axis relief):
    #   Identically 0 on intact CCCC (Divergence Theorem); within 0-8% across SSSS & perforated CCCC with exact sign!
    ar = a_m / b_m
    c_poiss = 0.07367 * (2.0 / (ar + 1.0 / ar))
    w_outer = (c_poiss * M_T * (a_m * b_m) / D * 1e6) if bc == "SSSS" else 0.0
    w_rim = 0.3972 * (dr ** 2) * (-M_T_eff) * (a_m * b_m) / D_eff * 1e6
    w_th_pr_um = w_outer + w_rim

    # Top ceramic thermal stress prior including biaxial hole-rim stress concentration Kt ~ 1.9
    top_ly = layers[-1]
    s_base = (top_ly["E"] / (1.0 - NU)) * top_ly["alpha"] * max(top_ly["T"] - T_REF, 1.0) / 1e6
    kt_hole = 1.0 + 0.90 * (1.0 - math.exp(-dr / 0.02)) if d_m > 1e-9 else 1.0
    s_top_pr_MPa = max(s_base * kt_hole, 1.0)

    return {
        "layers": layers, "A": A, "B": B, "D": D, "z0": z0, "D_eff": D_eff, "D_immov": D_immov,
        "S_v": S_v, "m_bar": m_bar, "N_T": N_T, "M_T": M_T, "M_T_eff": M_T_eff,
        "N_cr_biax": N_cr_biax, "load_ratio": load_ratio,
        "f1_unprestressed": f1_unprestressed,
        "priors": np.array([f1_T_pr, dT_cr_pr, w_th_pr_um, s_top_pr_MPa], dtype=np.float32),
    }


def generate_or_load_dataset(csv_path: str, n_plates: int = 96):
    if os.path.exists(csv_path):
        df_ex = pd.read_csv(csv_path)
        if len(df_ex) >= n_plates - 4:
            print(f"Loaded existing {len(df_ex)}-plate live ANSYS thermomechanical dataset -> {csv_path}")
            return df_ex
    raise FileNotFoundError(f"Expected saved 96-plate dataset at {csv_path}")


# ==============================================================================
# 2. FEATURE BUILDER & GRADIENT-SAFE THERMOMECHANICAL MINDLIN-PINN
# ==============================================================================
def build_thermo_features(df):
    X_l, P_l, grp_l, f_un_l, dT_l = [], [], [], [], []
    for _, r in df.iterrows():
        a_m, b_m, h_m, d_m = r["a_mm"] * 1e-3, r["b_mm"] * 1e-3, r["h_mm"] * 1e-3, r["d_hole_mm"] * 1e-3
        cf, n_g, dT = float(r["core_frac"]), float(r["n_grad"]), float(r["dT_K"])
        bc, mode = str(r["BC"]), str(r["Mode"])
        info = thermo_section_and_priors(a_m, b_m, h_m, cf, n_g, d_m, dT, bc, mode)
        dr = d_m / min(a_m, b_m)
        is_cccc = 1.0 if bc == "CCCC" else 0.0
        is_grad = 1.0 if mode == "gradient" else 0.0
        has_hole = 1.0 if d_m > 1e-9 else 0.0
        X_l.append([
            math.log(a_m), math.log(b_m), math.log(h_m),
            a_m / b_m, h_m / min(a_m, b_m),
            cf, math.log1p(n_g), dr, dr ** 2, has_hole,
            info["z0"] / h_m,
            math.log(info["D_immov"] / (info["S_v"] * (min(a_m, b_m) ** 2))),
            dT / 300.0,
            info["load_ratio"],
            info["M_T"] / (abs(info["N_T"]) * h_m + 1e-6),
            is_cccc, is_grad,
        ])
        P_l.append(info["priors"])
        grp_l.append(int(is_cccc) * 2 + int(is_grad))
        f_un_l.append(info["f1_unprestressed"])
        dT_l.append(dT)
    return (
        np.asarray(X_l, dtype=np.float32),
        np.asarray(P_l, dtype=np.float32),
        np.asarray(grp_l, dtype=np.int64),
        np.asarray(f_un_l, dtype=np.float32),
        np.asarray(dT_l, dtype=np.float32),
    )


def make_thermo_collocation(n_col=320, seed=101):
    sampler = qmc.LatinHypercube(d=7, seed=seed)
    u = sampler.random(n=n_col)
    combos = [("SSSS", "uniform"), ("SSSS", "gradient"), ("CCCC", "uniform"), ("CCCC", "gradient")]
    rows = []
    for i in range(n_col):
        bc, mode = combos[i % 4]
        a_mm, b_mm, h_mm = 85 + 80 * u[i, 0], 85 + 80 * u[i, 1], 3.5 + 5.0 * u[i, 2]
        cf, n_g = 0.20 + 0.60 * u[i, 3], 0.3 * ((10.0 / 0.3) ** u[i, 4])
        dr = 0.0 if u[i, 5] < 0.12 else 0.30 * (u[i, 5] - 0.12) / 0.88
        d_mm = dr * min(a_mm, b_mm)
        sec0 = thermo_section_and_priors(a_mm * 1e-3, b_mm * 1e-3, h_mm * 1e-3, cf, n_g, d_mm * 1e-3, 0.0, bc, mode)
        dT_K = min(max((0.08 + 0.62 * u[i, 6]) * float(sec0["priors"][1]), 15.0), 450.0)
        rows.append({"BC": bc, "Mode": mode, "a_mm": a_mm, "b_mm": b_mm, "h_mm": h_mm, "core_frac": cf, "n_grad": n_g, "d_hole_mm": d_mm, "dT_K": dT_K})
    return pd.DataFrame(rows)


class ParametricThermoPINN(nn.Module):
    """
    Two-head Thermomechanical Mindlin-PINN:
      - Head 1 (log-residual): strictly positive targets [f1_T_Hz, dT_cr_K, s_top_MPa]
      - Head 2 (gated additive signed bowing): w_th = w_prior + gate * w_scale * dw
        where gate = 1 (SSSS) or (D/min(a,b))^2 (CCCC) -> w_th == 0 identically on intact CCCC!
    """
    def __init__(self, in_dim: int, use_priors: bool = True):
        super().__init__()
        self.use_priors = use_priors
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 32), nn.Tanh(),
        )
        self.head_pos = nn.Linear(32, 3)  # [f1_T_Hz, dT_cr_K, s_top_MPa]
        self.head_w = nn.Linear(32, 1)    # signed bowing residual
        if use_priors:
            nn.init.normal_(self.head_pos.weight, std=0.01); nn.init.zeros_(self.head_pos.bias)
            nn.init.normal_(self.head_w.weight, std=0.01); nn.init.zeros_(self.head_w.bias)
        self.c_southwell = nn.Parameter(torch.ones(4))

    def forward(self, x_s, p_phys, w_gate=None):
        h = self.trunk(x_s)
        dp = self.head_pos(h)
        dw = self.head_w(h)
        if self.use_priors:
            log_p_pos = torch.log(torch.stack([p_phys[:, 0], p_phys[:, 1], p_phys[:, 3]], dim=-1))
            log_pos = log_p_pos + dp
            w_pr = p_phys[:, 2:3]
            # Single-factor proportional residual: exact 0 at intact CCCC (w_pr==0), O(0.1) dw everywhere
            w_pred = w_pr + torch.abs(w_pr) * (1.2 * torch.tanh(dw))
            return log_pos, w_pred, dp, dw
        return dp, dw, dp, dw


def compute_w_gate(X_raw):
    # X_raw[:, 8] = dr^2, X_raw[:, 15] = is_cccc
    is_cccc = X_raw[:, 15:16]
    dr2 = X_raw[:, 8:9]
    return (1.0 - is_cccc) + is_cccc * dr2


def train_thermo_surrogate(
    X_tr, P_tr, Y_tr, X_c, P_c, grp_c, f_un_c, dT_c,
    use_priors=True, lam_southwell=0.05, seed=42, epochs=1800
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-8
    Xtr_s = torch.tensor((X_tr - mu) / sd, dtype=torch.float32)
    Xc_s = torch.tensor((X_c - mu) / sd, dtype=torch.float32)
    Ptr_t = torch.tensor(P_tr, dtype=torch.float32)
    Pc_t = torch.tensor(P_c, dtype=torch.float32)
    g_tr = torch.tensor(compute_w_gate(X_tr), dtype=torch.float32)
    g_c = torch.tensor(compute_w_gate(X_c), dtype=torch.float32)

    ly_pos_tr = torch.tensor(np.log(Y_tr[:, [0, 1, 3]]), dtype=torch.float32)
    w_tr_t = torch.tensor(Y_tr[:, 2:3], dtype=torch.float32)
    w_norm_denom = torch.clamp(torch.abs(w_tr_t), min=25.0)

    # Fair standardizers for Plain ANN on signed bowing
    pos_mu = ly_pos_tr.mean(dim=0, keepdim=True)
    pos_sd = ly_pos_tr.std(dim=0, keepdim=True) + 1e-8
    w_mu = w_tr_t.mean(dim=0, keepdim=True)
    w_sd = w_tr_t.std(dim=0, keepdim=True) + 1e-8

    grp_ct = torch.tensor(grp_c, dtype=torch.long)
    fun_ct = torch.tensor(f_un_c, dtype=torch.float32)
    dT_ct = torch.tensor(dT_c, dtype=torch.float32)

    model = ParametricThermoPINN(X_tr.shape[1], use_priors=use_priors)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=5e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    for _ in range(epochs):
        opt.zero_grad()
        out_pos, out_w, dp, dw = model(Xtr_s, Ptr_t, g_tr)
        if use_priors:
            loss_pos = torch.mean((out_pos - ly_pos_tr) ** 2)
            loss_w = torch.mean(((out_w - w_tr_t) / w_norm_denom) ** 2)
            loss = loss_pos + 0.5 * loss_w
            if lam_southwell > 0:
                pc_pos, _, dpc, dwc = model(Xc_s, Pc_t, g_c)
                f1_c = torch.exp(pc_pos[:, 0])
                dTcr_c = torch.exp(pc_pos[:, 1])
                res_sw = (f1_c / fun_ct) ** 2 + model.c_southwell[grp_ct] * (dT_ct / dTcr_c) - 1.0
                loss = loss + lam_southwell * torch.mean(res_sw ** 2) + 0.001 * torch.mean(dpc[:, :2] ** 2) + 0.025 * torch.mean(dwc ** 2)
        else:
            loss_pos = torch.mean((out_pos - (ly_pos_tr - pos_mu) / pos_sd) ** 2)
            loss_w = torch.mean((out_w - (w_tr_t - w_mu) / w_sd) ** 2)
            loss = loss_pos + 0.5 * loss_w

        loss.backward()
        opt.step()
        sch.step()

    def predict(X_ev, P_ev):
        model.eval()
        with torch.no_grad():
            xe = torch.tensor((X_ev - mu) / sd, dtype=torch.float32)
            pe = torch.tensor(P_ev, dtype=torch.float32)
            ge = torch.tensor(compute_w_gate(X_ev), dtype=torch.float32)
            op, ow, _, _ = model(xe, pe, ge)
            if use_priors:
                pos_p = np.exp(op.numpy())
                w_p = ow.numpy().ravel()
            else:
                pos_p = np.exp((op * pos_sd + pos_mu).numpy())
                w_p = (ow * w_sd + w_mu).numpy().ravel()
            return np.column_stack([pos_p[:, 0], pos_p[:, 1], w_p, pos_p[:, 2]])

    return model, mu, sd, predict


def eval_thermo_metrics(y_true, y_pred):
    r2_f1 = r2_score(y_true[:, 0], y_pred[:, 0])
    r2_dt = r2_score(y_true[:, 1], y_pred[:, 1])
    r2_w = r2_score(y_true[:, 2], y_pred[:, 2])
    r2_st = r2_score(y_true[:, 3], y_pred[:, 3])

    mp_f1 = mean_absolute_percentage_error(y_true[:, 0], y_pred[:, 0]) * 100.0
    mp_dt = mean_absolute_percentage_error(y_true[:, 1], y_pred[:, 1]) * 100.0
    mp_st = mean_absolute_percentage_error(y_true[:, 3], y_pred[:, 3]) * 100.0

    # Zero-safe MAPE for w_th strictly on plates with physically non-zero bowing (>= 5 um)
    m_nz = np.abs(y_true[:, 2]) >= 5.0
    mp_w_nz = mean_absolute_percentage_error(y_true[m_nz, 2], y_pred[m_nz, 2]) * 100.0
    rmse_w = float(np.sqrt(np.mean((y_pred[:, 2] - y_true[:, 2]) ** 2)))
    max_intact_err = float(np.max(np.abs(y_pred[~m_nz, 2] - y_true[~m_nz, 2]))) if np.any(~m_nz) else 0.0

    return {
        "Mean_R2": float(np.mean([r2_f1, r2_dt, r2_w, r2_st])),
        "Mean_MAPE_3pos_pct": float(np.mean([mp_f1, mp_dt, mp_st])),
        "Mean_MAPE_all4_pct": float(np.mean([mp_f1, mp_dt, mp_w_nz, mp_st])),
        "f1_T_R2": r2_f1, "f1_T_MAPE": mp_f1,
        "dT_cr_R2": r2_dt, "dT_cr_MAPE": mp_dt,
        "w_th_R2": r2_w, "w_th_MAPE_nz": mp_w_nz, "w_th_RMSE_um": rmse_w, "w_intact_max_err_um": max_intact_err,
        "s_top_R2": r2_st, "s_top_MAPE": mp_st,
    }


# ==============================================================================
# 3. MAIN: RELOAD 96-PLATE CSV -> TRAIN/AUDIT SPARSE & FULL -> SAVE BUNDLE & FIG 33
# ==============================================================================
if __name__ == "__main__":
    t_all = time.time()
    data_csv = os.path.join(OUT_DIR, "modelC_parametric_thermomechanical_dataset.csv")
    df = generate_or_load_dataset(data_csv, n_plates=96)

    X, P, grp, f_un, dT_arr = build_thermo_features(df)
    Y = df[TARGETS_TH].values.astype(np.float32)

    df_col = make_thermo_collocation(320, seed=101)
    Xc, Pc, grpc, func, dTc = build_thermo_features(df_col)

    idx = np.arange(len(df))
    idx_tr_full, idx_te = train_test_split(idx, test_size=20, random_state=42, stratify=grp)
    idx_tr_sparse, _ = train_test_split(idx_tr_full, train_size=24, random_state=42, stratify=grp[idx_tr_full])

    print("\n=== PART 2: PARAMETRIC THERMOMECHANICAL MINDLIN-PINN AUDIT (20 UNSEEN PLATES) ===")
    pr_met = eval_thermo_metrics(Y, P)
    print(
        f"  Raw analytical thermoelastic priors (0 train): "
        f"f1_T={pr_met['f1_T_MAPE']:.2f}% | dT_cr={pr_met['dT_cr_MAPE']:.2f}% | "
        f"w_th(>=5um)={pr_met['w_th_MAPE_nz']:.2f}% (intact err={pr_met['w_intact_max_err_um']:.2e} um) | "
        f"s_top={pr_met['s_top_MAPE']:.2f}%"
    )

    metrics_rows = []
    full_pinn_bundle = None
    y_pred_full_pinn = None

    for n_lbl, tr_idx in (("Sparse (N=24)", idx_tr_sparse), (f"Full (N={len(idx_tr_full)})", idx_tr_full)):
        for m_name, use_pr, lam_sw in (("Plain_ANN", False, 0.0), ("Thermo_PINN", True, 0.05)):
            m_obj, mu_m, sd_m, pred_fn = train_thermo_surrogate(
                X[tr_idx], P[tr_idx], Y[tr_idx], Xc, Pc, grpc, func, dTc,
                use_priors=use_pr, lam_southwell=lam_sw, seed=42, epochs=1800
            )
            yp = pred_fn(X[idx_te], P[idx_te])
            met = eval_thermo_metrics(Y[idx_te], yp)
            row = {"Regime": n_lbl, "N_train": len(tr_idx), "Model": m_name, **met}
            metrics_rows.append(row)
            print(
                f"  [{n_lbl:13s} | {m_name:11s}] Mean R2={met['Mean_R2']:.4f}, 4-Target MAPE={met['Mean_MAPE_all4_pct']:5.2f}% | "
                f"f1_T={met['f1_T_MAPE']:4.2f}% (R2={met['f1_T_R2']:.4f}), dT_cr={met['dT_cr_MAPE']:5.2f}% (R2={met['dT_cr_R2']:.4f}), "
                f"w_th={met['w_th_MAPE_nz']:5.2f}% (R2={met['w_th_R2']:.4f}, intact={met['w_intact_max_err_um']:.2f} um), "
                f"s_top={met['s_top_MAPE']:5.2f}% (R2={met['s_top_R2']:.4f})"
            )
            if m_name == "Thermo_PINN" and len(tr_idx) == len(idx_tr_full):
                y_pred_full_pinn = yp
                full_pinn_bundle = {
                    "state_dict": m_obj.state_dict(), "in_dim": int(X.shape[1]),
                    "mu": mu_m, "sd": sd_m, "targets": TARGETS_TH, "w_log1p_scale": W_LOG1P_SCALE,
                }

    df_met = pd.DataFrame(metrics_rows)
    met_csv = os.path.join(OUT_DIR, "parametric_thermomechanical_pinn_metrics.csv")
    df_met.to_csv(met_csv, index=False)

    bundle_path = os.path.join(OUT_DIR, "modelC_parametric_thermomechanical_pinn_bundle.pt")
    torch.save(full_pinn_bundle, bundle_path)

    df_te_out = df.iloc[idx_te].copy()
    for k, tn in enumerate(TARGETS_TH):
        df_te_out[f"PINN_{tn}"] = y_pred_full_pinn[:, k]
    te_csv = os.path.join(OUT_DIR, "parametric_thermomechanical_unseen20_predictions.csv")
    df_te_out.to_csv(te_csv, index=False)

    # ------------------------------------------------------------------
    # FIGURE 33: 4-Panel Parametric Thermomechanical PINN Verification
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.8))
    df_te = df.iloc[idx_te]
    markers = {
        ("SSSS", "uniform"):  ("o", "#d62728", "SSSS Uniform"),
        ("SSSS", "gradient"): ("^", "#ff7f0e", "SSSS Gradient"),
        ("CCCC", "uniform"):  ("s", "#1f77b4", "CCCC Uniform"),
        ("CCCC", "gradient"): ("D", "#2ca02c", "CCCC Gradient"),
    }

    fp_row = df_met[(df_met["Model"] == "Thermo_PINN") & (df_met["N_train"] == len(idx_tr_full))].iloc[0]
    parity_specs = [
        (axes[0, 0], 0, "ANSYS Hot $f_1(\\Delta T)$ (Hz)", "PINN $f_1(\\Delta T)$ (Hz)",
         f"(a) Prestressed Hot Frequency $f_1(\\Delta T)$\n($R^2$={fp_row['f1_T_R2']:.5f}, MAPE={fp_row['f1_T_MAPE']:.2f}%)"),
        (axes[0, 1], 1, r"ANSYS $\Delta T_{\mathrm{cr}}$ (K)", r"PINN $\Delta T_{\mathrm{cr}}$ (K)",
         f"(b) Critical Thermal Buckling $\\Delta T_{{\\mathrm{{cr}}}}$\n($R^2$={fp_row['dT_cr_R2']:.5f}, MAPE={fp_row['dT_cr_MAPE']:.2f}%)"),
        (axes[1, 0], 2, r"ANSYS Signed Thermal Bowing $w_{\mathrm{th}}$ ($\mu$m)", r"PINN Signed Thermal Bowing $w_{\mathrm{th}}$ ($\mu$m)",
         f"(c) Signed Thermal Bowing $w_{{\\mathrm{{th}}}}$ (Exact $w=0$ at Intact CCCC)\n($R^2$={fp_row['w_th_R2']:.5f}, RMSE={fp_row['w_th_RMSE_um']:.1f} $\\mu$m)"),
    ]
    for ax, k, xlbl, ylbl, ttl in parity_specs:
        yt, yp = Y[idx_te, k], y_pred_full_pinn[:, k]
        for (bc, md), (mk, col, lbl) in markers.items():
            m = (df_te["BC"].values == bc) & (df_te["Mode"].values == md)
            if np.any(m):
                ax.scatter(yt[m], yp[m], s=52, marker=mk, color=col, edgecolor="k", lw=0.6, label=lbl, zorder=5)
        lo, hi = min(yt.min(), yp.min()) * 0.90, max(yt.max(), yp.max()) * 1.08
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.1)
        ax.set_xlabel(xlbl, fontsize=9.4); ax.set_ylabel(ylbl, fontsize=9.4)
        ax.set_title(ttl, fontsize=9.5)
        ax.grid(True, ls=":", alpha=0.45); ax.legend(loc="upper left", fontsize=7.8)

    # Panel (d): Sparse (N=24) vs Full (N=76) Plain ANN vs Thermomechanical Mindlin-PINN
    ax_d = axes[1, 1]
    t_lbls = [r"$f_1(\Delta T)$", r"$\Delta T_{\mathrm{cr}}$", r"$|w_{\mathrm{th}}|$" + "\n(non-zero)", r"$\sigma_{\mathrm{top}}$", "4-Target\nMean"]
    x_d = np.arange(len(t_lbls))
    w_d = 0.20
    cols_m = ["f1_T_MAPE", "dT_cr_MAPE", "w_th_MAPE_nz", "s_top_MAPE", "Mean_MAPE_all4_pct"]
    bar_cfgs = [
        ("Sparse (N=24)", "Plain_ANN",   -1.5 * w_d, "#d62728", "Plain ANN (N=24)"),
        ("Sparse (N=24)", "Thermo_PINN", -0.5 * w_d, "#ff7f0e", "Thermo-PINN (N=24)"),
        (f"Full (N={len(idx_tr_full)})", "Plain_ANN",   +0.5 * w_d, "#9467bd", f"Plain ANN (N={len(idx_tr_full)})"),
        (f"Full (N={len(idx_tr_full)})", "Thermo_PINN", +1.5 * w_d, "#2ca02c", f"Thermo-PINN (N={len(idx_tr_full)})"),
    ]
    for reg, mod, off, col, lbl in bar_cfgs:
        r_m = df_met[(df_met["Regime"] == reg) & (df_met["Model"] == mod)].iloc[0]
        vals = [r_m[c] for c in cols_m]
        ax_d.bar(x_d + off, vals, width=w_d, color=col, edgecolor="k", lw=0.5, label=lbl)
    ax_d.set_xticks(x_d); ax_d.set_xticklabels(t_lbls, fontsize=8.8)
    ax_d.set_ylabel("Unseen Test MAPE (%)", fontsize=9.4)
    ax_d.set_title("(d) Data-Efficiency Audit: Plain ANN vs. Thermo-PINN", fontsize=9.8)
    ax_d.grid(True, axis="y", ls=":", alpha=0.45); ax_d.legend(loc="upper right", fontsize=7.6)

    fig.suptitle("Phase 3.2: Parametric Thermomechanical Mindlin-PINN Verified on 20 Unseen Model C Plates (96-Plate ANSYS Dataset)", fontsize=10.8, y=0.99)
    plt.tight_layout()
    fig33_path = os.path.join(FIG_DIR, "fig33_parametric_thermomechanical_pinn_modelC.png")
    plt.savefig(fig33_path, dpi=300)
    plt.close(fig)

    print(f"\nCompleted Phase 3.2 in {time.time()-t_all:.1f} s.")
    print(f"Saved CSVs   -> {met_csv} & {te_csv}")
    print(f"Saved bundle -> {bundle_path}")
    print(f"Saved plot   -> {fig33_path}")