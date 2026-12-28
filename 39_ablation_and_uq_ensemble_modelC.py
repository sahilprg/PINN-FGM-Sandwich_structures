import os
import math
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import qmc, norm
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_percentage_error
import matplotlib.pyplot as plt

import config as _cfg
BASE_DIR = str(_cfg.BASE_DIR)
SM_CSV = os.path.join(BASE_DIR, "results", "20_modelC_fine24_dataset.csv")
BUCK_CSV = os.path.join(BASE_DIR, "results", "modelC_fine24_buckling_dataset.csv")
OUT_DIR = os.path.join(BASE_DIR, "results", "pinn_ablation_uq_modelC")
FIG_DIR = os.path.join(BASE_DIR, "paper_figures")

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

E_AL, NU_AL, RHO_AL = 70e9, 0.30, 2707.0
E_CER, NU_CER, RHO_CER = 380e9, 0.30, 3800.0
BC_LIST = ["CCCC", "SCSC", "CSCS", "SSSS", "CFCF", "CFFF"]
BC_TO_IDX = {bc: i for i, bc in enumerate(BC_LIST)}
TARGETS_SM = ["f1_Hz", "w_max_mm", "Top_Al2O3_MPa", "Bot_Al_MPa", "Strain_max"]


def pick_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"None of {candidates} found in columns: {list(df.columns)}")


def section_and_5target_priors(a_m, b_m, h_m, cf, n_grad, d_m, bc, load_N=1000.0):
    t1, t2, t3, t4 = -h_m / 2.0, -cf * h_m / 2.0, +cf * h_m / 2.0, +h_m / 2.0
    layers = []
    if t2 > t1 + 1e-12:
        layers.append((t1, t2, E_AL, RHO_AL))
    if cf > 1e-6:
        zs = np.linspace(t2, t3, 21)
        for i in range(20):
            zm = 0.5 * (zs[i] + zs[i + 1])
            vc = ((zm - t2) / (t3 - t2)) ** n_grad if n_grad > 0 else 1.0
            layers.append((zs[i], zs[i + 1], E_AL + (E_CER - E_AL) * vc, RHO_AL + (RHO_CER - RHO_AL) * vc))
    if t4 > t3 + 1e-12:
        layers.append((t3, t4, E_CER, RHO_CER))

    A = B = D = G_int = m_bar = 0.0
    for za, zb, Ei, rhoi in layers:
        Qi = Ei / (1.0 - NU_AL ** 2)
        Gi = Ei / (2.0 * (1.0 + NU_AL))
        dz = zb - za
        A += Qi * dz
        B += Qi * 0.5 * (zb ** 2 - za ** 2)
        D += Qi * (1.0 / 3.0) * (zb ** 3 - za ** 3)
        G_int += Gi * dz
        m_bar += rhoi * dz

    z0 = B / A
    D_eff = D - (B ** 2) / A
    S_voigt = (5.0 / 6.0) * G_int
    area_net = max(a_m * b_m - math.pi * ((0.5 * d_m) ** 2), 1e-6)
    p0 = load_N / area_net

    if bc == "SSSS":
        lam = (math.pi / a_m) ** 2 + (math.pi / b_m) ** 2
        w_bend = (16.0 * p0 / (math.pi ** 2)) / (D_eff * (lam ** 2)) / 1.0242
        m_char = 0.048 * p0 * (min(a_m, b_m) ** 2)
    elif bc == "CCCC":
        lam = 0.967 * (4.0 * math.pi ** 2 / 3.0) * math.sqrt(
            3.0 / (a_m ** 4) + 3.0 / (b_m ** 4) + 2.0 / ((a_m ** 2) * (b_m ** 2))
        )
        w_bend = 1.6386 * p0 / (D_eff * (lam ** 2))
        m_char = 0.051 * p0 * (min(a_m, b_m) ** 2)
    elif bc == "SCSC":
        lam = math.sqrt((math.pi / a_m) ** 4 + (4.73004 / b_m) ** 4 + 2.0 * ((math.pi / a_m) ** 2) * (12.3026 / (b_m ** 2)))
        w_bend = 1.6116 * p0 / (D_eff * (lam ** 2))
        m_char = 0.050 * p0 * (min(a_m, b_m) ** 2)
    elif bc == "CSCS":
        lam = math.sqrt((4.73004 / a_m) ** 4 + (math.pi / b_m) ** 4 + 2.0 * (12.3026 / (a_m ** 2)) * ((math.pi / b_m) ** 2))
        w_bend = 1.6116 * p0 / (D_eff * (lam ** 2))
        m_char = 0.050 * p0 * (min(a_m, b_m) ** 2)
    elif bc == "CFCF":
        lam = (4.73004 / a_m) ** 2
        w_bend = (p0 * (a_m ** 4)) / (384.0 * D_eff)
        m_char = (p0 * (a_m ** 2)) / 12.0
    elif bc == "CFFF":
        lam = (1.87510 / a_m) ** 2
        w_bend = (p0 * (a_m ** 4)) / (8.0 * D_eff)
        m_char = (p0 * (a_m ** 2)) / 2.0
    else:
        raise ValueError(bc)

    shear_fac = 1.0 + D_eff * lam / S_voigt
    f1_pr = (1.0 / (2.0 * math.pi)) * math.sqrt((D_eff * (lam ** 2) / m_bar) / shear_fac)
    w_pr_mm = (w_bend * shear_fac) * 1e3

    z_top = max(0.5 * h_m - z0, 1e-6)
    z_bot = max(0.5 * h_m + z0, 1e-6)
    # Bending curvature kappa ~ m_char / D_eff -> outer skin stresses (MPa) & bottom Al strain
    s_top_pr = (E_CER / (1.0 - NU_CER ** 2)) * z_top * (m_char / D_eff) / 1e6
    s_bot_pr = (E_AL / (1.0 - NU_AL ** 2)) * z_bot * (m_char / D_eff) / 1e6
    eps_pr = (s_bot_pr * 1e6) / E_AL
    ratio_asym = (E_CER * z_top) / (E_AL * z_bot)

    return {
        "D_eff": D_eff, "S_voigt": S_voigt, "m_bar": m_bar, "z0": z0,
        "priors": np.array([f1_pr, w_pr_mm, s_top_pr, s_bot_pr, eps_pr], dtype=np.float32),
        "log_ratio_asym": math.log(ratio_asym),
    }


def build_sm_arrays(df):
    X_l, P_l, bc_l, lr_l = [], [], [], []
    for _, r in df.iterrows():
        a_m, b_m, h_m = r["a_mm"] * 1e-3, r["b_mm"] * 1e-3, r["h_mm"] * 1e-3
        d_m = r["d_hole_mm"] * 1e-3
        cf, n_g, bc = float(r["core_frac"]), float(r["n_grad"]), str(r["BC"])
        load_N = float(r.get("Load_N", 1000.0))
        info = section_and_5target_priors(a_m, b_m, h_m, cf, n_g, d_m, bc, load_N)
        dr = d_m / min(a_m, b_m)
        bc_oh = [1.0 if bc == name else 0.0 for name in BC_LIST]
        X_l.append([
            math.log(a_m), math.log(b_m), math.log(h_m),
            a_m / b_m, h_m / min(a_m, b_m),
            cf, math.log1p(n_g), dr,
            info["z0"] / h_m,
            math.log(info["D_eff"] / (info["S_voigt"] * (min(a_m, b_m) ** 2))),
        ] + bc_oh)
        P_l.append(info["priors"])
        bc_l.append(BC_TO_IDX[bc])
        lr_l.append(info["log_ratio_asym"])
    return (
        np.asarray(X_l, dtype=np.float32),
        np.asarray(P_l, dtype=np.float32),
        np.asarray(bc_l, dtype=np.int64),
        np.asarray(lr_l, dtype=np.float32),
    )


def make_collocation_df(n_col=320, seed=77):
    sampler = qmc.LatinHypercube(d=6, seed=seed)
    u = sampler.random(n=n_col)
    rows = []
    for i in range(n_col):
        a_mm = 80.0 + 100.0 * u[i, 0]
        b_mm = 80.0 + 100.0 * u[i, 1]
        h_mm = 3.0 + 7.0 * u[i, 2]
        cf = float(u[i, 3] * 0.80)
        n_g = 0.2 * (50.0 ** u[i, 4])
        d_mm = 0.0 if u[i, 5] < 0.15 else (0.35 * (u[i, 5] - 0.15) / 0.85) * min(a_mm, b_mm)
        rows.append({"BC": BC_LIST[i % 6], "a_mm": a_mm, "b_mm": b_mm, "h_mm": h_mm, "core_frac": cf, "n_grad": n_g, "d_hole_mm": d_mm, "Load_N": 1000.0})
    return pd.DataFrame(rows)


class FiveTargetMindlinPINN(nn.Module):
    def __init__(self, in_dim: int, use_priors: bool = True):
        super().__init__()
        self.use_priors = use_priors
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 32), nn.Tanh(),
            nn.Linear(32, 5),
        )
        if use_priors:
            nn.init.normal_(self.net[-1].weight, std=0.01)
            nn.init.zeros_(self.net[-1].bias)
        self.c_rayleigh = nn.Parameter(torch.zeros(len(BC_LIST)))

    def forward(self, x_s, log_priors):
        out = self.net(x_s)
        if self.use_priors:
            return log_priors + out, out
        return out, out


def train_one_sm_model(
    X_tr, P_tr, Y_tr, X_c, P_c, bc_c, lr_c,
    use_priors=True, lam_hooke=0.0, lam_asym=0.0, lam_ray=0.0,
    seed=42, epochs=1300,
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-8
    X_tr_s = torch.tensor((X_tr - mu) / sd, dtype=torch.float32)
    X_c_s = torch.tensor((X_c - mu) / sd, dtype=torch.float32)

    lp_tr = torch.tensor(np.log(P_tr), dtype=torch.float32)
    ly_tr = torch.tensor(np.log(Y_tr), dtype=torch.float32)
    lp_c = torch.tensor(np.log(P_c), dtype=torch.float32)
    bc_c_t = torch.tensor(bc_c, dtype=torch.long)
    lr_c_t = torch.tensor(lr_c, dtype=torch.float32)

    # For Plain ANN (use_priors=False), standardize log targets so training is fair and stable
    ly_mu = ly_tr.mean(dim=0, keepdim=True)
    ly_sd = ly_tr.std(dim=0, keepdim=True) + 1e-8

    model = FiveTargetMindlinPINN(X_tr.shape[1], use_priors=use_priors)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    log_E_Al_MPa = math.log(E_AL / 1e6)  # log(70000 MPa)

    for _ in range(epochs):
        opt.zero_grad()
        pred_raw, _ = model(X_tr_s, lp_tr)
        if use_priors:
            loss_data = torch.mean((pred_raw - ly_tr) ** 2)
        else:
            loss_data = torch.mean((pred_raw - (ly_tr - ly_mu) / ly_sd) ** 2)

        loss = loss_data
        if use_priors and (lam_hooke > 0 or lam_asym > 0 or lam_ray > 0):
            pred_c, d_c = model(X_c_s, lp_c)
            if lam_hooke > 0:
                # Hooke's law on bottom Al skin: log(sigma_bot_MPa) - log(E_Al_MPa) - log(strain_max) = 0
                res_hooke = (pred_c[:, 3] - log_E_Al_MPa) - pred_c[:, 4]
                loss = loss + lam_hooke * torch.mean(res_hooke ** 2)
            if lam_asym > 0:
                # Dual-skin neutral-axis asymmetry: log(sigma_top / sigma_bot) = log_ratio_asym
                res_asym = (pred_c[:, 2] - pred_c[:, 3]) - lr_c_t
                loss = loss + lam_asym * torch.mean(res_asym ** 2)
            if lam_ray > 0:
                # Aspect-ratio-invariant Rayleigh balance: 2*delta_f + delta_w = c_BC
                res_ray = (2.0 * d_c[:, 0] + d_c[:, 1]) - model.c_rayleigh[bc_c_t]
                loss = loss + lam_ray * torch.mean(res_ray ** 2)

        loss.backward()
        opt.step()
        sch.step()

    def predict(X_ev, P_ev):
        model.eval()
        with torch.no_grad():
            xe = torch.tensor((X_ev - mu) / sd, dtype=torch.float32)
            lpe = torch.tensor(np.log(P_ev), dtype=torch.float32)
            pr, _ = model(xe, lpe)
            log_pred = pr if use_priors else (pr * ly_sd + ly_mu)
            return log_pred.numpy(), np.exp(log_pred.numpy())

    return model, mu, sd, predict


# ==============================================================================
# PART 2: BUCKLING 3-STAGE ABLATION HELPERS
# ==============================================================================
def buckling_priors(a_m, b_m, h_m, cf, n_grad, d_m, bc):
    info = section_and_5target_priors(a_m, b_m, h_m, cf, n_grad, d_m, bc, load_N=1000.0)
    D_eff, S_v, m_bar = info["D_eff"], info["S_voigt"], info["m_bar"]
    ar = a_m / b_m
    if bc == "SSSS":
        k_bc = min((m / ar + ar / m) ** 2 for m in (1, 2, 3, 4))
    else:  # CCCC smooth Rayleigh-Ritz approximation
        k_bc = 7.0 + 3.07 / (ar ** 2) if ar >= 1.0 else (4.0 / (ar ** 2) + 2.5 + 3.57 * (ar ** 2))
    N_cl = k_bc * (math.pi ** 2) * D_eff / (b_m ** 2)
    N_pr_kNm = (N_cl / (1.0 + N_cl / S_v)) / 1e3
    f1_pr = float(info["priors"][0])
    return N_pr_kNm, f1_pr, info["z0"], D_eff, S_v


def run_buckling_ablation():
    df_b = pd.read_csv(BUCK_CSV)
    col_ncr = pick_col(df_b, ["Ncr_kN_m", "N_cr_kN_m", "Ncr_Mode1_kN_m", "N_cr1_kN_m"])
    col_f1 = pick_col(df_b, ["f1_Hz", "f1_Mode1_Hz"])

    X_l, P_l, bc_l, dr_l = [], [], [], []
    for _, r in df_b.iterrows():
        a_m, b_m, h_m, d_m = float(r["a_m"]), float(r["b_m"]), float(r["h_m"]), float(r["D_m"])
        cf, n_g, bc = float(r["Core_Frac"]), float(r["n"]), str(r["BC"])
        N_pr, f1_pr, z0, D_eff, S_v = buckling_priors(a_m, b_m, h_m, cf, n_g, d_m, bc)
        dr = d_m / min(a_m, b_m)
        X_l.append([
            math.log(a_m), math.log(b_m), math.log(h_m), a_m / b_m, h_m / min(a_m, b_m),
            cf, math.log1p(n_g), dr, z0 / h_m, math.log(D_eff / (S_v * min(a_m, b_m) ** 2)),
            1.0 if bc == "CCCC" else 0.0,
        ])
        P_l.append([N_pr, f1_pr])
        bc_l.append(1 if bc == "CCCC" else 0)
        dr_l.append(dr)

    X = np.asarray(X_l, dtype=np.float32)
    P = np.asarray(P_l, dtype=np.float32)
    Y = df_b[[col_ncr, col_f1]].values.astype(np.float32)
    bc_arr = np.asarray(bc_l, dtype=np.int64)

    idx = np.arange(len(df_b))
    idx_tr_full, idx_te = train_test_split(idx, test_size=0.20, random_state=42, stratify=bc_arr)

    # Collocation plates for vib-buckling invariant
    sampler = qmc.LatinHypercube(d=6, seed=99)
    u = sampler.random(n=320)
    Xc_l, Pc_l, bcc_l, drc_l = [], [], [], []
    for i in range(320):
        a_m, b_m, h_m = (80 + 100 * u[i, 0]) * 1e-3, (80 + 100 * u[i, 1]) * 1e-3, (3 + 7 * u[i, 2]) * 1e-3
        cf, n_g = float(u[i, 3] * 0.80), 0.2 * (50.0 ** u[i, 4])
        dr = 0.0 if u[i, 5] < 0.15 else 0.35 * (u[i, 5] - 0.15) / 0.85
        d_m = dr * min(a_m, b_m)
        bc = "CCCC" if (i % 2 == 1) else "SSSS"
        N_pr, f1_pr, z0, D_eff, S_v = buckling_priors(a_m, b_m, h_m, cf, n_g, d_m, bc)
        Xc_l.append([math.log(a_m), math.log(b_m), math.log(h_m), a_m / b_m, h_m / min(a_m, b_m), cf, math.log1p(n_g), dr, z0 / h_m, math.log(D_eff / (S_v * min(a_m, b_m) ** 2)), 1.0 if bc == "CCCC" else 0.0])
        Pc_l.append([N_pr, f1_pr]); bcc_l.append(1 if bc == "CCCC" else 0); drc_l.append(dr)
    X_c, P_c = np.asarray(Xc_l, dtype=np.float32), np.asarray(Pc_l, dtype=np.float32)
    bc_c, dr_c = torch.tensor(bcc_l, dtype=torch.long), torch.tensor(drc_l, dtype=torch.float32)

    stages = [
        ("B0_Plain_ANN", False, 0.0),
        ("B1_FSDT_Prior", True, 0.0),
        ("B2_Full_Buckling_PINN", True, 0.12),
    ]
    rows = []
    for n_tr in (30, 192):
        if n_tr < len(idx_tr_full):
            sub_idx, _ = train_test_split(idx_tr_full, train_size=n_tr, random_state=42, stratify=bc_arr[idx_tr_full])
        else:
            sub_idx = idx_tr_full

        mu = X[sub_idx].mean(axis=0, keepdims=True)
        sd = X[sub_idx].std(axis=0, keepdims=True) + 1e-8
        Xtr_s = torch.tensor((X[sub_idx] - mu) / sd)
        Xte_s = torch.tensor((X[idx_te] - mu) / sd)
        Xc_s = torch.tensor((X_c - mu) / sd)
        lp_tr, ly_tr = torch.tensor(np.log(P[sub_idx])), torch.tensor(np.log(Y[sub_idx]))
        lp_te = torch.tensor(np.log(P[idx_te]))
        ly_mu, ly_sd = ly_tr.mean(dim=0, keepdim=True), ly_tr.std(dim=0, keepdim=True) + 1e-8

        for name, use_pr, lam_vb in stages:
            torch.manual_seed(42)
            net = nn.Sequential(nn.Linear(X.shape[1], 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, 2))
            if use_pr:
                nn.init.normal_(net[-1].weight, std=0.01); nn.init.zeros_(net[-1].bias)
            c_bc = nn.Parameter(torch.zeros(2))
            d_bc = nn.Parameter(torch.zeros(2))
            opt = torch.optim.AdamW(list(net.parameters()) + [c_bc, d_bc], lr=3e-3, weight_decay=2e-4)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=1300, eta_min=1e-4)
            for _ in range(1300):
                opt.zero_grad()
                o = net(Xtr_s)
                loss = torch.mean(((lp_tr + o) - ly_tr) ** 2) if use_pr else torch.mean((o - (ly_tr - ly_mu) / ly_sd) ** 2)
                if use_pr and lam_vb > 0:
                    dc = net(Xc_s)
                    res_vb = (dc[:, 0] - 2.0 * dc[:, 1]) - (c_bc[bc_c] + d_bc[bc_c] * (dr_c ** 2))
                    loss = loss + lam_vb * torch.mean(res_vb ** 2)
                loss.backward(); opt.step(); sch.step()

            with torch.no_grad():
                ot = net(Xte_s)
                yp = np.exp((lp_te + ot).numpy()) if use_pr else np.exp((ot * ly_sd + ly_mu).numpy())
            ncr_r2 = r2_score(Y[idx_te, 0], yp[:, 0])
            ncr_mape = mean_absolute_percentage_error(Y[idx_te, 0], yp[:, 0]) * 100.0
            f1_mape = mean_absolute_percentage_error(Y[idx_te, 1], yp[:, 1]) * 100.0
            rows.append({"N_train": n_tr, "Stage": name, "Ncr_R2": ncr_r2, "Ncr_MAPE_pct": ncr_mape, "f1_MAPE_pct": f1_mape})
            print(f"  [Buckling N={n_tr:3d}] {name:22s} | N_cr R2={ncr_r2:.4f}, MAPE={ncr_mape:5.2f}% | f1 MAPE={f1_mape:4.2f}%")

    return pd.DataFrame(rows)


# ==============================================================================
# MAIN: RUN ABLATION + 5-SEED DEEP ENSEMBLE UQ + GENERATE FIG 25 & FIG 26
# ==============================================================================
if __name__ == "__main__":
    t_start = time.time()
    df_sm = pd.read_csv(SM_CSV)
    X_sm, P_sm, bc_sm, lr_sm = build_sm_arrays(df_sm)
    Y_sm = df_sm[TARGETS_SM].values.astype(np.float32)

    df_col = make_collocation_df(320, seed=77)
    X_c, P_c, bc_c, lr_c = build_sm_arrays(df_col)

    idx = np.arange(len(df_sm))
    idx_tr_full, idx_te = train_test_split(idx, test_size=0.20, random_state=42, stratify=bc_sm)

    # --- PART 1A: 5-STAGE STATIC-MODAL ABLATION ---
    print("=== PART 1A: 5-STAGE STATIC-MODAL PHYSICS ABLATION (Model C, 5 Coupled Targets) ===")
    sm_stages = [
        ("A0_Plain_ANN",      False, 0.00, 0.00, 0.00),
        ("A1_FSDT_Priors",    True,  0.00, 0.00, 0.00),
        ("A2_+Hooke",         True,  0.15, 0.00, 0.00),
        ("A3_+Asym_Stress",   True,  0.15, 0.15, 0.00),
        ("A4_Full_PINN",      True,  0.15, 0.15, 0.05),
    ]
    ab_sm_rows = []
    for n_tr in (48, 288):
        if n_tr < len(idx_tr_full):
            sub_idx, _ = train_test_split(idx_tr_full, train_size=n_tr, random_state=42, stratify=bc_sm[idx_tr_full])
        else:
            sub_idx = idx_tr_full

        for s_name, use_pr, lh, la, lr in sm_stages:
            _, _, _, pred_fn = train_one_sm_model(
                X_sm[sub_idx], P_sm[sub_idx], Y_sm[sub_idx], X_c, P_c, bc_c, lr_c,
                use_priors=use_pr, lam_hooke=lh, lam_asym=la, lam_ray=lr, seed=42, epochs=1300
            )
            _, y_pred = pred_fn(X_sm[idx_te], P_sm[idx_te])
            r2s = [r2_score(Y_sm[idx_te, k], y_pred[:, k]) for k in range(5)]
            mapes = [mean_absolute_percentage_error(Y_sm[idx_te, k], y_pred[:, k]) * 100.0 for k in range(5)]
            row = {
                "N_train": n_tr, "Stage": s_name,
                "Mean_R2": float(np.mean(r2s)), "Mean_MAPE_pct": float(np.mean(mapes)),
                "f1_MAPE": mapes[0], "w_MAPE": mapes[1], "s_top_MAPE": mapes[2], "s_bot_MAPE": mapes[3], "eps_MAPE": mapes[4],
            }
            ab_sm_rows.append(row)
            print(
                f"  [Static-Modal N={n_tr:3d}] {s_name:16s} | Mean R2={row['Mean_R2']:.4f}, Mean MAPE={row['Mean_MAPE_pct']:5.2f}% "
                f"(f1={mapes[0]:.2f}%, w={mapes[1]:.2f}%, s_top={mapes[2]:.2f}%, s_bot={mapes[3]:.2f}%)"
            )

    df_ab_sm = pd.DataFrame(ab_sm_rows)
    df_ab_sm.to_csv(os.path.join(OUT_DIR, "ablation_static_modal_modelC.csv"), index=False)

    # --- PART 1B: 3-STAGE BUCKLING ABLATION ---
    print("\n=== PART 1B: 3-STAGE BUCKLING PHYSICS ABLATION (Model C, 240 Fine-24 Plates) ===")
    df_ab_buck = run_buckling_ablation()
    df_ab_buck.to_csv(os.path.join(OUT_DIR, "ablation_buckling_modelC.csv"), index=False)

    # --- PART 2: 5-SEED DEEP ENSEMBLE UQ + CALIBRATION + OOD DETECTION ---
    print("\n=== PART 2: 5-SEED DEEP-ENSEMBLE UQ & CALIBRATION (Full Model C Mindlin-PINN) ===")
    # Split 288 training plates into 240 fit + 48 calibration plates for honest post-hoc UQ scaling
    idx_fit, idx_cal = train_test_split(idx_tr_full, test_size=48, random_state=123, stratify=bc_sm[idx_tr_full])

    seeds = [11, 22, 33, 44, 55]
    ens_models = []
    cal_log_preds, te_log_preds = [], []

    # Build 60 Out-of-Distribution (OOD) plates (extreme holes, ultra-thin h, extreme aspect ratio)
    rng = np.random.default_rng(2026)
    ood_rows = []
    for i in range(60):
        mode = i % 3
        if mode == 0:    # Extreme cut-out D/min(a,b) in [0.48, 0.65]
            a_mm, b_mm, h_mm, dr = 110.0, 110.0, 5.5, float(rng.uniform(0.48, 0.65))
        elif mode == 1:  # Ultra-thin plate h in [1.2, 2.0] mm
            a_mm, b_mm, h_mm, dr = 150.0, 150.0, float(rng.uniform(1.2, 2.0)), 0.20
        else:            # Extreme aspect ratio a/b in [2.6, 3.4]
            a_mm, b_mm, h_mm, dr = float(rng.uniform(210.0, 260.0)), 80.0, 5.0, 0.20
        ood_rows.append({"BC": BC_LIST[i % 6], "a_mm": a_mm, "b_mm": b_mm, "h_mm": h_mm, "core_frac": 0.60, "n_grad": 2.0, "d_hole_mm": dr * min(a_mm, b_mm), "Load_N": 1000.0})
    X_ood, P_ood, _, _ = build_sm_arrays(pd.DataFrame(ood_rows))
    ood_log_preds = []

    for sd_val in seeds:
        m_i, mu_i, sd_i, pred_fn = train_one_sm_model(
            X_sm[idx_fit], P_sm[idx_fit], Y_sm[idx_fit], X_c, P_c, bc_c, lr_c,
            use_priors=True, lam_hooke=0.15, lam_asym=0.15, lam_ray=0.05, seed=sd_val, epochs=1300
        )
        ens_models.append({"state_dict": m_i.state_dict(), "mu": mu_i, "sd": sd_i})
        lp_cal, _ = pred_fn(X_sm[idx_cal], P_sm[idx_cal])
        lp_te, _ = pred_fn(X_sm[idx_te], P_sm[idx_te])
        lp_ood, _ = pred_fn(X_ood, P_ood)
        cal_log_preds.append(lp_cal)
        te_log_preds.append(lp_te)
        ood_log_preds.append(lp_ood)

    cal_log_preds = np.stack(cal_log_preds, axis=0)  # (5, 48, 5)
    te_log_preds = np.stack(te_log_preds, axis=0)    # (5, 72, 5)
    ood_log_preds = np.stack(ood_log_preds, axis=0)  # (5, 60, 5)

    cal_mu = cal_log_preds.mean(axis=0)
    cal_std = cal_log_preds.std(axis=0, ddof=1) + 1e-6
    te_mu = te_log_preds.mean(axis=0)
    te_std = te_log_preds.std(axis=0, ddof=1) + 1e-6
    ood_std = ood_log_preds.std(axis=0, ddof=1) + 1e-6

    # Finite-sample split-conformal quantile calibration on held-out calibration set (guarantees >=95% nominal coverage)
    ly_cal = np.log(Y_sm[idx_cal])
    ly_te = np.log(Y_sm[idx_te])
    n_cal = len(ly_cal)
    q_lvl = min(math.ceil((n_cal + 1) * 0.95) / n_cal, 1.0)
    scores_cal = np.abs(ly_cal - cal_mu) / cal_std  # (48, 5)
    q95_conf = np.quantile(scores_cal, q_lvl, axis=0, method="higher")
    cal_scale = q95_conf / 1.96  # drop-in compatible: mu +/- 1.96*(cal_scale*std) == exact split-conformal 95% band
    te_std_cal = te_std * cal_scale[None, :]
    ood_std_cal = ood_std * cal_scale[None, :]

    uq_rows = []
    for k, tname in enumerate(TARGETS_SM):
        y_true = Y_sm[idx_te, k]
        y_ens = np.exp(te_mu[:, k])
        r2 = r2_score(y_true, y_ens)
        mape = mean_absolute_percentage_error(y_true, y_ens) * 100.0
        cov95_raw = float(np.mean(np.abs(ly_te[:, k] - te_mu[:, k]) <= 1.96 * te_std[:, k]) * 100.0)
        cov95_cal = float(np.mean(np.abs(ly_te[:, k] - te_mu[:, k]) <= 1.96 * te_std_cal[:, k]) * 100.0)
        id_u = float(np.mean(te_std_cal[:, k]) * 100.0)
        ood_u = float(np.mean(ood_std_cal[:, k]) * 100.0)
        ratio_ood = ood_u / max(id_u, 1e-6)
        uq_rows.append({
            "Target": tname, "Ens_R2": r2, "Ens_MAPE_pct": mape, "Cal_Scale": float(cal_scale[k]),
            "Raw_95_Cov_pct": cov95_raw, "Cal_95_Cov_pct": cov95_cal,
            "ID_Mean_Sigma_pct": id_u, "OOD_Mean_Sigma_pct": ood_u, "OOD_to_ID_Ratio": ratio_ood,
        })
        print(
            f"  [{tname:13s}] Ens R2={r2:.5f} | MAPE={mape:4.2f}% | "
            f"95% Cov: raw={cov95_raw:4.1f}% -> cal={cov95_cal:5.1f}% | "
            f"Mean sigma: ID={id_u:4.2f}% vs OOD={ood_u:5.2f}% ({ratio_ood:.2f}x OOD flag)"
        )

    df_uq = pd.DataFrame(uq_rows)
    df_uq.to_csv(os.path.join(OUT_DIR, "uq_ensemble_calibration_modelC.csv"), index=False)

    # Save reusable 5-seed UQ ensemble bundle for Phase 5 & Phase 6 Digital Twin
    bundle_path = os.path.join(OUT_DIR, "modelC_5seed_uq_ensemble_bundle.pt")
    torch.save({
        "members": ens_models,
        "in_dim": int(X_sm.shape[1]),
        "targets": TARGETS_SM,
        "bc_list": BC_LIST,
        "cal_scale": cal_scale,
    }, bundle_path)

    # ------------------------------------------------------------------
    # FIGURE 25: Physics Ablation Study (Static-Modal + Buckling)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    s_lbls = ["Plain\nANN", "+FSDT\nPriors", "+Hooke's\nLaw", "+Asym\nStress", "Full\nPINN"]
    x1 = np.arange(len(s_lbls))
    w = 0.35
    v48 = df_ab_sm[df_ab_sm["N_train"] == 48]["Mean_MAPE_pct"].values
    v288 = df_ab_sm[df_ab_sm["N_train"] == 288]["Mean_MAPE_pct"].values
    b1 = ax1.bar(x1 - w / 2, v48, width=w, color="#ff7f0e", edgecolor="k", lw=0.6, label=r"Sparse ($N_{\mathrm{train}}=48$)")
    b2 = ax1.bar(x1 + w / 2, v288, width=w, color="#1f77b4", edgecolor="k", lw=0.6, label=r"Full ($N_{\mathrm{train}}=288$)")
    for bars in (b1, b2):
        for bar in bars:
            h_v = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h_v + 0.3, f"{h_v:.2f}%", ha="center", va="bottom", fontsize=7.6)
    ax1.set_xticks(x1); ax1.set_xticklabels(s_lbls, fontsize=9.0)
    ax1.set_ylabel("5-Target Mean MAPE on 72 Unseen Plates (%)", fontsize=9.5)
    ax1.set_title("(a) Static-Modal 5-Stage Physics Ablation", fontsize=10.2)
    ax1.grid(True, axis="y", ls=":", alpha=0.5); ax1.legend(loc="upper right", fontsize=8.5)

    b_lbls = ["Plain\nANN", "+FSDT Buckling\nPrior", "Full Buckling PINN\n(+Vib-Buck Invariant)"]
    x2 = np.arange(len(b_lbls))
    vb30 = df_ab_buck[df_ab_buck["N_train"] == 30]["Ncr_MAPE_pct"].values
    vb192 = df_ab_buck[df_ab_buck["N_train"] == 192]["Ncr_MAPE_pct"].values
    b3 = ax2.bar(x2 - w / 2, vb30, width=w, color="#d62728", edgecolor="k", lw=0.6, label=r"Sparse ($N_{\mathrm{train}}=30$)")
    b4 = ax2.bar(x2 + w / 2, vb192, width=w, color="#2ca02c", edgecolor="k", lw=0.6, label=r"Full ($N_{\mathrm{train}}=192$)")
    for bars in (b3, b4):
        for bar in bars:
            h_v = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h_v + 0.25, f"{h_v:.2f}%", ha="center", va="bottom", fontsize=8.0)
    ax2.set_xticks(x2); ax2.set_xticklabels(b_lbls, fontsize=9.0)
    ax2.set_ylabel(r"$N_{\mathrm{cr}}$ MAPE on 48 Unseen Plates (%)", fontsize=9.5)
    ax2.set_title("(b) Uniaxial Buckling 3-Stage Physics Ablation", fontsize=10.2)
    ax2.grid(True, axis="y", ls=":", alpha=0.5); ax2.legend(loc="upper right", fontsize=8.5)

    fig.suptitle("Phase 1.3: Physics Ablation: Dominance of Analytical Mindlin Priors vs. Soft Residual Losses", fontsize=10.6, y=0.99)
    plt.tight_layout()
    fig25_path = os.path.join(FIG_DIR, "fig25_physics_ablation_modelC.png")
    plt.savefig(fig25_path, dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # FIGURE 26: 3-Panel UQ Parity, Calibration Curve & OOD Detection
    # ------------------------------------------------------------------
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.0, 4.3))

    # Panel (a): f1 parity with calibrated +/- 2 sigma error bars
    f_true = Y_sm[idx_te, 0]
    f_pred = np.exp(te_mu[:, 0])
    f_lo = f_pred - np.exp(te_mu[:, 0] - 1.96 * te_std_cal[:, 0])
    f_hi = np.exp(te_mu[:, 0] + 1.96 * te_std_cal[:, 0]) - f_pred
    ax1.errorbar(f_true, f_pred, yerr=[f_lo, f_hi], fmt="o", ms=3.5, color="#1f77b4", ecolor="lightsteelblue", elinewidth=1.3, capsize=2, label=r"Ensemble $\mu \pm 1.96\sigma$")
    lim = [min(f_true.min(), f_pred.min()) * 0.9, max(f_true.max(), f_pred.max()) * 1.05]
    ax1.plot(lim, lim, "k--", lw=1.1)
    ax1.set_xlabel("ANSYS $f_1$ (Hz)", fontsize=9.5); ax1.set_ylabel("PINN Ensemble $f_1$ (Hz)", fontsize=9.5)
    ax1.set_title(f"(a) Unseen $f_1$ with 95% UQ Bars\n($R^2$={df_uq.loc[0,'Ens_R2']:.5f}, Cov={df_uq.loc[0,'Cal_95_Cov_pct']:.1f}%)", fontsize=9.6)
    ax1.grid(True, ls=":", alpha=0.45); ax1.legend(loc="upper left", fontsize=8.0)

    # Panel (b): Reliability / calibration curve across nominal confidence levels
    nom_levels = np.linspace(0.50, 0.99, 25)
    z_levels = norm.ppf(0.5 + 0.5 * nom_levels)
    emp_raw = [float(np.mean(np.abs(ly_te - te_mu) <= z * te_std)) for z in z_levels]
    emp_cal = [float(np.mean(np.abs(ly_te - te_mu) <= z * te_std_cal)) for z in z_levels]
    ax2.plot([0.5, 1.0], [0.5, 1.0], "k--", lw=1.2, label="Ideal calibration")
    ax2.plot(nom_levels, emp_raw, "o-", ms=3.0, color="#ff7f0e", lw=1.5, label="Raw 5-seed ensemble")
    ax2.plot(nom_levels, emp_cal, "s-", ms=3.2, color="#2ca02c", lw=1.8, label="Split-conformal 5-seed ensemble")
    ax2.set_xlabel("Nominal Confidence Level", fontsize=9.5); ax2.set_ylabel("Empirical Test Coverage", fontsize=9.5)
    ax2.set_title("(b) 5-Target UQ Calibration Curve", fontsize=9.8)
    ax2.grid(True, ls=":", alpha=0.45); ax2.legend(loc="lower right", fontsize=8.0)

    # Panel (c): ID vs OOD epistemic uncertainty separation (mean across 5 targets)
    id_sig = np.mean(te_std_cal, axis=1) * 100.0
    ood_sig = np.mean(ood_std_cal, axis=1) * 100.0
    bins = np.linspace(0, min(max(ood_sig.max(), 15.0), 40.0), 22)
    ax3.hist(id_sig, bins=bins, alpha=0.72, color="#1f77b4", edgecolor="k", label=f"In-Distribution (mean={id_sig.mean():.2f}%)")
    ax3.hist(np.clip(ood_sig, 0, bins[-1]), bins=bins, alpha=0.65, color="#d62728", edgecolor="k", label=f"Out-of-Dist. (mean={ood_sig.mean():.2f}%)")
    ax3.set_xlabel(r"Mean Predictive Uncertainty $\bar{\sigma}$ (%)", fontsize=9.5)
    ax3.set_ylabel("Number of Plates", fontsize=9.5)
    ax3.set_title(f"(c) Automatic OOD Flagging ({ood_sig.mean()/id_sig.mean():.2f}x Sep.)", fontsize=9.8)
    ax3.grid(True, axis="y", ls=":", alpha=0.45); ax3.legend(loc="upper right", fontsize=7.8)

    fig.suptitle("Phase 1.3: 5-Seed Deep-Ensemble Uncertainty Quantification, Calibration & OOD Detection (Model C)", fontsize=10.8, y=0.99)
    plt.tight_layout()
    fig26_path = os.path.join(FIG_DIR, "fig26_uq_calibration_and_ood_modelC.png")
    plt.savefig(fig26_path, dpi=300)
    plt.close(fig)

    print(f"\nCompleted Phase 1.3 in {time.time()-t_start:.1f} s.")
    print(f"Saved UQ bundle -> {bundle_path}")
    print(f"Saved figures   -> {fig25_path} & {fig26_path}")