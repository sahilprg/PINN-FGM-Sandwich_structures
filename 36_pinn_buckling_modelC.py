import os
import config as _cfg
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

torch.manual_seed(42)
np.random.seed(42)

BASE_DIR = str(_cfg.BASE_DIR)
DATA_CSV = os.path.join(BASE_DIR, "results", "modelC_fine24_buckling_dataset.csv")
OUT_DIR = os.path.join(BASE_DIR, "results", "pinn_buckling_modelC")
FIG_DIR = os.path.join(BASE_DIR, "paper_figures")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

E_AL, NU_AL, RHO_AL = 70e9, 0.30, 2707.0
E_CER, NU_CER, RHO_CER = 380e9, 0.30, 3800.0


def compute_modelC_priors(a, b, h, cf, n, bc_is_cccc):
    """Exact 22-layer section integrals + FSDT rectangular buckling & modal priors."""
    t1, t2, t3, t4 = -h / 2.0, -cf * h / 2.0, +cf * h / 2.0, +h / 2.0
    layers = []
    if t2 > t1 + 1e-12:
        layers.append((t1, t2, E_AL, RHO_AL))
    if cf > 1e-6:
        zs = np.linspace(t2, t3, 21)
        for i in range(20):
            zm = 0.5 * (zs[i] + zs[i + 1])
            vc = ((zm - t2) / (t3 - t2)) ** n if n > 0 else 1.0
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

    r = a / b
    if bc_is_cccc:
        # Smooth Timoshenko/Rayleigh-Ritz rectangular CCCC buckling & vibration eigenvalues
        k_buck = min(0.944 * (4.0 / (r ** 2) + 8.0 / 3.0 + 4.0 * (r ** 2)), 6.97 + 3.6 / (r ** 2))
        lam_eff = 0.967 * (4.0 * math.pi ** 2 / 3.0) * math.sqrt(
            3.0 / (a ** 4) + 3.0 / (b ** 4) + 2.0 / ((a ** 2) * (b ** 2))
        )
    else:
        k_buck = min((m / r + r / m) ** 2 for m in (1, 2, 3, 4))
        lam_eff = (math.pi / a) ** 2 + (math.pi / b) ** 2

    # FSDT shear-corrected uniaxial buckling prior (kN/m)
    N_cl = k_buck * (math.pi ** 2) * D_eff / (b ** 2)
    N_prior_kn_m = (N_cl / (1.0 + N_cl / S_voigt)) / 1000.0

    # FSDT shear-corrected fundamental frequency prior (Hz)
    f1_prior = (1.0 / (2.0 * math.pi)) * math.sqrt(
        (D_eff * (lam_eff ** 2) / m_bar) / (1.0 + D_eff * lam_eff / S_voigt)
    )
    return D_eff, S_voigt, m_bar, z0, N_prior_kn_m, f1_prior


def extract_features_and_priors(df_in):
    feats, priors_ncr, priors_f1, dr_list, bc_ids = [], [], [], [], []
    for _, row in df_in.iterrows():
        is_c = 1 if row["BC"] == "CCCC" else 0
        a, b, h = float(row["a_m"]), float(row["b_m"]), float(row["h_m"])
        cf, n, dr = float(row["Core_Frac"]), float(row["n"]), float(row["D_over_minab"])
        D_eff, S_v, m_bar, z0, n_pr, f_pr = compute_modelC_priors(a, b, h, cf, n, bool(is_c))
        feats.append([
            math.log(a),
            math.log(b),
            math.log(h),
            a / b,
            h / min(a, b),
            cf,
            math.log1p(n),
            dr,
            z0 / h,
            math.log(D_eff / (S_v * (b ** 2))),
            float(is_c),
        ])
        priors_ncr.append(n_pr)
        priors_f1.append(f_pr)
        dr_list.append(dr)
        bc_ids.append(is_c)
    return (
        np.asarray(feats, dtype=np.float32),
        np.asarray(priors_ncr, dtype=np.float32),
        np.asarray(priors_f1, dtype=np.float32),
        np.asarray(dr_list, dtype=np.float32),
        np.asarray(bc_ids, dtype=np.int64),
    )


def build_collocation_plates(n_col=320, seed=123):
    sampler = qmc.LatinHypercube(d=6, seed=seed)
    u = sampler.random(n=n_col)
    rows = []
    for i in range(n_col):
        a = 0.08 + 0.08 * u[i, 0]
        b = 0.08 + 0.08 * u[i, 1]
        h = 0.003 + 0.006 * u[i, 2]
        cf = float(u[i, 3] * 0.80)
        n = 0.2 * (50.0 ** u[i, 4])
        dr = 0.0 if u[i, 5] < 0.15 else 0.30 * (u[i, 5] - 0.15) / 0.85
        bc = "CCCC" if (i % 2 == 1) else "SSSS"
        rows.append({"BC": bc, "a_m": a, "b_m": b, "h_m": h, "Core_Frac": cf, "n": n, "D_over_minab": dr})
    return pd.DataFrame(rows)


class BucklingMindlinPINN(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 32), nn.Tanh(),
            nn.Linear(32, 2),  # [delta_log_Ncr, delta_log_f1]
        )
        # Small output init so training starts right at the exact FSDT analytical prior
        nn.init.normal_(self.net[-1].weight, std=0.01)
        nn.init.zeros_(self.net[-1].bias)
        # Trainable BC + cut-out invariant coefficients: delta_N - 2*delta_f = c_bc + d_bc * (D/min(a,b))^2
        self.c_bc = nn.Parameter(torch.zeros(2))
        self.d_bc = nn.Parameter(torch.zeros(2))

    def forward(self, x_s, log_ncr_pr, log_f1_pr):
        delta = self.net(x_s)
        log_ncr = log_ncr_pr + delta[:, 0]
        log_f1 = log_f1_pr + delta[:, 1]
        return log_ncr, log_f1, delta[:, 0], delta[:, 1]


class PlainBucklingANN(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 32), nn.Tanh(),
            nn.Linear(32, 2),
        )

    def forward(self, x_s):
        return self.net(x_s)


def train_and_eval(X_tr, prN_tr, prF_tr, yN_tr, yF_tr, X_te, prN_te, prF_te, col_pack, seed=42):
    torch.manual_seed(seed)
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-8

    X_tr_s = torch.tensor((X_tr - mu) / sd, dtype=torch.float32)
    X_te_s = torch.tensor((X_te - mu) / sd, dtype=torch.float32)
    log_yN_tr = torch.tensor(np.log(yN_tr), dtype=torch.float32)
    log_yF_tr = torch.tensor(np.log(yF_tr), dtype=torch.float32)
    log_prN_tr = torch.tensor(np.log(prN_tr), dtype=torch.float32)
    log_prF_tr = torch.tensor(np.log(prF_tr), dtype=torch.float32)
    log_prN_te = torch.tensor(np.log(prN_te), dtype=torch.float32)
    log_prF_te = torch.tensor(np.log(prF_te), dtype=torch.float32)

    X_c, prN_c, prF_c, dr_c, bc_c = col_pack
    X_c_s = torch.tensor((X_c - mu) / sd, dtype=torch.float32)
    log_prN_c = torch.tensor(np.log(prN_c), dtype=torch.float32)
    log_prF_c = torch.tensor(np.log(prF_c), dtype=torch.float32)
    dr2_c_t = torch.tensor(dr_c ** 2, dtype=torch.float32)
    bc_c_t = torch.tensor(bc_c, dtype=torch.long)

    # 1. Train Buckling Mindlin-PINN with FSDT priors + prior-normalized vibration-buckling invariant
    pinn = BucklingMindlinPINN(X_tr.shape[1])
    opt_p = torch.optim.AdamW(pinn.parameters(), lr=3e-3, weight_decay=2e-4)
    sch_p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p, T_max=1400, eta_min=1e-4)
    for _ in range(1400):
        opt_p.zero_grad()
        ln_p, lf_p, _, _ = pinn(X_tr_s, log_prN_tr, log_prF_tr)
        loss_data = torch.mean((ln_p - log_yN_tr) ** 2) + torch.mean((lf_p - log_yF_tr) ** 2)

        _, _, dN_c, dF_c = pinn(X_c_s, log_prN_c, log_prF_c)
        # Aspect-ratio-invariant physics coupling: dN - 2*dF = c_bc + d_bc * (D/min(a,b))^2
        inv_res = (dN_c - 2.0 * dF_c) - (pinn.c_bc[bc_c_t] + pinn.d_bc[bc_c_t] * dr2_c_t)
        loss_phys = torch.mean(inv_res ** 2)

        # Mild prior-stability regularization on collocation residuals (prevents sparse-data drift)
        loss_reg = torch.mean(dN_c ** 2) + torch.mean(dF_c ** 2)

        loss = loss_data + 0.05 * loss_phys + 0.005 * loss_reg
        loss.backward()
        opt_p.step()
        sch_p.step()

    with torch.no_grad():
        t0 = time.perf_counter()
        ln_te_p, lf_te_p, _, _ = pinn(X_te_s, log_prN_te, log_prF_te)
        pinn_ms = (time.perf_counter() - t0) * 1000.0
        pred_N_pinn = np.exp(ln_te_p.numpy())
        pred_F_pinn = np.exp(lf_te_p.numpy())

    # 2. Train identical Plain ANN on exact same features (standardized log targets, no priors/physics)
    ann = PlainBucklingANN(X_tr.shape[1])
    y_mat_tr = torch.stack([log_yN_tr, log_yF_tr], dim=1)
    y_mu = y_mat_tr.mean(dim=0, keepdim=True)
    y_sd = y_mat_tr.std(dim=0, keepdim=True) + 1e-8
    y_tr_norm = (y_mat_tr - y_mu) / y_sd

    opt_a = torch.optim.AdamW(ann.parameters(), lr=3e-3, weight_decay=2e-4)
    sch_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=1400, eta_min=1e-4)
    for _ in range(1400):
        opt_a.zero_grad()
        loss_a = torch.mean((ann(X_tr_s) - y_tr_norm) ** 2)
        loss_a.backward()
        opt_a.step()
        sch_a.step()

    with torch.no_grad():
        out_a = ann(X_te_s) * y_sd + y_mu
        pred_N_ann = np.exp(out_a[:, 0].numpy())
        pred_F_ann = np.exp(out_a[:, 1].numpy())

    return (pinn, mu, sd), (pred_N_pinn, pred_F_pinn, pinn_ms), (pred_N_ann, pred_F_ann)


if __name__ == "__main__":
    if not os.path.exists(DATA_CSV):
        raise FileNotFoundError(f"Missing dataset CSV: {DATA_CSV}")

    df = pd.read_csv(DATA_CSV)
    print(f"Loaded {len(df)} verified Fine-24 Model C buckling + modal plates.")

    X_all, prN_all, prF_all, dr_all, bc_all = extract_features_and_priors(df)
    yN_all = df["N_cr1_kN_m"].values.astype(np.float32)
    yF_all = df["f1_Hz"].values.astype(np.float32)

    # Check raw FSDT prior accuracy before any training
    prior_mape_N = mean_absolute_percentage_error(yN_all, prN_all) * 100.0
    prior_mape_F = mean_absolute_percentage_error(yF_all, prF_all) * 100.0
    print(f"Analytical FSDT prior alone (0 training plates): N_cr MAPE = {prior_mape_N:.2f}% | f1 MAPE = {prior_mape_F:.2f}%")

    idx_all = np.arange(len(df))
    idx_tr_full, idx_te = train_test_split(idx_all, test_size=0.20, random_state=42, stratify=bc_all)

    col_df = build_collocation_plates(n_col=320, seed=123)
    col_pack = extract_features_and_priors(col_df)

    print("\n=== BUCKLING MINDLIN-PINN vs PLAIN ANN LEARNING CURVE (48 Unseen Fine-24 Plates) ===")
    lc_rows = []
    full_pinn_bundle = None
    full_preds = None

    for n_tr in [20, 40, 80, len(idx_tr_full)]:
        if n_tr < len(idx_tr_full):
            sub_idx, _ = train_test_split(idx_tr_full, train_size=n_tr, random_state=42, stratify=bc_all[idx_tr_full])
        else:
            sub_idx = idx_tr_full

        bundle, (pN_p, pF_p, p_ms), (pN_a, pF_a) = train_and_eval(
            X_all[sub_idx], prN_all[sub_idx], prF_all[sub_idx], yN_all[sub_idx], yF_all[sub_idx],
            X_all[idx_te], prN_all[idx_te], prF_all[idx_te],
            col_pack, seed=42
        )

        r2N_p, mapeN_p = r2_score(yN_all[idx_te], pN_p), mean_absolute_percentage_error(yN_all[idx_te], pN_p) * 100.0
        r2N_a, mapeN_a = r2_score(yN_all[idx_te], pN_a), mean_absolute_percentage_error(yN_all[idx_te], pN_a) * 100.0
        r2F_p, mapeF_p = r2_score(yF_all[idx_te], pF_p), mean_absolute_percentage_error(yF_all[idx_te], pF_p) * 100.0
        r2F_a, mapeF_a = r2_score(yF_all[idx_te], pF_a), mean_absolute_percentage_error(yF_all[idx_te], pF_a) * 100.0

        lc_rows.append({
            "N_train": n_tr,
            "PINN_Ncr_R2": r2N_p, "PINN_Ncr_MAPE": mapeN_p,
            "ANN_Ncr_R2": r2N_a,  "ANN_Ncr_MAPE": mapeN_a,
            "PINN_f1_R2": r2F_p,  "PINN_f1_MAPE": mapeF_p,
            "ANN_f1_R2": r2F_a,   "ANN_f1_MAPE": mapeF_a,
            "PINN_infer_ms_48plates": p_ms,
        })
        print(
            f"  N_train={n_tr:3d} | N_cr PINN: R2={r2N_p:.4f}, MAPE={mapeN_p:5.2f}% vs ANN: R2={r2N_a:.4f}, MAPE={mapeN_a:5.2f}% | "
            f"f1 PINN: R2={r2F_p:.4f}, MAPE={mapeF_p:4.2f}% vs ANN: MAPE={mapeF_a:4.2f}% | {p_ms:.2f} ms"
        )
        if n_tr == len(idx_tr_full):
            full_pinn_bundle = bundle
            full_preds = (pN_p, pN_a)

    # Zero-shot verification on verified 0.5 mm Model C baseline (100x100x5 mm, cf=0.60 UNSEEN, D=20 mm, n=2.0)
    print("\n=== ZERO-SHOT CHECK vs VERIFIED 0.5 mm MODEL C BUCKLING BENCHMARK (cf=0.60 unseen) ===")
    pinn_model, mu, sd = full_pinn_bundle
    bench_df = pd.DataFrame([
        {"BC": "SSSS", "a_m": 0.100, "b_m": 0.100, "h_m": 0.005, "Core_Frac": 0.60, "n": 2.0, "D_over_minab": 0.20, "ANSYS_0p5mm_Ncr": 5951.7028, "ANSYS_0p5mm_f1": 3143.12},
        {"BC": "CCCC", "a_m": 0.100, "b_m": 0.100, "h_m": 0.005, "Core_Frac": 0.60, "n": 2.0, "D_over_minab": 0.20, "ANSYS_0p5mm_Ncr": 14133.7282, "ANSYS_0p5mm_f1": 5844.37},
    ])
    X_b, prN_b, prF_b, _, _ = extract_features_and_priors(bench_df)
    with torch.no_grad():
        ln_b, lf_b, _, _ = pinn_model(
            torch.tensor((X_b - mu) / sd, dtype=torch.float32),
            torch.tensor(np.log(prN_b), dtype=torch.float32),
            torch.tensor(np.log(prF_b), dtype=torch.float32),
        )
        pN_b = np.exp(ln_b.numpy())
        pF_b = np.exp(lf_b.numpy())

    bench_rows = []
    for i, row in bench_df.iterrows():
        err_n = (pN_b[i] - row["ANSYS_0p5mm_Ncr"]) / row["ANSYS_0p5mm_Ncr"] * 100.0
        err_f = (pF_b[i] - row["ANSYS_0p5mm_f1"]) / row["ANSYS_0p5mm_f1"] * 100.0
        print(
            f"  {row['BC']}: PINN N_cr = {pN_b[i]:8.2f} vs 0.5mm ANSYS = {row['ANSYS_0p5mm_Ncr']:8.2f} kN/m ({err_n:+.2f}%) | "
            f"PINN f1 = {pF_b[i]:7.2f} vs {row['ANSYS_0p5mm_f1']:7.2f} Hz ({err_f:+.2f}%)"
        )
        bench_rows.append({
            "BC": row["BC"], "PINN_Ncr_kN_m": pN_b[i], "ANSYS_0p5mm_Ncr_kN_m": row["ANSYS_0p5mm_Ncr"],
            "Ncr_err_pct": err_n, "PINN_f1_Hz": pF_b[i], "ANSYS_0p5mm_f1_Hz": row["ANSYS_0p5mm_f1"], "f1_err_pct": err_f
        })

    lc_df = pd.DataFrame(lc_rows)
    lc_df.to_csv(os.path.join(OUT_DIR, "pinn_buckling_learning_curve.csv"), index=False)
    pd.DataFrame(bench_rows).to_csv(os.path.join(OUT_DIR, "pinn_buckling_0p5mm_zeroshot.csv"), index=False)

    # Figure 20: Learning curve + Unseen test parity plot (with 0.5 mm zero-shot stars)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4))
    ax1.plot(lc_df["N_train"], lc_df["ANN_Ncr_MAPE"], "o--", color="#1f77b4", lw=1.8, label="Plain ANN")
    ax1.plot(lc_df["N_train"], lc_df["PINN_Ncr_MAPE"], "s-", color="#d62728", lw=2.0, label="Buckling Mindlin-PINN")
    ax1.set_xlabel("Training Plates $N_{\\mathrm{train}}$", fontsize=10)
    ax1.set_ylabel("Unseen Test $N_{\\mathrm{cr}}$ MAPE (\\%)", fontsize=10)
    ax1.set_title("(a) Sparse-Data Learning Curve (Model C Buckling)", fontsize=10.5)
    ax1.grid(True, ls=":", alpha=0.5)
    ax1.legend(fontsize=9)

    pN_p_full, pN_a_full = full_preds
    yN_te = yN_all[idx_te]
    bc_te = bc_all[idx_te]
    ax2.scatter(yN_te[bc_te == 0] / 1000.0, pN_p_full[bc_te == 0] / 1000.0, s=36, color="#1f77b4", alpha=0.85, label="SSSS unseen Fine-24")
    ax2.scatter(yN_te[bc_te == 1] / 1000.0, pN_p_full[bc_te == 1] / 1000.0, s=36, color="#d62728", alpha=0.85, label="CCCC unseen Fine-24")
    ax2.scatter(bench_df["ANSYS_0p5mm_Ncr"] / 1000.0, pN_b / 1000.0, s=130, marker="*", color="gold", edgecolor="k", zorder=5, label="0.5 mm zero-shot ($c_f=0.60$)")
    lim_max = max(float(np.max(yN_te)), float(np.max(pN_p_full))) / 1000.0 * 1.06
    ax2.plot([0, lim_max], [0, lim_max], "k--", lw=1.0)
    ax2.set_xlabel("ANSYS $N_{\\mathrm{cr}}$ (MN/m)", fontsize=10)
    ax2.set_ylabel("Buckling Mindlin-PINN $N_{\\mathrm{cr}}$ (MN/m)", fontsize=10)
    ax2.set_title(f"(b) Unseen Parity ($R^2 = {lc_df['PINN_Ncr_R2'].iloc[-1]:.4f}$, MAPE $= {lc_df['PINN_Ncr_MAPE'].iloc[-1]:.2f}\\%$)", fontsize=10.5)
    ax2.grid(True, ls=":", alpha=0.5)
    ax2.legend(loc="upper left", fontsize=8.3)

    plt.tight_layout()
    fig20_path = os.path.join(FIG_DIR, "fig20_pinn_buckling_modelC.png")
    plt.savefig(fig20_path, dpi=300)
    plt.close(fig)
    print(f"\nSaved buckling PINN figure -> {fig20_path}")