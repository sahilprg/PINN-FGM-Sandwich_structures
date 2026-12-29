import os
import config as _cfg
import glob
import time
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_percentage_error

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

RESULTS_DIR = str(_cfg.RESULTS_DIR)
DATA_CSV = os.path.join(RESULTS_DIR, "20_modelC_fine24_dataset.csv")
NODAL_DIR = os.path.join(RESULTS_DIR, "modelC_fine24_nodal")
MODEL_BUNDLE = os.path.join(RESULTS_DIR, "21_modelC_fine24_pinn_bundle.pt")

E_AL, NU_AL, RHO_AL = 70e9, 0.30, 2707.0
E_CER, NU_CER, RHO_CER = 380e9, 0.30, 3800.0
LOAD_N = 1000.0

BC_LIST = ["CCCC", "SCSC", "CSCS", "SSSS", "CFCF", "CFFF"]
CONFIG_CORE_FRAC = {
    "101": 0.0 / 2.0,
    "212": 1.0 / 5.0,
    "111": 1.0 / 3.0,
    "121": 2.0 / 4.0,
    "161": 6.0 / 8.0,
    "181": 8.0 / 10.0,
}
TARGETS = ["f1_Hz", "w_max_mm", "Top_Al2O3_MPa", "Bot_Al_MPa", "Strain_max"]


# =============================================================================
# 1. ASYMMETRIC FGM INTEGRALS & PHYSICS PRIORS
# =============================================================================
def asymmetric_section_integrals(h_mm, core_frac, n_grad, n_core_sublayers=20):
    h = h_mm / 1000.0
    t_core = h * core_frac
    t1, t2, t3, t4 = -h / 2.0, -t_core / 2.0, t_core / 2.0, h / 2.0
    z_bounds = [t1]
    if t2 > t1 + 1e-12:
        z_bounds.append(t2)
    if t3 > t2 + 1e-12:
        z_bounds.extend(np.linspace(t2, t3, n_core_sublayers + 1)[1:])
    if t4 > t3 + 1e-12:
        z_bounds.append(t4)

    A_m, B_m, D_m, m_bar, shear_comp = 0.0, 0.0, 0.0, 0.0, 0.0
    for idx in range(len(z_bounds) - 1):
        zb, zt = z_bounds[idx], z_bounds[idx + 1]
        thick, z_mid = zt - zb, 0.5 * (zb + zt)
        if z_mid < t2:
            v = 0.0
        elif z_mid > t3:
            v = 1.0
        else:
            if t3 <= t2:
                v = 1.0 if z_mid >= 0.0 else 0.0
            elif n_grad <= 0.0:
                v = 1.0
            else:
                v = ((z_mid - t2) / (t3 - t2)) ** n_grad
        E = E_AL + (E_CER - E_AL) * v
        nu = NU_AL
        rho = RHO_AL + (RHO_CER - RHO_AL) * v
        Q = E / (1.0 - nu ** 2)
        G = E / (2.0 * (1.0 + nu))
        A_m += Q * thick
        B_m += 0.5 * Q * (zt ** 2 - zb ** 2)
        D_m += (1.0 / 3.0) * Q * (zt ** 3 - zb ** 3)
        m_bar += rho * thick
        shear_comp += thick / G

    z0_mm = (B_m / A_m) * 1000.0
    D_eff = D_m - (B_m ** 2) / A_m
    S_eff = (5.0 / 6.0) * (h ** 2) / shear_comp
    return z0_mm, D_eff, S_eff, m_bar


def build_priors_and_features(df: pd.DataFrame):
    a = df["a_mm"].values / 1000.0
    b = df["b_mm"].values / 1000.0
    h = df["h_mm"].values / 1000.0
    z0 = df["z0_mm"].values / 1000.0
    D_eff = df["D_eff_Nm"].values
    S_eff = df["S_eff_Nm"].values
    m_bar = df["m_bar_kg_m2"].values
    net_area = df["net_area_mm2"].values * 1e-6
    load_n = df["Load_N"].values

    L_eff = (a * b) / np.sqrt(a ** 2 + b ** 2)
    p = load_n / net_area

    w_prior_mm = (0.015 * (p * (L_eff ** 4) / D_eff) + 0.08 * (p * (L_eff ** 2) / S_eff)) * 1000.0
    f_prior_hz = 1.0 / np.sqrt((m_bar * (L_eff ** 4) / (9.0 * D_eff)) + (m_bar * (L_eff ** 2) / (2.0 * S_eff)))

    # Shifted neutral-axis bending stress priors (M_char ~ 0.05 * p * L_eff^2)
    M_char = 0.05 * p * (L_eff ** 2)
    z_top = np.maximum(0.5 * h - z0, 1e-5)
    z_bot = np.maximum(0.5 * h + z0, 1e-5)

    s_top_prior_mpa = ((E_CER / (1.0 - NU_CER ** 2)) * (M_char / D_eff) * z_top) / 1e6
    s_bot_prior_mpa = ((E_AL / (1.0 - NU_AL ** 2)) * (M_char / D_eff) * z_bot) / 1e6
    strain_prior = s_bot_prior_mpa / (E_AL / 1e6)

    log_priors = np.column_stack([
        np.log(f_prior_hz),
        np.log(w_prior_mm),
        np.log(s_top_prior_mpa),
        np.log(s_bot_prior_mpa),
        np.log(strain_prior),
    ])

    stress_ratio_theory = (E_CER * z_top) / (E_AL * z_bot)

    bc_oh = np.zeros((len(df), len(BC_LIST)), dtype=np.float32)
    for i, bc in enumerate(df["BC"].values):
        bc_oh[i, BC_LIST.index(bc)] = 1.0

    X_ann = np.hstack([bc_oh, np.column_stack([
        df["a_mm"].values, df["b_mm"].values, df["h_mm"].values,
        df["core_frac"].values, np.log1p(df["n_grad"].values), df["d_hole_mm"].values,
    ]).astype(np.float32)])

    X_pinn = np.hstack([bc_oh, np.column_stack([
        df["a_mm"].values / df["b_mm"].values,
        df["d_over_min_ab"].values,
        np.log(D_eff),
        np.log(S_eff),
        np.log(m_bar),
        z0 / h,
        df["h_mm"].values / np.minimum(df["a_mm"].values, df["b_mm"].values),
        df["core_frac"].values,
        np.log1p(df["n_grad"].values),
    ]).astype(np.float32)])

    return X_ann, X_pinn, log_priors, p / m_bar, stress_ratio_theory


# =============================================================================
# 2. NEURAL ARCHITECTURES
# =============================================================================
class PlainANN(nn.Module):
    def __init__(self, in_dim, out_dim=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 32), nn.Tanh(),
            nn.Linear(32, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class AsymmetricMindlinPINN(nn.Module):
    def __init__(self, in_dim, n_bcs=6, out_dim=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 32), nn.Tanh(),
            nn.Linear(32, out_dim),
        )
        self.log_k_bc = nn.Parameter(torch.zeros(n_bcs))

    def forward(self, x, log_prior):
        return log_prior + self.net(x)


class TwoFieldMindlinNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 32), nn.Tanh(),
            nn.Linear(32, 32), nn.Tanh(),
            nn.Linear(32, 32), nn.Tanh(),
            nn.Linear(32, 2),
        )

    def forward(self, xy):
        out = self.net(xy)
        return out[:, 0:1], out[:, 1:2]


# =============================================================================
# 3. 2D FINE-24 ASYMMETRIC MINDLIN-PDE PINN (STATIC + EIGENVALUE)
# =============================================================================
def run_2d_asymmetric_pde(df: pd.DataFrame):
    files = sorted(glob.glob(os.path.join(NODAL_DIR, "*SSSS*.csv")))
    if not files:
        files = sorted(glob.glob(os.path.join(NODAL_DIR, "*.csv")))
    if not files:
        print("No Model C nodal file found; skipping Part B.")
        return

    nodal_path = files[0]
    fname = os.path.basename(nodal_path)
    bc_name = next((b for b in BC_LIST if b in fname), "SSSS")
    ndf = pd.read_csv(nodal_path)

    a_mm, b_mm = float(ndf["x_mm"].max()), float(ndf["y_mm"].max())
    w_peak = float(np.abs(ndf["w_static_mm"].values).max())

    sub = df[df["BC"] == bc_name].copy()
    sub["dist"] = (sub["a_mm"] - a_mm).abs() + (sub["b_mm"] - b_mm).abs() + 100.0 * (sub["w_max_mm"] - w_peak).abs()
    meta = sub.sort_values("dist").iloc[0]

    a, b = meta["a_mm"] / 1000.0, meta["b_mm"] / 1000.0
    r_hole = (meta["d_hole_mm"] / 1000.0) / 2.0
    D_eff = float(meta["D_eff_Nm"])
    S_eff = float(meta["S_eff_Nm"])
    m_bar = float(meta["m_bar_kg_m2"])
    p = LOAD_N / (meta["net_area_mm2"] * 1e-6)
    f1_true = float(meta["f1_Hz"])

    print(f"\n=== PART B: 2D FINE-24 ASYMMETRIC MINDLIN-PDE PINN ({fname}) ===")
    print(f"Plate: {meta['a_mm']}x{meta['b_mm']}x{meta['h_mm']} mm | Config={meta['Config']} | n={meta['n_grad']} | z0=+{meta['z0_mm']:.3f} mm")
    print(f"Reduced Integrals: D_eff=D-B^2/A={D_eff:.1f} N*m | S_eff={S_eff/1e5:.1f}e5 N/m | m_bar={m_bar:.3f} kg/m^2")

    x_norm = (ndf["x_mm"].values / 1000.0) / a
    y_norm = (ndf["y_mm"].values / 1000.0) / b
    xy_all = np.column_stack([x_norm, y_norm]).astype(np.float32)

    rng = np.random.default_rng(SEED)
    n_nodes = len(xy_all)
    obs_idx = rng.choice(n_nodes, size=max(60, int(0.15 * n_nodes)), replace=False)
    xy_obs = torch.tensor(xy_all[obs_idx], dtype=torch.float32)

    edge_mask = (x_norm < 1e-3) | (x_norm > 1 - 1e-3) | (y_norm < 1e-3) | (y_norm > 1 - 1e-3)
    xy_bc = torch.tensor(xy_all[edge_mask], dtype=torch.float32)

    col_pts = []
    while len(col_pts) < 220:
        cx, cy = rng.uniform(0.03, 0.97), rng.uniform(0.03, 0.97)
        if math.hypot((cx - 0.5) * a, (cy - 0.5) * b) > r_hole * 1.08:
            col_pts.append([cx, cy])
    xy_col = torch.tensor(np.array(col_pts, dtype=np.float32))

    def grad1(u, v):
        return torch.autograd.grad(u, v, grad_outputs=torch.ones_like(u), create_graph=True)[0]

    # Static PDE
    w_true_m = np.abs(ndf["w_static_mm"].values) / 1000.0
    w_scale = float(w_true_m.max())
    w_obs = torch.tensor((w_true_m / w_scale)[obs_idx, None], dtype=torch.float32)

    torch.manual_seed(SEED)
    static_pinn = TwoFieldMindlinNet()
    opt_s = torch.optim.Adam(static_pinn.parameters(), lr=4e-3)
    sched_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s, T_max=500)

    t0 = time.time()
    for _ in range(500):
        opt_s.zero_grad()
        wb_o, ws_o = static_pinn(xy_obs)
        loss_data = torch.mean(((wb_o + ws_o) - w_obs) ** 2)
        wb_bc, ws_bc = static_pinn(xy_bc)
        loss_bc = torch.mean(wb_bc ** 2) + torch.mean(ws_bc ** 2)

        xc = xy_col[:, 0:1].clone().detach().requires_grad_(True)
        yc = xy_col[:, 1:2].clone().detach().requires_grad_(True)
        wb, ws = static_pinn(torch.cat([xc, yc], dim=1))

        ws_xx = grad1(grad1(ws, xc), xc) / (a ** 2)
        ws_yy = grad1(grad1(ws, yc), yc) / (b ** 2)
        res_shear = -(S_eff * w_scale / p) * (ws_xx + ws_yy) - 1.0

        wb_xx = grad1(grad1(wb, xc), xc)
        wb_xxxx = grad1(grad1(wb_xx, xc), xc) / (a ** 4)
        wb_yy = grad1(grad1(wb, yc), yc)
        wb_yyyy = grad1(grad1(wb_yy, yc), yc) / (b ** 4)
        wb_xxyy = grad1(grad1(wb_xx, yc), yc) / ((a ** 2) * (b ** 2))
        res_bend = (D_eff * w_scale / p) * (wb_xxxx + 2.0 * wb_xxyy + wb_yyyy) - 1.0

        loss = 5.0 * loss_data + 2.0 * loss_bc + 0.02 * torch.mean(res_bend ** 2) + 0.05 * torch.mean(res_shear ** 2)
        loss.backward()
        opt_s.step()
        sched_s.step()

    static_pinn.eval()
    with torch.no_grad():
        wb_a, ws_a = static_pinn(torch.tensor(xy_all, dtype=torch.float32))
        w_pred_mm = (wb_a + ws_a).numpy().ravel() * w_scale * 1000.0
    w_true_mm = w_true_m * 1000.0
    r2_s = r2_score(w_true_mm, w_pred_mm)
    rmse_s = float(np.sqrt(np.mean((w_true_mm - w_pred_mm) ** 2)))
    print(f"[Static PDE] 15% Nodes ({len(obs_idx)}/{n_nodes}) -> Full-Field R^2 = {r2_s:.4f} | RMSE = {rmse_s:.5f} mm ({time.time()-t0:.1f}s)")

    # Eigenvalue PDE
    phi_raw = ndf["mode1_phi"].values
    if abs(phi_raw.min()) > abs(phi_raw.max()):
        phi_raw = -phi_raw
    phi_true = phi_raw / np.max(np.abs(phi_raw))
    phi_obs = torch.tensor(phi_true[obs_idx, None], dtype=torch.float32)

    L_eff = (a * b) / math.sqrt(a ** 2 + b ** 2)
    f_analytic = 1.0 / math.sqrt((m_bar * (L_eff ** 4) / (9.0 * D_eff)) + (m_bar * (L_eff ** 2) / (2.0 * S_eff)))
    f_init = 0.70 * f_analytic
    w0 = 2.0 * math.pi * f_analytic

    torch.manual_seed(SEED)
    vib_pinn = TwoFieldMindlinNet()
    log_freq = nn.Parameter(torch.tensor(math.log(f_init), dtype=torch.float32))
    opt_v = torch.optim.Adam(list(vib_pinn.parameters()) + [log_freq], lr=5e-3)
    sched_v = torch.optim.lr_scheduler.CosineAnnealingLR(opt_v, T_max=600)

    t1 = time.time()
    for _ in range(600):
        opt_v.zero_grad()
        pb_o, ps_o = vib_pinn(xy_obs)
        loss_data = torch.mean(((pb_o + ps_o) - phi_obs) ** 2)
        pb_bc, ps_bc = vib_pinn(xy_bc)
        loss_bc = torch.mean(pb_bc ** 2) + torch.mean(ps_bc ** 2)

        xc = xy_col[:, 0:1].clone().detach().requires_grad_(True)
        yc = xy_col[:, 1:2].clone().detach().requires_grad_(True)
        pb, ps = vib_pinn(torch.cat([xc, yc], dim=1))
        phi_tot = pb + ps

        omega = 2.0 * math.pi * torch.exp(log_freq)
        lam_ratio = (omega / w0) ** 2

        ps_xx = grad1(grad1(ps, xc), xc) / (a ** 2)
        ps_yy = grad1(grad1(ps, yc), yc) / (b ** 2)
        res_v_shear = -(S_eff / (m_bar * (w0 ** 2))) * (ps_xx + ps_yy) - lam_ratio * phi_tot

        pb_xx = grad1(grad1(pb, xc), xc)
        pb_xxxx = grad1(grad1(pb_xx, xc), xc) / (a ** 4)
        pb_yy = grad1(grad1(pb, yc), yc)
        pb_yyyy = grad1(grad1(pb_yy, yc), yc) / (b ** 4)
        pb_xxyy = grad1(grad1(pb_xx, yc), yc) / ((a ** 2) * (b ** 2))
        res_v_bend = (D_eff / (m_bar * (w0 ** 2))) * (pb_xxxx + 2.0 * pb_xxyy + pb_yyyy) - lam_ratio * phi_tot

        loss = 5.0 * loss_data + 2.0 * loss_bc + 0.10 * torch.mean(res_v_bend ** 2) + 0.25 * torch.mean(res_v_shear ** 2)
        loss.backward()
        opt_v.step()
        sched_v.step()

    f1_disc = float(torch.exp(log_freq).item())
    f1_err = 100.0 * (f1_disc - f1_true) / f1_true
    vib_pinn.eval()
    with torch.no_grad():
        pb_a, ps_a = vib_pinn(torch.tensor(xy_all, dtype=torch.float32))
        phi_pred = (pb_a + ps_a).numpy().ravel()
    r2_m = r2_score(phi_true, phi_pred)
    print(f"[Eigen PDE]  Init: {f_init:.1f} Hz -> Discovered f1 = {f1_disc:.1f} Hz (True ANSYS: {f1_true:.1f} Hz, Err: {f1_err:+.2f}%) | Mode R^2 = {r2_m:.4f} ({time.time()-t1:.1f}s)")

    x_mm, y_mm = ndf["x_mm"].values, ndf["y_mm"].values
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.2))
    c0 = axes[0, 0].tricontourf(x_mm, y_mm, w_true_mm, levels=22, cmap="viridis")
    axes[0, 0].set_title("ANSYS Fine-24 Static Deflection (mm)"); plt.colorbar(c0, ax=axes[0, 0])
    c1 = axes[0, 1].tricontourf(x_mm, y_mm, w_pred_mm, levels=22, cmap="viridis")
    axes[0, 1].set_title(f"Asymmetric Mindlin-PDE PINN ($R^2$={r2_s:.4f})"); plt.colorbar(c1, ax=axes[0, 1])
    c2 = axes[1, 0].tricontourf(x_mm, y_mm, phi_true, levels=22, cmap="plasma")
    axes[1, 0].set_title(f"ANSYS Fine-24 Mode-1 ($f_1$={f1_true:.1f} Hz)"); plt.colorbar(c2, ax=axes[1, 0])
    c3 = axes[1, 1].tricontourf(x_mm, y_mm, phi_pred, levels=22, cmap="plasma")
    axes[1, 1].set_title(f"Eigenvalue PINN ($f_1$={f1_disc:.1f} Hz, Err={f1_err:+.2f}%)"); plt.colorbar(c3, ax=axes[1, 1])
    for ax in axes.ravel():
        ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)"); ax.set_aspect("equal")
    plt.suptitle(f"Model C Asymmetric Fine-24 2D PINN ({bc_name}, Config {meta['Config']}, n={meta['n_grad']}, z0=+{meta['z0_mm']:.2f} mm)", fontweight="bold")
    plt.tight_layout()
    out_img = os.path.join(RESULTS_DIR, "21_modelC_fine24_2D_static_and_eigen.png")
    plt.savefig(out_img, dpi=200)
    plt.close()
    print(f"2D Asymmetric contour plot saved to: {out_img}")


# =============================================================================
# MAIN EXECUTION
# =============================================================================
if __name__ == "__main__":
    df = pd.read_csv(DATA_CSV)
    print(f"=== DATASET AUDIT: {len(df)} REAL FINE-24 ASYMMETRIC MODEL C SAMPLES ===")
    print(f"Missing values      : {int(df.isna().sum().sum())}")
    print(f"Reaction FZ min/max : {df['Reaction_FZ_N'].min():.2f} N to {df['Reaction_FZ_N'].max():.2f} N (Target: 1000.00 N)")
    print(f"Boundary Conditions : {df['BC'].value_counts().to_dict()}")
    print(f"Neutral Axis Shift  : +{df['z0_mm'].min():.3f} mm to +{df['z0_mm'].max():.3f} mm")

    X_ann, X_pinn, log_priors, _, _ = build_priors_and_features(df)
    y_raw = df[TARGETS].values
    y_log = np.log(y_raw)
    bc_idx = np.array([BC_LIST.index(b) for b in df["BC"].values])

    idx_all = np.arange(len(df))
    idx_pool, idx_test = train_test_split(idx_all, test_size=72, random_state=SEED, stratify=bc_idx)

    # 320 unlabeled asymmetric collocation plates
    rng = np.random.default_rng(SEED + 44)
    col_rows = []
    for _ in range(320):
        cfg = str(rng.choice(list(CONFIG_CORE_FRAC.keys())))
        cf_v = CONFIG_CORE_FRAC[cfg]
        a_v, b_v, h_v = float(rng.uniform(100, 180)), float(rng.uniform(80, 160)), float(rng.uniform(4, 12))
        n_v = float(0.25 * (400.0 ** rng.uniform(0, 1)))
        dr_v = float(rng.uniform(0.0, 0.50))
        d_mm = dr_v * min(a_v, b_v)
        z0_v, D_v, S_v, m_v = asymmetric_section_integrals(h_v, cf_v, n_v)
        col_rows.append({
            "BC": str(rng.choice(BC_LIST)), "Config": cfg, "core_frac": cf_v, "n_grad": n_v,
            "a_mm": a_v, "b_mm": b_v, "h_mm": h_v, "d_hole_mm": d_mm, "d_over_min_ab": dr_v,
            "Load_N": LOAD_N, "z0_mm": z0_v, "D_eff_Nm": D_v, "S_eff_Nm": S_v, "m_bar_kg_m2": m_v,
            "net_area_mm2": a_v * b_v - math.pi * (d_mm / 2.0) ** 2,
        })
    col_df = pd.DataFrame(col_rows)
    _, X_pinn_col, lp_col, pm_col, s_ratio_col = build_priors_and_features(col_df)
    bc_col = np.array([BC_LIST.index(b) for b in col_df["BC"].values])

    print("\n=== PART A: SPARSE-DATA BENCHMARK — MODEL C ASYMMETRIC (72 Unseen Test Panels) ===")
    print(f"{'N_train':<8} | {'ANN Mean R2':<12} {'PINN Mean R2':<13} | {'ANN Mean MAPE':<14} {'PINN Mean MAPE':<14}")
    print("-" * 72)

    bench_rows = []
    full_ann_pred, full_pinn_pred, pinn_ms = None, None, 0.0
    saved_model, saved_scaler = None, None
    log_2pi2_mm = math.log((2.0 * math.pi) ** 2 / 1000.0)
    log_e_al_mpa = math.log(E_AL / 1e6)

    for n_tr in [30, 60, 120, len(idx_pool)]:
        if n_tr < len(idx_pool):
            sub_idx, _ = train_test_split(idx_pool, train_size=n_tr, random_state=SEED, stratify=bc_idx[idx_pool])
        else:
            sub_idx = idx_pool

        # Train Plain ANN
        sx_a, sy_a = StandardScaler(), StandardScaler()
        Xa_tr = torch.tensor(sx_a.fit_transform(X_ann[sub_idx]), dtype=torch.float32)
        ya_tr = torch.tensor(sy_a.fit_transform(y_log[sub_idx]), dtype=torch.float32)
        Xa_te = torch.tensor(sx_a.transform(X_ann[idx_test]), dtype=torch.float32)
        torch.manual_seed(SEED)
        ann = PlainANN(X_ann.shape[1], out_dim=5)
        opt_a = torch.optim.AdamW(ann.parameters(), lr=5e-3, weight_decay=1e-4)
        sch_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=1300)
        for _ in range(1300):
            opt_a.zero_grad()
            loss = torch.mean((ann(Xa_tr) - ya_tr) ** 2)
            loss.backward()
            opt_a.step()
            sch_a.step()
        ann.eval()
        with torch.no_grad():
            pred_ann = np.exp(sy_a.inverse_transform(ann(Xa_te).numpy()))

        # Train Asymmetric Mindlin-PINN
        sx_p = StandardScaler()
        Xp_tr = torch.tensor(sx_p.fit_transform(X_pinn[sub_idx]), dtype=torch.float32)
        Xp_te = torch.tensor(sx_p.transform(X_pinn[idx_test]), dtype=torch.float32)
        Xp_col = torch.tensor(sx_p.transform(X_pinn_col), dtype=torch.float32)
        yp_tr = torch.tensor(y_log[sub_idx], dtype=torch.float32)
        lpp_tr = torch.tensor(log_priors[sub_idx], dtype=torch.float32)
        lpp_te = torch.tensor(log_priors[idx_test], dtype=torch.float32)
        lpp_col = torch.tensor(lp_col, dtype=torch.float32)
        bcp_col = torch.tensor(bc_col, dtype=torch.long)
        lpm_col = torch.tensor(np.log(pm_col), dtype=torch.float32)
        log_sr_col = torch.tensor(np.log(s_ratio_col), dtype=torch.float32)

        torch.manual_seed(SEED)
        pinn = AsymmetricMindlinPINN(X_pinn.shape[1], n_bcs=len(BC_LIST), out_dim=5)
        opt_p = torch.optim.AdamW(pinn.parameters(), lr=5e-3, weight_decay=2e-4)
        sch_p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p, T_max=1300)
        for _ in range(1300):
            opt_p.zero_grad()
            pred_tr = pinn(Xp_tr, lpp_tr)
            loss_data = torch.mean((pred_tr - yp_tr) ** 2)

            pred_c = pinn(Xp_col, lpp_col)
            # 1. Exact Asymmetric Top/Bottom Stress Ratio from shifted neutral axis z0
            loss_asym_ratio = torch.mean(((pred_c[:, 2] - pred_c[:, 3]) - log_sr_col) ** 2)
            # 2. Bottom-face Hooke's Law for max strain (peak strain is on bottom Al face)
            loss_hooke = torch.mean((pred_c[:, 3] - (log_e_al_mpa + pred_c[:, 4])) ** 2)
            # 3. Rayleigh Static-Modal Energy Coupling per BC
            ray_val = (2.0 * pred_c[:, 0] + pred_c[:, 1] + log_2pi2_mm) - lpm_col
            loss_ray = torch.mean((ray_val - pinn.log_k_bc[bcp_col]) ** 2)

            loss = loss_data + 0.15 * loss_asym_ratio + 0.15 * loss_hooke + 0.05 * loss_ray
            loss.backward()
            opt_p.step()
            sch_p.step()

        pinn.eval()
        t0 = time.perf_counter()
        with torch.no_grad():
            pred_pinn = np.exp(pinn(Xp_te, lpp_te).numpy())
        ms = (time.perf_counter() - t0) * 1000.0

        y_te = y_raw[idx_test]
        ar2 = float(np.mean([r2_score(y_te[:, k], pred_ann[:, k]) for k in range(5)]))
        pr2 = float(np.mean([r2_score(y_te[:, k], pred_pinn[:, k]) for k in range(5)]))
        am = float(np.mean([mean_absolute_percentage_error(y_te[:, k], pred_ann[:, k]) * 100 for k in range(5)]))
        pm = float(np.mean([mean_absolute_percentage_error(y_te[:, k], pred_pinn[:, k]) * 100 for k in range(5)]))
        print(f"{n_tr:<8d} | {ar2:<12.4f} {pr2:<13.4f} | {am:<13.2f}% {pm:<13.2f}%")
        bench_rows.append({
            "N_train": n_tr, "ANN_Mean_R2": round(ar2, 4), "PINN_Mean_R2": round(pr2, 4),
            "ANN_Mean_MAPE_pct": round(am, 2), "PINN_Mean_MAPE_pct": round(pm, 2),
        })
        if n_tr == len(idx_pool):
            full_ann_pred, full_pinn_pred, pinn_ms = pred_ann, pred_pinn, ms
            saved_model, saved_scaler = pinn, sx_p

    pd.DataFrame(bench_rows).to_csv(os.path.join(RESULTS_DIR, "21_modelC_fine24_sparse.csv"), index=False)
    torch.save({
        "state_dict": saved_model.state_dict(),
        "in_dim": X_pinn.shape[1],
        "scaler_mean": saved_scaler.mean_,
        "scaler_scale": saved_scaler.scale_,
    }, MODEL_BUNDLE)

    print("\n=== MODEL C ASYMMETRIC PER-TARGET METRICS (288 Train / 72 Unseen Test) ===")
    print(f"{'Output':<15} | {'ANN R2':<9} {'PINN R2':<9} | {'ANN MAPE':<10} {'PINN MAPE':<10}")
    print("-" * 64)
    y_te = y_raw[idx_test]
    detail_rows = []
    for k, name in enumerate(TARGETS):
        ar2 = r2_score(y_te[:, k], full_ann_pred[:, k])
        pr2 = r2_score(y_te[:, k], full_pinn_pred[:, k])
        am = mean_absolute_percentage_error(y_te[:, k], full_ann_pred[:, k]) * 100.0
        pm = mean_absolute_percentage_error(y_te[:, k], full_pinn_pred[:, k]) * 100.0
        print(f"{name:<15} | {ar2:<9.4f} {pr2:<9.4f} | {am:<9.2f}% {pm:<9.2f}%")
        detail_rows.append({
            "Model": "Model_C_Asym_Fine24", "Output": name,
            "ANN_R2": round(ar2, 4), "PINN_R2": round(pr2, 4),
            "ANN_MAPE_pct": round(am, 2), "PINN_MAPE_pct": round(pm, 2),
        })
    pd.DataFrame(detail_rows).to_csv(os.path.join(RESULTS_DIR, "21_modelC_fine24_metrics.csv"), index=False)

    ansys_72_s = 72.0 * (1863.2 / 360.0)
    speedup = ansys_72_s / max(pinn_ms / 1000.0, 1e-6)
    print(f"\nSpeed Benchmark (72 Asymmetric Panels): ANSYS ~ {ansys_72_s:.1f} s | PINN = {pinn_ms:.2f} ms -> {speedup:,.0f}x faster!")
    print(f"Trained Model C PINN saved to: {MODEL_BUNDLE}")

    # Plot Sparse-Data + Dual-Surface Stress Parity
    bdf = pd.DataFrame(bench_rows)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    axes[0].plot(bdf["N_train"], bdf["ANN_Mean_MAPE_pct"], "o--", color="tab:orange", lw=2, label="Plain ANN")
    axes[0].plot(bdf["N_train"], bdf["PINN_Mean_MAPE_pct"], "s-", color="tab:green", lw=2, label="Asymmetric Mindlin-PINN")
    axes[0].set_xlabel("Number of Fine-24 ANSYS Training Panels")
    axes[0].set_ylabel("Mean Test MAPE (%) across 5 Outputs")
    axes[0].set_title("Model C Asymmetric: PINN vs Plain ANN")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].scatter(full_pinn_pred[:, 2], y_te[:, 2], s=24, alpha=0.8, color="#e45756", label=f"Top Al2O3 Stress ($R^2$={detail_rows[2]['PINN_R2']:.4f})")
    axes[1].scatter(full_pinn_pred[:, 3], y_te[:, 3], s=24, alpha=0.8, color="#4c78a8", label=f"Bot Al Stress ($R^2$={detail_rows[3]['PINN_R2']:.4f})")
    lims = [min(y_te[:, 3].min(), y_te[:, 2].min()) * 0.9, y_te[:, 2].max() * 1.05]
    axes[1].plot(lims, lims, "k--", lw=1)
    axes[1].set_xlabel("PINN Predicted Stress (MPa)")
    axes[1].set_ylabel("Actual Fine-24 ANSYS Stress (MPa)")
    axes[1].set_title("Model C Dual-Surface Stress Parity (Top vs Bottom)")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    out_plot = os.path.join(RESULTS_DIR, "21_modelC_fine24_pinn_vs_ann.png")
    plt.savefig(out_plot, dpi=200)
    plt.close()
    print(f"Benchmark plot saved to: {out_plot}")

    # Run Part B: 2D Asymmetric Mindlin-PDE PINN
    run_2d_asymmetric_pde(df)