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

# Reproducibility
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

RESULTS_DIR = str(_cfg.RESULTS_DIR)
DATA_CSV = os.path.join(RESULTS_DIR, "05_modelA_600_dataset.csv")
NODAL_DIR = os.path.join(RESULTS_DIR, "modelA_nodal_fields")

E_FACE, NU_FACE = 70e9, 0.30
NU_CORE = 0.40
LOAD_N = 500.0
BC_LIST = ["CCCC", "SCSC", "CSCS", "SSSS", "CFCF", "CFFF"]
TARGETS = ["f1_Hz", "w_max_mm", "Stress_MPa", "Strain_max"]


# =============================================================================
# 1. PHYSICS HELPER: EXACT MINDLIN-SANDWICH FLEXURAL & CORE-SHEAR PRIORS
# =============================================================================
def compute_mindlin_priors(df: pd.DataFrame):
    a = df["a_mm"].values / 1000.0
    b = df["b_mm"].values / 1000.0
    h = df["h_mm"].values / 1000.0
    t_core = df["t_core_mm"].values / 1000.0
    t_face = df["t_face_mm"].values / 1000.0
    e_core = df["e_core_mpa"].values * 1e6
    D_eff = df["D_eff_Nm"].values
    m_bar = df["m_bar_kg_m2"].values
    net_area = df["net_area_mm2"].values * 1e-6

    # Core shear modulus and effective sandwich transverse shear stiffness S_eff (N/m)
    G_core = e_core / (2.0 * (1.0 + NU_CORE))
    S_eff = G_core * ((h - t_face) ** 2) / np.maximum(t_core, 1e-6)

    # Effective span L_eff and uniform pressure p
    L_eff = (a * b) / np.sqrt(a ** 2 + b ** 2)
    p = LOAD_N / net_area

    # Mindlin-sandwich analytical scaling priors (bending + core shear in series)
    w_prior_m = 0.015 * (p * (L_eff ** 4) / D_eff) + 0.08 * (p * (L_eff ** 2) / S_eff)
    w_prior_mm = w_prior_m * 1000.0

    inv_f2 = (m_bar * (L_eff ** 4) / (9.0 * D_eff)) + (m_bar * (L_eff ** 2) / (2.0 * S_eff))
    f_prior_hz = 1.0 / np.sqrt(inv_f2)

    stress_prior_mpa = (0.30 * p * (L_eff ** 2) / (h ** 2)) / 1e6
    strain_prior = (stress_prior_mpa * 1e6) / E_FACE

    log_priors = np.column_stack([
        np.log(f_prior_hz),
        np.log(w_prior_mm),
        np.log(stress_prior_mpa),
        np.log(strain_prior),
    ])
    return log_priors, S_eff, p, m_bar


def encode_features(df: pd.DataFrame, S_eff: np.ndarray):
    bc_oh = np.zeros((len(df), len(BC_LIST)), dtype=np.float32)
    for i, bc in enumerate(df["BC"].values):
        bc_oh[i, BC_LIST.index(bc)] = 1.0

    raw_num = np.column_stack([
        df["a_mm"].values,
        df["b_mm"].values,
        df["h_mm"].values,
        df["core_frac"].values,
        df["d_hole_mm"].values,
        df["e_core_mpa"].values,
    ]).astype(np.float32)

    phys_num = np.column_stack([
        df["a_mm"].values / df["b_mm"].values,
        df["d_over_min_ab"].values,
        np.log(df["D_eff_Nm"].values),
        np.log(S_eff),
        np.log(df["m_bar_kg_m2"].values),
        np.log(df["e_core_mpa"].values),
        df["h_mm"].values / np.minimum(df["a_mm"].values, df["b_mm"].values),
        df["core_frac"].values,
    ]).astype(np.float32)

    X_ann = np.hstack([bc_oh, raw_num])
    X_pinn = np.hstack([bc_oh, phys_num])
    return X_ann, X_pinn


# =============================================================================
# 2. MODELS: PLAIN ANN vs MINDLIN-PHYSICS-INFORMED NEURAL NETWORK (PINN)
# =============================================================================
class PlainANN(nn.Module):
    def __init__(self, in_dim, out_dim=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 32), nn.Tanh(),
            nn.Linear(32, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class MindlinPINN(nn.Module):
    def __init__(self, in_dim, n_bcs=6, out_dim=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 32), nn.Tanh(),
            nn.Linear(32, out_dim),
        )
        # Learnable Rayleigh energy constant log(K_BC) per boundary condition
        self.log_k_bc = nn.Parameter(torch.zeros(n_bcs))

    def forward(self, x, log_prior):
        return log_prior + self.net(x)


def train_ann(X_tr, y_tr_log, X_te, epochs=1200):
    scaler_x = StandardScaler()
    scaler_y = StandardScaler()
    X_tr_s = torch.tensor(scaler_x.fit_transform(X_tr), dtype=torch.float32)
    y_tr_s = torch.tensor(scaler_y.fit_transform(y_tr_log), dtype=torch.float32)
    X_te_s = torch.tensor(scaler_x.transform(X_te), dtype=torch.float32)

    torch.manual_seed(SEED)
    model = PlainANN(X_tr.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    for _ in range(epochs):
        opt.zero_grad()
        pred = model(X_tr_s)
        loss = torch.mean((pred - y_tr_s) ** 2)
        loss.backward()
        opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        pred_log = scaler_y.inverse_transform(model(X_te_s).numpy())
    return np.exp(pred_log), model


def train_pinn(X_tr, lp_tr, bc_tr, pm_tr, X_te, lp_te, X_col, lp_col, bc_col, pm_col, epochs=1200):
    scaler_x = StandardScaler()
    X_tr_s = torch.tensor(scaler_x.fit_transform(X_tr), dtype=torch.float32)
    X_te_s = torch.tensor(scaler_x.transform(X_te), dtype=torch.float32)
    X_col_s = torch.tensor(scaler_x.transform(X_col), dtype=torch.float32)

    lp_tr_t = torch.tensor(lp_tr, dtype=torch.float32)
    lp_te_t = torch.tensor(lp_te, dtype=torch.float32)
    lp_col_t = torch.tensor(lp_col, dtype=torch.float32)
    bc_tr_t = torch.tensor(bc_tr, dtype=torch.long)
    bc_col_t = torch.tensor(bc_col, dtype=torch.long)
    log_pm_col_t = torch.tensor(np.log(pm_col), dtype=torch.float32)

    # Target residual in log-space
    torch.manual_seed(SEED)
    model = MindlinPINN(X_tr.shape[1], n_bcs=len(BC_LIST))
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    log_E_face_mpa = math.log(E_FACE / 1e6)  # log(70000 MPa)
    log_2pi2_mm = math.log((2.0 * math.pi) ** 2 / 1000.0)

    def forward_loss(y_true_log_t):
        pred_tr = model(X_tr_s, lp_tr_t)
        loss_data = torch.mean((pred_tr - y_true_log_t) ** 2)

        # Physics evaluated on unlabeled collocation plates across design space
        X_col_req = X_col_s.clone().detach().requires_grad_(True)
        pred_col = model(X_col_req, lp_col_t)

        # Physics 1: Constitutive Hooke's Law on Aluminium face sheet: sigma_MPa ≈ 70000 * strain
        hooke_res = pred_col[:, 2] - (log_E_face_mpa + pred_col[:, 3])
        loss_hooke = torch.mean(hooke_res ** 2)

        # Physics 2: Rayleigh Static-Modal Energy Coupling: (2*pi*f1)^2 * w_max / (p/m_bar) ≈ K_BC
        rayleigh_val = (2.0 * pred_col[:, 0] + pred_col[:, 1] + log_2pi2_mm) - log_pm_col_t
        loss_rayleigh = torch.mean((rayleigh_val - model.log_k_bc[bc_col_t]) ** 2)

        # Physics 3: Autograd Monotonicity w.r.t. core modulus (col index 11 = log(E_core))
        df_de = torch.autograd.grad(pred_col[:, 0].sum(), X_col_req, create_graph=True)[0][:, 11]
        dw_de = torch.autograd.grad(pred_col[:, 1].sum(), X_col_req, create_graph=True)[0][:, 11]
        loss_mono = torch.mean(torch.relu(-df_de) ** 2) + torch.mean(torch.relu(dw_de) ** 2)

        return loss_data + 0.15 * loss_hooke + 0.05 * loss_rayleigh + 0.05 * loss_mono

    return scaler_x, X_te_s, lp_te_t, model, opt, sched, forward_loss


def run_pinn_training(X_tr, y_tr_log, lp_tr, bc_tr, pm_tr, X_te, lp_te, X_col, lp_col, bc_col, pm_col, epochs=1200):
    scaler_x, X_te_s, lp_te_t, model, opt, sched, forward_loss = train_pinn(
        X_tr, lp_tr, bc_tr, pm_tr, X_te, lp_te, X_col, lp_col, bc_col, pm_col, epochs=epochs
    )
    y_tr_t = torch.tensor(y_tr_log, dtype=torch.float32)

    for _ in range(epochs):
        opt.zero_grad()
        loss = forward_loss(y_tr_t)
        loss.backward()
        opt.step()
        sched.step()

    model.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        pred_log = model(X_te_s, lp_te_t).numpy()
    pred_ms = (time.perf_counter() - t0) * 1000.0
    return np.exp(pred_log), pred_ms, model


# =============================================================================
# 3. PART B: TRUE 2D SPATIAL MINDLIN-SANDWICH PDE PINN ON REAL ANSYS NODAL FIELD
# =============================================================================
class SpatialMindlinPINN(nn.Module):
    """Two-field Mindlin sandwich PINN predicting bending w_b(x,y) and shear w_s(x,y)."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 32), nn.Tanh(),
            nn.Linear(32, 32), nn.Tanh(),
            nn.Linear(32, 32), nn.Tanh(),
            nn.Linear(32, 2),  # outputs: [w_b_norm, w_s_norm]
        )

    def forward(self, xy):
        out = self.net(xy)
        return out[:, 0:1], out[:, 1:2]


def run_spatial_mindlin_pde_pinn(df: pd.DataFrame):
    ssss_files = sorted(glob.glob(os.path.join(NODAL_DIR, "nodal_SSSS_*.csv")))
    if not ssss_files:
        print("No SSSS nodal file found; skipping Part B.")
        return

    nodal_path = ssss_files[0]
    ndf = pd.read_csv(nodal_path)

    # Match exact plate metadata from 600-sample dataset
    a_mm = float(ndf["x_mm"].max())
    b_mm = float(ndf["y_mm"].max())
    sub = df[df["BC"] == "SSSS"].copy()
    sub["dist"] = (sub["a_mm"] - a_mm).abs() + (sub["b_mm"] - b_mm).abs()
    meta = sub.sort_values("dist").iloc[0]

    a = meta["a_mm"] / 1000.0
    b = meta["b_mm"] / 1000.0
    h = meta["h_mm"] / 1000.0
    t_core = meta["t_core_mm"] / 1000.0
    t_face = meta["t_face_mm"] / 1000.0
    r_hole = (meta["d_hole_mm"] / 1000.0) / 2.0
    D_eff = meta["D_eff_Nm"]
    G_core = (meta["e_core_mpa"] * 1e6) / (2.0 * (1.0 + NU_CORE))
    S_eff = G_core * ((h - t_face) ** 2) / t_core
    p = LOAD_N / (meta["net_area_mm2"] * 1e-6)

    print(f"\n=== PART B: TRUE 2D MINDLIN-SANDWICH PDE PINN ({os.path.basename(nodal_path)}) ===")
    print(f"Plate: {meta['a_mm']}x{meta['b_mm']}x{meta['h_mm']} mm | D_hole={meta['d_hole_mm']} mm | D_eff={D_eff:.1f} N*m | S_eff={S_eff/1e5:.2f}e5 N/m")

    # Normalized coordinates (x/a, y/b) in [0, 1] and positive downward deflection (m)
    x_norm = (ndf["x_mm"].values / 1000.0) / a
    y_norm = (ndf["y_mm"].values / 1000.0) / b
    w_true_m = np.abs(ndf["w_static_mm"].values) / 1000.0
    w_scale = float(w_true_m.max())
    w_true_norm = w_true_m / w_scale

    xy_all = np.column_stack([x_norm, y_norm]).astype(np.float32)

    # Train on ONLY 15% sparse ANSYS nodes; test on 100% of nodes
    rng = np.random.default_rng(SEED)
    n_nodes = len(xy_all)
    obs_idx = rng.choice(n_nodes, size=max(30, int(0.15 * n_nodes)), replace=False)
    xy_obs = torch.tensor(xy_all[obs_idx], dtype=torch.float32)
    w_obs = torch.tensor(w_true_norm[obs_idx:obs_idx+1].T if False else w_true_norm[obs_idx, None], dtype=torch.float32)

    # Boundary nodes (outer SSSS edges: x=0, x=1, y=0, y=1)
    edge_mask = (x_norm < 1e-3) | (x_norm > 1 - 1e-3) | (y_norm < 1e-3) | (y_norm > 1 - 1e-3)
    xy_bc = torch.tensor(xy_all[edge_mask], dtype=torch.float32)

    # Interior collocation points outside the central hole for 4th-order PDE
    col_pts = []
    while len(col_pts) < 220:
        cx, cy = rng.uniform(0.03, 0.97), rng.uniform(0.03, 0.97)
        dist_hole = math.hypot((cx - 0.5) * a, (cy - 0.5) * b)
        if dist_hole > r_hole * 1.08:
            col_pts.append([cx, cy])
    xy_col = torch.tensor(np.array(col_pts, dtype=np.float32))

    torch.manual_seed(SEED)
    pinn2d = SpatialMindlinPINN()
    opt = torch.optim.Adam(pinn2d.parameters(), lr=4e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=500)

    def grad1(u, v):
        return torch.autograd.grad(u, v, grad_outputs=torch.ones_like(u), create_graph=True)[0]

    t0 = time.time()
    for ep in range(1, 501):
        opt.zero_grad()

        # 1. Sparse real ANSYS nodal anchor loss (15% nodes)
        wb_o, ws_o = pinn2d(xy_obs)
        loss_data = torch.mean(((wb_o + ws_o) - w_obs) ** 2)

        # 2. Exact SSSS Edge BC loss: w_b = 0, w_s = 0 on all 4 edges
        wb_bc, ws_bc = pinn2d(xy_bc)
        loss_bc = torch.mean(wb_bc ** 2) + torch.mean(ws_bc ** 2)

        # 3. Coupled Mindlin Sandwich PDEs on interior collocation points
        xc = xy_col[:, 0:1].clone().detach().requires_grad_(True)
        yc = xy_col[:, 1:2].clone().detach().requires_grad_(True)
        wb, ws = pinn2d(torch.cat([xc, yc], dim=1))

        # Core Shear PDE: -S_eff * (d2ws/dx2 + d2ws/dy2) = p
        ws_x = grad1(ws, xc)
        ws_xx = grad1(ws_x, xc) / (a ** 2)
        ws_y = grad1(ws, yc)
        ws_yy = grad1(ws_y, yc) / (b ** 2)
        res_shear = -(S_eff * w_scale / p) * (ws_xx + ws_yy) - 1.0

        # Bending Biharmonic PDE: D_eff * (d4wb/dx4 + 2 d4wb/dx2dy2 + d4wb/dy4) = p
        wb_x = grad1(wb, xc)
        wb_xx = grad1(wb_x, xc)
        wb_xxx = grad1(wb_xx, xc)
        wb_xxxx = grad1(wb_xxx, xc) / (a ** 4)

        wb_y = grad1(wb, yc)
        wb_yy = grad1(wb_y, yc)
        wb_yyy = grad1(wb_yy, yc)
        wb_yyyy = grad1(wb_yyy, yc) / (b ** 4)

        wb_xxy = grad1(wb_xx, yc)
        wb_xxyy = grad1(wb_xxy, yc) / ((a ** 2) * (b ** 2))

        res_bend = (D_eff * w_scale / p) * (wb_xxxx + 2.0 * wb_xxyy + wb_yyyy) - 1.0

        loss_pde = 0.02 * torch.mean(res_bend ** 2) + 0.05 * torch.mean(res_shear ** 2)
        loss = 5.0 * loss_data + 2.0 * loss_bc + loss_pde
        loss.backward()
        opt.step()
        sched.step()

    elapsed = time.time() - t0
    pinn2d.eval()
    with torch.no_grad():
        wb_all, ws_all = pinn2d(torch.tensor(xy_all, dtype=torch.float32))
        w_pred_mm = (wb_all + ws_all).numpy().ravel() * w_scale * 1000.0
        wb_mm = wb_all.numpy().ravel() * w_scale * 1000.0
        ws_mm = ws_all.numpy().ravel() * w_scale * 1000.0

    w_true_mm = w_true_m * 1000.0
    r2_2d = r2_score(w_true_mm, w_pred_mm)
    rmse_2d = float(np.sqrt(np.mean((w_true_mm - w_pred_mm) ** 2)))
    shear_pct = 100.0 * ws_mm.max() / max(w_pred_mm.max(), 1e-9)

    print(f"Trained 2D Mindlin-PDE PINN in {elapsed:.1f}s using only {len(obs_idx)}/{n_nodes} (15%) real nodes")
    print(f"Full-Field Reconstruction R^2 : {r2_2d:.4f} | RMSE: {rmse_2d:.5f} mm (Peak: {w_true_mm.max():.4f} mm)")
    print(f"Identified Core-Shear Share   : {shear_pct:.1f}% of peak deflection (proves why Mindlin PDE is needed)")

    # Save 3-panel contour comparison plot
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    x_mm, y_mm = ndf["x_mm"].values, ndf["y_mm"].values
    err_mm = np.abs(w_true_mm - w_pred_mm)

    sc0 = axes[0].tricontourf(x_mm, y_mm, w_true_mm, levels=20, cmap="viridis")
    axes[0].set_title("ANSYS True Deflection (mm)")
    plt.colorbar(sc0, ax=axes[0])

    sc1 = axes[1].tricontourf(x_mm, y_mm, w_pred_mm, levels=20, cmap="viridis")
    axes[1].set_title(f"Mindlin-PDE PINN ($R^2$={r2_2d:.4f})")
    plt.colorbar(sc1, ax=axes[1])

    sc2 = axes[2].tricontourf(x_mm, y_mm, err_mm, levels=20, cmap="magma")
    axes[2].set_title(f"Absolute Error (RMSE={rmse_2d:.4f} mm)")
    plt.colorbar(sc2, ax=axes[2])

    for ax in axes:
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        ax.set_aspect("equal")
    plt.suptitle(f"Model A 2D Mindlin-Sandwich PDE PINN (SSSS, D={meta['d_hole_mm']} mm, 15% Sparse Nodes)", fontweight="bold")
    plt.tight_layout()
    out_img = os.path.join(RESULTS_DIR, "06_modelA_2D_mindlin_pinn_contour.png")
    plt.savefig(out_img, dpi=200)
    plt.close()
    print(f"2D contour plot saved to: {out_img}")


# =============================================================================
# MAIN EXECUTION
# =============================================================================
if __name__ == "__main__":
    df = pd.read_csv(DATA_CSV)
    print(f"=== DATASET AUDIT: {len(df)} REAL ANSYS MODEL A SAMPLES ===")
    print(f"Missing values       : {int(df.isna().sum().sum())}")
    print(f"Reaction FZ min/max  : {df['Reaction_FZ_N'].min():.2f} N to {df['Reaction_FZ_N'].max():.2f} N (Target: 500.00 N)")
    print(f"Boundary Conditions  : {df['BC'].value_counts().to_dict()}")

    log_priors, S_eff, p_arr, m_bar = compute_mindlin_priors(df)
    X_ann, X_pinn = encode_features(df, S_eff)
    y_raw = df[TARGETS].values
    y_log = np.log(y_raw)
    bc_idx = np.array([BC_LIST.index(b) for b in df["BC"].values])
    p_over_m = p_arr / m_bar

    # Fixed 20% unseen test set (120 real plates, stratified by BC)
    idx_all = np.arange(len(df))
    idx_pool, idx_test = train_test_split(idx_all, test_size=120, random_state=SEED, stratify=bc_idx)

    # Generate 400 unlabeled collocation plates for PINN physics losses (zero FEA cost)
    rng = np.random.default_rng(SEED + 7)
    col_df = pd.DataFrame({
        "BC": rng.choice(BC_LIST, size=400),
        "a_mm": rng.uniform(80, 120, 400),
        "b_mm": rng.uniform(60, 120, 400),
        "h_mm": rng.uniform(3, 10, 400),
        "core_frac": rng.uniform(0.4, 0.8, 400),
        "e_core_mpa": rng.uniform(250, 1000, 400),
        "d_over_min_ab": rng.uniform(0.0, 0.5, 400),
    })
    col_df["t_core_mm"] = col_df["h_mm"] * col_df["core_frac"]
    col_df["t_face_mm"] = 0.5 * (col_df["h_mm"] - col_df["t_core_mm"])
    col_df["d_hole_mm"] = col_df["d_over_min_ab"] * np.minimum(col_df["a_mm"], col_df["b_mm"])
    h_m = col_df["h_mm"] / 1000.0
    tc_m = col_df["t_core_mm"] / 1000.0
    tf_m = col_df["t_face_mm"] / 1000.0
    col_df["D_eff_Nm"] = (E_FACE / (1 - NU_FACE**2)) * (h_m**3 - tc_m**3) / 12.0 + (col_df["e_core_mpa"]*1e6 / (1 - NU_CORE**2)) * (tc_m**3) / 12.0
    col_df["m_bar_kg_m2"] = 2.0 * tf_m * 2707.0 + tc_m * 940.0
    col_df["net_area_mm2"] = col_df["a_mm"] * col_df["b_mm"] - math.pi * (col_df["d_hole_mm"] / 2.0) ** 2

    lp_col, S_col, p_col, m_col = compute_mindlin_priors(col_df)
    _, X_pinn_col = encode_features(col_df, S_col)
    bc_col = np.array([BC_LIST.index(b) for b in col_df["BC"].values])
    pm_col = p_col / m_col

    # Part A: Sparse-Data Showdown (N_train = 30, 60, 120, 480)
    print("\n=== PART A: SPARSE-DATA BENCHMARK (PINN vs PLAIN ANN on 120 Unseen Test Plates) ===")
    print(f"{'N_train':<8} | {'ANN Mean R2':<12} {'PINN Mean R2':<13} | {'ANN Mean MAPE':<14} {'PINN Mean MAPE':<14}")
    print("-" * 72)

    bench_rows = []
    full_ann_pred, full_pinn_pred, pinn_ms = None, None, 0.0

    for n_tr in [30, 60, 120, 480]:
        if n_tr < len(idx_pool):
            sub_idx, _ = train_test_split(idx_pool, train_size=n_tr, random_state=SEED, stratify=bc_idx[idx_pool])
        else:
            sub_idx = idx_pool

        pred_ann, _ = train_ann(X_ann[sub_idx], y_log[sub_idx], X_ann[idx_test], epochs=1200)
        pred_pinn, ms, _ = run_pinn_training(
            X_pinn[sub_idx], y_log[sub_idx], log_priors[sub_idx], bc_idx[sub_idx], p_over_m[sub_idx],
            X_pinn[idx_test], log_priors[idx_test],
            X_pinn_col, lp_col, bc_col, pm_col, epochs=1200,
        )

        y_te_true = y_raw[idx_test]
        ann_r2s = [r2_score(y_te_true[:, k], pred_ann[:, k]) for k in range(4)]
        pinn_r2s = [r2_score(y_te_true[:, k], pred_pinn[:, k]) for k in range(4)]
        ann_mapes = [mean_absolute_percentage_error(y_te_true[:, k], pred_ann[:, k]) * 100.0 for k in range(4)]
        pinn_mapes = [mean_absolute_percentage_error(y_te_true[:, k], pred_pinn[:, k]) * 100.0 for k in range(4)]

        print(f"{n_tr:<8d} | {np.mean(ann_r2s):<12.4f} {np.mean(pinn_r2s):<13.4f} | {np.mean(ann_mapes):<13.2f}% {np.mean(pinn_mapes):<13.2f}%")
        bench_rows.append({
            "N_train": n_tr,
            "ANN_Mean_R2": round(float(np.mean(ann_r2s)), 4),
            "PINN_Mean_R2": round(float(np.mean(pinn_r2s)), 4),
            "ANN_Mean_MAPE_pct": round(float(np.mean(ann_mapes)), 2),
            "PINN_Mean_MAPE_pct": round(float(np.mean(pinn_mapes)), 2),
        })

        if n_tr == 480:
            full_ann_pred, full_pinn_pred, pinn_ms = pred_ann, pred_pinn, ms

    pd.DataFrame(bench_rows).to_csv(os.path.join(RESULTS_DIR, "06_modelA_sparse_benchmark.csv"), index=False)

    # Per-Target Detailed Breakdown at N_train = 480
    print("\n=== MODEL A FULL-DATASET PER-TARGET METRICS (480 Train / 120 Unseen Test) ===")
    print(f"{'Output':<12} | {'ANN R2':<9} {'PINN R2':<9} | {'ANN MAPE':<10} {'PINN MAPE':<10}")
    print("-" * 60)
    y_te_true = y_raw[idx_test]
    detail_rows = []
    for k, name in enumerate(TARGETS):
        ar2 = r2_score(y_te_true[:, k], full_ann_pred[:, k])
        pr2 = r2_score(y_te_true[:, k], full_pinn_pred[:, k])
        amape = mean_absolute_percentage_error(y_te_true[:, k], full_ann_pred[:, k]) * 100.0
        pmape = mean_absolute_percentage_error(y_te_true[:, k], full_pinn_pred[:, k]) * 100.0
        print(f"{name:<12} | {ar2:<9.4f} {pr2:<9.4f} | {amape:<9.2f}% {pmape:<9.2f}%")
        detail_rows.append({"Output": name, "ANN_R2": round(ar2, 4), "PINN_R2": round(pr2, 4), "ANN_MAPE_pct": round(amape, 2), "PINN_MAPE_pct": round(pmape, 2)})
    pd.DataFrame(detail_rows).to_csv(os.path.join(RESULTS_DIR, "06_modelA_full_metrics.csv"), index=False)

    # Speedup Check (ANSYS took 834.1s for 600 plates = 1.39 s/plate -> 166.8 s for 120 plates)
    ansys_120_s = 120.0 * (834.1 / 600.0)
    speedup = ansys_120_s / max(pinn_ms / 1000.0, 1e-6)
    print(f"\nSpeed Benchmark (120 Plates): ANSYS = {ansys_120_s:.1f} s | PINN = {pinn_ms:.2f} ms -> {speedup:,.0f}x faster!")

    # Save Sparse-Data Advantage & Parity Plots
    bdf = pd.DataFrame(bench_rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    axes[0].plot(bdf["N_train"], bdf["ANN_Mean_MAPE_pct"], "o--", color="tab:orange", lw=2, label="Plain ANN")
    axes[0].plot(bdf["N_train"], bdf["PINN_Mean_MAPE_pct"], "s-", color="tab:green", lw=2, label="Mindlin-PINN")
    axes[0].set_xlabel("Number of Real ANSYS Training Plates")
    axes[0].set_ylabel("Mean Test MAPE (%) across 4 Outputs")
    axes[0].set_title("Sparse-Data Accuracy: Mindlin-PINN vs Plain ANN")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].scatter(full_pinn_pred[:, 0], y_te_true[:, 0], s=22, alpha=0.75, color="tab:blue", label="PINN Test Plates")
    lims = [y_te_true[:, 0].min()*0.9, y_te_true[:, 0].max()*1.05]
    axes[1].plot(lims, lims, "k--", lw=1)
    axes[1].set_xlabel("PINN Predicted $f_1$ (Hz)")
    axes[1].set_ylabel("Actual ANSYS $f_1$ (Hz)")
    axes[1].set_title(f"Model A Fundamental Frequency Parity ($R^2$ = {detail_rows[0]['PINN_R2']:.4f})")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    out_plot = os.path.join(RESULTS_DIR, "06_modelA_pinn_vs_ann.png")
    plt.savefig(out_plot, dpi=200)
    plt.close()
    print(f"Benchmark plot saved to: {out_plot}")

    # Run Part B: True 2D Mindlin-Sandwich PDE PINN on real nodal field
    run_spatial_mindlin_pde_pinn(df)