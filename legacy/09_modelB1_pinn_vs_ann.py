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
DATA_CSV = os.path.join(RESULTS_DIR, "08_modelB1_600_dataset.csv")
NODAL_DIR = os.path.join(RESULTS_DIR, "modelB1_nodal_fields")
MODEL_SAVE_PATH = os.path.join(RESULTS_DIR, "09_modelB1_pinn_bundle.pt")

E_AL, NU_AL, RHO_AL = 70e9, 0.30, 2707.0
NU_WAX, RHO_WAX = 0.40, 940.0
LOAD_N = 500.0

BC_LIST = ["CCCC", "SCSC", "CSCS", "SSSS", "CFCF", "CFFF"]
CONFIG_CORE_FRAC = {
    "101": 0.0 / 2.0,
    "212": 1.0 / 5.0,
    "111": 1.0 / 3.0,
    "121": 2.0 / 4.0,
    "161": 6.0 / 8.0,
    "181": 8.0 / 10.0,
}
TARGETS = ["f1_Hz", "w_max_mm", "Stress_MPa", "Strain_max"]


# =============================================================================
# 1. EXACT POWER-LAW FGM INTEGRALS & MINDLIN-SANDWICH PRIORS
# =============================================================================
def fgm_outer_modulus_mpa(n_arr: np.ndarray, e_wax_mpa: np.ndarray, n_face_sublayers: int = 8):
    """Exact Young's modulus (MPa) at the outermost face sub-layer centroid (z_mid near ±h/2)."""
    v_outer = (0.5 / n_face_sublayers) ** np.maximum(n_arr, 1e-6)
    v_outer = np.where(n_arr <= 0.0, 1.0, v_outer)
    return (E_AL / 1e6) + (e_wax_mpa - (E_AL / 1e6)) * v_outer


def compute_fgm_section_integrals(h_mm, core_frac, n_grad, e_wax_mpa, n_face_sublayers=8):
    """Compute exact discrete-sublayer D_eff, S_eff, and m_bar for collocation plates."""
    h = h_mm / 1000.0
    t_core = h * core_frac
    t1, t2, t3, t4 = -h / 2.0, -t_core / 2.0, t_core / 2.0, h / 2.0
    e_wax_pa = e_wax_mpa * 1e6

    z_bounds = []
    if t2 > t1:
        z_bounds.extend(np.linspace(t1, t2, n_face_sublayers + 1)[:-1])
    if t3 > t2:
        z_bounds.extend(np.linspace(t2, t3, 3)[:-1])
    if t4 > t3:
        z_bounds.extend(np.linspace(t3, t4, n_face_sublayers + 1))
    else:
        z_bounds.append(t4)

    D_eff, m_bar, shear_comp = 0.0, 0.0, 0.0
    for idx in range(len(z_bounds) - 1):
        zb, zt = z_bounds[idx], z_bounds[idx + 1]
        thick = zt - zb
        z_mid = 0.5 * (zb + zt)
        if n_grad <= 0.0:
            v = 1.0
        elif z_mid < t2 and (t2 > t1):
            v = ((z_mid - t1) / (t2 - t1)) ** n_grad
        elif z_mid <= t3:
            v = 1.0
        else:
            v = ((t4 - z_mid) / (t4 - t3)) ** n_grad

        E = E_AL + (e_wax_pa - E_AL) * v
        nu = NU_AL + (NU_WAX - NU_AL) * v
        rho = RHO_AL + (RHO_WAX - RHO_AL) * v
        G = E / (2.0 * (1.0 + nu))
        D_eff += (E / (1.0 - nu ** 2)) * ((zt ** 3 - zb ** 3) / 3.0)
        m_bar += rho * thick
        shear_comp += thick / G

    S_eff = (5.0 / 6.0) * (h ** 2) / shear_comp
    return D_eff, S_eff, m_bar


def compute_mindlin_priors(df: pd.DataFrame):
    a = df["a_mm"].values / 1000.0
    b = df["b_mm"].values / 1000.0
    h = df["h_mm"].values / 1000.0
    D_eff = df["D_eff_Nm"].values
    S_eff = df["S_eff_Nm"].values
    m_bar = df["m_bar_kg_m2"].values
    net_area = df["net_area_mm2"].values * 1e-6
    E_outer_mpa = fgm_outer_modulus_mpa(df["n_grad"].values, df["e_wax_mpa"].values)

    L_eff = (a * b) / np.sqrt(a ** 2 + b ** 2)
    p = LOAD_N / net_area

    w_prior_mm = (0.015 * (p * (L_eff ** 4) / D_eff) + 0.08 * (p * (L_eff ** 2) / S_eff)) * 1000.0
    inv_f2 = (m_bar * (L_eff ** 4) / (9.0 * D_eff)) + (m_bar * (L_eff ** 2) / (2.0 * S_eff))
    f_prior_hz = 1.0 / np.sqrt(inv_f2)

    stress_prior_mpa = (0.30 * p * (L_eff ** 2) / (h ** 2)) / 1e6
    strain_prior = stress_prior_mpa / E_outer_mpa

    log_priors = np.column_stack([
        np.log(f_prior_hz),
        np.log(w_prior_mm),
        np.log(stress_prior_mpa),
        np.log(strain_prior),
    ])
    return log_priors, E_outer_mpa, p, m_bar


def encode_features(df: pd.DataFrame):
    bc_oh = np.zeros((len(df), len(BC_LIST)), dtype=np.float32)
    for i, bc in enumerate(df["BC"].values):
        bc_oh[i, BC_LIST.index(bc)] = 1.0

    raw_num = np.column_stack([
        df["a_mm"].values,
        df["b_mm"].values,
        df["h_mm"].values,
        df["core_frac"].values,
        np.log1p(df["n_grad"].values),
        df["d_hole_mm"].values,
        df["e_wax_mpa"].values,
    ]).astype(np.float32)

    phys_num = np.column_stack([
        df["a_mm"].values / df["b_mm"].values,
        df["d_over_min_ab"].values,
        np.log(df["D_eff_Nm"].values),
        np.log(df["S_eff_Nm"].values),
        np.log(df["m_bar_kg_m2"].values),
        np.log(df["e_wax_mpa"].values),
        df["h_mm"].values / np.minimum(df["a_mm"].values, df["b_mm"].values),
        df["core_frac"].values,
        np.log1p(df["n_grad"].values),
    ]).astype(np.float32)

    return np.hstack([bc_oh, raw_num]), np.hstack([bc_oh, phys_num])


# =============================================================================
# 2. PART A: PLAIN ANN vs GRADED MINDLIN-PINN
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


class GradedMindlinPINN(nn.Module):
    def __init__(self, in_dim, n_bcs=6, out_dim=4):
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


def train_ann(X_tr, y_tr_log, X_te, epochs=1300):
    sx, sy = StandardScaler(), StandardScaler()
    X_tr_s = torch.tensor(sx.fit_transform(X_tr), dtype=torch.float32)
    y_tr_s = torch.tensor(sy.fit_transform(y_tr_log), dtype=torch.float32)
    X_te_s = torch.tensor(sx.transform(X_te), dtype=torch.float32)

    torch.manual_seed(SEED)
    model = PlainANN(X_tr.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    for _ in range(epochs):
        opt.zero_grad()
        loss = torch.mean((model(X_tr_s) - y_tr_s) ** 2)
        loss.backward()
        opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        pred_log = sy.inverse_transform(model(X_te_s).numpy())
    return np.exp(pred_log)


def train_pinn(X_tr, y_tr_log, lp_tr, X_te, lp_te, X_col, lp_col, bc_col, pm_col, e_out_col, epochs=1300):
    sx = StandardScaler()
    X_tr_s = torch.tensor(sx.fit_transform(X_tr), dtype=torch.float32)
    X_te_s = torch.tensor(sx.transform(X_te), dtype=torch.float32)
    X_col_s = torch.tensor(sx.transform(X_col), dtype=torch.float32)

    y_tr_t = torch.tensor(y_tr_log, dtype=torch.float32)
    lp_tr_t = torch.tensor(lp_tr, dtype=torch.float32)
    lp_te_t = torch.tensor(lp_te, dtype=torch.float32)
    lp_col_t = torch.tensor(lp_col, dtype=torch.float32)
    bc_col_t = torch.tensor(bc_col, dtype=torch.long)
    log_pm_col_t = torch.tensor(np.log(pm_col), dtype=torch.float32)
    log_e_out_col_t = torch.tensor(np.log(e_out_col), dtype=torch.float32)

    torch.manual_seed(SEED)
    model = GradedMindlinPINN(X_tr.shape[1], n_bcs=len(BC_LIST))
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    log_2pi2_mm = math.log((2.0 * math.pi) ** 2 / 1000.0)

    for _ in range(epochs):
        opt.zero_grad()
        pred_tr = model(X_tr_s, lp_tr_t)
        loss_data = torch.mean((pred_tr - y_tr_t) ** 2)

        # Unlabeled physics collocation residuals
        pred_col = model(X_col_s, lp_col_t)

        # 1. Exact FGM Outer-Skin Hooke's Law: sigma_MPa ≈ E_outer(n) * strain
        loss_hooke = torch.mean((pred_col[:, 2] - (log_e_out_col_t + pred_col[:, 3])) ** 2)

        # 2. Rayleigh Static-Modal Energy Coupling per BC
        rayleigh_val = (2.0 * pred_col[:, 0] + pred_col[:, 1] + log_2pi2_mm) - log_pm_col_t
        loss_rayleigh = torch.mean((rayleigh_val - model.log_k_bc[bc_col_t]) ** 2)

        loss = loss_data + 0.15 * loss_hooke + 0.05 * loss_rayleigh
        loss.backward()
        opt.step()
        sched.step()

    model.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        pred_log = model(X_te_s, lp_te_t).numpy()
    pred_ms = (time.perf_counter() - t0) * 1000.0
    return np.exp(pred_log), pred_ms, model, sx


# =============================================================================
# 3. PART B: 2D GRADED MINDLIN-PDE PINN (STATIC + TRAINABLE FREQUENCY EIGENVALUE)
# =============================================================================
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


def run_2d_graded_static_and_eigenvalue_pinn(df: pd.DataFrame):
    ssss_files = sorted(glob.glob(os.path.join(NODAL_DIR, "nodal_B1_SSSS_*.csv")))
    if not ssss_files:
        ssss_files = sorted(glob.glob(os.path.join(NODAL_DIR, "nodal_B1_*.csv")))
    if not ssss_files:
        print("No Model B1 nodal file found; skipping Part B.")
        return

    nodal_path = ssss_files[0]
    ndf = pd.read_csv(nodal_path)
    bc_name = os.path.basename(nodal_path).split("_")[2]

    a_mm = float(ndf["x_mm"].max())
    b_mm = float(ndf["y_mm"].max())
    w_peak_nodal = float(np.abs(ndf["w_static_mm"].values).max())

    sub = df[df["BC"] == bc_name].copy()
    sub["dist"] = (sub["a_mm"] - a_mm).abs() + (sub["b_mm"] - b_mm).abs() + 100.0 * (sub["w_max_mm"] - w_peak_nodal).abs()
    meta = sub.sort_values("dist").iloc[0]

    a = meta["a_mm"] / 1000.0
    b = meta["b_mm"] / 1000.0
    r_hole = (meta["d_hole_mm"] / 1000.0) / 2.0
    D_eff = float(meta["D_eff_Nm"])
    S_eff = float(meta["S_eff_Nm"])
    m_bar = float(meta["m_bar_kg_m2"])
    p = LOAD_N / (meta["net_area_mm2"] * 1e-6)
    f1_true = float(meta["f1_Hz"])

    print(f"\n=== PART B: 2D GRADED MINDLIN-PDE PINN ({os.path.basename(nodal_path)}) ===")
    print(f"Plate: {meta['a_mm']}x{meta['b_mm']}x{meta['h_mm']} mm | Config={meta['Config']} | n={meta['n_grad']} | D={meta['d_hole_mm']} mm")
    print(f"FGM Integrals: D_eff={D_eff:.1f} N*m | S_eff={S_eff/1e5:.2f}e5 N/m | m_bar={m_bar:.3f} kg/m^2")

    x_norm = (ndf["x_mm"].values / 1000.0) / a
    y_norm = (ndf["y_mm"].values / 1000.0) / b
    xy_all = np.column_stack([x_norm, y_norm]).astype(np.float32)

    rng = np.random.default_rng(SEED)
    n_nodes = len(xy_all)
    obs_idx = rng.choice(n_nodes, size=max(30, int(0.15 * n_nodes)), replace=False)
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

    # --- PART B1: STATIC MINDLIN PDE ---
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
        ws_mm = ws_a.numpy().ravel() * w_scale * 1000.0
    w_true_mm = w_true_m * 1000.0
    r2_static = r2_score(w_true_mm, w_pred_mm)
    rmse_static = float(np.sqrt(np.mean((w_true_mm - w_pred_mm) ** 2)))
    shear_pct = 100.0 * ws_mm.max() / max(w_pred_mm.max(), 1e-9)
    print(f"[B1 Static PDE]  15% Nodes ({len(obs_idx)}/{n_nodes}) -> Full-Field R^2 = {r2_static:.4f} | RMSE = {rmse_static:.5f} mm | Shear Share = {shear_pct:.1f}% ({time.time()-t0:.1f}s)")

    # --- PART B2: FREE-VIBRATION EIGENVALUE PDE (TRAINABLE FREQUENCY f1) ---
    phi_raw = ndf["mode1_phi"].values
    # Orient fundamental mode shape positive
    if abs(phi_raw.min()) > abs(phi_raw.max()):
        phi_raw = -phi_raw
    phi_true = phi_raw / np.max(np.abs(phi_raw))
    phi_obs = torch.tensor(phi_true[obs_idx, None], dtype=torch.float32)

    # Deliberately start trainable frequency 30% away from analytical estimate (PINN never sees f1_true!)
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

    f1_discovered = float(torch.exp(log_freq).item())
    f1_err_pct = 100.0 * (f1_discovered - f1_true) / f1_true
    vib_pinn.eval()
    with torch.no_grad():
        pb_a, ps_a = vib_pinn(torch.tensor(xy_all, dtype=torch.float32))
        phi_pred = (pb_a + ps_a).numpy().ravel()
    r2_mode = r2_score(phi_true, phi_pred)
    print(f"[B2 Modal Eigen] Initial Guess: {f_init:.1f} Hz -> PINN Discovered f1 = {f1_discovered:.1f} Hz (True ANSYS: {f1_true:.1f} Hz, Err: {f1_err_pct:+.2f}%) | Mode R^2 = {r2_mode:.4f} ({time.time()-t1:.1f}s)")

    # Save combined 2x2 Static + Mode-1 Eigenvalue Contour Plot
    x_mm, y_mm = ndf["x_mm"].values, ndf["y_mm"].values
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.2))
    c0 = axes[0, 0].tricontourf(x_mm, y_mm, w_true_mm, levels=20, cmap="viridis")
    axes[0, 0].set_title("ANSYS True Static Deflection (mm)")
    plt.colorbar(c0, ax=axes[0, 0])

    c1 = axes[0, 1].tricontourf(x_mm, y_mm, w_pred_mm, levels=20, cmap="viridis")
    axes[0, 1].set_title(f"Graded Mindlin-PDE PINN ($R^2$={r2_static:.4f})")
    plt.colorbar(c1, ax=axes[0, 1])

    c2 = axes[1, 0].tricontourf(x_mm, y_mm, phi_true, levels=20, cmap="plasma")
    axes[1, 0].set_title(f"ANSYS True Mode-1 Shape ($f_1$={f1_true:.1f} Hz)")
    plt.colorbar(c2, ax=axes[1, 0])

    c3 = axes[1, 1].tricontourf(x_mm, y_mm, phi_pred, levels=20, cmap="plasma")
    axes[1, 1].set_title(f"Eigenvalue PINN ($f_1$={f1_discovered:.1f} Hz, Err={f1_err_pct:+.2f}%)")
    plt.colorbar(c3, ax=axes[1, 1])

    for ax in axes.ravel():
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        ax.set_aspect("equal")
    plt.suptitle(f"Model B1 Graded Al/PE-Wax 2D Static + Eigenvalue PINN ({bc_name}, Config {meta['Config']}, n={meta['n_grad']})", fontweight="bold")
    plt.tight_layout()
    out_img = os.path.join(RESULTS_DIR, "09_modelB1_2D_static_and_eigen_pinn.png")
    plt.savefig(out_img, dpi=200)
    plt.close()
    print(f"2D Static + Eigenvalue contour plot saved to: {out_img}")


# =============================================================================
# MAIN EXECUTION
# =============================================================================
if __name__ == "__main__":
    df = pd.read_csv(DATA_CSV)
    print(f"=== DATASET AUDIT: {len(df)} REAL ANSYS MODEL B1 GRADED SAMPLES ===")
    print(f"Missing values       : {int(df.isna().sum().sum())}")
    print(f"Reaction FZ min/max  : {df['Reaction_FZ_N'].min():.2f} N to {df['Reaction_FZ_N'].max():.2f} N (Target: 500.00 N)")
    print(f"Boundary Conditions  : {df['BC'].value_counts().to_dict()}")
    print(f"Thickness Configs    : {df['Config'].astype(str).value_counts().to_dict()}")

    log_priors, E_outer_mpa, p_arr, m_bar = compute_mindlin_priors(df)
    X_ann, X_pinn = encode_features(df)
    y_raw = df[TARGETS].values
    y_log = np.log(y_raw)
    bc_idx = np.array([BC_LIST.index(b) for b in df["BC"].values])
    p_over_m = p_arr / m_bar

    idx_all = np.arange(len(df))
    idx_pool, idx_test = train_test_split(idx_all, test_size=120, random_state=SEED, stratify=bc_idx)

    # Generate 400 unlabeled FGM collocation plates across design space (zero ANSYS cost)
    rng = np.random.default_rng(SEED + 11)
    cfgs_col = rng.choice(list(CONFIG_CORE_FRAC.keys()), size=400)
    col_rows = []
    for k in range(400):
        a_v = float(rng.uniform(80, 120))
        b_v = float(rng.uniform(60, 120))
        h_v = float(rng.uniform(3, 10))
        ew_v = float(rng.uniform(250, 1000))
        n_v = float(0.25 * (200.0 ** rng.uniform(0, 1)))
        dr_v = float(rng.uniform(0.0, 0.5))
        cf_v = CONFIG_CORE_FRAC[cfgs_col[k]]
        d_mm = dr_v * min(a_v, b_v)
        D_v, S_v, m_v = compute_fgm_section_integrals(h_v, cf_v, n_v, ew_v)
        col_rows.append({
            "BC": str(rng.choice(BC_LIST)), "Config": str(cfgs_col[k]), "core_frac": cf_v,
            "n_grad": n_v, "a_mm": a_v, "b_mm": b_v, "h_mm": h_v,
            "d_hole_mm": d_mm, "d_over_min_ab": dr_v, "e_wax_mpa": ew_v,
            "D_eff_Nm": D_v, "S_eff_Nm": S_v, "m_bar_kg_m2": m_v,
            "net_area_mm2": a_v * b_v - math.pi * (d_mm / 2.0) ** 2,
        })
    col_df = pd.DataFrame(col_rows)
    lp_col, e_out_col, p_col, m_col = compute_mindlin_priors(col_df)
    _, X_pinn_col = encode_features(col_df)
    bc_col = np.array([BC_LIST.index(b) for b in col_df["BC"].values])
    pm_col = p_col / m_col

    print("\n=== PART A: SPARSE-DATA BENCHMARK — MODEL B1 GRADED (120 Unseen Test Plates) ===")
    print(f"{'N_train':<8} | {'ANN Mean R2':<12} {'PINN Mean R2':<13} | {'ANN Mean MAPE':<14} {'PINN Mean MAPE':<14}")
    print("-" * 72)

    bench_rows = []
    full_ann_pred, full_pinn_pred, pinn_ms = None, None, 0.0
    saved_model, saved_scaler = None, None

    for n_tr in [30, 60, 120, 480]:
        if n_tr < len(idx_pool):
            sub_idx, _ = train_test_split(idx_pool, train_size=n_tr, random_state=SEED, stratify=bc_idx[idx_pool])
        else:
            sub_idx = idx_pool

        pred_ann = train_ann(X_ann[sub_idx], y_log[sub_idx], X_ann[idx_test], epochs=1300)
        pred_pinn, ms, mdl, sx = train_pinn(
            X_pinn[sub_idx], y_log[sub_idx], log_priors[sub_idx],
            X_pinn[idx_test], log_priors[idx_test],
            X_pinn_col, lp_col, bc_col, pm_col, e_out_col, epochs=1300,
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
            saved_model, saved_scaler = mdl, sx

    pd.DataFrame(bench_rows).to_csv(os.path.join(RESULTS_DIR, "09_modelB1_sparse_benchmark.csv"), index=False)

    # Save trained Model B1 PINN bundle for Phase 4 Design Optimization
    torch.save({
        "state_dict": saved_model.state_dict(),
        "in_dim": X_pinn.shape[1],
        "scaler_mean": saved_scaler.mean_,
        "scaler_scale": saved_scaler.scale_,
    }, MODEL_SAVE_PATH)

    print("\n=== MODEL B1 GRADED PER-TARGET METRICS (480 Train / 120 Unseen Test) ===")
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
    pd.DataFrame(detail_rows).to_csv(os.path.join(RESULTS_DIR, "09_modelB1_full_metrics.csv"), index=False)

    ansys_120_s = 120.0 * (1277.1 / 600.0)
    speedup = ansys_120_s / max(pinn_ms / 1000.0, 1e-6)
    print(f"\nSpeed Benchmark (120 Graded Plates): ANSYS = {ansys_120_s:.1f} s | PINN = {pinn_ms:.2f} ms -> {speedup:,.0f}x faster!")
    print(f"Trained Model B1 PINN saved for optimization: {MODEL_SAVE_PATH}")

    # Save Sparse-Data + Parity Plot
    bdf = pd.DataFrame(bench_rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    axes[0].plot(bdf["N_train"], bdf["ANN_Mean_MAPE_pct"], "o--", color="tab:orange", lw=2, label="Plain ANN")
    axes[0].plot(bdf["N_train"], bdf["PINN_Mean_MAPE_pct"], "s-", color="tab:green", lw=2, label="Graded Mindlin-PINN")
    axes[0].set_xlabel("Number of Real ANSYS Training Plates")
    axes[0].set_ylabel("Mean Test MAPE (%) across 4 Outputs")
    axes[0].set_title("Model B1 Graded: PINN vs Plain ANN")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].scatter(full_pinn_pred[:, 0], y_te_true[:, 0], s=22, alpha=0.75, color="tab:blue", label="PINN Test Plates")
    lims = [y_te_true[:, 0].min()*0.9, y_te_true[:, 0].max()*1.05]
    axes[1].plot(lims, lims, "k--", lw=1)
    axes[1].set_xlabel("PINN Predicted $f_1$ (Hz)")
    axes[1].set_ylabel("Actual ANSYS $f_1$ (Hz)")
    axes[1].set_title(f"Model B1 Graded $f_1$ Parity ($R^2$ = {detail_rows[0]['PINN_R2']:.4f})")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    out_plot = os.path.join(RESULTS_DIR, "09_modelB1_pinn_vs_ann.png")
    plt.savefig(out_plot, dpi=200)
    plt.close()
    print(f"Benchmark plot saved to: {out_plot}")

    # Run Part B: 2D Static + Eigenvalue Frequency PINN
    run_2d_graded_static_and_eigenvalue_pinn(df)