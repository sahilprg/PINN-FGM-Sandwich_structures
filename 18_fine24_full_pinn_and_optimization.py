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
from ansys.mapdl.core import launch_mapdl

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

RESULTS_DIR = str(_cfg.RESULTS_DIR)
ANSYS_TEMP = os.path.join(str(_cfg.WORK_DIR), f"opt_f24_{int(time.time())}")
os.makedirs(ANSYS_TEMP, exist_ok=True)

A_CSV = os.path.join(RESULTS_DIR, "15_modelA_fine24_dataset.csv")
B1_CSV = os.path.join(RESULTS_DIR, "17_modelB1_fine24_dataset.csv")
B2_CSV = os.path.join(RESULTS_DIR, "17_modelB2_fine24_dataset.csv")
BASE_CSV = os.path.join(RESULTS_DIR, "17_fine24_baseline_comparison.csv")

A_NODAL_DIR = os.path.join(RESULTS_DIR, "modelA_fine24_nodal")
B1_NODAL_DIR = os.path.join(RESULTS_DIR, "modelB1_fine24_nodal")
B1_BUNDLE = os.path.join(RESULTS_DIR, "18_modelB1_fine24_pinn_bundle.pt")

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

# Material Constants (SI)
E_AL, NU_AL, RHO_AL = 70e9, 0.30, 2707.0
NU_WAX, RHO_WAX = 0.40, 940.0
E_CER, NU_CER, RHO_CER = 380e9, 0.30, 3800.0


# =============================================================================
# SHARED NEURAL ARCHITECTURES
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
# PHYSICS INTEGRALS & FEATURE BUILDERS
# =============================================================================
def homo_section_integrals(h_mm, core_frac, e_core_mpa):
    h = h_mm / 1000.0
    t_core = h * core_frac
    t_face = 0.5 * (h - t_core)
    e_core = e_core_mpa * 1e6
    D_eff = (E_AL / (1.0 - NU_AL ** 2)) * ((h ** 3 - t_core ** 3) / 12.0) + (e_core / (1.0 - NU_WAX ** 2)) * ((t_core ** 3) / 12.0)
    m_bar = 2.0 * t_face * RHO_AL + t_core * RHO_WAX
    G_face = E_AL / (2.0 * (1.0 + NU_AL))
    G_core = e_core / (2.0 * (1.0 + NU_WAX))
    S_eff = (5.0 / 6.0) * (h ** 2) / ((2.0 * t_face / G_face) + (t_core / G_core))
    return D_eff, S_eff, m_bar


def fgm_section_integrals(material_mode, h_mm, core_frac, n_grad, e_wax_mpa=500.0, n_face_sublayers=8):
    h = h_mm / 1000.0
    t_core = h * core_frac
    t1, t2, t3, t4 = -h / 2.0, -t_core / 2.0, t_core / 2.0, h / 2.0
    if material_mode == "WAX":
        E_c, nu_c, rho_c = e_wax_mpa * 1e6, NU_WAX, RHO_WAX
    else:
        E_c, nu_c, rho_c = E_CER, NU_CER, RHO_CER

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
        thick, z_mid = zt - zb, 0.5 * (zb + zt)
        if n_grad <= 0.0:
            v = 1.0
        elif z_mid < t2 and (t2 > t1):
            v = ((z_mid - t1) / (t2 - t1)) ** n_grad
        elif z_mid <= t3:
            v = 1.0
        else:
            v = ((t4 - z_mid) / (t4 - t3)) ** n_grad
        E = E_AL + (E_c - E_AL) * v
        nu = NU_AL + (nu_c - NU_AL) * v
        rho = RHO_AL + (rho_c - RHO_AL) * v
        G = E / (2.0 * (1.0 + nu))
        D_eff += (E / (1.0 - nu ** 2)) * ((zt ** 3 - zb ** 3) / 3.0)
        m_bar += rho * thick
        shear_comp += thick / G

    S_eff = (5.0 / 6.0) * (h ** 2) / shear_comp
    return D_eff, S_eff, m_bar


def fgm_outer_modulus_mpa(material_mode, n_arr, e_wax_mpa=None, n_face_sublayers=8):
    v_out = (0.5 / n_face_sublayers) ** np.maximum(n_arr, 1e-6)
    v_out = np.where(n_arr <= 0.0, 1.0, v_out)
    if material_mode == "WAX":
        return (E_AL / 1e6) + (e_wax_mpa - (E_AL / 1e6)) * v_out
    return (E_AL / 1e6) + ((E_CER - E_AL) / 1e6) * v_out


def build_priors_and_features(df: pd.DataFrame, mode: str):
    a = df["a_mm"].values / 1000.0
    b = df["b_mm"].values / 1000.0
    h = df["h_mm"].values / 1000.0
    D_eff = df["D_eff_Nm"].values
    m_bar = df["m_bar_kg_m2"].values
    net_area = df["net_area_mm2"].values * 1e-6
    load_n = df["Load_N"].values if "Load_N" in df.columns else np.full(len(df), 500.0)

    if mode == "A":
        t_core = h * df["core_frac"].values
        t_face = 0.5 * (h - t_core)
        G_face = E_AL / (2.0 * (1.0 + NU_AL))
        G_core = (df["e_core_mpa"].values * 1e6) / (2.0 * (1.0 + NU_WAX))
        S_eff = (5.0 / 6.0) * (h ** 2) / ((2.0 * t_face / G_face) + (t_core / G_core))
        E_outer_mpa = np.full(len(df), E_AL / 1e6)
    elif mode == "B1":
        S_eff = df["S_eff_Nm"].values
        E_outer_mpa = fgm_outer_modulus_mpa("WAX", df["n_grad"].values, df["e_wax_mpa"].values)
    else:
        S_eff = df["S_eff_Nm"].values
        E_outer_mpa = fgm_outer_modulus_mpa("CER", df["n_grad"].values)

    L_eff = (a * b) / np.sqrt(a ** 2 + b ** 2)
    p = load_n / net_area
    w_prior_mm = (0.015 * (p * (L_eff ** 4) / D_eff) + 0.08 * (p * (L_eff ** 2) / S_eff)) * 1000.0
    f_prior_hz = 1.0 / np.sqrt((m_bar * (L_eff ** 4) / (9.0 * D_eff)) + (m_bar * (L_eff ** 2) / (2.0 * S_eff)))
    stress_prior_mpa = (0.30 * p * (L_eff ** 2) / (h ** 2)) / 1e6
    strain_prior = stress_prior_mpa / E_outer_mpa

    log_priors = np.column_stack([
        np.log(f_prior_hz), np.log(w_prior_mm),
        np.log(stress_prior_mpa), np.log(strain_prior),
    ])

    bc_oh = np.zeros((len(df), len(BC_LIST)), dtype=np.float32)
    for i, bc in enumerate(df["BC"].values):
        bc_oh[i, BC_LIST.index(bc)] = 1.0

    if mode == "A":
        X_ann = np.hstack([bc_oh, np.column_stack([
            df["a_mm"].values, df["b_mm"].values, df["h_mm"].values,
            df["core_frac"].values, df["d_hole_mm"].values, df["e_core_mpa"].values,
        ]).astype(np.float32)])
        X_pinn = np.hstack([bc_oh, np.column_stack([
            df["a_mm"].values / df["b_mm"].values, df["d_over_min_ab"].values,
            np.log(D_eff), np.log(S_eff), np.log(m_bar), np.log(df["e_core_mpa"].values),
            df["h_mm"].values / np.minimum(df["a_mm"].values, df["b_mm"].values),
            df["core_frac"].values,
        ]).astype(np.float32)])
    elif mode == "B1":
        X_ann = np.hstack([bc_oh, np.column_stack([
            df["a_mm"].values, df["b_mm"].values, df["h_mm"].values,
            df["core_frac"].values, np.log1p(df["n_grad"].values),
            df["d_hole_mm"].values, df["e_wax_mpa"].values,
        ]).astype(np.float32)])
        X_pinn = np.hstack([bc_oh, np.column_stack([
            df["a_mm"].values / df["b_mm"].values, df["d_over_min_ab"].values,
            np.log(D_eff), np.log(S_eff), np.log(m_bar), np.log(df["e_wax_mpa"].values),
            df["h_mm"].values / np.minimum(df["a_mm"].values, df["b_mm"].values),
            df["core_frac"].values, np.log1p(df["n_grad"].values),
        ]).astype(np.float32)])
    else:
        X_ann = np.hstack([bc_oh, np.column_stack([
            df["a_mm"].values, df["b_mm"].values, df["h_mm"].values,
            df["core_frac"].values, np.log1p(df["n_grad"].values), df["d_hole_mm"].values,
        ]).astype(np.float32)])
        X_pinn = np.hstack([bc_oh, np.column_stack([
            df["a_mm"].values / df["b_mm"].values, df["d_over_min_ab"].values,
            np.log(D_eff), np.log(S_eff), np.log(m_bar),
            df["h_mm"].values / np.minimum(df["a_mm"].values, df["b_mm"].values),
            df["core_frac"].values, np.log1p(df["n_grad"].values),
        ]).astype(np.float32)])

    return X_ann, X_pinn, log_priors, E_outer_mpa, p / m_bar, S_eff


def generate_collocation_df(mode: str, n_col: int = 320, seed_offset: int = 10):
    rng = np.random.default_rng(SEED + seed_offset)
    rows = []
    for _ in range(n_col):
        bc = str(rng.choice(BC_LIST))
        dr = float(rng.uniform(0.0, 0.50))
        if mode == "A":
            a_v, b_v, h_v = float(rng.uniform(80, 120)), float(rng.uniform(60, 120)), float(rng.uniform(3, 10))
            cf_v, ec_v = float(rng.uniform(0.40, 0.80)), float(rng.uniform(250, 1000))
            d_mm = dr * min(a_v, b_v)
            D_v, S_v, m_v = homo_section_integrals(h_v, cf_v, ec_v)
            rows.append({
                "BC": bc, "a_mm": a_v, "b_mm": b_v, "h_mm": h_v, "core_frac": cf_v,
                "d_hole_mm": d_mm, "d_over_min_ab": dr, "e_core_mpa": ec_v,
                "D_eff_Nm": D_v, "S_eff_Nm": S_v, "m_bar_kg_m2": m_v,
                "net_area_mm2": a_v * b_v - math.pi * (d_mm / 2.0) ** 2,
            })
        elif mode == "B1":
            cfg = str(rng.choice(list(CONFIG_CORE_FRAC.keys())))
            cf_v = CONFIG_CORE_FRAC[cfg]
            a_v, b_v, h_v = float(rng.uniform(80, 120)), float(rng.uniform(60, 120)), float(rng.uniform(3, 10))
            ew_v = float(rng.uniform(250, 1000))
            n_v = float(0.25 * (200.0 ** rng.uniform(0, 1)))
            d_mm = dr * min(a_v, b_v)
            D_v, S_v, m_v = fgm_section_integrals("WAX", h_v, cf_v, n_v, ew_v)
            rows.append({
                "BC": bc, "Config": cfg, "core_frac": cf_v, "n_grad": n_v,
                "a_mm": a_v, "b_mm": b_v, "h_mm": h_v, "d_hole_mm": d_mm,
                "d_over_min_ab": dr, "e_wax_mpa": ew_v, "Load_N": 500.0,
                "D_eff_Nm": D_v, "S_eff_Nm": S_v, "m_bar_kg_m2": m_v,
                "net_area_mm2": a_v * b_v - math.pi * (d_mm / 2.0) ** 2,
            })
        else:
            cfg = str(rng.choice(list(CONFIG_CORE_FRAC.keys())))
            cf_v = CONFIG_CORE_FRAC[cfg]
            a_v, b_v, h_v = float(rng.uniform(120, 200)), float(rng.uniform(100, 180)), float(rng.uniform(4, 12))
            n_v = float(0.25 * (400.0 ** rng.uniform(0, 1)))
            d_mm = dr * min(a_v, b_v)
            D_v, S_v, m_v = fgm_section_integrals("CER", h_v, cf_v, n_v)
            rows.append({
                "BC": bc, "Config": cfg, "core_frac": cf_v, "n_grad": n_v,
                "a_mm": a_v, "b_mm": b_v, "h_mm": h_v, "d_hole_mm": d_mm,
                "d_over_min_ab": dr, "Load_N": 1000.0,
                "D_eff_Nm": D_v, "S_eff_Nm": S_v, "m_bar_kg_m2": m_v,
                "net_area_mm2": a_v * b_v - math.pi * (d_mm / 2.0) ** 2,
            })
    return pd.DataFrame(rows)


def run_benchmark_for_model(mode: str, csv_path: str, title: str, color_scatter: str, ansys_sec_per_plate: float, save_bundle_path=None):
    df = pd.read_csv(csv_path)
    target_fz = 1000.0 if mode == "B2" else 500.0
    print(f"\n{'='*76}")
    print(f"=== {title} ({len(df)} FINE-24 REAL ANSYS PLATES) ===")
    print(f"{'='*76}")
    print(f"Missing values      : {int(df.isna().sum().sum())}")
    print(f"Reaction FZ min/max : {df['Reaction_FZ_N'].min():.2f} N to {df['Reaction_FZ_N'].max():.2f} N (Target: {target_fz:.2f} N)")
    print(f"Boundary Conditions : {df['BC'].value_counts().to_dict()}")

    X_ann, X_pinn, log_priors, _, _, _ = build_priors_and_features(df, mode)
    y_raw = df[TARGETS].values
    y_log = np.log(y_raw)
    bc_idx = np.array([BC_LIST.index(b) for b in df["BC"].values])

    idx_all = np.arange(len(df))
    test_n = max(60, int(round(0.20 * len(df))))
    idx_pool, idx_test = train_test_split(idx_all, test_size=test_n, random_state=SEED, stratify=bc_idx)

    col_df = generate_collocation_df(mode, n_col=320, seed_offset={"A": 11, "B1": 22, "B2": 33}[mode])
    _, X_pinn_col, lp_col, e_out_col, pm_col, _ = build_priors_and_features(col_df, mode)
    bc_col = np.array([BC_LIST.index(b) for b in col_df["BC"].values])

    print(f"\n--- Sparse-Data Benchmark ({test_n} Unseen Fine-24 Test Plates) ---")
    print(f"{'N_train':<8} | {'ANN Mean R2':<12} {'PINN Mean R2':<13} | {'ANN Mean MAPE':<14} {'PINN Mean MAPE':<14}")
    print("-" * 72)

    bench_rows = []
    full_ann_pred, full_pinn_pred, pinn_ms = None, None, 0.0
    saved_model, saved_scaler = None, None
    log_2pi2_mm = math.log((2.0 * math.pi) ** 2 / 1000.0)

    train_sizes = [30, 60, 120, len(idx_pool)]
    for n_tr in train_sizes:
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
        ann = PlainANN(X_ann.shape[1])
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

        # Train Mindlin-PINN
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
        leo_col = torch.tensor(np.log(e_out_col), dtype=torch.float32)

        torch.manual_seed(SEED)
        pinn = MindlinPINN(X_pinn.shape[1], n_bcs=len(BC_LIST))
        opt_p = torch.optim.AdamW(pinn.parameters(), lr=5e-3, weight_decay=2e-4)
        sch_p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p, T_max=1300)
        for _ in range(1300):
            opt_p.zero_grad()
            pred_tr = pinn(Xp_tr, lpp_tr)
            loss_data = torch.mean((pred_tr - yp_tr) ** 2)
            pred_c = pinn(Xp_col, lpp_col)
            loss_hooke = torch.mean((pred_c[:, 2] - (leo_col + pred_c[:, 3])) ** 2)
            ray_val = (2.0 * pred_c[:, 0] + pred_c[:, 1] + log_2pi2_mm) - lpm_col
            loss_ray = torch.mean((ray_val - pinn.log_k_bc[bcp_col]) ** 2)
            loss = loss_data + 0.15 * loss_hooke + 0.05 * loss_ray
            loss.backward()
            opt_p.step()
            sch_p.step()

        pinn.eval()
        t0 = time.perf_counter()
        with torch.no_grad():
            pred_pinn = np.exp(pinn(Xp_te, lpp_te).numpy())
        ms = (time.perf_counter() - t0) * 1000.0

        y_te = y_raw[idx_test]
        ar2 = float(np.mean([r2_score(y_te[:, k], pred_ann[:, k]) for k in range(4)]))
        pr2 = float(np.mean([r2_score(y_te[:, k], pred_pinn[:, k]) for k in range(4)]))
        am = float(np.mean([mean_absolute_percentage_error(y_te[:, k], pred_ann[:, k]) * 100 for k in range(4)]))
        pm = float(np.mean([mean_absolute_percentage_error(y_te[:, k], pred_pinn[:, k]) * 100 for k in range(4)]))
        print(f"{n_tr:<8d} | {ar2:<12.4f} {pr2:<13.4f} | {am:<13.2f}% {pm:<13.2f}%")
        bench_rows.append({
            "N_train": n_tr, "ANN_Mean_R2": round(ar2, 4), "PINN_Mean_R2": round(pr2, 4),
            "ANN_Mean_MAPE_pct": round(am, 2), "PINN_Mean_MAPE_pct": round(pm, 2),
        })
        if n_tr == len(idx_pool):
            full_ann_pred, full_pinn_pred, pinn_ms = pred_ann, pred_pinn, ms
            saved_model, saved_scaler = pinn, sx_p

    pd.DataFrame(bench_rows).to_csv(os.path.join(RESULTS_DIR, f"18_model{mode}_fine24_sparse.csv"), index=False)

    if save_bundle_path is not None:
        torch.save({
            "state_dict": saved_model.state_dict(),
            "in_dim": X_pinn.shape[1],
            "scaler_mean": saved_scaler.mean_,
            "scaler_scale": saved_scaler.scale_,
        }, save_bundle_path)
        print(f"Saved Fine-24 PINN bundle for optimization: {save_bundle_path}")

    print(f"\n--- Full-Dataset Per-Target Metrics ({len(idx_pool)} Train / {test_n} Unseen Test) ---")
    print(f"{'Output':<12} | {'ANN R2':<9} {'PINN R2':<9} | {'ANN MAPE':<10} {'PINN MAPE':<10}")
    print("-" * 60)
    y_te = y_raw[idx_test]
    detail_rows = []
    for k, name in enumerate(TARGETS):
        ar2 = r2_score(y_te[:, k], full_ann_pred[:, k])
        pr2 = r2_score(y_te[:, k], full_pinn_pred[:, k])
        am = mean_absolute_percentage_error(y_te[:, k], full_ann_pred[:, k]) * 100.0
        pm = mean_absolute_percentage_error(y_te[:, k], full_pinn_pred[:, k]) * 100.0
        print(f"{name:<12} | {ar2:<9.4f} {pr2:<9.4f} | {am:<9.2f}% {pm:<9.2f}%")
        detail_rows.append({
            "Model": f"Model_{mode}_Fine24", "Output": name,
            "ANN_R2": round(ar2, 4), "PINN_R2": round(pr2, 4),
            "ANN_MAPE_pct": round(am, 2), "PINN_MAPE_pct": round(pm, 2),
        })
    pd.DataFrame(detail_rows).to_csv(os.path.join(RESULTS_DIR, f"18_model{mode}_fine24_metrics.csv"), index=False)

    ansys_test_s = test_n * ansys_sec_per_plate
    speedup = ansys_test_s / max(pinn_ms / 1000.0, 1e-6)
    print(f"Speed Benchmark ({test_n} Fine-24 Plates): ANSYS ~ {ansys_test_s:.1f} s | PINN = {pinn_ms:.2f} ms -> {speedup:,.0f}x faster!")

    # Save Sparse-Data + Parity Plot
    bdf = pd.DataFrame(bench_rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    axes[0].plot(bdf["N_train"], bdf["ANN_Mean_MAPE_pct"], "o--", color="tab:orange", lw=2, label="Plain ANN")
    axes[0].plot(bdf["N_train"], bdf["PINN_Mean_MAPE_pct"], "s-", color="tab:green", lw=2, label="Mindlin-PINN")
    axes[0].set_xlabel("Number of Fine-24 ANSYS Training Plates")
    axes[0].set_ylabel("Mean Test MAPE (%) across 4 Outputs")
    axes[0].set_title(f"{title}: PINN vs Plain ANN")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].scatter(full_pinn_pred[:, 0], y_te[:, 0], s=25, alpha=0.8, color=color_scatter, label="PINN Unseen Test")
    lims = [y_te[:, 0].min() * 0.9, y_te[:, 0].max() * 1.05]
    axes[1].plot(lims, lims, "k--", lw=1)
    axes[1].set_xlabel("PINN Predicted $f_1$ (Hz)")
    axes[1].set_ylabel("Actual Fine-24 ANSYS $f_1$ (Hz)")
    axes[1].set_title(f"{title} $f_1$ Parity ($R^2$ = {detail_rows[0]['PINN_R2']:.4f})")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    out_plot = os.path.join(RESULTS_DIR, f"18_model{mode}_fine24_pinn_vs_ann.png")
    plt.savefig(out_plot, dpi=200)
    plt.close()

    return df, bench_rows, detail_rows, speedup


# =============================================================================
# 2D FINE-24 MINDLIN-PDE PINN (STATIC + OPTIONAL FREE-VIBRATION EIGENVALUE)
# =============================================================================
def run_2d_pde_fine24(df: pd.DataFrame, nodal_dir: str, mode: str, run_eigen: bool = False):
    files = sorted(glob.glob(os.path.join(nodal_dir, "*SSSS*.csv")))
    if not files:
        files = sorted(glob.glob(os.path.join(nodal_dir, "*.csv")))
    if not files:
        print(f"No Fine-24 nodal file found in {nodal_dir}; skipping 2D PDE.")
        return

    nodal_path = files[0]
    fname = os.path.basename(nodal_path)
    bc_name = next((b for b in BC_LIST if b in fname), "SSSS")
    ndf = pd.read_csv(nodal_path)

    a_mm = float(ndf["x_mm"].max())
    b_mm = float(ndf["y_mm"].max())
    w_peak_nodal = float(np.abs(ndf["w_static_mm"].values).max())

    sub = df[df["BC"] == bc_name].copy()
    sub["dist"] = (sub["a_mm"] - a_mm).abs() + (sub["b_mm"] - b_mm).abs() + 100.0 * (sub["w_max_mm"] - w_peak_nodal).abs()
    meta = sub.sort_values("dist").iloc[0]

    a, b = meta["a_mm"] / 1000.0, meta["b_mm"] / 1000.0
    r_hole = (meta["d_hole_mm"] / 1000.0) / 2.0
    D_eff = float(meta["D_eff_Nm"])
    m_bar = float(meta["m_bar_kg_m2"])
    if mode == "A":
        _, S_eff, _ = homo_section_integrals(meta["h_mm"], meta["core_frac"], meta["e_core_mpa"])
    else:
        S_eff = float(meta["S_eff_Nm"])
    p = 500.0 / (meta["net_area_mm2"] * 1e-6)
    f1_true = float(meta["f1_Hz"])

    print(f"\n--- 2D FINE-24 MINDLIN-PDE PINN (Model {mode}: {fname}) ---")
    print(f"Plate: {meta['a_mm']}x{meta['b_mm']}x{meta['h_mm']} mm | D={meta['d_hole_mm']} mm | D_eff={D_eff:.1f} N*m | S_eff={S_eff/1e5:.2f}e5 N/m")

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

    # 1. Static Mindlin PDE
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
    r2_s = r2_score(w_true_mm, w_pred_mm)
    rmse_s = float(np.sqrt(np.mean((w_true_mm - w_pred_mm) ** 2)))
    shear_pct = 100.0 * ws_mm.max() / max(w_pred_mm.max(), 1e-9)
    print(f"[Static PDE] 15% Nodes ({len(obs_idx)}/{n_nodes}) -> Full-Field R^2 = {r2_s:.4f} | RMSE = {rmse_s:.5f} mm | Core-Shear Share = {shear_pct:.1f}% ({time.time()-t0:.1f}s)")

    x_mm, y_mm = ndf["x_mm"].values, ndf["y_mm"].values
    if not run_eigen:
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
        c0 = axes[0].tricontourf(x_mm, y_mm, w_true_mm, levels=22, cmap="viridis")
        axes[0].set_title("ANSYS Fine-24 Static Deflection (mm)")
        plt.colorbar(c0, ax=axes[0])
        c1 = axes[1].tricontourf(x_mm, y_mm, w_pred_mm, levels=22, cmap="viridis")
        axes[1].set_title(f"2D Mindlin-PDE PINN ($R^2$={r2_s:.4f}, Shear={shear_pct:.1f}%)")
        plt.colorbar(c1, ax=axes[1])
        for ax in axes:
            ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)"); ax.set_aspect("equal")
        plt.suptitle(f"Model {mode} Fine-24 2D Mindlin-PDE Reconstruction ({bc_name})", fontweight="bold")
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_DIR, f"18_model{mode}_fine24_2D_pinn.png"), dpi=200)
        plt.close()
        return

    # 2. Free-Vibration Eigenvalue PDE (Trainable f1)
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

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.2))
    c0 = axes[0, 0].tricontourf(x_mm, y_mm, w_true_mm, levels=22, cmap="viridis")
    axes[0, 0].set_title("ANSYS Fine-24 Static Deflection (mm)"); plt.colorbar(c0, ax=axes[0, 0])
    c1 = axes[0, 1].tricontourf(x_mm, y_mm, w_pred_mm, levels=22, cmap="viridis")
    axes[0, 1].set_title(f"Graded Mindlin-PDE PINN ($R^2$={r2_s:.4f})"); plt.colorbar(c1, ax=axes[0, 1])
    c2 = axes[1, 0].tricontourf(x_mm, y_mm, phi_true, levels=22, cmap="plasma")
    axes[1, 0].set_title(f"ANSYS Fine-24 Mode-1 ($f_1$={f1_true:.1f} Hz)"); plt.colorbar(c2, ax=axes[1, 0])
    c3 = axes[1, 1].tricontourf(x_mm, y_mm, phi_pred, levels=22, cmap="plasma")
    axes[1, 1].set_title(f"Eigenvalue PINN ($f_1$={f1_disc:.1f} Hz, Err={f1_err:+.2f}%)"); plt.colorbar(c3, ax=axes[1, 1])
    for ax in axes.ravel():
        ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)"); ax.set_aspect("equal")
    plt.suptitle(f"Model B1 Fine-24 2D Static + Eigenvalue PINN ({bc_name}, Config {meta['Config']}, n={meta['n_grad']})", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "18_modelB1_fine24_2D_static_and_eigen.png"), dpi=200)
    plt.close()


# =============================================================================
# CROSS-MATERIAL FINE-24 COMPARISON PLOT
# =============================================================================
def plot_fine24_cross_material():
    bdf = pd.read_csv(BASE_CSV)
    df_a = bdf[bdf["Model"] == "ModelA_Homo_Wax"].set_index("BC").loc[BC_LIST]
    df_b1 = bdf[bdf["Model"] == "ModelB1_Graded_Wax"].set_index("BC").loc[BC_LIST]
    df_b2 = bdf[bdf["Model"] == "ModelB2_Graded_Alumina"].set_index("BC").loc[BC_LIST]

    x = np.arange(len(BC_LIST))
    w = 0.26
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    axes[0].bar(x - w, df_a["f1_Hz"], width=w, label="Model A: Homo Al/Wax", color="#4c78a8")
    axes[0].bar(x, df_b1["f1_Hz"], width=w, label="Model B1: Graded Al/Wax", color="#54a24b")
    axes[0].bar(x + w, df_b2["f1_Hz"], width=w, label="Model B2: Graded Al/Al2O3", color="#e45756")
    axes[0].set_xticks(x); axes[0].set_xticklabels(BC_LIST)
    axes[0].set_ylabel("Fundamental Frequency $f_1$ (Hz)")
    axes[0].set_title("Free-Vibration Frequency")
    axes[0].legend(fontsize=8); axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(x - w, df_a["w_max_mm"], width=w, label="Model A", color="#4c78a8")
    axes[1].bar(x, df_b1["w_max_mm"], width=w, label="Model B1", color="#54a24b")
    axes[1].bar(x + w, df_b2["w_max_mm"], width=w, label="Model B2", color="#e45756")
    axes[1].set_yscale("log")
    axes[1].set_xticks(x); axes[1].set_xticklabels(BC_LIST)
    axes[1].set_ylabel("Max Static Deflection $w_{max}$ (mm, log)")
    axes[1].set_title("Static Deflection (500 N)")
    axes[1].grid(axis="y", alpha=0.3)

    axes[2].bar(x - w, df_a["Stress_MPa"], width=w, label="Model A", color="#4c78a8")
    axes[2].bar(x, df_b1["Stress_MPa"], width=w, label="Model B1", color="#54a24b")
    axes[2].bar(x + w, df_b2["Stress_MPa"], width=w, label="Model B2", color="#e45756")
    axes[2].set_yscale("log")
    axes[2].set_xticks(x); axes[2].set_xticklabels(BC_LIST)
    axes[2].set_ylabel("Peak von Mises Stress (MPa, log)")
    axes[2].set_title("Hole-Rim Peak Stress (Fine-24)")
    axes[2].grid(axis="y", alpha=0.3)

    plt.suptitle("Unified Fine-24 Cross-Material Comparison (100×100×5 mm, Core=60%, D=20 mm, n=2.0, 500 N)", fontweight="bold")
    plt.tight_layout()
    out_img = os.path.join(RESULTS_DIR, "18_fine24_cross_material_comparison.png")
    plt.savefig(out_img, dpi=200)
    plt.close()
    print(f"\nUnified Fine-24 cross-material chart saved to: {out_img}")


# =============================================================================
# FINE-24 PINN MULTI-OBJECTIVE OPTIMIZATION + LIVE FINE-24 ANSYS VERIFICATION
# =============================================================================
def verify_optimal_fine24_ansys(candidates: list):
    print("\nLaunching ANSYS (-smp -m 512 -db 256) to verify top 4 PINN-optimal designs live on Fine-24...")
    mapdl = launch_mapdl(
        run_location=ANSYS_TEMP,
        nproc=2,
        additional_switches="-smp -m 512 -db 256",
        start_timeout=90,
        override=True,
        cleanup_on_exit=True,
    )
    verified = []
    try:
        for cand in candidates:
            a, b, h = cand["a_mm"] / 1000.0, cand["b_mm"] / 1000.0, cand["h_mm"] / 1000.0
            cf, n_g = cand["core_frac"], cand["n_grad"]
            r_hole = (cand["d_hole_mm"] / 1000.0) / 2.0
            e_wax_pa = cand["e_wax_mpa"] * 1e6
            t_core = h * cf
            t1, t2, t3, t4 = -h / 2.0, -t_core / 2.0, t_core / 2.0, h / 2.0

            mapdl.clear()
            mapdl.prep7()
            mapdl.et(1, "SHELL281")

            z_bounds = []
            if t2 > t1:
                z_bounds.extend(np.linspace(t1, t2, 9)[:-1])
            if t3 > t2:
                z_bounds.extend(np.linspace(t2, t3, 3)[:-1])
            if t4 > t3:
                z_bounds.extend(np.linspace(t3, t4, 9))
            else:
                z_bounds.append(t4)

            mapdl.sectype(1, "SHELL", "", "OPT_WAX_F24")
            for idx in range(len(z_bounds) - 1):
                zb, zt = z_bounds[idx], z_bounds[idx + 1]
                thick, z_mid = zt - zb, 0.5 * (zb + zt)
                if n_g <= 0.0:
                    v = 1.0
                elif z_mid < t2 and (t2 > t1):
                    v = ((z_mid - t1) / (t2 - t1)) ** n_g
                elif z_mid <= t3:
                    v = 1.0
                else:
                    v = ((t4 - z_mid) / (t4 - t3)) ** n_g
                mapdl.mp("EX", idx + 1, E_AL + (e_wax_pa - E_AL) * v)
                mapdl.mp("PRXY", idx + 1, NU_AL + (NU_WAX - NU_AL) * v)
                mapdl.mp("DENS", idx + 1, RHO_AL + (RHO_WAX - RHO_AL) * v)
                mapdl.secdata(thick, idx + 1, 0.0, 3)
            mapdl.secoffset("MID")

            mapdl.rectng(0.0, a, 0.0, b)
            mapdl.cyl4(a / 2.0, b / 2.0, r_hole)
            mapdl.asba(1, 2)
            # Exact Fine-24 hole-rim seeding (48 quadratic elements around cut-out)
            mapdl.lsel("S", "LOC", "X", a / 2.0 - r_hole - 1e-4, a / 2.0 + r_hole + 1e-4)
            mapdl.lsel("R", "LOC", "Y", b / 2.0 - r_hole - 1e-4, b / 2.0 + r_hole + 1e-4)
            mapdl.lesize("ALL", "", "", 12)
            mapdl.lsel("ALL")
            mapdl.esize(min(a, b) / 24.0)
            mapdl.mshape(0, "2D")
            mapdl.mshkey(0)
            mapdl.amesh("ALL")

            bc = cand["BC"]
            edges = {"x0": ("X", 0.0), "y0": ("Y", 0.0), "xa": ("X", a), "yb": ("Y", b)}
            bc_map = {"SSSS": ("S", "S", "S", "S"), "CCCC": ("C", "C", "C", "C")}
            for ek, cond in zip(["x0", "y0", "xa", "yb"], bc_map[bc]):
                ax, co = edges[ek]
                mapdl.nsel("S", "LOC", ax, co - 1e-6, co + 1e-6)
                if cond == "C":
                    mapdl.d("ALL", "ALL", 0.0)
                else:
                    if ax == "X":
                        mapdl.d("ALL", "UY", 0.0); mapdl.d("ALL", "UZ", 0.0); mapdl.d("ALL", "ROTX", 0.0)
                    else:
                        mapdl.d("ALL", "UX", 0.0); mapdl.d("ALL", "UZ", 0.0); mapdl.d("ALL", "ROTY", 0.0)
            mapdl.nsel("ALL")
            mapdl.finish()

            # Modal
            mapdl.slashsolu(); mapdl.antype("MODAL"); mapdl.modopt("LANB", 2, 1.0); mapdl.mxpand(2); mapdl.solve(); mapdl.finish()
            mapdl.post1()
            f1_true = mapdl.get("f1", "MODE", 1, "FREQ")
            mapdl.finish()

            # Static (500 N)
            net_area = (a * b) - (math.pi * r_hole ** 2)
            mapdl.slashsolu(); mapdl.antype("STATIC"); mapdl.sfa("ALL", "", "PRES", 500.0 / net_area); mapdl.solve(); mapdl.finish()
            mapdl.post1(); mapdl.set(1, 1)
            mapdl.nsort("U", "Z", 0, 1)
            w_true = abs(mapdl.get("wmax", "SORT", "", "MAX")) * 1000.0
            mapdl.shell("TOP"); mapdl.nsort("S", "EQV")
            s_top = mapdl.get("stop", "SORT", "", "MAX") / 1e6
            mapdl.shell("BOT"); mapdl.nsort("S", "EQV")
            s_bot = mapdl.get("sbot", "SORT", "", "MAX") / 1e6
            s_true = max(s_top, s_bot)

            row = dict(cand)
            row["ANSYS_f1_Hz"] = round(f1_true, 2)
            row["f1_Err_pct"] = round(100.0 * (cand["PINN_f1_Hz"] - f1_true) / f1_true, 2)
            row["ANSYS_w_mm"] = round(w_true, 5)
            row["w_Err_pct"] = round(100.0 * (cand["PINN_w_mm"] - w_true) / w_true, 2)
            row["ANSYS_Stress_MPa"] = round(s_true, 2)
            row["Stress_Err_pct"] = round(100.0 * (cand["PINN_Stress_MPa"] - s_true) / s_true, 2)
            verified.append(row)
    finally:
        mapdl.exit()
    return verified


def run_fine24_optimization():
    print(f"\n{'='*76}")
    print("=== FINE-24 PINN MULTI-OBJECTIVE OPTIMIZATION (5,000 GRADED Al/PE-WAX DESIGNS) ===")
    print(f"{'='*76}")
    bundle = torch.load(B1_BUNDLE, weights_only=False)
    model = MindlinPINN(in_dim=bundle["in_dim"], n_bcs=len(BC_LIST))
    model.load_state_dict(bundle["state_dict"])
    model.eval()
    mean_, scale_ = bundle["scaler_mean"], bundle["scaler_scale"]

    rng = np.random.default_rng(SEED + 99)
    n_cand = 5000
    bcs = rng.choice(["SSSS", "CCCC"], size=n_cand)
    cfgs = rng.choice(list(CONFIG_CORE_FRAC.keys()), size=n_cand)
    hs = np.round(rng.uniform(4.0, 9.0, size=n_cand), 2)
    ns = np.round(0.30 * (100.0 ** rng.uniform(0, 1, size=n_cand)), 2)

    a_mm, b_mm, d_mm, e_wax_mpa = 100.0, 100.0, 20.0, 500.0
    a_m, b_m = a_mm / 1000.0, b_mm / 1000.0
    net_area_m2 = (a_m * b_m) - math.pi * ((d_mm / 2000.0) ** 2)
    p_pa = 500.0 / net_area_m2
    L_eff = (a_m * b_m) / math.sqrt(a_m ** 2 + b_m ** 2)

    t0 = time.perf_counter()
    X_list, lp_list, mass_g_list, cf_list = [], [], [], []
    for i in range(n_cand):
        cf = CONFIG_CORE_FRAC[cfgs[i]]
        D_v, S_v, m_v = fgm_section_integrals("WAX", hs[i], cf, ns[i], e_wax_mpa)
        h_m = hs[i] / 1000.0
        v_out = (0.5 / 8.0) ** ns[i]
        e_out = (E_AL / 1e6) + (e_wax_mpa - (E_AL / 1e6)) * v_out

        w_pr = (0.015 * (p_pa * (L_eff ** 4) / D_v) + 0.08 * (p_pa * (L_eff ** 2) / S_v)) * 1000.0
        f_pr = 1.0 / math.sqrt((m_v * (L_eff ** 4) / (9.0 * D_v)) + (m_v * (L_eff ** 2) / (2.0 * S_v)))
        s_pr = (0.30 * p_pa * (L_eff ** 2) / (h_m ** 2)) / 1e6
        ep_pr = s_pr / e_out
        lp_list.append([math.log(f_pr), math.log(w_pr), math.log(s_pr), math.log(ep_pr)])

        bc_oh = [0.0] * 6
        bc_oh[BC_LIST.index(bcs[i])] = 1.0
        X_list.append(bc_oh + [
            a_mm / b_mm, d_mm / min(a_mm, b_mm),
            math.log(D_v), math.log(S_v), math.log(m_v), math.log(e_wax_mpa),
            hs[i] / min(a_mm, b_mm), cf, math.log1p(ns[i]),
        ])
        mass_g_list.append(m_v * net_area_m2 * 1000.0)
        cf_list.append(cf)

    X_arr = (np.array(X_list, dtype=np.float32) - mean_) / scale_
    lp_arr = np.array(lp_list, dtype=np.float32)

    with torch.no_grad():
        preds = np.exp(model(torch.tensor(X_arr, dtype=torch.float32), torch.tensor(lp_arr, dtype=torch.float32)).numpy())
    opt_sec = time.perf_counter() - t0

    opt_df = pd.DataFrame({
        "BC": bcs, "Config": cfgs, "core_frac": cf_list, "h_mm": hs, "n_grad": ns,
        "a_mm": a_mm, "b_mm": b_mm, "d_hole_mm": d_mm, "e_wax_mpa": e_wax_mpa,
        "Mass_g": np.round(mass_g_list, 2),
        "PINN_f1_Hz": np.round(preds[:, 0], 2),
        "PINN_w_mm": np.round(preds[:, 1], 5),
        "PINN_Stress_MPa": np.round(preds[:, 2], 2),
    })
    opt_df["Spec_Freq_Hz_per_g"] = np.round(opt_df["PINN_f1_Hz"] / opt_df["Mass_g"], 2)

    print(f"Screened {n_cand:,} designs in {opt_sec:.2f} s (equivalent Fine-24 ANSYS sweep ~ 6.5 hours!)")
    feas = opt_df[(opt_df["PINN_w_mm"] <= 0.06) & (opt_df["PINN_Stress_MPa"] <= 20.0) & (opt_df["PINN_f1_Hz"] >= 2200.0)].copy()
    print(f"Feasible designs (w <= 0.06 mm, Stress <= 20 MPa, f1 >= 2200 Hz): {len(feas)} / {n_cand}")

    ssss_f = feas[feas["BC"] == "SSSS"]
    cccc_f = feas[feas["BC"] == "CCCC"]
    picks = [
        ("1. Lightest Valid (SSSS)", ssss_f.sort_values("Mass_g").iloc[0].to_dict()),
        ("2. Best Freq/Mass (SSSS)", ssss_f.sort_values("Spec_Freq_Hz_per_g", ascending=False).iloc[0].to_dict()),
        ("3. Lightest Valid (CCCC)", cccc_f.sort_values("Mass_g").iloc[0].to_dict()),
        ("4. Max Stiffness (CCCC)", cccc_f.sort_values("PINN_f1_Hz", ascending=False).iloc[0].to_dict()),
    ]
    top_cands = []
    for label, d in picks:
        d["Objective"] = label
        top_cands.append(d)

    # Pareto Front Plot (SSSS)
    s_all = opt_df[opt_df["BC"] == "SSSS"]
    s_sorted = ssss_f.sort_values("Mass_g")
    pareto_rows, max_f = [], -1.0
    for _, r in s_sorted.iterrows():
        if r["PINN_f1_Hz"] > max_f:
            pareto_rows.append(r)
            max_f = r["PINN_f1_Hz"]
    pareto_df = pd.DataFrame(pareto_rows)

    plt.figure(figsize=(7.6, 4.8))
    plt.scatter(s_all["Mass_g"], s_all["PINN_f1_Hz"], s=8, alpha=0.22, color="grey", label="All 2,500 SSSS Candidates")
    plt.scatter(ssss_f["Mass_g"], ssss_f["PINN_f1_Hz"], s=14, alpha=0.55, color="#4c78a8", label="Feasible ($w\\leq 0.06$ mm, $\\sigma\\leq 20$ MPa)")
    plt.plot(pareto_df["Mass_g"], pareto_df["PINN_f1_Hz"], "r-o", lw=2, ms=4, label="Fine-24 PINN Pareto Front")
    plt.scatter([top_cands[0]["Mass_g"], top_cands[1]["Mass_g"]],
                [top_cands[0]["PINN_f1_Hz"], top_cands[1]["PINN_f1_Hz"]],
                c="gold", edgecolors="black", s=130, marker="*", zorder=5, label="Selected Optimal (Fine-24 ANSYS Verified)")
    plt.xlabel("Plate Mass (g)")
    plt.ylabel("PINN Predicted Fundamental Frequency $f_1$ (Hz)")
    plt.title("Fine-24 PINN Multi-Objective Optimization: Graded Al/PE-Wax (SSSS)")
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "18_fine24_pareto_optimization.png"), dpi=200)
    plt.close()

    verified = verify_optimal_fine24_ansys(top_cands)
    vdf = pd.DataFrame(verified)
    out_opt_csv = os.path.join(RESULTS_DIR, "18_fine24_pinn_optimization_verified.csv")
    vdf.to_csv(out_opt_csv, index=False)

    print("\n=== LIVE FINE-24 ANSYS VERIFICATION OF TOP 4 PINN-OPTIMAL DESIGNS ===")
    print(f"{'Objective':<25} {'Cfg':<4} {'h(mm)':<6} {'n':<6} {'Mass(g)':<8} | {'PINN f1':<8} {'ANSYS f1':<9} {'Err':<7} | {'PINN w':<7} {'ANSYS w':<7} | {'PINN s':<6} {'ANSYS s':<7}")
    print("-" * 124)
    for r in verified:
        print(
            f"{r['Objective']:<25} {r['Config']:<4} {r['h_mm']:<6.2f} {r['n_grad']:<6.2f} {r['Mass_g']:<8.2f} | "
            f"{r['PINN_f1_Hz']:<8.1f} {r['ANSYS_f1_Hz']:<9.1f} {r['f1_Err_pct']:+6.2f}% | "
            f"{r['PINN_w_mm']:<7.4f} {r['ANSYS_w_mm']:<7.4f} | "
            f"{r['PINN_Stress_MPa']:<6.2f} {r['ANSYS_Stress_MPa']:<7.2f}"
        )
    print(f"\nVerified Fine-24 optimization CSV saved to: {out_opt_csv}")


if __name__ == "__main__":
    # 1. Run all 3 Fine-24 PINN vs ANN benchmarks (approx. solve times per plate: A~2.54s, B1~4.5s, B2~4.8s)
    df_a, _, det_a, _ = run_benchmark_for_model("A", A_CSV, "Model A Fine-24 (Homo Al/PE-Wax)", "tab:blue", 2.54)
    df_b1, _, det_b1, _ = run_benchmark_for_model("B1", B1_CSV, "Model B1 Fine-24 (Graded Al/PE-Wax)", "tab:green", 4.87, save_bundle_path=B1_BUNDLE)
    df_b2, _, det_b2, _ = run_benchmark_for_model("B2", B2_CSV, "Model B2 Fine-24 (Graded Al/Al2O3)", "tab:purple", 8.66)

    # Save master consolidated metrics table
    master_csv = os.path.join(RESULTS_DIR, "18_fine24_master_summary.csv")
    pd.DataFrame(det_a + det_b1 + det_b2).to_csv(master_csv, index=False)
    print(f"\nMaster Fine-24 metrics summary saved to: {master_csv}")

    # 2. Run 2D Fine-24 Mindlin-PDE PINNs
    run_2d_pde_fine24(df_a, A_NODAL_DIR, mode="A", run_eigen=False)
    run_2d_pde_fine24(df_b1, B1_NODAL_DIR, mode="B1", run_eigen=True)

    # 3. Cross-material Fine-24 comparison plot
    plot_fine24_cross_material()

    # 4. Fine-24 Multi-objective optimization + live Fine-24 ANSYS re-verification
    run_fine24_optimization()
    print("\nALL UNIFIED FINE-24 SYMMETRIC RESULTS COMPLETE! Ready for Asymmetric Model C.")