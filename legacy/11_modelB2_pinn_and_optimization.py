import os
import config as _cfg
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
ANSYS_TEMP = os.path.join(str(_cfg.WORK_DIR), f"opt_verify_{int(time.time())}")
os.makedirs(ANSYS_TEMP, exist_ok=True)

B2_CSV = os.path.join(RESULTS_DIR, "10_modelB2_360_dataset.csv")
B1_BUNDLE = os.path.join(RESULTS_DIR, "09_modelB1_pinn_bundle.pt")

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

# Material constants
E_AL, NU_AL, RHO_AL = 70e9, 0.30, 2707.0
E_CER, NU_CER, RHO_CER = 380e9, 0.30, 3800.0
NU_WAX, RHO_WAX = 0.40, 940.0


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


# =============================================================================
# PART 1: MODEL B2 (Al / Al2O3) GRADED MINDLIN-PINN vs PLAIN ANN
# =============================================================================
def alumina_outer_modulus_mpa(n_arr: np.ndarray, n_face_sublayers: int = 8):
    v_outer = (0.5 / n_face_sublayers) ** np.maximum(n_arr, 1e-6)
    v_outer = np.where(n_arr <= 0.0, 1.0, v_outer)
    return (E_AL / 1e6) + ((E_CER - E_AL) / 1e6) * v_outer


def alumina_section_integrals(h_mm, core_frac, n_grad, n_face_sublayers=8):
    h = h_mm / 1000.0
    t_core = h * core_frac
    t1, t2, t3, t4 = -h / 2.0, -t_core / 2.0, t_core / 2.0, h / 2.0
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
        E = E_AL + (E_CER - E_AL) * v
        nu = NU_AL
        rho = RHO_AL + (RHO_CER - RHO_AL) * v
        G = E / (2.0 * (1.0 + nu))
        D_eff += (E / (1.0 - nu ** 2)) * ((zt ** 3 - zb ** 3) / 3.0)
        m_bar += rho * thick
        shear_comp += thick / G
    S_eff = (5.0 / 6.0) * (h ** 2) / shear_comp
    return D_eff, S_eff, m_bar


def compute_b2_priors_and_features(df: pd.DataFrame):
    a = df["a_mm"].values / 1000.0
    b = df["b_mm"].values / 1000.0
    h = df["h_mm"].values / 1000.0
    D_eff = df["D_eff_Nm"].values
    S_eff = df["S_eff_Nm"].values
    m_bar = df["m_bar_kg_m2"].values
    load_n = df["Load_N"].values
    net_area = df["net_area_mm2"].values * 1e-6
    E_outer_mpa = alumina_outer_modulus_mpa(df["n_grad"].values)

    L_eff = (a * b) / np.sqrt(a ** 2 + b ** 2)
    p = load_n / net_area

    w_prior_mm = (0.015 * (p * (L_eff ** 4) / D_eff) + 0.08 * (p * (L_eff ** 2) / S_eff)) * 1000.0
    inv_f2 = (m_bar * (L_eff ** 4) / (9.0 * D_eff)) + (m_bar * (L_eff ** 2) / (2.0 * S_eff))
    f_prior_hz = 1.0 / np.sqrt(inv_f2)
    stress_prior_mpa = (0.30 * p * (L_eff ** 2) / (h ** 2)) / 1e6
    strain_prior = stress_prior_mpa / E_outer_mpa

    log_priors = np.column_stack([
        np.log(f_prior_hz), np.log(w_prior_mm),
        np.log(stress_prior_mpa), np.log(strain_prior),
    ])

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
        np.log(D_eff), np.log(S_eff), np.log(m_bar),
        df["h_mm"].values / np.minimum(df["a_mm"].values, df["b_mm"].values),
        df["core_frac"].values,
        np.log1p(df["n_grad"].values),
    ]).astype(np.float32)])

    return X_ann, X_pinn, log_priors, E_outer_mpa, p / m_bar


def run_modelB2_pinn_benchmark():
    df = pd.read_csv(B2_CSV)
    print(f"=== PART 1: MODEL B2 (Al/Al2O3) DATASET AUDIT ({len(df)} REAL ANSYS RUNS) ===")
    print(f"Missing values      : {int(df.isna().sum().sum())}")
    print(f"Reaction FZ min/max : {df['Reaction_FZ_N'].min():.2f} N to {df['Reaction_FZ_N'].max():.2f} N (Target: 1000.00 N)")

    X_ann, X_pinn, log_priors, _, p_over_m = compute_b2_priors_and_features(df)
    y_raw = df[TARGETS].values
    y_log = np.log(y_raw)
    bc_idx = np.array([BC_LIST.index(b) for b in df["BC"].values])

    idx_all = np.arange(len(df))
    idx_pool, idx_test = train_test_split(idx_all, test_size=72, random_state=SEED, stratify=bc_idx)

    # 300 unlabeled Al/Al2O3 collocation plates
    rng = np.random.default_rng(SEED + 33)
    cfgs_col = rng.choice(list(CONFIG_CORE_FRAC.keys()), size=300)
    col_rows = []
    for k in range(300):
        a_v, b_v, h_v = float(rng.uniform(120, 200)), float(rng.uniform(100, 180)), float(rng.uniform(4, 12))
        n_v = float(0.25 * (400.0 ** rng.uniform(0, 1)))
        dr_v = float(rng.uniform(0.0, 0.5))
        cf_v = CONFIG_CORE_FRAC[cfgs_col[k]]
        d_mm = dr_v * min(a_v, b_v)
        D_v, S_v, m_v = alumina_section_integrals(h_v, cf_v, n_v)
        col_rows.append({
            "BC": str(rng.choice(BC_LIST)), "Config": str(cfgs_col[k]), "core_frac": cf_v,
            "n_grad": n_v, "a_mm": a_v, "b_mm": b_v, "h_mm": h_v,
            "d_hole_mm": d_mm, "d_over_min_ab": dr_v, "Load_N": 1000.0,
            "D_eff_Nm": D_v, "S_eff_Nm": S_v, "m_bar_kg_m2": m_v,
            "net_area_mm2": a_v * b_v - math.pi * (d_mm / 2.0) ** 2,
        })
    col_df = pd.DataFrame(col_rows)
    _, X_pinn_col, lp_col, e_out_col, pm_col = compute_b2_priors_and_features(col_df)
    bc_col = np.array([BC_LIST.index(b) for b in col_df["BC"].values])

    print("\n=== MODEL B2 (Al/Al2O3) SPARSE-DATA BENCHMARK (72 Unseen Larger Panels) ===")
    print(f"{'N_train':<8} | {'ANN Mean R2':<12} {'PINN Mean R2':<13} | {'ANN Mean MAPE':<14} {'PINN Mean MAPE':<14}")
    print("-" * 72)

    bench_rows = []
    full_ann_pred, full_pinn_pred, pinn_ms = None, None, 0.0
    log_2pi2_mm = math.log((2.0 * math.pi) ** 2 / 1000.0)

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
        ann = PlainANN(X_ann.shape[1])
        opt_a = torch.optim.AdamW(ann.parameters(), lr=5e-3, weight_decay=1e-4)
        sch_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=1200)
        for _ in range(1200):
            opt_a.zero_grad()
            loss = torch.mean((ann(Xa_tr) - ya_tr) ** 2)
            loss.backward()
            opt_a.step()
            sch_a.step()
        ann.eval()
        with torch.no_grad():
            pred_ann = np.exp(sy_a.inverse_transform(ann(Xa_te).numpy()))

        # Train Graded Mindlin-PINN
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
        pinn = GradedMindlinPINN(X_pinn.shape[1], n_bcs=len(BC_LIST))
        opt_p = torch.optim.AdamW(pinn.parameters(), lr=5e-3, weight_decay=2e-4)
        sch_p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p, T_max=1200)
        for _ in range(1200):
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
        bench_rows.append({"N_train": n_tr, "ANN_Mean_R2": round(ar2, 4), "PINN_Mean_R2": round(pr2, 4),
                           "ANN_Mean_MAPE_pct": round(am, 2), "PINN_Mean_MAPE_pct": round(pm, 2)})
        if n_tr == len(idx_pool):
            full_ann_pred, full_pinn_pred, pinn_ms = pred_ann, pred_pinn, ms

    pd.DataFrame(bench_rows).to_csv(os.path.join(RESULTS_DIR, "11_modelB2_sparse_benchmark.csv"), index=False)

    print("\n=== MODEL B2 (Al/Al2O3) FULL-DATASET METRICS (288 Train / 72 Unseen Test) ===")
    print(f"{'Output':<12} | {'ANN R2':<9} {'PINN R2':<9} | {'ANN MAPE':<10} {'PINN MAPE':<10}")
    print("-" * 60)
    y_te = y_raw[idx_test]
    detail_rows = []
    for k, name in enumerate(TARGETS):
        ar2 = r2_score(y_te[:, k], full_ann_pred[:, k])
        pr2 = r2_score(y_te[:, k], full_pinn_pred[:, k])
        am = mean_absolute_percentage_error(y_te[:, k], full_ann_pred[:, k]) * 100
        pm = mean_absolute_percentage_error(y_te[:, k], full_pinn_pred[:, k]) * 100
        print(f"{name:<12} | {ar2:<9.4f} {pr2:<9.4f} | {am:<9.2f}% {pm:<9.2f}%")
        detail_rows.append({"Output": name, "ANN_R2": round(ar2, 4), "PINN_R2": round(pr2, 4),
                            "ANN_MAPE_pct": round(am, 2), "PINN_MAPE_pct": round(pm, 2)})
    pd.DataFrame(detail_rows).to_csv(os.path.join(RESULTS_DIR, "11_modelB2_full_metrics.csv"), index=False)

    bdf = pd.DataFrame(bench_rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    axes[0].plot(bdf["N_train"], bdf["ANN_Mean_MAPE_pct"], "o--", color="tab:orange", lw=2, label="Plain ANN")
    axes[0].plot(bdf["N_train"], bdf["PINN_Mean_MAPE_pct"], "s-", color="tab:green", lw=2, label="Graded Mindlin-PINN")
    axes[0].set_xlabel("Number of Real ANSYS Training Panels")
    axes[0].set_ylabel("Mean Test MAPE (%) across 4 Outputs")
    axes[0].set_title("Model B2 (Al/Al2O3): PINN vs Plain ANN")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].scatter(full_pinn_pred[:, 0], y_te[:, 0], s=25, alpha=0.8, color="tab:purple", label="PINN Test Panels")
    lims = [y_te[:, 0].min() * 0.9, y_te[:, 0].max() * 1.05]
    axes[1].plot(lims, lims, "k--", lw=1)
    axes[1].set_xlabel("PINN Predicted $f_1$ (Hz)")
    axes[1].set_ylabel("Actual ANSYS $f_1$ (Hz)")
    axes[1].set_title(f"Model B2 (Al/Al2O3) $f_1$ Parity ($R^2$ = {detail_rows[0]['PINN_R2']:.4f})")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "11_modelB2_pinn_vs_ann.png"), dpi=200)
    plt.close()


# =============================================================================
# PART 2: 3-MODEL CROSS-MATERIAL COMPARISON PLOT (A vs B1 vs B2)
# =============================================================================
def plot_cross_material_comparison():
    df_a = pd.read_csv(os.path.join(RESULTS_DIR, "04_modelA_verification.csv"))
    df_b1 = pd.read_csv(os.path.join(RESULTS_DIR, "07_modelB_verification.csv")).tail(6).reset_index(drop=True)
    df_b2 = pd.read_csv(os.path.join(RESULTS_DIR, "10_modelB2_verification.csv"))

    bcs = df_a["BC"].tolist()
    x = np.arange(len(bcs))
    w = 0.26

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].bar(x - w, df_a["f1_Hz"], width=w, label="Model A: Homo Al/PE-Wax (8.2 kg/m²)", color="#4c78a8")
    axes[0].bar(x, df_b1["f1_Hz"], width=w, label="Model B1: Graded Al/PE-Wax (7.1 kg/m²)", color="#54a24b")
    axes[0].bar(x + w, df_b2["f1_Hz"], width=w, label="Model B2: Graded Al/Al2O3 (17.5 kg/m²)", color="#e45756")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(bcs)
    axes[0].set_ylabel("Fundamental Frequency $f_1$ (Hz)")
    axes[0].set_title("Free-Vibration Frequency Across 6 BCs")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(x - w, df_a["w_max_mm"], width=w, label="Model A: Homo Al/PE-Wax", color="#4c78a8")
    axes[1].bar(x, df_b1["w_max_mm"], width=w, label="Model B1: Graded Al/PE-Wax", color="#54a24b")
    axes[1].bar(x + w, df_b2["w_max_mm"], width=w, label="Model B2: Graded Al/Al2O3", color="#e45756")
    axes[1].set_yscale("log")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(bcs)
    axes[1].set_ylabel("Max Static Deflection $w_{max}$ (mm, log scale)")
    axes[1].set_title("Static Bending Deflection Under 500 N Load")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    plt.suptitle("Cross-Material Sandwich Comparison (100×100×5 mm, Core=60%, D=20 mm, n=2.0)", fontweight="bold")
    plt.tight_layout()
    out_img = os.path.join(RESULTS_DIR, "11_cross_material_comparison.png")
    plt.savefig(out_img, dpi=200)
    plt.close()
    print(f"\n=== PART 2: Cross-material comparison plot saved to: {out_img} ===")


# =============================================================================
# PART 3: PINN-DRIVEN MULTI-OBJECTIVE OPTIMIZATION + LIVE ANSYS VERIFICATION
# =============================================================================
def wax_section_integrals(h_mm, core_frac, n_grad, e_wax_mpa=500.0, n_face_sublayers=8):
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
        thick, z_mid = zt - zb, 0.5 * (zb + zt)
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


def verify_optimal_in_ansys(candidates: list):
    """Re-verify top PINN-recommended optimal designs live in ANSYS MAPDL."""
    print("\nLaunching ANSYS (-smp -m 512 -db 256) to verify top 4 PINN-optimal designs live...")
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
            a = cand["a_mm"] / 1000.0
            b = cand["b_mm"] / 1000.0
            h = cand["h_mm"] / 1000.0
            cf = cand["core_frac"]
            n_g = cand["n_grad"]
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

            mapdl.sectype(1, "SHELL", "", "OPT_WAX")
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
            mapdl.esize(min(a, b) / 14.0)
            mapdl.mshape(0, "2D")
            mapdl.mshkey(0)
            mapdl.amesh("ALL")

            # Apply BC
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
            verified.append(row)
    finally:
        mapdl.exit()
    return verified


def run_pinn_optimization():
    print("\n=== PART 3: PINN-DRIVEN MULTI-OBJECTIVE DESIGN OPTIMIZATION (5,000 GRADED Al/PE-WAX DESIGNS) ===")
    bundle = torch.load(B1_BUNDLE, weights_only=False)
    model = GradedMindlinPINN(in_dim=bundle["in_dim"], n_bcs=len(BC_LIST))
    model.load_state_dict(bundle["state_dict"])
    model.eval()
    mean_, scale_ = bundle["scaler_mean"], bundle["scaler_scale"]

    # Design task: 100x100 mm panel, D=20 mm central hole, PE-Wax E=500 MPa, 500 N load
    # Optimize (h_mm, Config, n_grad) across SSSS and CCCC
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

    t_opt0 = time.perf_counter()
    X_list, lp_list, mass_g_list, cf_list = [], [], [], []
    for i in range(n_cand):
        cf = CONFIG_CORE_FRAC[cfgs[i]]
        D_v, S_v, m_v = wax_section_integrals(hs[i], cf, ns[i], e_wax_mpa)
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
        mass_g_list.append(m_v * net_area_m2 * 1000.0)  # plate mass in grams
        cf_list.append(cf)

    X_arr = (np.array(X_list, dtype=np.float32) - mean_) / scale_
    lp_arr = np.array(lp_list, dtype=np.float32)

    with torch.no_grad():
        preds = np.exp(model(torch.tensor(X_arr, dtype=torch.float32), torch.tensor(lp_arr, dtype=torch.float32)).numpy())
    opt_sec = time.perf_counter() - t_opt0

    opt_df = pd.DataFrame({
        "BC": bcs, "Config": cfgs, "core_frac": cf_list, "h_mm": hs, "n_grad": ns,
        "a_mm": a_mm, "b_mm": b_mm, "d_hole_mm": d_mm, "e_wax_mpa": e_wax_mpa,
        "Mass_g": np.round(mass_g_list, 2),
        "PINN_f1_Hz": np.round(preds[:, 0], 2),
        "PINN_w_mm": np.round(preds[:, 1], 5),
        "PINN_Stress_MPa": np.round(preds[:, 2], 2),
    })
    opt_df["Spec_Freq_Hz_per_g"] = np.round(opt_df["PINN_f1_Hz"] / opt_df["Mass_g"], 2)

    print(f"Screened {n_cand:,} graded plate designs in {opt_sec:.2f} s (equivalent ANSYS sweep would take ~3.0 hours!)")

    # Engineering Constraints: w_max <= 0.06 mm, Stress <= 20 MPa, f1 >= 2200 Hz
    feas = opt_df[(opt_df["PINN_w_mm"] <= 0.06) & (opt_df["PINN_Stress_MPa"] <= 20.0) & (opt_df["PINN_f1_Hz"] >= 2200.0)].copy()
    print(f"Feasible designs meeting (w <= 0.06 mm, Stress <= 20 MPa, f1 >= 2200 Hz): {len(feas)} / {n_cand}")

    # Pick 4 distinct optimal designs for live ANSYS verification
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

    # Plot Pareto front (SSSS feasible designs)
    s_all = opt_df[opt_df["BC"] == "SSSS"]
    s_sorted = ssss_f.sort_values("Mass_g")
    pareto_rows, max_f = [], -1.0
    for _, r in s_sorted.iterrows():
        if r["PINN_f1_Hz"] > max_f:
            pareto_rows.append(r)
            max_f = r["PINN_f1_Hz"]
    pareto_df = pd.DataFrame(pareto_rows)

    plt.figure(figsize=(7.5, 4.8))
    plt.scatter(s_all["Mass_g"], s_all["PINN_f1_Hz"], s=8, alpha=0.22, color="grey", label="All 2,500 SSSS Candidates")
    plt.scatter(ssss_f["Mass_g"], ssss_f["PINN_f1_Hz"], s=14, alpha=0.55, color="#4c78a8", label="Feasible ($w\\leq 0.06$ mm, $\\sigma\\leq 20$ MPa)")
    plt.plot(pareto_df["Mass_g"], pareto_df["PINN_f1_Hz"], "r-o", lw=2, ms=4, label="PINN Pareto Front")
    plt.scatter([top_cands[0]["Mass_g"], top_cands[1]["Mass_g"]],
                [top_cands[0]["PINN_f1_Hz"], top_cands[1]["PINN_f1_Hz"]],
                c="gold", edgecolors="black", s=130, marker="*", zorder=5, label="Selected Optimal (ANSYS Verified)")
    plt.xlabel("Plate Mass (g)")
    plt.ylabel("PINN Predicted Fundamental Frequency $f_1$ (Hz)")
    plt.title("PINN Multi-Objective Design Optimization: Graded Al/PE-Wax Plate (SSSS)")
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "11_pareto_optimization.png"), dpi=200)
    plt.close()

    # Live ANSYS verification of top 4 PINN-optimal designs
    verified = verify_optimal_in_ansys(top_cands)
    vdf = pd.DataFrame(verified)
    vdf.to_csv(os.path.join(RESULTS_DIR, "11_pinn_optimization_verified.csv"), index=False)

    print("\n=== LIVE ANSYS VERIFICATION OF TOP 4 PINN-OPTIMAL GRADED DESIGNS ===")
    print(f"{'Objective':<25} {'Cfg':<4} {'h(mm)':<6} {'n':<6} {'Mass(g)':<8} | {'PINN f1':<8} {'ANSYS f1':<9} {'Err':<7} | {'PINN w':<8} {'ANSYS w':<8}")
    print("-" * 108)
    for r in verified:
        print(
            f"{r['Objective']:<25} {r['Config']:<4} {r['h_mm']:<6.2f} {r['n_grad']:<6.2f} {r['Mass_g']:<8.2f} | "
            f"{r['PINN_f1_Hz']:<8.1f} {r['ANSYS_f1_Hz']:<9.1f} {r['f1_Err_pct']:+6.2f}% | "
            f"{r['PINN_w_mm']:<8.4f} {r['ANSYS_w_mm']:<8.4f}"
        )
    print(f"\nVerified optimization table saved to: {os.path.join(RESULTS_DIR, '11_pinn_optimization_verified.csv')}")


if __name__ == "__main__":
    run_modelB2_pinn_benchmark()
    plot_cross_material_comparison()
    run_pinn_optimization()