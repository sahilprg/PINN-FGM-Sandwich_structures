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
DATA_CSV = os.path.join(BASE_DIR, "results", "20_modelC_fine24_dataset.csv")
WORK_DIR = os.path.join(BASE_DIR, "ansys_temp", f"modelC_param_dyn_{int(time.time())}")
OUT_DIR = os.path.join(BASE_DIR, "results", "pinn_parametric_dynamics_modelC")
FIG_DIR = os.path.join(BASE_DIR, "paper_figures")

os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

E_AL, NU_AL, RHO_AL = 70e9, 0.30, 2707.0
E_CER, NU_CER, RHO_CER = 380e9, 0.30, 3800.0
BC_LIST = ["CCCC", "SCSC", "CSCS", "SSSS", "CFCF", "CFFF"]
BC_TO_IDX = {bc: i for i, bc in enumerate(BC_LIST)}


# ==============================================================================
# 1. EXACT 22-LAYER ASYMMETRIC SECTION INTEGRALS & BC-AWARE FSDT PRIORS
# ==============================================================================
def compute_section_and_priors(a_m, b_m, h_m, cf, n_grad, d_hole_m, bc, load_N=1000.0):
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

    A = B = D = G_int = inv_G = m_bar = 0.0
    for za, zb, Ei, rhoi in layers:
        Qi = Ei / (1.0 - NU_AL ** 2)
        Gi = Ei / (2.0 * (1.0 + NU_AL))
        dz = zb - za
        A += Qi * dz
        B += Qi * 0.5 * (zb ** 2 - za ** 2)
        D += Qi * (1.0 / 3.0) * (zb ** 3 - za ** 3)
        G_int += Gi * dz
        inv_G += dz / Gi
        m_bar += rhoi * dz

    z0 = B / A
    D_eff = D - (B ** 2) / A
    S_voigt = (5.0 / 6.0) * G_int
    S_harm = (5.0 / 6.0) * (h_m ** 2) / inv_G
    area_net = a_m * b_m - math.pi * ((0.5 * d_hole_m) ** 2)
    p0 = load_N / area_net

    # Exact BC-aware Rayleigh-Ritz eigenvalue & static deflection prior
    # Verified edge convention from 20_modelC_fine24_dataset.csv: [x=0, y=0, x=a, y=b]
    if bc == "SSSS":
        lam = (math.pi / a_m) ** 2 + (math.pi / b_m) ** 2
        w_bend = (16.0 * p0 / (math.pi ** 2)) / (D_eff * (lam ** 2)) / 1.0242
    elif bc == "CCCC":
        lam = 0.967 * (4.0 * math.pi ** 2 / 3.0) * math.sqrt(
            3.0 / (a_m ** 4) + 3.0 / (b_m ** 4) + 2.0 / ((a_m ** 2) * (b_m ** 2))
        )
        w_bend = 1.6386 * p0 / (D_eff * (lam ** 2))
    elif bc == "SCSC":
        lam = math.sqrt((math.pi / a_m) ** 4 + (4.73004 / b_m) ** 4 + 2.0 * ((math.pi / a_m) ** 2) * (12.3026 / (b_m ** 2)))
        w_bend = 1.6116 * p0 / (D_eff * (lam ** 2))
    elif bc == "CSCS":
        lam = math.sqrt((4.73004 / a_m) ** 4 + (math.pi / b_m) ** 4 + 2.0 * (12.3026 / (a_m ** 2)) * ((math.pi / b_m) ** 2))
        w_bend = 1.6116 * p0 / (D_eff * (lam ** 2))
    elif bc == "CFCF":
        lam = (4.73004 / a_m) ** 2
        w_bend = (p0 * (a_m ** 4)) / (384.0 * D_eff)
    elif bc == "CFFF":
        lam = (1.87510 / a_m) ** 2
        w_bend = (p0 * (a_m ** 4)) / (8.0 * D_eff)
    else:
        raise ValueError(f"Unknown BC: {bc}")

    shear_fac = 1.0 + D_eff * lam / S_voigt
    f1_pr = (1.0 / (2.0 * math.pi)) * math.sqrt((D_eff * (lam ** 2) / m_bar) / shear_fac)
    w_pr_mm = (w_bend * shear_fac) * 1e3  # mm for given load_N
    w_per_N_mm = w_pr_mm / load_N

    # Analytical fundamental uniform-pressure modal participation factor beta_1
    r = a_m / b_m
    if bc == "SSSS":
        st = 0.0
        for m in range(1, 25, 2):
            for nn in range(1, 25, 2):
                sgn = (-1) ** ((m - 1) // 2 + (nn - 1) // 2)
                st += sgn / (m * nn * (((m / r) ** 2 + nn ** 2) ** 2))
        beta1 = (1.0 / (((1.0 / r) ** 2 + 1.0) ** 2)) / st
    elif bc == "CCCC":
        beta1 = 1.0247
    elif bc in ("SCSC", "CSCS"):
        beta1 = 1.0162
    elif bc == "CFCF":
        beta1 = 1.0123
    else:
        beta1 = 1.0134

    return {
        "D_eff": D_eff, "S_voigt": S_voigt, "S_harm": S_harm, "m_bar": m_bar, "z0": z0,
        "area_net": area_net, "p0": p0, "f1_prior": f1_pr, "w_per_N_prior_mm": w_per_N_mm,
        "beta1": beta1,
    }


def build_feature_matrix(df_in):
    X_list, f_pr_list, w_pr_list, bc_ids, inv_mass_list = [], [], [], [], []
    for _, row in df_in.iterrows():
        a_m, b_m, h_m = row["a_mm"] * 1e-3, row["b_mm"] * 1e-3, row["h_mm"] * 1e-3
        d_m = row["d_hole_mm"] * 1e-3
        cf, n_g, bc = float(row["core_frac"]), float(row["n_grad"]), str(row["BC"])
        load_N = float(row.get("Load_N", 1000.0))
        sec = compute_section_and_priors(a_m, b_m, h_m, cf, n_g, d_m, bc, load_N=load_N)
        dr = d_m / min(a_m, b_m)
        bc_oh = [1.0 if bc == name else 0.0 for name in BC_LIST]
        feat = [
            math.log(a_m), math.log(b_m), math.log(h_m),
            a_m / b_m, h_m / min(a_m, b_m),
            cf, math.log1p(n_g), dr,
            sec["z0"] / h_m,
            math.log(sec["D_eff"] / (sec["S_voigt"] * min(a_m, b_m) ** 2)),
        ] + bc_oh
        X_list.append(feat)
        f_pr_list.append(sec["f1_prior"])
        w_pr_list.append(sec["w_per_N_prior_mm"])
        bc_ids.append(BC_TO_IDX[bc])
        inv_mass_list.append(1.0 / (sec["area_net"] * sec["m_bar"]))
    return (
        np.asarray(X_list, dtype=np.float32),
        np.asarray(f_pr_list, dtype=np.float32),
        np.asarray(w_pr_list, dtype=np.float32),
        np.asarray(bc_ids, dtype=np.int64),
        np.asarray(inv_mass_list, dtype=np.float32),
    )


# ==============================================================================
# 2. PYTORCH MODELS: STATIC-MODAL MINDLIN-PINN + 3 UNIVERSAL PULSE ODE-PINNS
# ==============================================================================
class StaticModalMindlinPINN(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 32), nn.Tanh(),
            nn.Linear(32, 2),  # [delta_log_f1, delta_log_w_per_N]
        )
        nn.init.normal_(self.net[-1].weight, std=0.01)
        nn.init.zeros_(self.net[-1].bias)
        self.c_rayleigh = nn.Parameter(torch.zeros(len(BC_LIST)))

    def forward(self, x_s, log_f_pr, log_w_pr):
        d = self.net(x_s)
        return log_f_pr + d[:, 0], log_w_pr + d[:, 1], d[:, 0], d[:, 1]


class StepODEPINN(nn.Module):
    """Pure-physics Hard-IC ODE-PINN for unit step: y'' + 2*zeta*y' + y = 1, y(0)=y'(0)=0."""
    def __init__(self, tau_max: float = 22.0, hidden: int = 48):
        super().__init__()
        self.tau_max = float(tau_max)
        self.net = nn.Sequential(
            nn.Linear(6, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, tau, zeta):
        feats = torch.cat([
            tau / self.tau_max, (zeta - 0.03) / 0.025, tau * zeta,
            torch.sin(tau), torch.cos(tau), torch.sin(2.0 * tau),
        ], dim=-1)
        return ((1.0 - torch.exp(-tau)) ** 2) * (1.0 + self.net(feats))

    def predict_full(self, tau_eval, zeta_val):
        with torch.no_grad():
            t_t = torch.tensor(np.asarray(tau_eval, dtype=np.float32).reshape(-1, 1))
            return self.forward(t_t, torch.full_like(t_t, float(zeta_val))).numpy().ravel()


class ParametricPulseODEPINN(nn.Module):
    """Pure-physics Hard-IC ODE-PINN on u=tau/tau_d in [0,1] + exact C^1 free-decay continuation."""
    def __init__(self, hidden: int = 40):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(8, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward_forced(self, u, zeta, td_ratio):
        tau_d = 2.0 * math.pi * td_ratio
        tau = u * tau_d
        feats = torch.cat([
            u, tau / 15.0, (zeta - 0.03) / 0.025, (td_ratio - 1.0) / 0.75,
            tau * zeta, torch.sin(tau), torch.cos(tau), torch.sin(math.pi * u),
        ], dim=-1)
        return ((1.0 - torch.exp(-tau)) ** 2) * self.net(feats)

    def predict_full(self, tau_eval, zeta_val, td_ratio_val):
        tau_d = 2.0 * math.pi * td_ratio_val
        u_end = torch.tensor([[1.0]], dtype=torch.float32, requires_grad=True)
        y_end = self.forward_forced(
            u_end, torch.tensor([[float(zeta_val)]]), torch.tensor([[float(td_ratio_val)]])
        )
        dy_du_end = torch.autograd.grad(y_end, u_end)[0]
        y_d = float(y_end.detach().item())
        v_d = float(dy_du_end.detach().item()) / tau_d

        tau_arr = np.asarray(tau_eval, dtype=float)
        out = np.zeros_like(tau_arr)
        m_f = tau_arr <= tau_d
        if np.any(m_f):
            with torch.no_grad():
                u_f = torch.tensor((tau_arr[m_f] / tau_d).reshape(-1, 1), dtype=torch.float32)
                out[m_f] = self.forward_forced(
                    u_f, torch.full_like(u_f, float(zeta_val)), torch.full_like(u_f, float(td_ratio_val))
                ).numpy().ravel()
        m_free = ~m_f
        if np.any(m_free):
            dt = tau_arr[m_free] - tau_d
            beta = math.sqrt(1.0 - zeta_val ** 2)
            out[m_free] = np.exp(-zeta_val * dt) * (
                y_d * np.cos(beta * dt) + ((v_d + zeta_val * y_d) / beta) * np.sin(beta * dt)
            )
        return out


def train_static_modal_pinn():
    df = pd.read_csv(DATA_CSV)
    X, f_pr, w_pr, bc_ids, _ = build_feature_matrix(df)
    y_f = df["f1_Hz"].values.astype(np.float32)
    y_w_per_N = (df["w_max_mm"].values / df["Load_N"].values).astype(np.float32)

    print("=== PART 1: BC-AWARE PARAMETRIC MODEL C MINDLIN-PINN (360 Fine-24 Plates, 6 BCs) ===")
    print(f"  Raw BC-aware FSDT prior (0 train): f1 MAPE = {mean_absolute_percentage_error(y_f, f_pr)*100:.2f}% | w/F MAPE = {mean_absolute_percentage_error(y_w_per_N, w_pr)*100:.2f}%")

    idx = np.arange(len(df))
    idx_tr, idx_te = train_test_split(idx, test_size=0.20, random_state=42, stratify=bc_ids)

    # Collocation plates across all 6 BCs
    sampler = qmc.LatinHypercube(d=6, seed=77)
    u = sampler.random(n=320)
    col_rows = []
    for i in range(320):
        a_mm = 80.0 + 100.0 * u[i, 0]
        b_mm = 80.0 + 100.0 * u[i, 1]
        h_mm = 3.0 + 7.0 * u[i, 2]
        cf = float(u[i, 3] * 0.80)
        n_g = 0.2 * (50.0 ** u[i, 4])
        d_mm = 0.0 if u[i, 5] < 0.15 else (0.35 * (u[i, 5] - 0.15) / 0.85) * min(a_mm, b_mm)
        col_rows.append({"BC": BC_LIST[i % 6], "a_mm": a_mm, "b_mm": b_mm, "h_mm": h_mm, "core_frac": cf, "n_grad": n_g, "d_hole_mm": d_mm, "Load_N": 1000.0})
    X_c, f_pr_c, w_pr_c, bc_c, _ = build_feature_matrix(pd.DataFrame(col_rows))

    mu = X[idx_tr].mean(axis=0, keepdims=True)
    sd = X[idx_tr].std(axis=0, keepdims=True) + 1e-8
    X_tr_s = torch.tensor((X[idx_tr] - mu) / sd, dtype=torch.float32)
    X_te_s = torch.tensor((X[idx_te] - mu) / sd, dtype=torch.float32)
    X_c_s = torch.tensor((X_c - mu) / sd, dtype=torch.float32)

    lf_pr_tr, lw_pr_tr = torch.tensor(np.log(f_pr[idx_tr])), torch.tensor(np.log(w_pr[idx_tr]))
    lf_pr_te, lw_pr_te = torch.tensor(np.log(f_pr[idx_te])), torch.tensor(np.log(w_pr[idx_te]))
    lf_y_tr, lw_y_tr = torch.tensor(np.log(y_f[idx_tr])), torch.tensor(np.log(y_w_per_N[idx_tr]))
    lf_pr_c, lw_pr_c = torch.tensor(np.log(f_pr_c)), torch.tensor(np.log(w_pr_c))
    bc_c_t = torch.tensor(bc_c, dtype=torch.long)

    pinn = StaticModalMindlinPINN(X.shape[1])
    opt = torch.optim.AdamW(pinn.parameters(), lr=3e-3, weight_decay=2e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=1600, eta_min=1e-4)
    for _ in range(1600):
        opt.zero_grad()
        lf_p, lw_p, _, _ = pinn(X_tr_s, lf_pr_tr, lw_pr_tr)
        loss_data = torch.mean((lf_p - lf_y_tr) ** 2) + torch.mean((lw_p - lw_y_tr) ** 2)

        # Normalized Rayleigh static-modal residual on 320 unlabelled plates: 2*delta_f + delta_w = c_BC
        _, _, df_c, dw_c = pinn(X_c_s, lf_pr_c, lw_pr_c)
        loss_ray = torch.mean((2.0 * df_c + dw_c - pinn.c_rayleigh[bc_c_t]) ** 2)
        loss_reg = torch.mean(df_c ** 2) + torch.mean(dw_c ** 2)
        loss = loss_data + 0.05 * loss_ray + 0.002 * loss_reg
        loss.backward()
        opt.step()
        sch.step()

    with torch.no_grad():
        lf_te, lw_te, _, _ = pinn(X_te_s, lf_pr_te, lw_pr_te)
        pf_te, pw_te = np.exp(lf_te.numpy()), np.exp(lw_te.numpy())
        print(
            f"  Held-out 72-plate audit: f1 R2={r2_score(y_f[idx_te], pf_te):.5f}, MAPE={mean_absolute_percentage_error(y_f[idx_te], pf_te)*100:.2f}% | "
            f"w/F R2={r2_score(y_w_per_N[idx_te], pw_te):.5f}, MAPE={mean_absolute_percentage_error(y_w_per_N[idx_te], pw_te)*100:.2f}%"
        )
    return pinn, mu, sd


def rk4_pulse(ptype, td_r, z, tau_max=22.0, n_pts=401):
    tau = np.linspace(0.0, tau_max, n_pts)
    dt = tau[1] - tau[0]
    td = 2.0 * math.pi * td_r
    def g(t):
        if ptype == "step":
            return 1.0
        if t > td:
            return 0.0
        return math.sin(math.pi * t / td) if ptype == "half_sine" else (1.0 - t / td)
    y = v = 0.0
    out = [0.0]
    for i in range(n_pts - 1):
        t = tau[i]
        h = dt / 4.0
        for _ in range(4):
            k1y, k1v = v, g(t) - 2 * z * v - y
            k2y, k2v = v + 0.5 * h * k1v, g(t + 0.5 * h) - 2 * z * (v + 0.5 * h * k1v) - (y + 0.5 * h * k1y)
            k3y, k3v = v + 0.5 * h * k2v, g(t + 0.5 * h) - 2 * z * (v + 0.5 * h * k2v) - (y + 0.5 * h * k2y)
            k4y, k4v = v + h * k3v, g(t + h) - 2 * z * (v + h * k3v) - (y + h * k3y)
            y += (h / 6.0) * (k1y + 2 * k2y + 2 * k3y + k4y)
            v += (h / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v)
            t += h
        out.append(y)
    return tau, np.array(out)


def train_universal_ode_pinns():
    print("\n=== PART 2: UNIVERSAL ZERO-DATA HARD-IC MULTI-PULSE ODE-PINNS ===")
    rk4_rows = []

    # 1. Step ODE-PINN
    t0 = time.time()
    step_pinn = StepODEPINN(tau_max=22.0, hidden=48)
    TT, ZZ = np.meshgrid(np.linspace(1e-3, 22.0, 140), np.linspace(0.005, 0.06, 8), indexing="ij")
    tau_c = torch.tensor(TT.reshape(-1, 1), dtype=torch.float32, requires_grad=True)
    z_c = torch.tensor(ZZ.reshape(-1, 1), dtype=torch.float32)

    def step_loss():
        y = step_pinn(tau_c, z_c)
        dy = torch.autograd.grad(y, tau_c, grad_outputs=torch.ones_like(y), create_graph=True)[0]
        d2y = torch.autograd.grad(dy, tau_c, grad_outputs=torch.ones_like(dy), create_graph=True)[0]
        res = d2y + 2.0 * z_c * dy + y - 1.0
        w_c = 1.0 + 2.0 * torch.exp(-tau_c.detach() / 6.0)
        return torch.mean(w_c * (res ** 2))

    opt = torch.optim.Adam(step_pinn.parameters(), lr=5e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=500, eta_min=2e-4)
    for _ in range(500):
        opt.zero_grad(); l = step_loss(); l.backward(); opt.step(); sch.step()
    opt_l = torch.optim.LBFGS(step_pinn.parameters(), lr=1.0, max_iter=250, history_size=40, line_search_fn="strong_wolfe")
    fl = opt_l.step(lambda: (opt_l.zero_grad(), (l := step_loss()).backward(), l)[2])
    print(f"  [step      ] {time.time()-t0:4.1f} s | ODE MSE = {fl.detach().item():.3e}")
    for z in (0.015, 0.025, 0.045):
        tau_ev, y_ex = rk4_pulse("step", 1.0, z, tau_max=22.0)
        y_pr = step_pinn.predict_full(tau_ev, z)
        r2 = r2_score(y_ex, y_pr)
        err = (np.max(y_pr) - np.max(y_ex)) / np.max(y_ex) * 100.0
        rk4_rows.append({"Pulse": "step", "td_over_T1": np.nan, "zeta": z, "R2_vs_RK4": r2, "Peak_DLF_err_pct": err})
        print(f"    RK4 chk (zeta={z*100:.1f}%): R2={r2:.6f} | Peak DLF err={err:+.3f}%")

    # 2. Half-Sine & Triangular Blast ODE-PINNs
    pulse_models = {"step": step_pinn}
    for ptype in ("half_sine", "triangular"):
        t0 = time.time()
        pm = ParametricPulseODEPINN(hidden=40)
        UU, DD, ZZ = np.meshgrid(
            np.linspace(1e-3, 1.0, 36), np.linspace(0.20, 2.20, 9), np.linspace(0.005, 0.06, 4), indexing="ij"
        )
        u_c = torch.tensor(UU.reshape(-1, 1), dtype=torch.float32, requires_grad=True)
        td_c = torch.tensor(DD.reshape(-1, 1), dtype=torch.float32)
        z_p = torch.tensor(ZZ.reshape(-1, 1), dtype=torch.float32)
        tau_d_c = (2.0 * math.pi * td_c).detach()
        g_c = (torch.sin(math.pi * u_c.detach()) if ptype == "half_sine" else (1.0 - u_c.detach())).detach()

        def p_loss():
            y = pm.forward_forced(u_c, z_p, td_c)
            dy = torch.autograd.grad(y, u_c, grad_outputs=torch.ones_like(y), create_graph=True)[0]
            d2y = torch.autograd.grad(dy, u_c, grad_outputs=torch.ones_like(dy), create_graph=True)[0]
            res = d2y / (tau_d_c ** 2) + 2.0 * z_p * (dy / tau_d_c) + y - g_c
            return torch.mean(res ** 2)

        opt = torch.optim.Adam(pm.parameters(), lr=6e-3)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=400, eta_min=3e-4)
        for _ in range(400):
            opt.zero_grad(); l = p_loss(); l.backward(); opt.step(); sch.step()
        opt_l = torch.optim.LBFGS(pm.parameters(), lr=1.0, max_iter=200, history_size=40, line_search_fn="strong_wolfe")
        fl = opt_l.step(lambda: (opt_l.zero_grad(), (l := p_loss()).backward(), l)[2])
        print(f"  [{ptype:10s}] {time.time()-t0:4.1f} s | ODE MSE = {fl.detach().item():.3e}")
        pulse_models[ptype] = pm
        for td_r, z in ((0.40, 0.02), (0.80, 0.015), (1.35, 0.03)):
            tau_ev, y_ex = rk4_pulse(ptype, td_r, z, tau_max=22.0)
            y_pr = pm.predict_full(tau_ev, z, td_r)
            r2 = r2_score(y_ex, y_pr)
            err = (np.max(np.abs(y_pr)) - np.max(np.abs(y_ex))) / np.max(np.abs(y_ex)) * 100.0
            rk4_rows.append({"Pulse": ptype, "td_over_T1": td_r, "zeta": z, "R2_vs_RK4": r2, "Peak_DLF_err_pct": err})
            print(f"    RK4 chk (td/T1={td_r:.2f}, zeta={z*100:.1f}%): R2={r2:.6f} | Peak DLF err={err:+.3f}%")

    pd.DataFrame(rk4_rows).to_csv(os.path.join(OUT_DIR, "ode_pinn_rk4_verification.csv"), index=False)
    return pulse_models


# ==============================================================================
# 3. LIVE ANSYS FINE-24 DYNAMIC SOLVER (STATIC + MODAL + HARMONIC + MULTI-PULSE)
# ==============================================================================
def apply_shell281_bc(mapdl, bc: str, a_m: float, b_m: float):
    tol = min(a_m, b_m) * 1e-4
    edges = [("X", 0.0), ("Y", 0.0), ("X", a_m), ("Y", b_m)]
    for (axis, coord), cond in zip(edges, bc):
        mapdl.nsel("S", "LOC", axis, coord - tol, coord + tol)
        if cond == "C":
            mapdl.d("ALL", "ALL", 0.0)
        elif cond == "S":
            if axis == "X":
                for dof in ("UY", "UZ", "ROTX"):
                    mapdl.d("ALL", dof, 0.0)
            else:
                for dof in ("UX", "UZ", "ROTY"):
                    mapdl.d("ALL", dof, 0.0)
    mapdl.nsel("ALL")


def solve_live_ansys_unseen_plate(mapdl, spec: dict):
    a_m, b_m, h_m = spec["a_mm"] * 1e-3, spec["b_mm"] * 1e-3, spec["h_mm"] * 1e-3
    d_m, cf, n_g = spec["d_hole_mm"] * 1e-3, spec["core_frac"], spec["n_grad"]
    bc, F0, zeta = spec["BC"], spec["Load_N"], spec["zeta"]
    ptype, td_ratio = spec["pulse"], spec["td_ratio"]

    area_net = a_m * b_m - math.pi * ((0.5 * d_m) ** 2)
    p0 = F0 / area_net

    mapdl.clear()
    mapdl.prep7()
    mapdl.et(1, "SHELL281")

    t1, t2, t3, t4 = -h_m / 2.0, -cf * h_m / 2.0, +cf * h_m / 2.0, +h_m / 2.0
    layers = []
    if t2 > t1 + 1e-9:
        layers.append((t2 - t1, E_AL, RHO_AL))
    if cf > 1e-6:
        zs = np.linspace(t2, t3, 21)
        for i in range(20):
            zm = 0.5 * (zs[i] + zs[i + 1])
            vc = ((zm - t2) / (t3 - t2)) ** n_g if n_g > 0 else 1.0
            layers.append((zs[i + 1] - zs[i], E_AL + (E_CER - E_AL) * vc, RHO_AL + (RHO_CER - RHO_AL) * vc))
    if t4 > t3 + 1e-9:
        layers.append((t4 - t3, E_CER, RHO_CER))

    mapdl.sectype(1, "SHELL", "", "MODELC")
    for idx, (thick, Ei, rhoi) in enumerate(layers, start=1):
        mapdl.mp("EX", idx, Ei)
        mapdl.mp("PRXY", idx, NU_AL)
        mapdl.mp("DENS", idx, rhoi)
        mapdl.secdata(thick, idx, 0.0, 3)
    mapdl.secoffset("MID")

    mapdl.rectng(0.0, a_m, 0.0, b_m)
    if d_m > 1e-6:
        mapdl.cyl4(a_m / 2.0, b_m / 2.0, d_m / 2.0)
        mapdl.asba(1, 2)

    tol = min(a_m, b_m) * 1e-4
    mapdl.esize(min(a_m, b_m) / 24.0)
    if d_m > 1e-6:
        mapdl.lsel("ALL")
        mapdl.lsel("U", "LOC", "X", -tol, tol)
        mapdl.lsel("U", "LOC", "X", a_m - tol, a_m + tol)
        mapdl.lsel("U", "LOC", "Y", -tol, tol)
        mapdl.lsel("U", "LOC", "Y", b_m - tol, b_m + tol)
        mapdl.lesize("ALL", "", "", 12)
        mapdl.lsel("ALL")

    mapdl.mshape(0, "2D")
    mapdl.mshkey(0)
    mapdl.amesh("ALL")
    apply_shell281_bc(mapdl, bc, a_m, b_m)
    mapdl.sfa("ALL", 1, "PRES", p0)
    mapdl.sftran()
    mapdl.finish()

    # 1. Static solve & exact reaction balance gate
    mapdl.slashsolu()
    mapdl.antype("STATIC")
    mapdl.solve()
    mapdl.finish()

    mapdl.post1()
    mapdl.set(1, 1)
    mapdl.nsel("S", "LOC", "X", -tol, tol)
    mapdl.nsel("A", "LOC", "X", a_m - tol, a_m + tol)
    mapdl.nsel("A", "LOC", "Y", -tol, tol)
    mapdl.nsel("A", "LOC", "Y", b_m - tol, b_m + tol)
    mapdl.fsum()
    fz_rxn = abs(float(mapdl.get("FZR", "FSUM", 0, "ITEM", "FZ")))
    mapdl.nsel("ALL")
    if abs(fz_rxn - F0) > 0.005 * F0:
        raise RuntimeError(f"Force equilibrium mismatch on {spec['Name']}: {fz_rxn:.2f} vs {F0:.2f} N")

    nnum = mapdl.mesh.nnum
    uz_stat = mapdl.post_processing.nodal_displacement("Z")
    idx_pk = int(np.argmax(np.abs(uz_stat)))
    mon_node = int(nnum[idx_pk])
    sign_dir = 1.0 if uz_stat[idx_pk] >= 0.0 else -1.0
    w_stat_um = float(abs(uz_stat[idx_pk]) * 1e6)

    # 2. 20-mode LANB modal solve with pressure active (saves Load Vector 1)
    mapdl.slashsolu()
    mapdl.antype("MODAL")
    mapdl.modopt("LANB", 20, 1.0)
    mapdl.mxpand(20, "", "", "NO")
    mapdl.solve()
    mapdl.finish()

    mapdl.post1()
    f1_ans = float(mapdl.get("F1A", "MODE", 1, "FREQ"))
    T1_sec = 1.0 / f1_ans

    # Clear raw static pressures now that Load Vector 1 is in file.mode
    mapdl.prep7()
    mapdl.sfadele("ALL", "ALL")
    mapdl.sfedele("ALL", "ALL", "ALL")
    mapdl.sfdele("ALL", "ALL")
    mapdl.finish()

    # 3. MSUP Harmonic FRF sweep: 0.05*f1 to 1.85*f1 (clustered around f1)
    mapdl.slashsolu()
    mapdl.antype("HARMIC", "NEW")
    mapdl.hropt("MSUP", 20)
    mapdl.dmprat(zeta)
    mapdl.lvscale(1.0, 1)
    mapdl.outres("ERASE")
    mapdl.outres("NSOL", "ALL")
    f_lo, f_hi = 0.05 * f1_ans, 1.85 * f1_ans
    f_c1, f_c2 = 0.85 * f1_ans, 1.15 * f1_ans
    mapdl.harfrq(f_lo, f_c1); mapdl.nsubst(30); mapdl.kbc(1); mapdl.solve()
    mapdl.harfrq(f_c1, f_c2); mapdl.nsubst(60); mapdl.kbc(1); mapdl.solve()
    mapdl.harfrq(f_c2, f_hi); mapdl.nsubst(30); mapdl.kbc(1); mapdl.solve()
    mapdl.finish()

    jobname = mapdl.jobname
    mapdl.post26()
    mapdl.run("RESET")
    mapdl.run(f"FILE,{jobname},rfrq")
    mapdl.run(f"NSOL,2,{mon_node},U,Z,UZ_H")
    mapdl.run("STORE,MERGE")
    n_h = int(mapdl.get("NHP", "VARI", "", "NSETS"))
    mapdl.run("*DEL,FH_A,,NOPR"); mapdl.run("*DEL,UR_A,,NOPR"); mapdl.run("*DEL,UI_A,,NOPR")
    mapdl.dim("FH_A", "ARRAY", n_h); mapdl.dim("UR_A", "ARRAY", n_h); mapdl.dim("UI_A", "ARRAY", n_h)
    mapdl.run("VGET,FH_A(1),1")
    mapdl.run("VGET,UR_A(1),2,,0")
    mapdl.run("VGET,UI_A(1),2,,1")
    f_frf = np.asarray(mapdl.parameters["FH_A"], dtype=float).ravel()
    w_frf_um = np.hypot(
        np.asarray(mapdl.parameters["UR_A"], dtype=float).ravel(),
        np.asarray(mapdl.parameters["UI_A"], dtype=float).ravel(),
    ) * 1e6
    # Deduplicate any load-step boundary frequency
    f_frf, uniq_idx = np.unique(f_frf, return_index=True)
    w_frf_um = w_frf_um[uniq_idx]
    mapdl.run("RESET")
    mapdl.finish()

    # 4. MSUP Multi-Pulse Transient Solve (0 to 3.5 * T1, ~210 substeps)
    T_end = 3.5 * T1_sec
    t_d = td_ratio * T1_sec
    dt = min(T1_sec / 60.0, t_d / 32.0) if ptype != "step" else (T1_sec / 60.0)

    mapdl.slashsolu()
    mapdl.antype("TRANS", "NEW")
    mapdl.trnopt("MSUP", 20)
    mapdl.dmprat(zeta)
    mapdl.deltim(dt)
    mapdl.kbc(1)
    mapdl.outres("ERASE")
    mapdl.outres("NSOL", 1)
    mapdl.lvscale(0.0, 1)  # Load Step 1: exact static rest IC at t = 0
    mapdl.solve()

    if ptype == "step":
        mapdl.outres("NSOL", 1); mapdl.time(T_end); mapdl.kbc(1); mapdl.lvscale(1.0, 1); mapdl.solve()
    elif ptype == "half_sine":
        n_seg = 24
        for k in range(1, n_seg + 1):
            t_k = (k / float(n_seg)) * t_d
            val = math.sin(math.pi * k / float(n_seg))
            if k == n_seg:
                val = 0.0
            mapdl.outres("NSOL", 1); mapdl.time(t_k); mapdl.kbc(0); mapdl.lvscale(val, 1); mapdl.solve()
        mapdl.outres("NSOL", 1); mapdl.time(T_end); mapdl.kbc(1); mapdl.lvscale(0.0, 1); mapdl.solve()
    elif ptype == "triangular":
        # Instantaneous shock jump at t = 0+ over first substep dt, then exact linear ramp to 0 at t_d
        mapdl.outres("NSOL", 1); mapdl.time(dt); mapdl.kbc(1); mapdl.lvscale(1.0 - 0.5 * dt / t_d, 1); mapdl.solve()
        mapdl.outres("NSOL", 1); mapdl.time(t_d); mapdl.kbc(0); mapdl.lvscale(0.0, 1); mapdl.solve()
        mapdl.outres("NSOL", 1); mapdl.time(T_end); mapdl.kbc(1); mapdl.lvscale(0.0, 1); mapdl.solve()
    mapdl.finish()

    mapdl.post26()
    mapdl.run("RESET")
    mapdl.run(f"FILE,{jobname},rdsp")
    mapdl.run(f"NSOL,2,{mon_node},U,Z,UZ_T")
    mapdl.run("STORE,MERGE")
    n_t = int(mapdl.get("NTP", "VARI", "", "NSETS"))
    mapdl.run("*DEL,TT_A,,NOPR"); mapdl.run("*DEL,UT_A,,NOPR")
    mapdl.dim("TT_A", "ARRAY", n_t); mapdl.dim("UT_A", "ARRAY", n_t)
    mapdl.run("VGET,TT_A(1),1")
    mapdl.run("VGET,UT_A(1),2")
    t_sec = np.asarray(mapdl.parameters["TT_A"], dtype=float).ravel()
    u_m = np.asarray(mapdl.parameters["UT_A"], dtype=float).ravel()
    mapdl.run("RESET")
    mapdl.finish()

    t_sec, u_idx = np.unique(t_sec, return_index=True)
    w_tr_um = sign_dir * u_m[u_idx] * 1e6
    if t_sec[0] > 1e-12:
        t_sec = np.insert(t_sec, 0, 0.0)
        w_tr_um = np.insert(w_tr_um, 0, 0.0)

    return {
        "fz_rxn": fz_rxn, "f1_ans": f1_ans, "w_stat_um": w_stat_um,
        "f_frf": f_frf, "w_frf_um": w_frf_um,
        "t_ms": t_sec * 1e3, "w_tr_um": w_tr_um,
    }


# ==============================================================================
# 4. MAIN EXECUTION: TRAIN, LIVE-VERIFY 6 UNSEEN PLATES, EXPORT 3 FIGURES & BUNDLE
# ==============================================================================
if __name__ == "__main__":
    sm_pinn, mu_x, sd_x = train_static_modal_pinn()
    pulse_models = train_universal_ode_pinns()

    # Save unified Phase 1.2 PyTorch checkpoint for the final Digital Twin product
    bundle_path = os.path.join(OUT_DIR, "parametric_dynamic_twin_bundle.pt")
    torch.save({
        "static_modal_state": sm_pinn.state_dict(),
        "in_dim": int(mu_x.shape[1]),
        "scaler_mean": mu_x,
        "scaler_std": sd_x,
        "bc_list": BC_LIST,
        "step_ode_state": pulse_models["step"].state_dict(),
        "half_sine_ode_state": pulse_models["half_sine"].state_dict(),
        "triangular_ode_state": pulse_models["triangular"].state_dict(),
    }, bundle_path)
    print(f"\nSaved unified Phase 1.2 dynamic PINN bundle -> {bundle_path}")

    # 6 brand-new unseen Model C plates (not in 20_modelC_fine24_dataset.csv)
    unseen_plates = [
        {"Name": "P1_SSSS_Step",     "BC": "SSSS", "a_mm": 100.0, "b_mm": 100.0, "h_mm": 5.0, "core_frac": 0.60, "n_grad": 2.0, "d_hole_mm": 20.0, "Load_N":  500.0, "zeta": 0.020, "pulse": "step",       "td_ratio": 1.00},
        {"Name": "P2_CCCC_HalfSine", "BC": "CCCC", "a_mm": 130.0, "b_mm": 100.0, "h_mm": 5.5, "core_frac": 0.40, "n_grad": 0.8, "d_hole_mm": 18.0, "Load_N":  800.0, "zeta": 0.015, "pulse": "half_sine",  "td_ratio": 0.80},
        {"Name": "P3_SCSC_Triang",   "BC": "SCSC", "a_mm": 110.0, "b_mm": 140.0, "h_mm": 6.2, "core_frac": 0.50, "n_grad": 3.5, "d_hole_mm": 22.0, "Load_N": 1000.0, "zeta": 0.025, "pulse": "triangular", "td_ratio": 1.30},
        {"Name": "P4_CSCS_HalfSine", "BC": "CSCS", "a_mm": 140.0, "b_mm": 115.0, "h_mm": 4.8, "core_frac": 0.75, "n_grad": 1.2, "d_hole_mm": 25.0, "Load_N":  600.0, "zeta": 0.030, "pulse": "half_sine",  "td_ratio": 0.45},
        {"Name": "P5_CFCF_Step",     "BC": "CFCF", "a_mm": 120.0, "b_mm":  95.0, "h_mm": 5.2, "core_frac": 0.333,"n_grad": 5.0, "d_hole_mm": 16.0, "Load_N":  500.0, "zeta": 0.040, "pulse": "step",       "td_ratio": 1.00},
        {"Name": "P6_SSSS_Triang",   "BC": "SSSS", "a_mm": 125.0, "b_mm": 110.0, "h_mm": 7.0, "core_frac": 0.80, "n_grad": 0.6, "d_hole_mm": 24.0, "Load_N": 1200.0, "zeta": 0.018, "pulse": "triangular", "td_ratio": 0.75},
    ]

    # Step A: Zero-shot PINN prediction for all 6 plates BEFORE launching ANSYS (time it!)
    t_p0 = time.perf_counter()
    df_u = pd.DataFrame(unseen_plates)
    X_u, f_pr_u, w_pr_u, _, _ = build_feature_matrix(df_u)
    with torch.no_grad():
        lf_u, lw_u, _, _ = sm_pinn(
            torch.tensor((X_u - mu_x) / sd_x, dtype=torch.float32),
            torch.tensor(np.log(f_pr_u), dtype=torch.float32),
            torch.tensor(np.log(w_pr_u), dtype=torch.float32),
        )
        f1_pinn_all = np.exp(lf_u.numpy())
        w_stat_pinn_all = np.exp(lw_u.numpy()) * df_u["Load_N"].values * 1e3  # um
    pinn_infer_ms = (time.perf_counter() - t_p0) * 1000.0
    print(f"\n=== PART 3: LIVE ZERO-SHOT ANSYS VERIFICATION ON 6 UNSEEN MODEL C PLATES (PINN predict: {pinn_infer_ms:.2f} ms) ===")

    mapdl = launch_mapdl(
        run_location=WORK_DIR,
        nproc=2,
        additional_switches="-smp -m 2048 -db 1024",
        start_timeout=90,
        override=True,
        cleanup_on_exit=True,
    )

    ver_rows = []
    plot_cache = []
    try:
        for i, spec in enumerate(unseen_plates):
            t_s = time.time()
            ans = solve_live_ansys_unseen_plate(mapdl, spec)
            dt_ans = time.time() - t_s

            f1_p = float(f1_pinn_all[i])
            w_st_p = float(w_stat_pinn_all[i])
            sec = compute_section_and_priors(
                spec["a_mm"] * 1e-3, spec["b_mm"] * 1e-3, spec["h_mm"] * 1e-3,
                spec["core_frac"], spec["n_grad"], spec["d_hole_mm"] * 1e-3, spec["BC"], spec["Load_N"]
            )
            beta1 = sec["beta1"]
            zeta = spec["zeta"]

            # Parametric Harmonic Transfer-Function PINN evaluated on exact ANSYS frequency grid
            r_f = ans["f_frf"] / f1_p
            H_c = w_st_p * (beta1 / (1.0 - r_f ** 2 + 1j * 2.0 * zeta * r_f) + (1.0 - beta1))
            w_frf_pinn = np.abs(H_c)

            # Peak resonance amplitude (evaluated at each model's own resonance peak)
            pk_frf_ans = float(np.max(ans["w_frf_um"]))
            pk_frf_pinn = float(w_st_p * math.hypot(beta1 / (2.0 * zeta * math.sqrt(1.0 - zeta ** 2)), 1.0 - beta1))

            # Parametric Multi-Pulse ODE-PINN evaluated on exact ANSYS time grid (using PINN's f1 & w_stat!)
            tau_pinn = 2.0 * math.pi * f1_p * (ans["t_ms"] * 1e-3)
            if spec["pulse"] == "step":
                y_tr_pinn = pulse_models["step"].predict_full(tau_pinn, zeta)
            else:
                # Physical pulse duration t_d = spec['td_ratio'] / f1_ans; PINN sees td_ratio_pinn = t_d * f1_p
                t_d_phys = spec["td_ratio"] / ans["f1_ans"]
                td_ratio_pinn = t_d_phys * f1_p
                y_tr_pinn = pulse_models[spec["pulse"]].predict_full(tau_pinn, zeta, td_ratio_pinn)
            w_tr_pinn = w_st_p * y_tr_pinn

            pk_tr_ans = float(np.max(np.abs(ans["w_tr_um"])))
            pk_tr_pinn = float(np.max(np.abs(w_tr_pinn)))
            dlf_ans = pk_tr_ans / ans["w_stat_um"]
            dlf_pinn = pk_tr_pinn / w_st_p

            df1_pct = (f1_p - ans["f1_ans"]) / ans["f1_ans"] * 100.0
            dw_pct = (w_st_p - ans["w_stat_um"]) / ans["w_stat_um"] * 100.0
            dfrf_pk_pct = (pk_frf_pinn - pk_frf_ans) / pk_frf_ans * 100.0
            dtr_pk_pct = (pk_tr_pinn - pk_tr_ans) / pk_tr_ans * 100.0
            ddlf_pct = (dlf_pinn - dlf_ans) / dlf_ans * 100.0
            r2_tr = r2_score(ans["w_tr_um"], w_tr_pinn)
            r2_frf_log = r2_score(np.log10(np.maximum(ans["w_frf_um"], 1e-9)), np.log10(np.maximum(w_frf_pinn, 1e-9)))

            print(
                f"  [{spec['Name']:16s}] ({dt_ans:4.1f}s) | f1={f1_p:6.1f} vs {ans['f1_ans']:6.1f} Hz ({df1_pct:+5.2f}%) | "
                f"w_st={w_st_p:6.2f} vs {ans['w_stat_um']:6.2f} um ({dw_pct:+5.2f}%) | "
                f"FRF Pk={pk_frf_pinn:6.1f} vs {pk_frf_ans:6.1f} um ({dfrf_pk_pct:+5.2f}%) | "
                f"Tr Pk={pk_tr_pinn:5.2f} vs {pk_tr_ans:5.2f} um ({dtr_pk_pct:+5.2f}%, DLF {dlf_pinn:.3f} vs {dlf_ans:.3f}, R2={r2_tr:.4f})"
            )

            ver_rows.append({
                "Name": spec["Name"], "BC": spec["BC"], "Pulse": spec["pulse"], "td_over_T1": spec["td_ratio"],
                "zeta": zeta, "Load_N": spec["Load_N"], "FSUM_FZ_N": ans["fz_rxn"],
                "f1_PINN_Hz": f1_p, "f1_ANSYS_Hz": ans["f1_ans"], "f1_err_pct": df1_pct,
                "w_stat_PINN_um": w_st_p, "w_stat_ANSYS_um": ans["w_stat_um"], "w_stat_err_pct": dw_pct,
                "FRF_Peak_PINN_um": pk_frf_pinn, "FRF_Peak_ANSYS_um": pk_frf_ans, "FRF_Peak_err_pct": dfrf_pk_pct,
                "FRF_logR2": r2_frf_log,
                "Trans_Peak_PINN_um": pk_tr_pinn, "Trans_Peak_ANSYS_um": pk_tr_ans, "Trans_Peak_err_pct": dtr_pk_pct,
                "DLF_PINN": dlf_pinn, "DLF_ANSYS": dlf_ans, "DLF_err_pct": ddlf_pct, "Trans_R2": r2_tr,
                "ANSYS_time_s": dt_ans,
            })
            plot_cache.append((spec, ans, w_frf_pinn, w_tr_pinn, ver_rows[-1]))
    finally:
        mapdl.exit()

    df_ver = pd.DataFrame(ver_rows)
    ver_csv = os.path.join(OUT_DIR, "unseen6_live_ansys_dynamic_verification.csv")
    df_ver.to_csv(ver_csv, index=False)

    print("\n=== SUMMARY MEAN ABSOLUTE ERRORS ACROSS ALL 6 BRAND-NEW UNSEEN PLATES ===")
    print(f"  Mean |f1 err|        = {df_ver['f1_err_pct'].abs().mean():.2f}%")
    print(f"  Mean |w_stat err|    = {df_ver['w_stat_err_pct'].abs().mean():.2f}%")
    print(f"  Mean |FRF Peak err|  = {df_ver['FRF_Peak_err_pct'].abs().mean():.2f}%")
    print(f"  Mean |Trans Pk err|  = {df_ver['Trans_Peak_err_pct'].abs().mean():.2f}%")
    print(f"  Mean |DLF err|       = {df_ver['DLF_err_pct'].abs().mean():.2f}%")
    print(f"  Mean Transient R2    = {df_ver['Trans_R2'].mean():.4f}")

    # ------------------------------------------------------------------
    # FIGURE 22: 2x3 Grid of Unseen-Geometry Harmonic FRF Verification
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.2))
    for ax, (spec, ans, w_frf_p, _, r) in zip(axes.ravel(), plot_cache):
        ax.semilogy(ans["f_frf"] / 1000.0, ans["w_frf_um"], "k-", lw=2.0, label="Live ANSYS MSUP")
        ax.semilogy(ans["f_frf"] / 1000.0, w_frf_p, "r--", lw=1.6, label="Parametric Dynamic PINN")
        ax.set_title(
            f"{spec['Name'].split('_')[0]}: {spec['BC']} ({spec['a_mm']:.0f}x{spec['b_mm']:.0f}x{spec['h_mm']:.1f} mm, $c_f$={spec['core_frac']:.2f}, $\\zeta$={spec['zeta']*100:.1f}%)\n"
            f"$\\Delta f_1$={r['f1_err_pct']:+.2f}%, $\\Delta|w|_{{\\mathrm{{pk}}}}$={r['FRF_Peak_err_pct']:+.2f}%",
            fontsize=8.6,
        )
        ax.set_xlabel("Frequency $f$ (kHz)", fontsize=8.8)
        ax.set_ylabel(r"$|w|$ ($\mu$m)", fontsize=8.8)
        ax.grid(True, which="both", ls=":", alpha=0.45)
        ax.legend(loc="lower left", fontsize=7.6)

    fig.suptitle("Phase 1.2: Zero-Shot Parametric Harmonic FRF PINN vs. Live ANSYS on 6 Brand-New Unseen Model C Plates", fontsize=11.2, y=0.99)
    plt.tight_layout()
    fig22_path = os.path.join(FIG_DIR, "fig22_parametric_harmonic_frf_6unseen.png")
    plt.savefig(fig22_path, dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # FIGURE 23: 2x3 Grid of Unseen-Geometry Multi-Pulse Transient Verification
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.2))
    p_colors = {"step": "#d62728", "half_sine": "#1f77b4", "triangular": "#2ca02c"}
    for ax, (spec, ans, _, w_tr_p, r) in zip(axes.ravel(), plot_cache):
        ax.plot(ans["t_ms"], ans["w_tr_um"], "k-", lw=2.0, label="Live ANSYS MSUP")
        ax.plot(ans["t_ms"], w_tr_p, color=p_colors[spec["pulse"]], ls="--", lw=1.7, label="Parametric ODE-PINN")
        ax.axhline(0.0, color="gray", lw=0.6)
        plbl = "Step" if spec["pulse"] == "step" else f"{spec['pulse'].replace('_','-').title()} ($t_d/T_1={spec['td_ratio']:.2f}$)"
        ax.set_title(
            f"{spec['Name'].split('_')[0]}: {spec['BC']} | {plbl}\n"
            f"DLF={r['DLF_PINN']:.3f} vs {r['DLF_ANSYS']:.3f} ({r['DLF_err_pct']:+.2f}%), $R^2$={r['Trans_R2']:.4f}",
            fontsize=8.6,
        )
        ax.set_xlabel("Time $t$ (ms)", fontsize=8.8)
        ax.set_ylabel(r"$w(t)$ ($\mu$m)", fontsize=8.8)
        ax.grid(True, ls=":", alpha=0.45)
        ax.legend(loc="upper right", fontsize=7.6)

    fig.suptitle("Phase 1.2: Zero-Shot Parametric Multi-Pulse Transient ODE-PINN vs. Live ANSYS on 6 Unseen Model C Plates", fontsize=11.2, y=0.99)
    plt.tight_layout()
    fig23_path = os.path.join(FIG_DIR, "fig23_parametric_multipulse_transient_6unseen.png")
    plt.savefig(fig23_path, dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # FIGURE 24: Shock Response Spectrum (SRS) from Universal Blast ODE-PINNs + Live ANSYS Stars
    # ------------------------------------------------------------------
    td_sweep = np.linspace(0.22, 2.15, 45)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5), sharey=True)
    z_styles = [(0.01, "#d62728", "1%"), (0.02, "#1f77b4", "2%"), (0.05, "#2ca02c", "5%")]
    for ax, ptype, title in ((ax1, "half_sine", "(a) Half-Sine Blast Shock Response Spectrum"),
                             (ax2, "triangular", "(b) Triangular Shock Response Spectrum")):
        for z_val, col, zlbl in z_styles:
            dlf_pinn_s, dlf_rk4_s = [], []
            for td_r in td_sweep:
                tau_ev, y_ex = rk4_pulse(ptype, td_r, z_val, tau_max=max(22.0, 2.0 * math.pi * td_r + 8.0), n_pts=301)
                y_pr = pulse_models[ptype].predict_full(tau_ev, z_val, td_r)
                dlf_pinn_s.append(float(np.max(np.abs(y_pr))))
                dlf_rk4_s.append(float(np.max(np.abs(y_ex))))
            ax.plot(td_sweep, dlf_rk4_s, color=col, ls="-", lw=1.4, alpha=0.55)
            ax.plot(td_sweep, dlf_pinn_s, color=col, ls="--", lw=1.9, label=f"ODE-PINN $\\zeta$={zlbl} (solid = RK4)")

        # Overlay live ANSYS unseen plate stars for this pulse type
        sub_ans = df_ver[df_ver["Pulse"] == ptype]
        if len(sub_ans) > 0:
            ax.scatter(
                sub_ans["td_over_T1"], sub_ans["DLF_ANSYS"], s=110, marker="*",
                color="gold", edgecolor="k", zorder=6, label="Live ANSYS Unseen Plates"
            )
        ax.set_xlabel(r"Normalized Pulse Duration $t_d / T_1$", fontsize=10)
        ax.set_title(title, fontsize=10.2)
        ax.grid(True, ls=":", alpha=0.45)
        ax.legend(loc="lower right", fontsize=8.0)
    ax1.set_ylabel(r"Peak Dynamic Load Factor $\mathrm{DLF} = |w|_{\max}/w_{\mathrm{stat}}$", fontsize=10)
    ax1.set_ylim(0.55, 1.95)
    fig.suptitle("Phase 1.2: Universal Zero-Data Blast ODE-PINN Shock Response Spectra Verified Against RK4 & Live ANSYS", fontsize=10.8, y=0.99)
    plt.tight_layout()
    fig24_path = os.path.join(FIG_DIR, "fig24_shock_response_spectrum_pinn.png")
    plt.savefig(fig24_path, dpi=300)
    plt.close(fig)

    print(f"\nSaved CSVs    -> {ver_csv}")
    print(f"Saved figures -> {fig22_path}, {fig23_path}, & {fig24_path}")