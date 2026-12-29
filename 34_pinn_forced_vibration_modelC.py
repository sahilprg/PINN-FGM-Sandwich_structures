import os
import config as _cfg
import math
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

torch.manual_seed(42)
np.random.seed(42)

BASE_DIR = str(_cfg.BASE_DIR)
HARM_UNI_CSV = os.path.join(BASE_DIR, "results", "ansys_harmonic_modelC_0p5mm", "modelC_0p5mm_harmonic_frf_curves.csv")
HARM_UNI_SUM = os.path.join(BASE_DIR, "results", "ansys_harmonic_modelC_0p5mm", "modelC_0p5mm_harmonic_summary.csv")
HARM_OFF_CSV = os.path.join(BASE_DIR, "results", "ansys_harmonic_offcenter_modelC_0p5mm", "modelC_0p5mm_harmonic_offcenter_frf_curves.csv")
TRANS_HIS_CSV = os.path.join(BASE_DIR, "results", "ansys_transient_modelC_0p5mm", "modelC_0p5mm_transient_history.csv")
TRANS_SUM_CSV = os.path.join(BASE_DIR, "results", "ansys_transient_modelC_0p5mm", "modelC_0p5mm_transient_summary.csv")

OUT_DIR = os.path.join(BASE_DIR, "results", "pinn_forced_vibration_modelC")
FIG_DIR = os.path.join(BASE_DIR, "paper_figures")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

for path in [HARM_UNI_CSV, HARM_UNI_SUM, HARM_OFF_CSV, TRANS_HIS_CSV, TRANS_SUM_CSV]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing required verified ANSYS CSV: {path}")


# ==============================================================================
# MODELS
# ==============================================================================
class HarmonicTransferPINN(nn.Module):
    """
    Physics-embedded modal transfer-function PINN:
        H(f, zeta) = c_res + sum_m [ alpha_m / (1 - (f/f_m)^2 + i*2*zeta*(f/f_m)) ]
    Learns log-space corrections to intact 22-layer FSDT modal priors f_priors
    and modal compliance residues alpha_m (positive via softplus for passive driving-point FRFs).
    """
    def __init__(self, f_priors, a_init, positive_residues=False, c_res_init=0.0):
        super().__init__()
        self.register_buffer("f_priors", torch.tensor(f_priors, dtype=torch.float64))
        self.positive_residues = positive_residues
        self.delta_log_f = nn.Parameter(torch.zeros(len(f_priors), dtype=torch.float64))
        if positive_residues:
            a_pos = np.maximum(np.asarray(a_init, dtype=np.float64), 1e-3)
            self.raw_alpha = nn.Parameter(torch.tensor(np.log(np.expm1(a_pos)), dtype=torch.float64))
        else:
            self.raw_alpha = nn.Parameter(torch.tensor(np.asarray(a_init, dtype=np.float64), dtype=torch.float64))
        self.c_res = nn.Parameter(torch.tensor(float(c_res_init), dtype=torch.float64))

    def get_params(self):
        freqs = self.f_priors * torch.exp(self.delta_log_f)
        alphas = torch.nn.functional.softplus(self.raw_alpha) if self.positive_residues else self.raw_alpha
        return freqs, alphas, self.c_res

    def forward_complex(self, f_hz, zeta):
        freqs, alphas, c_res = self.get_params()
        r = f_hz / freqs.unsqueeze(0)
        denom_re = 1.0 - r * r
        denom_im = 2.0 * zeta * r
        denom_sq = denom_re * denom_re + denom_im * denom_im
        H_re = c_res + torch.sum(alphas.unsqueeze(0) * denom_re / denom_sq, dim=1)
        H_im = torch.sum(-alphas.unsqueeze(0) * denom_im / denom_sq, dim=1)
        return H_re, H_im

    def forward(self, f_hz, zeta):
        H_re, H_im = self.forward_complex(f_hz, zeta)
        return torch.sqrt(H_re * H_re + H_im * H_im + 1e-18)


class PlainFRFMLP(nn.Module):
    """Standard data-driven MLP baseline (64-64-32 tanh) mapping (f, log zeta) -> log|w|."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 32), nn.Tanh(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class TransientODEPINN(nn.Module):
    """
    Pure physics-driven Hard-IC Transient ODE-PINN (ZERO ANSYS transient training points):
        y''(tau) + 2*zeta*y'(tau) + y(tau) = 1,  y(0) = 0,  y'(0) = 0
    Hard-IC envelope (1 - exp(-tau))^2 guarantees exact rest initial conditions identically.
    """
    def __init__(self, tau_max: float, hidden: int = 48):
        super().__init__()
        self.tau_max = float(tau_max)
        self.net = nn.Sequential(
            nn.Linear(6, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, tau, zeta):
        tau_norm = tau / self.tau_max
        zeta_norm = (zeta - 0.03) / 0.025
        decay_arg = tau * zeta
        feats = torch.cat([
            tau_norm, zeta_norm, decay_arg,
            torch.sin(tau), torch.cos(tau), torch.sin(2.0 * tau)
        ], dim=-1)
        env = (1.0 - torch.exp(-tau)) ** 2
        return env * (1.0 + self.net(feats))


def frf_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    r2_lin = 1.0 - np.sum((y_pred - y_true) ** 2) / np.sum((y_true - np.mean(y_true)) ** 2)
    lt, lp = np.log10(np.maximum(y_true, 1e-12)), np.log10(np.maximum(y_pred, 1e-12))
    r2_log = 1.0 - np.sum((lp - lt) ** 2) / np.sum((lt - np.mean(lt)) ** 2)
    mape = np.mean(np.abs((y_pred - y_true) / np.maximum(y_true, 1e-12))) * 100.0
    pk_err = (np.max(y_pred) - np.max(y_true)) / np.max(y_true) * 100.0
    return r2_lin, r2_log, mape, pk_err


def train_plain_mlp_frf(f_tr, z_tr, y_tr, f_te, z_te):
    def make_x(f_arr, z_arr):
        return np.column_stack([(f_arr - 9000.0) / 5500.0, (np.log(z_arr) - math.log(0.02)) / 0.8])

    x_tr = torch.tensor(make_x(f_tr, z_tr), dtype=torch.float32)
    y_log_tr = torch.tensor(np.log(y_tr), dtype=torch.float32)
    y_mean, y_std = float(y_log_tr.mean()), float(y_log_tr.std()) + 1e-8
    y_norm = (y_log_tr - y_mean) / y_std

    mlp = PlainFRFMLP()
    opt = torch.optim.AdamW(mlp.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=2000, eta_min=1e-4)
    for _ in range(2000):
        opt.zero_grad()
        loss = torch.mean((mlp(x_tr) - y_norm) ** 2)
        loss.backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        x_te = torch.tensor(make_x(f_te, z_te), dtype=torch.float32)
        pred_te = np.exp(mlp(x_te).numpy() * y_std + y_mean)
    return pred_te


def train_harmonic_pinn(f_tr, z_tr, y_tr, f_priors, a_init, w_stat_target, positive_residues, c_res_init=0.0):
    pinn = HarmonicTransferPINN(f_priors, a_init, positive_residues=positive_residues, c_res_init=c_res_init)
    f_t = torch.tensor(f_tr.reshape(-1, 1), dtype=torch.float64)
    z_t = torch.tensor(z_tr.reshape(-1, 1), dtype=torch.float64)
    log_y_t = torch.log(torch.tensor(y_tr, dtype=torch.float64))

    def compute_loss():
        pred = pinn(f_t, z_t)
        loss_data = torch.mean((torch.log(pred) - log_y_t) ** 2)
        _, alphas, c_res = pinn.get_params()
        # Static asymptote constraint (f -> 0): |sum(alpha_m) + c_res| = w_stat_target
        loss_stat = ((torch.abs(torch.sum(alphas) + c_res) - w_stat_target) / w_stat_target) ** 2
        return loss_data + 0.10 * loss_stat

    opt = torch.optim.Adam(pinn.parameters(), lr=2e-2)
    for _ in range(1500):
        opt.zero_grad()
        loss = compute_loss()
        loss.backward()
        opt.step()

    opt_l = torch.optim.LBFGS(pinn.parameters(), lr=1.0, max_iter=350, line_search_fn="strong_wolfe")
    def closure():
        opt_l.zero_grad()
        loss = compute_loss()
        loss.backward()
        return loss
    opt_l.step(closure)
    return pinn


# ==============================================================================
# PART A: UNIFORM HARMONIC PRESSURE FRF PINN vs PLAIN MLP (Unseen zeta = 2%)
# ==============================================================================
print("=== PART A: UNIFORM PRESSURE HARMONIC PINN vs PLAIN MLP (Train: 1%, 5% | Test: 2%) ===")
df_uni = pd.read_csv(HARM_UNI_CSV)
df_uni_sum = pd.read_csv(HARM_UNI_SUM)
w_stat_uni = float(df_uni_sum["w_static_um"].iloc[0])

tr_u = df_uni[df_uni["zeta"].isin([0.01, 0.05])]
te_u = df_uni[np.isclose(df_uni["zeta"], 0.02)].sort_values("freq_Hz")

# Intact 22-layer FSDT priors for symmetric modes (1,1) and (1,3)+(3,1) + residual high mode
pinn_uni = train_harmonic_pinn(
    tr_u["freq_Hz"].values, tr_u["zeta"].values, tr_u["amp_um"].values,
    f_priors=[3226.4, 15802.8],
    a_init=[1.02 * w_stat_uni, -0.025 * w_stat_uni],
    w_stat_target=w_stat_uni,
    positive_residues=False,
    c_res_init=0.005 * w_stat_uni,
)
with torch.no_grad():
    f_te_u = torch.tensor(te_u["freq_Hz"].values.reshape(-1, 1), dtype=torch.float64)
    z_te_u = torch.full_like(f_te_u, 0.02)
    pred_uni_pinn = pinn_uni(f_te_u, z_te_u).numpy()
    freqs_u, alphas_u, cres_u = pinn_uni.get_params()

pred_uni_mlp = train_plain_mlp_frf(
    tr_u["freq_Hz"].values, tr_u["zeta"].values, tr_u["amp_um"].values,
    te_u["freq_Hz"].values, te_u["zeta"].values,
)

m_uni_pinn = frf_metrics(te_u["amp_um"].values, pred_uni_pinn)
m_uni_mlp = frf_metrics(te_u["amp_um"].values, pred_uni_mlp)
print(f"  Learned symmetric frequencies: f1 = {freqs_u[0].item():.2f} Hz (ANSYS: 3143.12), f6 = {freqs_u[1].item():.2f} Hz (ANSYS: 16036.83)")
print(f"  Harmonic PINN (unseen 2%): R2(lin)={m_uni_pinn[0]:.6f} | R2(log)={m_uni_pinn[1]:.6f} | MAPE={m_uni_pinn[2]:.3f}% | Peak err={m_uni_pinn[3]:+.3f}%")
print(f"  Plain MLP     (unseen 2%): R2(lin)={m_uni_mlp[0]:.6f} | R2(log)={m_uni_mlp[1]:.6f} | MAPE={m_uni_mlp[2]:.3f}% | Peak err={m_uni_mlp[3]:+.3f}%")


# ==============================================================================
# PART B: OFF-CENTRE MULTI-MODE HARMONIC FRF PINN vs PLAIN MLP (Unseen zeta = 2%)
# ==============================================================================
print("\n=== PART B: OFF-CENTRE MULTI-MODE HARMONIC PINN vs PLAIN MLP (Train: 1%, 5% | Test: 2%) ===")
df_off = pd.read_csv(HARM_OFF_CSV)
tr_o = df_off[df_off["zeta"].isin([0.01, 0.05])]
te_o = df_off[np.isclose(df_off["zeta"], 0.02)].sort_values("freq_Hz")

w_dp_100 = float(te_o["DP_amp_um"].iloc[0])
w_tp_100 = float(te_o["TP_amp_um"].iloc[0])

# Intact FSDT priors for Modes 1, 2/3, 4, split 5 & 6, plus 1 effective residual pole for modes > 18 kHz
f_priors_off = [3226.4, 8003.1, 12706.6, 15802.8 * 0.96, 15802.8 * 1.03, 24000.0]

# Driving Point (DP): physical passivity requires strictly positive modal residues (alpha_m > 0)
pinn_dp = train_harmonic_pinn(
    tr_o["freq_Hz"].values, tr_o["zeta"].values, tr_o["DP_amp_um"].values,
    f_priors=f_priors_off,
    a_init=np.array([0.55, 0.25, 0.10, 0.02, 0.03, 0.03]) * w_dp_100,
    w_stat_target=w_dp_100,
    positive_residues=True,
    c_res_init=0.02 * w_dp_100,
)
with torch.no_grad():
    f_te_o = torch.tensor(te_o["freq_Hz"].values.reshape(-1, 1), dtype=torch.float64)
    z_te_o = torch.full_like(f_te_o, 0.02)
    pred_dp_pinn = pinn_dp(f_te_o, z_te_o).numpy()
    freqs_dp, alphas_dp, cres_dp = pinn_dp.get_params()

pred_dp_mlp = train_plain_mlp_frf(
    tr_o["freq_Hz"].values, tr_o["zeta"].values, tr_o["DP_amp_um"].values,
    te_o["freq_Hz"].values, te_o["zeta"].values,
)

m_dp_pinn = frf_metrics(te_o["DP_amp_um"].values, pred_dp_pinn)
m_dp_mlp = frf_metrics(te_o["DP_amp_um"].values, pred_dp_mlp)
print("  Learned DP frequencies (Modes 1, 2/3, 4, 5, 6):", np.round(freqs_dp[:5].numpy(), 2))
print("  ANSYS modal basis      (Modes 1, 2/3, 4, 5, 6): [ 3143.12  7733.01 12267.67 15140.61 16036.83]")
print(f"  Off-Centre DP PINN (unseen 2%): R2(lin)={m_dp_pinn[0]:.6f} | R2(log)={m_dp_pinn[1]:.6f} | MAPE={m_dp_pinn[2]:.3f}% | Peak1 err={m_dp_pinn[3]:+.3f}%")
print(f"  Off-Centre DP MLP  (unseen 2%): R2(lin)={m_dp_mlp[0]:.6f} | R2(log)={m_dp_mlp[1]:.6f} | MAPE={m_dp_mlp[2]:.3f}% | Peak1 err={m_dp_mlp[3]:+.3f}%")


# ==============================================================================
# PART C: PURE PHYSICS HARD-IC TRANSIENT STEP-LOAD ODE-PINN (ZERO ANSYS DATA)
# ==============================================================================
print("\n=== PART C: HARD-IC TRANSIENT STEP-LOAD ODE-PINN (ZERO ANSYS TRANSIENT DATA) ===")
df_tr_his = pd.read_csv(TRANS_HIS_CSV)
df_tr_sum = pd.read_csv(TRANS_SUM_CSV)
w_stat_tr = float(df_tr_sum["w_static_um"].iloc[0])
f1_hz = 3143.12
w1_rad = 2.0 * math.pi * f1_hz
T_END = 2.0e-3
TAU_MAX = w1_rad * T_END

t0 = time.time()
ode_pinn = TransientODEPINN(tau_max=TAU_MAX, hidden=48)

tau_grid = np.linspace(1e-4, TAU_MAX, 160)
zeta_grid = np.linspace(0.005, 0.06, 9)
TT, ZZ = np.meshgrid(tau_grid, zeta_grid, indexing="ij")
tau_col = torch.tensor(TT.reshape(-1, 1), dtype=torch.float32, requires_grad=True)
zeta_col = torch.tensor(ZZ.reshape(-1, 1), dtype=torch.float32)

def ode_loss_fn():
    y = ode_pinn(tau_col, zeta_col)
    dy = torch.autograd.grad(y, tau_col, grad_outputs=torch.ones_like(y), create_graph=True)[0]
    d2y = torch.autograd.grad(dy, tau_col, grad_outputs=torch.ones_like(dy), create_graph=True)[0]
    res = d2y + 2.0 * zeta_col * dy + y - 1.0
    w_causal = 1.0 + 2.0 * torch.exp(-tau_col / 6.0)
    return torch.mean(w_causal * (res ** 2))

opt_a = torch.optim.Adam(ode_pinn.parameters(), lr=5e-3)
sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=600, eta_min=2e-4)
for _ in range(600):
    opt_a.zero_grad()
    loss = ode_loss_fn()
    loss.backward()
    opt_a.step()
    sched_a.step()

opt_l = torch.optim.LBFGS(ode_pinn.parameters(), lr=1.0, max_iter=300, history_size=50, line_search_fn="strong_wolfe")
def ode_closure():
    opt_l.zero_grad()
    loss = ode_loss_fn()
    loss.backward()
    return loss
final_ode_mse = float(opt_l.step(ode_closure))
print(f"  Trained pure ODE-PINN in {time.time() - t0:.2f} s | Final ODE residual MSE = {final_ode_mse:.3e}")

trans_rows = []
trans_preds = {}
with torch.no_grad():
    for zeta in [0.01, 0.02, 0.05]:
        sub = df_tr_his[np.isclose(df_tr_his["zeta"], zeta)].sort_values("time_ms")
        t_ms = sub["time_ms"].values
        w_ans = sub["w_um"].values
        tau_ev = torch.tensor((w1_rad * t_ms * 1e-3).reshape(-1, 1), dtype=torch.float32)
        z_ev = torch.full_like(tau_ev, zeta)
        w_pinn = ode_pinn(tau_ev, z_ev).numpy().ravel() * w_stat_tr
        trans_preds[zeta] = (t_ms, w_ans, w_pinn)

        r2 = 1.0 - np.sum((w_pinn - w_ans) ** 2) / np.sum((w_ans - np.mean(w_ans)) ** 2)
        rmse = float(np.sqrt(np.mean((w_pinn - w_ans) ** 2)))
        pk_ans, pk_pinn = float(np.max(w_ans)), float(np.max(w_pinn))
        t_pk_ans = float(t_ms[np.argmax(w_ans)])
        t_pk_pinn = float(t_ms[np.argmax(w_pinn)])
        dlf_ans, dlf_pinn = pk_ans / w_stat_tr, pk_pinn / w_stat_tr
        dlf_err_pct = (dlf_pinn - dlf_ans) / dlf_ans * 100.0
        trans_rows.append((zeta, r2, rmse, pk_ans, pk_pinn, t_pk_ans, t_pk_pinn, dlf_ans, dlf_pinn, dlf_err_pct))
        print(
            f"  zeta={zeta*100:4.1f}% vs 0.5mm ANSYS | R2={r2:.5f} | RMSE={rmse:.3f} um | "
            f"Peak PINN={pk_pinn:.3f} vs ANSYS={pk_ans:.3f} um (DLF err={dlf_err_pct:+.2f}%) | "
            f"t_pk={t_pk_pinn:.4f} vs {t_pk_ans:.4f} ms | w(0)={w_pinn[0]:.6f}"
        )


# ==============================================================================
# SAVE SUMMARY CSVs & PUBLICATION FIGURES (fig18 & fig19)
# ==============================================================================
harm_sum_df = pd.DataFrame([
    {"Case": "Uniform_FRF_Unseen_2pct", "Model": "Modal_Param_ID", "R2_lin": m_uni_pinn[0], "R2_log": m_uni_pinn[1], "MAPE_pct": m_uni_pinn[2], "Peak1_err_pct": m_uni_pinn[3]},
    {"Case": "Uniform_FRF_Unseen_2pct", "Model": "Plain_MLP",     "R2_lin": m_uni_mlp[0],  "R2_log": m_uni_mlp[1],  "MAPE_pct": m_uni_mlp[2],  "Peak1_err_pct": m_uni_mlp[3]},
    {"Case": "OffCentre_DP_Unseen_2pct","Model": "Modal_Param_ID", "R2_lin": m_dp_pinn[0],  "R2_log": m_dp_pinn[1],  "MAPE_pct": m_dp_pinn[2],  "Peak1_err_pct": m_dp_pinn[3]},
    {"Case": "OffCentre_DP_Unseen_2pct","Model": "Plain_MLP",     "R2_lin": m_dp_mlp[0],   "R2_log": m_dp_mlp[1],   "MAPE_pct": m_dp_mlp[2],   "Peak1_err_pct": m_dp_mlp[3]},
])
harm_sum_csv = os.path.join(OUT_DIR, "pinn_harmonic_unseen2pct_verification.csv")
harm_sum_df.to_csv(harm_sum_csv, index=False)

trans_sum_df = pd.DataFrame(
    trans_rows,
    columns=["zeta", "R2", "RMSE_um", "Peak_ANSYS_um", "Peak_PINN_um", "t_pk_ANSYS_ms", "t_pk_PINN_ms", "DLF_ANSYS", "DLF_PINN", "DLF_err_pct"]
)
trans_sum_csv = os.path.join(OUT_DIR, "pinn_transient_ode_verification.csv")
trans_sum_df.to_csv(trans_sum_csv, index=False)

# Figure 18: Harmonic Modal-Param ID Surrogate vs Plain MLP on unseen zeta = 2%
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.2, 6.8), sharex=True)
ax1.semilogy(te_u["freq_Hz"] / 1000.0, te_u["amp_um"], "k-", lw=2.2, label="ANSYS 0.5 mm (unseen $\\zeta=2\\%$)")
ax1.semilogy(te_u["freq_Hz"] / 1000.0, pred_uni_pinn, "r--", lw=1.6, label=f"Modal-Param ID Surrogate (MAPE = {m_uni_pinn[2]:.2f}\\%)")
ax1.semilogy(te_u["freq_Hz"] / 1000.0, pred_uni_mlp, color="#1f77b4", ls=":", lw=1.6, label=f"Plain MLP (MAPE = {m_uni_mlp[2]:.1f}\\%, Peak err = {m_uni_mlp[3]:+.1f}\\%)")
ax1.set_ylabel(r"Uniform FRF $|w|$ ($\mu$m)", fontsize=10)
ax1.set_title(r"Zero-Shot $\zeta = 2\%$ Harmonic FRF Verification: Modal-Param ID Surrogate vs. Plain MLP", fontsize=10.5)
ax1.grid(True, which="both", ls=":", alpha=0.5)
ax1.legend(loc="upper right", fontsize=8.5)

ax2.semilogy(te_o["freq_Hz"] / 1000.0, te_o["DP_amp_um"], "k-", lw=2.2, label="ANSYS 0.5 mm DP (unseen $\\zeta=2\\%$)")
ax2.semilogy(te_o["freq_Hz"] / 1000.0, pred_dp_pinn, "r--", lw=1.6, label=f"Modal-Param ID Surrogate (MAPE = {m_dp_pinn[2]:.2f}\\%)")
ax2.semilogy(te_o["freq_Hz"] / 1000.0, pred_dp_mlp, color="#1f77b4", ls=":", lw=1.6, label=f"Plain MLP (MAPE = {m_dp_mlp[2]:.1f}\\%, Peak1 err = {m_dp_mlp[3]:+.1f}\\%)")
ax2.set_xlabel("Excitation Frequency $f$ (kHz)", fontsize=10.5)
ax2.set_ylabel(r"Off-Centre DP $|w|$ ($\mu$m)", fontsize=10)
ax2.set_xlim(0.0, 18.0)
ax2.grid(True, which="both", ls=":", alpha=0.5)
ax2.legend(loc="lower left", fontsize=8.5)

plt.tight_layout()
fig18_path = os.path.join(FIG_DIR, "fig18_pinn_harmonic_uniform_offcenter.png")
plt.savefig(fig18_path, dpi=300)
plt.close(fig)

# Figure 19: Pure Physics Hard-IC Transient ODE-PINN vs 0.5 mm ANSYS
fig, axes = plt.subplots(3, 1, figsize=(8.0, 7.0), sharex=True)
colors = {0.01: "#d62728", 0.02: "#1f77b4", 0.05: "#2ca02c"}
for ax, zeta, row in zip(axes, [0.01, 0.02, 0.05], trans_rows):
    t_ms, w_ans, w_pinn = trans_preds[zeta]
    ax.plot(t_ms, w_ans, "k-", lw=2.0, label=f"ANSYS 0.5 mm ($\\zeta={zeta*100:.0f}\\%$, DLF={row[7]:.3f})")
    ax.plot(t_ms, w_pinn, color=colors[zeta], ls="--", lw=1.7, label=f"Pure ODE-PINN (0 data, $R^2$={row[1]:.4f}, DLF={row[8]:.3f})")
    ax.axhline(w_stat_tr, color="gray", ls=":", lw=0.9)
    ax.set_ylabel(r"$w(t)$ ($\mu$m)", fontsize=9.5)
    ax.set_ylim(0.0, 30.5)
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=8.5)

axes[0].set_title("Pure Physics Hard-IC Transient ODE-PINN vs. 0.5 mm ANSYS (500 N Sudden Step Load)", fontsize=10.5)
axes[-1].set_xlabel("Time $t$ (ms)", fontsize=10.5)
axes[-1].set_xlim(0.0, 2.0)
plt.tight_layout()
fig19_path = os.path.join(FIG_DIR, "fig19_pinn_transient_step.png")
plt.savefig(fig19_path, dpi=300)
plt.close(fig)

print(f"\nSaved figures -> {fig18_path} & {fig19_path}")
print(f"Saved CSVs    -> {harm_sum_csv} & {trans_sum_csv}")