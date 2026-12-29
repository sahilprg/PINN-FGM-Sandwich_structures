import os
import config as _cfg
import math
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# =============================================================================
# ELSEVIER JOURNAL TYPOGRAPHY (Times New Roman, 300 DPI)
# =============================================================================
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.titlesize": 10,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.linewidth": 0.8,
})

RESULTS_DIR = str(_cfg.RESULTS_DIR)
FIG_DIR = str(_cfg.FIG_DIR)
os.makedirs(FIG_DIR, exist_ok=True)

E_AL, NU_AL, RHO_AL = 70e9, 0.30, 2707.0
E_CER, NU_CER, RHO_CER = 380e9, 0.30, 3800.0
BC_LIST = ["CCCC", "SCSC", "CSCS", "SSSS", "CFCF", "CFFF"]
CONFIG_CORE_FRAC = {
    "101": 0.0 / 2.0, "212": 1.0 / 5.0, "111": 1.0 / 3.0,
    "121": 2.0 / 4.0, "161": 6.0 / 8.0, "181": 8.0 / 10.0,
}


def asym_E_gpa(z_norm, core_frac, n):
    t2, t3 = -0.5 * core_frac, 0.5 * core_frac
    if z_norm < t2:
        v = 0.0
    elif z_norm > t3:
        v = 1.0
    else:
        if t3 <= t2:
            v = 1.0 if z_norm >= 0.0 else 0.0
        elif n <= 0.0:
            v = 1.0
        else:
            v = ((z_norm - t2) / (t3 - t2)) ** n
    return (E_AL + (E_CER - E_AL) * v) / 1e9


# -----------------------------------------------------------------------------
# FIG 1: Sandwich Layup Schematics (Symmetric vs Asymmetric) + 6 BCs
# -----------------------------------------------------------------------------
def make_fig01_schematics():
    fig = plt.figure(figsize=(10.5, 4.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.1, 1.3], wspace=0.28)

    # Panel (a): Symmetric SFGM (Models A, B1, B2)
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.add_patch(patches.Rectangle((0.1, 0.72), 0.8, 0.18, fc="#d9e6f2", ec="black", lw=1.0))
    ax0.add_patch(patches.Rectangle((0.1, 0.28), 0.8, 0.44, fc="#f2d9d9", ec="black", lw=1.0))
    ax0.add_patch(patches.Rectangle((0.1, 0.10), 0.8, 0.18, fc="#d9e6f2", ec="black", lw=1.0))
    ax0.axhline(0.50, xmin=0.05, xmax=0.95, color="black", ls="--", lw=0.9)
    ax0.text(0.50, 0.81, "Top Face (Al / Graded FGM)", ha="center", va="center", fontsize=8.5, fontweight="bold")
    ax0.text(0.50, 0.54, "Homogeneous Core\n(PE-Wax or $\\mathrm{Al_2O_3}$)", ha="center", va="center", fontsize=8.5, fontweight="bold")
    ax0.text(0.50, 0.19, "Bottom Face (Al / Graded FGM)", ha="center", va="center", fontsize=8.5, fontweight="bold")
    ax0.text(0.92, 0.51, "$z_0 = 0$", fontsize=8.5, va="bottom")
    ax0.text(0.02, 0.90, "$+h/2$", fontsize=8); ax0.text(0.02, 0.10, "$-h/2$", fontsize=8)
    ax0.set_xlim(0, 1.08); ax0.set_ylim(0, 1.02); ax0.axis("off")
    ax0.set_title("(a) Symmetric SFGM (Models A, B1, B2)", fontweight="bold")

    # Panel (b): Asymmetric FGM-Core (Model C)
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.add_patch(patches.Rectangle((0.1, 0.72), 0.8, 0.18, fc="#f4c2c2", ec="black", lw=1.0))
    # Smooth gradient in core
    grad = np.linspace(0, 1, 256).reshape(-1, 1)
    ax1.imshow(grad, aspect="auto", cmap="coolwarm", extent=[0.1, 0.9, 0.28, 0.72], origin="lower", alpha=0.55)
    ax1.add_patch(patches.Rectangle((0.1, 0.28), 0.8, 0.44, fc="none", ec="black", lw=1.0))
    ax1.add_patch(patches.Rectangle((0.1, 0.10), 0.8, 0.18, fc="#cfe2f3", ec="black", lw=1.0))
    ax1.axhline(0.50, xmin=0.05, xmax=0.95, color="grey", ls=":", lw=0.9)
    ax1.axhline(0.62, xmin=0.05, xmax=0.95, color="#b22222", ls="--", lw=1.1)
    ax1.text(0.50, 0.81, "Top Face: Pure $\\mathrm{Al_2O_3}$ (380 GPa)", ha="center", va="center", fontsize=8.2, fontweight="bold")
    ax1.text(0.50, 0.46, "Power-Law Graded Core\n(20 Sub-layers: $\\mathrm{Al} \\to \\mathrm{Al_2O_3}$)", ha="center", va="center", fontsize=8.0, fontweight="bold")
    ax1.text(0.50, 0.19, "Bottom Face: Pure Al (70 GPa)", ha="center", va="center", fontsize=8.2, fontweight="bold")
    ax1.text(0.91, 0.63, "$z_0 = B/A > 0$", fontsize=8.0, color="#b22222", fontweight="bold")
    ax1.text(0.91, 0.49, "$z=0$", fontsize=7.8, color="grey")
    ax1.set_xlim(0, 1.15); ax1.set_ylim(0, 1.02); ax1.axis("off")
    ax1.set_title("(b) Asymmetric FGM-Core (Model C)", fontweight="bold")

    # Panel (c): 6 Boundary Conditions with Central Cut-out
    ax2 = fig.add_subplot(gs[0, 2])
    bc_defs = [
        ("CCCC", ("C", "C", "C", "C")), ("SCSC", ("S", "C", "S", "C")), ("CSCS", ("C", "S", "C", "S")),
        ("SSSS", ("S", "S", "S", "S")), ("CFCF", ("C", "F", "C", "F")), ("CFFF", ("C", "F", "F", "F")),
    ]
    ax2.set_xlim(0, 3.2); ax2.set_ylim(0, 2.3); ax2.axis("off")
    ax2.set_title("(c) Six Investigated Boundary Conditions", fontweight="bold")
    for idx, (name, edges) in enumerate(bc_defs):
        col, row = idx % 3, 1 - (idx // 3)
        x0, y0 = 0.15 + col * 1.05, 0.25 + row * 1.05
        w, h = 0.72, 0.65
        ax2.add_patch(patches.Rectangle((x0, y0), w, h, fc="#e8f0e8", ec="none"))
        ax2.add_patch(patches.Circle((x0 + w / 2, y0 + h / 2), 0.12, fc="white", ec="black", lw=0.8))
        # edges: x0(left), y0(bottom), xa(right), yb(top)
        coords = [((x0, y0), (x0, y0 + h)), ((x0, y0), (x0 + w, y0)),
                  ((x0 + w, y0), (x0 + w, y0 + h)), ((x0, y0 + h), (x0 + w, y0 + h))]
        for (p1, p2), c in zip(coords, edges):
            if c == "C":
                ax2.plot([p1[0], p2[0]], [p1[1], p2[1]], color="black", lw=2.8)
            elif c == "S":
                ax2.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#1f77b4", lw=1.4, ls="--")
            else:
                ax2.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#cccccc", lw=0.8, ls=":")
        ax2.text(x0 + w / 2, y0 - 0.16, name, ha="center", va="center", fontsize=8.5, fontweight="bold")
    ax2.text(1.6, 0.02, "Solid Black = Clamped (C)   |   Dashed Blue = Simply Supported (S)   |   Dotted = Free (F)",
             ha="center", fontsize=7.3)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig01_plate_schematics.png"), bbox_inches="tight")
    plt.close()


# -----------------------------------------------------------------------------
# FIG 2: 6-Panel E(z) Through-Thickness Variation (Model C, mirrors Singh Fig. 2)
# -----------------------------------------------------------------------------
def make_fig02_Ez_profiles():
    z_norm = np.linspace(-0.5, 0.5, 400)
    n_vals = [0.2, 0.5, 1.0, 2.0, 5.0, 10.0]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]

    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.2), sharey=True)
    for ax, (cfg, cf) in zip(axes.ravel(), CONFIG_CORE_FRAC.items()):
        for nv, col in zip(n_vals, colors):
            E_vals = [asym_E_gpa(zn, cf, nv) for zn in z_norm]
            ax.plot(E_vals, z_norm, lw=1.5, color=col, label=f"$n={nv}$")
        ax.axhline(0.5 * cf, color="grey", ls=":", lw=0.8)
        ax.axhline(-0.5 * cf, color="grey", ls=":", lw=0.8)
        ax.set_title(f"Configuration ({cfg}) — Core = {int(round(cf*100))}%", fontweight="bold")
        ax.set_xlabel("$E(z)$ (GPa)")
        ax.set_xlim(40, 410)
        ax.grid(True, alpha=0.25)
    axes[0, 0].set_ylabel("$z/h$")
    axes[1, 0].set_ylabel("$z/h$")
    axes[0, 0].legend(loc="lower right", frameon=True, ncol=2, fontsize=7.2)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig02_Ez_profiles_6configs.png"), bbox_inches="tight")
    plt.close()


# -----------------------------------------------------------------------------
# FIG 3: Fine-24 vs 0.5 mm (125,621-Node) Validation Across All 6 BCs
# -----------------------------------------------------------------------------
def make_fig03_mesh_validation():
    df_0p5 = pd.read_csv(os.path.join(RESULTS_DIR, "24_modelC_0p5mm_6BC_baseline.csv")).set_index("BC").loc[BC_LIST]
    df_f24 = pd.read_csv(os.path.join(RESULTS_DIR, "19_modelC_verification.csv")).tail(6).set_index("BC").loc[BC_LIST]

    x = np.arange(len(BC_LIST))
    w = 0.34
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))

    axes[0].bar(x - w / 2, df_f24["f1_Hz"], width=w, color="#4c78a8", label="Fine-24 (1,104 elem / 3,456 nodes)")
    axes[0].bar(x + w / 2, df_0p5["f1_Hz"], width=w, color="#e45756", label="0.5 mm Ultra-Fine (41,571 elem / 125,621 nodes)")
    axes[0].set_xticks(x); axes[0].set_xticklabels(BC_LIST)
    axes[0].set_ylabel("Fundamental Frequency $f_1$ (Hz)")
    axes[0].set_title("(a) Frequency Agreement (Max Diff: 0.007%)", fontweight="bold")
    axes[0].legend(fontsize=7.8); axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(x - w / 2, df_f24["Top_Al2O3_MPa"], width=w, color="#54a24b", label="Fine-24 Top $\\mathrm{Al_2O_3}$ Stress")
    axes[1].bar(x + w / 2, df_0p5["Top_Al2O3_MPa"], width=w, color="#f58518", label="0.5 mm Top $\\mathrm{Al_2O_3}$ Stress")
    axes[1].set_yscale("log")
    axes[1].set_xticks(x); axes[1].set_xticklabels(BC_LIST)
    axes[1].set_ylabel("Peak Top-Surface von Mises Stress (MPa, log)")
    axes[1].set_title("(b) Stress Convergence & Clamped-Free Corner Singularity", fontweight="bold")
    axes[1].legend(fontsize=7.8); axes[1].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig03_mesh_convergence_0p5mm.png"), bbox_inches="tight")
    plt.close()


# -----------------------------------------------------------------------------
# FIG 4: Mindlin-PINN Architecture Schematic (mirrors Singh Fig. 5)
# -----------------------------------------------------------------------------
def make_fig04_pinn_architecture():
    fig, ax = plt.subplots(figsize=(10.2, 3.8))
    ax.set_xlim(0, 10.5); ax.set_ylim(0, 4.2); ax.axis("off")

    boxes = [
        (0.2, 1.3, 1.8, 1.8, "#e8f1fa", "Input Features\n($a/b, D/\\min(a,b),$\n$h/\\min(a,b), n,$\nBC, $D_{\\mathrm{eff}}, S_{\\mathrm{eff}}, z_0$)"),
        (2.5, 2.3, 2.0, 1.4, "#fef2e0", "Residual MLP\n(64 $\\to$ 64 $\\to$ 32)\nTanh Activations\nLog-Residual $\\Delta\\hat{y}$"),
        (2.5, 0.4, 2.0, 1.3, "#e9f5e9", "Mindlin-Reissner\nAnalytical Prior\n$\\log y_{\\mathrm{prior}}(D_{\\mathrm{eff}}, S_{\\mathrm{eff}}, z_0)$"),
        (5.1, 1.4, 1.5, 1.4, "#f3e8fa", "Log-Space\nFusion\n$\\hat{y} = \\exp(y_{\\mathrm{prior}} + \\Delta\\hat{y})$"),
        (7.2, 2.2, 2.9, 1.5, "#fde8e8", "5 Coupled Outputs\n$f_1$ (Hz), $w_{\\max}$ (mm),\n$\\sigma_{\\mathrm{top}}$ ($\\mathrm{Al_2O_3}$), $\\sigma_{\\mathrm{bot}}$ (Al), $\\varepsilon_{\\max}$"),
        (7.2, 0.3, 2.9, 1.4, "#fff8dc", "Physics Loss (320 Collocation)\n$\\mathcal{L}_{\\mathrm{data}} + \\lambda_1 \\mathcal{L}_{\\mathrm{asym\\,ratio}}$\n$+ \\lambda_2 \\mathcal{L}_{\\mathrm{Hooke}} + \\lambda_3 \\mathcal{L}_{\\mathrm{Rayleigh}}$"),
    ]
    for x, y, w, h, fc, txt in boxes:
        ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08", fc=fc, ec="black", lw=1.0))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.3)

    arrows = [
        ((2.05, 2.5), (2.45, 2.9)), ((2.05, 1.7), (2.45, 1.1)),
        ((4.55, 2.9), (5.05, 2.3)), ((4.55, 1.1), (5.05, 1.8)),
        ((6.65, 2.3), (7.15, 2.8)), ((6.65, 1.8), (7.15, 1.1)),
    ]
    for p1, p2 in arrows:
        ax.annotate("", xy=p2, xytext=p1, arrowprops=dict(arrowstyle="->", lw=1.2, color="black"))

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig04_pinn_architecture.png"), bbox_inches="tight")
    plt.close()


# -----------------------------------------------------------------------------
# FIG 5: 4-Panel Sparse-Data Learning Curves (Models A, B1, B2, C)
# -----------------------------------------------------------------------------
def make_fig05_sparse_data():
    specs = [
        ("18_modelA_fine24_sparse.csv", "(a) Model A: Homo Al/PE-Wax"),
        ("18_modelB1_fine24_sparse.csv", "(b) Model B1: Graded Al/PE-Wax"),
        ("18_modelB2_fine24_sparse.csv", "(c) Model B2: Graded Al/$\\mathrm{Al_2O_3}$"),
        ("21_modelC_fine24_sparse.csv", "(d) Model C: Asymmetric $\\mathrm{Al_2O_3}$/Core/Al"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.4))
    for ax, (fname, title) in zip(axes.ravel(), specs):
        df = pd.read_csv(os.path.join(RESULTS_DIR, fname))
        ax.plot(df["N_train"], df["ANN_Mean_MAPE_pct"], "o--", color="#d95f02", lw=1.8, ms=5, label="Plain ANN")
        ax.plot(df["N_train"], df["PINN_Mean_MAPE_pct"], "s-", color="#1b9e77", lw=2.0, ms=5, label="Mindlin-PINN")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Training Plates ($N_{\\mathrm{train}}$)")
        ax.set_ylabel("Mean Test MAPE (%)")
        ax.set_xticks(df["N_train"])
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig05_sparse_data_comparison.png"), bbox_inches="tight")
    plt.close()


# -----------------------------------------------------------------------------
# FIG 6: 4-Model Cross-Material Comparison Across All 6 BCs (100x100x5 mm, 500 N)
# -----------------------------------------------------------------------------
def make_fig06_cross_material():
    base = pd.read_csv(os.path.join(RESULTS_DIR, "17_fine24_baseline_comparison.csv"))
    mc = pd.read_csv(os.path.join(RESULTS_DIR, "24_modelC_0p5mm_6BC_baseline.csv")).set_index("BC").loc[BC_LIST]

    a_df = base[base["Model"] == "ModelA_Homo_Wax"].set_index("BC").loc[BC_LIST]
    b1_df = base[base["Model"] == "ModelB1_Graded_Wax"].set_index("BC").loc[BC_LIST]
    b2_df = base[base["Model"] == "ModelB2_Graded_Alumina"].set_index("BC").loc[BC_LIST]

    x = np.arange(len(BC_LIST))
    w = 0.20
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))

    axes[0].bar(x - 1.5*w, a_df["f1_Hz"], width=w, color="#4c78a8", label="Model A (Homo Al/Wax)")
    axes[0].bar(x - 0.5*w, b1_df["f1_Hz"], width=w, color="#54a24b", label="Model B1 (Sym FGM Al/Wax)")
    axes[0].bar(x + 0.5*w, b2_df["f1_Hz"], width=w, color="#9467bd", label="Model B2 (Sym FGM Al/$\\mathrm{Al_2O_3}$)")
    axes[0].bar(x + 1.5*w, mc["f1_Hz"], width=w, color="#e45756", label="Model C (Asym $\\mathrm{Al_2O_3}$/Core/Al)")
    axes[0].set_xticks(x); axes[0].set_xticklabels(BC_LIST)
    axes[0].set_ylabel("Fundamental Frequency $f_1$ (Hz)")
    axes[0].set_title("(a) Free-Vibration Frequency Across 4 Models", fontweight="bold")
    axes[0].legend(fontsize=7.3); axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(x - 1.5*w, a_df["w_max_mm"], width=w, color="#4c78a8", label="Model A")
    axes[1].bar(x - 0.5*w, b1_df["w_max_mm"], width=w, color="#54a24b", label="Model B1")
    axes[1].bar(x + 0.5*w, b2_df["w_max_mm"], width=w, color="#9467bd", label="Model B2")
    axes[1].bar(x + 1.5*w, mc["w_max_mm"], width=w, color="#e45756", label="Model C")
    axes[1].set_yscale("log")
    axes[1].set_xticks(x); axes[1].set_xticklabels(BC_LIST)
    axes[1].set_ylabel("Max Static Deflection $w_{\\max}$ (mm, log)")
    axes[1].set_title("(b) Static Deflection Under 500 N Uniform Load", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig06_cross_material_4models.png"), bbox_inches="tight")
    plt.close()


# -----------------------------------------------------------------------------
# FIG 7: Model C Power-Law Sweep (z0 Shift + Dual-Surface Stress Asymmetry)
# -----------------------------------------------------------------------------
def make_fig07_modelC_n_sweep():
    df = pd.read_csv(os.path.join(RESULTS_DIR, "19_modelC_verification.csv")).head(7)
    x_pos = np.arange(len(df))
    labels = [str(v) for v in df["n_grad"]]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9))
    ax1 = axes[0]
    l1 = ax1.plot(x_pos, df["f1_Hz"], "o-", color="#1f77b4", lw=2, label="Fundamental Frequency $f_1$ (Hz)")
    ax1.set_xticks(x_pos); ax1.set_xticklabels(labels)
    ax1.set_xlabel("Power-Law Exponent $n$")
    ax1.set_ylabel("Frequency $f_1$ (Hz)", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax1.grid(True, alpha=0.25)

    ax1b = ax1.twinx()
    l2 = ax1b.plot(x_pos, df["z0_mm"], "s--", color="#d62728", lw=2, label="Neutral Axis Shift $z_0$ (mm)")
    ax1b.set_ylabel("Neutral Axis Shift $z_0$ (mm)", color="#d62728")
    ax1b.tick_params(axis="y", labelcolor="#d62728")
    ax1.set_title("(a) Frequency & Neutral Axis Shift vs. $n$", fontweight="bold")
    lines = l1 + l2
    ax1.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=7.6)

    axes[1].plot(x_pos, df["Top_Al2O3_MPa"], "^-", color="#e45756", lw=2, label="Top Face: Pure $\\mathrm{Al_2O_3}$ Stress")
    axes[1].plot(x_pos, df["Bot_Al_MPa"], "v--", color="#4c78a8", lw=2, label="Bottom Face: Pure Al Stress")
    axes[1].set_xticks(x_pos); axes[1].set_xticklabels(labels)
    axes[1].set_xlabel("Power-Law Exponent $n$")
    axes[1].set_ylabel("Peak von Mises Stress (MPa)")
    axes[1].set_title("(b) Dual-Surface Stress Asymmetry (2.6$\\times$ Ratio)", fontweight="bold")
    axes[1].legend(frameon=True); axes[1].grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig07_modelC_n_sweep_dual_stress.png"), bbox_inches="tight")
    plt.close()


# -----------------------------------------------------------------------------
# FIG 8: Model C Unseen-Test Parity (Recomputed directly from saved .pt bundle)
# -----------------------------------------------------------------------------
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


def make_fig08_modelC_parity():
    df = pd.read_csv(os.path.join(RESULTS_DIR, "20_modelC_fine24_dataset.csv"))
    bundle = torch.load(os.path.join(RESULTS_DIR, "21_modelC_fine24_pinn_bundle.pt"), weights_only=False)
    model = AsymmetricMindlinPINN(bundle["in_dim"], n_bcs=6, out_dim=5)
    model.load_state_dict(bundle["state_dict"])
    model.eval()

    a, b, h = df["a_mm"].values / 1000.0, df["b_mm"].values / 1000.0, df["h_mm"].values / 1000.0
    z0 = df["z0_mm"].values / 1000.0
    D_eff, S_eff, m_bar = df["D_eff_Nm"].values, df["S_eff_Nm"].values, df["m_bar_kg_m2"].values
    p = df["Load_N"].values / (df["net_area_mm2"].values * 1e-6)
    L_eff = (a * b) / np.sqrt(a ** 2 + b ** 2)
    M_char = 0.05 * p * (L_eff ** 2)
    z_top, z_bot = np.maximum(0.5 * h - z0, 1e-5), np.maximum(0.5 * h + z0, 1e-5)

    w_pr = (0.015 * (p * (L_eff ** 4) / D_eff) + 0.08 * (p * (L_eff ** 2) / S_eff)) * 1000.0
    f_pr = 1.0 / np.sqrt((m_bar * (L_eff ** 4) / (9.0 * D_eff)) + (m_bar * (L_eff ** 2) / (2.0 * S_eff)))
    st_pr = ((E_CER / (1.0 - NU_CER ** 2)) * (M_char / D_eff) * z_top) / 1e6
    sb_pr = ((E_AL / (1.0 - NU_AL ** 2)) * (M_char / D_eff) * z_bot) / 1e6
    ep_pr = sb_pr / (E_AL / 1e6)
    lp = np.column_stack([np.log(f_pr), np.log(w_pr), np.log(st_pr), np.log(sb_pr), np.log(ep_pr)])

    bc_idx = np.array([BC_LIST.index(x) for x in df["BC"].values])
    bc_oh = np.eye(6, dtype=np.float32)[bc_idx]
    X_pinn = np.hstack([bc_oh, np.column_stack([
        df["a_mm"].values / df["b_mm"].values, df["d_over_min_ab"].values,
        np.log(D_eff), np.log(S_eff), np.log(m_bar), z0 / h,
        df["h_mm"].values / np.minimum(df["a_mm"].values, df["b_mm"].values),
        df["core_frac"].values, np.log1p(df["n_grad"].values),
    ]).astype(np.float32)])

    _, idx_test = train_test_split(np.arange(len(df)), test_size=72, random_state=42, stratify=bc_idx)
    X_te = (X_pinn[idx_test] - bundle["scaler_mean"]) / bundle["scaler_scale"]
    with torch.no_grad():
        pred = np.exp(model(torch.tensor(X_te, dtype=torch.float32), torch.tensor(lp[idx_test], dtype=torch.float32)).numpy())
    y_te = df[["f1_Hz", "w_max_mm", "Top_Al2O3_MPa", "Bot_Al_MPa", "Strain_max"]].values[idx_test]

    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.4))
    panels = [
        (0, "Fundamental Frequency $f_1$ (Hz)", "#1f77b4"),
        (1, "Max Static Deflection $w_{\\max}$ (mm)", "#2ca02c"),
    ]
    for ax, (k, label, col) in zip(axes[:2], panels):
        r2 = r2_score(y_te[:, k], pred[:, k])
        ax.scatter(pred[:, k], y_te[:, k], s=22, alpha=0.8, color=col, edgecolors="none")
        lims = [min(y_te[:, k].min(), pred[:, k].min()) * 0.9, max(y_te[:, k].max(), pred[:, k].max()) * 1.05]
        ax.plot(lims, lims, "k--", lw=1.0)
        ax.set_xlabel("PINN Predicted"); ax.set_ylabel("Actual Fine-24 ANSYS")
        ax.set_title(f"{label}\n($R^2 = {r2:.4f}$)", fontweight="bold")
        ax.grid(True, alpha=0.25)

    r2_t = r2_score(y_te[:, 2], pred[:, 2])
    r2_b = r2_score(y_te[:, 3], pred[:, 3])
    axes[2].scatter(pred[:, 2], y_te[:, 2], s=22, alpha=0.8, color="#e45756", label=f"Top $\\mathrm{{Al_2O_3}}$ ($R^2={r2_t:.4f}$)")
    axes[2].scatter(pred[:, 3], y_te[:, 3], s=22, alpha=0.8, color="#4c78a8", label=f"Bot Al ($R^2={r2_b:.4f}$)")
    lims = [0, y_te[:, 2].max() * 1.05]
    axes[2].plot(lims, lims, "k--", lw=1.0)
    axes[2].set_xlabel("PINN Predicted Stress (MPa)"); axes[2].set_ylabel("Actual ANSYS Stress (MPa)")
    axes[2].set_title("Dual-Surface Peak Stress\n(72 Unseen Test Panels)", fontweight="bold")
    axes[2].legend(fontsize=7.6); axes[2].grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig08_modelC_pinn_parity.png"), bbox_inches="tight")
    plt.close()


# -----------------------------------------------------------------------------
# COPY EXISTING 2D PDE CONTOURS, PARETO PLOT & 3D ANSYS 0.5 mm RENDERS
# -----------------------------------------------------------------------------
def copy_existing_visuals():
    mapping = [
        (os.path.join(RESULTS_DIR, "18_modelB1_fine24_2D_static_and_eigen.png"), "fig09_2D_pde_B1.png"),
        (os.path.join(RESULTS_DIR, "21_modelC_fine24_2D_static_and_eigen.png"), "fig10_2D_pde_C.png"),
        (os.path.join(RESULTS_DIR, "18_fine24_pareto_optimization.png"), "fig11_pareto_optimization.png"),
        (os.path.join(RESULTS_DIR, "ansys_visuals_modelC_asym", "01_ModelC_22layer_stack_SECPLOT.png"), "fig12a_ansys_22layer_stack.png"),
        (os.path.join(RESULTS_DIR, "ansys_visuals_modelC_0p5mm", "02_ModelC_0p5mm_3D_deflection.png"), "fig12b_ansys_0p5mm_deflection.png"),
        (os.path.join(RESULTS_DIR, "ansys_visuals_modelC_0p5mm", "03_ModelC_0p5mm_3D_Top_Al2O3_stress.png"), "fig12c_ansys_0p5mm_top_stress.png"),
        (os.path.join(RESULTS_DIR, "ansys_visuals_modelC_0p5mm", "04_ModelC_0p5mm_3D_Bot_Al_stress.png"), "fig12d_ansys_0p5mm_bot_stress.png"),
    ]
    for src, dst_name in mapping:
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(FIG_DIR, dst_name))
            print(f"  [OK] Copied {dst_name}")
        else:
            print(f"  [MISSING] {src}")


if __name__ == "__main__":
    print("Generating Elsevier-style (Times New Roman, 300 DPI) paper figures...")
    make_fig01_schematics()
    make_fig02_Ez_profiles()
    make_fig03_mesh_validation()
    make_fig04_pinn_architecture()
    make_fig05_sparse_data()
    make_fig06_cross_material()
    make_fig07_modelC_n_sweep()
    make_fig08_modelC_parity()
    copy_existing_visuals()
    print(f"\nAll paper figures ready in: {FIG_DIR}")
    for f in sorted(os.listdir(FIG_DIR)):
        print(f"  - {f}")