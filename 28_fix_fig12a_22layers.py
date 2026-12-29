import os
import config as _cfg
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 10.5,
    "figure.dpi": 250,
    "savefig.dpi": 250,
})

FIG_DIR = str(_cfg.FIG_DIR)

# Exact ANSYS SLIST Model C Baseline: h = 5.0 mm, 60% core (20 x 0.15 mm), n = 2.0
E_AL, E_CER = 70.0, 380.0
H, CORE_FRAC, N_GRAD = 5.0, 0.60, 2.0
t_core = H * CORE_FRAC
t1, t2, t3, t4 = -H / 2.0, -t_core / 2.0, t_core / 2.0, H / 2.0
z_bounds = [t1, t2] + list(np.linspace(t2, t3, 21)[1:]) + [t4]

fig, ax = plt.subplots(figsize=(5.6, 4.1))
cmap = plt.get_cmap("coolwarm")
norm = Normalize(vmin=E_AL, vmax=E_CER)

# Draw all 22 bonded SHELL281 layers to true thickness scale
for idx in range(len(z_bounds) - 1):
    zb, zt = z_bounds[idx], z_bounds[idx + 1]
    z_mid = 0.5 * (zb + zt)
    if z_mid < t2:
        v = 0.0
    elif z_mid > t3:
        v = 1.0
    else:
        v = ((z_mid - t2) / (t3 - t2)) ** N_GRAD
    E_layer = E_AL + (E_CER - E_AL) * v
    lw = 1.1 if idx in (0, 21) else 0.45
    ax.add_patch(
        patches.Rectangle((0.0, zb), 1.0, zt - zb, facecolor=cmap(norm(E_layer)), edgecolor="black", lw=lw)
    )

# Mid-plane (z = 0) and exact ANSYS neutral axis (z0 = +0.878 mm)
ax.axhline(0.0, xmin=0.04, xmax=0.72, color="black", ls=":", lw=1.1)
ax.axhline(0.878, xmin=0.04, xmax=0.72, color="#8b0000", ls="--", lw=1.5)

# In-layer zone labels
ax.text(0.50, 2.00, "Layer 22: Pure $\\mathrm{Al_2O_3}$ (1.00 mm, 380 GPa)", ha="center", va="center", fontsize=9.2, fontweight="bold")
ax.text(0.50, -0.35, "Layers 2–21: 20 Graded Core Sub-layers\n(0.15 mm each, $n = 2.0$)", ha="center", va="center", fontsize=8.8, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.72))
ax.text(0.50, -2.00, "Layer 1: Pure Al (1.00 mm, 70 GPa)", ha="center", va="center", fontsize=9.2, fontweight="bold")

# Right-side annotations for neutral axis and mid-plane
ax.text(1.04, 0.878, "$z_0 = +0.878$ mm\n(Neutral Axis)", color="#8b0000", fontsize=8.8, fontweight="bold", va="center")
ax.text(1.04, -0.05, "$z = 0$ (Mid-plane)", color="black", fontsize=8.5, va="center")

# Colorbar for Young's modulus
sm = ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
cbar = fig.colorbar(sm, ax=ax, fraction=0.048, pad=0.03)
cbar.set_label("Layer Modulus $E(z)$ (GPa)", fontsize=9.5)

ax.set_xlim(-0.04, 1.52)
ax.set_ylim(-2.65, 2.65)
ax.set_xticks([])
ax.set_ylabel("Thickness Coordinate $z$ (mm)", fontsize=10)
ax.set_yticks([-2.5, -1.5, 0.0, 1.5, 2.5])
ax.set_title("ANSYS SHELL281 Section: 22 Bonded Layers ($h = 5.0$ mm)", fontsize=10.5, fontweight="bold", pad=6)
for spine in ["top", "right", "bottom"]:
    ax.spines[spine].set_visible(False)

plt.tight_layout()
out_path = os.path.join(FIG_DIR, "fig12a_ansys_22layer_stack.png")
plt.savefig(out_path, bbox_inches="tight", pad_inches=0.05)
plt.close()
print(f"Saved crisp 22-layer stack figure to: {out_path}")