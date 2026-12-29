import os
import config as _cfg
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "figure.dpi": 250,
    "savefig.dpi": 250,
})

FIG_DIR = str(_cfg.FIG_DIR)

fig = plt.figure(figsize=(10.8, 3.8))
gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.15, 1.35], wspace=0.22)

# (a) Symmetric SFGM
ax0 = fig.add_subplot(gs[0, 0])
ax0.add_patch(patches.Rectangle((0.16, 0.72), 0.68, 0.18, fc="#d9e6f2", ec="black", lw=1.0))
ax0.add_patch(patches.Rectangle((0.16, 0.28), 0.68, 0.44, fc="#f2d9d9", ec="black", lw=1.0))
ax0.add_patch(patches.Rectangle((0.16, 0.10), 0.68, 0.18, fc="#d9e6f2", ec="black", lw=1.0))
ax0.axhline(0.50, xmin=0.10, xmax=0.88, color="black", ls="--", lw=0.9)
ax0.text(0.50, 0.81, "Top Face\n(Al / Graded FGM)", ha="center", va="center", fontsize=8.0, fontweight="bold")
ax0.text(0.50, 0.50, "Homogeneous Core\n(PE-Wax or $\\mathrm{Al_2O_3}$)", ha="center", va="center", fontsize=8.0, fontweight="bold")
ax0.text(0.50, 0.19, "Bottom Face\n(Al / Graded FGM)", ha="center", va="center", fontsize=8.0, fontweight="bold")
ax0.text(0.87, 0.50, "$z_0 = 0$", fontsize=8.2, va="center")
ax0.text(0.01, 0.90, "$+h/2$", fontsize=8.0, va="center")
ax0.text(0.01, 0.10, "$-h/2$", fontsize=8.0, va="center")
ax0.set_xlim(0.0, 1.05); ax0.set_ylim(0.02, 1.02); ax0.axis("off")
ax0.set_title("(a) Symmetric Layups (A, B1, B2)", fontweight="bold", pad=6)

# (b) Asymmetric Model C
ax1 = fig.add_subplot(gs[0, 1])
ax1.add_patch(patches.Rectangle((0.10, 0.72), 0.64, 0.18, fc="#f4c2c2", ec="black", lw=1.0))
grad = np.linspace(0, 1, 256).reshape(-1, 1)
ax1.imshow(grad, aspect="auto", cmap="coolwarm", extent=[0.10, 0.74, 0.28, 0.72], origin="lower", alpha=0.55)
ax1.add_patch(patches.Rectangle((0.10, 0.28), 0.64, 0.44, fc="none", ec="black", lw=1.0))
ax1.add_patch(patches.Rectangle((0.10, 0.10), 0.64, 0.18, fc="#cfe2f3", ec="black", lw=1.0))
ax1.axhline(0.50, xmin=0.05, xmax=0.78, color="grey", ls=":", lw=0.9)
ax1.axhline(0.62, xmin=0.05, xmax=0.78, color="#b22222", ls="--", lw=1.1)
ax1.text(0.42, 0.81, "Top: Pure $\\mathrm{Al_2O_3}$\n(380 GPa)", ha="center", va="center", fontsize=7.9, fontweight="bold")
ax1.text(0.42, 0.45, "Graded Core\n(20 Sub-layers:\n$\\mathrm{Al} \\to \\mathrm{Al_2O_3}$)", ha="center", va="center", fontsize=7.8, fontweight="bold")
ax1.text(0.42, 0.19, "Bottom: Pure Al\n(70 GPa)", ha="center", va="center", fontsize=7.9, fontweight="bold")
ax1.text(0.77, 0.62, "$z_0 = B/A > 0$", fontsize=8.0, color="#b22222", fontweight="bold", va="center")
ax1.text(0.77, 0.50, "$z = 0$", fontsize=7.8, color="grey", va="center")
ax1.set_xlim(0.02, 1.08); ax1.set_ylim(0.02, 1.02); ax1.axis("off")
ax1.set_title("(b) Asymmetric Core (Model C)", fontweight="bold", pad=6)

# (c) 6 Boundary Conditions (equal aspect -> true circles!)
ax2 = fig.add_subplot(gs[0, 2])
bc_defs = [
    ("CCCC", ("C", "C", "C", "C")), ("SCSC", ("S", "C", "S", "C")), ("CSCS", ("C", "S", "C", "S")),
    ("SSSS", ("S", "S", "S", "S")), ("CFCF", ("C", "F", "C", "F")), ("CFFF", ("C", "F", "F", "F")),
]
ax2.set_aspect("equal")
ax2.set_xlim(0.0, 3.35); ax2.set_ylim(-0.05, 2.35); ax2.axis("off")
ax2.set_title("(c) Six Investigated Boundary Conditions", fontweight="bold", pad=6)

for idx, (name, edges) in enumerate(bc_defs):
    col, row = idx % 3, 1 - (idx // 3)
    x0, y0 = 0.18 + col * 1.08, 0.34 + row * 1.08
    s = 0.72
    ax2.add_patch(patches.Rectangle((x0, y0), s, s, fc="#e8f0e8", ec="none"))
    ax2.add_patch(patches.Circle((x0 + s / 2, y0 + s / 2), 0.13, fc="white", ec="black", lw=0.9))
    coords = [
        ((x0, y0), (x0, y0 + s)), ((x0, y0), (x0 + s, y0)),
        ((x0 + s, y0), (x0 + s, y0 + s)), ((x0, y0 + s), (x0 + s, y0 + s)),
    ]
    for (p1, p2), c in zip(coords, edges):
        if c == "C":
            ax2.plot([p1[0], p2[0]], [p1[1], p2[1]], color="black", lw=2.6)
        elif c == "S":
            ax2.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#1f77b4", lw=1.4, ls="--")
        else:
            ax2.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#bdbdbd", lw=0.9, ls=":")
    ax2.text(x0 + s / 2, y0 - 0.16, name, ha="center", va="center", fontsize=8.3, fontweight="bold")

ax2.text(1.68, -0.02, "Solid Black: Clamped (C)  |  Dashed Blue: Simply Supported (S)  |  Dotted: Free (F)",
         ha="center", va="center", fontsize=7.2)

plt.savefig(os.path.join(FIG_DIR, "fig01_plate_schematics.png"), bbox_inches="tight", pad_inches=0.06)
plt.close()
print("Updated fig01_plate_schematics.png successfully.")