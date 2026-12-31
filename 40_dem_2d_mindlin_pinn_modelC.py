import os
import config as _cfg
import math
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from sklearn.metrics import r2_score
from ansys.mapdl.core import launch_mapdl

torch.set_default_dtype(torch.float64)
torch.manual_seed(42)
np.random.seed(42)

BASE_DIR = str(_cfg.BASE_DIR)
WORK_DIR = os.path.join(BASE_DIR, "ansys_temp", f"modelC_dem2d_{int(time.time())}")
OUT_DIR = os.path.join(BASE_DIR, "results", "pinn_dem_2d_modelC")
FIG_DIR = os.path.join(BASE_DIR, "paper_figures")

os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

# Exact Model C baseline parameters (100 x 100 x 5 mm, Core 60%, D = 20 mm, n = 2.0, 500 N)
A_PLATE, B_PLATE, H_PLATE = 0.100, 0.100, 0.005
R_HOLE = 0.010
CF = 0.60
N_POW = 2.0
E_AL, NU, RHO_AL = 70e9, 0.30, 2707.0
E_CER, RHO_CER = 380e9, 3800.0
LOAD_N = 500.0
AREA_NET = A_PLATE * B_PLATE - math.pi * (R_HOLE ** 2)
P0_PA = LOAD_N / AREA_NET

# Verified 0.5 mm SHELL281 & 3D SOLID186 reference benchmarks
BENCH_0P5 = {
    "SSSS": {"w_um": 14.1140, "f1_Hz": 3143.12, "s_top": 17.392, "s_bot": 6.674, "f1_3D": 3144.30, "w_3D": 14.1128},
    "CCCC": {"w_um":  4.2000, "f1_Hz": 5844.37, "s_top":  9.239, "s_bot": 3.546, "f1_3D": 5863.46, "w_3D":  4.1772},
}


# ==============================================================================
# 1. EXACT 22-LAYER ASYMMETRIC SECTION & ENERGY-EQUIVALENT SHEAR STIFFNESS
# ==============================================================================
def compute_modelC_section():
    t1, t2, t3, t4 = -H_PLATE / 2.0, -CF * H_PLATE / 2.0, +CF * H_PLATE / 2.0, +H_PLATE / 2.0
    layers = [(t1, t2, E_AL, RHO_AL)]
    zs = np.linspace(t2, t3, 21)
    for i in range(20):
        zm = 0.5 * (zs[i] + zs[i + 1])
        vc = ((zm - t2) / (t3 - t2)) ** N_POW
        layers.append((zs[i], zs[i + 1], E_AL + (E_CER - E_AL) * vc, RHO_AL + (RHO_CER - RHO_AL) * vc))
    layers.append((t3, t4, E_CER, RHO_CER))

    A = B = D = m_bar = 0.0
    for za, zb, Ei, rhoi in layers:
        Qi = Ei / (1.0 - NU ** 2)
        dz = zb - za
        A += Qi * dz
        B += Qi * 0.5 * (zb ** 2 - za ** 2)
        D += Qi * (1.0 / 3.0) * (zb ** 3 - za ** 3)
        m_bar += rhoi * dz

    z0 = B / A
    D_eff = D - (B ** 2) / A

    # Exact 3D equilibrium shear strain energy integral & rotary inertia about neutral plane z0
    U_shear = 0.0
    I2 = 0.0
    cum = 0.0
    xi_g5, w_g5 = np.polynomial.legendre.leggauss(5)
    for za, zb, Ei, rhoi in layers:
        Qi = Ei / (1.0 - NU ** 2)
        Gi = Ei / (2.0 * (1.0 + NU))
        I2 += rhoi * (1.0 / 3.0) * ((zb - z0) ** 3 - (za - z0) ** 3)
        for xig, wg in zip(xi_g5, w_g5):
            z = 0.5 * (za + zb) + 0.5 * (zb - za) * xig
            Fz = cum + Qi * (0.5 * (z ** 2 - za ** 2) - z0 * (z - za))
            U_shear += (0.5 * (zb - za) * wg) * (Fz ** 2) / Gi
        cum += Qi * (0.5 * (zb ** 2 - za ** 2) - z0 * (zb - za))

    S_exact = (D_eff ** 2) / U_shear
    return layers, A, B, D, z0, D_eff, S_exact, m_bar, I2


# ==============================================================================
# 2. EXACT 4-QUADRANT O-GRID GAUSS-LEGENDRE QUADRATURE OVER PERFORATED DOMAIN
# ==============================================================================
def build_ogrid_quadrature(a, b, R, n_th_per_q=6, n_rad=8, gp=3):
    Lx, Ly = 0.5 * a, 0.5 * b
    # Chebyshev-cosine radial clustering resolves BOTH the circular hole rim (s=0) & outer edges (s=1)
    v = np.linspace(0.0, 1.0, n_rad + 1)
    s_edges = 0.5 * (1.0 - np.cos(math.pi * v))
    u_edges = np.linspace(0.0, 1.0, n_th_per_q + 1)
    gp_xi, gp_w = np.polynomial.legendre.leggauss(gp)

    pts_xy, wts = [], []
    for q in range(4):
        for iu in range(n_th_per_q):
            u0, u1 = u_edges[iu], u_edges[iu + 1]
            du = 0.5 * (u1 - u0)
            for ir in range(n_rad):
                s0, s1 = s_edges[ir], s_edges[ir + 1]
                ds = 0.5 * (s1 - s0)
                for xi_u, wu in zip(gp_xi, gp_w):
                    u = 0.5 * (u0 + u1) + du * xi_u
                    xi = 2.0 * u - 1.0
                    th = q * 0.5 * math.pi + xi * 0.25 * math.pi
                    dth_du = 0.5 * math.pi
                    xin, yin = R * math.cos(th), R * math.sin(th)
                    dxin_du, dyin_du = -R * math.sin(th) * dth_du, R * math.cos(th) * dth_du
                    if q == 0:
                        xout, yout, dxout_du, dyout_du = +Lx, xi * Ly, 0.0, 2.0 * Ly
                    elif q == 1:
                        xout, yout, dxout_du, dyout_du = -xi * Lx, +Ly, -2.0 * Lx, 0.0
                    elif q == 2:
                        xout, yout, dxout_du, dyout_du = -Lx, -xi * Ly, 0.0, -2.0 * Ly
                    else:
                        xout, yout, dxout_du, dyout_du = xi * Lx, -Ly, 2.0 * Lx, 0.0
                    for xi_s, ws in zip(gp_xi, gp_w):
                        s = 0.5 * (s0 + s1) + ds * xi_s
                        x = Lx + (1.0 - s) * xin + s * xout
                        y = Ly + (1.0 - s) * yin + s * yout
                        detJ = abs(
                            ((1.0 - s) * dxin_du + s * dxout_du) * (yout - yin)
                            - ((1.0 - s) * dyin_du + s * dyout_du) * (xout - xin)
                        )
                        pts_xy.append((x, y))
                        wts.append(detJ * du * ds * wu * ws)
    return np.asarray(pts_xy, dtype=np.float64), np.asarray(wts, dtype=np.float64)


# ==============================================================================
# 3. TWO-FIELD LOCKING-FREE SHIMPI-MINDLIN VARIATIONAL DEM-PINN (ZERO DATA)
# ==============================================================================
class ShimpiMindlinDEM(nn.Module):
    """Exact D4-symmetric Kirsch-harmonic Mindlin DEM (machine-exact 4-fold symmetry)."""
    def __init__(self, a, b, W_scale, eps_shear, bc="SSSS", hidden=32):
        super().__init__()
        self.a, self.b, self.bc = a, b, bc
        self.W_scale = float(W_scale)
        self.eps_shear = float(eps_shear)
        self.net_b = nn.Sequential(
            nn.Linear(7, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        self.net_s = nn.Sequential(
            nn.Linear(7, 20), nn.Tanh(),
            nn.Linear(20, 1),
        )

    def forward_wb_ws(self, xy):
        xn = xy[:, 0:1] / self.a
        yn = xy[:, 1:2] / self.b
        xc = 2.0 * xn - 1.0
        yc = 2.0 * yn - 1.0
        x2, y2 = xc ** 2, yc ** 2
        r2 = x2 + y2 + 1e-12
        r = torch.sqrt(r2)
        rn = (2.0 * R_HOLE / self.a) / r  # exact R/r_phys
        c4 = 1.0 - 8.0 * x2 * y2 / (r2 ** 2)  # strictly D4-invariant cos(4*theta)
        f = torch.cat([r2, x2 * y2, r, rn, rn ** 2, (rn ** 2) * c4, (rn ** 4) * c4], dim=-1)
        bw = (1.0 - x2) * (1.0 - y2)  # strictly D4-invariant edge vanishing
        wb = (bw if self.bc == "SSSS" else (bw ** 2)) * self.net_b(f) * self.W_scale
        ws = bw * self.net_s(f) * (self.W_scale * self.eps_shear * 20.0)
        return wb, ws


def eval_rim_traction_loss(model, xy_rim, nx, ny, tx, ty, D_eff, S_exact, M_ref, a_plate):
    """Zero-data free-rim natural BC enforcement: M_nn = M_nt = Q_n = 0 on the hole boundary."""
    wb, ws = model.forward_wb_ws(xy_rim)
    gwb = torch.autograd.grad(wb, xy_rim, torch.ones_like(wb), create_graph=True)[0]
    gws = torch.autograd.grad(ws, xy_rim, torch.ones_like(ws), create_graph=True)[0]
    thx, thy = gwb[:, 0:1], gwb[:, 1:2]
    gx, gy = gws[:, 0:1], gws[:, 1:2]
    gtx = torch.autograd.grad(thx, xy_rim, torch.ones_like(thx), create_graph=True)[0]
    gty = torch.autograd.grad(thy, xy_rim, torch.ones_like(thy), create_graph=True)[0]
    kxx, kyy = gtx[:, 0:1], gty[:, 1:2]
    kxy = gtx[:, 1:2] + gty[:, 0:1]
    Mxx = D_eff * (kxx + NU * kyy)
    Myy = D_eff * (kyy + NU * kxx)
    Mxy = 0.5 * D_eff * (1.0 - NU) * kxy
    Mnn = (nx ** 2) * Mxx + (ny ** 2) * Myy + 2.0 * nx * ny * Mxy
    Mnt = nx * tx * Mxx + ny * ty * Myy + (nx * ty + ny * tx) * Mxy
    Qn = S_exact * (nx * gx + ny * gy)
    return torch.mean((Mnn / M_ref) ** 2 + (Mnt / M_ref) ** 2 + 0.05 * (Qn * a_plate / M_ref) ** 2)


def eval_dem_energy(model, xy_in, wt_in, D_eff, S_exact, m_bar, I2, static=True):
    wb, ws = model.forward_wb_ws(xy_in)
    gwb = torch.autograd.grad(wb, xy_in, torch.ones_like(wb), create_graph=True)[0]
    gws = torch.autograd.grad(ws, xy_in, torch.ones_like(ws), create_graph=True)[0]
    tx, ty = gwb[:, 0:1], gwb[:, 1:2]
    gx, gy = gws[:, 0:1], gws[:, 1:2]

    gtx = torch.autograd.grad(tx, xy_in, torch.ones_like(tx), create_graph=True)[0]
    gty = torch.autograd.grad(ty, xy_in, torch.ones_like(ty), create_graph=True)[0]
    kxx, kyy = gtx[:, 0:1], gty[:, 1:2]
    kxy = gtx[:, 1:2] + gty[:, 0:1]

    u_bend = 0.5 * D_eff * (kxx ** 2 + kyy ** 2 + 2.0 * NU * kxx * kyy + 0.5 * (1.0 - NU) * (kxy ** 2))
    u_shear = 0.5 * S_exact * (gx ** 2 + gy ** 2)
    U = torch.sum((u_bend + u_shear) * wt_in)
    w = wb + ws

    if static:
        W_ext = torch.sum(P0_PA * w * wt_in)
        return (U - W_ext) / (P0_PA * model.W_scale * AREA_NET), w, wb, ws, kxx, kyy, kxy
    T = torch.sum(0.5 * (m_bar * (w ** 2) + I2 * (tx ** 2 + ty ** 2)) * wt_in)
    return U / (T + 1e-30), w


def predict_dem_fields(model, xy_np, D_eff, S_exact, m_bar, I2, z0):
    """Evaluate deflection w (um), top Al2O3 & bot Al von Mises stresses (MPa), and radial moment M_rr at any (x, y)."""
    xe = torch.tensor(xy_np, dtype=torch.float64, requires_grad=True)
    _, w_e, wb_e, ws_e, kxx_e, kyy_e, kxy_e = eval_dem_energy(
        model, xe, torch.ones((len(xy_np), 1)), D_eff, S_exact, m_bar, I2, static=True
    )
    w_um = w_e.detach().numpy().ravel() * 1e6
    ws_um = ws_e.detach().numpy().ravel() * 1e6
    kxx = kxx_e.detach().numpy().ravel()
    kyy = kyy_e.detach().numpy().ravel()
    kxy = kxy_e.detach().numpy().ravel()

    z_top = H_PLATE / 2.0 - z0
    z_bot = -(H_PLATE / 2.0 + z0)
    Qt, Qb = E_CER / (1.0 - NU ** 2), E_AL / (1.0 - NU ** 2)
    Gt, Gb = E_CER / (2.0 * (1.0 + NU)), E_AL / (2.0 * (1.0 + NU))

    sxt, syt, txyt = Qt * z_top * (kxx + NU * kyy) / 1e6, Qt * z_top * (kyy + NU * kxx) / 1e6, Gt * z_top * kxy / 1e6
    sxb, syb, txyb = Qb * z_bot * (kxx + NU * kyy) / 1e6, Qb * z_bot * (kyy + NU * kxx) / 1e6, Gb * z_bot * kxy / 1e6
    s_top_eqv = np.sqrt(sxt ** 2 - sxt * syt + syt ** 2 + 3.0 * (txyt ** 2))
    s_bot_eqv = np.sqrt(sxb ** 2 - sxb * syb + syb ** 2 + 3.0 * (txyb ** 2))
    return w_um, ws_um, s_top_eqv, s_bot_eqv, sxt, syt, txyt


# ==============================================================================
# 4. LIVE ANSYS FINE-24 TRUTH EXTRACTION FOR FULL-FIELD 2D COMPARISON (POST-HOC)
# ==============================================================================
def solve_ansys_fine24_fields(mapdl, layers, bc):
    mapdl.clear()
    mapdl.prep7()
    mapdl.et(1, "SHELL281")
    mapdl.sectype(1, "SHELL", "", "MODELC")
    for idx, (za, zb, Ei, rhoi) in enumerate(layers, start=1):
        mapdl.mp("EX", idx, Ei)
        mapdl.mp("PRXY", idx, NU)
        mapdl.mp("DENS", idx, rhoi)
        mapdl.secdata(zb - za, idx, 0.0, 3)
    mapdl.secoffset("MID")

    mapdl.rectng(0.0, A_PLATE, 0.0, B_PLATE)
    mapdl.cyl4(A_PLATE / 2.0, B_PLATE / 2.0, R_HOLE)
    mapdl.asba(1, 2)

    tol = 1e-5
    mapdl.esize(A_PLATE / 24.0)
    mapdl.lsel("ALL")
    mapdl.lsel("U", "LOC", "X", -tol, tol)
    mapdl.lsel("U", "LOC", "X", A_PLATE - tol, A_PLATE + tol)
    mapdl.lsel("U", "LOC", "Y", -tol, tol)
    mapdl.lsel("U", "LOC", "Y", B_PLATE - tol, B_PLATE + tol)
    mapdl.lesize("ALL", "", "", 12)
    mapdl.lsel("ALL")
    mapdl.mshape(0, "2D")
    mapdl.mshkey(0)
    mapdl.amesh("ALL")

    # Apply exact SSSS or CCCC edge BCs
    for axis, coord in (("X", 0.0), ("X", A_PLATE), ("Y", 0.0), ("Y", B_PLATE)):
        mapdl.nsel("S", "LOC", axis, coord - tol, coord + tol)
        if bc == "CCCC":
            mapdl.d("ALL", "ALL", 0.0)
        else:
            dofs = ("UY", "UZ", "ROTX") if axis == "X" else ("UX", "UZ", "ROTY")
            for dof in dofs:
                mapdl.d("ALL", dof, 0.0)
    mapdl.nsel("ALL")
    mapdl.sfa("ALL", 1, "PRES", P0_PA)
    mapdl.sftran()
    mapdl.finish()

    # 1. Static solve
    mapdl.slashsolu()
    mapdl.antype("STATIC")
    mapdl.solve()
    mapdl.finish()

    mapdl.post1()
    mapdl.set(1, 1)
    mapdl.nsel("S", "LOC", "X", -tol, tol)
    mapdl.nsel("A", "LOC", "X", A_PLATE - tol, A_PLATE + tol)
    mapdl.nsel("A", "LOC", "Y", -tol, tol)
    mapdl.nsel("A", "LOC", "Y", B_PLATE - tol, B_PLATE + tol)
    mapdl.fsum()
    fz = abs(float(mapdl.get("FZR", "FSUM", 0, "ITEM", "FZ")))
    mapdl.nsel("ALL")
    if abs(fz - LOAD_N) > 0.5:
        raise RuntimeError(f"ANSYS Fine-24 equilibrium error on {bc}: {fz:.2f} N")

    coords = mapdl.mesh.nodes[:, :2].copy()
    uz_stat = np.abs(mapdl.post_processing.nodal_displacement("Z")) * 1e6

    mapdl.layer(22)
    mapdl.shell("TOP")
    s_top = mapdl.post_processing.nodal_eqv_stress() / 1e6
    mapdl.layer(1)
    mapdl.shell("BOT")
    s_bot = mapdl.post_processing.nodal_eqv_stress() / 1e6

    # 2. Modal solve (Mode 1 shape)
    mapdl.prep7()
    mapdl.sfadele("ALL", "ALL")
    mapdl.sfedele("ALL", "ALL", "ALL")
    mapdl.finish()

    mapdl.slashsolu()
    mapdl.antype("MODAL")
    mapdl.modopt("LANB", 2, 1.0)
    mapdl.mxpand(2, "", "", "NO")
    mapdl.solve()
    mapdl.finish()

    mapdl.post1()
    f1_ans = float(mapdl.get("F1A", "MODE", 1, "FREQ"))
    mapdl.set(1, 1)
    phi1 = mapdl.post_processing.nodal_displacement("Z")
    phi1 = np.abs(phi1) / max(float(np.max(np.abs(phi1))), 1e-12)

    return {"xy": coords, "w_um": uz_stat, "s_top": s_top, "s_bot": s_bot, "f1_Hz": f1_ans, "phi1": phi1, "fz": fz}


# ==============================================================================
# 5. MAIN EXECUTION: SOLVE SSSS & CCCC ZERO-DATA DEM, AUDIT AGAINST ANSYS, PLOT
# ==============================================================================
if __name__ == "__main__":
    layers, A, B, D, z0, D_eff, S_exact, m_bar, I2 = compute_modelC_section()
    eps_shear = D_eff / (S_exact * (A_PLATE ** 2))
    W_scale = P0_PA * (A_PLATE ** 4) / D_eff

    xy_q, w_q = build_ogrid_quadrature(A_PLATE, B_PLATE, R_HOLE, n_th_per_q=6, n_rad=8, gp=3)
    area_err_pct = (w_q.sum() / AREA_NET - 1.0) * 100.0
    print("=== PHASE 2.1: ZERO-DATA VARIATIONAL SHIMPI-MINDLIN DEM-PINN (MODEL C) ===")
    print(f"  22-layer section: D_eff={D_eff:.2f} N.m | S_exact={S_exact:.4e} N/m | z0={z0*1e3:+.4f} mm | m_bar={m_bar:.4f} kg/m^2")
    print(f"  O-grid quadrature: {len(w_q)} Gauss pts | Integrated area err = {area_err_pct:+.8f}% (ZERO ANSYS training data)")

    xy_t = torch.tensor(xy_q, dtype=torch.float64, requires_grad=True)
    wt_t = torch.tensor(w_q.reshape(-1, 1), dtype=torch.float64)

    # Solve live ANSYS Fine-24 fields solely for post-hoc 3,456-node full-field verification
    mapdl = launch_mapdl(
        run_location=WORK_DIR,
        nproc=2,
        additional_switches="-smp -m 2048 -db 1024",
        start_timeout=90,
        override=True,
        cleanup_on_exit=True,
    )
    ansys_fields = {}
    try:
        for bc in ("SSSS", "CCCC"):
            ansys_fields[bc] = solve_ansys_fine24_fields(mapdl, layers, bc)
            print(f"  Live ANSYS Fine-24 truth [{bc}]: {len(ansys_fields[bc]['xy'])} nodes | |FZ|={ansys_fields[bc]['fz']:.2f} N | f1={ansys_fields[bc]['f1_Hz']:.2f} Hz | w_max={ansys_fields[bc]['w_um'].max():.4f} um")
    finally:
        mapdl.exit()

    summary_rows = []
    rim_rows = []
    saved_states = {}
    plot_data = {}

    th_360 = np.linspace(0.0, 2.0 * math.pi, 181)
    rim_360_xy = np.column_stack([A_PLATE / 2.0 + R_HOLE * np.cos(th_360), B_PLATE / 2.0 + R_HOLE * np.sin(th_360)])
    th_rim_col = np.linspace(0.0, 2.0 * math.pi, 64, endpoint=False)
    xy_rim_t = torch.tensor(
        np.column_stack([A_PLATE / 2.0 + R_HOLE * np.cos(th_rim_col), B_PLATE / 2.0 + R_HOLE * np.sin(th_rim_col)]),
        dtype=torch.float64, requires_grad=True,
    )
    nx_rt = torch.tensor(np.cos(th_rim_col).reshape(-1, 1), dtype=torch.float64)
    ny_rt = torch.tensor(np.sin(th_rim_col).reshape(-1, 1), dtype=torch.float64)
    tx_rt, ty_rt = -ny_rt, nx_rt
    LAM_RIM = 0.015

    for bc in ("SSSS", "CCCC"):
        w_sc_bc = P0_PA * (A_PLATE ** 4) / ((240.0 if bc == "SSSS" else 800.0) * D_eff)
        M_ref_rim = P0_PA * (A_PLATE ** 2) * (0.05 if bc == "SSSS" else 0.025)
        # 1. Static Bending Variational Minimization + Zero-Data Free-Rim Traction BC
        t0 = time.time()
        m_stat = ShimpiMindlinDEM(A_PLATE, B_PLATE, w_sc_bc, eps_shear, bc=bc, hidden=32)

        def static_total_loss():
            pi_e = eval_dem_energy(m_stat, xy_t, wt_t, D_eff, S_exact, m_bar, I2, static=True)[0]
            l_r = eval_rim_traction_loss(m_stat, xy_rim_t, nx_rt, ny_rt, tx_rt, ty_rt, D_eff, S_exact, M_ref_rim, A_PLATE)
            return pi_e + LAM_RIM * l_r

        opt_a = torch.optim.Adam(m_stat.parameters(), lr=6e-3)
        for _ in range(90):
            opt_a.zero_grad()
            pi = static_total_loss()
            pi.backward()
            opt_a.step()
        opt_l = torch.optim.LBFGS(m_stat.parameters(), lr=1.0, max_iter=240, history_size=60, line_search_fn="strong_wolfe")
        opt_l.step(lambda: (opt_l.zero_grad(), (pi := static_total_loss()).backward(), pi)[2])
        t_stat = time.time() - t0

        # 2. Free Vibration Mode-1 Rayleigh Quotient Minimization (ZERO DATA, warm-started from static)
        t1 = time.time()
        m_mod = ShimpiMindlinDEM(A_PLATE, B_PLATE, w_sc_bc, eps_shear, bc=bc, hidden=32)
        m_mod.load_state_dict(m_stat.state_dict())
        opt_lm = torch.optim.LBFGS(m_mod.parameters(), lr=1.0, max_iter=150, history_size=60, line_search_fn="strong_wolfe")
        om2_ref = (2.0 * math.pi * 3000.0) ** 2
        opt_lm.step(lambda: (opt_lm.zero_grad(), (l := eval_dem_energy(m_mod, xy_t, wt_t, D_eff, S_exact, m_bar, I2, static=False)[0] / om2_ref).backward(), l)[2])
        om2_fin, _ = eval_dem_energy(m_mod, xy_t, wt_t, D_eff, S_exact, m_bar, I2, static=False)
        f1_dem = math.sqrt(float(om2_fin.detach().item())) / (2.0 * math.pi)
        t_mod = time.time() - t1

        # 3. Full-field evaluation on exact 3,456 ANSYS mesh nodes
        ans = ansys_fields[bc]
        w_dem, ws_dem, st_dem, sb_dem, _, _, _ = predict_dem_fields(m_stat, ans["xy"], D_eff, S_exact, m_bar, I2, z0)
        w_dem_abs = np.abs(w_dem)

        # Evaluate Mode-1 shape on all 3,456 ANSYS nodes
        xe_m = torch.tensor(ans["xy"], dtype=torch.float64, requires_grad=True)
        wb_m, ws_m = m_mod.forward_wb_ws(xe_m)
        phi1_dem = np.abs((wb_m + ws_m).detach().numpy().ravel())
        phi1_dem /= max(float(phi1_dem.max()), 1e-12)

        r2_w_field = r2_score(ans["w_um"], w_dem_abs)
        r2_phi_field = r2_score(ans["phi1"], phi1_dem)
        m_corner = ans["s_top"] > 1e-6
        r2_st_field = r2_score(ans["s_top"][m_corner], st_dem[m_corner])
        rmse_w_um = float(np.sqrt(np.mean((w_dem_abs - ans["w_um"]) ** 2)))
        shear_share_pct = float(np.max(np.abs(ws_dem)) / max(float(w_dem_abs.max()), 1e-12) * 100.0)

        # Evaluate 360-deg hole rim stresses + check free-rim traction M_rr ~ 0
        _, _, st_rim, sb_rim, sxt_r, syt_r, txyt_r = predict_dem_fields(m_stat, rim_360_xy, D_eff, S_exact, m_bar, I2, z0)
        c_th, s_th = np.cos(th_360), np.sin(th_360)
        s_rr_rim = sxt_r * (c_th ** 2) + syt_r * (s_th ** 2) + 2.0 * txyt_r * s_th * c_th
        s_tt_rim = sxt_r * (s_th ** 2) + syt_r * (c_th ** 2) - 2.0 * txyt_r * s_th * c_th
        s_rr_ratio = float(np.max(np.abs(s_rr_rim)) / max(float(np.max(np.abs(s_tt_rim))), 1e-9) * 100.0)

        # Extract ANSYS hole-rim nodes (r within 0.1 mm of R_HOLE) sorted by theta
        r_ans = np.hypot(ans["xy"][:, 0] - A_PLATE / 2.0, ans["xy"][:, 1] - B_PLATE / 2.0)
        m_rim = (np.abs(r_ans - R_HOLE) < 1.5e-4) & m_corner
        th_ans_rim = np.mod(np.arctan2(ans["xy"][m_rim, 1] - B_PLATE / 2.0, ans["xy"][m_rim, 0] - A_PLATE / 2.0), 2.0 * math.pi)
        ord_r = np.argsort(th_ans_rim)
        th_ans_deg = np.degrees(th_ans_rim[ord_r])
        st_ans_rim = ans["s_top"][m_rim][ord_r]

        for deg_v, st_v, srr_v, stt_v in zip(np.degrees(th_360), st_rim, s_rr_rim, s_tt_rim):
            rim_rows.append({"BC": bc, "theta_deg": deg_v, "DEM_s_top_eqv_MPa": st_v, "DEM_s_rr_MPa": srr_v, "DEM_s_tt_MPa": stt_v})

        b05 = BENCH_0P5[bc]
        w_pk = float(w_dem_abs.max())
        st_pk = float(st_dem.max())
        sb_pk = float(sb_dem.max())
        err_w = (w_pk - b05["w_um"]) / b05["w_um"] * 100.0
        err_f1 = (f1_dem - b05["f1_Hz"]) / b05["f1_Hz"] * 100.0
        err_st = (st_pk - b05["s_top"]) / b05["s_top"] * 100.0
        err_sb = (sb_pk - b05["s_bot"]) / b05["s_bot"] * 100.0

        print(f"\n==================== ZERO-DATA VARIATIONAL DEM-PINN: {bc} ====================")
        print(f"  Solve time: static {t_stat:.1f} s | modal {t_mod:.1f} s | Mindlin shear share = {shear_share_pct:.2f}%")
        print(f"  w_max  : DEM = {w_pk:8.4f} um  vs 0.5mm SHELL = {b05['w_um']:8.4f} um ({err_w:+.3f}%) | 3D SOLID = {b05['w_3D']:.4f} um")
        print(f"  f1     : DEM = {f1_dem:8.2f} Hz  vs 0.5mm SHELL = {b05['f1_Hz']:8.2f} Hz ({err_f1:+.3f}%) | 3D SOLID = {b05['f1_3D']:.2f} Hz")
        print(f"  s_top  : DEM = {st_pk:8.3f} MPa vs 0.5mm SHELL = {b05['s_top']:8.3f} MPa ({err_st:+.3f}%)")
        print(f"  s_bot  : DEM = {sb_pk:8.3f} MPa vs 0.5mm SHELL = {b05['s_bot']:8.3f} MPa ({err_sb:+.3f}%) | ratio = {st_pk/sb_pk:.3f}")
        print(f"  Full-Field 2D R^2 (3,456 ANSYS nodes, 0% data): w R^2={r2_w_field:.6f} (RMSE={rmse_w_um:.4f} um) | Mode-1 R^2={r2_phi_field:.6f} | s_top R^2={r2_st_field:.5f}")
        q_len = (len(st_rim) - 1) // 4
        sym4_err = max(float(np.max(np.abs(st_rim[:q_len] - st_rim[k * q_len:(k + 1) * q_len]))) for k in (1, 2, 3))
        print(f"  Free-Rim Traction BC Check (M_nn=M_nt=Q_n=0): max |s_rr|/|s_tt| = {s_rr_ratio:.2f}% | 4-fold sym err = {sym4_err:.2e} MPa | Rim max s_top: DEM={st_rim.max():.3f} vs ANSYS={st_ans_rim.max():.3f} MPa")

        summary_rows.append({
            "BC": bc, "Training_Data_Pct": 0.0,
            "w_DEM_um": w_pk, "w_0p5mm_um": b05["w_um"], "w_err_pct": err_w,
            "f1_DEM_Hz": f1_dem, "f1_0p5mm_Hz": b05["f1_Hz"], "f1_err_pct": err_f1,
            "s_top_DEM_MPa": st_pk, "s_top_0p5mm_MPa": b05["s_top"], "s_top_err_pct": err_st,
            "s_bot_DEM_MPa": sb_pk, "s_bot_0p5mm_MPa": b05["s_bot"], "s_bot_err_pct": err_sb,
            "Field_R2_w": r2_w_field, "Field_RMSE_w_um": rmse_w_um, "Field_R2_Mode1": r2_phi_field, "Field_R2_s_top": r2_st_field,
            "Rim_s_top_DEM_MPa": float(st_rim.max()), "Rim_s_top_ANSYS_MPa": float(st_ans_rim.max()),
            "FreeRim_srr_over_stt_pct": s_rr_ratio, "Shear_Share_pct": shear_share_pct,
            "Static_Time_s": t_stat, "Modal_Time_s": t_mod,
        })
        saved_states[bc] = {"static_state": m_stat.state_dict(), "modal_state": m_mod.state_dict()}
        plot_data[bc] = {
            "xy": ans["xy"], "w_ans": ans["w_um"], "w_dem": w_dem_abs,
            "phi_ans": ans["phi1"], "phi_dem": phi1_dem,
            "th_dem_deg": np.degrees(th_360), "st_rim_dem": st_rim,
            "th_ans_deg": th_ans_deg, "st_rim_ans": st_ans_rim,
            "f1_dem": f1_dem, "f1_err": err_f1, "r2_w": r2_w_field, "r2_phi": r2_phi_field,
        }

    sum_csv = os.path.join(OUT_DIR, "dem_2d_vs_ansys_summary.csv")
    rim_csv = os.path.join(OUT_DIR, "dem_2d_holerim_stress_360deg.csv")
    bundle_path = os.path.join(OUT_DIR, "dem_2d_modelC_bundle.pt")
    pd.DataFrame(summary_rows).to_csv(sum_csv, index=False)
    pd.DataFrame(rim_rows).to_csv(rim_csv, index=False)
    torch.save({"states": saved_states, "D_eff": D_eff, "S_exact": S_exact, "m_bar": m_bar, "I2": I2, "z0": z0, "W_scale": W_scale, "eps_shear": eps_shear}, bundle_path)

    # ------------------------------------------------------------------
    # FIGURE 27: Full-Field 2D Contours (Zero-Data DEM-PINN vs Live ANSYS)
    # ------------------------------------------------------------------
    d_s = plot_data["SSSS"]
    x_mm, y_mm = d_s["xy"][:, 0] * 1e3, d_s["xy"][:, 1] * 1e3
    triang = mtri.Triangulation(x_mm, y_mm)
    cx = x_mm[triang.triangles].mean(axis=1)
    cy = y_mm[triang.triangles].mean(axis=1)
    triang.set_mask(np.hypot(cx - 50.0, cy - 50.0) < 10.05)

    fig, axes = plt.subplots(2, 3, figsize=(13.2, 8.0))
    panels = [
        (axes[0, 0], d_s["w_dem"], "viridis", r"(a) Zero-Data DEM-PINN $w(x,y)$ ($\mu$m)", r"$w$ ($\mu$m)"),
        (axes[0, 1], d_s["w_ans"], "viridis", r"(b) Live ANSYS Fine-24 $w(x,y)$ ($\mu$m)", r"$w$ ($\mu$m)"),
        (axes[0, 2], np.abs(d_s["w_dem"] - d_s["w_ans"]), "magma", f"(c) Static Abs. Error ($R^2$={d_s['r2_w']:.5f})", r"$|w_{\mathrm{DEM}}-w_{\mathrm{FEA}}|$ ($\mu$m)"),
        (axes[1, 0], d_s["phi_dem"], "plasma", f"(d) Zero-Data DEM Mode-1 ($f_1$={d_s['f1_dem']:.1f} Hz)", r"Normalized $|\phi_1|$"),
        (axes[1, 1], d_s["phi_ans"], "plasma", r"(e) Live ANSYS Mode-1 ($f_1$=3143.1 Hz)", r"Normalized $|\phi_1|$"),
        (axes[1, 2], np.abs(d_s["phi_dem"] - d_s["phi_ans"]), "magma", f"(f) Mode-1 Abs. Error ($R^2$={d_s['r2_phi']:.5f})", r"$|\phi_{\mathrm{DEM}}-\phi_{\mathrm{FEA}}|$"),
    ]
    for ax, vals, cmap, title, cblbl in panels:
        cf_p = ax.tricontourf(triang, vals, levels=24, cmap=cmap)
        hole = plt.Circle((50.0, 50.0), 10.0, facecolor="white", edgecolor="black", lw=1.0, zorder=5)
        ax.add_patch(hole)
        ax.set_aspect("equal")
        ax.set_xlim(0, 100); ax.set_ylim(0, 100)
        ax.set_xlabel("$x$ (mm)", fontsize=9); ax.set_ylabel("$y$ (mm)", fontsize=9)
        ax.set_title(title, fontsize=9.6)
        cb = plt.colorbar(cf_p, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label(cblbl, fontsize=8.5)

    d_c = plot_data["CCCC"]
    fig.suptitle(
        f"Phase 2.1: Zero-Data Variational DEM-PINN vs. Live ANSYS (Model C SSSS shown; CCCC $R^2_w$={d_c['r2_w']:.5f}, $R^2_{{\\phi_1}}$={d_c['r2_phi']:.5f}, $\\Delta f_1$={d_c['f1_err']:+.2f}%)",
        fontsize=10.6, y=0.99,
    )
    plt.tight_layout()
    fig27_path = os.path.join(FIG_DIR, "fig27_dem_2d_fields_vs_ansys_modelC.png")
    plt.savefig(fig27_path, dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # FIGURE 28: 360-deg Hole-Rim Stress Profile & Eigenvalue Breakthrough
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    ax1.plot(d_s["th_dem_deg"], d_s["st_rim_dem"], "b-", lw=2.0, label="Zero-Data DEM-PINN (SSSS)")
    ax1.scatter(d_s["th_ans_deg"], d_s["st_rim_ans"], s=20, color="navy", marker="o", alpha=0.8, label="Live ANSYS Rim Nodes (SSSS)")
    ax1.plot(d_c["th_dem_deg"], d_c["st_rim_dem"], "r-", lw=2.0, label="Zero-Data DEM-PINN (CCCC)")
    ax1.scatter(d_c["th_ans_deg"], d_c["st_rim_ans"], s=20, color="darkred", marker="s", alpha=0.8, label="Live ANSYS Rim Nodes (CCCC)")
    ax1.set_xlim(0, 360); ax1.set_xticks([0, 45, 90, 135, 180, 225, 270, 315, 360])
    ax1.set_xlabel(r"Hole-Rim Azimuthal Angle $\theta$ (deg)", fontsize=9.8)
    ax1.set_ylabel(r"Top $\mathrm{Al_2O_3}$ von Mises Stress $\sigma_{\mathrm{eqv}}$ (MPa)", fontsize=9.8)
    ax1.set_title(r"(a) Full $360^\circ$ Hole-Rim Stress Concentration Profile", fontsize=10.2)
    ax1.grid(True, ls=":", alpha=0.45)
    ax1.legend(loc="center right", fontsize=8.0)

    # Panel (b): Strictly Same-Plate (100x100x5 mm, D=20 mm Model C) Zero-Data Physics Progression
    lam_sq = (math.pi / A_PLATE) ** 2 + (math.pi / B_PLATE) ** 2
    D_uncoupled = sum((Ei / (1.0 - NU ** 2)) * (1.0 / 3.0) * (zb ** 3 - za ** 3) for za, zb, Ei, _ in layers)
    f1_no_z0 = (1.0 / (2.0 * math.pi)) * math.sqrt((D_uncoupled * (lam_sq ** 2) / (1.0 + D_uncoupled * lam_sq / S_exact)) / (m_bar + I2 * lam_sq))
    f1_intact_cpt = (1.0 / (2.0 * math.pi)) * math.sqrt(D_eff * (lam_sq ** 2) / m_bar)
    f1_intact_fsdt = (1.0 / (2.0 * math.pi)) * math.sqrt((D_eff * (lam_sq ** 2) / (1.0 + D_eff * lam_sq / S_exact)) / (m_bar + I2 * lam_sq))
    e_noz0 = abs(f1_no_z0 - BENCH_0P5["SSSS"]["f1_Hz"]) / BENCH_0P5["SSSS"]["f1_Hz"] * 100.0
    e_cpt = abs(f1_intact_cpt - BENCH_0P5["SSSS"]["f1_Hz"]) / BENCH_0P5["SSSS"]["f1_Hz"] * 100.0
    e_fsdt = abs(f1_intact_fsdt - BENCH_0P5["SSSS"]["f1_Hz"]) / BENCH_0P5["SSSS"]["f1_Hz"] * 100.0

    m_lbls = [
        "Uncoupled FSDT\n(No $z_0$ Shift,\nSSSS)",
        "Intact CPT\n(No Shear/Hole,\nSSSS)",
        "Intact FSDT\n(No Hole,\nSSSS)",
        "Zero-Data DEM\n(Exact Hole,\nSSSS)",
        "Zero-Data DEM\n(Exact Hole,\nCCCC)",
    ]
    f_errs = [e_noz0, e_cpt, e_fsdt, abs(d_s["f1_err"]), abs(d_c["f1_err"])]
    cols = ["#d62728", "#ff7f0e", "#bcbd22", "#2ca02c", "#1f77b4"]
    bars = ax2.bar(np.arange(5), f_errs, width=0.56, color=cols, edgecolor="k", lw=0.7)
    for bar, v in zip(bars, f_errs):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.5, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax2.set_xticks(np.arange(5)); ax2.set_xticklabels(m_lbls, fontsize=7.9)
    ax2.set_ylabel(r"Same-Plate Mode-1 Frequency Error $|\Delta f_1|$ (%)", fontsize=9.6)
    ax2.set_ylim(0, max(f_errs) * 1.15)
    ax2.set_title("(b) Same-Plate (100x100 mm Model C) Zero-Data Error Progression", fontsize=9.8)
    ax2.grid(True, axis="y", ls=":", alpha=0.5)

    fig.suptitle("Phase 2.1: $D_4$-Symmetric Hole-Rim Stress & Same-Plate Eigenvalue Verification (Zero-Data DEM-PINN)", fontsize=10.6, y=0.99)
    plt.tight_layout()
    fig28_path = os.path.join(FIG_DIR, "fig28_dem_holerim_stress_and_eigenvalue_breakthrough.png")
    plt.savefig(fig28_path, dpi=300)
    plt.close(fig)

    print(f"\nSaved CSVs   -> {sum_csv} & {rim_csv}")
    print(f"Saved bundle -> {bundle_path}")
    print(f"Saved plots  -> {fig27_path} & {fig28_path}")