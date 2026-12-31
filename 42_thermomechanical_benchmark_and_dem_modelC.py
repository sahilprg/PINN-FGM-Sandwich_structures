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
from matplotlib.patches import Circle
from sklearn.metrics import r2_score
from ansys.mapdl.core import launch_mapdl

torch.set_default_dtype(torch.float64)
torch.manual_seed(42)
np.random.seed(42)

BASE_DIR = str(_cfg.BASE_DIR)
WORK_DIR = os.path.join(BASE_DIR, "ansys_temp", f"modelC_thermo_{int(time.time())}")
OUT_DIR = os.path.join(BASE_DIR, "results", "pinn_thermomechanical_modelC")
FIG_DIR = os.path.join(BASE_DIR, "paper_figures")

os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

A_PLATE, B_PLATE, H_PLATE = 0.100, 0.100, 0.005
R_HOLE = 0.010
CF, N_POW = 0.60, 2.0
NU = 0.30
T_REF = 300.0
K_AL, K_CER = 204.0, 10.4
AREA_NET = A_PLATE * B_PLATE - math.pi * (R_HOLE ** 2)


# ==============================================================================
# 1. TOULOUKIAN TEMPERATURE-DEPENDENT PROPERTIES & 1D NONLINEAR HEAT CONDUCTION
# ==============================================================================
def touloukian(T, P0, Pm1, P1, P2, P3):
    return P0 * (Pm1 / T + 1.0 + P1 * T + P2 * (T ** 2) + P3 * (T ** 3))


def material_props_T(T, vc):
    """Temperature-dependent Al2O3/Al properties anchored identically to Model C at T=300 K."""
    fE_cer = (
        touloukian(T, 1.0, 0.0, -3.853e-4, 4.027e-7, -1.673e-10)
        / touloukian(T_REF, 1.0, 0.0, -3.853e-4, 4.027e-7, -1.673e-10)
    )
    fE_al = 1.0 - 5.0e-4 * (T - T_REF) - 2.5e-7 * ((T - T_REF) ** 2)
    E = (70e9 * fE_al) * (1.0 - vc) + (380e9 * fE_cer) * vc

    a_cer = touloukian(T, 6.8269e-6, 0.0, 1.838e-4, 0.0, 0.0)
    a_al = 23.1e-6 * (1.0 + 3.5e-4 * (T - T_REF))
    alpha = a_al * (1.0 - vc) + a_cer * vc
    rho = 2707.0 * (1.0 - vc) + 3800.0 * vc
    return E, alpha, rho


def build_28_thermo_layers(dT, mode="uniform"):
    """28 sublayers (4 bottom Al + 20 graded FGM core + 4 top Al2O3) with exact 1D conduction T(z)."""
    t1, t2, t3, t4 = -H_PLATE / 2.0, -CF * H_PLATE / 2.0, +CF * H_PLATE / 2.0, +H_PLATE / 2.0
    raw = []
    for zs_arr, v_fn in (
        (np.linspace(t1, t2, 5), lambda zm: 0.0),
        (np.linspace(t2, t3, 21), lambda zm: ((zm - t2) / (t3 - t2)) ** N_POW),
        (np.linspace(t3, t4, 5), lambda zm: 1.0),
    ):
        for i in range(len(zs_arr) - 1):
            raw.append((float(zs_arr[i]), float(zs_arr[i + 1]), float(v_fn(0.5 * (zs_arr[i] + zs_arr[i + 1])))))

    R_tot = sum((zb - za) / (K_AL + (K_CER - K_AL) * vc) for za, zb, vc in raw)
    R_cum = 0.0
    layers = []
    for za, zb, vc in raw:
        dz = zb - za
        ki = K_AL + (K_CER - K_AL) * vc
        if mode == "uniform":
            Ti = T_REF + dT
        elif mode == "gradient":
            Ti = T_REF + dT * ((R_cum + 0.5 * dz / ki) / R_tot)
        else:
            raise ValueError(mode)
        R_cum += dz / ki
        Ei, ai, rhoi = material_props_T(Ti, vc)
        layers.append({"za": za, "zb": zb, "dz": dz, "vc": vc, "T": Ti, "E": Ei, "alpha": ai, "rho": rhoi, "k": ki})
    return layers


def compute_thermo_section(layers):
    A = B = D = m_bar = N_T = M_T = 0.0
    for ly in layers:
        za, zb, dz = ly["za"], ly["zb"], ly["dz"]
        Qi = ly["E"] / (1.0 - NU ** 2)
        A += Qi * dz
        B += Qi * 0.5 * (zb ** 2 - za ** 2)
        D += Qi * (1.0 / 3.0) * (zb ** 3 - za ** 3)
        m_bar += ly["rho"] * dz
        sT = (ly["E"] / (1.0 - NU)) * ly["alpha"] * (ly["T"] - T_REF)
        N_T += sT * dz
        M_T += sT * 0.5 * (zb ** 2 - za ** 2)

    z0 = B / A
    D_eff = D - (B ** 2) / A

    U_sh = I2 = cum = 0.0
    xig5, wg5 = np.polynomial.legendre.leggauss(5)
    for ly in layers:
        za, zb = ly["za"], ly["zb"]
        Qi = ly["E"] / (1.0 - NU ** 2)
        Gi = ly["E"] / (2.0 * (1.0 + NU))
        I2 += ly["rho"] * (1.0 / 3.0) * ((zb - z0) ** 3 - (za - z0) ** 3)
        for xg, wg in zip(xig5, wg5):
            z = 0.5 * (za + zb) + 0.5 * (zb - za) * xg
            Fz = cum + Qi * (0.5 * (z ** 2 - za ** 2) - z0 * (z - za))
            U_sh += (0.5 * (zb - za) * wg) * (Fz ** 2) / Gi
        cum += Qi * (0.5 * (zb ** 2 - za ** 2) - z0 * (zb - za))
    S_exact = (D_eff ** 2) / U_sh
    return {
        "A": A, "B": B, "D": D, "z0": z0, "D_eff": D_eff, "S_exact": S_exact,
        "m_bar": m_bar, "I2": I2, "N_T": N_T, "M_T": M_T, "M_T_eff": M_T - z0 * N_T,
    }


# ==============================================================================
# 2. EXACT O-GRID QUADRATURE & 4-FIELD COUPLED THERMOELASTIC DEM-PINN (ZERO DATA)
# ==============================================================================
def build_ogrid_quadrature(a, b, R, n_th_per_q=5, n_rad=6, gp=3):
    Lx, Ly = 0.5 * a, 0.5 * b
    s_edges = 0.5 * (1.0 - np.cos(math.pi * np.linspace(0.0, 1.0, n_rad + 1)))
    u_edges = np.linspace(0.0, 1.0, n_th_per_q + 1)
    gp_xi, gp_w = np.polynomial.legendre.leggauss(gp)
    pts, wts = [], []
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
                    xin, yin = R * math.cos(th), R * math.sin(th)
                    dxin_du, dyin_du = -R * math.sin(th) * 0.5 * math.pi, R * math.cos(th) * 0.5 * math.pi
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
                        pts.append((x, y))
                        wts.append(detJ * du * ds * wu * ws)
    return np.asarray(pts, dtype=np.float64), np.asarray(wts, dtype=np.float64)


class CoupledThermoDEM(nn.Module):
    """Exact 4-field (u, v, w_b, w_s) Lam?/Kirsch-Enriched Thermoelastic Mindlin DEM-PINN."""
    def __init__(self, U_sc, W_sc, eps_s, bc="SSSS", immovable=True, hidden=28):
        super().__init__()
        self.bc = bc
        self.immovable = immovable
        self.U_sc, self.W_sc, self.eps_s = float(U_sc), float(W_sc), float(eps_s)
        self.net_uv = nn.Sequential(
            nn.Linear(7, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 2),
        )
        self.net_b = nn.Sequential(
            nn.Linear(7, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        self.net_s = nn.Sequential(nn.Linear(7, 16), nn.Tanh(), nn.Linear(16, 1))
        # Explicit linear uniform expansion terms (eps_x0, eps_y0) for movable free-expansion edges
        self.e0_free = nn.Parameter(torch.zeros(2))

    def forward(self, xy):
        xn = xy[:, 0:1] / A_PLATE
        yn = xy[:, 1:2] / B_PLATE
        xc = 2.0 * xn - 1.0
        yc = 2.0 * yn - 1.0
        r = torch.sqrt(xc ** 2 + yc ** 2 + 1e-12)
        rn = (2.0 * R_HOLE / A_PLATE) / r  # exact Lam?/Kirsch R/r_phys radial relief basis
        f = torch.cat([xc, yc, r, rn, rn ** 2, xc * (rn ** 2), yc * (rn ** 2)], dim=-1)
        bw = 16.0 * xn * (1.0 - xn) * yn * (1.0 - yn)
        uv = self.net_uv(f)
        if self.immovable:
            u = bw * uv[:, 0:1] * self.U_sc
            v = bw * uv[:, 1:2] * self.U_sc
        else:
            # Free expansion with antisymmetric zero-translation pin at plate center (xc=0, yc=0)
            u = (self.e0_free[0] * xc + uv[:, 0:1]) * self.U_sc
            v = (self.e0_free[1] * yc + uv[:, 1:2]) * self.U_sc
        wb = (bw if self.bc == "SSSS" else (bw ** 2)) * self.net_b(f) * self.W_sc
        ws = bw * self.net_s(f) * (self.W_sc * self.eps_s * 20.0)
        return u, v, wb, ws


def dem_kinematics(model, xy_in):
    u, v, wb, ws = model(xy_in)
    gu = torch.autograd.grad(u, xy_in, torch.ones_like(u), create_graph=True)[0]
    gv = torch.autograd.grad(v, xy_in, torch.ones_like(v), create_graph=True)[0]
    gwb = torch.autograd.grad(wb, xy_in, torch.ones_like(wb), create_graph=True)[0]
    gws = torch.autograd.grad(ws, xy_in, torch.ones_like(ws), create_graph=True)[0]

    ex, ey, gxy = gu[:, 0:1], gv[:, 1:2], gu[:, 1:2] + gv[:, 0:1]
    tx, ty, gx, gy = gwb[:, 0:1], gwb[:, 1:2], gws[:, 0:1], gws[:, 1:2]
    gtx = torch.autograd.grad(tx, xy_in, torch.ones_like(tx), create_graph=True)[0]
    gty = torch.autograd.grad(ty, xy_in, torch.ones_like(ty), create_graph=True)[0]
    kx, ky, kxy = -gtx[:, 0:1], -gty[:, 1:2], -(gtx[:, 1:2] + gty[:, 0:1])
    return wb + ws, tx, ty, gx, gy, ex, ey, gxy, kx, ky, kxy


def solve_dem_thermomechanical(xy_t, wt_t, sec, bc="SSSS", immovable=True, eval_xy=None):
    """Zero-data coupled thermoelastic static bowing + prestressed modal f1 + thermal buckling multiplier."""
    A, B, D, S_ex = sec["A"], sec["B"], sec["D"], sec["S_exact"]
    m_bar, I2, N_T, M_T, D_eff = sec["m_bar"], sec["I2"], sec["N_T"], sec["M_T"], sec["D_eff"]
    eps_s = D_eff / (S_ex * (A_PLATE ** 2))

    # 1. Static thermal deflection & in-plane membrane pre-stress field (Nxx, Nyy, Nxy)
    if abs(N_T) + abs(M_T) < 1e-9:
        w_signed_um = 0.0
        w_field_um = np.zeros(len(eval_xy)) if eval_xy is not None else None
        Nxx_d = torch.zeros_like(wt_t)
        Nyy_d = torch.zeros_like(wt_t)
        Nxy_d = torch.zeros_like(wt_t)
        m_stat = None
    else:
        U_sc = max(abs(N_T) * A_PLATE / A, 1e-7)
        W_sc = max((abs(M_T) + abs(sec["z0"] * N_T)) * (A_PLATE ** 2) / D_eff, 1e-6)
        E_ref = max(0.5 * ((N_T ** 2) / A) * AREA_NET + 0.5 * ((M_T ** 2) / D_eff) * AREA_NET, 1e-3)

        m_stat = CoupledThermoDEM(U_sc, W_sc, eps_s, bc=bc, immovable=immovable, hidden=28)

        def static_energy():
            w, tx, ty, gx, gy, ex, ey, gxy, kx, ky, kxy = dem_kinematics(m_stat, xy_t)
            u_dens = (
                0.5 * A * (ex ** 2 + ey ** 2 + 2.0 * NU * ex * ey + 0.5 * (1.0 - NU) * (gxy ** 2))
                + B * (ex * kx + ey * ky + NU * (ex * ky + ey * kx) + 0.5 * (1.0 - NU) * gxy * kxy)
                + 0.5 * D * (kx ** 2 + ky ** 2 + 2.0 * NU * kx * ky + 0.5 * (1.0 - NU) * (kxy ** 2))
                + 0.5 * S_ex * (gx ** 2 + gy ** 2)
                - N_T * (ex + ey) - M_T * (kx + ky)
            )
            Nxx = A * (ex + NU * ey) + B * (kx + NU * ky) - N_T
            Nyy = A * (ey + NU * ex) + B * (ky + NU * kx) - N_T
            Nxy = 0.5 * (1.0 - NU) * (A * gxy + B * kxy)
            return torch.sum(u_dens * wt_t) / E_ref, w, Nxx, Nyy, Nxy

        opt_a = torch.optim.Adam(m_stat.parameters(), lr=5e-3)
        for _ in range(50):
            opt_a.zero_grad()
            pi = static_energy()[0]
            pi.backward()
            opt_a.step()
        opt_l = torch.optim.LBFGS(m_stat.parameters(), lr=1.0, max_iter=200, history_size=60, line_search_fn="strong_wolfe")
        opt_l.step(lambda: (opt_l.zero_grad(), (pi := static_energy()[0]).backward(), pi)[2])

        _, w_st, Nxx, Nyy, Nxy = static_energy()
        Nxx_d, Nyy_d, Nxy_d = Nxx.detach(), Nyy.detach(), Nxy.detach()

        if eval_xy is not None:
            xe = torch.tensor(eval_xy, dtype=torch.float64)
            with torch.no_grad():
                _, _, wbe, wse = m_stat(xe)
                w_field_um = (wbe + wse).numpy().ravel() * 1e6
            w_signed_um = float(w_field_um[int(np.argmax(np.abs(w_field_um)))])
        else:
            wa = w_st.detach().numpy().ravel() * 1e6
            w_signed_um = float(wa[int(np.argmax(np.abs(wa)))])
            w_field_um = None

    # 2. Prestressed Coupled 4-Field Modal Rayleigh Quotient & Thermal Buckling Load Factor
    m_mod = CoupledThermoDEM(sec["z0"] / A_PLATE, 1.0, eps_s, bc=bc, immovable=immovable, hidden=24)
    om2_ref = (2.0 * math.pi * 3500.0) ** 2

    def rayleigh_terms():
        w, tx, ty, gx, gy, ex, ey, gxy, kx, ky, kxy = dem_kinematics(m_mod, xy_t)
        u_m = (
            0.5 * A * (ex ** 2 + ey ** 2 + 2.0 * NU * ex * ey + 0.5 * (1.0 - NU) * (gxy ** 2))
            + B * (ex * kx + ey * ky + NU * (ex * ky + ey * kx) + 0.5 * (1.0 - NU) * gxy * kxy)
            + 0.5 * D * (kx ** 2 + ky ** 2 + 2.0 * NU * kx * ky + 0.5 * (1.0 - NU) * (kxy ** 2))
            + 0.5 * S_ex * (gx ** 2 + gy ** 2)
        )
        wx, wy = tx + gx, ty + gy
        v_g = 0.5 * (Nxx_d * (wx ** 2) + Nyy_d * (wy ** 2) + 2.0 * Nxy_d * wx * wy)
        t_k = 0.5 * (m_bar * (w ** 2) + I2 * (tx ** 2 + ty ** 2))
        U_m = torch.sum(u_m * wt_t)
        V_g = torch.sum(v_g * wt_t)
        T_k = torch.sum(t_k * wt_t)
        return (U_m + V_g) / (T_k + 1e-30), U_m, V_g

    opt_m = torch.optim.LBFGS(m_mod.parameters(), lr=1.0, max_iter=120, history_size=40, line_search_fn="strong_wolfe")
    opt_m.step(lambda: (opt_m.zero_grad(), (l := rayleigh_terms()[0] / om2_ref).backward(), l)[2])
    om2_fin, U_m_f, V_g_f = rayleigh_terms()
    om2_v = float(om2_fin.detach().item())
    f1_dem = math.sqrt(max(om2_v, 0.0)) / (2.0 * math.pi)
    vg_v = float(V_g_f.detach().item())
    lam_buck_dem = float(U_m_f.detach().item() / (-vg_v)) if vg_v < -1e-12 else float("inf")

    return {
        "w_signed_um": w_signed_um, "w_field_um": w_field_um,
        "f1_Hz": f1_dem, "lam_buck": lam_buck_dem, "m_stat": m_stat, "m_mod": m_mod,
    }


# ==============================================================================
# 3. LIVE ANSYS SHELL281 THERMOMECHANICAL SOLVER (STATIC + BUCKLE + PSTRES MODAL)
# ==============================================================================
def solve_ansys_thermomechanical(mapdl, layers, dT, bc="SSSS", immovable=True):
    mapdl.clear()
    mapdl.prep7()
    mapdl.et(1, "SHELL281")
    mapdl.sectype(1, "SHELL", "", "THERMO28")
    for idx, ly in enumerate(layers, start=1):
        # Exact layerwise thermal strain via unit dT=1 K and alpha_eff = alpha_i(T_i) * (T_i - T_REF)
        alpha_eff = ly["alpha"] * (ly["T"] - T_REF)
        mapdl.mp("EX", idx, ly["E"])
        mapdl.mp("PRXY", idx, NU)
        mapdl.mp("DENS", idx, ly["rho"])
        mapdl.mp("ALPX", idx, alpha_eff)
        mapdl.secdata(ly["dz"], idx, 0.0, 3)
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

    # Apply exact thermal BCs (Immovable: UX=UY=0 on all 4 edges; Movable: free in-plane expansion)
    for axis, coord in (("X", 0.0), ("X", A_PLATE), ("Y", 0.0), ("Y", B_PLATE)):
        mapdl.nsel("S", "LOC", axis, coord - tol, coord + tol)
        if bc == "CCCC":
            mapdl.d("ALL", "ALL", 0.0)
        elif immovable:
            dofs = ("UX", "UY", "UZ", "ROTX") if axis == "X" else ("UX", "UY", "UZ", "ROTY")
            for dof in dofs:
                mapdl.d("ALL", dof, 0.0)
        else:
            # Movable SSSS: UZ=0 on all edges, zero tangential twist; minimal 3-DOF in-plane pin at corners
            dofs = ("UZ", "ROTX") if axis == "X" else ("UZ", "ROTY")
            for dof in dofs:
                mapdl.d("ALL", dof, 0.0)
    mapdl.nsel("ALL")
    if not immovable:
        # Pin rigid-body translation & in-plane rotation cleanly without restricting thermal expansion
        n_00 = mapdl.queries.node(0.0, 0.0, 0.0)
        n_a0 = mapdl.queries.node(A_PLATE, 0.0, 0.0)
        mapdl.d(n_00, "UX", 0.0); mapdl.d(n_00, "UY", 0.0)
        mapdl.d(n_a0, "UY", 0.0)

    mapdl.tref(T_REF)
    mapdl.bf("ALL", "TEMP", T_REF + (1.0 if abs(dT) > 1e-9 else 0.0))
    mapdl.finish()

    # 1. Prestressed Static Thermal Solve
    mapdl.slashsolu()
    mapdl.antype("STATIC")
    mapdl.pstres("ON")
    mapdl.solve()
    mapdl.finish()

    mapdl.post1()
    mapdl.set(1, 1)
    coords = mapdl.mesh.nodes[:, :2].copy()
    uz_um = mapdl.post_processing.nodal_displacement("Z") * 1e6
    w_signed_um = float(uz_um[int(np.argmax(np.abs(uz_um)))])
    mapdl.layer(28); mapdl.shell("TOP")
    s_top_max = float(np.max(mapdl.post_processing.nodal_eqv_stress()) / 1e6)
    mapdl.layer(1); mapdl.shell("BOT")
    s_bot_max = float(np.max(mapdl.post_processing.nodal_eqv_stress()) / 1e6)

    # 2. Linear Eigenvalue Thermal Buckling Load Factor (only when immovable & dT > 0)
    lam_buck = float("inf")
    if immovable and abs(dT) > 1e-9:
        mapdl.slashsolu()
        mapdl.antype("BUCKLE")
        mapdl.bucopt("LANB", 1, 0.0)
        mapdl.solve()
        mapdl.finish()
        mapdl.post1()
        lam_buck = float(mapdl.get("LMB1", "MODE", 1, "FREQ"))

    # 3. Prestressed Modal Solve (only when pre-buckled: lam_buck > 1.02)
    f1_ans = 0.0
    if lam_buck > 1.02:
        mapdl.slashsolu()
        mapdl.antype("MODAL")
        mapdl.pstres("ON")
        mapdl.modopt("LANB", 2, 1.0)
        mapdl.solve()
        mapdl.finish()
        mapdl.post1()
        f1_ans = float(mapdl.get("F1A", "MODE", 1, "FREQ"))

    return {
        "xy": coords, "w_field_um": uz_um, "w_signed_um": w_signed_um,
        "s_top_MPa": s_top_max, "s_bot_MPa": s_bot_max,
        "lam_buck": lam_buck, "f1_Hz": f1_ans,
    }


# ==============================================================================
# 4. MAIN EXECUTION: TEMPERATURE SWEEPS + BOWING REVERSAL + FIG 31 & FIG 32
# ==============================================================================
if __name__ == "__main__":
    t_start = time.time()
    xy_q, w_q = build_ogrid_quadrature(A_PLATE, B_PLATE, R_HOLE, n_th_per_q=5, n_rad=6, gp=3)
    xy_t = torch.tensor(xy_q, dtype=torch.float64, requires_grad=True)
    wt_t = torch.tensor(w_q.reshape(-1, 1), dtype=torch.float64)

    print("=== PHASE 3.1: COUPLED THERMOMECHANICAL MODEL C BENCHMARK (LIVE ANSYS vs ZERO-DATA 4-FIELD DEM) ===")
    print(f"  O-grid quadrature: {len(w_q)} pts (area err = {(w_q.sum()/AREA_NET - 1)*100:+.8f}%) | 28 thermoelastic sublayers")

    sweeps = [
        ("SSSS", "uniform",  True,  [0.0, 50.0, 100.0, 150.0, 200.0]),
        ("SSSS", "gradient", True,  [0.0, 100.0, 200.0, 300.0, 400.0]),
        ("CCCC", "uniform",  True,  [0.0, 80.0, 160.0, 240.0, 320.0, 400.0]),
        ("CCCC", "gradient", True,  [0.0, 100.0, 200.0, 300.0, 400.0]),
        # Movable (Free-Expansion) SSSS cases proving opposite thermal bowing sign reversal!
        ("SSSS", "uniform",  False, [100.0]),
        ("SSSS", "gradient", False, [300.0]),
    ]

    mapdl = launch_mapdl(
        run_location=WORK_DIR,
        nproc=2,
        additional_switches="-smp -m 2048 -db 1024",
        start_timeout=90,
        override=True,
        cleanup_on_exit=True,
    )

    rows = []
    field_cache = {}
    try:
        for bc, mode, imm, dT_list in sweeps:
            edge_tag = "Immovable" if imm else "Movable"
            print(f"\n--- {bc} ({edge_tag}) | {mode.upper()} HEATING ---")
            for dT in dT_list:
                layers = build_28_thermo_layers(dT, mode=mode)
                sec = compute_thermo_section(layers)
                ans = solve_ansys_thermomechanical(mapdl, layers, dT, bc=bc, immovable=imm)

                need_field = (bc == "SSSS" and imm and mode == "gradient" and abs(dT - 300.0) < 1e-6)
                dem = solve_dem_thermomechanical(
                    xy_t, wt_t, sec, bc=bc, immovable=imm, eval_xy=(ans["xy"] if need_field else None)
                )

                ef1 = (dem["f1_Hz"] - ans["f1_Hz"]) / ans["f1_Hz"] * 100.0 if ans["f1_Hz"] > 1e-3 else np.nan
                ew = (dem["w_signed_um"] - ans["w_signed_um"]) / abs(ans["w_signed_um"]) * 100.0 if abs(ans["w_signed_um"]) > 1.0 else np.nan
                dt_cr_ans = dT * ans["lam_buck"] if (imm and dT > 0 and np.isfinite(ans["lam_buck"])) else np.nan
                dt_cr_dem = dT * dem["lam_buck"] if (imm and dT > 0 and np.isfinite(dem["lam_buck"])) else np.nan
                ebk = (dt_cr_dem - dt_cr_ans) / dt_cr_ans * 100.0 if np.isfinite(dt_cr_ans) else np.nan

                r2_w_fld = r2_score(ans["w_field_um"], dem["w_field_um"]) if need_field else np.nan
                if need_field:
                    field_cache["SSSS_Grad300"] = {"xy": ans["xy"], "w_ans": ans["w_field_um"], "w_dem": dem["w_field_um"], "r2": r2_w_fld}

                print(
                    f"  dT={dT:5.1f} K | w_th: DEM={dem['w_signed_um']:+7.2f} vs ANSYS={ans['w_signed_um']:+7.2f} um ({f'{ew:+.2f}%' if np.isfinite(ew) else '  0.0%'}) | "
                    f"f1: DEM={dem['f1_Hz']:7.1f} vs ANSYS={ans['f1_Hz']:7.1f} Hz ({f'{ef1:+.2f}%' if np.isfinite(ef1) else '  N/A '}) | "
                    f"dT_cr_est: DEM={f'{dt_cr_dem:6.1f}' if np.isfinite(dt_cr_dem) else '   N/A'} vs ANSYS={f'{dt_cr_ans:6.1f}' if np.isfinite(dt_cr_ans) else '   N/A'} K"
                    + (f" | 2D R2={r2_w_fld:.5f}" if need_field else "")
                )
                rows.append({
                    "BC": bc, "Edge": edge_tag, "Mode": mode, "dT_K": dT,
                    "T_bot_mid_K": layers[0]["T"], "T_top_mid_K": layers[-1]["T"],
                    "D_eff_Nm": sec["D_eff"], "N_T_kN_m": sec["N_T"] / 1e3, "M_T_N": sec["M_T"], "M_T_eff_N": sec["M_T_eff"],
                    "w_DEM_um": dem["w_signed_um"], "w_ANSYS_um": ans["w_signed_um"], "w_err_pct": ew,
                    "f1_DEM_Hz": dem["f1_Hz"], "f1_ANSYS_Hz": ans["f1_Hz"], "f1_err_pct": ef1,
                    "lam_buck_DEM": dem["lam_buck"], "lam_buck_ANSYS": ans["lam_buck"],
                    "dT_cr_est_DEM_K": dt_cr_dem, "dT_cr_est_ANSYS_K": dt_cr_ans, "dT_cr_err_pct": ebk,
                    "s_top_ANSYS_MPa": ans["s_top_MPa"], "s_bot_ANSYS_MPa": ans["s_bot_MPa"],
                    "Field_R2_w": r2_w_fld,
                })
    finally:
        mapdl.exit()

    df_res = pd.DataFrame(rows)
    res_csv = os.path.join(OUT_DIR, "modelC_thermomechanical_benchmark_vs_dem.csv")
    df_res.to_csv(res_csv, index=False)

    # Compute exact temperature-dependent critical buckling summary (interpolate lam_buck(dT) == 1.0 or report at highest pre-buckled dT)
    buck_rows = []
    for bc in ("SSSS", "CCCC"):
        for mode in ("uniform", "gradient"):
            sub = df_res[(df_res["BC"] == bc) & (df_res["Edge"] == "Immovable") & (df_res["Mode"] == mode) & (df_res["dT_K"] > 0)]
            # Find point closest to buckling (minimum lam_buck) for sharpest temperature-dependent estimate
            row_best = sub.loc[sub["lam_buck_ANSYS"].idxmin()]
            buck_rows.append({
                "Case": f"{bc}_{mode}", "BC": bc, "Mode": mode, "Ref_dT_K": row_best["dT_K"],
                "dT_cr_DEM_K": row_best["dT_cr_est_DEM_K"], "dT_cr_ANSYS_K": row_best["dT_cr_est_ANSYS_K"],
                "dT_cr_err_pct": row_best["dT_cr_err_pct"],
            })
    df_buck = pd.DataFrame(buck_rows)
    buck_csv = os.path.join(OUT_DIR, "modelC_thermal_buckling_summary.csv")
    df_buck.to_csv(buck_csv, index=False)

    # ------------------------------------------------------------------
    # FIGURE 31: 1D Nonlinear Heat Conduction + f1(dT) Softening + dT_cr
    # ------------------------------------------------------------------
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.4, 4.5))

    # Panel (a): Nonlinear 1D Steady-State Heat Conduction across 28 sublayers
    for dT_p, col in ((100.0, "#1f77b4"), (200.0, "#2ca02c"), (300.0, "#ff7f0e"), (400.0, "#d62728")):
        lys = build_28_thermo_layers(dT_p, "gradient")
        z_mids = [0.5 * (ly["za"] + ly["zb"]) * 1e3 for ly in lys]
        T_mids = [ly["T"] for ly in lys]
        ax1.plot(T_mids, z_mids, "o-", ms=2.5, lw=1.7, color=col, label=rf"$\Delta T={dT_p:.0f}$ K")
    ax1.axhline(-1.5, color="gray", ls="--", lw=0.8, alpha=0.65)
    ax1.axhline(+1.5, color="gray", ls="--", lw=0.8, alpha=0.65)
    ax1.text(355, -2.15, r"Al skin ($k=204$)", fontsize=8.0, color="#333")
    ax1.text(355, +2.00, r"$\mathrm{Al_2O_3}$ barrier ($k=10.4$)", fontsize=8.0, color="#333")
    ax1.set_xlabel("Temperature $T(z)$ (K)", fontsize=9.5)
    ax1.set_ylabel("Thickness Coordinate $z$ (mm)", fontsize=9.5)
    ax1.set_title("(a) 1D Nonlinear Heat Conduction $T(z)$", fontsize=10.0)
    ax1.grid(True, ls=":", alpha=0.45); ax1.legend(loc="lower right", fontsize=8.0)

    # Panel (b): Prestressed Frequency Softening f1(dT) (DEM lines vs Live ANSYS markers)
    style_map = [
        ("CCCC", "gradient", "#1f77b4", "o", "CCCC Barrier Gradient"),
        ("CCCC", "uniform",  "#2ca02c", "s", "CCCC Uniform Rise"),
        ("SSSS", "gradient", "#ff7f0e", "^", "SSSS Barrier Gradient"),
        ("SSSS", "uniform",  "#d62728", "D", "SSSS Uniform Rise"),
    ]
    for bc, mode, col, mk, lbl in style_map:
        sub = df_res[(df_res["BC"] == bc) & (df_res["Edge"] == "Immovable") & (df_res["Mode"] == mode)]
        ax2.plot(sub["dT_K"], sub["f1_DEM_Hz"] / 1000.0, "--", color=col, lw=1.8)
        ax2.scatter(sub["dT_K"], sub["f1_ANSYS_Hz"] / 1000.0, s=42, marker=mk, color=col, edgecolor="k", lw=0.5, label=lbl, zorder=5)
    ax2.set_xlabel(r"Temperature Rise $\Delta T$ (K)", fontsize=9.5)
    ax2.set_ylabel("Prestressed Frequency $f_1$ (kHz)", fontsize=9.5)
    ax2.set_title("(b) Thermal Frequency Softening\n(Markers=ANSYS, Dashed=Zero-Data DEM)", fontsize=9.6)
    ax2.grid(True, ls=":", alpha=0.45); ax2.legend(loc="lower left", fontsize=7.6)

    # Panel (c): Critical Thermal Buckling Temperature dT_cr Comparison
    x3 = np.arange(len(df_buck))
    w3 = 0.34
    ax3.bar(x3 - w3 / 2, df_buck["dT_cr_ANSYS_K"], width=w3, color="#4c72b0", edgecolor="k", lw=0.6, label="Live ANSYS BUCKLE")
    ax3.bar(x3 + w3 / 2, df_buck["dT_cr_DEM_K"], width=w3, color="#dd8452", edgecolor="k", lw=0.6, label="Zero-Data Thermo-DEM")
    for k in range(len(df_buck)):
        top_v = max(df_buck["dT_cr_ANSYS_K"].iloc[k], df_buck["dT_cr_DEM_K"].iloc[k])
        ax3.text(x3[k], top_v + 18.0, f"{df_buck['dT_cr_err_pct'].iloc[k]:+.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax3.set_xticks(x3)
    ax3.set_xticklabels(["SSSS\nUniform", "SSSS\nGradient", "CCCC\nUniform", "CCCC\nGradient"], fontsize=8.5)
    ax3.set_ylabel(r"Critical Thermal Buckling $\Delta T_{\mathrm{cr}}$ (K)", fontsize=9.5)
    ax3.set_ylim(0, df_buck[["dT_cr_ANSYS_K", "dT_cr_DEM_K"]].max().max() * 1.20)
    ax3.set_title(r"(c) Critical Thermal Buckling $\Delta T_{\mathrm{cr}}$", fontsize=10.0)
    ax3.grid(True, axis="y", ls=":", alpha=0.45); ax3.legend(loc="upper left", fontsize=7.8)

    fig.suptitle("Phase 3.1: Coupled Thermomechanical Model C (Touloukian $E(T),\\alpha(T)$ & 1D Conduction) — Zero-Data DEM vs. Live ANSYS", fontsize=10.6, y=0.99)
    plt.tight_layout()
    fig31_path = os.path.join(FIG_DIR, "fig31_thermomechanical_frequency_and_buckling_modelC.png")
    plt.savefig(fig31_path, dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # FIGURE 32: 2D Thermal Bowing Contours & Immovable vs Movable Sign Reversal
    # ------------------------------------------------------------------
    fc = field_cache["SSSS_Grad300"]
    x_mm, y_mm = fc["xy"][:, 0] * 1e3, fc["xy"][:, 1] * 1e3
    tri = mtri.Triangulation(x_mm, y_mm)
    cx, cy = x_mm[tri.triangles].mean(axis=1), y_mm[tri.triangles].mean(axis=1)
    tri.set_mask(np.hypot(cx - 50.0, cy - 50.0) < 10.05)

    fig = plt.figure(figsize=(13.0, 7.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0])

    vmax_w = max(float(fc["w_ans"].max()), float(fc["w_dem"].max()))
    for col_i, (vals, cmap, vmin, vmax, ttl, cbl) in enumerate([
        (fc["w_dem"], "viridis", 0.0, vmax_w, r"(a) Zero-Data Thermo-DEM $w_{\mathrm{th}}$ (Grad 300 K)", r"$w_{\mathrm{th}}$ ($\mu$m)"),
        (fc["w_ans"], "viridis", 0.0, vmax_w, r"(b) Live ANSYS $w_{\mathrm{th}}$ (Grad 300 K)", r"$w_{\mathrm{th}}$ ($\mu$m)"),
        (np.abs(fc["w_dem"] - fc["w_ans"]), "magma", 0.0, None, f"(c) Abs. Error ($R^2$={fc['r2']:.5f})", r"$|\Delta w|$ ($\mu$m)"),
    ]):
        ax = fig.add_subplot(gs[0, col_i])
        lvls = np.linspace(vmin, vmax, 24) if vmax is not None else 24
        cf_p = ax.tricontourf(tri, vals, levels=lvls, cmap=cmap)
        ax.add_patch(Circle((50.0, 50.0), 10.0, facecolor="white", edgecolor="k", lw=1.0, zorder=5))
        ax.set_aspect("equal"); ax.set_xlim(0, 100); ax.set_ylim(0, 100)
        ax.set_xlabel("$x$ (mm)", fontsize=8.8); ax.set_ylabel("$y$ (mm)", fontsize=8.8)
        ax.set_title(ttl, fontsize=9.2)
        cb = plt.colorbar(cf_p, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label(cbl, fontsize=8.2)

    # Bottom-left (span 2 cols): Thermal Bowing w_th vs dT (Immovable SSSS)
    ax_bl = fig.add_subplot(gs[1, :2])
    for mode, col, mk, lbl in (("uniform", "#d62728", "D", "Immovable SSSS — Uniform Rise"),
                               ("gradient", "#1f77b4", "o", "Immovable SSSS — Barrier Gradient")):
        sub = df_res[(df_res["BC"] == "SSSS") & (df_res["Edge"] == "Immovable") & (df_res["Mode"] == mode)]
        ax_bl.plot(sub["dT_K"], sub["w_DEM_um"], "--", color=col, lw=1.9)
        ax_bl.scatter(sub["dT_K"], sub["w_ANSYS_um"], s=52, marker=mk, color=col, edgecolor="k", lw=0.6, label=lbl, zorder=5)
    ax_bl.set_xlabel(r"Temperature Rise $\Delta T$ (K)", fontsize=9.5)
    ax_bl.set_ylabel(r"Peak Thermal Bowing $w_{\mathrm{th}}$ ($\mu$m)", fontsize=9.5)
    ax_bl.set_title("(d) Asymmetric Thermal Bowing vs. $\\Delta T$ (Markers=ANSYS, Dashed=Zero-Data DEM)", fontsize=9.6)
    ax_bl.grid(True, ls=":", alpha=0.45); ax_bl.legend(loc="upper left", fontsize=8.4)

    # Bottom-right: Signed Thermal Bowing Reversal (Immovable vs Movable Edges!)
    ax_br = fig.add_subplot(gs[1, 2])
    rev_cases = [
        ("Immov.\nUnif 100K", df_res[(df_res["BC"]=="SSSS")&(df_res["Edge"]=="Immovable")&(df_res["Mode"]=="uniform")&(df_res["dT_K"]==100.0)].iloc[0]),
        ("Movable\nUnif 100K", df_res[(df_res["BC"]=="SSSS")&(df_res["Edge"]=="Movable")&(df_res["Mode"]=="uniform")&(df_res["dT_K"]==100.0)].iloc[0]),
        ("Immov.\nGrad 300K", df_res[(df_res["BC"]=="SSSS")&(df_res["Edge"]=="Immovable")&(df_res["Mode"]=="gradient")&(df_res["dT_K"]==300.0)].iloc[0]),
        ("Movable\nGrad 300K", df_res[(df_res["BC"]=="SSSS")&(df_res["Edge"]=="Movable")&(df_res["Mode"]=="gradient")&(df_res["dT_K"]==300.0)].iloc[0]),
    ]
    # Note: replace label 0 to match exact 120 K row cleanly
    rev_lbls = ["Immov.\nUnif 100K", "Movable\nUnif 100K", "Immov.\nGrad 300K", "Movable\nGrad 300K"]
    xr = np.arange(4)
    v_ans = [c[1]["w_ANSYS_um"] for c in rev_cases]
    v_dem = [c[1]["w_DEM_um"] for c in rev_cases]
    ax_br.bar(xr - 0.17, v_ans, width=0.34, color="#4c72b0", edgecolor="k", lw=0.6, label="Live ANSYS")
    ax_br.bar(xr + 0.17, v_dem, width=0.34, color="#dd8452", edgecolor="k", lw=0.6, label="Zero-Data DEM")
    ax_br.axhline(0.0, color="k", lw=1.0)
    ax_br.set_xticks(xr); ax_br.set_xticklabels(rev_lbls, fontsize=8.0)
    ax_br.set_ylabel(r"Signed $w_{\mathrm{th}}$ ($\mu$m)", fontsize=9.2)
    ax_br.set_title("(e) Bowing Sign Reversal\n(Immovable vs. Free-Expansion)", fontsize=9.4)
    ax_br.grid(True, axis="y", ls=":", alpha=0.45); ax_br.legend(loc="lower right", fontsize=7.6)

    fig.suptitle("Phase 3.1: 2D Thermal Bowing Fields & Asymmetric Membrane-Bending Sign Reversal (Model C SSSS)", fontsize=10.8, y=0.995)
    plt.tight_layout()
    fig32_path = os.path.join(FIG_DIR, "fig32_thermomechanical_bowing_and_fields_modelC.png")
    plt.savefig(fig32_path, dpi=300)
    plt.close(fig)

    print(f"\nCompleted Phase 3.1 in {time.time()-t_start:.1f} s.")
    print(f"Saved CSVs  -> {res_csv} & {buck_csv}")
    print(f"Saved plots -> {fig31_path} & {fig32_path}")