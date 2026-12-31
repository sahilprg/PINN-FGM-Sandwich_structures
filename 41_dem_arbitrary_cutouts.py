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
from matplotlib.patches import Circle, Ellipse
from sklearn.metrics import r2_score
from ansys.mapdl.core import launch_mapdl

torch.set_default_dtype(torch.float64)
torch.manual_seed(42)
np.random.seed(42)

BASE_DIR = str(_cfg.BASE_DIR)
WORK_DIR = os.path.join(BASE_DIR, "ansys_temp", f"modelC_dem_arb_{int(time.time())}")
OUT_DIR = os.path.join(BASE_DIR, "results", "pinn_dem_arbitrary_cutouts_modelC")
FIG_DIR = os.path.join(BASE_DIR, "paper_figures")

os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

A_PLATE, B_PLATE, H_PLATE = 0.100, 0.100, 0.005
CF, N_POW = 0.60, 2.0
E_AL, NU, RHO_AL = 70e9, 0.30, 2707.0
E_CER, RHO_CER = 380e9, 3800.0
LOAD_N = 500.0


# ==============================================================================
# 1. EXACT 22-LAYER MODEL C SECTION CONSTANTS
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

    U_shear = I2 = cum = 0.0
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
    return layers, z0, D_eff, S_exact, m_bar, I2


# ==============================================================================
# 2. GENERALIZED EXACT MULTI-BOX O-GRID GAUSS-LEGENDRE QUADRATURE
# ==============================================================================
def build_box_ogrid_quadrature(x0, x1, y0, y1, cx, cy, rx, ry, phi_rad=0.0, n_th_per_q=6, n_rad=7, gp=3):
    """Exact 4-sector O-grid quadrature over [x0,x1]x[y0,y1] minus a rotated/off-centre ellipse."""
    corners = [(x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    c_phi, s_phi = math.cos(phi_rad), math.sin(phi_rad)

    t_c = []
    for xk, yk in corners:
        dx, dy = xk - cx, yk - cy
        dxl = dx * c_phi + dy * s_phi
        dyl = -dx * s_phi + dy * c_phi
        t_c.append(math.atan2(dyl / ry, dxl / rx))
    for i in range(1, 4):
        while t_c[i] <= t_c[i - 1]:
            t_c[i] += 2.0 * math.pi
    t_c.append(t_c[0] + 2.0 * math.pi)

    edges = [
        ((x1, y0), (x1, y1)),  # East
        ((x1, y1), (x0, y1)),  # North
        ((x0, y1), (x0, y0)),  # West
        ((x0, y0), (x1, y0)),  # South
    ]

    v = np.linspace(0.0, 1.0, n_rad + 1)
    s_edges = 0.5 * (1.0 - np.cos(math.pi * v))
    u_edges = np.linspace(0.0, 1.0, n_th_per_q + 1)
    gp_xi, gp_w = np.polynomial.legendre.leggauss(gp)

    pts, wts = [], []
    for q in range(4):
        t0, t1 = t_c[q], t_c[q + 1]
        dt_du = t1 - t0
        (xa, ya), (xb, yb) = edges[q]
        dxout_du, dyout_du = xb - xa, yb - ya

        for iu in range(n_th_per_q):
            u0, u1 = u_edges[iu], u_edges[iu + 1]
            du = 0.5 * (u1 - u0)
            for ir in range(n_rad):
                s0, s1 = s_edges[ir], s_edges[ir + 1]
                ds = 0.5 * (s1 - s0)
                for xi_u, wu in zip(gp_xi, gp_w):
                    u = 0.5 * (u0 + u1) + du * xi_u
                    t = t0 + u * dt_du
                    ct, st = math.cos(t), math.sin(t)
                    ex, ey = rx * ct, ry * st
                    dex, dey = -rx * st * dt_du, ry * ct * dt_du
                    xin = cx + ex * c_phi - ey * s_phi
                    yin = cy + ex * s_phi + ey * c_phi
                    dxin_du = dex * c_phi - dey * s_phi
                    dyin_du = dex * s_phi + dey * c_phi
                    xout = xa + u * dxout_du
                    yout = ya + u * dyout_du

                    for xi_s, ws in zip(gp_xi, gp_w):
                        s = 0.5 * (s0 + s1) + ds * xi_s
                        x = (1.0 - s) * xin + s * xout
                        y = (1.0 - s) * yin + s * yout
                        dx_du = (1.0 - s) * dxin_du + s * dxout_du
                        dy_du = (1.0 - s) * dyin_du + s * dyout_du
                        detJ = abs(dx_du * (yout - yin) - dy_du * (xout - xin))
                        pts.append((x, y))
                        wts.append(detJ * du * ds * wu * ws)
    return np.asarray(pts, dtype=np.float64), np.asarray(wts, dtype=np.float64)


def build_topology_quadrature(topo):
    xy_list, w_list = [], []
    hole_area = 0.0
    for box, hole in zip(topo["boxes"], topo["holes"]):
        x0, x1, y0, y1 = box
        cx, cy, rx, ry, phi_deg = hole["cx"], hole["cy"], hole["rx"], hole["ry"], hole["phi_deg"]
        xy_b, w_b = build_box_ogrid_quadrature(
            x0, x1, y0, y1, cx, cy, rx, ry, math.radians(phi_deg),
            n_th_per_q=topo["n_th"], n_rad=topo["n_rad"], gp=3
        )
        xy_list.append(xy_b)
        w_list.append(w_b)
        hole_area += math.pi * rx * ry
    xy_all = np.vstack(xy_list)
    w_all = np.concatenate(w_list)
    area_exact = A_PLATE * B_PLATE - hole_area
    return xy_all, w_all, area_exact


# ==============================================================================
# 3. TOPOLOGY-AWARE LOCKING-FREE SHIMPI-MINDLIN DEM-PINN (ZERO DATA)
# ==============================================================================
def build_holes_rim_collocation(holes, n_pts_per_hole=72):
    """Exact parametric rim points, outward unit normals (nx, ny), and tangents (tx, ty) for arbitrary ellipses/circles."""
    pts_l, nx_l, ny_l, tx_l, ty_l = [], [], [], [], []
    th = np.linspace(0.0, 2.0 * math.pi, n_pts_per_hole, endpoint=False)
    for hl in holes:
        cx, cy, rx, ry = hl["cx"], hl["cy"], hl["rx"], hl["ry"]
        phi = math.radians(hl["phi_deg"])
        cp, sp = math.cos(phi), math.sin(phi)
        u, v = rx * np.cos(th), ry * np.sin(th)
        x = cx + cp * u - sp * v
        y = cy + sp * u + cp * v
        du, dv = -rx * np.sin(th), ry * np.cos(th)
        dx, dy = cp * du - sp * dv, sp * du + cp * dv
        ds = np.hypot(dx, dy)
        tx, ty = dx / ds, dy / ds
        nx, ny = ty, -tx
        pts_l.append(np.column_stack([x, y]))
        nx_l.append(nx.reshape(-1, 1)); ny_l.append(ny.reshape(-1, 1))
        tx_l.append(tx.reshape(-1, 1)); ty_l.append(ty.reshape(-1, 1))
    return (
        torch.tensor(np.vstack(pts_l), dtype=torch.float64, requires_grad=True),
        torch.tensor(np.vstack(nx_l), dtype=torch.float64),
        torch.tensor(np.vstack(ny_l), dtype=torch.float64),
        torch.tensor(np.vstack(tx_l), dtype=torch.float64),
        torch.tensor(np.vstack(ty_l), dtype=torch.float64),
    )


def eval_rim_traction_loss(model, xy_rim, nx, ny, tx, ty, D_eff, S_exact, M_ref, a_plate):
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
    loss_r = torch.mean((Mnn / M_ref) ** 2)
    Mtt = (tx ** 2) * Mxx + (ty ** 2) * Myy + 2.0 * tx * ty * Mxy
    ratio_nn_tt = float(torch.max(torch.abs(Mnn)).detach().item() / max(float(torch.max(torch.abs(Mtt)).detach().item()), 1e-12) * 100.0)
    return loss_r, ratio_nn_tt


class TopologyShimpiDEM(nn.Module):
    def __init__(self, a, b, holes, W_scale, eps_shear, hidden=40):
        super().__init__()
        self.a, self.b = float(a), float(b)
        self.holes = holes
        self.W_scale = float(W_scale)
        self.eps_shear = float(eps_shear)
        in_dim = 2 + 8 * len(holes)
        self.net_b = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        self.net_s = nn.Sequential(
            nn.Linear(in_dim, 24), nn.Tanh(),
            nn.Linear(24, 1),
        )

    def _features(self, xy):
        xn = xy[:, 0:1] / self.a
        yn = xy[:, 1:2] / self.b
        xc = 2.0 * xn - 1.0
        yc = 2.0 * yn - 1.0
        feats = [xc, yc]
        for h in self.holes:
            dx = xy[:, 0:1] - h["cx"]
            dy = xy[:, 1:2] - h["cy"]
            phi = math.radians(h["phi_deg"])
            c_p, s_p = math.cos(phi), math.sin(phi)
            dxl = dx * c_p + dy * s_p
            dyl = -dx * s_p + dy * c_p
            ux = dxl / h["rx"]
            uy = dyl / h["ry"]
            rho2 = ux ** 2 + uy ** 2 + 1e-12
            rho = torch.sqrt(rho2)
            # Exact nonsingular exterior harmonics (rho >= 1 everywhere on plate & rim)
            inv1 = 1.0 / rho
            inv2 = 1.0 / rho2
            c1, s1 = ux / rho, uy / rho
            c2, s2 = (ux ** 2 - uy ** 2) / rho2, (2.0 * ux * uy) / rho2
            c4, s4 = c2 ** 2 - s2 ** 2, 2.0 * c2 * s2
            feats.extend([torch.log(rho), inv1, c1 * inv1, s1 * inv1, c2 * inv2, s2 * inv2, c4 * inv2, s4 * inv2])
        return xn, yn, torch.cat(feats, dim=-1)

    def forward_wb_ws(self, xy):
        xn, yn, f = self._features(xy)
        bw = 16.0 * xn * (1.0 - xn) * yn * (1.0 - yn)
        wb = bw * self.net_b(f) * self.W_scale
        ws = bw * self.net_s(f) * (self.W_scale * self.eps_shear * 20.0)
        return wb, ws


def eval_dem_energy(model, xy_in, wt_in, p0_pa, area_net, D_eff, S_exact, m_bar, I2, static=True):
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
        W_ext = torch.sum(p0_pa * w * wt_in)
        return (U - W_ext) / (p0_pa * model.W_scale * area_net), w, ws, kxx, kyy, kxy
    T = torch.sum(0.5 * (m_bar * (w ** 2) + I2 * (tx ** 2 + ty ** 2)) * wt_in)
    return U / (T + 1e-30), w


def predict_dem_on_nodes(model, xy_np, p0_pa, area_net, D_eff, S_exact, m_bar, I2, z0):
    xe = torch.tensor(xy_np, dtype=torch.float64, requires_grad=True)
    _, w_e, _, kxx_e, kyy_e, kxy_e = eval_dem_energy(
        model, xe, torch.ones((len(xy_np), 1)), p0_pa, area_net, D_eff, S_exact, m_bar, I2, static=True
    )
    w_um = np.abs(w_e.detach().numpy().ravel()) * 1e6
    kxx = kxx_e.detach().numpy().ravel()
    kyy = kyy_e.detach().numpy().ravel()
    kxy = kxy_e.detach().numpy().ravel()

    z_top = H_PLATE / 2.0 - z0
    z_bot = -(H_PLATE / 2.0 + z0)
    Qt, Qb = E_CER / (1.0 - NU ** 2), E_AL / (1.0 - NU ** 2)
    Gt, Gb = E_CER / (2.0 * (1.0 + NU)), E_AL / (2.0 * (1.0 + NU))

    sxt, syt, txyt = Qt * z_top * (kxx + NU * kyy) / 1e6, Qt * z_top * (kyy + NU * kxx) / 1e6, Gt * z_top * kxy / 1e6
    sxb, syb, txyb = Qb * z_bot * (kxx + NU * kyy) / 1e6, Qb * z_bot * (kyy + NU * kxx) / 1e6, Gb * z_bot * kxy / 1e6
    st_eqv = np.sqrt(sxt ** 2 - sxt * syt + syt ** 2 + 3.0 * (txyt ** 2))
    sb_eqv = np.sqrt(sxb ** 2 - sxb * syb + syb ** 2 + 3.0 * (txyb ** 2))
    return w_um, st_eqv, sb_eqv


# ==============================================================================
# 4. LIVE ANSYS FINE-24 TRUTH SOLVER FOR ARBITRARY CUT-OUT TOPOLOGIES
# ==============================================================================
def build_ansys_ellipse_area(mapdl, cx, cy, rx, ry, phi_deg):
    """Build exact smooth closed rotated ellipse area in global CSYS 0 via 8 cubic B-splines (32 keypoints)."""
    phi = math.radians(phi_deg)
    c_p, s_p = math.cos(phi), math.sin(phi)
    k_start = int(mapdl.get("KMX", "KP", 0, "NUM", "MAX")) + 1
    l_before = int(mapdl.get("LMX", "LINE", 0, "NUM", "MAX"))

    n_kp = 32
    k_ids = []
    for i in range(n_kp):
        t = 2.0 * math.pi * i / n_kp
        ex, ey = rx * math.cos(t), ry * math.sin(t)
        x = cx + ex * c_p - ey * s_p
        y = cy + ex * s_p + ey * c_p
        kid = k_start + i
        mapdl.k(kid, x, y, 0.0)
        k_ids.append(kid)

    # 8 smooth 5-point cubic B-spline arcs closing cleanly around the ellipse
    l_new = []
    for seg in range(8):
        pts = [k_ids[(4 * seg + j) % n_kp] for j in range(5)]
        mapdl.bsplin(pts[0], pts[1], pts[2], pts[3], pts[4])
        l_new.append(l_before + seg + 1)

    mapdl.al(*l_new)
    return int(mapdl.get("AMX", "AREA", 0, "NUM", "MAX"))


def solve_ansys_topology(mapdl, layers, topo, p0_pa):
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
    a_plate_id = int(mapdl.geometry.anum[0])

    for hole in topo["holes"]:
        before = set(int(a) for a in mapdl.geometry.anum)
        if abs(hole["rx"] - hole["ry"]) < 1e-9:
            mapdl.cyl4(hole["cx"], hole["cy"], hole["rx"])
        else:
            build_ansys_ellipse_area(mapdl, hole["cx"], hole["cy"], hole["rx"], hole["ry"], hole["phi_deg"])
        after = set(int(a) for a in mapdl.geometry.anum)
        a_hole_id = sorted(after - before)[0]
        mapdl.asba(a_plate_id, a_hole_id)
        a_plate_id = int(mapdl.geometry.anum[0])

    tol = 1e-5
    mapdl.esize(A_PLATE / 28.0)  # Fine ~3.6 mm quadratic SHELL281 mesh + refined cut-out edges
    mapdl.lsel("ALL")
    mapdl.lsel("U", "LOC", "X", -tol, tol)
    mapdl.lsel("U", "LOC", "X", A_PLATE - tol, A_PLATE + tol)
    mapdl.lsel("U", "LOC", "Y", -tol, tol)
    mapdl.lsel("U", "LOC", "Y", B_PLATE - tol, B_PLATE + tol)
    mapdl.lesize("ALL", "", "", 10)
    mapdl.lsel("ALL")
    mapdl.mshape(0, "2D")
    mapdl.mshkey(0)
    mapdl.amesh("ALL")

    # Apply exact SSSS (SS1) outer edge BCs
    for axis, coord in (("X", 0.0), ("X", A_PLATE), ("Y", 0.0), ("Y", B_PLATE)):
        mapdl.nsel("S", "LOC", axis, coord - tol, coord + tol)
        dofs = ("UY", "UZ", "ROTX") if axis == "X" else ("UX", "UZ", "ROTY")
        for dof in dofs:
            mapdl.d("ALL", dof, 0.0)
    mapdl.nsel("ALL")
    mapdl.sfa("ALL", 1, "PRES", p0_pa)
    mapdl.sftran()
    mapdl.finish()

    # 1. Static solve + exact 500 N equilibrium gate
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
    if abs(fz - LOAD_N) > 0.005 * LOAD_N:
        raise RuntimeError(f"ANSYS force balance mismatch on {topo['Name']}: {fz:.2f} vs {LOAD_N:.2f} N")

    coords = mapdl.mesh.nodes[:, :2].copy()
    uz_stat = np.abs(mapdl.post_processing.nodal_displacement("Z")) * 1e6
    mapdl.layer(22); mapdl.shell("TOP")
    s_top = mapdl.post_processing.nodal_eqv_stress() / 1e6
    mapdl.layer(1); mapdl.shell("BOT")
    s_bot = mapdl.post_processing.nodal_eqv_stress() / 1e6

    # 2. Modal solve (Mode 1)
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
    phi1 = np.abs(mapdl.post_processing.nodal_displacement("Z"))
    phi1 /= max(float(phi1.max()), 1e-12)

    return {"xy": coords, "w_um": uz_stat, "s_top": s_top, "s_bot": s_bot, "f1_Hz": f1_ans, "phi1": phi1, "fz": fz}


# ==============================================================================
# 5. MAIN EXECUTION: 3 ARBITRARY TOPOLOGIES (ZERO DATA DEM vs LIVE ANSYS)
# ==============================================================================
if __name__ == "__main__":
    layers, z0, D_eff, S_exact, m_bar, I2 = compute_modelC_section()
    eps_shear = D_eff / (S_exact * (A_PLATE ** 2))

    topologies = [
        {
            "Name": "T1_Rotated_Ellipse",
            "Title": "T1: Rotated Ellipse (14x7 mm, 30 deg)",
            "boxes": [(0.0, 0.100, 0.0, 0.100)],
            "holes": [{"cx": 0.050, "cy": 0.050, "rx": 0.014, "ry": 0.007, "phi_deg": 30.0}],
            "n_th": 7, "n_rad": 8,
        },
        {
            "Name": "T2_OffCentre_Circle",
            "Title": "T2: Off-Centre Hole (65, 55 mm; R=10 mm)",
            "boxes": [(0.0, 0.100, 0.0, 0.100)],
            "holes": [{"cx": 0.065, "cy": 0.055, "rx": 0.010, "ry": 0.010, "phi_deg": 0.0}],
            "n_th": 6, "n_rad": 8,
        },
        {
            "Name": "T3_Twin_Holes",
            "Title": "T3: Twin Holes (35,50 & 65,50 mm; R=8 mm)",
            "boxes": [(0.0, 0.050, 0.0, 0.100), (0.050, 0.100, 0.0, 0.100)],
            "holes": [
                {"cx": 0.035, "cy": 0.050, "rx": 0.008, "ry": 0.008, "phi_deg": 0.0},
                {"cx": 0.065, "cy": 0.050, "rx": 0.008, "ry": 0.008, "phi_deg": 0.0},
            ],
            "n_th": 6, "n_rad": 7,
        },
    ]

    print("=== PHASE 2.2: ZERO-DATA VARIATIONAL DEM-PINN ON ARBITRARY CUT-OUT TOPOLOGIES (MODEL C SSSS, 500 N) ===")
    mapdl = launch_mapdl(
        run_location=WORK_DIR,
        nproc=2,
        additional_switches="-smp -m 2048 -db 1024",
        start_timeout=90,
        override=True,
        cleanup_on_exit=True,
    )

    summary_rows = []
    saved_states = {}
    plot_cache = []

    try:
        for topo in topologies:
            xy_q, w_q, area_net = build_topology_quadrature(topo)
            area_err = (w_q.sum() / area_net - 1.0) * 100.0
            p0_pa = LOAD_N / area_net
            W_scale = p0_pa * (A_PLATE ** 4) / (240.0 * D_eff)

            # Live ANSYS truth (post-hoc verification ONLY)
            ans = solve_ansys_topology(mapdl, layers, topo, p0_pa)

            # Zero-Data Variational DEM-PINN static + modal solve
            xy_t = torch.tensor(xy_q, dtype=torch.float64, requires_grad=True)
            wt_t = torch.tensor(w_q.reshape(-1, 1), dtype=torch.float64)

            xy_rt, nx_rt, ny_rt, tx_rt, ty_rt = build_holes_rim_collocation(topo["holes"], n_pts_per_hole=72)
            M_ref_rim = p0_pa * (A_PLATE ** 2) * 0.05
            LAM_RIM = 0.015

            t0 = time.time()
            m_stat = TopologyShimpiDEM(A_PLATE, B_PLATE, topo["holes"], W_scale, eps_shear, hidden=40)

            def static_total_loss():
                pi_e = eval_dem_energy(m_stat, xy_t, wt_t, p0_pa, area_net, D_eff, S_exact, m_bar, I2, True)[0]
                l_r, _ = eval_rim_traction_loss(m_stat, xy_rt, nx_rt, ny_rt, tx_rt, ty_rt, D_eff, S_exact, M_ref_rim, A_PLATE)
                return pi_e + LAM_RIM * l_r

            opt_a = torch.optim.Adam(m_stat.parameters(), lr=5e-3)
            for _ in range(100):
                opt_a.zero_grad()
                pi = static_total_loss()
                pi.backward()
                opt_a.step()
            opt_l = torch.optim.LBFGS(m_stat.parameters(), lr=1.0, max_iter=280, history_size=60, line_search_fn="strong_wolfe")
            opt_l.step(lambda: (opt_l.zero_grad(), (pi := static_total_loss()).backward(), pi)[2])
            _, rim_nn_ratio = eval_rim_traction_loss(m_stat, xy_rt, nx_rt, ny_rt, tx_rt, ty_rt, D_eff, S_exact, M_ref_rim, A_PLATE)
            t_stat = time.time() - t0

            t1 = time.time()
            m_mod = TopologyShimpiDEM(A_PLATE, B_PLATE, topo["holes"], W_scale, eps_shear, hidden=40)
            m_mod.load_state_dict(m_stat.state_dict())
            opt_lm = torch.optim.LBFGS(m_mod.parameters(), lr=1.0, max_iter=150, history_size=60, line_search_fn="strong_wolfe")
            om2_ref = (2.0 * math.pi * 3000.0) ** 2
            opt_lm.step(lambda: (opt_lm.zero_grad(), (l := eval_dem_energy(m_mod, xy_t, wt_t, p0_pa, area_net, D_eff, S_exact, m_bar, I2, False)[0] / om2_ref).backward(), l)[2])
            f1_dem = math.sqrt(float(eval_dem_energy(m_mod, xy_t, wt_t, p0_pa, area_net, D_eff, S_exact, m_bar, I2, False)[0].detach().item())) / (2.0 * math.pi)
            t_mod = time.time() - t1

            # Evaluate full-field accuracy on exact ANSYS nodes (masking corner nodes for stresses)
            w_dem, st_dem, sb_dem = predict_dem_on_nodes(m_stat, ans["xy"], p0_pa, area_net, D_eff, S_exact, m_bar, I2, z0)
            xe_m = torch.tensor(ans["xy"], dtype=torch.float64, requires_grad=True)
            wb_m, ws_m = m_mod.forward_wb_ws(xe_m)
            phi1_dem = np.abs((wb_m + ws_m).detach().numpy().ravel())
            phi1_dem /= max(float(phi1_dem.max()), 1e-12)

            m_corner = ans["s_top"] > 1e-6
            r2_w = r2_score(ans["w_um"], w_dem)
            r2_phi = r2_score(ans["phi1"], phi1_dem)
            r2_st = r2_score(ans["s_top"][m_corner], st_dem[m_corner])

            w_pk_d, w_pk_a = float(w_dem.max()), float(ans["w_um"].max())
            st_pk_d, st_pk_a = float(st_dem.max()), float(ans["s_top"].max())
            sb_pk_d, sb_pk_a = float(sb_dem.max()), float(ans["s_bot"].max())
            ew = (w_pk_d - w_pk_a) / w_pk_a * 100.0
            ef = (f1_dem - ans["f1_Hz"]) / ans["f1_Hz"] * 100.0
            es = (st_pk_d - st_pk_a) / st_pk_a * 100.0

            print(f"\n==================== {topo['Title']} ====================")
            print(f"  Quadrature: {len(w_q)} Gauss pts (area err {area_err:+.8f}%) | ANSYS: {len(ans['xy'])} nodes (|FZ|={ans['fz']:.2f} N)")
            print(f"  DEM solve : static {t_stat:.1f} s | modal {t_mod:.1f} s (0% ANSYS training data)")
            print(f"  w_max     : DEM = {w_pk_d:7.4f} um  vs ANSYS = {w_pk_a:7.4f} um  ({ew:+.3f}%) | Field R^2 = {r2_w:.6f}")
            print(f"  f1        : DEM = {f1_dem:7.2f} Hz  vs ANSYS = {ans['f1_Hz']:7.2f} Hz  ({ef:+.3f}%) | Mode-1 R^2 = {r2_phi:.6f}")
            print(f"  s_top     : DEM = {st_pk_d:7.3f} MPa vs ANSYS = {st_pk_a:7.3f} MPa ({es:+.3f}%) | Corner R^2 = {r2_st:.5f} | Rim |M_nn|/|M_tt| = {rim_nn_ratio:.2f}%")
            print(f"  s_bot     : DEM = {sb_pk_d:7.3f} MPa vs ANSYS = {sb_pk_a:7.3f} MPa | top/bot ratio = {st_pk_d/sb_pk_d:.3f}")

            row = {
                "Topology": topo["Name"], "Quad_Pts": len(w_q), "Quad_Area_Err_pct": area_err,
                "ANSYS_Nodes": len(ans["xy"]), "FSUM_FZ_N": ans["fz"],
                "w_DEM_um": w_pk_d, "w_ANSYS_um": w_pk_a, "w_err_pct": ew, "Field_R2_w": r2_w,
                "f1_DEM_Hz": f1_dem, "f1_ANSYS_Hz": ans["f1_Hz"], "f1_err_pct": ef, "Field_R2_Mode1": r2_phi,
                "s_top_DEM_MPa": st_pk_d, "s_top_ANSYS_MPa": st_pk_a, "s_top_err_pct": es, "Field_R2_s_top": r2_st,
                "s_bot_DEM_MPa": sb_pk_d, "s_bot_ANSYS_MPa": sb_pk_a, "FreeRim_Mnn_over_Mtt_pct": rim_nn_ratio,
                "Static_Time_s": t_stat, "Modal_Time_s": t_mod,
            }
            summary_rows.append(row)
            saved_states[topo["Name"]] = {"static_state": m_stat.state_dict(), "modal_state": m_mod.state_dict(), "holes": topo["holes"]}
            plot_cache.append((topo, ans, w_dem, st_dem, row))
    finally:
        mapdl.exit()

    df_sum = pd.DataFrame(summary_rows)
    sum_csv = os.path.join(OUT_DIR, "dem_arbitrary_cutouts_summary.csv")
    bundle_path = os.path.join(OUT_DIR, "dem_arbitrary_cutouts_bundle.pt")
    df_sum.to_csv(sum_csv, index=False)
    torch.save({"states": saved_states, "D_eff": D_eff, "S_exact": S_exact, "m_bar": m_bar, "I2": I2, "z0": z0}, bundle_path)

    # Helper to mask triangles inside arbitrary holes & draw clean white cut-out patches
    def make_masked_triangulation(xy_m, holes):
        x_mm, y_mm = xy_m[:, 0] * 1e3, xy_m[:, 1] * 1e3
        tri = mtri.Triangulation(x_mm, y_mm)
        cx = x_mm[tri.triangles].mean(axis=1)
        cy = y_mm[tri.triangles].mean(axis=1)
        mask = np.zeros(len(cx), dtype=bool)
        for h in holes:
            dx = cx - h["cx"] * 1e3
            dy = cy - h["cy"] * 1e3
            phi = math.radians(h["phi_deg"])
            dxl = dx * math.cos(phi) + dy * math.sin(phi)
            dyl = -dx * math.sin(phi) + dy * math.cos(phi)
            mask |= ((dxl / (h["rx"] * 1e3)) ** 2 + (dyl / (h["ry"] * 1e3)) ** 2) < 1.02
        tri.set_mask(mask)
        return tri

    def add_hole_patches(ax, holes):
        for h in holes:
            if abs(h["rx"] - h["ry"]) < 1e-9:
                ax.add_patch(Circle((h["cx"] * 1e3, h["cy"] * 1e3), h["rx"] * 1e3, facecolor="white", edgecolor="k", lw=1.0, zorder=5))
            else:
                ax.add_patch(Ellipse((h["cx"] * 1e3, h["cy"] * 1e3), 2 * h["rx"] * 1e3, 2 * h["ry"] * 1e3, angle=h["phi_deg"], facecolor="white", edgecolor="k", lw=1.0, zorder=5))

    # ------------------------------------------------------------------
    # FIGURE 29: 3x3 Full-Field 2D Deflection Contours (DEM vs ANSYS vs Err)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(3, 3, figsize=(13.0, 11.4))
    for row_idx, (topo, ans, w_dem, _, r) in enumerate(plot_cache):
        tri = make_masked_triangulation(ans["xy"], topo["holes"])
        vmax_w = max(float(ans["w_um"].max()), float(w_dem.max()))
        specs = [
            (axes[row_idx, 0], w_dem, "viridis", 0.0, vmax_w, f"{topo['Title']}\nZero-Data DEM $w$ ($w_{{\\max}}$={r['w_DEM_um']:.2f} $\\mu$m)", r"$w$ ($\mu$m)"),
            (axes[row_idx, 1], ans["w_um"], "viridis", 0.0, vmax_w, f"Live ANSYS Fine-28 $w$\n($w_{{\\max}}$={r['w_ANSYS_um']:.2f} $\\mu$m, $\\Delta w$={r['w_err_pct']:+.2f}%)", r"$w$ ($\mu$m)"),
            (axes[row_idx, 2], np.abs(w_dem - ans["w_um"]), "magma", 0.0, None, f"Absolute Error $|w_{{\\mathrm{{DEM}}}}-w_{{\\mathrm{{FEA}}}}|$\n($R^2_w$={r['Field_R2_w']:.5f}, $\\Delta f_1$={r['f1_err_pct']:+.2f}%)", r"$|\Delta w|$ ($\mu$m)"),
        ]
        for ax, vals, cmap, vmin, vmax, title, cblbl in specs:
            lvls = np.linspace(vmin, vmax, 24) if vmax is not None else 24
            cf_p = ax.tricontourf(tri, vals, levels=lvls, cmap=cmap)
            add_hole_patches(ax, topo["holes"])
            ax.set_aspect("equal"); ax.set_xlim(0, 100); ax.set_ylim(0, 100)
            ax.set_xlabel("$x$ (mm)", fontsize=8.8); ax.set_ylabel("$y$ (mm)", fontsize=8.8)
            ax.set_title(title, fontsize=9.0)
            cb = plt.colorbar(cf_p, ax=ax, fraction=0.046, pad=0.04)
            cb.set_label(cblbl, fontsize=8.2)

    fig.suptitle("Phase 2.2: Zero-Data Variational DEM-PINN vs. Live ANSYS on Arbitrary Cut-Out Topologies (Model C SSSS, 500 N)", fontsize=11.0, y=0.995)
    plt.tight_layout()
    fig29_path = os.path.join(FIG_DIR, "fig29_dem_arbitrary_cutouts_fields.png")
    plt.savefig(fig29_path, dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # FIGURE 30: Top-Skin Stress Contours + Quantitative Metric Comparison
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(13.2, 7.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.2, 1.0])

    for i, (topo, ans, _, st_dem, r) in enumerate(plot_cache):
        ax = fig.add_subplot(gs[0, i])
        tri = make_masked_triangulation(ans["xy"], topo["holes"])
        cf_p = ax.tricontourf(tri, st_dem, levels=24, cmap="inferno")
        add_hole_patches(ax, topo["holes"])
        ax.set_aspect("equal"); ax.set_xlim(0, 100); ax.set_ylim(0, 100)
        ax.set_xlabel("$x$ (mm)", fontsize=8.8); ax.set_ylabel("$y$ (mm)", fontsize=8.8)
        ax.set_title(
            f"{topo['Title']}\nZero-Data DEM $\\sigma_{{\\mathrm{{top}}}}$: {r['s_top_DEM_MPa']:.2f} vs {r['s_top_ANSYS_MPa']:.2f} MPa ($R^2$={r['Field_R2_s_top']:.4f})",
            fontsize=8.8,
        )
        cb = plt.colorbar(cf_p, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label(r"$\sigma_{\mathrm{top}}$ (MPa)", fontsize=8.2)

    x_b = np.arange(len(df_sum))
    short_lbls = ["T1: Rotated\nEllipse (30°)", "T2: Off-Centre\nCircle (65,55)", "T3: Twin\nHoles (R=8)"]
    bar_specs = [
        (0, "f1_DEM_Hz", "f1_ANSYS_Hz", "f1_err_pct", "Frequency $f_1$ (Hz)", "(d) Mode-1 Frequency ($f_1$)"),
        (1, "w_DEM_um", "w_ANSYS_um", "w_err_pct", r"Peak Deflection $w_{\max}$ ($\mu$m)", r"(e) Peak Static Deflection ($w_{\max}$)"),
        (2, "s_top_DEM_MPa", "s_top_ANSYS_MPa", "s_top_err_pct", r"Peak Top Stress $\sigma_{\mathrm{top}}$ (MPa)", r"(f) Peak Ceramic Stress ($\sigma_{\mathrm{top}}$)"),
    ]
    w_bar = 0.34
    for col_i, c_dem, c_ans, c_err, ylbl, ttl in bar_specs:
        ax = fig.add_subplot(gs[1, col_i])
        v_d = df_sum[c_dem].values
        v_a = df_sum[c_ans].values
        ax.bar(x_b - w_bar / 2, v_a, width=w_bar, color="#4c72b0", edgecolor="k", lw=0.6, label="Live ANSYS")
        ax.bar(x_b + w_bar / 2, v_d, width=w_bar, color="#dd8452", edgecolor="k", lw=0.6, label="Zero-Data DEM")
        for k in range(len(x_b)):
            top_v = max(v_a[k], v_d[k])
            ax.text(x_b[k], top_v * 1.03, f"{df_sum[c_err].iloc[k]:+.2f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
        ax.set_xticks(x_b); ax.set_xticklabels(short_lbls, fontsize=8.5)
        ax.set_ylabel(ylbl, fontsize=9.0); ax.set_title(ttl, fontsize=9.6)
        ax.set_ylim(0, max(v_a.max(), v_d.max()) * 1.22)
        ax.grid(True, axis="y", ls=":", alpha=0.45)
        ax.legend(loc="lower right", fontsize=7.8)

    fig.suptitle("Phase 2.2: Zero-Data Variational DEM Stress Hotspots & Live ANSYS Verification Across Arbitrary Cut-Outs", fontsize=11.0, y=0.995)
    plt.tight_layout()
    fig30_path = os.path.join(FIG_DIR, "fig30_dem_arbitrary_cutouts_stress_and_summary.png")
    plt.savefig(fig30_path, dpi=300)
    plt.close(fig)

    print(f"\nSaved CSV    -> {sum_csv}")
    print(f"Saved bundle -> {bundle_path}")
    print(f"Saved plots  -> {fig29_path} & {fig30_path}")