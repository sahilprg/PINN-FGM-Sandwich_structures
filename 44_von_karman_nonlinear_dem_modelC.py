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
WORK_DIR = os.path.join(BASE_DIR, "ansys_temp", f"modelC_vonkarman_{int(time.time())}")
OUT_DIR = os.path.join(BASE_DIR, "results", "pinn_von_karman_modelC")
FIG_DIR = os.path.join(BASE_DIR, "paper_figures")

os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

A_PLATE, B_PLATE, H_PLATE = 0.100, 0.100, 0.005
R_HOLE = 0.010
CF, N_POW = 0.60, 2.0
E_AL, E_CER, NU = 70e9, 380e9, 0.30
RHO_AL, RHO_CER = 2707.0, 3800.0
AREA_NET = A_PLATE * B_PLATE - math.pi * (R_HOLE ** 2)


# ==============================================================================
# 1. EXACT 22-LAYER MODEL C ASYMMETRIC SECTION CONSTANTS (A, B, D, S_EXACT)
# ==============================================================================
def compute_modelC_section():
    t1, t2, t3, t4 = -H_PLATE / 2.0, -CF * H_PLATE / 2.0, +CF * H_PLATE / 2.0, +H_PLATE / 2.0
    layers = [(t1, t2, E_AL, RHO_AL)]
    zs = np.linspace(t2, t3, 21)
    for i in range(20):
        zm = 0.5 * (zs[i] + zs[i + 1])
        vc = ((zm - t2) / (t3 - t2)) ** N_POW
        layers.append((float(zs[i]), float(zs[i + 1]), E_AL + (E_CER - E_AL) * vc, RHO_AL + (RHO_CER - RHO_AL) * vc))
    layers.append((t3, t4, E_CER, RHO_CER))

    A = B = D = 0.0
    for za, zb, Ei, _ in layers:
        Qi = Ei / (1.0 - NU ** 2)
        dz = zb - za
        A += Qi * dz
        B += Qi * 0.5 * (zb ** 2 - za ** 2)
        D += Qi * (1.0 / 3.0) * (zb ** 3 - za ** 3)
    z0 = B / A
    D_eff = D - (B ** 2) / A

    U_sh = cum = 0.0
    xig5, wg5 = np.polynomial.legendre.leggauss(5)
    for za, zb, Ei, _ in layers:
        Qi = Ei / (1.0 - NU ** 2)
        Gi = Ei / (2.0 * (1.0 + NU))
        for xg, wg in zip(xig5, wg5):
            z = 0.5 * (za + zb) + 0.5 * (zb - za) * xg
            Fz = cum + Qi * (0.5 * (z ** 2 - za ** 2) - z0 * (z - za))
            U_sh += (0.5 * (zb - za) * wg) * (Fz ** 2) / Gi
        cum += Qi * (0.5 * (zb ** 2 - za ** 2) - z0 * (zb - za))
    S_exact = (D_eff ** 2) / U_sh
    return layers, {"A": A, "B": B, "D": D, "z0": z0, "D_eff": D_eff, "S_exact": S_exact}


# ==============================================================================
# 2. EXACT O-GRID QUADRATURE & 4-FIELD VON KARMAN VARIATIONAL DEM-PINN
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


class VonKarmanMindlinDEM(nn.Module):
    """Zero-Data 4-Field Lamé/Kirsch-Enriched von Kármán Large-Deflection DEM-PINN."""
    def __init__(self, eps_s, bc="SSSS", hidden=28):
        super().__init__()
        self.bc = bc
        self.eps_s = float(eps_s)
        # Fixed physical continuation scales: W_sc = h, U_sc = h^2 / a
        self.W_sc = H_PLATE
        self.U_sc = (H_PLATE ** 2) / A_PLATE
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

    def forward(self, xy):
        xn = xy[:, 0:1] / A_PLATE
        yn = xy[:, 1:2] / B_PLATE
        xc = 2.0 * xn - 1.0
        yc = 2.0 * yn - 1.0
        r = torch.sqrt(xc ** 2 + yc ** 2 + 1e-12)
        rn = (2.0 * R_HOLE / A_PLATE) / r
        f = torch.cat([xc, yc, r, rn, rn ** 2, xc * (rn ** 2), yc * (rn ** 2)], dim=-1)
        bw = 16.0 * xn * (1.0 - xn) * yn * (1.0 - yn)
        uv = self.net_uv(f)
        u = bw * uv[:, 0:1] * self.U_sc
        v = bw * uv[:, 1:2] * self.U_sc
        wb = (bw if self.bc == "SSSS" else (bw ** 2)) * self.net_b(f) * self.W_sc
        ws = bw * self.net_s(f) * (self.W_sc * self.eps_s * 20.0)
        return u, v, wb, ws


def eval_vk_kinematics(model, xy_in, nonlinear=True):
    u, v, wb, ws = model(xy_in)
    gu = torch.autograd.grad(u, xy_in, torch.ones_like(u), create_graph=True)[0]
    gv = torch.autograd.grad(v, xy_in, torch.ones_like(v), create_graph=True)[0]
    gwb = torch.autograd.grad(wb, xy_in, torch.ones_like(wb), create_graph=True)[0]
    gws = torch.autograd.grad(ws, xy_in, torch.ones_like(ws), create_graph=True)[0]

    tx, ty = gwb[:, 0:1], gwb[:, 1:2]
    gx, gy = gws[:, 0:1], gws[:, 1:2]
    wx, wy = tx + gx, ty + gy

    if nonlinear:
        ex = gu[:, 0:1] + 0.5 * (wx ** 2)
        ey = gv[:, 1:2] + 0.5 * (wy ** 2)
        gxy = gu[:, 1:2] + gv[:, 0:1] + wx * wy
    else:
        ex = gu[:, 0:1]
        ey = gv[:, 1:2]
        gxy = gu[:, 1:2] + gv[:, 0:1]

    gtx = torch.autograd.grad(tx, xy_in, torch.ones_like(tx), create_graph=True)[0]
    gty = torch.autograd.grad(ty, xy_in, torch.ones_like(ty), create_graph=True)[0]
    kx = -gtx[:, 0:1]
    ky = -gty[:, 1:2]
    kxy = -(gtx[:, 1:2] + gty[:, 0:1])
    return wb + ws, ex, ey, gxy, kx, ky, kxy, gx, gy


def solve_vk_dem_step(model, xy_t, wt_t, sec, p0_pa, nonlinear=True, warm=False):
    A, B, D, S_ex = sec["A"], sec["B"], sec["D"], sec["S_exact"]
    E_ref = max(abs(p0_pa) * (0.25 * H_PLATE) * AREA_NET, 1.0)

    def energy():
        w, ex, ey, gxy, kx, ky, kxy, gx, gy = eval_vk_kinematics(model, xy_t, nonlinear=nonlinear)
        u_d = (
            0.5 * A * (ex ** 2 + ey ** 2 + 2.0 * NU * ex * ey + 0.5 * (1.0 - NU) * (gxy ** 2))
            + B * (ex * kx + ey * ky + NU * (ex * ky + ey * kx) + 0.5 * (1.0 - NU) * gxy * kxy)
            + 0.5 * D * (kx ** 2 + ky ** 2 + 2.0 * NU * kx * ky + 0.5 * (1.0 - NU) * (kxy ** 2))
            + 0.5 * S_ex * (gx ** 2 + gy ** 2)
            - p0_pa * w
        )
        return torch.sum(u_d * wt_t) / E_ref

    if not warm:
        opt_a = torch.optim.Adam(model.parameters(), lr=4e-3)
        for _ in range(50):
            opt_a.zero_grad()
            loss = energy()
            loss.backward()
            opt_a.step()

    opt_l = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=180, history_size=60, line_search_fn="strong_wolfe")
    opt_l.step(lambda: (opt_l.zero_grad(), (l := energy()).backward(), l)[2])


def eval_vk_fields_on_nodes(model, xy_np, nonlinear=True):
    """Evaluate signed w (mm) and exact nonlinear membrane+bending von Mises stresses on top Al2O3 & bot Al."""
    xe = torch.tensor(xy_np, dtype=torch.float64, requires_grad=True)
    w, ex, ey, gxy, kx, ky, kxy, _, _ = eval_vk_kinematics(model, xe, nonlinear=nonlinear)
    w_mm = w.detach().numpy().ravel() * 1e3
    ex_n, ey_n, gxy_n = ex.detach().numpy().ravel(), ey.detach().numpy().ravel(), gxy.detach().numpy().ravel()
    kx_n, ky_n, kxy_n = kx.detach().numpy().ravel(), ky.detach().numpy().ravel(), kxy.detach().numpy().ravel()

    # Exact outer-skin strain: eps(z) = eps_0 + z * kappa  (z_top = +h/2, z_bot = -h/2)
    z_top, z_bot = +H_PLATE / 2.0, -H_PLATE / 2.0
    Qt, Qb = E_CER / (1.0 - NU ** 2), E_AL / (1.0 - NU ** 2)
    Gt, Gb = E_CER / (2.0 * (1.0 + NU)), E_AL / (2.0 * (1.0 + NU))

    ext, eyt, gxyt = ex_n + z_top * kx_n, ey_n + z_top * ky_n, gxy_n + z_top * kxy_n
    sxt, syt, txyt = Qt * (ext + NU * eyt) / 1e6, Qt * (eyt + NU * ext) / 1e6, Gt * gxyt / 1e6
    s_top_eqv = np.sqrt(sxt ** 2 - sxt * syt + syt ** 2 + 3.0 * (txyt ** 2))

    exb, eyb, gxyb = ex_n + z_bot * kx_n, ey_n + z_bot * ky_n, gxy_n + z_bot * kxy_n
    sxb, syb, txyb = Qb * (exb + NU * eyb) / 1e6, Qb * (eyb + NU * exb) / 1e6, Gb * gxyb / 1e6
    s_bot_eqv = np.sqrt(sxb ** 2 - sxb * syb + syb ** 2 + 3.0 * (txyb ** 2))
    return w_mm, s_top_eqv, s_bot_eqv


# ==============================================================================
# 3. LIVE ANSYS SHELL281 NONLINEAR SOLVER (NLGEOM,ON FULL NEWTON-RAPHSON)
# ==============================================================================
def build_ansys_plate(mapdl, layers, bc="SSSS"):
    mapdl.clear()
    mapdl.prep7()
    mapdl.et(1, "SHELL281")
    mapdl.sectype(1, "SHELL", "", "MODELC_VK")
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

    # Immovable edge supports (UX=UY=0 on all 4 outer edges for true von Karman membrane stretching)
    for axis, coord in (("X", 0.0), ("X", A_PLATE), ("Y", 0.0), ("Y", B_PLATE)):
        mapdl.nsel("S", "LOC", axis, coord - tol, coord + tol)
        if bc == "CCCC":
            mapdl.d("ALL", "ALL", 0.0)
        else:
            dofs = ("UX", "UY", "UZ", "ROTX") if axis == "X" else ("UX", "UY", "UZ", "ROTY")
            for dof in dofs:
                mapdl.d("ALL", dof, 0.0)
    mapdl.nsel("ALL")
    mapdl.finish()


def solve_ansys_vk_load(mapdl, P_signed_kN, nonlinear=True):
    """
    Solve one load level in ANSYS SHELL281.
    Note: On XY rectangle with +Z normal, PRES = -p0_z pushes along +Z (+w toward Al2O3);
          PRES = +p0_z pushes along -Z (-w toward Al).
    """
    p0_z_pa = (P_signed_kN * 1e3) / AREA_NET
    mapdl.prep7()
    mapdl.sfadele("ALL", "ALL")
    mapdl.sfedele("ALL", "ALL", "ALL")
    mapdl.sfa("ALL", 1, "PRES", +p0_z_pa)
    mapdl.sftran()
    mapdl.finish()

    mapdl.slashsolu()
    mapdl.antype("STATIC")
    if nonlinear:
        mapdl.nlgeom("ON")
        mapdl.autots("ON")
        mapdl.nsubst(6, 24, 3)
        mapdl.cnvtol("F", "", 1e-4)
    else:
        mapdl.nlgeom("OFF")
        mapdl.nsubst(1)
    mapdl.solve()
    mapdl.finish()

    mapdl.post1()
    mapdl.set("LAST")
    coords = mapdl.mesh.nodes[:, :2].copy()
    uz_mm = mapdl.post_processing.nodal_displacement("Z") * 1e3
    w_signed_mm = float(uz_mm[int(np.argmax(np.abs(uz_mm)))])

    mapdl.layer(22); mapdl.shell("TOP")
    s_top = mapdl.post_processing.nodal_eqv_stress() / 1e6
    mapdl.layer(1); mapdl.shell("BOT")
    s_bot = mapdl.post_processing.nodal_eqv_stress() / 1e6

    return {
        "xy": coords, "w_field_mm": uz_mm, "w_signed_mm": w_signed_mm,
        "s_top": s_top, "s_bot": s_bot,
        "s_top_max": float(np.max(s_top)), "s_bot_max": float(np.max(s_bot)),
    }


# ==============================================================================
# 4. MAIN: RUN SSSS & CCCC (+/-P) SWEEPS, AUDIT AGAINST LIVE ANSYS, SAVE FIGS
# ==============================================================================
if __name__ == "__main__":
    t_start = time.time()
    layers, sec = compute_modelC_section()
    eps_s = sec["D_eff"] / (sec["S_exact"] * (A_PLATE ** 2))
    xy_q, w_q = build_ogrid_quadrature(A_PLATE, B_PLATE, R_HOLE, n_th_per_q=5, n_rad=6, gp=3)
    xy_t = torch.tensor(xy_q, dtype=torch.float64, requires_grad=True)
    wt_t = torch.tensor(w_q.reshape(-1, 1), dtype=torch.float64)

    print("=== PHASE 4: VON KARMAN LARGE-DEFLECTION NONLINEARITY (ZERO-DATA 4-FIELD DEM vs LIVE ANSYS NLGEOM,ON) ===")
    print(f"  Model C: A={sec['A']/1e6:.1f} MN/m, B={sec['B']/1e3:.1f} kN, D={sec['D']:.1f} N.m, z0={sec['z0']*1e3:+.4f} mm")
    print(f"  O-grid quadrature: {len(w_q)} pts (area err = {(w_q.sum()/AREA_NET - 1)*100:+.8f}%) | ZERO ANSYS training data")

    branches = [
        ("SSSS", +1, [25.0, 50.0, 100.0, 150.0, 225.0, 300.0]),
        ("SSSS", -1, [25.0, 50.0, 100.0, 150.0, 225.0, 300.0]),
        ("CCCC", +1, [100.0, 250.0, 400.0, 600.0]),
        ("CCCC", -1, [100.0, 250.0, 400.0, 600.0]),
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
    saved_models = {}
    built_bc = None

    try:
        for bc, sgn, P_list in branches:
            dir_lbl = "+Z (toward Al2O3)" if sgn > 0 else "-Z (toward Al)"
            print(f"\n--- {bc} Immovable | {dir_lbl} ---")
            if built_bc != bc:
                build_ansys_plate(mapdl, layers, bc=bc)
                built_bc = bc
                # Get exact linear compliance per kN (NLGEOM,OFF at +10 kN)
                ans_lin10 = solve_ansys_vk_load(mapdl, +10.0, nonlinear=False)
                w_lin_per_kN = abs(ans_lin10["w_signed_mm"]) / 10.0

            m_vk = VonKarmanMindlinDEM(eps_s, bc=bc, hidden=28)
            for idx_p, P_mag in enumerate(P_list):
                P_signed = sgn * P_mag
                p0_z_pa = (P_signed * 1e3) / AREA_NET

                t0 = time.time()
                ans_nl = solve_ansys_vk_load(mapdl, P_signed, nonlinear=True)
                t_ans = time.time() - t0

                t1 = time.time()
                solve_vk_dem_step(m_vk, xy_t, wt_t, sec, p0_z_pa, nonlinear=True, warm=(idx_p > 0))
                t_dem = time.time() - t1

                w_dem_fld, st_dem_fld, sb_dem_fld = eval_vk_fields_on_nodes(m_vk, ans_nl["xy"], nonlinear=True)
                w_dem_sig = float(w_dem_fld[int(np.argmax(np.abs(w_dem_fld)))])
                st_dem_max = float(np.max(st_dem_fld))
                sb_dem_max = float(np.max(sb_dem_fld))

                m_corner = ans_nl["s_top"] > 1e-6
                r2_w = r2_score(ans_nl["w_field_mm"], w_dem_fld)
                r2_st = r2_score(ans_nl["s_top"][m_corner], st_dem_fld[m_corner])
                r2_sb = r2_score(ans_nl["s_bot"][m_corner], sb_dem_fld[m_corner])

                w_lin_mm = sgn * P_mag * w_lin_per_kN
                ew_pct = (w_dem_sig - ans_nl["w_signed_mm"]) / abs(ans_nl["w_signed_mm"]) * 100.0
                est_pct = (st_dem_max - ans_nl["s_top_max"]) / ans_nl["s_top_max"] * 100.0
                esb_pct = (sb_dem_max - ans_nl["s_bot_max"]) / ans_nl["s_bot_max"] * 100.0
                nl_ratio = abs(ans_nl["w_signed_mm"]) / abs(w_lin_mm)

                print(
                    f"  P={P_signed:+6.0f} kN | w_NL: DEM={w_dem_sig:+7.4f} vs ANSYS={ans_nl['w_signed_mm']:+7.4f} mm ({ew_pct:+.2f}%, w/h={abs(ans_nl['w_signed_mm'])/(H_PLATE*1e3):.3f}, w_NL/w_Lin={nl_ratio:.3f}) | "
                    f"2D R2={r2_w:.5f} | s_top: {st_dem_max:6.1f} vs {ans_nl['s_top_max']:6.1f} MPa ({est_pct:+.1f}%) | "
                    f"s_bot: {sb_dem_max:5.1f} vs {ans_nl['s_bot_max']:5.1f} MPa ({esb_pct:+.1f}%) [DEM {t_dem:.1f}s]"
                )

                rows.append({
                    "BC": bc, "Sign": "+Z" if sgn > 0 else "-Z", "P_kN": P_signed, "P_mag_kN": P_mag,
                    "w_Lin_mm": w_lin_mm, "w_NL_DEM_mm": w_dem_sig, "w_NL_ANSYS_mm": ans_nl["w_signed_mm"],
                    "w_over_h_ANSYS": abs(ans_nl["w_signed_mm"]) / (H_PLATE * 1e3),
                    "w_NL_over_w_Lin": nl_ratio, "w_err_pct": ew_pct, "Field_R2_w": r2_w,
                    "s_top_DEM_MPa": st_dem_max, "s_top_ANSYS_MPa": ans_nl["s_top_max"], "s_top_err_pct": est_pct, "Field_R2_s_top": r2_st,
                    "s_bot_DEM_MPa": sb_dem_max, "s_bot_ANSYS_MPa": ans_nl["s_bot_max"], "s_bot_err_pct": esb_pct, "Field_R2_s_bot": r2_sb,
                    "DEM_Time_s": t_dem, "ANSYS_Time_s": t_ans,
                })

                if bc == "SSSS" and P_mag == 300.0:
                    tag = "SSSS_pos300" if sgn > 0 else "SSSS_neg300"
                    field_cache[tag] = {
                        "xy": ans_nl["xy"], "w_ans": ans_nl["w_field_mm"], "w_dem": w_dem_fld,
                        "r2_w": r2_w, "s_top_dem": st_dem_fld, "s_bot_dem": sb_dem_fld,
                    }
                    saved_models[tag] = m_vk.state_dict()
    finally:
        mapdl.exit()

    df = pd.DataFrame(rows)
    res_csv = os.path.join(OUT_DIR, "modelC_von_karman_dem_vs_ansys.csv")
    df.to_csv(res_csv, index=False)

    bundle_path = os.path.join(OUT_DIR, "von_karman_dem_modelC_bundle.pt")
    torch.save({"states": saved_models, "sec": sec, "eps_s": eps_s}, bundle_path)

    # Print explicit directional asymmetry headline
    s_pos = df[(df["BC"] == "SSSS") & (df["P_kN"] == +300.0)].iloc[0]
    s_neg = df[(df["BC"] == "SSSS") & (df["P_kN"] == -300.0)].iloc[0]
    asym_ans = (abs(s_neg["w_NL_ANSYS_mm"]) / abs(s_pos["w_NL_ANSYS_mm"]) - 1.0) * 100.0
    asym_dem = (abs(s_neg["w_NL_DEM_mm"]) / abs(s_pos["w_NL_DEM_mm"]) - 1.0) * 100.0
    print(f"\n=== ASYMMETRIC FGM VON KARMAN HEADLINE (SSSS, |P|=300 kN) ===")
    print(f"  |w(-300 kN)| / |w(+300 kN)| - 1 : ANSYS = +{asym_ans:.2f}% vs Zero-Data DEM = +{asym_dem:.2f}% (Linear = 0.00%!)")

    # ------------------------------------------------------------------
    # FIGURE 34: Nonlinear Load-Deflection Curves & Directional Asymmetry
    # ------------------------------------------------------------------
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 4.6))

    # Panel (a): SSSS +Z vs -Z Load-Deflection (Linear vs NLGEOM ANSYS vs Zero-Data DEM)
    for sgn_s, col, mk, lbl in (("+Z", "#1f77b4", "o", "+Z (toward Al2O3, stiff)"),
                                ("-Z", "#d62728", "s", "-Z (toward Al, soft)")):
        sub = df[(df["BC"] == "SSSS") & (df["Sign"] == sgn_s)]
        p_plot = np.concatenate([[0.0], sub["P_mag_kN"].values])
        w_d = np.concatenate([[0.0], np.abs(sub["w_NL_DEM_mm"].values) / (H_PLATE * 1e3)])
        w_a = np.concatenate([[0.0], np.abs(sub["w_NL_ANSYS_mm"].values) / (H_PLATE * 1e3)])
        ax1.plot(w_d, p_plot, "--", color=col, lw=2.0)
        ax1.scatter(w_a, p_plot, s=46, marker=mk, color=col, edgecolor="k", lw=0.6, label=lbl, zorder=5)
    sub_l = df[(df["BC"] == "SSSS") & (df["Sign"] == "+Z")]
    ax1.plot([0.0, abs(sub_l["w_Lin_mm"].iloc[-1]) / (H_PLATE * 1e3)], [0.0, 300.0], "k:", lw=1.5, label="Linear Theory (symmetric)")
    ax1.set_xlim(0, 1.30); ax1.set_ylim(0, 325)
    ax1.set_xlabel(r"Normalized Peak Deflection $|w_{\max}| / h$", fontsize=9.5)
    ax1.set_ylabel("Total Transverse Load $|P|$ (kN)", fontsize=9.5)
    ax1.set_title(f"(a) SSSS Asymmetric Hardening\n($-Z$ is +{asym_ans:.1f}% softer at 300 kN!)", fontsize=9.6)
    ax1.grid(True, ls=":", alpha=0.45); ax1.legend(loc="upper left", fontsize=7.6)

    # Panel (b): CCCC +Z vs -Z Load-Deflection
    for sgn_s, col, mk, lbl in (("+Z", "#2ca02c", "o", "+Z (toward Al2O3)"),
                                ("-Z", "#ff7f0e", "s", "-Z (toward Al)")):
        sub = df[(df["BC"] == "CCCC") & (df["Sign"] == sgn_s)]
        p_plot = np.concatenate([[0.0], sub["P_mag_kN"].values])
        w_d = np.concatenate([[0.0], np.abs(sub["w_NL_DEM_mm"].values) / (H_PLATE * 1e3)])
        w_a = np.concatenate([[0.0], np.abs(sub["w_NL_ANSYS_mm"].values) / (H_PLATE * 1e3)])
        ax2.plot(w_d, p_plot, "--", color=col, lw=2.0)
        ax2.scatter(w_a, p_plot, s=46, marker=mk, color=col, edgecolor="k", lw=0.6, label=lbl, zorder=5)
    sub_lc = df[(df["BC"] == "CCCC") & (df["Sign"] == "+Z")]
    ax2.plot([0.0, abs(sub_lc["w_Lin_mm"].iloc[-1]) / (H_PLATE * 1e3)], [0.0, 600.0], "k:", lw=1.5, label="Linear Theory (symmetric)")
    ax2.set_xlim(0, 1.05); ax2.set_ylim(0, 640)
    ax2.set_xlabel(r"Normalized Peak Deflection $|w_{\max}| / h$", fontsize=9.5)
    ax2.set_ylabel("Total Transverse Load $|P|$ (kN)", fontsize=9.5)
    ax2.set_title("(b) CCCC Large-Deflection Response\n(Markers=ANSYS NLGEOM, Dashed=Zero-Data DEM)", fontsize=9.3)
    ax2.grid(True, ls=":", alpha=0.45); ax2.legend(loc="upper left", fontsize=7.6)

    # Panel (c): Nonlinear-to-Linear Deflection Ratio w_NL / w_Lin vs w/h
    for bc_i, sgn_s, col, mk, lbl in (
        ("SSSS", "+Z", "#1f77b4", "o", "SSSS +Z"),
        ("SSSS", "-Z", "#d62728", "s", "SSSS -Z"),
        ("CCCC", "+Z", "#2ca02c", "^", "CCCC +Z"),
        ("CCCC", "-Z", "#ff7f0e", "D", "CCCC -Z"),
    ):
        sub = df[(df["BC"] == bc_i) & (df["Sign"] == sgn_s)]
        ax3.plot(sub["w_over_h_ANSYS"], np.abs(sub["w_NL_DEM_mm"]) / np.abs(sub["w_Lin_mm"]), "--", color=col, lw=1.7)
        ax3.scatter(sub["w_over_h_ANSYS"], sub["w_NL_over_w_Lin"], s=42, marker=mk, color=col, edgecolor="k", lw=0.5, label=lbl, zorder=5)
    ax3.axhline(1.0, color="k", ls=":", lw=1.2)
    ax3.set_xlabel(r"Deflection-to-Thickness Ratio $|w_{\max}| / h$", fontsize=9.5)
    ax3.set_ylabel(r"Nonlinear / Linear Ratio $|w_{\mathrm{NL}}| / |w_{\mathrm{Lin}}|$", fontsize=9.5)
    ax3.set_title("(c) Membrane-Stretching Stiffening\n(vs. Linear Small-Deflection Limit)", fontsize=9.6)
    ax3.grid(True, ls=":", alpha=0.45); ax3.legend(loc="lower left", fontsize=7.8)

    fig.suptitle("Phase 4: von Kármán Large-Deflection Geometric Nonlinearity — Zero-Data 4-Field DEM vs. Live ANSYS NLGEOM,ON", fontsize=10.6, y=0.99)
    plt.tight_layout()
    fig34_path = os.path.join(FIG_DIR, "fig34_von_karman_load_deflection_and_asymmetry_modelC.png")
    plt.savefig(fig34_path, dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # FIGURE 35: Full-Field 2D Nonlinear Contours & Dual-Skin Stress Audit
    # ------------------------------------------------------------------
    fc = field_cache["SSSS_neg300"]
    x_mm, y_mm = fc["xy"][:, 0] * 1e3, fc["xy"][:, 1] * 1e3
    tri = mtri.Triangulation(x_mm, y_mm)
    cx, cy = x_mm[tri.triangles].mean(axis=1), y_mm[tri.triangles].mean(axis=1)
    tri.set_mask(np.hypot(cx - 50.0, cy - 50.0) < 10.05)

    fig = plt.figure(figsize=(13.2, 7.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0])

    wa_abs, wd_abs = np.abs(fc["w_ans"]), np.abs(fc["w_dem"])
    vmax_w = max(float(wa_abs.max()), float(wd_abs.max()))
    for col_i, (vals, cmap, vmin, vmax, ttl, cbl) in enumerate([
        (wd_abs, "viridis", 0.0, vmax_w, r"(a) Zero-Data von Kármán DEM $|w|$ (-300 kN)", r"$|w|$ (mm)"),
        (wa_abs, "viridis", 0.0, vmax_w, r"(b) Live ANSYS NLGEOM,ON $|w|$ (-300 kN)", r"$|w|$ (mm)"),
        (np.abs(wd_abs - wa_abs), "magma", 0.0, None, f"(c) Abs. Error ($R^2$={fc['r2_w']:.5f})", r"$|\Delta w|$ (mm)"),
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

    # Bottom row: Peak Top (Al2O3) and Bottom (Al) Nonlinear von Mises Stress vs |P| for SSSS (+Z vs -Z)
    ax_bl = fig.add_subplot(gs[1, :2])
    for sgn_s, col, mk, lbl in (("+Z", "#1f77b4", "o", r"Top $\mathrm{Al_2O_3}$ (+Z stiff)"),
                                ("-Z", "#d62728", "s", r"Top $\mathrm{Al_2O_3}$ (-Z soft)")):
        sub = df[(df["BC"] == "SSSS") & (df["Sign"] == sgn_s)]
        ax_bl.plot(sub["P_mag_kN"], sub["s_top_DEM_MPa"] / 1000.0, "--", color=col, lw=1.9)
        ax_bl.scatter(sub["P_mag_kN"], sub["s_top_ANSYS_MPa"] / 1000.0, s=48, marker=mk, color=col, edgecolor="k", lw=0.5, label=lbl, zorder=5)
    for sgn_s, col, mk, lbl in (("+Z", "#2ca02c", "^", r"Bot Al (+Z stiff)"),
                                ("-Z", "#ff7f0e", "D", r"Bot Al (-Z soft)")):
        sub = df[(df["BC"] == "SSSS") & (df["Sign"] == sgn_s)]
        ax_bl.plot(sub["P_mag_kN"], sub["s_bot_DEM_MPa"] / 1000.0, ":", color=col, lw=1.9)
        ax_bl.scatter(sub["P_mag_kN"], sub["s_bot_ANSYS_MPa"] / 1000.0, s=44, marker=mk, color=col, edgecolor="k", lw=0.5, label=lbl, zorder=5)
    ax_bl.set_xlabel("Total Load Magnitude $|P|$ (kN)", fontsize=9.4)
    ax_bl.set_ylabel(r"Peak Outer-Skin von Mises Stress (GPa)", fontsize=9.4)
    ax_bl.set_title("(d) Nonlinear Dual-Skin Stress Evolution (Markers=ANSYS NLGEOM, Lines=Zero-Data DEM)", fontsize=9.5)
    ax_bl.grid(True, ls=":", alpha=0.45); ax_bl.legend(loc="upper left", ncol=2, fontsize=7.6)

    # Bottom right: Top/Bot Stress Ratio Shift under Membrane Tension (+Z vs -Z)
    ax_br = fig.add_subplot(gs[1, 2])
    for sgn_s, col, mk, lbl in (("+Z", "#1f77b4", "o", "+Z (toward Al2O3)"),
                                ("-Z", "#d62728", "s", "-Z (toward Al)")):
        sub = df[(df["BC"] == "SSSS") & (df["Sign"] == sgn_s)]
        ax_br.plot(sub["P_mag_kN"], sub["s_top_DEM_MPa"] / sub["s_bot_DEM_MPa"], "--", color=col, lw=1.9)
        ax_br.scatter(sub["P_mag_kN"], sub["s_top_ANSYS_MPa"] / sub["s_bot_ANSYS_MPa"], s=46, marker=mk, color=col, edgecolor="k", lw=0.5, label=lbl, zorder=5)
    ax_br.axhline(2.606, color="k", ls=":", lw=1.1, label="Linear Ratio (2.606)")
    ax_br.set_xlabel("Total Load $|P|$ (kN)", fontsize=9.4)
    ax_br.set_ylabel(r"Peak Stress Ratio $\sigma_{\mathrm{top}} / \sigma_{\mathrm{bot}}$", fontsize=9.4)
    ax_br.set_title("(e) Nonlinear Membrane Shift\nin Dual-Skin Stress Ratio", fontsize=9.4)
    ax_br.grid(True, ls=":", alpha=0.45); ax_br.legend(loc="best", fontsize=7.6)

    fig.suptitle("Phase 4: 2D Nonlinear Deflection Fields & Membrane-Bending Dual-Skin Stress Shift (Model C SSSS, $w/h \\approx 1$)", fontsize=10.8, y=0.995)
    plt.tight_layout()
    fig35_path = os.path.join(FIG_DIR, "fig35_von_karman_2d_fields_and_membrane_stress_modelC.png")
    plt.savefig(fig35_path, dpi=300)
    plt.close(fig)

    print(f"\nCompleted Phase 4 in {time.time()-t_start:.1f} s.")
    print(f"Saved CSV    -> {res_csv}")
    print(f"Saved bundle -> {bundle_path}")
    print(f"Saved plots  -> {fig34_path} & {fig35_path}")