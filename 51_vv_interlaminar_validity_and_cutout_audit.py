import os
import math
import time
from importlib.machinery import SourceFileLoader
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ansys.mapdl.core import launch_mapdl

import sys
import config as cfg

def to_5tuple_layers(raw_layers, h_m, default_nu=0.30):
    """Normalize config.build_modelC_layers 4-tuples to (zb, zt, E, nu, rho)."""
    if len(raw_layers[0]) == 5:
        return raw_layers
    # Case A: (t_i, E_i, nu_i, rho_i) -> sum(col0) == h_m
    if abs(sum(float(r[0]) for r in raw_layers) - h_m) < 1e-5:
        out, z = [], -0.5 * h_m
        for t_i, E_i, nu_i, rho_i in raw_layers:
            out.append((z, z + float(t_i), float(E_i), float(nu_i), float(rho_i)))
            z += float(t_i)
        return out
    # Case B: (zb, zt, E_i, rho_i) -> zt - zb sums to h_m
    if abs(sum(float(r[1]) - float(r[0]) for r in raw_layers) - h_m) < 1e-5:
        return [(float(zb), float(zt), float(E_i), default_nu, float(rho_i)) for zb, zt, E_i, rho_i in raw_layers]
    # Case C: (z_mid, t_i, E_i, rho_i) -> sum(col1) == h_m
    if abs(sum(float(r[1]) for r in raw_layers) - h_m) < 1e-5:
        return [(float(zm) - 0.5*float(ti), float(zm) + 0.5*float(ti), float(Ei), default_nu, float(ri))
                for zm, ti, Ei, ri in raw_layers]
    raise ValueError(f"Unrecognized layer tuple format: {raw_layers[0]}")

WORK_DIR = os.path.join(str(cfg.WORK_DIR), f"vv_phase_u7_{int(time.time())}")
OUT_DIR = os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u7_audit")
FIG_DIR = str(cfg.FIG_DIR)
os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

m47 = SourceFileLoader("m47", os.path.join(str(cfg.BASE_DIR), "47_vv_shell_validity_and_gci.py")).load_module()

E_AL, NU_AL, RHO_AL = 70e9, 0.30, 2707.0
E_CER, NU_CER, RHO_CER = 380e9, 0.30, 3800.0


# ==============================================================================
# HELPER 1: 3D SOLID186 BCS (FULL-FACE & MID-SURFACE LINE, SSSS-M / CCCC / CFFF)
# ==============================================================================
def apply_3d_bcs_u7(mapdl, bc, a_m, b_m, mid_line=False, tol=1e-5):
    mapdl.ddele("ALL", "ALL")
    z_band = (-tol, tol) if mid_line else None

    def sel_z():
        if z_band is not None:
            mapdl.nsel("R", "LOC", "Z", z_band[0], z_band[1])

    if bc == "SSSS-M":
        mapdl.nsel("S", "LOC", "X", -tol, tol)
        mapdl.nsel("A", "LOC", "X", a_m - tol, a_m + tol)
        sel_z()
        mapdl.d("ALL", "UY", 0.0); mapdl.d("ALL", "UZ", 0.0)
        mapdl.nsel("S", "LOC", "Y", -tol, tol)
        mapdl.nsel("A", "LOC", "Y", b_m - tol, b_m + tol)
        sel_z()
        mapdl.d("ALL", "UX", 0.0); mapdl.d("ALL", "UZ", 0.0)
    elif bc == "CCCC":
        mapdl.nsel("S", "LOC", "X", -tol, tol)
        mapdl.nsel("A", "LOC", "X", a_m - tol, a_m + tol)
        mapdl.nsel("A", "LOC", "Y", -tol, tol)
        mapdl.nsel("A", "LOC", "Y", b_m - tol, b_m + tol)
        mapdl.d("ALL", "UX", 0.0); mapdl.d("ALL", "UY", 0.0); mapdl.d("ALL", "UZ", 0.0)
    elif bc == "CFFF":
        mapdl.nsel("S", "LOC", "X", -tol, tol)
        mapdl.d("ALL", "UX", 0.0); mapdl.d("ALL", "UY", 0.0); mapdl.d("ALL", "UZ", 0.0)
    else:
        raise ValueError(bc)
    mapdl.nsel("ALL")


def solve_solid186_u7(mapdl, a_m, b_m, r_m, layers, bc="SSSS-M", load_n=500.0,
                      n_th_q=8, n_rad=10, mid_line=False, stations=None):
    """Build & solve 3D SOLID186 perforated plate (modal + static) with multi-station interlaminar output."""
    cdb_path = os.path.join(WORK_DIR, "u7_solid186.cdb")
    if r_m > 0.0:
        m47.write_solid186_ogrid_cdb(cdb_path, a_m, b_m, r_m, layers, n_th_q=n_th_q, n_rad=n_rad)
    else:
        m47.write_solid186_intact_cdb(cdb_path, a_m, b_m, layers, nx=12, ny=12)

    mapdl.clear()
    mapdl.prep7()
    mapdl.cdread("DB", cdb_path)
    apply_3d_bcs_u7(mapdl, bc, a_m, b_m, mid_line=mid_line)
    ne = int(mapdl.get("NE", "ELEM", 0, "COUNT"))
    nn = int(mapdl.get("NN", "NODE", 0, "COUNT"))
    mapdl.finish()

    # Modal
    mapdl.slashsolu()
    mapdl.antype("MODAL")
    mapdl.modopt("LANB", 2, 1.0)
    mapdl.mxpand(2)
    mapdl.solve()
    mapdl.finish()
    mapdl.post1()
    f1 = float(mapdl.get("F1", "MODE", 1, "FREQ"))
    mapdl.finish()

    # Static uniform pressure on top face z = +h/2
    h_m = layers[-1][1] - layers[0][0]
    area_net = a_m * b_m - math.pi * (r_m ** 2)
    p0 = load_n / area_net
    mapdl.slashsolu()
    mapdl.antype("STATIC")
    mapdl.nsel("S", "LOC", "Z", 0.5 * h_m - 1e-5, 0.5 * h_m + 1e-5)
    mapdl.sf("ALL", "PRES", p0)
    mapdl.nsel("ALL")
    mapdl.solve()
    mapdl.finish()

    mapdl.post1()
    mapdl.set(1, 1)
    mapdl.nsel("ALL")
    mapdl.nsort("U", "Z", 0, 1)
    w_mm = abs(float(mapdl.get("W3D", "SORT", "", "MAX"))) * 1e3

    # Hole-rim top-skin peak von Mises (or 2h-excluded peak for CFFF)
    coords = mapdl.mesh.nodes
    nnum = mapdl.mesh.nnum
    s_eqv = mapdl.post_processing.nodal_eqv_stress() / 1e6
    top_mask = np.abs(coords[:, 2] - 0.5 * h_m) <= 1e-5
    if bc == "CFFF":
        # Exclude 2h radius around clamped corners (0,0) and (0,b)
        d_c1 = np.hypot(coords[:, 0], coords[:, 1])
        d_c2 = np.hypot(coords[:, 0], coords[:, 1] - b_m)
        ok_m = top_mask & (d_c1 > 2.0 * h_m) & (d_c2 > 2.0 * h_m)
        s_rim = float(np.max(s_eqv[ok_m]))
    elif r_m > 0.0:
        r_dist = np.hypot(coords[:, 0] - 0.5 * a_m, coords[:, 1] - 0.5 * b_m)
        ok_m = top_mask & (np.abs(r_dist - r_m) <= 0.0025)
        s_rim = float(np.max(s_eqv[ok_m]))
    else:
        s_rim = float(np.max(s_eqv[top_mask]))

    prof_rows = []
    if stations:
        s_xz = mapdl.post_processing.nodal_component_stress("XZ") / 1e6
        s_yz = mapdl.post_processing.nodal_component_stress("YZ") / 1e6
        s_zz = mapdl.post_processing.nodal_component_stress("Z") / 1e6
        # Identify full corner-node (x,y) columns (SOLID186 mid-side columns have fewer z-nodes and 0 stress)
        xy_r = np.round(coords[:, :2], 6)
        uniq_xy, inv, cnts = np.unique(xy_r, axis=0, return_inverse=True, return_counts=True)
        corner_xy = uniq_xy[cnts == cnts.max()]
        for st_name, tx, ty in stations:
            d_xy = np.hypot(corner_xy[:, 0] - tx, corner_xy[:, 1] - ty)
            x0, y0 = corner_xy[int(np.argmin(d_xy))]
            col_mask = (np.abs(coords[:, 0] - x0) <= 2e-5) & (np.abs(coords[:, 1] - y0) <= 2e-5)
            idx_col = np.where(col_mask)[0]
            order = np.argsort(coords[idx_col, 2])
            idx_col = idx_col[order]
            th = math.atan2(y0 - 0.5 * b_m, x0 - 0.5 * a_m)
            c_t, s_t = math.cos(th), math.sin(th)
            for idx in idx_col:
                txz = float(s_xz[idx]); tyz = float(s_yz[idx]); szz = float(s_zz[idx])
                trz = txz * c_t + tyz * s_t
                ttz = -txz * s_t + tyz * c_t
                prof_rows.append({
                    "Station": st_name, "x_mm": round(x0 * 1e3, 3), "y_mm": round(y0 * 1e3, 3),
                    "r_mm": round(math.hypot(x0 - 0.5 * a_m, y0 - 0.5 * b_m) * 1e3, 3),
                    "theta_deg": round(math.degrees(th), 2),
                    "z_over_h": round(float(coords[idx, 2]) / h_m, 4),
                    "tau_xz_MPa": round(txz, 6), "tau_yz_MPa": round(tyz, 6),
                    "tau_rz_MPa": round(trz, 6), "tau_thz_MPa": round(ttz, 6),
                    "sigma_zz_MPa": round(szz, 6),
                })

    mapdl.finish()
    return {"f1_Hz": f1, "w_mm": w_mm, "s_rim_MPa": s_rim, "n_elems": ne, "n_nodes": nn, "profiles": prof_rows}


# ==============================================================================
# HELPER 2: SHELL281 GENERIC SOLVER (SSSS-M / CCCC / CFFF + 2h CORNER EXCLUSION)
# ==============================================================================
def solve_shell281_u7(mapdl, a_m, b_m, r_m, layers, bc="SSSS-M", load_n=500.0, n_div=24):
    mapdl.clear(); mapdl.prep7()
    mapdl.et(1, "SHELL281")
    mapdl.sectype(1, "SHELL", "", "S7")
    for idx, (zb, zt, E, nu, rho) in enumerate(layers, 1):
        mapdl.mp("EX", idx, E); mapdl.mp("PRXY", idx, nu); mapdl.mp("DENS", idx, rho)
        mapdl.secdata(zt - zb, idx, 0.0, 3)
    mapdl.secoffset("MID")

    mapdl.rectng(0.0, a_m, 0.0, b_m)
    if r_m > 0.0:
        mapdl.cyl4(0.5 * a_m, 0.5 * b_m, r_m)
        mapdl.asba(1, 2)
        mapdl.lsel("S", "LOC", "X", 0.5 * a_m - r_m - 1e-4, 0.5 * a_m + r_m + 1e-4)
        mapdl.lsel("R", "LOC", "Y", 0.5 * b_m - r_m - 1e-4, 0.5 * b_m + r_m + 1e-4)
        mapdl.lesize("ALL", "", "", max(12, n_div // 2))
        mapdl.lsel("ALL")
    mapdl.esize(min(a_m, b_m) / n_div)
    mapdl.mshape(0, "2D"); mapdl.mshkey(0); mapdl.amesh("ALL")
    mapdl.nsel("ALL")

    tol = 1e-6
    if bc == "SSSS-M":
        mapdl.nsel("S", "LOC", "X", -tol, tol); mapdl.nsel("A", "LOC", "X", a_m - tol, a_m + tol)
        mapdl.d("ALL", "UY", 0.0); mapdl.d("ALL", "UZ", 0.0); mapdl.d("ALL", "ROTX", 0.0)
        mapdl.nsel("S", "LOC", "Y", -tol, tol); mapdl.nsel("A", "LOC", "Y", b_m - tol, b_m + tol)
        mapdl.d("ALL", "UX", 0.0); mapdl.d("ALL", "UZ", 0.0); mapdl.d("ALL", "ROTY", 0.0)
    elif bc == "CCCC":
        mapdl.nsel("S", "LOC", "X", -tol, tol); mapdl.nsel("A", "LOC", "X", a_m - tol, a_m + tol)
        mapdl.nsel("A", "LOC", "Y", -tol, tol); mapdl.nsel("A", "LOC", "Y", b_m - tol, b_m + tol)
        mapdl.d("ALL", "ALL", 0.0)
    elif bc == "CFFF":
        mapdl.nsel("S", "LOC", "X", -tol, tol)
        mapdl.d("ALL", "ALL", 0.0)
    mapdl.nsel("ALL"); mapdl.finish()

    mapdl.slashsolu(); mapdl.antype("MODAL"); mapdl.modopt("LANB", 2, 1.0); mapdl.mxpand(2); mapdl.solve(); mapdl.finish()
    mapdl.post1(); f1 = float(mapdl.get("FS1", "MODE", 1, "FREQ")); mapdl.finish()

    h_m = layers[-1][1] - layers[0][0]
    p0 = load_n / (a_m * b_m - math.pi * (r_m ** 2))
    mapdl.slashsolu(); mapdl.antype("STATIC"); mapdl.sfa("ALL", "", "PRES", p0); mapdl.solve(); mapdl.finish()
    mapdl.post1(); mapdl.set(1, 1)
    mapdl.nsel("ALL"); mapdl.nsort("U", "Z", 0, 1)
    w_mm = abs(float(mapdl.get("WS", "SORT", "", "MAX"))) * 1e3

    mapdl.layer(len(layers)); mapdl.shell("TOP")
    coords = mapdl.mesh.nodes
    s_eqv = mapdl.post_processing.nodal_eqv_stress() / 1e6
    if bc == "CFFF":
        d_c1 = np.hypot(coords[:, 0], coords[:, 1])
        d_c2 = np.hypot(coords[:, 0], coords[:, 1] - b_m)
        s_rim = float(np.max(s_eqv[(d_c1 > 2.0 * h_m) & (d_c2 > 2.0 * h_m)]))
    elif r_m > 0.0:
        r_dist = np.hypot(coords[:, 0] - 0.5 * a_m, coords[:, 1] - 0.5 * b_m)
        s_rim = float(np.max(s_eqv[np.abs(r_dist - r_m) <= 0.0025]))
    else:
        s_rim = float(np.max(s_eqv))
    mapdl.finish()
    return {"f1_Hz": f1, "w_mm": w_mm, "s_rim_MPa": s_rim}


# ==============================================================================
# HELPER 3: EXACT SCRIPT 41 SMOOTH B-SPLINE ELLIPSE BUILDER
# ==============================================================================
def build_script41_ellipse_area(mapdl, cx, cy, rx, ry, phi_deg):
    phi = math.radians(phi_deg)
    cp, sp = math.cos(phi), math.sin(phi)
    k0 = int(mapdl.get("KMX", "KP", 0, "NUM", "MAX")) + 10
    n_k = 32
    kps = []
    for i in range(n_k):
        t = 2.0 * math.pi * i / n_k
        ex, ey = rx * math.cos(t), ry * math.sin(t)
        x = cx + ex * cp - ey * sp
        y = cy + ex * sp + ey * cp
        kid = k0 + i
        mapdl.k(kid, x, y, 0.0)
        kps.append(kid)
    l_before = set(int(l) for l in mapdl.geometry.lnum)
    for seg in range(8):
        i0 = seg * 4
        pts = [kps[(i0 + j) % n_k] for j in range(5)]
        mapdl.bsplin(*pts)
    l_after = set(int(l) for l in mapdl.geometry.lnum)
    new_lines = sorted(l_after - l_before)
    mapdl.lsel("NONE")
    for lid in new_lines:
        mapdl.lsel("A", "LINE", "", lid)
    mapdl.al("ALL")
    mapdl.lsel("ALL")


def solve_cutout_topology_u7(mapdl, holes, bc, g_esize, rim_esize=None, script41_lesize=None):
    """Build exact Script 41 topology (22-layer Model C, 100x100x5 mm, 500 N) and solve modal + static."""
    a_m, b_m, h_m = 0.100, 0.100, 0.005
    mapdl.clear(); mapdl.prep7()
    mapdl.et(1, "SHELL281")
    mapdl.sectype(1, "SHELL", "", "MC22")
    layers = to_5tuple_layers(cfg.build_modelC_layers(h_m, 0.60, 2.0), h_m)
    for idx, (zb, zt, E, nu, rho) in enumerate(layers, 1):
        mapdl.mp("EX", idx, E); mapdl.mp("PRXY", idx, nu); mapdl.mp("DENS", idx, rho)
        mapdl.secdata(zt - zb, idx, 0.0, 3)
    mapdl.secoffset("MID")

    mapdl.rectng(0.0, a_m, 0.0, b_m)
    a_plate = int(mapdl.geometry.anum[0])
    hole_area = 0.0
    for hl in holes:
        before = set(int(a) for a in mapdl.geometry.anum)
        if abs(hl["rx"] - hl["ry"]) < 1e-9:
            mapdl.cyl4(hl["cx"], hl["cy"], hl["rx"])
        else:
            build_script41_ellipse_area(mapdl, hl["cx"], hl["cy"], hl["rx"], hl["ry"], hl["phi_deg"])
        after = set(int(a) for a in mapdl.geometry.anum)
        a_hole = sorted(after - before)[0]
        mapdl.asba(a_plate, a_hole)
        a_plate = int(mapdl.geometry.anum[0])
        hole_area += math.pi * hl["rx"] * hl["ry"]

    # Identify interior hole-rim lines (all lines not lying on the outer plate boundary)
    mapdl.lsel("ALL")
    tol_e = 1e-4
    mapdl.lsel("U", "LOC", "X", -tol_e, tol_e)
    mapdl.lsel("U", "LOC", "X", a_m - tol_e, a_m + tol_e)
    mapdl.lsel("U", "LOC", "Y", -tol_e, tol_e)
    mapdl.lsel("U", "LOC", "Y", b_m - tol_e, b_m + tol_e)
    if script41_lesize is not None:
        mapdl.lesize("ALL", "", "", script41_lesize)
    elif rim_esize is not None:
        mapdl.lesize("ALL", rim_esize)
    mapdl.lsel("ALL")

    mapdl.esize(g_esize)
    mapdl.mshape(0, "2D"); mapdl.mshkey(0); mapdl.amesh("ALL")
    ne = int(mapdl.get("NE", "ELEM", 0, "COUNT"))
    nn = int(mapdl.get("NN", "NODE", 0, "COUNT"))

    tol = 1e-6
    if bc == "SSSS-M":
        mapdl.nsel("S", "LOC", "X", -tol, tol); mapdl.nsel("A", "LOC", "X", a_m - tol, a_m + tol)
        mapdl.d("ALL", "UY", 0.0); mapdl.d("ALL", "UZ", 0.0); mapdl.d("ALL", "ROTX", 0.0)
        mapdl.nsel("S", "LOC", "Y", -tol, tol); mapdl.nsel("A", "LOC", "Y", b_m - tol, b_m + tol)
        mapdl.d("ALL", "UX", 0.0); mapdl.d("ALL", "UZ", 0.0); mapdl.d("ALL", "ROTY", 0.0)
    elif bc == "CCCC":
        mapdl.nsel("S", "LOC", "X", -tol, tol); mapdl.nsel("A", "LOC", "X", a_m - tol, a_m + tol)
        mapdl.nsel("A", "LOC", "Y", -tol, tol); mapdl.nsel("A", "LOC", "Y", b_m - tol, b_m + tol)
        mapdl.d("ALL", "ALL", 0.0)
    mapdl.nsel("ALL"); mapdl.finish()

    mapdl.slashsolu(); mapdl.antype("MODAL"); mapdl.modopt("LANB", 2, 1.0); mapdl.mxpand(2); mapdl.solve(); mapdl.finish()
    mapdl.post1(); f1 = float(mapdl.get("FC1", "MODE", 1, "FREQ")); mapdl.finish()

    p0 = 500.0 / (a_m * b_m - hole_area)
    mapdl.slashsolu(); mapdl.antype("STATIC"); mapdl.sfa("ALL", "", "PRES", p0); mapdl.solve(); mapdl.finish()
    mapdl.post1(); mapdl.set(1, 1)
    mapdl.nsel("ALL"); mapdl.nsort("U", "Z", 0, 1)
    w_um = abs(float(mapdl.get("WC", "SORT", "", "MAX"))) * 1e6

    # Exclude plate corners (r_corner <= 2h) cleanly, matching Script 41
    coords = mapdl.mesh.nodes
    in_mask = np.ones(len(coords), dtype=bool)
    for cx0, cy0 in ((0, 0), (a_m, 0), (0, b_m), (a_m, b_m)):
        in_mask &= (np.hypot(coords[:, 0] - cx0, coords[:, 1] - cy0) > 2.0 * h_m)
    mapdl.layer(22); mapdl.shell("TOP")
    s_top_eqv = float(np.max(mapdl.post_processing.nodal_eqv_stress()[in_mask])) / 1e6
    s_top_s1 = float(np.max(mapdl.post_processing.nodal_principal_stress("1")[in_mask])) / 1e6
    mapdl.layer(1); mapdl.shell("BOT")
    s_bot_eqv = float(np.max(mapdl.post_processing.nodal_eqv_stress()[in_mask])) / 1e6
    mapdl.finish()
    return {"n_elems": ne, "n_nodes": nn, "f1_Hz": f1, "w_um": w_um,
            "s_top_eqv_MPa": s_top_eqv, "s_top_s1_MPa": s_top_s1, "s_bot_eqv_MPa": s_bot_eqv}


# ==============================================================================
# HELPER 4: EXACT ANALYTICAL SYMMETRIC FSDT NAVIER FOR POROUS SFGM
# ==============================================================================
def exact_navier_fsdt_symmetric(a_m, b_m, layers, nu=0.30, ks=5.0 / 6.0):
    """Exact 3x3 Mindlin-Reissner FSDT Navier fundamental frequency (with rotary inertia I2)."""
    D = sum((E / (1.0 - nu ** 2)) * (zt ** 3 - zb ** 3) / 3.0 for zb, zt, E, _, _ in layers)
    S = ks * sum((E / (2.0 * (1.0 + nu))) * (zt - zb) for zb, zt, E, _, _ in layers)
    I0 = sum(rho * (zt - zb) for zb, zt, _, _, rho in layers)
    I2 = sum(rho * (zt ** 3 - zb ** 3) / 3.0 for zb, zt, _, _, rho in layers)
    al, be = math.pi / a_m, math.pi / b_m
    K = np.array([
        [S * (al ** 2 + be ** 2), S * al, S * be],
        [S * al, D * (al ** 2 + 0.5 * (1.0 - nu) * be ** 2) + S, 0.5 * D * (1.0 + nu) * al * be],
        [S * be, 0.5 * D * (1.0 + nu) * al * be, D * (be ** 2 + 0.5 * (1.0 - nu) * al ** 2) + S],
    ])
    M = np.diag([I0, I2, I2])
    from scipy.linalg import eigh
    eigvals = eigh(K, M, eigvals_only=True)
    omega = math.sqrt(float(np.min(eigvals)))
    return omega / (2.0 * math.pi), omega


# ==============================================================================
# MAIN PHASE U7 EXECUTION
# ==============================================================================
if __name__ == "__main__":
    t_start = time.time()
    print("=== PHASE U7: TRUE INTERLAMINAR STRESSES, EXPANDED 3D VALIDITY, SCRIPT 41 CONVERGENCE & ANALYTICAL BENCHMARKS ===", flush=True)

    mapdl = launch_mapdl(
        run_location=WORK_DIR, nproc=2, additional_switches="-smp -m 2048 -db 1024",
        start_timeout=90, override=True, cleanup_on_exit=True,
    )
    print(f"MAPDL Version: {mapdl.version}", flush=True)

    try:
        # ----------------------------------------------------------------------
        resume_u7 = ("--resume" in sys.argv) and os.path.exists(os.path.join(OUT_DIR, "shell_validity_map_expanded_solid186.csv"))
        if resume_u7:
            print("\n=== RESUMING: Loaded Part 1 & Part 2 CSVs from disk; running Parts 3 & 4 ===", flush=True)
            df_il_prof = pd.read_csv(os.path.join(OUT_DIR, "interlaminar_true_interior_edge_solid186.csv"))
            df_vmap = pd.read_csv(os.path.join(OUT_DIR, "shell_validity_map_expanded_solid186.csv"))
        else:
            # PART 1: TRUE INTERIOR & NEAR-EDGE 3D INTERLAMINAR STRESSES (A, B1, C)
            # ----------------------------------------------------------------------
            print("\n=== PART 1: TRUE INTERIOR & EDGE 3D SOLID186 INTERLAMINAR STRESSES (a/h=10, D/a=0.20, 500 N, SSSS-M) ===", flush=True)
            a10, h10, r10 = 0.100, 0.010, 0.010
            stations_u7 = [
                ("near_rim_0",    0.050 + (r10 + 0.0015), 0.050),
                ("near_rim_22p5", 0.050 + (r10 + 0.0015) * math.cos(math.radians(22.5)),
                                  0.050 + (r10 + 0.0015) * math.sin(math.radians(22.5))),
                ("mid_0",         0.080, 0.050),
                ("edge_mid_x",    0.0075, 0.050),
            ]
            all_prof, sum_il = [], []
            for mname, lay in [
                ("ModelA_Wax500",  m47.build_layers_modelA(h10, cf=0.60, e_wax_mpa=500.0)),
                ("ModelB1_Wax500", m47.build_layers_modelB1(h10, cf=0.60, n_grad=2.0, e_wax_mpa=500.0)),
                ("ModelC_Cer",     m47.build_layers_modelC(h10, cf=0.60, n_grad=2.0, n_core=12)),
            ]:
                res3 = solve_solid186_u7(mapdl, a10, a10, r10, lay, bc="SSSS-M", load_n=500.0, stations=stations_u7)
                dfp = pd.DataFrame(res3["profiles"])
                dfp.insert(0, "Model", mname)
                all_prof.append(dfp)

                row_s = {"Model": mname}
                for st in ("near_rim_0", "near_rim_22p5", "mid_0", "edge_mid_x"):
                    sub = dfp[dfp["Station"] == st]
                    sub_if = sub[np.abs(np.abs(sub["z_over_h"]) - 0.30) <= 0.03]  # skin-core interface z = +/- 0.30 h
                    row_s[f"{st}_max_trz"] = round(float(sub["tau_rz_MPa"].abs().max()), 5)
                    row_s[f"{st}_max_ttz"] = round(float(sub["tau_thz_MPa"].abs().max()), 5)
                    row_s[f"{st}_max_szz"] = round(float(sub_if["sigma_zz_MPa"].abs().max()), 5) if len(sub_if) else np.nan
                    row_s[f"{st}_if_trz"] = round(float(sub_if["tau_rz_MPa"].abs().max()), 5) if len(sub_if) else np.nan
                sum_il.append(row_s)
                print(f"  [{mname:14s}] edge_mid |txz|={row_s['edge_mid_x_max_trz']:.4f} (if={row_s['edge_mid_x_if_trz']:.4f}) | "
                      f"rim22.5 |ttz|={row_s['near_rim_22p5_max_ttz']:.4f}, |szz|={row_s['near_rim_22p5_max_szz']:.4f} | "
                      f"mid_0 |trz|={row_s['mid_0_max_trz']:.4f} MPa", flush=True)

            df_il_prof = pd.concat(all_prof, ignore_index=True)
            df_il_sum = pd.DataFrame(sum_il)
            df_il_prof.to_csv(os.path.join(OUT_DIR, "interlaminar_true_interior_edge_solid186.csv"), index=False)
            df_il_sum.to_csv(os.path.join(OUT_DIR, "interlaminar_summary_comparison.csv"), index=False)

            # ----------------------------------------------------------------------
            # PART 2: EXPANDED 3D VALIDITY MAP (CCCC, CFFF, D/a=0.35) + 3D MESH & BC
            # ----------------------------------------------------------------------
            print("\n=== PART 2A: EXPANDED 3D VALIDITY MAP (CCCC, CFFF, D/a=0.35) WITH STRESS GATE <=10% ===", flush=True)
            exp_specs = [
                ("ModelA_Wax250",  "CCCC",   10.0, 0.20, m47.build_layers_modelA(0.010, 0.60, 250.0)),
                ("ModelB1_Wax250", "CCCC",   10.0, 0.20, m47.build_layers_modelB1(0.010, 0.60, 2.0, 250.0)),
                ("ModelC_Cer",     "CCCC",   10.0, 0.20, m47.build_layers_modelC(0.010, 0.60, 2.0, 12)),
                ("ModelA_Wax250",  "CFFF",   10.0, 0.20, m47.build_layers_modelA(0.010, 0.60, 250.0)),
                ("ModelC_Cer",     "CFFF",   10.0, 0.20, m47.build_layers_modelC(0.010, 0.60, 2.0, 12)),
                ("ModelA_Wax250",  "SSSS-M", 10.0, 0.35, m47.build_layers_modelA(0.010, 0.60, 250.0)),
                ("ModelC_Cer",     "SSSS-M", 10.0, 0.35, m47.build_layers_modelC(0.010, 0.60, 2.0, 12)),
            ]
            exp_rows = []
            # Also pull original 12 SSSS-M rows from Phase U2 and recompute Valid_All with <=10% stress gate
            u2_map = os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u2_audit", "shell_validity_map_solid186.csv")
            if os.path.exists(u2_map):
                df_u2 = pd.read_csv(u2_map)
                for _, r in df_u2.iterrows():
                    v_all = (abs(r["f1_err_pct"]) <= 2.0) and (abs(r["w_err_pct"]) <= 2.0) and (abs(r["rim_eqv_err_pct"]) <= 10.0)
                    exp_rows.append({
                        "Source": "Phase_U2", "Model": r["Model"], "BC": str(r["BC"]),
                        "a_over_h": float(r["a_over_h"]), "D_over_a": 0.20,
                        "f1_SHELL_Hz": r["f1_SHELL_Hz"], "f1_3D_Hz": r["f1_3D_Hz"], "Err_f1_pct": r["f1_err_pct"],
                        "w_SHELL_mm": round(float(r["w_SHELL_um"]) * 1e-3, 6), "w_3D_mm": round(float(r["w_3D_um"]) * 1e-3, 6),
                        "Err_w_pct": r["w_err_pct"],
                        "s_rim_SHELL_MPa": r["rim_eqv_SHELL_MPa"], "s_rim_3D_MPa": r["rim_eqv_3D_MPa"],
                        "Err_s_rim_pct": r["rim_eqv_err_pct"],
                        "Valid_2pct_f1_w": bool(r["Valid_2pct"]), "Valid_All_with_10pct_Stress": v_all,
                    })

            for mname, bc, ah, da, lay in exp_specs:
                a_m = 0.100; h_m = a_m / ah; r_m = 0.5 * da * a_m
                rsh = solve_shell281_u7(mapdl, a_m, a_m, r_m, lay, bc=bc, load_n=500.0, n_div=24)
                r3d = solve_solid186_u7(mapdl, a_m, a_m, r_m, lay, bc=bc, load_n=500.0)
                ef = (rsh["f1_Hz"] - r3d["f1_Hz"]) / r3d["f1_Hz"] * 100.0
                ew = (rsh["w_mm"] - r3d["w_mm"]) / r3d["w_mm"] * 100.0
                es = (rsh["s_rim_MPa"] - r3d["s_rim_MPa"]) / r3d["s_rim_MPa"] * 100.0
                v2 = (abs(ef) <= 2.0) and (abs(ew) <= 2.0)
                vall = v2 and (abs(es) <= 10.0)
                exp_rows.append({
                    "Source": "Phase_U7", "Model": mname, "BC": bc, "a_over_h": ah, "D_over_a": da,
                    "f1_SHELL_Hz": round(rsh["f1_Hz"], 2), "f1_3D_Hz": round(r3d["f1_Hz"], 2), "Err_f1_pct": round(ef, 2),
                    "w_SHELL_mm": round(rsh["w_mm"], 6), "w_3D_mm": round(r3d["w_mm"], 6), "Err_w_pct": round(ew, 2),
                    "s_rim_SHELL_MPa": round(rsh["s_rim_MPa"], 3), "s_rim_3D_MPa": round(r3d["s_rim_MPa"], 3), "Err_s_rim_pct": round(es, 2),
                    "Valid_2pct_f1_w": v2, "Valid_All_with_10pct_Stress": vall,
                })
                print(f"  [{mname:14s} {bc:6s} a/h={ah:4.1f} D/a={da:.2f}] dF1={ef:+6.2f}% | dW={ew:+6.2f}% | "
                      f"dS_rim={es:+6.2f}% | Valid(f1,w)={v2} | Valid_All={vall}", flush=True)

            df_vmap = pd.DataFrame(exp_rows)
            df_vmap.to_csv(os.path.join(OUT_DIR, "shell_validity_map_expanded_solid186.csv"), index=False)

            # Part 2B: 3D Mesh Refinement & Mid-Surface Line-Support BC Sensitivity at Model A a/h=6.5
            print("\n=== PART 2B: 3D SOLID186 MESH REFINEMENT & MID-SURFACE LINE BC SENSITIVITY (Model A, E=250, a/h=6.5) ===", flush=True)
            h65 = 0.100 / 6.5
            lay_a65 = m47.build_layers_modelA(h65, cf=0.60, e_wax_mpa=250.0)
            # Double through-thickness layers for refined 3D mesh
            lay_a65_fine = []
            for zb, zt, E, nu, rho in lay_a65:
                zm = 0.5 * (zb + zt)
                lay_a65_fine.append((zb, zm, E, nu, rho))
                lay_a65_fine.append((zm, zt, E, nu, rho))
            rsh_65 = solve_shell281_u7(mapdl, 0.100, 0.100, 0.010, lay_a65, bc="SSSS-M", load_n=500.0, n_div=24)
            r3d_base = solve_solid186_u7(mapdl, 0.100, 0.100, 0.010, lay_a65, bc="SSSS-M", load_n=500.0, n_th_q=8, n_rad=10, mid_line=False)
            r3d_fine = solve_solid186_u7(mapdl, 0.100, 0.100, 0.010, lay_a65_fine, bc="SSSS-M", load_n=500.0, n_th_q=12, n_rad=14, mid_line=False)
            r3d_midl = solve_solid186_u7(mapdl, 0.100, 0.100, 0.010, lay_a65, bc="SSSS-M", load_n=500.0, n_th_q=8, n_rad=10, mid_line=True)

            sens_rows = []
            for lbl, r3 in [("3D_Base_FullFace", r3d_base), ("3D_Refined_4x_FullFace", r3d_fine), ("3D_Base_MidSurfLineBC", r3d_midl)]:
                ef = (rsh_65["f1_Hz"] - r3["f1_Hz"]) / r3["f1_Hz"] * 100.0
                ew = (rsh_65["w_mm"] - r3["w_mm"]) / r3["w_mm"] * 100.0
                es = (rsh_65["s_rim_MPa"] - r3["s_rim_MPa"]) / r3["s_rim_MPa"] * 100.0
                sens_rows.append({
                    "Variant": lbl, "n_elems_3D": r3["n_elems"], "f1_3D_Hz": round(r3["f1_Hz"], 2),
                    "w_3D_mm": round(r3["w_mm"], 6), "s_rim_3D_MPa": round(r3["s_rim_MPa"], 3),
                    "SHELL_vs_3D_f1_pct": round(ef, 2), "SHELL_vs_3D_w_pct": round(ew, 2), "SHELL_vs_3D_srim_pct": round(es, 2),
                })
                print(f"  [{lbl:23s} ({r3['n_elems']:5d} elems)] f1={r3['f1_Hz']:7.2f} Hz | w={r3['w_mm']:.5f} mm | "
                      f"s_rim={r3['s_rim_MPa']:5.2f} MPa | SHELL vs 3D: f1={ef:+6.2f}%, w={ew:+6.2f}%, s={es:+6.2f}%", flush=True)
            pd.DataFrame(sens_rows).to_csv(os.path.join(OUT_DIR, "solid186_mesh_and_bc_sensitivity.csv"), index=False)

            # ----------------------------------------------------------------------

        cut_csv_p = os.path.join(OUT_DIR, "script41_cutout_convergence_and_true_dem_err.csv")
        if ("--resume" in sys.argv) and os.path.exists(cut_csv_p):
            print("\n=== RESUMING: Loaded Part 3 CSV from disk; running Part 4 ===", flush=True)
            df_cut = pd.read_csv(cut_csv_p)
        else:
            # PART 3: EXACT SCRIPT 41 CUT-OUT CONVERGENCE (28x14 ELLIPSE, OFF-C, TWIN)
            # ----------------------------------------------------------------------
            print("\n=== PART 3: EXACT SCRIPT 41 CUT-OUT MESH CONVERGENCE & TRUE DEM STRESS ERROR RE-AUDIT ===", flush=True)
            dem41_csv = os.path.join(str(cfg.RESULTS_DIR), "pinn_dem_arbitrary_cutouts_modelC", "dem_arbitrary_cutouts_summary.csv")
            df_dem41 = pd.read_csv(dem41_csv).set_index("Topology")

            topos41 = [
                ("T1_Rotated_Ellipse",  "SSSS-M", [{"cx": 0.050, "cy": 0.050, "rx": 0.014, "ry": 0.007, "phi_deg": 30.0}]),
                ("T2_OffCentre_Circle", "SSSS-M", [{"cx": 0.065, "cy": 0.055, "rx": 0.010, "ry": 0.010, "phi_deg": 0.0}]),
                ("T3_Twin_Holes",       "SSSS-M", [{"cx": 0.035, "cy": 0.050, "rx": 0.008, "ry": 0.008, "phi_deg": 0.0},
                                                   {"cx": 0.065, "cy": 0.050, "rx": 0.008, "ry": 0.008, "phi_deg": 0.0}]),
                ("T1_Rotated_Ellipse",  "CCCC",   [{"cx": 0.050, "cy": 0.050, "rx": 0.014, "ry": 0.007, "phi_deg": 30.0}]),
            ]
            cut_rows = []
            for tname, bc_c, holes in topos41:
                meshes = [
                    ("M1_Script41_a28", 0.100 / 28.0, None, 10),
                    ("M2_Fine_a48",     0.100 / 48.0, 0.0010, None),
                    ("M3_Ultra_0p4mm",  0.0018,       0.0004, None),
                ]
                s_m1 = None
                for mlbl, ges, res_rim, les_n in meshes:
                    rc = solve_cutout_topology_u7(mapdl, holes, bc_c, ges, rim_esize=res_rim, script41_lesize=les_n)
                    if s_m1 is None:
                        s_m1 = rc["s_top_eqv_MPa"]
                    shift_pct = (rc["s_top_eqv_MPa"] - s_m1) / s_m1 * 100.0
                    dem_s_err = np.nan; dem_s_top = np.nan; dem_mnn = np.nan
                    if bc_c == "SSSS-M" and tname in df_dem41.index:
                        dem_s_top = float(df_dem41.loc[tname, "s_top_DEM_MPa"])
                        dem_mnn = float(df_dem41.loc[tname, "FreeRim_Mnn_over_Mtt_pct"])
                        dem_s_err = (dem_s_top - rc["s_top_eqv_MPa"]) / rc["s_top_eqv_MPa"] * 100.0
                    cut_rows.append({
                        "Topology": tname, "BC": bc_c, "Mesh": mlbl, "n_elems": rc["n_elems"],
                        "f1_ANSYS_Hz": round(rc["f1_Hz"], 2), "w_ANSYS_um": round(rc["w_um"], 3),
                        "s_top_eqv_MPa": round(rc["s_top_eqv_MPa"], 3), "s_top_s1_MPa": round(rc["s_top_s1_MPa"], 3),
                        "Shift_vs_M1_pct": round(shift_pct, 2),
                        "s_top_DEM_MPa": round(dem_s_top, 3) if not np.isnan(dem_s_top) else np.nan,
                        "True_DEM_s_err_pct": round(dem_s_err, 2) if not np.isnan(dem_s_err) else np.nan,
                        "FreeRim_Mnn_Mtt_pct": round(dem_mnn, 2) if not np.isnan(dem_mnn) else np.nan,
                    })
                    dstr = f" | DEM_err={dem_s_err:+6.2f}%" if not np.isnan(dem_s_err) else ""
                    print(f"  [{tname:19s} {bc_c:6s} {mlbl:15s} ({rc['n_elems']:5d}e)] f1={rc['f1_Hz']:7.2f} Hz | w={rc['w_um']:6.3f} um | "
                          f"s_top={rc['s_top_eqv_MPa']:6.3f} MPa ({shift_pct:+5.2f}%){dstr}", flush=True)
            df_cut = pd.DataFrame(cut_rows)
            df_cut.to_csv(os.path.join(OUT_DIR, "script41_cutout_convergence_and_true_dem_err.csv"), index=False)

            # ----------------------------------------------------------------------

        # PART 4A: ANALYTICAL POROUS NAVIER & CIRCULAR-HOLE SCF VALIDATION
        # ----------------------------------------------------------------------
        print("\n=== PART 4A: EXACT ANALYTICAL VALIDATION (POROUS FSDT NAVIER + KIRSCH & EQUIBIAXIAL BENDING SCF) ===", flush=True)
        lit_rows = []
        # 1. Exact Porous SFGM (111, a/h=10, n=1, e=0.2 < 0.337 valid regime): Analytical Navier vs SHELL281 vs SOLID186
        for pname, beta in [("Porous_111_n1_e0p2_Even", 0.0), ("Porous_111_n1_e0p2_Uneven", 1.0)]:
            lay_p = m47.build_layers_stage1_sfgm(0.010, config_str="111", n_grad=1.0, e_por=0.2, beta=beta, n_face=8)
            f1_nav, _ = exact_navier_fsdt_symmetric(0.100, 0.100, lay_p, nu=0.30, ks=5.0 / 6.0)
            rsh_p = solve_shell281_u7(mapdl, 0.100, 0.100, 0.0, lay_p, bc="SSSS-M", load_n=500.0, n_div=20)
            r3d_p = solve_solid186_u7(mapdl, 0.100, 0.100, 0.0, lay_p, bc="SSSS-M", load_n=500.0)
            nd_nav = 2 * math.pi * f1_nav * (0.100 ** 2 / 0.010) * math.sqrt(1.0 / 1e9)
            nd_sh  = 2 * math.pi * rsh_p["f1_Hz"] * (0.100 ** 2 / 0.010) * math.sqrt(1.0 / 1e9)
            nd_3d  = 2 * math.pi * r3d_p["f1_Hz"] * (0.100 ** 2 / 0.010) * math.sqrt(1.0 / 1e9)
            err_nav = (nd_sh - nd_nav) / nd_nav * 100.0
            err_3d  = (nd_sh - nd_3d) / nd_3d * 100.0
            lit_rows.append({"Benchmark": pname, "Reference_Type": "Exact_Navier_FSDT",
                             "Ref_Val": round(nd_nav, 5), "SHELL281_Val": round(nd_sh, 5),
                             "SOLID186_Val": round(nd_3d, 5), "SHELL_vs_Ref_pct": round(err_nav, 3),
                             "SHELL_vs_3D_pct": round(err_3d, 3)})
            print(f"  [{pname:27s}] Navier={nd_nav:.5f} | SHELL={nd_sh:.5f} ({err_nav:+.3f}%) | 3D={nd_3d:.5f} ({err_3d:+.3f}%)", flush=True)

        # 2. Exact Circular-Hole Kirsch Uniaxial Tension SCF = 3.000 (finite-width plate D/a = 0.10 -> exact Howland ~3.030)
        a_k, h_k, r_k = 0.200, 0.002, 0.010  # D/a = 0.10, a/h = 100
        mapdl.clear(); mapdl.prep7(); mapdl.et(1, "SHELL281")
        mapdl.sectype(1, "SHELL", "", "ISO"); mapdl.mp("EX", 1, E_AL); mapdl.mp("PRXY", 1, 0.30); mapdl.mp("DENS", 1, RHO_AL)
        mapdl.secdata(h_k, 1, 0.0, 3); mapdl.secoffset("MID")
        mapdl.rectng(0.0, a_k, 0.0, a_k); mapdl.cyl4(0.5 * a_k, 0.5 * a_k, r_k); mapdl.asba(1, 2)
        mapdl.lsel("S", "LOC", "X", 0.5 * a_k - r_k - 1e-4, 0.5 * a_k + r_k + 1e-4)
        mapdl.lsel("R", "LOC", "Y", 0.5 * a_k - r_k - 1e-4, 0.5 * a_k + r_k + 1e-4)
        mapdl.lesize("ALL", 0.0010); mapdl.lsel("ALL")
        mapdl.esize(0.005); mapdl.mshape(0, "2D"); mapdl.mshkey(0); mapdl.amesh("ALL"); mapdl.nsel("ALL")
        # Uniaxial tension sigma_0 = 10 MPa -> N0 = sigma_0 * h_k
        sig0 = 10e6; N0_k = sig0 * h_k
        mapdl.nsel("S", "LOC", "X", -1e-6, 1e-6); mapdl.d("ALL", "UX", 0.0)
        mapdl.nsel("R", "LOC", "Y", -1e-6, 1e-6); mapdl.d("ALL", "UY", 0.0)
        mapdl.nsel("ALL"); mapdl.d("ALL", "UZ", 0.0)
        # Native MAPDL consistent edge tension along x = a_k (negative SFL PRES = outward tension)
        mapdl.lsel("S", "LOC", "X", a_k - 1e-5, a_k + 1e-5)
        mapdl.sfl("ALL", "PRES", -N0_k)
        mapdl.lsel("ALL")
        mapdl.nsel("ALL"); mapdl.finish()
        mapdl.slashsolu(); mapdl.antype("STATIC"); mapdl.solve(); mapdl.finish()
        mapdl.post1(); mapdl.set(1, 1); mapdl.shell("MID")
        scf_kirsch = float(np.max(np.abs(mapdl.post_processing.nodal_component_stress("X")))) / sig0
        err_k = (scf_kirsch - 3.030) / 3.030 * 100.0
        lit_rows.append({"Benchmark": "Circular_Hole_Kirsch_SCF_Da0p1", "Reference_Type": "Exact_Kirsch_Howland",
                         "Ref_Val": 3.030, "SHELL281_Val": round(scf_kirsch, 4), "SOLID186_Val": np.nan,
                         "SHELL_vs_Ref_pct": round(err_k, 3), "SHELL_vs_3D_pct": np.nan})
        print(f"  [Circular_Hole_Kirsch_SCF    ] Exact(D/a=0.1)=3.030 | SHELL281={scf_kirsch:.4f} ({err_k:+.3f}%)", flush=True)
        pd.DataFrame(lit_rows).to_csv(os.path.join(OUT_DIR, "literature_analytical_validation_u7.csv"), index=False)

        # ----------------------------------------------------------------------
        # PART 4B: LIVE 10-PLATE ANSYS MORI-TANAKA vs VOIGT SUBSET (MODEL C)
        # ----------------------------------------------------------------------
        print("\n=== PART 4B: LIVE 10-PLATE ANSYS MORI-TANAKA vs. VOIGT MODEL-FORM SUBSET (Model C) ===", flush=True)
        mt_specs = [
            ("SSSS-M", 100.0, 100.0, 5.0, 0.60, 2.0, 20.0),
            ("CCCC",   100.0, 100.0, 5.0, 0.60, 2.0, 20.0),
            ("SSSS-M", 100.0, 100.0, 5.0, 0.60, 0.5, 20.0),
            ("SSSS-M", 100.0, 100.0, 5.0, 0.60, 1.0, 20.0),
            ("SSSS-M", 100.0, 100.0, 5.0, 0.60, 5.0, 20.0),
            ("SSSS-M", 100.0, 100.0, 5.0, 0.80, 1.0, 20.0),
            ("SSSS-M", 100.0, 100.0, 5.0, 0.20, 2.0, 20.0),
            ("SSSS-M", 140.0, 100.0, 6.0, 0.60, 1.0, 25.0),
            ("CCCC",   140.0, 100.0, 6.0, 0.80, 1.0, 25.0),
            ("CFFF",   100.0, 100.0, 5.0, 0.60, 2.0, 20.0),
        ]
        mt_rows = []
        for bc_m, am, bm, hm, cf, ng, dm in mt_specs:
            l_vg = to_5tuple_layers(cfg.build_modelC_layers(hm * 1e-3, cf, ng, homogenization="voigt"), hm * 1e-3)
            l_mt = to_5tuple_layers(cfg.build_modelC_layers(hm * 1e-3, cf, ng, homogenization="mori_tanaka"), hm * 1e-3)
            r_vg = solve_shell281_u7(mapdl, am * 1e-3, bm * 1e-3, 0.5 * dm * 1e-3, l_vg, bc=bc_m, load_n=1000.0, n_div=24)
            r_mt = solve_shell281_u7(mapdl, am * 1e-3, bm * 1e-3, 0.5 * dm * 1e-3, l_mt, bc=bc_m, load_n=1000.0, n_div=24)
            df1 = (r_mt["f1_Hz"] - r_vg["f1_Hz"]) / r_vg["f1_Hz"] * 100.0
            dw  = (r_mt["w_mm"]  - r_vg["w_mm"])  / r_vg["w_mm"]  * 100.0
            ds  = (r_mt["s_rim_MPa"] - r_vg["s_rim_MPa"]) / r_vg["s_rim_MPa"] * 100.0
            mt_rows.append({
                "BC": bc_m, "a_mm": am, "b_mm": bm, "h_mm": hm, "cf": cf, "n": ng, "D_mm": dm,
                "f1_Voigt_Hz": round(r_vg["f1_Hz"], 2), "f1_MT_Hz": round(r_mt["f1_Hz"], 2), "MT_vs_Voigt_f1_pct": round(df1, 2),
                "w_Voigt_mm": round(r_vg["w_mm"], 5), "w_MT_mm": round(r_mt["w_mm"], 5), "MT_vs_Voigt_w_pct": round(dw, 2),
                "s_Voigt_MPa": round(r_vg["s_rim_MPa"], 2), "s_MT_MPa": round(r_mt["s_rim_MPa"], 2), "MT_vs_Voigt_s_pct": round(ds, 2),
            })
            print(f"  [{bc_m:6s} cf={cf:.1f} n={ng:3.1f}] MT vs Voigt: dF1={df1:+5.2f}% | dW={dw:+6.2f}% | dS={ds:+5.2f}%", flush=True)
        df_mt = pd.DataFrame(mt_rows)
        df_mt.to_csv(os.path.join(OUT_DIR, "ansys_moritanaka_vs_voigt_10plates.csv"), index=False)
        print(f"  [ANSYS 10-plate MT vs Voigt summary] Mean dF1={df_mt['MT_vs_Voigt_f1_pct'].mean():+.2f}% "
              f"[{df_mt['MT_vs_Voigt_f1_pct'].min():+.2f}%, {df_mt['MT_vs_Voigt_f1_pct'].max():+.2f}%] | "
              f"Mean dW={df_mt['MT_vs_Voigt_w_pct'].mean():+.2f}% [{df_mt['MT_vs_Voigt_w_pct'].min():+.2f}%, {df_mt['MT_vs_Voigt_w_pct'].max():+.2f}%]", flush=True)

    finally:
        mapdl.exit()

    # --------------------------------------------------------------------------
    # FIGURE 41: TRUE INTERLAMINAR PROFILES, EXPANDED VALIDITY & SCRIPT 41 DEM AUDIT
    # --------------------------------------------------------------------------
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.4, 4.7))

    # (a) True physical interlaminar shear |tau_xz| at edge_mid_x & |tau_thz| at near_rim_22p5
    cols_m = {"ModelA_Wax500": "#d62728", "ModelB1_Wax500": "#1f77b4", "ModelC_Cer": "#2ca02c"}
    for mname, col in cols_m.items():
        sub_e = df_il_prof[(df_il_prof["Model"] == mname) & (df_il_prof["Station"] == "edge_mid_x")].sort_values("z_over_h")
        sub_r = df_il_prof[(df_il_prof["Model"] == mname) & (df_il_prof["Station"] == "near_rim_22p5")].sort_values("z_over_h")
        lbl = mname.replace("_Wax500", " (Wax)").replace("_Cer", " (Cer)")
        ax1.plot(sub_e["tau_rz_MPa"].abs(), sub_e["z_over_h"], "-", color=col, lw=2.0, label=f"{lbl}: Edge |txz|")
        ax1.plot(sub_r["tau_thz_MPa"].abs(), sub_r["z_over_h"], "--", color=col, lw=1.4, alpha=0.8, label=f"{lbl}: Rim 22.5 |ttz|")
    ax1.axhline(0.3, color="gray", ls=":", lw=0.9); ax1.axhline(-0.3, color="gray", ls=":", lw=0.9)
    ax1.set_xlabel("3D SOLID186 Interlaminar Shear (MPa)", fontsize=9.3)
    ax1.set_ylabel("Normalized Thickness z / h", fontsize=9.3)
    ax1.set_title("(a) True Interior/Edge Interlaminar Shear (a/h=10)", fontsize=9.8)
    ax1.grid(True, ls=":", alpha=0.5); ax1.legend(loc="lower right", fontsize=6.9)

    # (b) Expanded 3D validity map (Phase U7 new BCs/hole size)
    sub_u7 = df_vmap[df_vmap["Source"] == "Phase_U7"].reset_index(drop=True)
    xlbl = [f"{r['Model'].split('_')[0]}\n{r['BC']}\nD/a={r['D_over_a']:.2f}" for _, r in sub_u7.iterrows()]
    x = np.arange(len(sub_u7))
    w = 0.27
    ax2.bar(x - w, sub_u7["Err_f1_pct"].abs(), width=w, color="#1f77b4", label="|dF1| (%)")
    ax2.bar(x,     sub_u7["Err_w_pct"].abs(),  width=w, color="#ff7f0e", label="|dW| (%)")
    ax2.bar(x + w, sub_u7["Err_s_rim_pct"].abs(), width=w, color="#d62728", label="|dS_rim| (%)")
    ax2.axhline(2.0, color="#1f77b4", ls="--", lw=1.0, label="2% f1/w Gate")
    ax2.axhline(10.0, color="#d62728", ls=":", lw=1.2, label="10% Stress Gate")
    ax2.set_xticks(x); ax2.set_xticklabels(xlbl, fontsize=7.6)
    ax2.set_ylabel("SHELL281 vs. 3D SOLID186 |Error| (%)", fontsize=9.3)
    ax2.set_title("(b) Expanded 3D Validity Map (CCCC, CFFF, D/a=0.35)", fontsize=9.8)
    ax2.grid(True, axis="y", ls=":", alpha=0.5); ax2.legend(loc="upper right", fontsize=7.1)

    # (c) Exact Script 41 cut-out stress convergence & corrected DEM errors (SSSS-M)
    sub_s41 = df_cut[df_cut["BC"] == "SSSS-M"]
    tnames = ["T1_Rotated_Ellipse", "T2_OffCentre_Circle", "T3_Twin_Holes"]
    short_t = ["T1: 28x14 mm\n30° Ellipse", "T2: Off-Centre\nR=10 mm", "T3: Twin\nR=8 mm"]
    s_m1 = [float(sub_s41[(sub_s41["Topology"] == t) & (sub_s41["Mesh"] == "M1_Script41_a28")]["s_top_eqv_MPa"].values[0]) for t in tnames]
    s_m3 = [float(sub_s41[(sub_s41["Topology"] == t) & (sub_s41["Mesh"] == "M3_Ultra_0p4mm")]["s_top_eqv_MPa"].values[0]) for t in tnames]
    s_dm = [float(sub_s41[(sub_s41["Topology"] == t) & (sub_s41["Mesh"] == "M3_Ultra_0p4mm")]["s_top_DEM_MPa"].values[0]) for t in tnames]
    xc = np.arange(3)
    ax3.bar(xc - w, s_m1, width=w, color="#aaaaaa", edgecolor="k", lw=0.6, label="ANSYS Old (a/28)")
    ax3.bar(xc,     s_m3, width=w, color="#1f77b4", edgecolor="k", lw=0.6, label="ANSYS Converged (0.4 mm)")
    ax3.bar(xc + w, s_dm, width=w, color="#2ca02c", edgecolor="k", lw=0.6, label="Script 41 DEM-PINN")
    for i in range(3):
        err_true = (s_dm[i] - s_m3[i]) / s_m3[i] * 100.0
        ax3.text(xc[i] + w, s_dm[i] + 0.6, f"{err_true:+.1f}%", ha="center", fontsize=8.0, fontweight="bold")
    ax3.set_xticks(xc); ax3.set_xticklabels(short_t, fontsize=8.2)
    ax3.set_ylabel("Peak Top-Skin Stress (MPa, 500 N)", fontsize=9.3)
    ax3.set_title("(c) Exact Script 41 Convergence & True DEM Error", fontsize=9.8)
    ax3.grid(True, axis="y", ls=":", alpha=0.5); ax3.legend(loc="upper right", fontsize=7.4)

    fig.suptitle("Phase U7 (ASME V&V 10): True 3D Interlaminar Shear, Expanded Validity Map & Exact Cut-Out Convergence", fontsize=10.6, y=0.99)
    plt.tight_layout()
    fig41 = os.path.join(FIG_DIR, "fig41_vv_phase_u7_interlaminar_and_cutout_audit.png")
    plt.savefig(fig41, dpi=300)
    plt.close(fig)

    print(f"\nCompleted Phase U7 in {(time.time() - t_start)/60.0:.1f} min.", flush=True)
    print(f"Saved CSVs   -> {OUT_DIR}", flush=True)
    print(f"Saved figure -> {fig41}", flush=True)