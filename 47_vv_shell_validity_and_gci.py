import os
import math
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ansys.mapdl.core import launch_mapdl

import config as cfg

WORK_DIR = os.path.join(str(cfg.WORK_DIR), f"vv_phase_u2_{int(time.time())}")
OUT_DIR = os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u2_audit")
FIG_DIR = str(cfg.FIG_DIR)
os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

E_AL, NU_AL, RHO_AL = 70e9, 0.30, 2707.0
E_CER, NU_CER, RHO_CER = 380e9, 0.30, 3800.0
NU_WAX, RHO_WAX = 0.40, 940.0
E0_NDFP, RHO0_NDFP = 1e9, 1.0


# ==============================================================================
# LAYER STACK BUILDERS (EXACT MATCH TO SCRIPTS 01, 15, 17, 20)
# ==============================================================================
def build_layers_modelA(h_m, cf=0.60, e_wax_mpa=500.0):
    tc = h_m * cf
    tf = 0.5 * (h_m - tc)
    t1, t2, t3, t4 = -0.5 * h_m, -0.5 * tc, 0.5 * tc, 0.5 * h_m
    ew = e_wax_mpa * 1e6
    # 12 solid-thickness subdivisions: 2 bot Al + 8 Wax core + 2 top Al
    z_bot = np.linspace(t1, t2, 3)
    z_cor = np.linspace(t2, t3, 9)
    z_top = np.linspace(t3, t4, 3)
    layers = []
    for i in range(2):
        layers.append((float(z_bot[i]), float(z_bot[i + 1]), E_AL, NU_AL, RHO_AL))
    for i in range(8):
        layers.append((float(z_cor[i]), float(z_cor[i + 1]), ew, NU_WAX, RHO_WAX))
    for i in range(2):
        layers.append((float(z_top[i]), float(z_top[i + 1]), E_AL, NU_AL, RHO_AL))
    return layers


def build_layers_modelB1(h_m, cf=0.60, n_grad=2.0, e_wax_mpa=500.0, n_face=6):
    tc = h_m * cf
    t1, t2, t3, t4 = -0.5 * h_m, -0.5 * tc, 0.5 * tc, 0.5 * h_m
    ew = e_wax_mpa * 1e6
    z_bounds = list(np.linspace(t1, t2, n_face + 1)[:-1]) + list(np.linspace(t2, t3, 5)[:-1]) + list(np.linspace(t3, t4, n_face + 1))
    layers = []
    for i in range(len(z_bounds) - 1):
        zb, zt = float(z_bounds[i]), float(z_bounds[i + 1])
        zm = 0.5 * (zb + zt)
        if zm < t2:
            v = ((zm - t1) / (t2 - t1)) ** n_grad
        elif zm <= t3:
            v = 1.0
        else:
            v = ((t4 - zm) / (t4 - t3)) ** n_grad
        Ei = E_AL + (ew - E_AL) * v
        nui = NU_AL + (NU_WAX - NU_AL) * v
        ri = RHO_AL + (RHO_WAX - RHO_AL) * v
        layers.append((zb, zt, float(Ei), float(nui), float(ri)))
    return layers


def build_layers_modelC(h_m, cf=0.60, n_grad=2.0, n_core=12):
    tc = h_m * cf
    t1, t2, t3, t4 = -0.5 * h_m, -0.5 * tc, 0.5 * tc, 0.5 * h_m
    z_bot = np.linspace(t1, t2, 3)
    z_cor = np.linspace(t2, t3, n_core + 1)
    z_top = np.linspace(t3, t4, 3)
    layers = []
    for i in range(2):
        layers.append((float(z_bot[i]), float(z_bot[i + 1]), E_AL, NU_AL, RHO_AL))
    for i in range(n_core):
        zb, zt = float(z_cor[i]), float(z_cor[i + 1])
        zm = 0.5 * (zb + zt)
        vc = ((zm - t2) / (t3 - t2)) ** n_grad
        layers.append((zb, zt, float(E_AL + (E_CER - E_AL) * vc), NU_AL, float(RHO_AL + (RHO_CER - RHO_AL) * vc)))
    for i in range(2):
        layers.append((float(z_top[i]), float(z_top[i + 1]), E_CER, NU_CER, RHO_CER))
    return layers


def build_layers_stage1_sfgm(h_m, config_str="111", n_grad=10.0, e_por=0.0, beta=0.0, n_face=8):
    ratios = {"101": (1, 0, 1), "111": (1, 1, 1), "161": (1, 6, 1), "181": (1, 8, 1)}
    rb, rc, rt = ratios[config_str]
    tot = rb + rc + rt
    t1 = -0.5 * h_m
    t2 = t1 + (rb / tot) * h_m
    t3 = t2 + (rc / tot) * h_m
    t4 = 0.5 * h_m
    z_bounds = []
    if t2 > t1:
        z_bounds.extend(np.linspace(t1, t2, n_face + 1)[:-1])
    if t3 > t2:
        z_bounds.extend(np.linspace(t2, t3, 3)[:-1])
    if t4 > t3:
        z_bounds.extend(np.linspace(t3, t4, n_face + 1))
    else:
        z_bounds.append(t4)
    layers = []
    for i in range(len(z_bounds) - 1):
        zb, zt = float(z_bounds[i]), float(z_bounds[i + 1])
        zm = 0.5 * (zb + zt)
        if zm < t2:
            v = ((zm - t1) / (t2 - t1)) ** n_grad if n_grad > 0 else 1.0
        elif zm <= t3:
            v = 1.0
        else:
            v = ((zm - t4) / (t3 - t4)) ** n_grad if n_grad > 0 else 1.0
        por_term = math.log(1.0 + e_por / 2.0) * (1.0 - (2.0 * beta * abs(zm)) / h_m)
        Ei = max((E_CER - E_AL) * v + E_AL - (E_CER + E_AL) * por_term, 1e6)
        ri = max((RHO_CER - RHO_AL) * v + RHO_AL - (RHO_CER + RHO_AL) * por_term, 1.0)
        layers.append((zb, zt, float(Ei), 0.30, float(ri)))
    return layers


# ==============================================================================
# GENERIC 20-NODE SOLID186 PURE-HEX CDB WRITERS (O-GRID HOLE & INTACT BLOCK)
# ==============================================================================
def write_solid186_ogrid_cdb(cdb_path, a_m, b_m, r_m, layers, n_th_q=8, n_rad=10, rad_ratio=4.5):
    Lx, Ly = 0.5 * a_m, 0.5 * b_m
    g = rad_ratio ** (1.0 / (n_rad - 1))
    steps = np.array([g ** i for i in range(n_rad)])
    s_corners = np.concatenate([[0.0], np.cumsum(steps) / np.sum(steps)])
    z_corners = np.array([layers[0][0]] + [ly[1] for ly in layers])
    n_z = len(layers)
    n_th_tot = 4 * n_th_q

    def ogrid_xy(it_h, ir_h):
        ir_c = ir_h // 2
        s = s_corners[ir_c] if (ir_h % 2 == 0) else 0.5 * (s_corners[ir_c] + s_corners[ir_c + 1])
        pts_q = 2 * n_th_q
        q = (it_h // pts_q) % 4
        u = (it_h % pts_q) / pts_q
        xi = 2.0 * u - 1.0
        th = (q * 0.5 * math.pi) + xi * (0.25 * math.pi)
        xin, yin = r_m * math.cos(th), r_m * math.sin(th)
        if q == 0:
            xout, yout = +Lx, xi * Ly
        elif q == 1:
            xout, yout = -xi * Lx, +Ly
        elif q == 2:
            xout, yout = -Lx, -xi * Ly
        else:
            xout, yout = xi * Lx, -Ly
        return Lx + (1.0 - s) * xin + s * xout, Ly + (1.0 - s) * yin + s * yout

    node_map, nodes = {}, []

    def get_n(it_h, ir_h, iz_h):
        it_h = it_h % (2 * n_th_tot)
        key = (it_h, ir_h, iz_h)
        nid = node_map.get(key)
        if nid is None:
            x, y = ogrid_xy(it_h, ir_h)
            iz_c = iz_h // 2
            z = z_corners[iz_c] if (iz_h % 2 == 0) else 0.5 * (z_corners[iz_c] + z_corners[iz_c + 1])
            nid = len(nodes) + 1
            node_map[key] = nid
            nodes.append((nid, x, y, z))
        return nid

    elems = []
    for iz in range(n_z):
        mid = iz + 1
        for ir in range(n_rad):
            for it in range(n_th_tot):
                it0, itm, it1 = 2 * it, 2 * it + 1, 2 * (it + 1)
                ir0, irm, ir1 = 2 * ir, 2 * ir + 1, 2 * (ir + 1)
                iz0, izm, iz1 = 2 * iz, 2 * iz + 1, 2 * (iz + 1)
                ns = [
                    get_n(it0, ir0, iz0), get_n(it0, ir1, iz0), get_n(it1, ir1, iz0), get_n(it1, ir0, iz0),
                    get_n(it0, ir0, iz1), get_n(it0, ir1, iz1), get_n(it1, ir1, iz1), get_n(it1, ir0, iz1),
                    get_n(it0, irm, iz0), get_n(itm, ir1, iz0), get_n(it1, irm, iz0), get_n(itm, ir0, iz0),
                    get_n(it0, irm, iz1), get_n(itm, ir1, iz1), get_n(it1, irm, iz1), get_n(itm, ir0, iz1),
                    get_n(it0, ir0, izm), get_n(it0, ir1, izm), get_n(it1, ir1, izm), get_n(it1, ir0, izm),
                ]
                elems.append((len(elems) + 1, mid, ns))

    with open(cdb_path, "w", encoding="utf-8") as f:
        f.write("/PREP7\nET,1,SOLID186\nKEYOPT,1,3,0\n")
        for idx, (_, _, Ei, nui, ri) in enumerate(layers, 1):
            f.write(f"MP,EX,{idx},{Ei:.8E}\nMP,PRXY,{idx},{nui:.4f}\nMP,DENS,{idx},{ri:.6f}\n")
        f.write("NBLOCK,6,SOLID\n(3i9,6e20.12e2)\n")
        for nid, x, y, z in nodes:
            f.write(f"{nid:9d}{0:9d}{0:9d}{x:20.12E}{y:20.12E}{z:20.12E}\n")
        f.write("N,R5.3,LOC,       -1,\nEBLOCK,19,SOLID\n(19i9)\n")
        for eid, mid, ns in elems:
            hdr = f"{mid:9d}{1:9d}{1:9d}{1:9d}{0:9d}{0:9d}{0:9d}{0:9d}{20:9d}{0:9d}{eid:9d}"
            f.write(hdr + "".join(f"{n:9d}" for n in ns[:8]) + "\n")
            f.write("".join(f"{n:9d}" for n in ns[8:]) + "\n")
        f.write(f"{-1:9d}\n")

    # Station columns (corner z nodes): rim_45 (it_h=0, ir_h=0) & mid_0 (it_h=n_th_q, ir_mid)
    ir_mid = int(np.argmin(np.abs(s_corners - 0.50))) * 2
    stations = {
        "rim_45": [get_n(0, 0, iz_h) for iz_h in range(0, 2 * n_z + 1, 2)],
        "mid_0":  [get_n(n_th_q, ir_mid, iz_h) for iz_h in range(0, 2 * n_z + 1, 2)],
    }
    return len(nodes), len(elems), stations, z_corners


def write_solid186_intact_cdb(cdb_path, a_m, b_m, layers, nx=12, ny=12):
    xs = np.linspace(0.0, a_m, nx + 1)
    ys = np.linspace(0.0, b_m, ny + 1)
    zs = np.array([layers[0][0]] + [ly[1] for ly in layers])
    nz = len(layers)
    node_map, nodes = {}, []

    def get_n(ix_h, iy_h, iz_h):
        key = (ix_h, iy_h, iz_h)
        nid = node_map.get(key)
        if nid is None:
            ix, iy, iz = ix_h // 2, iy_h // 2, iz_h // 2
            x = xs[ix] if ix_h % 2 == 0 else 0.5 * (xs[ix] + xs[ix + 1])
            y = ys[iy] if iy_h % 2 == 0 else 0.5 * (ys[iy] + ys[iy + 1])
            z = zs[iz] if iz_h % 2 == 0 else 0.5 * (zs[iz] + zs[iz + 1])
            nid = len(nodes) + 1
            node_map[key] = nid
            nodes.append((nid, x, y, z))
        return nid

    elems = []
    for iz in range(nz):
        mid = iz + 1
        for iy in range(ny):
            for ix in range(nx):
                ix0, ixm, ix1 = 2 * ix, 2 * ix + 1, 2 * (ix + 1)
                iy0, iym, iy1 = 2 * iy, 2 * iy + 1, 2 * (iy + 1)
                iz0, izm, iz1 = 2 * iz, 2 * iz + 1, 2 * (iz + 1)
                ns = [
                    get_n(ix0, iy0, iz0), get_n(ix1, iy0, iz0), get_n(ix1, iy1, iz0), get_n(ix0, iy1, iz0),
                    get_n(ix0, iy0, iz1), get_n(ix1, iy0, iz1), get_n(ix1, iy1, iz1), get_n(ix0, iy1, iz1),
                    get_n(ixm, iy0, iz0), get_n(ix1, iym, iz0), get_n(ixm, iy1, iz0), get_n(ix0, iym, iz0),
                    get_n(ixm, iy0, iz1), get_n(ix1, iym, iz1), get_n(ixm, iy1, iz1), get_n(ix0, iym, iz1),
                    get_n(ix0, iy0, izm), get_n(ix1, iy0, izm), get_n(ix1, iy1, izm), get_n(ix0, iy1, izm),
                ]
                elems.append((len(elems) + 1, mid, ns))

    with open(cdb_path, "w", encoding="utf-8") as f:
        f.write("/PREP7\nET,1,SOLID186\nKEYOPT,1,3,0\n")
        for idx, (_, _, Ei, nui, ri) in enumerate(layers, 1):
            f.write(f"MP,EX,{idx},{Ei:.8E}\nMP,PRXY,{idx},{nui:.4f}\nMP,DENS,{idx},{ri:.6f}\n")
        f.write("NBLOCK,6,SOLID\n(3i9,6e20.12e2)\n")
        for nid, x, y, z in nodes:
            f.write(f"{nid:9d}{0:9d}{0:9d}{x:20.12E}{y:20.12E}{z:20.12E}\n")
        f.write("N,R5.3,LOC,       -1,\nEBLOCK,19,SOLID\n(19i9)\n")
        for eid, mid, ns in elems:
            hdr = f"{mid:9d}{1:9d}{1:9d}{1:9d}{0:9d}{0:9d}{0:9d}{0:9d}{20:9d}{0:9d}{eid:9d}"
            f.write(hdr + "".join(f"{n:9d}" for n in ns[:8]) + "\n")
            f.write("".join(f"{n:9d}" for n in ns[8:]) + "\n")
        f.write(f"{-1:9d}\n")
    return len(nodes), len(elems)


def apply_3d_bcs(mapdl, bc, a_m, b_m, tol=1e-5):
    mapdl.ddele("ALL", "ALL")
    if bc == "SSSS-M":
        mapdl.nsel("S", "LOC", "X", -tol, tol)
        mapdl.nsel("A", "LOC", "X", a_m - tol, a_m + tol)
        mapdl.d("ALL", "UY", 0.0)
        mapdl.d("ALL", "UZ", 0.0)
        mapdl.nsel("S", "LOC", "Y", -tol, tol)
        mapdl.nsel("A", "LOC", "Y", b_m - tol, b_m + tol)
        mapdl.d("ALL", "UX", 0.0)
        mapdl.d("ALL", "UZ", 0.0)
    elif bc == "CCCC":
        mapdl.nsel("S", "LOC", "X", -tol, tol)
        mapdl.nsel("A", "LOC", "X", a_m - tol, a_m + tol)
        mapdl.nsel("A", "LOC", "Y", -tol, tol)
        mapdl.nsel("A", "LOC", "Y", b_m - tol, b_m + tol)
        mapdl.d("ALL", "UX", 0.0)
        mapdl.d("ALL", "UY", 0.0)
        mapdl.d("ALL", "UZ", 0.0)
    mapdl.nsel("ALL")


def solve_shell281_generic(mapdl, a_m, b_m, r_m, layers, bc="SSSS-M", load_n=500.0, n_div=24, static=True):
    mapdl.clear()
    mapdl.prep7()
    mapdl.et(1, "SHELL281")
    mapdl.sectype(1, "SHELL", "", "LAY")
    for idx, (zb, zt, Ei, nui, ri) in enumerate(layers, 1):
        mapdl.mp("EX", idx, Ei)
        mapdl.mp("PRXY", idx, nui)
        mapdl.mp("DENS", idx, ri)
        mapdl.secdata(zt - zb, idx, 0.0, 3)
    mapdl.secoffset("MID")

    mapdl.rectng(0.0, a_m, 0.0, b_m)
    if r_m > 0.0:
        mapdl.cyl4(0.5 * a_m, 0.5 * b_m, r_m)
        mapdl.asba(1, 2)
        mapdl.lsel("S", "LOC", "X", 0.5 * a_m - r_m - 1e-4, 0.5 * a_m + r_m + 1e-4)
        mapdl.lsel("R", "LOC", "Y", 0.5 * b_m - r_m - 1e-4, 0.5 * b_m + r_m + 1e-4)
        mapdl.lesize("ALL", "", "", max(8, n_div // 2))
        mapdl.lsel("ALL")

    mapdl.esize(min(a_m, b_m) / n_div)
    mapdl.mshape(0, "2D")
    mapdl.mshkey(0)
    mapdl.amesh("ALL")
    n_elems = int(mapdl.get("NE", "ELEM", 0, "COUNT"))

    tol = 1e-6
    if bc == "SSSS-M":
        mapdl.nsel("S", "LOC", "X", -tol, tol)
        mapdl.nsel("A", "LOC", "X", a_m - tol, a_m + tol)
        mapdl.d("ALL", "UY", 0.0); mapdl.d("ALL", "UZ", 0.0); mapdl.d("ALL", "ROTX", 0.0)
        mapdl.nsel("S", "LOC", "Y", -tol, tol)
        mapdl.nsel("A", "LOC", "Y", b_m - tol, b_m + tol)
        mapdl.d("ALL", "UX", 0.0); mapdl.d("ALL", "UZ", 0.0); mapdl.d("ALL", "ROTY", 0.0)
    elif bc == "CCCC":
        mapdl.nsel("S", "LOC", "X", -tol, tol)
        mapdl.nsel("A", "LOC", "X", a_m - tol, a_m + tol)
        mapdl.nsel("A", "LOC", "Y", -tol, tol)
        mapdl.nsel("A", "LOC", "Y", b_m - tol, b_m + tol)
        mapdl.d("ALL", "ALL", 0.0)
    mapdl.nsel("ALL")
    mapdl.local(11, 1, 0.5 * a_m, 0.5 * b_m, 0.0)
    mapdl.csys(0)
    mapdl.finish()

    mapdl.slashsolu()
    mapdl.antype("MODAL")
    mapdl.modopt("LANB", 4, 1.0)
    mapdl.mxpand(4)
    mapdl.solve()
    mapdl.finish()

    mapdl.post1()
    f1 = float(mapdl.get("F1", "MODE", 1, "FREQ"))
    mapdl.finish()

    res = {"f1_Hz": f1, "n_elems": n_elems}
    if not static:
        return res

    area_net = a_m * b_m - math.pi * (r_m ** 2)
    p0 = load_n / area_net
    mapdl.slashsolu()
    mapdl.antype("STATIC")
    mapdl.sfa("ALL", "", "PRES", p0)
    mapdl.solve()
    mapdl.finish()

    mapdl.post1()
    mapdl.set(1, 1)
    mapdl.nsort("U", "Z", 0, 1)
    w_um = abs(float(mapdl.get("WM", "SORT", "", "MAX"))) * 1e6

    mapdl.shell("TOP")
    mapdl.nsort("S", "EQV")
    s_top_eqv = float(mapdl.get("STE", "SORT", "", "MAX")) / 1e6
    mapdl.nsort("S", "1")
    s_top_s1 = float(mapdl.get("ST1", "SORT", "", "MAX")) / 1e6

    if r_m > 0.0:
        mapdl.csys(11)
        mapdl.nsel("S", "LOC", "X", r_m - 2e-4, r_m + 2e-4)
        mapdl.nsort("S", "EQV")
        rim_eqv = float(mapdl.get("RME", "SORT", "", "MAX")) / 1e6
        mapdl.nsort("S", "1")
        rim_s1 = float(mapdl.get("RM1", "SORT", "", "MAX")) / 1e6
        mapdl.nsel("ALL")
        mapdl.csys(0)
    else:
        rim_eqv, rim_s1 = s_top_eqv, s_top_s1

    res.update({"w_um": w_um, "s_top_eqv_MPa": s_top_eqv, "s_top_s1_MPa": s_top_s1,
                "rim_eqv_MPa": rim_eqv, "rim_s1_MPa": rim_s1})
    return res


def solve_solid186_case(mapdl, a_m, b_m, r_m, layers, bc="SSSS-M", load_n=500.0, static=True, extract_interlam=False):
    cdb = os.path.join(WORK_DIR, "tmp_solid186.cdb")
    if r_m > 0.0:
        nn, ne, stations, z_c = write_solid186_ogrid_cdb(cdb, a_m, b_m, r_m, layers, n_th_q=8, n_rad=10)
    else:
        nn, ne = write_solid186_intact_cdb(cdb, a_m, b_m, layers, nx=12, ny=12)
        stations, z_c = None, None

    mapdl.clear()
    mapdl.input(cdb)
    mapdl.prep7()
    mapdl.local(11, 1, 0.5 * a_m, 0.5 * b_m, 0.0)
    mapdl.csys(0)
    apply_3d_bcs(mapdl, bc, a_m, b_m, tol=1e-5)
    mapdl.finish()

    # Modal
    mapdl.slashsolu()
    mapdl.antype("MODAL")
    mapdl.modopt("LANB", 4, 1.0)
    mapdl.mxpand(4)
    mapdl.solve()
    mapdl.finish()

    mapdl.post1()
    f1 = float(mapdl.get("F1", "MODE", 1, "FREQ"))
    mapdl.finish()

    res = {"f1_Hz": f1, "n_nodes": nn, "n_elems": ne}
    if not static:
        return res, None

    h_m = layers[-1][1] - layers[0][0]
    area_net = a_m * b_m - math.pi * (r_m ** 2)
    p0 = load_n / area_net
    mapdl.prep7()
    mapdl.sfdele("ALL", "ALL")
    mapdl.nsel("S", "LOC", "Z", 0.5 * h_m - 1e-5, 0.5 * h_m + 1e-5)
    mapdl.sf("ALL", "PRES", p0)
    mapdl.nsel("ALL")
    mapdl.finish()

    mapdl.slashsolu()
    mapdl.antype("STATIC")
    mapdl.eqslv("SPARSE")
    mapdl.solve()
    mapdl.finish()

    mapdl.post1()
    mapdl.set(1, 1)
    # Mid-plane deflection for direct FSDT comparison
    mapdl.nsel("S", "LOC", "Z", -1e-5, 1e-5)
    mapdl.nsort("U", "Z", 0, 1)
    w_mid_um = abs(float(mapdl.get("WM3", "SORT", "", "MAX"))) * 1e6

    # Top face hole-rim von Mises & max principal sigma_1
    mapdl.csys(11)
    mapdl.nsel("S", "LOC", "Z", 0.5 * h_m - 1e-5, 0.5 * h_m + 1e-5)
    mapdl.nsel("R", "LOC", "X", r_m - 2e-4, r_m + 2e-4)
    mapdl.nsort("S", "EQV")
    rim_eqv = float(mapdl.get("R3E", "SORT", "", "MAX")) / 1e6
    mapdl.nsort("S", "1")
    rim_s1 = float(mapdl.get("R31", "SORT", "", "MAX")) / 1e6
    mapdl.nsel("ALL")
    mapdl.csys(0)

    prof_df = None
    if extract_interlam and stations is not None:
        mapdl.rsys(11)
        rows = []
        for st_name, nids in stations.items():
            for nid, zm in zip(nids, z_c):
                rows.append({
                    "station": st_name, "z_norm": zm / (0.5 * h_m), "z_mm": zm * 1e3,
                    "sigma_rr_MPa": float(mapdl.get("V1", "NODE", nid, "S", "X")) / 1e6,
                    "sigma_tt_MPa": float(mapdl.get("V2", "NODE", nid, "S", "Y")) / 1e6,
                    "sigma_zz_MPa": float(mapdl.get("V3", "NODE", nid, "S", "Z")) / 1e6,
                    "tau_rz_MPa":   float(mapdl.get("V4", "NODE", nid, "S", "XZ")) / 1e6,
                    "tau_tz_MPa":   float(mapdl.get("V5", "NODE", nid, "S", "YZ")) / 1e6,
                    "sigma_eqv_MPa": float(mapdl.get("V6", "NODE", nid, "S", "EQV")) / 1e6,
                })
        mapdl.rsys(0)
        prof_df = pd.DataFrame(rows)

    res.update({"w_um": w_mid_um, "rim_eqv_MPa": rim_eqv, "rim_s1_MPa": rim_s1})
    return res, prof_df


# ==============================================================================
# MAIN V&V EXECUTION
# ==============================================================================
if __name__ == "__main__":
    t_start = time.time()
    print("=== PHASE U2: ASME V&V 10 SHELL-VALIDITY MAP, INTERLAMINAR STRESS, STAGE-1 3D AUDIT & 4-CORNER GCI ===", flush=True)
    mapdl = launch_mapdl(
        run_location=WORK_DIR, nproc=2, additional_switches="-smp -m 2048 -db 1024",
        start_timeout=90, override=True, cleanup_on_exit=True,
    )
    print(f"MAPDL Version: {mapdl.version}", flush=True)

    try:
        # ----------------------------------------------------------------------
        # PART A: 3D SOLID186 vs SHELL281 SOFT-CORE SHELL-VALIDITY MAP
        # ----------------------------------------------------------------------
        print("\n=== PART A: 3D SOLID186 vs SHELL281 SHELL-VALIDITY MAP (11 Perforated Plates, SSSS-M, 500 N) ===", flush=True)
        a_m, b_m, r_m = 0.100, 0.100, 0.010
        validity_cases = [
            # (Model, a/h, E_core_MPa, extract_interlam)
            ("ModelA_Wax",  6.5,  250.0, False),
            ("ModelA_Wax", 10.0,  250.0, False),
            ("ModelA_Wax", 20.0,  250.0, False),
            ("ModelA_Wax",  6.5, 1000.0, False),
            ("ModelA_Wax", 10.0, 1000.0, True),   # Interlaminar comparison station
            ("ModelA_Wax", 20.0, 1000.0, False),
            ("ModelB1_Wax", 6.5,  250.0, False),
            ("ModelB1_Wax",10.0,  250.0, False),
            ("ModelB1_Wax",20.0,  250.0, False),
            ("ModelB1_Wax",10.0, 1000.0, True),   # Interlaminar comparison station (graded relief)
            ("ModelC_Cer", 10.0, 70000.0, True),  # Model C thick-ish reference (a/h=10)
            ("ModelC_Cer", 20.0, 70000.0, False), # Model C baseline reference (a/h=20)
        ]

        val_rows = []
        interlam_dfs = {}
        for mod, ah, ecore, get_il in validity_cases:
            h_m = a_m / ah
            if mod == "ModelA_Wax":
                layers = build_layers_modelA(h_m, cf=0.60, e_wax_mpa=ecore)
                ratio_e = 70000.0 / ecore
            elif mod == "ModelB1_Wax":
                layers = build_layers_modelB1(h_m, cf=0.60, n_grad=2.0, e_wax_mpa=ecore)
                ratio_e = 70000.0 / ecore
            else:
                layers = build_layers_modelC(h_m, cf=0.60, n_grad=2.0)
                ratio_e = 380.0 / 70.0

            sh = solve_shell281_generic(mapdl, a_m, b_m, r_m, layers, bc="SSSS-M", load_n=500.0, n_div=24, static=True)
            s3, prof = solve_solid186_case(mapdl, a_m, b_m, r_m, layers, bc="SSSS-M", load_n=500.0, static=True, extract_interlam=get_il)
            if prof is not None:
                prof["Model"] = mod
                interlam_dfs[mod] = prof

            ef1 = (sh["f1_Hz"] - s3["f1_Hz"]) / s3["f1_Hz"] * 100.0
            ew = (sh["w_um"] - s3["w_um"]) / s3["w_um"] * 100.0
            es = (sh["rim_eqv_MPa"] - s3["rim_eqv_MPa"]) / s3["rim_eqv_MPa"] * 100.0
            valid_2pct = (abs(ef1) <= 2.0) and (abs(ew) <= 2.0)
            val_rows.append({
                "Model": mod, "BC": "SSSS-M", "a_over_h": ah, "h_mm": round(h_m * 1e3, 3),
                "E_core_MPa": ecore, "E_skin_over_core": round(ratio_e, 2),
                "f1_SHELL_Hz": round(sh["f1_Hz"], 2), "f1_3D_Hz": round(s3["f1_Hz"], 2), "f1_err_pct": round(ef1, 3),
                "w_SHELL_um": round(sh["w_um"], 4), "w_3D_um": round(s3["w_um"], 4), "w_err_pct": round(ew, 3),
                "rim_eqv_SHELL_MPa": round(sh["rim_eqv_MPa"], 3), "rim_eqv_3D_MPa": round(s3["rim_eqv_MPa"], 3), "rim_eqv_err_pct": round(es, 2),
                "rim_s1_3D_MPa": round(s3["rim_s1_MPa"], 3), "Valid_2pct": valid_2pct,
            })
            print(f"  [{mod:11s} a/h={ah:4.1f} Ec={ecore:7.0f}] f1: {sh['f1_Hz']:7.1f} vs 3D {s3['f1_Hz']:7.1f} ({ef1:+6.2f}%) | "
                  f"w: {sh['w_um']:6.2f} vs {s3['w_um']:6.2f} um ({ew:+6.2f}%) | rim: {es:+6.2f}% | <2%? {'PASS' if valid_2pct else 'FAIL'}", flush=True)

        df_val = pd.DataFrame(val_rows)
        df_val.to_csv(os.path.join(OUT_DIR, "shell_validity_map_solid186.csv"), index=False)
        df_il = pd.concat(interlam_dfs.values(), ignore_index=True)
        df_il.to_csv(os.path.join(OUT_DIR, "interlaminar_profiles_rim_mid_solid186.csv"), index=False)

        # ----------------------------------------------------------------------
        # PART B: STAGE-1 3D SOLID186 AUDIT (n=10 GAP + CUT-OUTS + POROSITY)
        # ----------------------------------------------------------------------
        print("\n=== PART B: STAGE-1 3D SOLID186 AUDIT (n=10 Gap, Cut-outs r/a=0.1/0.2, Porosity e=0.2) ===", flush=True)
        stage1_cases = [
            # (Label, cfg, bc, n, r_ratio, e_por, beta, lit_ndfp, lit_source)
            ("Anchor (111) SSSS n=0",         "111", "SSSS-M",  0.0, 0.0, 0.0, 0.0, 1.8245, "Nguyen 2015"),
            ("GapCheck (101) CCCC n=10",      "101", "CCCC",   10.0, 0.0, 0.0, 0.0, 1.7201, "Singh 2024 T3"),
            ("GapCheck (111) CCCC n=10",      "111", "CCCC",   10.0, 0.0, 0.0, 0.0, 2.0235, "Singh 2024 T3"),
            ("Cutout (111) SSSS n=1 r/a=0.1", "111", "SSSS-M",  1.0, 0.1, 0.0, 0.0, np.nan, "3D SOLID186 ref"),
            ("Cutout (111) SSSS n=1 r/a=0.2", "111", "SSSS-M",  1.0, 0.2, 0.0, 0.0, np.nan, "3D SOLID186 ref"),
            ("Porous-Even e=0.2 b=0 (111)",   "111", "SSSS-M",  1.0, 0.0, 0.2, 0.0, np.nan, "3D SOLID186 ref"),
            ("Porous-Uneven e=0.2 b=1 (111)", "111", "SSSS-M",  1.0, 0.0, 0.2, 1.0, np.nan, "3D SOLID186 ref"),
        ]
        s1_rows = []
        a1, h1 = 1.0, 0.1
        for lbl, cstr, bc, nv, rr, ep, bp, lit_v, lit_src in stage1_cases:
            layers = build_layers_stage1_sfgm(h1, cstr, nv, ep, bp, n_face=8)
            sh = solve_shell281_generic(mapdl, a1, a1, rr * a1, layers, bc=bc, n_div=20, static=False)
            s3, _ = solve_solid186_case(mapdl, a1, a1, rr * a1, layers, bc=bc, static=False)
            nd_sh = (2.0 * math.pi * sh["f1_Hz"]) * (a1 ** 2 / h1) * math.sqrt(RHO0_NDFP / E0_NDFP)
            nd_3d = (2.0 * math.pi * s3["f1_Hz"]) * (a1 ** 2 / h1) * math.sqrt(RHO0_NDFP / E0_NDFP)
            err_sh_3d = (nd_sh - nd_3d) / nd_3d * 100.0
            err_3d_lit = ((nd_3d - lit_v) / lit_v * 100.0) if not math.isnan(lit_v) else np.nan
            s1_rows.append({
                "Case": lbl, "Config": cstr, "BC": bc, "n": nv, "r_over_a": rr, "e_por": ep, "beta": bp,
                "NDFP_SHELL281": round(nd_sh, 4), "NDFP_SOLID186": round(nd_3d, 4),
                "SHELL_vs_3D_pct": round(err_sh_3d, 3), "Lit_NDFP": lit_v, "3D_vs_Lit_pct": round(err_3d_lit, 2) if not math.isnan(err_3d_lit) else np.nan,
                "Lit_Source": lit_src,
            })
            lit_txt = f" | Lit={lit_v:.4f} (3D vs Lit {err_3d_lit:+.2f}%)" if not math.isnan(lit_v) else ""
            print(f"  [{lbl:30s}] SHELL={nd_sh:.4f} vs 3D={nd_3d:.4f} ({err_sh_3d:+.3f}%){lit_txt}", flush=True)

        df_s1 = pd.DataFrame(s1_rows)
        df_s1.to_csv(os.path.join(OUT_DIR, "stage1_3d_solid186_audit.csv"), index=False)

        # ----------------------------------------------------------------------
        # PART C: 4-CORNER 3-MESH RICHARDSON EXTRAPOLATION & GCI (r = 1.5)
        # ----------------------------------------------------------------------
        print("\n=== PART C: 4-CORNER 3-MESH RICHARDSON EXTRAPOLATION & GCI (Model C, SSSS-M, divs=16/24/36) ===", flush=True)
        corners = [
            ("C1_SmallHole_Dr0p06", 0.100, 0.100, 0.005, 0.003),
            ("C2_LargeHole_Dr0p50", 0.100, 0.100, 0.005, 0.025),
            ("C3_ThickPlate_ah6p25",0.100, 0.100, 0.016, 0.010),
            ("C4_AspectRatio_2p0",  0.200, 0.100, 0.005, 0.010),
        ]
        gci_rows = []
        r_ref = 1.5
        for cname, ac, bc_m, hc, rc in corners:
            layers = build_layers_modelC(hc, cf=0.60, n_grad=2.0, n_core=20)
            res_d = {}
            for nd in (16, 24, 36):
                res_d[nd] = solve_shell281_generic(mapdl, ac, bc_m, rc, layers, bc="SSSS-M", load_n=1000.0, n_div=nd, static=True)
            row = {"Corner": cname, "a_mm": ac * 1e3, "b_mm": bc_m * 1e3, "h_mm": hc * 1e3, "D_mm": 2.0 * rc * 1e3,
                   "elems_16": res_d[16]["n_elems"], "elems_24": res_d[24]["n_elems"], "elems_36": res_d[36]["n_elems"]}
            parts = []
            for key, short in [("f1_Hz", "f1"), ("w_um", "w"), ("rim_eqv_MPa", "rim_eqv"), ("rim_s1_MPa", "rim_s1")]:
                f1v, f2v, f3v = res_d[16][key], res_d[24][key], res_d[36][key]
                e21, e32 = f2v - f1v, f3v - f2v
                if abs(e32) < 1e-12 or abs(e21) < 1e-12 or (e21 * e32 <= 0):
                    p_obs = 2.0
                    f_ext = f3v
                    gci23 = abs(e32 / max(abs(f3v), 1e-12)) * 100.0 * 1.25 / (r_ref ** 2 - 1.0)
                else:
                    p_obs = min(max(math.log(abs(e21 / e32)) / math.log(r_ref), 0.5), 6.0)
                    f_ext = f3v + e32 / (r_ref ** p_obs - 1.0)
                    gci23 = 1.25 * abs(e32 / max(abs(f3v), 1e-12)) / (r_ref ** p_obs - 1.0) * 100.0
                err24_ext = (f2v - f_ext) / max(abs(f_ext), 1e-12) * 100.0
                row[f"{short}_16"] = round(f1v, 4); row[f"{short}_24"] = round(f2v, 4); row[f"{short}_36"] = round(f3v, 4)
                row[f"{short}_RichExt"] = round(f_ext, 4); row[f"{short}_GCI23_pct"] = round(gci23, 4); row[f"{short}_F24_err_pct"] = round(err24_ext, 4)
                parts.append(f"{short}: F24={f2v:.2f} (err {err24_ext:+.3f}%, GCI={gci23:.3f}%)")
            gci_rows.append(row)
            print(f"  [{cname:21s}] " + " | ".join(parts), flush=True)

        df_gci = pd.DataFrame(gci_rows)
        df_gci.to_csv(os.path.join(OUT_DIR, "mesh_gci_4corners_modelC.csv"), index=False)

    finally:
        mapdl.exit()

    # --------------------------------------------------------------------------
    # FIGURE 37: 3D SOLID186 SHELL-VALIDITY MAP & INTERLAMINAR STRESS RELIEF
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8))

    for mod, mk, col in [("ModelA_Wax", "o-", "#d62728"), ("ModelB1_Wax", "s--", "#1f77b4"), ("ModelC_Cer", "^-", "#2ca02c")]:
        sub = df_val[df_val["Model"] == mod]
        for ec in sorted(sub["E_core_MPa"].unique()):
            s2 = sub[sub["E_core_MPa"] == ec].sort_values("a_over_h")
            lbl = f"{mod} (E_core={int(ec)} MPa)" if mod != "ModelC_Cer" else "Model C (Al/FGM/Al2O3)"
            ax1.plot(s2["a_over_h"], np.abs(s2["w_err_pct"]), mk, lw=1.8, ms=6,
                     alpha=0.95 if ec != 1000.0 else 0.65, label=lbl)
    ax1.axhline(2.0, color="k", ls=":", lw=1.3, label="2% Shell-Validity Threshold")
    ax1.set_xlabel(r"Span-to-Thickness Ratio $a/h$", fontsize=10)
    ax1.set_ylabel(r"SHELL281 vs. 3D SOLID186 Deflection Error $|e_w|$ (%)", fontsize=9.8)
    ax1.set_title("(a) Soft-Core vs. Ceramic-Core Shell-Validity Map", fontsize=10.4)
    ax1.grid(True, ls=":", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=7.6)

    for mod, col, ls, lbl in [
        ("ModelA_Wax", "#d62728", "-",  "Model A (Sharp Al/Wax Interface)"),
        ("ModelB1_Wax","#1f77b4", "--", "Model B1 (Graded Al/Wax Interface)"),
        ("ModelC_Cer", "#2ca02c", "-.", "Model C (Graded Al/Al2O3 Core)"),
    ]:
        if mod in interlam_dfs:
            p_m = interlam_dfs[mod]
            p_mid = p_m[p_m["station"] == "mid_0"].sort_values("z_norm")
            ax2.plot(np.abs(p_mid["tau_rz_MPa"]), p_mid["z_norm"], color=col, ls=ls, lw=2.0, label=lbl)
    ax2.axhline(0.6, color="gray", ls=":", lw=0.8)
    ax2.axhline(-0.6, color="gray", ls=":", lw=0.8)
    ax2.set_xlabel(r"Through-Thickness Interlaminar Shear $|\tau_{rz}|$ (MPa)", fontsize=10)
    ax2.set_ylabel(r"Normalized Thickness Coordinate $2z/h$", fontsize=10)
    ax2.set_title(r"(b) 3D SOLID186 Interlaminar Shear Profile ($a/h=10$, Mid-Span)", fontsize=10.4)
    ax2.grid(True, ls=":", alpha=0.5)
    ax2.legend(loc="lower right", fontsize=8.2)

    fig.suptitle("Phase U2 (ASME V&V 10): 3D SOLID186 Shell-Validity Boundary & Interlaminar Stress Audit", fontsize=11.0, y=0.99)
    plt.tight_layout()
    fig37 = os.path.join(FIG_DIR, "fig37_vv_shell_validity_and_interlaminar_stress.png")
    plt.savefig(fig37, dpi=300)
    plt.close(fig)

    print(f"\nCompleted Phase U2 in {(time.time() - t_start)/60.0:.1f} min.", flush=True)
    print(f"Saved CSVs   -> {OUT_DIR}", flush=True)
    print(f"Saved figure -> {fig37}", flush=True)
