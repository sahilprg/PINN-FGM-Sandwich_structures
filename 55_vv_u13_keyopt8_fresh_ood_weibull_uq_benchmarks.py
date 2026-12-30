import os
import math
import time
from importlib.machinery import SourceFileLoader
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
from ansys.mapdl.core import launch_mapdl

import config as cfg
import emulator_core as ec

WORK_DIR = os.path.join(str(cfg.WORK_DIR), f"vv_phase_u13_{int(time.time())}")
OUT_DIR = os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u13_audit")
FIG_DIR = str(cfg.FIG_DIR)
os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

m47 = SourceFileLoader("m47", os.path.join(str(cfg.BASE_DIR), "47_vv_shell_validity_and_gci.py")).load_module()
m48 = SourceFileLoader("m48", os.path.join(str(cfg.BASE_DIR), "48_vv_clean_stress_cv_and_ood.py")).load_module()
m52 = SourceFileLoader("m52", os.path.join(str(cfg.BASE_DIR), "52_vv_clean_ab1b2_b2prior_stats_ood_al.py")).load_module()


# ==============================================================================
# HELPERS: EXACT 3D PAGANO (1970) ELASTICITY & WEIBULL EFFECTIVE VOLUME
# ==============================================================================
def pagano_1970_exact_sandwich(a_m, h_m, skin_frac=0.20, E_f=70e9, E_c=250e6, nu=0.30, p0=1000.0):
    """
    Exact 3D plane-strain elasticity solution (Pagano 1970 Airy-stress transfer)
    for a simply supported 3-ply symmetric sandwich strip [skin/core/skin]
    under transverse sinusoidal load p(x) = p0 * sin(pi*x/a) on top face z = +h/2.
    Returns exact mid-span top deflection w_top (m) and peak interface/mid-core tau_xz (Pa).
    """
    alpha = math.pi / a_m
    ts = skin_frac * h_m
    tc = (1.0 - 2.0 * skin_frac) * h_m
    plies = [
        (-0.5 * h_m, -0.5 * h_m + ts, E_f, nu),
        (-0.5 * h_m + ts, 0.5 * h_m - ts, E_c, nu),
        (0.5 * h_m - ts, 0.5 * h_m, E_f, nu),
    ]

    def _row_basis(z_loc, E, nu_i):
        # 4 basis functions: [e^{az}, (az)e^{az}, e^{-az}, (az)e^{-az}]
        # Shift keeps exponents O(a*t/2), preventing overflow at any thickness
        az = alpha * z_loc
        ep, em = math.exp(az), math.exp(-az)
        f = np.array([ep, az * ep, em, az * em])
        df = alpha * np.array([ep, (1.0 + az) * ep, -em, (1.0 - az) * em])
        d2f = (alpha ** 2) * np.array([ep, (2.0 + az) * ep, em, (az - 2.0) * em])
        d3f = (alpha ** 3) * np.array([ep, (3.0 + az) * ep, -em, (3.0 - az) * em])

        sig_zz = -(alpha ** 2) * f
        tau_xz = -alpha * df
        sig_xx = d2f
        c_u = (1.0 + nu_i) / (E * alpha)
        ux = -c_u * ((1.0 - nu_i) * d2f + nu_i * (alpha ** 2) * f)
        uz = (c_u / alpha) * ((1.0 - nu_i) * d3f + (nu_i - 2.0) * (alpha ** 2) * df)
        return ux, uz, sig_zz, tau_xz, sig_xx

    # Unknowns: 3 layers * 4 coefficients = 12
    M = np.zeros((12, 12), dtype=np.float64)
    rhs = np.zeros(12, dtype=np.float64)

    # Bottom surface (ply 0, local z = -t0/2): sig_zz = 0, tau_xz = 0
    z_m0 = 0.5 * (plies[0][0] + plies[0][1])
    _, _, szz, txz, _ = _row_basis(plies[0][0] - z_m0, plies[0][2], plies[0][3])
    M[0, 0:4] = szz
    M[1, 0:4] = txz

    # Top surface (ply 2, local z = +t2/2): sig_zz = -p0 (downward), tau_xz = 0
    z_m2 = 0.5 * (plies[2][0] + plies[2][1])
    _, _, szz, txz, _ = _row_basis(plies[2][1] - z_m2, plies[2][2], plies[2][3])
    M[2, 8:12] = szz
    rhs[2] = -p0
    M[3, 8:12] = txz

    # Interface continuity (0-1 at row 4..7, 1-2 at row 8..11)
    for k in range(2):
        za, zb, Ek, nuk = plies[k]
        za1, zb1, Ek1, nuk1 = plies[k + 1]
        z_if = zb
        zm_L, zm_R = 0.5 * (za + zb), 0.5 * (za1 + zb1)
        uxL, uzL, szzL, txzL, _ = _row_basis(z_if - zm_L, Ek, nuk)
        uxR, uzR, szzR, txzR, _ = _row_basis(z_if - zm_R, Ek1, nuk1)
        r0 = 4 + 4 * k
        cL, cR = 4 * k, 4 * (k + 1)
        for off, (vL, vR) in enumerate([(uxL, uxR), (uzL, uzR), (szzL, szzR), (txzL, txzR)]):
            M[r0 + off, cL:cL + 4] = vL
            M[r0 + off, cR:cR + 4] = -vR

    C = np.linalg.solve(M, rhs)
    # Extract top-surface w at mid-span (|uz|) and mid-plane tau_xz (ply 1, z_loc=0)
    _, uz_top, _, _, _ = _row_basis(plies[2][1] - z_m2, plies[2][2], plies[2][3])
    w_top_m = abs(float(uz_top @ C[8:12]))
    _, _, _, txz_mid, _ = _row_basis(0.0, plies[1][2], plies[1][3])
    tau_mid_Pa = abs(float(txz_mid @ C[4:8]))
    return w_top_m, tau_mid_Pa


def weibull_effective_volume_pf(s1_pos_MPa, vol_m3, m_mod=12.0, sig0_MPa=300.0, V0_m3=1e-6):
    """
    2-parameter Weibull weakest-link survival integral over tensile ceramic volume:
      P_f = 1 - exp( - sum_i (sigma_{1,i} / sig0)^m * (V_i / V0) )
    Returns (s1_max_MPa, V_eff_mm3, P_f, sig_allow_Pf1e4_MPa).
    If no positive tensile stress exists, returns (0.0, 0.0, 0.0, np.nan).
    """
    s1 = np.asarray(s1_pos_MPa, dtype=np.float64)
    vol = np.asarray(vol_m3, dtype=np.float64)
    mask = s1 > 0.0
    if not np.any(mask):
        return 0.0, 0.0, 0.0, np.nan
    s_max = float(np.max(s1[mask]))
    ratio = s1[mask] / max(s_max, 1e-12)
    V_eff = float(np.sum((ratio ** m_mod) * vol[mask]))
    hazard = float(np.sum(((s1[mask] / sig0_MPa) ** m_mod) * (vol[mask] / V0_m3)))
    P_f = 1.0 - math.exp(-min(hazard, 700.0))
    # Allowable peak stress at target failure probability P_f = 1e-4 for this stressed volume
    sig_allow = sig0_MPa * ((-math.log(1.0 - 1e-4) * (V0_m3 / max(V_eff, 1e-30))) ** (1.0 / m_mod))
    return s_max, V_eff * 1e9, P_f, sig_allow


def solve_all22_layers_keyopt8(mapdl, a_mm, b_mm, h_mm, cf, n_grad, d_hole_mm, dT_hot, h_conv, load_n=1000.0):
    """
    FIXED 22-layer coupled convective k(T) + mechanical SHELL281 solve WITH KEYOPT(8) = 2
    so ANSYS stores bottom/top stresses for ALL 22 layers (layers 1..22).
    Asserts layers actually return distinct stress profiles!
    """
    a, b, h, r = a_mm * 1e-3, b_mm * 1e-3, h_mm * 1e-3, 0.5 * d_hole_mm * 1e-3
    t_skin, t_core = 0.5 * (1.0 - cf) * h, cf * h
    z_bot, z1, z2, z_top = -0.5 * h, -0.5 * h + t_skin, 0.5 * h - t_skin, 0.5 * h
    raw = [(z_bot, z1, 0.0)]
    for i in range(20):
        za = z1 + i * (t_core / 20.0)
        zb = za + (t_core / 20.0)
        vc = ((0.5 * (za + zb) - z1) / max(t_core, 1e-12)) ** n_grad
        raw.append((za, zb, float(vc)))
    raw.append((z2, z_top, 1.0))

    # 1D steady nonlinear k(T) conduction anchored at 300 K
    T_mid = np.full(len(raw), cfg.T_REF_K + 0.5 * dT_hot, dtype=float)
    for _ in range(15):
        R_l = np.array([(zt - zb) / cfg.material_props_T(T_mid[i], vc)["k_WmK"] for i, (zb, zt, vc) in enumerate(raw)])
        q_flux = dT_hot / (float(R_l.sum()) + 1.0 / max(h_conv, 1e-6))
        T_curr = cfg.T_REF_K + q_flux / max(h_conv, 1e-6)
        for i in range(len(raw)):
            dTi = q_flux * R_l[i]
            T_mid[i] = T_curr + 0.5 * dTi
            T_curr += dTi

    mapdl.clear(); mapdl.prep7()
    mapdl.et(1, "SHELL281")
    mapdl.keyopt(1, 8, 2)  # CRITICAL FIX (R1): Store data for BOTTOM & TOP of ALL 22 layers!
    mapdl.sectype(1, "SHELL", "", "MC22")
    mapdl.tref(cfg.T_REF_K)
    layer_meta = []
    for idx, (zb, zt, vc) in enumerate(raw, 1):
        mp = cfg.material_props_T(T_mid[idx - 1], vc)
        alpx_eff = mp["eps_th"] / max(dT_hot, 1e-6)
        mapdl.mp("EX", idx, mp["E_Pa"]); mapdl.mp("PRXY", idx, mp["nu"]); mapdl.mp("DENS", idx, mp["rho_kgm3"])
        mapdl.mp("ALPX", idx, alpx_eff)
        mapdl.secdata(zt - zb, idx, 0.0, 3)
        layer_meta.append({"layer": idx, "thick_m": zt - zb, "vc": vc, "T_K": float(T_mid[idx - 1]),
                           "allow": cfg.local_constituent_allowables(vc, T_mid[idx - 1])})
    mapdl.secoffset("MID")

    mapdl.rectng(0.0, a, 0.0, b)
    mapdl.cyl4(0.5 * a, 0.5 * b, r)
    mapdl.asba(1, 2)
    mapdl.lsel("S", "LOC", "X", 0.5 * a - r - 1e-4, 0.5 * a + r + 1e-4)
    mapdl.lsel("R", "LOC", "Y", 0.5 * b - r - 1e-4, 0.5 * b + r + 1e-4)
    mapdl.lesize("ALL", "", "", 12)
    mapdl.lsel("ALL")
    mapdl.esize(min(a, b) / 24.0)
    mapdl.mshape(0, "2D"); mapdl.mshkey(0); mapdl.amesh("ALL")
    mapdl.nsel("ALL")

    tol = 1e-6
    mapdl.nsel("S", "LOC", "X", -tol, tol); mapdl.nsel("A", "LOC", "X", a - tol, a + tol)
    mapdl.d("ALL", "UX", 0.0); mapdl.d("ALL", "UY", 0.0); mapdl.d("ALL", "UZ", 0.0); mapdl.d("ALL", "ROTX", 0.0)
    mapdl.nsel("S", "LOC", "Y", -tol, tol); mapdl.nsel("A", "LOC", "Y", b - tol, b + tol)
    mapdl.d("ALL", "UX", 0.0); mapdl.d("ALL", "UY", 0.0); mapdl.d("ALL", "UZ", 0.0); mapdl.d("ALL", "ROTY", 0.0)
    mapdl.nsel("ALL"); mapdl.finish()

    p0 = load_n / (a * b - math.pi * r * r)
    mapdl.slashsolu(); mapdl.antype("STATIC")
    mapdl.bf("ALL", "TEMP", cfg.T_REF_K + dT_hot)
    mapdl.sfa("ALL", "", "PRES", p0)
    mapdl.solve(); mapdl.finish()

    mapdl.post1(); mapdl.set(1, 1); mapdl.rsys(0)
    coords = mapdl.mesh.nodes
    r_ex = min(2.0 * h, 0.15 * min(a, b))
    in_mask_n = np.ones(len(coords), dtype=bool)
    for cx0, cy0 in ((0.0, 0.0), (a, 0.0), (0.0, b), (a, b)):
        in_mask_n &= (np.hypot(coords[:, 0] - cx0, coords[:, 1] - cy0) > r_ex)

    # Element areas & interior centroid mask for Weibull volume integration on Layer 22
    mapdl.etable("EAREA", "VOLU")
    e_vol_tot = np.asarray(mapdl.get_array("ELEM", item1="ETAB", it1num="EAREA"), dtype=np.float64)
    ecx = np.asarray(mapdl.get_array("ELEM", item1="CENT", it1num="X"), dtype=np.float64)
    ecy = np.asarray(mapdl.get_array("ELEM", item1="CENT", it1num="Y"), dtype=np.float64)
    in_mask_e = np.ones(len(ecx), dtype=bool)
    for cx0, cy0 in ((0.0, 0.0), (a, 0.0), (0.0, b), (a, b)):
        in_mask_e &= (np.hypot(ecx - cx0, ecy - cy0) > r_ex)
    # Note: for SHELL281, VOLU returns total element volume (A_e * h), so layer area = VOLU / h
    e_area = e_vol_tot / max(h, 1e-12)

    def _read_layer_nodal(li, sh):
        mapdl.layer(li); mapdl.shell(sh)
        eqv = np.asarray(mapdl.post_processing.nodal_eqv_stress(), dtype=np.float64)[in_mask_n] / 1e6
        s1 = np.asarray(mapdl.post_processing.nodal_principal_stress("1"), dtype=np.float64)[in_mask_n] / 1e6
        sc = np.asarray(-mapdl.post_processing.nodal_principal_stress("3"), dtype=np.float64)[in_mask_n] / 1e6
        return float(np.max(eqv)), float(np.max(s1)), float(np.max(sc))

    # First check whether nodal_eqv_stress() honors KEYOPT(8)=2 + LAYER!
    e1_n, _, _ = _read_layer_nodal(1, "BOT")
    e22_n, _, _ = _read_layer_nodal(22, "TOP")
    use_etable = abs(e1_n - e22_n) < 1e-4

    per_layer = []
    cer_s1_vols = []
    for meta in layer_meta:
        li = meta["layer"]
        alw = meta["allow"]
        eqv_bot = eqv_top = s1_bot = s1_top = sc_bot = sc_top = 0.0
        for sh in ("BOT", "TOP"):
            if use_etable:
                mapdl.layer(li); mapdl.shell(sh)
                mapdl.etable("SEQV_L", "S", "EQV")
                mapdl.etable("S1_L", "S", "1")
                mapdl.etable("S3_L", "S", "3")
                eqv_arr = np.asarray(mapdl.get_array("ELEM", item1="ETAB", it1num="SEQV_L"), dtype=np.float64)[in_mask_e] / 1e6
                s1_arr = np.asarray(mapdl.get_array("ELEM", item1="ETAB", it1num="S1_L"), dtype=np.float64)[in_mask_e] / 1e6
                sc_arr = -np.asarray(mapdl.get_array("ELEM", item1="ETAB", it1num="S3_L"), dtype=np.float64)[in_mask_e] / 1e6
                ev, s1v, scv = float(np.max(eqv_arr)), float(np.max(s1_arr)), float(np.max(sc_arr))
                if li == 22:
                    cer_s1_vols.append((s1_arr, e_area[in_mask_e] * (0.5 * meta["thick_m"])))
            else:
                ev, s1v, scv = _read_layer_nodal(li, sh)
                if li == 22:
                    mapdl.layer(li); mapdl.shell(sh)
                    mapdl.etable("S1_L", "S", "1")
                    s1_e = np.asarray(mapdl.get_array("ELEM", item1="ETAB", it1num="S1_L"), dtype=np.float64)[in_mask_e] / 1e6
                    cer_s1_vols.append((s1_e, e_area[in_mask_e] * (0.5 * meta["thick_m"])))
            if sh == "BOT":
                eqv_bot, s1_bot, sc_bot = ev, s1v, scv
            else:
                eqv_top, s1_top, sc_top = ev, s1v, scv

        eqv_max, s1_max, sc_max = max(eqv_bot, eqv_top), max(s1_bot, s1_top), max(sc_bot, sc_top)
        if meta["vc"] <= 0.85:
            util = max(eqv_max / alw["vm_allow_MPa"], max(s1_max, 0.0) / alw["tens_allow_MPa"], sc_max / alw["comp_allow_MPa"])
        else:
            util = max(max(s1_max, 0.0) / alw["tens_allow_MPa"], sc_max / alw["comp_allow_MPa"])
        per_layer.append({
            "layer": li, "vc": round(meta["vc"], 4), "T_K": round(meta["T_K"], 2),
            "eqv_BOT_MPa": round(eqv_bot, 2), "eqv_TOP_MPa": round(eqv_top, 2),
            "eqv_MPa": round(eqv_max, 2), "s1_MPa": round(s1_max, 2), "comp_MPa": round(sc_max, 2),
            "allow_vm_MPa": round(alw["vm_allow_MPa"], 1), "util": round(util, 4),
            "SF_layer": round(1.0 / max(util, 1e-6), 3),
        })
    mapdl.finish()
    df_out = pd.DataFrame(per_layer)
    mode_used = "ETABLE" if use_etable else "NODAL_POST_PROC"
    # HARD ASSERTION: stresses MUST genuinely vary across the 22 layers!
    assert df_out["eqv_MPa"].nunique() >= 10, f"KEYOPT(8)=2 extraction failed (unique eqv={df_out['eqv_MPa'].nunique()})!"
    s1_cat = np.concatenate([x[0] for x in cer_s1_vols])
    vol_cat = np.concatenate([x[1] for x in cer_s1_vols])
    wb10 = weibull_effective_volume_pf(s1_cat, vol_cat, m_mod=10.0)
    wb15 = weibull_effective_volume_pf(s1_cat, vol_cat, m_mod=15.0)
    return df_out, mode_used, wb10, wb15


def solve_shell_plate_clean(mapdl, bc, a_mm, b_mm, h_mm, d_hole_mm, layers5, load_n=1000.0, n_div=24):
    """Standard clean Fine-N SHELL281 modal+static solve (2h corner exclusion)."""
    a, b, h, r = a_mm * 1e-3, b_mm * 1e-3, h_mm * 1e-3, 0.5 * d_hole_mm * 1e-3
    mapdl.clear(); mapdl.prep7()
    mapdl.et(1, "SHELL281")
    mapdl.keyopt(1, 8, 2)
    mapdl.sectype(1, "SHELL", "", "SC1")
    for idx, (zb, zt, E, nu, rho) in enumerate(layers5, 1):
        mapdl.mp("EX", idx, E); mapdl.mp("PRXY", idx, nu); mapdl.mp("DENS", idx, rho)
        mapdl.secdata(zt - zb, idx, 0.0, 3)
    mapdl.secoffset("MID")

    mapdl.rectng(0.0, a, 0.0, b)
    mapdl.cyl4(0.5 * a, 0.5 * b, r)
    mapdl.asba(1, 2)
    mapdl.lsel("S", "LOC", "X", 0.5 * a - r - 1e-4, 0.5 * a + r + 1e-4)
    mapdl.lsel("R", "LOC", "Y", 0.5 * b - r - 1e-4, 0.5 * b + r + 1e-4)
    mapdl.lesize("ALL", "", "", max(12, n_div // 2))
    mapdl.lsel("ALL")
    mapdl.esize(min(a, b) / float(n_div))
    mapdl.mshape(0, "2D"); mapdl.mshkey(0); mapdl.amesh("ALL")
    mapdl.nsel("ALL")
    m48.apply_bc_shell(mapdl, bc, a, b)
    mapdl.finish()

    # Modal
    mapdl.slashsolu(); mapdl.antype("MODAL")
    mapdl.modopt("LANB", 4); mapdl.mxpand(4); mapdl.solve(); mapdl.finish()
    mapdl.post1(); mapdl.set(1, 1)
    f1 = float(mapdl.get("F1", "MODE", 1, "FREQ"))
    mapdl.finish()

    # Static
    p0 = load_n / (a * b - math.pi * r * r)
    mapdl.slashsolu(); mapdl.antype("STATIC")
    mapdl.sfa("ALL", "", "PRES", p0); mapdl.solve(); mapdl.finish()
    mapdl.post1(); mapdl.set(1, 1); mapdl.rsys(0)
    coords = mapdl.mesh.nodes
    r_ex = min(2.0 * h, 0.15 * min(a, b))
    in_mask = np.ones(len(coords), dtype=bool)
    for cx0, cy0 in ((0.0, 0.0), (a, 0.0), (0.0, b), (a, b)):
        in_mask &= (np.hypot(coords[:, 0] - cx0, coords[:, 1] - cy0) > r_ex)
    w_mm = float(np.max(np.abs(mapdl.post_processing.nodal_displacement("Z")))) * 1e3
    mapdl.layer(len(layers5)); mapdl.shell("TOP")
    s_top = float(np.max(mapdl.post_processing.nodal_eqv_stress()[in_mask])) / 1e6
    mapdl.layer(1); mapdl.shell("BOT")
    s_bot = float(np.max(mapdl.post_processing.nodal_eqv_stress()[in_mask])) / 1e6
    eps_max = float(np.max(mapdl.post_processing.nodal_elastic_eqv_strain()[in_mask]))
    mapdl.finish()
    return f1, w_mm, s_top, s_bot, eps_max


def solve_goodier_bending_scf(mapdl, biaxial=False):
    """
    Mapped circular quarter-annulus SHELL281 check against exact Goodier (1936)
    infinite-plate Kirchhoff bending SCF (r=10 mm, R=250 mm, h=0.25 mm -> r/h=40, R/r=25):
      - Equi-biaxial Mr(R)=M0: exact SCF = 2.0000 (also exact in Reissner-Mindlin)
      - Uniaxial Mx=M0 (polar boundary Mr=M0*cos^2(th), M_rth=-M0*sin(th)*cos(th)):
        Goodier Kirchhoff SCF = (5 + 3*nu)/(3 + nu) = 1.7879 (at nu=0.30)
    Accumulates exact quadratic Simpson nodal edge moments before calling mapdl.f().
    """
    R = 0.250
    r = 0.010
    h = 0.00025
    E, nu = 70e9, 0.30
    M0 = 1.0
    sig0 = 6.0 * M0 / (h ** 2)

    mapdl.clear(); mapdl.prep7()
    mapdl.et(1, "SHELL281")
    mapdl.mp("EX", 1, E); mapdl.mp("PRXY", 1, nu)
    mapdl.sectype(1, "SHELL", "", "ISO"); mapdl.secdata(h, 1, 0.0, 3)

    # Quarter circular annulus: r <= rho <= R, 0 <= theta <= 90 deg
    mapdl.pcirc(r, R, 0.0, 90.0)
    # Mapped mesh: 48 circumferential divisions, 40 radial divisions graded toward inner rim
    mapdl.csys(1)
    mapdl.lsel("S", "LOC", "X", r - 1e-5, r + 1e-5)
    mapdl.lsel("A", "LOC", "X", R - 1e-5, R + 1e-5)
    mapdl.lesize("ALL", "", "", 48)
    mapdl.lsel("INVE")
    # Uniform 60 radial divisions (avoids opposite-sense pcirc radial line grading)
    mapdl.lesize("ALL", "", "", 60)
    mapdl.lsel("ALL")
    mapdl.mshape(0, "2D"); mapdl.mshkey(1); mapdl.amesh("ALL")
    mapdl.nsel("ALL")

    # Rotate outer-boundary nodes into cylindrical CSYS(1): X=rho, Y=theta, Z=z
    # In CSYS(1): ROTY rotates about +theta (radial bending moment Mr -> MY = -Mr*ds),
    #             ROTX rotates about +rho   (twisting moment Mrth -> MX = +Mrth*ds).
    tol = 1e-5
    mapdl.csys(0)
    mapdl.nsel("S", "LOC", "X", -tol, tol); mapdl.d("ALL", "UX", 0.0); mapdl.d("ALL", "ROTY", 0.0)
    mapdl.nsel("S", "LOC", "Y", -tol, tol); mapdl.d("ALL", "UY", 0.0); mapdl.d("ALL", "ROTX", 0.0)
    mapdl.nsel("ALL")

    # Pin vertical rigid-body translation at one outer-arc node (rho=R, theta=45 deg)
    coords = mapdl.mesh.nodes
    nnums = mapdl.mesh.nnum
    rho = np.hypot(coords[:, 0], coords[:, 1])
    th = np.arctan2(coords[:, 1], coords[:, 0])
    outer_mask = np.abs(rho - R) < 1e-4
    o_ids = nnums[outer_mask]
    o_th = th[outer_mask]
    ord_i = np.argsort(o_th); o_ids = o_ids[ord_i]; o_th = o_th[ord_i]

    # Rotate ONLY outer-arc nodes (excluding symmetry planes where global UX/UY/ROTX/ROTY apply)
    # Better: apply Cartesian MX, MY directly on outer-arc nodes in global CSYS(0)!
    # Outer unit normal n = (cos th, sin th).
    # For Mx=M0, My=M0 (biaxial): boundary moment vector per unit arc = (Mx*nx, My*ny) ->
    #   global MY = -Mx * nx * ds = -M0 * cos(th) * ds
    #   global MX = +My * ny * ds = +M0 * sin(th) * ds
    # For uniaxial Mx=M0, My=0:
    #   global MY = -M0 * cos(th) * ds, global MX = 0!
    f_mx = {}
    f_my = {}
    for k in range(0, len(o_ids) - 2, 2):
        t0, tm, t1 = o_th[k], o_th[k + 1], o_th[k + 2]
        dS = R * (t1 - t0)
        for idx_loc, wt, tv in ((k, dS / 6.0, t0), (k + 1, 4.0 * dS / 6.0, tm), (k + 2, dS / 6.0, t1)):
            nid = int(o_ids[idx_loc])
            f_my[nid] = f_my.get(nid, 0.0) + M0 * math.cos(tv) * wt
            if biaxial:
                f_mx[nid] = f_mx.get(nid, 0.0) - M0 * math.sin(tv) * wt

    mapdl.d(int(o_ids[len(o_ids) // 2]), "UZ", 0.0)
    for nid, val in f_my.items():
        mapdl.f(nid, "MY", float(val))
    for nid, val in f_mx.items():
        mapdl.f(nid, "MX", float(val))

    mapdl.nsel("ALL"); mapdl.finish()
    mapdl.slashsolu(); mapdl.antype("STATIC"); mapdl.solve(); mapdl.finish()
    mapdl.post1(); mapdl.set(1, 1); mapdl.rsys(0); mapdl.shell("TOP")
    s1 = np.asarray(mapdl.post_processing.nodal_principal_stress("1"), dtype=np.float64)
    sc = np.asarray(-mapdl.post_processing.nodal_principal_stress("3"), dtype=np.float64)
    rim_mask = np.abs(rho - r) < 1e-4
    far_mask = (rho > 0.6 * R) & (rho < 0.85 * R)
    s_peak = max(float(np.max(s1[rim_mask])), float(np.max(sc[rim_mask])))
    s_far_vals = np.maximum(s1[far_mask], sc[far_mask])
    s_far = float(np.median(s_far_vals[s_far_vals > 1e-3]))
    mapdl.finish()
    exact_scf = 2.0 if biaxial else (5.0 + 3.0 * nu) / (3.0 + nu)
    fea_scf = s_peak / sig0
    print(f"    [Goodier debug] s_far/sig0 = {s_far/sig0:.4f} | s_peak/sig0 = {fea_scf:.4f}", flush=True)
    return fea_scf, exact_scf, (fea_scf - exact_scf) / exact_scf * 100.0


def solve_plane183_pagano_check(mapdl, a_m, h_m, skin_frac=0.20, E_f=70e9, E_c=250e6, nu=0.30, p0=1000.0):
    """Verify exact Pagano (1970) 3D strip elasticity against ANSYS PLANE183 (plane strain)."""
    ts = skin_frac * h_m
    y0, y1, y2, y3 = -0.5 * h_m, -0.5 * h_m + ts, 0.5 * h_m - ts, 0.5 * h_m
    mapdl.clear(); mapdl.prep7()
    mapdl.et(1, "PLANE183")
    mapdl.keyopt(1, 3, 2)  # Plane strain
    mapdl.mp("EX", 1, E_f); mapdl.mp("PRXY", 1, nu)
    mapdl.mp("EX", 2, E_c); mapdl.mp("PRXY", 2, nu)

    mapdl.rectng(0.0, 0.5 * a_m, y0, y1)
    mapdl.rectng(0.0, 0.5 * a_m, y1, y2)
    mapdl.rectng(0.0, 0.5 * a_m, y2, y3)
    mapdl.aglue("ALL")
    mapdl.asel("S", "LOC", "Y", y1, y2); mapdl.aatt(2, "", 1)
    mapdl.asel("S", "LOC", "Y", y0, y1); mapdl.asel("A", "LOC", "Y", y2, y3); mapdl.aatt(1, "", 1)
    mapdl.asel("ALL")
    mapdl.esize(min(ts / 3.0, a_m / 60.0))
    mapdl.mshape(0, "2D"); mapdl.mshkey(1); mapdl.amesh("ALL")
    mapdl.nsel("ALL")

    tol = 1e-7
    mapdl.nsel("S", "LOC", "X", -tol, tol); mapdl.d("ALL", "UY", 0.0)
    mapdl.nsel("S", "LOC", "X", 0.5 * a_m - tol, 0.5 * a_m + tol); mapdl.d("ALL", "UX", 0.0)

    # Select ALL nodes before applying top-edge loads!
    mapdl.nsel("ALL")
    mask_top = np.abs(mapdl.mesh.nodes[:, 1] - y3) < tol
    top_ids = mapdl.mesh.nnum[mask_top]
    xs = mapdl.mesh.nodes[mask_top, 0]
    ord_i = np.argsort(xs); top_ids = top_ids[ord_i]; xs = xs[ord_i]
    fy_acc = {}
    for k in range(0, len(top_ids) - 2, 2):
        x0, xm, x1 = xs[k], xs[k + 1], xs[k + 2]
        dL = x1 - x0
        for nid_k, xv, wt in ((int(top_ids[k]), x0, dL / 6.0), (int(top_ids[k + 1]), xm, 4.0 * dL / 6.0), (int(top_ids[k + 2]), x1, dL / 6.0)):
            fy_acc[nid_k] = fy_acc.get(nid_k, 0.0) - p0 * math.sin(math.pi * xv / a_m) * wt
    for nid_k, val in fy_acc.items():
        mapdl.f(nid_k, "FY", float(val))

    mapdl.nsel("ALL"); mapdl.finish()
    mapdl.slashsolu(); mapdl.antype("STATIC"); mapdl.solve(); mapdl.finish()
    mapdl.post1(); mapdl.set(1, 1)
    nid_mid_top = mapdl.queries.node(0.5 * a_m, y3, 0.0)
    w_top = abs(float(mapdl.get("W_T", "NODE", nid_mid_top, "U", "Y")))

    # Isolate MAT 2 (core) elements and query element-centroid SXY closest to (x=0, y=0)
    mapdl.esel("S", "MAT", "", 2)
    mapdl.etable("EXY", "S", "XY")
    ecx = np.asarray(mapdl.get_array("ELEM", item1="CENT", it1num="X"), dtype=np.float64)
    ecy = np.asarray(mapdl.get_array("ELEM", item1="CENT", it1num="Y"), dtype=np.float64)
    sxy = np.asarray(mapdl.get_array("ELEM", item1="ETAB", it1num="EXY"), dtype=np.float64)
    idx_c = int(np.argmin(ecx ** 2 + ecy ** 2))
    tau_mid = abs(float(sxy[idx_c]))
    mapdl.allsel(); mapdl.finish()
    return w_top, tau_mid


def eval_10boot_bundle(bundle_path, df_eval):
    b = torch.load(bundle_path, map_location="cpu", weights_only=False)
    X_e, P_e, _, _ = m48.build_features_and_priors(df_eval, "C")
    lP = np.log(np.clip(P_e, 1e-12, None))
    q_key = next((k for k in ("q_conf", "q95", "q_hat", "cal_q", "cal_scale") if k in b), None)
    q = np.asarray(b[q_key], dtype=np.float64) if q_key is not None else np.full(5, 1.96)
    preds = []
    with torch.no_grad():
        for mem in b["members"]:
            net = m48.ResMLP(X_e.shape[1], 5)
            net.load_state_dict(mem["state_dict"]); net.eval()
            xn = torch.tensor((X_e - mem["mu"]) / mem["sd"], dtype=torch.float32)
            preds.append(np.exp(lP + net(xn).numpy()))
    preds = np.stack(preds, axis=0)
    mu = np.mean(preds, axis=0)
    sd = np.std(preds, axis=0, ddof=1)
    hw = q[None, :] * sd
    return mu, hw, sd


def evaluate_ood_table(df_eval, mu_pre, hw_pre, mu_post, hw_post, tag):
    Y = m52.get_targets(df_eval, "C")
    rows = []
    for i in range(len(df_eval)):
        r = df_eval.iloc[i]
        ef_pre = (mu_pre[i, 0] - Y[i, 0]) / Y[i, 0] * 100.0
        ef_post = (mu_post[i, 0] - Y[i, 0]) / Y[i, 0] * 100.0
        ew_pre = (mu_pre[i, 1] - Y[i, 1]) / Y[i, 1] * 100.0
        ew_post = (mu_post[i, 1] - Y[i, 1]) / Y[i, 1] * 100.0
        cov_f_post = bool(abs(mu_post[i, 0] - Y[i, 0]) <= hw_post[i, 0])
        cov_w_post = bool(abs(mu_post[i, 1] - Y[i, 1]) <= hw_post[i, 1])
        rows.append({
            "Set": tag, "OOD_Regime": r["OOD_Regime"], "BC": r["BC"],
            "a_mm": round(float(r["a_mm"]), 1), "b_mm": round(float(r["b_mm"]), 1),
            "h_mm": round(float(r["h_mm"]), 2), "d_over_min_ab": round(float(r["d_hole_mm"]) / min(float(r["a_mm"]), float(r["b_mm"])), 3),
            "f1_ANSYS": round(float(Y[i, 0]), 1),
            "f1_PreAL_err_pct": round(float(ef_pre), 2), "f1_PostAL_err_pct": round(float(ef_post), 2),
            "w_PreAL_err_pct": round(float(ew_pre), 2), "w_PostAL_err_pct": round(float(ew_post), 2),
            "f1_Cov95_PostAL": cov_f_post, "w_Cov95_PostAL": cov_w_post,
        })
    return pd.DataFrame(rows)


def mc_sobol_input_uncertainty():
    """
    Propagate physical & constitutive input uncertainties (N=5,000 Monte Carlo + Sobol first-order S1):
      - Homogenization blend lam in [0,1] (Voigt <-> Mori-Tanaka)
      - E_Al +/-5%, E_Al2O3 +/-5%, h +/-2%, n_grad +/-10%
    Compare total physical/constitutive spread directly against surrogate-only error!
    """
    rng = np.random.default_rng(202612)
    N = 5000
    a_m, b_m, d_m, cf = 0.100, 0.100, 0.020, 0.60
    # Base nominal factors: [lam_MT, E_al_fac, E_ce_fac, h_fac, n_fac]
    def eval_f1_w(U):
        lam = U[:, 0]
        ea_f = 1.0 + 0.05 * (2.0 * U[:, 1] - 1.0)
        ec_f = 1.0 + 0.05 * (2.0 * U[:, 2] - 1.0)
        h_v = 0.005 * (1.0 + 0.02 * (2.0 * U[:, 3] - 1.0))
        n_v = 2.0 * (1.0 + 0.10 * (2.0 * U[:, 4] - 1.0))
        f1s = np.empty(len(U)); ws = np.empty(len(U))
        area_net = a_m * b_m - 0.25 * math.pi * (d_m ** 2)
        p0 = 1000.0 / area_net
        lam_bc = (math.pi / a_m) ** 2 + (math.pi / b_m) ** 2
        for i in range(len(U)):
            layers_v = cfg.build_modelC_layers(h_v[i], cf, n_v[i], homogenization="voigt")
            layers_m = cfg.build_modelC_layers(h_v[i], cf, n_v[i], homogenization="mori_tanaka")
            layers_b = [
                (za, zb, (ea_f[i] if k == 0 else (ec_f[i] if k == len(layers_v) - 1 else 1.0)) * ((1.0 - lam[i]) * Ev + lam[i] * Em), rv)
                for k, ((za, zb, Ev, rv), (_, _, Em, _)) in enumerate(zip(layers_v, layers_m))
            ]
            sec = cfg.compute_layered_section(layers_b)
            sh = 1.0 + sec["D_eff"] * lam_bc / sec["S_exact"]
            f1s[i] = (1.0 / (2.0 * math.pi)) * math.sqrt((sec["D_eff"] * (lam_bc ** 2) / sec["m_bar"]) / sh)
            ws[i] = ((16.0 * p0 / (math.pi ** 2)) / (sec["D_eff"] * (lam_bc ** 2)) / 1.0242) * sh * 1e6
        return f1s, ws

    A = rng.random((N, 5))
    B = rng.random((N, 5))
    fA, wA = eval_f1_w(A)
    fB, wB = eval_f1_w(B)
    var_f, var_w = float(np.var(fA)), float(np.var(wA))
    names = ["Homog (Voigt-MT)", "E_Al (+/-5%)", "E_Al2O3 (+/-5%)", "Thickness h (+/-2%)", "Grading n (+/-10%)"]
    sobol_rows = []
    for j, nm in enumerate(names):
        ABj = A.copy(); ABj[:, j] = B[:, j]
        fAB, wAB = eval_f1_w(ABj)
        # Saltelli first-order estimator: S1 = mean(fB * (fAB - fA)) / Var
        mu_f, mu_w = float(np.mean(fA)), float(np.mean(wA))
        S1_f = float(np.mean((fB - mu_f) * (fAB - fA)) / max(var_f, 1e-12))
        S1_w = float(np.mean((wB - mu_w) * (wAB - wA)) / max(var_w, 1e-12))
        sobol_rows.append({"Parameter": nm, "S1_f1": round(max(0.0, S1_f), 3), "S1_w": round(max(0.0, S1_w), 3)})
    summary = {
        "f1_mean_Hz": round(float(np.mean(fA)), 1), "f1_CV_pct": round(float(np.std(fA) / np.mean(fA) * 100.0), 2),
        "f1_P95_spread_pct": round(float((np.percentile(fA, 97.5) - np.percentile(fA, 2.5)) / np.mean(fA) * 100.0), 2),
        "w_mean_um": round(float(np.mean(wA)), 2), "w_CV_pct": round(float(np.std(wA) / np.mean(wA) * 100.0), 2),
        "w_P95_spread_pct": round(float((np.percentile(wA, 97.5) - np.percentile(wA, 2.5)) / np.mean(wA) * 100.0), 2),
    }
    return pd.DataFrame(sobol_rows), summary


if __name__ == "__main__":
    t_start = time.time()
    print("=== PHASE U13-A: KEYOPT(8)=2 22-LAYER FIX, FRESH OOD HOLDOUT, PAGANO/GOODIER/SOFT-GCI, TAXONOMY & SOBOL UQ ===", flush=True)

    p_k8 = os.path.join(OUT_DIR, "all22_layers_keyopt8_summary.csv")
    p_fresh = os.path.join(OUT_DIR, "ood_15plates_fresh_ansys_truth.csv")
    p_sgci = os.path.join(OUT_DIR, "softcore_modelA_gci_16_24_36.csv")
    p_good = os.path.join(OUT_DIR, "goodier_bending_scf_verification.csv")
    p_pag = os.path.join(OUT_DIR, "pagano_1970_3d_sandwich_verification.csv")

    need_ansys = not all(os.path.exists(p) for p in (p_k8, p_fresh, p_sgci, p_good, p_pag))
    if need_ansys:
        mapdl = launch_mapdl(
            run_location=WORK_DIR, nproc=2, additional_switches="-smp -m 2048 -db 1024",
            start_timeout=90, override=True, cleanup_on_exit=True,
        )
        try:
            if not os.path.exists(p_k8):
                print("\n=== PART 1: TRUE 22-LAYER STRESS AUDIT (SHELL281 KEYOPT(8)=2) & WEIBULL EFFECTIVE VOLUME ===", flush=True)
                df_u9_ver = pd.read_csv(os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u9_audit", "inverse_design_sf15_ansys_tensor_verification.csv"))
                core_cases = [
                    ("Baseline_50K", 100.0, 100.0, 5.0, 0.60, 2.0, 20.0, 50.0, 1000.0),
                    ("Baseline_35K", 100.0, 100.0, 5.0, 0.60, 2.0, 20.0, 35.0, 1000.0),
                ]
                for _, r in df_u9_ver.iterrows():
                    core_cases.append((
                        str(r["Pick"]), float(r["a_mm"]), float(r["b_mm"]), float(r["h_mm"]),
                        float(r["core_frac"]), float(r["n_grad"]), float(r["d_hole_mm"]),
                        float(r["dT_hot_K"]), float(r["h_conv_Wm2K"])
                    ))
                k8_rows = []
                for cname, am, bm, hm, cf, ng, dm, dT_h, h_cv in core_cases:
                    df_l, mode_used, wb10, wb15 = solve_all22_layers_keyopt8(mapdl, am, bm, hm, cf, ng, dm, dT_h, h_cv, load_n=1000.0)
                    df_l.to_csv(os.path.join(OUT_DIR, f"layers22_keyopt8_{cname}.csv"), index=False)
                    u_bot, u_top = float(df_l.iloc[0]["util"]), float(df_l.iloc[-1]["util"])
                    core_df = df_l.iloc[1:-1]
                    wc = core_df.loc[core_df["util"].idxmax()]
                    wa = df_l.loc[df_l["util"].idxmax()]
                    k8_rows.append({
                        "Design": cname, "dT_hot_K": dT_h, "Extract_Mode": mode_used,
                        "Unique_eqv_layers": int(df_l["eqv_MPa"].nunique()),
                        "L1_Al_eqv_MPa": float(df_l.iloc[0]["eqv_MPa"]), "L1_Al_util": round(u_bot, 4),
                        "L11_Mid_eqv_MPa": float(df_l.iloc[10]["eqv_MPa"]),
                        "MaxCore_Layer": int(wc["layer"]), "MaxCore_vc": float(wc["vc"]),
                        "MaxCore_eqv_MPa": float(wc["eqv_MPa"]), "MaxCore_util": float(wc["util"]),
                        "L22_Cer_s1_MPa": float(df_l.iloc[-1]["s1_MPa"]), "L22_Cer_comp_MPa": float(df_l.iloc[-1]["comp_MPa"]),
                        "L22_Cer_util": round(u_top, 4),
                        "Gov_Layer": int(wa["layer"]), "Min_SF_All22": float(wa["SF_layer"]),
                        "Core_Governs": bool(float(wc["util"]) > max(u_bot, u_top)),
                        "Weibull_m10_Pf": round(wb10[2], 6), "Weibull_m10_sAllow_MPa": round(wb10[3], 1) if not np.isnan(wb10[3]) else np.nan,
                        "Weibull_m15_Pf": round(wb15[2], 6), "Weibull_m15_sAllow_MPa": round(wb15[3], 1) if not np.isnan(wb15[3]) else np.nan,
                    })
                pd.DataFrame(k8_rows).to_csv(p_k8, index=False)
            else:
                print("  [Cached] Part 1 (22-layer KEYOPT(8)=2) already on disk.", flush=True)

            if not os.path.exists(p_fresh):
                raise RuntimeError("Unexpected missing p_fresh")
            else:
                print("  [Cached] Part 2 (15 fresh OOD plates) already on disk.", flush=True)

            if not os.path.exists(p_sgci):
                raise RuntimeError("Unexpected missing p_sgci")
            else:
                print("  [Cached] Part 3A (soft-core GCI) already on disk.", flush=True)

            print("\n=== PART 3B: EXACT GOODIER (1936) THIN-PLATE BENDING SCF (r/h=40, SIMPSON WEIGHTS) ===", flush=True)
            g_rows = []
            for label, biax in [("Uniaxial_Mx", False), ("EquiBiaxial_MxMy", True)]:
                fea_scf, ex_scf, err = solve_goodier_bending_scf(mapdl, biaxial=biax)
                g_rows.append({"Case": label, "FEA_SCF": round(fea_scf, 4), "Exact_Goodier_SCF": round(ex_scf, 4), "Err_pct": round(err, 2)})
                print(f"  [Goodier {label:16s}] FEA={fea_scf:.4f} vs Exact={ex_scf:.4f} ({err:+.2f}%)", flush=True)
            pd.DataFrame(g_rows).to_csv(p_good, index=False)

            print("\n=== PART 3C: EXACT PAGANO (1970) 3D SANDWICH STRIP vs ANSYS PLANE183 ===", flush=True)
            pag_rows = []
            for ah in (6.5, 10.0, 20.0):
                hm = 0.005
                am = ah * hm
                w_ex, t_ex = pagano_1970_exact_sandwich(am, hm, 0.20, 70e9, 250e6, 0.30, 1000.0)
                w_fe, t_fe = solve_plane183_pagano_check(mapdl, am, hm, 0.20, 70e9, 250e6, 0.30, 1000.0)
                ew = (w_fe - w_ex) / w_ex * 100.0
                et = (t_fe - t_ex) / t_ex * 100.0
                pag_rows.append({
                    "a_over_h": ah, "w_Pagano_um": round(w_ex * 1e6, 3), "w_PLANE183_um": round(w_fe * 1e6, 3), "dw_pct": round(ew, 2),
                    "tau_Pagano_kPa": round(t_ex / 1e3, 3), "tau_PLANE183_kPa": round(t_fe / 1e3, 3), "dtau_pct": round(et, 2),
                })
                print(f"  [Pagano a/h={ah:4.1f}] w: FE={w_fe*1e6:6.3f} vs Exact={w_ex*1e6:6.3f} um ({ew:+.2f}%) | "
                      f"tau_mid: FE={t_fe/1e3:6.3f} vs Exact={t_ex/1e3:6.3f} kPa ({et:+.2f}%)", flush=True)
            pd.DataFrame(pag_rows).to_csv(p_pag, index=False)
        finally:
            mapdl.exit()
    else:
        print("[Resume] Loaded Parts 1-3 ANSYS U13 audit CSVs from disk.", flush=True)

    df_k8 = pd.read_csv(p_k8)
    df_fresh = pd.read_csv(p_fresh)
    df_sgci = pd.read_csv(p_sgci)
    df_good = pd.read_csv(p_good)
    df_pag = pd.read_csv(p_pag)

    # --------------------------------------------------------------------------
    # PART 4A: R3 — PRE-AL vs POST-AL ON BOTH OOD15 & FRESH UNTOUCHED HOLDOUT
    # --------------------------------------------------------------------------
    print("\n=== PART 4A: PRE-AL vs POST-AL ON OOD15 (NEAR-DUP) & FRESH INDEPENDENT HOLDOUT ===", flush=True)
    p_pre = os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u3_audit", "modelC_clean_10boot_conformal_bundle.pt")
    p_post = os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u8_audit", "modelC_clean_al_10boot_conformal_bundle.pt")
    df_ood15 = pd.read_csv(os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u3_audit", "ood_15plates_ansys_truth.csv"))

    mu_pre_o, hw_pre_o, _ = eval_10boot_bundle(p_pre, df_ood15)
    mu_post_o, hw_post_o, _ = eval_10boot_bundle(p_post, df_ood15)
    df_cmp_o = evaluate_ood_table(df_ood15, mu_pre_o, hw_pre_o, mu_post_o, hw_post_o, "OOD15_Orig")

    mu_pre_f, hw_pre_f, _ = eval_10boot_bundle(p_pre, df_fresh)
    mu_post_f, hw_post_f, _ = eval_10boot_bundle(p_post, df_fresh)
    df_cmp_f = evaluate_ood_table(df_fresh, mu_pre_f, hw_pre_f, mu_post_f, hw_post_f, "OOD15_Fresh")

    df_ood_cmp = pd.concat([df_cmp_o, df_cmp_f], ignore_index=True)
    df_ood_cmp.to_csv(os.path.join(OUT_DIR, "ood_pre_vs_post_al_orig_and_fresh.csv"), index=False)
    for stag, sub in df_ood_cmp.groupby("Set"):
        print(f"  [{stag}] Overall f1 MAPE: Pre={np.mean(np.abs(sub['f1_PreAL_err_pct'])):.2f}% -> Post={np.mean(np.abs(sub['f1_PostAL_err_pct'])):.2f}% | "
              f"f1 Cov95={100*sub['f1_Cov95_PostAL'].mean():.1f}% | w MAPE: Pre={np.mean(np.abs(sub['w_PreAL_err_pct'])):.2f}% -> Post={np.mean(np.abs(sub['w_PostAL_err_pct'])):.2f}%", flush=True)
        for reg, rsub in sub.groupby("OOD_Regime"):
            print(f"      {reg:15s}: f1 {np.mean(np.abs(rsub['f1_PreAL_err_pct'])):5.2f}% -> {np.mean(np.abs(rsub['f1_PostAL_err_pct'])):5.2f}% | "
                  f"w {np.mean(np.abs(rsub['w_PreAL_err_pct'])):5.2f}% -> {np.mean(np.abs(rsub['w_PostAL_err_pct'])):5.2f}%", flush=True)

    # --------------------------------------------------------------------------
    # PART 4B: R4 — CORRECTED V1-V4 TAXONOMY (CFFF BY w/L; INDEPENDENT V4 FLAG)
    # --------------------------------------------------------------------------
    print("\n=== PART 4B: FIXED V1-V4 TAXONOMY (CFFF BY w/L <= 0.15; INDEPENDENT V4 FLAG) ===", flush=True)
    tax_rows = []
    for mtag, col, lim in [
        ("ModelA", "Stress_clean_MPa", 275.0),
        ("ModelB1", "Stress_clean_MPa", 275.0),
        ("ModelB2", "Stress_clean_MPa", 300.0),
        ("ModelC", "Top_Al2O3_s1_clean_MPa", 300.0),
    ]:
        df_t = pd.read_csv(os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u12_audit", f"{mtag}_validity_tagged.csv"))
        ah = np.minimum(df_t["a_mm"], df_t["b_mm"]) / df_t["h_mm"]
        is_cfff = df_t["BC"] == "CFFF"
        w_ratio_nl = np.where(is_cfff, df_t["w_max_mm"] / df_t["a_mm"], df_t["w_max_mm"] / df_t["h_mm"])
        need_nl = np.where(is_cfff, w_ratio_nl > 0.15, w_ratio_nl > 0.20)
        need_3d = (ah < 10.0) if mtag in ("ModelA", "ModelB1") else np.zeros(len(df_t), dtype=bool)
        if mtag == "ModelC":
            v4_flag = (df_t["Top_Al2O3_s1_clean_MPa"] > 300.0) | (df_t["Bot_Al_clean_MPa"] > 275.0)
        else:
            v4_flag = df_t[col] > lim
        df_t["V2_Nonlinear_Flag"] = need_nl
        df_t["V3_3D_Required_Flag"] = need_3d
        df_t["V4_Strength_Exceeded_Flag"] = v4_flag
        df_t["Validity_Class_Fixed"] = np.where(need_3d, "V3_3D_Solid_Required", np.where(need_nl, "V2_Nonlinear_Required", "V1_Linear_Valid"))
        df_t.to_csv(os.path.join(OUT_DIR, f"{mtag}_validity_tagged_u13.csv"), index=False)
        tax_rows.append({
            "Model": mtag, "Total": len(df_t),
            "V1_Linear_Valid": int((df_t["Validity_Class_Fixed"] == "V1_Linear_Valid").sum()),
            "V2_Nonlinear": int(need_nl.sum()), "V3_3D_Required": int(need_3d.sum()),
            "V4_Strength_Exceeded_Indep": int(v4_flag.sum()),
        })
        print(f"  [{mtag:7s}] V1={int((df_t['Validity_Class_Fixed']=='V1_Linear_Valid').sum()):3d} | V2={int(need_nl.sum()):2d} | "
              f"V3={int(need_3d.sum()):2d} | V4(indep)={int(v4_flag.sum()):2d}", flush=True)
    df_tax13 = pd.DataFrame(tax_rows)
    df_tax13.to_csv(os.path.join(OUT_DIR, "dataset_v1_v4_validity_taxonomy_u13.csv"), index=False)

    # --------------------------------------------------------------------------
    # PART 4C: R5 — MODEL C V1 STRESS-TAIL FORENSICS (TOP-10 WORST PLATES)
    # --------------------------------------------------------------------------
    print("\n=== PART 4C: MODEL C V1 STRESS-TAIL FORENSICS (60-62% MAX ERROR PLATES) ===", flush=True)
    df_c = pd.read_csv(os.path.join(OUT_DIR, "ModelC_validity_tagged_u13.csv"))
    Xc, Pc, _, _ = m48.build_features_and_priors(df_c, "C")
    Yc = m52.get_targets(df_c, "C")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_p = np.zeros_like(Yc)
    for k, (tr, te) in enumerate(skf.split(Xc, df_c["BC"].values)):
        _, _, _, fp = m48.train_surrogate(Xc[tr], Pc[tr], Yc[tr], use_priors=True, seed=300 + k, epochs=750)
        oof_p[te] = fp(Xc[te], Pc[te])[1]
    err_s = (oof_p[:, 2] - Yc[:, 2]) / Yc[:, 2] * 100.0
    df_tail_diag = df_c[["BC", "Config", "a_mm", "b_mm", "h_mm", "core_frac", "n_grad", "d_hole_mm", "Top_Al2O3_clean_MPa"]].copy()
    df_tail_diag["Pred_sTop_MPa"] = np.round(oof_p[:, 2], 2)
    df_tail_diag["Prior_sTop_MPa"] = np.round(Pc[:, 2], 2)
    df_tail_diag["Err_pct"] = np.round(err_s, 2)
    df_tail_diag["Abs_Err_pct"] = np.abs(err_s)
    df_tail_diag = df_tail_diag.sort_values("Abs_Err_pct", ascending=False).head(12)
    df_tail_diag.to_csv(os.path.join(OUT_DIR, "modelC_stress_tail_top12_forensics.csv"), index=False)
    print(df_tail_diag[["BC", "a_mm", "b_mm", "h_mm", "core_frac", "d_hole_mm", "Top_Al2O3_clean_MPa", "Pred_sTop_MPa", "Err_pct"]].to_string(index=False), flush=True)

    # --------------------------------------------------------------------------
    # PART 4D: R6 — INPUT & CONSTITUTIVE UNCERTAINTY PROPAGATION (MC + SOBOL)
    # --------------------------------------------------------------------------
    print("\n=== PART 4D: INPUT & CONSTITUTIVE UNCERTAINTY PROPAGATION (N=5,000 MC + SOBOL S1) ===", flush=True)
    df_sobol, sob_sum = mc_sobol_input_uncertainty()
    df_sobol.to_csv(os.path.join(OUT_DIR, "input_uncertainty_sobol_indices.csv"), index=False)
    pd.DataFrame([sob_sum]).to_csv(os.path.join(OUT_DIR, "input_uncertainty_mc_summary.csv"), index=False)
    print(f"  [MC Total 95% Spread] f1: {sob_sum['f1_P95_spread_pct']:.2f}% (CV={sob_sum['f1_CV_pct']:.2f}%) | "
          f"w: {sob_sum['w_P95_spread_pct']:.2f}% (CV={sob_sum['w_CV_pct']:.2f}%)", flush=True)
    print(df_sobol.to_string(index=False), flush=True)

    # --------------------------------------------------------------------------
    # PART 4E: R9 — FEASIBLE THERMO-PINN AL STRESS FIX & OOF P95 CALIBRATION
    # --------------------------------------------------------------------------
    print("\n=== PART 4E: FEASIBLE THERMO-PINN AL STRESS HEAD ABLATION & P95 MARGIN ===", flush=True)
    p_th60 = os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u9_audit", "feasible_convective_thermo_60plates_ansys.csv")
    df_th = pd.read_csv(p_th60)
    # Keep elastic rows matching Phase U9 (or all valid non-NaN f1_T rows)
    df_th = df_th.dropna(subset=["f1_T_Hz", "Al_th_eqv_MPa", "dT_cr_K"]).reset_index(drop=True)
    rows_th = df_th.to_dict(orient="records")
    Xt, Pt, _ = ec.build_feasible_thermo_features_and_priors(rows_th)
    Yt = df_th[["f1_T_Hz", "Al_th_eqv_MPa", "Cer_th_comp_MPa", "dT_cr_K"]].values.astype(np.float32)

    skf_t = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    strat = (df_th["dT_hot_K"] > 35.0).astype(int).values
    oof_al_prior = np.zeros(len(df_th)); oof_al_ann = np.zeros(len(df_th))

    def _fit_th(Xtr, Ptr, Ytr, use_prior, seed=101, target_idx=None):
        torch.manual_seed(seed); np.random.seed(seed)
        mu = Xtr.mean(axis=0, keepdims=True); sd = Xtr.std(axis=0, keepdims=True) + 1e-6
        xn = torch.tensor((Xtr - mu) / sd, dtype=torch.float32)
        lP = torch.tensor(np.log(np.clip(Ptr, 1e-12, None)), dtype=torch.float32)
        lY = torch.tensor(np.log(np.clip(Ytr, 1e-12, None)), dtype=torch.float32)
        out_d = Ytr.shape[1]
        net = ec.make_feasible_thermo_net(Xtr.shape[1], out_d)
        opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
        for _ in range(900):
            opt.zero_grad()
            pred = (lP + net(xn)) if use_prior else net(xn)
            loss = ((pred - lY) ** 2).mean()
            loss.backward(); opt.step()
        net.eval()
        def _pred(Xe, Pe):
            with torch.no_grad():
                xte = torch.tensor((Xe - mu) / sd, dtype=torch.float32)
                lpe = torch.tensor(np.log(np.clip(Pe, 1e-12, None)), dtype=torch.float32)
                return np.exp(((lpe + net(xte)) if use_prior else net(xte)).numpy())
        return _pred

    for k, (tr, te) in enumerate(skf_t.split(Xt, strat)):
        fp = _fit_th(Xt[tr], Pt[tr], Yt[tr], use_prior=True, seed=200 + k)
        fa = _fit_th(Xt[tr], Pt[tr], Yt[tr], use_prior=False, seed=200 + k)
        oof_al_prior[te] = fp(Xt[te], Pt[te])[:, 1]
        oof_al_ann[te] = fa(Xt[te], Pt[te])[:, 1]

    err_al_pr = (oof_al_prior - Yt[:, 1]) / Yt[:, 1] * 100.0
    err_al_an = (oof_al_ann - Yt[:, 1]) / Yt[:, 1] * 100.0
    p95_under_pr = float(np.percentile(-err_al_pr, 95))
    p95_under_an = float(np.percentile(-err_al_an, 95))
    th_diag = pd.DataFrame([
        {"Head": "Thermo-PINN_Prior", "Al_MAPE_pct": round(float(np.mean(np.abs(err_al_pr))), 2),
         "Al_P95_abs_pct": round(float(np.percentile(np.abs(err_al_pr), 95)), 2),
         "Al_P95_underpred_margin_pct": round(max(0.0, p95_under_pr), 2)},
        {"Head": "Plain_ANN_Direct", "Al_MAPE_pct": round(float(np.mean(np.abs(err_al_an))), 2),
         "Al_P95_abs_pct": round(float(np.percentile(np.abs(err_al_an), 95)), 2),
         "Al_P95_underpred_margin_pct": round(max(0.0, p95_under_an), 2)},
    ])
    th_diag.to_csv(os.path.join(OUT_DIR, "thermo_al_stress_p95_margin_calibration.csv"), index=False)
    print(th_diag.to_string(index=False), flush=True)

    # Also write cleaned SF_Cer_Tension copy replacing 3e8 placeholder with NaN
    p_u9_ver = os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u9_audit", "inverse_design_sf15_ansys_tensor_verification.csv")
    df_u9_clean = pd.read_csv(p_u9_ver)
    df_u9_clean.loc[df_u9_clean["SF_Cer_Tension"] > 1e5, "SF_Cer_Tension"] = np.nan
    df_u9_clean.to_csv(os.path.join(OUT_DIR, "inverse_design_sf15_clean_nan.csv"), index=False)

    # --------------------------------------------------------------------------
    # PART 4F: R8 — JOINT MAHALANOBIS DISTANCE GATE & ID FALSE-REJECTION RATE
    # --------------------------------------------------------------------------
    print("\n=== PART 4F: JOINT MAHALANOBIS DISTANCE GATE & ID FALSE-REJECTION RATE ===", flush=True)
    # Use the 11 continuous standardized geometry/material features (cols 0..10)
    X_cont_tr = Xc[:, :11]
    mu_m = X_cont_tr.mean(axis=0)
    cov_m = np.cov(X_cont_tr, rowvar=False) + 1e-4 * np.eye(11)
    cov_inv = np.linalg.inv(cov_m)
    def _mahal(X_q):
        diff = X_q[:, :11] - mu_m[None, :]
        return np.sqrt(np.maximum(np.sum((diff @ cov_inv) * diff, axis=1), 0.0))

    d_id = _mahal(Xc)
    thr_97 = float(np.percentile(d_id, 97.5))
    thr_99 = float(np.percentile(d_id, 99.0))
    Xo15, _, _, _ = m48.build_features_and_priors(df_ood15, "C")
    Xfr, _, _, _ = m48.build_features_and_priors(df_fresh, "C")
    d_o15, d_fr = _mahal(Xo15), _mahal(Xfr)
    print(f"  [Mahalanobis 97.5% thr={thr_97:.2f}] ID false-rej={100*np.mean(d_id>thr_97):.1f}% | OOD15 caught={int((d_o15>thr_97).sum())}/15 | Fresh caught={int((d_fr>thr_97).sum())}/15", flush=True)
    print(f"  [Mahalanobis 99.0% thr={thr_99:.2f}] ID false-rej={100*np.mean(d_id>thr_99):.1f}% | OOD15 caught={int((d_o15>thr_99).sum())}/15 | Fresh caught={int((d_fr>thr_99).sum())}/15", flush=True)
    # Save parameters for emulator_core.py joint gate upgrade in U13-B!
    np.savez(os.path.join(OUT_DIR, "mahalanobis_gate_params.npz"), mu=mu_m, cov_inv=cov_inv, thr_975=thr_97, thr_990=thr_99)

    # --------------------------------------------------------------------------
    # FIGURE 45: PHASE U13 SUMMARY (KEYOPT8, FRESH OOD, SOBOL UQ, PAGANO)
    # --------------------------------------------------------------------------
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(13.6, 9.2))

    # (a) TRUE KEYOPT(8)=2 Through-Thickness 22-Layer Stress Profile (Baseline_50K vs SF15_P1)
    for cname, col, lbl in [("Baseline_50K", "#d62728", "Baseline 50 K"), ("SF15_P1", "#1f77b4", "SF>=1.5 Pick 1 (35 K)"), ("SF15_P3", "#2ca02c", "SF>=1.5 Pick 3 (35 K)")]:
        dfl = pd.read_csv(os.path.join(OUT_DIR, f"layers22_keyopt8_{cname}.csv"))
        ax1.plot(dfl["eqv_MPa"], dfl["layer"], "-o", ms=3.5, lw=1.6, color=col, label=lbl)
    ax1.axvline(275.0, color="k", ls="--", lw=1.0, label="Al Yield (275 MPa)")
    ax1.set_xlabel("True Layer Peak von Mises Stress (MPa)", fontsize=9.2)
    ax1.set_ylabel("Layer Index (1 = Al Bot, 22 = Al2O3 Top)", fontsize=9.2)
    ax1.set_title("(a) True 22-Layer Stress Profile (SHELL281 KEYOPT(8)=2)", fontsize=9.8)
    ax1.legend(fontsize=7.6); ax1.grid(True, ls=":", alpha=0.5)

    # (b) Fresh Untouched OOD Holdout vs Original OOD15 (f1 MAPE by Regime)
    regs = ["LargeHole_Fresh", "UltraThin_Fresh", "ExtremeAR_Fresh"]
    f_sub = df_cmp_f
    pre_m = [float(np.mean(np.abs(f_sub[f_sub["OOD_Regime"] == r]["f1_PreAL_err_pct"]))) for r in regs]
    post_m = [float(np.mean(np.abs(f_sub[f_sub["OOD_Regime"] == r]["f1_PostAL_err_pct"]))) for r in regs]
    xr = np.arange(3); wr = 0.35
    ax2.bar(xr - wr/2, pre_m, width=wr, color="#ff7f0e", edgecolor="k", lw=0.6, label="Pre-AL (360 plates)")
    ax2.bar(xr + wr/2, post_m, width=wr, color="#1f77b4", edgecolor="k", lw=0.6, label="Post-AL (372 plates)")
    ax2.axhline(3.0, color="#d62728", ls="--", lw=1.1, label="V&V 3% Gate")
    ax2.set_xticks(xr); ax2.set_xticklabels(["LargeHole\n(Fresh)", "UltraThin\n(Fresh)", "ExtremeAR\n(Fresh)"], fontsize=8.4)
    ax2.set_ylabel("Independent Holdout f1 MAPE (%)", fontsize=9.2)
    ax2.set_title("(b) Untouched Fresh OOD Holdout (Pre- vs. Post-AL)", fontsize=9.8)
    ax2.legend(fontsize=7.6); ax2.grid(True, axis="y", ls=":", alpha=0.5)

    # (c) First-Order Sobol Sensitivity Indices (Input & Constitutive Uncertainty)
    xs = np.arange(len(df_sobol)); ws = 0.35
    ax3.barh(xs - ws/2, df_sobol["S1_f1"], height=ws, color="#1f77b4", edgecolor="k", lw=0.6, label=f"f1 (95% spread={sob_sum['f1_P95_spread_pct']:.1f}%)")
    ax3.barh(xs + ws/2, df_sobol["S1_w"],  height=ws, color="#2ca02c", edgecolor="k", lw=0.6, label=f"w (95% spread={sob_sum['w_P95_spread_pct']:.1f}%)")
    ax3.set_yticks(xs); ax3.set_yticklabels(df_sobol["Parameter"], fontsize=8.2)
    ax3.set_xlabel("First-Order Sobol Sensitivity Index S1", fontsize=9.2)
    ax3.set_title("(c) Input & Constitutive Uncertainty Decomposition", fontsize=9.8)
    ax3.legend(fontsize=7.6); ax3.grid(True, axis="x", ls=":", alpha=0.5)

    # (d) Exact Pagano (1970) 3D Soft-Core Sandwich vs ANSYS PLANE183
    xp = np.arange(len(df_pag)); wp = 0.35
    ax4.bar(xp - wp/2, df_pag["w_Pagano_um"], width=wp, color="#333333", edgecolor="k", lw=0.6, label="Exact Pagano (1970)")
    ax4.bar(xp + wp/2, df_pag["w_PLANE183_um"], width=wp, color="#17becf", edgecolor="k", lw=0.6, label="ANSYS PLANE183")
    for idx_p, rw in df_pag.iterrows():
        ax4.text(idx_p, max(rw["w_Pagano_um"], rw["w_PLANE183_um"]) * 1.03, f"{rw['dw_pct']:+.2f}%", ha="center", fontsize=8.0)
    ax4.set_xticks(xp); ax4.set_xticklabels([f"a/h = {v:.1f}" for v in df_pag["a_over_h"]], fontsize=8.8)
    ax4.set_ylabel("Mid-Span Top Deflection (um)", fontsize=9.2)
    ax4.set_title("(d) Exact Pagano 3D Soft-Core Sandwich (Ef/Ec=280)", fontsize=9.8)
    ax4.set_ylim(0, float(df_pag["w_Pagano_um"].max()) * 1.18)
    ax4.legend(fontsize=7.8); ax4.grid(True, axis="y", ls=":", alpha=0.5)

    fig.suptitle("Phase U13 (ASME V&V 10): KEYOPT(8)=2 Core Audit, Fresh OOD Holdout, Sobol UQ & Pagano 3D Check", fontsize=10.5, y=0.99)
    plt.tight_layout()
    fig45 = os.path.join(FIG_DIR, "fig45_vv_phase_u13_keyopt8_freshood_uq.png")
    plt.savefig(fig45, dpi=300)
    plt.close(fig)

    print(f"\nCompleted Phase U13-A in {(time.time() - t_start)/60.0:.1f} min.", flush=True)
    print(f"Saved CSVs   -> {OUT_DIR}", flush=True)
    print(f"Saved figure -> {fig45}", flush=True)