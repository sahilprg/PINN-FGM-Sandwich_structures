import os
import math
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ansys.mapdl.core import launch_mapdl

import config as cfg

WORK_DIR = os.path.join(str(cfg.WORK_DIR), f"vv_phase_u4_{int(time.time())}")
OUT_DIR = os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u4_audit")
FIG_DIR = str(cfg.FIG_DIR)
os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

E_AL, NU_AL, RHO_AL = 70e9, 0.30, 2707.0
E_CER, NU_CER, RHO_CER = 380e9, 0.30, 3800.0
SIG_AL_Y = cfg.MATERIAL_LIMITS["Al_yield_MPa"]         # 275 MPa
SIG_CER_T = cfg.MATERIAL_LIMITS["Al2O3_tensile_MPa"]   # 300 MPa (sigma_1 tension)
SIG_CER_C = cfg.MATERIAL_LIMITS["Al2O3_comp_MPa"]      # 2200 MPa (|sigma_3| compression)
T_MELT_AL = cfg.MATERIAL_LIMITS["Al_melt_K"]           # 933 K
T_REF = 300.0


# ==============================================================================
# TEMPERATURE-DEPENDENT MATERIAL & 1D CONVECTIVE CONDUCTION SOLVER
# ==============================================================================
def touloukian(T, P0, Pm1, P1, P2, P3):
    return P0 * (Pm1 / T + 1.0 + P1 * T + P2 * (T ** 2) + P3 * (T ** 3))


def props_T_modelC(T, vc):
    E_m = touloukian(T, 70.0e9, 0.0, -3.0e-4, 0.0, 0.0)
    E_c = touloukian(T, 349.55e9, 0.0, -3.853e-4, 4.027e-7, -1.673e-10)
    a_m = touloukian(T, 23.1e-6, 0.0, 2.0e-4, 0.0, 0.0)
    a_c = touloukian(T, 6.8269e-6, 0.0, 1.838e-4, 0.0, 0.0)
    # Realistic T-dependent conductivity: dense Al2O3 ~32 W/mK @ 300K -> ~10.4 @ 1000K
    k_m = max(237.0 - 0.047 * (T - 300.0), 180.0)
    k_c = 32.0 * ((300.0 / max(T, 250.0)) ** 0.93)
    Ei = E_m + (E_c - E_m) * vc
    ai = a_m + (a_c - a_m) * vc
    ki = k_m + (k_c - k_m) * vc
    ri = RHO_AL + (RHO_CER - RHO_AL) * vc
    return Ei, ai, ki, ri


def solve_1d_convective_profile(h_m, cf, n_pow, T_hot, T_inf=300.0, h_conv=500.0):
    """Solve 1D nonlinear steady-state conduction across 28 Model C layers with convective bottom BC."""
    tc = h_m * cf
    t1, t2, t3, t4 = -0.5 * h_m, -0.5 * tc, 0.5 * tc, 0.5 * h_m
    raw = []
    for za, zb in zip(np.linspace(t1, t2, 5)[:-1], np.linspace(t1, t2, 5)[1:]):
        raw.append((float(za), float(zb), 0.0))
    zc = np.linspace(t2, t3, 21)
    for i in range(20):
        zm = 0.5 * (zc[i] + zc[i + 1])
        raw.append((float(zc[i]), float(zc[i + 1]), float(((zm - t2) / (t3 - t2)) ** n_pow)))
    for za, zb in zip(np.linspace(t3, t4, 5)[:-1], np.linspace(t3, t4, 5)[1:]):
        raw.append((float(za), float(zb), 1.0))

    T_lay = np.full(len(raw), 0.5 * (T_hot + T_inf), dtype=float)
    q_flux, T_bot = 0.0, T_inf
    for _ in range(15):
        ks = [props_T_modelC(T_lay[i], raw[i][2])[2] for i in range(len(raw))]
        R_cond = sum((raw[i][1] - raw[i][0]) / ks[i] for i in range(len(raw)))
        R_conv = (1.0 / h_conv) if h_conv < 1e8 else 0.0
        q_flux = (T_hot - T_inf) / (R_cond + R_conv)
        T_bot = T_inf + q_flux * R_conv
        R_cum = 0.0
        for i in range(len(raw)):
            dz = raw[i][1] - raw[i][0]
            T_lay[i] = T_bot + q_flux * (R_cum + 0.5 * dz / ks[i])
            R_cum += dz / ks[i]

    layers = []
    for i, (za, zb, vc) in enumerate(raw):
        Ei, ai, ki, ri = props_T_modelC(T_lay[i], vc)
        layers.append((za, zb, Ei, ai, ki, ri, float(T_lay[i])))
    T_Al_max = max(ly[6] for ly in layers[:4])
    return layers, float(T_bot), float(T_Al_max), float(q_flux)


# ==============================================================================
# ANSYS SHELL281 HELPERS
# ==============================================================================
def setup_modelC_shell(mapdl, a_m, b_m, h_m, r_m, cf=0.60, n_pow=2.0, n_div=24, layers_thermo=None):
    mapdl.clear()
    mapdl.prep7()
    mapdl.et(1, "SHELL281")
    mapdl.sectype(1, "SHELL", "", "MC")

    if layers_thermo is None:
        tc = h_m * cf
        t1, t2, t3, t4 = -0.5 * h_m, -0.5 * tc, 0.5 * tc, 0.5 * h_m
        z_bounds = [t1, t2] + list(np.linspace(t2, t3, 21)[1:]) + [t4]
        for idx in range(len(z_bounds) - 1):
            zb, zt = float(z_bounds[idx]), float(z_bounds[idx + 1])
            zm = 0.5 * (zb + zt)
            vc = 0.0 if zm < t2 else (1.0 if zm > t3 else ((zm - t2) / (t3 - t2)) ** n_pow)
            mapdl.mp("EX", idx + 1, E_AL + (E_CER - E_AL) * vc)
            mapdl.mp("PRXY", idx + 1, NU_AL)
            mapdl.mp("DENS", idx + 1, RHO_AL + (RHO_CER - RHO_AL) * vc)
            mapdl.secdata(zt - zb, idx + 1, 0.0, 3)
    else:
        # Exact layerwise thermal strain via TREF=0, BF TEMP=1, ALPX_i = alpha_i(Ti)*(Ti - T_REF)
        mapdl.tref(0.0)
        for idx, (zb, zt, Ei, ai, ki, ri, Ti) in enumerate(layers_thermo, 1):
            mapdl.mp("EX", idx, Ei)
            mapdl.mp("PRXY", idx, NU_AL)
            mapdl.mp("DENS", idx, ri)
            mapdl.mp("ALPX", idx, ai * (Ti - T_REF))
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
    mapdl.mshape(0, "2D")
    mapdl.mshkey(0)
    mapdl.amesh("ALL")
    mapdl.nsel("ALL")


def apply_bc_explicit(mapdl, bc_label, a_m, b_m, tol=1e-6):
    """Explicit SSSS-M (movable), SSSS-I (immovable), and CCCC BCs."""
    mapdl.ddele("ALL", "ALL")
    if bc_label == "SSSS-M":
        mapdl.nsel("S", "LOC", "X", -tol, tol)
        mapdl.nsel("A", "LOC", "X", a_m - tol, a_m + tol)
        mapdl.d("ALL", "UY", 0.0); mapdl.d("ALL", "UZ", 0.0); mapdl.d("ALL", "ROTX", 0.0)
        mapdl.nsel("S", "LOC", "Y", -tol, tol)
        mapdl.nsel("A", "LOC", "Y", b_m - tol, b_m + tol)
        mapdl.d("ALL", "UX", 0.0); mapdl.d("ALL", "UZ", 0.0); mapdl.d("ALL", "ROTY", 0.0)
    elif bc_label == "SSSS-I":
        mapdl.nsel("S", "LOC", "X", -tol, tol)
        mapdl.nsel("A", "LOC", "X", a_m - tol, a_m + tol)
        mapdl.nsel("A", "LOC", "Y", -tol, tol)
        mapdl.nsel("A", "LOC", "Y", b_m - tol, b_m + tol)
        mapdl.d("ALL", "UX", 0.0); mapdl.d("ALL", "UY", 0.0); mapdl.d("ALL", "UZ", 0.0)
    elif bc_label == "CCCC":
        mapdl.nsel("S", "LOC", "X", -tol, tol)
        mapdl.nsel("A", "LOC", "X", a_m - tol, a_m + tol)
        mapdl.nsel("A", "LOC", "Y", -tol, tol)
        mapdl.nsel("A", "LOC", "Y", b_m - tol, b_m + tol)
        mapdl.d("ALL", "ALL", 0.0)
    else:
        raise ValueError(bc_label)
    mapdl.nsel("ALL")


def apply_consistent_edge_load(mapdl, axis, coord, load_dir, q_N_per_m, tol=1e-6):
    """Apply exact quadratic-edge consistent nodal forces (1/6, 4/6, 1/6) along a straight edge."""
    coords = mapdl.mesh.nodes
    nnum = mapdl.mesh.nnum
    col_fix = 0 if axis == "X" else 1
    col_run = 1 if axis == "X" else 0
    mask = np.abs(coords[:, col_fix] - coord) <= tol
    ids = nnum[mask]
    s_vals = coords[mask, col_run]
    order = np.argsort(s_vals)
    ids = ids[order]
    s_vals = s_vals[order]
    m = len(ids)
    weights = np.zeros(m, dtype=float)
    if m >= 3 and (m % 2 == 1):
        for k in range(0, m - 2, 2):
            Le = s_vals[k + 2] - s_vals[k]
            weights[k] += Le / 6.0
            weights[k + 1] += 4.0 * Le / 6.0
            weights[k + 2] += Le / 6.0
    else:
        for i in range(m):
            dl = (s_vals[i] - s_vals[i - 1]) if i > 0 else 0.0
            dr = (s_vals[i + 1] - s_vals[i]) if i < m - 1 else 0.0
            weights[i] = 0.5 * (dl + dr)
    # Accumulate via F with existing values preserved (using FCUM,ADD)
    mapdl.fcum("ADD")
    for nid, w_len in zip(ids, weights):
        mapdl.f(int(nid), load_dir, q_N_per_m * w_len)
    mapdl.fcum("REPL")


def read_skin_stresses(mapdl):
    """Extract top Al2O3 (sigma_1 max tension, |sigma_3| max compression, von Mises) & bottom Al von Mises."""
    mapdl.nsel("ALL")
    mapdl.shell("TOP")
    mapdl.nsort("S", "1")
    cer_s1 = max(float(mapdl.get("CS1", "SORT", "", "MAX")) / 1e6, 0.0)
    mapdl.nsort("S", "3")
    cer_s3 = abs(min(float(mapdl.get("CS3", "SORT", "", "MIN")) / 1e6, 0.0))
    mapdl.nsort("S", "EQV")
    cer_eqv = float(mapdl.get("CEQ", "SORT", "", "MAX")) / 1e6

    mapdl.shell("BOT")
    mapdl.nsort("S", "EQV")
    al_eqv = float(mapdl.get("AEQ", "SORT", "", "MAX")) / 1e6
    return cer_s1, cer_s3, cer_eqv, al_eqv


def first_failure_factor(cer_s1, cer_comp, al_eqv):
    """Return safety factor SF (multiplier to first constituent failure) and governing failure mode."""
    util = {
        "Al_yield":      al_eqv / SIG_AL_Y,
        "Al2O3_tension": cer_s1 / SIG_CER_T,
        "Al2O3_comp":    cer_comp / SIG_CER_C,
    }
    mode = max(util, key=util.get)
    sf = 1.0 / max(util[mode], 1e-12)
    return sf, mode, util[mode]


def setup_buckling_bcs_and_load(mapdl, bc_type, load_case, a_m, b_m, N0_Nm, tol=1e-6):
    """Set up pure in-plane pre-buckling BCs & consistent edge loads (uniaxial, biaxial, pure_shear)."""
    mapdl.prep7()
    mapdl.ddele("ALL", "ALL")
    mapdl.fdele("ALL", "ALL")

    if bc_type == "SSSS-M":
        mapdl.nsel("S", "LOC", "X", -tol, tol)
        mapdl.nsel("A", "LOC", "X", a_m - tol, a_m + tol)
        mapdl.nsel("A", "LOC", "Y", -tol, tol)
        mapdl.nsel("A", "LOC", "Y", b_m - tol, b_m + tol)
        mapdl.d("ALL", "UZ", 0.0)
        mapdl.nsel("ALL")
        if load_case == "uniaxial":
            mapdl.nsel("S", "LOC", "X", -tol, tol)
            mapdl.d("ALL", "UX", 0.0)
            mapdl.nsel("S", "LOC", "X", -tol, tol)
            mapdl.nsel("R", "LOC", "Y", -tol, tol)
            mapdl.d("ALL", "UY", 0.0)
            mapdl.nsel("ALL")
            apply_consistent_edge_load(mapdl, "X", a_m, "FX", -N0_Nm, tol=tol)
        elif load_case == "biaxial":
            mapdl.nsel("S", "LOC", "X", -tol, tol); mapdl.d("ALL", "UX", 0.0)
            mapdl.nsel("S", "LOC", "Y", -tol, tol); mapdl.d("ALL", "UY", 0.0)
            mapdl.nsel("ALL")
            apply_consistent_edge_load(mapdl, "X", a_m, "FX", -N0_Nm, tol=tol)
            apply_consistent_edge_load(mapdl, "Y", b_m, "FY", -N0_Nm, tol=tol)
        elif load_case == "pure_shear":
            # Minimal in-plane rigid-body arrest: pin (0,0) UX,UY and (a,0) UY
            mapdl.nsel("S", "LOC", "X", -tol, tol); mapdl.nsel("R", "LOC", "Y", -tol, tol)
            mapdl.d("ALL", "UX", 0.0); mapdl.d("ALL", "UY", 0.0)
            mapdl.nsel("S", "LOC", "X", a_m - tol, a_m + tol); mapdl.nsel("R", "LOC", "Y", -tol, tol)
            mapdl.d("ALL", "UY", 0.0)
            mapdl.nsel("ALL")
            apply_consistent_edge_load(mapdl, "X", a_m, "FY", +N0_Nm, tol=tol)
            apply_consistent_edge_load(mapdl, "X", 0.0, "FY", -N0_Nm, tol=tol)
            apply_consistent_edge_load(mapdl, "Y", b_m, "FX", +N0_Nm, tol=tol)
            apply_consistent_edge_load(mapdl, "Y", 0.0, "FX", -N0_Nm, tol=tol)
    elif bc_type == "CCCC":
        mapdl.nsel("S", "LOC", "X", -tol, tol)
        mapdl.nsel("A", "LOC", "X", a_m - tol, a_m + tol)
        mapdl.nsel("A", "LOC", "Y", -tol, tol)
        mapdl.nsel("A", "LOC", "Y", b_m - tol, b_m + tol)
        mapdl.d("ALL", "UZ", 0.0); mapdl.d("ALL", "ROTX", 0.0); mapdl.d("ALL", "ROTY", 0.0); mapdl.d("ALL", "ROTZ", 0.0)
        mapdl.nsel("S", "LOC", "X", -tol, tol); mapdl.d("ALL", "UX", 0.0)
        mapdl.nsel("S", "LOC", "X", -tol, tol); mapdl.nsel("R", "LOC", "Y", -tol, tol); mapdl.d("ALL", "UY", 0.0)
        mapdl.nsel("ALL")
        apply_consistent_edge_load(mapdl, "X", a_m, "FX", -N0_Nm, tol=tol)
    mapdl.nsel("ALL")
    mapdl.finish()


# ==============================================================================
# MAIN PHASE U4 EXECUTION
# ==============================================================================
if __name__ == "__main__":
    t_start = time.time()
    print("=== PHASE U4: STRENGTH-AWARE BUCKLING, THIN-PLATE VON KARMAN, CONVECTIVE k(T) THERMAL & ELLIPSE CONVERGENCE ===", flush=True)

    mapdl = launch_mapdl(
        run_location=WORK_DIR, nproc=2, additional_switches="-smp -m 2048 -db 1024",
        start_timeout=90, override=True, cleanup_on_exit=True,
    )
    print(f"MAPDL Version: {mapdl.version}", flush=True)

    try:
        # ----------------------------------------------------------------------
        # PART A1: STRENGTH-AWARE BUCKLING (UNIAXIAL, BIAXIAL, SHEAR) a/h=20..80
        # ----------------------------------------------------------------------
        print("\n=== PART A1: STRENGTH vs. ELASTIC BUCKLING ENVELOPE (Model C, D/a=0.20, h=5 mm, a/h=20..80) ===", flush=True)
        h_m = 0.005
        N0 = 1000.0  # 1 kN/m reference prestress
        buck_specs = [
            ("SSSS-M", "uniaxial",   20),
            ("SSSS-M", "uniaxial",   40),
            ("SSSS-M", "uniaxial",   60),
            ("SSSS-M", "uniaxial",   80),
            ("SSSS-M", "biaxial",    20),
            ("SSSS-M", "biaxial",    60),
            ("SSSS-M", "pure_shear", 20),
            ("SSSS-M", "pure_shear", 60),
            ("CCCC",   "uniaxial",   20),
            ("CCCC",   "uniaxial",   60),
        ]
        buck_rows = []
        for bc_t, lcase, ah in buck_specs:
            a_m = h_m * ah
            r_m = 0.10 * a_m  # D/a = 0.20
            setup_modelC_shell(mapdl, a_m, a_m, h_m, r_m, cf=0.60, n_pow=2.0, n_div=24)
            setup_buckling_bcs_and_load(mapdl, bc_t, lcase, a_m, a_m, N0)

            mapdl.slashsolu()
            mapdl.antype("STATIC")
            mapdl.pstres("ON")
            mapdl.solve()
            mapdl.finish()

            mapdl.post1()
            mapdl.set(1, 1)
            c_s1, c_s3, c_eq, a_eq = read_skin_stresses(mapdl)
            sf_fail, fail_mode, _ = first_failure_factor(c_s1, c_s3, a_eq)
            N_fail_kNm = (N0 * sf_fail) / 1e3
            mapdl.finish()

            mapdl.slashsolu()
            mapdl.antype("BUCKLE")
            mapdl.bucopt("LANB", 2, 0.0)
            mapdl.mxpand(2)
            mapdl.solve()
            mapdl.finish()

            mapdl.post1()
            lam1 = float(mapdl.get("LM1", "MODE", 1, "FREQ"))
            N_cr_kNm = (N0 * lam1) / 1e3
            gov = "Buckling" if N_cr_kNm < N_fail_kNm else f"Strength ({fail_mode})"
            N_allow_kNm = min(N_cr_kNm, N_fail_kNm)
            buck_rows.append({
                "BC": bc_t, "LoadCase": lcase, "a_over_h": ah, "a_mm": round(a_m * 1e3, 1),
                "N_cr_kN_m": round(N_cr_kNm, 2), "N_fail_kN_m": round(N_fail_kNm, 2),
                "N_allow_kN_m": round(N_allow_kNm, 2), "Ratio_Ncr_to_Nfail": round(N_cr_kNm / N_fail_kNm, 3),
                "Fail_Mode": fail_mode, "Governing": gov,
                "Al_eqv_at_Ncr_MPa": round(a_eq * lam1, 1), "Cer_s1_at_Ncr_MPa": round(c_s1 * lam1, 1),
                "Cer_comp_at_Ncr_MPa": round(c_s3 * lam1, 1),
            })
            print(f"  [{bc_t:6s} {lcase:10s} a/h={ah:2d}] N_cr={N_cr_kNm:8.1f} vs N_fail={N_fail_kNm:6.1f} kN/m "
                  f"(Ncr/Nf={N_cr_kNm/N_fail_kNm:5.2f}) | Al@Ncr={a_eq*lam1:6.1f} MPa | Cer_s1@Ncr={c_s1*lam1:6.1f} MPa -> {gov}", flush=True)

        df_bk = pd.DataFrame(buck_rows)
        df_bk.to_csv(os.path.join(OUT_DIR, "strength_vs_buckling_envelope.csv"), index=False)

        # ----------------------------------------------------------------------
        # PART A2: NONLINEAR IMPERFECTION BUCKLING (NLGEOM,ON + 1% h MODE-1)
        # ----------------------------------------------------------------------
        print("\n=== PART A2: NONLINEAR IMPERFECTION BUCKLING (SSSS-M Uniaxial, 1% h Mode-1 Perturbation) ===", flush=True)
        nlb_rows = []
        for ah in (20, 60):
            a_m = h_m * ah
            r_m = 0.10 * a_m
            N_cr_ref = float(df_bk[(df_bk["BC"] == "SSSS-M") & (df_bk["LoadCase"] == "uniaxial") & (df_bk["a_over_h"] == ah)]["N_cr_kN_m"].values[0])

            # 1. Get Mode-1 buckling UZ shape
            setup_modelC_shell(mapdl, a_m, a_m, h_m, r_m, cf=0.60, n_pow=2.0, n_div=20)
            setup_buckling_bcs_and_load(mapdl, "SSSS-M", "uniaxial", a_m, a_m, N0)
            mapdl.slashsolu(); mapdl.antype("STATIC"); mapdl.pstres("ON"); mapdl.solve(); mapdl.finish()
            mapdl.slashsolu(); mapdl.antype("BUCKLE"); mapdl.bucopt("LANB", 1, 0.0); mapdl.mxpand(1); mapdl.solve(); mapdl.finish()
            mapdl.post1(); mapdl.set(1, 1)
            phi_uz = mapdl.post_processing.nodal_displacement("Z").copy()
            phi_uz = phi_uz / max(np.max(np.abs(phi_uz)), 1e-12)
            coords0 = mapdl.mesh.nodes.copy()
            nnum0 = mapdl.mesh.nnum.copy()
            mapdl.finish()

            # 2. Detach mesh from solid model and apply 0.01*h Mode-1 geometric imperfection
            w0_imp = 0.01 * h_m
            mapdl.prep7()
            mapdl.modmsh("DETACH")
            for nid, xyz, dz_n in zip(nnum0, coords0, phi_uz):
                if abs(dz_n) > 1e-6:
                    mapdl.n(int(nid), float(xyz[0]), float(xyz[1]), float(xyz[2] + w0_imp * dz_n))
            mapdl.finish()

            # 3. Ramp load incrementally with NLGEOM,ON up to 1.05 * N_cr_ref
            N_prev = 0.0
            fracs = [0.10, 0.25, 0.40, 0.55, 0.70, 0.80, 0.88, 0.94, 1.00, 1.05]
            for frac in fracs:
                N_cur = frac * N_cr_ref * 1e3
                setup_buckling_bcs_and_load(mapdl, "SSSS-M", "uniaxial", a_m, a_m, N_cur)
                mapdl.slashsolu()
                mapdl.antype("STATIC")
                mapdl.nlgeom("ON")
                mapdl.autots("ON")
                mapdl.nsubst(8, 40, 4)
                mapdl.neqit(30)
                mapdl.solve()
                conv = int(mapdl.solution_info.converged) if hasattr(mapdl, "solution_info") else 1
                mapdl.finish()

                mapdl.post1()
                mapdl.set("LAST")
                mapdl.nsel("ALL")
                mapdl.nsort("U", "Z", 0, 1)
                w_nl_mm = abs(float(mapdl.get("WNL", "SORT", "", "MAX"))) * 1e3
                c_s1, c_s3, c_eq, a_eq = read_skin_stresses(mapdl)
                sf, fmode, util = first_failure_factor(c_s1, c_s3, a_eq)
                nlb_rows.append({
                    "a_over_h": ah, "Load_Frac_Ncr": frac, "N_kN_m": round(N_cur / 1e3, 2),
                    "w_over_h": round(w_nl_mm / (h_m * 1e3), 4), "w_mm": round(w_nl_mm, 4),
                    "Al_eqv_MPa": round(a_eq, 1), "Cer_s1_MPa": round(c_s1, 1),
                    "Elastic_OK": (util <= 1.0), "Gov_Fail": fmode,
                })
                if frac in (0.25, 0.55, 0.80, 0.94, 1.00):
                    print(f"  [NL-Buck a/h={ah:2d} N/Ncr={frac:.2f}] N={N_cur/1e3:7.1f} kN/m | w/h={w_nl_mm/(h_m*1e3):.3f} | "
                          f"Al={a_eq:6.1f} MPa | Cer_s1={c_s1:6.1f} MPa | Elastic? {'YES' if util<=1.0 else 'NO'}", flush=True)
        pd.DataFrame(nlb_rows).to_csv(os.path.join(OUT_DIR, "nonlinear_imperfection_buckling.csv"), index=False)

        # ----------------------------------------------------------------------
        # PART B: THIN-PLATE (a/h=80) VON KARMAN LARGE DEFLECTION (SSSS-I vs SSSS-M)
        # ----------------------------------------------------------------------
        print("\n=== PART B: THIN-PLATE (a/h=80, 400x400x5 mm) VON KARMAN +/-Z ASYMMETRY (SSSS-I vs SSSS-M) ===", flush=True)
        a_vk = 0.400
        r_vk = 0.040  # D/a = 0.20 (80 mm hole)
        area_vk = a_vk * a_vk - math.pi * (r_vk ** 2)
        vk_rows = []
        for bc_vk in ("SSSS-I", "SSSS-M"):
            setup_modelC_shell(mapdl, a_vk, a_vk, h_m, r_vk, cf=0.60, n_pow=2.0, n_div=24)
            apply_bc_explicit(mapdl, bc_vk, a_vk, a_vk)
            mapdl.finish()
            for F_N in (500.0, 1500.0, 3000.0, 5000.0):
                p_mag = F_N / area_vk
                res_sign = {}
                for sgn, slbl in ((+1.0, "+P_down"), (-1.0, "-P_up")):
                    mapdl.slashsolu()
                    mapdl.antype("STATIC")
                    mapdl.nlgeom("ON")
                    mapdl.autots("ON")
                    mapdl.nsubst(10, 50, 5)
                    mapdl.sfa("ALL", "", "PRES", sgn * p_mag)
                    mapdl.solve()
                    mapdl.finish()

                    mapdl.post1(); mapdl.set("LAST")
                    mapdl.nsort("U", "Z", 0, 1)
                    w_mm = abs(float(mapdl.get("WVK", "SORT", "", "MAX"))) * 1e3
                    c_s1, c_s3, c_eq, a_eq = read_skin_stresses(mapdl)
                    _, fmode, util = first_failure_factor(c_s1, c_s3, a_eq)
                    res_sign[slbl] = (w_mm, c_s1, a_eq, util <= 1.0)
                    vk_rows.append({
                        "BC": bc_vk, "a_over_h": 80, "Load_N": F_N, "Direction": slbl,
                        "w_mm": round(w_mm, 4), "w_over_h": round(w_mm / 5.0, 4),
                        "Cer_s1_MPa": round(c_s1, 2), "Cer_comp_MPa": round(c_s3, 2),
                        "Al_eqv_MPa": round(a_eq, 2), "Elastic_OK": (util <= 1.0),
                    })
                wd, s1d, ald, okd = res_sign["+P_down"]
                wu, s1u, alu, oku = res_sign["-P_up"]
                asym_pct = (wd - wu) / max(wu, 1e-9) * 100.0
                print(f"  [{bc_vk:6s} F={F_N:5.0f} N] +P: w/h={wd/5.0:.3f} (s1={s1d:5.1f}, Al={ald:5.1f} MPa, OK={okd}) | "
                      f"-P: w/h={wu/5.0:.3f} (s1={s1u:5.1f}, Al={alu:5.1f}, OK={oku}) | Asym={asym_pct:+5.1f}%", flush=True)
        df_vk = pd.DataFrame(vk_rows)
        df_vk.to_csv(os.path.join(OUT_DIR, "von_karman_thin_ah80_ssssI_vs_ssssM.csv"), index=False)

        # ----------------------------------------------------------------------
        # PART C: REALISTIC CONVECTIVE k(T) THERMOMECHANICS (SSSS-I vs SSSS-M)
        # ----------------------------------------------------------------------
        print("\n=== PART C: REALISTIC CONVECTIVE k(T) THERMOMECHANICS (Model C Baseline, SSSS-I vs SSSS-M) ===", flush=True)
        a_th, r_th = 0.100, 0.010
        th_rows = []
        for h_conv in (50.0, 500.0, 5000.0):
            for dT_hot in (50.0, 100.0, 150.0, 250.0):
                T_hot = T_REF + dT_hot
                layers_t, T_bot, T_Al_max, q_flux = solve_1d_convective_profile(h_m, 0.60, 2.0, T_hot, T_inf=T_REF, h_conv=h_conv)
                for bc_t in ("SSSS-I", "SSSS-M"):
                    setup_modelC_shell(mapdl, a_th, a_th, h_m, r_th, n_div=24, layers_thermo=layers_t)
                    apply_bc_explicit(mapdl, bc_t, a_th, a_th)
                    mapdl.finish()

                    mapdl.slashsolu()
                    mapdl.antype("STATIC")
                    mapdl.pstres("ON")
                    mapdl.bf("ALL", "TEMP", 1.0)
                    mapdl.solve()
                    mapdl.finish()

                    mapdl.post1(); mapdl.set(1, 1)
                    mapdl.nsort("U", "Z", 0, 1)
                    w_th_um = abs(float(mapdl.get("WTH", "SORT", "", "MAX"))) * 1e6
                    c_s1, c_s3, c_eq, a_eq = read_skin_stresses(mapdl)
                    _, fmode, util = first_failure_factor(c_s1, c_s3, a_eq)
                    mapdl.finish()

                    mapdl.slashsolu()
                    mapdl.antype("MODAL")
                    mapdl.modopt("LANB", 2, 1.0)
                    mapdl.pstres("ON")
                    mapdl.solve()
                    mapdl.finish()
                    mapdl.post1()
                    f1_T = float(mapdl.get("FT1", "MODE", 1, "FREQ"))
                    mapdl.finish()

                    # Thermal buckling check only on immovable edges
                    dT_cr_status = "No in-plane restraint (SSSS-M)"
                    if bc_t == "SSSS-I":
                        mapdl.slashsolu(); mapdl.antype("BUCKLE"); mapdl.bucopt("LANB", 1, 0.0); mapdl.solve(); mapdl.finish()
                        mapdl.post1()
                        lam_th = float(mapdl.get("LTH", "MODE", 1, "FREQ"))
                        dT_cr_est = dT_hot * lam_th
                        T_Al_at_cr = T_REF + (T_Al_max - T_REF) * lam_th
                        dT_cr_status = f"No buckling below Al melt (extrap dT_cr={dT_cr_est:.0f} K)" if T_Al_at_cr > T_MELT_AL else f"{dT_cr_est:.1f} K"
                        mapdl.finish()

                    feasible = (util <= 1.0) and (T_Al_max <= 600.0)
                    th_rows.append({
                        "h_conv_Wm2K": h_conv, "dT_hot_K": dT_hot, "BC": bc_t,
                        "T_bot_Al_K": round(T_bot, 2), "T_Al_max_K": round(T_Al_max, 2),
                        "q_flux_kWm2": round(q_flux / 1e3, 2), "f1_T_Hz": round(f1_T, 2),
                        "w_th_um": round(w_th_um, 2), "Cer_s1_MPa": round(c_s1, 1),
                        "Cer_comp_MPa": round(c_s3, 1), "Al_eqv_MPa": round(a_eq, 1),
                        "Feasible": feasible, "Gov_Fail": fmode, "Thermal_Buckling_Note": dT_cr_status,
                    })
                    if h_conv == 500.0 or dT_hot in (50.0, 250.0):
                        print(f"  [h={h_conv:4.0f} dT={dT_hot:3.0f}K {bc_t:6s}] T_Al={T_Al_max:5.1f}K | f1={f1_T:6.1f}Hz | w={w_th_um:6.1f}um | "
                              f"Cer s1={c_s1:5.1f}, |s3|={c_s3:6.1f} | Al={a_eq:5.1f} MPa | OK? {'YES' if feasible else 'NO ('+fmode+')'}", flush=True)
        df_th = pd.DataFrame(th_rows)
        df_th.to_csv(os.path.join(OUT_DIR, "convective_kT_thermal_audit.csv"), index=False)

        # ----------------------------------------------------------------------
        # PART D: ARBITRARY CUT-OUT (30 deg ELLIPSE 14x7 mm) CONVERGENCE + CCCC
        # ----------------------------------------------------------------------
        print("\n=== PART D: 30 deg TILTED ELLIPSE (14x7 mm) REFERENCE MESH CONVERGENCE (SSSS-M & CCCC) ===", flush=True)
        ell_rows = []
        a_e, b_e = 0.007, 0.0035  # 14 x 7 mm axes
        area_ell = 0.100 * 0.100 - math.pi * a_e * b_e
        p_ell = 500.0 / area_ell
        for bc_e in ("SSSS-M", "CCCC"):
            for m_lbl, g_esize, rim_esize in [("Old_a_over_28", 0.100 / 28.0, None),
                                              ("Fine_a_over_48", 0.100 / 48.0, 0.0010),
                                              ("Ultra_Rim_0p4mm", 0.0018, 0.0004)]:
                mapdl.clear(); mapdl.prep7(); mapdl.et(1, "SHELL281"); mapdl.sectype(1, "SHELL", "", "EL")
                tc = h_m * 0.60
                t1, t2, t3, t4 = -0.5 * h_m, -0.5 * tc, 0.5 * tc, 0.5 * h_m
                z_b = [t1, t2] + list(np.linspace(t2, t3, 21)[1:]) + [t4]
                for idx in range(len(z_b) - 1):
                    zb, zt = float(z_b[idx]), float(z_b[idx + 1])
                    zm = 0.5 * (zb + zt)
                    vc = 0.0 if zm < t2 else (1.0 if zm > t3 else ((zm - t2) / (t3 - t2)) ** 2.0)
                    mapdl.mp("EX", idx + 1, E_AL + (E_CER - E_AL) * vc)
                    mapdl.mp("PRXY", idx + 1, NU_AL)
                    mapdl.mp("DENS", idx + 1, RHO_AL + (RHO_CER - RHO_AL) * vc)
                    mapdl.secdata(zt - zb, idx + 1, 0.0, 3)
                mapdl.secoffset("MID")

                # Build 100x100 plate minus 30 deg rotated ellipse (14x7 mm)
                mapdl.rectng(0.0, 0.100, 0.0, 0.100)
                n_pts = 48
                ang = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=False)
                th_rot = math.radians(30.0)
                kps = []
                for idx_p, al in enumerate(ang, 100):
                    xe_l, ye_l = a_e * math.cos(al), b_e * math.sin(al)
                    xg = 0.050 + xe_l * math.cos(th_rot) - ye_l * math.sin(th_rot)
                    yg = 0.050 + xe_l * math.sin(th_rot) + ye_l * math.cos(th_rot)
                    mapdl.k(idx_p, xg, yg, 0.0)
                    kps.append(idx_p)
                for j in range(n_pts):
                    mapdl.l(kps[j], kps[(j + 1) % n_pts])
                mapdl.lsel("S", "LOC", "X", 0.040, 0.060)
                mapdl.lsel("R", "LOC", "Y", 0.040, 0.060)
                mapdl.al("ALL")
                mapdl.lsel("ALL")
                mapdl.asba(1, 2)
                if rim_esize is not None:
                    mapdl.lsel("S", "LOC", "X", 0.040, 0.060)
                    mapdl.lsel("R", "LOC", "Y", 0.040, 0.060)
                    mapdl.lesize("ALL", rim_esize)
                    mapdl.lsel("ALL")
                mapdl.esize(g_esize)
                mapdl.mshape(0, "2D"); mapdl.mshkey(0); mapdl.amesh("ALL")
                ne_el = int(mapdl.get("NEL", "ELEM", 0, "COUNT"))
                apply_bc_explicit(mapdl, bc_e, 0.100, 0.100)
                mapdl.finish()

                mapdl.slashsolu(); mapdl.antype("MODAL"); mapdl.modopt("LANB", 2, 1.0); mapdl.mxpand(2); mapdl.solve(); mapdl.finish()
                mapdl.post1(); f1_e = float(mapdl.get("FE1", "MODE", 1, "FREQ")); mapdl.finish()

                mapdl.slashsolu(); mapdl.antype("STATIC"); mapdl.sfa("ALL", "", "PRES", p_ell); mapdl.solve(); mapdl.finish()
                mapdl.post1(); mapdl.set(1, 1)
                mapdl.nsort("U", "Z", 0, 1); w_e = abs(float(mapdl.get("WE", "SORT", "", "MAX"))) * 1e6
                c_s1, c_s3, c_eq, a_eq = read_skin_stresses(mapdl)
                ell_rows.append({
                    "BC": bc_e, "Mesh": m_lbl, "n_elems": ne_el, "f1_Hz": round(f1_e, 2),
                    "w_um": round(w_e, 4), "s_top_eqv_MPa": round(c_eq, 3), "s_top_s1_MPa": round(c_s1, 3),
                })
                print(f"  [Ellipse 30deg {bc_e:6s} {m_lbl:15s} ({ne_el:5d} elems)] f1={f1_e:7.2f} Hz | w={w_e:6.3f} um | "
                      f"s_top_eqv={c_eq:6.3f} MPa | s1={c_s1:6.3f} MPa", flush=True)
        pd.DataFrame(ell_rows).to_csv(os.path.join(OUT_DIR, "ellipse_30deg_convergence_ssss_cccc.csv"), index=False)

    finally:
        mapdl.exit()

    # --------------------------------------------------------------------------
    # AUDIT SCRIPT 43 dT_cr BIAS (CPU DIAGNOSTIC FOR PHASE U5)
    # --------------------------------------------------------------------------
    p43_csv = os.path.join(str(cfg.RESULTS_DIR), "pinn_thermomechanical_modelC", "modelC_parametric_thermomechanical_dataset.csv")
    if os.path.exists(p43_csv):
        df43 = pd.read_csv(p43_csv)
        print("\n=== DIAGNOSTIC ON SCRIPT 43 THERMAL DATASET (dT_cr Range & Gradient vs Uniform) ===", flush=True)
        for (bc_v, md_v), g in df43.groupby(["BC", "Mode"]):
            print(f"  {bc_v:4s} {md_v:8s}: n={len(g):2d} | dT_cr median={g['dT_cr_K'].median():7.1f} K "
                  f"[{g['dT_cr_K'].min():.1f}, {g['dT_cr_K'].max():.1f}] | s_top median={g['s_top_MPa'].median():.1f} MPa", flush=True)

    # --------------------------------------------------------------------------
    # FIGURE 39: STRENGTH vs BUCKLING, THIN-PLATE VON KARMAN & CONVECTIVE THERMAL
    # --------------------------------------------------------------------------
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.2, 4.6))

    # Panel (a): Strength vs Buckling across a/h = 20..80 (SSSS-M Uniaxial)
    sub_u = df_bk[(df_bk["BC"] == "SSSS-M") & (df_bk["LoadCase"] == "uniaxial")].sort_values("a_over_h")
    ax1.semilogy(sub_u["a_over_h"], sub_u["N_cr_kN_m"], "o-", color="#1f77b4", lw=2.0, ms=6, label="Elastic Buckling N_cr")
    ax1.semilogy(sub_u["a_over_h"], sub_u["N_fail_kN_m"], "s--", color="#d62728", lw=2.0, ms=6, label="First Constituent Yield N_fail")
    ax1.fill_between(sub_u["a_over_h"], np.minimum(sub_u["N_cr_kN_m"], sub_u["N_fail_kN_m"]), 1e2,
                     color="#2ca02c", alpha=0.12, label="Safe Elastic Envelope")
    ax1.set_xlabel("Span-to-Thickness Ratio a/h", fontsize=9.5)
    ax1.set_ylabel("Critical Edge Load N (kN/m)", fontsize=9.5)
    ax1.set_title("(a) Strength vs. Buckling Crossover (SSSS-M)", fontsize=10.0)
    ax1.grid(True, which="both", ls=":", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=7.8)

    # Panel (b): Thin-plate a/h=80 von Karman +/-Z asymmetry (SSSS-I vs SSSS-M)
    for bc_vk, col, ls in [("SSSS-I", "#1f77b4", "-"), ("SSSS-M", "#ff7f0e", "--")]:
        sp = df_vk[(df_vk["BC"] == bc_vk) & (df_vk["Direction"] == "+P_down")].sort_values("Load_N")
        sm = df_vk[(df_vk["BC"] == bc_vk) & (df_vk["Direction"] == "-P_up")].sort_values("Load_N")
        ax2.plot(sp["w_over_h"], sp["Load_N"] / 1e3, "o" + ls, color=col, lw=1.8, label=f"{bc_vk} (+Z down)")
        ax2.plot(sm["w_over_h"], sm["Load_N"] / 1e3, "^" + ls, color=col, lw=1.4, alpha=0.65, label=f"{bc_vk} (-Z up)")
    ax2.set_xlabel("Normalized Peak Deflection w / h", fontsize=9.5)
    ax2.set_ylabel("Total Transverse Load F (kN)", fontsize=9.5)
    ax2.set_title("(b) Thin-Plate a/h=80 von Karman +/-Z Asymmetry", fontsize=10.0)
    ax2.grid(True, ls=":", alpha=0.5)
    ax2.legend(loc="upper left", fontsize=7.5)

    # Panel (c): Convective k(T) thermal stress vs dT_hot (h_conv=500 W/m^2K, SSSS-I vs SSSS-M)
    sub_th = df_th[df_th["h_conv_Wm2K"] == 500.0]
    for bc_t, col, mk in [("SSSS-I", "#d62728", "o-"), ("SSSS-M", "#2ca02c", "s--")]:
        st = sub_th[sub_th["BC"] == bc_t].sort_values("dT_hot_K")
        ax3.plot(st["dT_hot_K"], st["Al_eqv_MPa"], mk, color=col, lw=1.9, label=f"{bc_t}: Al von Mises")
        ax3.plot(st["dT_hot_K"], st["Cer_s1_MPa"], "^:", color=col, lw=1.5, alpha=0.75, label=f"{bc_t}: Al2O3 sigma_1")
    ax3.axhline(SIG_AL_Y, color="k", ls="--", lw=1.1, label="Al Yield (275 MPa)")
    ax3.axhline(SIG_CER_T, color="purple", ls=":", lw=1.1, label="Al2O3 Tension (300 MPa)")
    ax3.set_xlabel("Hot-Side Temp Rise dT_hot (K, h_conv=500 W/m2K)", fontsize=9.2)
    ax3.set_ylabel("Thermal Stress (MPa)", fontsize=9.5)
    ax3.set_title("(c) Convective k(T) Thermal Stress: SSSS-I vs SSSS-M", fontsize=10.0)
    ax3.grid(True, ls=":", alpha=0.5)
    ax3.legend(loc="upper left", fontsize=7.2)

    fig.suptitle("Phase U4 (ASME V&V 10): Strength-Aware Buckling, Admissible Thin-Plate Nonlinearity & Convective Thermal Audit", fontsize=10.6, y=0.99)
    plt.tight_layout()
    fig39 = os.path.join(FIG_DIR, "fig39_vv_strength_nonlinear_thermal_audit.png")
    plt.savefig(fig39, dpi=300)
    plt.close(fig)

    print(f"\nCompleted Phase U4 in {(time.time() - t_start)/60.0:.1f} min.", flush=True)
    print(f"Saved CSVs   -> {OUT_DIR}", flush=True)
    print(f"Saved figure -> {fig39}", flush=True)
