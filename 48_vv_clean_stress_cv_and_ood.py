import os
import math
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import qmc, ttest_rel
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.metrics import r2_score, mean_absolute_percentage_error
import matplotlib.pyplot as plt
from ansys.mapdl.core import launch_mapdl

import config as cfg

WORK_DIR = os.path.join(str(cfg.WORK_DIR), f"vv_phase_u3_{int(time.time())}")
OUT_DIR = os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u3_audit")
FIG_DIR = str(cfg.FIG_DIR)
os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

E_AL, NU_AL, RHO_AL = 70e9, 0.30, 2707.0
E_CER, NU_CER, RHO_CER = 380e9, 0.30, 3800.0
NU_WAX, RHO_WAX = 0.40, 940.0
BC_LIST = ["CCCC", "SCSC", "CSCS", "SSSS", "CFCF", "CFFF"]
BC_TO_IDX = {bc: i for i, bc in enumerate(BC_LIST)}


# ==============================================================================
# ANSYS MODEL C CLEAN-STRESS SOLVER (2h CORNER EXCLUSION + HOLE RIM + SIGMA_1)
# ==============================================================================
def apply_bc_shell(mapdl, bc_type, a, b, tol=1e-6):
    edges = {"x0": ("X", 0.0), "y0": ("Y", 0.0), "xa": ("X", a), "yb": ("Y", b)}
    bc_map = {
        "SSSS": ("S", "S", "S", "S"),
        "CCCC": ("C", "C", "C", "C"),
        "SCSC": ("S", "C", "S", "C"),
        "CSCS": ("C", "S", "C", "S"),
        "CFCF": ("C", "F", "C", "F"),
        "CFFF": ("C", "F", "F", "F"),
    }
    for edge_key, cond in zip(["x0", "y0", "xa", "yb"], bc_map[bc_type]):
        if cond == "F":
            continue
        axis, coord = edges[edge_key]
        mapdl.nsel("S", "LOC", axis, coord - tol, coord + tol)
        if cond == "C":
            mapdl.d("ALL", "ALL", 0.0)
        elif cond == "S":
            if axis == "X":
                mapdl.d("ALL", "UY", 0.0); mapdl.d("ALL", "UZ", 0.0); mapdl.d("ALL", "ROTX", 0.0)
            else:
                mapdl.d("ALL", "UX", 0.0); mapdl.d("ALL", "UZ", 0.0); mapdl.d("ALL", "ROTY", 0.0)
    mapdl.nsel("ALL")


def solve_modelC_clean_stress(mapdl, bc, a_mm, b_mm, h_mm, cf, n_grad, d_hole_mm, load_n=1000.0,
                              n_div=24, esize_override_m=None, run_modal=False):
    a, b, h = a_mm * 1e-3, b_mm * 1e-3, h_mm * 1e-3
    r_hole = 0.5 * d_hole_mm * 1e-3
    t_core = h * cf
    t1, t2, t3, t4 = -0.5 * h, -0.5 * t_core, 0.5 * t_core, 0.5 * h

    z_bounds = [t1]
    if t2 > t1 + 1e-12:
        z_bounds.append(t2)
    if t3 > t2 + 1e-12:
        z_bounds.extend(np.linspace(t2, t3, 21)[1:])
    if t4 > t3 + 1e-12:
        z_bounds.append(t4)

    mapdl.clear()
    mapdl.prep7()
    mapdl.et(1, "SHELL281")
    mapdl.sectype(1, "SHELL", "", "MODELC")
    for idx in range(len(z_bounds) - 1):
        zb, zt = float(z_bounds[idx]), float(z_bounds[idx + 1])
        zm = 0.5 * (zb + zt)
        if zm < t2:
            vc = 0.0
        elif zm > t3:
            vc = 1.0
        else:
            vc = 1.0 if (t3 <= t2 or n_grad <= 0.0) else ((zm - t2) / (t3 - t2)) ** n_grad
        Ei = E_AL + (E_CER - E_AL) * vc
        ri = RHO_AL + (RHO_CER - RHO_AL) * vc
        mapdl.mp("EX", idx + 1, Ei)
        mapdl.mp("PRXY", idx + 1, NU_AL)
        mapdl.mp("DENS", idx + 1, ri)
        mapdl.secdata(zt - zb, idx + 1, 0.0, 3)
    mapdl.secoffset("MID")

    mapdl.rectng(0.0, a, 0.0, b)
    if r_hole > 0.0:
        mapdl.cyl4(0.5 * a, 0.5 * b, r_hole)
        mapdl.asba(1, 2)
        if esize_override_m is None:
            mapdl.lsel("S", "LOC", "X", 0.5 * a - r_hole - 1e-4, 0.5 * a + r_hole + 1e-4)
            mapdl.lsel("R", "LOC", "Y", 0.5 * b - r_hole - 1e-4, 0.5 * b + r_hole + 1e-4)
            mapdl.lesize("ALL", "", "", max(8, n_div // 2))
            mapdl.lsel("ALL")

    mapdl.esize(esize_override_m if esize_override_m is not None else (min(a, b) / n_div))
    mapdl.mshape(0, "2D")
    mapdl.mshkey(0)
    mapdl.amesh("ALL")
    apply_bc_shell(mapdl, bc, a, b)

    # Local cylindrical coordinate systems: 11=hole center, 21..24=four plate corners
    mapdl.local(11, 1, 0.5 * a, 0.5 * b, 0.0)
    mapdl.local(21, 1, 0.0, 0.0, 0.0)
    mapdl.local(22, 1, a,   0.0, 0.0)
    mapdl.local(23, 1, 0.0, b,   0.0)
    mapdl.local(24, 1, a,   b,   0.0)
    mapdl.csys(0)
    mapdl.finish()

    f1_hz = np.nan
    if run_modal:
        mapdl.slashsolu()
        mapdl.antype("MODAL")
        mapdl.modopt("LANB", 2, 1.0)
        mapdl.mxpand(2)
        mapdl.solve()
        mapdl.finish()
        mapdl.post1()
        f1_hz = float(mapdl.get("F1", "MODE", 1, "FREQ"))
        mapdl.finish()

    area_net = a * b - math.pi * (r_hole ** 2)
    p0 = load_n / area_net
    mapdl.slashsolu()
    mapdl.antype("STATIC")
    mapdl.sfa("ALL", "", "PRES", p0)
    mapdl.solve()
    mapdl.finish()

    mapdl.post1()
    mapdl.set(1, 1)
    mapdl.nsel("ALL")
    mapdl.nsort("U", "Z", 0, 1)
    w_mm = abs(float(mapdl.get("WM", "SORT", "", "MAX"))) * 1e3

    # Raw global peak (for comparison)
    mapdl.shell("TOP")
    mapdl.nsort("S", "EQV")
    raw_top_eqv = float(mapdl.get("RT", "SORT", "", "MAX")) / 1e6

    # Clean domain: exclude Euclidean radius r_ex around clamped-free 90 deg corners on CFCF / CFFF
    r_ex = min(2.0 * h, 0.15 * min(a, b))
    mapdl.nsel("ALL")
    if bc == "CFCF":
        for cid in (21, 22, 23, 24):
            mapdl.csys(cid)
            mapdl.nsel("U", "LOC", "X", 0.0, r_ex)
    elif bc == "CFFF":
        for cid in (21, 23):
            mapdl.csys(cid)
            mapdl.nsel("U", "LOC", "X", 0.0, r_ex)
    mapdl.csys(0)

    mapdl.shell("TOP")
    mapdl.nsort("S", "EQV")
    clean_top_eqv = float(mapdl.get("CT", "SORT", "", "MAX")) / 1e6
    mapdl.nsort("S", "1")
    clean_top_s1 = float(mapdl.get("CT1", "SORT", "", "MAX")) / 1e6
    mapdl.nsort("EPEL", "EQV")
    clean_e_top = float(mapdl.get("CET", "SORT", "", "MAX"))

    mapdl.shell("BOT")
    mapdl.nsort("S", "EQV")
    clean_bot_eqv = float(mapdl.get("CB", "SORT", "", "MAX")) / 1e6
    mapdl.nsort("EPEL", "EQV")
    clean_e_bot = float(mapdl.get("CEB", "SORT", "", "MAX"))

    # Hole-rim stresses (top Al2O3)
    if r_hole > 0.0:
        mapdl.csys(11)
        mapdl.nsel("S", "LOC", "X", r_hole - 2e-4, r_hole + 2e-4)
        mapdl.shell("TOP")
        mapdl.nsort("S", "EQV")
        rim_top_eqv = float(mapdl.get("RM", "SORT", "", "MAX")) / 1e6
        mapdl.nsort("S", "1")
        rim_top_s1 = float(mapdl.get("RM1", "SORT", "", "MAX")) / 1e6
        mapdl.csys(0)
    else:
        rim_top_eqv, rim_top_s1 = clean_top_eqv, clean_top_s1

    mapdl.nsel("ALL")
    return {
        "f1_Hz": f1_hz, "w_max_mm": w_mm,
        "Raw_Top_Al2O3_MPa": raw_top_eqv,
        "Top_Al2O3_clean_MPa": clean_top_eqv,
        "Top_Al2O3_s1_clean_MPa": clean_top_s1,
        "Bot_Al_clean_MPa": clean_bot_eqv,
        "Strain_clean_max": max(clean_e_top, clean_e_bot),
        "Rim_Al2O3_eqv_MPa": rim_top_eqv,
        "Rim_Al2O3_s1_MPa": rim_top_s1,
    }


# ==============================================================================
# UNIFIED SECTION INTEGRALS & BC-SPECIFIC MINDLIN PRIORS FOR ALL 4 MODELS
# ==============================================================================
def compute_section_general(layers):
    """layers: list of (zb, zt, E, nu, rho) -> exact ABD, z0, D_eff, S_voigt, S_exact, m_bar."""
    A = B = D = G_int = m_bar = 0.0
    for zb, zt, Ei, nui, ri in layers:
        Qi = Ei / (1.0 - nui ** 2)
        Gi = Ei / (2.0 * (1.0 + nui))
        dz = zt - zb
        A += Qi * dz
        B += Qi * 0.5 * (zt ** 2 - zb ** 2)
        D += Qi * (1.0 / 3.0) * (zt ** 3 - zb ** 3)
        G_int += Gi * dz
        m_bar += ri * dz
    z0 = B / A
    D_eff = D - (B ** 2) / A
    S_voigt = (5.0 / 6.0) * G_int

    U_sh = cum = 0.0
    xig, wg = np.polynomial.legendre.leggauss(4)
    for zb, zt, Ei, nui, _ in layers:
        Qi = Ei / (1.0 - nui ** 2)
        Gi = Ei / (2.0 * (1.0 + nui))
        for xg, wv in zip(xig, wg):
            z = 0.5 * (zb + zt) + 0.5 * (zt - zb) * xg
            Fz = cum + Qi * (0.5 * (z ** 2 - zb ** 2) - z0 * (z - zb))
            U_sh += (0.5 * (zt - zb) * wv) * (Fz ** 2) / Gi
        cum += Qi * (0.5 * (zt ** 2 - zb ** 2) - z0 * (zt - zb))
    S_exact = (D_eff ** 2) / max(U_sh, 1e-30)
    return A, B, D, z0, D_eff, S_voigt, S_exact, m_bar


def bc_mindlin_priors(a_m, b_m, h_m, d_m, bc, load_N, D_eff, S_use, m_bar, z0, E_top, nu_top, E_bot, nu_bot):
    area_net = max(a_m * b_m - math.pi * ((0.5 * d_m) ** 2), 1e-6)
    p0 = load_N / area_net
    if bc == "SSSS":
        lam = (math.pi / a_m) ** 2 + (math.pi / b_m) ** 2
        w_bend = (16.0 * p0 / (math.pi ** 2)) / (D_eff * (lam ** 2)) / 1.0242
        m_char = 0.048 * p0 * (min(a_m, b_m) ** 2)
    elif bc == "CCCC":
        lam = 0.967 * (4.0 * math.pi ** 2 / 3.0) * math.sqrt(
            3.0 / (a_m ** 4) + 3.0 / (b_m ** 4) + 2.0 / ((a_m ** 2) * (b_m ** 2))
        )
        w_bend = 1.6386 * p0 / (D_eff * (lam ** 2))
        m_char = 0.051 * p0 * (min(a_m, b_m) ** 2)
    elif bc == "SCSC":
        lam = math.sqrt((math.pi / a_m) ** 4 + (4.73004 / b_m) ** 4 + 2.0 * ((math.pi / a_m) ** 2) * (12.3026 / (b_m ** 2)))
        w_bend = 1.6116 * p0 / (D_eff * (lam ** 2))
        m_char = 0.050 * p0 * (min(a_m, b_m) ** 2)
    elif bc == "CSCS":
        lam = math.sqrt((4.73004 / a_m) ** 4 + (math.pi / b_m) ** 4 + 2.0 * (12.3026 / (a_m ** 2)) * ((math.pi / b_m) ** 2))
        w_bend = 1.6116 * p0 / (D_eff * (lam ** 2))
        m_char = 0.050 * p0 * (min(a_m, b_m) ** 2)
    elif bc == "CFCF":
        lam = (4.73004 / a_m) ** 2
        w_bend = (p0 * (a_m ** 4)) / (384.0 * D_eff)
        m_char = (p0 * (a_m ** 2)) / 12.0
    elif bc == "CFFF":
        lam = (1.87510 / a_m) ** 2
        w_bend = (p0 * (a_m ** 4)) / (8.0 * D_eff)
        m_char = (p0 * (a_m ** 2)) / 2.0
    else:
        raise ValueError(bc)

    shear_fac = 1.0 + D_eff * lam / S_use
    f1_pr = (1.0 / (2.0 * math.pi)) * math.sqrt((D_eff * (lam ** 2) / m_bar) / shear_fac)
    w_pr_mm = (w_bend * shear_fac) * 1e3
    z_top = max(0.5 * h_m - z0, 1e-6)
    z_bot = max(0.5 * h_m + z0, 1e-6)
    s_top_pr = (E_top / (1.0 - nu_top ** 2)) * z_top * (m_char / D_eff) / 1e6
    s_bot_pr = (E_bot / (1.0 - nu_bot ** 2)) * z_bot * (m_char / D_eff) / 1e6
    eps_pr = (s_bot_pr * 1e6) / E_bot
    return f1_pr, w_pr_mm, s_top_pr, s_bot_pr, eps_pr, math.log((E_top * z_top) / (E_bot * z_bot))


def build_features_and_priors(df, model_kind):
    X_l, P_l, bc_l, lr_l = [], [], [], []
    for _, r in df.iterrows():
        a_m, b_m, h_m = float(r["a_mm"]) * 1e-3, float(r["b_mm"]) * 1e-3, float(r["h_mm"]) * 1e-3
        d_m = float(r["d_hole_mm"]) * 1e-3
        cf = float(r["core_frac"])
        bc = str(r["BC"])
        dr = d_m / min(a_m, b_m)

        if model_kind == "A":
            load_N = 500.0
            n_g = 0.0
            ew = float(r["e_core_mpa"]) * 1e6
            tc = h_m * cf
            layers = [(-0.5 * h_m, -0.5 * tc, E_AL, NU_AL, RHO_AL),
                      (-0.5 * tc,   0.5 * tc, ew,   NU_WAX, RHO_WAX),
                      ( 0.5 * tc,   0.5 * h_m, E_AL, NU_AL, RHO_AL)]
            E_top, nu_top, E_bot, nu_bot = E_AL, NU_AL, E_AL, NU_AL
            extra_mat = math.log(ew / E_AL)
        elif model_kind in ("B1", "B2"):
            load_N = float(r.get("Load_N", 500.0))
            n_g = float(r["n_grad"])
            if model_kind == "B1":
                Ec, nuc, rhoc = float(r["e_wax_mpa"]) * 1e6, NU_WAX, RHO_WAX
            else:
                Ec, nuc, rhoc = E_CER, NU_CER, RHO_CER
            tc = h_m * cf
            t1, t2, t3, t4 = -0.5 * h_m, -0.5 * tc, 0.5 * tc, 0.5 * h_m
            zb_l = []
            if t2 > t1 + 1e-12:
                zb_l.extend(np.linspace(t1, t2, 9)[:-1])
            if t3 > t2 + 1e-12:
                zb_l.extend(np.linspace(t2, t3, 3)[:-1])
            if t4 > t3 + 1e-12:
                zb_l.extend(np.linspace(t3, t4, 9))
            else:
                zb_l.append(t4)
            layers = []
            for k in range(len(zb_l) - 1):
                za, zb = float(zb_l[k]), float(zb_l[k + 1])
                zm = 0.5 * (za + zb)
                if n_g <= 0.0:
                    v = 1.0
                elif zm < t2 and (t2 > t1):
                    v = ((zm - t1) / (t2 - t1)) ** n_g
                elif zm <= t3:
                    v = 1.0
                else:
                    v = ((t4 - zm) / (t4 - t3)) ** n_g
                layers.append((za, zb, E_AL + (Ec - E_AL) * v, NU_AL + (nuc - NU_AL) * v, RHO_AL + (rhoc - RHO_AL) * v))
            E_outer = Ec if n_g <= 0.0 else E_AL
            nu_outer = nuc if n_g <= 0.0 else NU_AL
            E_top, nu_top, E_bot, nu_bot = E_outer, nu_outer, E_outer, nu_outer
            extra_mat = math.log(Ec / E_AL)
        else:  # Model C
            load_N = float(r.get("Load_N", 1000.0))
            n_g = float(r["n_grad"])
            tc = h_m * cf
            t1, t2, t3, t4 = -0.5 * h_m, -0.5 * tc, 0.5 * tc, 0.5 * h_m
            layers = []
            if t2 > t1 + 1e-12:
                layers.append((t1, t2, E_AL, NU_AL, RHO_AL))
            if cf > 1e-6:
                zs = np.linspace(t2, t3, 21)
                for k in range(20):
                    zm = 0.5 * (zs[k] + zs[k + 1])
                    vc = ((zm - t2) / (t3 - t2)) ** n_g if n_g > 0 else 1.0
                    layers.append((float(zs[k]), float(zs[k + 1]), E_AL + (E_CER - E_AL) * vc, NU_AL, RHO_AL + (RHO_CER - RHO_AL) * vc))
            if t4 > t3 + 1e-12:
                layers.append((t3, t4, E_CER, NU_CER, RHO_CER))
            E_top, nu_top, E_bot, nu_bot = E_CER, NU_CER, E_AL, NU_AL
            extra_mat = math.log(E_CER / E_AL)

        _, _, _, z0, D_eff, S_voigt, S_exact, m_bar = compute_section_general(layers)
        # Use equilibrium S_exact (exact for soft cores AND stiff cores!)
        f1_p, w_p, st_p, sb_p, ep_p, lra = bc_mindlin_priors(
            a_m, b_m, h_m, d_m, bc, load_N, D_eff, S_exact, m_bar, z0, E_top, nu_top, E_bot, nu_bot
        )
        if model_kind in ("A", "B1", "B2"):
            # Peak bending stress can occur at the stiff ceramic core interface (Model B2) rather than outer face
            max_Qz = max(max(abs(za - z0), abs(zb - z0)) * (Ei / (1.0 - nui ** 2)) for za, zb, Ei, nui, _ in layers)
            outer_Qz = (E_top / (1.0 - nu_top ** 2)) * max(0.5 * h_m - z0, 1e-6)
            st_p = st_p * (max_Qz / max(outer_Qz, 1e-12))
            ep_p = (0.5 * h_m / max(0.5 * h_m - z0, 1e-6)) * (st_p * 1e6 / max(max_Qz / (0.5 * h_m), 1e-12))
        bc_oh = [1.0 if bc == nm else 0.0 for nm in BC_LIST]
        X_l.append([
            math.log(a_m), math.log(b_m), math.log(h_m),
            a_m / b_m, h_m / min(a_m, b_m),
            cf, math.log1p(n_g), dr, z0 / h_m, extra_mat,
            math.log(D_eff / (S_exact * (min(a_m, b_m) ** 2))),
        ] + bc_oh)
        if model_kind == "C":
            P_l.append([f1_p, w_p, st_p, sb_p, ep_p])
        else:
            P_l.append([f1_p, w_p, st_p, ep_p])
        bc_l.append(BC_TO_IDX[bc])
        lr_l.append(lra)

    return (np.asarray(X_l, dtype=np.float32), np.asarray(P_l, dtype=np.float32),
            np.asarray(bc_l, dtype=np.int64), np.asarray(lr_l, dtype=np.float32))


# ==============================================================================
# COMPACT PYTORCH SURROGATE TRAINER (FAIR INPUTS FOR ANN vs MINDLIN-PRIOR)
# ==============================================================================
class ResMLP(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64), nn.SiLU(),
            nn.Linear(64, 64), nn.SiLU(),
            nn.Linear(64, 32), nn.SiLU(),
            nn.Linear(32, out_dim),
        )
        self.log_k_bc = nn.Parameter(torch.zeros(6))

    def forward(self, x):
        return self.net(x)


def train_surrogate(X_tr, P_tr, Y_tr, use_priors=True, seed=42, epochs=900,
                    X_col=None, P_col=None, bc_col=None, lr_col=None, soft_phys=False):
    torch.manual_seed(seed)
    np.random.seed(seed)
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-6

    xt = torch.tensor((X_tr - mu) / sd, dtype=torch.float32)
    lpt = torch.tensor(np.log(np.clip(P_tr, 1e-12, None)), dtype=torch.float32)
    lyt = torch.tensor(np.log(np.clip(Y_tr, 1e-12, None)), dtype=torch.float32)
    y_mu = lyt.mean(dim=0, keepdim=True)
    y_sd = lyt.std(dim=0, keepdim=True) + 1e-6

    if soft_phys and X_col is not None:
        xc = torch.tensor((X_col - mu) / sd, dtype=torch.float32)
        lpc = torch.tensor(np.log(np.clip(P_col, 1e-12, None)), dtype=torch.float32)
        bcc = torch.tensor(bc_col, dtype=torch.long)
        lrc = torch.tensor(lr_col, dtype=torch.float32)

    model = ResMLP(X_tr.shape[1], Y_tr.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    for _ in range(epochs):
        opt.zero_grad()
        out = model(xt)
        pred_ly = (lpt + out) if use_priors else (y_mu + y_sd * out)
        loss = torch.mean((pred_ly - lyt) ** 2)
        if soft_phys and X_col is not None and Y_tr.shape[1] == 5:
            oc = model(xc)
            lyc = (lpc + oc) if use_priors else (y_mu + y_sd * oc)
            l_asym = torch.mean(((lyc[:, 2] - lyc[:, 3]) - lrc) ** 2)
            l_hooke = torch.mean(((lyc[:, 3] + math.log(1e6)) - (math.log(E_AL) + lyc[:, 4])) ** 2)
            # Rayleigh consistency: 2*log(f1) + log(w) - log(k_bc) matches prior shift
            l_ray = torch.mean(((2.0 * (lyc[:, 0] - lpc[:, 0]) + (lyc[:, 1] - lpc[:, 1])) - model.log_k_bc[bcc]) ** 2)
            loss = loss + 0.15 * l_asym + 0.15 * l_hooke + 0.05 * l_ray
        loss.backward()
        opt.step()
        sch.step()

    model.eval()

    def predict(X_ev, P_ev):
        with torch.no_grad():
            xe = torch.tensor((X_ev - mu) / sd, dtype=torch.float32)
            lpe = torch.tensor(np.log(np.clip(P_ev, 1e-12, None)), dtype=torch.float32)
            oe = model(xe)
            lye = (lpe + oe) if use_priors else (y_mu + y_sd * oe)
            return lye.numpy(), np.exp(lye.numpy())

    return model, mu, sd, predict


def make_collocation_modelC(n_col=320, seed=77):
    sampler = qmc.LatinHypercube(d=6, seed=seed)
    u = sampler.random(n=n_col)
    rows = []
    cfs = [0.0, 0.2, 1.0 / 3.0, 0.5, 0.75, 0.8]
    for i in range(n_col):
        a_mm = 70.0 + 130.0 * u[i, 0]
        b_mm = 70.0 + 130.0 * u[i, 1]
        h_mm = 3.0 + 6.0 * u[i, 2]
        dr = 0.06 + 0.34 * u[i, 3]
        n_g = 0.2 * (50.0 ** u[i, 4])
        cf = cfs[int(u[i, 5] * len(cfs)) % len(cfs)]
        rows.append({"BC": BC_LIST[i % 6], "a_mm": a_mm, "b_mm": b_mm, "h_mm": h_mm,
                     "core_frac": cf, "n_grad": n_g, "d_hole_mm": dr * min(a_mm, b_mm), "Load_N": 1000.0})
    return build_features_and_priors(pd.DataFrame(rows), "C")


# ==============================================================================
# BUCKLING PRIOR HELPER FOR 5x5 CV
# ==============================================================================
def pick_col(df, cands):
    for c in cands:
        if c in df.columns:
            return c
    raise KeyError(f"None of {cands} in {list(df.columns)}")


def build_buckling_arrays(df_b):
    ca = pick_col(df_b, ["a_mm", "a_m", "a", "L_mm"])
    cb = pick_col(df_b, ["b_mm", "b_m", "b", "W_mm"])
    ch = pick_col(df_b, ["h_mm", "h_m", "h", "t_mm"])
    cd = pick_col(df_b, ["d_hole_mm", "D_mm", "D_hole_mm", "d_mm", "D_m", "d_m"])
    ccf = pick_col(df_b, ["Core_Frac", "core_frac", "cf"])
    cn = pick_col(df_b, ["n_grad", "n", "n_pow"])
    cbc = pick_col(df_b, ["BC", "bc"])
    s_a = 1e-3 if "mm" in ca.lower() else 1.0
    s_b = 1e-3 if "mm" in cb.lower() else 1.0
    s_h = 1e-3 if "mm" in ch.lower() else 1.0
    s_d = 1e-3 if "mm" in cd.lower() else 1.0
    X_l, P_l, bc_l = [], [], []
    for _, r in df_b.iterrows():
        a_m, b_m, h_m = float(r[ca]) * s_a, float(r[cb]) * s_b, float(r[ch]) * s_h
        d_m = float(r[cd]) * s_d
        cf, n_g, bc = float(r[ccf]), float(r[cn]), str(r[cbc])
        tc = h_m * cf
        t1, t2, t3, t4 = -0.5 * h_m, -0.5 * tc, 0.5 * tc, 0.5 * h_m
        layers = []
        if t2 > t1 + 1e-12:
            layers.append((t1, t2, E_AL, NU_AL, RHO_AL))
        if cf > 1e-6:
            zs = np.linspace(t2, t3, 21)
            for k in range(20):
                zm = 0.5 * (zs[k] + zs[k + 1])
                vc = ((zm - t2) / (t3 - t2)) ** n_g if n_g > 0 else 1.0
                layers.append((float(zs[k]), float(zs[k + 1]), E_AL + (E_CER - E_AL) * vc, NU_AL, RHO_AL + (RHO_CER - RHO_AL) * vc))
        if t4 > t3 + 1e-12:
            layers.append((t3, t4, E_CER, NU_CER, RHO_CER))
        _, _, _, z0, D_eff, S_voigt, S_exact, m_bar = compute_section_general(layers)
        ar = a_m / b_m
        if bc == "SSSS":
            k_b = min((m / ar + ar / m) ** 2 for m in (1, 2, 3, 4))
            lam = (math.pi / a_m) ** 2 + (math.pi / b_m) ** 2
        else:
            k_b = 10.07 * (0.52 + 0.48 * (1.0 / ar ** 2 + 0.5 * ar ** 2) / 1.5)
            lam = 0.967 * (4.0 * math.pi ** 2 / 3.0) * math.sqrt(3.0 / a_m ** 4 + 3.0 / b_m ** 4 + 2.0 / (a_m ** 2 * b_m ** 2))
        N_cl = k_b * (math.pi ** 2) * D_eff / (b_m ** 2)
        N_pr = (N_cl / (1.0 + N_cl / S_exact)) / 1e3  # kN/m
        f1_pr = (1.0 / (2.0 * math.pi)) * math.sqrt((D_eff * (lam ** 2) / m_bar) / (1.0 + D_eff * lam / S_exact))
        dr = d_m / min(a_m, b_m)
        X_l.append([math.log(a_m), math.log(b_m), math.log(h_m), ar, h_m / min(a_m, b_m),
                    cf, math.log1p(n_g), dr, z0 / h_m, math.log(D_eff / (S_exact * b_m ** 2)),
                    1.0 if bc == "CCCC" else 0.0])
        P_l.append([N_pr, f1_pr])
        bc_l.append(1 if bc == "CCCC" else 0)
    return np.asarray(X_l, dtype=np.float32), np.asarray(P_l, dtype=np.float32), np.asarray(bc_l, dtype=np.int64)


# ==============================================================================
# MAIN EXECUTION
# ==============================================================================
if __name__ == "__main__":
    t0_all = time.time()
    print("=== PHASE U3: CLEAN STRESS TARGETS, UNIFIED 4-MODEL 5x5 CV & LIVE ANSYS OOD AUDIT ===", flush=True)

    df_C = pd.read_csv(os.path.join(str(cfg.RESULTS_DIR), "20_modelC_fine24_dataset.csv"))
    clean_csv = os.path.join(OUT_DIR, "20_modelC_fine24_clean_stress_dataset.csv")
    ood_csv = os.path.join(OUT_DIR, "ood_15plates_ansys_truth.csv")
    corner_csv = os.path.join(OUT_DIR, "cfcf_cfff_corner_exclusion_audit.csv")

    # --------------------------------------------------------------------------
    # PART A & B: ANSYS CLEAN-STRESS AUDIT + 360 CLEAN STRESSES + 15 LIVE OOD
    # --------------------------------------------------------------------------
    if os.path.exists(clean_csv) and os.path.exists(ood_csv) and os.path.exists(corner_csv):
        print("\n[Cache] Reusing verified Phase U3 ANSYS CSVs (360 clean plates + 15 live OOD + CFCF/CFFF audit).", flush=True)
        df_C_clean = pd.read_csv(clean_csv)
        df_ood = pd.read_csv(ood_csv)
    else:
        mapdl = launch_mapdl(
            run_location=WORK_DIR, nproc=2, additional_switches="-smp -m 2048 -db 1024",
            start_timeout=90, override=True, cleanup_on_exit=True,
        )
        print(f"MAPDL Version: {mapdl.version}", flush=True)
        try:
            print("\n=== PART A1: CFCF/CFFF CORNER-EXCLUSION CONVERGENCE AUDIT (Fine-24 vs 0.5 mm, Baseline Model C, 500 N) ===", flush=True)
            c_rows = []
            for bc in ("CFCF", "CFFF"):
                r24 = solve_modelC_clean_stress(mapdl, bc, 100.0, 100.0, 5.0, 0.60, 2.0, 20.0, load_n=500.0, n_div=24)
                r05 = solve_modelC_clean_stress(mapdl, bc, 100.0, 100.0, 5.0, 0.60, 2.0, 20.0, load_n=500.0, esize_override_m=0.0005)
                e_raw = (r24["Raw_Top_Al2O3_MPa"] - r05["Raw_Top_Al2O3_MPa"]) / r05["Raw_Top_Al2O3_MPa"] * 100.0
                e_cln = (r24["Top_Al2O3_clean_MPa"] - r05["Top_Al2O3_clean_MPa"]) / r05["Top_Al2O3_clean_MPa"] * 100.0
                e_rim = (r24["Rim_Al2O3_eqv_MPa"] - r05["Rim_Al2O3_eqv_MPa"]) / r05["Rim_Al2O3_eqv_MPa"] * 100.0
                e_s1  = (r24["Top_Al2O3_s1_clean_MPa"] - r05["Top_Al2O3_s1_clean_MPa"]) / r05["Top_Al2O3_s1_clean_MPa"] * 100.0
                c_rows.append({
                    "BC": bc, "Raw_F24_MPa": round(r24["Raw_Top_Al2O3_MPa"], 3), "Raw_0p5mm_MPa": round(r05["Raw_Top_Al2O3_MPa"], 3), "Raw_err_pct": round(e_raw, 2),
                    "Clean2h_F24_MPa": round(r24["Top_Al2O3_clean_MPa"], 3), "Clean2h_0p5mm_MPa": round(r05["Top_Al2O3_clean_MPa"], 3), "Clean2h_err_pct": round(e_cln, 2),
                    "Clean2h_s1_F24_MPa": round(r24["Top_Al2O3_s1_clean_MPa"], 3), "Clean2h_s1_0p5mm_MPa": round(r05["Top_Al2O3_s1_clean_MPa"], 3), "Clean2h_s1_err_pct": round(e_s1, 2),
                    "Rim_F24_MPa": round(r24["Rim_Al2O3_eqv_MPa"], 3), "Rim_0p5mm_MPa": round(r05["Rim_Al2O3_eqv_MPa"], 3), "Rim_err_pct": round(e_rim, 2),
                })
                print(f"  [{bc}] Raw corner peak: {r24['Raw_Top_Al2O3_MPa']:.2f} vs {r05['Raw_Top_Al2O3_MPa']:.2f} ({e_raw:+.2f}%) -> "
                      f"Clean 2h-excl: {r24['Top_Al2O3_clean_MPa']:.2f} vs {r05['Top_Al2O3_clean_MPa']:.2f} ({e_cln:+.2f}%) | "
                      f"s1: {e_s1:+.2f}% | Rim: {e_rim:+.2f}%", flush=True)
            pd.DataFrame(c_rows).to_csv(corner_csv, index=False)

            print("\n=== PART A2: EXTRACTING CLEAN (2h-CORNER-EXCLUDED) & SIGMA_1 STRESSES FOR ALL 360 MODEL C PLATES ===", flush=True)
            t_ext = time.time()
            df_C_clean = df_C.copy()
            new_cols = {k: [] for k in ("Top_Al2O3_clean_MPa", "Top_Al2O3_s1_clean_MPa", "Bot_Al_clean_MPa",
                                        "Strain_clean_max", "Rim_Al2O3_eqv_MPa", "Rim_Al2O3_s1_MPa")}
            max_w_diff = 0.0
            for idx, r in df_C.iterrows():
                res = solve_modelC_clean_stress(
                    mapdl, str(r["BC"]), float(r["a_mm"]), float(r["b_mm"]), float(r["h_mm"]),
                    float(r["core_frac"]), float(r["n_grad"]), float(r["d_hole_mm"]),
                    load_n=float(r["Load_N"]), n_div=24, run_modal=False,
                )
                wd = abs(res["w_max_mm"] - float(r["w_max_mm"])) / max(float(r["w_max_mm"]), 1e-9) * 100.0
                max_w_diff = max(max_w_diff, wd)
                for k in new_cols:
                    new_cols[k].append(res[k])
                if (idx + 1) % 60 == 0:
                    print(f"  Processed {idx + 1:3d}/360 plates ({time.time() - t_ext:.1f}s, max w_diff={max_w_diff:.3f}%)", flush=True)
            for k, vals in new_cols.items():
                df_C_clean[k] = vals
            df_C_clean.to_csv(clean_csv, index=False)
            print(f"  Saved {clean_csv} (max static deflection diff vs original CSV: {max_w_diff:.4f}%).", flush=True)

            print("\n=== PART B: SOLVING 15 LIVE ANSYS OOD MODEL C PLATES (Extreme Holes, Ultra-Thin h, Extreme a/b) ===", flush=True)
            rng = np.random.default_rng(2026)
            ood_spec = []
            for i in range(15):
                mode = i % 3
                if mode == 0:
                    reg, a_mm, b_mm, h_mm, dr = "OOD_LargeHole", 110.0, 110.0, 5.5, float(rng.uniform(0.48, 0.65))
                elif mode == 1:
                    reg, a_mm, b_mm, h_mm, dr = "OOD_UltraThin", 150.0, 150.0, float(rng.uniform(1.2, 2.0)), 0.20
                else:
                    reg, a_mm, b_mm, h_mm, dr = "OOD_ExtremeAR", float(rng.uniform(210.0, 260.0)), 80.0, 5.0, 0.20
                bc = BC_LIST[i % 6]
                d_mm = dr * min(a_mm, b_mm)
                res = solve_modelC_clean_stress(mapdl, bc, a_mm, b_mm, h_mm, 0.60, 2.0, d_mm, load_n=1000.0, n_div=24, run_modal=True)
                row = {"OOD_Regime": reg, "BC": bc, "a_mm": round(a_mm, 2), "b_mm": round(b_mm, 2), "h_mm": round(h_mm, 3),
                       "core_frac": 0.60, "n_grad": 2.0, "d_hole_mm": round(d_mm, 2), "Load_N": 1000.0}
                row.update(res)
                ood_spec.append(row)
                print(f"  [OOD {i+1:2d}/15 {reg:13s} {bc}] f1={res['f1_Hz']:7.1f} Hz | w={res['w_max_mm']:.4f} mm | "
                      f"s_top_clean={res['Top_Al2O3_clean_MPa']:.1f} MPa (s1={res['Top_Al2O3_s1_clean_MPa']:.1f})", flush=True)
            df_ood = pd.DataFrame(ood_spec)
            df_ood.to_csv(ood_csv, index=False)
        finally:
            mapdl.exit()


    # --------------------------------------------------------------------------
    # PART C1: MORI-TANAKA vs VOIGT MODEL-FORM SENSITIVITY ACROSS ALL 360 PLATES
    # --------------------------------------------------------------------------
    print("\n=== PART C1: MORI-TANAKA vs VOIGT HOMOGENIZATION SENSITIVITY (360 Model C Plates) ===", flush=True)
    df1_shifts, dw_shifts = [], []
    for _, r in df_C_clean.iterrows():
        h_m, cf, ng = float(r["h_mm"]) * 1e-3, float(r["core_frac"]), float(r["n_grad"])
        sv = cfg.compute_layered_section(cfg.build_modelC_layers(h_m, cf, ng, homogenization="voigt"))
        sm = cfg.compute_layered_section(cfg.build_modelC_layers(h_m, cf, ng, homogenization="mori_tanaka"))
        df1_shifts.append((math.sqrt(sm["D_eff"] / sv["D_eff"]) - 1.0) * 100.0)
        dw_shifts.append((sv["D_eff"] / sm["D_eff"] - 1.0) * 100.0)
    print(f"  Mori-Tanaka vs Voigt shift across 360 Model C plates: "
          f"f1 = {np.mean(df1_shifts):+.2f}% [{np.min(df1_shifts):+.2f}%, {np.max(df1_shifts):+.2f}%] | "
          f"w = {np.mean(dw_shifts):+.2f}% [{np.min(dw_shifts):+.2f}%, {np.max(dw_shifts):+.2f}%]", flush=True)

    # --------------------------------------------------------------------------
    # PART C2: UNIFIED 4-MODEL 5x5 STRATIFIED CV (25 FOLDS, MEAN +/- SD)
    # --------------------------------------------------------------------------
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
    cv_csv = os.path.join(OUT_DIR, "unified_4model_5x5_cv.csv")
    if os.path.exists(cv_csv):
        print("\n[Cache] Reusing verified unified_4model_5x5_cv.csv (25 folds across all 4 models).", flush=True)
        df_cv = pd.read_csv(cv_csv)
    else:
        print("\n=== PART C2: UNIFIED 4-MODEL 5x REPEATED 5-FOLD STRATIFIED CV (25 Folds, Identical Physics Inputs) ===", flush=True)
        datasets = [
            ("ModelA_Wax",   pd.read_csv(os.path.join(str(cfg.RESULTS_DIR), "15_modelA_fine24_dataset.csv")),  "A", ["f1_Hz", "w_max_mm", "Stress_MPa", "Strain_max"]),
            ("ModelB1_Wax",  pd.read_csv(os.path.join(str(cfg.RESULTS_DIR), "17_modelB1_fine24_dataset.csv")), "B1",["f1_Hz", "w_max_mm", "Stress_MPa", "Strain_max"]),
            ("ModelB2_Cer",  pd.read_csv(os.path.join(str(cfg.RESULTS_DIR), "17_modelB2_fine24_dataset.csv")), "B2",["f1_Hz", "w_max_mm", "Stress_MPa", "Strain_max"]),
            ("ModelC_Raw",   df_C_clean, "C", ["f1_Hz", "w_max_mm", "Top_Al2O3_MPa", "Bot_Al_MPa", "Strain_max"]),
            ("ModelC_Clean", df_C_clean, "C", ["f1_Hz", "w_max_mm", "Top_Al2O3_clean_MPa", "Bot_Al_clean_MPa", "Strain_clean_max"]),
        ]

        X_colC, P_colC, bc_colC, lr_colC = make_collocation_modelC(320, seed=77)
        rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)

        cv_summary = []
        fold_records = {}
        for name, df_d, kind, tcols in datasets:
            X, P, bc_idx, _ = build_features_and_priors(df_d, kind)
            Y = df_d[tcols].values.astype(np.float32)
            methods = [("Plain_ANN", False, False), ("Mindlin_Prior", True, False)]
            if name == "ModelC_Clean":
                methods.append(("Prior_Plus_Soft", True, True))

            for mname, use_p, use_soft in methods:
                f_mapes, f_r2s = [], []
                per_t_mapes = [[] for _ in tcols]
                for f_id, (tr, te) in enumerate(rskf.split(X, bc_idx)):
                    _, _, _, pred = train_surrogate(
                        X[tr], P[tr], Y[tr], use_priors=use_p, seed=100 + f_id, epochs=800,
                        X_col=X_colC if use_soft else None, P_col=P_colC if use_soft else None,
                        bc_col=bc_colC if use_soft else None, lr_col=lr_colC if use_soft else None,
                        soft_phys=use_soft,
                    )
                    _, yhat = pred(X[te], P[te])
                    t_m = [mean_absolute_percentage_error(Y[te, k], yhat[:, k]) * 100.0 for k in range(Y.shape[1])]
                    t_r = [r2_score(Y[te, k], yhat[:, k]) for k in range(Y.shape[1])]
                    f_mapes.append(float(np.mean(t_m)))
                    f_r2s.append(float(np.mean(t_r)))
                    for k in range(Y.shape[1]):
                        per_t_mapes[k].append(t_m[k])
                fold_records[(name, mname)] = np.array(f_mapes)
                row = {
                    "Dataset": name, "Method": mname, "Folds": 25,
                    "Mean_R2": round(float(np.mean(f_r2s)), 5), "SD_R2": round(float(np.std(f_r2s, ddof=1)), 5),
                    "Mean_MAPE_pct": round(float(np.mean(f_mapes)), 3), "SD_MAPE_pct": round(float(np.std(f_mapes, ddof=1)), 3),
                    "f1_MAPE_mean": round(float(np.mean(per_t_mapes[0])), 3), "f1_MAPE_sd": round(float(np.std(per_t_mapes[0], ddof=1)), 3),
                    "w_MAPE_mean": round(float(np.mean(per_t_mapes[1])), 3), "w_MAPE_sd": round(float(np.std(per_t_mapes[1], ddof=1)), 3),
                    "s1_MAPE_mean": round(float(np.mean(per_t_mapes[2])), 3), "s1_MAPE_sd": round(float(np.std(per_t_mapes[2], ddof=1)), 3),
                }
                cv_summary.append(row)
                print(f"  [{name:12s} | {mname:15s}] R2={row['Mean_R2']:.4f}+/-{row['SD_R2']:.4f} | "
                      f"MAPE={row['Mean_MAPE_pct']:5.2f}+/-{row['SD_MAPE_pct']:.2f}% "
                      f"(f1:{row['f1_MAPE_mean']:.2f}%, w:{row['w_MAPE_mean']:.2f}%, sig:{row['s1_MAPE_mean']:.2f}%)", flush=True)

        # Paired t-test: ModelC_Clean Prior vs Prior+Soft across 25 folds
        t_stat, p_val = ttest_rel(fold_records[("ModelC_Clean", "Mindlin_Prior")],
                                  fold_records[("ModelC_Clean", "Prior_Plus_Soft")])
        t_cln, p_cln = ttest_rel(fold_records[("ModelC_Raw", "Mindlin_Prior")],
                                 fold_records[("ModelC_Clean", "Mindlin_Prior")])
        print(f"  [Paired t-test, 25 folds] Prior vs Prior+Soft: t={t_stat:+.3f}, p={p_val:.4f} | "
              f"Raw vs Clean stress: t={t_cln:+.3f}, p={p_cln:.4e}", flush=True)

        df_cv = pd.DataFrame(cv_summary)
        df_cv.to_csv(os.path.join(OUT_DIR, "unified_4model_5x5_cv.csv"), index=False)

    # --------------------------------------------------------------------------
    # PART C3: BUCKLING 5x5 CV (192 FULL & 30 SPARSE)
    # --------------------------------------------------------------------------
    print("\n=== PART C3: BUCKLING 5x5 STRATIFIED CV (25 Folds, N_train=192 & Sparse N_train=30) ===", flush=True)
    df_bk = pd.read_csv(os.path.join(str(cfg.RESULTS_DIR), "modelC_fine24_buckling_dataset.csv"))
    Xb, Pb, bcb = build_buckling_arrays(df_bk)
    cn_col = pick_col(df_bk, ["N_cr1_kN_m", "N_cr_kN_per_m", "Ncr_kN_per_m", "N_cr_kNm", "Ncr_kNm", "N_cr"])
    cf_col = pick_col(df_bk, ["f1_Hz", "f1", "Freq_Hz"])
    Yb = df_bk[[cn_col, cf_col]].values.astype(np.float32)

    def train_buck_vb(X_tr, P_tr, Y_tr, bc_tr, seed=42, epochs=800):
        torch.manual_seed(seed); np.random.seed(seed)
        mu = X_tr.mean(0, keepdims=True); sd = X_tr.std(0, keepdims=True) + 1e-6
        xt = torch.tensor((X_tr - mu) / sd, dtype=torch.float32)
        lpt = torch.tensor(np.log(np.clip(P_tr, 1e-12, None)), dtype=torch.float32)
        lyt = torch.tensor(np.log(np.clip(Y_tr, 1e-12, None)), dtype=torch.float32)
        bct = torch.tensor(bc_tr, dtype=torch.long)
        dr2 = torch.tensor(X_tr[:, 7] ** 2, dtype=torch.float32)
        mdl = ResMLP(X_tr.shape[1], 2)
        c_vb = nn.Parameter(torch.zeros(2)); d_vb = nn.Parameter(torch.zeros(2))
        opt = torch.optim.AdamW(list(mdl.parameters()) + [c_vb, d_vb], lr=3e-3, weight_decay=2e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
        for _ in range(epochs):
            opt.zero_grad()
            out = mdl(xt)
            loss = torch.mean((lpt + out - lyt) ** 2)
            l_vb = torch.mean(((out[:, 0] - 2.0 * out[:, 1]) - (c_vb[bct] + d_vb[bct] * dr2)) ** 2)
            (loss + 0.10 * l_vb).backward()
            opt.step(); sch.step()
        mdl.eval()
        def pred(Xe, Pe):
            with torch.no_grad():
                ly = torch.tensor(np.log(np.clip(Pe, 1e-12, None)), dtype=torch.float32) + mdl(torch.tensor((Xe - mu) / sd, dtype=torch.float32))
                return ly.numpy(), np.exp(ly.numpy())
        return pred

    bk_cv_rows = []
    bk_folds = {}
    for n_mode in ("Full_192", "Sparse_30"):
        for mname in ("Plain_ANN", "FSDT_Prior", "Prior_Plus_VB"):
            ms = []
            for f_id, (tr, te) in enumerate(rskf.split(Xb, bcb)):
                if n_mode == "Sparse_30":
                    tr_sub, _ = train_test_split(tr, train_size=30, random_state=500 + f_id, stratify=bcb[tr])
                else:
                    tr_sub = tr
                if mname == "Prior_Plus_VB":
                    pred = train_buck_vb(Xb[tr_sub], Pb[tr_sub], Yb[tr_sub], bcb[tr_sub], seed=200 + f_id, epochs=800)
                else:
                    _, _, _, pred = train_surrogate(Xb[tr_sub], Pb[tr_sub], Yb[tr_sub], use_priors=(mname == "FSDT_Prior"), seed=200 + f_id, epochs=800)
                _, yhat = pred(Xb[te], Pb[te])
                ms.append(mean_absolute_percentage_error(Yb[te, 0], yhat[:, 0]) * 100.0)
            bk_folds[(n_mode, mname)] = np.array(ms)
            bk_cv_rows.append({"Regime": n_mode, "Method": mname, "Ncr_MAPE_mean": round(float(np.mean(ms)), 3),
                               "Ncr_MAPE_sd": round(float(np.std(ms, ddof=1)), 3)})
            print(f"  [Buckling {n_mode:9s} | {mname:13s}] N_cr MAPE = {np.mean(ms):.2f} +/- {np.std(ms, ddof=1):.2f}%", flush=True)
        t_vb, p_vb = ttest_rel(bk_folds[(n_mode, "FSDT_Prior")], bk_folds[(n_mode, "Prior_Plus_VB")])
        print(f"    -> Paired t-test ({n_mode}) Prior vs Prior+VB: t={t_vb:+.3f}, p={p_vb:.4f}", flush=True)
    pd.DataFrame(bk_cv_rows).to_csv(os.path.join(OUT_DIR, "buckling_5x5_cv.csv"), index=False)

    # --------------------------------------------------------------------------
    # PART C4: BOOTSTRAP + SPLIT-CONFORMAL ENSEMBLE ON CLEAN MODEL C + LIVE OOD
    # --------------------------------------------------------------------------
    print("\n=== PART C4: 10-MEMBER BOOTSTRAP + SPLIT-CONFORMAL UQ AUDIT ON ID TEST & 15 LIVE ANSYS OOD PLATES ===", flush=True)
    tcols_clean = ["f1_Hz", "w_max_mm", "Top_Al2O3_clean_MPa", "Bot_Al_clean_MPa", "Strain_clean_max"]
    Xc, Pc, bcc, _ = build_features_and_priors(df_C_clean, "C")
    Yc = df_C_clean[tcols_clean].values.astype(np.float32)

    idx_all = np.arange(len(df_C_clean))
    idx_tr, idx_te = train_test_split(idx_all, test_size=72, random_state=42, stratify=bcc)
    idx_fit, idx_cal = train_test_split(idx_tr, test_size=48, random_state=123, stratify=bcc[idx_tr])

    Xo, Po, _, _ = build_features_and_priors(df_ood, "C")
    Yo = df_ood[tcols_clean].values.astype(np.float32)

    n_ens = 10
    rng_b = np.random.default_rng(777)
    cal_lp, te_lp, ood_lp = [], [], []
    members_save = []
    for m_i in range(n_ens):
        # Bootstrap resample training indices (fixes identical-data under-dispersion!)
        boot_idx = rng_b.choice(idx_fit, size=len(idx_fit), replace=True)
        mdl, mu, sd, pred = train_surrogate(Xc[boot_idx], Pc[boot_idx], Yc[boot_idx], use_priors=True, seed=300 + m_i, epochs=1100)
        members_save.append({"state_dict": mdl.state_dict(), "mu": mu, "sd": sd})
        cal_lp.append(pred(Xc[idx_cal], Pc[idx_cal])[0])
        te_lp.append(pred(Xc[idx_te], Pc[idx_te])[0])
        ood_lp.append(pred(Xo, Po)[0])

    cal_lp, te_lp, ood_lp = np.stack(cal_lp), np.stack(te_lp), np.stack(ood_lp)
    cal_mu, cal_sd = cal_lp.mean(0), cal_lp.std(0, ddof=1) + 1e-6
    te_mu,  te_sd  = te_lp.mean(0),  te_lp.std(0, ddof=1) + 1e-6
    ood_mu, ood_sd = ood_lp.mean(0), ood_lp.std(0, ddof=1) + 1e-6

    n_cal = len(idx_cal)
    q_lvl = min(math.ceil((n_cal + 1) * 0.95) / n_cal, 1.0)
    q95 = np.quantile(np.abs(np.log(Yc[idx_cal]) - cal_mu) / cal_sd, q_lvl, axis=0, method="higher")
    cal_scale = q95 / 1.96
    te_sd_cal = te_sd * cal_scale[None, :]
    ood_sd_cal = ood_sd * cal_scale[None, :]

    uq_audit_rows = []
    for k, tnm in enumerate(tcols_clean):
        id_mape = mean_absolute_percentage_error(Yc[idx_te, k], np.exp(te_mu[:, k])) * 100.0
        id_cov = float(np.mean(np.abs(np.log(Yc[idx_te, k]) - te_mu[:, k]) <= 1.96 * te_sd_cal[:, k]) * 100.0)
        ood_mape = mean_absolute_percentage_error(Yo[:, k], np.exp(ood_mu[:, k])) * 100.0
        ood_cov = float(np.mean(np.abs(np.log(Yo[:, k]) - ood_mu[:, k]) <= 1.96 * ood_sd_cal[:, k]) * 100.0)
        id_sig = float(np.mean(te_sd_cal[:, k]) * 100.0)
        ood_sig = float(np.mean(ood_sd_cal[:, k]) * 100.0)
        uq_audit_rows.append({
            "Target": tnm, "ID_MAPE_pct": round(id_mape, 2), "ID_95Cov_pct": round(id_cov, 1), "ID_Mean_Sig_pct": round(id_sig, 2),
            "OOD_True_MAPE_pct": round(ood_mape, 2), "OOD_True_95Cov_pct": round(ood_cov, 1),
            "OOD_Mean_Sig_pct": round(ood_sig, 2), "OOD_to_ID_Sig_Ratio": round(ood_sig / max(id_sig, 1e-6), 2),
        })
        print(f"  [{tnm:20s}] ID: MAPE={id_mape:5.2f}%, 95%Cov={id_cov:5.1f}%, sig={id_sig:4.2f}% | "
              f"LIVE OOD (15): MAPE={ood_mape:6.2f}%, 95%Cov={ood_cov:5.1f}%, sig={ood_sig:5.2f}% ({ood_sig/id_sig:.2f}x)", flush=True)
    df_uq_ood = pd.DataFrame(uq_audit_rows)
    df_uq_ood.to_csv(os.path.join(OUT_DIR, "bootstrap_conformal_id_and_live_ood.csv"), index=False)

    torch.save({
        "members": members_save, "in_dim": int(Xc.shape[1]), "targets": tcols_clean,
        "bc_list": BC_LIST, "cal_scale": cal_scale,
    }, os.path.join(OUT_DIR, "modelC_clean_10boot_conformal_bundle.pt"))

    # --------------------------------------------------------------------------
    # FIGURE 38: UNIFIED 4-MODEL 5x5 CV + LIVE OOD COVERAGE AUDIT
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8))

    mods = ["ModelA_Wax", "ModelB1_Wax", "ModelB2_Cer", "ModelC_Clean"]
    lbls = ["Model A\n(Al/Wax)", "Model B1\n(Graded Wax)", "Model B2\n(Sym Al2O3)", "Model C\n(Clean Stress)"]
    x = np.arange(len(mods))
    w = 0.35
    ann_m = [df_cv[(df_cv["Dataset"] == m) & (df_cv["Method"] == "Plain_ANN")]["Mean_MAPE_pct"].values[0] for m in mods]
    ann_s = [df_cv[(df_cv["Dataset"] == m) & (df_cv["Method"] == "Plain_ANN")]["SD_MAPE_pct"].values[0] for m in mods]
    pri_m = [df_cv[(df_cv["Dataset"] == m) & (df_cv["Method"] == "Mindlin_Prior")]["Mean_MAPE_pct"].values[0] for m in mods]
    pri_s = [df_cv[(df_cv["Dataset"] == m) & (df_cv["Method"] == "Mindlin_Prior")]["SD_MAPE_pct"].values[0] for m in mods]

    ax1.bar(x - w / 2, ann_m, width=w, yerr=ann_s, capsize=4, color="#d62728", alpha=0.85, edgecolor="k", lw=0.6, label="Fair Plain ANN (identical inputs)")
    ax1.bar(x + w / 2, pri_m, width=w, yerr=pri_s, capsize=4, color="#1f77b4", alpha=0.90, edgecolor="k", lw=0.6, label="Mindlin-Prior Residual (S_exact)")
    for i in range(len(mods)):
        ax1.text(x[i] - w / 2, ann_m[i] + ann_s[i] + 0.3, f"{ann_m[i]:.2f}%", ha="center", va="bottom", fontsize=7.8)
        ax1.text(x[i] + w / 2, pri_m[i] + pri_s[i] + 0.3, f"{pri_m[i]:.2f}%", ha="center", va="bottom", fontsize=7.8)
    ax1.set_xticks(x); ax1.set_xticklabels(lbls, fontsize=9.0)
    ax1.set_ylabel("Multi-Target Mean MAPE (%, 5x5 CV Mean +/- SD)", fontsize=9.5)
    ax1.set_title("(a) Unified 4-Model 5x5 Stratified CV (25 Folds)", fontsize=10.3)
    ax1.grid(True, axis="y", ls=":", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=8.3)

    # Panel (b): Live ANSYS OOD verification parity for f1_Hz with 95% conformal error bars
    f1_true = Yo[:, 0]
    f1_pred = np.exp(ood_mu[:, 0])
    f1_lo = f1_pred - np.exp(ood_mu[:, 0] - 1.96 * ood_sd_cal[:, 0])
    f1_hi = np.exp(ood_mu[:, 0] + 1.96 * ood_sd_cal[:, 0]) - f1_pred
    colors_reg = {"OOD_LargeHole": "#e377c2", "OOD_UltraThin": "#2ca02c", "OOD_ExtremeAR": "#ff7f0e"}
    for reg, col in colors_reg.items():
        msk = (df_ood["OOD_Regime"] == reg).values
        ax2.errorbar(f1_true[msk], f1_pred[msk], yerr=[f1_lo[msk], f1_hi[msk]], fmt="o", color=col,
                     ecolor=col, elinewidth=1.4, capsize=3, ms=6, label=reg.replace("_", " "))
    lim = max(f1_true.max(), f1_pred.max()) * 1.12
    ax2.plot([0, lim], [0, lim], "k--", lw=1.2, label="Ideal Parity")
    ax2.set_xlabel("Live ANSYS OOD Fundamental Frequency f1 (Hz)", fontsize=9.5)
    ax2.set_ylabel("Bootstrap-Conformal Predicted f1 +/- 95% CI (Hz)", fontsize=9.5)
    ax2.set_title(f"(b) Live ANSYS 15-Plate OOD Audit (f1 MAPE={df_uq_ood.loc[0,'OOD_True_MAPE_pct']:.1f}%, Cov={df_uq_ood.loc[0,'OOD_True_95Cov_pct']:.0f}%)", fontsize=10.0)
    ax2.grid(True, ls=":", alpha=0.5)
    ax2.legend(loc="upper left", fontsize=8.0)

    fig.suptitle("Phase U3 (ASME V&V 10): Unified 4-Model 5x5 CV, Clean-Stress Retraining & Live ANSYS OOD Audit", fontsize=10.8, y=0.99)
    plt.tight_layout()
    fig38 = os.path.join(FIG_DIR, "fig38_vv_unified_cv_and_ood_audit.png")
    plt.savefig(fig38, dpi=300)
    plt.close(fig)

    print(f"\nCompleted Phase U3 in {(time.time() - t0_all)/60.0:.1f} min.", flush=True)
    print(f"Saved CSVs   -> {OUT_DIR}", flush=True)
    print(f"Saved figure -> {fig38}", flush=True)
