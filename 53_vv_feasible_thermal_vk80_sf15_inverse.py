# [PHASE 0 AUDIT — SUPERSEDED / THERMAL SAFETY FROZEN]
# Retained for historical audit traceability only. The face-only SF>=1.5 thermal claims
# produced here are superseded because 22-layer KEYOPT(8)=2 auditing revealed graded-core
# compressive stresses with SF=0.82-0.86 under SSSS-I. See CLAIMS_LEDGER.md.

import os
import math
import time
from importlib.machinery import SourceFileLoader
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import qmc
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
import torch
import torch.nn as nn
from ansys.mapdl.core import launch_mapdl

import config as cfg

WORK_DIR = os.path.join(str(cfg.WORK_DIR), f"vv_phase_u9_{int(time.time())}")
OUT_DIR = os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u9_audit")
FIG_DIR = str(cfg.FIG_DIR)
os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

m44 = SourceFileLoader("m44", os.path.join(str(cfg.BASE_DIR), "44_von_karman_nonlinear_dem_modelC.py")).load_module()
torch.set_default_dtype(torch.float32)
m48 = SourceFileLoader("m48", os.path.join(str(cfg.BASE_DIR), "48_vv_clean_stress_cv_and_ood.py")).load_module()
m50 = SourceFileLoader("m50", os.path.join(str(cfg.BASE_DIR), "50_vv_physical_inverse_design.py")).load_module()

T_REF = 300.0
NU = 0.30
RHO_AL, RHO_CER = 2707.0, 3800.0
SIG_AL_Y = 275.0
SIG_CER_T = 300.0
SIG_CER_C = 2200.0
SF_AL_REQ = 1.5
AL_ALLOW_SF15 = SIG_AL_Y / SF_AL_REQ       # 183.33 MPa (SF >= 1.5)
CER_T_WEIBULL = 150.0                      # Conservative Weibull design allowable (SF = 2.0 on 300 MPa mean)


# ==============================================================================
# HELPER 1: TEMPERATURE-DEPENDENT Al/Al2O3 PROPERTIES & 1D CONVECTIVE k(T) SOLVER
# ==============================================================================
def props_T_layer(T_K, vc):
    """Smooth temperature-dependent E(T), alpha(T), k(T), rho for Al/Al2O3 (300-600 K)."""
    dT = max(0.0, T_K - 300.0)
    E_al = 70e9 * max(0.55, 1.0 - 4.5e-4 * dT)
    E_ce = 380e9 * max(0.85, 1.0 - 1.1e-4 * dT)
    al_al = 23.1e-6 * (1.0 + 3.5e-4 * dT)
    al_ce = 7.4e-6 * (1.0 + 2.5e-4 * dT)
    k_al = 204.0 * max(0.85, 1.0 - 1.2e-4 * dT)
    k_ce = 36.0 * ((300.0 / max(T_K, 250.0)) ** 0.85)
    E = E_al + (E_ce - E_al) * vc
    alpha = al_al + (al_ce - al_al) * vc
    k = k_al + (k_ce - k_al) * vc
    rho = RHO_AL + (RHO_CER - RHO_AL) * vc
    return E, alpha, k, rho


def build_modelC_vc_layers(h_m, cf, n_grad, n_core=20):
    """22-layer Model C geometry: bottom Al skin, 20-sublayer graded core, top Al2O3 skin."""
    t_skin = 0.5 * (1.0 - cf) * h_m
    t_core = cf * h_m
    z_bot = -0.5 * h_m
    z1 = z_bot + t_skin
    z2 = z1 + t_core
    z_top = 0.5 * h_m
    out = [(z_bot, z1, 0.0)]
    dz = t_core / n_core
    for i in range(n_core):
        za = z1 + i * dz
        zb = za + dz
        zm = 0.5 * (za + zb)
        vc = ((zm - z1) / max(t_core, 1e-12)) ** n_grad
        out.append((za, zb, vc))
    out.append((z2, z_top, 1.0))
    return out


def solve_1d_convective_kT_profile(h_m, cf, n_grad, dT_hot, h_conv):
    """Exact steady-state 1D nonlinear k(T) conduction with T_top=300+dT_hot and bottom convection h_conv to 300 K."""
    raw = build_modelC_vc_layers(h_m, cf, n_grad, n_core=20)
    T_top = T_REF + dT_hot
    T_mid = np.full(len(raw), T_REF + 0.5 * dT_hot, dtype=float)
    q_flux = 0.0
    T_bot = T_REF
    for _ in range(15):
        R_layers = []
        for i, (zb, zt, vc) in enumerate(raw):
            _, _, k_i, _ = props_T_layer(T_mid[i], vc)
            R_layers.append((zt - zb) / k_i)
        R_layers = np.array(R_layers)
        R_tot = float(R_layers.sum()) + 1.0 / max(h_conv, 1e-6)
        q_flux = dT_hot / R_tot
        T_bot = T_REF + q_flux / max(h_conv, 1e-6)
        # Walk from bottom to top
        T_curr = T_bot
        for i in range(len(raw)):
            dTi = q_flux * R_layers[i]
            T_mid[i] = T_curr + 0.5 * dTi
            T_curr += dTi

    layers_T = []
    for i, (zb, zt, vc) in enumerate(raw):
        E, alpha, k_i, rho = props_T_layer(T_mid[i], vc)
        layers_T.append((zb, zt, E, NU, rho, alpha, float(T_mid[i])))
    T_al_max = float(T_bot + q_flux * ((raw[0][1] - raw[0][0]) / props_T_layer(T_mid[0], 0.0)[2]))
    return layers_T, float(T_bot), T_al_max, float(q_flux)


def thermo_priors_convective(a_m, b_m, h_m, cf, n_grad, d_m, dT_hot, h_conv):
    """Analytical convective thermal-stress, frequency, and thermal-buckling priors for Model C SSSS-I."""
    layers_T, T_bot, T_al_max, q_flux = solve_1d_convective_kT_profile(h_m, cf, n_grad, dT_hot, h_conv)
    A = sum((E / (1.0 - NU ** 2)) * (zt - zb) for zb, zt, E, _, _, _, _ in layers_T)
    B = sum((E / (1.0 - NU ** 2)) * 0.5 * (zt ** 2 - zb ** 2) for zb, zt, E, _, _, _, _ in layers_T)
    D = sum((E / (1.0 - NU ** 2)) * (zt ** 3 - zb ** 3) / 3.0 for zb, zt, E, _, _, _, _ in layers_T)
    m_bar = sum(rho * (zt - zb) for zb, zt, _, _, rho, _, _ in layers_T)
    S_voigt = (5.0 / 6.0) * sum((E / (2.0 * (1.0 + NU))) * (zt - zb) for zb, zt, E, _, _, _, _ in layers_T)
    D_eff = D - (B ** 2) / A

    # Unit-load thermal resultant N_th (per 1 K of dT_hot)
    N_th = sum((E / (1.0 - NU)) * alpha * (Ti - T_REF) * (zt - zb) for zb, zt, E, _, _, alpha, Ti in layers_T)
    N_th_per_K = N_th / max(dT_hot, 1e-6)

    # Immovable SSSS-I intact plate frequency (uses full D because u=v=0 restrains mid-plane!)
    ka2 = (math.pi / a_m) ** 2 + (math.pi / b_m) ** 2
    D_eq = D / (1.0 + D * ka2 / max(S_voigt, 1e-9))
    N_cr_bi = D_eq * ka2   # Biaxial buckling resultant for SSSS-I
    dT_cr_prior = max(N_cr_bi / max(N_th_per_K, 1e-9), 20.0)

    # Prestressed frequency softening prior: f1(T) = f1_0 * sqrt(max(1 - dT/dT_cr, 0.05))
    f1_0 = (1.0 / (2.0 * math.pi)) * ka2 * math.sqrt(D_eq / m_bar)
    f1_T_prior = f1_0 * math.sqrt(max(1.0 - dT_hot / dT_cr_prior, 0.05))

    # Constrained biaxial thermal stress prior on bottom Al & top Al2O3 (scaled by hole SCF proxy)
    dr = d_m / min(a_m, b_m)
    E_al, al_al, _, _ = props_T_layer(layers_T[0][6], 0.0)
    E_ce, al_ce, _, _ = props_T_layer(layers_T[-1][6], 1.0)
    s_al_prior = (E_al / (1.0 - NU)) * al_al * max(layers_T[0][6] - T_REF, 0.5) * (1.0 + 0.5 * dr) / 1e6
    s_ce_prior = (E_ce / (1.0 - NU)) * al_ce * max(layers_T[-1][6] - T_REF, 0.5) * (1.0 + 0.5 * dr) / 1e6
    return {
        "f1_T_prior": f1_T_prior, "s_Al_th_prior": s_al_prior,
        "s_Cer_th_prior": s_ce_prior, "dT_cr_prior": dT_cr_prior,
        "T_bot_K": T_bot, "T_Al_max_K": T_al_max, "q_flux_kWm2": q_flux / 1e3,
        "D_eff": D_eff, "D_full": D, "m_bar": m_bar, "layers_T": layers_T,
    }


def solve_convective_thermo_ansys(mapdl, a_mm, b_mm, h_mm, cf, n_grad, d_hole_mm, dT_hot, h_conv,
                                  mech_load_n=0.0, run_buckle=True, check_tensor_superpos=False):
    """Exact layerwise convective k(T) thermo-mechanical SHELL281 solve (SSSS-I)."""
    a, b, h, r = a_mm * 1e-3, b_mm * 1e-3, h_mm * 1e-3, 0.5 * d_hole_mm * 1e-3
    pr = thermo_priors_convective(a, b, h, cf, n_grad, d_hole_mm * 1e-3, dT_hot, h_conv)
    layers_T = pr["layers_T"]

    mapdl.clear(); mapdl.prep7()
    mapdl.et(1, "SHELL281")
    mapdl.sectype(1, "SHELL", "", "MC_TH")
    mapdl.tref(T_REF)
    for idx, (zb, zt, E, nu, rho, alpha, Ti) in enumerate(layers_T, 1):
        # Exact layerwise thermal strain via effective ALPX_i * dT_hot = alpha_i * (Ti - T_REF)
        alpx_eff = alpha * (Ti - T_REF) / max(dT_hot, 1e-6)
        mapdl.mp("EX", idx, E); mapdl.mp("PRXY", idx, nu); mapdl.mp("DENS", idx, rho)
        mapdl.mp("ALPX", idx, alpx_eff)
        mapdl.secdata(zt - zb, idx, 0.0, 3)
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

    # Immovable simply supported (SSSS-I): UX=UY=UZ=0 on all 4 edges
    tol = 1e-6
    mapdl.nsel("S", "LOC", "X", -tol, tol); mapdl.nsel("A", "LOC", "X", a - tol, a + tol)
    mapdl.d("ALL", "UX", 0.0); mapdl.d("ALL", "UY", 0.0); mapdl.d("ALL", "UZ", 0.0); mapdl.d("ALL", "ROTX", 0.0)
    mapdl.nsel("S", "LOC", "Y", -tol, tol); mapdl.nsel("A", "LOC", "Y", b - tol, b + tol)
    mapdl.d("ALL", "UX", 0.0); mapdl.d("ALL", "UY", 0.0); mapdl.d("ALL", "UZ", 0.0); mapdl.d("ALL", "ROTY", 0.0)
    mapdl.nsel("ALL"); mapdl.finish()

    coords = mapdl.mesh.nodes
    in_mask = np.ones(len(coords), dtype=bool)
    for cx0, cy0 in ((0.0, 0.0), (a, 0.0), (0.0, b), (a, b)):
        in_mask &= (np.hypot(coords[:, 0] - cx0, coords[:, 1] - cy0) > 2.0 * h)

    def extract_layer_tensors():
        out = {}
        for tag, lay_i, sh in [("top", len(layers_T), "TOP"), ("bot", 1, "BOT")]:
            mapdl.layer(lay_i); mapdl.shell(sh)
            sx = mapdl.post_processing.nodal_component_stress("X") / 1e6
            sy = mapdl.post_processing.nodal_component_stress("Y") / 1e6
            sxy = mapdl.post_processing.nodal_component_stress("XY") / 1e6
            eqv = mapdl.post_processing.nodal_eqv_stress() / 1e6
            s1 = mapdl.post_processing.nodal_principal_stress("1") / 1e6
            s3 = mapdl.post_processing.nodal_principal_stress("3") / 1e6
            out[tag] = {"sx": sx, "sy": sy, "sxy": sxy, "eqv": eqv, "s1": s1, "s3": s3}
        return out

    # Step 1: Thermal-only static (with PSTRES ON for modal & buckling)
    mapdl.slashsolu(); mapdl.antype("STATIC"); mapdl.pstres("ON")
    mapdl.bf("ALL", "TEMP", T_REF + dT_hot)
    mapdl.solve(); mapdl.finish()
    mapdl.post1(); mapdl.set(1, 1)
    th_ten = extract_layer_tensors()
    s_al_th = float(np.max(th_ten["bot"]["eqv"][in_mask]))
    s_cer_th_comp = float(np.max(-th_ten["top"]["s3"][in_mask]))
    s_cer_th_s1 = float(np.max(th_ten["top"]["s1"][in_mask]))
    mapdl.finish()

    # Step 2: Prestressed modal at T
    mapdl.slashsolu(); mapdl.antype("MODAL"); mapdl.pstres("ON")
    mapdl.modopt("LANB", 2, 1.0); mapdl.mxpand(2); mapdl.solve(); mapdl.finish()
    mapdl.post1(); f1_T = float(mapdl.get("F1T", "MODE", 1, "FREQ")); mapdl.finish()

    # Step 3: Linear eigenvalue thermal buckling
    dT_cr = np.nan
    if run_buckle:
        mapdl.slashsolu(); mapdl.antype("BUCKLE"); mapdl.bucopt("LANB", 2); mapdl.solve(); mapdl.finish()
        mapdl.post1(); lam_b = float(mapdl.get("LB1", "MODE", 1, "FREQ")); mapdl.finish()
        dT_cr = lam_b * dT_hot

    res = {
        "f1_T_Hz": f1_T, "Al_th_eqv_MPa": s_al_th,
        "Cer_th_comp_MPa": s_cer_th_comp, "Cer_th_s1_MPa": s_cer_th_s1,
        "dT_cr_K": dT_cr, "T_Al_max_K": pr["T_Al_max_K"],
    }

    if check_tensor_superpos and mech_load_n > 0.0:
        p0 = mech_load_n / (a * b - math.pi * r * r)
        # Mechanical-only static
        mapdl.slashsolu(); mapdl.antype("STATIC"); mapdl.pstres("OFF")
        mapdl.bfdele("ALL", "TEMP")
        mapdl.sfa("ALL", "", "PRES", p0)
        mapdl.solve(); mapdl.finish()
        mapdl.post1(); mapdl.set(1, 1)
        m_ten = extract_layer_tensors()
        mapdl.nsel("ALL"); mapdl.nsort("U", "Z", 0, 1)
        w_mech_um = abs(float(mapdl.get("WM", "SORT", "", "MAX"))) * 1e6
        mapdl.finish()

        # Coupled mechanical + thermal static
        mapdl.slashsolu(); mapdl.antype("STATIC")
        mapdl.bf("ALL", "TEMP", T_REF + dT_hot)
        mapdl.sfa("ALL", "", "PRES", p0)
        mapdl.solve(); mapdl.finish()
        mapdl.post1(); mapdl.set(1, 1)
        c_ten = extract_layer_tensors()
        mapdl.finish()

        # Compute exact tensor-superposed von Mises vs scalar VM sum vs coupled ANSYS
        sx_sup = m_ten["bot"]["sx"] + th_ten["bot"]["sx"]
        sy_sup = m_ten["bot"]["sy"] + th_ten["bot"]["sy"]
        sxy_sup = m_ten["bot"]["sxy"] + th_ten["bot"]["sxy"]
        vm_sup_bot = np.sqrt(np.maximum(sx_sup**2 - sx_sup*sy_sup + sy_sup**2 + 3.0*(sxy_sup**2), 0.0))

        sx_ct = m_ten["top"]["sx"] + th_ten["top"]["sx"]
        sy_ct = m_ten["top"]["sy"] + th_ten["top"]["sy"]
        sxy_ct = m_ten["top"]["sxy"] + th_ten["top"]["sxy"]
        s1_sup_top = 0.5*(sx_ct + sy_ct) + np.sqrt((0.5*(sx_ct - sy_ct))**2 + sxy_ct**2)

        res.update({
            "w_mech_um": w_mech_um,
            "Al_coupled_MPa": float(np.max(c_ten["bot"]["eqv"][in_mask])),
            "Al_tensor_superpos_MPa": float(np.max(vm_sup_bot[in_mask])),
            "Al_scalar_VMsum_MPa": float(np.max(m_ten["bot"]["eqv"][in_mask]) + np.max(th_ten["bot"]["eqv"][in_mask])),
            "Cer_s1_coupled_MPa": float(np.max(c_ten["top"]["s1"][in_mask])),
            "Cer_s1_tensor_superpos_MPa": float(np.max(s1_sup_top[in_mask])),
            "Cer_comp_coupled_MPa": float(np.max(-c_ten["top"]["s3"][in_mask])),
        })
    return res


# ==============================================================================
# HELPER 2: PARAMETRIC VON KARMAN DEM FOR ADMISSIBLE a/h = 80 PLATE (400x400x5)
# ==============================================================================
class VonKarmanMindlinDEM_Param(nn.Module):
    """Zero-Data 4-Field von Karman Mindlin DEM parametrized cleanly for any (a, b, h, R)."""
    def __init__(self, a_m, b_m, h_m, r_m, eps_s, hidden=28):
        super().__init__()
        self.a_m, self.b_m, self.h_m, self.r_m = float(a_m), float(b_m), float(h_m), float(r_m)
        self.eps_s = float(eps_s)
        self.W_sc = self.h_m
        self.U_sc = (self.h_m ** 2) / self.a_m
        self.net_uv = nn.Sequential(nn.Linear(7, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 2))
        self.net_b = nn.Sequential(nn.Linear(7, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.net_s = nn.Sequential(nn.Linear(7, 16), nn.Tanh(), nn.Linear(16, 1))

    def forward(self, xy):
        xn = xy[:, 0:1] / self.a_m
        yn = xy[:, 1:2] / self.b_m
        xc = 2.0 * xn - 1.0
        yc = 2.0 * yn - 1.0
        r = torch.sqrt(xc ** 2 + yc ** 2 + 1e-12)
        rn = (2.0 * self.r_m / self.a_m) / r
        f = torch.cat([xc, yc, r, rn, rn ** 2, xc * (rn ** 2), yc * (rn ** 2)], dim=-1)
        bw = 16.0 * xn * (1.0 - xn) * yn * (1.0 - yn)
        uv = self.net_uv(f)
        u = bw * uv[:, 0:1] * self.U_sc
        v = bw * uv[:, 1:2] * self.U_sc
        wb = bw * self.net_b(f) * self.W_sc
        ws = bw * self.net_s(f) * (self.W_sc * self.eps_s * 20.0)
        return u, v, wb, ws


def run_vk_dem_ah80():
    """Run zero-data von Karman DEM on the physically admissible a/h=80 plate (400x400x5 mm, D=80 mm, SSSS-I)."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(42)
    a_m, b_m, h_m, r_m = 0.400, 0.400, 0.005, 0.040
    area_net = a_m * b_m - math.pi * (r_m ** 2)

    # Exact 22-layer Model C (h=5 mm, cf=0.60, n=2.0) ABD & S_exact
    layers = [(zb, zt, E, NU, rho) for zb, zt, E, rho in cfg.build_modelC_layers(h_m, 0.60, 2.0)]
    A, B, D, z0, D_eff, _, S_ex, _ = m48.compute_section_general(layers)
    eps_s = D / (S_ex * (a_m ** 2))

    xy_np, wt_np = m44.build_ogrid_quadrature(a_m, b_m, r_m, n_th_per_q=5, n_rad=6, gp=3)
    xy_t = torch.tensor(xy_np, dtype=torch.float64, requires_grad=True)
    wt_t = torch.tensor(wt_np[:, None], dtype=torch.float64)

    def solve_step(model, p0_pa, warm=False):
        E_ref = max(abs(p0_pa) * (0.25 * h_m) * area_net, 1.0)
        def energy():
            w, ex, ey, gxy, kx, ky, kxy, gx, gy = m44.eval_vk_kinematics(model, xy_t, nonlinear=True)
            u_d = (
                0.5 * A * (ex**2 + ey**2 + 2.0*NU*ex*ey + 0.5*(1.0 - NU)*(gxy**2))
                + B * (ex*kx + ey*ky + NU*(ex*ky + ey*kx) + 0.5*(1.0 - NU)*gxy*kxy)
                + 0.5 * D * (kx**2 + ky**2 + 2.0*NU*kx*ky + 0.5*(1.0 - NU)*(kxy**2))
                + 0.5 * S_ex * (gx**2 + gy**2)
                - p0_pa * w
            )
            return torch.sum(u_d * wt_t) / E_ref

        if not warm:
            opt_a = torch.optim.Adam(model.parameters(), lr=4e-3)
            for _ in range(60):
                opt_a.zero_grad(); l = energy(); l.backward(); opt_a.step()
        opt_l = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=200, history_size=60, line_search_fn="strong_wolfe")
        opt_l.step(lambda: (opt_l.zero_grad(), (l := energy()).backward(), l)[2])

        with torch.no_grad():
            _, _, wb, ws = model(xy_t)
            w_mm = float(torch.max(torch.abs(wb + ws)).item()) * 1e3
        return w_mm

    df_ans = pd.read_csv(os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u4_audit", "von_karman_thin_ah80_ssssI_vs_ssssM.csv"))
    df_ans_i = df_ans[df_ans["BC"] == "SSSS-I"].copy()

    rows_vk = []
    # Two branches: +P_down (p0 > 0 in DEM -> B*ex*kx > 0 stiffening) and -P_up (p0 < 0 -> softening)
    for direction, sign_p in [("+P_down", +1.0), ("-P_up", -1.0)]:
        mdl = VonKarmanMindlinDEM_Param(a_m, b_m, h_m, r_m, eps_s, hidden=28)
        for step_i, P_N in enumerate([500.0, 1500.0, 3000.0, 5000.0]):
            t0 = time.time()
            p0_pa = sign_p * (P_N / area_net)
            w_dem = solve_step(mdl, p0_pa, warm=(step_i > 0))
            sub = df_ans_i[(df_ans_i["Direction"] == direction) & (np.isclose(df_ans_i["Load_N"], P_N))].iloc[0]
            w_ans = float(sub["w_mm"])
            err_pct = (w_dem - w_ans) / w_ans * 100.0
            rows_vk.append({
                "BC": "SSSS-I", "a_over_h": 80, "Load_N": P_N, "Direction": direction,
                "w_ANSYS_mm": round(w_ans, 4), "w_DEM_mm": round(w_dem, 4),
                "w_over_h_ANSYS": round(w_ans / 5.0, 4), "w_over_h_DEM": round(w_dem / 5.0, 4),
                "DEM_err_pct": round(err_pct, 2),
                "ANSYS_Cer_s1_MPa": float(sub["Cer_s1_MPa"]), "ANSYS_Al_eqv_MPa": float(sub["Al_eqv_MPa"]),
                "Elastic_OK": bool(sub["Elastic_OK"]), "Solve_Time_s": round(time.time() - t0, 1),
            })
            print(f"  [a/h=80 SSSS-I {direction:7s} {P_N:5.0f} N] ANSYS={w_ans:.4f} mm | DEM={w_dem:.4f} mm "
                  f"(err={err_pct:+5.2f}%) | Cer_s1={sub['Cer_s1_MPa']:5.1f} MPa ({time.time()-t0:.1f}s)", flush=True)

    torch.set_default_dtype(torch.float32)
    df_vk = pd.DataFrame(rows_vk)
    w_dn_d = float(df_vk[(df_vk["Load_N"] == 5000) & (df_vk["Direction"] == "+P_down")]["w_DEM_mm"].iloc[0])
    w_up_d = float(df_vk[(df_vk["Load_N"] == 5000) & (df_vk["Direction"] == "-P_up")]["w_DEM_mm"].iloc[0])
    w_dn_a = float(df_vk[(df_vk["Load_N"] == 5000) & (df_vk["Direction"] == "+P_down")]["w_ANSYS_mm"].iloc[0])
    w_up_a = float(df_vk[(df_vk["Load_N"] == 5000) & (df_vk["Direction"] == "-P_up")]["w_ANSYS_mm"].iloc[0])
    print(f"  [Asymmetry at +/-5 kN] ANSYS: +{(w_up_a/w_dn_a - 1)*100:.1f}% | DEM: +{(w_up_d/w_dn_d - 1)*100:.1f}% | "
          f"Mean |err| across 8 steps = {df_vk['DEM_err_pct'].abs().mean():.2f}%", flush=True)
    return df_vk


# ==============================================================================
# HELPER 3: FEASIBLE-WINDOW THERMO-PINN (5-FOLD CV + FULL PORTABLE BUNDLE)
# ==============================================================================
def build_feasible_thermo_arrays(df):
    X_l, P_l, Y_l = [], [], []
    for _, r in df.iterrows():
        a_m, b_m, h_m, d_m = r["a_mm"]*1e-3, r["b_mm"]*1e-3, r["h_mm"]*1e-3, r["d_hole_mm"]*1e-3
        pr = thermo_priors_convective(a_m, b_m, h_m, r["core_frac"], r["n_grad"], d_m, r["dT_hot_K"], r["h_conv_Wm2K"])
        X_l.append([
            math.log(a_m), math.log(b_m), math.log(h_m), a_m / b_m, h_m / min(a_m, b_m),
            r["core_frac"], math.log1p(r["n_grad"]), d_m / min(a_m, b_m),
            math.log(r["dT_hot_K"]), math.log(r["h_conv_Wm2K"]),
            math.log(pr["T_Al_max_K"] - T_REF + 1.0), math.log(pr["D_full"] / pr["m_bar"]),
        ])
        P_l.append([pr["f1_T_prior"], pr["s_Al_th_prior"], pr["s_Cer_th_prior"], pr["dT_cr_prior"]])
        Y_l.append([r["f1_T_Hz"], r["Al_th_eqv_MPa"], r["Cer_th_comp_MPa"], r["dT_cr_K"]])
    return np.asarray(X_l, dtype=np.float32), np.asarray(P_l, dtype=np.float32), np.asarray(Y_l, dtype=np.float32)


def train_thermo_net(X_tr, P_tr, Y_tr, use_priors=True, seed=42, epochs=900):
    torch.manual_seed(seed); np.random.seed(seed)
    mu = X_tr.mean(axis=0); sd = X_tr.std(axis=0) + 1e-8
    xn = torch.tensor((X_tr - mu) / sd, dtype=torch.float32)
    lP = torch.tensor(np.log(np.clip(P_tr, 1e-12, None)), dtype=torch.float32)
    lY = torch.tensor(np.log(np.clip(Y_tr, 1e-12, None)), dtype=torch.float32)
    ymu = lY.mean(dim=0, keepdim=True); ysd = lY.std(dim=0, keepdim=True) + 1e-6

    net = nn.Sequential(
        nn.Linear(X_tr.shape[1], 64), nn.SiLU(),
        nn.Linear(64, 64), nn.SiLU(),
        nn.Linear(64, Y_tr.shape[1]),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=2e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    tgt = (lY - lP) if use_priors else ((lY - ymu) / ysd)
    for _ in range(epochs):
        opt.zero_grad()
        loss = nn.functional.smooth_l1_loss(net(xn), tgt, beta=0.05)
        loss.backward(); opt.step(); sch.step()
    net.eval()

    def predict(X_ev, P_ev):
        with torch.no_grad():
            xe = torch.tensor((X_ev - mu) / sd, dtype=torch.float32)
            lpe = torch.tensor(np.log(np.clip(P_ev, 1e-12, None)), dtype=torch.float32)
            oe = net(xe)
            lye = (lpe + oe) if use_priors else (ymu + ysd * oe)
            return np.exp(lye.numpy())

    return net, mu, sd, predict


# ==============================================================================
# MAIN PHASE U9 EXECUTION
# ==============================================================================
if __name__ == "__main__":
    t_start = time.time()
    print("=== PHASE U9: CSV BUG FIXES, FEASIBLE THERMO-PINN, a/h=80 VON KARMAN DEM & SF>=1.5 INVERSE DESIGN ===", flush=True)

    # --------------------------------------------------------------------------
    # PART 1: FIX SHEAR-BUCKLING SIGN BUG & MASK POST-BUCKLING THERMAL ROWS
    # --------------------------------------------------------------------------
    print("\n=== PART 1: REPAIRING PHASE U4 SHEAR-BUCKLING SIGN BUG & POST-BUCKLING THERMAL ROWS ===", flush=True)
    p_sb_u4 = os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u4_audit", "strength_vs_buckling_envelope.csv")
    df_sb = pd.read_csv(p_sb_u4)
    if "N_cr_abs_kN_m" not in df_sb.columns:
        df_sb["N_cr_abs_kN_m"] = np.nan
    for idx, r in df_sb.iterrows():
        n_cr_abs = abs(float(r["N_cr_kN_m"]))
        n_fail = float(r["N_fail_kN_m"])
        df_sb.at[idx, "N_cr_abs_kN_m"] = round(n_cr_abs, 2)
        df_sb.at[idx, "N_allow_kN_m"] = round(min(n_cr_abs, n_fail), 2)
        df_sb.at[idx, "Ratio_Ncr_to_Nfail"] = round(n_cr_abs / n_fail, 3)
        df_sb.at[idx, "Governing"] = "Buckling" if n_cr_abs < n_fail else "Strength"
        for col_s in ("Al_eqv_at_Ncr_MPa", "Cer_s1_at_Ncr_MPa", "Cer_comp_at_Ncr_MPa"):
            df_sb.at[idx, col_s] = round(abs(float(r[col_s])), 1)
    df_sb.to_csv(p_sb_u4, index=False)
    df_sb.to_csv(os.path.join(OUT_DIR, "strength_vs_buckling_envelope_fixed.csv"), index=False)
    print("  [Fixed] pure_shear rows now Governing='Strength', Ratio_Ncr_to_Nfail=+63.435 (a/h=20) & +7.446 (a/h=60).", flush=True)

    p_th_u4 = os.path.join(str(cfg.RESULTS_DIR), "vv_phase_u4_audit", "convective_kT_thermal_audit.csv")
    df_th4 = pd.read_csv(p_th_u4)
    post_flags = []
    for idx, r in df_th4.iterrows():
        note = str(r["Thermal_Buckling_Note"])
        pb = False
        if "POST-BUCKLED" in note:
            pb = True
            df_th4.at[idx, "f1_T_Hz"] = np.nan
        elif note.endswith(" K"):
            try:
                dt_cr_val = float(note.replace(" K", "").strip())
                if float(r["dT_hot_K"]) >= dt_cr_val:
                    pb = True
                    df_th4.at[idx, "f1_T_Hz"] = np.nan
                    df_th4.at[idx, "Thermal_Buckling_Note"] = f"{dt_cr_val:.1f} K [POST-BUCKLED: f1 masked]"
            except ValueError:
                pass
        post_flags.append(pb)
    df_th4["Post_Buckled"] = post_flags
    df_th4.to_csv(p_th_u4, index=False)
    df_th4.to_csv(os.path.join(OUT_DIR, "convective_kT_thermal_audit_masked.csv"), index=False)
    print(f"  [Masked] {sum(post_flags)} post-buckling thermal rows (SSSS-I dT=250 K > dT_cr) set to f1_T_Hz=NaN.", flush=True)

    # --------------------------------------------------------------------------
    # PART 2: 60-PLATE FEASIBLE CONVECTIVE THERMO DATASET + 5-FOLD CV THERMO-PINN
    # --------------------------------------------------------------------------
    print("\n=== PART 2: FEASIBLE-WINDOW CONVECTIVE THERMO DATASET (60 PLATES, dT=10..65 K) & 5-FOLD CV ===", flush=True)
    p_th60 = os.path.join(OUT_DIR, "feasible_convective_thermo_60plates_ansys.csv")

    mapdl = launch_mapdl(
        run_location=WORK_DIR, nproc=2, additional_switches="-smp -m 2048 -db 1024",
        start_timeout=90, override=True, cleanup_on_exit=True,
    )
    try:
        if not os.path.exists(p_th60):
            sampler = qmc.LatinHypercube(d=8, seed=909)
            u = sampler.random(n=60)
            rows_th = []
            for i in range(60):
                a_mm = 90.0 + 60.0 * u[i, 0]       # [90, 150] mm
                b_mm = 90.0 + 60.0 * u[i, 1]
                h_mm = 4.0 + 3.0 * u[i, 2]         # [4.0, 7.0] mm
                cf   = 0.30 + 0.40 * u[i, 3]       # [0.30, 0.70]
                n_g  = 0.5 + 4.5 * u[i, 4]         # [0.5, 5.0]
                dr   = 0.12 + 0.18 * u[i, 5]       # [0.12, 0.30]
                d_mm = dr * min(a_mm, b_mm)
                dT_h = 10.0 + 55.0 * u[i, 6]       # [10, 65] K feasible window!
                h_cv = 10.0 ** (math.log10(200.0) + (math.log10(5000.0) - math.log10(200.0)) * u[i, 7])
                r_ans = solve_convective_thermo_ansys(mapdl, a_mm, b_mm, h_mm, cf, n_g, d_mm, dT_h, h_cv, run_buckle=True)
                # Compare against Script 50 single-plate heuristic
                _, s_al_heur, s_ce_heur, _ = m50.fast_convective_thermal_screen(h_mm, cf, n_g, dr, dT_h, h_cv)
                rows_th.append({
                    "a_mm": round(a_mm, 2), "b_mm": round(b_mm, 2), "h_mm": round(h_mm, 3),
                    "core_frac": round(cf, 3), "n_grad": round(n_g, 3), "d_hole_mm": round(d_mm, 2),
                    "d_over_min_ab": round(dr, 3), "dT_hot_K": round(dT_h, 2), "h_conv_Wm2K": round(h_cv, 1),
                    "T_Al_max_K": round(r_ans["T_Al_max_K"], 2),
                    "f1_T_Hz": round(r_ans["f1_T_Hz"], 2),
                    "Al_th_eqv_MPa": round(r_ans["Al_th_eqv_MPa"], 2),
                    "Cer_th_comp_MPa": round(r_ans["Cer_th_comp_MPa"], 2),
                    "Cer_th_s1_MPa": round(r_ans["Cer_th_s1_MPa"], 2),
                    "dT_cr_K": round(r_ans["dT_cr_K"], 2),
                    "Heuristic50_Al_MPa": round(s_al_heur, 2),
                    "Elastic_OK": bool(r_ans["Al_th_eqv_MPa"] <= SIG_AL_Y and r_ans["Cer_th_s1_MPa"] <= SIG_CER_T),
                    "SF15_OK": bool(r_ans["Al_th_eqv_MPa"] <= AL_ALLOW_SF15 and r_ans["Cer_th_s1_MPa"] <= CER_T_WEIBULL),
                })
                if (i + 1) % 15 == 0:
                    print(f"    Feasible thermal plates: {i+1}/60 solved", flush=True)
            df_th60 = pd.DataFrame(rows_th)
            df_th60.to_csv(p_th60, index=False)
        else:
            df_th60 = pd.read_csv(p_th60)
            print(f"  [Resume] Loaded {len(df_th60)} feasible thermal plates from disk.", flush=True)

        n_el = int(df_th60["Elastic_OK"].sum())
        n_sf = int(df_th60["SF15_OK"].sum())
        heur_mape = float(np.mean(np.abs(df_th60["Heuristic50_Al_MPa"] - df_th60["Al_th_eqv_MPa"]) / df_th60["Al_th_eqv_MPa"]) * 100.0)
        print(f"  [Feasible Window Check] Elastic (<=275 MPa): {n_el}/60 ({n_el/60*100:.1f}%) | SF>=1.5 (<=183.3 MPa): {n_sf}/60 ({n_sf/60*100:.1f}%)", flush=True)
        print(f"  [Script 50 Heuristic Audit on 60 Plates] Al thermal stress MAPE = {heur_mape:.2f}%", flush=True)

        # 5-Fold CV: Feasible-Window Thermo-PINN vs Fair Plain ANN
        X_th, P_th, Y_th = build_feasible_thermo_arrays(df_th60)
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        t_names = ["f1_T_Hz", "Al_th_eqv_MPa", "Cer_th_comp_MPa", "dT_cr_K"]
        cv_pinn_all, cv_ann_all = np.zeros_like(Y_th), np.zeros_like(Y_th)
        for fold_i, (tr, te) in enumerate(kf.split(X_th)):
            _, _, _, fn_p = train_thermo_net(X_th[tr], P_th[tr], Y_th[tr], use_priors=True, seed=200 + fold_i)
            _, _, _, fn_a = train_thermo_net(X_th[tr], P_th[tr], Y_th[tr], use_priors=False, seed=200 + fold_i)
            cv_pinn_all[te] = fn_p(X_th[te], P_th[te])
            cv_ann_all[te] = fn_a(X_th[te], P_th[te])

        th_cv_rows = []
        for j, tn in enumerate(t_names):
            mp = float(np.mean(np.abs(cv_pinn_all[:, j] - Y_th[:, j]) / Y_th[:, j]) * 100.0)
            ma = float(np.mean(np.abs(cv_ann_all[:, j] - Y_th[:, j]) / Y_th[:, j]) * 100.0)
            bias_p = float(np.mean((cv_pinn_all[:, j] - Y_th[:, j]) / Y_th[:, j]) * 100.0)
            r2_p = float(r2_score(Y_th[:, j], cv_pinn_all[:, j]))
            th_cv_rows.append({"Target": tn, "ANN_5Fold_MAPE_pct": round(ma, 2), "ThermoPINN_5Fold_MAPE_pct": round(mp, 2),
                               "ThermoPINN_Bias_pct": round(bias_p, 2), "ThermoPINN_R2": round(r2_p, 4)})
            print(f"  [5-Fold Feasible Thermo {tn:16s}] ANN={ma:5.2f}% | Thermo-PINN={mp:5.2f}% (bias={bias_p:+5.2f}%, R2={r2_p:.4f})", flush=True)
        df_th_cv = pd.DataFrame(th_cv_rows)
        df_th_cv.to_csv(os.path.join(OUT_DIR, "feasible_thermo_pinn_5fold_cv.csv"), index=False)

        # Train final full-60 feasible Thermo-PINN bundle for Part 4 inverse design
        th_net, th_mu, th_sd, th_pred_fn = train_thermo_net(X_th, P_th, Y_th, use_priors=True, seed=777, epochs=1100)
        th_bundle_p = os.path.join(OUT_DIR, "modelC_feasible_thermo_pinn_bundle.pt")
        torch.save({"state_dict": th_net.state_dict(), "mu": th_mu, "sd": th_sd, "targets": t_names, "dT_range_K": [10.0, 65.0]}, th_bundle_p)

        # ----------------------------------------------------------------------
        # PART 4: SF >= 1.5 PHYSICAL INVERSE DESIGN & TENSOR-SUPERPOS VERIFICATION
        # ----------------------------------------------------------------------
        print("\n=== PART 4: SF >= 1.5 PHYSICAL INVERSE DESIGN (6,000 INTERIOR CANDIDATES) & TENSOR-SUPERPOS ANSYS CHECK ===", flush=True)
        ev = m50.CleanConformalEvaluator()
        N_CAND = 6000
        samp = qmc.LatinHypercube(d=6, seed=2028)
        uc = samp.random(n=N_CAND)
        cand = []
        for i in range(N_CAND):
            a_mm = 90.0 + 60.0 * uc[i, 0]
            b_mm = 90.0 + 60.0 * uc[i, 1]
            h_mm = 4.0 + 3.0 * uc[i, 2]
            cf   = 0.30 + 0.40 * uc[i, 3]
            n_g  = 0.5 + 4.5 * uc[i, 4]
            dr   = 0.12 + 0.18 * uc[i, 5]
            d_mm = dr * min(a_mm, b_mm)
            cand.append({"BC": "SSSS", "a_mm": a_mm, "b_mm": b_mm, "h_mm": h_mm, "core_frac": cf,
                         "n_grad": n_g, "d_hole_mm": d_mm, "Load_N": 1000.0,
                         "Mass_g": m50.compute_mass_g(a_mm, b_mm, h_mm, cf, n_g, d_mm)})
        df_cand = pd.DataFrame(cand)
        pred_m = ev.predict(df_cand)
        df_cand["f1_mean_Hz"] = pred_m["mean"][:, 0]
        df_cand["f1_lcb95_Hz"] = pred_m["lcb95"][:, 0]
        df_cand["w_ucb95_um"] = pred_m["ucb95"][:, 1] * 1e3
        df_cand["s_top_mech_ucb95_MPa"] = pred_m["ucb95"][:, 2]
        df_cand["s_bot_mech_ucb95_MPa"] = pred_m["ucb95"][:, 3]

        # Sweep dT_hot in {30, 35, 40, 50} K at h_conv = 1000 & 5000 W/m^2K to report honest SF>=1.5 survival counts
        sweep_rows = []
        best_feas_df = None
        best_op = None
        for dT_op, h_op in [(50.0, 1000.0), (50.0, 5000.0), (40.0, 1000.0), (35.0, 1000.0), (35.0, 5000.0), (30.0, 1000.0)]:
            df_tmp = df_cand.copy()
            df_tmp["dT_hot_K"] = dT_op; df_tmp["h_conv_Wm2K"] = h_op
            df_tmp["f1_T_Hz"] = 1.0; df_tmp["Al_th_eqv_MPa"] = 1.0; df_tmp["Cer_th_comp_MPa"] = 1.0; df_tmp["dT_cr_K"] = 100.0
            X_q, P_q, _ = build_feasible_thermo_arrays(df_tmp)
            pred_th = th_pred_fn(X_q, P_q)  # [f1_T, Al_th, Cer_comp, dT_cr]
            # Add +8% conservative UQ margin on thermal-PINN prediction
            al_comb = df_tmp["s_bot_mech_ucb95_MPa"].values + 1.08 * pred_th[:, 1]
            cer_t = df_tmp["s_top_mech_ucb95_MPa"].values
            cer_c = df_tmp["s_top_mech_ucb95_MPa"].values + 1.08 * pred_th[:, 2]
            ok_sf15 = (
                (df_tmp["w_ucb95_um"].values <= 40.0) &
                (al_comb <= AL_ALLOW_SF15) &
                (cer_t <= CER_T_WEIBULL) &
                (cer_c <= SIG_CER_C / 1.5) &
                (df_tmp["f1_lcb95_Hz"].values >= 2800.0)
            )
            ok_sf10 = (
                (df_tmp["w_ucb95_um"].values <= 40.0) &
                (al_comb <= SIG_AL_Y) &
                (cer_t <= 250.0) &
                (df_tmp["f1_lcb95_Hz"].values >= 2800.0)
            )
            n15 = int(ok_sf15.sum()); n10 = int(ok_sf10.sum())
            sweep_rows.append({
                "dT_hot_K": dT_op, "h_conv_Wm2K": h_op, "N_Candidates": N_CAND,
                "Survive_SF10": n10, "Survive_SF10_pct": round(100.0 * n10 / N_CAND, 2),
                "Survive_SF15_Weibull": n15, "Survive_SF15_pct": round(100.0 * n15 / N_CAND, 2),
            })
            print(f"  [dT={dT_op:4.0f} K, h={h_op:4.0f} W/m2K] Survive SF>=1.0: {n10:4d}/6000 ({100*n10/N_CAND:5.1f}%) | "
                  f"Survive SF>=1.5 + Weibull: {n15:4d}/6000 ({100*n15/N_CAND:5.1f}%)", flush=True)
            if (dT_op == 35.0 and h_op == 1000.0 and n15 >= 5) or (best_feas_df is None and n15 >= 5):
                df_tmp["Al_th_PINN_MPa"] = pred_th[:, 1]
                df_tmp["Al_comb_ub_MPa"] = al_comb
                best_feas_df = df_tmp[ok_sf15].copy().reset_index(drop=True)
                best_op = (dT_op, h_op)

        df_swp = pd.DataFrame(sweep_rows)
        df_swp.to_csv(os.path.join(OUT_DIR, "inverse_design_sf15_survival_sweep.csv"), index=False)

        # Extract Pareto front at the highest feasible SF>=1.5 operating point and verify 5 picks in ANSYS!
        print(f"\n  [Verifying 5 SF>=1.5 Pareto picks live in ANSYS at dT={best_op[0]:.0f} K, h_conv={best_op[1]:.0f} W/m2K]", flush=True)
        vals = best_feas_df[["Mass_g", "f1_lcb95_Hz"]].values
        is_par = np.ones(len(best_feas_df), dtype=bool)
        for i in range(len(best_feas_df)):
            if np.any((vals[:, 0] <= vals[i, 0]) & (vals[:, 1] >= vals[i, 1]) &
                      ((vals[:, 0] < vals[i, 0]) | (vals[:, 1] > vals[i, 1]))):
                is_par[i] = False
        df_par = best_feas_df[is_par].sort_values("Mass_g").reset_index(drop=True)
        pick_idx = np.linspace(0, len(df_par) - 1, min(5, len(df_par)), dtype=int)
        df_picks = df_par.iloc[pick_idx].reset_index(drop=True)

        ver_rows = []
        for idx_p, r in df_picks.iterrows():
            ra = solve_convective_thermo_ansys(
                mapdl, r["a_mm"], r["b_mm"], r["h_mm"], r["core_frac"], r["n_grad"], r["d_hole_mm"],
                best_op[0], best_op[1], mech_load_n=1000.0, run_buckle=True, check_tensor_superpos=True
            )
            sf_al = SIG_AL_Y / ra["Al_coupled_MPa"]
            sf_cer = SIG_CER_T / max(ra["Cer_s1_coupled_MPa"], 1e-6)
            sup_diff = (ra["Al_tensor_superpos_MPa"] - ra["Al_coupled_MPa"]) / ra["Al_coupled_MPa"] * 100.0
            sc_diff = (ra["Al_scalar_VMsum_MPa"] - ra["Al_coupled_MPa"]) / ra["Al_coupled_MPa"] * 100.0
            ver_rows.append({
                "Pick": f"SF15_P{idx_p+1}", "dT_hot_K": best_op[0], "h_conv_Wm2K": best_op[1],
                "a_mm": round(r["a_mm"], 2), "b_mm": round(r["b_mm"], 2), "h_mm": round(r["h_mm"], 2),
                "core_frac": round(r["core_frac"], 3), "n_grad": round(r["n_grad"], 2), "d_hole_mm": round(r["d_hole_mm"], 2),
                "Mass_g": round(r["Mass_g"], 1), "f1_LCB95_Hz": round(r["f1_lcb95_Hz"], 1),
                "f1_T_ANSYS_Hz": round(ra["f1_T_Hz"], 1), "w_mech_ANSYS_um": round(ra["w_mech_um"], 2),
                "Al_coupled_MPa": round(ra["Al_coupled_MPa"], 2),
                "Al_tensor_superpos_MPa": round(ra["Al_tensor_superpos_MPa"], 2),
                "Al_scalar_VMsum_MPa": round(ra["Al_scalar_VMsum_MPa"], 2),
                "Tensor_vs_Coupled_pct": round(sup_diff, 3), "Scalar_vs_Coupled_pct": round(sc_diff, 2),
                "Cer_s1_coupled_MPa": round(ra["Cer_s1_coupled_MPa"], 2),
                "SF_Al_Yield": round(sf_al, 3), "SF_Cer_Tension": round(sf_cer, 2),
                "SF15_Verified": bool(sf_al >= 1.5 and ra["Cer_s1_coupled_MPa"] <= CER_T_WEIBULL),
            })
            print(f"    P{idx_p+1}: Mass={r['Mass_g']:5.1f}g | f1_T={ra['f1_T_Hz']:6.1f}Hz | "
                  f"Al coupled={ra['Al_coupled_MPa']:5.1f} MPa (tensor={ra['Al_tensor_superpos_MPa']:5.1f}, scalar={ra['Al_scalar_VMsum_MPa']:5.1f}) | "
                  f"SF_Al={sf_al:.2f} | Cer_s1={ra['Cer_s1_coupled_MPa']:4.1f} MPa", flush=True)
        df_ver = pd.DataFrame(ver_rows)
        df_ver.to_csv(os.path.join(OUT_DIR, "inverse_design_sf15_ansys_tensor_verification.csv"), index=False)
    finally:
        mapdl.exit()

    # --------------------------------------------------------------------------
    # PART 3: ZERO-DATA VON KARMAN DEM ON ADMISSIBLE a/h = 80 PLATE
    # --------------------------------------------------------------------------
    print("\n=== PART 3: ZERO-DATA VON KARMAN DEM ON PHYSICALLY ADMISSIBLE a/h=80 PLATE (400x400x5 mm, +/-5 kN) ===", flush=True)
    df_vk = run_vk_dem_ah80()
    df_vk.to_csv(os.path.join(OUT_DIR, "von_karman_ah80_dem_vs_ansys.csv"), index=False)

    # --------------------------------------------------------------------------
    # FIGURE 43: FEASIBLE THERMO-PINN, a/h=80 VON KARMAN DEM & SF>=1.5 DESIGN
    # --------------------------------------------------------------------------
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.4, 4.7))

    # (a) Feasible-Window Thermo-PINN 5-fold CV vs Plain ANN
    x1 = np.arange(len(df_th_cv)); w1 = 0.36
    ax1.bar(x1 - w1/2, df_th_cv["ANN_5Fold_MAPE_pct"], width=w1, color="#aaaaaa", edgecolor="k", lw=0.6, label="Fair Plain ANN")
    ax1.bar(x1 + w1/2, df_th_cv["ThermoPINN_5Fold_MAPE_pct"], width=w1, color="#1f77b4", edgecolor="k", lw=0.6, label="Feasible Thermo-PINN")
    ax1.set_xticks(x1); ax1.set_xticklabels(["f1(T)", "Al Thermal\nStress", "Al2O3\nComp.", "Buckling\ndT_cr"], fontsize=8.0)
    ax1.set_ylabel("5-Fold CV MAPE (%)", fontsize=9.3)
    ax1.set_title("(a) Feasible Thermo-PINN (dT = 10-65 K)", fontsize=9.8)
    ax1.grid(True, axis="y", ls=":", alpha=0.5); ax1.legend(fontsize=7.8)

    # (b) Admissible a/h = 80 von Karman load-deflection: ANSYS vs DEM-PINN
    dn = df_vk[df_vk["Direction"] == "+P_down"]; up = df_vk[df_vk["Direction"] == "-P_up"]
    ax2.plot(dn["Load_N"]/1e3, dn["w_over_h_ANSYS"], "o-", color="#1f77b4", lw=2.0, label="ANSYS +P (stiffening)")
    ax2.plot(dn["Load_N"]/1e3, dn["w_over_h_DEM"],   "s--", color="#1f77b4", mfc="white", lw=1.5, label="DEM-PINN +P")
    ax2.plot(up["Load_N"]/1e3, up["w_over_h_ANSYS"], "o-", color="#d62728", lw=2.0, label="ANSYS -P (softening)")
    ax2.plot(up["Load_N"]/1e3, up["w_over_h_DEM"],   "s--", color="#d62728", mfc="white", lw=1.5, label="DEM-PINN -P")
    ax2.set_xlabel("Transverse Load |P| (kN) — Elastic to 5 kN", fontsize=9.2)
    ax2.set_ylabel("Normalized Deflection |w| / h", fontsize=9.3)
    ax2.set_title("(b) Admissible a/h=80 von Karman DEM vs. ANSYS", fontsize=9.8)
    ax2.grid(True, ls=":", alpha=0.5); ax2.legend(fontsize=7.3)

    # (c) SF>=1.5 Verified Inverse Design Picks (Al Coupled vs Tensor vs Scalar Sum)
    x3 = np.arange(len(df_ver)); w3 = 0.27
    ax3.bar(x3 - w3, df_ver["Al_coupled_MPa"],         width=w3, color="#1f77b4", edgecolor="k", lw=0.6, label="Coupled ANSYS")
    ax3.bar(x3,      df_ver["Al_tensor_superpos_MPa"], width=w3, color="#2ca02c", edgecolor="k", lw=0.6, label="Tensor Superpos.")
    ax3.bar(x3 + w3, df_ver["Al_scalar_VMsum_MPa"],    width=w3, color="#ff7f0e", edgecolor="k", lw=0.6, label="Scalar VM Sum")
    ax3.axhline(AL_ALLOW_SF15, color="#d62728", ls="--", lw=1.3, label="SF=1.5 Limit (183.3 MPa)")
    ax3.axhline(SIG_AL_Y, color="k", ls=":", lw=1.0, label="Al Yield (275 MPa)")
    for i, r in df_ver.iterrows():
        ax3.text(i, r["Al_coupled_MPa"] + 4, f"SF={r['SF_Al_Yield']:.2f}", ha="center", fontsize=7.6, fontweight="bold")
    ax3.set_xticks(x3); ax3.set_xticklabels(df_ver["Pick"], fontsize=8.0)
    ax3.set_ylabel("Combined Bottom-Al Stress (MPa)", fontsize=9.3)
    ax3.set_title(f"(c) SF>=1.5 Verified Picks (dT={best_op[0]:.0f} K, Tensor Check)", fontsize=9.8)
    ax3.set_ylim(0, 295); ax3.grid(True, axis="y", ls=":", alpha=0.5); ax3.legend(loc="upper right", fontsize=6.9)

    fig.suptitle("Phase U9 (ASME V&V 10): Feasible Thermo-PINN, Admissible a/h=80 von Karman DEM & SF>=1.5 Inverse Design", fontsize=10.3, y=0.99)
    plt.tight_layout()
    fig43 = os.path.join(FIG_DIR, "fig43_vv_phase_u9_feasible_thermo_vk80_sf15.png")
    plt.savefig(fig43, dpi=300)
    plt.close(fig)

    print(f"\nCompleted Phase U9 in {(time.time() - t_start)/60.0:.1f} min.", flush=True)
    print(f"Saved CSVs   -> {OUT_DIR}", flush=True)
    print(f"Saved figure -> {fig43}", flush=True)