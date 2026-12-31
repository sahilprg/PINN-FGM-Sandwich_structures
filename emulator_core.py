"""
ANSYS-Free Physics-Informed Structural Design Emulator Core (emulator_core.py).
- Zero ANSYS/PyMAPDL imports.
- Strictly uses torch.load(..., weights_only=True) with SHA-256 manifest verification.
- Enforces hard VERIFIED_DOMAIN_MODELC rejection gates (no silent clipping).
- Reconstructs complex 2-mode FRF (Mode 1 + symmetric Mode 6 at 5.102 * f1).
"""
import os
import json
import math
import hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

import config as cfg

BC_LIST = ["CCCC", "SCSC", "CSCS", "SSSS", "CFCF", "CFFF"]
SAFE_BUNDLE_DIR = cfg.RESULTS_DIR / "safe_bundles"
E_AL, NU_AL, RHO_AL = cfg.MATERIAL_LIMITS["Al_E_Pa"], cfg.MATERIAL_LIMITS["Al_nu"], cfg.MATERIAL_LIMITS["Al_rho"]
E_CER, NU_CER, RHO_CER = cfg.MATERIAL_LIMITS["Al2O3_E_Pa"], cfg.MATERIAL_LIMITS["Al2O3_nu"], cfg.MATERIAL_LIMITS["Al2O3_rho"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest(bundle_dir: Path = SAFE_BUNDLE_DIR) -> dict:
    mpath = bundle_dir / "manifest.sha256.json"
    if not mpath.exists():
        raise FileNotFoundError(f"Missing bundle integrity manifest: {mpath}")
    with open(mpath, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    for rel_name, expected_hex in manifest["files"].items():
        fp = bundle_dir / rel_name
        if not fp.exists():
            raise FileNotFoundError(f"Missing safe bundle file: {fp}")
        actual = sha256_file(fp)
        if actual != expected_hex:
            raise ValueError(f"SHA-256 mismatch on {rel_name}: expected {expected_hex}, got {actual}")
    return manifest


class ResMLP(nn.Module):
    def __init__(self, in_dim: int = 17, out_dim: int = 5):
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


def make_feasible_thermo_net(in_dim: int = 12, out_dim: int = 4) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, 64), nn.SiLU(),
        nn.Linear(64, 64), nn.SiLU(),
        nn.Linear(64, out_dim),
    )


class StepODEPINN(nn.Module):
    """Pure-physics Hard-IC ODE-PINN for unit step: y'' + 2*zeta*y' + y = 1, y(0)=y'(0)=0."""
    def __init__(self, tau_max: float = 22.0, hidden: int = 48):
        super().__init__()
        self.tau_max = float(tau_max)
        self.net = nn.Sequential(
            nn.Linear(6, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, tau, zeta):
        feats = torch.cat([
            tau / self.tau_max, (zeta - 0.03) / 0.025, tau * zeta,
            torch.sin(tau), torch.cos(tau), torch.sin(2.0 * tau),
        ], dim=-1)
        return ((1.0 - torch.exp(-tau)) ** 2) * (1.0 + self.net(feats))

    def predict_full(self, tau_eval, zeta_val):
        with torch.no_grad():
            t_t = torch.tensor(np.asarray(tau_eval, dtype=np.float32).reshape(-1, 1))
            return self.forward(t_t, torch.full_like(t_t, float(zeta_val))).numpy().ravel()


class ParametricPulseODEPINN(nn.Module):
    """Pure-physics Hard-IC ODE-PINN on u=tau/tau_d in [0,1] + exact C^1 free-decay continuation."""
    def __init__(self, hidden: int = 40):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(8, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward_forced(self, u, zeta, td_ratio):
        tau_d = 2.0 * math.pi * td_ratio
        tau = u * tau_d
        feats = torch.cat([
            u, tau / 15.0, (zeta - 0.03) / 0.025, (td_ratio - 1.0) / 0.75,
            tau * zeta, torch.sin(tau), torch.cos(tau), torch.sin(math.pi * u),
        ], dim=-1)
        return ((1.0 - torch.exp(-tau)) ** 2) * self.net(feats)

    def predict_full(self, tau_eval, zeta_val, td_ratio_val):
        tau_d = 2.0 * math.pi * td_ratio_val
        u_end = torch.tensor([[1.0]], dtype=torch.float32, requires_grad=True)
        y_end = self.forward_forced(
            u_end, torch.tensor([[float(zeta_val)]]), torch.tensor([[float(td_ratio_val)]])
        )
        dy_du_end = torch.autograd.grad(y_end, u_end)[0]
        y_d = float(y_end.detach().item())
        v_d = float(dy_du_end.detach().item()) / tau_d

        tau_arr = np.asarray(tau_eval, dtype=float)
        out = np.zeros_like(tau_arr)
        m_f = tau_arr <= tau_d
        if np.any(m_f):
            with torch.no_grad():
                u_f = torch.tensor((tau_arr[m_f] / tau_d).reshape(-1, 1), dtype=torch.float32)
                out[m_f] = self.forward_forced(
                    u_f, torch.full_like(u_f, float(zeta_val)), torch.full_like(u_f, float(td_ratio_val))
                ).numpy().ravel()
        m_free = ~m_f
        if np.any(m_free):
            dt = tau_arr[m_free] - tau_d
            beta = math.sqrt(1.0 - zeta_val ** 2)
            out[m_free] = np.exp(-zeta_val * dt) * (
                y_d * np.cos(beta * dt) + ((v_d + zeta_val * y_d) / beta) * np.sin(beta * dt)
            )
        return out


def compute_mass_g(a_mm: float, b_mm: float, h_mm: float, cf: float, n_g: float, d_mm: float) -> float:
    a_m, b_m, h_m, d_m = a_mm * 1e-3, b_mm * 1e-3, h_mm * 1e-3, d_mm * 1e-3
    area_net = max(a_m * b_m - 0.25 * math.pi * (d_m ** 2), 1e-9)
    t_skin = 0.5 * (1.0 - cf) * h_m
    t_core = cf * h_m
    s_mids = (np.arange(20) + 0.5) / 20.0
    rho_core = float(np.mean(RHO_AL + (RHO_CER - RHO_AL) * (s_mids ** n_g)))
    m_bar = RHO_AL * t_skin + rho_core * t_core + RHO_CER * t_skin
    return area_net * m_bar * 1000.0


def _bc_mindlin_priors_modelC(a_m, b_m, h_m, d_m, bc, load_N, D_eff, S_use, m_bar, z0):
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
        raise ValueError(f"Unsupported BC: {bc}")

    shear_fac = 1.0 + D_eff * lam / S_use
    f1_pr = (1.0 / (2.0 * math.pi)) * math.sqrt((D_eff * (lam ** 2) / m_bar) / shear_fac)
    w_pr_mm = (w_bend * shear_fac) * 1e3
    z_top = max(0.5 * h_m - z0, 1e-6)
    z_bot = max(0.5 * h_m + z0, 1e-6)
    s_top_pr = (E_CER / (1.0 - NU_CER ** 2)) * z_top * (m_char / D_eff) / 1e6
    s_bot_pr = (E_AL / (1.0 - NU_AL ** 2)) * z_bot * (m_char / D_eff) / 1e6
    eps_pr = (s_bot_pr * 1e6) / E_AL
    return [f1_pr, w_pr_mm, s_top_pr, s_bot_pr, eps_pr]


def make_s1_net(in_dim: int = 16) -> nn.Module:
    """Explicit ceramic maximum principal tensile stress (sigma_1) residual head."""
    class _S1Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_dim, 64), nn.SiLU(),
                nn.Linear(64, 64), nn.SiLU(),
                nn.Linear(64, 1),
            )
        def forward(self, x):
            return self.net(x)
    return _S1Net()


def build_mech_features_and_priors_modelC(rows):
    """Exact match to m48.build_features_and_priors(..., 'C') without ANSYS imports."""
    X_l, P_l = [], []
    extra_mat = math.log(E_CER / E_AL)
    for r in rows:
        a_m, b_m, h_m, d_m = float(r["a_mm"])*1e-3, float(r["b_mm"])*1e-3, float(r["h_mm"])*1e-3, float(r["d_hole_mm"])*1e-3
        cf, n_g, bc, load_N = float(r["core_frac"]), float(r["n_grad"]), str(r["BC"]), float(r.get("Load_N", 1000.0))
        dr = d_m / min(a_m, b_m)
        layers = cfg.build_modelC_layers(h_m, cf, n_g)
        sec = cfg.compute_layered_section(layers, nu=NU_AL)
        priors = _bc_mindlin_priors_modelC(a_m, b_m, h_m, d_m, bc, load_N, sec["D_eff"], sec["S_exact"], sec["m_bar"], sec["z0"])
        bc_oh = [1.0 if bc == nm else 0.0 for nm in BC_LIST]
        X_l.append([
            math.log(a_m), math.log(b_m), math.log(h_m),
            a_m / b_m, h_m / min(a_m, b_m),
            cf, math.log1p(n_g), dr, sec["z0"] / h_m, extra_mat,
            math.log(sec["D_eff"] / (sec["S_exact"] * (min(a_m, b_m) ** 2))),
        ] + bc_oh)
        P_l.append(priors)
    return np.asarray(X_l, dtype=np.float32), np.asarray(P_l, dtype=np.float32)


def solve_convective_kT_profile(h_m: float, cf: float, n_grad: float, dT_hot: float, h_conv: float = 1000.0):
    """Unified 300 K-anchored 1D steady nonlinear k(T) convective profile across 22 layers."""
    t_skin, t_core = 0.5 * (1.0 - cf) * h_m, cf * h_m
    z_bot, z1, z2, z_top = -0.5 * h_m, -0.5 * h_m + t_skin, 0.5 * h_m - t_skin, 0.5 * h_m
    raw = [(z_bot, z1, 0.0)]
    for i in range(20):
        za = z1 + i * (t_core / 20.0)
        zb = za + (t_core / 20.0)
        vc = ((0.5 * (za + zb) - z1) / max(t_core, 1e-12)) ** n_grad
        raw.append((za, zb, float(vc)))
    raw.append((z2, z_top, 1.0))

    T_mid = np.full(len(raw), cfg.T_REF_K + 0.5 * dT_hot, dtype=float)
    q_flux = 0.0
    T_bot = cfg.T_REF_K
    for _ in range(15):
        R_l = np.array([(zt - zb) / cfg.material_props_T(T_mid[i], vc)["k_WmK"] for i, (zb, zt, vc) in enumerate(raw)])
        q_flux = dT_hot / (float(R_l.sum()) + 1.0 / max(h_conv, 1e-6))
        T_bot = cfg.T_REF_K + q_flux / max(h_conv, 1e-6)
        T_curr = T_bot
        for i in range(len(raw)):
            dTi = q_flux * R_l[i]
            T_mid[i] = T_curr + 0.5 * dTi
            T_curr += dTi

    layers_T = []
    for i, (zb, zt, vc) in enumerate(raw):
        mp = cfg.material_props_T(T_mid[i], vc)
        layers_T.append((zb, zt, mp["E_Pa"], mp["nu"], mp["rho_kgm3"], mp["alpha_secant_1_K"], float(T_mid[i])))
    T_al_max = float(T_bot + q_flux * ((raw[0][1] - raw[0][0]) / cfg.material_props_T(T_mid[0], 0.0)["k_WmK"]))
    return layers_T, float(T_bot), T_al_max, float(q_flux)


def build_feasible_thermo_features_and_priors(rows):
    """Exact match to 53_vv_feasible_thermal_vk80_sf15_inverse.py using unified 300 K material_props_T."""
    X_l, P_l, meta = [], [], []
    for r in rows:
        a_m, b_m, h_m, d_m = float(r["a_mm"])*1e-3, float(r["b_mm"])*1e-3, float(r["h_mm"])*1e-3, float(r["d_hole_mm"])*1e-3
        cf, n_g = float(r["core_frac"]), float(r["n_grad"])
        dT_hot = max(float(r["dT_hot_K"]), 1.0)
        h_conv = float(r.get("h_conv_Wm2K", 1000.0))
        layers_T, T_bot, T_al_max, q_flux = solve_convective_kT_profile(h_m, cf, n_g, dT_hot, h_conv)
        A = sum((E / (1.0 - NU_AL ** 2)) * (zt - zb) for zb, zt, E, _, _, _, _ in layers_T)
        D = sum((E / (1.0 - NU_AL ** 2)) * (zt ** 3 - zb ** 3) / 3.0 for zb, zt, E, _, _, _, _ in layers_T)
        m_bar = sum(rho * (zt - zb) for zb, zt, _, _, rho, _, _ in layers_T)
        S_voigt = (5.0 / 6.0) * sum((E / (2.0 * (1.0 + NU_AL))) * (zt - zb) for zb, zt, E, _, _, _, _ in layers_T)
        N_th = sum((E / (1.0 - NU_AL)) * al * (Ti - cfg.T_REF_K) * (zt - zb) for zb, zt, E, _, _, al, Ti in layers_T)
        ka2 = (math.pi / a_m) ** 2 + (math.pi / b_m) ** 2
        D_eq = D / (1.0 + D * ka2 / max(S_voigt, 1e-9))
        dT_cr_p = max((D_eq * ka2) / max(N_th / dT_hot, 1e-9), 20.0)
        f1_0 = (1.0 / (2.0 * math.pi)) * ka2 * math.sqrt(D_eq / m_bar)
        f1_T_p = f1_0 * math.sqrt(max(1.0 - dT_hot / dT_cr_p, 0.05))
        dr = d_m / min(a_m, b_m)
        mp_al = cfg.material_props_T(layers_T[0][6], 0.0)
        mp_ce = cfg.material_props_T(layers_T[-1][6], 1.0)
        s_al_p = (mp_al["E_Pa"] / (1.0 - NU_AL)) * mp_al["alpha_secant_1_K"] * max(layers_T[0][6] - cfg.T_REF_K, 0.5) * (1.0 + 0.5 * dr) / 1e6
        s_ce_p = (mp_ce["E_Pa"] / (1.0 - NU_AL)) * mp_ce["alpha_secant_1_K"] * max(layers_T[-1][6] - cfg.T_REF_K, 0.5) * (1.0 + 0.5 * dr) / 1e6

        X_l.append([
            math.log(a_m), math.log(b_m), math.log(h_m), a_m / b_m, h_m / min(a_m, b_m),
            cf, math.log1p(n_g), dr, math.log(dT_hot), math.log(h_conv),
            math.log(T_al_max - cfg.T_REF_K + 1.0), math.log(D / m_bar),
        ])
        P_l.append([f1_T_p, s_al_p, s_ce_p, dT_cr_p])
        meta.append({"T_bot_K": T_bot, "T_Al_max_K": T_al_max, "q_flux_kWm2": q_flux / 1e3, "layers_T": layers_T})
    return np.asarray(X_l, dtype=np.float32), np.asarray(P_l, dtype=np.float32), meta


def _all_finite(*vals) -> bool:
    return all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in vals)


def check_validity_gate(req: dict) -> dict:
    """
    Fail-closed ASME V&V 10 domain-validity gate for Model C.
    - Rejects any non-finite (NaN/Inf) or non-numeric input immediately.
    - Never silently clips out-of-range inputs.
    - Fails closed if the Mahalanobis manifold file is missing or unreadable.
    """
    vd = cfg.VERIFIED_DOMAIN_MODELC
    try:
        a_mm = float(req.get("a_mm", 100.0))
        b_mm = float(req.get("b_mm", 100.0))
        h_mm = float(req.get("h_mm", 5.0))
        cf = float(req.get("core_frac", 0.60))
        n_g = float(req.get("n_grad", 2.0))
        d_mm = float(req.get("d_hole_mm", 20.0))
        bc = str(req.get("BC", "SSSS"))
        load_N = float(req.get("Load_N", 1000.0))
        dT_K = float(req.get("dT_K", 0.0))
        h_conv = float(req.get("h_conv_Wm2K", 1000.0))
        z_in = float(req["zeta"]) if "zeta" in req else None
        td_in = float(req["td_ratio"]) if "td_ratio" in req else None
    except (TypeError, ValueError) as exc:
        return {
            "accepted": False,
            "violations": [f"non-numeric input ({type(exc).__name__}); refusing prediction"],
            "cautions": [], "a_over_h": None, "d_over_min_ab": None, "aspect_ratio": None, "d_mahal": None,
        }

    num_vals = [a_mm, b_mm, h_mm, cf, n_g, d_mm, load_N, dT_K, h_conv]
    if z_in is not None:
        num_vals.append(z_in)
    if td_in is not None:
        num_vals.append(td_in)
    if not _all_finite(*num_vals):
        return {
            "accepted": False,
            "violations": ["non-finite input (NaN or Inf); refusing prediction"],
            "cautions": [], "a_over_h": None, "d_over_min_ab": None, "aspect_ratio": None, "d_mahal": None,
        }

    violations, cautions = [], []
    if not (vd["a_mm"][0] <= a_mm <= vd["a_mm"][1]):
        violations.append(f"a_mm={a_mm:.1f} outside verified [{vd['a_mm'][0]}, {vd['a_mm'][1]}] mm")
    if not (vd["b_mm"][0] <= b_mm <= vd["b_mm"][1]):
        violations.append(f"b_mm={b_mm:.1f} outside verified [{vd['b_mm'][0]}, {vd['b_mm'][1]}] mm")
    if not (vd["h_mm"][0] <= h_mm <= vd["h_mm"][1]):
        violations.append(f"h_mm={h_mm:.2f} outside verified [{vd['h_mm'][0]}, {vd['h_mm'][1]}] mm")
    if not (vd["core_frac"][0] <= cf <= vd["core_frac"][1]):
        violations.append(f"core_frac={cf:.2f} outside verified [{vd['core_frac'][0]}, {vd['core_frac'][1]}]")
    if not (vd["n_grad"][0] <= n_g <= vd["n_grad"][1]):
        violations.append(f"n_grad={n_g:.2f} outside verified [{vd['n_grad'][0]}, {vd['n_grad'][1]}]")
    if bc not in BC_LIST:
        violations.append(f"BC='{bc}' not in supported {BC_LIST}")

    if a_mm <= 0.0 or b_mm <= 0.0 or h_mm <= 0.0:
        return {
            "accepted": False,
            "violations": violations + ["non-positive geometry (a_mm, b_mm, h_mm must be > 0)"],
            "cautions": cautions, "a_over_h": None, "d_over_min_ab": None, "aspect_ratio": None, "d_mahal": None,
        }

    min_ab = min(a_mm, b_mm)
    ah = min_ab / h_mm
    ar = max(a_mm / b_mm, b_mm / a_mm)
    dr = d_mm / min_ab

    if ah < 7.0:
        violations.append(f"min(a,b)/h={ah:.2f} < 7.0 (below audited thick limit)")
    elif ah < vd["min_ab_over_h"]:
        cautions.append(f"Thick plate min(a,b)/h={ah:.2f} in [7.0, 10.0): verified on 4 Model C 3D points (not full envelope)")
    if ar > vd["aspect_ratio_max"]:
        violations.append(f"aspect_ratio={ar:.2f} > {vd['aspect_ratio_max']} (OOD aspect ratio)")
    if d_mm < 0.0 or d_mm >= min_ab:
        violations.append(f"d_hole_mm={d_mm:.2f} invalid for min(a,b)={min_ab:.1f} mm (must satisfy 0 <= D < min(a,b))")
    elif dr > vd["d_over_min_ab_al"][1]:
        violations.append(f"D/min(a,b)={dr:.3f} outside verified [0.00, {vd['d_over_min_ab_al'][1]}]")
    elif dr > vd["d_over_min_ab"][1]:
        cautions.append(f"Large hole D/min(a,b)={dr:.3f} in (0.40, 0.60]: boundary region; route critical designs to solver")
    if d_mm < 1e-6:
        cautions.append("Intact plate (D=0): higher stress-tail uncertainty across D=0 transition")
    if load_N <= 0.0 or load_N > vd["load_N_max"]:
        violations.append(f"Load_N={load_N:.1f} outside linear elastic screening range (0, {vd['load_N_max']}] N")
    elif abs(load_N - vd["load_N_train"]) > 1.0:
        cautions.append(f"Load_N={load_N:.0f} N scales linearly from 1000 N training load")
    if dT_K < 0.0 or dT_K > 65.0:
        violations.append(f"dT_K={dT_K:.1f} K outside [0, 65] K")
    elif dT_K > 1e-6:
        cautions.append("Thermal safety module is FROZEN pending Phase 6 rebuild (core SF < 1 under SSSS-I); pure mechanical screening only")
    if not (vd["h_conv_Wm2K"][0] <= h_conv <= vd["h_conv_Wm2K"][1]):
        violations.append(f"h_conv={h_conv:.0f} outside verified [{vd['h_conv_Wm2K'][0]}, {vd['h_conv_Wm2K'][1]}] W/m2K")
    if z_in is not None and not (vd["zeta"][0] <= z_in <= vd["zeta"][1]):
        violations.append(f"zeta={z_in:.4f} outside verified [{vd['zeta'][0]}, {vd['zeta'][1]}] (no silent clipping)")
    if td_in is not None and not (vd["td_ratio"][0] <= td_in <= vd["td_ratio"][1]):
        violations.append(f"td_ratio={td_in:.3f} outside verified [{vd['td_ratio'][0]}, {vd['td_ratio'][1]}] (no silent clipping)")

    # Fail-closed joint Mahalanobis manifold gate (never silently pass when unavailable)
    m_info = {"d_mahal": None, "thr_975": None, "thr_990": None}
    if bc in BC_LIST and 0.0 <= cf <= 1.0 and n_g >= 0.0 and 0.0 <= d_mm < min_ab and load_N > 0.0:
        try:
            m_info = compute_mahalanobis_distance({
                "a_mm": a_mm, "b_mm": b_mm, "h_mm": h_mm, "core_frac": cf,
                "n_grad": n_g, "d_hole_mm": d_mm, "BC": bc, "Load_N": load_N,
            })
            if m_info["d_mahal"] is None:
                violations.append("manifold check unavailable (missing mahalanobis_gate); refusing prediction")
            elif m_info["d_mahal"] > m_info["thr_990"]:
                violations.append(f"Joint Mahalanobis d_M={m_info['d_mahal']:.2f} > 99% ID threshold ({m_info['thr_990']:.2f})")
            elif m_info["d_mahal"] > m_info["thr_975"]:
                cautions.append(f"Joint Mahalanobis d_M={m_info['d_mahal']:.2f} in 97.5-99% manifold tail")
        except Exception as exc:
            violations.append(f"manifold check unavailable ({type(exc).__name__}); refusing prediction")

    return {
        "accepted": len(violations) == 0,
        "violations": violations,
        "cautions": cautions,
        "a_over_h": round(ah, 2),
        "d_over_min_ab": round(dr, 3),
        "aspect_ratio": round(ar, 2),
        "d_mahal": m_info["d_mahal"],
    }


def estimate_higher_mode_ratio(a_mm: float = 100.0, b_mm: float = 100.0, bc: str = "SSSS") -> float:
    """
    Analytical plate-theory estimate of the lowest doubly-symmetric higher mode frequency ratio
    f_sym2 / f1 as a function of aspect ratio (a/b) and boundary condition (replaces frozen 5.1022).
    """
    ar = max(float(a_mm) / max(float(b_mm), 1e-6), float(b_mm) / max(float(a_mm), 1e-6))
    if bc == "SSSS":
        # Lowest doubly-symmetric higher mode is (3,1) along the longer span: ((3/ar)^2 + 1) / ((1/ar)^2 + 1)
        r_clpt = ((3.0 / ar) ** 2 + 1.0) / ((1.0 / ar) ** 2 + 1.0)
        # Calibrated shear/hole correction factor (5.1022 / 5.0 = 1.02044 on square 0.5 mm baseline)
        return float(max(2.2, r_clpt * 1.02044))
    if bc == "CCCC":
        # Clamped beam eigenvalues beta1=4.730, beta3=10.996 -> ratio along longer span
        r_clpt = math.sqrt((10.9956 / ar) ** 4 + 4.73004 ** 4 + 2.0 * ((10.9956 / ar) ** 2) * (4.73004 ** 2)) / math.sqrt((4.73004 / ar) ** 4 + 4.73004 ** 4 + 2.0 * ((4.73004 / ar) ** 2) * (4.73004 ** 2))
        return float(max(2.2, r_clpt))
    if bc == "CFFF":
        # Cantilever 2nd bending mode (beta2/beta1)^2 = (4.6941/1.8751)^2 = 6.267
        return 6.267
    if bc == "CFCF":
        # Clamped-clamped 3rd symmetric mode (10.9956/4.73004)^2 = 5.404
        return 5.404
    # Mixed SCSC / CSCS: geometric mean of SSSS and CCCC scaling
    r_ss = ((3.0 / ar) ** 2 + 1.0) / ((1.0 / ar) ** 2 + 1.0)
    return float(max(2.2, 0.96 * r_ss))


def compute_two_mode_frf(f1_Hz: float, zeta: float, f_grid: np.ndarray, alpha6: float = 0.02616,
                         ratio_f6: float = None, a_mm: float = 100.0, b_mm: float = 100.0, bc: str = "SSSS"):
    """
    Approximate 2-mode modal-superposition FRF |H(f)| combining fundamental Mode 1 and the lowest
    doubly-symmetric higher mode (aspect-ratio and BC-aware frequency ratio; modal participation
    alpha6 calibrated to uniform-load baseline).
    """
    f1 = max(float(f1_Hz), 1.0)
    rf = float(ratio_f6) if ratio_f6 is not None else estimate_higher_mode_ratio(a_mm, b_mm, bc)
    f_hi = rf * f1
    alpha1 = 1.0 - alpha6
    r1 = f_grid / f1
    r6 = f_grid / f_hi
    H1 = alpha1 / ((1.0 - r1 ** 2) + 1j * (2.0 * zeta * r1))
    H6 = alpha6 / ((1.0 - r6 ** 2) + 1j * (2.0 * zeta * r6))
    return np.abs(H1 + H6)


def compute_section_general(layers):
    """PyMAPDL-free exact ABD, z0, D_eff, S_voigt, S_exact, m_bar for arbitrary 5-tuple layers."""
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
    """PyMAPDL-free analytical Mindlin plate priors for all 6 BCs."""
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


def nadeau_bengio_ttest(e_ann, e_pinn, n_test_over_train=0.25):
    """Nadeau & Bengio (2003) variance-corrected paired t-test for repeated k-fold CV."""
    from scipy import stats
    d = np.asarray(e_ann, dtype=np.float64) - np.asarray(e_pinn, dtype=np.float64)
    n = len(d)
    mu = float(np.mean(d))
    var = float(np.var(d, ddof=1))
    se_nb = math.sqrt((1.0 / n + n_test_over_train) * max(var, 1e-30))
    se_nv = math.sqrt((1.0 / n) * max(var, 1e-30))
    t_nb = mu / se_nb
    t_nv = mu / se_nv
    p_nb = float(2.0 * stats.t.sf(abs(t_nb), df=n - 1))
    p_nv = float(2.0 * stats.t.sf(abs(t_nv), df=n - 1))
    return mu, t_nb, p_nb, t_nv, p_nv


_MAHAL_CACHE = {}

def compute_mahalanobis_distance(req: dict) -> dict:
    """Compute joint 11-feature Mahalanobis distance against Model C training manifold (fail-closed)."""
    mpath = Path(SAFE_BUNDLE_DIR) / "mech_al_10boot_meta.json"
    key = str(mpath.resolve())
    if not mpath.exists():
        _MAHAL_CACHE.pop(key, None)
        raise FileNotFoundError(f"Missing Mahalanobis manifold metadata: {mpath}")
    mtime = mpath.stat().st_mtime_ns
    cached = _MAHAL_CACHE.get(key)
    if cached is None or cached[0] != mtime:
        with open(mpath, "r", encoding="utf-8") as fh:
            mm = json.load(fh)
        mg = mm.get("mahalanobis_gate", None)
        if mg is None:
            raise KeyError("mahalanobis_gate missing from mech_al_10boot_meta.json")
        _MAHAL_CACHE[key] = (mtime, mg)
    mg = _MAHAL_CACHE[key][1]
    X_m, _ = build_mech_features_and_priors_modelC([req])
    diff = X_m[0, :11].astype(np.float64) - np.asarray(mg["mu"], dtype=np.float64)
    cinv = np.asarray(mg["cov_inv"], dtype=np.float64)
    d_m = float(math.sqrt(max(float(diff @ cinv @ diff), 0.0)))
    return {"d_mahal": round(d_m, 3), "thr_975": float(mg["thr_975"]), "thr_990": float(mg["thr_990"])}
