"""
Phase 4: ANSYS-Free Thermomechanical FGM Sandwich Plate Solver (fgmplate/thermo.py).
Anchored verbatim to config.py (T_REF_K = 300 K, E_Al = 70 GPa, E_Al2O3 = 380 GPa).
Includes:
  1. 1D steady-state nonlinear k(z, T) heat conduction (uniform, gradient, bottom convective).
  2. Coupled Q8 SRI 5-field FSDT-S_eq thermomechanical FE: thermal bowing, prestressed modal
     frequencies f1(T), linear thermal buckling, and fixed-point T-updated thermal buckling.
  3. Exact Benveniste-Levin-Mori-Tanaka two-phase stress localisation resolving constituent
     Al-matrix yield and Al2O3-inclusion brittle tension/compression across every graded sublayer.
"""
import math
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve, eigsh

from fgmplate.section import compute_section, SectionProperties
from fgmplate.fsdt_fe import (
    _q8_shape, _gauss_2d, mesh_rect_q8, mesh_holed_rect_q8, _assemble_q8_sri, _constrained_dofs,
)

T_REF_K = 300.0
E_AL_300 = 70.0e9
E_CE_300 = 380.0e9
NU_CONST = 0.30
RHO_AL = 2707.0
RHO_CE = 3800.0
AL_YIELD_300_MPA = 275.0
CER_TENS_MPA = 300.0
CER_WEIBULL_MPA = 150.0
CER_COMP_MPA = 2200.0


def props_constituents_T(T_K: float, strain_mode: str = "integral") -> dict:
    """
    Canonical temperature-dependent constituent Al and Al2O3 properties (T_K >= 300 K).
    - strain_mode='integral' (default): exact thermodynamic integral int_{T_ref}^{T} alpha(tau) dtau.
    - strain_mode='instantaneous': alpha_inst(T)*(T - T_ref) matching archived U9 ANSYS runs.
    """
    T = float(T_K)
    if T < T_REF_K - 1e-6:
        raise ValueError(f"props_constituents_T valid only for T_K >= {T_REF_K} K (got {T} K).")
    dT = max(0.0, T - T_REF_K)

    E_al = E_AL_300 * max(0.55, 1.0 - 4.5e-4 * dT)
    E_ce = E_CE_300 * max(0.85, 1.0 - 1.1e-4 * dT)

    al0_al, c_al = 23.1e-6, 3.5e-4
    al0_ce, c_ce = 7.4e-6, 2.5e-4
    al_inst_al = al0_al * (1.0 + c_al * dT)
    al_inst_ce = al0_ce * (1.0 + c_ce * dT)

    if strain_mode == "integral":
        eps_al = al0_al * (dT + 0.5 * c_al * (dT ** 2))
        eps_ce = al0_ce * (dT + 0.5 * c_ce * (dT ** 2))
    elif strain_mode == "instantaneous":
        eps_al = al_inst_al * dT
        eps_ce = al_inst_ce * dT
    else:
        raise ValueError(f"Unknown strain_mode '{strain_mode}'. Use 'integral' or 'instantaneous'.")

    k_al = 204.0 * max(0.85, 1.0 - 1.2e-4 * dT)
    k_ce = 36.0 * ((T_REF_K / max(T, 250.0)) ** 0.85)
    yield_al = AL_YIELD_300_MPA * max(0.35, 1.0 - 6.0e-4 * dT)

    return {
        "T_K": T, "dT_K": dT, "nu": NU_CONST,
        "E_al": float(E_al), "E_ce": float(E_ce),
        "alpha_inst_al": float(al_inst_al), "alpha_inst_ce": float(al_inst_ce),
        "eps_th_al": float(eps_al), "eps_th_ce": float(eps_ce),
        "k_al": float(k_al), "k_ce": float(k_ce),
        "rho_al": RHO_AL, "rho_ce": RHO_CE,
        "yield_Al_MPa": float(yield_al),
    }


def props_fgm_T(T_K: float, vc: float, law: str = "voigt", strain_mode: str = "integral") -> dict:
    """Homogenized Al/Al2O3 properties at temperature T_K and ceramic volume fraction vc."""
    v = float(np.clip(vc, 0.0, 1.0))
    p = props_constituents_T(T_K, strain_mode=strain_mode)
    nu = p["nu"]

    if law == "voigt":
        E_eff = p["E_al"] + (p["E_ce"] - p["E_al"]) * v
        eps_eff = p["eps_th_al"] + (p["eps_th_ce"] - p["eps_th_al"]) * v
    elif law == "mori_tanaka":
        # Exact Benveniste-Mori-Tanaka bulk/shear moduli + consistent Levin thermal strain
        Km = p["E_al"] / (3.0 * (1.0 - 2.0 * nu))
        Kc = p["E_ce"] / (3.0 * (1.0 - 2.0 * nu))
        Gm = p["E_al"] / (2.0 * (1.0 + nu))
        Gc = p["E_ce"] / (2.0 * (1.0 + nu))
        vm = 1.0 - v
        Keff = Km + v * (Kc - Km) / (1.0 + vm * (Kc - Km) / (Km + (4.0 / 3.0) * Gm))
        f1 = Gm * (9.0 * Km + 8.0 * Gm) / (6.0 * (Km + 2.0 * Gm))
        Geff = Gm + v * (Gc - Gm) / (1.0 + vm * (Gc - Gm) / (Gm + f1))
        E_eff = 9.0 * Keff * Geff / (3.0 * Keff + Geff)
        nu = (3.0 * Keff - 2.0 * Geff) / (2.0 * (3.0 * Keff + Geff))
        if abs(Kc - Km) > 1.0:
            eps_eff = vm * p["eps_th_al"] + v * p["eps_th_ce"] + (
                (p["eps_th_ce"] - p["eps_th_al"]) / (1.0 / Kc - 1.0 / Km)
            ) * (1.0 / Keff - vm / Km - v / Kc)
        else:
            eps_eff = vm * p["eps_th_al"] + v * p["eps_th_ce"]
    else:
        raise ValueError(f"Unknown homogenization law '{law}'.")

    k_eff = p["k_al"] + (p["k_ce"] - p["k_al"]) * v
    rho_eff = p["rho_al"] + (p["rho_ce"] - p["rho_al"]) * v
    return {
        "E_Pa": float(E_eff), "nu": float(nu), "eps_th": float(eps_eff),
        "k_WmK": float(k_eff), "rho_kgm3": float(rho_eff),
        "yield_Al_MPa": p["yield_Al_MPa"], "vc": v, "T_K": p["T_K"],
    }


def solve_1d_temperature_profile(
    h_m: float,
    core_frac: float,
    n_grad: float,
    dT_K: float,
    mode: str = "convective",
    h_conv: float = 1000.0,
    n_core: int = 20,
    law: str = "voigt",
    strain_mode: str = "integral",
    max_iter: int = 40,
    tol_K: float = 1e-7,
) -> dict:
    """
    Solve exact 1D steady-state nonlinear k(z, T) conduction across Model C (Al / FGM / Al2O3).
    Returns dict with:
      - layers_mech: list[(zb, zt, E, nu, rho)] compatible with compute_section()
      - layers_thermo: list[dict] with zb, zt, vc, T_K, E, nu, rho, eps_th, k_WmK, yield_Al_MPa
      - T_bot_K, T_Al_max_K, T_top_K, q_flux_Wm2
    """
    h = float(h_m)
    cf = float(core_frac)
    n = float(n_grad)
    dT = float(dT_K)
    if dT < -1e-9:
        raise ValueError(f"Negative thermal rise dT_K={dT} not modeled (T >= {T_REF_K} K only).")
    dT = max(0.0, dT)

    t_core = h * cf
    t_face = 0.5 * (h - t_core)
    z1, z2, z3, z4 = -0.5 * h, -0.5 * t_core, 0.5 * t_core, 0.5 * h

    raw = []
    if t_face > 1e-12:
        raw.append((z1, z2, 0.0))
    if t_core > 1e-12:
        dz = t_core / n_core
        for i in range(n_core):
            za = z2 + i * dz
            zb = za + dz
            zm = 0.5 * (za + zb)
            s = (zm - z2) / t_core
            vc = 1.0 if n <= 0.0 else (s ** n)
            raw.append((za, zb, float(vc)))
    if t_face > 1e-12:
        raw.append((z3, z4, 1.0))

    n_lay = len(raw)
    T_top = T_REF_K + dT
    T_mid = np.full(n_lay, T_REF_K + 0.5 * dT, dtype=np.float64)
    T_bot = T_REF_K
    q_flux = 0.0

    if mode == "uniform" or dT <= 1e-12:
        T_mid[:] = T_top
        T_bot = T_top
        q_flux = 0.0
    elif mode in ("gradient", "convective"):
        R_conv = 0.0 if mode == "gradient" else (1.0 / max(float(h_conv), 1e-6))
        for _ in range(max_iter):
            T_prev = T_mid.copy()
            R_lay = []
            for i, (za, zb, vc) in enumerate(raw):
                k_i = props_fgm_T(T_mid[i], vc, law=law, strain_mode=strain_mode)["k_WmK"]
                R_lay.append((zb - za) / k_i)
            R_tot = R_conv + float(sum(R_lay))
            q_flux = dT / max(R_tot, 1e-15)
            T_bot = T_REF_K + q_flux * R_conv
            T_curr = T_bot
            for i in range(n_lay):
                dTi = q_flux * R_lay[i]
                T_mid[i] = T_curr + 0.5 * dTi
                T_curr += dTi
            if float(np.max(np.abs(T_mid - T_prev))) < tol_K:
                break
    else:
        raise ValueError(f"Unsupported thermal mode '{mode}'. Use 'uniform', 'gradient', or 'convective'.")

    layers_mech = []
    layers_thermo = []
    for i, (za, zb, vc) in enumerate(raw):
        pr = props_fgm_T(T_mid[i], vc, law=law, strain_mode=strain_mode)
        layers_mech.append((za, zb, pr["E_Pa"], pr["nu"], pr["rho_kgm3"]))
        layers_thermo.append({
            "zb": za, "zt": zb, "z_mid": 0.5 * (za + zb), "vc": vc,
            "T_K": float(T_mid[i]), "E_Pa": pr["E_Pa"], "nu": pr["nu"],
            "rho_kgm3": pr["rho_kgm3"], "eps_th": pr["eps_th"],
            "k_WmK": pr["k_WmK"], "yield_Al_MPa": pr["yield_Al_MPa"],
        })

    if t_face > 1e-12 and mode in ("gradient", "convective"):
        T_Al_max = float(T_bot + q_flux * (t_face / layers_thermo[0]["k_WmK"]))
    else:
        T_Al_max = float(T_mid[0])

    return {
        "layers_mech": layers_mech,
        "layers_thermo": layers_thermo,
        "T_bot_K": float(T_bot),
        "T_Al_max_K": float(T_Al_max),
        "T_top_K": float(T_top),
        "q_flux_Wm2": float(q_flux),
        "mode": mode,
    }


def localize_phase_stresses_mt(
    sig_macro_Pa: np.ndarray,
    vc: float,
    T_K: float,
    strain_mode: str = "integral",
) -> dict:
    """
    Exact Benveniste-Levin-Mori-Tanaka thermoelastic phase-level stress localisation for
    an isotropic two-phase Al (matrix m) / Al2O3 (spherical inclusion c) sublayer.
    Input:
      sig_macro_Pa: array (..., 3) of macroscopic plane stress [sxx, syy, sxy] in Pa.
    Returns dict with full 3D phase stress components, von Mises, max principal tension,
    and min principal compression for both Al matrix and Al2O3 ceramic phases (in MPa).
    Guarantees exact macro-stress equilibrium: (1-vc)*sig_Al + vc*sig_Cer == sig_macro.
    """
    sig = np.asarray(sig_macro_Pa, dtype=np.float64)
    v = float(np.clip(vc, 0.0, 1.0))
    vm = 1.0 - v
    p = props_constituents_T(T_K, strain_mode=strain_mode)
    nu = p["nu"]

    Km = p["E_al"] / (3.0 * (1.0 - 2.0 * nu))
    Kc = p["E_ce"] / (3.0 * (1.0 - 2.0 * nu))
    Gm = p["E_al"] / (2.0 * (1.0 + nu))
    Gc = p["E_ce"] / (2.0 * (1.0 + nu))

    # Eshelby spherical inclusion scalars in matrix m
    S_H = (3.0 * Km) / (3.0 * Km + 4.0 * Gm)
    S_D = (6.0 * (Km + 2.0 * Gm)) / (5.0 * (3.0 * Km + 4.0 * Gm))

    T_H = 1.0 / (1.0 + S_H * (Kc / Km - 1.0))
    T_D = 1.0 / (1.0 + S_D * (Gc / Gm - 1.0))

    A_Hm = 1.0 / (vm + v * T_H)
    A_Hc = T_H * A_Hm
    A_Dm = 1.0 / (vm + v * T_D)
    A_Dc = T_D * A_Dm

    Keff = vm * Km * A_Hm + v * Kc * A_Hc
    Geff = vm * Gm * A_Dm + v * Gc * A_Dc

    # Exact mechanical stress concentration factors (vm*B_m + v*B_c == 1)
    B_Hm, B_Hc = (Km / Keff) * A_Hm, (Kc / Keff) * A_Hc
    B_Dm, B_Dc = (Gm / Geff) * A_Dm, (Gc / Geff) * A_Dc

    # Exact singularity-free Levin/Mori-Tanaka hydrostatic CTE-mismatch eigenstress
    d_eps = p["eps_th_ce"] - p["eps_th_al"]
    denom_res = Km * Kc + (4.0 / 3.0) * Gm * (vm * Km + v * Kc)
    pref_res = (4.0 * Gm * Km * Kc / denom_res) * d_eps
    sig_h_res_m = v * pref_res        # Compression (<0) in Al matrix on heating
    sig_h_res_c = -vm * pref_res      # Tension (>0) in Al2O3 inclusions on heating

    # Decompose macroscopic plane stress (szz = 0) into hydrostatic + 3D deviatoric parts
    sxx = sig[..., 0]
    syy = sig[..., 1]
    sxy = sig[..., 2]
    sh = (sxx + syy) / 3.0
    dev_xx = sxx - sh
    dev_yy = syy - sh
    dev_zz = -sh
    dev_xy = sxy

    def _phase_metrics(B_H, B_D, sh_res):
        ph_h = B_H * sh + sh_res
        pxx = ph_h + B_D * dev_xx
        pyy = ph_h + B_D * dev_yy
        pzz = ph_h + B_D * dev_zz
        pxy = B_D * dev_xy

        # 3D von Mises stress (exact with non-zero pzz!)
        vm_sq = 0.5 * ((pxx - pyy) ** 2 + (pyy - pzz) ** 2 + (pzz - pxx) ** 2) + 3.0 * (pxy ** 2)
        vm_MPa = np.sqrt(np.maximum(vm_sq, 0.0)) / 1e6

        # 3D principal stresses: pzz is decoupled from in-plane (pxx, pyy, pxy)
        mid = 0.5 * (pxx + pyy)
        rad = np.sqrt((0.5 * (pxx - pyy)) ** 2 + pxy ** 2)
        s_ip1 = mid + rad
        s_ip2 = mid - rad
        s1_MPa = np.maximum(s_ip1, pzz) / 1e6
        s3_MPa = np.minimum(s_ip2, pzz) / 1e6
        return {
            "sxx_Pa": pxx, "syy_Pa": pyy, "szz_Pa": pzz, "sxy_Pa": pxy,
            "vm_MPa": vm_MPa, "s1_MPa": s1_MPa, "s3_MPa": s3_MPa,
        }

    return {
        "Al": _phase_metrics(B_Hm, B_Dm, sig_h_res_m),
        "Cer": _phase_metrics(B_Hc, B_Dc, sig_h_res_c),
        "B_H_Al": float(B_Hm), "B_H_Cer": float(B_Hc),
        "B_D_Al": float(B_Dm), "B_D_Cer": float(B_Dc),
        "sig_h_res_Al_MPa": float(sig_h_res_m / 1e6),
        "sig_h_res_Cer_MPa": float(sig_h_res_c / 1e6),
        "yield_Al_MPa": p["yield_Al_MPa"],
    }


def _thermal_resultants(layers_thermo: list[dict]) -> tuple[float, float]:
    """Compute exact isotropic thermal force N_T (N/m) and moment M_T (N)."""
    N_T = 0.0
    M_T = 0.0
    for l in layers_thermo:
        za, zb = l["zb"], l["zt"]
        c = (l["E_Pa"] / (1.0 - l["nu"])) * l["eps_th"]
        N_T += c * (zb - za)
        M_T += c * 0.5 * (zb * zb - za * za)
    return float(N_T), float(M_T)


def _assemble_thermal_load_and_kg(
    nodes: np.ndarray,
    elems: np.ndarray,
    sec: SectionProperties,
    N_T: float,
    M_T: float,
    u_static: np.ndarray | None = None,
):
    """
    Assemble consistent Q8 thermal nodal load vector f_th from (N_T, M_T).
    If u_static is supplied, also assemble geometric stiffness K_g from total in-plane
    stress resultants N = A*eps0 + B*kappa - [N_T, N_T, 0]^T.
    """
    n_nodes = nodes.shape[0]
    n_elem = elems.shape[0]
    ndof = 5 * n_nodes
    xe = nodes[elems, 0]
    ye = nodes[elems, 1]
    edofs = (5 * elems[:, :, None] + np.arange(5)[None, None, :]).reshape(n_elem, 40)

    idx_u = np.arange(0, 40, 5)
    idx_v = np.arange(1, 40, 5)
    idx_px = np.arange(3, 40, 5)
    idx_py = np.arange(4, 40, 5)

    if u_static is None:
        fe = np.zeros((n_elem, 40), dtype=np.float64)
        for xi, eta, wgt in _gauss_2d(3):
            _, dN_dxi, dN_deta = _q8_shape(xi, eta)
            J11, J12 = xe @ dN_dxi, ye @ dN_dxi
            J21, J22 = xe @ dN_deta, ye @ dN_deta
            detJ = J11 * J22 - J12 * J21
            inv_det = 1.0 / detJ
            dN_dx = (J22[:, None] * dN_dxi[None, :] - J12[:, None] * dN_deta[None, :]) * inv_det[:, None]
            dN_dy = (-J21[:, None] * dN_dxi[None, :] + J11[:, None] * dN_deta[None, :]) * inv_det[:, None]
            dA = detJ * wgt

            fe[:, idx_u] += (dA * N_T)[:, None] * dN_dx
            fe[:, idx_v] += (dA * N_T)[:, None] * dN_dy
            fe[:, idx_px] += (dA * M_T)[:, None] * dN_dx
            fe[:, idx_py] += (dA * M_T)[:, None] * dN_dy

        f_th = np.zeros(ndof, dtype=np.float64)
        np.add.at(f_th, edofs.ravel(), fe.ravel())
        return f_th

    # Assemble geometric stiffness K_g on w-DOFs from u_static and -N_T
    ue = u_static[edofs]
    A, B = sec.A, sec.B
    Kge_w = np.zeros((n_elem, 8, 8), dtype=np.float64)

    for xi, eta, wgt in _gauss_2d(3):
        _, dN_dxi, dN_deta = _q8_shape(xi, eta)
        J11, J12 = xe @ dN_dxi, ye @ dN_dxi
        J21, J22 = xe @ dN_deta, ye @ dN_deta
        detJ = J11 * J22 - J12 * J21
        inv_det = 1.0 / detJ
        dN_dx = (J22[:, None] * dN_dxi[None, :] - J12[:, None] * dN_deta[None, :]) * inv_det[:, None]
        dN_dy = (-J21[:, None] * dN_dxi[None, :] + J11[:, None] * dN_deta[None, :]) * inv_det[:, None]
        dA = detJ * wgt

        u_e, v_e = ue[:, idx_u], ue[:, idx_v]
        px_e, py_e = ue[:, idx_px], ue[:, idx_py]
        eps0 = np.stack([np.sum(dN_dx * u_e, 1), np.sum(dN_dy * v_e, 1), np.sum(dN_dy * u_e + dN_dx * v_e, 1)], 1)
        kap = np.stack([np.sum(dN_dx * px_e, 1), np.sum(dN_dy * py_e, 1), np.sum(dN_dy * px_e + dN_dx * py_e, 1)], 1)

        N_res = eps0 @ A.T + kap @ B.T
        Nxx = N_res[:, 0] - N_T
        Nyy = N_res[:, 1] - N_T
        Nxy = N_res[:, 2]

        Kge_w += (
            (dA * Nxx)[:, None, None] * (dN_dx[:, :, None] * dN_dx[:, None, :])
            + (dA * Nyy)[:, None, None] * (dN_dy[:, :, None] * dN_dy[:, None, :])
            + (dA * Nxy)[:, None, None] * (
                dN_dx[:, :, None] * dN_dy[:, None, :] + dN_dy[:, :, None] * dN_dx[:, None, :]
            )
        )

    w_dofs = 5 * elems + 2
    rows = np.repeat(w_dofs, 8, axis=1).ravel()
    cols = np.tile(w_dofs, (1, 8)).ravel()
    return sparse.coo_matrix((Kge_w.ravel(), (rows, cols)), shape=(ndof, ndof)).tocsc()


def _recover_thermo_stresses_and_phase_sf(
    nodes: np.ndarray,
    elems: np.ndarray,
    u_vec: np.ndarray,
    layers_thermo: list[dict],
    a: float,
    b: float,
    h: float,
    strain_mode: str = "integral",
) -> dict:
    """
    Barlow-to-node thermomechanical stress recovery:
      1. Pure Al bottom face (z = -h/2) and pure Al2O3 top face (z = +h/2) clean nodal stresses.
      2. Through-thickness Mori-Tanaka phase-level stress localisation across every sublayer
         evaluating Al-matrix von Mises SF and Al2O3 tension/Weibull/compression SF.
    """
    n_nodes = nodes.shape[0]
    n_elem = elems.shape[0]
    xe, ye = nodes[elems, 0], nodes[elems, 1]
    edofs = (5 * elems[:, :, None] + np.arange(5)[None, None, :]).reshape(n_elem, 40)
    ue = u_vec[edofs]

    idx_u = np.arange(0, 40, 5)
    idx_v = np.arange(1, 40, 5)
    idx_px = np.arange(3, 40, 5)
    idx_py = np.arange(4, 40, 5)

    # Compute 2x2 Barlow Gauss strains eps0 and curvatures kap once -> extrapolate to nodes
    gps = _gauss_2d(2)
    q8_nat = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1), (0, -1), (1, 0), (0, 1), (-1, 0)], dtype=np.float64)
    s3 = math.sqrt(3.0)
    T_ex = np.zeros((8, 4), dtype=np.float64)
    for g_i, (xg, eg, _) in enumerate(gps):
        sx, se = (1.0 if xg > 0 else -1.0), (1.0 if eg > 0 else -1.0)
        for a_i, (xa, ea) in enumerate(q8_nat):
            T_ex[a_i, g_i] = 0.25 * (1.0 + s3 * sx * xa) * (1.0 + s3 * se * ea)

    eps0_gp = np.zeros((n_elem, 4, 3), dtype=np.float64)
    kap_gp = np.zeros((n_elem, 4, 3), dtype=np.float64)
    for g_i, (xi, eta, _) in enumerate(gps):
        _, dN_dxi, dN_deta = _q8_shape(xi, eta)
        J11, J12 = xe @ dN_dxi, ye @ dN_dxi
        J21, J22 = xe @ dN_deta, ye @ dN_deta
        inv_det = 1.0 / (J11 * J22 - J12 * J21)
        dN_dx = (J22[:, None] * dN_dxi[None, :] - J12[:, None] * dN_deta[None, :]) * inv_det[:, None]
        dN_dy = (-J21[:, None] * dN_dxi[None, :] + J11[:, None] * dN_deta[None, :]) * inv_det[:, None]

        u_e, v_e = ue[:, idx_u], ue[:, idx_v]
        px_e, py_e = ue[:, idx_px], ue[:, idx_py]
        eps0_gp[:, g_i, 0] = np.sum(dN_dx * u_e, 1)
        eps0_gp[:, g_i, 1] = np.sum(dN_dy * v_e, 1)
        eps0_gp[:, g_i, 2] = np.sum(dN_dy * u_e + dN_dx * v_e, 1)
        kap_gp[:, g_i, 0] = np.sum(dN_dx * px_e, 1)
        kap_gp[:, g_i, 1] = np.sum(dN_dy * py_e, 1)
        kap_gp[:, g_i, 2] = np.sum(dN_dy * px_e + dN_dx * py_e, 1)

    eps0_el = np.einsum("ag,egc->eac", T_ex, eps0_gp)
    kap_el = np.einsum("ag,egc->eac", T_ex, kap_gp)

    eps0_n = np.zeros((n_nodes, 3), dtype=np.float64)
    kap_n = np.zeros((n_nodes, 3), dtype=np.float64)
    cnt = np.zeros(n_nodes, dtype=np.float64)
    fe = elems.ravel()
    np.add.at(cnt, fe, 1.0)
    for c in range(3):
        np.add.at(eps0_n[:, c], fe, eps0_el[:, :, c].ravel())
        np.add.at(kap_n[:, c], fe, kap_el[:, :, c].ravel())
    eps0_n /= np.maximum(cnt[:, None], 1.0)
    kap_n /= np.maximum(cnt[:, None], 1.0)

    # Clean nodal mask excluding 2*h corner singularities
    nx_c, ny_c = nodes[:, 0], nodes[:, 1]
    r_ex = min(2.0 * h, 0.15 * min(a, b))
    clean = np.ones(n_nodes, dtype=bool)
    for cx, cy in ((0.0, 0.0), (a, 0.0), (a, b), (0.0, b)):
        clean &= (np.hypot(nx_c - cx, ny_c - cy) >= r_ex)
    if not np.any(clean):
        clean[:] = True

    eps0_cl = eps0_n[clean]
    kap_cl = kap_n[clean]

    def _macro_sig_at_layer(lay, z_eval):
        E, nu, eth = lay["E_Pa"], lay["nu"], lay["eps_th"]
        c = E / (1.0 - nu * nu)
        Q = np.array([[c, nu * c, 0.0], [nu * c, c, 0.0], [0.0, 0.0, E / (2.0 * (1.0 + nu))]])
        e_mech = eps0_cl + z_eval * kap_cl
        e_mech = e_mech.copy()
        e_mech[:, 0] -= eth
        e_mech[:, 1] -= eth
        return e_mech @ Q.T

    def _vm_s1_s3(sig):
        sx, sy, sxy = sig[:, 0], sig[:, 1], sig[:, 2]
        vm = np.sqrt(np.maximum(sx * sx - sx * sy + sy * sy + 3.0 * sxy * sxy, 0.0)) / 1e6
        mid = 0.5 * (sx + sy)
        rad = np.sqrt((0.5 * (sx - sy)) ** 2 + sxy * sxy)
        s1 = np.maximum(0.0, mid + rad) / 1e6
        s3 = np.minimum(0.0, mid - rad) / 1e6
        return vm, s1, s3

    # Bottom Al face (z = zb of layer 0) and Top Al2O3 face (z = zt of last layer)
    sig_bot = _macro_sig_at_layer(layers_thermo[0], layers_thermo[0]["zb"])
    sig_top = _macro_sig_at_layer(layers_thermo[-1], layers_thermo[-1]["zt"])
    vb, _, _ = _vm_s1_s3(sig_bot)
    vt, s1t, s3t = _vm_s1_s3(sig_top)

    al_face_vm = float(np.max(vb))
    cer_face_vm = float(np.max(vt))
    cer_face_s1 = float(np.max(s1t))
    cer_face_comp = float(abs(np.min(s3t)))

    # Through-thickness Mori-Tanaka phase-level localisation across all sublayers
    min_sf_al = float("inf")
    min_sf_cer_tens = float("inf")
    min_sf_cer_weib = float("inf")
    min_sf_cer_comp = float("inf")
    max_al_phase_vm = 0.0
    max_cer_phase_s1 = 0.0
    gov_al = {}
    gov_cer = {}

    for idx_l, lay in enumerate(layers_thermo):
        vc = lay["vc"]
        T_l = lay["T_K"]
        # Evaluate both bottom and top of each sublayer to capture max bending gradient
        for z_ev in (lay["zb"], lay["zt"]):
            sig_m = _macro_sig_at_layer(lay, z_ev)
            loc = localize_phase_stresses_mt(sig_m, vc, T_l, strain_mode=strain_mode)

            # Check Al phase wherever Al is present (vc < 1 - 1e-6)
            if vc < 1.0 - 1e-6:
                vm_al = float(np.max(loc["Al"]["vm_MPa"]))
                sf_al = loc["yield_Al_MPa"] / max(vm_al, 1e-9)
                if vm_al > max_al_phase_vm:
                    max_al_phase_vm = vm_al
                if sf_al < min_sf_al:
                    min_sf_al = sf_al
                    gov_al = {
                        "layer_idx": idx_l, "z_mm": round(z_ev * 1e3, 3), "vc": round(vc, 3),
                        "T_K": round(T_l, 2), "Al_phase_vm_MPa": round(vm_al, 2),
                        "Al_yield_MPa": round(loc["yield_Al_MPa"], 2), "SF": round(sf_al, 4),
                    }

            # Check Al2O3 phase wherever ceramic is present (vc > 1e-6)
            if vc > 1e-6:
                s1_c = float(max(0.0, float(np.max(loc["Cer"]["s1_MPa"]))))
                comp_c = float(abs(min(0.0, float(np.min(loc["Cer"]["s3_MPa"])))))
                sf_ct = CER_TENS_MPA / max(s1_c, 1e-9)
                sf_cw = CER_WEIBULL_MPA / max(s1_c, 1e-9)
                sf_cc = CER_COMP_MPA / max(comp_c, 1e-9)
                if s1_c > max_cer_phase_s1:
                    max_cer_phase_s1 = s1_c
                if sf_ct < min_sf_cer_tens:
                    min_sf_cer_tens = sf_ct
                    min_sf_cer_weib = sf_cw
                    gov_cer = {
                        "layer_idx": idx_l, "z_mm": round(z_ev * 1e3, 3), "vc": round(vc, 3),
                        "T_K": round(T_l, 2), "Cer_phase_s1_MPa": round(s1_c, 2),
                        "Cer_phase_comp_MPa": round(comp_c, 2), "SF_tens": round(sf_ct, 4),
                    }
                if sf_cc < min_sf_cer_comp:
                    min_sf_cer_comp = sf_cc

    return {
        "Al_bot_clean_vm_MPa": round(al_face_vm, 3),
        "Cer_top_clean_vm_MPa": round(cer_face_vm, 3),
        "Cer_top_clean_s1_MPa": round(cer_face_s1, 3),
        "Cer_top_clean_comp_MPa": round(cer_face_comp, 3),
        "Al_face_SF": round(layers_thermo[0]["yield_Al_MPa"] / max(al_face_vm, 1e-9), 4),
        "phase_mt": {
            "max_Al_phase_vm_MPa": round(max_al_phase_vm, 2),
            "min_SF_Al_matrix": round(min_sf_al, 4),
            "max_Cer_phase_s1_MPa": round(max_cer_phase_s1, 2),
            "min_SF_Cer_tens": round(min_sf_cer_tens, 4),
            "min_SF_Cer_weibull": round(min_sf_cer_weib, 4),
            "min_SF_Cer_comp": round(min_sf_cer_comp, 4),
            "governing_Al": gov_al,
            "governing_Cer": gov_cer,
        },
    }


def solve_thermo_fe(
    a_m: float,
    b_m: float,
    h_m: float,
    core_frac: float,
    n_grad: float,
    d_hole_m: float = 0.0,
    bc: str = "SSSS",
    inplane_restraint: str = "immovable",
    dT_K: float = 35.0,
    thermal_mode: str = "convective",
    h_conv: float = 1000.0,
    mech_load_N: float = 0.0,
    law: str = "voigt",
    strain_mode: str = "integral",
    n_core: int = 20,
    n_sector: int = 8,
    n_radial: int = 6,
    nx_intact: int = 10,
    ny_intact: int = 10,
    n_modes: int = 3,
    run_buckle: bool = True,
    shear: str = "eq",
) -> dict:
    """
    Coupled Q8 SRI FSDT-S_eq thermomechanical FE solve for Model C:
      1. 1D nonlinear k(z, T) conduction -> T(z) & T-updated section (A, B, D, S_eq).
      2. Thermal (+ optional mechanical) static bending -> w_th & stress field.
      3. Prestressed modal frequencies f1(T)...fm(T) using K + K_g(N - N_T).
      4. Linear thermal buckling lambda_1 & implied dT_cr = lambda_1 * dT_K.
      5. Barlow nodal face stresses + through-thickness Mori-Tanaka phase-level SF.
    """
    prof = solve_1d_temperature_profile(
        h_m, core_frac, n_grad, dT_K,
        mode=thermal_mode, h_conv=h_conv, n_core=n_core, law=law, strain_mode=strain_mode,
    )
    layers_m = prof["layers_mech"]
    layers_t = prof["layers_thermo"]
    sec = compute_section(layers_m)
    N_T, M_T = _thermal_resultants(layers_t)

    if d_hole_m > 1e-9:
        nodes, elems = mesh_holed_rect_q8(a_m, b_m, d_hole_m, n_sector=n_sector, n_radial=n_radial)
    else:
        nodes, elems = mesh_rect_q8(a_m, b_m, nx=nx_intact, ny=ny_intact)

    K, M, f_unit_p, area = _assemble_q8_sri(nodes, elems, sec, shear=shear)
    fixed = _constrained_dofs(nodes, a_m, b_m, bc=bc, inplane_restraint=inplane_restraint)
    free = np.nonzero(~fixed)[0]
    K_ff = K[free, :][:, free]
    M_ff = M[free, :][:, free]

    # Static solve (thermal + optional uniform pressure load)
    f_th = _assemble_thermal_load_and_kg(nodes, elems, sec, N_T, M_T, u_static=None)
    f_tot = f_th.copy()
    if abs(mech_load_N) > 1e-12:
        f_tot += (mech_load_N / area) * f_unit_p

    u_full = np.zeros(5 * nodes.shape[0], dtype=np.float64)
    u_full[free] = spsolve(K_ff, f_tot[free])
    w_nodes = u_full[2::5]
    idx_wmax = int(np.argmax(np.abs(w_nodes)))
    w_signed_um = float(w_nodes[idx_wmax] * 1e6)
    w_abs_um = float(abs(w_signed_um))

    # Geometric stiffness K_g from thermal prestress (N = A*eps0 + B*kap - N_T)
    Kg = _assemble_thermal_load_and_kg(nodes, elems, sec, N_T, M_T, u_static=u_full)
    Kg_ff = Kg[free, :][:, free]

    # Thermal buckling eigenvalue: (-K_g)_ff phi = mu K_ff phi -> lambda_1 = 1 / mu_max
    lam_buck = float("inf")
    dT_cr_implied = float("inf")
    if run_buckle and dT_K > 1e-9:
        G_ff = (-Kg_ff).tocsc()
        mu_vals, _ = eigsh(G_ff, k=2, M=K_ff, which="LA")
        mu_pos = mu_vals[mu_vals > 1e-12]
        if len(mu_pos) > 0:
            lam_buck = float(1.0 / np.max(mu_pos))
            dT_cr_implied = float(lam_buck * dT_K)

    # Prestressed modal frequencies: (K + K_g)_ff phi = omega^2 M_ff phi
    buckled = bool(lam_buck <= 1.0)
    if buckled:
        modes_T_Hz = [0.0] * n_modes
    else:
        K_pre = (K_ff + Kg_ff).tocsc()
        eigvals, _ = eigsh(K_pre, k=n_modes, M=M_ff, sigma=0.0, which="LM")
        eigvals = np.sort(eigvals)
        modes_T_Hz = [round(float(math.sqrt(max(ev, 0.0)) / (2.0 * math.pi)), 2) for ev in eigvals]

    stresses = _recover_thermo_stresses_and_phase_sf(
        nodes, elems, u_full, layers_t, a_m, b_m, h_m, strain_mode=strain_mode,
    )

    return {
        "dT_K": float(dT_K),
        "thermal_mode": thermal_mode,
        "h_conv_Wm2K": float(h_conv),
        "bc": bc,
        "inplane_restraint": inplane_restraint,
        "T_bot_K": round(prof["T_bot_K"], 3),
        "T_Al_max_K": round(prof["T_Al_max_K"], 3),
        "T_top_K": round(prof["T_top_K"], 3),
        "q_flux_kWm2": round(prof["q_flux_Wm2"] / 1e3, 3),
        "N_T_kN_per_m": round(N_T / 1e3, 3),
        "M_T_N": round(M_T, 3),
        "w_th_signed_um": round(w_signed_um, 3),
        "w_th_abs_um": round(w_abs_um, 3),
        "f1_T_Hz": modes_T_Hz[0],
        "modes_T_Hz": modes_T_Hz,
        "lam_buck": round(lam_buck, 4) if math.isfinite(lam_buck) else None,
        "dT_cr_implied_K": round(dT_cr_implied, 2) if math.isfinite(dT_cr_implied) else None,
        "buckled": buckled,
        "stresses": stresses,
        "tier": "tier1a_fe_q8_sri_thermo",
    }


def solve_updated_thermal_buckling(
    a_m: float,
    b_m: float,
    h_m: float,
    core_frac: float,
    n_grad: float,
    d_hole_m: float = 0.0,
    bc: str = "SSSS",
    inplane_restraint: str = "immovable",
    dT_init_K: float = 35.0,
    thermal_mode: str = "convective",
    h_conv: float = 1000.0,
    law: str = "voigt",
    strain_mode: str = "integral",
    max_iter: int = 8,
    tol_lam: float = 1e-3,
    n_sector: int = 8,
    n_radial: int = 6,
) -> dict:
    """
    Fixed-point T-updated thermal buckling solver:
      Iterates dT^{(k+1)} = lambda_1(dT^{(k)}) * dT^{(k)} updating T(z), E(T), and eps_th(T)
      until |lambda_1 - 1.0| < tol_lam.
    """
    dT_curr = float(dT_init_K)
    history = []
    for it in range(max_iter):
        res = solve_thermo_fe(
            a_m, b_m, h_m, core_frac, n_grad, d_hole_m=d_hole_m,
            bc=bc, inplane_restraint=inplane_restraint, dT_K=dT_curr,
            thermal_mode=thermal_mode, h_conv=h_conv, mech_load_N=0.0,
            law=law, strain_mode=strain_mode, n_sector=n_sector, n_radial=n_radial,
            n_modes=1, run_buckle=True,
        )
        lam = res["lam_buck"]
        dT_imp = res["dT_cr_implied_K"]
        history.append({
            "iter": it, "eval_dT_K": round(dT_curr, 2),
            "lambda_1": lam, "implied_dT_cr_K": dT_imp,
            "T_Al_max_K": res["T_Al_max_K"],
            "Al_face_vm_MPa": res["stresses"]["Al_bot_clean_vm_MPa"],
            "min_SF_Al_matrix": res["stresses"]["phase_mt"]["min_SF_Al_matrix"],
        })
        if lam is None or dT_imp is None:
            return {"converged": False, "dT_cr_K": None, "history": history}
        if abs(lam - 1.0) < tol_lam:
            return {"converged": True, "dT_cr_K": round(dT_imp, 2), "n_iter": it + 1, "history": history}
        # Mildly damped update if needed, exact Newton-like step otherwise
        dT_curr = float(max(5.0, min(dT_imp, 2500.0)))

    return {"converged": False, "dT_cr_K": history[-1]["implied_dT_cr_K"], "n_iter": max_iter, "history": history}
