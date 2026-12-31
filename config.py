import os
import math
from pathlib import Path
import numpy as np

# Portable project root: honours PINN_PROJECT_DIR env var, otherwise resolves repo directory
BASE_DIR = Path(os.environ.get("PINN_PROJECT_DIR", Path(__file__).resolve().parent))
RESULTS_DIR = BASE_DIR / "results"
FIG_DIR = BASE_DIR / "paper_figures"
WORK_DIR = BASE_DIR / "ansys_temp"

T_REF_K = 300.0

# Formal ASME V&V 10 acceptance criteria for valid operational envelope
ACCEPTANCE_CRITERIA = {
    "f1_pct": 3.0,          # Fundamental frequency error <= +/-3%
    "w_max_pct": 5.0,       # Peak deflection error <= +/-5%
    "rim_stress_pct": 10.0, # Hole-rim stress error <= +/-10%
    "buckling_pct": 5.0,    # Elastic buckling load error <= +/-5%
    "shell_vs_3d_pct": 2.0, # SHELL281 vs 3D SOLID186 model-form validity threshold
}

# Constituent physical strength & thermal limits (dense Al2O3 & 6061-T6/structural Al at 300 K)
MATERIAL_LIMITS = {
    "Al_E_Pa": 70e9,
    "Al_rho": 2707.0,
    "Al_nu": 0.30,
    "Al_yield_MPa": 275.0,       # Tension & compression yield (von Mises)
    "Al_melt_K": 933.0,          # Aluminium melting point
    "Al_soften_K": 600.0,        # Severe thermal softening threshold
    "Al2O3_E_Pa": 380e9,
    "Al2O3_rho": 3800.0,
    "Al2O3_nu": 0.30,
    "Al2O3_tensile_MPa": 300.0,  # Mean brittle max principal tension limit (sigma_1)
    "Al2O3_weibull_MPa": 150.0,  # Conservative Weibull design allowable (SF = 2.0)
    "Al2O3_comp_MPa": 2200.0,    # Dense alumina compressive strength (|sigma_3|)
}

# Verified Model C operational envelope (enforced as hard gates in emulator/inverse API)
VERIFIED_DOMAIN_MODELC = {
    "a_mm": (100.0, 180.0),              # Observed Model C training support (100.05..179.99 mm)
    "b_mm": (80.0, 160.0),               # Observed Model C training support (80.12..159.85 mm)
    "h_mm": (4.0, 12.0),                 # Observed Model C training support (4.01..12.00 mm)
    "core_frac": (0.0, 0.80),            # Observed discrete training support (0.0..0.80; continuous interpolation screened)
    "n_grad": (0.0, 10.0),               # Practical design range inside observed [0.0, 98.6]
    "d_over_min_ab": (0.00, 0.40),       # Strict ID range (note: D=0 intact plates carry higher stress-tail error)
    "d_over_min_ab_al": (0.00, 0.60),    # Extended to 0.60 via +12 large-hole AL bundle
    "min_ab_over_h": 10.0,               # Verified against 3D SOLID186 <=2% (4 thick points audited at a/h=7.0)
    "aspect_ratio_max": 2.2,
    "load_N_train": 1000.0,              # Primary training load (linear elastic scaling flagged above/below 1000 N)
    "load_N_max": 2500.0,                # Linear elastic static screening ceiling
    "dT_hot_elastic_K": 50.0,            # Immovable SSSS-I bottom-Al elastic ceiling
    "dT_hot_sf15_K": 35.0,               # Immovable SSSS-I bottom-Al SF >= 1.5 ceiling (core compressive yield lower)
    "h_conv_Wm2K": (200.0, 5000.0),
    "zeta": (0.005, 0.08),               # Verified dynamic damping ratio range (no silent clipping)
    "td_ratio": (0.25, 2.0),             # Verified pulse duration ratio td/T1 range (no silent clipping)
}

# Explicit DOF-level boundary condition specifications (critical for asymmetric B != 0 plates)
BC_DOF_SPECS = {
    "SSSS-M": {"x_edges": ("UY", "UZ", "ROTX"), "y_edges": ("UX", "UZ", "ROTY"), "in_plane": "movable"},
    "SSSS-I": {"x_edges": ("UX", "UY", "UZ", "ROTX"), "y_edges": ("UX", "UY", "UZ", "ROTY"), "in_plane": "immovable"},
    "CCCC":   {"x_edges": ("ALL",), "y_edges": ("ALL",), "in_plane": "immovable"},
    "SCSC":   {"x_edges": ("UY", "UZ", "ROTX"), "y_edges": ("ALL",), "in_plane": "mixed"},
    "CSCS":   {"x_edges": ("ALL",), "y_edges": ("UX", "UZ", "ROTY"), "in_plane": "mixed"},
    "CFCF":   {"x_edges": ("ALL",), "y_edges": (), "in_plane": "free_y"},
    "CFFF":   {"x_edges_x0": ("ALL",), "x_edges_xa": (), "y_edges": (), "in_plane": "cantilever"},
}

BC_DEFINITIONS = {
    "SSSS-M": "Movable simply supported: uz=0 on all 4 edges; uy=rotx=0 on x=0,a (ux free); ux=roty=0 on y=0,b (uy free). Baseline Model C f1 = 3143.12 Hz.",
    "SSSS-I": "Immovable simply supported: ux=uy=uz=0 on all 4 edges, rotations free. Baseline Model C f1 = 3583 Hz (+14.0% due to D/D_eff = 1.4908).",
    "CCCC":   "Fully clamped: ux=uy=uz=rotx=roty=rotz=0 on all 4 edges. Baseline Model C f1 = 5844.37 Hz.",
}


def material_props_T(T_K: float, vc: float, homogenization: str = "voigt"):
    """
    Canonical temperature-dependent Al/Al2O3 properties strictly anchored to room-temperature
    MATERIAL_LIMITS at T_REF_K = 300 K (E_Al = 70 GPa, E_Al2O3 = 380 GPa).
    Returns dict with E_Pa, nu, alpha_inst_1_K, alpha_secant_1_K, eps_th, k_WmK, rho_kgm3, yield_Al_MPa.
    """
    vc = float(np.clip(vc, 0.0, 1.0))
    if float(T_K) < T_REF_K - 1e-6:
        raise ValueError(f"material_props_T is valid only for T_K >= {T_REF_K} K (got {T_K} K; cooling below T_ref is not modeled).")
    dT = max(0.0, float(T_K) - T_REF_K)
    E_al = MATERIAL_LIMITS["Al_E_Pa"] * max(0.55, 1.0 - 4.5e-4 * dT)
    E_ce = MATERIAL_LIMITS["Al2O3_E_Pa"] * max(0.85, 1.0 - 1.1e-4 * dT)
    nu = MATERIAL_LIMITS["Al_nu"]

    # Instantaneous CTE: alpha(T) = alpha0 * (1 + c * (T - T_ref))
    al0_al, c_al = 23.1e-6, 3.5e-4
    al0_ce, c_ce = 7.4e-6, 2.5e-4
    al_inst_al = al0_al * (1.0 + c_al * dT)
    al_inst_ce = al0_ce * (1.0 + c_ce * dT)
    # Exact integral thermal strain: int_{T_ref}^{T} alpha(tau) dtau
    eps_al = al0_al * (dT + 0.5 * c_al * (dT ** 2))
    eps_ce = al0_ce * (dT + 0.5 * c_ce * (dT ** 2))
    al_sec_al = (eps_al / dT) if dT > 1e-9 else al0_al
    al_sec_ce = (eps_ce / dT) if dT > 1e-9 else al0_ce

    k_al = 204.0 * max(0.85, 1.0 - 1.2e-4 * dT)
    k_ce = 36.0 * ((T_REF_K / max(float(T_K), 250.0)) ** 0.85)
    yield_al = MATERIAL_LIMITS["Al_yield_MPa"] * max(0.35, 1.0 - 6.0e-4 * dT)

    if homogenization == "mori_tanaka":
        E_eff = mori_tanaka_modulus(E_al, E_ce, vc, nu=nu)
    else:
        E_eff = E_al + (E_ce - E_al) * vc

    al_inst = al_inst_al + (al_inst_ce - al_inst_al) * vc
    al_sec = al_sec_al + (al_sec_ce - al_sec_al) * vc
    eps_th = eps_al + (eps_ce - eps_al) * vc
    k_eff = k_al + (k_ce - k_al) * vc
    rho_eff = MATERIAL_LIMITS["Al_rho"] + (MATERIAL_LIMITS["Al2O3_rho"] - MATERIAL_LIMITS["Al_rho"]) * vc
    return {
        "E_Pa": float(E_eff), "nu": float(nu),
        "alpha_inst_1_K": float(al_inst), "alpha_secant_1_K": float(al_sec),
        "eps_th": float(eps_th), "k_WmK": float(k_eff), "rho_kgm3": float(rho_eff),
        "yield_Al_MPa": float(yield_al),
    }


def local_constituent_allowables(vc: float, T_K: float = 300.0):
    """
    Conservative local allowable envelope across graded Al/Al2O3 sub-layers (vc in [0, 1]):
    - Metal-dominated / ductile matrix (vc < 0.5): von Mises yield degrades with T and ceramic embrittlement.
    - Ceramic-bearing sub-layers (vc > 0): principal tension governed by brittle tensile strength (300 MPa mean / 150 MPa Weibull)
      and compressive limit interpolated smoothly between Al yield (275 MPa) and Al2O3 compression (2200 MPa).
    """
    vc = float(np.clip(vc, 0.0, 1.0))
    sy_al = MATERIAL_LIMITS["Al_yield_MPa"] * max(0.35, 1.0 - 6.0e-4 * max(0.0, T_K - T_REF_K))
    # Smooth dual-bound allowables (no discontinuous jump at vc=0.85):
    # - al_matrix_yield_MPa: conservative pure-Al-matrix compressive/ductile yield bound
    # - tens_allow_MPa: smooth tensile transition (sy_al -> Al2O3 300 MPa mean)
    # - comp_allow_MPa: rule-of-mixtures compressive envelope (sy_al -> Al2O3 2200 MPa)
    sig_t_allow = sy_al * (1.0 - vc) + MATERIAL_LIMITS["Al2O3_tensile_MPa"] * vc
    sig_c_allow = sy_al * (1.0 - vc) + MATERIAL_LIMITS["Al2O3_comp_MPa"] * vc
    return {
        "vm_allow_MPa": float(sig_t_allow),
        "al_matrix_yield_MPa": float(sy_al),
        "tens_allow_MPa": float(sig_t_allow),
        "comp_allow_MPa": float(sig_c_allow),
    }


def mori_tanaka_modulus(E_m: float, E_c: float, vc: float, nu: float = 0.30) -> float:
    """Isotropic Mori-Tanaka effective Young's modulus for spherical ceramic inclusions (c) in metal matrix (m)."""
    vc = float(np.clip(vc, 0.0, 1.0))
    vm = 1.0 - vc
    Km = E_m / (3.0 * (1.0 - 2.0 * nu))
    Kc = E_c / (3.0 * (1.0 - 2.0 * nu))
    Gm = E_m / (2.0 * (1.0 + nu))
    Gc = E_c / (2.0 * (1.0 + nu))
    K_eff = Km + vc * (Kc - Km) / (1.0 + vm * (Kc - Km) / (Km + (4.0 / 3.0) * Gm))
    f1 = Gm * (9.0 * Km + 8.0 * Gm) / (6.0 * (Km + 2.0 * Gm))
    G_eff = Gm + vc * (Gc - Gm) / (1.0 + vm * (Gc - Gm) / (Gm + f1))
    return 9.0 * K_eff * G_eff / (3.0 * K_eff + G_eff)


def compute_layered_section(layers, nu: float = 0.30):
    """
    Compute exact full 6x6 ABD stiffness matrix, scalar A/B/D, shifted neutral plane z0,
    reduced bending stiffness D_eff (assumes zero in-plane resultant N=0), Voigt & equilibrium-derived shear stiffness S_voigt/S_eq (aliased as S_exact),
    and full inertia moments I0, I1 (mass-centroid coupling), I2 (about z0), I2_mid (about z=0).
    layers: list of (z_bot, z_top, E_Pa, rho_kgm3)
    """
    A = B = D = m_bar = I1 = I2_mid = G_int = 0.0
    for za, zb, Ei, ri in layers:
        Qi = Ei / (1.0 - nu ** 2)
        Gi = Ei / (2.0 * (1.0 + nu))
        dz = zb - za
        A += Qi * dz
        B += Qi * 0.5 * (zb ** 2 - za ** 2)
        D += Qi * (1.0 / 3.0) * (zb ** 3 - za ** 3)
        m_bar += ri * dz
        I1 += ri * 0.5 * (zb ** 2 - za ** 2)
        I2_mid += ri * (1.0 / 3.0) * (zb ** 3 - za ** 3)
        G_int += Gi * dz

    z0 = B / A
    z_mass = I1 / m_bar
    D_eff = D - (B ** 2) / A
    S_voigt = (5.0 / 6.0) * G_int

    U_sh = I2 = cum = 0.0
    xig, wg = np.polynomial.legendre.leggauss(5)
    for za, zb, Ei, ri in layers:
        Qi = Ei / (1.0 - nu ** 2)
        Gi = Ei / (2.0 * (1.0 + nu))
        I2 += ri * (1.0 / 3.0) * ((zb - z0) ** 3 - (za - z0) ** 3)
        for xg, wv in zip(xig, wg):
            z = 0.5 * (za + zb) + 0.5 * (zb - za) * xg
            Fz = cum + Qi * (0.5 * (z ** 2 - za ** 2) - z0 * (z - za))
            U_sh += (0.5 * (zb - za) * wv) * (Fz ** 2) / Gi
        cum += Qi * (0.5 * (zb ** 2 - za ** 2) - z0 * (zb - za))

    S_exact = (D_eff ** 2) / U_sh
    Q_iso = np.array([[1.0, nu, 0.0], [nu, 1.0, 0.0], [0.0, 0.0, 0.5 * (1.0 - nu)]], dtype=float)
    A_mat, B_mat, D_mat = A * Q_iso, B * Q_iso, D * Q_iso
    ABD = np.block([[A_mat, B_mat], [B_mat, D_mat]])
    D_star_mat = D_mat - B_mat @ np.linalg.solve(A_mat, B_mat)

    return {
        "A": A, "B": B, "D": D, "z0": z0, "z_mass": z_mass,
        "D_eff": D_eff, "D_ratio": D / D_eff,
        "S_voigt": S_voigt, "S_eq": S_exact, "S_exact": S_exact,
        "m_bar": m_bar, "I0": m_bar, "I1": I1, "I2": I2, "I2_mid": I2_mid,
        "ABD": ABD, "D_star": D_star_mat,
    }


def build_modelC_layers(h: float = 0.005, cf: float = 0.60, n: float = 2.0,
                        n_core: int = 20, homogenization: str = "voigt"):
    """Build 22-layer asymmetric Model C stack (pure Al bot, power-law core, pure Al2O3 top)."""
    E_Al, E_Cer = MATERIAL_LIMITS["Al_E_Pa"], MATERIAL_LIMITS["Al2O3_E_Pa"]
    r_Al, r_Cer = MATERIAL_LIMITS["Al_rho"], MATERIAL_LIMITS["Al2O3_rho"]
    t1, t2, t3, t4 = -0.5 * h, -0.5 * cf * h, 0.5 * cf * h, 0.5 * h
    layers = []
    if t2 > t1 + 1e-12:
        layers.append((t1, t2, E_Al, r_Al))
    if cf > 1e-6 and (t3 > t2 + 1e-12):
        zs = np.linspace(t2, t3, n_core + 1)
        for i in range(n_core):
            zm = 0.5 * (zs[i] + zs[i + 1])
            vc = 1.0 if n <= 0.0 else ((zm - t2) / (t3 - t2)) ** n
            if homogenization == "mori_tanaka":
                Ei = mori_tanaka_modulus(E_Al, E_Cer, vc)
            else:
                Ei = E_Al + (E_Cer - E_Al) * vc
            ri = r_Al + (r_Cer - r_Al) * vc
            layers.append((float(zs[i]), float(zs[i + 1]), float(Ei), float(ri)))
    if t4 > t3 + 1e-12:
        layers.append((t3, t4, E_Cer, r_Cer))
    return layers
