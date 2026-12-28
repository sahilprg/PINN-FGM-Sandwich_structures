import os
import math
from pathlib import Path
import numpy as np

# Portable project root: honours PINN_PROJECT_DIR env var, otherwise resolves repo directory
BASE_DIR = Path(os.environ.get("PINN_PROJECT_DIR", Path(__file__).resolve().parent))
RESULTS_DIR = BASE_DIR / "results"
FIG_DIR = BASE_DIR / "paper_figures"
WORK_DIR = BASE_DIR / "ansys_temp"

# Formal ASME V&V 10 acceptance criteria for valid operational envelope
# Valid domain: 0.06 <= D/min(a,b) <= 0.50, min(a,b)/h >= 8 (subject to SOLID186 validity map)
ACCEPTANCE_CRITERIA = {
    "f1_pct": 3.0,          # Fundamental frequency error <= +/-3%
    "w_max_pct": 5.0,       # Peak deflection error <= +/-5%
    "rim_stress_pct": 10.0, # Hole-rim stress error <= +/-10%
    "buckling_pct": 5.0,    # Elastic buckling load error <= +/-5%
    "shell_vs_3d_pct": 2.0, # SHELL281 vs 3D SOLID186 model-form validity threshold
}

# Constituent physical strength & thermal limits (typical dense Al2O3 & 6061-T6/structural Al)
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
    "Al2O3_tensile_MPa": 300.0,  # Brittle max principal tension limit (sigma_1)
    "Al2O3_comp_MPa": 2200.0,    # Dense alumina compressive strength (|sigma_3|)
}

# Explicit in-plane boundary condition definitions (critical for asymmetric B != 0 plates)
BC_DEFINITIONS = {
    "SSSS-M": "Movable simply supported: uz=0 on all 4 edges; uy=rotx=0 on x=0,a (ux free); ux=roty=0 on y=0,b (uy free). Baseline Model C f1 = 3143.12 Hz.",
    "SSSS-I": "Immovable simply supported: ux=uy=uz=0 on all 4 edges, rotations free. Baseline Model C f1 = 3583 Hz (+14.0% due to D/D_eff = 1.4908).",
    "CCCC":   "Fully clamped: ux=uy=uz=rotx=roty=rotz=0 on all 4 edges. Baseline Model C f1 = 5844.37 Hz.",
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
    Compute exact ABD section integrals, shifted neutral plane z0, reduced bending stiffness D_eff,
    Voigt shear stiffness S_voigt, equilibrium shear stiffness S_exact, areal mass m_bar, and rotary inertia I2.
    layers: list of (z_bot, z_top, E_Pa, rho_kgm3)
    """
    A = B = D = m_bar = G_int = 0.0
    for za, zb, Ei, ri in layers:
        Qi = Ei / (1.0 - nu ** 2)
        Gi = Ei / (2.0 * (1.0 + nu))
        dz = zb - za
        A += Qi * dz
        B += Qi * 0.5 * (zb ** 2 - za ** 2)
        D += Qi * (1.0 / 3.0) * (zb ** 3 - za ** 3)
        m_bar += ri * dz
        G_int += Gi * dz

    z0 = B / A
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
        cum += Qi * (0.5 * (zb ** 2 - za ** 2) - z0 * (z - za))

    S_exact = (D_eff ** 2) / U_sh
    return {
        "A": A, "B": B, "D": D, "z0": z0, "D_eff": D_eff,
        "D_ratio": D / D_eff, "S_voigt": S_voigt, "S_exact": S_exact,
        "m_bar": m_bar, "I2": I2,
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
