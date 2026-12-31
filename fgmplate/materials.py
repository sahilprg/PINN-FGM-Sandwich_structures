"""Canonical material library, Voigt / Mori-Tanaka homogenization, and layup builders."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class IsotropicMaterial:
    name: str
    E: float        # Pa
    nu: float       # dimensionless
    rho: float      # kg/m^3


MATERIALS = {
    "Al": IsotropicMaterial("Al", 70.0e9, 0.30, 2707.0),
    "Al2O3": IsotropicMaterial("Al2O3", 380.0e9, 0.30, 3800.0),
    "PE_Wax": IsotropicMaterial("PE_Wax", 500.0e6, 0.40, 940.0),
    "Ti6Al4V": IsotropicMaterial("Ti6Al4V", 110.0e9, 0.31, 4430.0),
    "ZrO2": IsotropicMaterial("ZrO2", 200.0e9, 0.30, 5700.0),
    "SiC": IsotropicMaterial("SiC", 427.0e9, 0.17, 3100.0),
}


def homogenize(
    vc: float,
    metal: IsotropicMaterial = MATERIALS["Al"],
    ceramic: IsotropicMaterial = MATERIALS["Al2O3"],
    law: str = "voigt",
    fixed_nu: float | None = None,
) -> tuple[float, float, float]:
    """
    Return (E_eff, nu_eff, rho_eff) for ceramic volume fraction vc in [0, 1].
    Supports 'voigt' (rule of mixtures) and 'mori_tanaka' (metal matrix, ceramic inclusions).
    """
    vc = float(np.clip(vc, 0.0, 1.0))
    vm = 1.0 - vc
    rho = vm * metal.rho + vc * ceramic.rho

    if law == "voigt":
        E = vm * metal.E + vc * ceramic.E
        nu = float(fixed_nu) if fixed_nu is not None else (vm * metal.nu + vc * ceramic.nu)
        return float(E), float(nu), float(rho)

    if law == "mori_tanaka":
        Km = metal.E / (3.0 * (1.0 - 2.0 * metal.nu))
        Gm = metal.E / (2.0 * (1.0 + metal.nu))
        Kc = ceramic.E / (3.0 * (1.0 - 2.0 * ceramic.nu))
        Gc = ceramic.E / (2.0 * (1.0 + ceramic.nu))
        K_eff = Km + (vc * (Kc - Km)) / (1.0 + vm * (Kc - Km) / (Km + (4.0 / 3.0) * Gm))
        f1 = Gm * (9.0 * Km + 8.0 * Gm) / (6.0 * (Km + 2.0 * Gm))
        G_eff = Gm + (vc * (Gc - Gm)) / (1.0 + vm * (Gc - Gm) / (Gm + f1))
        E_eff = 9.0 * K_eff * G_eff / (3.0 * K_eff + G_eff)
        nu_eff = (3.0 * K_eff - 2.0 * G_eff) / (2.0 * (3.0 * K_eff + G_eff))
        if fixed_nu is not None:
            nu_eff = float(fixed_nu)
        return float(E_eff), float(nu_eff), float(rho)

    raise ValueError(f"Unknown homogenization law '{law}'. Use 'voigt' or 'mori_tanaka'.")


def build_modelC_layers(
    h_m: float,
    core_frac: float,
    n_grad: float,
    n_core: int = 20,
    law: str = "voigt",
    metal: IsotropicMaterial = MATERIALS["Al"],
    ceramic: IsotropicMaterial = MATERIALS["Al2O3"],
    fixed_nu: float | None = 0.30,
) -> list[tuple[float, float, float, float, float]]:
    """
    Build asymmetric Model C 22-layer section:
      bottom pure metal face | n_core power-law graded sublayers V_c(s) = s^n | top pure ceramic face.
    Returns list of (z_bot, z_top, E, nu, rho) in SI units.
    """
    h = float(h_m)
    cf = float(core_frac)
    n = float(n_grad)
    t_core = h * cf
    t_face = 0.5 * (h - t_core)
    z1 = -0.5 * h
    z2 = z1 + t_face
    z3 = z2 + t_core
    z4 = 0.5 * h

    layers = []
    if t_face > 1e-12:
        E_m, nu_m, rho_m = homogenize(0.0, metal, ceramic, law=law, fixed_nu=fixed_nu)
        layers.append((z1, z2, E_m, nu_m, rho_m))

    if t_core > 1e-12:
        zs = np.linspace(z2, z3, n_core + 1)
        for i in range(n_core):
            za, zb = float(zs[i]), float(zs[i + 1])
            s_mid = (0.5 * (za + zb) - z2) / t_core
            vc = 1.0 if n <= 0.0 else (s_mid ** n)
            E_i, nu_i, rho_i = homogenize(vc, metal, ceramic, law=law, fixed_nu=fixed_nu)
            layers.append((za, zb, E_i, nu_i, rho_i))

    if t_face > 1e-12:
        E_c, nu_c, rho_c = homogenize(1.0, metal, ceramic, law=law, fixed_nu=fixed_nu)
        layers.append((z3, z4, E_c, nu_c, rho_c))

    return layers
