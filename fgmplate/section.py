"""Single canonical split-invariant laminated/FGM section integrator (A, B, D, S_eq, I0..I2)."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class SectionProperties:
    A: np.ndarray       # (3, 3) extensional stiffness [N/m]
    B: np.ndarray       # (3, 3) bending-extension coupling [N]
    D: np.ndarray       # (3, 3) flexural stiffness [N*m]
    S_eq: float         # equilibrium (energy-consistent) transverse shear stiffness [N/m]
    S_56: float         # k=5/6 transverse shear stiffness [N/m]
    z0: float           # neutral-axis offset B11 / A11 [m]
    D_eff: float        # reduced flexural stiffness D11 - B11^2 / A11 [N*m]
    I0: float           # areal mass [kg/m^2]
    I1: float           # first mass moment [kg/m]
    I2: float           # rotary inertia [kg]


def compute_section(
    layers: list[tuple[float, float, float, float, float]],
    ng: int = 8,
) -> SectionProperties:
    """
    Compute exact ABD matrices, inertia (I0, I1, I2), and split-invariant equilibrium
    transverse shear stiffness S_eq for a list of (z_bot, z_top, E, nu, rho) layers.
    """
    A = np.zeros((3, 3), dtype=np.float64)
    B = np.zeros((3, 3), dtype=np.float64)
    D = np.zeros((3, 3), dtype=np.float64)
    I0 = I1 = I2 = 0.0
    S_raw = 0.0

    for za, zb, E, nu, rho in layers:
        dz = zb - za
        if dz <= 0.0:
            continue
        Q11 = E / (1.0 - nu * nu)
        Q12 = nu * Q11
        G = E / (2.0 * (1.0 + nu))
        Qmat = np.array([[Q11, Q12, 0.0], [Q12, Q11, 0.0], [0.0, 0.0, G]], dtype=np.float64)

        m0 = zb - za
        m1 = 0.5 * (zb ** 2 - za ** 2)
        m2 = (zb ** 3 - za ** 3) / 3.0

        A += Qmat * m0
        B += Qmat * m1
        D += Qmat * m2
        I0 += rho * m0
        I1 += rho * m1
        I2 += rho * m2
        S_raw += G * m0

    z0 = float(B[0, 0] / A[0, 0])
    D_eff = float(D[0, 0] - (B[0, 0] ** 2) / A[0, 0])

    # Split-invariant energy-consistent (equilibrium) shear stiffness S_eq
    xi_g, w_g = np.polynomial.legendre.leggauss(ng)
    cum = 0.0
    U_sh = 0.0
    for za, zb, E, nu, _ in layers:
        dz = zb - za
        if dz <= 0.0:
            continue
        Qi = E / (1.0 - nu * nu)
        Gi = E / (2.0 * (1.0 + nu))
        for xi, wi in zip(xi_g, w_g):
            z = 0.5 * (za + zb) + 0.5 * dz * xi
            Fz = cum + Qi * (0.5 * (z ** 2 - za ** 2) - z0 * (z - za))
            U_sh += (0.5 * dz * wi) * (Fz ** 2) / Gi
        cum += Qi * (0.5 * (zb ** 2 - za ** 2) - z0 * (zb - za))

    S_eq = float((D_eff ** 2) / U_sh)
    S_56 = float((5.0 / 6.0) * S_raw)

    return SectionProperties(
        A=A, B=B, D=D, S_eq=S_eq, S_56=S_56,
        z0=z0, D_eff=D_eff, I0=float(I0), I1=float(I1), I2=float(I2),
    )
