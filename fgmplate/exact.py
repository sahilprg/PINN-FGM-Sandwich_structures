"""Tier 0: Exact 3D elasticity and FSDT-S_eq Navier solver for intact simply-supported plates."""
import os
import sys
import math

from fgmplate.section import compute_section

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_BENCH = os.path.join(_ROOT, "benchmarks")
if _BENCH not in sys.path:
    sys.path.insert(0, _BENCH)

import fgm_sandwich_exact as _fx  # noqa: E402


def _layers_to_callables(layers):
    bnds = [layers[0][0]] + [l[1] for l in layers]
    def E_fn(z):
        for za, zb, E, nu, rho in layers:
            if za - 1e-12 <= z <= zb + 1e-12:
                return E
        return layers[-1][2]
    def rho_fn(z):
        for za, zb, E, nu, rho in layers:
            if za - 1e-12 <= z <= zb + 1e-12:
                return rho
        return layers[-1][4]
    return E_fn, rho_fn, bnds


def _k_factor(layers, shear: str) -> float:
    if shear == "eq":
        sec = compute_section(layers)
        s_raw = sec.S_56 * (6.0 / 5.0)
        return float(sec.S_eq / s_raw)
    return 5.0 / 6.0


def solve_navier_fsdt(
    layers: list[tuple[float, float, float, float, float]],
    a_m: float,
    b_m: float,
    q0_Pa: float = 1.0,
    shear: str = "eq",
    nu: float = 0.30,
) -> dict:
    """Exact Navier FSDT solution (SSSS-M diaphragm) for bisinusoidal load q0."""
    E_fn, rho_fn, bnds = _layers_to_callables(layers)
    k_val = _k_factor(layers, shear)
    res = _fx.fsdt_navier(E_fn, rho_fn, bnds, a_m, b_m, q0=q0_Pa, nu=nu, k=k_val)
    return {
        "f1_Hz": float(res["omega"] / (2.0 * math.pi)),
        "w_sin_m": float(abs(res["w"])),
        "tier": "tier0_navier_fsdt",
    }


def solve_exact_3d(
    layers: list[tuple[float, float, float, float, float]],
    a_m: float,
    b_m: float,
    q0_Pa: float = 1.0,
    nu: float = 0.30,
    nsub: int = 4,
) -> dict:
    """Exact 3D elasticity transfer-matrix solution (SSSS-M diaphragm)."""
    E_fn, rho_fn, bnds = _layers_to_callables(layers)
    k_val = _k_factor(layers, "eq")
    nav = _fx.fsdt_navier(E_fn, rho_fn, bnds, a_m, b_m, q0=q0_Pa, nu=nu, k=k_val)
    om = _fx.exact3d_freq(E_fn, rho_fn, bnds, a_m, b_m, nu=nu, w_guess=nav["omega"], nsub=nsub)
    w_mid = abs(_fx.exact3d_bending(E_fn, rho_fn, bnds, a_m, b_m, q0_Pa, nu=nu, z_out=0.0, nsub=nsub)[2])
    return {
        "f1_Hz": float(om / (2.0 * math.pi)),
        "w_sin_m": float(w_mid),
        "tier": "tier0_exact_3d",
    }
