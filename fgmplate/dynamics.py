"""
Phase 3: Multi-Mode Modal Superposition Dynamics (Harmonic FRF & Half-Sine Shock Transient)
directly from the fgmplate Q8 SRI FSDT-S_eq eigenbasis (zero ANSYS, zero fixed-ratio heuristics).
"""
import math
import numpy as np
from scipy.sparse.linalg import spsolve, eigsh

from fgmplate.section import SectionProperties
from fgmplate.fsdt_fe import (
    mesh_rect_q8, mesh_holed_rect_q8, _assemble_q8_sri, _constrained_dofs,
)


def _duhamel_half_sine_unit(t: np.ndarray, wn: float, zeta: float, td: float) -> np.ndarray:
    """
    Exact analytical response q(t) of unit-mass oscillator:
      q'' + 2*zeta*wn*q' + wn^2*q = sin(pi*t/td) for 0 <= t <= td, else 0
    with q(0)=0, q'(0)=0. Returned normalized by static limit (1 / wn^2), i.e. DAF_n(t).
    """
    wd = wn * math.sqrt(max(1.0 - zeta * zeta, 1e-12))
    wp = math.pi / td
    r = wp / wn

    # Steady-state forced coefficients: A*sin(wp*t) + B*cos(wp*t)
    denom = (1.0 - r * r) ** 2 + (2.0 * zeta * r) ** 2
    A = (1.0 - r * r) / denom
    B = -(2.0 * zeta * r) / denom

    # Homogeneous coefficients matching q(0)=0, q'(0)=0
    C1 = -B
    C2 = (zeta * wn * C1 - A * wp) / wd

    # State at t = td for free-vibration phase (t > td)
    e_td = math.exp(-zeta * wn * td)
    c_td, s_td = math.cos(wd * td), math.sin(wd * td)
    # At t = td: sin(wp*td)=0, cos(wp*td)=-1
    q_td = -B + e_td * (C1 * c_td + C2 * s_td)
    v_td = -A * wp + e_td * ((-zeta * wn * C1 + wd * C2) * c_td + (-zeta * wn * C2 - wd * C1) * s_td)

    out = np.zeros_like(t, dtype=np.float64)
    m_for = t <= td
    tf = t[m_for]
    ef = np.exp(-zeta * wn * tf)
    out[m_for] = A * np.sin(wp * tf) + B * np.cos(wp * tf) + ef * (C1 * np.cos(wd * tf) + C2 * np.sin(wd * tf))

    m_free = ~m_for
    if np.any(m_free):
        dt = t[m_free] - td
        er = np.exp(-zeta * wn * dt)
        D1 = q_td
        D2 = (v_td + zeta * wn * q_td) / wd
        out[m_free] = er * (D1 * np.cos(wd * dt) + D2 * np.sin(wd * dt))

    return out


def solve_modal_dynamics(
    sec: SectionProperties,
    a_m: float,
    b_m: float,
    d_hole_m: float = 0.0,
    bc: str = "SSSS",
    inplane_restraint: str = "movable",
    load_N: float = 1000.0,
    zeta: float = 0.02,
    td_ratio: float = 0.50,
    n_modes: int = 8,
    n_sector: int = 8,
    n_radial: int = 6,
    nx_intact: int = 10,
    ny_intact: int = 10,
    n_freq: int = 200,
    n_time: int = 200,
    shear: str = "eq",
) -> dict:
    """
    Compute exact multi-mode modal superposition:
      1. Harmonic FRF |H(f)| = |w_dyn(f)| / w_static at the peak static deflection node.
      2. Half-sine shock transient w(t) for pulse duration t_d = td_ratio * T_1.
    """
    if d_hole_m > 1e-9:
        nodes, elems = mesh_holed_rect_q8(a_m, b_m, d_hole_m, n_sector=n_sector, n_radial=n_radial)
    else:
        nodes, elems = mesh_rect_q8(a_m, b_m, nx=nx_intact, ny=ny_intact)

    K, M, f_unit, area = _assemble_q8_sri(nodes, elems, sec, shear=shear)
    fixed = _constrained_dofs(nodes, a_m, b_m, bc=bc, inplane_restraint=inplane_restraint)
    free = np.nonzero(~fixed)[0]
    K_ff = K[free, :][:, free]
    M_ff = M[free, :][:, free]

    q0 = load_N / area
    f_ff = q0 * f_unit[free]

    # Exact static deflection & peak w-node index
    u_stat_ff = spsolve(K_ff, f_ff)
    u_stat_full = np.zeros(5 * nodes.shape[0], dtype=np.float64)
    u_stat_full[free] = u_stat_ff
    w_stat_nodes = u_stat_full[2::5]
    peak_node = int(np.argmax(np.abs(w_stat_nodes)))
    w_stat_m = float(abs(w_stat_nodes[peak_node]))
    peak_dof_full = 5 * peak_node + 2
    peak_dof_free = int(np.searchsorted(free, peak_dof_full))

    # Mass-normalized eigenbasis: Phi^T M Phi = I, Phi^T K Phi = diag(omega^2)
    eigvals, Phi = eigsh(K_ff, k=n_modes, M=M_ff, sigma=0.0, which="LM")
    order = np.argsort(eigvals)
    eigvals = np.maximum(eigvals[order], 1e-12)
    Phi = Phi[:, order]
    omegas = np.sqrt(eigvals)
    freqs_Hz = omegas / (2.0 * math.pi)

    # Modal participation factors gamma_m = phi_m^T f_ff and static modal weights w_m = phi_m[peak] * gamma_m / omega_m^2
    gammas = Phi.T @ f_ff
    phi_peak = Phi[peak_dof_free, :]
    w_modal_stat = (phi_peak * gammas) / eigvals
    # Sign-align with positive peak static deflection
    sgn = 1.0 if w_stat_nodes[peak_node] >= 0.0 else -1.0
    w_modal_stat *= sgn

    # 1. Harmonic FRF from 0 to 2.5 * f_1 (or 1.2 * f_3)
    f_max = max(2.5 * freqs_Hz[0], 1.15 * freqs_Hz[min(2, n_modes - 1)])
    f_grid = np.linspace(0.0, f_max, n_freq)
    w_exc = 2.0 * math.pi * f_grid
    H_complex = np.zeros(n_freq, dtype=np.complex128)
    for m in range(n_modes):
        r = w_exc / omegas[m]
        H_complex += w_modal_stat[m] / ((1.0 - r * r) + 1j * (2.0 * zeta * r))
    H_mag = np.abs(H_complex) / max(w_stat_m, 1e-15)

    # 2. Half-sine shock transient for 0 <= t <= 3.0 * T_1
    T1 = 1.0 / freqs_Hz[0]
    td = td_ratio * T1
    t_grid = np.linspace(0.0, 3.0 * T1, n_time)
    w_t = np.zeros(n_time, dtype=np.float64)
    for m in range(n_modes):
        w_t += w_modal_stat[m] * _duhamel_half_sine_unit(t_grid, float(omegas[m]), zeta, td)

    w_peak_m = float(np.max(np.abs(w_t)))
    daf_peak = float(w_peak_m / max(w_stat_m, 1e-15))

    return {
        "modes_Hz": [round(float(f), 2) for f in freqs_Hz],
        "w_static_um": round(w_stat_m * 1e6, 3),
        "modal_static_capture_pct": round(float(np.sum(w_modal_stat) / max(w_stat_m, 1e-15) * 100.0), 3),
        "frf_f_Hz": f_grid.tolist(),
        "frf_H_mag": H_mag.tolist(),
        "frf_H0": round(float(H_mag[0]), 4),
        "frf_peak_H": round(float(np.max(H_mag)), 3),
        "frf_peak_f_Hz": round(float(f_grid[int(np.argmax(H_mag))]), 2),
        "t_ms": (t_grid * 1e3).tolist(),
        "w_dyn_um": (w_t * 1e6).tolist(),
        "w_dyn_peak_um": round(w_peak_m * 1e6, 3),
        "daf_peak": round(daf_peak, 4),
        "tier": "tier1a_fe_modal_dynamics",
    }
