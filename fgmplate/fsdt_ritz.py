"""
Tier 1a (Intact): 5-field FSDT-S_eq Rayleigh-Ritz solver for rectangular FGM/sandwich plates.
Supports all 6 BCs (SSSS, CCCC, SCSC, CSCS, CFCF, CFFF) + explicit movable/immovable in-plane restraint.
Conventions match ANSYS SHELL281:
  - x in [0, a], y in [0, b]
  - Fields: (u, v, w, phix, phiy) where eps_x = u,x + z*phix,x, gamma_xz = w,x + phix
  - S-edge at x=0,a (movable): v=0, w=0, phiy=0 (Navier diaphragm: UY=UZ=ROTX=0)
  - S-edge at x=0,a (immovable): u=0, v=0, w=0, phiy=0
  - C-edge: u=0, v=0, w=0, phix=0, phiy=0
  - F-edge: all 5 fields free
"""
import math
import numpy as np
from scipy.linalg import eigh, solve

from fgmplate.section import SectionProperties


# Edge BC codes per field (0=free, 1=clamped/zero at that edge)
# Order of 4 edges: (x=0, x=a, y=0, y=b) -> characters in BC string:
# Note: ANSYS dataset convention:
#   SCSC: x=0,a S; y=0,b C  |  CSCS: x=0,a C; y=0,b S
#   CFCF: x=0,a C; y=0,b F  |  CFFF: x=0 C; x=a, y=0,b F
_BC_EDGES = {
    "SSSS": ("S", "S", "S", "S"),
    "CCCC": ("C", "C", "C", "C"),
    "SCSC": ("S", "S", "C", "C"),
    "CSCS": ("C", "C", "S", "S"),
    "CFCF": ("C", "C", "F", "F"),
    "CFFF": ("C", "F", "F", "F"),
}


def _field_edge_flags(bc: str, inplane_restraint: str = "movable") -> dict[str, tuple[int, int, int, int]]:
    """Return (x0, xa, y0, yb) zero-constraint flags for each of the 5 fields."""
    if bc not in _BC_EDGES:
        raise ValueError(f"Unsupported BC '{bc}'. Supported: {list(_BC_EDGES)}")
    ex0, exa, ey0, eyb = _BC_EDGES[bc]
    imm = (inplane_restraint == "immovable")

    def _x_flag(edge_type, field):
        if edge_type == "F":
            return 0
        if edge_type == "C":
            return 1
        # S-edge on x=const: v=0, w=0, phiy=0; u=0 only if immovable
        if field in ("v", "w", "phiy"):
            return 1
        return 1 if (field == "u" and imm) else 0

    def _y_flag(edge_type, field):
        if edge_type == "F":
            return 0
        if edge_type == "C":
            return 1
        # S-edge on y=const: u=0, w=0, phix=0; v=0 only if immovable
        if field in ("u", "w", "phix"):
            return 1
        return 1 if (field == "v" and imm) else 0

    out = {}
    for f in ("u", "v", "w", "phix", "phiy"):
        out[f] = (_x_flag(ex0, f), _x_flag(exa, f), _y_flag(ey0, f), _y_flag(eyb, f))
    return out


def _build_1d_basis(p_left: int, p_right: int, n_terms: int, L: float, xi: np.ndarray):
    """
    Evaluate 1D admissible basis phi_k(xi) = (1+xi)^pL * (1-xi)^pR * P_k(xi)
    and its physical derivative d(phi_k)/dx = (2/L) * d(phi_k)/dxi at Gauss points xi.
    Returns (V, dV) of shape (n_terms, len(xi)).
    """
    # Legendre polynomials P_k(xi) and dP_k/dxi via recurrence
    n_pts = len(xi)
    P = np.zeros((n_terms, n_pts), dtype=np.float64)
    dP = np.zeros((n_terms, n_pts), dtype=np.float64)
    P[0] = 1.0
    if n_terms > 1:
        P[1] = xi
        dP[1] = 1.0
    for k in range(1, n_terms - 1):
        P[k + 1] = ((2 * k + 1) * xi * P[k] - k * P[k - 1]) / (k + 1)
        dP[k + 1] = (2 * k + 1) * P[k] + dP[k - 1]

    # Boundary multiplier g(xi) = (1+xi)^pL * (1-xi)^pR
    g = np.ones(n_pts, dtype=np.float64)
    dg = np.zeros(n_pts, dtype=np.float64)
    if p_left == 1 and p_right == 1:
        g = 1.0 - xi * xi
        dg = -2.0 * xi
    elif p_left == 1:
        g = 1.0 + xi
        dg = np.ones(n_pts, dtype=np.float64)
    elif p_right == 1:
        g = 1.0 - xi
        dg = -np.ones(n_pts, dtype=np.float64)

    V = g[None, :] * P
    dV = (2.0 / L) * (dg[None, :] * P + g[None, :] * dP)

    # Normalize each basis function to unit L2 norm for optimal conditioning
    norms = np.sqrt(np.maximum(np.mean(V * V, axis=1), 1e-18))
    V /= norms[:, None]
    dV /= norms[:, None]
    return V, dV


def solve_ritz_fsdt(
    sec: SectionProperties,
    a_m: float,
    b_m: float,
    bc: str = "SSSS",
    inplane_restraint: str = "movable",
    load_N: float = 1000.0,
    load_type: str = "uniform",
    n_terms: int = 10,
    n_modes: int = 4,
    shear: str = "eq",
) -> dict:
    """
    Solve intact rectangular plate static bending & free vibration via 5-field FSDT Rayleigh-Ritz.
    Returns dict with f1_Hz, modes_Hz, w_max_m, w_center_m, tier.
    """
    flags = _field_edge_flags(bc, inplane_restraint)
    ng = max(2 * n_terms + 4, 24)
    xi, wg = np.polynomial.legendre.leggauss(ng)
    wx = 0.5 * a_m * wg
    wy = 0.5 * b_m * wg

    # Build 1D basis evaluations for each of the 5 fields
    fields = ("u", "v", "w", "phix", "phiy")
    Vx, dVx, Vy, dVy = {}, {}, {}, {}
    for f in fields:
        x0, xa, y0, yb = flags[f]
        Vx[f], dVx[f] = _build_1d_basis(x0, xa, n_terms, a_m, xi)
        Vy[f], dVy[f] = _build_1d_basis(y0, yb, n_terms, b_m, xi)

    def ix(A1, A2):
        return (A1 * wx[None, :]) @ A2.T

    def iy(B1, B2):
        return (B1 * wy[None, :]) @ B2.T

    n2 = n_terms * n_terms
    ndof = 5 * n2
    K = np.zeros((ndof, ndof), dtype=np.float64)
    M = np.zeros((ndof, ndof), dtype=np.float64)

    idx = {f: slice(i * n2, (i + 1) * n2) for i, f in enumerate(fields)}

    def add_block(f1, f2, Xmat, Ymat, coeff, target):
        if abs(coeff) < 1e-30:
            return
        blk = coeff * np.kron(Xmat, Ymat)
        target[idx[f1], idx[f2]] += blk
        if f1 != f2:
            target[idx[f2], idx[f1]] += blk.T

    A11, A12, A66 = sec.A[0, 0], sec.A[0, 1], sec.A[2, 2]
    B11, B12, B66 = sec.B[0, 0], sec.B[0, 1], sec.B[2, 2]
    D11, D12, D66 = sec.D[0, 0], sec.D[0, 1], sec.D[2, 2]
    S = sec.S_eq if shear == "eq" else sec.S_56

    # Membrane (A)
    add_block("u", "u", ix(dVx["u"], dVx["u"]), iy(Vy["u"], Vy["u"]), A11, K)
    add_block("u", "u", ix(Vx["u"], Vx["u"]), iy(dVy["u"], dVy["u"]), A66, K)
    add_block("v", "v", ix(Vx["v"], Vx["v"]), iy(dVy["v"], dVy["v"]), A11, K)
    add_block("v", "v", ix(dVx["v"], dVx["v"]), iy(Vy["v"], Vy["v"]), A66, K)
    add_block("u", "v", ix(dVx["u"], Vx["v"]), iy(Vy["u"], dVy["v"]), A12, K)
    add_block("u", "v", ix(Vx["u"], dVx["v"]), iy(dVy["u"], Vy["v"]), A66, K)

    # Bending-Extension Coupling (B)
    add_block("u", "phix", ix(dVx["u"], dVx["phix"]), iy(Vy["u"], Vy["phix"]), B11, K)
    add_block("u", "phix", ix(Vx["u"], Vx["phix"]), iy(dVy["u"], dVy["phix"]), B66, K)
    add_block("v", "phiy", ix(Vx["v"], Vx["phiy"]), iy(dVy["v"], dVy["phiy"]), B11, K)
    add_block("v", "phiy", ix(dVx["v"], dVx["phiy"]), iy(Vy["v"], Vy["phiy"]), B66, K)
    add_block("u", "phiy", ix(dVx["u"], Vx["phiy"]), iy(Vy["u"], dVy["phiy"]), B12, K)
    add_block("u", "phiy", ix(Vx["u"], dVx["phiy"]), iy(dVy["u"], Vy["phiy"]), B66, K)
    add_block("v", "phix", ix(Vx["v"], dVx["phix"]), iy(dVy["v"], Vy["phix"]), B12, K)
    add_block("v", "phix", ix(dVx["v"], Vx["phix"]), iy(Vy["v"], dVy["phix"]), B66, K)

    # Bending (D)
    add_block("phix", "phix", ix(dVx["phix"], dVx["phix"]), iy(Vy["phix"], Vy["phix"]), D11, K)
    add_block("phix", "phix", ix(Vx["phix"], Vx["phix"]), iy(dVy["phix"], dVy["phix"]), D66, K)
    add_block("phiy", "phiy", ix(Vx["phiy"], Vx["phiy"]), iy(dVy["phiy"], dVy["phiy"]), D11, K)
    add_block("phiy", "phiy", ix(dVx["phiy"], dVx["phiy"]), iy(Vy["phiy"], Vy["phiy"]), D66, K)
    add_block("phix", "phiy", ix(dVx["phix"], Vx["phiy"]), iy(Vy["phix"], dVy["phiy"]), D12, K)
    add_block("phix", "phiy", ix(Vx["phix"], dVx["phiy"]), iy(dVy["phix"], Vy["phiy"]), D66, K)

    # Transverse Shear (S)
    add_block("w", "w", ix(dVx["w"], dVx["w"]), iy(Vy["w"], Vy["w"]), S, K)
    add_block("w", "w", ix(Vx["w"], Vx["w"]), iy(dVy["w"], dVy["w"]), S, K)
    add_block("w", "phix", ix(dVx["w"], Vx["phix"]), iy(Vy["w"], Vy["phix"]), S, K)
    add_block("w", "phiy", ix(Vx["w"], Vx["phiy"]), iy(dVy["w"], Vy["phiy"]), S, K)
    add_block("phix", "phix", ix(Vx["phix"], Vx["phix"]), iy(Vy["phix"], Vy["phix"]), S, K)
    add_block("phiy", "phiy", ix(Vx["phiy"], Vx["phiy"]), iy(Vy["phiy"], Vy["phiy"]), S, K)

    # Mass matrix (I0, I1, I2)
    add_block("u", "u", ix(Vx["u"], Vx["u"]), iy(Vy["u"], Vy["u"]), sec.I0, M)
    add_block("v", "v", ix(Vx["v"], Vx["v"]), iy(Vy["v"], Vy["v"]), sec.I0, M)
    add_block("w", "w", ix(Vx["w"], Vx["w"]), iy(Vy["w"], Vy["w"]), sec.I0, M)
    add_block("u", "phix", ix(Vx["u"], Vx["phix"]), iy(Vy["u"], Vy["phix"]), sec.I1, M)
    add_block("v", "phiy", ix(Vx["v"], Vx["phiy"]), iy(Vy["v"], Vy["phiy"]), sec.I1, M)
    add_block("phix", "phix", ix(Vx["phix"], Vx["phix"]), iy(Vy["phix"], Vy["phix"]), sec.I2, M)
    add_block("phiy", "phiy", ix(Vx["phiy"], Vx["phiy"]), iy(Vy["phiy"], Vy["phiy"]), sec.I2, M)

    # Free vibration: lowest n_modes eigenvalues
    eigvals = eigh(K, M, eigvals_only=True, subset_by_index=[0, n_modes - 1])
    modes_Hz = [float(math.sqrt(max(ev, 0.0)) / (2.0 * math.pi)) for ev in eigvals]

    # Static bending load vector (on w)
    F = np.zeros(ndof, dtype=np.float64)
    if load_type == "uniform":
        q0 = load_N / (a_m * b_m)
        fx = Vx["w"] @ wx
        fy = Vy["w"] @ wy
        F[idx["w"]] = q0 * np.kron(fx, fy)
    elif load_type == "sinusoidal":
        q0 = load_N  # interpreted as peak pressure q0 [Pa] for sinusoidal benchmark
        x_g = 0.5 * a_m * (1.0 + xi)
        y_g = 0.5 * b_m * (1.0 + xi)
        fx = (Vx["w"] * np.sin(np.pi * x_g / a_m)[None, :]) @ wx
        fy = (Vy["w"] * np.sin(np.pi * y_g / b_m)[None, :]) @ wy
        F[idx["w"]] = q0 * np.kron(fx, fy)
    else:
        raise ValueError(f"Unknown load_type '{load_type}'")

    q_sol = solve(K, F, assume_a="pos")
    cw = q_sol[idx["w"]].reshape(n_terms, n_terms)

    # Evaluate w(x, y) on a 41x41 grid for w_max and w_center
    xi_ev = np.linspace(-1.0, 1.0, 41)
    xw0, xwa, yw0, ywb = flags["w"]
    Vx_ev, _ = _build_1d_basis(xw0, xwa, n_terms, a_m, xi_ev)
    Vy_ev, _ = _build_1d_basis(yw0, ywb, n_terms, b_m, xi_ev)
    # Match normalization of Gauss-grid basis
    Vx_norm = np.sqrt(np.maximum(np.mean(_build_1d_basis(xw0, xwa, n_terms, a_m, xi)[0] ** 2, axis=1), 1e-18))
    # Re-evaluate unnormalized then divide by exact Gauss-grid norms
    def _eval_with_gauss_norm(pL, pR, L):
        P_e = np.zeros((n_terms, len(xi_ev)))
        P_e[0] = 1.0
        if n_terms > 1:
            P_e[1] = xi_ev
        for k in range(1, n_terms - 1):
            P_e[k + 1] = ((2 * k + 1) * xi_ev * P_e[k] - k * P_e[k - 1]) / (k + 1)
        g_e = ((1.0 + xi_ev) ** pL) * ((1.0 - xi_ev) ** pR)
        V_raw_e = g_e[None, :] * P_e

        P_g = np.zeros((n_terms, len(xi)))
        P_g[0] = 1.0
        if n_terms > 1:
            P_g[1] = xi
        for k in range(1, n_terms - 1):
            P_g[k + 1] = ((2 * k + 1) * xi * P_g[k] - k * P_g[k - 1]) / (k + 1)
        g_g = ((1.0 + xi) ** pL) * ((1.0 - xi) ** pR)
        V_raw_g = g_g[None, :] * P_g
        norms = np.sqrt(np.maximum(np.mean(V_raw_g * V_raw_g, axis=1), 1e-18))
        return V_raw_e / norms[:, None]

    Vx_e = _eval_with_gauss_norm(xw0, xwa, a_m)
    Vy_e = _eval_with_gauss_norm(yw0, ywb, b_m)
    W_grid = Vx_e.T @ cw @ Vy_e
    w_max = float(np.max(np.abs(W_grid)))
    w_center = float(abs(W_grid[20, 20]))

    return {
        "f1_Hz": modes_Hz[0],
        "modes_Hz": modes_Hz,
        "w_max_m": w_max,
        "w_center_m": w_center,
        "bc": bc,
        "inplane_restraint": inplane_restraint,
        "tier": "tier1a_ritz_fsdt_seq",
    }
