"""
Phase 3: Linear Eigenvalue Buckling on Q8 SRI 5-field FSDT-S_eq Plate FE.
Pure NumPy/SciPy (zero ANSYS).
Workflow:
  1. Assemble Q8 SRI stiffness K (with full A-B-D coupling & equilibrium shear S_eq).
  2. Solve prestress static problem under uniaxial edge compression N_ref along x=a
     (with x=0 axially restrained u=0, matching ANSYS SHELL281 buckling setup).
  3. Recover in-plane stress resultants (N_xx, N_yy, N_xy) = A*eps0 + B*kappa at 3x3 Gauss points.
  4. Assemble geometric stiffness K_g on w-DOFs and solve (-K_g)_ff phi = mu K_ff phi
     via Lanczos (which='LA') so K_ff is strictly SPD; buckling load factor BLF = 1 / mu.
"""
import math
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve, eigsh

from fgmplate.section import SectionProperties
from fgmplate.fsdt_fe import (
    _q8_shape, _gauss_2d, mesh_rect_q8, mesh_holed_rect_q8, _assemble_q8_sri,
)


def _buckling_dofs_and_edge_load(
    nodes: np.ndarray,
    elems: np.ndarray,
    a: float,
    b: float,
    bc: str,
    n_ref_per_m: float,
):
    """
    Build Dirichlet mask for uniaxial x-compression buckling and consistent edge load
    vector f_pre applying uniform compressive traction (-n_ref_per_m) along x = a.
    """
    tol = 1e-7 * max(a, b)
    x, y = nodes[:, 0], nodes[:, 1]
    m_x0 = np.abs(x) <= tol
    m_xa = np.abs(x - a) <= tol
    m_y0 = np.abs(y) <= tol
    m_yb = np.abs(y - b) <= tol

    fixed = np.zeros(5 * nodes.shape[0], dtype=bool)
    n_x0, n_xa = np.nonzero(m_x0)[0], np.nonzero(m_xa)[0]
    n_y0, n_yb = np.nonzero(m_y0)[0], np.nonzero(m_yb)[0]

    if bc == "SSSS":
        # Out-of-plane w=0 on all 4 edges; Navier tangential rotations; x=0 fixed in u
        for idx in (n_x0, n_xa):
            fixed[5 * idx + 2] = True  # w=0
            fixed[5 * idx + 4] = True  # phiy=0
        for idx in (n_y0, n_yb):
            fixed[5 * idx + 2] = True  # w=0
            fixed[5 * idx + 3] = True  # phix=0
        fixed[5 * n_x0 + 0] = True     # u=0 at x=0 (reacts compressive load)
        # Prevent rigid-body y-translation at (0, 0) without constraining Poisson expansion
        c00 = int(np.argmin(x * x + y * y))
        fixed[5 * c00 + 1] = True
    elif bc == "CCCC":
        # Clamped bending (w=phix=phiy=0) on all 4 edges; x=0 fixed in u; y-edges free in u for compression
        for idx in (n_x0, n_xa, n_y0, n_yb):
            fixed[5 * idx + 2] = True  # w=0
            fixed[5 * idx + 3] = True  # phix=0
            fixed[5 * idx + 4] = True  # phiy=0
        fixed[5 * n_x0 + 0] = True     # u=0 at x=0
        # Pin UY=0 only at (0, 0) so Poisson expansion along x=0,a is unrestrained (matches 30_buckling_modelC_0p5mm.py)
        c00 = int(np.argmin(x * x + y * y))
        fixed[5 * c00 + 1] = True
    else:
        raise ValueError(f"Buckling BC '{bc}' not supported. Use 'SSSS' or 'CCCC'.")

    # Integrate consistent Q8 edge load f_x = -n_ref_per_m along x = a
    # Q8 edge node triples: (0,4,1), (1,5,2), (2,6,3), (3,7,0)
    edge_triples = ((0, 4, 1), (1, 5, 2), (2, 6, 3), (3, 7, 0))
    g1, w1 = np.polynomial.legendre.leggauss(3)
    f_pre = np.zeros(5 * nodes.shape[0], dtype=np.float64)
    total_fx = 0.0

    for el in elems:
        for i0, im, i1 in edge_triples:
            n0, nm, n1 = int(el[i0]), int(el[im]), int(el[i1])
            if m_xa[n0] and m_xa[nm] and m_xa[n1]:
                y0, ym, y1 = nodes[n0, 1], nodes[nm, 1], nodes[n1, 1]
                for xi, wgt in zip(g1, w1):
                    N1d = np.array([0.5 * xi * (xi - 1.0), 1.0 - xi * xi, 0.5 * xi * (xi + 1.0)])
                    dN1d = np.array([xi - 0.5, -2.0 * xi, xi + 0.5])
                    ds = abs(dN1d[0] * y0 + dN1d[1] * ym + dN1d[2] * y1)
                    fe_edge = -n_ref_per_m * ds * wgt * N1d
                    f_pre[5 * n0 + 0] += fe_edge[0]
                    f_pre[5 * nm + 0] += fe_edge[1]
                    f_pre[5 * n1 + 0] += fe_edge[2]
                    total_fx += float(np.sum(fe_edge))

    return fixed, f_pre, abs(total_fx)


def _assemble_geometric_stiffness(
    nodes: np.ndarray,
    elems: np.ndarray,
    u_pre: np.ndarray,
    sec: SectionProperties,
) -> sparse.csc_matrix:
    """
    Assemble symmetric geometric stiffness K_g on w-DOFs from prestress displacement u_pre:
      K_g = int (N_xx w,x^2 + 2 N_xy w,x w,y + N_yy w,y^2) dA
    """
    n_nodes = nodes.shape[0]
    n_elem = elems.shape[0]
    ndof = 5 * n_nodes

    xe = nodes[elems, 0]
    ye = nodes[elems, 1]
    edofs = (5 * elems[:, :, None] + np.arange(5)[None, None, :]).reshape(n_elem, 40)
    ue = u_pre[edofs]

    idx_u = np.arange(0, 40, 5)
    idx_v = np.arange(1, 40, 5)
    idx_px = np.arange(3, 40, 5)
    idx_py = np.arange(4, 40, 5)

    A, B = sec.A, sec.B
    Kge_w = np.zeros((n_elem, 8, 8), dtype=np.float64)

    for xi, eta, wgt in _gauss_2d(3):
        _, dN_dxi, dN_deta = _q8_shape(xi, eta)
        J11 = xe @ dN_dxi
        J12 = ye @ dN_dxi
        J21 = xe @ dN_deta
        J22 = ye @ dN_deta
        detJ = J11 * J22 - J12 * J21
        inv_det = 1.0 / detJ
        dN_dx = (J22[:, None] * dN_dxi[None, :] - J12[:, None] * dN_deta[None, :]) * inv_det[:, None]
        dN_dy = (-J21[:, None] * dN_dxi[None, :] + J11[:, None] * dN_deta[None, :]) * inv_det[:, None]
        dA = detJ * wgt

        u_e, v_e = ue[:, idx_u], ue[:, idx_v]
        px_e, py_e = ue[:, idx_px], ue[:, idx_py]

        eps0 = np.stack([
            np.sum(dN_dx * u_e, axis=1),
            np.sum(dN_dy * v_e, axis=1),
            np.sum(dN_dy * u_e + dN_dx * v_e, axis=1),
        ], axis=1)
        kap = np.stack([
            np.sum(dN_dx * px_e, axis=1),
            np.sum(dN_dy * py_e, axis=1),
            np.sum(dN_dy * px_e + dN_dx * py_e, axis=1),
        ], axis=1)

        # In-plane stress resultants N = A*eps0 + B*kappa -> (E, 3): [Nxx, Nyy, Nxy]
        N_res = eps0 @ A.T + kap @ B.T
        Nxx, Nyy, Nxy = N_res[:, 0], N_res[:, 1], N_res[:, 2]

        Kge_w += (
            (dA * Nxx)[:, None, None] * (dN_dx[:, :, None] * dN_dx[:, None, :])
            + (dA * Nyy)[:, None, None] * (dN_dy[:, :, None] * dN_dy[:, None, :])
            + (dA * Nxy)[:, None, None] * (
                dN_dx[:, :, None] * dN_dy[:, None, :] + dN_dy[:, :, None] * dN_dx[:, None, :]
            )
        )

    w_dofs = 5 * elems + 2  # (E, 8)
    rows = np.repeat(w_dofs, 8, axis=1).ravel()
    cols = np.tile(w_dofs, (1, 8)).ravel()
    return sparse.coo_matrix((Kge_w.ravel(), (rows, cols)), shape=(ndof, ndof)).tocsc()


def solve_buckling_fe(
    sec: SectionProperties,
    a_m: float,
    b_m: float,
    d_hole_m: float = 0.0,
    bc: str = "SSSS",
    n_ref_per_m: float = 1000.0,
    n_modes: int = 4,
    n_sector: int = 10,
    n_radial: int = 7,
    nx_intact: int = 12,
    ny_intact: int = 12,
    shear: str = "eq",
    xc_m: float | None = None,
    yc_m: float | None = None,
) -> dict:
    """
    Solve linear uniaxial buckling on Q8 SRI FSDT-S_eq mesh.
    Returns dict with N_cr_kN_per_m (list of lowest n_modes critical loads), BLF, and prestress checks.
    """
    if d_hole_m > 1e-9:
        nodes, elems = mesh_holed_rect_q8(a_m, b_m, d_hole_m, xc=xc_m, yc=yc_m, n_sector=n_sector, n_radial=n_radial)
    else:
        nodes, elems = mesh_rect_q8(a_m, b_m, nx=nx_intact, ny=ny_intact)

    K, _, _, area = _assemble_q8_sri(nodes, elems, sec, shear=shear)
    fixed, f_pre, fx_applied = _buckling_dofs_and_edge_load(nodes, elems, a_m, b_m, bc, n_ref_per_m)
    free = np.nonzero(~fixed)[0]
    K_ff = K[free, :][:, free]

    # 1. Prestress static solve
    u_pre = np.zeros(5 * nodes.shape[0], dtype=np.float64)
    u_pre[free] = spsolve(K_ff, f_pre[free])
    min_ux_um = float(np.min(u_pre[0::5]) * 1e6)
    max_uz_pre_um = float(np.max(np.abs(u_pre[2::5])) * 1e6)

    # 2. Geometric stiffness & generalized eigenproblem: (-K_g)_ff phi = mu K_ff phi
    Kg = _assemble_geometric_stiffness(nodes, elems, u_pre, sec)
    G_ff = (-Kg)[free, :][:, free]

    # Largest positive mu = 1 / BLF (K_ff is strictly SPD -> robust Lanczos convergence)
    mu_vals, _ = eigsh(G_ff, k=n_modes, M=K_ff, which="LA")
    mu_pos = np.sort(mu_vals[mu_vals > 0.0])[::-1]
    blfs = [float(1.0 / m) for m in mu_pos[:n_modes]]
    ncr_kN_m = [float(blf * n_ref_per_m / 1000.0) for blf in blfs]

    return {
        "N_cr1_kN_per_m": ncr_kN_m[0],
        "N_cr_kN_per_m": ncr_kN_m,
        "BLF": blfs,
        "fx_applied_N": round(fx_applied, 4),
        "min_ux_um": round(min_ux_um, 4),
        "max_uz_pre_um": round(max_uz_pre_um, 4),
        "n_nodes": int(nodes.shape[0]),
        "n_elems": int(elems.shape[0]),
        "bc": bc,
        "tier": "tier1a_fe_q8_sri_buckling",
    }
