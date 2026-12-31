"""
Tier 1a (Holed & Arbitrary BC): Locking-free Q8 (8-node serendipity) 5-field FSDT-S_eq plate FE.
Pure NumPy/SciPy (zero ANSYS). Kinematic equivalent of ANSYS SHELL281:
  - 5 DOFs/node: [u, v, w, phix, phiy]
  - Full (A, B, D) coupling, split-invariant equilibrium shear S_eq, consistent (I0, I1, I2) mass
  - Selective Reduced Integration: 3x3 Gauss (membrane, bending, mass, load) + 2x2 Gauss (shear)
  - Curved quadratic O-grid mesher for circular cut-outs (midside nodes lie strictly on r = R)
"""
import math
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve, eigsh

from fgmplate.section import SectionProperties
from fgmplate.fsdt_ritz import _BC_EDGES


# ------------------------------------------------------------------------------
# Q8 Serendipity Shape Functions on [-1, 1]^2
# Node order: 0:(-1,-1), 1:(1,-1), 2:(1,1), 3:(-1,1), 4:(0,-1), 5:(1,0), 6:(0,1), 7:(-1,0)
# ------------------------------------------------------------------------------
def _q8_shape(xi: float, eta: float):
    N = np.array([
        0.25 * (1 - xi) * (1 - eta) * (-xi - eta - 1),
        0.25 * (1 + xi) * (1 - eta) * (xi - eta - 1),
        0.25 * (1 + xi) * (1 + eta) * (xi + eta - 1),
        0.25 * (1 - xi) * (1 + eta) * (-xi + eta - 1),
        0.5 * (1 - xi * xi) * (1 - eta),
        0.5 * (1 + xi) * (1 - eta * eta),
        0.5 * (1 - xi * xi) * (1 + eta),
        0.5 * (1 - xi) * (1 - eta * eta),
    ], dtype=np.float64)

    dN_dxi = np.array([
        0.25 * (1 - eta) * (2 * xi + eta),
        0.25 * (1 - eta) * (2 * xi - eta),
        0.25 * (1 + eta) * (2 * xi + eta),
        0.25 * (1 + eta) * (2 * xi - eta),
        -xi * (1 - eta),
        0.5 * (1 - eta * eta),
        -xi * (1 + eta),
        -0.5 * (1 - eta * eta),
    ], dtype=np.float64)

    dN_deta = np.array([
        0.25 * (1 - xi) * (xi + 2 * eta),
        0.25 * (1 + xi) * (-xi + 2 * eta),
        0.25 * (1 + xi) * (xi + 2 * eta),
        0.25 * (1 - xi) * (-xi + 2 * eta),
        -0.5 * (1 - xi * xi),
        -eta * (1 + xi),
        0.5 * (1 - xi * xi),
        -eta * (1 - xi),
    ], dtype=np.float64)
    return N, dN_dxi, dN_deta


def _gauss_2d(order: int):
    g1, w1 = np.polynomial.legendre.leggauss(order)
    pts = []
    for i in range(order):
        for j in range(order):
            pts.append((float(g1[i]), float(g1[j]), float(w1[i] * w1[j])))
    return pts


# ------------------------------------------------------------------------------
# Structured Q8 Mesh Generators (Intact Rectangle & Curved O-Grid Circular Hole)
# ------------------------------------------------------------------------------
def mesh_rect_q8(a: float, b: float, nx: int = 12, ny: int = 12):
    """Regular Q8 mesh on [0, a] x [0, b]. Returns (nodes [N,2], elems [E,8])."""
    xs = np.linspace(0.0, a, 2 * nx + 1)
    ys = np.linspace(0.0, b, 2 * ny + 1)
    nid = -np.ones((2 * nx + 1, 2 * ny + 1), dtype=np.int64)
    coords = []
    for ix in range(2 * nx + 1):
        for iy in range(2 * ny + 1):
            if (ix % 2 == 1) and (iy % 2 == 1):
                continue  # omit Q9 center node -> pure Q8
            nid[ix, iy] = len(coords)
            coords.append((xs[ix], ys[iy]))
    elems = []
    for ex in range(nx):
        for ey in range(ny):
            i0, i1, i2 = 2 * ex, 2 * ex + 1, 2 * ex + 2
            j0, j1, j2 = 2 * ey, 2 * ey + 1, 2 * ey + 2
            elems.append([
                nid[i0, j0], nid[i2, j0], nid[i2, j2], nid[i0, j2],
                nid[i1, j0], nid[i2, j1], nid[i1, j2], nid[i0, j1],
            ])
    return np.asarray(coords, dtype=np.float64), np.asarray(elems, dtype=np.int64)


def mesh_holed_rect_q8(
    a: float,
    b: float,
    d_hole: float,
    xc: float | None = None,
    yc: float | None = None,
    n_sector: int = 8,
    n_radial: int = 6,
    radial_grade: float = 1.35,
):
    """
    4-sector curved O-grid Q8 mesh on [0, a] x [0, b] with circular cut-out of diameter d_hole.
    Total elements = 4 * n_sector * n_radial (4 * n_sector quadratic elements around the hole).
    Midside nodes on the inner ring lie strictly on the circle r = d_hole / 2.
    """
    R = 0.5 * d_hole
    xc = 0.5 * a if xc is None else float(xc)
    yc = 0.5 * b if yc is None else float(yc)
    margin = min(xc, a - xc, yc, b - yc)
    if R <= 0.0 or R >= 0.96 * margin:
        raise ValueError(f"Invalid hole radius R={R:.4g} for center ({xc:.4g},{yc:.4g}) in ({a:.4g}x{b:.4g})")

    # Corner coordinates & ray angles in counter-clockwise order: SE, NE, NW, SW
    corners = [(a, 0.0), (a, b), (0.0, b), (0.0, 0.0)]
    thetas = [math.atan2(cy - yc, cx - xc) for cx, cy in corners]
    # Unwrap strictly increasing angles
    for k in range(1, 4):
        while thetas[k] <= thetas[k - 1]:
            thetas[k] += 2.0 * math.pi
    thetas.append(thetas[0] + 2.0 * math.pi)
    corners.append(corners[0])

    # Radial grading parameter rho in [0, 1] for 2*n_radial + 1 rings (even = element rings, odd = midside)
    s_r = np.linspace(0.0, 1.0, 2 * n_radial + 1) ** radial_grade
    n_theta_tot = 4 * n_sector
    nt_pts = 2 * n_theta_tot  # periodic in circumferential index

    # Evaluate outer edge & inner circle for each circumferential grid index it in [0, nt_pts)
    x_in = np.zeros(nt_pts, dtype=np.float64)
    y_in = np.zeros(nt_pts, dtype=np.float64)
    x_out = np.zeros(nt_pts, dtype=np.float64)
    y_out = np.zeros(nt_pts, dtype=np.float64)
    pts_per_sec = 2 * n_sector
    for sec in range(4):
        c0x, c0y = corners[sec]
        c1x, c1y = corners[sec + 1]
        th0, th1 = thetas[sec], thetas[sec + 1]
        for j in range(pts_per_sec):
            frac = j / pts_per_sec
            it = sec * pts_per_sec + j
            th = th0 + frac * (th1 - th0)
            x_in[it] = xc + R * math.cos(th)
            y_in[it] = yc + R * math.sin(th)
            x_out[it] = c0x + frac * (c1x - c0x)
            y_out[it] = c0y + frac * (c1y - c0y)

    nid = -np.ones((2 * n_radial + 1, nt_pts), dtype=np.int64)
    coords = []
    for ir in range(2 * n_radial + 1):
        sr = s_r[ir]
        for it in range(nt_pts):
            if (ir % 2 == 1) and (it % 2 == 1):
                continue
            nid[ir, it] = len(coords)
            x = (1.0 - sr) * x_in[it] + sr * x_out[it]
            y = (1.0 - sr) * y_in[it] + sr * y_out[it]
            coords.append((x, y))

    elems = []
    for er in range(n_radial):
        r0, r1, r2 = 2 * er, 2 * er + 1, 2 * er + 2
        for et in range(n_theta_tot):
            t0 = 2 * et
            t1 = (2 * et + 1) % nt_pts
            t2 = (2 * et + 2) % nt_pts
            elems.append([
                nid[r0, t0], nid[r2, t0], nid[r2, t2], nid[r0, t2],
                nid[r1, t0], nid[r2, t1], nid[r1, t2], nid[r0, t1],
            ])

    return np.asarray(coords, dtype=np.float64), np.asarray(elems, dtype=np.int64)


# ------------------------------------------------------------------------------
# Vectorized Q8 SRI Stiffness, Mass, Load Assembly & Stress Recovery
# ------------------------------------------------------------------------------
def _assemble_q8_sri(
    nodes: np.ndarray,
    elems: np.ndarray,
    sec: SectionProperties,
    shear: str = "eq",
):
    """Vectorized assembly of sparse K, M (5*N x 5*N) and unit-pressure load vector f_unit (5*N)."""
    n_nodes = nodes.shape[0]
    n_elem = elems.shape[0]
    ndof = 5 * n_nodes

    xe = nodes[elems, 0]  # (E, 8)
    ye = nodes[elems, 1]  # (E, 8)

    Ke = np.zeros((n_elem, 40, 40), dtype=np.float64)
    Me = np.zeros((n_elem, 40, 40), dtype=np.float64)
    fe = np.zeros((n_elem, 40), dtype=np.float64)

    A, B, D = sec.A, sec.B, sec.D
    S = sec.S_eq if shear == "eq" else sec.S_56
    C_mb = np.block([[A, B], [B, D]])  # (6, 6)
    C_s = np.array([[S, 0.0], [0.0, S]], dtype=np.float64)

    # 5x5 nodal inertia matrix for [u, v, w, phix, phiy]
    I_mat = np.array([
        [sec.I0, 0.0, 0.0, sec.I1, 0.0],
        [0.0, sec.I0, 0.0, 0.0, sec.I1],
        [0.0, 0.0, sec.I0, 0.0, 0.0],
        [sec.I1, 0.0, 0.0, sec.I2, 0.0],
        [0.0, sec.I1, 0.0, 0.0, sec.I2],
    ], dtype=np.float64)

    total_area = 0.0

    # --- 3x3 Full Integration: Membrane + Bending + Coupling + Consistent Mass + Load ---
    for xi, eta, wgt in _gauss_2d(3):
        N, dN_dxi, dN_deta = _q8_shape(xi, eta)
        J11 = xe @ dN_dxi
        J12 = ye @ dN_dxi
        J21 = xe @ dN_deta
        J22 = ye @ dN_deta
        detJ = J11 * J22 - J12 * J21
        if np.any(detJ <= 0.0):
            raise RuntimeError(f"Inverted Q8 element detected (min detJ={detJ.min():.3e})")
        inv_det = 1.0 / detJ
        dN_dx = (J22[:, None] * dN_dxi[None, :] - J12[:, None] * dN_deta[None, :]) * inv_det[:, None]
        dN_dy = (-J21[:, None] * dN_dxi[None, :] + J11[:, None] * dN_deta[None, :]) * inv_det[:, None]
        dA = detJ * wgt
        total_area += float(np.sum(dA))

        # B_mb: (E, 6, 40)
        B_mb = np.zeros((n_elem, 6, 40), dtype=np.float64)
        idx_u = np.arange(0, 40, 5)
        idx_v = np.arange(1, 40, 5)
        idx_w = np.arange(2, 40, 5)
        idx_px = np.arange(3, 40, 5)
        idx_py = np.arange(4, 40, 5)

        B_mb[:, 0, idx_u] = dN_dx
        B_mb[:, 1, idx_v] = dN_dy
        B_mb[:, 2, idx_u] = dN_dy
        B_mb[:, 2, idx_v] = dN_dx
        B_mb[:, 3, idx_px] = dN_dx
        B_mb[:, 4, idx_py] = dN_dy
        B_mb[:, 5, idx_px] = dN_dy
        B_mb[:, 5, idx_py] = dN_dx

        # Ke += dA * B_mb^T @ C_mb @ B_mb
        CB = np.einsum("ij,ejk->eik", C_mb, B_mb)
        Ke += np.einsum("e,eji,ejk->eik", dA, B_mb, CB)

        # Consistent mass: Me += dA * kron(N N^T, I_mat)
        NN = np.outer(N, N)  # (8, 8)
        M_gp = np.kron(NN, I_mat)  # (40, 40)
        Me += dA[:, None, None] * M_gp[None, :, :]

        # Unit transverse pressure load on w DOF
        fe[:, idx_w] += dA[:, None] * N[None, :]

    # --- 2x2 Reduced Integration: Transverse Shear (eliminates shear locking) ---
    idx_w = np.arange(2, 40, 5)
    idx_px = np.arange(3, 40, 5)
    idx_py = np.arange(4, 40, 5)
    for xi, eta, wgt in _gauss_2d(2):
        N, dN_dxi, dN_deta = _q8_shape(xi, eta)
        J11 = xe @ dN_dxi
        J12 = ye @ dN_dxi
        J21 = xe @ dN_deta
        J22 = ye @ dN_deta
        detJ = J11 * J22 - J12 * J21
        inv_det = 1.0 / detJ
        dN_dx = (J22[:, None] * dN_dxi[None, :] - J12[:, None] * dN_deta[None, :]) * inv_det[:, None]
        dN_dy = (-J21[:, None] * dN_dxi[None, :] + J11[:, None] * dN_deta[None, :]) * inv_det[:, None]
        dA = detJ * wgt

        B_s = np.zeros((n_elem, 2, 40), dtype=np.float64)
        B_s[:, 0, idx_w] = dN_dx
        B_s[:, 0, idx_px] = N[None, :]
        B_s[:, 1, idx_w] = dN_dy
        B_s[:, 1, idx_py] = N[None, :]

        CS = np.einsum("ij,ejk->eik", C_s, B_s)
        Ke += np.einsum("e,eji,ejk->eik", dA, B_s, CS)

    # Assemble global CSC matrices
    edofs = (5 * elems[:, :, None] + np.arange(5)[None, None, :]).reshape(n_elem, 40)
    rows = np.repeat(edofs, 40, axis=1).ravel()
    cols = np.tile(edofs, (1, 40)).ravel()

    K_glob = sparse.coo_matrix((Ke.ravel(), (rows, cols)), shape=(ndof, ndof)).tocsc()
    M_glob = sparse.coo_matrix((Me.ravel(), (rows, cols)), shape=(ndof, ndof)).tocsc()
    f_unit = np.zeros(ndof, dtype=np.float64)
    np.add.at(f_unit, edofs.ravel(), fe.ravel())

    return K_glob, M_glob, f_unit, total_area


def _constrained_dofs(
    nodes: np.ndarray,
    a: float,
    b: float,
    bc: str,
    inplane_restraint: str = "movable",
) -> np.ndarray:
    if bc not in _BC_EDGES:
        raise ValueError(f"Unsupported BC '{bc}'. Supported: {list(_BC_EDGES)}")
    ex0, exa, ey0, eyb = _BC_EDGES[bc]
    imm = (inplane_restraint == "immovable")
    tol = 1e-7 * max(a, b)

    x, y = nodes[:, 0], nodes[:, 1]
    edge_masks = [
        (np.abs(x) <= tol, ex0, "x"),
        (np.abs(x - a) <= tol, exa, "x"),
        (np.abs(y) <= tol, ey0, "y"),
        (np.abs(y - b) <= tol, eyb, "y"),
    ]

    fixed = np.zeros(5 * nodes.shape[0], dtype=bool)
    for mask, etype, axis in edge_masks:
        if etype == "F":
            continue
        n_idx = np.nonzero(mask)[0]
        if etype == "C":
            for d in range(5):
                fixed[5 * n_idx + d] = True
        elif etype == "S":
            if axis == "x":
                # v=0 (1), w=0 (2), phiy=0 (4); u=0 (0) if immovable
                fixed[5 * n_idx + 1] = True
                fixed[5 * n_idx + 2] = True
                fixed[5 * n_idx + 4] = True
                if imm:
                    fixed[5 * n_idx + 0] = True
            else:
                # u=0 (0), w=0 (2), phix=0 (3); v=0 (1) if immovable
                fixed[5 * n_idx + 0] = True
                fixed[5 * n_idx + 2] = True
                fixed[5 * n_idx + 3] = True
                if imm:
                    fixed[5 * n_idx + 1] = True
    return fixed


def _recover_face_stresses(
    nodes: np.ndarray,
    elems: np.ndarray,
    u_vec: np.ndarray,
    layers: list[tuple[float, float, float, float, float]],
    a: float,
    b: float,
    h: float,
    xc: float,
    yc: float,
    R: float,
) -> dict:
    """
    Recover top-face (z=+h/2) and bottom-face (z=-h/2) stresses via 2x2 Barlow Gauss points
    extrapolated to Q8 nodes and nodally averaged (matching ANSYS SHELL281 nodal recovery).
    """
    n_nodes = nodes.shape[0]
    n_elem = elems.shape[0]
    xe = nodes[elems, 0]
    ye = nodes[elems, 1]
    edofs = (5 * elems[:, :, None] + np.arange(5)[None, None, :]).reshape(n_elem, 40)
    ue = u_vec[edofs]  # (E, 40)

    z_bot, _, E_bot, nu_bot, _ = layers[0]
    _, z_top, E_top, nu_top, _ = layers[-1]

    def _Q(E, nu):
        c = E / (1.0 - nu * nu)
        return np.array([[c, nu * c, 0.0], [nu * c, c, 0.0], [0.0, 0.0, E / (2.0 * (1.0 + nu))]])

    Q_bot = _Q(E_bot, nu_bot)
    Q_top = _Q(E_top, nu_top)

    idx_u = np.arange(0, 40, 5)
    idx_v = np.arange(1, 40, 5)
    idx_px = np.arange(3, 40, 5)
    idx_py = np.arange(4, 40, 5)

    # 2x2 Barlow points and bilinear extrapolation matrix T (8 nodes x 4 Gauss pts)
    gps = _gauss_2d(2)
    q8_nat = np.array([
        (-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0),
        (0.0, -1.0), (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0),
    ], dtype=np.float64)
    s3 = math.sqrt(3.0)
    T_extrap = np.zeros((8, 4), dtype=np.float64)
    for g_idx, (xg, eg, _) in enumerate(gps):
        sg_x = 1.0 if xg > 0.0 else -1.0
        sg_e = 1.0 if eg > 0.0 else -1.0
        for a_idx, (xa, ea) in enumerate(q8_nat):
            T_extrap[a_idx, g_idx] = 0.25 * (1.0 + s3 * sg_x * xa) * (1.0 + s3 * sg_e * ea)

    sig_top_gp = np.zeros((n_elem, 4, 3), dtype=np.float64)
    sig_bot_gp = np.zeros((n_elem, 4, 3), dtype=np.float64)

    for g_idx, (xi, eta, _) in enumerate(gps):
        _, dN_dxi, dN_deta = _q8_shape(xi, eta)
        J11 = xe @ dN_dxi
        J12 = ye @ dN_dxi
        J21 = xe @ dN_deta
        J22 = ye @ dN_deta
        inv_det = 1.0 / (J11 * J22 - J12 * J21)
        dN_dx = (J22[:, None] * dN_dxi[None, :] - J12[:, None] * dN_deta[None, :]) * inv_det[:, None]
        dN_dy = (-J21[:, None] * dN_dxi[None, :] + J11[:, None] * dN_deta[None, :]) * inv_det[:, None]

        u_e = ue[:, idx_u]
        v_e = ue[:, idx_v]
        px_e = ue[:, idx_px]
        py_e = ue[:, idx_py]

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

        sig_top_gp[:, g_idx, :] = (eps0 + z_top * kap) @ Q_top.T
        sig_bot_gp[:, g_idx, :] = (eps0 + z_bot * kap) @ Q_bot.T

    # Extrapolate to element nodes: (E, 8, 3) then average onto global nodes
    sig_top_el = np.einsum("ag,egc->eac", T_extrap, sig_top_gp)
    sig_bot_el = np.einsum("ag,egc->eac", T_extrap, sig_bot_gp)

    sig_top_node = np.zeros((n_nodes, 3), dtype=np.float64)
    sig_bot_node = np.zeros((n_nodes, 3), dtype=np.float64)
    cnt = np.zeros(n_nodes, dtype=np.float64)

    flat_e = elems.ravel()
    np.add.at(cnt, flat_e, 1.0)
    for c in range(3):
        np.add.at(sig_top_node[:, c], flat_e, sig_top_el[:, :, c].ravel())
        np.add.at(sig_bot_node[:, c], flat_e, sig_bot_el[:, :, c].ravel())

    sig_top_node /= np.maximum(cnt[:, None], 1.0)
    sig_bot_node /= np.maximum(cnt[:, None], 1.0)

    def _vm_s1(sig):
        sx, sy, sxy = sig[:, 0], sig[:, 1], sig[:, 2]
        vm = np.sqrt(np.maximum(sx * sx - sx * sy + sy * sy + 3.0 * sxy * sxy, 0.0)) / 1e6
        s1 = (0.5 * (sx + sy) + np.sqrt((0.5 * (sx - sy)) ** 2 + sxy * sxy)) / 1e6
        return vm, s1

    vt, s1t = _vm_s1(sig_top_node)
    vb, _ = _vm_s1(sig_bot_node)

    nx_c, ny_c = nodes[:, 0], nodes[:, 1]
    r_ex = min(2.0 * h, 0.15 * min(a, b))
    clean = np.ones(n_nodes, dtype=bool)
    for cx, cy in ((0.0, 0.0), (a, 0.0), (a, b), (0.0, b)):
        clean &= (np.hypot(nx_c - cx, ny_c - cy) >= r_ex)
    if not np.any(clean):
        clean[:] = True

    out = {
        "top_vm_max_MPa": float(np.max(vt)),
        "top_vm_clean_MPa": float(np.max(vt[clean])),
        "top_s1_clean_MPa": float(max(0.0, float(np.max(s1t[clean])))),
        "bot_vm_max_MPa": float(np.max(vb)),
        "bot_vm_clean_MPa": float(np.max(vb[clean])),
    }
    if R > 0.0:
        dist_rim = np.hypot(nx_c - xc, ny_c - yc) - R
        rim_mask = dist_rim <= max(0.05 * R, 1e-4)
        if np.any(rim_mask):
            out["rim_top_vm_MPa"] = float(np.max(vt[rim_mask]))
            out["rim_top_s1_MPa"] = float(max(0.0, float(np.max(s1t[rim_mask]))))
    return out


def solve_fe_fsdt(
    sec: SectionProperties,
    layers: list[tuple[float, float, float, float, float]],
    a_m: float,
    b_m: float,
    d_hole_m: float = 0.0,
    bc: str = "SSSS",
    inplane_restraint: str = "movable",
    load_N: float = 1000.0,
    load_type: str = "uniform",
    n_sector: int = 8,
    n_radial: int = 6,
    nx_intact: int = 12,
    ny_intact: int = 12,
    n_modes: int = 4,
    shear: str = "eq",
    xc_m: float | None = None,
    yc_m: float | None = None,
) -> dict:
    """
    Solve intact or holed rectangular plate static bending & free vibration via Q8 SRI FSDT-S_eq FE.
    """
    h_m = float(layers[-1][1] - layers[0][0])
    if d_hole_m > 1e-9:
        nodes, elems = mesh_holed_rect_q8(
            a_m, b_m, d_hole_m, xc=xc_m, yc=yc_m, n_sector=n_sector, n_radial=n_radial
        )
    else:
        nodes, elems = mesh_rect_q8(a_m, b_m, nx=nx_intact, ny=ny_intact)

    K, M, f_unit, area = _assemble_q8_sri(nodes, elems, sec, shear=shear)
    fixed = _constrained_dofs(nodes, a_m, b_m, bc=bc, inplane_restraint=inplane_restraint)
    free = np.nonzero(~fixed)[0]

    K_ff = K[free, :][:, free]
    M_ff = M[free, :][:, free]

    # Static load vector
    if load_type == "uniform":
        q0 = load_N / area
        f_tot = q0 * f_unit
    elif load_type == "sinusoidal":
        # Project bisinusoidal pressure onto nodes (exact for intact benchmark)
        q_nodal = load_N * np.sin(np.pi * nodes[:, 0] / a_m) * np.sin(np.pi * nodes[:, 1] / b_m)
        f_tot = np.zeros_like(f_unit)
        # Re-integrate exact sinusoidal pressure on 3x3 Gauss points
        xe, ye = nodes[elems, 0], nodes[elems, 1]
        fe_sin = np.zeros((elems.shape[0], 8), dtype=np.float64)
        for xi, eta, wgt in _gauss_2d(3):
            N, dN_dxi, dN_deta = _q8_shape(xi, eta)
            detJ = (xe @ dN_dxi) * (ye @ dN_deta) - (ye @ dN_dxi) * (xe @ dN_deta)
            gx = xe @ N
            gy = ye @ N
            q_gp = load_N * np.sin(np.pi * gx / a_m) * np.sin(np.pi * gy / b_m)
            fe_sin += (detJ * wgt * q_gp)[:, None] * N[None, :]
        np.add.at(f_tot, (5 * elems + 2).ravel(), fe_sin.ravel())
    else:
        raise ValueError(f"Unknown load_type '{load_type}'")

    # Static solve
    u_full = np.zeros(5 * nodes.shape[0], dtype=np.float64)
    u_full[free] = spsolve(K_ff, f_tot[free])
    w_nodal = u_full[2::5]
    w_max = float(np.max(np.abs(w_nodal)))

    # Free vibration via shift-invert Lanczos (sigma=0)
    eigvals, eigvecs = eigsh(K_ff, k=n_modes, M=M_ff, sigma=0.0, which="LM")
    order = np.argsort(eigvals)
    eigvals = eigvals[order]
    modes_Hz = [float(math.sqrt(max(ev, 0.0)) / (2.0 * math.pi)) for ev in eigvals]

    # Stress recovery at 2x2 Barlow points
    xc_v = 0.5 * a_m if xc_m is None else float(xc_m)
    yc_v = 0.5 * b_m if yc_m is None else float(yc_m)
    stresses = _recover_face_stresses(
        nodes, elems, u_full, layers, a_m, b_m, h_m, xc_v, yc_v, 0.5 * d_hole_m
    )

    return {
        "f1_Hz": modes_Hz[0],
        "modes_Hz": modes_Hz,
        "w_max_m": w_max,
        "stresses": stresses,
        "n_nodes": int(nodes.shape[0]),
        "n_elems": int(elems.shape[0]),
        "net_area_m2": float(area),
        "bc": bc,
        "inplane_restraint": inplane_restraint,
        "tier": "tier1a_fe_q8_sri_fsdt_seq",
    }
