"""
Tier 1b (Soft-Core & Thick Sandwiches): Reddy Piecewise-Linear Layerwise Q8 SRI Plate FE.
Pure NumPy/SciPy (zero ANSYS). Resolves independent skin bending and core shear zig-zag
without shear correction factors, closing the FSDT model-form failure on Models A & B1.
  - DOFs/node: [u_0, v_0, u_1, v_1, ..., u_{Nz}, v_{Nz}, w]  (2*(Nz+1) + 1 DOFs/node)
  - Exact sublayer integration of Q(z) against piecewise-linear psi_a(z)*psi_b(z)
  - Reuss (constant-shear-stress) harmonic integration S_k = h_k^2 / int(dz/G(z)) per slice
  - Selective Reduced Integration on Q8 meshes (3x3 membrane/bending/mass + 2x2 shear)
"""
import math
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve, eigsh

from fgmplate.fsdt_fe import _q8_shape, _gauss_2d, mesh_rect_q8, mesh_holed_rect_q8
from fgmplate.fsdt_ritz import _BC_EDGES


def auto_z_planes(
    layers: list[tuple[float, float, float, float, float]],
    n_slices_graded: int = 5,
) -> np.ndarray:
    """
    Build through-thickness layerwise planes z_0 < z_1 < ... < z_{Nz}.
    - If len(layers) <= 6 (e.g. 3-layer Model A), uses exact layer interfaces.
    - For finely discretized FGM layups (e.g. 22-layer Model B1 or Model C), preserves
      sharp stiffness jumps / skin-core interfaces and subdivides thick graded zones.
    """
    z_min = float(layers[0][0])
    z_max = float(layers[-1][1])
    h = z_max - z_min

    if len(layers) <= 6:
        pts = [z_min] + [float(l[1]) for l in layers]
        # Merge near-duplicate planes
        clean = [pts[0]]
        for p in pts[1:]:
            if p - clean[-1] > 1e-9 * h:
                clean.append(p)
        return np.asarray(clean, dtype=np.float64)

    # Detect major structural interfaces (e.g. homogeneous skins/core with thickness >= 0.08*h)
    key_pts = {z_min, z_max}
    for za, zb, E, nu, rho in layers:
        if (zb - za) >= 0.08 * h:
            key_pts.add(float(za))
            key_pts.add(float(zb))

    # Also detect sharp modulus jumps > 1.8x between adjacent layers
    for i in range(len(layers) - 1):
        E0, E1 = layers[i][2], layers[i + 1][2]
        if max(E0, E1) / max(min(E0, E1), 1.0) > 1.8:
            key_pts.add(float(layers[i][1]))

    sorted_pts = sorted(key_pts)
    # Deduplicate close planes
    clean = [sorted_pts[0]]
    for p in sorted_pts[1:]:
        if p - clean[-1] > 0.02 * h:
            clean.append(p)
    if abs(clean[-1] - z_max) > 1e-9 * h:
        clean[-1] = z_max

    # Subdivide largest intervals until we reach at least n_slices_graded slices
    while (len(clean) - 1) < n_slices_graded:
        gaps = [clean[i + 1] - clean[i] for i in range(len(clean) - 1)]
        idx_max = int(np.argmax(gaps))
        mid = 0.5 * (clean[idx_max] + clean[idx_max + 1])
        clean.insert(idx_max + 1, mid)

    return np.asarray(clean, dtype=np.float64)


def _integrate_layerwise_section(
    layers: list[tuple[float, float, float, float, float]],
    z_planes: np.ndarray,
):
    """
    Compute exact through-thickness layerwise stiffness & mass coupling matrices:
      Q11_mat, Q12_mat, Q66_mat, M_inplane: (n_planes, n_planes)
      S_slice: (n_slices,) Reuss harmonic shear stiffness per slice
      I0: scalar total areal mass
    """
    n_planes = len(z_planes)
    n_slices = n_planes - 1
    Q11_m = np.zeros((n_planes, n_planes), dtype=np.float64)
    Q12_m = np.zeros((n_planes, n_planes), dtype=np.float64)
    Q66_m = np.zeros((n_planes, n_planes), dtype=np.float64)
    M_in = np.zeros((n_planes, n_planes), dtype=np.float64)
    S_slice = np.zeros(n_slices, dtype=np.float64)
    I0 = 0.0

    # 4-point Gauss quadrature on each physical sublayer intersection (exact up to deg 7)
    xg, wg = np.polynomial.legendre.leggauss(4)

    for k in range(n_slices):
        zk0, zk1 = float(z_planes[k]), float(z_planes[k + 1])
        hk = zk1 - zk0
        inv_G_int = 0.0

        for za, zb, E, nu, rho in layers:
            lo = max(zk0, float(za))
            hi = min(zk1, float(zb))
            if hi <= lo + 1e-14:
                continue
            dz = hi - lo
            Q11 = E / (1.0 - nu * nu)
            Q12 = nu * Q11
            G = E / (2.0 * (1.0 + nu))
            I0 += rho * dz
            inv_G_int += dz / G

            # Exact quadrature of psi_a(z)*psi_b(z) over [lo, hi]
            z_pts = 0.5 * (lo + hi) + 0.5 * dz * xg
            w_pts = 0.5 * dz * wg
            psi1 = (z_pts - zk0) / hk
            psi0 = 1.0 - psi1

            i00 = float(np.sum(w_pts * psi0 * psi0))
            i01 = float(np.sum(w_pts * psi0 * psi1))
            i11 = float(np.sum(w_pts * psi1 * psi1))

            for (a_off, b_off, val) in ((0, 0, i00), (0, 1, i01), (1, 0, i01), (1, 1, i11)):
                p, q = k + a_off, k + b_off
                Q11_m[p, q] += Q11 * val
                Q12_m[p, q] += Q12 * val
                Q66_m[p, q] += G * val
                M_in[p, q] += rho * val

        # Reuss (constant-tau) harmonic shear stiffness in slice k: exact for homogeneous & graded slices
        S_slice[k] = (hk * hk) / max(inv_G_int, 1e-30)

    return Q11_m, Q12_m, Q66_m, M_in, S_slice, float(I0)


def _assemble_lw_q8_sri(
    nodes: np.ndarray,
    elems: np.ndarray,
    layers: list[tuple[float, float, float, float, float]],
    z_planes: np.ndarray,
):
    """
    Fast factorized assembly of Reddy Layerwise Q8 SRI sparse K, M and unit-pressure load f_unit.
    DOFs/node: [u_0, v_0, ..., u_{Nz}, v_{Nz}, w] -> ndof_node = 2*n_planes + 1.
    """
    n_planes = len(z_planes)
    n_slices = n_planes - 1
    ndof_node = 2 * n_planes + 1
    w_dof = 2 * n_planes

    n_nodes = nodes.shape[0]
    n_elem = elems.shape[0]
    ndof = ndof_node * n_nodes

    Q11_m, Q12_m, Q66_m, M_in, S_slice, I0 = _integrate_layerwise_section(layers, z_planes)

    xe = nodes[elems, 0]  # (E, 8)
    ye = nodes[elems, 1]  # (E, 8)

    # Pre-integrate scalar Q8 element matrices ONCE over 3x3 Gauss points
    I_xx = np.zeros((n_elem, 8, 8), dtype=np.float64)
    I_yy = np.zeros((n_elem, 8, 8), dtype=np.float64)
    I_xy = np.zeros((n_elem, 8, 8), dtype=np.float64)
    I_00 = np.zeros((n_elem, 8, 8), dtype=np.float64)
    f_w_el = np.zeros((n_elem, 8), dtype=np.float64)
    total_area = 0.0

    for xi, eta, wgt in _gauss_2d(3):
        N, dN_dxi, dN_deta = _q8_shape(xi, eta)
        J11 = xe @ dN_dxi
        J12 = ye @ dN_dxi
        J21 = xe @ dN_deta
        J22 = ye @ dN_deta
        detJ = J11 * J22 - J12 * J21
        if np.any(detJ <= 0.0):
            raise RuntimeError(f"Inverted Q8 element (min detJ={detJ.min():.3e})")
        inv_det = 1.0 / detJ
        dN_dx = (J22[:, None] * dN_dxi[None, :] - J12[:, None] * dN_deta[None, :]) * inv_det[:, None]
        dN_dy = (-J21[:, None] * dN_dxi[None, :] + J11[:, None] * dN_deta[None, :]) * inv_det[:, None]
        dA = detJ * wgt
        total_area += float(np.sum(dA))

        I_xx += dA[:, None, None] * dN_dx[:, :, None] * dN_dx[:, None, :]
        I_yy += dA[:, None, None] * dN_dy[:, :, None] * dN_dy[:, None, :]
        I_xy += dA[:, None, None] * dN_dx[:, :, None] * dN_dy[:, None, :]
        I_00 += dA[:, None, None] * (N[:, None] * N[None, :])[None, :, :]
        f_w_el += dA[:, None] * N[None, :]

    # Pre-integrate scalar shear matrices ONCE over 2x2 reduced Gauss points
    J_xx = np.zeros((n_elem, 8, 8), dtype=np.float64)
    J_yy = np.zeros((n_elem, 8, 8), dtype=np.float64)
    J_x0 = np.zeros((n_elem, 8, 8), dtype=np.float64)
    J_y0 = np.zeros((n_elem, 8, 8), dtype=np.float64)
    J_00 = np.zeros((n_elem, 8, 8), dtype=np.float64)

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

        J_xx += dA[:, None, None] * dN_dx[:, :, None] * dN_dx[:, None, :]
        J_yy += dA[:, None, None] * dN_dy[:, :, None] * dN_dy[:, None, :]
        J_x0 += dA[:, None, None] * dN_dx[:, :, None] * N[None, None, :]
        J_y0 += dA[:, None, None] * dN_dy[:, :, None] * N[None, None, :]
        J_00 += dA[:, None, None] * (N[:, None] * N[None, :])[None, :, :]

    # Build (ndof_node, ndof_node) section coupling matrices for each spatial kernel
    C_Ixx = np.zeros((ndof_node, ndof_node), dtype=np.float64)
    C_Iyy = np.zeros((ndof_node, ndof_node), dtype=np.float64)
    C_Ixy = np.zeros((ndof_node, ndof_node), dtype=np.float64)
    C_Iyx = np.zeros((ndof_node, ndof_node), dtype=np.float64)
    C_M00 = np.zeros((ndof_node, ndof_node), dtype=np.float64)

    C_Jxx = np.zeros((ndof_node, ndof_node), dtype=np.float64)
    C_Jyy = np.zeros((ndof_node, ndof_node), dtype=np.float64)
    C_Jx0 = np.zeros((ndof_node, ndof_node), dtype=np.float64)
    C_J0x = np.zeros((ndof_node, ndof_node), dtype=np.float64)
    C_Jy0 = np.zeros((ndof_node, ndof_node), dtype=np.float64)
    C_J0y = np.zeros((ndof_node, ndof_node), dtype=np.float64)
    C_J00 = np.zeros((ndof_node, ndof_node), dtype=np.float64)

    # In-plane membrane/bending & mass couplings
    u_idx = np.arange(0, 2 * n_planes, 2)
    v_idx = np.arange(1, 2 * n_planes, 2)

    C_Ixx[np.ix_(u_idx, u_idx)] += Q11_m
    C_Iyy[np.ix_(u_idx, u_idx)] += Q66_m
    C_Iyy[np.ix_(v_idx, v_idx)] += Q11_m
    C_Ixx[np.ix_(v_idx, v_idx)] += Q66_m

    C_Ixy[np.ix_(u_idx, v_idx)] += Q12_m
    C_Iyx[np.ix_(u_idx, v_idx)] += Q66_m
    C_Iyx[np.ix_(v_idx, u_idx)] += Q12_m
    C_Ixy[np.ix_(v_idx, u_idx)] += Q66_m

    C_M00[np.ix_(u_idx, u_idx)] += M_in
    C_M00[np.ix_(v_idx, v_idx)] += M_in
    C_M00[w_dof, w_dof] += I0

    # Transverse shear couplings per slice
    S_tot = float(np.sum(S_slice))
    C_Jxx[w_dof, w_dof] += S_tot
    C_Jyy[w_dof, w_dof] += S_tot

    for k in range(n_slices):
        hk = float(z_planes[k + 1] - z_planes[k])
        Sk = float(S_slice[k])
        uk0, vk0 = 2 * k, 2 * k + 1
        uk1, vk1 = 2 * (k + 1), 2 * (k + 1) + 1

        # w <-> u_{k+1} - u_k and w <-> v_{k+1} - v_k
        c1 = Sk / hk
        C_Jx0[w_dof, uk1] += c1
        C_Jx0[w_dof, uk0] -= c1
        C_J0x[uk1, w_dof] += c1
        C_J0x[uk0, w_dof] -= c1

        C_Jy0[w_dof, vk1] += c1
        C_Jy0[w_dof, vk0] -= c1
        C_J0y[vk1, w_dof] += c1
        C_J0y[vk0, w_dof] -= c1

        # (u_{k+1} - u_k)^2 and (v_{k+1} - v_k)^2
        c2 = Sk / (hk * hk)
        for (a, b, sgn) in ((uk0, uk0, 1.0), (uk1, uk1, 1.0), (uk0, uk1, -1.0), (uk1, uk0, -1.0),
                            (vk0, vk0, 1.0), (vk1, vk1, 1.0), (vk0, vk1, -1.0), (vk1, vk0, -1.0)):
            C_J00[a, b] += sgn * c2

    # Combine spatial kernels (E, 8, 8) with section couplings (nd, nd) -> (E, 8, nd, 8, nd)
    Ke = (
        np.einsum("eab,ij->eaibj", I_xx, C_Ixx)
        + np.einsum("eab,ij->eaibj", I_yy, C_Iyy)
        + np.einsum("eab,ij->eaibj", I_xy, C_Ixy)
        + np.einsum("eba,ij->eaibj", I_xy, C_Iyx)
        + np.einsum("eab,ij->eaibj", J_xx, C_Jxx)
        + np.einsum("eab,ij->eaibj", J_yy, C_Jyy)
        + np.einsum("eab,ij->eaibj", J_x0, C_Jx0)
        + np.einsum("eba,ij->eaibj", J_x0, C_J0x)
        + np.einsum("eab,ij->eaibj", J_y0, C_Jy0)
        + np.einsum("eba,ij->eaibj", J_y0, C_J0y)
        + np.einsum("eab,ij->eaibj", J_00, C_J00)
    ).reshape(n_elem, 8 * ndof_node, 8 * ndof_node)

    Me = np.einsum("eab,ij->eaibj", I_00, C_M00).reshape(n_elem, 8 * ndof_node, 8 * ndof_node)

    edof_count = 8 * ndof_node
    edofs = (ndof_node * elems[:, :, None] + np.arange(ndof_node)[None, None, :]).reshape(n_elem, edof_count)
    rows = np.repeat(edofs, edof_count, axis=1).ravel()
    cols = np.tile(edofs, (1, edof_count)).ravel()

    K_glob = sparse.coo_matrix((Ke.ravel(), (rows, cols)), shape=(ndof, ndof)).tocsc()
    M_glob = sparse.coo_matrix((Me.ravel(), (rows, cols)), shape=(ndof, ndof)).tocsc()
    f_unit = np.zeros(ndof, dtype=np.float64)
    np.add.at(f_unit, (ndof_node * elems + w_dof).ravel(), f_w_el.ravel())

    return K_glob, M_glob, f_unit, total_area


def _lw_constrained_dofs(
    nodes: np.ndarray,
    a: float,
    b: float,
    n_planes: int,
    bc: str,
    inplane_restraint: str = "movable",
) -> np.ndarray:
    """Exact 3D-diaphragm layerwise edge BCs."""
    if bc not in _BC_EDGES:
        raise ValueError(f"Unsupported BC '{bc}'. Supported: {list(_BC_EDGES)}")
    ex0, exa, ey0, eyb = _BC_EDGES[bc]
    imm = (inplane_restraint == "immovable")
    ndof_node = 2 * n_planes + 1
    w_dof = 2 * n_planes
    tol = 1e-7 * max(a, b)

    x, y = nodes[:, 0], nodes[:, 1]
    edge_masks = [
        (np.abs(x) <= tol, ex0, "x"),
        (np.abs(x - a) <= tol, exa, "x"),
        (np.abs(y) <= tol, ey0, "y"),
        (np.abs(y - b) <= tol, eyb, "y"),
    ]

    fixed = np.zeros(ndof_node * nodes.shape[0], dtype=bool)
    for mask, etype, axis in edge_masks:
        if etype == "F":
            continue
        n_idx = np.nonzero(mask)[0]
        if etype == "C":
            for d in range(ndof_node):
                fixed[ndof_node * n_idx + d] = True
        elif etype == "S":
            fixed[ndof_node * n_idx + w_dof] = True
            if axis == "x":
                for p in range(n_planes):
                    fixed[ndof_node * n_idx + (2 * p + 1)] = True  # v_p = 0
                    if imm:
                        fixed[ndof_node * n_idx + (2 * p)] = True  # u_p = 0
            else:
                for p in range(n_planes):
                    fixed[ndof_node * n_idx + (2 * p)] = True      # u_p = 0
                    if imm:
                        fixed[ndof_node * n_idx + (2 * p + 1)] = True  # v_p = 0
    return fixed


def _recover_lw_face_stresses(
    nodes: np.ndarray,
    elems: np.ndarray,
    u_vec: np.ndarray,
    layers: list[tuple[float, float, float, float, float]],
    n_planes: int,
    a: float,
    b: float,
    h: float,
) -> dict:
    """Barlow-to-node stress recovery on bottom plane (p=0) and top plane (p=n_planes-1)."""
    ndof_node = 2 * n_planes + 1
    n_nodes = nodes.shape[0]
    n_elem = elems.shape[0]
    xe, ye = nodes[elems, 0], nodes[elems, 1]

    def _plane_uv(p):
        u_dofs = ndof_node * elems + (2 * p)
        v_dofs = ndof_node * elems + (2 * p + 1)
        return u_vec[u_dofs], u_vec[v_dofs]

    u_bot, v_bot = _plane_uv(0)
    u_top, v_top = _plane_uv(n_planes - 1)

    _, _, E_bot, nu_bot, _ = layers[0]
    _, _, E_top, nu_top, _ = layers[-1]

    def _Q(E, nu):
        c = E / (1.0 - nu * nu)
        return np.array([[c, nu * c, 0.0], [nu * c, c, 0.0], [0.0, 0.0, E / (2.0 * (1.0 + nu))]])

    Q_bot = _Q(E_bot, nu_bot)
    Q_top = _Q(E_top, nu_top)

    gps = _gauss_2d(2)
    q8_nat = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1), (0, -1), (1, 0), (0, 1), (-1, 0)], dtype=np.float64)
    s3 = math.sqrt(3.0)
    T_ex = np.zeros((8, 4), dtype=np.float64)
    for g_i, (xg, eg, _) in enumerate(gps):
        sx, se = (1.0 if xg > 0 else -1.0), (1.0 if eg > 0 else -1.0)
        for a_i, (xa, ea) in enumerate(q8_nat):
            T_ex[a_i, g_i] = 0.25 * (1.0 + s3 * sx * xa) * (1.0 + s3 * se * ea)

    st_gp = np.zeros((n_elem, 4, 3), dtype=np.float64)
    sb_gp = np.zeros((n_elem, 4, 3), dtype=np.float64)
    for g_i, (xi, eta, _) in enumerate(gps):
        _, dN_dxi, dN_deta = _q8_shape(xi, eta)
        J11, J12 = xe @ dN_dxi, ye @ dN_dxi
        J21, J22 = xe @ dN_deta, ye @ dN_deta
        inv_det = 1.0 / (J11 * J22 - J12 * J21)
        dN_dx = (J22[:, None] * dN_dxi[None, :] - J12[:, None] * dN_deta[None, :]) * inv_det[:, None]
        dN_dy = (-J21[:, None] * dN_dxi[None, :] + J11[:, None] * dN_deta[None, :]) * inv_det[:, None]

        ep_t = np.stack([np.sum(dN_dx * u_top, 1), np.sum(dN_dy * v_top, 1), np.sum(dN_dy * u_top + dN_dx * v_top, 1)], 1)
        ep_b = np.stack([np.sum(dN_dx * u_bot, 1), np.sum(dN_dy * v_bot, 1), np.sum(dN_dy * u_bot + dN_dx * v_bot, 1)], 1)
        st_gp[:, g_i, :] = ep_t @ Q_top.T
        sb_gp[:, g_i, :] = ep_b @ Q_bot.T

    st_el = np.einsum("ag,egc->eac", T_ex, st_gp)
    sb_el = np.einsum("ag,egc->eac", T_ex, sb_gp)
    st_n = np.zeros((n_nodes, 3), dtype=np.float64)
    sb_n = np.zeros((n_nodes, 3), dtype=np.float64)
    cnt = np.zeros(n_nodes, dtype=np.float64)
    fe = elems.ravel()
    np.add.at(cnt, fe, 1.0)
    for c in range(3):
        np.add.at(st_n[:, c], fe, st_el[:, :, c].ravel())
        np.add.at(sb_n[:, c], fe, sb_el[:, :, c].ravel())
    st_n /= np.maximum(cnt[:, None], 1.0)
    sb_n /= np.maximum(cnt[:, None], 1.0)

    def _vm_s1(sig):
        sx, sy, sxy = sig[:, 0], sig[:, 1], sig[:, 2]
        vm = np.sqrt(np.maximum(sx * sx - sx * sy + sy * sy + 3.0 * sxy * sxy, 0.0)) / 1e6
        s1 = (0.5 * (sx + sy) + np.sqrt((0.5 * (sx - sy)) ** 2 + sxy * sxy)) / 1e6
        return vm, s1

    vt, s1t = _vm_s1(st_n)
    vb, _ = _vm_s1(sb_n)

    nx_c, ny_c = nodes[:, 0], nodes[:, 1]
    r_ex = min(2.0 * h, 0.15 * min(a, b))
    clean = np.ones(n_nodes, dtype=bool)
    for cx, cy in ((0.0, 0.0), (a, 0.0), (a, b), (0.0, b)):
        clean &= (np.hypot(nx_c - cx, ny_c - cy) >= r_ex)
    if not np.any(clean):
        clean[:] = True

    return {
        "top_vm_max_MPa": float(np.max(vt)),
        "top_vm_clean_MPa": float(np.max(vt[clean])),
        "top_s1_clean_MPa": float(max(0.0, float(np.max(s1t[clean])))),
        "bot_vm_max_MPa": float(np.max(vb)),
        "bot_vm_clean_MPa": float(np.max(vb[clean])),
    }


def solve_layerwise_fe(
    layers: list[tuple[float, float, float, float, float]],
    a_m: float,
    b_m: float,
    d_hole_m: float = 0.0,
    bc: str = "SSSS",
    inplane_restraint: str = "movable",
    load_N: float = 500.0,
    load_type: str = "uniform",
    n_sector: int = 8,
    n_radial: int = 6,
    nx_intact: int = 10,
    ny_intact: int = 10,
    n_modes: int = 4,
    z_planes: np.ndarray | None = None,
    n_slices_graded: int = 5,
    xc_m: float | None = None,
    yc_m: float | None = None,
) -> dict:
    """Solve intact or holed sandwich/FGM plate via Reddy Piecewise-Linear Layerwise Q8 SRI FE."""
    h_m = float(layers[-1][1] - layers[0][0])
    if z_planes is None:
        z_planes = auto_z_planes(layers, n_slices_graded=n_slices_graded)
    else:
        z_planes = np.asarray(z_planes, dtype=np.float64)
    n_planes = len(z_planes)
    ndof_node = 2 * n_planes + 1
    w_dof = 2 * n_planes

    if d_hole_m > 1e-9:
        nodes, elems = mesh_holed_rect_q8(a_m, b_m, d_hole_m, xc=xc_m, yc=yc_m, n_sector=n_sector, n_radial=n_radial)
    else:
        nodes, elems = mesh_rect_q8(a_m, b_m, nx=nx_intact, ny=ny_intact)

    K, M, f_unit, area = _assemble_lw_q8_sri(nodes, elems, layers, z_planes)
    fixed = _lw_constrained_dofs(nodes, a_m, b_m, n_planes, bc=bc, inplane_restraint=inplane_restraint)
    free = np.nonzero(~fixed)[0]

    K_ff = K[free, :][:, free]
    M_ff = M[free, :][:, free]

    if load_type == "uniform":
        q0 = load_N / area
        f_tot = q0 * f_unit
    elif load_type == "sinusoidal":
        f_tot = np.zeros_like(f_unit)
        xe, ye = nodes[elems, 0], nodes[elems, 1]
        fe_sin = np.zeros((elems.shape[0], 8), dtype=np.float64)
        for xi, eta, wgt in _gauss_2d(3):
            N, dN_dxi, dN_deta = _q8_shape(xi, eta)
            detJ = (xe @ dN_dxi) * (ye @ dN_deta) - (ye @ dN_dxi) * (xe @ dN_deta)
            gx, gy = xe @ N, ye @ N
            q_gp = load_N * np.sin(np.pi * gx / a_m) * np.sin(np.pi * gy / b_m)
            fe_sin += (detJ * wgt * q_gp)[:, None] * N[None, :]
        np.add.at(f_tot, (ndof_node * elems + w_dof).ravel(), fe_sin.ravel())
    else:
        raise ValueError(f"Unknown load_type '{load_type}'")

    u_full = np.zeros(ndof_node * nodes.shape[0], dtype=np.float64)
    u_full[free] = spsolve(K_ff, f_tot[free])
    w_max = float(np.max(np.abs(u_full[w_dof::ndof_node])))

    eigvals, _ = eigsh(K_ff, k=n_modes, M=M_ff, sigma=0.0, which="LM")
    eigvals = np.sort(eigvals)
    modes_Hz = [float(math.sqrt(max(ev, 0.0)) / (2.0 * math.pi)) for ev in eigvals]

    stresses = _recover_lw_face_stresses(nodes, elems, u_full, layers, n_planes, a_m, b_m, h_m)

    return {
        "f1_Hz": modes_Hz[0],
        "modes_Hz": modes_Hz,
        "w_max_m": w_max,
        "stresses": stresses,
        "n_planes": int(n_planes),
        "n_slices": int(n_planes - 1),
        "n_nodes": int(nodes.shape[0]),
        "n_elems": int(elems.shape[0]),
        "net_area_m2": float(area),
        "bc": bc,
        "inplane_restraint": inplane_restraint,
        "tier": "tier1b_layerwise_q8_sri",
    }
