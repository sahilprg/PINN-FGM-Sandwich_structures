import os
import config as _cfg
import math
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ansys.mapdl.core import launch_mapdl

BASE_DIR = str(_cfg.BASE_DIR)
WORK_DIR = os.path.join(BASE_DIR, "ansys_temp", f"modelC_3d_solid186_{int(time.time())}")
OUT_DIR = os.path.join(BASE_DIR, "results", "ansys_3d_solid186_audit_modelC")
FIG_DIR = os.path.join(BASE_DIR, "paper_figures")

os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

# Exact Model C baseline geometry & material parameters
A_PLATE, B_PLATE, H_PLATE = 0.100, 0.100, 0.005
L_HALF = 0.5 * A_PLATE
R_HOLE = 0.010
CF = 0.60
N_POW = 2.0
E_AL, NU_AL, RHO_AL = 70e9, 0.30, 2707.0
E_CER, NU_CER, RHO_CER = 380e9, 0.30, 3800.0

AREA_NET = A_PLATE * B_PLATE - math.pi * (R_HOLE ** 2)
VOL_EXACT_CM3 = AREA_NET * H_PLATE * 1e6
LOAD_N = 500.0
P0_PA = LOAD_N / AREA_NET  # 51621.74 Pa inward on top face z = +h/2

# Verified 0.5 mm SHELL281 reference benchmarks
SHELL_REF = {
    "SSSS": {"f1": 3143.12, "f2": 7733.01, "f3": 7733.01, "f4": 12267.67, "w_um": 14.1140, "s_top": 17.392, "s_bot": 6.674},
    "CCCC": {"f1": 5844.37, "f2": None,    "f3": None,    "f4": None,     "w_um":  4.2000, "s_top":  9.239, "s_bot": 3.546},
}


def compute_exact_modelC_equilibrium_shear():
    """Analytical 22-layer shifted neutral axis z0 and normalized Jourawski/Pagano shear profile."""
    t1, t2, t3, t4 = -H_PLATE / 2.0, -CF * H_PLATE / 2.0, +CF * H_PLATE / 2.0, +H_PLATE / 2.0
    layers = [(t1, t2, E_AL, RHO_AL)]
    zs = np.linspace(t2, t3, 21)
    for i in range(20):
        zm = 0.5 * (zs[i] + zs[i + 1])
        vc = ((zm - t2) / (t3 - t2)) ** N_POW
        layers.append((zs[i], zs[i + 1], E_AL + (E_CER - E_AL) * vc, RHO_AL + (RHO_CER - RHO_AL) * vc))
    layers.append((t3, t4, E_CER, RHO_CER))

    A = B = D = 0.0
    for za, zb, Ei, _ in layers:
        Qi = Ei / (1.0 - NU_AL ** 2)
        A += Qi * (zb - za)
        B += Qi * 0.5 * (zb ** 2 - za ** 2)
        D += Qi * (1.0 / 3.0) * (zb ** 3 - za ** 3)
    z0 = B / A
    D_eff = D - (B ** 2) / A

    z_eval = np.linspace(t1, t4, 201)
    tau_norm = np.zeros_like(z_eval)
    sig_norm = np.zeros_like(z_eval)
    for k, zq in enumerate(z_eval):
        cum = 0.0
        E_loc = E_AL
        for za, zb, Ei, _ in layers:
            Qi = Ei / (1.0 - NU_AL ** 2)
            if za <= zq <= zb:
                E_loc = Ei
            if zq <= za:
                continue
            z_hi = min(zq, zb)
            cum += Qi * (0.5 * (z_hi ** 2 - za ** 2) - z0 * (z_hi - za))
        tau_norm[k] = -cum * H_PLATE / D_eff
        sig_norm[k] = (E_loc / E_CER) * (zq - z0) / (H_PLATE / 2.0 - z0)

    return z0, D_eff, z_eval * 1e3, tau_norm, sig_norm


def write_solid186_ogrid_cdb(cdb_path: str, n_th_q: int = 12, n_rad: int = 14, rad_ratio: float = 6.0):
    """
    Build an exact, positive-Jacobian 4-quadrant O-grid of 20-node SOLID186 hexahedra:
      - 48 quadratic elements circumferentially around the circular cut-out (matches Fine-24)
      - 14 elements radially, geometrically clustered toward the hole rim
      - 24 elements through thickness: 2 Al bottom + 20 graded core + 2 Al2O3 top
    """
    g = rad_ratio ** (1.0 / (n_rad - 1))
    steps = np.array([g ** i for i in range(n_rad)])
    s_corners = np.concatenate([[0.0], np.cumsum(steps) / np.sum(steps)])

    t1, t2, t3, t4 = -H_PLATE / 2.0, -CF * H_PLATE / 2.0, +CF * H_PLATE / 2.0, +H_PLATE / 2.0
    z_corners = np.concatenate([
        np.linspace(t1, t2, 3)[:-1],   # 2 layers in 1 mm Al skin
        np.linspace(t2, t3, 21)[:-1],  # 20 exact graded layers in 3 mm core
        np.linspace(t3, t4, 3),        # 2 layers in 1 mm Al2O3 skin
    ])
    n_z = len(z_corners) - 1           # 24
    n_th_tot = 4 * n_th_q              # 48

    def ogrid_xy(it_half, ir_half):
        ir_c = ir_half // 2
        s = s_corners[ir_c] if (ir_half % 2 == 0) else 0.5 * (s_corners[ir_c] + s_corners[ir_c + 1])
        pts_per_q = 2 * n_th_q
        q = (it_half // pts_per_q) % 4
        u = (it_half % pts_per_q) / pts_per_q
        xi = 2.0 * u - 1.0
        theta = (q * 0.5 * math.pi) + xi * (0.25 * math.pi)
        x_in, y_in = R_HOLE * math.cos(theta), R_HOLE * math.sin(theta)
        if q == 0:
            x_out, y_out = +L_HALF, xi * L_HALF
        elif q == 1:
            x_out, y_out = -xi * L_HALF, +L_HALF
        elif q == 2:
            x_out, y_out = -L_HALF, -xi * L_HALF
        else:
            x_out, y_out = xi * L_HALF, -L_HALF
        return L_HALF + (1.0 - s) * x_in + s * x_out, L_HALF + (1.0 - s) * y_in + s * y_out

    node_id_map = {}
    nodes_list = []

    def get_node(it_h, ir_h, iz_h):
        it_h = it_h % (2 * n_th_tot)
        key = (it_h, ir_h, iz_h)
        nid = node_id_map.get(key)
        if nid is None:
            x, y = ogrid_xy(it_h, ir_h)
            iz_c = iz_h // 2
            z = z_corners[iz_c] if (iz_h % 2 == 0) else 0.5 * (z_corners[iz_c] + z_corners[iz_c + 1])
            nid = len(nodes_list) + 1
            node_id_map[key] = nid
            nodes_list.append((nid, x, y, z))
        return nid

    elems = []
    for iz in range(n_z):
        mat_id = 1 if iz < 2 else (22 if iz >= 22 else iz)
        for ir in range(n_rad):
            for it in range(n_th_tot):
                it0, itm, it1 = 2 * it, 2 * it + 1, 2 * (it + 1)
                ir0, irm, ir1 = 2 * ir, 2 * ir + 1, 2 * (ir + 1)
                iz0, izm, iz1 = 2 * iz, 2 * iz + 1, 2 * (iz + 1)
                ns = [
                    get_node(it0, ir0, iz0), get_node(it0, ir1, iz0), get_node(it1, ir1, iz0), get_node(it1, ir0, iz0),
                    get_node(it0, ir0, iz1), get_node(it0, ir1, iz1), get_node(it1, ir1, iz1), get_node(it1, ir0, iz1),
                    get_node(it0, irm, iz0), get_node(itm, ir1, iz0), get_node(it1, irm, iz0), get_node(itm, ir0, iz0),
                    get_node(it0, irm, iz1), get_node(itm, ir1, iz1), get_node(it1, irm, iz1), get_node(itm, ir0, iz1),
                    get_node(it0, ir0, izm), get_node(it0, ir1, izm), get_node(it1, ir1, izm), get_node(it1, ir0, izm),
                ]
                elems.append((len(elems) + 1, mat_id, ns))

    # Build material list (22 exact materials matching SHELL281 Model C)
    zs_core = np.linspace(t2, t3, 21)
    mats = [(1, E_AL, RHO_AL)]
    for i in range(20):
        zm = 0.5 * (zs_core[i] + zs_core[i + 1])
        vc = ((zm - t2) / (t3 - t2)) ** N_POW
        mats.append((i + 2, E_AL + (E_CER - E_AL) * vc, RHO_AL + (RHO_CER - RHO_AL) * vc))
    mats.append((22, E_CER, RHO_CER))

    # Write ANSYS CDB file
    with open(cdb_path, "w", encoding="utf-8") as f:
        f.write("/PREP7\n")
        f.write("ET,1,SOLID186\n")
        f.write("KEYOPT,1,3,0\n")  # Homogeneous 3D continuum solid (no shell assumption)
        for mid, Eval, rhoval in mats:
            f.write(f"MP,EX,{mid},{Eval:.8E}\n")
            f.write(f"MP,PRXY,{mid},{NU_AL:.4f}\n")
            f.write(f"MP,DENS,{mid},{rhoval:.6f}\n")

        f.write("NBLOCK,6,SOLID\n")
        f.write("(3i9,6e20.12e2)\n")
        for nid, x, y, z in nodes_list:
            f.write(f"{nid:9d}{0:9d}{0:9d}{x:20.12E}{y:20.12E}{z:20.12E}\n")
        f.write("N,R5.3,LOC,       -1,\n")

        f.write("EBLOCK,19,SOLID\n")
        f.write("(19i9)\n")
        for eid, mid, ns in elems:
            hdr = f"{mid:9d}{1:9d}{1:9d}{1:9d}{0:9d}{0:9d}{0:9d}{0:9d}{20:9d}{0:9d}{eid:9d}"
            n_row1 = "".join(f"{n:9d}" for n in ns[:8])
            n_row2 = "".join(f"{n:9d}" for n in ns[8:])
            f.write(hdr + n_row1 + "\n")
            f.write(n_row2 + "\n")
        f.write(f"{-1:9d}\n")

    # Save exact through-thickness node columns (49 nodes from z=-2.5 to +2.5 mm) at key stations:
    #   rim_45 : it_h = 0 (theta = -45 deg, 57.071, 42.929 mm -> matches SHELL281 peak node 1762)
    #   rim_0  : it_h = n_th_q (theta = 0 deg, 60.000, 50.000 mm)
    #   mid_0  : it_h = n_th_q, ir_h = 16 (theta = 0 deg, mid-span away from hole & edge)
    ir_mid = int(np.argmin(np.abs(s_corners - 0.50))) * 2
    mid_xy = ogrid_xy(n_th_q, ir_mid)
    stations = {
        "rim_45": ([get_node(0, 0, iz_h) for iz_h in range(0, 2 * n_z + 1, 2)], ogrid_xy(0, 0)),
        "rim_0":  ([get_node(n_th_q, 0, iz_h) for iz_h in range(0, 2 * n_z + 1, 2)], ogrid_xy(n_th_q, 0)),
        "mid_0":  ([get_node(n_th_q, ir_mid, iz_h) for iz_h in range(0, 2 * n_z + 1, 2)], mid_xy),
    }
    z_49 = np.array([
        z_corners[iz_h // 2] if (iz_h % 2 == 0) else 0.5 * (z_corners[iz_h // 2] + z_corners[iz_h // 2 + 1])
        for iz_h in range(0, 2 * n_z + 1, 2)
    ])
    return len(nodes_list), len(elems), stations, z_49


def apply_3d_bcs(mapdl, bc: str, tol: float = 1e-5):
    mapdl.ddele("ALL", "ALL")
    if bc == "SSSS":
        # Exact 3D diaphragm SSSS (Pagano / Vel & Batra 2004; exact 3D analog of SHELL281 SS1):
        # x = 0, a (all z): UY = UZ = 0 (UX free for cross-section rotation & neutral-axis shift)
        mapdl.nsel("S", "LOC", "X", -tol, tol)
        mapdl.nsel("A", "LOC", "X", A_PLATE - tol, A_PLATE + tol)
        mapdl.d("ALL", "UY", 0.0)
        mapdl.d("ALL", "UZ", 0.0)
        # y = 0, b (all z): UX = UZ = 0 (UY free)
        mapdl.nsel("S", "LOC", "Y", -tol, tol)
        mapdl.nsel("A", "LOC", "Y", B_PLATE - tol, B_PLATE + tol)
        mapdl.d("ALL", "UX", 0.0)
        mapdl.d("ALL", "UZ", 0.0)
    elif bc == "CCCC":
        mapdl.nsel("S", "LOC", "X", -tol, tol)
        mapdl.nsel("A", "LOC", "X", A_PLATE - tol, A_PLATE + tol)
        mapdl.nsel("A", "LOC", "Y", -tol, tol)
        mapdl.nsel("A", "LOC", "Y", B_PLATE - tol, B_PLATE + tol)
        mapdl.d("ALL", "UX", 0.0)
        mapdl.d("ALL", "UY", 0.0)
        mapdl.d("ALL", "UZ", 0.0)
    mapdl.nsel("ALL")


def extract_station_profile(mapdl, node_ids, z_49_m):
    """Extract cylindrical (r, theta, z) stress components & uz through thickness (RSYS,11 active)."""
    rows = []
    for nid, zm in zip(node_ids, z_49_m):
        s_rr = float(mapdl.get("V1", "NODE", nid, "S", "X")) / 1e6
        s_tt = float(mapdl.get("V2", "NODE", nid, "S", "Y")) / 1e6
        s_zz = float(mapdl.get("V3", "NODE", nid, "S", "Z")) / 1e6
        t_rt = float(mapdl.get("V4", "NODE", nid, "S", "XY")) / 1e6
        t_tz = float(mapdl.get("V5", "NODE", nid, "S", "YZ")) / 1e6
        t_rz = float(mapdl.get("V6", "NODE", nid, "S", "XZ")) / 1e6
        s_eq = float(mapdl.get("V7", "NODE", nid, "S", "EQV")) / 1e6
        uz   = float(mapdl.get("V8", "NODE", nid, "U", "Z")) * 1e6
        rows.append({
            "z_mm": zm * 1e3, "sigma_rr_MPa": s_rr, "sigma_tt_MPa": s_tt, "sigma_zz_MPa": s_zz,
            "tau_rt_MPa": t_rt, "tau_tz_MPa": t_tz, "tau_rz_MPa": t_rz, "sigma_eqv_MPa": s_eq, "uz_um": uz
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    cdb_path = os.path.join(WORK_DIR, "modelC_solid186_ogrid.cdb")
    n_nodes_exp, n_elems_exp, stations, z_49 = write_solid186_ogrid_cdb(cdb_path)
    print(f"Generated exact pure-hex SOLID186 O-grid CDB: {n_nodes_exp:,d} nodes, {n_elems_exp:,d} elements ({3*n_nodes_exp:,d} DOFs)")

    mapdl = launch_mapdl(
        run_location=WORK_DIR,
        nproc=2,
        additional_switches="-smp -m 2048 -db 1024",
        start_timeout=90,
        override=True,
        cleanup_on_exit=True,
    )

    try:
        mapdl.clear()
        mapdl.input(cdb_path)
        mapdl.prep7()

        n_loaded = int(mapdl.get("NTOT", "NODE", 0, "COUNT"))
        e_loaded = int(mapdl.get("ETOT", "ELEM", 0, "COUNT"))
        print(f"MAPDL loaded: {n_loaded:,d} nodes, {e_loaded:,d} SOLID186 elements.")
        if n_loaded != n_nodes_exp or e_loaded != n_elems_exp:
            raise RuntimeError(f"Mesh count mismatch! Expected {n_nodes_exp}/{n_elems_exp}, got {n_loaded}/{e_loaded}")

        # Define hole-centered cylindrical coordinate system CSYS 11 (X=r, Y=theta, Z=z)
        mapdl.local(11, 1, L_HALF, L_HALF, 0.0)
        mapdl.csys(0)
        mapdl.finish()

        tol = 1e-5
        summary_rows = []
        profiles_ssss = {}

        for bc in ("SSSS", "CCCC"):
            print(f"\n==================== 3D SOLID186 AUDIT: {bc} ====================")
            t0 = time.time()

            # 1. Static Bending under 500 N uniform top pressure
            mapdl.prep7()
            mapdl.sfdele("ALL", "ALL")
            apply_3d_bcs(mapdl, bc, tol=tol)
            # Positive PRES on SOLID186 top face acts inward (-Z)
            mapdl.nsel("S", "LOC", "Z", H_PLATE / 2.0 - tol, H_PLATE / 2.0 + tol)
            mapdl.sf("ALL", "PRES", P0_PA)
            mapdl.nsel("ALL")
            mapdl.finish()

            mapdl.slashsolu()
            mapdl.antype("STATIC")
            mapdl.eqslv("SPARSE")
            mapdl.solve()
            mapdl.finish()

            mapdl.post1()
            mapdl.set(1, 1)

            # Volume check (first BC only)
            if bc == "SSSS":
                mapdl.etable("EVOL", "VOLU")
                mapdl.ssum()
                vol_ans_cm3 = float(mapdl.get("VTOT", "SSUM", 0, "ITEM", "EVOL")) * 1e6
                vol_err_pct = (vol_ans_cm3 - VOL_EXACT_CM3) / VOL_EXACT_CM3 * 100.0
                print(f"  [Gate 1] 3D Volume = {vol_ans_cm3:.5f} cm^3 vs exact {VOL_EXACT_CM3:.5f} cm^3 ({vol_err_pct:+.4f}%)")
                if abs(vol_err_pct) > 0.1:
                    raise RuntimeError(f"3D Volume mismatch ({vol_err_pct:+.4f}%)! Check hex connectivity.")

            # Force equilibrium check
            mapdl.nsel("S", "LOC", "X", -tol, tol)
            mapdl.nsel("A", "LOC", "X", A_PLATE - tol, A_PLATE + tol)
            mapdl.nsel("A", "LOC", "Y", -tol, tol)
            mapdl.nsel("A", "LOC", "Y", B_PLATE - tol, B_PLATE + tol)
            mapdl.fsum()
            fz_rxn = abs(float(mapdl.get("FZR", "FSUM", 0, "ITEM", "FZ")))
            mapdl.nsel("ALL")
            print(f"  [Gate 2] Static Equilibrium: Applied = {LOAD_N:.2f} N | |FSUM FZ| = {fz_rxn:.2f} N")
            if abs(fz_rxn - LOAD_N) > 0.5:
                raise RuntimeError(f"3D Force equilibrium mismatch! Expected {LOAD_N:.2f} N, got {fz_rxn:.2f} N.")

            # Mid-plane deflection (z = 0)
            mapdl.nsel("S", "LOC", "Z", -tol, tol)
            uz_mid = mapdl.post_processing.nodal_displacement("Z")
            w_mid_um = float(np.max(np.abs(uz_mid)) * 1e6)
            if float(np.min(uz_mid)) >= 0.0:
                raise RuntimeError("Top pressure deflected plate upward (+Z)! Check pressure sign.")

            # Top Al2O3 (z = +2.5 mm) & Bottom Al (z = -2.5 mm) peak von Mises stresses
            mapdl.rsys(0)
            mapdl.nsel("S", "LOC", "Z", H_PLATE / 2.0 - tol, H_PLATE / 2.0 + tol)
            s_top_mpa = float(np.max(mapdl.post_processing.nodal_eqv_stress()) / 1e6)

            mapdl.nsel("S", "LOC", "Z", -H_PLATE / 2.0 - tol, -H_PLATE / 2.0 + tol)
            s_bot_mpa = float(np.max(mapdl.post_processing.nodal_eqv_stress()) / 1e6)

            # Switch to hole-centered cylindrical coordinates CSYS 11 for 3D interlaminar stress audit
            mapdl.rsys(11)
            mapdl.csys(11)
            # Hole-rim nodes: r = 10.0 mm
            mapdl.nsel("S", "LOC", "X", R_HOLE - 2e-4, R_HOLE + 2e-4)
            s_rim_rr = float(np.max(np.abs(mapdl.post_processing.nodal_component_stress("X"))) / 1e6)
            s_rim_tt = float(np.max(np.abs(mapdl.post_processing.nodal_component_stress("Y"))) / 1e6)
            s_rim_zz = float(np.max(np.abs(mapdl.post_processing.nodal_component_stress("Z"))) / 1e6)
            t_rim_tz = float(np.max(np.abs(mapdl.post_processing.nodal_component_stress("YZ"))) / 1e6)
            t_rim_rz = float(np.max(np.abs(mapdl.post_processing.nodal_component_stress("XZ"))) / 1e6)

            # Full-plate interior interlaminar peel & transverse shear (exclude immediate boundary support nodes)
            mapdl.csys(0)
            mapdl.nsel("S", "LOC", "X", 0.003, A_PLATE - 0.003)
            mapdl.nsel("R", "LOC", "Y", 0.003, B_PLATE - 0.003)
            s_int_zz = float(np.max(np.abs(mapdl.post_processing.nodal_component_stress("Z"))) / 1e6)
            t_int_tz = mapdl.post_processing.nodal_component_stress("YZ") / 1e6
            t_int_rz = mapdl.post_processing.nodal_component_stress("XZ") / 1e6
            t_int_mag = float(np.max(np.hypot(t_int_tz, t_int_rz)))
            mapdl.nsel("ALL")

            # Extract 49-point through-thickness profiles for SSSS
            if bc == "SSSS":
                for st_name, (nids, xy) in stations.items():
                    df_st = extract_station_profile(mapdl, nids, z_49)
                    profiles_ssss[st_name] = (df_st, xy)
                    df_st.to_csv(os.path.join(OUT_DIR, f"modelC_solid186_SSSS_profile_{st_name}.csv"), index=False)

            mapdl.rsys(0)
            mapdl.csys(0)

            # 2. Free Vibration Modal Analysis (4 modes, pressure cleared)
            mapdl.prep7()
            mapdl.sfdele("ALL", "ALL")
            mapdl.finish()

            mapdl.slashsolu()
            mapdl.antype("MODAL")
            mapdl.modopt("LANB", 4, 1.0)
            mapdl.mxpand(4, "", "", "NO")
            mapdl.solve()
            mapdl.finish()

            mapdl.post1()
            freqs = [float(mapdl.get(f"F{m}", "MODE", m, "FREQ")) for m in range(1, 5)]
            elapsed = time.time() - t0

            ref = SHELL_REF[bc]
            df1_pct = (freqs[0] - ref["f1"]) / ref["f1"] * 100.0
            dw_pct  = (w_mid_um - ref["w_um"]) / ref["w_um"] * 100.0
            dst_pct = (s_top_mpa - ref["s_top"]) / ref["s_top"] * 100.0
            dsb_pct = (s_bot_mpa - ref["s_bot"]) / ref["s_bot"] * 100.0

            print(f"  Solved Static + 4-Mode Modal in {elapsed:.1f} s:")
            print(f"    Modes 1-4 (Hz):  {[round(v, 2) for v in freqs]}")
            print(f"    f1:      3D = {freqs[0]:8.2f} Hz  vs 0.5mm SHELL281 = {ref['f1']:8.2f} Hz  ({df1_pct:+.3f}%)")
            print(f"    w_max:   3D = {w_mid_um:8.4f} um  vs 0.5mm SHELL281 = {ref['w_um']:8.4f} um  ({dw_pct:+.3f}%)")
            print(f"    s_top:   3D = {s_top_mpa:8.3f} MPa vs 0.5mm SHELL281 = {ref['s_top']:8.3f} MPa ({dst_pct:+.3f}%)")
            print(f"    s_bot:   3D = {s_bot_mpa:8.3f} MPa vs 0.5mm SHELL281 = {ref['s_bot']:8.3f} MPa ({dsb_pct:+.3f}%) | ratio = {s_top_mpa/s_bot_mpa:.3f}")
            print(f"    Hole-Rim 3D (r=10mm): |s_tt|={s_rim_tt:.3f} MPa | |s_zz|(peel)={s_rim_zz:.4f} MPa | |t_tz|={t_rim_tz:.4f} MPa | |s_rr|={s_rim_rr:.4f} MPa | |t_rz|={t_rim_rz:.4f} MPa")
            print(f"    Interior 3D (away from edges): max |s_zz| = {s_int_zz:.4f} MPa | max |tau_trans| = {t_int_mag:.4f} MPa")

            summary_rows.append({
                "BC": bc, "f1_3D_Hz": freqs[0], "f1_SHELL_Hz": ref["f1"], "f1_diff_pct": df1_pct,
                "f2_3D_Hz": freqs[1], "f3_3D_Hz": freqs[2], "f4_3D_Hz": freqs[3],
                "w_3D_um": w_mid_um, "w_SHELL_um": ref["w_um"], "w_diff_pct": dw_pct,
                "s_top_3D_MPa": s_top_mpa, "s_top_SHELL_MPa": ref["s_top"], "s_top_diff_pct": dst_pct,
                "s_bot_3D_MPa": s_bot_mpa, "s_bot_SHELL_MPa": ref["s_bot"], "s_bot_diff_pct": dsb_pct,
                "stress_ratio_3D": s_top_mpa / s_bot_mpa,
                "rim_s_tt_MPa": s_rim_tt, "rim_s_zz_peel_MPa": s_rim_zz, "rim_t_tz_MPa": t_rim_tz,
                "rim_s_rr_chk_MPa": s_rim_rr, "rim_t_rz_chk_MPa": t_rim_rz,
                "int_s_zz_MPa": s_int_zz, "int_tau_trans_MPa": t_int_mag,
            })

        sum_csv = os.path.join(OUT_DIR, "modelC_solid186_vs_shell281_summary.csv")
        pd.DataFrame(summary_rows).to_csv(sum_csv, index=False)

        # ------------------------------------------------------------------
        # Publication 3-Panel Through-Thickness 3D Elasticity Verification Plot
        # ------------------------------------------------------------------
        z0_m, D_eff, z_ana_mm, tau_ana_norm, sig_ana_norm = compute_exact_modelC_equilibrium_shear()
        df_r45, xy_r45 = profiles_ssss["rim_45"]
        df_r0,  xy_r0  = profiles_ssss["rim_0"]
        df_mid, xy_mid = profiles_ssss["mid_0"]

        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.2, 4.4), sharey=True)

        # Panel 1: Through-thickness hoop bending stress sigma_tt(z) at peak hole rim (-45 deg)
        s_top_rim = float(df_r45["sigma_tt_MPa"].iloc[-1])
        ax1.plot(df_r45["sigma_tt_MPa"], df_r45["z_mm"], "b-o", ms=2.6, lw=1.6, label=r"3D SOLID186 $\sigma_{\theta\theta}$ (rim $-45^\circ$)")
        ax1.plot(sig_ana_norm * s_top_rim, z_ana_mm, "r--", lw=1.4, label=r"Shifted-NA theory ($z_0=+0.878$ mm)")
        ax1.axvline(0.0, color="k", lw=0.7)
        ax1.axhline(z0_m * 1e3, color="green", ls=":", lw=1.1, label=r"Neutral plane $z_0=+0.878$ mm")
        ax1.axhline(-1.5, color="gray", ls="--", lw=0.7, alpha=0.6)
        ax1.axhline(+1.5, color="gray", ls="--", lw=0.7, alpha=0.6)
        ax1.set_xlabel(r"Hoop Stress $\sigma_{\theta\theta}$ (MPa)", fontsize=10)
        ax1.set_ylabel("Thickness Coordinate $z$ (mm)", fontsize=10)
        ax1.set_title("(a) Dual-Skin Bending & Shifted NA", fontsize=10)
        ax1.grid(True, ls=":", alpha=0.45)
        ax1.legend(loc="lower right", fontsize=7.6)

        # Panel 2: Through-thickness transverse shear tau_rz(z) at mid-span vs exact Jourawski equilibrium
        tau_mid_vals = df_mid["tau_rz_MPa"].values
        # Integrate Q_x from 3D ANSYS shear profile to scale analytical curve directly
        Qx_est = np.trapezoid(tau_mid_vals, df_mid["z_mm"].values) / 5.0  # mean tau (MPa)
        ax2.plot(tau_mid_vals, df_mid["z_mm"], "b-o", ms=2.6, lw=1.6, label=f"3D SOLID186 $\\tau_{{rz}}$ ({xy_mid[0]*1e3:.1f}, {xy_mid[1]*1e3:.1f} mm)")
        ax2.plot(tau_ana_norm * Qx_est, z_ana_mm, "r--", lw=1.5, label=r"Exact 3D equilibrium ($\tau_{\max}/(Q/h)=1.612$)")
        ax2.axhline(z0_m * 1e3, color="green", ls=":", lw=1.1)
        ax2.axhline(-1.5, color="gray", ls="--", lw=0.7, alpha=0.6)
        ax2.axhline(+1.5, color="gray", ls="--", lw=0.7, alpha=0.6)
        ax2.set_xlabel(r"Transverse Shear $\tau_{rz}$ (MPa)", fontsize=10)
        ax2.set_title("(b) Parabolic Shear Peaking at $z_0$", fontsize=10)
        ax2.grid(True, ls=":", alpha=0.45)
        ax2.legend(loc="lower left", fontsize=7.6)

        # Panel 3: True 3D Hole-Rim Interlaminar Peel Stress sigma_zz(z) & Shear tau_tz(z)
        ax3.plot(df_r45["sigma_zz_MPa"], df_r45["z_mm"], "m-o", ms=2.6, lw=1.6, label=r"Peel $\sigma_{zz}$ (rim $-45^\circ$)")
        ax3.plot(df_r0["sigma_zz_MPa"],  df_r0["z_mm"],  "c--", lw=1.4, label=r"Peel $\sigma_{zz}$ (rim $0^\circ$)")
        ax3.plot(df_r45["tau_tz_MPa"],   df_r45["z_mm"], "k-.", lw=1.4, label=r"Rim shear $\tau_{\theta z}$ ($-45^\circ$)")
        ax3.axvline(0.0, color="k", lw=0.7)
        ax3.axhline(-1.5, color="gray", ls="--", lw=0.7, alpha=0.6)
        ax3.axhline(+1.5, color="gray", ls="--", lw=0.7, alpha=0.6)
        ax3.set_xlabel("3D Interlaminar Stress (MPa)", fontsize=10)
        ax3.set_title("(c) Hole-Rim 3D Peel & Shear", fontsize=10)
        ax3.grid(True, ls=":", alpha=0.45)
        ax3.legend(loc="lower right", fontsize=7.6)

        fig.suptitle(
            "Phase 1.1: 3D Elasticity (SOLID186, 70,080 Nodes) Through-Thickness Audit of Asymmetric Model C (SSSS, 500 N)",
            fontsize=10.8, y=0.99
        )
        plt.tight_layout()
        fig_path = os.path.join(FIG_DIR, "fig21_solid186_3d_through_thickness_audit.png")
        plt.savefig(fig_path, dpi=300)
        plt.close(fig)

        print(f"\nSaved 3D audit CSV  -> {sum_csv}")
        print(f"Saved 3D audit plot -> {fig_path}")

    finally:
        mapdl.exit()