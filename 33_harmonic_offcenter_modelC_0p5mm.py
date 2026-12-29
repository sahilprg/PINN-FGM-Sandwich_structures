import os
import config as _cfg
import math
import time
import shutil
import numpy as np
import matplotlib.pyplot as plt
from ansys.mapdl.core import launch_mapdl

BASE_DIR = str(_cfg.BASE_DIR)
SRC_DB = os.path.join(
    BASE_DIR, "results", "ansys_visuals_modelC_0p5mm", "sandwich_modelC_asym_0p5mm.db"
)
WORK_DIR = os.path.join(BASE_DIR, "ansys_temp", f"modelC_0p5_harm_offc_{int(time.time())}")
OUT_DIR = os.path.join(BASE_DIR, "results", "ansys_harmonic_offcenter_modelC_0p5mm")
FIG_DIR = os.path.join(BASE_DIR, "paper_figures")

os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

shutil.copy2(SRC_DB, os.path.join(WORK_DIR, "modelC_0p5mm.db"))

LOAD_N = 500.0
DAMPING_RATIOS = [0.01, 0.02, 0.05]
N_MODES = 20

# Normalized off-centre driving point (25, 32) mm and opposite-quadrant transfer point (75, 68) mm
# Off x=0.5, y=0.5 nodal lines and off the x=y diagonal -> excites Modes 1, 2/3, 4, 5, and 6
DP_FRAC = (0.25, 0.32)
TP_FRAC = (0.75, 0.68)


def apply_ssss_bcs(mapdl, xmin, xmax, ymin, ymax, tol_x, tol_y):
    mapdl.nsel("S", "LOC", "X", xmin - tol_x, xmin + tol_x)
    mapdl.nsel("A", "LOC", "X", xmax - tol_x, xmax + tol_x)
    for dof in ("UY", "UZ", "ROTX"):
        mapdl.d("ALL", dof, 0.0)

    mapdl.nsel("S", "LOC", "Y", ymin - tol_y, ymin + tol_y)
    mapdl.nsel("A", "LOC", "Y", ymax - tol_y, ymax + tol_y)
    for dof in ("UX", "UZ", "ROTY"):
        mapdl.d("ALL", dof, 0.0)
    mapdl.nsel("ALL")


def find_nearest_node(nodes, nnum, x_tgt, y_tgt):
    dists = np.hypot(nodes[:, 0] - x_tgt, nodes[:, 1] - y_tgt)
    idx = int(np.argmin(dists))
    return int(nnum[idx]), nodes[idx], float(dists[idx])


def run_msup_sweep_dual(mapdl, zeta: float, f_start: float, f_end: float, n_sub: int, dp_node: int, tp_node: int):
    # 1. Reduced MSUP harmonic solve (ANTYPE,HARMIC,NEW automatically resets EXPASS=OFF)
    mapdl.slashsolu()
    mapdl.antype("HARMIC", "NEW")
    mapdl.hropt("MSUP", 0)
    mapdl.resvec("ON")
    mapdl.hrout("ON")
    mapdl.outres("ERASE")
    mapdl.outres("ALL", "ALL")
    mapdl.lvscale(1.0, 1)
    mapdl.dmprat(zeta)
    mapdl.harfrq(f_start, f_end)
    mapdl.nsubst(n_sub)
    mapdl.kbc(1)
    mapdl.solve()
    mapdl.finish()

    # 2. Expand ONLY the two monitor nodes (DP & TP)
    mapdl.slashsolu()
    mapdl.expass("ON")
    mapdl.outres("ERASE")
    mapdl.outres("ALL", "NONE")
    mapdl.outres("NSOL", "ALL", "MON_NODES")
    mapdl.numexp("ALL", "", "", "NO")
    mapdl.solve()
    mapdl.finish()

    # 3. Read frequency, amplitudes (um), and phases (deg) at both monitor nodes
    mapdl.post1()
    freqs = []
    dp_amp, dp_ph = [], []
    tp_amp, tp_ph = [], []
    for sb in range(1, n_sub + 1):
        mapdl.set(1, sb, "", 0)  # Real part (KIMG = 0)
        freq = float(mapdl.get("FRQ", "ACTIVE", 0, "SET", "FREQ"))
        dp_re = float(mapdl.get("DPRE", "NODE", dp_node, "U", "Z"))
        tp_re = float(mapdl.get("TPRE", "NODE", tp_node, "U", "Z"))

        mapdl.set(1, sb, "", 1)  # Imaginary part (KIMG = 1)
        dp_im = float(mapdl.get("DPIM", "NODE", dp_node, "U", "Z"))
        tp_im = float(mapdl.get("TPIM", "NODE", tp_node, "U", "Z"))

        freqs.append(freq)
        dp_amp.append(math.hypot(dp_re, dp_im) * 1e6)
        dp_ph.append(math.degrees(math.atan2(dp_im, dp_re)))
        tp_amp.append(math.hypot(tp_re, tp_im) * 1e6)
        tp_ph.append(math.degrees(math.atan2(tp_im, tp_re)))

    return (
        np.array(freqs),
        np.array(dp_amp),
        np.array(dp_ph),
        np.array(tp_amp),
        np.array(tp_ph),
    )


def extract_band_peak(freqs, amps, f_center, half_width=350.0):
    mask = (freqs >= f_center - half_width) & (freqs <= f_center + half_width)
    sub_f, sub_a = freqs[mask], amps[mask]
    idx = int(np.argmax(sub_a))
    return float(sub_f[idx]), float(sub_a[idx])


mapdl = launch_mapdl(
    run_location=WORK_DIR,
    nproc=2,
    additional_switches="-smp -m 2048 -db 1024",
    start_timeout=90,
    override=True,
    cleanup_on_exit=True,
)

try:
    mapdl.resume("modelC_0p5mm", "db")
    mapdl.prep7()

    # Wipe all legacy loads/BCs cleanly
    mapdl.lsclear("ALL")
    mapdl.ddele("ALL", "ALL")
    mapdl.fdele("ALL", "ALL")
    mapdl.sfdele("ALL", "ALL")
    mapdl.sfadele("ALL", "ALL")
    mapdl.sfldele("ALL", "ALL")
    mapdl.sfedele("ALL", "ALL", "ALL")

    nodes = mapdl.mesh.nodes
    nnum = mapdl.mesh.nnum
    xmin, xmax = float(nodes[:, 0].min()), float(nodes[:, 0].max())
    ymin, ymax = float(nodes[:, 1].min()), float(nodes[:, 1].max())
    lx, ly = xmax - xmin, ymax - ymin
    tol_x, tol_y = lx * 1e-4, ly * 1e-4

    apply_ssss_bcs(mapdl, xmin, xmax, ymin, ymax, tol_x, tol_y)

    dp_node, dp_xyz, dp_err = find_nearest_node(nodes, nnum, xmin + DP_FRAC[0] * lx, ymin + DP_FRAC[1] * ly)
    tp_node, tp_xyz, tp_err = find_nearest_node(nodes, nnum, xmin + TP_FRAC[0] * lx, ymin + TP_FRAC[1] * ly)

    # Apply concentrated transverse harmonic force FZ = -500 N at driving-point node
    mapdl.f(dp_node, "FZ", -LOAD_N)

    # Define dual monitor node component
    mapdl.nsel("S", "NODE", "", dp_node)
    mapdl.nsel("A", "NODE", "", tp_node)
    mapdl.cm("MON_NODES", "NODE")
    mapdl.nsel("ALL")
    mapdl.finish()

    # ------------------------------------------------------------------
    # Step 1: Static Point-Load Benchmark Check
    # ------------------------------------------------------------------
    mapdl.slashsolu()
    mapdl.antype("STATIC")
    mapdl.solve()
    mapdl.finish()

    mapdl.post1()
    mapdl.set(1, 1)
    mapdl.nsel("S", "LOC", "X", xmin - tol_x, xmin + tol_x)
    mapdl.nsel("A", "LOC", "X", xmax - tol_x, xmax + tol_x)
    mapdl.nsel("A", "LOC", "Y", ymin - tol_y, ymin + tol_y)
    mapdl.nsel("A", "LOC", "Y", ymax - tol_y, ymax + tol_y)
    mapdl.fsum()
    fz_total = abs(float(mapdl.get("FZ_TOT", "FSUM", 0, "ITEM", "FZ")))
    mapdl.nsel("ALL")

    w_stat_dp = abs(float(mapdl.get("WSDP", "NODE", dp_node, "U", "Z"))) * 1e6
    w_stat_tp = abs(float(mapdl.get("WSTP", "NODE", tp_node, "U", "Z"))) * 1e6

    print("=== STATIC OFF-CENTRE POINT-LOAD VERIFICATION (0.5 mm Mesh) ===")
    print(f"Applied Point Load = {LOAD_N:.2f} N | |FSUM FZ| = {fz_total:.2f} N")
    print(f"  Driving Point (DP):  Node {dp_node} at ({dp_xyz[0]*1e3:.2f}, {dp_xyz[1]*1e3:.2f}) mm (snap {dp_err*1e3:.3f} mm) | w_stat = {w_stat_dp:.4f} um")
    print(f"  Transfer Point (TP): Node {tp_node} at ({tp_xyz[0]*1e3:.2f}, {tp_xyz[1]*1e3:.2f}) mm (snap {tp_err*1e3:.3f} mm) | w_stat = {w_stat_tp:.4f} um")
    if abs(fz_total - LOAD_N) > 0.5:
        raise RuntimeError(f"Point-load equilibrium mismatch! Expected {LOAD_N:.2f} N, got {fz_total:.2f} N.")

    # ------------------------------------------------------------------
    # Step 2: Modal Solve (20 modes) WITH point force active -> writes Load Vector 1
    # ------------------------------------------------------------------
    print(f"\n=== MODAL BASIS EXTRACTION ({N_MODES} modes) ===")
    mapdl.slashsolu()
    mapdl.antype("MODAL")
    mapdl.modopt("LANB", N_MODES, 1.0)
    mapdl.resvec("ON")
    mapdl.mxpand(N_MODES, "", "", "NO")
    mapdl.solve()
    mapdl.finish()

    mapdl.post1()
    modal_freqs = []
    for m in range(1, N_MODES + 1):
        fm = float(mapdl.get(f"FM{m}", "MODE", m, "FREQ"))
        modal_freqs.append(fm)
        if m <= 6:
            print(f"  Mode {m:2d}: f = {fm:9.2f} Hz")

    # Clear raw nodal force now that Load Vector 1 is stored in file.mode
    mapdl.prep7()
    mapdl.fdele("ALL", "ALL")
    mapdl.finish()

    f1_hz = modal_freqs[0]  # (1,1)
    f2_hz = modal_freqs[1]  # (1,2)/(2,1) degenerate pair
    f4_hz = modal_freqs[3]  # (2,2)
    f5_hz = modal_freqs[4]  # (1,3)-(3,1)
    f6_hz = modal_freqs[5]  # (1,3)+(3,1)

    # Exact-hit zoom bands (center frequency lands on an integer substep)
    sweep_bands = [
        (0.0, 18000.0, 180),               # Broad 100 Hz grid
        (f1_hz - 250.0, f1_hz + 250.0, 100),  # Mode 1: 5 Hz steps
        (f2_hz - 300.0, f2_hz + 300.0, 120),  # Modes 2/3: 5 Hz steps
        (f4_hz - 300.0, f4_hz + 300.0, 120),  # Mode 4: 5 Hz steps
        (f5_hz - 200.0, f5_hz + 200.0, 40),   # Mode 5: 10 Hz steps
        (f6_hz - 200.0, f6_hz + 200.0, 40),   # Mode 6: 10 Hz steps
    ]

    # ------------------------------------------------------------------
    # Step 3: MSUP Harmonic Sweeps for zeta = 1%, 2%, 5%
    # ------------------------------------------------------------------
    frf_data = {}
    summary_rows = []
    print("\n=== OFF-CENTRE HARMONIC FRF RESULTS (500 N Point Load at 25, 32 mm) ===")
    for zeta in DAMPING_RATIOS:
        f_list, dpa_list, dpp_list, tpa_list, tpp_list = [], [], [], [], []
        for f_lo, f_hi, n_sub in sweep_bands:
            fb, dpa, dpp, tpa, tpp = run_msup_sweep_dual(mapdl, zeta, f_lo, f_hi, n_sub, dp_node, tp_node)
            f_list.append(fb)
            dpa_list.append(dpa)
            dpp_list.append(dpp)
            tpa_list.append(tpa)
            tpp_list.append(tpp)

        f_all = np.concatenate(f_list)
        dpa_all = np.concatenate(dpa_list)
        dpp_all = np.concatenate(dpp_list)
        tpa_all = np.concatenate(tpa_list)
        tpp_all = np.concatenate(tpp_list)

        order = np.argsort(f_all)
        f_all, dpa_all, dpp_all, tpa_all, tpp_all = (
            f_all[order], dpa_all[order], dpp_all[order], tpa_all[order], tpp_all[order]
        )
        _, uniq_idx = np.unique(np.round(f_all, 3), return_index=True)
        f_all, dpa_all, dpp_all, tpa_all, tpp_all = (
            f_all[uniq_idx], dpa_all[uniq_idx], dpp_all[uniq_idx], tpa_all[uniq_idx], tpp_all[uniq_idx]
        )

        frf_data[zeta] = (f_all, dpa_all, dpp_all, tpa_all, tpp_all)

        dp_100 = float(dpa_all[0])
        tp_100 = float(tpa_all[0])
        tp_err_pct = (tp_100 - w_stat_tp) / w_stat_tp * 100.0
        dp_err_pct = (dp_100 - w_stat_dp) / w_stat_dp * 100.0

        p1_f, p1_dp = extract_band_peak(f_all, dpa_all, f1_hz)
        p2_f, p2_dp = extract_band_peak(f_all, dpa_all, f2_hz)
        p4_f, p4_dp = extract_band_peak(f_all, dpa_all, f4_hz)
        p5_f, p5_dp = extract_band_peak(f_all, dpa_all, f5_hz, half_width=250.0)
        p6_f, p6_dp = extract_band_peak(f_all, dpa_all, f6_hz, half_width=250.0)

        _, p1_tp = extract_band_peak(f_all, tpa_all, f1_hz)
        _, p2_tp = extract_band_peak(f_all, tpa_all, f2_hz)
        _, p4_tp = extract_band_peak(f_all, tpa_all, f4_hz)

        summary_rows.append((
            zeta, w_stat_dp, dp_100, dp_err_pct, w_stat_tp, tp_100, tp_err_pct,
            p1_f, p1_dp, p1_tp, p2_f, p2_dp, p2_tp, p4_f, p4_dp, p4_tp,
            p5_f, p5_dp, p6_f, p6_dp
        ))
        print(
            f"  zeta = {zeta*100:4.1f}% | TP(100Hz) = {tp_100:6.3f} um ({tp_err_pct:+.2f}% vs static) | "
            f"DP(100Hz) = {dp_100:6.3f} um ({dp_err_pct:+.2f}%)"
        )
        print(
            f"     DP Peaks -> M1({p1_f:.1f}Hz): {p1_dp:6.2f} um | M2/3({p2_f:.1f}Hz): {p2_dp:6.2f} um | "
            f"M4({p4_f:.1f}Hz): {p4_dp:5.2f} um | M5({p5_f:.1f}Hz): {p5_dp:5.2f} um | M6({p6_f:.1f}Hz): {p6_dp:5.2f} um"
        )
        if abs(tp_err_pct) > 3.0:
            raise RuntimeError(
                f"Transfer-point quasi-static mismatch ({tp_err_pct:+.2f}%)! Check modal load vector."
            )

    # ------------------------------------------------------------------
    # Step 4: Save CSVs
    # ------------------------------------------------------------------
    sum_csv = os.path.join(OUT_DIR, "modelC_0p5mm_harmonic_offcenter_summary.csv")
    with open(sum_csv, "w", encoding="utf-8") as f:
        f.write(
            "zeta,w_stat_DP_um,w_100Hz_DP_um,DP_100Hz_err_pct,w_stat_TP_um,w_100Hz_TP_um,TP_100Hz_err_pct,"
            "f_M1_Hz,DP_M1_um,TP_M1_um,f_M23_Hz,DP_M23_um,TP_M23_um,f_M4_Hz,DP_M4_um,TP_M4_um,"
            "f_M5_Hz,DP_M5_um,f_M6_Hz,DP_M6_um\n"
        )
        for r in summary_rows:
            f.write(",".join(f"{val:.4f}" for val in r) + "\n")

    frf_csv = os.path.join(OUT_DIR, "modelC_0p5mm_harmonic_offcenter_frf_curves.csv")
    with open(frf_csv, "w", encoding="utf-8") as f:
        f.write("zeta,freq_Hz,DP_amp_um,DP_phase_deg,TP_amp_um,TP_phase_deg\n")
        for zeta, (fa, dpa, dpp, tpa, tpp) in frf_data.items():
            for fv, da, dp, ta, tp in zip(fa, dpa, dpp, tpa, tpp):
                f.write(f"{zeta:.4f},{fv:.3f},{da:.6f},{dp:.3f},{ta:.6f},{tp:.3f}\n")

    # ------------------------------------------------------------------
    # Step 5: Publication 2-Panel Multi-Mode FRF Plot (DP & TP)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.2, 6.8), sharex=True)
    colors = {0.01: "#d62728", 0.02: "#1f77b4", 0.05: "#2ca02c"}

    for zeta in DAMPING_RATIOS:
        fa, dpa, _, tpa, _ = frf_data[zeta]
        ax1.semilogy(fa / 1000.0, dpa, color=colors[zeta], lw=1.6, label=rf"$\zeta = {zeta*100:.0f}\%$")
        ax2.semilogy(fa / 1000.0, tpa, color=colors[zeta], lw=1.6, label=rf"$\zeta = {zeta*100:.0f}\%$")

    mode_markers = [
        (f1_hz, "M1 (1,1)"),
        (f2_hz, "M2/3 (1,2)/(2,1)"),
        (f4_hz, "M4 (2,2)"),
        (f5_hz, "M5"),
        (f6_hz, "M6"),
    ]
    for ax in (ax1, ax2):
        for fm, lbl in mode_markers:
            ax.axvline(fm / 1000.0, color="gray", ls=":", lw=0.9, alpha=0.8)
        ax.grid(True, which="both", ls=":", alpha=0.45)

    # Annotate modes cleanly along the top of ax1
    y_top = ax1.get_ylim()[1]
    for fm, lbl in mode_markers:
        ax1.text(
            fm / 1000.0 + 0.12, y_top * 0.55, lbl,
            rotation=90, va="top", ha="left", fontsize=8.0, color="#333333"
        )

    ax1.axhline(w_stat_dp, color="k", ls="--", lw=0.9, label=rf"Static DP = {w_stat_dp:.2f} $\mu$m")
    ax1.set_ylabel(r"Driving-Point $|w|$ ($\mu$m)", fontsize=10)
    ax1.set_title(
        r"Model C (0.5 mm Mesh, SSSS) Multi-Mode Off-Centre Harmonic FRF ($F_0 = 500$ N at 25, 32 mm)",
        fontsize=10.5,
    )
    ax1.legend(loc="lower left", ncol=2, fontsize=8.5)

    ax2.axhline(w_stat_tp, color="k", ls="--", lw=0.9, label=rf"Static TP = {w_stat_tp:.2f} $\mu$m")
    ax2.set_xlabel("Excitation Frequency $f$ (kHz)", fontsize=10.5)
    ax2.set_ylabel(r"Transfer-Point $|w|$ ($\mu$m)", fontsize=10)
    ax2.set_xlim(0.0, 18.0)
    ax2.legend(loc="lower left", ncol=2, fontsize=8.5)

    plt.tight_layout()
    fig_path = os.path.join(FIG_DIR, "fig17_modelC_0p5mm_harmonic_offcenter_frf.png")
    plt.savefig(fig_path, dpi=300)
    plt.close(fig)

    print(f"\nSaved multi-mode FRF plot -> {fig_path}")
    print(f"Saved CSVs                -> {sum_csv} & {frf_csv}")

finally:
    mapdl.exit()