import os
import config as _cfg
import glob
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
WORK_DIR = os.path.join(BASE_DIR, "ansys_temp", f"modelC_0p5_harm_{int(time.time())}")
OUT_DIR = os.path.join(BASE_DIR, "results", "ansys_harmonic_modelC_0p5mm")
FIG_DIR = os.path.join(BASE_DIR, "paper_figures")

os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

shutil.copy2(SRC_DB, os.path.join(WORK_DIR, "modelC_0p5mm.db"))

# Exact net perforated plate area for 100 x 100 mm plate with D = 20 mm circular cut-out
A_PLATE, B_PLATE, R_HOLE = 0.100, 0.100, 0.010
AREA_NET = A_PLATE * B_PLATE - math.pi * (R_HOLE ** 2)
LOAD_N = 500.0
P0_PA = LOAD_N / AREA_NET  # 51621.74 Pa -> exact 500.00 N total harmonic force amplitude
DAMPING_RATIOS = [0.01, 0.02, 0.05]
N_MODES = 20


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


def run_msup_sweep(mapdl, zeta: float, f_start: float, f_end: float, n_sub: int, mon_node: int):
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
    mapdl.kbc(1)  # Stepped constant amplitude across frequency range
    mapdl.solve()
    mapdl.finish()

    # 2. Expansion pass restricted ONLY to monitor node component
    mapdl.slashsolu()
    mapdl.expass("ON")
    mapdl.outres("ERASE")
    mapdl.outres("ALL", "NONE")
    mapdl.outres("NSOL", "ALL", "MON_NODES")
    mapdl.numexp("ALL", "", "", "NO")
    mapdl.solve()
    mapdl.finish()

    # 3. Extract frequency, amplitude, and phase at mon_node
    mapdl.post1()
    freqs, amps_um, phases_deg = [], [], []
    for sb in range(1, n_sub + 1):
        mapdl.set(1, sb, "", 0)  # Real part (KIMG = 0)
        freq = float(mapdl.get("FRQ", "ACTIVE", 0, "SET", "FREQ"))
        u_re = float(mapdl.get("URE", "NODE", mon_node, "U", "Z"))
        mapdl.set(1, sb, "", 1)  # Imaginary part (KIMG = 1)
        u_im = float(mapdl.get("UIM", "NODE", mon_node, "U", "Z"))
        amp_um = math.hypot(u_re, u_im) * 1e6
        phase = math.degrees(math.atan2(u_im, u_re))
        freqs.append(freq)
        amps_um.append(amp_um)
        phases_deg.append(phase)

    return np.array(freqs), np.array(amps_um), np.array(phases_deg)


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
    tol_x = (xmax - xmin) * 1e-4
    tol_y = (ymax - ymin) * 1e-4

    apply_ssss_bcs(mapdl, xmin, xmax, ymin, ymax, tol_x, tol_y)

    # Apply uniform transverse pressure P0_PA -> 500.00 N total
    mapdl.sfa("ALL", 1, "PRES", P0_PA)
    mapdl.sftran()
    mapdl.finish()

    # ------------------------------------------------------------------
    # Step 1: Static Benchmark Check (|FZ| = 500.00 N, w_max ~ 14.11 um)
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

    uz_static = mapdl.post_processing.nodal_displacement("Z")
    idx_max = int(np.argmax(np.abs(uz_static)))
    mon_node = int(nnum[idx_max])
    w_static_um = float(np.abs(uz_static[idx_max]) * 1e6)
    mon_xyz = nodes[idx_max]

    print("=== STATIC BASELINE VERIFICATION (0.5 mm Mesh) ===")
    print(f"Applied Load = {LOAD_N:.2f} N | |FSUM FZ| = {fz_total:.2f} N")
    print(
        f"Static w_max = {w_static_um:.4f} um (Report Table 2: 14.11 um) "
        f"at Node {mon_node} ({mon_xyz[0]*1e3:.2f}, {mon_xyz[1]*1e3:.2f}) mm"
    )
    if abs(fz_total - LOAD_N) > 0.5:
        raise RuntimeError(f"Pressure load mismatch! Expected {LOAD_N:.2f} N, got {fz_total:.2f} N.")

    # Save monitor node component
    mapdl.prep7()
    mapdl.nsel("S", "NODE", "", mon_node)
    mapdl.cm("MON_NODES", "NODE")
    mapdl.nsel("ALL")
    mapdl.finish()

    # ------------------------------------------------------------------
    # Step 2: Modal Solve (20 modes) WITH load active -> writes Load Vector 1 to file.mode
    # ------------------------------------------------------------------
    print(f"\n=== MODAL BASIS EXTRACTION ({N_MODES} modes on 0.5 mm mesh) ===")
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
        if m <= 10 or m == N_MODES:
            print(f"  Mode {m:2d}: f = {fm:9.2f} Hz")

    # Clear raw static surface loads ONCE now that Load Vector 1 is stored in file.mode
    mapdl.prep7()
    mapdl.sfadele("ALL", "ALL")
    mapdl.sfedele("ALL", "ALL", "ALL")
    mapdl.sfdele("ALL", "ALL")
    mapdl.finish()

    f1_hz = modal_freqs[0]
    f6_hz = modal_freqs[5]  # Second symmetric peak (1,3)+(3,1) (~16037 Hz)

    # ------------------------------------------------------------------
    # Step 3: MSUP Harmonic Sweeps for zeta = 1%, 2%, 5%
    # ------------------------------------------------------------------
    frf_data = {}
    summary_rows = []
    print("\n=== HARMONIC FORCED VIBRATION RESULTS (Uniform 500 N Pressure, 0-18 kHz) ===")
    for zeta in DAMPING_RATIOS:
        # Broad sweep (100 to 18,000 Hz, 100 Hz steps)
        f_b, a_b, p_b = run_msup_sweep(mapdl, zeta, 0.0, 18000.0, 180, mon_node)
        # Fine zoom around Mode 1 (5 Hz steps -> substep 60 hits f1_hz exactly)
        f_z1, a_z1, p_z1 = run_msup_sweep(mapdl, zeta, f1_hz - 300.0, f1_hz + 300.0, 120, mon_node)
        # Fine zoom around Mode 6 (10 Hz steps -> substep 30 hits f6_hz exactly)
        f_z5, a_z5, p_z5 = run_msup_sweep(mapdl, zeta, f6_hz - 300.0, f6_hz + 300.0, 120, mon_node)

        f_all = np.concatenate([f_b, f_z1, f_z5])
        a_all = np.concatenate([a_b, a_z1, a_z5])
        p_all = np.concatenate([p_b, p_z1, p_z5])
        order = np.argsort(f_all)
        f_all, a_all, p_all = f_all[order], a_all[order], p_all[order]

        _, uniq_idx = np.unique(np.round(f_all, 3), return_index=True)
        f_all, a_all, p_all = f_all[uniq_idx], a_all[uniq_idx], p_all[uniq_idx]

        frf_data[zeta] = (f_all, a_all, p_all)

        w_low_um = float(a_all[0])
        low_err_pct = (w_low_um - w_static_um) / w_static_um * 100.0
        pk_idx = int(np.argmax(a_all))
        f_pk = float(f_all[pk_idx])
        w_pk_um = float(a_all[pk_idx])
        daf_pk = w_pk_um / w_static_um
        daf_sdof = 1.0 / (2.0 * zeta * math.sqrt(1.0 - zeta ** 2))

        # Also check Mode 6 peak (f > 10 kHz)
        hi_mask = f_all > 10000.0
        f_hi_pk = float(f_all[hi_mask][np.argmax(a_all[hi_mask])])
        w_hi_pk = float(np.max(a_all[hi_mask]))

        summary_rows.append((zeta, w_static_um, w_low_um, low_err_pct, f_pk, w_pk_um, daf_pk, daf_sdof, f_hi_pk, w_hi_pk))
        print(
            f"  zeta = {zeta*100:4.1f}% | w({f_all[0]:.0f} Hz) = {w_low_um:6.3f} um ({low_err_pct:+.2f}% vs static) | "
            f"Peak 1: {f_pk:7.2f} Hz -> {w_pk_um:7.2f} um (DAF = {daf_pk:5.2f}, SDOF: {daf_sdof:5.2f}) | "
            f"Peak 2: {f_hi_pk:8.2f} Hz -> {w_hi_pk:5.2f} um"
        )
        if abs(low_err_pct) > 2.5:
            raise RuntimeError(
                f"Quasi-static asymptote mismatch ({low_err_pct:+.2f}%)! Check LVSCALE/load deletion."
            )

    # ------------------------------------------------------------------
    # Step 4: Full-Mesh 3D Resonance Deflection Contour at f = f1 (zeta = 2%)
    # ------------------------------------------------------------------
    mapdl.slashsolu()
    mapdl.antype("HARMIC", "NEW")
    mapdl.hropt("MSUP", 0)
    mapdl.resvec("ON")
    mapdl.hrout("ON")
    mapdl.outres("ERASE")
    mapdl.outres("ALL", "ALL")
    mapdl.lvscale(1.0, 1)
    mapdl.dmprat(0.02)
    mapdl.harfrq(f1_hz - 0.5, f1_hz)
    mapdl.nsubst(1)
    mapdl.kbc(1)
    mapdl.solve()
    mapdl.finish()

    mapdl.slashsolu()
    mapdl.expass("ON")
    mapdl.outres("ERASE")
    mapdl.outres("ALL", "NONE")
    mapdl.outres("NSOL", "ALL")
    mapdl.numexp("ALL", "", "", "NO")
    mapdl.solve()
    mapdl.finish()

    mapdl.post1()
    for old_png in glob.glob(os.path.join(WORK_DIR, "*.png")):
        os.remove(old_png)
    # At resonance (90 deg phase lag), imaginary component carries peak amplitude shape
    mapdl.set(1, 1, "", 1)
    mapdl.run("/SHOW,PNG,,0")
    mapdl.run("/GFILE,1200")
    mapdl.run("/RGB,INDEX,100,100,100,0")
    mapdl.run("/RGB,INDEX,80,80,80,13")
    mapdl.run("/RGB,INDEX,60,60,60,14")
    mapdl.run("/RGB,INDEX,0,0,0,15")
    mapdl.run("/EDGE,1,0")
    mapdl.run("/VIEW,1,1,1,1")
    mapdl.run("/VUP,1,Z")
    mapdl.run("/DSCALE,1,AUTO")
    mapdl.run("PLNSOL,U,Z,0,1.0")
    mapdl.run("/SHOW,CLOSE")

    pngs = sorted(glob.glob(os.path.join(WORK_DIR, "*.png")))
    if pngs:
        dst_3d = os.path.join(FIG_DIR, "fig15b_modelC_0p5mm_resonance_mode1.png")
        shutil.copy2(pngs[0], dst_3d)
        print(f"\nSaved 3D resonance contour -> {dst_3d}")

    # ------------------------------------------------------------------
    # Step 5: Save CSVs & Publication FRF Plot
    # ------------------------------------------------------------------
    sum_csv = os.path.join(OUT_DIR, "modelC_0p5mm_harmonic_summary.csv")
    with open(sum_csv, "w", encoding="utf-8") as f:
        f.write("zeta,w_static_um,w_100Hz_um,lowfreq_err_pct,f_peak1_Hz,w_peak1_um,DAF_ansys,DAF_sdof_ref,f_peak2_Hz,w_peak2_um\n")
        for row in summary_rows:
            f.write(
                f"{row[0]:.4f},{row[1]:.4f},{row[2]:.4f},{row[3]:.4f},"
                f"{row[4]:.2f},{row[5]:.4f},{row[6]:.4f},{row[7]:.4f},{row[8]:.2f},{row[9]:.4f}\n"
            )

    frf_csv = os.path.join(OUT_DIR, "modelC_0p5mm_harmonic_frf_curves.csv")
    with open(frf_csv, "w", encoding="utf-8") as f:
        f.write("zeta,freq_Hz,amp_um,phase_deg,DAF\n")
        for zeta, (fa, aa, pa) in frf_data.items():
            for fv, av, pv in zip(fa, aa, pa):
                f.write(f"{zeta:.4f},{fv:.3f},{av:.6f},{pv:.3f},{av/w_static_um:.6f}\n")

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(7.6, 6.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]}
    )
    colors = {0.01: "#d62728", 0.02: "#1f77b4", 0.05: "#2ca02c"}
    for zeta in DAMPING_RATIOS:
        fa, aa, pa = frf_data[zeta]
        ax1.semilogy(fa / 1000.0, aa, label=rf"$\zeta = {zeta*100:.0f}\%$", color=colors[zeta], lw=1.8)
        ax2.plot(fa / 1000.0, pa, color=colors[zeta], lw=1.4)

    ax1.axhline(w_static_um, color="k", ls="--", lw=1.0, label=rf"Static $w_{{\max}} = {w_static_um:.2f}\,\mu$m")
    ax1.axvline(f1_hz / 1000.0, color="gray", ls=":", lw=1.0)
    ax1.axvline(f6_hz / 1000.0, color="gray", ls=":", lw=1.0)
    ax1.set_ylabel(r"Peak Deflection Amplitude $|w|$ ($\mu$m)", fontsize=10)
    ax1.set_title(
        r"Model C (0.5 mm Mesh, SSSS) Harmonic Forced Vibration FRF ($F_0 = 500$ N Uniform Pressure)",
        fontsize=10.5,
    )
    ax1.grid(True, which="both", ls=":", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=9)

    ax2.axvline(f1_hz / 1000.0, color="gray", ls=":", lw=1.0)
    ax2.axvline(f6_hz / 1000.0, color="gray", ls=":", lw=1.0)
    ax2.set_xlabel("Excitation Frequency $f$ (kHz)", fontsize=10)
    ax2.set_ylabel("Phase (deg)", fontsize=10)
    ax2.set_yticks([-180, -90, 0, 90, 180])
    ax2.grid(True, ls=":", alpha=0.5)

    plt.tight_layout()
    frf_png = os.path.join(FIG_DIR, "fig15_modelC_0p5mm_harmonic_frf.png")
    plt.savefig(frf_png, dpi=300)
    plt.close(fig)
    print(f"Saved FRF plot -> {frf_png}")
    print(f"Saved CSVs     -> {sum_csv} & {frf_csv}")

finally:
    mapdl.exit()