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
WORK_DIR = os.path.join(BASE_DIR, "ansys_temp", f"modelC_0p5_trans_{int(time.time())}")
OUT_DIR = os.path.join(BASE_DIR, "results", "ansys_transient_modelC_0p5mm")
FIG_DIR = os.path.join(BASE_DIR, "paper_figures")

os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

shutil.copy2(SRC_DB, os.path.join(WORK_DIR, "modelC_0p5mm.db"))

A_PLATE, B_PLATE, R_HOLE = 0.100, 0.100, 0.010
AREA_NET = A_PLATE * B_PLATE - math.pi * (R_HOLE ** 2)
LOAD_N = 500.0
P0_PA = LOAD_N / AREA_NET  # 51621.74 Pa -> exact 500.00 N sudden step pressure
DAMPING_RATIOS = [0.01, 0.02, 0.05]
N_MODES = 20

# Time window: 2.0 ms (~6.3 cycles of T1 = 0.3182 ms), uniform dt = 5.0 us (~T1/64)
T_END = 2.0e-3
N_STEPS = 400
DT = T_END / N_STEPS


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


def run_msup_step_transient(mapdl, zeta: float, mon_node: int, sign_dir: float):
    # ------------------------------------------------------------------
    # Load Step 1 (VM84 pattern): Always solved statically at t = 0.
    # DELTIM is valid ONLY in Load Step 1 and remains constant for the run.
    # ------------------------------------------------------------------
    mapdl.slashsolu()
    mapdl.antype("TRANS", "NEW")
    mapdl.trnopt("MSUP", N_MODES)
    mapdl.dmprat(zeta)
    mapdl.deltim(DT)
    mapdl.kbc(1)
    mapdl.outres("ERASE")
    mapdl.outres("NSOL", 1)
    mapdl.lvscale(0.0, 1)    # Zero load at t = 0 -> rest initial state w(0)=0, v(0)=0
    mapdl.solve()

    # ------------------------------------------------------------------
    # Load Step 2: First transient step (t = 0+ to T_END) under stepped 500 N load
    # ------------------------------------------------------------------
    mapdl.outres("NSOL", 1)  # Store every substep (400 points) to <jobname>.rdsp
    mapdl.time(T_END)
    mapdl.kbc(1)             # Instantaneous step to full 500 N at t = 0+
    mapdl.lvscale(1.0, 1)
    mapdl.solve()
    mapdl.finish()

    # Verify <jobname>.rdsp exists on disk before /POST26 readout
    jobname = mapdl.jobname
    rdsp_path = os.path.join(WORK_DIR, f"{jobname}.rdsp")
    if not os.path.exists(rdsp_path):
        raise FileNotFoundError(f"Expected MSUP results file not found: {rdsp_path}")

    # Direct APDL readout from <jobname>.rdsp (bypasses PyMAPDL mapdl.file() path bug)
    mapdl.post26()
    mapdl.run("RESET")
    mapdl.run(f"FILE,{jobname},rdsp")
    mapdl.run(f"NSOL,2,{mon_node},U,Z,UZ_MON")
    mapdl.run("STORE,MERGE")

    n_pts = int(mapdl.get("NPTS", "VARI", "", "NSETS"))
    if n_pts < 10:
        raise RuntimeError(f"POST26 returned too few time points from {jobname}.rdsp (n_pts={n_pts}).")

    mapdl.run("*DEL,T_ARR,,NOPR")
    mapdl.run("*DEL,U_ARR,,NOPR")
    mapdl.dim("T_ARR", "ARRAY", n_pts)
    mapdl.dim("U_ARR", "ARRAY", n_pts)
    mapdl.run("VGET,T_ARR(1),1")
    mapdl.run("VGET,U_ARR(1),2")

    t_sec = np.asarray(mapdl.parameters["T_ARR"], dtype=float).ravel()
    u_m = np.asarray(mapdl.parameters["U_ARR"], dtype=float).ravel()
    mapdl.run("RESET")
    mapdl.finish()

    if t_sec[0] > 1e-12:
        t_sec = np.insert(t_sec, 0, 0.0)
        u_m = np.insert(u_m, 0, 0.0)

    return t_sec * 1e3, sign_dir * u_m * 1e6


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
    mapdl.sfa("ALL", 1, "PRES", P0_PA)
    mapdl.sftran()
    mapdl.finish()

    # Step 1: Static verification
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
    sign_dir = 1.0 if uz_static[idx_max] >= 0.0 else -1.0
    w_static_um = float(abs(uz_static[idx_max]) * 1e6)

    print("=== STATIC BASELINE VERIFICATION (0.5 mm Mesh) ===")
    print(f"Applied Step Load = {LOAD_N:.2f} N | |FSUM FZ| = {fz_total:.2f} N | w_static = {w_static_um:.4f} um (Node {mon_node})")
    if abs(fz_total - LOAD_N) > 0.5:
        raise RuntimeError(f"Load mismatch: expected {LOAD_N:.2f} N, got {fz_total:.2f} N.")

    # Step 2: 20-mode LANB modal solve WITH pressure active (saves Load Vector 1)
    print(f"\n=== MODAL BASIS EXTRACTION ({N_MODES} modes) ===")
    mapdl.slashsolu()
    mapdl.antype("MODAL")
    mapdl.modopt("LANB", N_MODES, 1.0)
    mapdl.mxpand(N_MODES, "", "", "NO")
    mapdl.solve()
    mapdl.finish()

    mapdl.post1()
    f1_hz = float(mapdl.get("FM1", "MODE", 1, "FREQ"))
    print(f"  Mode 1: f1 = {f1_hz:.2f} Hz (T1 = {1e3/f1_hz:.4f} ms, expected first peak ~ {0.5e3/f1_hz:.4f} ms)")

    # Clear raw static pressures now that Load Vector 1 is stored in file.mode
    mapdl.prep7()
    mapdl.sfadele("ALL", "ALL")
    mapdl.sfedele("ALL", "ALL", "ALL")
    mapdl.sfdele("ALL", "ALL")
    mapdl.finish()

    # Step 3: MSUP Step-Load Transient Runs for zeta = 1%, 2%, 5%
    trans_data = {}
    summary_rows = []
    print("\n=== TRANSIENT STEP-LOAD FORCED VIBRATION (500 N Sudden Pressure, 0-2.0 ms) ===")
    for zeta in DAMPING_RATIOS:
        t_ms, w_um = run_msup_step_transient(mapdl, zeta, mon_node, sign_dir)
        trans_data[zeta] = (t_ms, w_um)

        pk_idx = int(np.argmax(w_um))
        t_pk_ms = float(t_ms[pk_idx])
        w_pk_um = float(w_um[pk_idx])
        dlf_ans = w_pk_um / w_static_um
        dlf_sdof = 1.0 + math.exp(-math.pi * zeta / math.sqrt(1.0 - zeta ** 2))
        t_pk_sdof = 0.5e3 / (f1_hz * math.sqrt(1.0 - zeta ** 2))
        late_mean = float(np.mean(w_um[t_ms >= 1.3636]))

        summary_rows.append((zeta, w_static_um, t_pk_ms, t_pk_sdof, w_pk_um, dlf_ans, dlf_sdof, late_mean))
        print(
            f"  zeta = {zeta*100:4.1f}% | pts = {len(t_ms)} (0..{t_ms[-1]:.2f} ms) | "
            f"w_peak = {w_pk_um:6.3f} um at t = {t_pk_ms:.4f} ms (SDOF: {t_pk_sdof:.4f} ms) | "
            f"DLF = {dlf_ans:.4f} (SDOF: {dlf_sdof:.4f}) | Late mean = {late_mean:.3f} um"
        )

    # Step 4: Save CSVs & Publication Transient Plot
    sum_csv = os.path.join(OUT_DIR, "modelC_0p5mm_transient_summary.csv")
    with open(sum_csv, "w", encoding="utf-8") as f:
        f.write("zeta,w_static_um,t_peak_ms,t_peak_sdof_ms,w_peak_um,DLF_ansys,DLF_sdof_ref,late_mean_um\n")
        for r in summary_rows:
            f.write(f"{r[0]:.4f},{r[1]:.4f},{r[2]:.5f},{r[3]:.5f},{r[4]:.4f},{r[5]:.4f},{r[6]:.4f},{r[7]:.4f}\n")

    hist_csv = os.path.join(OUT_DIR, "modelC_0p5mm_transient_history.csv")
    with open(hist_csv, "w", encoding="utf-8") as f:
        f.write("zeta,time_ms,w_um,DLF_inst\n")
        for zeta, (tm, wm) in trans_data.items():
            for tv, wv in zip(tm, wm):
                f.write(f"{zeta:.4f},{tv:.6f},{wv:.6f},{wv/w_static_um:.6f}\n")

    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    colors = {0.01: "#d62728", 0.02: "#1f77b4", 0.05: "#2ca02c"}
    for zeta in DAMPING_RATIOS:
        tm, wm = trans_data[zeta]
        pk = float(np.max(wm))
        ax.plot(
            tm, wm, color=colors[zeta], lw=1.7,
            label=rf"$\zeta = {zeta*100:.0f}\%$ (peak ${pk:.2f}\,\mu$m, $\mathrm{{DLF}} = {pk/w_static_um:.2f}$)"
        )

    ax.axhline(w_static_um, color="k", ls="--", lw=1.1, label=rf"Static equilibrium $w_{{\max}} = {w_static_um:.2f}\,\mu$m")
    ax.set_xlabel("Time $t$ (ms)", fontsize=10.5)
    ax.set_ylabel(r"Hole-Rim Deflection $w(t)$ ($\mu$m)", fontsize=10.5)
    ax.set_title(
        r"Model C (0.5 mm Mesh, SSSS) Transient Step-Load Forced Vibration ($F_0 = 500$ N Sudden Pressure)",
        fontsize=10.5,
    )
    ax.set_xlim(0.0, T_END * 1e3)
    ax.set_ylim(0.0, 31.0)
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=8.8)
    plt.tight_layout()

    trans_png = os.path.join(FIG_DIR, "fig16_modelC_0p5mm_transient_step.png")
    plt.savefig(trans_png, dpi=300)
    plt.close(fig)
    print(f"\nSaved transient plot -> {trans_png}")
    print(f"Saved CSVs           -> {sum_csv} & {hist_csv}")

finally:
    mapdl.exit()