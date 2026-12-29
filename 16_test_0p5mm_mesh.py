import os
import config as _cfg
import time
import math
import numpy as np
from ansys.mapdl.core import launch_mapdl

ANSYS_TEMP = os.path.join(str(_cfg.WORK_DIR), f"m0p5_{int(time.time())}")
os.makedirs(ANSYS_TEMP, exist_ok=True)

E_AL, NU_AL, RHO_AL = 70e9, 0.30, 2707.0
E_WAX, NU_WAX, RHO_WAX = 500e6, 0.40, 940.0
A, B, H = 0.100, 0.100, 0.005   # 100 x 100 x 5 mm
R_HOLE = 0.010                   # D = 20 mm
ELEM_SIZE_M = 0.0005             # 0.5 mm target element size
LOAD_N = 500.0


def run_0p5mm_test():
    print("Launching ANSYS (-smp -m 2048 -db 1024) for 0.5 mm mesh test...")
    mapdl = launch_mapdl(
        run_location=ANSYS_TEMP,
        nproc=2,
        additional_switches="-smp -m 2048 -db 1024",
        start_timeout=90,
        override=True,
        cleanup_on_exit=True,
    )
    t0 = time.perf_counter()
    try:
        mapdl.clear()
        mapdl.prep7()
        mapdl.et(1, "SHELL281")

        t1, t2, t3, t4 = -0.0025, -0.0015, 0.0015, 0.0025
        z_bounds = (
            list(np.linspace(t1, t2, 11)[:-1])
            + list(np.linspace(t2, t3, 3)[:-1])
            + list(np.linspace(t3, t4, 11))
        )
        mapdl.sectype(1, "SHELL", "", "MODEL_B1_GRADED")
        for idx in range(len(z_bounds) - 1):
            zb, zt = z_bounds[idx], z_bounds[idx + 1]
            thick, z_mid = zt - zb, 0.5 * (zb + zt)
            if z_mid < t2:
                v = ((z_mid - t1) / (t2 - t1)) ** 2.0
            elif z_mid <= t3:
                v = 1.0
            else:
                v = ((t4 - z_mid) / (t4 - t3)) ** 2.0
            mapdl.mp("EX", idx + 1, E_AL + (E_WAX - E_AL) * v)
            mapdl.mp("PRXY", idx + 1, NU_AL + (NU_WAX - NU_AL) * v)
            mapdl.mp("DENS", idx + 1, RHO_AL + (RHO_WAX - RHO_AL) * v)
            mapdl.secdata(thick, idx + 1, 0.0, 3)
        mapdl.secoffset("MID")

        mapdl.rectng(0.0, A, 0.0, B)
        mapdl.cyl4(A / 2.0, B / 2.0, R_HOLE)
        mapdl.asba(1, 2)

        hole_rim_elems = max(16, int(round((2.0 * math.pi * R_HOLE) / ELEM_SIZE_M)))
        per_arc = max(4, hole_rim_elems // 4)
        mapdl.lsel("S", "LOC", "X", A / 2.0 - R_HOLE - 1e-4, A / 2.0 + R_HOLE + 1e-4)
        mapdl.lsel("R", "LOC", "Y", B / 2.0 - R_HOLE - 1e-4, B / 2.0 + R_HOLE + 1e-4)
        mapdl.lesize("ALL", "", "", per_arc)
        mapdl.lsel("ALL")

        mapdl.esize(ELEM_SIZE_M)
        mapdl.mshape(0, "2D")
        mapdl.mshkey(0)
        mapdl.amesh("ALL")

        # SSSS boundary conditions
        for axis, coord in [("X", 0.0), ("X", A)]:
            mapdl.nsel("S", "LOC", axis, coord - 1e-6, coord + 1e-6)
            mapdl.d("ALL", "UY", 0.0); mapdl.d("ALL", "UZ", 0.0); mapdl.d("ALL", "ROTX", 0.0)
        for axis, coord in [("Y", 0.0), ("Y", B)]:
            mapdl.nsel("S", "LOC", axis, coord - 1e-6, coord + 1e-6)
            mapdl.d("ALL", "UX", 0.0); mapdl.d("ALL", "UZ", 0.0); mapdl.d("ALL", "ROTY", 0.0)
        mapdl.nsel("ALL")

        n_elem = int(mapdl.get("ne", "ELEM", 0, "COUNT"))
        n_node = int(mapdl.get("nn", "NODE", 0, "COUNT"))
        mapdl.finish()

        # Modal
        mapdl.slashsolu()
        mapdl.antype("MODAL")
        mapdl.modopt("LANB", 4, 1.0)
        mapdl.mxpand(4)
        mapdl.solve()
        mapdl.finish()

        mapdl.post1()
        f1 = mapdl.get("f1", "MODE", 1, "FREQ")
        mapdl.finish()

        # Static (500 N)
        net_area = (A * B) - math.pi * (R_HOLE ** 2)
        mapdl.slashsolu()
        mapdl.antype("STATIC")
        mapdl.sfa("ALL", "", "PRES", LOAD_N / net_area)
        mapdl.solve()
        mapdl.finish()

        mapdl.post1()
        mapdl.set(1, 1)
        mapdl.nsort("U", "Z", 0, 1)
        w_max_mm = abs(mapdl.get("wmax", "SORT", "", "MAX")) * 1000.0

        mapdl.shell("TOP")
        mapdl.nsort("S", "EQV")
        s_top = mapdl.get("stop", "SORT", "", "MAX") / 1e6
        mapdl.shell("BOT")
        mapdl.nsort("S", "EQV")
        s_bot = mapdl.get("sbot", "SORT", "", "MAX") / 1e6
        stress_mpa = max(s_top, s_bot)

        dt = time.perf_counter() - t0
        print("\n=== 0.5 mm SINGLE-PLATE TEST RESULT ===")
        print(f"Elements     : {n_elem:,} | Nodes: {n_node:,}")
        print(f"f1_Hz        : {f1:.2f}")
        print(f"w_max_mm     : {w_max_mm:.5f}")
        print(f"Stress_MPa   : {stress_mpa:.3f}")
        print(f"Single-run s : {dt:.2f} s  (~{dt * 360 / 60:.1f} min est. for 360 runs)")
    finally:
        mapdl.exit()


if __name__ == "__main__":
    run_0p5mm_test()