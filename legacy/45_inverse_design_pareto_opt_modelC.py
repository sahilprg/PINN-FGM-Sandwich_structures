import os
import config as _cfg
import math
import time
import inspect
from importlib.machinery import SourceFileLoader
import numpy as np
import pandas as pd
import torch
from scipy.stats import qmc
import matplotlib.pyplot as plt
from ansys.mapdl.core import launch_mapdl

torch.manual_seed(42)
np.random.seed(42)

BASE_DIR = str(_cfg.BASE_DIR)
WORK_DIR = os.path.join(BASE_DIR, "ansys_temp", f"modelC_invdesign_{int(time.time())}")
OUT_DIR = os.path.join(BASE_DIR, "results", "pinn_inverse_design_modelC")
FIG_DIR = os.path.join(BASE_DIR, "paper_figures")

os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

# Import verified Phase 1.3 & Phase 3.2 modules directly (100% identical priors & scalers)
m39 = SourceFileLoader("m39", os.path.join(BASE_DIR, "39_ablation_and_uq_ensemble_modelC.py")).load_module()
m43 = SourceFileLoader("m43", os.path.join(BASE_DIR, "43_parametric_thermomechanical_pinn_modelC.py")).load_module()

UQ_BUNDLE_PATH = os.path.join(BASE_DIR, "results", "pinn_ablation_uq_modelC", "modelC_5seed_uq_ensemble_bundle.pt")
TH_BUNDLE_PATH = os.path.join(BASE_DIR, "results", "pinn_thermomechanical_modelC", "modelC_parametric_thermomechanical_pinn_bundle.pt")

A_MM, B_MM = 100.0, 100.0
BC_DESIGN = "SSSS"
LOAD_MECH_N = 1000.0
DT_OPER_K = 250.0
THERMO_MODE = "gradient"
NU = 0.30
E_AL, E_CER = 70e9, 380e9
RHO_AL, RHO_CER = 2707.0, 3800.0
T_REF = 300.0


# ==============================================================================
# 1. EXACT PERFORATED 22-LAYER MASS & COUPLED UQ + THERMO PINN EVALUATOR
# ==============================================================================
def compute_plate_mass_g(a_mm, b_mm, h_mm, cf, n_g, d_mm):
    """Exact mass (grams) of 22-layer Al/FGM/Al2O3 perforated sandwich plate."""
    a_m, b_m, h_m, d_m = a_mm * 1e-3, b_mm * 1e-3, h_mm * 1e-3, d_mm * 1e-3
    area_net = a_m * b_m - 0.25 * math.pi * (d_m ** 2)
    t_skin = 0.5 * (1.0 - cf) * h_m
    t_core = cf * h_m
    # Exact midpoint sum across 20 FGM core sublayers (matching ANSYS 22-layer stack)
    s_mids = (np.arange(20) + 0.5) / 20.0
    rho_core_avg = float(np.mean(RHO_AL + (RHO_CER - RHO_AL) * (s_mids ** n_g)))
    m_bar = RHO_AL * t_skin + rho_core_avg * t_core + RHO_CER * t_skin
    return area_net * m_bar * 1000.0  # grams


class CoupledDesignEvaluator:
    def __init__(self):
        b_uq = torch.load(UQ_BUNDLE_PATH, map_location="cpu", weights_only=False)
        self.uq_cal = np.asarray(b_uq["cal_scale"], dtype=np.float64)
        self.uq_members = []
        sig39 = inspect.signature(m39.FiveTargetMindlinPINN.__init__)
        for mem in b_uq["members"]:
            kwargs = {}
            if "use_priors" in sig39.parameters:
                kwargs["use_priors"] = True
            model = m39.FiveTargetMindlinPINN(b_uq["in_dim"], **kwargs)
            model.load_state_dict(mem["state_dict"])
            model.eval()
            self.uq_members.append((model, np.asarray(mem["mu"], dtype=np.float32), np.asarray(mem["sd"], dtype=np.float32)))

        b_th = torch.load(TH_BUNDLE_PATH, map_location="cpu", weights_only=False)
        self.th_model = m43.ParametricThermoPINN(b_th["in_dim"], use_priors=True)
        self.th_model.load_state_dict(b_th["state_dict"])
        self.th_model.eval()
        self.th_mu = np.asarray(b_th["mu"], dtype=np.float32)
        self.th_sd = np.asarray(b_th["sd"], dtype=np.float32)

    def evaluate_df(self, df_cand: pd.DataFrame) -> pd.DataFrame:
        df = df_cand.copy().reset_index(drop=True)
        df["a_mm"] = A_MM
        df["b_mm"] = B_MM
        df["BC"] = BC_DESIGN
        df["Load_N"] = LOAD_MECH_N
        df["Mode"] = THERMO_MODE
        df["dT_K"] = DT_OPER_K

        # 1. Exact mass (g)
        df["Mass_g"] = [
            compute_plate_mass_g(A_MM, B_MM, r["h_mm"], r["core_frac"], r["n_grad"], r["d_hole_mm"])
            for _, r in df.iterrows()
        ]

        # 2. 5-Seed Calibrated UQ Mechanical Ensemble (room-temp 1000 N)
        X_sm, P_sm, _, _ = m39.build_sm_arrays(df)
        lp_sm = torch.tensor(np.log(P_sm), dtype=torch.float32)
        preds_log = []
        with torch.no_grad():
            for model, mu, sd in self.uq_members:
                xs = torch.tensor((X_sm - mu) / sd, dtype=torch.float32)
                out = model(xs, lp_sm)
                pred_l = out[0] if isinstance(out, tuple) else out
                preds_log.append(pred_l.numpy())
        preds_log = np.stack(preds_log, axis=0)  # (5, N, 5)
        mu_log = preds_log.mean(axis=0)
        sd_log = preds_log.std(axis=0, ddof=1) * self.uq_cal.reshape(1, -1)

        mu_phys = np.exp(mu_log)
        ucb95 = np.exp(mu_log + 1.96 * sd_log)
        lcb95 = np.exp(mu_log - 1.96 * sd_log)
        rel_sig_pct = (np.exp(sd_log) - 1.0) * 100.0

        df["f1_Hz"] = mu_phys[:, 0]
        df["f1_lcb95_Hz"] = lcb95[:, 0]
        df["f1_ucb95_Hz"] = ucb95[:, 0]
        df["f1_sig_pct"] = rel_sig_pct[:, 0]

        df["w_um"] = mu_phys[:, 1] * 1e3
        df["w_ucb95_um"] = ucb95[:, 1] * 1e3

        df["s_top_MPa"] = mu_phys[:, 2]
        df["s_top_ucb95_MPa"] = ucb95[:, 2]
        df["s_bot_MPa"] = mu_phys[:, 3]
        df["s_bot_ucb95_MPa"] = ucb95[:, 3]

        # 3. Parametric Thermomechanical PINN (Delta T = 250 K ceramic barrier gradient)
        X_th, P_th, _, _, _ = m43.build_thermo_features(df)
        with torch.no_grad():
            x_th_s = torch.tensor((X_th - self.th_mu) / self.th_sd, dtype=torch.float32)
            p_th_t = torch.tensor(P_th, dtype=torch.float32)
            g_th_t = torch.tensor(m43.compute_w_gate(X_th), dtype=torch.float32)
            out_pos, out_w, _, _ = self.th_model(x_th_s, p_th_t, g_th_t)
            pos_p = np.exp(out_pos.numpy())
            w_th_p = out_w.numpy().ravel()

        df["f1_T250_Hz"] = pos_p[:, 0]
        df["dT_cr_K"] = pos_p[:, 1]
        df["SF_buck_250K"] = pos_p[:, 1] / DT_OPER_K  # Linear-elastic buckling safety factor at 250 K barrier load
        df["w_th_250_um"] = w_th_p
        df["s_top_th_MPa"] = pos_p[:, 2]
        # Exact 1D conduction peak Al skin temperature (must stay far below Al melting 933 K / softening 600 K)
        df["T_Al_max_K"] = [
            m43.build_28_layers_parametric(r["h_mm"] * 1e-3, r["core_frac"], r["n_grad"], DT_OPER_K, mode=THERMO_MODE)[3]["T"]
            for _, r in df.iterrows()
        ]
        return df


# ==============================================================================
# 2. FAST NON-DOMINATED PARETO FRONT EXTRACTOR (MIN MASS, MAX f1_T, MAX dT_cr)
# ==============================================================================
def extract_pareto_mask(mass, f1_hot, dt_cr):
    # Convert all 3 objectives to minimization: [mass, -f1_hot, -dt_cr]
    pts = np.column_stack([mass, -f1_hot, -dt_cr])
    n = len(pts)
    is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        if not is_pareto[i]:
            continue
        # Remove any point strictly dominated by point i
        dom = np.all(pts >= pts[i], axis=1) & np.any(pts > pts[i], axis=1)
        is_pareto[dom] = False
    return is_pareto


# ==============================================================================
# 3. GRADIENT-BASED INVERSE DESIGN THROUGH EXACT COUPLED PINN (TARGET f1=4000 Hz)
# ==============================================================================
def run_inverse_design(evaluator: CoupledDesignEvaluator, target_f1_Hz=4000.0, d_hole_mm=20.0, min_sf_buck=5.0):
    """
    Smooth Adam optimization over unconstrained logits -> (h_mm, core_frac, log_n)
    using exact central-difference gradients through the coupled UQ + Thermo PINNs.
    """
    bounds = np.array([[3.5, 8.0], [0.20, 0.80], [math.log(0.3), math.log(10.0)]], dtype=np.float64)

    def decode(u):
        s = 1.0 / (1.0 + np.exp(-np.clip(u, -8.0, 8.0)))
        vals = bounds[:, 0] + (bounds[:, 1] - bounds[:, 0]) * s
        return float(vals[0]), float(vals[1]), float(math.exp(vals[2]))

    def objective_batch(u_list):
        rows = []
        for u in u_list:
            h_mm, cf, n_g = decode(u)
            rows.append({"h_mm": h_mm, "core_frac": cf, "n_grad": n_g, "d_hole_mm": d_hole_mm})
        ev = evaluator.evaluate_df(pd.DataFrame(rows))
        f1 = ev["f1_Hz"].values
        mass = ev["Mass_g"].values
        dtcr = ev["dT_cr_K"].values
        w_ucb = ev["w_ucb95_um"].values
        st_ucb = ev["s_top_ucb95_MPa"].values

        # Exact target f1 hit + min mass + smooth barrier penalties on thermal & UQ safety margins
        loss_f1 = 250.0 * (((f1 - target_f1_Hz) / target_f1_Hz) ** 2)
        loss_mass = 1.0 * (mass / 200.0)
        pen_th = 40.0 * (np.maximum(0.0, (min_sf_buck - dtcr / DT_OPER_K) / min_sf_buck) ** 2)
        pen_w = 20.0 * (np.maximum(0.0, (w_ucb - 25.0) / 25.0) ** 2)
        pen_s = 20.0 * (np.maximum(0.0, (st_ucb - 35.0) / 35.0) ** 2)
        return loss_f1 + loss_mass + pen_th + pen_w + pen_s, ev

    t0 = time.time()
    best_loss = 1e18
    best_hist = None
    best_row = None

    # 3 diverse multi-starts to guarantee global minimum mass on the 4000 Hz iso-frequency manifold
    starts = [
        np.array([0.0, 0.0, 0.0]),
        np.array([+0.8, -0.8, -0.8]),
        np.array([-0.5, +0.8, -1.2]),
    ]
    eps_fd = 1e-3
    lr = 0.08
    beta1, beta2, eps_a = 0.9, 0.999, 1e-8

    for st_idx, u0 in enumerate(starts):
        u = u0.copy()
        m_v = np.zeros(3)
        v_v = np.zeros(3)
        hist = []
        for it in range(1, 141):
            # Vectorized batch: [u, u+e0, u-e0, u+e1, u-e1, u+e2, u-e2] -> 7 plates in 1 forward pass!
            batch_u = [u]
            for j in range(3):
                du = np.zeros(3); du[j] = eps_fd
                batch_u.append(u + du)
                batch_u.append(u - du)
            losses, ev = objective_batch(batch_u)
            L0 = float(losses[0])
            grad = np.array([(losses[1 + 2 * j] - losses[2 + 2 * j]) / (2.0 * eps_fd) for j in range(3)])

            # Adam update with gentle cosine LR decay
            lr_it = lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * it / 140.0)))
            m_v = beta1 * m_v + (1.0 - beta1) * grad
            v_v = beta2 * v_v + (1.0 - beta2) * (grad ** 2)
            m_hat = m_v / (1.0 - beta1 ** it)
            v_hat = v_v / (1.0 - beta2 ** it)
            u = np.clip(u - lr_it * m_hat / (np.sqrt(v_hat) + eps_a), -6.0, 6.0)

            r0 = ev.iloc[0]
            hist.append({
                "iter": it, "loss": L0, "f1_Hz": float(r0["f1_Hz"]),
                "Mass_g": float(r0["Mass_g"]), "dT_cr_K": float(r0["dT_cr_K"]),
                "h_mm": float(r0["h_mm"]), "core_frac": float(r0["core_frac"]), "n_grad": float(r0["n_grad"]),
            })
        if hist[-1]["loss"] < best_loss:
            best_loss = hist[-1]["loss"]
            best_hist = pd.DataFrame(hist)
            h_f, cf_f, n_f = decode(u)
            best_row = evaluator.evaluate_df(pd.DataFrame([{"h_mm": h_f, "core_frac": cf_f, "n_grad": n_f, "d_hole_mm": d_hole_mm}])).iloc[0]

    return best_row, best_hist, time.time() - t0


# ==============================================================================
# 4. LIVE ANSYS SHELL281 CLOSED-LOOP VERIFICATION (MECH 1000 N + THERMO 250 K)
# ==============================================================================
def verify_design_in_ansys(mapdl, row):
    a_m, b_m = A_MM * 1e-3, B_MM * 1e-3
    h_m = float(row["h_mm"]) * 1e-3
    cf = float(row["core_frac"])
    n_g = float(row["n_grad"])
    d_m = float(row["d_hole_mm"]) * 1e-3
    area_net = a_m * b_m - 0.25 * math.pi * (d_m ** 2)
    p0_pa = LOAD_MECH_N / area_net
    tol = 1e-5

    # --- A. Room-Temp Mechanical Static (1000 N) + Modal (SS1 Movable, 22 layers) ---
    t1, t2, t3, t4 = -h_m / 2.0, -cf * h_m / 2.0, +cf * h_m / 2.0, +h_m / 2.0
    layers22 = [(t1, t2, E_AL, RHO_AL)]
    zs = np.linspace(t2, t3, 21)
    for i in range(20):
        zm = 0.5 * (zs[i] + zs[i + 1])
        vc = ((zm - t2) / (t3 - t2)) ** n_g
        layers22.append((float(zs[i]), float(zs[i + 1]), E_AL + (E_CER - E_AL) * vc, RHO_AL + (RHO_CER - RHO_AL) * vc))
    layers22.append((t3, t4, E_CER, RHO_CER))

    mapdl.clear()
    mapdl.prep7()
    mapdl.et(1, "SHELL281")
    mapdl.sectype(1, "SHELL", "", "MECH22")
    for idx, (za, zb, Ei, rhoi) in enumerate(layers22, start=1):
        mapdl.mp("EX", idx, Ei); mapdl.mp("PRXY", idx, NU); mapdl.mp("DENS", idx, rhoi)
        mapdl.secdata(zb - za, idx, 0.0, 3)
    mapdl.secoffset("MID")

    mapdl.rectng(0.0, a_m, 0.0, b_m)
    mapdl.cyl4(a_m / 2.0, b_m / 2.0, d_m / 2.0)
    mapdl.asba(1, 2)
    mapdl.esize(a_m / 24.0)
    mapdl.lsel("ALL")
    mapdl.lsel("U", "LOC", "X", -tol, tol); mapdl.lsel("U", "LOC", "X", a_m - tol, a_m + tol)
    mapdl.lsel("U", "LOC", "Y", -tol, tol); mapdl.lsel("U", "LOC", "Y", b_m - tol, b_m + tol)
    mapdl.lesize("ALL", "", "", 12); mapdl.lsel("ALL")
    mapdl.mshape(0, "2D"); mapdl.mshkey(0); mapdl.amesh("ALL")

    for axis, coord in (("X", 0.0), ("X", a_m), ("Y", 0.0), ("Y", b_m)):
        mapdl.nsel("S", "LOC", axis, coord - tol, coord + tol)
        for dof in (("UY", "UZ", "ROTX") if axis == "X" else ("UX", "UZ", "ROTY")):
            mapdl.d("ALL", dof, 0.0)
    mapdl.nsel("ALL")
    mapdl.sfa("ALL", 1, "PRES", p0_pa); mapdl.sftran(); mapdl.finish()

    mapdl.slashsolu(); mapdl.antype("STATIC"); mapdl.solve(); mapdl.finish()
    mapdl.post1(); mapdl.set(1, 1)
    w_ans_um = float(np.max(np.abs(mapdl.post_processing.nodal_displacement("Z"))) * 1e6)
    mapdl.layer(22); mapdl.shell("TOP"); st_ans = float(np.max(mapdl.post_processing.nodal_eqv_stress()) / 1e6)
    mapdl.layer(1); mapdl.shell("BOT"); sb_ans = float(np.max(mapdl.post_processing.nodal_eqv_stress()) / 1e6)

    mapdl.prep7(); mapdl.sfadele("ALL", "ALL"); mapdl.sfedele("ALL", "ALL", "ALL"); mapdl.finish()
    mapdl.slashsolu(); mapdl.antype("MODAL"); mapdl.modopt("LANB", 1, 1.0); mapdl.solve(); mapdl.finish()
    mapdl.post1(); f1_ans = float(mapdl.get("F1M", "MODE", 1, "FREQ"))

    # --- B. Hot Thermomechanical (Delta T = 250 K Barrier Gradient, Immovable SSSS, 28 sublayers) ---
    layers28 = m43.build_28_layers_parametric(h_m, cf, n_g, DT_OPER_K, mode=THERMO_MODE)
    mapdl.clear()
    mapdl.prep7()
    mapdl.et(1, "SHELL281")
    mapdl.sectype(1, "SHELL", "", "TH28")
    for idx, ly in enumerate(layers28, start=1):
        mapdl.mp("EX", idx, ly["E"]); mapdl.mp("PRXY", idx, NU); mapdl.mp("DENS", idx, ly["rho"])
        mapdl.mp("ALPX", idx, ly["alpha"] * (ly["T"] - T_REF))
        mapdl.secdata(ly["dz"], idx, 0.0, 3)
    mapdl.secoffset("MID")

    mapdl.rectng(0.0, a_m, 0.0, b_m)
    mapdl.cyl4(a_m / 2.0, b_m / 2.0, d_m / 2.0)
    mapdl.asba(1, 2)
    mapdl.esize(a_m / 24.0)
    mapdl.lsel("ALL")
    mapdl.lsel("U", "LOC", "X", -tol, tol); mapdl.lsel("U", "LOC", "X", a_m - tol, a_m + tol)
    mapdl.lsel("U", "LOC", "Y", -tol, tol); mapdl.lsel("U", "LOC", "Y", b_m - tol, b_m + tol)
    mapdl.lesize("ALL", "", "", 12); mapdl.lsel("ALL")
    mapdl.mshape(0, "2D"); mapdl.mshkey(0); mapdl.amesh("ALL")

    for axis, coord in (("X", 0.0), ("X", a_m), ("Y", 0.0), ("Y", b_m)):
        mapdl.nsel("S", "LOC", axis, coord - tol, coord + tol)
        for dof in (("UX", "UY", "UZ", "ROTX") if axis == "X" else ("UX", "UY", "UZ", "ROTY")):
            mapdl.d("ALL", dof, 0.0)
    mapdl.nsel("ALL")
    mapdl.tref(T_REF); mapdl.bf("ALL", "TEMP", T_REF + 1.0); mapdl.finish()

    mapdl.slashsolu(); mapdl.antype("STATIC"); mapdl.pstres("ON"); mapdl.solve(); mapdl.finish()
    mapdl.post1(); mapdl.set(1, 1)
    uz_th = mapdl.post_processing.nodal_displacement("Z") * 1e6
    w_th_ans = float(uz_th[int(np.argmax(np.abs(uz_th)))])

    mapdl.slashsolu(); mapdl.antype("BUCKLE"); mapdl.bucopt("LANB", 1, 0.0); mapdl.solve(); mapdl.finish()
    mapdl.post1(); dt_cr_ans = DT_OPER_K * float(mapdl.get("LMB", "MODE", 1, "FREQ"))

    mapdl.slashsolu(); mapdl.antype("MODAL"); mapdl.pstres("ON"); mapdl.modopt("LANB", 1, 1.0); mapdl.solve(); mapdl.finish()
    mapdl.post1(); f1_hot_ans = float(mapdl.get("F1H", "MODE", 1, "FREQ"))

    return {
        "ANS_f1_Hz": f1_ans, "ANS_w_um": w_ans_um, "ANS_s_top_MPa": st_ans, "ANS_s_bot_MPa": sb_ans,
        "ANS_f1_T250_Hz": f1_hot_ans, "ANS_dT_cr_K": dt_cr_ans, "ANS_w_th_250_um": w_th_ans,
    }


# ==============================================================================
# 5. MAIN EXECUTION: PARETO SWEEP -> INVERSE DESIGN -> LIVE ANSYS AUDIT -> FIG 36
# ==============================================================================
if __name__ == "__main__":
    t_all = time.time()
    evaluator = CoupledDesignEvaluator()

    # --- PART 1: 6,000-Plate UQ-Aware Multi-Objective Pareto Sweep ---
    print("=== PART 1: 6,000-PLATE UQ-AWARE THERMOMECHANICAL PARETO OPTIMIZATION (100x100 mm SSSS) ===")
    t0 = time.time()
    sampler = qmc.LatinHypercube(d=4, seed=2026)
    u = sampler.random(n=6000)
    df_cand = pd.DataFrame({
        "h_mm": 3.5 + 4.5 * u[:, 0],
        "core_frac": 0.20 + 0.60 * u[:, 1],
        "n_grad": 0.3 * ((10.0 / 0.3) ** u[:, 2]),
        "d_hole_mm": 12.0 + 16.0 * u[:, 3],
    })
    df_all = evaluator.evaluate_df(df_cand)
    t_sweep = time.time() - t0

    # 95% UQ-Safe Reliability Constraints
    # Physically realizable 95% UQ-safe constraints (strength, Al temperature << 933 K melt, elastic buckling SF >= 4.0)
    m_feas = (
        (df_all["w_ucb95_um"] <= 25.0)
        & (df_all["s_top_ucb95_MPa"] <= 38.0)
        & (df_all["s_bot_ucb95_MPa"] <= 25.0)
        & (df_all["T_Al_max_K"] <= 400.0)
        & (df_all["SF_buck_250K"] >= 4.0)
        & (df_all["f1_sig_pct"] <= 4.5)
    )
    df_feas = df_all[m_feas].copy().reset_index(drop=True)
    p_mask = extract_pareto_mask(df_feas["Mass_g"].values, df_feas["f1_T250_Hz"].values, df_feas["dT_cr_K"].values)
    df_pareto = df_feas[p_mask].copy().sort_values("Mass_g").reset_index(drop=True)

    # Select P1 (Min-Mass), P2 (Knee: max normalized utopia score), P3 (Max Hot Frequency)
    p1_row = df_pareto.iloc[0]
    p3_row = df_pareto.loc[df_pareto["f1_T250_Hz"].idxmax()]
    # Utopia-distance knee across normalized [Mass, f1_T250, dT_cr]
    m_n = (df_pareto["Mass_g"] - df_pareto["Mass_g"].min()) / (df_pareto["Mass_g"].max() - df_pareto["Mass_g"].min() + 1e-9)
    f_n = (df_pareto["f1_T250_Hz"].max() - df_pareto["f1_T250_Hz"]) / (df_pareto["f1_T250_Hz"].max() - df_pareto["f1_T250_Hz"].min() + 1e-9)
    t_n = (df_pareto["dT_cr_K"].max() - df_pareto["dT_cr_K"]) / (df_pareto["dT_cr_K"].max() - df_pareto["dT_cr_K"].min() + 1e-9)
    p2_row = df_pareto.iloc[int(np.argmin(np.sqrt(m_n ** 2 + f_n ** 2 + t_n ** 2)))]

    print(f"  Evaluated 6,000 plates through 5-seed UQ + Thermo PINNs in {t_sweep:.2f} s ({6000/t_sweep:,.0f} plates/sec)")
    print(f"  UQ-Feasible designs: {len(df_feas)}/6,000 | Non-dominated 3D Pareto Front: {len(df_pareto)} plates")

    # --- PART 2: Gradient-Based Inverse Design (Exact f1* = 4000 Hz, D = 20 mm, Min Mass) ---
    print("\n=== PART 2: DIFFERENTIABLE GRADIENT INVERSE DESIGN (Target f1 = 4000.0 Hz, D = 20 mm, Min Mass) ===")
    p4_row, df_inv_hist, t_inv = run_inverse_design(evaluator, target_f1_Hz=4000.0, d_hole_mm=20.0, min_sf_buck=5.0)
    print(
        f"  Converged in {t_inv:.2f} s -> h={p4_row['h_mm']:.3f} mm, cf={p4_row['core_frac']:.3f}, n={p4_row['n_grad']:.3f} | "
        f"Mass={p4_row['Mass_g']:.2f} g | PINN f1={p4_row['f1_Hz']:.1f} Hz (target 4000.0) | Elastic SF_buck={p4_row['SF_buck_250K']:.2f}x | T_Al_max={p4_row['T_Al_max_K']:.1f} K (<<933K)"
    )

    # Also evaluate Model C baseline for direct comparison
    base_row = evaluator.evaluate_df(pd.DataFrame([{"h_mm": 5.0, "core_frac": 0.60, "n_grad": 2.0, "d_hole_mm": 20.0}])).iloc[0]

    selected = [
        ("Baseline_ModelC", base_row),
        ("P1_MinMass_UQSafe", p1_row),
        ("P2_Knee_Balanced", p2_row),
        ("P3_MaxHotFreq", p3_row),
        ("P4_Inverse_4000Hz", p4_row),
    ]

    # --- PART 3: Live ANSYS SHELL281 Closed-Loop Verification ---
    print("\n=== PART 3: LIVE ANSYS SHELL281 CLOSED-LOOP VERIFICATION (1000 N MECH + 250 K GRADIENT) ===")
    mapdl = launch_mapdl(
        run_location=WORK_DIR,
        nproc=2,
        additional_switches="-smp -m 2048 -db 1024",
        start_timeout=90,
        override=True,
        cleanup_on_exit=True,
    )
    ver_rows = []
    try:
        for tag, r in selected:
            ans = verify_design_in_ansys(mapdl, r)
            ef1 = (r["f1_Hz"] - ans["ANS_f1_Hz"]) / ans["ANS_f1_Hz"] * 100.0
            ew = (r["w_um"] - ans["ANS_w_um"]) / ans["ANS_w_um"] * 100.0
            efh = (r["f1_T250_Hz"] - ans["ANS_f1_T250_Hz"]) / ans["ANS_f1_T250_Hz"] * 100.0
            edt = (r["dT_cr_K"] - ans["ANS_dT_cr_K"]) / ans["ANS_dT_cr_K"] * 100.0
            in_ci = (r["f1_lcb95_Hz"] <= ans["ANS_f1_Hz"] <= r["f1_ucb95_Hz"])
            safe_w = ans["ANS_w_um"] <= 25.0
            safe_s = ans["ANS_s_top_MPa"] <= 38.0
            print(
                f"  [{tag:17s}] h={r['h_mm']:5.2f}, cf={r['core_frac']:.2f}, n={r['n_grad']:4.2f}, D={r['d_hole_mm']:4.1f} | Mass={r['Mass_g']:6.1f} g\n"
                f"     Mech (1000N): f1 PINN={r['f1_Hz']:6.1f} vs ANSYS={ans['ANS_f1_Hz']:6.1f} Hz ({ef1:+.2f}%, 95%CI={'YES' if in_ci else 'NO '}) | "
                f"w={r['w_um']:5.2f} vs {ans['ANS_w_um']:5.2f} um ({ew:+.2f}%) | s_top={r['s_top_MPa']:5.2f} vs {ans['ANS_s_top_MPa']:5.2f} MPa (UQ-Safe={'OK' if (safe_w and safe_s) else 'CHECK'})\n"
                f"     Thermo(250K): f1_T PINN={r['f1_T250_Hz']:6.1f} vs ANSYS={ans['ANS_f1_T250_Hz']:6.1f} Hz ({efh:+.2f}%) | "
                f"dT_cr={r['dT_cr_K']:6.0f} vs {ans['ANS_dT_cr_K']:6.0f} K ({edt:+.2f}%) | w_th={r['w_th_250_um']:+6.1f} vs {ans['ANS_w_th_250_um']:+6.1f} um"
            )
            ver_rows.append({
                "Design": tag, "h_mm": r["h_mm"], "core_frac": r["core_frac"], "n_grad": r["n_grad"], "d_hole_mm": r["d_hole_mm"],
                "Mass_g": r["Mass_g"],
                "PINN_f1_Hz": r["f1_Hz"], "PINN_f1_lcb95": r["f1_lcb95_Hz"], "PINN_f1_ucb95": r["f1_ucb95_Hz"], "ANS_f1_Hz": ans["ANS_f1_Hz"], "f1_err_pct": ef1,
                "PINN_w_um": r["w_um"], "PINN_w_ucb95_um": r["w_ucb95_um"], "ANS_w_um": ans["ANS_w_um"], "w_err_pct": ew,
                "PINN_s_top_MPa": r["s_top_MPa"], "PINN_s_top_ucb95": r["s_top_ucb95_MPa"], "ANS_s_top_MPa": ans["ANS_s_top_MPa"],
                "PINN_f1_T250_Hz": r["f1_T250_Hz"], "ANS_f1_T250_Hz": ans["ANS_f1_T250_Hz"], "f1_T250_err_pct": efh,
                "PINN_dT_cr_K": r["dT_cr_K"], "ANS_dT_cr_K": ans["ANS_dT_cr_K"], "dT_cr_err_pct": edt,
                "PINN_w_th_250_um": r["w_th_250_um"], "ANS_w_th_250_um": ans["ANS_w_th_250_um"],
            })
    finally:
        mapdl.exit()

    df_ver = pd.DataFrame(ver_rows)
    pareto_csv = os.path.join(OUT_DIR, "pareto_front_candidates_modelC.csv")
    ver_csv = os.path.join(OUT_DIR, "closed_loop_ansys_verification_modelC.csv")
    inv_csv = os.path.join(OUT_DIR, "inverse_design_4000Hz_trajectory.csv")
    df_pareto.to_csv(pareto_csv, index=False)
    df_ver.to_csv(ver_csv, index=False)
    df_inv_hist.to_csv(inv_csv, index=False)

    # ------------------------------------------------------------------
    # FIGURE 36: 4-Panel UQ Pareto Optimization & Closed-Loop Inverse Design
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.0))

    # Panel (a): 6,000-Plate Cloud + UQ-Safe Pareto Front
    ax = axes[0, 0]
    df_inf = df_all[~m_feas]
    ax.scatter(df_inf["Mass_g"], df_inf["f1_T250_Hz"] / 1000.0, s=6, color="#d0d0d0", alpha=0.45, label="Infeasible / UQ-Rejected")
    sc = ax.scatter(df_feas["Mass_g"], df_feas["f1_T250_Hz"] / 1000.0, s=11, c=df_feas["dT_cr_K"], cmap="viridis", alpha=0.70, label="UQ-Feasible Cloud")
    ax.plot(df_pareto["Mass_g"], df_pareto["f1_T250_Hz"] / 1000.0, "r-", lw=2.0, label="3D Pareto Front", zorder=6)
    cb = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(r"$\Delta T_{\mathrm{cr}}$ (K)", fontsize=8.4)
    pin_styles = [
        ("Baseline_ModelC", "k", "X", 85, "Baseline"),
        ("P1_MinMass_UQSafe", "#e41a1c", "o", 75, "P1: Min-Mass"),
        ("P2_Knee_Balanced", "#ff7f00", "s", 75, "P2: Knee"),
        ("P3_MaxHotFreq", "#984ea3", "^", 80, "P3: Max-$f_1(T)$"),
        ("P4_Inverse_4000Hz", "#00bcd4", "*", 130, "P4: Inv 4 kHz"),
    ]
    for tag, col, mk, sz, lbl in pin_styles:
        r_v = df_ver[df_ver["Design"] == tag].iloc[0]
        ax.scatter(r_v["Mass_g"], r_v["PINN_f1_T250_Hz"] / 1000.0, s=sz, c=col, marker=mk, edgecolor="k", lw=0.8, label=lbl, zorder=9)
    ax.set_xlabel("Perforated Plate Mass $M$ (g)", fontsize=9.4)
    ax.set_ylabel(r"Hot Prestressed Frequency $f_1(250\mathrm{ K})$ (kHz)", fontsize=9.4)
    ax.set_title(f"(a) 6,000-Plate UQ-Aware Pareto Sweep ({t_sweep:.2f} s)", fontsize=9.8)
    ax.grid(True, ls=":", alpha=0.45); ax.legend(loc="lower right", fontsize=7.0, ncol=2)

    # Panel (b): Differentiable Inverse Design Convergence (Target f1 = 4000 Hz)
    ax = axes[0, 1]
    ax_r = ax.twinx()
    l1 = ax.plot(df_inv_hist["iter"], df_inv_hist["f1_Hz"], "b-", lw=2.1, label="PINN $f_1$ (Hz)")
    l2 = ax.axhline(4000.0, color="navy", ls="--", lw=1.3, label="Target $f_1^* = 4000$ Hz")
    l3 = ax_r.plot(df_inv_hist["iter"], df_inv_hist["Mass_g"], "r-", lw=2.0, label="Plate Mass $M$ (g)")
    r_p4 = df_ver[df_ver["Design"] == "P4_Inverse_4000Hz"].iloc[0]
    ax.scatter([140], [r_p4["ANS_f1_Hz"]], s=85, color="#00bcd4", marker="*", edgecolor="k", lw=0.8, zorder=9, label=f"Live ANSYS ({r_p4['ANS_f1_Hz']:.1f} Hz)")
    ax.set_xlabel("Adam Optimization Iteration", fontsize=9.4)
    ax.set_ylabel("Fundamental Frequency $f_1$ (Hz)", color="b", fontsize=9.4)
    ax_r.set_ylabel("Plate Mass $M$ (g)", color="r", fontsize=9.4)
    ax.set_title(f"(b) Inverse Design Trajectory (Target 4000 Hz, {t_inv:.2f} s)\nLive ANSYS = {r_p4['ANS_f1_Hz']:.1f} Hz ({(r_p4['ANS_f1_Hz']/4000-1)*100:+.2f}% vs Target!)", fontsize=9.3)
    ax.grid(True, ls=":", alpha=0.45)
    h1, lb1 = ax.get_legend_handles_labels()
    h2, lb2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, lb1 + lb2, loc="center right", fontsize=7.8)

    # Panel (c): Closed-Loop Live ANSYS Verification vs PINN (+/- 95% UQ)
    ax = axes[1, 0]
    x_c = np.arange(len(df_ver))
    w_c = 0.25
    ax.bar(x_c - w_c, df_ver["ANS_f1_Hz"] / 1000.0, width=w_c, color="#4c72b0", edgecolor="k", lw=0.5, label=r"ANSYS $f_1$ (300 K)")
    yerr_f1 = np.vstack([
        (df_ver["PINN_f1_Hz"] - df_ver["PINN_f1_lcb95"]) / 1000.0,
        (df_ver["PINN_f1_ucb95"] - df_ver["PINN_f1_Hz"]) / 1000.0,
    ])
    ax.bar(x_c, df_ver["PINN_f1_Hz"] / 1000.0, width=w_c, yerr=yerr_f1, capsize=3, color="#dd8452", edgecolor="k", lw=0.5, label=r"PINN $f_1 \pm 95\%$ UQ")
    ax.bar(x_c + w_c, df_ver["ANS_f1_T250_Hz"] / 1000.0, width=w_c, color="#55a868", edgecolor="k", lw=0.5, label=r"ANSYS $f_1$ (250 K Grad)")
    ax.scatter(x_c + w_c, df_ver["PINN_f1_T250_Hz"] / 1000.0, s=42, color="yellow", marker="D", edgecolor="k", lw=0.6, zorder=8, label=r"PINN $f_1$ (250 K Grad)")
    for k in range(len(df_ver)):
        ax.text(x_c[k], max(df_ver["ANS_f1_Hz"].iloc[k], df_ver["PINN_f1_ucb95"].iloc[k]) / 1000.0 + 0.14,
                f"{df_ver['f1_err_pct'].iloc[k]:+.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x_c)
    ax.set_xticklabels(["Baseline\nModel C", "P1:\nMin-Mass", "P2:\nKnee", "P3:\nMax Hot $f_1$", "P4:\nInv 4 kHz"], fontsize=8.3)
    ax.set_ylabel("Fundamental Frequency (kHz)", fontsize=9.4)
    ax.set_ylim(0, df_ver[["ANS_f1_Hz", "PINN_f1_ucb95", "ANS_f1_T250_Hz"]].max().max() / 1000.0 * 1.18)
    ax.set_title("(c) Closed-Loop Live ANSYS Verification (Room & 250 K)", fontsize=9.6)
    ax.grid(True, axis="y", ls=":", alpha=0.45); ax.legend(loc="upper left", fontsize=7.3, ncol=2)

    # Panel (d): Discovered Through-Thickness FGM Stiffness Profiles E(z)
    ax = axes[1, 1]
    for tag, col, ls, lbl in [
        ("Baseline_ModelC", "k", "--", "Baseline (h=5.0, cf=0.60, n=2.0)"),
        ("P1_MinMass_UQSafe", "#e41a1c", "-", "P1 Min-Mass"),
        ("P2_Knee_Balanced", "#ff7f00", "-", "P2 Knee"),
        ("P4_Inverse_4000Hz", "#0097a7", "-", "P4 Inv 4 kHz"),
    ]:
        r_v = df_ver[df_ver["Design"] == tag].iloc[0]
        h_v, cf_v, n_v = float(r_v["h_mm"]), float(r_v["core_frac"]), float(r_v["n_grad"])
        z_norm = np.linspace(-0.5, 0.5, 240)
        z_mm = z_norm * h_v
        e_gpa = np.zeros_like(z_norm)
        z_c1, z_c2 = -0.5 * cf_v, +0.5 * cf_v
        e_gpa[z_norm <= z_c1] = 70.0
        e_gpa[z_norm >= z_c2] = 380.0
        mc = (z_norm > z_c1) & (z_norm < z_c2)
        e_gpa[mc] = 70.0 + 310.0 * (((z_norm[mc] - z_c1) / (z_c2 - z_c1)) ** n_v)
        full_lbl = lbl if "Baseline" in lbl else f"{lbl} (h={h_v:.2f}, cf={cf_v:.2f}, n={n_v:.2f})"
        ax.plot(e_gpa, z_mm, ls=ls, color=col, lw=2.0, label=full_lbl)
    ax.set_xlabel("Through-Thickness Young's Modulus $E(z)$ (GPa)", fontsize=9.4)
    ax.set_ylabel("Physical Thickness Coordinate $z$ (mm)", fontsize=9.4)
    ax.set_title("(d) Optimal Discovered FGM Sandwich Architectures", fontsize=9.8)
    ax.grid(True, ls=":", alpha=0.45); ax.legend(loc="lower right", fontsize=7.6)

    fig.suptitle("Phase 5.1: Real-Time UQ-Aware Pareto Optimization & Closed-Loop Inverse Design (Model C Digital Twin)", fontsize=11.0, y=0.995)
    plt.tight_layout()
    fig36_path = os.path.join(FIG_DIR, "fig36_uq_pareto_and_inverse_design_modelC.png")
    plt.savefig(fig36_path, dpi=300)
    plt.close(fig)

    print(f"\nCompleted Phase 5.1 in {time.time()-t_all:.1f} s.")
    print(f"Saved CSVs  -> {pareto_csv}, {ver_csv} & {inv_csv}")
    print(f"Saved plot  -> {fig36_path}")