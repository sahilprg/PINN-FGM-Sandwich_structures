import os
import sys
import json
import math
import time
import threading
import webbrowser
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse

import numpy as np
import torch

torch.set_num_threads(4)

import config as _cfg
import emulator_core as ec

BASE_DIR = str(_cfg.BASE_DIR)
FIG_DIR = str(_cfg.FIG_DIR)


class ModelCDigitalTwinEngine:
    """
    ANSYS-free Simulation-Based Structural Design Emulator for Asymmetric Model C.
    Loads SHA-256 verified weights_only=True bundles:
      1. 10-bootstrap AL clean conformal ensemble (Phase U8, 372 plates)
      2. Feasible-window convective k(T) Thermo-PINN (Phase U9, dT in [10, 65] K)
      3. Universal Hard-IC dynamic ODE-PINNs (Step, Half-Sine, Triangular)
    Enforces hard VERIFIED_DOMAIN_MODELC rejection gates (no silent clipping).
    """
    def __init__(self):
        t0 = time.time()
        ec.verify_manifest(ec.SAFE_BUNDLE_DIR)

        with open(ec.SAFE_BUNDLE_DIR / "mech_al_10boot_meta.json", "r", encoding="utf-8") as fh:
            mm = json.load(fh)
        mw = torch.load(ec.SAFE_BUNDLE_DIR / "mech_al_10boot_weights.pt", map_location="cpu", weights_only=True)
        self.bc_list = list(mm["bc_list"])
        self.q_conf = np.asarray(mm["q_conf"], dtype=np.float64)
        self.uq_members = []
        for i in range(int(mm["n_members"])):
            net = ec.ResMLP(int(mm["in_dim"]), int(mm["out_dim"]))
            prefix = f"m{i}."
            net.load_state_dict({k[len(prefix):]: v for k, v in mw.items() if k.startswith(prefix)})
            net.eval()
            mu = np.asarray(mm["members_norm"][i]["mu"], dtype=np.float32)
            sd = np.asarray(mm["members_norm"][i]["sd"], dtype=np.float32)
            self.uq_members.append((net, mu, sd))

        with open(ec.SAFE_BUNDLE_DIR / "feasible_thermo_meta.json", "r", encoding="utf-8") as fh:
            tm = json.load(fh)
        tw = torch.load(ec.SAFE_BUNDLE_DIR / "feasible_thermo_weights.pt", map_location="cpu", weights_only=True)
        self.th_model = ec.make_feasible_thermo_net(int(tm["in_dim"]), int(tm["out_dim"]))
        self.th_model.load_state_dict(tw)
        self.th_model.eval()
        self.th_mu = np.asarray(tm["mu"], dtype=np.float32)
        self.th_sd = np.asarray(tm["sd"], dtype=np.float32)

        with open(ec.SAFE_BUNDLE_DIR / "dynamic_ode_meta.json", "r", encoding="utf-8") as fh:
            dm = json.load(fh)
        dw = torch.load(ec.SAFE_BUNDLE_DIR / "dynamic_ode_weights.pt", map_location="cpu", weights_only=True)

        def _load_ode(cls, hid, grp):
            mdl = cls(hidden=int(hid))
            pref = f"{grp}."
            mdl.load_state_dict({k[len(pref):]: v for k, v in dw.items() if k.startswith(pref)})
            mdl.eval()
            return mdl

        self.step_ode = _load_ode(ec.StepODEPINN, dm["step_hidden"], "step_ode_state")
        self.hs_ode = _load_ode(ec.ParametricPulseODEPINN, dm["half_sine_hidden"], "half_sine_ode_state")
        self.tri_ode = _load_ode(ec.ParametricPulseODEPINN, dm["triangular_hidden"], "triangular_ode_state")

        self.ood_green_thr = 3.5
        self.ood_warn_thr = 7.5
        # Load explicit ceramic principal tensile stress (sigma_1) 10-bootstrap conformal head
        s1_meta = json.loads((ec.SAFE_BUNDLE_DIR / "ceramic_s1_10boot_meta.json").read_text(encoding="utf-8"))
        s1_w = torch.load(ec.SAFE_BUNDLE_DIR / "ceramic_s1_10boot_weights.pt", map_location="cpu", weights_only=True)
        self.s1_q_conf = float(s1_meta["q_conf_finite_higher"])
        self.s1_models = []
        for idx_s, m_s in enumerate(s1_meta["members"]):
            net_s = ec.make_s1_net(int(s1_meta["in_dim"]))
            prefix = f"m{idx_s}."
            sd_s = {k[len(prefix):]: v for k, v in s1_w.items() if k.startswith(prefix)}
            net_s.load_state_dict(sd_s); net_s.eval()
            self.s1_models.append((net_s, np.asarray(m_s["mu"], dtype=np.float32), np.asarray(m_s["sd"], dtype=np.float32)))

        self.load_time_s = time.time() - t0

    def _eval_mech_uq(self, rows):
        X_m, P_m = ec.build_mech_features_and_priors_modelC(rows)
        lP = np.log(np.clip(P_m, 1e-12, None))
        preds = []
        with torch.no_grad():
            for net, mu, sd in self.uq_members:
                xn = torch.tensor((X_m - mu) / sd, dtype=torch.float32)
                preds.append(np.exp(lP + net(xn).numpy()))
        preds = np.stack(preds, axis=0)
        mean_p = np.mean(preds, axis=0)
        std_p = np.std(preds, axis=0, ddof=1)
        hw = self.q_conf[None, :] * std_p
        lcb = np.maximum(mean_p - hw, 1e-9)
        ucb = mean_p + hw
        sig_pct = (std_p / np.maximum(mean_p, 1e-12)) * 100.0
        return mean_p, lcb, ucb, sig_pct

    def _eval_thermo(self, rows):
        X_t, P_t, meta = ec.build_feasible_thermo_features_and_priors(rows)
        with torch.no_grad():
            xn = torch.tensor((X_t - self.th_mu) / self.th_sd, dtype=torch.float32)
            lP = torch.tensor(np.log(np.clip(P_t, 1e-12, None)), dtype=torch.float32)
            pred = np.exp((lP + self.th_model(xn)).numpy())
        return pred, meta

    def _eval_ceramic_s1_uq(self, rows: list):
        X_m, P_m = ec.build_mech_features_and_priors_modelC(rows)
        lP = np.log(np.clip(P_m[:, 2:3], 1e-12, None))
        preds = []
        with torch.no_grad():
            for net_s, mu_s, sd_s in self.s1_models:
                xn = torch.tensor((X_m - mu_s) / sd_s, dtype=torch.float32)
                preds.append(np.exp(lP + net_s(xn).numpy())[:, 0])
        preds = np.stack(preds, axis=0)
        mu = np.mean(preds, axis=0)
        sd = np.std(preds, axis=0, ddof=1)
        ucb = mu + self.s1_q_conf * sd
        sig_pct = (sd / np.clip(mu, 1e-6, None)) * 100.0
        return mu, ucb, sig_pct

    def predict(self, req: dict) -> dict:
        t0 = time.time()
        gate = ec.check_validity_gate(req)
        allow_extrap = bool(req.get("allow_extrapolation", False))
        if (not gate["accepted"]) and (not allow_extrap):
            return {
                "latency_ms": round((time.time() - t0) * 1000.0, 2),
                "gate": gate,
                "ood": {"status": "REJECTED (OUTSIDE VERIFIED DOMAIN)", "color": "#ef4444", "mean_sigma_pct": None, "max_sigma_pct": None},
                "error": "Input rejected by ASME V&V 10 hard domain gate (no silent clipping). Route design to live ANSYS verification.",
            }

        a_mm = float(req.get("a_mm", 100.0))
        b_mm = float(req.get("b_mm", 100.0))
        h_mm = float(req.get("h_mm", 5.0))
        cf = float(req.get("core_frac", 0.60))
        n_g = float(req.get("n_grad", 2.0))
        d_mm = float(req.get("d_hole_mm", 20.0))
        bc = str(req.get("BC", "SSSS"))
        load_N = float(req.get("Load_N", 1000.0))
        zeta = float(req.get("zeta", 0.02))       # Validated by check_validity_gate (no silent clipping)
        pulse = str(req.get("pulse", "half_sine"))
        td_ratio = float(req.get("td_ratio", 0.75))  # Validated by check_validity_gate (no silent clipping)
        dT_K = float(req.get("dT_K", 35.0))
        h_conv = float(req.get("h_conv_Wm2K", 1000.0))

        mass_g = ec.compute_mass_g(a_mm, b_mm, h_mm, cf, n_g, d_mm)
        row_m = {"a_mm": a_mm, "b_mm": b_mm, "h_mm": h_mm, "core_frac": cf,
                 "n_grad": n_g, "d_hole_mm": d_mm, "BC": bc, "Load_N": load_N}
        mu_p, lcb_p, ucb_p, sig_pct = self._eval_mech_uq([row_m])
        s1_mu, s1_ucb, s1_sig = self._eval_ceramic_s1_uq([row_m])

        f1_Hz = float(mu_p[0, 0])
        w_um = float(mu_p[0, 1] * 1e3)
        s_top = float(mu_p[0, 2])
        s_bot = float(mu_p[0, 3])
        eps_max = float(mu_p[0, 4])
        s1_cer = float(s1_mu[0])
        cer_t_ub = float(s1_ucb[0])  # Explicit ceramic principal tensile stress UCB95 (NOT von Mises)

        mean_sig = float(np.mean(sig_pct[0]))
        max_sig = float(max(np.max(sig_pct[0]), s1_sig[0]))
        if not gate["accepted"]:
            ood_status, ood_color = "UNSUPPORTED EXTRAPOLATION (FORCED)", "#ef4444"
        elif max_sig <= 1.5 * self.ood_green_thr and len(gate["cautions"]) == 0:
            ood_status, ood_color = "IN-DISTRIBUTION (SCREENED)", "#10b981"
        elif max_sig <= 2.0 * self.ood_warn_thr:
            ood_status, ood_color = "BOUNDARY CAUTION (CHECK ANSYS)", "#f59e0b"
        else:
            ood_status, ood_color = "HIGH TARGET UQ (ROUTE TO ANSYS)", "#ef4444"

        dT_grid = np.linspace(10.0, 65.0, 12)
        th_rows = [{"a_mm": a_mm, "b_mm": b_mm, "h_mm": h_mm, "core_frac": cf, "n_grad": n_g,
                    "d_hole_mm": d_mm, "dT_hot_K": max(dT_K, 1.0), "h_conv_Wm2K": h_conv}]
        th_rows += [{"a_mm": a_mm, "b_mm": b_mm, "h_mm": h_mm, "core_frac": cf, "n_grad": n_g,
                     "d_hole_mm": d_mm, "dT_hot_K": float(v), "h_conv_Wm2K": h_conv} for v in dT_grid]
        th_pred, th_meta = self._eval_thermo(th_rows)
        f1_T = float(th_pred[0, 0]) if dT_K > 1e-6 else f1_Hz
        al_th_MPa = float(th_pred[0, 1]) if dT_K > 1e-6 else 0.0
        cer_comp_th = float(th_pred[0, 2]) if dT_K > 1e-6 else 0.0
        dT_cr = float(th_pred[0, 3])
        T_al_max = float(th_meta[0]["T_Al_max_K"]) if dT_K > 1e-6 else _cfg.T_REF_K
        f1_curve = [float(v) for v in th_pred[1:, 0]]
        sy_al_T = _cfg.material_props_T(T_al_max, 0.0)["yield_Al_MPa"]
        sf_cer = _cfg.MATERIAL_LIMITS["Al2O3_tensile_MPa"] / max(cer_t_ub, 1e-6)

        if dT_K <= 1e-6:
            th_note = "Pure mechanical state (dT_K = 0 K)."
            sup_status = "PURE_MECHANICAL"
            al_comb_ub = float(ucb_p[0, 3])
            sf_al = sy_al_T / max(al_comb_ub, 1e-6)
            sf15_pass = bool(sf_al >= 1.5 and cer_t_ub <= _cfg.MATERIAL_LIMITS["Al2O3_weibull_MPa"])
        elif bc != "SSSS":
            th_note = f"INCOMPATIBLE BC: Thermal surrogate is SSSS-I immovable while mechanical BC={bc}. Combined SF refused; run coupled ANSYS."
            sup_status = "INCOMPATIBLE_BC_REFUSED"
            al_comb_ub = None
            sf_al = None
            sf15_pass = False
        else:
            th_note = "Screening bound: SSSS-M mechanical + SSSS-I convective thermal (P95 5.36% thermal margin; graded core compressive yield requires 22-layer ANSYS check)."
            sup_status = "SCREENING_BOUND_SSSS"
            al_comb_ub = float(ucb_p[0, 3]) + 1.0536 * al_th_MPa
            sf_al = sy_al_T / max(al_comb_ub, 1e-6)
            sf15_pass = bool(sf_al >= 1.5 and cer_t_ub <= _cfg.MATERIAL_LIMITS["Al2O3_weibull_MPa"])

        T1_ms = 1000.0 / max(f1_Hz, 1.0)
        tau_eval = np.linspace(0.0, 20.0, 201)
        t_ms = tau_eval / (2.0 * math.pi * f1_Hz) * 1000.0
        if pulse == "step":
            y_norm = self.step_ode.predict_full(tau_eval, zeta)
        elif pulse == "triangular":
            y_norm = self.tri_ode.predict_full(tau_eval, zeta, td_ratio)
        else:
            y_norm = self.hs_ode.predict_full(tau_eval, zeta, td_ratio)
        w_dyn_um = y_norm * w_um
        daf_peak = float(np.max(np.abs(y_norm)))
        w_dyn_peak = float(np.max(np.abs(w_dyn_um)))

        f_hi_ratio = ec.estimate_higher_mode_ratio(a_mm, b_mm, bc)
        f6_Hz = f_hi_ratio * f1_Hz
        f_frf = np.linspace(max(100.0, 0.1 * f1_Hz), max(f1_Hz, f1_T) * (f_hi_ratio + 0.5), 260)
        h_cold = ec.compute_two_mode_frf(f1_Hz, zeta, f_frf, a_mm=a_mm, b_mm=b_mm, bc=bc)
        h_hot = ec.compute_two_mode_frf(f1_T, zeta, f_frf, a_mm=a_mm, b_mm=b_mm, bc=bc)

        layers_T = th_meta[0]["layers_T"]
        z_prof_mm = [0.5 * (zb + zt) * 1e3 for zb, zt, *_ in layers_T]
        E_prof_GPa = [E / 1e9 for _, _, E, *_ in layers_T]
        T_prof_K = [Ti if dT_K > 1e-6 else _cfg.T_REF_K for *_, Ti in layers_T]

        return {
            "latency_ms": round((time.time() - t0) * 1000.0, 2),
            "mass_g": round(mass_g, 2),
            "gate": gate,
            "ood": {"status": ood_status, "color": ood_color, "mean_sigma_pct": round(mean_sig, 2), "max_sigma_pct": round(max_sig, 2)},
            "safety": {
                "superposition_status": sup_status,
                "T_Al_max_K": round(T_al_max, 2), "Al_yield_T_MPa": round(sy_al_T, 1),
                "Al_comb_ub_MPa": round(al_comb_ub, 2) if al_comb_ub is not None else None,
                "SF_Al": round(sf_al, 3) if sf_al is not None else None,
                "Cer_s1_ub_MPa": round(cer_t_ub, 2), "Cer_tens_ub_MPa": round(cer_t_ub, 2),
                "Cer_metric": "explicit_max_principal_s1_conformal_ucb95",
                "SF_Cer": round(sf_cer, 2),
                "SF15_Screening_Pass": sf15_pass,
            },
            "mech": {
                "f1_Hz": round(f1_Hz, 2), "f1_lcb95": round(float(lcb_p[0, 0]), 2), "f1_ucb95": round(float(ucb_p[0, 0]), 2), "f1_sig_pct": round(float(sig_pct[0, 0]), 2),
                "w_um": round(w_um, 3), "w_lcb95": round(float(lcb_p[0, 1] * 1e3), 3), "w_ucb95": round(float(ucb_p[0, 1] * 1e3), 3), "w_sig_pct": round(float(sig_pct[0, 1]), 2),
                "s_top_MPa": round(s_top, 3), "s_top_lcb95": round(float(lcb_p[0, 2]), 3), "s_top_ucb95": round(float(ucb_p[0, 2]), 3), "s_top_sig_pct": round(float(sig_pct[0, 2]), 2),
                "s1_cer_MPa": round(s1_cer, 3), "s1_cer_ucb95": round(cer_t_ub, 3), "s1_cer_sig_pct": round(float(s1_sig[0]), 2),
                "s_bot_MPa": round(s_bot, 3), "s_bot_lcb95": round(float(lcb_p[0, 3]), 3), "s_bot_ucb95": round(float(ucb_p[0, 3]), 3),
                "strain_ue": round(eps_max * 1e6, 2),
            },
            "thermo": {
                "bc_used": "SSSS-I", "note": th_note, "dT_K": dT_K, "h_conv_Wm2K": h_conv, "mode": "convective_kT",
                "f1_T_Hz": round(f1_T, 2), "dT_cr_K": round(dT_cr, 1),
                "w_th_um": None, "w_th_note": "Unavailable (not predicted by feasible Thermo-PINN)",
                "s_top_th_MPa": round(cer_comp_th, 1), "s_al_th_MPa": round(al_th_MPa, 1),
                "safety_margin_K": round(dT_cr - dT_K, 1),
                "dT_grid": [round(float(v), 1) for v in dT_grid],
                "f1_curve": [round(v, 1) for v in f1_curve],
            },
            "dynamic": {
                "pulse": pulse, "zeta": zeta, "td_ratio": td_ratio, "T1_ms": round(T1_ms, 4),
                "f6_Hz": round(f6_Hz, 1), "higher_mode_ratio": round(f_hi_ratio, 3),
                "frf_model": "analytical_2mode_approximation",
                "daf_peak": round(daf_peak, 3), "w_dyn_peak_um": round(w_dyn_peak, 3),
                "t_ms": [round(float(v), 4) for v in t_ms],
                "w_dyn_um": [round(float(v), 3) for v in w_dyn_um],
                "f_frf_Hz": [round(float(v), 1) for v in f_frf],
                "h_cold": [round(float(v), 3) for v in h_cold],
                "h_hot": [round(float(v), 3) for v in h_hot],
            },
            "profile": {
                "z_mm": [round(v, 3) for v in z_prof_mm],
                "E_GPa": [round(v, 2) for v in E_prof_GPa],
                "T_K": [round(v, 2) for v in T_prof_K],
            },
        }

    def inverse_design(self, req: dict) -> dict:
        """
        Hard-verified inverse screening inside Model C training support:
        - Enforces min_dT_cr_K (thermal buckling margin), T-dependent Al yield SF >= 1.5,
          explicit ceramic sigma_1 UCB95 <= 150 MPa, compatible BCs, and domain gate.
        - Never sets accepted=True if any constraint is violated.
        """
        t0 = time.time()
        target_f1 = float(req.get("target_f1_Hz", 4000.0))
        d_mm = float(req.get("d_hole_mm", 20.0))
        bc = str(req.get("BC", "SSSS"))
        a_mm = float(req.get("a_mm", 100.0))
        b_mm = float(req.get("b_mm", 100.0))
        dT_K = float(req.get("dT_K", 35.0))
        h_conv = float(req.get("h_conv_Wm2K", 1000.0))
        min_dT_cr = float(req.get("min_dT_cr_K", 0.0))

        vd = _cfg.VERIFIED_DOMAIN_MODELC
        if not (vd["a_mm"][0] <= a_mm <= vd["a_mm"][1]) or not (vd["b_mm"][0] <= b_mm <= vd["b_mm"][1]) or dT_K < 0.0 or dT_K > 65.0:
            return {"accepted": False, "status": "REJECTED_DOMAIN",
                    "error": f"Inverse query outside verified support (a in {vd['a_mm']}, b in {vd['b_mm']} mm, dT_K in [0, 65] K)."}
        if dT_K > 1e-6 and bc != "SSSS":
            return {"accepted": False, "status": "INCOMPATIBLE_BC_REFUSED",
                    "error": f"Refused combined thermal inverse design for BC={bc}: Thermo-PINN is trained strictly on immovable SSSS-I."}

        bounds = np.array([[4.0, 8.0], [0.25, 0.75], [math.log(0.35), math.log(5.5)]], dtype=np.float64)

        def decode(u):
            s = 1.0 / (1.0 + np.exp(-np.clip(u, -8.0, 8.0)))
            v = bounds[:, 0] + (bounds[:, 1] - bounds[:, 0]) * s
            return float(v[0]), float(v[1]), float(math.exp(v[2]))

        def eval_batch(u_list):
            rows_m, rows_t = [], []
            for u in u_list:
                h_v, cf_v, n_v = decode(u)
                rows_m.append({"a_mm": a_mm, "b_mm": b_mm, "h_mm": h_v, "core_frac": cf_v,
                               "n_grad": n_v, "d_hole_mm": d_mm, "BC": bc, "Load_N": 1000.0})
                rows_t.append({"a_mm": a_mm, "b_mm": b_mm, "h_mm": h_v, "core_frac": cf_v,
                               "n_grad": n_v, "d_hole_mm": d_mm, "dT_hot_K": max(dT_K, 1.0), "h_conv_Wm2K": h_conv})
            mu_p, _, ucb_p, _ = self._eval_mech_uq(rows_m)
            _, s1_ucb, _ = self._eval_ceramic_s1_uq(rows_m)
            th_p, th_meta = self._eval_thermo(rows_t)
            masses = np.array([ec.compute_mass_g(a_mm, b_mm, r["h_mm"], r["core_frac"], r["n_grad"], d_mm) for r in rows_m])
            f1 = mu_p[:, 0]
            T_al_vec = np.array([float(m["T_Al_max_K"]) if dT_K > 1e-6 else _cfg.T_REF_K for m in th_meta])
            sy_al_T_vec = np.array([_cfg.material_props_T(T_i, 0.0)["yield_Al_MPa"] for T_i in T_al_vec])
            al_lim_vec = sy_al_T_vec / 1.60
            al_comb = ucb_p[:, 3] + (1.0536 * th_p[:, 1] if dT_K > 1e-6 else 0.0)
            dT_cr_v = th_p[:, 3]
            loss = (
                260.0 * (((f1 - target_f1) / target_f1) ** 2)
                + 1.0 * (masses / 200.0)
                + 240.0 * (np.maximum(0.0, (al_comb - al_lim_vec) / al_lim_vec) ** 2)
                + 240.0 * (np.maximum(0.0, (s1_ucb - 150.0) / 150.0) ** 2)
            )
            if min_dT_cr > 0.0:
                loss = loss + 240.0 * (np.maximum(0.0, (min_dT_cr - dT_cr_v) / max(min_dT_cr, 1.0)) ** 2)
            return loss, f1, masses, dT_cr_v, al_comb, s1_ucb, sy_al_T_vec, T_al_vec

        u = np.zeros(3, dtype=np.float64)
        m_v, v_v = np.zeros(3), np.zeros(3)
        eps_fd, lr = 1e-3, 0.10
        for it in range(1, 91):
            bu = [u]
            for j in range(3):
                du = np.zeros(3); du[j] = eps_fd
                bu.extend([u + du, u - du])
            L, *_ = eval_batch(bu)
            grad = np.array([(L[1 + 2 * j] - L[2 + 2 * j]) / (2.0 * eps_fd) for j in range(3)])
            lr_it = lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * it / 90.0)))
            m_v = 0.9 * m_v + 0.1 * grad
            v_v = 0.999 * v_v + 0.001 * (grad ** 2)
            u = np.clip(u - lr_it * (m_v / (1.0 - 0.9 ** it)) / (np.sqrt(v_v / (1.0 - 0.999 ** it)) + 1e-8), -6.0, 6.0)

        h_opt, cf_opt, n_opt = decode(u)
        _, f1_f, m_f, dt_f, alc_f, s1_f, syT_f, Tal_f = eval_batch([u])
        pred_f1 = float(f1_f[0])
        pred_dT_cr = float(dt_f[0])
        al_comb_v = float(alc_f[0])
        s1_ub_v = float(s1_f[0])
        sy_al_T = float(syT_f[0])
        sf_al = sy_al_T / max(al_comb_v, 1e-6)
        sf_cer = _cfg.MATERIAL_LIMITS["Al2O3_tensile_MPa"] / max(s1_ub_v, 1e-6)

        gate_opt = ec.check_validity_gate({
            "a_mm": a_mm, "b_mm": b_mm, "h_mm": h_opt, "core_frac": cf_opt,
            "n_grad": n_opt, "d_hole_mm": d_mm, "BC": bc, "Load_N": 1000.0,
            "dT_K": dT_K, "h_conv_Wm2K": h_conv,
        })
        failed = []
        if not gate_opt["accepted"]:
            failed.append(f"domain_gate: {'; '.join(gate_opt['violations'])}")
        if sf_al < 1.5:
            failed.append(f"SF_Al(T={float(Tal_f[0]):.1f}K)={sf_al:.3f} < 1.50")
        if s1_ub_v > 150.0:
            failed.append(f"Cer_s1_ucb95={s1_ub_v:.2f} MPa > 150.0 MPa screening limit")
        if min_dT_cr > 0.0 and pred_dT_cr < min_dT_cr:
            failed.append(f"pred_dT_cr={pred_dT_cr:.1f} K < min_dT_cr_K={min_dT_cr:.1f} K")
        if abs(pred_f1 - target_f1) / max(target_f1, 1.0) > 0.05:
            failed.append(f"pred_f1={pred_f1:.1f} Hz outside +/-5% of target {target_f1:.1f} Hz")

        is_feasible = len(failed) == 0
        return {
            "accepted": is_feasible,
            "status": "SCREENED_FEASIBLE" if is_feasible else "INFEASIBLE_CANDIDATE",
            "verification_tier": "surrogate_screened_requires_ansys_confirmation",
            "failed_constraints": failed,
            "elapsed_s": round(time.time() - t0, 2),
            "h_mm": round(h_opt, 3), "core_frac": round(cf_opt, 3), "n_grad": round(n_opt, 3),
            "d_hole_mm": round(d_mm, 2), "BC": bc, "a_mm": a_mm, "b_mm": b_mm, "dT_K": dT_K,
            "pred_f1_Hz": round(pred_f1, 2), "target_f1_Hz": target_f1,
            "mass_g": round(float(m_f[0]), 2), "pred_dT_cr_K": round(pred_dT_cr, 1),
            "min_dT_cr_K": round(min_dT_cr, 1),
            "T_Al_max_K": round(float(Tal_f[0]), 2), "Al_yield_T_MPa": round(sy_al_T, 1),
            "Al_comb_ub_MPa": round(al_comb_v, 2), "SF_Al": round(sf_al, 3),
            "Cer_s1_ub_MPa": round(s1_ub_v, 2), "SF_Cer": round(sf_cer, 2),
            "SF15_Pass": bool(sf_al >= 1.5),
            "gate": gate_opt,
        }

    def verified_summary(self) -> dict:
        figs = sorted([f for f in os.listdir(FIG_DIR) if f.endswith(".png") and f.startswith("fig")]) if os.path.isdir(FIG_DIR) else []
        return {
            "load_time_s": round(self.load_time_s, 2),
            "phases": [
                {"phase": "Phases U2-U5", "title": "ASME V&V 10 Foundation", "headline": "3D soft-core boundary, 4-corner GCI, clean 2h stresses, convective k(T)"},
                {"phase": "Phase U7",     "title": "3D Interlaminar & Cut-Outs", "headline": "Model C passes 7/7 3D checks; porous Navier +0.18%, Kirsch +0.24%"},
                {"phase": "Phase U8",     "title": "Clean CV, B2 Fix & OOD AL", "headline": "Model B2 stress 11.6->7.7%; +12 AL cuts OOD f1 4.03->1.90% (93.3% cov)"},
                {"phase": "Phase U9",     "title": "Feasible Thermo & SF>=1.5", "headline": "dT=10-65 K Thermo-PINN (0.81% f1); a/h=80 vK DEM 1.76%; SF=1.75-1.82"},
                {"phase": "Phase U12",    "title": "22-Layer Core, V1-V4 & Safe App", "headline": "Model C a/h=7 3D PASS; 22-layer SF=1.59-1.77; weights_only=True + hard gates"},
            ],
            "figures": figs,
        }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Model C FGM Sandwich Plate — Simulation-Based Structural Design Emulator (ASME V&V 10)</title>
<style>
  :root { --bg:#0b1120; --card:#111827; --border:#1f2937; --text:#e5e7eb; --muted:#9ca3af; --accent:#38bdf8; --accent2:#f59e0b; }
  * { box-sizing:border-box; font-family: 'Segoe UI', system-ui, sans-serif; }
  body { margin:0; background:var(--bg); color:var(--text); }
  header { padding:14px 24px; background:#0f172a; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; }
  header h1 { margin:0; font-size:18px; color:#f8fafc; }
  header .sub { font-size:12px; color:var(--muted); }
  .badge { padding:4px 10px; border-radius:999px; font-size:12px; font-weight:600; color:#0b1120; }
  .layout { display:grid; grid-template-columns:320px 1fr; gap:16px; padding:16px; max-width:1600px; margin:0 auto; }
  .panel { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px; }
  .panel h2 { margin:0 0 10px 0; font-size:14px; color:var(--accent); text-transform:uppercase; letter-spacing:0.6px; }
  .ctrl { margin-bottom:10px; }
  .ctrl label { display:flex; justify-content:space-between; font-size:12px; color:#cbd5e1; margin-bottom:3px; }
  .ctrl input[type=range] { width:100%; accent-color:var(--accent); }
  .ctrl select, .ctrl input[type=number] { width:100%; background:#0b1120; color:var(--text); border:1px solid #334155; border-radius:6px; padding:5px 8px; font-size:12px; }
  .btn { width:100%; padding:8px; border:none; border-radius:6px; background:linear-gradient(90deg,#0284c7,#0ea5e9); color:white; font-weight:600; cursor:pointer; font-size:13px; margin-top:6px; }
  .btn:hover { filter:brightness(1.1); }
  .btn-alt { background:linear-gradient(90deg,#d97706,#f59e0b); color:#0b1120; }
  .kpis { display:grid; grid-template-columns:repeat(4, 1fr); gap:10px; margin-bottom:14px; }
  .kpi { background:#0f172a; border:1px solid var(--border); border-radius:8px; padding:10px 12px; }
  .kpi .lbl { font-size:11px; color:var(--muted); text-transform:uppercase; }
  .kpi .val { font-size:20px; font-weight:700; color:#f8fafc; margin-top:2px; }
  .kpi .ci { font-size:11px; color:#38bdf8; margin-top:2px; }
  .charts { display:grid; grid-template-columns:1fr 1fr; gap:12px; margin-bottom:14px; }
  .chart-box { background:#0f172a; border:1px solid var(--border); border-radius:8px; padding:10px; }
  .chart-box h3 { margin:0 0 6px 0; font-size:12.5px; color:#cbd5e1; }
  canvas { width:100%; height:220px; display:block; }
  .phases-grid { display:grid; grid-template-columns:repeat(3, 1fr); gap:8px; }
  .ph-card { background:#0f172a; border:1px solid var(--border); border-radius:6px; padding:8px 10px; font-size:11.5px; }
  .ph-card strong { color:var(--accent); display:block; margin-bottom:2px; }
  .note { font-size:11px; color:#fbbf24; margin-top:4px; }
  hr { border:none; border-top:1px solid var(--border); margin:12px 0; }
</style>
</head>
<body>
<header>
  <div>
    <h1>Model C Al/Al<sub>2</sub>O<sub>3</sub> FGM Sandwich Plate — Simulation-Based Structural Design Emulator</h1>
    <div class="sub">Real-Time PyTorch Inference: 5-Seed Calibrated UQ + Hard-IC Dynamic ODE-PINNs + Touloukian Thermo-PINN + Gradient Inverse Design</div>
  </div>
  <div style="display:flex;align-items:center;gap:12px;">
    <span id="latencyBadge" style="font-size:12px;color:#94a3b8;">Latency: -- ms</span>
    <span id="oodBadge" class="badge" style="background:#10b981;">LOADING...</span>
    <div style="font-size:11px;color:#cbd5e1;margin-top:4px;">VERIFIED ENVELOPE: Model C a/h &ge; 10 (soft cores &ge; 20) | D/min(a,b) &le; 0.40 | SSSS-I &Delta;T<sub>hot</sub> &le; 50 K elastic (&le; 35 K for SF &ge; 1.5). Red/amber OOD &sigma; alarm routes design to live ANSYS verification.</div>
  </div>
</header>

<div class="layout">
  <div class="panel">
    <h2>1. Plate Geometry &amp; FGM Law</h2>
    <div class="ctrl"><label>Boundary Condition (BC)</label>
      <select id="BC"><option value="SSSS" selected>SSSS (Simply Supported)</option><option value="CCCC">CCCC (All Clamped)</option><option value="SCSC">SCSC</option><option value="CSCS">CSCS</option><option value="CFCF">CFCF</option><option value="CFFF">CFFF (Cantilever)</option></select>
    </div>
    <div class="ctrl"><label>Length a (mm) <span id="v_a">100</span></label><input type="range" id="a_mm" min="70" max="180" step="1" value="100"></div>
    <div class="ctrl"><label>Width b (mm) <span id="v_b">100</span></label><input type="range" id="b_mm" min="70" max="180" step="1" value="100"></div>
    <div class="ctrl"><label>Thickness h (mm) <span id="v_h">5.00</span></label><input type="range" id="h_mm" min="3.0" max="9.0" step="0.05" value="5.00"></div>
    <div class="ctrl"><label>FGM Core Fraction c<sub>f</sub> <span id="v_cf">0.60</span></label><input type="range" id="core_frac" min="0.20" max="0.80" step="0.01" value="0.60"></div>
    <div class="ctrl"><label>Power-Law Index n <span id="v_n">2.00</span></label><input type="range" id="n_grad" min="0.30" max="10.0" step="0.05" value="2.00"></div>
    <div class="ctrl"><label>Cut-Out Diameter D (mm) <span id="v_d">20.0</span></label><input type="range" id="d_hole_mm" min="0" max="55" step="0.5" value="20.0"></div>

    <hr>
    <h2>2. Mechanical, Shock &amp; Thermal Loads</h2>
    <div class="ctrl"><label>Transverse Load P (N) <span id="v_load">1000</span></label><input type="range" id="Load_N" min="100" max="5000" step="50" value="1000"></div>
    <div class="ctrl"><label>Shock Pulse Type</label>
      <select id="pulse"><option value="half_sine" selected>Half-Sine Blast Pulse</option><option value="step">Sudden Step Load</option><option value="triangular">Triangular Blast Wave</option></select>
    </div>
    <div class="ctrl"><label>Damping Ratio &zeta; <span id="v_z">0.020</span></label><input type="range" id="zeta" min="0.005" max="0.060" step="0.002" value="0.020"></div>
    <div class="ctrl"><label>Pulse Ratio t<sub>d</sub>/T<sub>1</sub> <span id="v_td">0.75</span></label><input type="range" id="td_ratio" min="0.25" max="2.00" step="0.05" value="0.75"></div>
    <div class="ctrl"><label>Thermal Heating Mode</label>
      <select id="Mode"><option value="gradient" selected>1D Conduction Barrier Gradient</option><option value="uniform">Uniform Thermal Rise</option></select>
    </div>
    <div class="ctrl"><label>Temperature Rise &Delta;T (K) <span id="v_dt">200</span></label><input type="range" id="dT_K" min="0" max="450" step="5" value="200"></div>

    <hr>
    <h2>3. Live Gradient Inverse Design</h2>
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;">
      <div class="ctrl"><label>Target f<sub>1</sub>* (Hz)</label><input type="number" id="inv_f1" value="4000" min="1800" max="8500" step="100"></div>
      <div class="ctrl"><label>Min Buckling SF &lambda;<sub>cr</sub></label><input type="number" id="inv_sf" value="5.0" min="2.0" max="12.0" step="0.5"></div>
    </div>
    <button class="btn btn-alt" id="invBtn" onclick="runInverse()">Optimize Min-Mass Plate &amp; Apply</button>
    <div id="invOut" class="note"></div>
  </div>

  <div>
    <div class="kpis">
      <div class="kpi"><div class="lbl">Room Frequency f<sub>1</sub> (5-Seed UQ)</div><div class="val" id="k_f1">--</div><div class="ci" id="k_f1_ci">95% CI: --</div></div>
      <div class="kpi"><div class="lbl">Static w<sub>max</sub> &amp; Shock Peak</div><div class="val" id="k_w">--</div><div class="ci" id="k_w_ci">DAF: --</div></div>
      <div class="kpi"><div class="lbl">Dual-Skin Stress (&sigma;<sub>top</sub> / &sigma;<sub>bot</sub>)</div><div class="val" id="k_st">--</div><div class="ci" id="k_st_ci">95% UCB: --</div></div>
      <div class="kpi"><div class="lbl">Hot f<sub>1</sub>(&Delta;T) &amp; Thermal Buckling</div><div class="val" id="k_th">--</div><div class="ci" id="k_th_ci">Mass: --</div></div>
    </div>
    <div id="thNote" class="note" style="margin-bottom:8px;"></div>

    <div class="charts">
      <div class="chart-box"><h3>(a) Universal ODE-PINN Transient Shock Response w(t)</h3><canvas id="cShock" width="520" height="220"></canvas></div>
      <div class="chart-box"><h3>(b) Harmonic FRF |H(f)| — Room (Cyan) vs. Hot &Delta;T (Orange)</h3><canvas id="cFRF" width="520" height="220"></canvas></div>
      <div class="chart-box"><h3>(c) Thermal Frequency Softening f<sub>1</sub>(&Delta;T) &amp; Operating Point</h3><canvas id="cThermo" width="520" height="220"></canvas></div>
      <div class="chart-box"><h3>(d) 28-Layer E(z) Stiffness (Cyan) &amp; 1D Conduction T(z) (Red)</h3><canvas id="cProf" width="520" height="220"></canvas></div>
    </div>

    <div class="panel">
      <h2>Verified Phase 1&ndash;5 Engineering Benchmarks (Live ANSYS Audited)</h2>
      <div class="phases-grid" id="phasesGrid"></div>
    </div>
  </div>
</div>

<script>
const ids = ["BC","a_mm","b_mm","h_mm","core_frac","n_grad","d_hole_mm","Load_N","pulse","zeta","td_ratio","Mode","dT_K"];
let timer = null;

function drawLineChart(canvasId, series, opts) {
  const cv = document.getElementById(canvasId), ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height, pad = {l:52, r:16, t:14, b:30};
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#0b1120"; ctx.fillRect(0, 0, W, H);

  let xs = series[0].x, xmin = Math.min(...xs), xmax = Math.max(...xs);
  let ymin = Infinity, ymax = -Infinity;
  series.forEach(s => s.y.forEach(v => { if(v<ymin) ymin=v; if(v>ymax) ymax=v; }));
  if(opts.ymin !== undefined) ymin = opts.ymin;
  if(Math.abs(ymax - ymin) < 1e-6) { ymin -= 1; ymax += 1; }
  const ypad = 0.08 * (ymax - ymin); ymin = opts.ymin !== undefined ? opts.ymin : ymin - ypad; ymax += ypad;

  const px = x => pad.l + (x - xmin) / (xmax - xmin + 1e-12) * (W - pad.l - pad.r);
  const py = y => H - pad.b - (y - ymin) / (ymax - ymin + 1e-12) * (H - pad.t - pad.b);

  ctx.strokeStyle = "#1e293b"; ctx.lineWidth = 1;
  for(let i=0;i<=4;i++){
    let yv = ymin + i*(ymax-ymin)/4, yy = py(yv);
    ctx.beginPath(); ctx.moveTo(pad.l, yy); ctx.lineTo(W-pad.r, yy); ctx.stroke();
    ctx.fillStyle = "#94a3b8"; ctx.font = "10px Segoe UI"; ctx.textAlign = "right";
    ctx.fillText(yv.toFixed(opts.ydec ?? 1), pad.l-6, yy+3);
  }
  for(let i=0;i<=4;i++){
    let xv = xmin + i*(xmax-xmin)/4, xx = px(xv);
    ctx.fillStyle = "#94a3b8"; ctx.font = "10px Segoe UI"; ctx.textAlign = "center";
    ctx.fillText(xv.toFixed(opts.xdec ?? 1), xx, H-12);
  }
  ctx.fillStyle = "#cbd5e1"; ctx.font = "10.5px Segoe UI"; ctx.textAlign = "center";
  ctx.fillText(opts.xlabel || "", (pad.l + W - pad.r)/2, H-2);

  series.forEach(s => {
    ctx.strokeStyle = s.color; ctx.lineWidth = s.width || 2;
    ctx.setLineDash(s.dash || []);
    ctx.beginPath();
    s.x.forEach((xv, i) => { const x = px(xv), y = py(s.y[i]); i===0 ? ctx.moveTo(x,y) : ctx.lineTo(x,y); });
    ctx.stroke();
    ctx.setLineDash([]);
  });
  if(opts.dot){
    ctx.fillStyle = opts.dot.color; ctx.beginPath();
    ctx.arc(px(opts.dot.x), py(opts.dot.y), 5, 0, Math.PI*2); ctx.fill();
    ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.5; ctx.stroke();
  }
}

function drawDualProfile(canvasId, z, E, T) {
  const cv = document.getElementById(canvasId), ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height, pad = {l:50, r:48, t:14, b:30};
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#0b1120"; ctx.fillRect(0, 0, W, H);
  const zmin = Math.min(...z), zmax = Math.max(...z);
  const Emin = 50, Emax = 400, Tmin = 290, Tmax = Math.max(350, Math.max(...T) + 20);
  const py = zv => H - pad.b - (zv - zmin)/(zmax - zmin + 1e-12)*(H - pad.t - pad.b);
  const pxE = ev => pad.l + (ev - Emin)/(Emax - Emin)*(W - pad.l - pad.r);
  const pxT = tv => pad.l + (tv - Tmin)/(Tmax - Tmin)*(W - pad.l - pad.r);

  ctx.strokeStyle = "#1e293b"; ctx.lineWidth = 1;
  for(let i=0;i<=4;i++){
    let zv = zmin + i*(zmax-zmin)/4, yy = py(zv);
    ctx.beginPath(); ctx.moveTo(pad.l, yy); ctx.lineTo(W-pad.r, yy); ctx.stroke();
    ctx.fillStyle = "#94a3b8"; ctx.font = "10px Segoe UI"; ctx.textAlign = "right";
    ctx.fillText(zv.toFixed(1)+" mm", pad.l-5, yy+3);
  }
  ctx.strokeStyle = "#38bdf8"; ctx.lineWidth = 2.2; ctx.beginPath();
  z.forEach((zv,i)=>{ i===0 ? ctx.moveTo(pxE(E[i]), py(zv)) : ctx.lineTo(pxE(E[i]), py(zv)); }); ctx.stroke();

  ctx.strokeStyle = "#ef4444"; ctx.lineWidth = 2.2; ctx.setLineDash([5,3]); ctx.beginPath();
  z.forEach((zv,i)=>{ i===0 ? ctx.moveTo(pxT(T[i]), py(zv)) : ctx.lineTo(pxT(T[i]), py(zv)); }); ctx.stroke();
  ctx.setLineDash([]);

  ctx.fillStyle = "#38bdf8"; ctx.font = "10.5px Segoe UI"; ctx.textAlign = "left";
  ctx.fillText("E(z): 70 -> 380 GPa", pad.l, H-8);
  ctx.fillStyle = "#ef4444"; ctx.textAlign = "right";
  ctx.fillText("T(z): " + Math.min(...T).toFixed(0) + " -> " + Math.max(...T).toFixed(0) + " K", W-pad.r, H-8);
}

function readCfg() {
  const c = {};
  ids.forEach(id => {
    const el = document.getElementById(id);
    c[id] = (el.tagName === "SELECT") ? el.value : parseFloat(el.value);
  });
  document.getElementById("v_a").textContent = c.a_mm.toFixed(0);
  document.getElementById("v_b").textContent = c.b_mm.toFixed(0);
  document.getElementById("v_h").textContent = c.h_mm.toFixed(2);
  document.getElementById("v_cf").textContent = c.core_frac.toFixed(2);
  document.getElementById("v_n").textContent = c.n_grad.toFixed(2);
  document.getElementById("v_d").textContent = c.d_hole_mm.toFixed(1);
  document.getElementById("v_load").textContent = c.Load_N.toFixed(0);
  document.getElementById("v_z").textContent = c.zeta.toFixed(3);
  document.getElementById("v_td").textContent = c.td_ratio.toFixed(2);
  document.getElementById("v_dt").textContent = c.dT_K.toFixed(0);
  return c;
}

async function updateTwin() {
  const cfg = readCfg();
  const res = await fetch("/api/predict", { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(cfg) });
  const d = await res.json();

  document.getElementById("latencyBadge").textContent = `PyTorch Latency: ${d.latency_ms} ms`;
  const ob = document.getElementById("oodBadge");
  if (d.gate && !d.gate.accepted) {
    ob.textContent = `REJECTED: ${d.gate.violations[0]}`;
    ob.style.background = d.ood.color;
    document.getElementById("thNote").textContent = d.error;
    return;
  }
  ob.textContent = `${d.ood.status} (max sigma=${d.ood.max_sigma_pct}%)`;
  ob.style.background = d.ood.color;

  document.getElementById("k_f1").textContent = `${d.mech.f1_Hz.toFixed(1)} Hz`;
  document.getElementById("k_f1_ci").textContent = `95% CI: [${d.mech.f1_lcb95.toFixed(0)}, ${d.mech.f1_ucb95.toFixed(0)}] Hz`;
  document.getElementById("k_w").textContent = `${d.mech.w_um.toFixed(2)} um`;
  document.getElementById("k_w_ci").textContent = `Shock Peak: ${d.dynamic.w_dyn_peak_um.toFixed(2)} um (DAF ${d.dynamic.daf_peak.toFixed(2)}x)`;
  document.getElementById("k_st").textContent = `${d.mech.s_top_MPa.toFixed(1)} / ${d.mech.s_bot_MPa.toFixed(1)} MPa`;
  document.getElementById("k_st_ci").textContent = `Top 95% UCB: ${d.mech.s_top_ucb95.toFixed(1)} MPa | Strain: ${d.mech.strain_ue.toFixed(0)} ue`;
  document.getElementById("k_th").textContent = `${d.thermo.f1_T_Hz.toFixed(0)} Hz | dTcr ${d.thermo.dT_cr_K.toFixed(0)} K`;
  document.getElementById("k_th_ci").textContent = `Bowing: ${d.thermo.w_th_um === null ? "N/A (not predicted)" : d.thermo.w_th_um.toFixed(1) + " um"} | Mass: ${d.mass_g.toFixed(1)} g`;
  document.getElementById("thNote").textContent = d.thermo.note;

  drawLineChart("cShock", [{x:d.dynamic.t_ms, y:d.dynamic.w_dyn_um, color:"#38bdf8"}], {xlabel:"Time t (ms) — Deflection (um)", xdec:2, ydec:1});
  drawLineChart("cFRF", [
    {x:d.dynamic.f_frf_Hz, y:d.dynamic.h_cold, color:"#38bdf8"},
    {x:d.dynamic.f_frf_Hz, y:d.dynamic.h_hot, color:"#f59e0b", dash:[5,3]}
  ], {xlabel:"Excitation Frequency f (Hz) — Dynamic Amplification |H(f)|", ymin:0, xdec:0, ydec:1});
  drawLineChart("cThermo", [{x:d.thermo.dT_grid, y:d.thermo.f1_curve, color:"#10b981"}], {
    xlabel:"Temperature Rise dT (K) — Prestressed f1 (Hz)", ymin:0, xdec:0, ydec:0,
    dot:{x:d.thermo.dT_K, y:d.thermo.f1_T_Hz, color:"#f59e0b"}
  });
  drawDualProfile("cProf", d.profile.z_mm, d.profile.E_GPa, d.profile.T_K);
}

async function runInverse() {
  const btn = document.getElementById("invBtn"), out = document.getElementById("invOut");
  btn.disabled = true; out.textContent = "Optimizing through coupled PINNs...";
  const cfg = readCfg();
  const res = await fetch("/api/inverse", {
    method:"POST", headers:{"Content-Type":"application/json"},
    body:JSON.stringify({
      target_f1_Hz: parseFloat(document.getElementById("inv_f1").value),
      min_dT_cr_K: parseFloat(document.getElementById("inv_sf").value) * Math.max(cfg.dT_K, 35.0),
      dT_K: cfg.dT_K, h_conv_Wm2K: cfg.h_conv_Wm2K, d_hole_mm: cfg.d_hole_mm, BC: cfg.BC, a_mm: cfg.a_mm, b_mm: cfg.b_mm
    })
  });
  const r = await res.json();
  if (r.h_mm !== undefined) {
    document.getElementById("h_mm").value = r.h_mm;
    document.getElementById("core_frac").value = r.core_frac;
    document.getElementById("n_grad").value = r.n_grad;
  }
  out.textContent = r.error ? `[${r.status}] ${r.error}` : `[${r.status}] ${r.elapsed_s}s: h=${r.h_mm}mm, cf=${r.core_frac}, n=${r.n_grad} | f1=${r.pred_f1_Hz}Hz | SF_Al=${r.SF_Al} | dTcr=${r.pred_dT_cr_K}K`;
  btn.disabled = false;
  updateTwin();
}

async function loadSummary() {
  const res = await fetch("/api/summary");
  const s = await res.json();
  document.getElementById("phasesGrid").innerHTML = s.phases.map(p =>
    `<div class="ph-card"><strong>${p.phase}: ${p.title}</strong>${p.headline}</div>`
  ).join("");
}

ids.forEach(id => document.getElementById(id).addEventListener("input", () => {
  clearTimeout(timer); timer = setTimeout(updateTwin, 35);
}));
loadSummary();
updateTwin();
</script>
</body>
</html>
"""


def make_handler(engine: ModelCDigitalTwinEngine):
    class TwinHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, obj, code=200):
            data = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/" or path == "/index.html":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/api/summary":
                self._send_json(engine.verified_summary())
            else:
                self.send_error(404)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            payload = json.loads(raw)
            path = urlparse(self.path).path
            if path == "/api/predict":
                self._send_json(engine.predict(payload))
            elif path == "/api/inverse":
                self._send_json(engine.inverse_design(payload))
            else:
                self.send_error(404)

    return TwinHandler


def run_self_test(engine=None):
    print("=== ASME V&V 10 SIMULATION-BASED STRUCTURAL DESIGN EMULATOR SELF-TEST ===")
    if engine is None:
        engine = ModelCDigitalTwinEngine()
    print(f"  Loaded SHA-256 verified weights_only=True bundles (10-boot AL + Ceramic s1 + Feasible Thermo + 3 ODE-PINNs) in {engine.load_time_s:.2f} s")

    # 1. Verified interior baseline at dT=35 K (SF >= 1.5 window)
    r_base = engine.predict({"a_mm": 100, "b_mm": 100, "h_mm": 5.0, "core_frac": 0.60, "n_grad": 2.0,
                             "d_hole_mm": 20.0, "BC": "SSSS", "Load_N": 1000.0, "dT_K": 35.0, "h_conv_Wm2K": 1000.0,
                             "pulse": "half_sine", "td_ratio": 0.75, "zeta": 0.02})
    assert r_base["gate"]["accepted"], f"Baseline rejected: {r_base['gate']}"
    assert r_base["thermo"]["w_th_um"] is None, "Thermal displacement must be None (not 0.0)!"
    print(f"  [Baseline Model C] Latency={r_base['latency_ms']:.1f} ms | Gate={'ACCEPTED' if r_base['gate']['accepted'] else 'REJECTED'} | Status={r_base['ood']['status']} (max_sig={r_base['ood']['max_sigma_pct']}%)")
    print(f"     Mech : f1={r_base['mech']['f1_Hz']:.1f} Hz [{r_base['mech']['f1_lcb95']:.0f}, {r_base['mech']['f1_ucb95']:.0f}] | w={r_base['mech']['w_um']:.2f} um | s1_cer_ub={r_base['mech']['s1_cer_ucb95']:.2f} MPa")
    print(f"     FRF  : 2-Mode Approx (ratio={r_base['dynamic']['higher_mode_ratio']:.3f}x -> {r_base['dynamic']['f6_Hz']:.0f} Hz) | Half-Sine DAF={r_base['dynamic']['daf_peak']:.3f}x")
    print(f"     Therm: f1(35K)={r_base['thermo']['f1_T_Hz']:.1f} Hz | dT_cr={r_base['thermo']['dT_cr_K']:.0f} K | w_th={r_base['thermo']['w_th_um']} | SF_Al(T)={r_base['safety']['SF_Al']:.2f} | SF_Cer(s1)={r_base['safety']['SF_Cer']:.1f}")
    r_incompat = engine.predict({"a_mm": 100.0, "b_mm": 100.0, "h_mm": 5.0, "core_frac": 0.60, "n_grad": 2.0, "d_hole_mm": 20.0, "BC": "CCCC", "Load_N": 1000.0, "dT_K": 35.0})
    assert r_incompat["safety"]["SF_Al"] is None and r_incompat["safety"]["superposition_status"] == "INCOMPATIBLE_BC_REFUSED"
    print("  [BC Compat Guard ] Refused incompatible CCCC mech + SSSS-I thermal superposition cleanly.")
    r_bad = engine.predict({"a_mm": 100.0, "b_mm": 100.0, "h_mm": 2.0, "core_frac": 0.60, "n_grad": 2.0, "d_hole_mm": 65.0, "BC": "CCCC", "Load_N": 1000.0, "dT_K": 250.0, "zeta": 0.50})
    assert not r_bad["gate"]["accepted"], "Hard domain gate failed to reject OOD query!"
    print(f"  [Hard Domain Gate] Rejected unsupported input with {len(r_bad['gate']['violations'])} violations (no silent clipping).")
    r_inv = engine.inverse_design({"target_f1_Hz": 4000.0, "d_hole_mm": 20.0, "BC": "SSSS", "a_mm": 100.0, "b_mm": 100.0, "dT_K": 35.0, "min_dT_cr_K": 150.0})
    assert r_inv["accepted"] and r_inv["status"] == "SCREENED_FEASIBLE", f"Feasible inverse failed: {r_inv}"
    print(f"  [SF>=1.5 Inverse ] {r_inv['status']} in {r_inv['elapsed_s']:.2f} s -> h={r_inv['h_mm']} mm, cf={r_inv['core_frac']}, n={r_inv['n_grad']} | f1={r_inv['pred_f1_Hz']} Hz | SF_Al(T)={r_inv['SF_Al']:.2f} | dTcr={r_inv['pred_dT_cr_K']:.0f} K")
    r_inf = engine.inverse_design({"target_f1_Hz": 4000.0, "d_hole_mm": 20.0, "BC": "SSSS", "a_mm": 100.0, "b_mm": 100.0, "dT_K": 35.0, "min_dT_cr_K": 900.0})
    assert (not r_inf["accepted"]) and r_inf["status"] == "INFEASIBLE_CANDIDATE", f"False acceptance on impossible dT_cr: {r_inf}"
    print(f"  [Strict PostCheck] Rejected impossible min_dT_cr=900 K as {r_inf['status']} ({len(r_inf['failed_constraints'])} violation).")
    s = engine.verified_summary()
    print(f"  [Verified Ledger ] {len(s['phases'])} audited phases | {len(s['figures'])} figures in paper_figures/")
    print("Self-test PASSED cleanly (100% ANSYS-free, weights_only=True).")


if __name__ == "__main__":
    engine = ModelCDigitalTwinEngine()
    if "--self-test" in sys.argv:
        run_self_test(engine)
        sys.exit(0)

    port = 8050
    url = f"http://127.0.0.1:{port}"
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(engine))
    print(f"=== Model C Simulation-Based Structural Design Emulator Running at {url} ===")
    print("Press Ctrl+C in this terminal to stop the server.")
    threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDigital Twin server stopped cleanly.")
        server.server_close()