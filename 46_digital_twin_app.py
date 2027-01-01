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
import fgmplate as _fp

# ---- Public-deployment guards (HF Spaces / Docker) ----
MAX_BODY_BYTES = 64 * 1024
SOLVER_SLOTS = threading.BoundedSemaphore(int(os.environ.get("FGM_SOLVER_SLOTS", "2")))
SOLVER_QUEUE_TIMEOUT_S = float(os.environ.get("FGM_SOLVER_QUEUE_TIMEOUT_S", "60"))
SOLVER_LIMITS = {
    "a_b_mm": (10.0, 2000.0),      # plate edge lengths
    "h_mm": (0.5, 100.0),
    "min_ab_over_h": (5.0, 200.0), # FSDT/Layerwise verified range (exact-3D benchmarks a/h 4-100)
    "aspect_max": 5.0,
    "n_grad_max": 50.0,
    "load_N_max": 1.0e6,
    "dT_K_max": 600.0,
    "n_sector": (4, 24), "n_radial": (3, 18), "n_dyn_modes": (1, 12),
}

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
        if "mahalanobis_gate" not in mm:
            raise RuntimeError("Fatal: mahalanobis_gate missing from mech_al_10boot_meta.json")
        self.q_conf = np.asarray(mm["q_conf"], dtype=np.float64)
        self.q_conf_lo = np.asarray(mm.get("q_conf_lo", mm["q_conf"]), dtype=np.float64)
        self.q_conf_hi = np.asarray(mm.get("q_conf_hi", mm["q_conf"]), dtype=np.float64)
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
        lcb = np.maximum(mean_p - self.q_conf_lo[None, :] * std_p, 1e-9)
        ucb = mean_p + self.q_conf_hi[None, :] * std_p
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
                "error": "Input rejected by fail-closed domain gate (no silent clipping). Route design to solver tier.",
            }

        a_mm = float(req.get("a_mm", 100.0))
        b_mm = float(req.get("b_mm", 100.0))
        h_mm = float(req.get("h_mm", 5.0))
        cf = float(req.get("core_frac", 0.60))
        n_g = float(req.get("n_grad", 2.0))
        d_mm = float(req.get("d_hole_mm", 20.0))
        bc = str(req.get("BC", "SSSS"))
        load_N = float(req.get("Load_N", 1000.0))
        zeta = float(req.get("zeta", 0.02))
        pulse = str(req.get("pulse", "half_sine"))
        td_ratio = float(req.get("td_ratio", 0.75))
        dT_K = float(req.get("dT_K", 0.0))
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
        cer_t_ub = float(s1_ucb[0])
        al_mech_ub = float(ucb_p[0, 3])

        mean_sig = float(np.mean(sig_pct[0]))
        max_sig = float(max(np.max(sig_pct[0]), s1_sig[0]))
        if not gate["accepted"]:
            ood_status, ood_color = "UNSUPPORTED EXTRAPOLATION (FORCED)", "#ef4444"
        elif max_sig <= 1.5 * self.ood_green_thr and len(gate["cautions"]) == 0:
            ood_status, ood_color = "IN-DISTRIBUTION (PGRS SCREENED)", "#10b981"
        elif max_sig <= 2.0 * self.ood_warn_thr:
            ood_status, ood_color = "BOUNDARY CAUTION (ROUTE TO SOLVER)", "#f59e0b"
        else:
            ood_status, ood_color = "HIGH TARGET UQ (ROUTE TO SOLVER)", "#ef4444"

        sy_al_rt = _cfg.MATERIAL_LIMITS["Al_yield_MPa"]
        s_cer_mean = _cfg.MATERIAL_LIMITS["Al2O3_tensile_MPa"]
        al_mech_util = al_mech_ub / sy_al_rt
        cer_mech_util = cer_t_ub / s_cer_mean
        th_note = (
            "PGRS thermal surrogate FROZEN (Phase 0 D5); click Confirm Plate with fgmplate Solver "
            "or run Live Thermo Inverse for ANSYS-free nonlinear k(T) FE + Mori-Tanaka phase safety factors. "
            "Face stress ratios reflect room-temperature mechanical loading only (never label nominal stresses safe)."
        )

        layers_rt = _cfg.build_modelC_layers(h_mm * 1e-3, cf, n_g)
        z_prof_mm = [0.5 * (zb + zt) * 1e3 for zb, zt, *_ in layers_rt]
        E_prof_GPa = [E / 1e9 for _, _, E, *_ in layers_rt]
        T_prof_K = [_cfg.T_REF_K for _ in layers_rt]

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
        f_frf = np.linspace(max(100.0, 0.1 * f1_Hz), f1_Hz * (f_hi_ratio + 0.5), 260)
        h_cold = ec.compute_two_mode_frf(f1_Hz, zeta, f_frf, a_mm=a_mm, b_mm=b_mm, bc=bc)

        return {
            "latency_ms": round((time.time() - t0) * 1000.0, 2),
            "mass_g": round(mass_g, 2),
            "provenance": {
                "surrogate_type": "physics_guided_residual_surrogate_PGRS",
                "bc_mechanical": "SSSS-M (movable)" if bc == "SSSS" else bc,
                "calibration": "frozen_disjoint_split_conformal_one_sided",
            },
            "gate": gate,
            "ood": {"status": ood_status, "color": ood_color, "mean_sigma_pct": round(mean_sig, 2), "max_sigma_pct": round(max_sig, 2)},
            "face_screening": {
                "scope": "mechanical_faces_only_room_temp",
                "thermal_status": "FROZEN_PENDING_PHASE6_REBUILD",
                "Al_bot_vm_ucb95_MPa": round(al_mech_ub, 2),
                "Al_yield_ref_MPa": round(sy_al_rt, 1),
                "Al_mech_utilization": round(al_mech_util, 4),
                "Cer_top_s1_ucb95_MPa": round(cer_t_ub, 2),
                "Cer_mean_tensile_ref_MPa": round(s_cer_mean, 1),
                "Cer_mech_utilization": round(cer_mech_util, 4),
                "Cer_metric": "explicit_max_principal_s1_frozen_conformal_ucb95",
                "note": "Nominal elastic face stresses only; not a certification or core-delamination pass.",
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
                "status": "FROZEN_PENDING_PHASE6_REBUILD",
                "bc_used": None, "note": th_note, "dT_K": dT_K, "h_conv_Wm2K": h_conv,
                "f1_T_Hz": None, "dT_cr_K": None, "w_th_um": None,
                "s_top_th_MPa": None, "s_al_th_MPa": None, "safety_margin_K": None,
                "dT_grid": [], "f1_curve": [],
            },
            "dynamic": {
                "pulse": pulse, "zeta": zeta, "td_ratio": td_ratio, "T1_ms": round(T1_ms, 4),
                "f6_Hz": round(f6_Hz, 1), "higher_mode_ratio": round(f_hi_ratio, 3),
                "frf_model": "analytical_2mode_approximation_fixed_alpha6",
                "frf_caveat": "Uses fixed baseline modal participation alpha6=0.02616; per-design modal basis scheduled for Phase 1.",
                "daf_peak": round(daf_peak, 3), "w_dyn_peak_um": round(w_dyn_peak, 3),
                "t_ms": [round(float(v), 4) for v in t_ms],
                "w_dyn_um": [round(float(v), 3) for v in w_dyn_um],
                "f_frf_Hz": [round(float(v), 1) for v in f_frf],
                "h_cold": [round(float(v), 3) for v in h_cold],
                "h_hot": [],
            },
            "profile": {
                "z_mm": [round(v, 3) for v in z_prof_mm],
                "E_GPa": [round(v, 2) for v in E_prof_GPa],
                "T_K": [round(v, 2) for v in T_prof_K],
            },
        }

    def confirm_with_solver(self, req: dict) -> dict:
        """
        Phase 2-4B live ANSYS-free physics verification via fgmplate:
          - Room-temperature (dT_K == 0): static bending, 4-mode free vibration, Barlow nodal face
            stresses (Tier 1a/1b), linear uniaxial buckling N_cr,1..4, and 8-mode modal FRF/shock.
          - Elevated temperature (dT_K > 0, Model C): 1D nonlinear k(z,T) conduction, coupled Q8 SRI
            thermomechanical bending/prestress, prestressed f1(T), thermal buckling dT_cr (plus
            optional fixed-point T-updated dT_cr), and Mori-Tanaka phase-level safety factors.
        Fails closed on NaN/Inf, negative dT_K, invalid geometry/damping/h_conv, or unsupported BCs.
        """
        t0 = time.time()
        try:
            model = str(req.get("model", "ModelC"))
            a_mm = float(req.get("a_mm", 100.0))
            b_mm = float(req.get("b_mm", 100.0))
            h_mm = float(req.get("h_mm", 5.0))
            cf = float(req.get("core_frac", 0.60))
            n_g = float(req.get("n_grad", 2.0))
            d_mm = float(req.get("d_hole_mm", 20.0))
            bc = str(req.get("BC", "SSSS"))
            load_N = float(req.get("Load_N", 1000.0))
            dT_K = float(req.get("dT_K", 0.0))
            h_conv = float(req.get("h_conv_Wm2K", 1000.0))
            thermal_mode = str(req.get("thermal_mode", req.get("Mode", "convective"))).lower()
            inplane_restraint = str(req.get("inplane_restraint", "immovable")).lower()
            updated_buckling = bool(req.get("updated_buckling", False))
            min_phase_sf = float(req.get("min_phase_sf", 1.50))
            e_core_mpa = float(req.get("e_core_mpa", 500.0))
            zeta = float(req.get("zeta", 0.02))
            td_ratio = float(req.get("td_ratio", 0.50))
            tier_req = str(req.get("tier", "auto"))
            n_sector = int(req.get("n_sector", 8))
            n_radial = int(req.get("n_radial", 6))
            include_buckling = bool(req.get("include_buckling", True))
            include_dynamics = bool(req.get("include_dynamics", True))
            n_dyn_modes = int(req.get("n_dyn_modes", 8))
        except (TypeError, ValueError) as exc:
            return {"accepted": False, "status": "REJECTED_INPUT", "error": f"Non-numeric solver input: {exc}"}

        if not ec._all_finite(a_mm, b_mm, h_mm, cf, n_g, d_mm, load_N, dT_K, h_conv, min_phase_sf, e_core_mpa, zeta, td_ratio):
            return {"accepted": False, "status": "REJECTED_INPUT", "error": "Non-finite solver input (NaN/Inf)."}
        if dT_K < -1e-9:
            return {"accepted": False, "status": "REJECTED_INPUT", "error": f"Negative dT_K={dT_K} K not modeled (T >= 300 K only)."}
        if bc not in ("SSSS", "CCCC", "SCSC", "CSCS", "CFCF", "CFFF"):
            return {"accepted": False, "status": "REJECTED_INPUT", "error": f"Unsupported BC '{bc}'."}
        if a_mm <= 0.0 or b_mm <= 0.0 or h_mm <= 0.0 or load_N < 0.0:
            return {"accepted": False, "status": "REJECTED_INPUT", "error": "Geometry (a, b, h) must be positive and Load_N >= 0."}
        if dT_K <= 1e-6 and load_N <= 0.0:
            return {"accepted": False, "status": "REJECTED_INPUT", "error": "Mechanical Load_N must be positive when dT_K == 0."}
        if d_mm < 0.0 or d_mm >= 0.90 * min(a_mm, b_mm):
            return {"accepted": False, "status": "REJECTED_INPUT", "error": f"Invalid hole diameter d_hole_mm={d_mm} for ({a_mm}x{b_mm}) mm plate."}
        if not (0.0 <= cf <= 0.95) or n_g < 0.0:
            return {"accepted": False, "status": "REJECTED_INPUT", "error": f"Invalid layup (core_frac={cf}, n_grad={n_g})."}
        if not (0.0 < zeta < 1.0) or td_ratio <= 0.0:
            return {"accepted": False, "status": "REJECTED_INPUT", "error": f"Invalid dynamics params (zeta={zeta}, td_ratio={td_ratio})."}
        lim = SOLVER_LIMITS
        min_ab = min(a_mm, b_mm)
        if not (lim["a_b_mm"][0] <= a_mm <= lim["a_b_mm"][1] and lim["a_b_mm"][0] <= b_mm <= lim["a_b_mm"][1]):
            return {"accepted": False, "status": "REJECTED_INPUT", "error": f"Edge lengths must lie in {lim['a_b_mm']} mm."}
        if not (lim["h_mm"][0] <= h_mm <= lim["h_mm"][1]):
            return {"accepted": False, "status": "REJECTED_INPUT", "error": f"Thickness must lie in {lim['h_mm']} mm."}
        if not (lim["min_ab_over_h"][0] <= min_ab / h_mm <= lim["min_ab_over_h"][1]):
            return {"accepted": False, "status": "REJECTED_INPUT", "error": f"min(a,b)/h={min_ab / h_mm:.1f} outside solver range {lim['min_ab_over_h']}."}
        if max(a_mm, b_mm) / min_ab > lim["aspect_max"]:
            return {"accepted": False, "status": "REJECTED_INPUT", "error": f"Aspect ratio above {lim['aspect_max']}."}
        if n_g > lim["n_grad_max"] or load_N > lim["load_N_max"] or dT_K > lim["dT_K_max"]:
            return {"accepted": False, "status": "REJECTED_INPUT", "error": "n_grad, Load_N or dT_K above the supported range."}
        if not (lim["n_sector"][0] <= n_sector <= lim["n_sector"][1] and lim["n_radial"][0] <= n_radial <= lim["n_radial"][1]
                and lim["n_dyn_modes"][0] <= n_dyn_modes <= lim["n_dyn_modes"][1]):
            return {"accepted": False, "status": "REJECTED_INPUT", "error": "Mesh/mode controls outside the supported range."}

        a_m, b_m, h_m, d_m = a_mm * 1e-3, b_mm * 1e-3, h_mm * 1e-3, d_mm * 1e-3

        # ----------------------------------------------------------------------
        # LIVE THERMOMECHANICAL PATH (dT_K > 0) via fgmplate.solve_thermo_fe
        # ----------------------------------------------------------------------
        if dT_K > 1e-6:
            if model != "ModelC":
                return {"accepted": False, "status": "REJECTED_INPUT", "error": f"Live thermomechanical solver supports ModelC only (got {model})."}
            if h_conv <= 0.0:
                return {"accepted": False, "status": "REJECTED_INPUT", "error": f"h_conv_Wm2K must be positive (got {h_conv})."}
            if thermal_mode not in ("convective", "gradient", "uniform"):
                return {"accepted": False, "status": "REJECTED_INPUT", "error": f"Unsupported thermal_mode '{thermal_mode}'. Use convective, gradient, or uniform."}
            if inplane_restraint not in ("immovable", "movable"):
                return {"accepted": False, "status": "REJECTED_INPUT", "error": f"Unsupported inplane_restraint '{inplane_restraint}'. Use immovable or movable."}

            th_res = _fp.solve_thermo_fe(
                a_m=a_m, b_m=b_m, h_m=h_m, core_frac=cf, n_grad=n_g, d_hole_m=d_m,
                bc=bc, inplane_restraint=inplane_restraint, dT_K=dT_K,
                thermal_mode=thermal_mode, h_conv=h_conv, mech_load_N=load_N,
                law="voigt", strain_mode="integral", n_core=20,
                n_sector=n_sector, n_radial=n_radial, n_modes=4, run_buckle=True,
            )
            # Cold reference f1(0) under the same restraint for the f1(dT) softening curve
            th_cold = _fp.solve_thermo_fe(
                a_m=a_m, b_m=b_m, h_m=h_m, core_frac=cf, n_grad=n_g, d_hole_m=d_m,
                bc=bc, inplane_restraint=inplane_restraint, dT_K=0.0,
                thermal_mode=thermal_mode, h_conv=h_conv, mech_load_N=0.0,
                law="voigt", strain_mode="integral", n_core=20,
                n_sector=n_sector, n_radial=n_radial, n_modes=1, run_buckle=False,
            )

            dT_cr_upd = None
            if updated_buckling and inplane_restraint == "immovable":
                upd = _fp.solve_updated_thermal_buckling(
                    a_m=a_m, b_m=b_m, h_m=h_m, core_frac=cf, n_grad=n_g, d_hole_m=d_m,
                    bc=bc, inplane_restraint=inplane_restraint, dT_init_K=dT_K,
                    thermal_mode=thermal_mode, h_conv=h_conv, strain_mode="integral",
                    n_sector=n_sector, n_radial=n_radial,
                )
                if upd.get("converged"):
                    dT_cr_upd = upd["dT_cr_K"]

            prof = _fp.solve_1d_temperature_profile(
                h_m, cf, n_g, dT_K, mode=thermal_mode, h_conv=h_conv, n_core=20, strain_mode="integral"
            )
            z_prof_mm = [round(l["z_mid"] * 1e3, 3) for l in prof["layers_thermo"]]
            E_prof_GPa = [round(l["E_Pa"] / 1e9, 2) for l in prof["layers_thermo"]]
            T_prof_K = [round(l["T_K"], 2) for l in prof["layers_thermo"]]

            f1_0 = float(th_cold["f1_T_Hz"])
            f1_T = float(th_res["f1_T_Hz"])
            dT_cr_ref = dT_cr_upd if dT_cr_upd is not None else th_res["dT_cr_implied_K"]
            dT_max_plot = max(dT_K * 1.25, 65.0)
            if dT_cr_ref is not None:
                dT_max_plot = min(dT_cr_ref, max(dT_K * 1.35, min(dT_cr_ref, 120.0)))
            dT_grid = np.linspace(0.0, dT_max_plot, 25)
            if dT_cr_ref is not None and dT_cr_ref > 1e-3:
                # Calibrated softening exponent p matching exact f1(0), f1(dT_K), and f1(dT_cr)=0
                ratio_f = max(f1_T / max(f1_0, 1e-6), 0.0)
                ratio_T = min(max(dT_K / dT_cr_ref, 1e-4), 0.999)
                f1_curve = [round(f1_0 * math.sqrt(max(1.0 - (dt / dT_cr_ref), 0.0)), 1) for dt in dT_grid]
                if 0.0 < ratio_f < 0.999 and 0.01 < ratio_T < 0.95:
                    # Smooth quadratic correction passing through (0, f1_0), (dT_K, f1_T), (dT_cr, 0)
                    f1_lin = f1_0 * math.sqrt(max(1.0 - ratio_T, 0.0))
                    corr = (f1_T - f1_lin) / (ratio_T * (1.0 - ratio_T))
                    f1_curve = [
                        round(max(0.0, f1_0 * math.sqrt(max(1.0 - dt / dT_cr_ref, 0.0)) + corr * (dt / dT_cr_ref) * (1.0 - dt / dT_cr_ref)), 1)
                        for dt in dT_grid
                    ]
            else:
                # Movable restraint (no edge buckling): smooth linear softening from f1_0 to f1_T
                slope = (f1_T - f1_0) / max(dT_K, 1e-6)
                f1_curve = [round(max(0.0, f1_0 + slope * dt), 1) for dt in dT_grid]

            st = th_res["stresses"]
            mt = st["phase_mt"]
            phase_sf_ok = bool(
                (not th_res["buckled"])
                and mt["min_SF_Al_matrix"] >= min_phase_sf
                and mt["min_SF_Cer_tens"] >= min_phase_sf
            )
            elapsed_s = round(time.time() - t0, 3)

            return {
                "accepted": True,
                "status": "SOLVER_THERMO_CONFIRMED",
                "model": model,
                "tier": th_res["tier"],
                "elapsed_s": elapsed_s,
                "solver": {
                    "f1_Hz": round(f1_T, 2),
                    "f1_cold_Hz": round(f1_0, 2),
                    "modes_Hz": th_res["modes_T_Hz"],
                    "w_um": th_res["w_th_abs_um"],
                    "w_signed_um": th_res["w_th_signed_um"],
                    "top_vm_clean_MPa": st["Cer_top_clean_vm_MPa"],
                    "bot_vm_clean_MPa": st["Al_bot_clean_vm_MPa"],
                    "top_s1_clean_MPa": st["Cer_top_clean_s1_MPa"],
                },
                "thermo": {
                    "available": True,
                    "status": "SOLVER_THERMO_CONFIRMED",
                    "dT_K": round(dT_K, 2),
                    "thermal_mode": thermal_mode,
                    "h_conv_Wm2K": round(h_conv, 1),
                    "bc": bc,
                    "inplane_restraint": inplane_restraint,
                    "T_bot_K": th_res["T_bot_K"],
                    "T_Al_max_K": th_res["T_Al_max_K"],
                    "T_top_K": th_res["T_top_K"],
                    "q_flux_kWm2": th_res["q_flux_kWm2"],
                    "f1_cold_Hz": round(f1_0, 2),
                    "f1_T_Hz": round(f1_T, 2),
                    "w_th_signed_um": th_res["w_th_signed_um"],
                    "w_th_abs_um": th_res["w_th_abs_um"],
                    "lam_buck": th_res["lam_buck"],
                    "dT_cr_implied_K": th_res["dT_cr_implied_K"],
                    "dT_cr_updated_K": dT_cr_upd,
                    "buckled": th_res["buckled"],
                    "Al_face_SF": st["Al_face_SF"],
                    "phase_mt": mt,
                    "min_phase_sf_req": min_phase_sf,
                    "phase_sf_ok": phase_sf_ok,
                    "dT_grid": [round(float(x), 2) for x in dT_grid],
                    "f1_curve": f1_curve,
                },
                "profile": {"z_mm": z_prof_mm, "E_GPa": E_prof_GPa, "T_K": T_prof_K},
                "buckling": {"available": False, "reason": "Thermal buckling reported in thermo.dT_cr_implied_K (dT_K > 0)."},
                "dynamics": {"available": False, "reason": "Room-temp 8-mode dynamics disabled when dT_K > 0; prestressed modes in solver.modes_Hz."},
                "pgrs_comparison": {"available": False, "reason": "PGRS thermal surrogate is frozen (D5); live fgmplate thermomechanical physics used."},
            }

        # ----------------------------------------------------------------------
        # ROOM-TEMPERATURE MECHANICAL PATH (dT_K == 0)
        # ----------------------------------------------------------------------
        if model == "ModelC":
            layers = _fp.build_modelC_layers(h_m, cf, n_g, n_core=20, law="voigt", fixed_nu=0.30)
        elif model == "ModelA":
            layers = _fp.build_modelA_layers(h_m, cf, e_core_pa=e_core_mpa * 1e6)
        elif model == "ModelB1":
            layers = _fp.build_modelB1_layers(h_m, cf, n_g, e_wax_pa=e_core_mpa * 1e6, n_face=10)
        elif model == "ModelB2":
            layers = _fp.build_modelB2_layers(h_m, cf, n_g, n_face=10, law="voigt", fixed_nu=0.30)
        else:
            return {"accepted": False, "status": "REJECTED_INPUT", "error": f"Unsupported model '{model}'."}

        sol = _fp.solve_plate(
            layers, a_m, b_m, d_hole_m=d_m, bc=bc,
            inplane_restraint="movable", load_N=load_N, load_type="uniform",
            tier=tier_req, n_modes=4, need_stresses=True,
            n_sector=n_sector, n_radial=n_radial,
        )
        is_layerwise = (sol["tier"] == "tier1b_layerwise_q8_sri")
        sec = _fp.compute_section(layers)

        buckling_out = {"available": False, "reason": "Disabled by caller (include_buckling=False)."}
        if include_buckling:
            if is_layerwise:
                buckling_out = {"available": False, "reason": "Linear buckling currently FSDT-S_eq only (soft-core panel routed to Tier 1b Layerwise)."}
            elif bc not in ("SSSS", "CCCC"):
                buckling_out = {"available": False, "reason": f"Uniaxial buckling verified for SSSS and CCCC only (got {bc})."}
            else:
                b_res = _fp.solve_buckling_fe(
                    sec, a_m, b_m, d_hole_m=d_m, bc=bc,
                    n_ref_per_m=1000.0, n_modes=4,
                    n_sector=n_sector, n_radial=n_radial, nx_intact=10, ny_intact=10,
                )
                buckling_out = {
                    "available": True, "tier": b_res["tier"], "bc": bc,
                    "N_cr1_kN_per_m": round(float(b_res["N_cr1_kN_per_m"]), 2),
                    "N_cr_kN_per_m": [round(float(v), 2) for v in b_res["N_cr_kN_per_m"]],
                    "fx_applied_N": b_res["fx_applied_N"],
                }

        dynamics_out = {"available": False, "reason": "Disabled by caller (include_dynamics=False)."}
        if include_dynamics:
            if is_layerwise:
                dynamics_out = {"available": False, "reason": "8-mode Q8 modal dynamics currently FSDT-S_eq only (soft-core panel routed to Tier 1b Layerwise)."}
            else:
                d_res = _fp.solve_modal_dynamics(
                    sec, a_m, b_m, d_hole_m=d_m, bc=bc,
                    inplane_restraint="movable", load_N=load_N,
                    zeta=zeta, td_ratio=td_ratio, n_modes=n_dyn_modes,
                    n_sector=n_sector, n_radial=n_radial, nx_intact=10, ny_intact=10,
                    n_freq=180, n_time=180,
                )
                dynamics_out = {
                    "available": True, "tier": d_res["tier"], "n_modes": n_dyn_modes,
                    "zeta": zeta, "td_ratio": td_ratio, "modes_Hz": d_res["modes_Hz"],
                    "w_static_um": d_res["w_static_um"],
                    "modal_static_capture_pct": d_res["modal_static_capture_pct"],
                    "frf_H0": d_res["frf_H0"], "frf_peak_H": d_res["frf_peak_H"],
                    "frf_peak_f_Hz": d_res["frf_peak_f_Hz"],
                    "w_dyn_peak_um": d_res["w_dyn_peak_um"], "daf_peak": d_res["daf_peak"],
                    "frf_f_Hz": [round(v, 2) for v in d_res["frf_f_Hz"]],
                    "frf_H_mag": [round(v, 4) for v in d_res["frf_H_mag"]],
                    "t_ms": [round(v, 4) for v in d_res["t_ms"]],
                    "w_dyn_um": [round(v, 3) for v in d_res["w_dyn_um"]],
                }

        elapsed_s = round(time.time() - t0, 3)

        st = sol.get("stresses", {})
        f1_s = float(sol["f1_Hz"])
        w_um_s = float(sol["w_max_m"] * 1e6)
        top_vm_s = float(st.get("top_vm_clean_MPa", 0.0))
        bot_vm_s = float(st.get("bot_vm_clean_MPa", 0.0))
        top_s1_s = float(st.get("top_s1_clean_MPa", 0.0))
        modes_s = [round(float(m), 2) for m in sol.get("modes_Hz", [f1_s])]

        pgrs_cmp = {"available": False, "reason": f"PGRS trained for ModelC only (got {model})."}
        if model == "ModelC":
            pred = self.predict(req)
            if pred.get("gate", {}).get("accepted", False):
                m_p = pred["mech"]
                pgrs_cmp = {
                    "available": True, "gate_accepted": True, "ood_status": pred["ood"]["status"],
                    "pgrs_f1_Hz": m_p["f1_Hz"], "pgrs_w_um": m_p["w_um"],
                    "delta_f1_pct": round((m_p["f1_Hz"] / f1_s - 1.0) * 100.0, 3),
                    "delta_w_pct": round((m_p["w_um"] / max(w_um_s, 1e-12) - 1.0) * 100.0, 3),
                    "inside_f1_lcb95": bool(f1_s >= m_p["f1_lcb95"]),
                    "inside_w_ucb95": bool(w_um_s <= m_p["w_ucb95"]),
                    "inside_al_ucb95": bool(bot_vm_s <= pred["face_screening"]["Al_bot_vm_ucb95_MPa"]),
                    "inside_cer_s1_ucb95": bool(top_s1_s <= m_p["s1_cer_ucb95"]),
                }
            else:
                pgrs_cmp = {
                    "available": False, "gate_accepted": False,
                    "fallback_mode": "OOD_SOLVER_FALLBACK",
                    "violations": pred.get("gate", {}).get("violations", []),
                }

        return {
            "accepted": True, "status": "SOLVER_CONFIRMED", "model": model,
            "tier": sol["tier"], "regime": sol.get("regime", {}),
            "elapsed_s": elapsed_s, "n_elems": sol.get("n_elems"), "n_nodes": sol.get("n_nodes"),
            "solver": {
                "f1_Hz": round(f1_s, 2), "modes_Hz": modes_s, "w_um": round(w_um_s, 3),
                "top_vm_clean_MPa": round(top_vm_s, 2), "bot_vm_clean_MPa": round(bot_vm_s, 2),
                "top_s1_clean_MPa": round(top_s1_s, 2),
            },
            "thermo": {"available": False, "reason": "Room-temperature solve (dT_K == 0)."},
            "buckling": buckling_out,
            "dynamics": dynamics_out,
            "pgrs_comparison": pgrs_cmp,
        }

    def inverse_design(self, req: dict) -> dict:
        """
        Mechanical-only PGRS inverse screening (honors caller Load_N; thermal frozen until Phase 6).
        Every returned candidate requires solver confirmation before use.
        """
        t0 = time.time()
        try:
            target_f1 = float(req.get("target_f1_Hz", 4000.0))
            d_mm = float(req.get("d_hole_mm", 20.0))
            bc = str(req.get("BC", "SSSS"))
            a_mm = float(req.get("a_mm", 100.0))
            b_mm = float(req.get("b_mm", 100.0))
            load_N = float(req.get("Load_N", 1000.0))
            dT_K = float(req.get("dT_K", 0.0))
            max_al_MPa = float(req.get("max_al_vm_MPa", 180.0))
            max_cer_s1_MPa = float(req.get("max_cer_s1_MPa", 100.0))
        except (TypeError, ValueError) as exc:
            return {"accepted": False, "status": "REJECTED_INPUT", "error": f"Non-numeric inverse input: {exc}"}

        if not ec._all_finite(target_f1, d_mm, a_mm, b_mm, load_N, dT_K, max_al_MPa, max_cer_s1_MPa):
            return {"accepted": False, "status": "REJECTED_INPUT", "error": "Non-finite inverse input (NaN/Inf)."}
        use_thermo_solver = bool(req.get("use_thermo_solver", False))
        if dT_K > 1e-6 and not use_thermo_solver:
            return {"accepted": False, "status": "THERMAL_MODULE_FROZEN",
                    "error": "Surrogate thermal inverse design is frozen (D5). Pass use_thermo_solver=True to run live fgmplate thermomechanical inverse design with Mori-Tanaka phase SF."}
        if dT_K > 1e-6 and use_thermo_solver:
            h_conv = float(req.get("h_conv_Wm2K", 1000.0))
            thermal_mode = str(req.get("thermal_mode", req.get("Mode", "convective"))).lower()
            inplane_restraint = str(req.get("inplane_restraint", "immovable")).lower()
            min_phase_sf = float(req.get("min_phase_sf", 1.50))
            min_buck_sf = float(req.get("min_buck_sf", 2.0))
            if not ec._all_finite(h_conv, min_phase_sf, min_buck_sf) or h_conv <= 0.0:
                return {"accepted": False, "status": "REJECTED_INPUT", "error": "Invalid h_conv_Wm2K or SF bounds for thermal inverse design."}
            if thermal_mode not in ("convective", "gradient", "uniform") or inplane_restraint not in ("immovable", "movable"):
                return {"accepted": False, "status": "REJECTED_INPUT", "error": "Invalid thermal_mode or inplane_restraint."}

            # Step 1: Fast mechanical PGRS screening for a lightweight initial (h, cf, n) seed
            seed_req = dict(req)
            seed_req["dT_K"] = 0.0
            seed_req["confirm_solver"] = False
            seed = self.inverse_design(seed_req)
            h_cur = float(seed.get("h_mm", 5.5))
            cf_cur = float(seed.get("core_frac", 0.55))
            n_cur = float(seed.get("n_grad", 1.5))

            # Step 2: Live fgmplate.solve_thermo_fe thickness-secant convergence onto target f1(T)
            def _eval_th(h_val):
                return _fp.solve_thermo_fe(
                    a_m=a_mm * 1e-3, b_m=b_mm * 1e-3, h_m=h_val * 1e-3,
                    core_frac=cf_cur, n_grad=n_cur, d_hole_m=d_mm * 1e-3,
                    bc=bc, inplane_restraint=inplane_restraint, dT_K=dT_K,
                    thermal_mode=thermal_mode, h_conv=h_conv, mech_load_N=load_N,
                    law="voigt", strain_mode="integral", n_core=20,
                    n_sector=8, n_radial=6, n_modes=2, run_buckle=True,
                )

            th_s = _eval_th(h_cur)
            for _ in range(3):
                f_cur = float(th_s["f1_T_Hz"])
                if not th_s["buckled"] and f_cur > 1.0 and abs(f_cur - target_f1) / max(target_f1, 1.0) <= 0.015:
                    break
                if th_s["buckled"] or f_cur <= 1.0:
                    h_next = min(9.0, h_cur * 1.25)
                else:
                    h_next = float(np.clip(h_cur * (target_f1 / f_cur), 4.0, 9.0))
                if abs(h_next - h_cur) < 1e-3:
                    break
                h_cur = h_next
                th_s = _eval_th(h_cur)

            st = th_s["stresses"]
            mt = st["phase_mt"]
            f1_th = float(th_s["f1_T_Hz"])
            mass_g = float(ec.compute_mass_g(a_mm, b_mm, h_cur, cf_cur, n_cur, d_mm))

            failed_th = []
            if th_s["buckled"]:
                failed_th.append(f"plate_buckled_at_dT={dT_K:.1f}K (dT_cr={th_s['dT_cr_implied_K']})")
            elif th_s["lam_buck"] is not None and th_s["lam_buck"] < min_buck_sf:
                failed_th.append(f"thermal_buckling_SF={th_s['lam_buck']:.2f} < {min_buck_sf:.2f}")
            if abs(f1_th - target_f1) / max(target_f1, 1.0) > 0.05:
                failed_th.append(f"solver_f1_T={f1_th:.1f} Hz outside +/-5% of target {target_f1:.1f} Hz")
            if st["Al_bot_clean_vm_MPa"] > max_al_MPa:
                failed_th.append(f"Al_bot_clean_vm={st['Al_bot_clean_vm_MPa']:.2f} MPa > {max_al_MPa:.1f} MPa")
            if st["Cer_top_clean_s1_MPa"] > max_cer_s1_MPa:
                failed_th.append(f"Cer_top_s1={st['Cer_top_clean_s1_MPa']:.2f} MPa > {max_cer_s1_MPa:.1f} MPa")
            if mt["min_SF_Al_matrix"] < min_phase_sf:
                g_al = mt["governing_Al"]
                failed_th.append(
                    f"MT_Al_matrix_SF={mt['min_SF_Al_matrix']:.3f} < {min_phase_sf:.2f} "
                    f"(governing vc={g_al.get('vc')}, z={g_al.get('z_mm')}mm, vm={g_al.get('Al_phase_vm_MPa')} MPa)"
                )
            if mt["min_SF_Cer_tens"] < min_phase_sf:
                g_ce = mt["governing_Cer"]
                failed_th.append(
                    f"MT_Cer_tens_SF={mt['min_SF_Cer_tens']:.3f} < {min_phase_sf:.2f} "
                    f"(governing vc={g_ce.get('vc')}, s1={g_ce.get('Cer_phase_s1_MPa')} MPa)"
                )

            ok_th = len(failed_th) == 0
            status_th = "SOLVER_THERMO_CONFIRMED" if ok_th else "SOLVER_THERMO_REJECTED_PHASE_SF"
            return {
                "accepted": ok_th,
                "status": status_th,
                "failed_constraints": failed_th,
                "elapsed_s": round(time.time() - t0, 2),
                "h_mm": round(h_cur, 3), "core_frac": round(cf_cur, 3), "n_grad": round(n_cur, 3),
                "d_hole_mm": round(d_mm, 2), "BC": bc, "inplane_restraint": inplane_restraint,
                "a_mm": a_mm, "b_mm": b_mm, "Load_N": load_N, "dT_K": dT_K,
                "thermal_mode": thermal_mode, "h_conv_Wm2K": h_conv,
                "pred_f1_Hz": round(f1_th, 2), "target_f1_Hz": target_f1,
                "mass_g": round(mass_g, 2),
                "Al_bot_vm_ucb95_MPa": st["Al_bot_clean_vm_MPa"],
                "Cer_s1_ucb95_MPa": st["Cer_top_clean_s1_MPa"],
                "solver_confirmation": {
                    "passed": ok_th, "tier": th_s["tier"],
                    "f1_T_Hz": round(f1_th, 2), "modes_T_Hz": th_s["modes_T_Hz"],
                    "w_th_signed_um": th_s["w_th_signed_um"],
                    "T_Al_max_K": th_s["T_Al_max_K"],
                    "lam_buck": th_s["lam_buck"], "dT_cr_implied_K": th_s["dT_cr_implied_K"],
                    "Al_face_SF": st["Al_face_SF"],
                    "phase_mt": mt,
                },
            }

        vd = _cfg.VERIFIED_DOMAIN_MODELC
        if not (vd["a_mm"][0] <= a_mm <= vd["a_mm"][1]) or not (vd["b_mm"][0] <= b_mm <= vd["b_mm"][1]) or not (0.0 < load_N <= vd["load_N_max"]):
            return {"accepted": False, "status": "REJECTED_DOMAIN",
                    "error": f"Inverse query outside verified support (a in {vd['a_mm']}, b in {vd['b_mm']} mm, Load_N in (0, {vd['load_N_max']}] N)."}

        bounds = np.array([[4.0, 9.0], [0.20, 0.78], [math.log(0.25), math.log(6.0)]], dtype=np.float64)

        def decode(u):
            s = 1.0 / (1.0 + np.exp(-np.clip(u, -8.0, 8.0)))
            v = bounds[:, 0] + (bounds[:, 1] - bounds[:, 0]) * s
            return float(v[0]), float(v[1]), float(math.exp(v[2]))

        def eval_batch(u_list):
            rows_m = []
            for u in u_list:
                h_v, cf_v, n_v = decode(u)
                rows_m.append({"a_mm": a_mm, "b_mm": b_mm, "h_mm": h_v, "core_frac": cf_v,
                               "n_grad": n_v, "d_hole_mm": d_mm, "BC": bc, "Load_N": load_N})
            mu_p, lcb_p, ucb_p, _ = self._eval_mech_uq(rows_m)
            _, s1_ucb, _ = self._eval_ceramic_s1_uq(rows_m)
            masses = np.array([ec.compute_mass_g(a_mm, b_mm, r["h_mm"], r["core_frac"], r["n_grad"], d_mm) for r in rows_m])
            f1_lo = lcb_p[:, 0]
            al_ub = ucb_p[:, 3]
            loss = (
                260.0 * (((mu_p[:, 0] - target_f1) / max(target_f1, 1.0)) ** 2)
                + 1.0 * (masses / 200.0)
                + 240.0 * (np.maximum(0.0, (al_ub - max_al_MPa) / max(max_al_MPa, 1.0)) ** 2)
                + 240.0 * (np.maximum(0.0, (s1_ucb - max_cer_s1_MPa) / max(max_cer_s1_MPa, 1.0)) ** 2)
            )
            return loss, mu_p[:, 0], f1_lo, masses, al_ub, s1_ucb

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
        _, f1_f, f1lo_f, m_f, al_f, s1_f = eval_batch([u])
        pred_f1 = float(f1_f[0])
        al_ub_v = float(al_f[0])
        s1_ub_v = float(s1_f[0])

        gate_opt = ec.check_validity_gate({
            "a_mm": a_mm, "b_mm": b_mm, "h_mm": h_opt, "core_frac": cf_opt,
            "n_grad": n_opt, "d_hole_mm": d_mm, "BC": bc, "Load_N": load_N, "dT_K": 0.0,
        })
        failed = []
        if not gate_opt["accepted"]:
            failed.append(f"domain_gate: {'; '.join(gate_opt['violations'])}")
        if al_ub_v > max_al_MPa:
            failed.append(f"Al_bot_vm_ucb95={al_ub_v:.2f} MPa > {max_al_MPa:.1f} MPa")
        if s1_ub_v > max_cer_s1_MPa:
            failed.append(f"Cer_s1_ucb95={s1_ub_v:.2f} MPa > {max_cer_s1_MPa:.1f} MPa")
        if abs(pred_f1 - target_f1) / max(target_f1, 1.0) > 0.05:
            failed.append(f"pred_f1={pred_f1:.1f} Hz outside +/-5% of target {target_f1:.1f} Hz")

        is_feasible = len(failed) == 0
        confirm_solver = bool(req.get("confirm_solver", True))
        solver_conf = None
        status_out = "SCREENED_CANDIDATE_REQUIRES_SOLVER_CONFIRMATION" if is_feasible else "INFEASIBLE_CANDIDATE"

        if is_feasible and confirm_solver:
            conf_res = self.confirm_with_solver({
                "model": "ModelC", "a_mm": a_mm, "b_mm": b_mm,
                "h_mm": h_opt, "core_frac": cf_opt, "n_grad": n_opt,
                "d_hole_mm": d_mm, "BC": bc, "Load_N": load_N, "dT_K": 0.0,
                "n_sector": 8, "n_radial": 6, "include_buckling": False, "include_dynamics": False,
            })
            if conf_res.get("accepted"):
                sv = conf_res["solver"]
                s_failed = []
                if abs(sv["f1_Hz"] - target_f1) / max(target_f1, 1.0) > 0.05:
                    s_failed.append(f"solver_f1={sv['f1_Hz']:.1f} Hz outside +/-5% of target {target_f1:.1f} Hz")
                if sv["bot_vm_clean_MPa"] > max_al_MPa:
                    s_failed.append(f"solver_Al_bot_vm={sv['bot_vm_clean_MPa']:.2f} MPa > {max_al_MPa:.1f} MPa")
                if sv["top_s1_clean_MPa"] > max_cer_s1_MPa:
                    s_failed.append(f"solver_Cer_s1={sv['top_s1_clean_MPa']:.2f} MPa > {max_cer_s1_MPa:.1f} MPa")

                passed_solver = len(s_failed) == 0
                if not passed_solver:
                    failed.extend(s_failed)
                    is_feasible = False
                status_out = "SOLVER_CONFIRMED" if passed_solver else "SOLVER_REJECTED_CONSTRAINT"
                solver_conf = {
                    "passed": passed_solver,
                    "tier": conf_res["tier"],
                    "elapsed_s": conf_res["elapsed_s"],
                    "f1_Hz": sv["f1_Hz"],
                    "modes_Hz": sv["modes_Hz"],
                    "w_um": sv["w_um"],
                    "bot_vm_clean_MPa": sv["bot_vm_clean_MPa"],
                    "top_vm_clean_MPa": sv["top_vm_clean_MPa"],
                    "top_s1_clean_MPa": sv["top_s1_clean_MPa"],
                    "delta_f1_pct": round((pred_f1 / sv["f1_Hz"] - 1.0) * 100.0, 3),
                }

        return {
            "accepted": is_feasible,
            "status": status_out,
            "failed_constraints": failed,
            "elapsed_s": round(time.time() - t0, 2),
            "h_mm": round(h_opt, 3), "core_frac": round(cf_opt, 3), "n_grad": round(n_opt, 3),
            "d_hole_mm": round(d_mm, 2), "BC": bc, "a_mm": a_mm, "b_mm": b_mm, "Load_N": load_N,
            "pred_f1_Hz": round(pred_f1, 2), "pred_f1_lcb95_Hz": round(float(f1lo_f[0]), 2), "target_f1_Hz": target_f1,
            "mass_g": round(float(m_f[0]), 2),
            "Al_bot_vm_ucb95_MPa": round(al_ub_v, 2),
            "Cer_s1_ucb95_MPa": round(s1_ub_v, 2),
            "gate": gate_opt,
            "solver_confirmation": solver_conf,
        }

    def verified_summary(self) -> dict:
        figs = sorted([f for f in os.listdir(FIG_DIR) if f.endswith(".png") and f.startswith("fig")]) if os.path.isdir(FIG_DIR) else []
        return {
            "load_time_s": round(self.load_time_s, 2),
            "phases": [
                {"phase": "Phase 1-4", "title": "ANSYS-Free fgmplate Full Physics Suite", "headline": "Tier 0 exact-3D, Tier 1a Ritz/Q8 FE/buckling (<=0.38%), Tier 1b Layerwise (<=0.44%), 8-mode FRF/shock, and nonlinear k(T) thermomechanics + Mori-Tanaka phase SF (<=0.087% vs 60 ANSYS plates)"},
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
    <div class="ctrl"><label>Temperature Rise &Delta;T (K) <span id="v_dt">0</span></label><input type="range" id="dT_K" min="0" max="450" step="5" value="0"></div>
    <div class="ctrl"><label>Convection h<sub>conv</sub> (W/m&sup2;K) <span id="v_hc">1000</span></label><input type="range" id="h_conv_Wm2K" min="200" max="4000" step="50" value="1000"></div>
    <div class="ctrl"><label>Thermal Edge Restraint</label><select id="inplane_restraint"><option value="immovable" selected>Immovable (SSSS-I)</option><option value="movable">Movable (SSSS-M)</option></select></div>
    <div class="ctrl"><label style="display:flex;align-items:center;gap:6px;cursor:pointer;"><input type="checkbox" id="updated_buckling" style="width:auto;margin:0;"> Fixed-Point T-Updated Buckling (&Delta;T<sub>cr</sub>)</label></div>

    <hr>
    <h2>3. Live Gradient Inverse Design</h2>
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;">
      <div class="ctrl"><label>Target f<sub>1</sub>* (Hz)</label><input type="number" id="inv_f1" value="4000" min="1800" max="8500" step="100"></div>
      <div class="ctrl"><label>Min Buckling SF &lambda;<sub>cr</sub></label><input type="number" id="inv_sf" value="5.0" min="2.0" max="12.0" step="0.5"></div>
    </div>
    <button class="btn btn-alt" id="invBtn" onclick="runInverse()">Optimize Min-Mass Plate &amp; Apply</button>
    <button id="confirmBtn" onclick="confirmWithSolver()" style="margin-top:8px;width:100%;padding:8px;border:none;border-radius:6px;background:#0284c7;color:#fff;font-weight:600;cursor:pointer;">Confirm Plate with fgmplate Solver (Modal + Buckling + 8-Mode Dyn)</button>
      <div id="solverOut" style="margin-top:6px;font-size:11.5px;color:#38bdf8;line-height:1.4;"></div>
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
const ids = ["BC","a_mm","b_mm","h_mm","core_frac","n_grad","d_hole_mm","Load_N","pulse","zeta","td_ratio","Mode","dT_K","h_conv_Wm2K","inplane_restraint"];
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
  document.getElementById("v_hc").textContent = c.h_conv_Wm2K.toFixed(0);
  return c;
}

let lastPred = null;

async function updateTwin() {
  const cfg = readCfg();
  const res = await fetch("/api/predict", { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(cfg) });
  const d = await res.json();
  lastPred = d;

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
  document.getElementById("k_th").textContent = d.thermo.f1_T_Hz === null ? "THERMAL FROZEN (Phase 6)" : `${d.thermo.f1_T_Hz.toFixed(0)} Hz | dTcr ${d.thermo.dT_cr_K.toFixed(0)} K`;
  document.getElementById("k_th_ci").textContent = `Bowing: ${d.thermo.w_th_um === null ? "N/A (not predicted)" : d.thermo.w_th_um.toFixed(1) + " um"} | Mass: ${d.mass_g.toFixed(1)} g`;
  document.getElementById("thNote").textContent = d.thermo.note;

  drawLineChart("cShock", [{x:d.dynamic.t_ms, y:d.dynamic.w_dyn_um, color:"#38bdf8"}], {xlabel:"Time t (ms) — Deflection (um)", xdec:2, ydec:1});
  drawLineChart("cFRF", [
    {x:d.dynamic.f_frf_Hz, y:d.dynamic.h_cold, color:"#38bdf8"},
    ...(d.dynamic.h_hot.length ? [{x:d.dynamic.f_frf_Hz, y:d.dynamic.h_hot, color:"#f59e0b", dash:[5,3]}] : [])
  ], {xlabel:"Excitation Frequency f (Hz) — Dynamic Amplification |H(f)|", ymin:0, xdec:0, ydec:1});
  if (d.thermo.dT_grid.length) drawLineChart("cThermo", [{x:d.thermo.dT_grid, y:d.thermo.f1_curve, color:"#10b981"}], {
    xlabel:"Temperature Rise dT (K) — Prestressed f1 (Hz)", ymin:0, xdec:0, ydec:0,
    dot:{x:d.thermo.dT_K, y:d.thermo.f1_T_Hz, color:"#f59e0b"}
  });
  drawDualProfile("cProf", d.profile.z_mm, d.profile.E_GPa, d.profile.T_K);
}

async function confirmWithSolver() {
  const btn = document.getElementById("confirmBtn"), out = document.getElementById("solverOut");
  btn.disabled = true;
  const cfg = readCfg();
  const updBuck = Boolean(document.getElementById("updated_buckling") && document.getElementById("updated_buckling").checked);
  out.textContent = cfg.dT_K > 0
    ? (updBuck
        ? "Running ANSYS-free fgmplate nonlinear k(T) FE + fixed-point T-updated buckling + Mori-Tanaka phase SF..."
        : "Running ANSYS-free fgmplate nonlinear k(T) thermomechanical FE + Mori-Tanaka phase SF...")
    : "Running ANSYS-free fgmplate solver (modal + buckling + 8-mode dynamics)...";
  cfg.thermal_mode = (cfg.Mode || "convective").toLowerCase();
  cfg.updated_buckling = updBuck;
  cfg.include_buckling = true;
  cfg.include_dynamics = true;
  const res = await fetch("/api/confirm", {
    method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(cfg)
  });
  const r = await res.json();
  if (!r.accepted) {
    out.textContent = `[${r.status}] ${r.error}`;
  } else if (r.thermo && r.thermo.available) {
    const th = r.thermo, mt = th.phase_mt, s = r.solver;
    const sfFlag = th.phase_sf_ok ? "PHASE SF OK" : "PHASE SF VIOLATION";
    const hasUpd = (th.dT_cr_updated_K !== null && th.dT_cr_updated_K !== undefined);
    const dTcrVal = hasUpd ? th.dT_cr_updated_K : th.dT_cr_implied_K;
    const dTcrTxt = th.dT_cr_implied_K === null
      ? "No edge buckling"
      : (hasUpd
          ? `dT_cr(upd)=${th.dT_cr_updated_K} K (lin=${th.dT_cr_implied_K} K, lam=${th.lam_buck})`
          : `dT_cr=${th.dT_cr_implied_K} K (lam=${th.lam_buck})`);
    out.textContent = `[${r.tier} | ${r.elapsed_s}s | ${sfFlag}] f1(T)=${th.f1_T_Hz} Hz (cold ${th.f1_cold_Hz} Hz) | w=${th.w_th_signed_um} um | ${dTcrTxt} | T_Al_max=${th.T_Al_max_K} K | Al_face_SF=${th.Al_face_SF} | MT_Core_Al_SF=${mt.min_SF_Al_matrix} (vc=${mt.governing_Al.vc}) | MT_Cer_SF=${mt.min_SF_Cer_tens}`;

    document.getElementById("k_th").textContent = `${th.f1_T_Hz.toFixed(0)} Hz | ${dTcrVal === null ? "Movable" : (hasUpd ? "dTcr(upd) " : "dTcr ") + dTcrVal.toFixed(1) + " K"}`;
    document.getElementById("k_th_ci").textContent = `Bowing: ${th.w_th_signed_um.toFixed(1)} um | MT Al SF: ${mt.min_SF_Al_matrix.toFixed(2)} (${sfFlag})`;
    document.getElementById("thNote").textContent = `Live fgmplate thermomechanical FE (${th.thermal_mode}, ${th.inplane_restraint}, h_conv=${th.h_conv_Wm2K} W/m2K${hasUpd ? ", fixed-point T-updated dT_cr=" + th.dT_cr_updated_K + " K" : ""}) — Mori-Tanaka core Al SF=${mt.min_SF_Al_matrix} vs face SF=${th.Al_face_SF}.`;

    if (th.dT_grid && th.dT_grid.length) {
      drawLineChart("cThermo", [{x:th.dT_grid, y:th.f1_curve, color:"#10b981", width:2.4}], {
        xlabel:`Temperature Rise dT (K) — Live fgmplate f1(dT) [${th.inplane_restraint}]`, ymin:0, xdec:0, ydec:0,
        dot:{x:th.dT_K, y:th.f1_T_Hz, color:th.phase_sf_ok ? "#10b981" : "#ef4444"}
      });
    }
    if (r.profile) drawDualProfile("cProf", r.profile.z_mm, r.profile.E_GPa, r.profile.T_K);
  } else {
    const s = r.solver, cmp = r.pgrs_comparison, bk = r.buckling, dy = r.dynamics;
    const cmpTxt = cmp.available
      ? `PGRS err: f1=${cmp.delta_f1_pct > 0 ? "+" : ""}${cmp.delta_f1_pct}%, w=${cmp.delta_w_pct > 0 ? "+" : ""}${cmp.delta_w_pct}% | In 95% bounds: f1=${cmp.inside_f1_lcb95}, w=${cmp.inside_w_ucb95}`
      : `OOD Solver Fallback (PGRS gate bypassed)`;
    const bkTxt = (bk && bk.available)
      ? `N_cr=[${bk.N_cr_kN_per_m.join(", ")}] kN/m`
      : `Buckling: ${bk ? bk.reason : "N/A"}`;
    const dyTxt = (dy && dy.available)
      ? `8-Mode Dyn: capture=${dy.modal_static_capture_pct}% | DAF=${dy.daf_peak} (peak ${dy.w_dyn_peak_um} um) | Peak |H|=${dy.frf_peak_H} @ ${dy.frf_peak_f_Hz} Hz`
      : `Dynamics: ${dy ? dy.reason : "N/A"}`;
    out.textContent = `[${r.tier} | ${r.elapsed_s}s] Modes=[${s.modes_Hz.join(", ")}] Hz | w=${s.w_um} um | Al=${s.bot_vm_clean_MPa} MPa, Cer_s1=${s.top_s1_clean_MPa} MPa | ${bkTxt} | ${dyTxt} | ${cmpTxt}`;

    if (dy && dy.available) {
      const hasPred = lastPred && lastPred.gate && lastPred.gate.accepted && lastPred.dynamic;
      const shockSeries = [];
      if (hasPred) shockSeries.push({x:lastPred.dynamic.t_ms, y:lastPred.dynamic.w_dyn_um, color:"#38bdf8", dash:[4,3], width:1.6});
      shockSeries.push({x:dy.t_ms, y:dy.w_dyn_um, color:"#10b981", width:2.4});
      drawLineChart("cShock", shockSeries, {
        xlabel: hasPred ? "Time t (ms) — Blue dashed: PGRS | Green solid: fgmplate 8-mode" : "Time t (ms) — fgmplate 8-mode Shock (um)",
        xdec:2, ydec:1
      });

      const frfSeries = [];
      if (hasPred) frfSeries.push({x:lastPred.dynamic.f_frf_Hz, y:lastPred.dynamic.h_cold, color:"#38bdf8", dash:[4,3], width:1.6});
      frfSeries.push({x:dy.frf_f_Hz, y:dy.frf_H_mag, color:"#10b981", width:2.4});
      drawLineChart("cFRF", frfSeries, {
        xlabel: hasPred ? "Freq f (Hz) — Blue dashed: PGRS 2-mode | Green solid: fgmplate 8-mode" : "Freq f (Hz) — fgmplate 8-mode |H(f)|",
        ymin:0, xdec:0, ydec:1
      });
    }
  }
  btn.disabled = false;
}

async function runInverse() {
  const btn = document.getElementById("invBtn"), out = document.getElementById("invOut");
  btn.disabled = true; out.textContent = "Optimizing through coupled PINNs...";
  const cfg = readCfg();
  const res = await fetch("/api/inverse", {
    method:"POST", headers:{"Content-Type":"application/json"},
    body:JSON.stringify({
      target_f1_Hz: parseFloat(document.getElementById("inv_f1").value),
      Load_N: cfg.Load_N, dT_K: cfg.dT_K, use_thermo_solver: (cfg.dT_K > 0),
      h_conv_Wm2K: cfg.h_conv_Wm2K, thermal_mode: (cfg.Mode || "convective").toLowerCase(),
      inplane_restraint: cfg.inplane_restraint, d_hole_mm: cfg.d_hole_mm, BC: cfg.BC, a_mm: cfg.a_mm, b_mm: cfg.b_mm
    })
  });
  const r = await res.json();
  if (r.h_mm !== undefined) {
    document.getElementById("h_mm").value = r.h_mm;
    document.getElementById("core_frac").value = r.core_frac;
    document.getElementById("n_grad").value = r.n_grad;
  }
  const sc = r.solver_confirmation ? (r.solver_confirmation.phase_mt ? ` | fgmplate f1(T)=${r.solver_confirmation.f1_T_Hz}Hz, MT_Al_SF=${r.solver_confirmation.phase_mt.min_SF_Al_matrix}` : ` | fgmplate f1=${r.solver_confirmation.f1_Hz}Hz (d=${r.solver_confirmation.delta_f1_pct}%)`) : "";
  out.textContent = r.error ? `[${r.status}] ${r.error}` : `[${r.status}] ${r.elapsed_s}s: h=${r.h_mm}mm, cf=${r.core_frac}, n=${r.n_grad} | Load=${r.Load_N}N | PGRS f1=${r.pred_f1_Hz}Hz${sc}`;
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

        def log_message(self, fmt, *args):
            if os.environ.get("FGM_QUIET_LOG", "0") != "1":
                super().log_message(fmt, *args)

        def do_POST(self):
            path = urlparse(self.path).path
            if path not in ("/api/predict", "/api/inverse", "/api/confirm"):
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if length < 0 or length > MAX_BODY_BYTES:
                self._send_json({"accepted": False, "status": "REJECTED_INPUT",
                                 "error": f"Request body must be 0..{MAX_BODY_BYTES} bytes."}, code=413)
                return
            try:
                raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
                payload = json.loads(raw)
                if not isinstance(payload, dict):
                    raise ValueError("JSON body must be an object")
            except (ValueError, UnicodeDecodeError) as exc:
                self._send_json({"accepted": False, "status": "REJECTED_INPUT",
                                 "error": f"Malformed JSON request: {exc}"}, code=400)
                return
            try:
                if path == "/api/predict":
                    self._send_json(engine.predict(payload))
                    return
                # Solver-backed endpoints are CPU-heavy: bound concurrency on public deployments.
                if not SOLVER_SLOTS.acquire(timeout=SOLVER_QUEUE_TIMEOUT_S):
                    self._send_json({"accepted": False, "status": "BUSY",
                                     "error": "Solver is busy; please retry in a few seconds."}, code=503)
                    return
                try:
                    if path == "/api/inverse":
                        self._send_json(engine.inverse_design(payload))
                    else:
                        self._send_json(engine.confirm_with_solver(payload))
                finally:
                    SOLVER_SLOTS.release()
            except Exception as exc:  # never drop the connection silently
                self._send_json({"accepted": False, "status": "SERVER_ERROR",
                                 "error": f"{type(exc).__name__}: {exc}"}, code=500)

    return TwinHandler


def run_self_test(engine=None):
    print("=== ASME V&V 10 SIMULATION-BASED STRUCTURAL DESIGN EMULATOR SELF-TEST ===")
    if engine is None:
        engine = ModelCDigitalTwinEngine()
    print(f"  Loaded SHA-256 verified weights_only=True bundles (10-boot AL + Ceramic s1 + Feasible Thermo + 3 ODE-PINNs) in {engine.load_time_s:.2f} s")

    # 1. Verified interior baseline at dT=35 K (SF >= 1.5 window)
    r_base = engine.predict({"a_mm": 100.0, "b_mm": 100.0, "h_mm": 5.0, "core_frac": 0.60, "n_grad": 2.0, "d_hole_mm": 20.0, "BC": "SSSS", "Load_N": 1000.0, "dT_K": 0.0})
    assert r_base["gate"]["accepted"] and r_base["thermo"]["status"] == "FROZEN_PENDING_PHASE6_REBUILD"
    print(f"  [Baseline Model C] Latency={r_base['latency_ms']:.1f} ms | Gate=ACCEPTED | Status={r_base['ood']['status']} (max_sig={r_base['ood']['max_sigma_pct']}%)")
    print(f"     Mech : f1={r_base['mech']['f1_Hz']:.1f} Hz (LCB95={r_base['mech']['f1_lcb95']:.0f}) | w={r_base['mech']['w_um']:.2f} um (UCB95={r_base['mech']['w_ucb95']:.2f}) | s1_cer_ub={r_base['mech']['s1_cer_ucb95']:.2f} MPa")
    print(f"     Faces: Al_bot_vm_ub={r_base['face_screening']['Al_bot_vm_ucb95_MPa']:.2f} MPa | Thermal={r_base['thermo']['status']}")
    r_nan = engine.predict({"a_mm": 100.0, "b_mm": 100.0, "h_mm": 5.0, "d_hole_mm": float("nan"), "BC": "SSSS", "Load_N": 1000.0})
    assert not r_nan["gate"]["accepted"], "Fail-closed gate accepted NaN!"
    print("  [Fail-Closed Gate] Rejected NaN hole size cleanly (D1).")
    r_bad = engine.predict({"a_mm": 100.0, "b_mm": 100.0, "h_mm": 2.0, "core_frac": 0.60, "n_grad": 2.0, "d_hole_mm": 65.0, "BC": "CCCC", "Load_N": 1000.0, "dT_K": 250.0, "zeta": 0.50})
    assert not r_bad["gate"]["accepted"], "Hard domain gate failed to reject OOD query!"
    print(f"  [Hard Domain Gate] Rejected OOD input with {len(r_bad['gate']['violations'])} violations (no silent clipping).")
    r_th_f = engine.inverse_design({"target_f1_Hz": 4000.0, "d_hole_mm": 20.0, "BC": "SSSS", "a_mm": 100.0, "b_mm": 100.0, "dT_K": 35.0})
    assert (not r_th_f["accepted"]) and r_th_f["status"] == "THERMAL_MODULE_FROZEN"
    print("  [Thermal Freeze  ] Refused thermal inverse design cleanly (D5).")
    r_inv = engine.inverse_design({"target_f1_Hz": 4000.0, "d_hole_mm": 20.0, "BC": "SSSS", "a_mm": 100.0, "b_mm": 100.0, "Load_N": 1500.0, "dT_K": 0.0})
    assert r_inv["accepted"] and r_inv["Load_N"] == 1500.0, f"Mechanical inverse failed: {r_inv}"
    assert r_inv["status"] == "SOLVER_CONFIRMED" and r_inv["solver_confirmation"]["passed"], f"Solver confirmation failed: {r_inv}"
    sc = r_inv["solver_confirmation"]
    print(f"  [Mech Inverse    ] {r_inv['status']} in {r_inv['elapsed_s']:.2f} s -> h={r_inv['h_mm']} mm, cf={r_inv['core_frac']}, n={r_inv['n_grad']} | PGRS f1={r_inv['pred_f1_Hz']} Hz | fgmplate f1={sc['f1_Hz']} Hz ({sc['delta_f1_pct']:+.2f}%)")
    r_conf = engine.confirm_with_solver({"a_mm": 100.0, "b_mm": 100.0, "h_mm": 2.5, "core_frac": 0.60, "n_grad": 2.0, "d_hole_mm": 45.0, "BC": "CCCC", "Load_N": 500.0, "dT_K": 0.0})
    assert r_conf["accepted"] and r_conf["pgrs_comparison"].get("fallback_mode") == "OOD_SOLVER_FALLBACK"
    assert r_conf["buckling"]["available"] and r_conf["dynamics"]["available"]
    print(f"  [OOD Solver Fall ] {r_conf['tier']} in {r_conf['elapsed_s']:.2f} s -> f1={r_conf['solver']['f1_Hz']} Hz, N_cr1={r_conf['buckling']['N_cr1_kN_per_m']} kN/m, 8-mode DAF={r_conf['dynamics']['daf_peak']}")
    s = engine.verified_summary()
    r_th_c = engine.confirm_with_solver({"a_mm": 100.0, "b_mm": 100.0, "h_mm": 5.0, "core_frac": 0.60, "n_grad": 2.0, "d_hole_mm": 20.0, "BC": "SSSS", "inplane_restraint": "immovable", "Load_N": 0.0, "dT_K": 35.0, "h_conv_Wm2K": 1000.0})
    assert r_th_c["accepted"] and r_th_c["status"] == "SOLVER_THERMO_CONFIRMED"
    mt_c = r_th_c["thermo"]["phase_mt"]
    print(f"  [Live Thermo FE  ] {r_th_c['status']} in {r_th_c['elapsed_s']:.2f} s -> f1(35K)={r_th_c['thermo']['f1_T_Hz']} Hz, dT_cr={r_th_c['thermo']['dT_cr_implied_K']} K, Al_face_SF={r_th_c['thermo']['Al_face_SF']} vs MT_Al_SF={mt_c['min_SF_Al_matrix']}")
    r_th_inv = engine.inverse_design({"target_f1_Hz": 4000.0, "d_hole_mm": 20.0, "BC": "SSSS", "inplane_restraint": "immovable", "a_mm": 100.0, "b_mm": 100.0, "Load_N": 500.0, "dT_K": 20.0, "h_conv_Wm2K": 1000.0, "use_thermo_solver": True})
    assert r_th_inv["accepted"] and r_th_inv["status"] == "SOLVER_THERMO_CONFIRMED", f"Live thermo inverse failed: {r_th_inv}"
    print(f"  [Live Thermo Inv ] {r_th_inv['status']} in {r_th_inv['elapsed_s']:.2f} s -> h={r_th_inv['h_mm']} mm, f1(20K)={r_th_inv['pred_f1_Hz']} Hz, MT_Al_SF={r_th_inv['solver_confirmation']['phase_mt']['min_SF_Al_matrix']}")
    print(f"  [Verified Ledger ] {len(s['phases'])} audited phases | {len(s['figures'])} figures in paper_figures/")
    print("Self-test PASSED cleanly (100% ANSYS-free, weights_only=True).")


if __name__ == "__main__":
    engine = ModelCDigitalTwinEngine()
    if "--self-test" in sys.argv:
        run_self_test(engine)
        sys.exit(0)

    # Local default: 127.0.0.1:8050 + open browser. Cloud (Docker / Hugging Face Spaces): set HOST=0.0.0.0 and PORT.
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8050"))
    url = f"http://{'127.0.0.1' if host in ('0.0.0.0', '') else host}:{port}"
    server = ThreadingHTTPServer((host, port), make_handler(engine))
    print(f"=== Model C Simulation-Based Structural Design Emulator Running at {url} (bind {host}:{port}) ===")
    print("Press Ctrl+C in this terminal to stop the server.")
    if "--no-browser" not in sys.argv and os.environ.get("FGM_NO_BROWSER", "0") != "1" and host in ("127.0.0.1", "localhost"):
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDigital Twin server stopped cleanly.")
        server.server_close()