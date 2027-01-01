"""Unified physics-routed solver API dispatching Tier 0 / Tier 1a (Ritz/FE) / Tier 1b (Layerwise)."""
from fgmplate.section import compute_section
from fgmplate.exact import solve_exact_3d
from fgmplate.fsdt_ritz import solve_ritz_fsdt
from fgmplate.fsdt_fe import solve_fe_fsdt
from fgmplate.layerwise import solve_layerwise_fe


def assess_shell_regime(
    layers: list[tuple[float, float, float, float, float]],
    a_m: float,
    b_m: float,
) -> dict:
    """Assess stiffness contrast and thickness ratio to decide FSDT-S_eq vs Layerwise."""
    h_m = float(layers[-1][1] - layers[0][0])
    ah = min(a_m, b_m) / max(h_m, 1e-12)
    Es = [float(l[2]) for l in layers]
    contrast = max(Es) / max(min(Es), 1.0)
    # Exact-3D validity maps (benchmarks/validity_map_modelA.py): for wax cores (E_face/E_core 70-280)
    # single-rotation FSDT-S_eq still errs by +3.3% w / -1.6% f1 at a/h = 30 and +0.7% w at a/h = 50.
    # Route every high-contrast section below a/h = 50 to Layerwise (costs ~0.4 s intact).
    needs_layerwise = (contrast > 10.0 and ah < 50.0) or (ah < 5.0)
    return {
        "min_ab_over_h": round(ah, 2),
        "modulus_contrast": round(contrast, 2),
        "recommended_tier": "tier1b_layerwise" if needs_layerwise else "tier1a_fsdt_seq",
    }


def solve_plate(
    layers: list[tuple[float, float, float, float, float]],
    a_m: float,
    b_m: float,
    d_hole_m: float = 0.0,
    bc: str = "SSSS",
    inplane_restraint: str = "movable",
    load_N: float = 1000.0,
    load_type: str = "uniform",
    tier: str = "auto",
    n_modes: int = 4,
    need_stresses: bool = True,
    **kwargs,
) -> dict:
    """
    Unified ANSYS-free structural plate solver with automatic physics-based tier selection:
      - tier='auto':
          * Soft-core (E_max/E_min > 10 & a/h < 50) or very thick (a/h < 5) -> Tier 1b Layerwise FE
          * Intact without stress recovery -> Tier 1a FSDT-S_eq Ritz (~70 ms)
          * Holed or with stress recovery -> Tier 1a Q8 SRI FSDT-S_eq FE (~0.5 s)
      - tier in {'exact3d', 'ritz', 'fsdt_fe', 'layerwise'}: force explicit tier.
    """
    regime = assess_shell_regime(layers, a_m, b_m)
    sec = compute_section(layers)

    chosen = tier
    if tier == "auto":
        if d_hole_m <= 1e-9 and bc == "SSSS" and inplane_restraint == "movable" and load_type == "sinusoidal":
            chosen = "exact3d"
        elif regime["recommended_tier"] == "tier1b_layerwise":
            chosen = "layerwise"
        elif d_hole_m <= 1e-9 and not need_stresses:
            chosen = "ritz"
        else:
            chosen = "fsdt_fe"

    if chosen == "exact3d":
        res = solve_exact_3d(layers, a_m, b_m, q0_Pa=load_N, nsub=kwargs.get("nsub", 4))
    elif chosen == "ritz":
        res = solve_ritz_fsdt(sec, a_m, b_m, bc=bc, inplane_restraint=inplane_restraint, load_N=load_N, load_type=load_type, n_modes=n_modes, **kwargs)
    elif chosen == "fsdt_fe":
        res = solve_fe_fsdt(sec, layers, a_m, b_m, d_hole_m=d_hole_m, bc=bc, inplane_restraint=inplane_restraint, load_N=load_N, load_type=load_type, n_modes=n_modes, **kwargs)
    elif chosen == "layerwise":
        res = solve_layerwise_fe(layers, a_m, b_m, d_hole_m=d_hole_m, bc=bc, inplane_restraint=inplane_restraint, load_N=load_N, load_type=load_type, n_modes=n_modes, **kwargs)
    else:
        raise ValueError(f"Unknown tier '{tier}'. Use 'auto', 'exact3d', 'ritz', 'fsdt_fe', or 'layerwise'.")

    res["regime"] = regime
    return res
