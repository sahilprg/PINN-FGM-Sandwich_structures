"""fgmplate: ANSYS-free, physics-first FGM sandwich plate solver & surrogate stack."""
from fgmplate.materials import (
    MATERIALS, IsotropicMaterial, homogenize,
    build_modelA_layers, build_modelB1_layers, build_modelB2_layers, build_modelC_layers,
)
from fgmplate.section import SectionProperties, compute_section
from fgmplate.exact import solve_navier_fsdt, solve_exact_3d
from fgmplate.fsdt_ritz import solve_ritz_fsdt
from fgmplate.fsdt_fe import solve_fe_fsdt
from fgmplate.layerwise import solve_layerwise_fe, auto_z_planes
from fgmplate.solver import solve_plate, assess_shell_regime
from fgmplate.buckling import solve_buckling_fe
from fgmplate.dynamics import solve_modal_dynamics

__all__ = [
    "MATERIALS",
    "IsotropicMaterial",
    "homogenize",
    "build_modelA_layers",
    "build_modelB1_layers",
    "build_modelB2_layers",
    "build_modelC_layers",
    "SectionProperties",
    "compute_section",
    "solve_navier_fsdt",
    "solve_exact_3d",
    "solve_ritz_fsdt",
    "solve_fe_fsdt",
    "solve_layerwise_fe",
    "auto_z_planes",
    "solve_plate",
    "assess_shell_regime",
    "solve_buckling_fe",
    "solve_modal_dynamics",
]
