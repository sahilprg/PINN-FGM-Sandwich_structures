"""fgmplate: ANSYS-free, physics-first FGM sandwich plate solver & surrogate stack."""
from fgmplate.materials import MATERIALS, IsotropicMaterial, homogenize, build_modelC_layers
from fgmplate.section import SectionProperties, compute_section
from fgmplate.exact import solve_navier_fsdt, solve_exact_3d
from fgmplate.fsdt_ritz import solve_ritz_fsdt
from fgmplate.fsdt_fe import solve_fe_fsdt

__all__ = [
    "MATERIALS",
    "IsotropicMaterial",
    "homogenize",
    "build_modelC_layers",
    "SectionProperties",
    "compute_section",
    "solve_navier_fsdt",
    "solve_exact_3d",
    "solve_ritz_fsdt",
    "solve_fe_fsdt",
]
