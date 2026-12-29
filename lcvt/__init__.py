"""LCVT v0.3.1 — Lineage-Constrained Virtual Tumor."""

__version__ = "0.3.1"

from lcvt.models.lcvt_model import LCVTConfig, LCVTModel
from lcvt.models.cone_dykstra import (
    project_onto_somatic_cone_dykstra,
    assimilate_ctdna_with_truncal_anchor,
    max_pigeonhole_violation,
)

__all__ = [
    "__version__",
    "LCVTConfig",
    "LCVTModel",
    "project_onto_somatic_cone_dykstra",
    "assimilate_ctdna_with_truncal_anchor",
    "max_pigeonhole_violation",
]
