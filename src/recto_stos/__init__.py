# SPDX-License-Identifier: MIT
"""Zero-mesh <= 2.5 mm crop-local 3D ink detection for 7.9-9.6 um Herculaneum scroll scans."""

from __future__ import annotations

import importlib
import os
import sys
from typing import Any

if os.environ.get("MPLBACKEND", "").startswith("module://matplotlib_inline"):
    os.environ["MPLBACKEND"] = "Agg"
os.environ.setdefault("MPLBACKEND", "Agg")
for _mod_name in tuple(sys.modules):
    if _mod_name == "matplotlib_inline" or _mod_name.startswith("matplotlib_inline."):
        sys.modules.pop(_mod_name, None)

__version__ = "0.1.0"

_SUBMODULES = frozenset(
    {
        "train_stos_9um",
        "eval_benchmark",
        "infer_3d_crop",
        "crop_recto_bridge",
        "bridge_distill_3d",
    }
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "StosConfig": ("train_stos_9um", "StosConfig"),
    "StosNet": ("train_stos_9um", "StosNet"),
    "stos_config": ("train_stos_9um", "stos_config"),
    "compute_spacing_factor": ("train_stos_9um", "compute_spacing_factor"),
    "build_active_film_stos": ("train_stos_9um", "build_active_film_stos"),
    "match_ct_cdf": ("train_stos_9um", "match_ct_cdf"),
    "run_scale_ablation": ("train_stos_9um", "run_scale_ablation"),
    "train_stos_9um_curriculum": ("train_stos_9um", "train_stos_9um_curriculum"),
    "evaluate_pherc0841_benchmark": ("eval_benchmark", "evaluate_pherc0841_benchmark"),
    "evaluate_surface_slab_auc_and_bleed": ("eval_benchmark", "evaluate_surface_slab_auc_and_bleed"),
    "evaluate_pherc0139_holdout": ("eval_benchmark", "evaluate_pherc0139_holdout"),
    "evaluate_pherc0009b_holdout": ("eval_benchmark", "evaluate_pherc0009b_holdout"),
    "validate_3d_ink_z_roi": ("infer_3d_crop", "validate_3d_ink_z_roi"),
    "infer_volume_z_roi": ("infer_3d_crop", "infer_volume_z_roi"),
}

__all__ = ["__version__", *sorted(_SUBMODULES), *sorted(_LAZY_EXPORTS)]


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        mod_name, attr_name = target
        mod = importlib.import_module(f"{__name__}.{mod_name}")
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
