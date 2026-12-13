# SPDX-License-Identifier: MIT
"""Multi-axis 3D Poisson foliation teacher and 8-scroll 3D StosNet self-distillation."""

from __future__ import annotations

import os
import sys

if os.environ.get("MPLBACKEND", "").startswith("module://matplotlib_inline"):
    os.environ["MPLBACKEND"] = "Agg"
os.environ.setdefault("MPLBACKEND", "Agg")
for _mod_name in tuple(sys.modules):
    if (
        _mod_name == "matplotlib_inline"
        or _mod_name.startswith("matplotlib_inline.")
        or _mod_name == "matplotlib.backends.backend_inline"
    ):
        sys.modules.pop(_mod_name, None)

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import gc
import io
import json
import math
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence
import urllib.error
import urllib.request

import numpy as np
from scipy import ndimage
import torch
from torch import nn
from torch.nn import functional as F

from .crop_recto_bridge import (
    CropBridgeResult,
    DEFAULT_NORMAL_NMS_RADIUS_VOX,
    EXCLUDED_25D_MODELS,
    GP2027_RESERVED_VOLUME_SPECS,
    PHERC1447_VOLUME_8P64UM,
    PHERC1447_VOXEL_UM,
    S3_OPEN_DATA_ROOT,
    TrainingRegionRecord,
    UmbilicusCurve,
    WHITELISTED_READER_MODELS,
    _assert_safe_output_path,
    _atomic_write_json,
    _dominant_eigenvector_3x3_sym,
    _gaussian_filter3d_torch,
    _sample_vol3d_trilinear,
    _sample_vol3d_trilinear_dev,
    canonicalize_scroll_id,
    export_training_regions_manifest,
    fuse_25d_and_stos3d_logits,
    load_whitelisted_25d_reader,
    match_gp2027_reserved_spec,
    normalize_reader_weights,
    parse_depth_offsets,
    predict_25d_reader_logits_on_slab32,
    predict_stos3d_crop_logits,
    score_foliation_leaves_batched_25d,
    solve_poisson_foliation_3d,
    validate_bridge_crop_shape,
    validate_training_region_non_reserved,
)
from .eval_benchmark import (
    PHERC0009B_VOXEL_UM,
    PHERC0139_VOXEL_UM,
    PHERC0841_VOLUME_9UM,
    PHERC0841_VOXEL_UM,
    PR2877_STOS_9UM_BASELINE,
    _evaluate_segment_collection,
    _json_safe_float,
    evaluate_pherc0009b_holdout,
    evaluate_pherc0139_holdout,
    evaluate_pherc0841_benchmark,
    sample_tifxyz_centered_grid,
)
from .infer_3d_crop import (
    MASK_TILE,
    MAX_PRIZE_CROP_UM,
    VolumeSliceSource,
    _dense_window_logits,
    tile_starts,
    tile_validity_u8,
    validate_3d_crop_side,
)
from .train_stos_9um import (
    BASE_STOS_PITCH_UM,
    DEEPEST_STRIDE,
    StosConfig,
    StosNet,
    build_active_film_stos,
    compute_spacing_factor,
    decayed_parameters,
    match_ct_cdf,
    save_checkpoint,
    teacher_copy,
    update_ema,
)

_SCROLL_PREFIX = "PHerc"
HF_PHERC1447_SURFACES_ROOT = "https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/resolve/main"
DEFAULT_TEACHER_READER_IDS: tuple[str, ...] = ("reader-v4", "argus-v3", "reader-v3")

# Strictly held-out evaluation scrolls blocked from 100% of distillation harvesting and training.
DISTILL_UNSEEN_EVAL_SCROLL_CODES: tuple[str, ...] = ("0841", "1447")
DISTILL_UNSEEN_EVAL_VOLUME_IDS: tuple[str, ...] = ("20250821151531", "20250521151220")


def load_teacher_25d_readers(
    reader_ids: Sequence[str] = DEFAULT_TEACHER_READER_IDS,
    *,
    cache_dir: str | Path | None = None,
    device: str | torch.device = "cpu",
    allow_partial_fallback: bool = True,
    log_fn: Callable[[str], None] | None = None,
) -> tuple[list[nn.Module], list[str], list[dict[str, str]]]:
    """Load whitelisted MIT 2.5D Teacher readers (reader-v4, argus-v3, reader-v3) with safe fallback."""
    models: list[nn.Module] = []
    loaded_ids: list[str] = []
    skipped: list[dict[str, str]] = []
    dev = torch.device(device)

    for raw_id in reader_ids:
        rid = str(raw_id).strip()
        if not rid or rid.lower() == "none":
            continue
        if rid in EXCLUDED_25D_MODELS:
            raise ValueError(f"Excluded non-MIT 2.5D model rejected: {rid!r}")
        try:
            mdl, _ = load_whitelisted_25d_reader(rid, cache_dir=cache_dir, device=dev)
            with torch.no_grad():
                probe = torch.zeros((1, 1, int(getattr(mdl, "input_depth", 17)), 64, 64), device=dev, dtype=torch.float32)
                out = mdl(probe)
                if isinstance(out, Mapping):
                    out = out["ink"]
                if tuple(out.shape[-2:]) != (64, 64):
                    raise ValueError(f"Unexpected output spatial shape {tuple(out.shape)} from {rid}")
            models.append(mdl)
            loaded_ids.append(rid)
            if log_fn is not None:
                log_fn(f"Loaded whitelisted MIT 2.5D teacher model: {rid}")
        except Exception as exc:
            if not allow_partial_fallback:
                raise
            skipped.append({"reader_id": rid, "reason": str(exc)})
            if log_fn is not None:
                log_fn(f"Skipping optional teacher reader {rid} ({exc}); continuing with remaining MIT readers")

    if not models:
        raise RuntimeError(f"Failed to load any whitelisted 2.5D teacher models from {list(reader_ids)}: {skipped}")
    return models, loaded_ids, skipped


@dataclass(frozen=True)
class DistillScrollSpec:
    """Verified non-reserved public 8-9.6 um scroll specification for 3D teacher harvesting."""

    scroll_code: str
    volume_id: str
    zarr_name: str
    voxel_size_um: float
    resolution_level: int
    shape_zyx: tuple[int, int, int]
    allowed_z_range: tuple[int, int]
    excluded_boxes_zyx: tuple[tuple[int, int, int, int, int, int], ...] = ()
    notes: str = ""

    @property
    def scroll_id(self) -> str:
        return f"{_SCROLL_PREFIX}{self.scroll_code}"

    @property
    def s3_volume_url(self) -> str:
        return f"{S3_OPEN_DATA_ROOT}/{self.scroll_id}/volumes/{self.zarr_name}"

    @property
    def level_scale_to_l0(self) -> int:
        return 1 << int(self.resolution_level)


def default_distill_8scroll_corpus() -> tuple[DistillScrollSpec, ...]:
    """Return the 8 diverse non-reserved 7.91-9.60 um training scrolls (0% PHerc0841 / PHerc1447 / GP-2027).

    Spatial holdout firewalls enforced:
      - PHerc0841, PHerc1447, and all 13 GP-2027 volumes are 100% absent from the training corpus.
      - PHerc1451 restricts Z to [1450, 10176], strictly inside the coherent lower slab and below floor(2*Z/3)=11998.
      - PHerc0846A restricts Z to [512, 9200], below floor(2*Z/3)=9346.
      - PHerc0139 restricts Z to [8800, 20200), strictly above held-out w055..w059 Z in [1474, 8524].
      - PHerc0009B excludes 3D box (Z:[1300, 8480], Y:[3280, 4920], X:[1900, 7300]) containing
        held-out segments 20250919130642 and 20250510172639.
      - PHerc1667 uses pyramid level 2 (9.596 um) with z_lvl2 <= 5950 so z_L0 <= 23800 < 24000.
    """
    return (
        DistillScrollSpec(
            scroll_code="0139",
            volume_id="20250728140407",
            zarr_name="20250728140407-9.362um-1.2m-113keV-masked.zarr",
            voxel_size_um=9.362,
            resolution_level=0,
            shape_zyx=(20974, 6621, 6621),
            allowed_z_range=(8800, 20200),
            notes="Non-reserved upper-mid slab disjoint from held-out w055-w059 (Z <= 8524)",
        ),
        DistillScrollSpec(
            scroll_code="0009B",
            volume_id="20250521125136",
            zarr_name="20250521125136-8.640um-1.2m-116keV-masked.zarr",
            voxel_size_um=8.640,
            resolution_level=0,
            shape_zyx=(9598, 7837, 7837),
            allowed_z_range=(256, 9300),
            excluded_boxes_zyx=((1300, 8480, 3280, 4920, 1900, 7300),),
            notes="8.640 um 116 keV scroll with 3D bounding-box exclusion around held-out p9b_642/639",
        ),
        DistillScrollSpec(
            scroll_code="1451",
            volume_id="20250521151225",
            zarr_name="20250521151225-8.640um-1.2m-116keV-masked.zarr",
            voxel_size_um=8.640,
            resolution_level=0,
            shape_zyx=(17998, 5815, 5815),
            allowed_z_range=(1450, 10176),
            notes="8.640 um 116 keV lower coherent slab z_hi <= 10176 (< floor(2*Z/3)=11998)",
        ),
        DistillScrollSpec(
            scroll_code="0846A",
            volume_id="20250728152254",
            zarr_name="20250728152254-9.362um-1.2m-113keV-masked.zarr",
            voxel_size_um=9.362,
            resolution_level=0,
            shape_zyx=(14019, 7726, 7726),
            allowed_z_range=(512, 9200),
            notes="9.362 um 113 keV lower-2/3 slab z_hi <= 9200 (< floor(2*Z/3)=9346)",
        ),
        DistillScrollSpec(
            scroll_code="0343P",
            volume_id="20250521134555",
            zarr_name="20250521134555-8.640um-1.2m-116keV-masked.zarr",
            voxel_size_um=8.640,
            resolution_level=0,
            shape_zyx=(5398, 5057, 5057),
            allowed_z_range=(256, 5120),
            notes="8.640 um 116 keV scroll public open-data scan",
        ),
        DistillScrollSpec(
            scroll_code="0306B",
            volume_id="20250521133212",
            zarr_name="20250521133212-8.640um-1.2m-116keV-masked.zarr",
            voxel_size_um=8.640,
            resolution_level=0,
            shape_zyx=(15898, 8849, 8849),
            allowed_z_range=(512, 15200),
            notes="8.640 um 116 keV wide-diameter scroll public open-data scan",
        ),
        DistillScrollSpec(
            scroll_code="1667",
            volume_id="20251217075048",
            zarr_name="20251217075048-2.399um-0.2m-78keV-masked.zarr",
            voxel_size_um=9.596,
            resolution_level=2,
            shape_zyx=(9269, 3808, 3808),
            allowed_z_range=(256, 5950),
            notes="Level-2 9.596 um pyramid strictly below z_L0 <= 24000 (z_L2 <= 6000) train split",
        ),
        DistillScrollSpec(
            scroll_code="0172",
            volume_id="20241024131838",
            zarr_name="20241024131838-7.910um-53keV-masked.zarr",
            voxel_size_um=7.910,
            resolution_level=0,
            shape_zyx=(21000, 6700, 9100),
            allowed_z_range=(768, 19800),
            notes="7.910 um 53 keV Scroll 5 public open-data scan",
        ),
    )


def _boxes_overlap_3d(
    a_zyx: tuple[int, int, int, int, int, int],
    b_zyx: tuple[int, int, int, int, int, int],
) -> bool:
    az0, az1, ay0, ay1, ax0, ax1 = a_zyx
    bz0, bz1, by0, by1, bx0, bx1 = b_zyx
    return (az0 < bz1 and az1 > bz0) and (ay0 < by1 and ay1 > by0) and (ax0 < bx1 and ax1 > bx0)


def validate_distill_cube_non_reserved(
    *,
    scroll_id: str,
    volume_id: str,
    voxel_size_um: float,
    origin_zyx: tuple[int, int, int],
    crop_side: int,
    coordinate_level: int = 0,
    z_total_l0_override: int | None = None,
    excluded_boxes_zyx: Sequence[tuple[int, int, int, int, int, int]] = (),
) -> dict[str, Any]:
    """Enforce GP-2027 z_hi <= floor(2*Z/3), 100% unseen PHerc0841/1447 holdout, and <= 2.5 mm side."""
    side = int(crop_side)
    validate_bridge_crop_shape((side, side, side), float(voxel_size_um))

    canon = canonicalize_scroll_id(scroll_id)
    for unseen_code in DISTILL_UNSEEN_EVAL_SCROLL_CODES:
        unseen_sid = f"{_SCROLL_PREFIX}{unseen_code}"
        if canon == unseen_sid or unseen_sid.lower() in str(scroll_id).lower():
            raise ValueError(f"{unseen_sid} is 100% held out for zero-shot evaluation and blocked from distillation")
    for unseen_vid in DISTILL_UNSEEN_EVAL_VOLUME_IDS:
        if unseen_vid in str(volume_id):
            raise ValueError(f"Unseen evaluation volume {unseen_vid} is blocked from distillation")

    oz, oy, ox = (int(v) for v in origin_zyx)
    if oz < 0 or oy < 0 or ox < 0:
        raise ValueError(f"Negative cube origin {origin_zyx} is invalid")

    cube_box = (oz, oz + side, oy, oy + side, ox, ox + side)
    for ex_box in excluded_boxes_zyx:
        if _boxes_overlap_3d(cube_box, tuple(int(v) for v in ex_box)):
            raise ValueError(
                f"Training cube {cube_box} on {canon or scroll_id} overlaps held-out evaluation box {ex_box}"
            )

    level_scale = 1 << int(coordinate_level)
    z_hi_l0 = (oz + side) * level_scale
    matched_gp = match_gp2027_reserved_spec(scroll_id) or match_gp2027_reserved_spec(volume_id)
    if matched_gp is not None:
        z_tot_l0 = int(z_total_l0_override) if z_total_l0_override is not None else matched_gp.z_total_l0
        z_cut_l0 = (2 * z_tot_l0) // 3
        if z_hi_l0 > z_cut_l0:
            raise ValueError(
                f"Reserved-zone violation on {matched_gp.scroll_id}: z_hi_l0={z_hi_l0} > floor(2*Z/3)={z_cut_l0}"
            )

    region = TrainingRegionRecord(
        scroll_id=canon or scroll_id,
        volume_id=str(volume_id),
        voxel_size_um=float(voxel_size_um),
        z_min_l0=float(oz),
        z_max_l0=float(oz + side),
        y_min_l0=float(oy),
        y_max_l0=float(oy + side),
        x_min_l0=float(ox),
        x_max_l0=float(ox + side),
        coordinate_level=int(coordinate_level),
        z_total_l0_override=z_total_l0_override,
        source_tier="MIT",
        notes="Bridge-to-3D dense teacher distillation cube",
    )
    return validate_training_region_non_reserved(
        region,
        allow_gp2027_lower_two_thirds=True,
        enforce_eval_holdouts=True,
    )


# ---------------------------------------------------------------------------
# 1. Multi-Axis / Adaptive-Sector 3D Poisson Foliation Teacher
# ---------------------------------------------------------------------------


def select_adaptive_foliation_axes(
    n_phi_dhw3: np.ndarray,
    foreground_mask_dhw: np.ndarray,
    *,
    d0_zyx: np.ndarray,
    v0_zyx: np.ndarray,
    mode: str = "auto",
    dual_threshold_rad: float = 0.60,
    triple_threshold_rad: float = 1.85,
) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray]], float]:
    """Select 1, 2, or 3 local projection frames (u_ax, v_ax, d_ax) based on in-crop normal curvature.

    Returns (frames_list, azimuth_span_rad) where each frame is right-handed orthonormal (u, v, d).
    """
    mode_clean = str(mode or "auto").strip().lower()
    if mode_clean not in ("single", "auto", "dual", "triple"):
        raise ValueError(f"Unsupported foliation_axes mode {mode!r}; expected single, auto, dual, or triple")

    d0 = np.asarray(d0_zyx, dtype=np.float64)
    d0 /= max(float(np.linalg.norm(d0)), 1e-8)
    v0 = np.asarray(v0_zyx, dtype=np.float64)
    v0 = v0 - float(np.dot(v0, d0)) * d0
    if float(np.linalg.norm(v0)) < 1e-6:
        fallback = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(np.dot(fallback, d0))) > 0.9:
            fallback = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        v0 = fallback - float(np.dot(fallback, d0)) * d0
    v0 /= max(float(np.linalg.norm(v0)), 1e-8)
    u0 = np.cross(v0, d0)
    u0 /= max(float(np.linalg.norm(u0)), 1e-8)

    def _frame_at_angle(alpha_rad: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ca = math.cos(float(alpha_rad))
        sa = math.sin(float(alpha_rad))
        d_m = ca * d0 + sa * u0
        d_m /= max(float(np.linalg.norm(d_m)), 1e-8)
        u_m = np.cross(v0, d_m)
        u_m /= max(float(np.linalg.norm(u_m)), 1e-8)
        return (u_m.astype(np.float32), v0.astype(np.float32), d_m.astype(np.float32))

    fg = np.asarray(foreground_mask_dhw, dtype=bool)
    if not np.any(fg):
        return ([_frame_at_angle(0.0)], 0.0)

    n_fg = np.asarray(n_phi_dhw3[fg], dtype=np.float64)
    if n_fg.shape[0] > 32768:
        step_s = max(1, n_fg.shape[0] // 32768)
        n_fg = n_fg[::step_s]

    proj_d = n_fg @ d0
    proj_u = n_fg @ u0
    planar_len = np.hypot(proj_d, proj_u)
    planar_ok = planar_len > 0.25
    if int(planar_ok.sum()) < 32:
        return ([_frame_at_angle(0.0)], 0.0)

    # Center angles around circular mean so branch cut at +/-pi never inflates spread.
    mean_c = float(np.mean(proj_d[planar_ok] / planar_len[planar_ok]))
    mean_s = float(np.mean(proj_u[planar_ok] / planar_len[planar_ok]))
    mean_ang = math.atan2(mean_s, mean_c) if (abs(mean_c) + abs(mean_s)) > 1e-6 else 0.0

    raw_ang = np.arctan2(proj_u[planar_ok], proj_d[planar_ok])
    rel_ang = (raw_ang - mean_ang + math.pi) % (2.0 * math.pi) - math.pi
    p05, p15, p25, p50, p75, p85, p95 = np.percentile(rel_ang, [5.0, 15.0, 25.0, 50.0, 75.0, 85.0, 95.0])
    az_span = float(max(0.0, p95 - p05))

    if mode_clean == "single" or (mode_clean == "auto" and az_span <= float(dual_threshold_rad)):
        return ([_frame_at_angle(mean_ang + float(p50))], az_span)

    if mode_clean == "dual" or (mode_clean == "auto" and az_span <= float(triple_threshold_rad)):
        a1 = float(p25)
        a2 = float(p75)
        if (a2 - a1) < 0.50:
            mid = 0.5 * (a1 + a2)
            a1, a2 = mid - 0.28, mid + 0.28
        return ([_frame_at_angle(mean_ang + a1), _frame_at_angle(mean_ang + a2)], az_span)

    a_lo = float(p15)
    a_mid = float(p50)
    a_hi = float(p85)
    if (a_hi - a_lo) < 0.90:
        a_lo, a_hi = a_mid - 0.50, a_mid + 0.50
    return (
        [
            _frame_at_angle(mean_ang + a_lo),
            _frame_at_angle(mean_ang + a_mid),
            _frame_at_angle(mean_ang + a_hi),
        ],
        az_span,
    )


def _score_foliation_axis_3d(
    *,
    phi_full: np.ndarray,
    n_phi: np.ndarray,
    n_phi_dev: Sequence[torch.Tensor | np.ndarray],
    ct_sample_src: torch.Tensor | np.ndarray,
    u_ax: np.ndarray,
    v_ax: np.ndarray,
    d_ax: np.ndarray,
    crop_shape_zyx: tuple[int, int, int],
    foliation_step_vox: float,
    reader_models: Sequence[nn.Module | Callable[[torch.Tensor], torch.Tensor]],
    crop_stats: tuple[float, float, float, float],
    use_tta: bool,
    dev: torch.device,
    depth_offsets: Sequence[float] | str | None = (0.0,),
    reader_weights: Sequence[float] | str | None = None,
    leaf_batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Evaluate 2.5D Reader models on level sets of phi along one projection axis (u_ax, v_ax, d_ax)."""
    d, h, w = (int(v) for v in crop_shape_zyx)
    center_loc = np.array([0.5 * (d - 1), 0.5 * (h - 1), 0.5 * (w - 1)], dtype=np.float32)
    corners = (
        np.array([[cz, cy, cx] for cz in (0, d - 1) for cy in (0, h - 1) for cx in (0, w - 1)], dtype=np.float32)
        - center_loc
    )
    u_lo, u_hi = int(math.floor(float((corners @ u_ax).min()))), int(math.ceil(float((corners @ u_ax).max())))
    v_lo, v_hi = int(math.floor(float((corners @ v_ax).min()))), int(math.ceil(float((corners @ v_ax).max())))
    w_lo, w_hi = int(math.floor(float((corners @ d_ax).min()))), int(math.ceil(float((corners @ d_ax).max())))

    coarse_uv = 2 if min(d, h, w) >= 64 else 1
    us_s = np.arange(u_lo, u_hi + 1, coarse_uv, dtype=np.float32)
    vs_s = np.arange(v_lo, v_hi + 1, coarse_uv, dtype=np.float32)
    ws_s = np.arange(w_lo, w_hi + 1, coarse_uv, dtype=np.float32)
    pts_vu = center_loc[None, None, :] + vs_s[:, None, None] * v_ax[None, None, :] + us_s[None, :, None] * u_ax[None, None, :]
    pts_wvu = pts_vu[None] + ws_s[:, None, None, None] * d_ax[None, None, None, :]
    in_b = (
        (pts_wvu[..., 0] >= 0)
        & (pts_wvu[..., 0] <= d - 1)
        & (pts_wvu[..., 1] >= 0)
        & (pts_wvu[..., 1] <= h - 1)
        & (pts_wvu[..., 2] >= 0)
        & (pts_wvu[..., 2] <= w - 1)
    )
    phi_wvu = _sample_vol3d_trilinear(
        phi_full,
        pts_wvu[..., 0],
        pts_wvu[..., 1],
        pts_wvu[..., 2],
        cval=0.0,
        nearest_border=False,
        device=dev,
    )
    phi_wvu = np.where(in_b, phi_wvu, np.nan)
    finite_phi = phi_wvu[np.isfinite(phi_wvu)]
    if finite_phi.size < 16:
        return (
            np.full((d, h, w), -8.0, dtype=np.float32),
            np.zeros((d, h, w), dtype=np.float32),
            0,
        )

    step_phi = max(1.0, float(foliation_step_vox))
    phi_min = float(np.percentile(finite_phi, 1.0))
    phi_max = float(np.percentile(finite_phi, 99.0))
    levels = np.arange(phi_min, phi_max + 0.5 * step_phi, step_phi, dtype=np.float32)
    k_total = len(levels)

    us_full = np.arange(u_lo, u_hi + 1, dtype=np.float32)
    vs_full = np.arange(v_lo, v_hi + 1, dtype=np.float32)
    v_all, u_all = len(vs_full), len(us_full)

    l_leaves = np.full((k_total, v_all, u_all), -8.0, dtype=np.float32)
    m_leaves = np.zeros((k_total, v_all, u_all), dtype=np.float32)
    w_leaves = np.zeros((k_total, v_all, u_all), dtype=np.float32)
    p0_w = phi_wvu[:-1]
    p1_w = phi_wvu[1:]
    # Require positive directional slope d(phi)/dw >= 0.15 so near-grazing rays do not foreshorten glyphs.
    min_dphi = 0.15 * float(coarse_uv)
    valid_seg = np.isfinite(p0_w) & np.isfinite(p1_w) & ((p1_w - p0_w) > max(1e-4, min_dphi))
    if not np.any(valid_seg):
        valid_seg = np.isfinite(p0_w) & np.isfinite(p1_w) & (p1_w > p0_w + 1e-4)

    min_coarse_pts = 64 if min(d, h, w) >= 64 else 12
    min_full_pts = 320 if min(d, h, w) >= 64 else 24
    extracted_leaves: list[tuple[int, int, int, int, int, np.ndarray, np.ndarray, np.ndarray | None]] = []

    for k_i, c_lvl in enumerate(levels):
        cross = valid_seg & (p0_w <= c_lvl) & (p1_w >= c_lvl)
        has_c = cross.any(axis=0)
        if int(has_c.sum()) < min_coarse_pts:
            continue
        k_idx = np.argmax(cross, axis=0)
        vv_g, uu_g = np.nonzero(has_c)
        kk_g = k_idx[vv_g, uu_g]
        v0_val = p0_w[kk_g, vv_g, uu_g]
        v1_val = p1_w[kk_g, vv_g, uu_g]
        frac = np.clip((c_lvl - v0_val) / np.maximum(v1_val - v0_val, 1e-6), 0.0, 1.0)
        w_cross = ws_s[kk_g] + frac * float(coarse_uv)

        vc0, vc1 = int(vv_g.min()), int(vv_g.max()) + 1
        uc0, uc1 = int(uu_g.min()), int(uu_g.max()) + 1
        hc_c, wc_c = vc1 - vc0, uc1 - uc0
        if hc_c < 4 or wc_c < 4:
            continue
        w_grid = np.zeros((hc_c, wc_c), dtype=np.float32)
        m_grid = np.zeros((hc_c, wc_c), dtype=np.float32)
        w_grid[vv_g - vc0, uu_g - uc0] = w_cross
        m_grid[vv_g - vc0, uu_g - uc0] = 1.0

        vf0 = int(vc0 * coarse_uv)
        vf1 = min(v_all, int((vc1 - 1) * coarse_uv) + 1)
        uf0 = int(uc0 * coarse_uv)
        uf1 = min(u_all, int((uc1 - 1) * coarse_uv) + 1)
        hf, wf = vf1 - vf0, uf1 - uf0
        if hf < 8 or wf < 8:
            continue
        den = ndimage.gaussian_filter(m_grid, sigma=0.8, mode="constant", cval=0.0)
        w_s = ndimage.gaussian_filter(w_grid, sigma=0.8, mode="constant", cval=0.0) / np.maximum(den, 1e-6)
        if coarse_uv > 1:
            gy_f = (np.arange(hf, dtype=np.float32) / float(coarse_uv))[:, None]
            gx_f = (np.arange(wf, dtype=np.float32) / float(coarse_uv))[None, :]
            gc_xy = np.stack([np.broadcast_to(gy_f, (hf, wf)).ravel(), np.broadcast_to(gx_f, (hf, wf)).ravel()], axis=0)
            w_full = ndimage.map_coordinates(w_s, gc_xy, order=1, mode="nearest").reshape(hf, wf)
            valid_f = ndimage.map_coordinates(m_grid, gc_xy, order=1, mode="constant", cval=0.0).reshape(hf, wf) > 0.45
        else:
            w_full = w_s
            valid_f = m_grid > 0.45

        pts_hw3 = (
            center_loc[None, None, :]
            + vs_full[vf0:vf1, None, None] * v_ax[None, None, :]
            + us_full[None, uf0:uf1, None] * u_ax[None, None, :]
            + w_full[..., None] * d_ax[None, None, :]
        ).astype(np.float32)
        in_c2d = (
            (pts_hw3[..., 0] >= 0)
            & (pts_hw3[..., 0] <= d - 1)
            & (pts_hw3[..., 1] >= 0)
            & (pts_hw3[..., 1] <= h - 1)
            & (pts_hw3[..., 2] >= 0)
            & (pts_hw3[..., 2] <= w - 1)
        )
        valid_hw = valid_f & in_c2d
        if int(valid_hw.sum()) < min_full_pts:
            continue
        extracted_leaves.append((k_i, vf0, vf1, uf0, uf1, pts_hw3, valid_hw, w_full))

    n_scored = score_foliation_leaves_batched_25d(
        extracted_leaves,
        ct_sample_src=ct_sample_src,
        n_phi_dev=n_phi_dev,
        reader_models=reader_models,
        crop_stats=crop_stats,
        use_tta=use_tta,
        dev=dev,
        l_leaves=l_leaves,
        m_leaves=m_leaves,
        w_leaves=w_leaves,
        depth_offsets=depth_offsets,
        reader_weights=reader_weights,
        leaf_batch_size=leaf_batch_size,
    )

    zz_rel, yy_rel, xx_rel = np.meshgrid(
        np.arange(d, dtype=np.float32) - center_loc[0],
        np.arange(h, dtype=np.float32) - center_loc[1],
        np.arange(w, dtype=np.float32) - center_loc[2],
        indexing="ij",
    )
    v_vox = zz_rel * v_ax[0] + yy_rel * v_ax[1] + xx_rel * v_ax[2] - float(v_lo)
    u_vox = zz_rel * u_ax[0] + yy_rel * u_ax[1] + xx_rel * u_ax[2] - float(u_lo)
    w_vox_actual = zz_rel * d_ax[0] + yy_rel * d_ax[1] + xx_rel * d_ax[2]
    k_vox = (phi_full - float(phi_min)) / step_phi
    l_3d = _sample_vol3d_trilinear(l_leaves, k_vox, v_vox, u_vox, cval=-8.0, nearest_border=False, device=dev)
    cov_3d = _sample_vol3d_trilinear(m_leaves, k_vox, v_vox, u_vox, cval=0.0, nearest_border=False, device=dev)
    w_expected = _sample_vol3d_trilinear(w_leaves, k_vox, v_vox, u_vox, cval=0.0, nearest_border=True, device=dev)
    align_cos = np.maximum(
        n_phi[..., 0] * float(d_ax[0]) + n_phi[..., 1] * float(d_ax[1]) + n_phi[..., 2] * float(d_ax[2]),
        0.0,
    ).astype(np.float32)
    same_branch = (
        (cov_3d > 0.35)
        & (align_cos > 0.12)
        & (np.abs(w_vox_actual - w_expected) <= max(4.0, 2.25 * float(step_phi)))
    )
    axis_weight = np.where(same_branch, np.clip(cov_3d, 0.0, 1.0) * (align_cos**4), 0.0).astype(np.float32)
    return l_3d, axis_weight, n_scored


@dataclass(frozen=True)
class MultiAxisBridgeResult:
    """Output of multi-axis 3D Poisson foliation teacher (plus raw 2.5D logits for multi-arm fusion)."""

    prob_dhw: np.ndarray
    logit_dhw: np.ndarray
    reader_logit_dhw: np.ndarray
    recto_gate_dhw: np.ndarray
    num_axes: int
    azimuth_span_rad: float
    num_charts: int
    nms_voxel_count: int
    crop_extents_um: tuple[float, float, float]


def infer_multiaxis_poisson_crop_bridge_3d(
    ct_u8_dhw: np.ndarray,
    *,
    crop_origin_zyx: tuple[int, int, int],
    voxel_um: float,
    umbilicus: UmbilicusCurve,
    reader_models: Sequence[nn.Module | Callable[[torch.Tensor], torch.Tensor]],
    stos_models: Sequence[StosNet] | None = None,
    surface_m7_prob_dhw: np.ndarray | None = None,
    cdf_lut_256: np.ndarray | None = None,
    stos_upsample_factor: int = 1,
    stos_base_pitch_um: float = BASE_STOS_PITCH_UM,
    normal_nms_radius_vox: float = DEFAULT_NORMAL_NMS_RADIUS_VOX,
    foliation_step_vox: float = 2.0,
    foliation_axes: str = "auto",
    depth_offsets: Sequence[float] | str | None = (0.0,),
    reader_weights: Sequence[float] | str | None = None,
    leaf_batch_size: int = 32,
    nms_sharpness: float = 8.0,
    weight_25d: float = 0.75,
    weight_3d: float = 0.25,
    tta_flips: bool | None = None,
    device: str | torch.device = "cpu",
) -> MultiAxisBridgeResult:
    """Adaptive multi-axis 3D Poisson foliation bridge eliminating inner-wrap glyph foreshortening."""
    ct_u8 = np.asarray(ct_u8_dhw, dtype=np.uint8)
    extents_um = validate_bridge_crop_shape(ct_u8.shape, voxel_um)
    d, h, w = ct_u8.shape
    dev = torch.device(device)
    use_tta = (dev.type == "cuda") if tta_flips is None else bool(tta_flips)

    raw_t = torch.from_numpy(ct_u8)
    valid_t = tile_validity_u8(raw_t, min(MASK_TILE, d, h, w))
    valid_np = valid_t.numpy()
    if cdf_lut_256 is not None:
        ct_f = match_ct_cdf(raw_t, cdf_lut_256, valid_t).numpy().astype(np.float32)
    else:
        ct_f = np.where(valid_np, ct_u8.astype(np.float32) / 255.0, 0.0).astype(np.float32)

    if not np.any(valid_np):
        empty_f = np.zeros((d, h, w), dtype=np.float32)
        empty_l = np.full((d, h, w), -8.0, dtype=np.float32)
        return MultiAxisBridgeResult(
            prob_dhw=empty_f,
            logit_dhw=empty_l,
            reader_logit_dhw=empty_l,
            recto_gate_dhw=empty_f,
            num_axes=0,
            azimuth_span_rad=0.0,
            num_charts=0,
            nms_voxel_count=0,
            crop_extents_um=extents_um,
        )

    st = 4 if min(d, h, w) >= 64 else max(1, min(d, h, w) // 16)
    sig_t = 4.5 if min(d, h, w) >= 64 else 2.0
    with torch.no_grad():
        ct_dev_t = torch.from_numpy(ct_f)[None, None].to(dev)
        if surface_m7_prob_dhw is not None:
            m7_np = np.clip(np.asarray(surface_m7_prob_dhw, dtype=np.float32), 0.0, 1.0)
            m7_dev = _gaussian_filter3d_torch(torch.from_numpy(m7_np)[None, None].to(dev), 0.9)
            orient_dev = 0.60 * ct_dev_t + 0.40 * m7_dev
        else:
            orient_dev = ct_dev_t

        gz_t = _gaussian_filter3d_torch(orient_dev, 1.1, order=(1, 0, 0))
        gy_t = _gaussian_filter3d_torch(orient_dev, 1.1, order=(0, 1, 0))
        gx_t = _gaussian_filter3d_torch(orient_dev, 1.1, order=(0, 0, 1))
        j_stack = torch.cat(
            [gz_t * gz_t, gy_t * gy_t, gx_t * gx_t, gz_t * gy_t, gz_t * gx_t, gy_t * gx_t],
            dim=1,
        )
        j_smooth = _gaussian_filter3d_torch(j_stack, sig_t, stride=(st, st, st))[0].cpu().numpy()
        j_zz, j_yy, j_xx, j_zy, j_zx, j_yx = (j_smooth[i] for i in range(6))
        del orient_dev, gz_t, gy_t, gx_t, j_stack

    n_c = _dominant_eigenvector_3x3_sym(j_zz, j_yy, j_xx, j_zy, j_zx, j_yx)
    oz, oy, ox = (int(v) for v in crop_origin_zyx)
    zc = oz + np.arange(0, d, st, dtype=np.float32)
    yc = oy + np.arange(0, h, st, dtype=np.float32)
    xc = ox + np.arange(0, w, st, dtype=np.float32)
    zz_c, yy_c, xx_c = np.meshgrid(zc, yc, xc, indexing="ij")
    _, _, n_aligned_c = umbilicus.orient_recto_normals_and_frame(np.stack([zz_c, yy_c, xx_c], axis=-1), n_c)
    for ci in range(3):
        n_aligned_c[..., ci] = ndimage.gaussian_filter(n_aligned_c[..., ci], sigma=1.2, mode="nearest")
    n_aligned_c /= np.maximum(np.linalg.norm(n_aligned_c, axis=-1, keepdims=True), 1e-6)

    phi_c = solve_poisson_foliation_3d(n_aligned_c, grid_stride=float(st))
    phi_full = (
        F.interpolate(torch.from_numpy(phi_c[None, None]), size=(d, h, w), mode="trilinear", align_corners=True)[0, 0]
        .numpy()
        .astype(np.float32)
    )
    pgz, pgy, pgx = np.gradient(phi_full)
    n_phi = np.stack([pgz, pgy, pgx], axis=-1).astype(np.float32)
    n_phi /= np.maximum(np.linalg.norm(n_phi, axis=-1, keepdims=True), 1e-6)

    ct_pos = ct_f[valid_np]
    p1_v, p99_v = np.percentile(ct_pos, [1.0, 99.0])
    p1_f, p99_f = float(p1_v), float(p99_v)
    if p99_f <= p1_f + 1e-6:
        p1_f, p99_f = float(ct_pos.min()), float(ct_pos.max())
    cl_all = np.clip(ct_pos, p1_f, p99_f)
    med_f = float(np.median(cl_all))
    mad_f = float(np.median(np.abs(cl_all - med_f)))
    std_f = float(np.std(cl_all))
    sc_f = 1.4826 * mad_f
    if sc_f < max(1e-5, 0.1 * std_f):
        sc_f = max(std_f, 1e-4)
    crop_stats = (p1_f, p99_f, med_f, float(sc_f))

    air_cut = float(np.percentile(ct_pos, 15.0))
    fg_papyrus = valid_np & (ct_f > max(air_cut, 0.12))

    center_world = np.array([[oz + 0.5 * d, oy + 0.5 * h, ox + 0.5 * w]], dtype=np.float64)
    d0_ax = umbilicus.inward_radial_zyx(center_world)[0].astype(np.float32)
    d0_ax /= max(float(np.linalg.norm(d0_ax)), 1e-8)
    t_scroll = umbilicus.axis_tangent_zyx(oz + 0.5 * d).astype(np.float32).reshape(3)
    v0_ax = t_scroll - float(np.dot(t_scroll, d0_ax)) * d0_ax
    if float(np.linalg.norm(v0_ax)) < 1e-6:
        v0_ax = np.array([1.0, 0.0, 0.0], dtype=np.float32) - float(d0_ax[0]) * d0_ax
    v0_ax /= max(float(np.linalg.norm(v0_ax)), 1e-8)

    frames, az_span = select_adaptive_foliation_axes(
        n_phi,
        fg_papyrus,
        d0_zyx=d0_ax,
        v0_zyx=v0_ax,
        mode=foliation_axes,
    )

    ct_sample_src: torch.Tensor | np.ndarray = ct_dev_t if dev.type == "cuda" else ct_f
    n_phi_dev: list[torch.Tensor | np.ndarray] = [
        (torch.from_numpy(np.ascontiguousarray(n_phi[..., ci]))[None, None].to(dev) if dev.type == "cuda" else n_phi[..., ci])
        for ci in range(3)
    ]

    if len(frames) == 1:
        u_m, v_m, d_m = frames[0]
        l_3d, _, total_charts = _score_foliation_axis_3d(
            phi_full=phi_full,
            n_phi=n_phi,
            n_phi_dev=n_phi_dev,
            ct_sample_src=ct_sample_src,
            u_ax=u_m,
            v_ax=v_m,
            d_ax=d_m,
            crop_shape_zyx=(d, h, w),
            foliation_step_vox=foliation_step_vox,
            reader_models=reader_models,
            crop_stats=crop_stats,
            use_tta=use_tta,
            dev=dev,
            depth_offsets=depth_offsets,
            reader_weights=reader_weights,
            leaf_batch_size=leaf_batch_size,
        )
    else:
        num_acc = np.zeros((d, h, w), dtype=np.float64)
        den_acc = np.zeros((d, h, w), dtype=np.float64)
        fallback_max = np.full((d, h, w), -8.0, dtype=np.float32)
        total_charts = 0
        for u_m, v_m, d_m in frames:
            l_m, w_m, n_ch = _score_foliation_axis_3d(
                phi_full=phi_full,
                n_phi=n_phi,
                n_phi_dev=n_phi_dev,
                ct_sample_src=ct_sample_src,
                u_ax=u_m,
                v_ax=v_m,
                d_ax=d_m,
                crop_shape_zyx=(d, h, w),
                foliation_step_vox=foliation_step_vox,
                reader_models=reader_models,
                crop_stats=crop_stats,
                use_tta=use_tta,
                dev=dev,
                depth_offsets=depth_offsets,
                reader_weights=reader_weights,
                leaf_batch_size=leaf_batch_size,
            )
            total_charts += n_ch
            eff_w = w_m.astype(np.float64)
            num_acc += eff_w * l_m.astype(np.float64)
            den_acc += eff_w
            valid_m = eff_w > 0.0
            if np.any(valid_m):
                fallback_max = np.where(valid_m, np.maximum(fallback_max, l_m), fallback_max)
        l_3d = np.where(den_acc > 0.0, num_acc / np.maximum(den_acc, 1e-12), fallback_max).astype(np.float32)

    rad = max(float(normal_nms_radius_vox), 0.5)
    ring_offsets = (-5.5 * rad, -4.0 * rad, -2.8 * rad, -2.0 * rad, 2.0 * rad, 2.8 * rad, 4.0 * rad, 5.5 * rad)
    sharp = max(float(nms_sharpness), 1.0)

    if dev.type == "cuda":
        with torch.no_grad():
            l_3d_t = torch.from_numpy(l_3d)[None, None].to(dev)
            n_phi_t = torch.from_numpy(n_phi).to(dev)
            zz0_t, yy0_t, xx0_t = torch.meshgrid(
                torch.arange(d, device=dev, dtype=torch.float32),
                torch.arange(h, device=dev, dtype=torch.float32),
                torch.arange(w, device=dev, dtype=torch.float32),
                indexing="ij",
            )
            near_max_t = l_3d_t[0, 0].clone()
            for tau in (-rad, rad):
                val_n_t = _sample_vol3d_trilinear_dev(
                    l_3d_t,
                    zz0_t + tau * n_phi_t[..., 0],
                    yy0_t + tau * n_phi_t[..., 1],
                    xx0_t + tau * n_phi_t[..., 2],
                )
                torch.maximum(near_max_t, val_n_t, out=near_max_t)

            ring_max_t = torch.full((d, h, w), -20.0, device=dev, dtype=torch.float32)
            for tau in ring_offsets:
                val_r_t = _sample_vol3d_trilinear_dev(
                    l_3d_t,
                    zz0_t + tau * n_phi_t[..., 0],
                    yy0_t + tau * n_phi_t[..., 1],
                    xx0_t + tau * n_phi_t[..., 2],
                )
                torch.maximum(ring_max_t, val_r_t, out=ring_max_t)

            gate_peak_t = torch.sigmoid(torch.clamp((near_max_t - ring_max_t) * sharp, -20.0, 20.0))
            ct_sm_t = _gaussian_filter3d_torch(ct_dev_t, 1.1)[0, 0]
            papyrus_gate_t = torch.sigmoid(torch.clamp((ct_sm_t - air_cut) / 0.04, -20.0, 20.0))
            gate_np = (gate_peak_t * papyrus_gate_t).cpu().numpy().astype(np.float32)
            recto_gate_dhw = np.where(valid_np, gate_np, 0.0).astype(np.float32)
            del l_3d_t, n_phi_t, zz0_t, yy0_t, xx0_t, near_max_t, ring_max_t, gate_peak_t, ct_sm_t, papyrus_gate_t
    else:
        zz0, yy0, xx0 = np.meshgrid(
            np.arange(d, dtype=np.float32),
            np.arange(h, dtype=np.float32),
            np.arange(w, dtype=np.float32),
            indexing="ij",
        )
        near_max = l_3d.copy()
        for tau in (-rad, rad):
            val_n = _sample_vol3d_trilinear(
                l_3d,
                zz0 + tau * n_phi[..., 0],
                yy0 + tau * n_phi[..., 1],
                xx0 + tau * n_phi[..., 2],
                nearest_border=True,
                device=dev,
            )
            np.maximum(near_max, val_n, out=near_max)

        ring_max = np.full((d, h, w), -20.0, dtype=np.float32)
        for tau in ring_offsets:
            val_r = _sample_vol3d_trilinear(
                l_3d,
                zz0 + tau * n_phi[..., 0],
                yy0 + tau * n_phi[..., 1],
                xx0 + tau * n_phi[..., 2],
                nearest_border=True,
                device=dev,
            )
            np.maximum(ring_max, val_r, out=ring_max)

        gate_peak = (1.0 / (1.0 + np.exp(-np.clip((near_max - ring_max) * sharp, -20.0, 20.0)))).astype(np.float32)
        with torch.no_grad():
            ct_sm = _gaussian_filter3d_torch(ct_dev_t, 1.1)[0, 0].numpy()
        papyrus_gate = (1.0 / (1.0 + np.exp(-np.clip((ct_sm - air_cut) / 0.04, -20.0, 20.0)))).astype(np.float32)
        recto_gate_dhw = np.where(valid_np, gate_peak * papyrus_gate, 0.0).astype(np.float32)

    del ct_dev_t, n_phi_dev

    stos_logit_dhw: np.ndarray | None = None
    if stos_models:
        stos_logit_dhw = predict_stos3d_crop_logits(
            stos_models,
            ct_u8,
            voxel_um=voxel_um,
            upsample_factor=stos_upsample_factor,
            cdf_lut_256=cdf_lut_256,
            base_pitch_um=stos_base_pitch_um,
            device=dev,
        )

    logit_dhw, prob_dhw = fuse_25d_and_stos3d_logits(
        reader_logit_dhw=l_3d,
        recto_gate_dhw=recto_gate_dhw,
        stos_logit_dhw=stos_logit_dhw,
        weight_25d=weight_25d,
        weight_3d=weight_3d,
    )
    return MultiAxisBridgeResult(
        prob_dhw=prob_dhw,
        logit_dhw=logit_dhw,
        reader_logit_dhw=l_3d,
        recto_gate_dhw=recto_gate_dhw,
        num_axes=len(frames),
        azimuth_span_rad=round(float(az_span), 5),
        num_charts=total_charts,
        nms_voxel_count=int((recto_gate_dhw >= 0.5).sum()),
        crop_extents_um=extents_um,
    )


# ---------------------------------------------------------------------------
# 2. Phase 1: 8-Scroll Stratified Dense 3D Teacher Cube Harvester
# ---------------------------------------------------------------------------


def _estimate_scroll_radial_span_vox(
    vol: VolumeSliceSource,
    umb: UmbilicusCurve,
    z_mid: float,
) -> float:
    """Estimate active papyrus radial span around umbilicus at z_mid without reading huge L0 slabs."""
    _, sy, sx = (int(v) for v in vol.shape)
    yc_a, xc_a = umb.center_yx(float(z_mid))
    yc, xc = float(yc_a), float(xc_a)
    max_box_r = max(
        32.0,
        min(yc, float(sy - 1) - yc, xc, float(sx - 1) - xc, 0.44 * float(min(sy, sx))),
    )
    return float(max_box_r)


def propose_stratified_scroll_cube_origins(
    spec: DistillScrollSpec,
    vol: VolumeSliceSource,
    umb: UmbilicusCurve,
    *,
    crop_side: int = 256,
    target_cubes: int = 8,
    seed: int = 1337,
) -> list[tuple[int, int, int]]:
    """Propose inner/mid/outer radial cube origins around umbilicus strictly inside non-reserved bounds."""
    side = int(crop_side)
    sz, sy, sx = (int(v) for v in vol.shape)
    z_lo = max(0, int(spec.allowed_z_range[0]))
    z_hi = min(sz, int(spec.allowed_z_range[1]))

    matched_gp = match_gp2027_reserved_spec(spec.scroll_id) or match_gp2027_reserved_spec(spec.volume_id)
    if matched_gp is not None:
        z_cut_lvl = matched_gp.reserved_z_start_l0 // spec.level_scale_to_l0
        z_hi = min(z_hi, int(z_cut_lvl))

    if z_hi - z_lo < side:
        raise ValueError(f"{spec.scroll_id}: allowed Z range [{z_lo}, {z_hi}) smaller than crop_side={side}")
    if sy < side or sx < side:
        raise ValueError(f"{spec.scroll_id}: volume YX {(sy, sx)} smaller than crop_side={side}")

    rng = np.random.default_rng(int(seed))
    n_candidates = max(int(target_cubes) * 5, 24)
    z_starts_max = z_hi - side
    z_anchors = np.linspace(z_lo, z_starts_max, min(max(int(target_cubes), 4), max(z_starts_max - z_lo + 1, 1)))
    radial_fracs = (0.20, 0.42, 0.64, 0.82)
    half = 0.5 * float(side)

    candidates: list[tuple[int, int, int]] = []
    seen_boxes: set[tuple[int, int, int]] = set()
    base_theta = float(rng.uniform(0.0, 2.0 * math.pi))

    for idx in range(n_candidates):
        za = float(z_anchors[idx % len(z_anchors)])
        z_jit = int(rng.integers(-min(96, max(1, (z_starts_max - z_lo) // 6)), min(96, max(1, (z_starts_max - z_lo) // 6)) + 1))
        oz = int(np.clip(int(round(za)) + z_jit, z_lo, z_starts_max))
        z_center = float(oz) + half
        yc_a, xc_a = umb.center_yx(z_center)
        yc, xc = float(yc_a), float(xc_a)
        r_max = _estimate_scroll_radial_span_vox(vol, umb, z_center)

        rf = radial_fracs[idx % len(radial_fracs)]
        theta = base_theta + float(idx) * 2.399963229728653  # Golden-angle azimuthal coverage
        rad = rf * r_max
        cy = yc + rad * math.sin(theta)
        cx = xc + rad * math.cos(theta)
        oy = int(np.clip(int(round(cy - half)), 0, sy - side))
        ox = int(np.clip(int(round(cx - half)), 0, sx - side))

        quant_key = (oz // max(1, side // 2), oy // max(1, side // 2), ox // max(1, side // 2))
        if quant_key in seen_boxes:
            continue
        cube_box = (oz, oz + side, oy, oy + side, ox, ox + side)
        if any(_boxes_overlap_3d(cube_box, ex) for ex in spec.excluded_boxes_zyx):
            continue
        try:
            validate_distill_cube_non_reserved(
                scroll_id=spec.scroll_id,
                volume_id=spec.volume_id,
                voxel_size_um=spec.voxel_size_um,
                origin_zyx=(oz, oy, ox),
                crop_side=side,
                coordinate_level=spec.resolution_level,
                excluded_boxes_zyx=spec.excluded_boxes_zyx,
            )
        except ValueError:
            continue
        seen_boxes.add(quant_key)
        candidates.append((oz, oy, ox))

    if not candidates:
        oz = z_lo
        oy = max(0, (sy - side) // 2)
        ox = max(0, (sx - side) // 2)
        validate_distill_cube_non_reserved(
            scroll_id=spec.scroll_id,
            volume_id=spec.volume_id,
            voxel_size_um=spec.voxel_size_um,
            origin_zyx=(oz, oy, ox),
            crop_side=side,
            coordinate_level=spec.resolution_level,
            excluded_boxes_zyx=spec.excluded_boxes_zyx,
        )
        candidates.append((oz, oy, ox))
    return candidates


@dataclass
class HarvestedTeacherCube:
    """In-memory or disk-cached uint8 3D Teacher supervision cube."""

    cube_id: str
    scroll_id: str
    volume_id: str
    voxel_size_um: float
    coordinate_level: int
    origin_zyx: tuple[int, int, int]
    crop_side: int
    valid_fraction: float
    recto_gate_fraction: float
    teacher_pos_fraction: float
    num_axes: int
    npz_path: Path
    ct_u8: np.ndarray | None = None
    teacher_prob_u8: np.ndarray | None = None
    recto_gate_u8: np.ndarray | None = None

    def ensure_loaded(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.ct_u8 is not None and self.teacher_prob_u8 is not None and self.recto_gate_u8 is not None:
            return self.ct_u8, self.teacher_prob_u8, self.recto_gate_u8
        with np.load(self.npz_path, allow_pickle=False) as data:
            self.ct_u8 = np.asarray(data["ct_u8"], dtype=np.uint8)
            self.teacher_prob_u8 = np.asarray(data["teacher_prob_u8"], dtype=np.uint8)
            self.recto_gate_u8 = np.asarray(data["recto_gate_u8"], dtype=np.uint8)
        return self.ct_u8, self.teacher_prob_u8, self.recto_gate_u8


def _save_cube_npz_atomic(
    path: Path,
    *,
    ct_u8: np.ndarray,
    teacher_prob_u8: np.ndarray,
    recto_gate_u8: np.ndarray,
    meta: Mapping[str, Any],
) -> Path:
    target = _assert_safe_output_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".npz", dir=str(target.parent))
    os.close(fd)
    tmp_p = Path(tmp_name)
    try:
        np.savez_compressed(
            tmp_p,
            ct_u8=np.asarray(ct_u8, dtype=np.uint8),
            teacher_prob_u8=np.asarray(teacher_prob_u8, dtype=np.uint8),
            recto_gate_u8=np.asarray(recto_gate_u8, dtype=np.uint8),
            meta_json=np.array(json.dumps(dict(meta)), dtype="<U4096"),
        )
        os.replace(tmp_p, target)
    finally:
        if tmp_p.exists():
            tmp_p.unlink(missing_ok=True)
    return target


def _copy_with_retries(src: Path, dst: Path, *, max_attempts: int = 3) -> Path:
    target = _assert_safe_output_path(dst)
    last_err: Exception | None = None
    for attempt in range(max(1, int(max_attempts))):
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".part", dir=str(target.parent))
            os.close(fd)
            tmp_p = Path(tmp_name)
            try:
                shutil.copy2(src, tmp_p)
                os.replace(tmp_p, target)
                return target
            finally:
                if tmp_p.exists():
                    tmp_p.unlink(missing_ok=True)
        except OSError as exc:
            last_err = exc
            if attempt + 1 < max_attempts:
                time.sleep(0.5 * float(2**attempt))
    assert last_err is not None
    raise last_err


def harvest_teacher_distill_cubes(
    *,
    reader_models: Sequence[nn.Module | Callable[[torch.Tensor], torch.Tensor]],
    cache_dir: str | Path,
    manifest_output_path: str | Path,
    persist_cache_dir: str | Path | None = None,
    corpus: Sequence[DistillScrollSpec] | None = None,
    volume_overrides: Mapping[str, Any] | None = None,
    umbilicus_overrides: Mapping[str, UmbilicusCurve] | None = None,
    cubes_per_scroll: int = 8,
    crop_side: int = 256,
    min_valid_fraction: float = 0.15,
    foliation_step_vox: float = 2.0,
    foliation_axes: str = "auto",
    normal_nms_radius_vox: float = DEFAULT_NORMAL_NMS_RADIUS_VOX,
    preload_into_ram: bool = True,
    device: str | torch.device = "cpu",
    seed: int = 1337,
    log_fn: Callable[[str], None] | None = None,
) -> tuple[list[HarvestedTeacherCube], dict[str, Any]]:
    """Harvest resumable dense uint8 3D Teacher cubes across 8 non-reserved scrolls."""
    if not reader_models:
        raise ValueError("harvest_teacher_distill_cubes requires at least one 2.5D reader model")

    c_dir = _assert_safe_output_path(cache_dir)
    c_dir.mkdir(parents=True, exist_ok=True)
    p_dir = _assert_safe_output_path(persist_cache_dir) if persist_cache_dir is not None else None
    if p_dir is not None:
        p_dir.mkdir(parents=True, exist_ok=True)

    specs = tuple(corpus) if corpus is not None else default_distill_8scroll_corpus()
    if not specs:
        raise ValueError("corpus must contain at least one DistillScrollSpec")

    harvest_index_path = c_dir / "harvest_index.json"
    l3_cache = c_dir / "zarr_l3_cache"
    zarr_cache = c_dir / "zarr_l0_chunks"

    harvested: list[HarvestedTeacherCube] = []
    region_records: list[TrainingRegionRecord] = []
    t0_all = time.monotonic()

    for s_idx, spec in enumerate(specs):
        sid = spec.scroll_id
        side = min(int(crop_side), int(math.floor(MAX_PRIZE_CROP_UM / float(spec.voxel_size_um))))
        side = (side // DEEPEST_STRIDE) * DEEPEST_STRIDE
        if side < DEEPEST_STRIDE:
            side = int(crop_side)
        validate_bridge_crop_shape((side, side, side), spec.voxel_size_um)

        vol_src_raw = (
            volume_overrides[sid]
            if (volume_overrides is not None and sid in volume_overrides)
            else spec.s3_volume_url
        )
        vol = (
            vol_src_raw
            if isinstance(vol_src_raw, VolumeSliceSource)
            else VolumeSliceSource(
                vol_src_raw,
                resolution=spec.resolution_level,
                cache_dir=zarr_cache / f"{sid}_r{spec.resolution_level}",
            )
        )

        if umbilicus_overrides is not None and sid in umbilicus_overrides:
            umb = umbilicus_overrides[sid]
        else:
            umb = UmbilicusCurve.estimate_from_volume_l3(vol, cache_dir=l3_cache)

        candidates = propose_stratified_scroll_cube_origins(
            spec,
            vol,
            umb,
            crop_side=side,
            target_cubes=int(cubes_per_scroll),
            seed=int(seed) + 97 * s_idx,
        )

        scroll_cubes: list[HarvestedTeacherCube] = []
        for cand_i, (oz, oy, ox) in enumerate(candidates):
            if len(scroll_cubes) >= int(cubes_per_scroll):
                break
            validate_distill_cube_non_reserved(
                scroll_id=sid,
                volume_id=spec.volume_id,
                voxel_size_um=spec.voxel_size_um,
                origin_zyx=(oz, oy, ox),
                crop_side=side,
                coordinate_level=spec.resolution_level,
                excluded_boxes_zyx=spec.excluded_boxes_zyx,
            )

            cube_id = f"{sid}_z{oz:05d}_y{oy:05d}_x{ox:05d}_s{side}"
            local_npz = c_dir / "cubes" / f"{cube_id}.npz"
            persisted_npz = (p_dir / "cubes" / f"{cube_id}.npz") if p_dir is not None else None

            if not local_npz.is_file() and persisted_npz is not None and persisted_npz.is_file():
                local_npz.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(persisted_npz, local_npz)

            if local_npz.is_file():
                try:
                    with np.load(local_npz, allow_pickle=False) as cached:
                        ct_c = np.asarray(cached["ct_u8"], dtype=np.uint8)
                        tp_c = np.asarray(cached["teacher_prob_u8"], dtype=np.uint8)
                        rg_c = np.asarray(cached["recto_gate_u8"], dtype=np.uint8)
                        meta_c = json.loads(str(cached["meta_json"].item())) if "meta_json" in cached else {}
                    if ct_c.shape == (side, side, side):
                        val_frac = float(meta_c.get("valid_fraction", float((ct_c > 0).mean())))
                        if val_frac >= float(min_valid_fraction):
                            item = HarvestedTeacherCube(
                                cube_id=cube_id,
                                scroll_id=sid,
                                volume_id=spec.volume_id,
                                voxel_size_um=spec.voxel_size_um,
                                coordinate_level=spec.resolution_level,
                                origin_zyx=(oz, oy, ox),
                                crop_side=side,
                                valid_fraction=val_frac,
                                recto_gate_fraction=float(meta_c.get("recto_gate_fraction", float((rg_c > 38).mean()))),
                                teacher_pos_fraction=float(meta_c.get("teacher_pos_fraction", float((tp_c >= 128).mean()))),
                                num_axes=int(meta_c.get("num_axes", 1)),
                                npz_path=local_npz,
                                ct_u8=ct_c if preload_into_ram else None,
                                teacher_prob_u8=tp_c if preload_into_ram else None,
                                recto_gate_u8=rg_c if preload_into_ram else None,
                            )
                            scroll_cubes.append(item)
                            region_records.append(
                                TrainingRegionRecord(
                                    scroll_id=sid,
                                    volume_id=spec.volume_id,
                                    voxel_size_um=spec.voxel_size_um,
                                    z_min_l0=float(oz),
                                    z_max_l0=float(oz + side),
                                    y_min_l0=float(oy),
                                    y_max_l0=float(oy + side),
                                    x_min_l0=float(ox),
                                    x_max_l0=float(ox + side),
                                    coordinate_level=spec.resolution_level,
                                    source_tier="MIT",
                                    notes=f"Resumed dense teacher cube {cube_id}",
                                )
                            )
                            continue
                except Exception:
                    local_npz.unlink(missing_ok=True)

            ct_u8 = vol.read_padded_cube(oz, oy, ox, side)
            valid_t = tile_validity_u8(torch.from_numpy(ct_u8), min(MASK_TILE, side))
            valid_frac = float(valid_t.float().mean().item())
            papyrus_frac = float((ct_u8 >= 36).mean())
            if valid_frac < float(min_valid_fraction) or papyrus_frac < min(0.08, 0.5 * float(min_valid_fraction)):
                if cand_i + 1 < len(candidates) or len(scroll_cubes) > 0:
                    continue

            t_cube = time.monotonic()
            res = infer_multiaxis_poisson_crop_bridge_3d(
                ct_u8,
                crop_origin_zyx=(oz, oy, ox),
                voxel_um=spec.voxel_size_um,
                umbilicus=umb,
                reader_models=reader_models,
                stos_models=None,
                normal_nms_radius_vox=normal_nms_radius_vox,
                foliation_step_vox=foliation_step_vox,
                foliation_axes=foliation_axes,
                weight_25d=1.0,
                weight_3d=0.0,
                device=device,
            )
            tp_u8 = np.clip(np.rint(res.prob_dhw * 255.0), 0.0, 255.0).astype(np.uint8)
            rg_u8 = np.clip(np.rint(res.recto_gate_dhw * 255.0), 0.0, 255.0).astype(np.uint8)
            rg_frac = float((rg_u8 > 38).mean())
            tp_frac = float((tp_u8 >= 128).mean())
            cube_meta = {
                "cube_id": cube_id,
                "scroll_id": sid,
                "volume_id": spec.volume_id,
                "voxel_size_um": spec.voxel_size_um,
                "coordinate_level": spec.resolution_level,
                "origin_zyx": [oz, oy, ox],
                "crop_side": side,
                "valid_fraction": round(valid_frac, 5),
                "recto_gate_fraction": round(rg_frac, 5),
                "teacher_pos_fraction": round(tp_frac, 5),
                "num_axes": res.num_axes,
                "azimuth_span_rad": res.azimuth_span_rad,
                "elapsed_s": round(time.monotonic() - t_cube, 3),
            }
            _save_cube_npz_atomic(
                local_npz,
                ct_u8=ct_u8,
                teacher_prob_u8=tp_u8,
                recto_gate_u8=rg_u8,
                meta=cube_meta,
            )
            if persisted_npz is not None:
                _copy_with_retries(local_npz, persisted_npz)

            item = HarvestedTeacherCube(
                cube_id=cube_id,
                scroll_id=sid,
                volume_id=spec.volume_id,
                voxel_size_um=spec.voxel_size_um,
                coordinate_level=spec.resolution_level,
                origin_zyx=(oz, oy, ox),
                crop_side=side,
                valid_fraction=valid_frac,
                recto_gate_fraction=rg_frac,
                teacher_pos_fraction=tp_frac,
                num_axes=res.num_axes,
                npz_path=local_npz,
                ct_u8=ct_u8 if preload_into_ram else None,
                teacher_prob_u8=tp_u8 if preload_into_ram else None,
                recto_gate_u8=rg_u8 if preload_into_ram else None,
            )
            scroll_cubes.append(item)
            region_records.append(
                TrainingRegionRecord(
                    scroll_id=sid,
                    volume_id=spec.volume_id,
                    voxel_size_um=spec.voxel_size_um,
                    z_min_l0=float(oz),
                    z_max_l0=float(oz + side),
                    y_min_l0=float(oy),
                    y_max_l0=float(oy + side),
                    x_min_l0=float(ox),
                    x_max_l0=float(ox + side),
                    coordinate_level=spec.resolution_level,
                    source_tier="MIT",
                    notes=f"Dense teacher cube {cube_id} (axes={res.num_axes})",
                )
            )
            if log_fn is not None:
                log_fn(
                    f"harvested {sid} cube {len(scroll_cubes)}/{cubes_per_scroll} ({cube_id}) "
                    f"valid={valid_frac:.2f} gate={rg_frac:.3f} axes={res.num_axes} "
                    f"dt={cube_meta['elapsed_s']:.1f}s"
                )

        harvested.extend(scroll_cubes)

    if not harvested:
        raise RuntimeError("Harvested 0 valid dense teacher cubes across training corpus")

    manifest_payload = export_training_regions_manifest(
        region_records,
        manifest_output_path,
        model_name="stos-9um-distilled-v1",
        license_id="MIT",
        allow_gp2027_lower_two_thirds=True,
        enforce_eval_holdouts=True,
    )
    total_voxels = sum(int(c.crop_side) ** 3 for c in harvested)
    harvest_summary = {
        "schema_version": "bridge_distill_harvest_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "num_scrolls": len({c.scroll_id for c in harvested}),
        "num_cubes": len(harvested),
        "total_labeled_voxels": int(total_voxels),
        "elapsed_sec": round(time.monotonic() - t0_all, 3),
        "training_manifest_path": str(manifest_output_path),
        "verified_zero_reserved_overlap": bool(manifest_payload["verified_zero_reserved_overlap"]),
        "cubes": [
            {
                "cube_id": c.cube_id,
                "scroll_id": c.scroll_id,
                "volume_id": c.volume_id,
                "voxel_size_um": c.voxel_size_um,
                "coordinate_level": c.coordinate_level,
                "origin_zyx": list(c.origin_zyx),
                "crop_side": c.crop_side,
                "valid_fraction": round(c.valid_fraction, 5),
                "recto_gate_fraction": round(c.recto_gate_fraction, 5),
                "teacher_pos_fraction": round(c.teacher_pos_fraction, 5),
                "num_axes": c.num_axes,
                "npz_path": str(c.npz_path),
            }
            for c in harvested
        ],
    }
    _atomic_write_json(harvest_index_path, harvest_summary)
    if p_dir is not None:
        _copy_with_retries(harvest_index_path, p_dir / "harvest_index.json")
    return harvested, harvest_summary


# ---------------------------------------------------------------------------
# 3. Phase 2: Cylindrical D4xC2 Augmentation & Soft Recto-Gated 3D Distillation
# ---------------------------------------------------------------------------


def apply_cylindrical_d4_c2_augment_3d(
    ct_dhw: np.ndarray,
    prob_dhw: np.ndarray,
    gate_dhw: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply 16-element cylindrical symmetry (XY rotations/mirrors x Z-flip) preserving Z vs XY fibers."""
    rot_k = int(rng.integers(0, 4))
    flip_y = bool(rng.random() < 0.5)
    flip_z = bool(rng.random() < 0.5)

    out_ct = ct_dhw
    out_pr = prob_dhw
    out_gt = gate_dhw
    if rot_k > 0 and out_ct.shape[1] == out_ct.shape[2]:
        out_ct = np.rot90(out_ct, k=rot_k, axes=(1, 2))
        out_pr = np.rot90(out_pr, k=rot_k, axes=(1, 2))
        out_gt = np.rot90(out_gt, k=rot_k, axes=(1, 2))
    elif bool(rng.random() < 0.5):
        out_ct = np.flip(out_ct, axis=2)
        out_pr = np.flip(out_pr, axis=2)
        out_gt = np.flip(out_gt, axis=2)

    if flip_y:
        out_ct = np.flip(out_ct, axis=1)
        out_pr = np.flip(out_pr, axis=1)
        out_gt = np.flip(out_gt, axis=1)
    if flip_z:
        out_ct = np.flip(out_ct, axis=0)
        out_pr = np.flip(out_pr, axis=0)
        out_gt = np.flip(out_gt, axis=0)

    return (
        np.ascontiguousarray(out_ct),
        np.ascontiguousarray(out_pr),
        np.ascontiguousarray(out_gt),
    )


def augment_ct_intensity_mild(
    ct_f32: np.ndarray,
    valid_mask: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Mild contrast/gain/gamma jitter keeping papyrus-vs-ink micro-CT contrast physically calibrated."""
    if not np.any(valid_mask) or bool(rng.random() >= 0.80):
        return np.where(valid_mask, ct_f32, 0.0).astype(np.float32)

    gain = float(rng.uniform(0.82, 1.18))
    offset = float(rng.uniform(-0.06, 0.06))
    gamma = float(math.exp(rng.uniform(math.log(0.85), math.log(1.18))))
    noise_std = float(rng.uniform(0.0, 0.008))

    out = np.clip(ct_f32, 0.0, 1.0) ** gamma
    out = gain * out + offset
    if noise_std > 1e-5:
        out = out + rng.standard_normal(size=out.shape).astype(np.float32) * np.float32(noise_std)
    out = np.clip(out, -0.10, 1.15)
    return np.where(valid_mask, out, 0.0).astype(np.float32)


def build_dense_distill_batch_iterator(
    cubes: Sequence[HarvestedTeacherCube],
    *,
    batch_size: int = 2,
    train_crop_side: int = 96,
    cdf_lut_256: np.ndarray | None = None,
    seed: int = 1337,
) -> Iterator[dict[str, torch.Tensor]]:
    """Yield importance-sampled 3D sub-crops anchored on high-confidence recto ink and hard inter-wrap negatives."""
    if not cubes:
        raise ValueError("cubes must be non-empty")
    side = int(train_crop_side)
    if side <= 0 or side % DEEPEST_STRIDE != 0:
        raise ValueError(f"train_crop_side {side}: expected positive multiple of {DEEPEST_STRIDE}")

    # Pre-index up to 2,048 positive recto-ink anchors and 2,048 recto/inter-wrap negative anchors per cube.
    rng = np.random.default_rng(int(seed))
    pos_anchors: list[np.ndarray] = []
    neg_anchors: list[np.ndarray] = []
    for cube in cubes:
        ct_u8, tp_u8, rg_u8 = cube.ensure_loaded()
        pos_zyx = np.argwhere((rg_u8 >= 64) & (tp_u8 >= 102))
        if len(pos_zyx) > 2048:
            pos_zyx = pos_zyx[rng.choice(len(pos_zyx), size=2048, replace=False)]
        neg_zyx = np.argwhere((ct_u8 >= 36) & (tp_u8 <= 25))
        if len(neg_zyx) > 2048:
            neg_zyx = neg_zyx[rng.choice(len(neg_zyx), size=2048, replace=False)]
        pos_anchors.append(pos_zyx.astype(np.int32))
        neg_anchors.append(neg_zyx.astype(np.int32))

    half = side // 2
    jitter = max(1, side // 4)

    while True:
        ct_list: list[torch.Tensor] = []
        val_list: list[torch.Tensor] = []
        prob_list: list[torch.Tensor] = []
        gate_list: list[torch.Tensor] = []
        pitch_list: list[float] = []

        for _ in range(max(1, int(batch_size))):
            c_idx = int(rng.integers(0, len(cubes)))
            cube = cubes[c_idx]
            ct_full, tp_full, rg_full = cube.ensure_loaded()
            cd, ch, cw = ct_full.shape
            eff_s = min(side, cd, ch, cw)

            p_anc = pos_anchors[c_idx]
            n_anc = neg_anchors[c_idx]
            if len(p_anc) > 0 and (rng.random() < 0.70 or len(n_anc) == 0):
                anc = p_anc[int(rng.integers(0, len(p_anc)))]
            elif len(n_anc) > 0:
                anc = n_anc[int(rng.integers(0, len(n_anc)))]
            else:
                anc = np.array([cd // 2, ch // 2, cw // 2], dtype=np.int32)

            oz = int(np.clip(int(anc[0]) - half + int(rng.integers(-jitter, jitter + 1)), 0, max(0, cd - eff_s)))
            oy = int(np.clip(int(anc[1]) - half + int(rng.integers(-jitter, jitter + 1)), 0, max(0, ch - eff_s)))
            ox = int(np.clip(int(anc[2]) - half + int(rng.integers(-jitter, jitter + 1)), 0, max(0, cw - eff_s)))

            sub_ct = ct_full[oz : oz + eff_s, oy : oy + eff_s, ox : ox + eff_s]
            sub_tp = tp_full[oz : oz + eff_s, oy : oy + eff_s, ox : ox + eff_s]
            sub_rg = rg_full[oz : oz + eff_s, oy : oy + eff_s, ox : ox + eff_s]

            if eff_s < side:
                pad_w = ((0, side - eff_s), (0, side - eff_s), (0, side - eff_s))
                sub_ct = np.pad(sub_ct, pad_w, mode="constant", constant_values=0)
                sub_tp = np.pad(sub_tp, pad_w, mode="constant", constant_values=0)
                sub_rg = np.pad(sub_rg, pad_w, mode="constant", constant_values=0)

            sub_ct, sub_tp, sub_rg = apply_cylindrical_d4_c2_augment_3d(sub_ct, sub_tp, sub_rg, rng)
            raw_t = torch.from_numpy(sub_ct)
            val_t = tile_validity_u8(raw_t, min(MASK_TILE, side))
            val_np = val_t.numpy()
            if cdf_lut_256 is not None:
                ct_base = match_ct_cdf(raw_t, cdf_lut_256, val_t).numpy().astype(np.float32)
            else:
                ct_base = np.where(val_np, sub_ct.astype(np.float32) / 255.0, 0.0).astype(np.float32)
            ct_aug = augment_ct_intensity_mild(ct_base, val_np, rng)

            ct_list.append(torch.from_numpy(ct_aug))
            val_list.append(val_t)
            prob_list.append(torch.from_numpy(sub_tp.astype(np.float32) / 255.0))
            gate_list.append(torch.from_numpy(sub_rg.astype(np.float32) / 255.0))
            pitch_list.append(float(cube.voxel_size_um))

        yield {
            "ct_VDHW": torch.stack(ct_list, dim=0),
            "valid_VDHW": torch.stack(val_list, dim=0),
            "teacher_prob_VDHW": torch.stack(prob_list, dim=0),
            "recto_gate_VDHW": torch.stack(gate_list, dim=0),
            "voxel_pitch_um": torch.tensor(pitch_list, dtype=torch.float64),
        }


def compute_dense_bridge_distill_loss(
    student_logits_VDHW: torch.Tensor,
    teacher_prob_VDHW: torch.Tensor,
    recto_gate_VDHW: torch.Tensor,
    valid_VDHW: torch.Tensor,
    *,
    temperature: float = 1.5,
    recto_gate_threshold: float = 0.15,
    bleed_margin_prob: float = 0.06,
    bleed_penalty_weight: float = 0.35,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Temperature-scaled soft BCE + KL distillation weighted to recto sheets with inter-wrap bleed suppression."""
    z_s = student_logits_VDHW.float()
    p_t = teacher_prob_VDHW.float().clamp(0.0, 1.0)
    gate = recto_gate_VDHW.float().clamp(0.0, 1.0)
    valid = valid_VDHW.bool()

    if not bool(valid.any()):
        zero = z_s.sum() * 0.0
        return zero, {"bce": 0.0, "kl": 0.0, "bleed_pen": 0.0}

    temp = max(float(temperature), 0.25)
    eps = 1e-5
    p_clip = p_t.clamp(eps, 1.0 - eps)
    z_t = torch.log(p_clip / (1.0 - p_clip))

    bce_raw = F.binary_cross_entropy_with_logits(z_s, p_t, reduction="none")
    p_t_soft = torch.sigmoid(z_t / temp)
    bce_soft = F.binary_cross_entropy_with_logits(z_s / temp, p_t_soft, reduction="none")
    entropy_t = -(p_t_soft * torch.log(p_t_soft.clamp(min=eps)) + (1.0 - p_t_soft) * torch.log((1.0 - p_t_soft).clamp(min=eps)))
    kl_soft = (bce_soft - entropy_t).clamp(min=0.0) * (temp * temp)
    voxel_loss = 0.55 * bce_raw + 0.45 * kl_soft

    in_recto = valid & (gate > float(recto_gate_threshold))
    pos_recto = in_recto & (p_t >= 0.22)
    neg_recto = in_recto & (p_t < 0.22)
    off_recto = valid & (~in_recto)

    n_pos = float(pos_recto.sum().item())
    n_neg = float(neg_recto.sum().item())
    n_off = float(off_recto.sum().item())

    weights = torch.zeros_like(z_s)
    if n_pos > 0.0:
        weights = torch.where(pos_recto, (0.45 / n_pos) * (1.0 + gate), weights)
    if n_neg > 0.0:
        weights = torch.where(neg_recto, (0.35 / n_neg) * (0.5 + gate), weights)
    if n_off > 0.0:
        weights = torch.where(off_recto, torch.full_like(z_s, 0.20 / n_off), weights)

    w_sum = weights.sum()
    if float(w_sum.item()) <= 1e-12:
        weights = valid.float() / valid.float().sum().clamp(min=1.0)
    else:
        weights = weights / w_sum

    distill_term = (voxel_loss * weights).sum()

    bleed_pen = z_s.new_tensor(0.0)
    if float(bleed_penalty_weight) > 0.0 and n_off > 0.0:
        p_s_off = torch.sigmoid(z_s[off_recto])
        excess = F.relu(p_s_off - float(bleed_margin_prob))
        bleed_pen = float(bleed_penalty_weight) * excess.square().mean()

    total_loss = distill_term + bleed_pen
    stats = {
        "bce": float((bce_raw * weights).sum().detach().item()),
        "kl": float((kl_soft * weights).sum().detach().item()),
        "bleed_pen": float(bleed_pen.detach().item()),
    }
    return total_loss, stats


@dataclass(frozen=True)
class DistillTrainConfig:
    """Hyperparameters for Phase 2 bf16 native fs=1 3D Student self-distillation."""

    steps: int = 6000
    warmup_steps: int = 400
    cooldown_from: int = 4500
    batch_size: int = 2
    train_crop_side: int = 96
    cooldown_crop_side: int = 128
    view_side: int = 128
    learning_rate: float = 3e-4
    final_learning_rate: float = 3e-5
    weight_decay: float = 0.03
    ema_momentum: float = 0.995
    temperature: float = 1.5
    recto_gate_threshold: float = 0.15
    bleed_margin_prob: float = 0.06
    bleed_penalty_weight: float = 0.35
    eval_every: int = 1500
    precision: str = "bfloat16"
    seed: int = 1337


def _distill_lr(step: int, cfg: DistillTrainConfig) -> float:
    if cfg.warmup_steps > 0 and step < cfg.warmup_steps:
        return cfg.learning_rate * float(step + 1) / float(cfg.warmup_steps)
    if step < cfg.cooldown_from or cfg.steps <= cfg.cooldown_from:
        return cfg.learning_rate
    prog = min((step - cfg.cooldown_from) / float(max(cfg.steps - cfg.cooldown_from, 1)), 1.0)
    return cfg.final_learning_rate + 0.5 * (cfg.learning_rate - cfg.final_learning_rate) * (
        1.0 + math.cos(math.pi * prog)
    )


def distill_3d_stos_student(
    cubes: Sequence[HarvestedTeacherCube],
    *,
    config: DistillTrainConfig | None = None,
    student_config: StosConfig | None = None,
    init_from: str | Path | None = None,
    resume_from: str | Path | None = None,
    output_checkpoint_path: str | Path,
    scratch_dir: str | Path | None = None,
    cdf_lut_256: np.ndarray | None = None,
    teacher_reader_ids: Sequence[str] | None = None,
    eval_fn: Callable[[StosNet, int], dict[str, Any]] | None = None,
    device: str | torch.device = "cpu",
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Distill dense 2.5D Teacher cubes into clean-room from-scratch fs=1 3D StosNet."""
    if init_from is not None:
        raise ValueError(
            "Clean-room distillation enforces 100% from-scratch random initialization (init_from must be None) "
            "so the student carries no lineage from any external label set or pretrained backbone"
        )
    cfg = config if config is not None else DistillTrainConfig()
    dev = torch.device(device)
    out_ckpt = _assert_safe_output_path(output_checkpoint_path)
    stage_dir = (
        _assert_safe_output_path(scratch_dir) / "distill_train_stage"
        if scratch_dir is not None
        else out_ckpt.parent
    )
    stage_dir.mkdir(parents=True, exist_ok=True)
    latest_stage_ckpt = stage_dir / "stos_9um_distilled_latest.pt"
    best_stage_ckpt = stage_dir / "stos_9um_distilled_best.pt"

    s_cfg = (
        student_config
        if student_config is not None
        else StosConfig(
            net="residual",
            widths=(16, 32, 64, 128, 160, 160),
            stem="unet",
            norm="spacing",
            field_width=48,
            field_stride=1,
            attention=0,
            standardization="none",
            ink_head="linear",
            view_side=int(cfg.view_side),
        )
    )
    if s_cfg.field_stride != 1 or s_cfg.stem != "unet":
        raise ValueError(f"Expected native fs=1 unet StosConfig for 3D student, got stem={s_cfg.stem} fs={s_cfg.field_stride}")

    student, init_info = build_active_film_stos(
        s_cfg,
        init_from=None,
        device=dev,
        wake_cold_film=True,
        seed=cfg.seed,
    )
    ema_teacher = teacher_copy(student)

    shrunk = decayed_parameters(student)
    shrunk_ids = {id(p) for p in shrunk}
    kept = [p for p in student.parameters() if id(p) not in shrunk_ids]
    optimizer = torch.optim.AdamW(
        [{"params": shrunk}, {"params": kept, "weight_decay": 0.0}],
        lr=cfg.learning_rate,
        betas=(0.9, 0.99),
        weight_decay=cfg.weight_decay,
    )

    start_step = 0
    history: list[dict[str, Any]] = []
    best_auc = -1.0
    best_step = 0
    best_eval: dict[str, Any] = {}
    best_ema_state: dict[str, torch.Tensor] | None = None

    resume_cand = Path(resume_from) if (resume_from is not None and Path(resume_from).is_file()) else None
    if resume_cand is None and latest_stage_ckpt.is_file():
        resume_cand = latest_stage_ckpt
    if resume_cand is not None:
        r_ckpt = torch.load(resume_cand, map_location="cpu", weights_only=False)
        if "student" in r_ckpt and r_ckpt.get("settings", {}).get("field_stride") == 1:
            student.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in r_ckpt["student"].items()}, strict=True)
            if "teacher" in r_ckpt:
                ema_teacher.load_state_dict(
                    {k.removeprefix("_orig_mod."): v for k, v in r_ckpt["teacher"].items()},
                    strict=True,
                )
            if "optimizer" in r_ckpt and r_ckpt["optimizer"] is not None:
                optimizer.load_state_dict(r_ckpt["optimizer"])
            start_step = max(0, int(r_ckpt.get("update", 0)))
            if isinstance(r_ckpt.get("history"), list):
                history = list(r_ckpt["history"])
            if isinstance(r_ckpt.get("best_eval"), dict):
                best_eval = dict(r_ckpt["best_eval"])
                best_auc = float(best_eval.get("band_max_auc") or -1.0)
                best_step = int(r_ckpt.get("best_step", start_step))

    it_main = build_dense_distill_batch_iterator(
        cubes,
        batch_size=cfg.batch_size,
        train_crop_side=cfg.train_crop_side,
        cdf_lut_256=cdf_lut_256,
        seed=cfg.seed,
    )
    it_cool = (
        it_main
        if int(cfg.cooldown_crop_side) == int(cfg.train_crop_side)
        else build_dense_distill_batch_iterator(
            cubes,
            batch_size=max(1, cfg.batch_size // 2 if int(cfg.cooldown_crop_side) > int(cfg.train_crop_side) else cfg.batch_size),
            train_crop_side=cfg.cooldown_crop_side,
            cdf_lut_256=cdf_lut_256,
            seed=cfg.seed + 7919,
        )
    )

    use_autocast = dev.type == "cuda" and cfg.precision == "bfloat16"
    extra_meta: dict[str, Any] = {
        "upsample_factor": 1,
        "base_pitch_um": BASE_STOS_PITCH_UM,
        "distilled_from": "multiaxis_poisson_crop_recto_25d_bridge",
        "init_lineage": "clean_room_from_scratch_random_init",
        "uses_external_label_parquet": False,
        "uses_external_backbone": False,
        "teacher_reader_models": list(teacher_reader_ids) if teacher_reader_ids is not None else [],
        "num_distill_cubes": len(cubes),
        "num_distill_scrolls": len({c.scroll_id for c in cubes}),
    }
    if cdf_lut_256 is not None:
        extra_meta["cdf_lut_256"] = np.asarray(cdf_lut_256, dtype=np.float32).tolist()

    t_train0 = time.monotonic()
    loss_acc = 0.0
    bleed_acc = 0.0
    n_acc = 0
    log_every = 250 if int(cfg.steps) >= 500 else max(1, int(cfg.steps) // 2)
    last_eval: dict[str, Any] = dict(best_eval)

    student.train()
    for step in range(start_step, int(cfg.steps)):
        lr = _distill_lr(step, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr

        use_cool = step >= int(cfg.cooldown_from)
        batch = next(it_cool if use_cool else it_main)
        cur_side = int(batch["ct_VDHW"].shape[-1])

        ct_VDHW = batch["ct_VDHW"].to(dev)
        val_VDHW = batch["valid_VDHW"].to(dev)
        tp_VDHW = batch["teacher_prob_VDHW"].to(dev)
        rg_VDHW = batch["recto_gate_VDHW"].to(dev)
        pitch_V = batch["voxel_pitch_um"].to(dev)
        spacing_V = compute_spacing_factor(pitch_V, upsample_factor=1.0)
        if isinstance(spacing_V, torch.Tensor):
            spacing_V = spacing_V.to(dev)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_autocast):
            field_VCDHW = student(ct_VDHW, val_VDHW, spacing_V=spacing_V)
            logits_VDHW = _dense_window_logits(student, field_VCDHW, cur_side)
            loss, loss_parts = compute_dense_bridge_distill_loss(
                logits_VDHW,
                tp_VDHW,
                rg_VDHW,
                val_VDHW,
                temperature=cfg.temperature,
                recto_gate_threshold=cfg.recto_gate_threshold,
                bleed_margin_prob=cfg.bleed_margin_prob,
                bleed_penalty_weight=cfg.bleed_penalty_weight * (1.25 if use_cool else 1.0),
            )

        if bool(torch.isfinite(loss)):
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
            optimizer.step()
            update_ema(ema_teacher, student, momentum=cfg.ema_momentum)
            loss_acc += float(loss.detach().item())
            bleed_acc += float(loss_parts["bleed_pen"])
            n_acc += 1

        step_num = step + 1
        rec: dict[str, Any] = {
            "update": step_num,
            "loss": round(float(loss.detach().item()), 6),
            "bleed_pen": round(float(loss_parts["bleed_pen"]), 6),
            "lr": lr,
            "crop_side": cur_side,
        }

        if log_fn is not None and (step_num == start_step + 1 or step_num % log_every == 0 or step_num == cfg.steps):
            dt = max(time.monotonic() - t_train0, 1e-6)
            sps = float(step_num - start_step) / dt
            log_fn(
                f"distill step={step_num}/{cfg.steps} side={cur_side} "
                f"loss={loss_acc / max(n_acc, 1):.4f} bleed_pen={bleed_acc / max(n_acc, 1):.4f} "
                f"lr={lr:.2e} sps={sps:.2f}"
            )
            loss_acc = 0.0
            bleed_acc = 0.0
            n_acc = 0

        do_eval = (cfg.eval_every > 0 and step_num % cfg.eval_every == 0) or (step_num == int(cfg.steps))
        if eval_fn is not None and do_eval:
            ema_teacher.eval()
            ev_res = dict(eval_fn(ema_teacher, step_num))
            last_eval = ev_res
            rec["eval"] = ev_res
            auc_v = float(ev_res.get("band_max_auc") if ev_res.get("band_max_auc") is not None else -1.0)
            bleed_v = float(
                ev_res.get("off_recto_bleed_fraction") if ev_res.get("off_recto_bleed_fraction") is not None else 0.0
            )
            if log_fn is not None:
                log_fn(f"distill eval step={step_num}: band_max_auc={auc_v:.4f} bleed={bleed_v:.4f}")
            if math.isfinite(auc_v) and auc_v > best_auc and bleed_v <= 0.25:
                best_auc = auc_v
                best_step = step_num
                best_eval = dict(ev_res)
                best_ema_state = {k: v.detach().cpu().clone() for k, v in ema_teacher.state_dict().items()}
                save_checkpoint(
                    best_stage_ckpt,
                    student,
                    ema_teacher,
                    None,
                    step_num,
                    extra={**extra_meta, "eval": ev_res, "best_step": step_num, "best_eval": best_eval},
                )
            student.train()

        history.append(rec)
        if do_eval:
            save_checkpoint(
                latest_stage_ckpt,
                student,
                ema_teacher,
                optimizer,
                step_num,
                extra={**extra_meta, "eval": last_eval, "best_step": best_step, "best_eval": best_eval, "history": history},
            )

    if best_ema_state is not None:
        ema_teacher.load_state_dict({k: v.to(dev) for k, v in best_ema_state.items()}, strict=True)
    ema_teacher.eval()

    final_step = best_step if best_step > 0 else (int(history[-1]["update"]) if history else start_step)
    final_stage_file = stage_dir / out_ckpt.name
    save_checkpoint(
        final_stage_file,
        student,
        ema_teacher,
        None,
        final_step,
        extra={
            **extra_meta,
            "eval": best_eval or last_eval,
            "best_step": final_step,
            "best_eval": best_eval or last_eval,
            "init_info": init_info,
        },
    )
    if final_stage_file.resolve() != out_ckpt.resolve():
        _copy_with_retries(final_stage_file, out_ckpt)

    return {
        "checkpoint_path": str(out_ckpt),
        "model": ema_teacher,
        "steps_completed": int(history[-1]["update"]) if history else start_step,
        "resumed_from_step": start_step,
        "best_step": final_step,
        "best_eval": best_eval or last_eval,
        "last_eval": last_eval,
        "init_info": init_info,
        "elapsed_sec": round(time.monotonic() - t_train0, 3),
        "history_tail": history[-10:],
    }


# ---------------------------------------------------------------------------
# 4. Phase 3: Single-Pass Multi-Arm 4-Scroll Zero-Shot & Fused Evaluator
# ---------------------------------------------------------------------------


def load_pherc1447_public_eval_segments(
    *,
    scratch_dir: str | Path,
    umbilicus: UmbilicusCurve | None = None,
    max_points_per_seg: int = 20000,
    log_fn: Callable[[str], None] | None = None,
) -> tuple[list[dict[str, Any]], VolumeSliceSource, UmbilicusCurve] | None:
    """Fetch public PHerc1447 (8.640 um) w058 & w060 human-labeled eval segments if reachable."""
    import PIL.Image as Image
    import tifffile

    Image.MAX_IMAGE_PIXELS = None
    c_root = _assert_safe_output_path(scratch_dir) / "eval_cache_pherc1447"
    c_root.mkdir(parents=True, exist_ok=True)

    try:
        vol = VolumeSliceSource(PHERC1447_VOLUME_8P64UM, cache_dir=c_root / "zarr_chunks")
        umb = (
            umbilicus
            if umbilicus is not None
            else UmbilicusCurve.estimate_from_volume_l3(vol, cache_dir=c_root / "zarr_l3")
        )
    except Exception as exc:
        if log_fn is not None:
            log_fn(f"PHerc1447 S3 volume unreachable ({exc}); skipping optional 4th scroll")
        return None

    seg_specs = (
        ("pherc1447_w058", "w058", "PHerc1447/segments/20260928183143-w058/mesh/intermediate/tifxyz_flattened"),
        ("pherc1447_w060", "w060", "PHerc1447/segments/20260928183144-w060/mesh/intermediate/tifxyz_flattened"),
    )

    def _fetch_bytes(url: str) -> bytes | None:
        for attempt in range(2):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "recto-stos/0.1"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    return resp.read()
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    return None
                if attempt == 1:
                    return None
            except Exception:
                if attempt == 1:
                    return None
            time.sleep(0.5)
        return None

    def _cached_get(rel_key: str, urls: Sequence[str]) -> Path | None:
        dst = c_root / rel_key
        if dst.is_file() and dst.stat().st_size > 0:
            return dst
        for u in urls:
            raw = _fetch_bytes(u)
            if raw:
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(raw)
                return dst
        return None

    segments: list[dict[str, Any]] = []
    for seg_id, w_tag, s3_flat in seg_specs:
        files_ok: dict[str, Path] = {}
        for fn in ("meta.json", "x.tif", "y.tif", "z.tif"):
            fp = _cached_get(
                f"{w_tag}/tifxyz/{fn}",
                (f"{S3_OPEN_DATA_ROOT}/{s3_flat}/{fn}", f"{HF_PHERC1447_SURFACES_ROOT}/{w_tag}/tifxyz/{fn}"),
            )
            if fp is not None:
                files_ok[fn] = fp
        ink_p = _cached_get(f"{w_tag}/labels/inklabels.png", (f"{HF_PHERC1447_SURFACES_ROOT}/{w_tag}/labels/inklabels.png",))
        msk_p = _cached_get(f"{w_tag}/labels/mask.png", (f"{HF_PHERC1447_SURFACES_ROOT}/{w_tag}/labels/mask.png",))
        if len(files_ok) < 4 or ink_p is None:
            continue

        xyz = np.stack([tifffile.imread(files_ok[f"{c}.tif"]).astype(np.float64) for c in ("x", "y", "z")], axis=-1)
        meta = json.loads(files_ok["meta.json"].read_text(encoding="utf-8"))
        sc = meta.get("scale")
        scale_yx = (float(sc[1]), float(sc[0])) if (isinstance(sc, Sequence) and len(sc) >= 2) else None

        with Image.open(ink_p) as im_i:
            ink_hw = np.asarray(im_i.convert("L"), dtype=np.uint8) >= 128
        if msk_p is not None:
            with Image.open(msk_p) as im_m:
                m_arr = np.asarray(im_m.convert("L"), dtype=np.uint8) >= 100
                if m_arr.shape != ink_hw.shape:
                    m_arr = np.ones_like(ink_hw, dtype=bool)
        else:
            m_arr = np.ones_like(ink_hw, dtype=bool)

        zyx_hw3, nrm_hw3, quad_ok = sample_tifxyz_centered_grid(xyz, ink_hw.shape, scale_yx=scale_yx)
        eval_valid = quad_ok & m_arr
        if not bool(eval_valid.any()):
            continue

        # Select up to 3 balanced 512x512 tiles containing both positive ink and background.
        hh, ww = eval_valid.shape
        tile_candidates: list[tuple[float, int, int, int, int]] = []
        for y0 in range(0, hh, 512):
            y1 = min(hh, y0 + 512)
            for x0 in range(0, ww, 512):
                x1 = min(ww, x0 + 512)
                v_sub = eval_valid[y0:y1, x0:x1]
                nv = int(v_sub.sum())
                if nv < 256:
                    continue
                np_pos = int((v_sub & ink_hw[y0:y1, x0:x1]).sum())
                nn_neg = nv - np_pos
                if np_pos >= 32 and nn_neg >= 32:
                    tile_candidates.append((float(min(np_pos, nn_neg)) + 0.05 * float(nv), y0, y1, x0, x1))

        if tile_candidates:
            tile_candidates.sort(key=lambda t: t[0], reverse=True)
            rc_parts = []
            for _sc, y0, y1, x0, x1 in tile_candidates[:3]:
                rc = np.argwhere(eval_valid[y0:y1, x0:x1])
                rc[:, 0] += y0
                rc[:, 1] += x0
                rc_parts.append(rc)
            chosen_rc = np.concatenate(rc_parts, axis=0)
        else:
            chosen_rc = np.argwhere(eval_valid)

        if len(chosen_rc) > int(max_points_per_seg):
            st_rc = max(1, len(chosen_rc) // int(max_points_per_seg))
            chosen_rc = chosen_rc[::st_rc][: int(max_points_per_seg)]

        rr, cc = chosen_rc[:, 0], chosen_rc[:, 1]
        pts_sub = zyx_hw3[rr, cc].astype(np.float32)
        nrm_sub = nrm_hw3[rr, cc].astype(np.float32)
        _, _, nrm_oriented = umb.orient_recto_normals_and_frame(pts_sub, nrm_sub)
        segments.append(
            {
                "segment_id": seg_id,
                "points_zyx": pts_sub,
                "normals_zyx": nrm_oriented,
                "labels": ink_hw[rr, cc].astype(np.float32),
            }
        )
        del xyz, zyx_hw3, nrm_hw3, quad_ok
        gc.collect()

    if not segments:
        return None
    if log_fn is not None:
        log_fn(f"Loaded {len(segments)} public PHerc1447 zero-shot evaluation segment(s)")
    return segments, vol, umb


def score_3d_points_multiarm_single_pass(
    points_zyx_N3: np.ndarray,
    *,
    volume_source: Any,
    umbilicus: UmbilicusCurve,
    voxel_um: float,
    reader_models: Sequence[nn.Module | Callable[[torch.Tensor], torch.Tensor]],
    distilled_stos_model: StosNet,
    fusion_weights: Sequence[tuple[str, float, float]] = (
        ("multiaxis_25d_teacher", 1.0, 0.0),
        ("fused_75_25", 0.75, 0.25),
        ("fused_85_15", 0.85, 0.15),
    ),
    cdf_lut_256: np.ndarray | None = None,
    crop_side: int | None = None,
    step: int | None = None,
    foliation_step_vox: float = 2.0,
    foliation_axes: str = "auto",
    depth_offsets: Sequence[float] | str | None = (0.0,),
    reader_weights: Sequence[float] | str | None = None,
    leaf_batch_size: int = 32,
    global_grid: bool = False,
    normal_nms_radius_vox: float = DEFAULT_NORMAL_NMS_RADIUS_VOX,
    device: str | torch.device = "cpu",
) -> dict[str, np.ndarray]:
    """Score continuous 3D query points for Teacher + multiple Fused arms in a single active-cube pass."""
    pts = np.asarray(points_zyx_N3, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Expected points_zyx_N3 shape (N, 3), got {pts.shape}")
    arm_names = [name for name, _, _ in fusion_weights]
    if len(pts) == 0:
        return {name: np.empty(0, dtype=np.float32) for name in arm_names}

    vol = volume_source if isinstance(volume_source, VolumeSliceSource) else VolumeSliceSource(volume_source)
    sz, sy, sx = (int(v) for v in vol.shape)
    finite = np.isfinite(pts).all(axis=1)
    if not np.any(finite):
        return {name: np.full(len(pts), np.nan, dtype=np.float32) for name in arm_names}

    v_idx = np.flatnonzero(finite)
    vpts = pts[v_idx]
    max_vox_side = int(math.floor(MAX_PRIZE_CROP_UM / float(voxel_um)))
    side = min(256, max_vox_side) if crop_side is None else int(crop_side)
    validate_3d_crop_side(side, voxel_um)

    eff_z = min(side, sz)
    eff_y = min(side, sy)
    eff_x = min(side, sx)
    validate_bridge_crop_shape((eff_z, eff_y, eff_x), voxel_um)

    def _eval_one_cube(ct_cube: np.ndarray, oz: int, oy: int, ox: int) -> dict[str, np.ndarray]:
        t_res = infer_multiaxis_poisson_crop_bridge_3d(
            ct_cube,
            crop_origin_zyx=(oz, oy, ox),
            voxel_um=voxel_um,
            umbilicus=umbilicus,
            reader_models=reader_models,
            stos_models=None,
            cdf_lut_256=cdf_lut_256,
            normal_nms_radius_vox=normal_nms_radius_vox,
            foliation_step_vox=foliation_step_vox,
            foliation_axes=foliation_axes,
            depth_offsets=depth_offsets,
            reader_weights=reader_weights,
            leaf_batch_size=leaf_batch_size,
            weight_25d=1.0,
            weight_3d=0.0,
            device=device,
        )
        need_3d = any(float(w3d) > 0.0 for _, _, w3d in fusion_weights)
        stos_logits = (
            predict_stos3d_crop_logits(
                [distilled_stos_model],
                ct_cube,
                voxel_um=voxel_um,
                upsample_factor=1,
                cdf_lut_256=cdf_lut_256,
                device=device,
            )
            if need_3d
            else None
        )
        probs_by_arm: dict[str, np.ndarray] = {}
        for name, w25, w3d in fusion_weights:
            if float(w3d) <= 0.0:
                probs_by_arm[name] = t_res.prob_dhw
            else:
                _, f_prob = fuse_25d_and_stos3d_logits(
                    reader_logit_dhw=t_res.reader_logit_dhw,
                    recto_gate_dhw=t_res.recto_gate_dhw,
                    stos_logit_dhw=stos_logits,
                    weight_25d=w25,
                    weight_3d=w3d,
                )
                probs_by_arm[name] = f_prob
        return probs_by_arm

    if sz <= eff_z and sy <= eff_y and sx <= eff_x:
        ct_full = vol.read_padded_cube(0, 0, 0, max(eff_z, eff_y, eff_x))[:eff_z, :eff_y, :eff_x]
        cube_arms = _eval_one_cube(ct_full, 0, 0, 0)
        out_direct: dict[str, np.ndarray] = {}
        for name in arm_names:
            sampled = ndimage.map_coordinates(cube_arms[name], vpts.T, order=1, mode="constant", cval=0.0)
            arr = np.full(len(pts), np.nan, dtype=np.float32)
            arr[v_idx] = np.clip(sampled, 0.0, 1.0).astype(np.float32)
            out_direct[name] = arr
        return out_direct

    stride_z = max(1, max(eff_z // 2, eff_z - 64)) if step is None else min(int(step), eff_z)
    stride_y = max(1, max(eff_y // 2, eff_y - 64)) if step is None else min(int(step), eff_y)
    stride_x = max(1, max(eff_x // 2, eff_x - 64)) if step is None else min(int(step), eff_x)

    pad_margin = min(20, max(4, min(eff_z, eff_y, eff_x) // 8))
    lo_z = max(0, int(math.floor(float(vpts[:, 0].min()))) - pad_margin)
    hi_z = min(sz, int(math.ceil(float(vpts[:, 0].max()))) + pad_margin + 1)
    lo_y = max(0, int(math.floor(float(vpts[:, 1].min()))) - pad_margin)
    hi_y = min(sy, int(math.ceil(float(vpts[:, 1].max()))) + pad_margin + 1)
    lo_x = max(0, int(math.floor(float(vpts[:, 2].min()))) - pad_margin)
    hi_x = min(sx, int(math.ceil(float(vpts[:, 2].max()))) + pad_margin + 1)

    starts_z = tile_starts(lo_z, hi_z, eff_z, stride_z, global_grid=bool(global_grid), volume_stop=sz)
    starts_y = tile_starts(lo_y, hi_y, eff_y, stride_y, global_grid=bool(global_grid), volume_stop=sy)
    starts_x = tile_starts(lo_x, hi_x, eff_x, stride_x, global_grid=bool(global_grid), volume_stop=sx)

    reach_z, reach_y, reach_x = float(eff_z - 1), float(eff_y - 1), float(eff_x - 1)
    cell_w = float(max(eff_z, eff_y, eff_x))

    cz_pts = np.floor(vpts[:, 0] / cell_w).astype(np.int64)
    cy_pts = np.floor(vpts[:, 1] / cell_w).astype(np.int64)
    cx_pts = np.floor(vpts[:, 2] / cell_w).astype(np.int64)
    p_order = np.lexsort((cx_pts, cy_pts, cz_pts))
    s_cz, s_cy, s_cx = cz_pts[p_order], cy_pts[p_order], cx_pts[p_order]
    splits = np.flatnonzero((s_cz[1:] != s_cz[:-1]) | (s_cy[1:] != s_cy[:-1]) | (s_cx[1:] != s_cx[:-1])) + 1
    c_starts = np.r_[0, splits]
    c_stops = np.r_[splits, len(p_order)]

    sz_arr = np.asarray(starts_z, dtype=np.float64)
    sy_arr = np.asarray(starts_y, dtype=np.float64)
    sx_arr = np.asarray(starts_x, dtype=np.float64)
    active_grid = np.zeros((len(starts_z), len(starts_y), len(starts_x)), dtype=bool)
    cell_map: dict[tuple[int, int, int], np.ndarray] = {}

    for a_i, b_i in zip(c_starts, c_stops):
        ck = (int(s_cz[a_i]), int(s_cy[a_i]), int(s_cx[a_i]))
        pts_in_cell = p_order[a_i:b_i]
        cell_map[ck] = pts_in_cell
        sub_pts = vpts[pts_in_cell]
        p_min, p_max = sub_pts.min(axis=0), sub_pts.max(axis=0)
        iz0 = int(np.searchsorted(sz_arr, p_min[0] - reach_z, side="left"))
        iz1 = int(np.searchsorted(sz_arr, p_max[0], side="right"))
        iy0 = int(np.searchsorted(sy_arr, p_min[1] - reach_y, side="left"))
        iy1 = int(np.searchsorted(sy_arr, p_max[1], side="right"))
        ix0 = int(np.searchsorted(sx_arr, p_min[2] - reach_x, side="left"))
        ix1 = int(np.searchsorted(sx_arr, p_max[2], side="right"))
        if iz0 < iz1 and iy0 < iy1 and ix0 < ix1:
            active_grid[iz0:iz1, iy0:iy1, ix0:ix1] = True

    totals_m: dict[str, np.ndarray] = {name: np.zeros(len(v_idx), dtype=np.float64) for name in arm_names}
    weight_m = np.zeros(len(v_idx), dtype=np.float64)
    half_z, half_y, half_x = 0.5 * float(eff_z - 1), 0.5 * float(eff_y - 1), 0.5 * float(eff_x - 1)
    sig_z, sig_y, sig_x = max(float(eff_z) / 5.0, 1.0), max(float(eff_y) / 5.0, 1.0), max(float(eff_x) / 5.0, 1.0)
    cube_side = max(eff_z, eff_y, eff_x)

    active_coords = np.argwhere(active_grid)
    total_active = int(len(active_coords))
    t_loop0 = time.monotonic()
    t_last_log = t_loop0
    for c_i, (iz, iy, ix) in enumerate(active_coords, start=1):
        oz, oy, ox = starts_z[int(iz)], starts_y[int(iy)], starts_x[int(ix)]
        c_z0, c_z1 = int(math.floor(oz / cell_w)), int(math.floor((oz + reach_z) / cell_w))
        c_y0, c_y1 = int(math.floor(oy / cell_w)), int(math.floor((oy + reach_y) / cell_w))
        c_x0, c_x1 = int(math.floor(ox / cell_w)), int(math.floor((ox + reach_x) / cell_w))
        buckets = [
            cell_map[ck]
            for cz_q in range(c_z0, c_z1 + 1)
            for cy_q in range(c_y0, c_y1 + 1)
            for cx_q in range(c_x0, c_x1 + 1)
            if (ck := (cz_q, cy_q, cx_q)) in cell_map
        ]
        if not buckets:
            continue
        pool_idx = buckets[0] if len(buckets) == 1 else np.concatenate(buckets)
        pts_pool = vpts[pool_idx]
        inside = (
            (pts_pool[:, 0] >= oz)
            & (pts_pool[:, 0] <= oz + reach_z)
            & (pts_pool[:, 1] >= oy)
            & (pts_pool[:, 1] <= oy + reach_y)
            & (pts_pool[:, 2] >= ox)
            & (pts_pool[:, 2] <= ox + reach_x)
        )
        if not inside.any():
            continue
        q_idx = pool_idx[inside]
        loc_q = vpts[q_idx] - np.array([oz, oy, ox], dtype=np.float64)[None, :]
        ct_sub = vol.read_padded_cube(oz, oy, ox, cube_side)[:eff_z, :eff_y, :eff_x]
        cube_arms = _eval_one_cube(ct_sub, oz, oy, ox)

        w_q = np.exp(
            -0.5
            * (
                ((loc_q[:, 0] - half_z) / sig_z) ** 2
                + ((loc_q[:, 1] - half_y) / sig_y) ** 2
                + ((loc_q[:, 2] - half_x) / sig_x) ** 2
            )
        )
        w_q = np.maximum(w_q, 1e-4)
        for name in arm_names:
            sampled = ndimage.map_coordinates(cube_arms[name], loc_q.T, order=1, mode="constant", cval=0.0)
            totals_m[name][q_idx] += w_q * sampled
        weight_m[q_idx] += w_q
        now_t = time.monotonic()
        if c_i == 1 or c_i == total_active or (now_t - t_last_log) >= 30.0:
            elapsed_c = max(now_t - t_loop0, 1e-6)
            eta_s = (elapsed_c / float(c_i)) * float(total_active - c_i)
            print(
                f"[multiarm-bridge] cube {c_i}/{total_active} ({elapsed_c:.1f}s elapsed, ~{eta_s / 60.0:.1f}m left)",
                file=sys.stderr,
                flush=True,
            )
            t_last_log = now_t

    scored = weight_m > 0.0
    outputs: dict[str, np.ndarray] = {}
    for name in arm_names:
        arr = np.full(len(pts), np.nan, dtype=np.float32)
        arr[v_idx[scored]] = np.clip(totals_m[name][scored] / np.maximum(weight_m[scored], 1e-12), 0.0, 1.0).astype(
            np.float32
        )
        outputs[name] = arr
    return outputs


def evaluate_four_scroll_distill_benchmark(
    *,
    distilled_stos_model: StosNet,
    reader_models: Sequence[nn.Module | Callable[[torch.Tensor], torch.Tensor]],
    scroll_bundles: Mapping[str, tuple[Sequence[dict[str, Any]], Any, UmbilicusCurve, float]],
    cdf_lut_256: np.ndarray | None = None,
    crop_side: int | None = None,
    foliation_step_vox: float = 2.0,
    foliation_axes: str = "auto",
    depth_offsets: Sequence[float] | str | None = (0.0,),
    reader_weights: Sequence[float] | str | None = None,
    leaf_batch_size: int = 32,
    global_grid: bool = False,
    normal_nms_radius_vox: float = DEFAULT_NORMAL_NMS_RADIUS_VOX,
    device: str | torch.device = "cpu",
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Evaluate Pure 3D Distilled Student, Multi-Axis 2.5D Teacher, and 75/25 + 85/15 Fused Ensembles."""
    fusion_arms = (
        ("multiaxis_25d_teacher", 1.0, 0.0),
        ("fused_75_25", 0.75, 0.25),
        ("fused_85_15", 0.85, 0.15),
    )
    all_arm_names = ("pure_3d_distilled_stos", *(n for n, _, _ in fusion_arms))
    by_scroll: dict[str, dict[str, Any]] = {}
    speed_records: list[dict[str, Any]] = []

    for scroll_label, (segments, vol_src, umb, vox_um) in scroll_bundles.items():
        if not segments:
            continue
        is_0841 = "0841" in scroll_label
        is_0139 = "0139" in scroll_label
        is_0009b = "0009b" in scroll_label.lower()

        # 1. Arm A: Pure 3D Distilled StosNet (fast standalone 3D evaluation).
        t0_3d = time.monotonic()
        if is_0841:
            rep_3d = evaluate_pherc0841_benchmark(
                segments,
                model=distilled_stos_model,
                volume_source=vol_src,
                upsample_factor=1,
                cdf_lut_256=cdf_lut_256,
            )
        elif is_0139:
            rep_3d = evaluate_pherc0139_holdout(
                segments,
                model=distilled_stos_model,
                volume_source=vol_src,
                upsample_factor=1,
                cdf_lut_256=cdf_lut_256,
            )
        elif is_0009b:
            rep_3d = evaluate_pherc0009b_holdout(
                segments,
                model=distilled_stos_model,
                volume_source=vol_src,
                upsample_factor=1,
                cdf_lut_256=cdf_lut_256,
            )
        else:
            from .eval_benchmark import score_3d_points_with_stos

            rep_3d = _evaluate_segment_collection(
                segments,
                lambda _seg, _v=vol_src, _vu=vox_um: (
                    lambda q_pts: score_3d_points_with_stos(
                        distilled_stos_model,
                        _v,
                        q_pts,
                        voxel_um=_vu,
                        upsample_factor=1,
                        cdf_lut_256=cdf_lut_256,
                        device=device,
                    )
                ),
                scroll_name=scroll_label,
                voxel_um=vox_um,
            )
        dt_3d = max(time.monotonic() - t0_3d, 1e-6)

        # 2. Arms B, C1, C2: Single-pass active-cube cache per segment so Teacher runs only ONCE.
        t0_bridge = time.monotonic()
        cached_seg_scores: dict[tuple[str, int], dict[str, np.ndarray]] = {}

        def _get_seg_multiarm(seg_idx: int, seg_dict: dict[str, Any], q_pts: np.ndarray) -> dict[str, np.ndarray]:
            sig = (
                tuple(np.round(q_pts[0], 3).tolist()) if len(q_pts) else (),
                tuple(np.round(q_pts[-1], 3).tolist()) if len(q_pts) else (),
            )
            key = (str(seg_dict["segment_id"]), int(q_pts.shape[0]), sig)
            if key not in cached_seg_scores:
                cached_seg_scores[key] = score_3d_points_multiarm_single_pass(
                    q_pts,
                    volume_source=vol_src,
                    umbilicus=umb,
                    voxel_um=vox_um,
                    reader_models=reader_models,
                    distilled_stos_model=distilled_stos_model,
                    fusion_weights=fusion_arms,
                    cdf_lut_256=cdf_lut_256,
                    crop_side=crop_side,
                    foliation_step_vox=foliation_step_vox,
                    foliation_axes=foliation_axes,
                    depth_offsets=depth_offsets,
                    reader_weights=reader_weights,
                    leaf_batch_size=leaf_batch_size,
                    global_grid=global_grid,
                    normal_nms_radius_vox=normal_nms_radius_vox,
                    device=device,
                )
            return cached_seg_scores[key]

        scroll_entry: dict[str, Any] = {
            "voxel_um": float(vox_um),
            "num_segments": len(segments),
            "arms": {"pure_3d_distilled_stos": rep_3d},
        }
        for arm_name, _, _ in fusion_arms:
            seg_views: list[dict[str, Any]] = []
            for s_i, seg_d in enumerate(segments):
                seg_copy = dict(seg_d)
                seg_copy["score_points_fn"] = (
                    lambda q_pts, _si=s_i, _sd=seg_d, _an=arm_name: _get_seg_multiarm(_si, _sd, q_pts)[_an]
                )
                seg_views.append(seg_copy)
            rep_arm = _evaluate_segment_collection(
                seg_views,
                lambda s_v: s_v["score_points_fn"],
                scroll_name=scroll_label,
                voxel_um=vox_um,
                baseline_ref=PR2877_STOS_9UM_BASELINE if is_0841 else None,
            )
            scroll_entry["arms"][arm_name] = rep_arm
        dt_bridge = max(time.monotonic() - t0_bridge, 1e-6)

        speedup = dt_bridge / dt_3d
        scroll_entry["timing_sec"] = {
            "pure_3d_distilled_stos": round(dt_3d, 3),
            "bridge_multiarm_single_pass": round(dt_bridge, 3),
            "pure_3d_speedup_x": round(speedup, 2),
        }
        speed_records.append(scroll_entry["timing_sec"])
        by_scroll[scroll_label] = scroll_entry

        if log_fn is not None:
            a3d = rep_3d.get("band_max_auc")
            at = scroll_entry["arms"]["multiaxis_25d_teacher"].get("band_max_auc")
            af = scroll_entry["arms"]["fused_75_25"].get("band_max_auc")
            log_fn(
                f"eval {scroll_label}: pure_3d={a3d} teacher={at} fused_75_25={af} "
                f"(3D={dt_3d:.1f}s vs bridge={dt_bridge:.1f}s, {speedup:.1f}x faster)"
            )

    macro_summary: dict[str, Any] = {}
    for arm_name in all_arm_names:
        aucs = [
            float(s["arms"][arm_name]["band_max_auc"])
            for s in by_scroll.values()
            if arm_name in s["arms"] and s["arms"][arm_name].get("band_max_auc") is not None
        ]
        p_aucs = [
            float(s["arms"][arm_name]["mean_point_auc"])
            for s in by_scroll.values()
            if arm_name in s["arms"] and s["arms"][arm_name].get("mean_point_auc") is not None
        ]
        bleeds = [
            float(s["arms"][arm_name]["off_recto_bleed_fraction"])
            for s in by_scroll.values()
            if arm_name in s["arms"] and s["arms"][arm_name].get("off_recto_bleed_fraction") is not None
        ]
        macro_summary[arm_name] = {
            "num_scrolls": len(aucs),
            "macro_point_auc": _json_safe_float(float(np.mean(p_aucs)) if p_aucs else float("nan")),
            "macro_band_max_auc": _json_safe_float(float(np.mean(aucs)) if aucs else float("nan")),
            "macro_off_recto_bleed_fraction": _json_safe_float(float(np.mean(bleeds)) if bleeds else float("nan")),
        }

    return {
        "schema_version": "bridge_distill_3d_benchmark_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_pr2877_pherc0841": dict(PR2877_STOS_9UM_BASELINE),
        "baseline_02_s2_sparse_scribble_pherc0841_auc": 0.5188,
        "macro_summary_by_arm": macro_summary,
        "scrolls": by_scroll,
    }


def format_distill_benchmark_markdown(report: Mapping[str, Any]) -> str:
    """Format a clean 7-bit ASCII Markdown summary table for bridge_distill_3d_benchmark.md."""
    lines: list[str] = [
        "# Multi-Axis 3D Poisson Foliation + 8-Scroll Bridge-to-3D Self-Distillation Benchmark",
        "",
        f"- Generated UTC: `{report.get('generated_utc', '')}`",
        f"- PR #2877 stock `stos` 9.366 um PHerc0841 baseline band-max AUC: `{PR2877_STOS_9UM_BASELINE['band_max_auc']:.3f}`",
        "- Sparse 2D `.tifxyz` scribble 3D `stos-9um` (`02_s2`) PHerc0841 band-max AUC: `0.5188`",
        "",
        "## 1. Macro Summary Across Evaluated Scrolls",
        "",
        "| Arm | Scrolls | Macro Point AUC | Macro Band-Max AUC | Macro Off-Recto Bleed |",
        "|---|---:|---:|---:|---:|",
    ]
    macro = report.get("macro_summary_by_arm", {})
    for arm_key, label in (
        ("pure_3d_distilled_stos", "Pure 3D `stos-9um-distilled-v1` (fs=1)"),
        ("multiaxis_25d_teacher", "Multi-Axis 2.5D Poisson Teacher"),
        ("fused_75_25", "Fused Ensemble (0.75 Teacher + 0.25 3D)"),
        ("fused_85_15", "Fused Ensemble (0.85 Teacher + 0.15 3D)"),
    ):
        row = macro.get(arm_key, {})
        p_auc = f"{row['macro_point_auc']:.4f}" if row.get("macro_point_auc") is not None else "n/a"
        b_auc = f"{row['macro_band_max_auc']:.4f}" if row.get("macro_band_max_auc") is not None else "n/a"
        bld = (
            f"{row['macro_off_recto_bleed_fraction']:.4f}"
            if row.get("macro_off_recto_bleed_fraction") is not None
            else "n/a"
        )
        lines.append(f"| {label} | {int(row.get('num_scrolls', 0))} | {p_auc} | {b_auc} | {bld} |")

    lines.extend(
        [
            "",
            "## 2. Per-Scroll Breakdown",
            "",
            "| Scroll | Pitch (um) | Arm | Point AUC | Band-Max AUC | Off-Recto Bleed | Pure-3D Speedup |",
            "|---|---:|---|---:|---:|---:|---:|",
        ]
    )
    scrolls = report.get("scrolls", {})
    for s_name, s_data in scrolls.items():
        vox = float(s_data.get("voxel_um", 0.0))
        sp_x = s_data.get("timing_sec", {}).get("pure_3d_speedup_x")
        sp_txt = f"{float(sp_x):.1f}x" if sp_x is not None else "n/a"
        for arm_key in ("pure_3d_distilled_stos", "multiaxis_25d_teacher", "fused_75_25", "fused_85_15"):
            a_rep = s_data.get("arms", {}).get(arm_key)
            if not a_rep:
                continue
            pa = f"{a_rep['mean_point_auc']:.4f}" if a_rep.get("mean_point_auc") is not None else "n/a"
            ba = f"{a_rep['band_max_auc']:.4f}" if a_rep.get("band_max_auc") is not None else "n/a"
            bl = (
                f"{a_rep['off_recto_bleed_fraction']:.4f}"
                if a_rep.get("off_recto_bleed_fraction") is not None
                else "n/a"
            )
            lines.append(f"| `{s_name}` | {vox:.3f} | `{arm_key}` | {pa} | {ba} | {bl} | {sp_txt} |")

    lines.append("")
    return "\n".join(lines)


def render_distill_showcase_png(
    output_png_path: str | Path,
    *,
    ct_u8_dhw: np.ndarray,
    teacher_prob_dhw: np.ndarray,
    student_prob_dhw: np.ndarray,
    fused_prob_dhw: np.ndarray,
    title: str = "PHerc0841 Unseen Zero-Shot 3D Ink Showcase",
) -> Path:
    """Render a 4-column mid-slice + MIP visual comparison PNG via Pillow with zero matplotlib backend risk."""
    import PIL.Image as Image
    import PIL.ImageDraw as ImageDraw

    target = _assert_safe_output_path(output_png_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    ct = np.asarray(ct_u8_dhw, dtype=np.uint8)
    d, h, w = ct.shape
    mid_z = d // 2
    z0, z1 = max(0, mid_z - 6), min(d, mid_z + 7)

    panels_u8 = [
        ct[mid_z],
        np.clip(np.rint(np.asarray(teacher_prob_dhw[z0:z1], dtype=np.float32).max(axis=0) * 255.0), 0, 255).astype(
            np.uint8
        ),
        np.clip(np.rint(np.asarray(student_prob_dhw[z0:z1], dtype=np.float32).max(axis=0) * 255.0), 0, 255).astype(
            np.uint8
        ),
        np.clip(np.rint(np.asarray(fused_prob_dhw[z0:z1], dtype=np.float32).max(axis=0) * 255.0), 0, 255).astype(
            np.uint8
        ),
    ]
    labels = (
        "1. Raw 9um CT (mid-Z)",
        "2. Multi-Axis 2.5D Teacher",
        "3. Pure 3D Distilled Stos",
        "4. Fused 2.5D + 3D (75/25)",
    )

    disp_side = 224
    pad = 12
    header_h = 52
    canvas_w = pad + 4 * (disp_side + pad)
    canvas_h = header_h + disp_side + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 22, 28))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 8), str(title)[:96], fill=(235, 240, 248))

    for idx, (arr2d, lbl) in enumerate(zip(panels_u8, labels)):
        im_p = Image.fromarray(arr2d, mode="L").resize((disp_side, disp_side), resample=Image.Resampling.BILINEAR)
        rgb_p = Image.merge("RGB", (im_p, im_p, im_p))
        x_off = pad + idx * (disp_side + pad)
        draw.text((x_off, 30), lbl, fill=(180, 215, 255))
        canvas.paste(rgb_p, (x_off, header_h))

    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".png", dir=str(target.parent))
    os.close(fd)
    tmp_p = Path(tmp_name)
    try:
        canvas.save(tmp_p, format="PNG")
        os.replace(tmp_p, target)
    finally:
        if tmp_p.exists():
            tmp_p.unlink(missing_ok=True)
    return target
