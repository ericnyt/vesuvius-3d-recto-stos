# SPDX-License-Identifier: MIT
"""Held-out native 9 um 3D ink benchmark (PHerc0841 PR #2877 parity, PHerc0139, PHerc0009B, and sheet bleed)."""

from __future__ import annotations

import os
import sys

if os.environ.get("MPLBACKEND", "").startswith("module://matplotlib_inline"):
    os.environ["MPLBACKEND"] = "Agg"
os.environ.setdefault("MPLBACKEND", "Agg")
for _mod_name in tuple(sys.modules):
    if _mod_name == "matplotlib_inline" or _mod_name.startswith("matplotlib_inline."):
        sys.modules.pop(_mod_name, None)

import json
import math
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from torch.nn import functional as F

from .infer_3d_crop import MASK_TILE, VolumeSliceSource, tile_starts, tile_validity_u8
from .train_stos_9um import (
    BASE_STOS_PITCH_UM,
    StosNet,
    compute_spacing_factor,
    ink_logits,
    match_ct_cdf,
    sample_field,
)

PHERC0841_VOLUME_9UM = (
    "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
    "PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr"
)
PHERC0841_VOXEL_UM = 9.366
PHERC0841_BENCHMARK_SEGMENTS: tuple[str, ...] = (
    "20260220213127-w00",
    "auto_grown_20260221022745896",
    "auto_grown_20260221022814405",
)
PR2877_STOS_9UM_BASELINE: dict[str, float | int] = {
    "point_auc": 0.550,
    "band_max_auc": 0.546,
    "reader_v3_auc": 0.875,
    "n_points": 60213,
}

PHERC0139_VOLUME_9UM = (
    "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
    "PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr"
)
PHERC0139_VOXEL_UM = 9.362
PHERC0139_HOLDOUT_SEGMENTS: tuple[str, ...] = ("w055", "w056", "w057", "w058", "w059")

PHERC0009B_VOLUME_8P64UM = (
    "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
    "PHerc0009B/volumes/20250521125136-8.640um-1.2m-116keV-masked.zarr"
)
PHERC0009B_VOXEL_UM = 8.640
PHERC0009B_HOLDOUT_SEGMENTS: tuple[str, ...] = ("20250919130642", "20250510172639")


def _json_safe_float(val: float | None) -> float | None:
    if val is None or not math.isfinite(float(val)):
        return None
    return float(val)


def assert_zero_eval_leakage(train_identifiers: Sequence[str]) -> None:
    """Reject any training manifest entry touching PHerc0841 or held-out PHerc0139/PHerc0009B segments."""
    forbidden_substrings = (
        "pherc0841",
        "20250821151531",
        "20260319124803",
        "20260220213127",
        "20260220214732",
        "20260220144552896",
        "20260221022814",
        "p9b_642",
        "p9b_639",
        *(seg.lower() for seg in PHERC0841_BENCHMARK_SEGMENTS),
        *(seg.lower() for seg in PHERC0009B_HOLDOUT_SEGMENTS),
    )
    for raw_item in train_identifiers:
        low = str(raw_item).lower()
        for tok in forbidden_substrings:
            if tok in low:
                raise ValueError(f"held-out benchmark identifier {raw_item!r} leaked into training manifest ({tok!r})")
        if "0139" in low:
            for seg in PHERC0139_HOLDOUT_SEGMENTS:
                if seg in low:
                    raise ValueError(f"held-out PHerc0139 segment {seg!r} leaked into training manifest ({raw_item!r})")


def compute_binary_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact tie-aware Mann-Whitney U ROC-AUC in pure NumPy (returns NaN if single-class)."""
    yt = np.asarray(y_true).ravel() > 0.5
    ys = np.asarray(y_score, dtype=np.float64).ravel()
    if yt.shape != ys.shape:
        raise ValueError(f"y_true shape {yt.shape} != y_score shape {ys.shape}")
    valid = np.isfinite(ys)
    yt = yt[valid]
    ys = ys[valid]
    n_pos = int(yt.sum())
    n_neg = int(yt.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(ys, kind="mergesort")
    ys_sorted = ys[order]
    yt_sorted = yt[order]

    # Assign 1-based mid-ranks to tied score runs.
    n = ys_sorted.size
    ranks = np.empty(n, dtype=np.float64)
    diffs = np.flatnonzero(np.diff(ys_sorted) != 0.0) + 1
    starts = np.r_[0, diffs]
    stops = np.r_[diffs, n]
    for a, b in zip(starts, stops):
        ranks[a:b] = 0.5 * (a + 1 + b)

    pos_rank_sum = float(ranks[yt_sorted].sum())
    u_stat = pos_rank_sum - 0.5 * n_pos * (n_pos + 1)
    return float(u_stat / float(n_pos * n_neg))


def sample_tifxyz_centered_grid(
    xyz_stored_HW3: np.ndarray,
    canvas_shape_hw: tuple[int, int],
    *,
    scale_yx: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Upsample a stored .tifxyz grid using VC3D centered coordinates and strict 4-corner quad validity.

    Returns (pts_zyx_HW3, unit_normals_zyx_HW3, valid_HW) aligned to canvas_shape_hw.
    """
    xyz = np.asarray(xyz_stored_HW3, dtype=np.float64)
    if xyz.ndim != 3 or xyz.shape[2] != 3:
        raise ValueError(f"expected stored xyz shape (Hg, Wg, 3), got {xyz.shape}")
    hg, wg, _ = xyz.shape
    hc, wc = int(canvas_shape_hw[0]), int(canvas_shape_hw[1])
    if hc < 1 or wc < 1:
        raise ValueError(f"invalid canvas_shape_hw {canvas_shape_hw}")

    valid_stored = np.isfinite(xyz).all(axis=-1) & ~((xyz[..., 0] == -1.0) & (xyz[..., 1] == -1.0)) & (xyz[..., 2] > 0.0)
    if scale_yx is not None:
        sy, sx = float(scale_yx[0]), float(scale_yx[1])
        origin_y = 0.5 * hg - 0.5 * (hc - 1) * sy
        origin_x = 0.5 * wg - 0.5 * (wc - 1) * sx
        vg = origin_y + np.arange(hc, dtype=np.float64) * sy
        ug = origin_x + np.arange(wc, dtype=np.float64) * sx
    else:
        vg = (np.arange(hc, dtype=np.float64) + 0.5) * (hg / float(hc)) - 0.5
        ug = (np.arange(wc, dtype=np.float64) + 0.5) * (wg / float(wc)) - 0.5

    r0 = np.floor(vg).astype(np.int64)
    c0 = np.floor(ug).astype(np.int64)
    wy = (vg - r0)[:, None]
    wx = (ug - c0)[None, :]
    in_bounds = (r0 >= 0)[:, None] & ((r0 + 1) < hg)[:, None] & (c0 >= 0)[None, :] & ((c0 + 1) < wg)[None, :]

    r0c = np.clip(r0, 0, max(hg - 2, 0))
    c0c = np.clip(c0, 0, max(wg - 2, 0))
    rr0, cc0 = r0c[:, None], c0c[None, :]
    rr1, cc1 = rr0 + 1, cc0 + 1

    quad_ok = (
        in_bounds
        & valid_stored[rr0, cc0]
        & valid_stored[rr0, cc1]
        & valid_stored[rr1, cc0]
        & valid_stored[rr1, cc1]
    )

    p00 = xyz[rr0, cc0]
    p01 = xyz[rr0, cc1]
    p10 = xyz[rr1, cc0]
    p11 = xyz[rr1, cc1]

    pts_xyz = (
        (1.0 - wy)[..., None] * (1.0 - wx)[..., None] * p00
        + (1.0 - wy)[..., None] * wx[..., None] * p01
        + wy[..., None] * (1.0 - wx)[..., None] * p10
        + wy[..., None] * wx[..., None] * p11
    )
    du_xyz = (1.0 - wy)[..., None] * (p01 - p00) + wy[..., None] * (p11 - p10)
    dv_xyz = (1.0 - wx)[..., None] * (p10 - p00) + wx[..., None] * (p11 - p01)
    cross_xyz = np.cross(du_xyz, dv_xyz)
    norm_len = np.linalg.norm(cross_xyz, axis=-1, keepdims=True)
    quad_ok = quad_ok & (norm_len[..., 0] > 1e-9)
    nrm_xyz = np.where(norm_len > 1e-9, cross_xyz / np.maximum(norm_len, 1e-9), 0.0)

    pts_zyx = np.where(quad_ok[..., None], pts_xyz[..., [2, 1, 0]], np.nan).astype(np.float32)
    nrm_zyx = np.where(quad_ok[..., None], nrm_xyz[..., [2, 1, 0]], 0.0).astype(np.float32)
    return pts_zyx, nrm_zyx, quad_ok


def score_3d_points_with_stos(
    model: StosNet,
    volume_source: Any,
    points_zyx_N3: np.ndarray,
    *,
    voxel_um: float,
    upsample_factor: int = 1,
    cdf_lut_256: np.ndarray | None = None,
    base_pitch_um: float = BASE_STOS_PITCH_UM,
    batch_size: int = 8,
    step: int | None = None,
    precision: str = "bfloat16",
    device: str | torch.device | None = None,
) -> np.ndarray:
    """Evaluate continuous sub-voxel 3D points using tiled StosNet cubes and Gaussian blending."""
    pts = np.asarray(points_zyx_N3, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"expected points_zyx_N3 shape (N, 3), got {pts.shape}")
    N = len(pts)
    if N == 0:
        return np.empty(0, dtype=np.float32)

    vol = volume_source if isinstance(volume_source, VolumeSliceSource) else VolumeSliceSource(volume_source)
    dev = torch.device(device) if device is not None else next(model.parameters()).device
    model = model.to(dev)
    model.eval()

    view_side = int(model.config.view_side)
    field_stride = int(model.config.field_stride)
    native_side = view_side // int(upsample_factor)
    reach_model = float(view_side - field_stride)
    coord_scale = float(view_side - 1) / float(max(native_side - 1, 1)) if upsample_factor > 1 else 1.0
    native_reach = reach_model / coord_scale
    step_vox = max(1, int(native_reach) // 2) if step is None else int(step)

    finite_mask = np.isfinite(pts).all(axis=1)
    if not finite_mask.any():
        return np.full(N, np.nan, dtype=np.float32)

    valid_idx = np.flatnonzero(finite_mask)
    vpts = pts[valid_idx]
    sz, sy, sx = vol.shape
    lo = np.clip(np.floor(vpts.min(axis=0)).astype(np.int64) - step_vox, 0, [max(sz - 1, 0), max(sy - 1, 0), max(sx - 1, 0)])
    hi = np.clip(np.ceil(vpts.max(axis=0)).astype(np.int64) + step_vox, 1, [sz, sy, sx])

    starts_z = tile_starts(int(lo[0]), max(int(hi[0]), int(lo[0]) + 1), native_side, step_vox)
    starts_y = tile_starts(int(lo[1]), max(int(hi[1]), int(lo[1]) + 1), native_side, step_vox)
    starts_x = tile_starts(int(lo[2]), max(int(hi[2]), int(lo[2]) + 1), native_side, step_vox)

    # Spatial cell index over vpts eliminates O(Nz * Ny * Nx * M) grid scanning and O(T * M) per-tile scans.
    cell_w = max(float(native_reach), 1.0)
    cz_pts = np.floor(vpts[:, 0] / cell_w).astype(np.int64)
    cy_pts = np.floor(vpts[:, 1] / cell_w).astype(np.int64)
    cx_pts = np.floor(vpts[:, 2] / cell_w).astype(np.int64)
    p_order = np.lexsort((cx_pts, cy_pts, cz_pts))
    s_cz, s_cy, s_cx = cz_pts[p_order], cy_pts[p_order], cx_pts[p_order]
    cell_splits = np.flatnonzero((s_cz[1:] != s_cz[:-1]) | (s_cy[1:] != s_cy[:-1]) | (s_cx[1:] != s_cx[:-1])) + 1
    c_starts = np.r_[0, cell_splits]
    c_stops = np.r_[cell_splits, len(p_order)]

    sz_arr = np.asarray(starts_z, dtype=np.float64)
    sy_arr = np.asarray(starts_y, dtype=np.float64)
    sx_arr = np.asarray(starts_x, dtype=np.float64)
    active_grid = np.zeros((len(starts_z), len(starts_y), len(starts_x)), dtype=bool)
    cell_map: dict[tuple[int, int, int], np.ndarray] = {}

    for a, b in zip(c_starts, c_stops):
        cz_k, cy_k, cx_k = int(s_cz[a]), int(s_cy[a]), int(s_cx[a])
        pts_in_cell = p_order[a:b]
        cell_map[(cz_k, cy_k, cx_k)] = pts_in_cell
        sub_pts = vpts[pts_in_cell]
        p_min = sub_pts.min(axis=0)
        p_max = sub_pts.max(axis=0)
        iz0 = int(np.searchsorted(sz_arr, p_min[0] - native_reach, side="left"))
        iz1 = int(np.searchsorted(sz_arr, p_max[0], side="right"))
        iy0 = int(np.searchsorted(sy_arr, p_min[1] - native_reach, side="left"))
        iy1 = int(np.searchsorted(sy_arr, p_max[1], side="right"))
        ix0 = int(np.searchsorted(sx_arr, p_min[2] - native_reach, side="left"))
        ix1 = int(np.searchsorted(sx_arr, p_max[2], side="right"))
        if iz0 < iz1 and iy0 < iy1 and ix0 < ix1:
            active_grid[iz0:iz1, iy0:iy1, ix0:ix1] = True

    candidate_origins: list[tuple[int, int, int]] = []
    candidate_q_indices: list[np.ndarray] = []
    for iz, iy, ix in np.argwhere(active_grid):
        oz, oy, ox = starts_z[int(iz)], starts_y[int(iy)], starts_x[int(ix)]
        c_z0, c_z1 = int(math.floor(oz / cell_w)), int(math.floor((oz + native_reach) / cell_w))
        c_y0, c_y1 = int(math.floor(oy / cell_w)), int(math.floor((oy + native_reach) / cell_w))
        c_x0, c_x1 = int(math.floor(ox / cell_w)), int(math.floor((ox + native_reach) / cell_w))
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
        inside_pool = (
            (pts_pool[:, 0] >= oz)
            & (pts_pool[:, 0] <= oz + native_reach)
            & (pts_pool[:, 1] >= oy)
            & (pts_pool[:, 1] <= oy + native_reach)
            & (pts_pool[:, 2] >= ox)
            & (pts_pool[:, 2] <= ox + native_reach)
        )
        if not inside_pool.any():
            continue
        q_idx = np.sort(pool_idx[inside_pool])
        candidate_origins.append((oz, oy, ox))
        candidate_q_indices.append(q_idx)

    total_M = np.zeros(len(valid_idx), dtype=np.float64)
    weight_M = np.zeros(len(valid_idx), dtype=np.float64)
    sigma = max(native_side / 8.0, 1.0)
    half = (native_side - 1) / 2.0
    spacing_scalar = float(
        compute_spacing_factor(voxel_um, upsample_factor=float(upsample_factor), base_pitch_um=base_pitch_um)
    )
    use_autocast = dev.type == "cuda" and precision == "bfloat16"

    with torch.no_grad():
        for i in range(0, len(candidate_origins), max(int(batch_size), 1)):
            batch_origins = candidate_origins[i : i + max(int(batch_size), 1)]
            cubes_u8 = np.stack(
                [vol.read_padded_cube(oz, oy, ox, native_side) for oz, oy, ox in batch_origins],
                axis=0,
            )
            raw_t = torch.from_numpy(cubes_u8).to(dev)
            valid_t = torch.stack([tile_validity_u8(raw_t[k], MASK_TILE) for k in range(len(batch_origins))], dim=0)
            if not bool(valid_t.any()):
                continue

            if cdf_lut_256 is not None:
                ct_t = match_ct_cdf(raw_t, cdf_lut_256, valid_t)
            else:
                ct_t = torch.where(valid_t, raw_t.to(torch.float32) / 255.0, 0.0)

            if upsample_factor > 1:
                ct_in = F.interpolate(
                    ct_t[:, None],
                    size=(view_side, view_side, view_side),
                    mode="trilinear",
                    align_corners=True,
                )[:, 0]
                val_in = (
                    F.interpolate(
                        valid_t[:, None].float(),
                        size=(view_side, view_side, view_side),
                        mode="nearest",
                    )[:, 0]
                    > 0.5
                )
            else:
                ct_in, val_in = ct_t, valid_t

            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_autocast):
                field_BCDHW = model(ct_in, val_in, spacing_V=spacing_scalar).float()

            batch_q_indices = candidate_q_indices[i : i + max(int(batch_size), 1)]
            for k, ((oz, oy, ox), q_idx) in enumerate(zip(batch_origins, batch_q_indices)):
                if q_idx.size == 0:
                    continue
                origin_3 = np.array([oz, oy, ox], dtype=np.float64)
                loc_sub = vpts[q_idx] - origin_3
                near = np.clip(np.floor(loc_sub + 0.5).astype(np.int64), 0, native_side - 1)
                seen = valid_t[k, near[:, 0], near[:, 1], near[:, 2]].cpu().numpy()
                if not seen.any():
                    continue
                q_seen = q_idx[seen]
                loc_seen = loc_sub[seen]
                model_vox = torch.from_numpy((loc_seen * coord_scale).astype(np.float32)).to(dev)
                model_vox = model_vox.clamp(0.0, reach_model)
                feats = sample_field(field_BCDHW[k], model_vox, field_stride)
                logits = ink_logits(model.ink, feats).cpu().numpy().astype(np.float64)
                gauss = np.exp(-((loc_seen - half) ** 2) / (2.0 * sigma**2)).prod(axis=-1)
                total_M[q_seen] += gauss * logits
                weight_M[q_seen] += gauss

    out = np.full(N, np.nan, dtype=np.float32)
    hit = weight_M > 0
    if hit.any():
        probs = 1.0 / (1.0 + np.exp(-np.clip(total_M[hit] / weight_M[hit], -40.0, 40.0)))
        out[valid_idx[hit]] = probs.astype(np.float32)
    return out


def evaluate_surface_slab_auc_and_bleed(
    points_zyx_N3: np.ndarray,
    normals_zyx_N3: np.ndarray,
    labels_N: np.ndarray,
    score_points_fn: Callable[[np.ndarray], np.ndarray],
    *,
    voxel_um: float,
    band_half_width_um: float = 28.0,
    band_num_steps: int = 7,
    bleed_band_um: tuple[float, float] = (45.0, 140.0),
    bleed_num_steps_per_side: int = 3,
    bleed_prob_threshold: float = 0.50,
    target_bleed_max: float = 0.10,
) -> dict[str, Any]:
    """Compute PR #2877 point AUC, recto-slab band-max AUC, and verso/adjacent-wrap bleed fraction."""
    if not math.isfinite(voxel_um) or voxel_um <= 0.0:
        raise ValueError(f"voxel_um {voxel_um}: expected positive finite float")
    pts = np.asarray(points_zyx_N3, dtype=np.float64)
    nrms = np.asarray(normals_zyx_N3, dtype=np.float64)
    lbls = np.asarray(labels_N).ravel() > 0.5
    if pts.ndim != 2 or pts.shape[1] != 3 or nrms.shape != pts.shape or lbls.shape != (len(pts),):
        raise ValueError("points_zyx_N3, normals_zyx_N3, and labels_N shapes must match (N, 3) / (N,)")

    nrm_len = np.linalg.norm(nrms, axis=1, keepdims=True)
    valid_geom = np.isfinite(pts).all(axis=1) & np.isfinite(nrms).all(axis=1) & (nrm_len[:, 0] > 1e-8)
    pts = pts[valid_geom]
    unit_nrms = nrms[valid_geom] / np.maximum(nrm_len[valid_geom], 1e-8)
    lbls = lbls[valid_geom]
    N = len(pts)
    if N == 0:
        return {
            "n_points": 0,
            "n_pos": 0,
            "n_neg": 0,
            "point_auc": None,
            "band_max_auc": None,
            "off_recto_bleed_fraction": None,
            "energy_bleed_ratio": None,
            "passes_bleed_target": False,
        }

    # 1. On-surface point score (tau = 0) + recto band-max score (|tau| <= band_half_width_um).
    band_half_vox = float(band_half_width_um) / float(voxel_um)
    if int(band_num_steps) <= 1 or band_half_vox == 0.0:
        band_taus = np.array([0.0], dtype=np.float64)
    else:
        steps = int(band_num_steps)
        if steps % 2 == 0:
            steps += 1
        band_taus = np.linspace(-band_half_vox, band_half_vox, steps, dtype=np.float64)

    # 2. Off-recto verso / adjacent-wrap bleed offsets on both +n and -n sides.
    b_lo_vox = float(bleed_band_um[0]) / float(voxel_um)
    b_hi_vox = float(bleed_band_um[1]) / float(voxel_um)
    if b_lo_vox <= 0.0 or b_hi_vox < b_lo_vox:
        raise ValueError(f"invalid bleed_band_um {bleed_band_um}")
    pos_bleed_taus = np.linspace(b_lo_vox, b_hi_vox, max(int(bleed_num_steps_per_side), 1), dtype=np.float64)
    bleed_taus = np.concatenate([-pos_bleed_taus[::-1], pos_bleed_taus])

    all_taus = np.concatenate([band_taus, bleed_taus])
    K_band = len(band_taus)
    K_total = len(all_taus)

    queries_NK3 = pts[:, None, :] + all_taus[None, :, None] * unit_nrms[:, None, :]
    probs_flat = np.asarray(score_points_fn(queries_NK3.reshape(-1, 3)), dtype=np.float64)
    if probs_flat.shape != (N * K_total,):
        raise ValueError(f"score_points_fn returned shape {probs_flat.shape}, expected {(N * K_total,)}")
    probs_NK = probs_flat.reshape(N, K_total)

    band_probs_NK = probs_NK[:, :K_band]
    bleed_probs_NB = probs_NK[:, K_band:]

    zero_idx = int(np.argmin(np.abs(band_taus)))
    point_probs_N = band_probs_NK[:, zero_idx]
    band_max_probs_N = np.nanmax(band_probs_NK, axis=1)

    point_auc = compute_binary_roc_auc(lbls, point_probs_N)
    band_max_auc = compute_binary_roc_auc(lbls, band_max_probs_N)

    ink_mask = lbls
    eval_cols = ink_mask if ink_mask.any() else np.ones(N, dtype=bool)
    bleed_sub = bleed_probs_NB[eval_cols]
    band_sub = band_probs_NK[eval_cols]
    finite_bleed = np.isfinite(bleed_sub)

    if finite_bleed.any():
        bleed_frac = float((bleed_sub[finite_bleed] >= float(bleed_prob_threshold)).mean())
        on_energy = float(np.nansum(band_sub))
        off_energy = float(np.nansum(bleed_sub))
        energy_ratio = off_energy / max(on_energy + off_energy, 1e-12)
    else:
        bleed_frac = float("nan")
        energy_ratio = float("nan")

    passes_bleed = bool(math.isfinite(bleed_frac) and bleed_frac < float(target_bleed_max))
    return {
        "n_points": int(N),
        "n_pos": int(lbls.sum()),
        "n_neg": int(N - lbls.sum()),
        "point_auc": _json_safe_float(point_auc),
        "band_max_auc": _json_safe_float(band_max_auc),
        "off_recto_bleed_fraction": _json_safe_float(bleed_frac),
        "energy_bleed_ratio": _json_safe_float(energy_ratio),
        "passes_bleed_target": passes_bleed,
    }


def _evaluate_segment_collection(
    segments: Sequence[dict[str, Any]],
    score_points_fn_for_segment: Callable[[dict[str, Any]], Callable[[np.ndarray], np.ndarray]],
    *,
    scroll_name: str,
    voxel_um: float,
    band_half_width_um: float = 28.0,
    bleed_band_um: tuple[float, float] = (45.0, 140.0),
    target_band_max_auc: float = 0.72,
    target_bleed_max: float = 0.10,
    baseline_ref: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not segments:
        raise ValueError(f"{scroll_name}: expected at least one evaluation segment")

    per_seg: list[dict[str, Any]] = []
    point_aucs: list[float] = []
    band_aucs: list[float] = []
    bleed_fracs: list[float] = []
    total_pts = 0

    for seg in segments:
        seg_id = str(seg["segment_id"])
        scorer = score_points_fn_for_segment(seg)
        res = evaluate_surface_slab_auc_and_bleed(
            seg["points_zyx"],
            seg["normals_zyx"],
            seg["labels"],
            scorer,
            voxel_um=voxel_um,
            band_half_width_um=band_half_width_um,
            bleed_band_um=bleed_band_um,
            target_bleed_max=target_bleed_max,
        )
        res["segment_id"] = seg_id
        per_seg.append(res)
        total_pts += int(res["n_points"])
        if res["point_auc"] is not None:
            point_aucs.append(float(res["point_auc"]))
        if res["band_max_auc"] is not None:
            band_aucs.append(float(res["band_max_auc"]))
        if res["off_recto_bleed_fraction"] is not None:
            bleed_fracs.append(float(res["off_recto_bleed_fraction"]))

    mean_point_auc = float(np.mean(point_aucs)) if point_aucs else float("nan")
    mean_band_auc = float(np.mean(band_aucs)) if band_aucs else float("nan")
    mean_bleed = float(np.mean(bleed_fracs)) if bleed_fracs else float("nan")
    passes_auc = bool(math.isfinite(mean_band_auc) and mean_band_auc >= float(target_band_max_auc))
    passes_bleed = bool(math.isfinite(mean_bleed) and mean_bleed < float(target_bleed_max))

    out: dict[str, Any] = {
        "scroll": scroll_name,
        "voxel_um": float(voxel_um),
        "num_segments": len(per_seg),
        "total_points": total_pts,
        "mean_point_auc": _json_safe_float(mean_point_auc),
        "mean_band_max_auc": _json_safe_float(mean_band_auc),
        "band_max_auc": _json_safe_float(mean_band_auc),
        "off_recto_bleed_fraction": _json_safe_float(mean_bleed),
        "passes_auc_target": passes_auc,
        "passes_bleed_target": passes_bleed,
        "passes_target_gate": bool(passes_auc and passes_bleed),
        "segments": per_seg,
    }
    if baseline_ref is not None:
        base_band = float(baseline_ref["band_max_auc"])
        out["baseline_reference"] = dict(baseline_ref)
        out["delta_band_max_auc_vs_baseline"] = (
            _json_safe_float(mean_band_auc - base_band) if math.isfinite(mean_band_auc) else None
        )
    return out


def evaluate_pherc0841_benchmark(
    segments: Sequence[dict[str, Any]],
    *,
    model: StosNet | None = None,
    volume_source: Any | None = None,
    score_points_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    upsample_factor: int = 1,
    cdf_lut_256: np.ndarray | None = None,
    target_band_max_auc: float = 0.72,
    target_bleed_max: float = 0.10,
    train_manifest_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Evaluate unseen PHerc0841 (9.366 um) segments against PR #2877 stock stos baseline (0.546)."""
    if train_manifest_ids is not None:
        assert_zero_eval_leakage(train_manifest_ids)
    if score_points_fn is None and (model is None or volume_source is None):
        raise ValueError("provide either score_points_fn or both model and volume_source")

    def _make_scorer(seg: dict[str, Any]) -> Callable[[np.ndarray], np.ndarray]:
        if "score_points_fn" in seg and seg["score_points_fn"] is not None:
            return seg["score_points_fn"]
        if score_points_fn is not None:
            return score_points_fn
        assert model is not None and volume_source is not None
        return lambda q_pts: score_3d_points_with_stos(
            model,
            volume_source,
            q_pts,
            voxel_um=PHERC0841_VOXEL_UM,
            upsample_factor=upsample_factor,
            cdf_lut_256=cdf_lut_256,
        )

    return _evaluate_segment_collection(
        segments,
        _make_scorer,
        scroll_name="PHerc0841",
        voxel_um=PHERC0841_VOXEL_UM,
        target_band_max_auc=target_band_max_auc,
        target_bleed_max=target_bleed_max,
        baseline_ref=PR2877_STOS_9UM_BASELINE,
    )


def evaluate_pherc0139_holdout(
    segments: Sequence[dict[str, Any]],
    *,
    model: StosNet | None = None,
    volume_source: Any | None = None,
    score_points_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    upsample_factor: int = 1,
    cdf_lut_256: np.ndarray | None = None,
    target_band_max_auc: float = 0.75,
    target_bleed_max: float = 0.10,
) -> dict[str, Any]:
    """Evaluate held-out PHerc0139 w055-w059 segments at native 9.362 um."""
    if score_points_fn is None and (model is None or volume_source is None):
        raise ValueError("provide either score_points_fn or both model and volume_source")

    def _make_scorer(seg: dict[str, Any]) -> Callable[[np.ndarray], np.ndarray]:
        if "score_points_fn" in seg and seg["score_points_fn"] is not None:
            return seg["score_points_fn"]
        if score_points_fn is not None:
            return score_points_fn
        assert model is not None and volume_source is not None
        return lambda q_pts: score_3d_points_with_stos(
            model,
            volume_source,
            q_pts,
            voxel_um=PHERC0139_VOXEL_UM,
            upsample_factor=upsample_factor,
            cdf_lut_256=cdf_lut_256,
        )

    return _evaluate_segment_collection(
        segments,
        _make_scorer,
        scroll_name="PHerc0139_w055_w059",
        voxel_um=PHERC0139_VOXEL_UM,
        target_band_max_auc=target_band_max_auc,
        target_bleed_max=target_bleed_max,
    )


def evaluate_pherc0009b_holdout(
    segments: Sequence[dict[str, Any]],
    *,
    model: StosNet | None = None,
    volume_source: Any | None = None,
    score_points_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    upsample_factor: int = 1,
    cdf_lut_256: np.ndarray | None = None,
    target_band_max_auc: float = 0.72,
    target_bleed_max: float = 0.10,
) -> dict[str, Any]:
    """Evaluate held-out PHerc0009B p9b_642 & p9b_639 segments at native 8.640 um (116 keV)."""
    if score_points_fn is None and (model is None or volume_source is None):
        raise ValueError("provide either score_points_fn or both model and volume_source")

    def _make_scorer(seg: dict[str, Any]) -> Callable[[np.ndarray], np.ndarray]:
        if "score_points_fn" in seg and seg["score_points_fn"] is not None:
            return seg["score_points_fn"]
        if score_points_fn is not None:
            return score_points_fn
        assert model is not None and volume_source is not None
        return lambda q_pts: score_3d_points_with_stos(
            model,
            volume_source,
            q_pts,
            voxel_um=PHERC0009B_VOXEL_UM,
            upsample_factor=upsample_factor,
            cdf_lut_256=cdf_lut_256,
        )

    return _evaluate_segment_collection(
        segments,
        _make_scorer,
        scroll_name="PHerc0009B_8p64um",
        voxel_um=PHERC0009B_VOXEL_UM,
        target_band_max_auc=target_band_max_auc,
        target_bleed_max=target_bleed_max,
    )


def write_benchmark_report_json(output_path: str | Path, report: dict[str, Any]) -> Path:
    """Write strict RFC-8259 JSON (allow_nan=False) so single-class NaNs never corrupt reports."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, allow_nan=False)
    out.write_text(text + "\n", encoding="utf-8")
    return out
