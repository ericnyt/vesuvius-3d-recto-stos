# SPDX-License-Identifier: MIT
"""Unit and integration tests for PR #2912 CropRecto25DBridge and public repo hygiene."""

from __future__ import annotations

import os
import sys

os.environ["MPLBACKEND"] = "Agg"

import ast
import json
import math
from pathlib import Path
import subprocess
import symtable
import tokenize

import numpy as np
import PIL.Image
import pytest
from scipy import ndimage
import tifffile
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from recto_stos.crop_recto_bridge import (  # noqa: E402
    GP2027_RESERVED_VOLUME_SPECS,
    Local3DStem2DUNet,
    UmbilicusCurve,
    default_stos9um_training_regions,
    evaluate_bridge_on_pherc0841_and_pherc1447,
    export_training_regions_manifest,
    infer_crop_bridge_3d,
    load_local_tifxyz_eval_segment,
    load_whitelisted_25d_reader,
    predict_25d_reader_logits_on_slab32,
    score_3d_points_with_bridge,
    solve_poisson_foliation_3d,
    validate_bridge_crop_shape,
    validate_training_region_non_reserved,
)
from recto_stos.eval_benchmark import evaluate_surface_slab_auc_and_bleed  # noqa: E402
from recto_stos.train_stos_9um import StosNet, stos_config  # noqa: E402


def _make_touching_double_sheet_crop() -> tuple[np.ndarray, UmbilicusCurve, dict[str, np.ndarray]]:
    """Create a synthetic 3D crop with two closely spaced curved wraps (2.0-vx cleft) and ink only on Wrap A recto."""
    d, h, w = 24, 48, 48
    y_c, x_c = 64.0, 24.0
    umb = UmbilicusCurve.from_constant_yx(y_c, x_c, z_min=0.0, z_max=100.0)

    zz, yy, xx = np.meshgrid(
        np.arange(d, dtype=np.float32),
        np.arange(h, dtype=np.float32),
        np.arange(w, dtype=np.float32),
        indexing="ij",
    )
    rad = np.hypot(y_c - yy, x_c - xx)

    # Outer Wrap A: radial shell [41.0, 46.0] -> verso at r = 46.0, inward recto at r = 41.0.
    # Inner Wrap B: radial shell [34.0, 39.0] -> verso at r = 39.0 (2.0 vx from Wrap A recto), recto at r = 34.0.
    wrap_a = 1.0 / (1.0 + np.exp((np.abs(rad - 43.5) - 2.45) / 0.40))
    wrap_b = 1.0 / (1.0 + np.exp((np.abs(rad - 36.5) - 2.45) / 0.40))
    base_ct = 28.0 + 145.0 * np.maximum(wrap_a, wrap_b)

    # Ink strokes strictly on Wrap A's inward recto face (r = 41.0) across two vertical stripe bands.
    ink_mask_2d = ((zz >= 5) & (zz <= 19) & ((np.abs(xx - 18.0) <= 2.5) | (np.abs(xx - 30.0) <= 2.5))).astype(
        np.float32
    )
    ink_3d = np.exp(-0.5 * ((rad - 41.0) / 0.65) ** 2) * ink_mask_2d
    ct_u8 = np.clip(np.rint(base_ct + 78.0 * ink_3d), 1, 255).astype(np.uint8)

    # Sample surface evaluation points along Wrap A's recto face (r = 41.0).
    xs = np.linspace(12.0, 36.0, 25, dtype=np.float32)
    zs = np.linspace(4.0, 20.0, 17, dtype=np.float32)
    zg, xg = np.meshgrid(zs, xs, indexing="ij")
    yg_a_recto = y_c - np.sqrt(np.maximum(41.0**2 - (x_c - xg) ** 2, 1.0))
    pts_a_recto = np.stack([zg.ravel(), yg_a_recto.ravel(), xg.ravel()], axis=-1).astype(np.float32)
    raw_n = np.stack([np.zeros_like(zg.ravel()), y_c - yg_a_recto.ravel(), x_c - xg.ravel()], axis=-1)
    _, _, nrm_a_recto = umb.orient_recto_normals_and_frame(pts_a_recto, raw_n)
    labels_a = (
        (pts_a_recto[:, 0] >= 5.0)
        & (pts_a_recto[:, 0] <= 19.0)
        & ((np.abs(pts_a_recto[:, 2] - 18.0) <= 2.5) | (np.abs(pts_a_recto[:, 2] - 30.0) <= 2.5))
    ).astype(np.float32)

    # Control surfaces where ink MUST NOT bleed: Wrap A verso (r = 46.0), Wrap B touching verso (r = 39.0), Wrap B recto (r = 34.0).
    yg_a_verso = y_c - np.sqrt(np.maximum(46.0**2 - (x_c - xg) ** 2, 1.0))
    yg_b_verso = y_c - np.sqrt(np.maximum(39.0**2 - (x_c - xg) ** 2, 1.0))
    yg_b_recto = y_c - np.sqrt(np.maximum(34.0**2 - (x_c - xg) ** 2, 1.0))
    pts_a_verso = np.stack([zg.ravel(), yg_a_verso.ravel(), xg.ravel()], axis=-1).astype(np.float32)
    pts_b_verso = np.stack([zg.ravel(), yg_b_verso.ravel(), xg.ravel()], axis=-1).astype(np.float32)
    pts_b_recto = np.stack([zg.ravel(), yg_b_recto.ravel(), xg.ravel()], axis=-1).astype(np.float32)

    surfaces = {
        "pts_a_recto": pts_a_recto,
        "nrm_a_recto": nrm_a_recto,
        "labels_a": labels_a,
        "pts_a_verso": pts_a_verso,
        "pts_b_verso": pts_b_verso,
        "pts_b_recto": pts_b_recto,
    }
    return ct_u8, umb, surfaces


def _center_contrast_25d_reader(x_b1dhw: torch.Tensor) -> torch.Tensor:
    """Deterministic 17-slice 2.5D reader stub scoring normalized recto ink peak above papyrus plateau."""
    # Across windows (5, 22), (7, 24), (9, 26), slab center k=15..16 maps to local indices 4..12.
    center_2d = x_b1dhw[:, :, 4:13].amax(dim=2)
    q98 = torch.quantile(center_2d.flatten(start_dim=2), 0.98, dim=2)[:, :, None, None]
    q50 = center_2d.flatten(start_dim=2).median(dim=2).values[:, :, None, None]
    has_ink_contrast = (q98 - q50) > 0.25
    thresh = torch.where(has_ink_contrast, q50 + 0.25, q50 + 1.5)
    return (center_2d - thresh) * 20.0


def test_umbilicus_radial_orientation_and_orthonormal_frame(tmp_path: Path) -> None:
    vc3d_json = tmp_path / "umbilicus_vc3d.json"
    vc3d_json.write_text(
        json.dumps(
            {
                "metadata": {"coordinate_scale": 1.0},
                "control_points": [
                    {"x": 4000.0, "y": 4200.0, "z": 0.0, "inside": True},
                    {"x": 4020.0, "y": 4180.0, "z": 1000.0, "inside": True},
                    {"x": 4050.0, "y": 4150.0, "z": 2000.0, "inside": True},
                ],
            }
        ),
        encoding="utf-8",
    )
    txt_path = tmp_path / "umbilicus.txt"
    txt_path.write_text("4000.0 4200.0 0.0\n4050.0 4150.0 2000.0\n", encoding="utf-8")

    umb = UmbilicusCurve.load(vc3d_json)
    umb_txt = UmbilicusCurve.load(txt_path)
    yc, xc = umb.center_yx(500.0)
    assert math.isclose(float(yc), 4190.0, abs_tol=1e-4)
    assert math.isclose(float(xc), 4010.0, abs_tol=1e-4)
    assert umb_txt.z_l0.size == 2

    # Sample points across all 4 quadrants around the umbilicus with randomly inverted raw normals.
    rng = np.random.default_rng(2026)
    angles = np.linspace(0.0, 2.0 * math.pi, 64, endpoint=False)
    zs = np.linspace(100.0, 1900.0, 64)
    yc_arr, xc_arr = umb.center_yx(zs)
    radii = 350.0 + 50.0 * np.sin(3.0 * angles)
    ys = yc_arr + radii * np.sin(angles)
    xs = xc_arr + radii * np.cos(angles)
    pts_zyx = np.stack([zs, ys, xs], axis=-1)

    r_hat = umb.inward_radial_zyx(pts_zyx)
    random_signs = rng.choice([-1.0, 1.0], size=(64, 1))
    # Perturb radial vector slightly and flip signs randomly to simulate unsigned structure-tensor normals.
    raw_normals = random_signs * (r_hat + 0.15 * rng.normal(size=r_hat.shape))

    u_circ, v_axial, d_normal = umb.orient_recto_normals_and_frame(pts_zyx, raw_normals)
    dots_inward = np.sum(d_normal * r_hat, axis=-1)
    assert np.all(dots_inward > 0.0), f"Expected 100% dot(n, r_hat) > 0, min={dots_inward.min()}"

    # Verify right-handed orthonormality of (u_circ, v_axial, d_normal).
    assert np.allclose(np.linalg.norm(u_circ, axis=-1), 1.0, atol=1e-5)
    assert np.allclose(np.linalg.norm(v_axial, axis=-1), 1.0, atol=1e-5)
    assert np.allclose(np.linalg.norm(d_normal, axis=-1), 1.0, atol=1e-5)
    assert np.allclose(np.sum(u_circ * v_axial, axis=-1), 0.0, atol=1e-5)
    assert np.allclose(np.sum(v_axial * d_normal, axis=-1), 0.0, atol=1e-5)
    assert np.allclose(np.sum(u_circ * d_normal, axis=-1), 0.0, atol=1e-5)
    frames = np.stack([u_circ, v_axial, d_normal], axis=-1)
    dets = np.linalg.det(frames)
    assert np.allclose(dets, 1.0, atol=1e-4)


def test_crop_budget_enforcement_2p5mm() -> None:
    ext_9um = validate_bridge_crop_shape((256, 256, 256), 9.366)
    assert all(e <= 2500.0 for e in ext_9um)
    ext_8p64um = validate_bridge_crop_shape((288, 288, 288), 8.640)
    assert all(e <= 2500.0 for e in ext_8p64um)

    with pytest.raises(ValueError, match="2500"):
        validate_bridge_crop_shape((268, 256, 256), 9.366)
    with pytest.raises(ValueError, match="2500"):
        validate_bridge_crop_shape((256, 290, 256), 8.640)

    umb = UmbilicusCurve.from_constant_yx(300.0, 300.0)
    oversized = np.ones((270, 32, 32), dtype=np.uint8)
    with pytest.raises(ValueError, match="2500"):
        infer_crop_bridge_3d(
            oversized,
            crop_origin_zyx=(0, 0, 0),
            voxel_um=9.366,
            umbilicus=umb,
            reader_models=[_center_contrast_25d_reader],
        )


def test_normal_nms_1p5vx_zero_bleed_on_touching_double_sheets() -> None:
    ct_u8, umb, surf = _make_touching_double_sheet_crop()

    res = infer_crop_bridge_3d(
        ct_u8,
        crop_origin_zyx=(0, 0, 0),
        voxel_um=9.366,
        umbilicus=umb,
        reader_models=[_center_contrast_25d_reader],
        normal_nms_radius_vox=1.5,
    )
    assert res.num_charts >= 2, "Expected Wrap A and Wrap B to separate into distinct single-sheet charts"

    def _sample_prob(pts_n3: np.ndarray) -> np.ndarray:
        q = np.vstack([pts_n3[:, 0], pts_n3[:, 1], pts_n3[:, 2]])
        return ndimage.map_coordinates(res.prob_dhw, q, order=1, mode="constant", cval=0.0).astype(np.float32)

    pos_mask = surf["labels_a"] > 0.5
    neg_mask = ~pos_mask
    probs_a_recto = _sample_prob(surf["pts_a_recto"])
    probs_a_verso = _sample_prob(surf["pts_a_verso"])
    probs_b_verso = _sample_prob(surf["pts_b_verso"])
    probs_b_recto = _sample_prob(surf["pts_b_recto"])

    assert float(probs_a_recto[pos_mask].mean()) > 0.50
    assert float(probs_a_recto[neg_mask].mean()) < 0.05
    assert float(probs_a_recto[pos_mask].mean()) > float(probs_a_recto[neg_mask].mean()) + 0.45

    # Zero-bleed proof on Wrap A's verso face, Wrap B's adjacent touching verso face (2.0 vx away), and Wrap B's recto.
    assert float((probs_a_verso >= 0.5).mean()) == 0.0
    assert float(probs_a_verso.max()) < 0.01
    assert float((probs_b_verso >= 0.5).mean()) == 0.0
    assert float(probs_b_verso.max()) < 0.06
    assert float((probs_b_recto >= 0.5).mean()) == 0.0
    assert float(probs_b_recto.max()) < 1e-4

    slab_metrics = evaluate_surface_slab_auc_and_bleed(
        surf["pts_a_recto"],
        surf["nrm_a_recto"],
        surf["labels_a"],
        _sample_prob,
        voxel_um=9.366,
    )
    assert slab_metrics["point_auc"] is not None and slab_metrics["point_auc"] > 0.98
    assert slab_metrics["band_max_auc"] is not None and slab_metrics["band_max_auc"] > 0.98
    assert slab_metrics["off_recto_bleed_fraction"] == 0.0
    assert slab_metrics["passes_bleed_target"] is True


def test_local_3d_stem_2d_unet_508_keys_and_fusion() -> None:
    full_reader = Local3DStem2DUNet()
    assert len(full_reader.state_dict()) == 508

    with pytest.raises(ValueError, match="Excluded"):
        load_whitelisted_25d_reader("legibility-proxy-v5")
    with pytest.raises(ValueError, match="Excluded"):
        load_whitelisted_25d_reader("pherc0306b-ink-ahn")

    # Verify fused 2.5D + StosNet 3D execution path on a small valid crop.
    ct_u8, umb, _ = _make_touching_double_sheet_crop()
    tiny_stos = StosNet(
        stos_config(
            widths=(4, 8, 8, 16, 16, 16),
            blocks=(1, 1, 1, 1, 1, 1),
            field_width=8,
            field_stride=4,
            view_side=32,
        )
    ).eval()
    fused = infer_crop_bridge_3d(
        ct_u8[:, :24, 12:36],
        crop_origin_zyx=(0, 0, 12),
        voxel_um=9.366,
        umbilicus=umb,
        reader_models=[_center_contrast_25d_reader],
        stos_models=[tiny_stos],
        weight_25d=0.65,
        weight_3d=0.35,
    )
    assert fused.prob_dhw.shape == (24, 24, 24)
    assert np.isfinite(fused.prob_dhw).all()
    assert float(fused.prob_dhw.min()) >= 0.0 and float(fused.prob_dhw.max()) <= 1.0


def test_reserved_zone_guard_all_13_gp2027_volumes_and_manifest_export(tmp_path: Path) -> None:
    assert len(GP2027_RESERVED_VOLUME_SPECS) == 13

    for sid, spec in GP2027_RESERVED_VOLUME_SPECS.items():
        z_cut = spec.reserved_z_start_l0
        assert z_cut == (2 * spec.z_total_l0) // 3

        # Top-1/3 overlap by even 1 slice must raise ValueError.
        with pytest.raises(ValueError, match="Reserved-zone violation"):
            validate_training_region_non_reserved(
                {
                    "scroll_id": sid,
                    "volume_id": spec.volume_id,
                    "voxel_size_um": spec.voxel_size_um,
                    "z_min_l0": float(z_cut - 10),
                    "z_max_l0": float(z_cut + 1),
                }
            )
        # Matching by volume_id alone must also block top-1/3 overlap.
        with pytest.raises(ValueError, match="Reserved-zone violation"):
            validate_training_region_non_reserved(
                {
                    "scroll_id": "unknown_alias",
                    "volume_id": spec.volume_id,
                    "voxel_size_um": spec.voxel_size_um,
                    "z_min_l0": float(z_cut),
                    "z_max_l0": float(z_cut + 50),
                }
            )
        # Lower-2/3 interval [0, z_cut) is allowed when allow_gp2027_lower_two_thirds=True.
        ok = validate_training_region_non_reserved(
            {
                "scroll_id": sid,
                "volume_id": spec.volume_id,
                "voxel_size_um": spec.voxel_size_um,
                "z_min_l0": 0.0,
                "z_max_l0": float(z_cut),
            },
            allow_gp2027_lower_two_thirds=True,
        )
        assert ok["reserved_zone_audit"]["reserved_overlap_voxels"] == 0.0

    # Cross-resolution 2.403 um fine scan 20260319130212 check (maps to z_fix < 12651 on its coarse GP-2027 volume).
    fine_scroll_id = next(s.scroll_id for s in GP2027_RESERVED_VOLUME_SPECS.values() if s.volume_id == "20250820131727")
    ok_fine = validate_training_region_non_reserved(
        {
            "scroll_id": fine_scroll_id,
            "volume_id": "20260319130212",
            "voxel_size_um": 2.403,
            "z_min_l0": 0.0,
            "z_max_l0": 15000.0,
        }
    )
    assert ok_fine["reserved_zone_audit"]["mapped_coarse_z_range_l0"][1] < 12651.0

    with pytest.raises(ValueError, match="Reserved-zone violation"):
        validate_training_region_non_reserved(
            {
                "scroll_id": fine_scroll_id,
                "volume_id": "20260319130212",
                "voxel_size_um": 2.403,
                "z_min_l0": 16000.0,
                "z_max_l0": 20000.0,
            }
        )

    # PHerc0841 unseen benchmark and PHerc1667 z_L0 > 24000 holdouts must also be blocked.
    with pytest.raises(ValueError, match="PHerc0841"):
        validate_training_region_non_reserved(
            {"scroll_id": "PHerc0841", "volume_id": "20250821151531", "voxel_size_um": 9.366, "z_min_l0": 0.0, "z_max_l0": 100.0}
        )
    with pytest.raises(ValueError, match="24000"):
        validate_training_region_non_reserved(
            {"scroll_id": "PHerc1667", "volume_id": "20251217075048", "voxel_size_um": 2.399, "z_min_l0": 0.0, "z_max_l0": 24500.0}
        )

    manifest_file = tmp_path / "training_regions_manifest.json"
    manifest = export_training_regions_manifest(
        default_stos9um_training_regions(),
        manifest_file,
    )
    assert manifest_file.is_file()
    loaded = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert loaded["verified_zero_reserved_overlap"] is True
    assert loaded["gp2027_reserved_volume_count"] == 13
    assert loaded["num_training_regions"] == len(manifest["training_regions"])


def test_pherc0841_and_pherc1447_eval_hook_and_local_tifxyz_loader(tmp_path: Path) -> None:
    ct_u8, umb, _ = _make_touching_double_sheet_crop()
    seg_dir = tmp_path / "mock_seg_w00"
    seg_dir.mkdir(parents=True)

    # Build a stored .tifxyz grid lying right on Wrap A's recto shell (r = 41.0 around y_c=64, x_c=24).
    hg, wg = 17, 25
    zs = np.linspace(4.0, 20.0, hg, dtype=np.float32)
    xs = np.linspace(12.0, 36.0, wg, dtype=np.float32)
    zg, xg = np.meshgrid(zs, xs, indexing="ij")
    yg = 64.0 - np.sqrt(np.maximum(41.0**2 - (24.0 - xg) ** 2, 1.0))

    tifffile.imwrite(str(seg_dir / "x.tif"), xg)
    tifffile.imwrite(str(seg_dir / "y.tif"), yg)
    tifffile.imwrite(str(seg_dir / "z.tif"), zg)
    (seg_dir / "meta.json").write_text(json.dumps({"scale": [1.0, 1.0]}), encoding="utf-8")

    lbl_hw = (
        (zg >= 5.0)
        & (zg <= 19.0)
        & ((np.abs(xg - 18.0) <= 2.5) | (np.abs(xg - 30.0) <= 2.5))
    ).astype(np.uint8) * 255
    PIL.Image.fromarray(lbl_hw, mode="L").save(seg_dir / "inklabels.png")

    seg_dict = load_local_tifxyz_eval_segment(seg_dir, umbilicus=umb, stride=1)
    assert seg_dict["points_zyx"].shape[0] > 50

    report = evaluate_bridge_on_pherc0841_and_pherc1447(
        pherc0841_segments=[seg_dict],
        pherc1447_segments=[seg_dict],
        pherc0841_umbilicus=umb,
        pherc1447_umbilicus=umb,
        pherc0841_volume=ct_u8,
        pherc1447_volume=ct_u8,
        reader_models=[_center_contrast_25d_reader],
        crop_side=48,
    )
    for scroll_key in ("PHerc0841", "PHerc1447"):
        s_rep = report["scrolls"][scroll_key]
        assert s_rep["band_max_auc"] is not None and s_rep["band_max_auc"] > 0.90
        assert s_rep["off_recto_bleed_fraction"] == 0.0
        assert s_rep["passes_bleed_target"] is True


def test_nested_strides_loader_small_chart_instancenorm_poisson_and_sparse_tiling(tmp_path: Path) -> None:
    # 1. Nested 2D strides [[1, 1], [2, 2], ...] checkpoint format matching real Reader-v4/v3 weights.
    tiny_cfg = {
        "patch_size": [17, 384, 384],
        "model_config": {
            "stem_channels": 4,
            "features_per_stage": [8, 16, 16, 16, 16, 16],
            "n_blocks_per_stage": [1, 1, 1, 1, 1, 1],
            "strides": [[1, 1], [2, 2], [2, 2], [2, 2], [2, 2], [2, 2]],
        },
    }
    ref_net = Local3DStem2DUNet(
        input_depth=17,
        stem_channels=4,
        features_per_stage=(8, 16, 16, 16, 16, 16),
        n_blocks_per_stage=(1, 1, 1, 1, 1, 1),
        strides=(1, 2, 2, 2, 2, 2),
    ).eval()
    ckpt_p = tmp_path / "reader_nested_strides.pth"
    torch.save({"model": {f"module.{k}": v for k, v in ref_net.state_dict().items()}, "config": tiny_cfg}, ckpt_p)

    loaded, meta = load_whitelisted_25d_reader(str(ckpt_p), device="cpu")
    assert meta["input_depth"] == 17
    assert loaded.total_stride == 32

    # 2. Small 20x20 chart must pad to >= 64x64 so 32x bottleneck stays >= 2x2 for InstanceNorm2d.
    small_slab = np.random.default_rng(7).uniform(0.1, 0.9, size=(32, 20, 20)).astype(np.float32)
    small_valid = np.ones((20, 20), dtype=bool)
    logits_small = predict_25d_reader_logits_on_slab32(
        small_slab,
        small_valid,
        [loaded],
        tta_flips=True,
        device="cpu",
    )
    assert logits_small.shape == (20, 20)
    assert np.isfinite(logits_small).all()

    # 3. Exact 3D DCT-II Poisson foliation solver recovers planar/cylindrical potential gradients.
    d, h, w = 16, 16, 16
    n_const = np.zeros((d, h, w, 3), dtype=np.float32)
    n_const[..., 1] = 0.6
    n_const[..., 2] = 0.8
    phi = solve_poisson_foliation_3d(n_const, grid_stride=2.0)
    gz, gy, gx = np.gradient(phi, 2.0)
    assert float(np.abs(gy[2:-2, 2:-2, 2:-2] - 0.6).max()) < 0.05
    assert float(np.abs(gx[2:-2, 2:-2, 2:-2] - 0.8).max()) < 0.05

    # 4. Poisson foliation bridge end-to-end on a 24x48x48 double-wrap crop + off-center umbilicus estimation.
    ct_u8, umb, surf = _make_touching_double_sheet_crop()
    res_p = infer_crop_bridge_3d(
        ct_u8,
        crop_origin_zyx=(0, 0, 0),
        voxel_um=9.366,
        umbilicus=umb,
        reader_models=[_center_contrast_25d_reader],
        sheet_extractor="poisson_foliation",
        foliation_step_vox=2.0,
        device="cpu",
    )
    assert res_p.prob_dhw.shape == ct_u8.shape
    assert np.isfinite(res_p.prob_dhw).all()
    assert res_p.num_charts >= 4

    # 5. Off-center foreground scroll cylinder must recover true centroid (y=18, x=36), not (24, 24).
    cyl = np.zeros((16, 48, 48), dtype=np.uint8)
    yy_c, xx_c = np.meshgrid(np.arange(48), np.arange(48), indexing="ij")
    cyl[:, ((yy_c - 18) ** 2 + (xx_c - 36) ** 2) <= 10**2] = 180
    est_umb = UmbilicusCurve.estimate_from_volume_l3(cyl)
    ey, ex = est_umb.center_yx(8.0)
    assert abs(float(ey) - 18.0) <= 1.5
    assert abs(float(ex) - 36.0) <= 1.5

    # 6. Sparse active-cube score_3d_points_with_bridge must score points without allocating a dense bbox.
    q_pts = surf["pts_a_recto"][:24]
    scores = score_3d_points_with_bridge(
        q_pts,
        volume_source=ct_u8,
        umbilicus=umb,
        voxel_um=9.366,
        crop_side=24,
        reader_models=[_center_contrast_25d_reader],
        device="cpu",
    )
    assert scores.shape == (24,)
    assert np.isfinite(scores).all()


def test_cli_dry_run_mock_smoke_and_hygiene_audit() -> None:
    runner = REPO_ROOT / "colab_jobs" / "run_p3_crop_recto_25d_bridge.py"
    for flag, expected_status in (("--dry-run", "dry_run_ok"), ("--mock-smoke", "mock_smoke_ok")):
        proc = subprocess.run(
            [sys.executable, str(runner), flag],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert proc.returncode == 0, f"{flag} failed (rc={proc.returncode}): {proc.stderr}"
        payload = json.loads(proc.stdout)
        assert payload["status"] == expected_status
        assert payload["pr2912_compliant"] is True

    if os.name == "nt":
        assert not Path("C:/content").exists()

    # Audit owned files for 7-bit ASCII, SPDX header, AST/symtable validity, 0 bang-comments, and 0 forbidden tokens.
    owned_files = (
        REPO_ROOT / "README.md",
        REPO_ROOT / "src" / "recto_stos" / "crop_recto_bridge.py",
        REPO_ROOT / "colab_jobs" / "run_p3_crop_recto_25d_bridge.py",
        REPO_ROOT / "tests" / "test_crop_recto_bridge.py",
    )
    unread_gp_codes = (
        "0257",
        "1218",
        "0191",
        "0358",
        "0800",
        "0813",
        "0268",
        "1545",
        "0175A",
        "0175B",
        "0483A",
        "0483B",
        "0490A",
        "0490B",
    )
    forbidden_tokens = [
        *(f"PHerc{c}" for c in unread_gp_codes),
        "/" + "dev" + "/" + "shm",
        "Shared" + "Memory",
        "recto" + "-field-" + "snap",
        "first_letters" + "_conf" + "idential",
        "run_p3" + "_stage3" + "_hx_m7_fl_sweep",
        "run_p3_conf" + "idential" + "_3d_deepdive",
    ]

    for fpath in owned_files:
        text = fpath.read_text(encoding="utf-8")
        assert text.isascii(), f"Non-ASCII character in {fpath}"
        low = text.lower()
        for tok in forbidden_tokens:
            assert tok.lower() not in low, f"Forbidden token {tok!r} leaked in {fpath}"
        if fpath.suffix == ".py":
            lines = text.splitlines()
            assert lines and lines[0] == "# SPDX-License-Identifier: MIT", f"Missing SPDX line 1 in {fpath}"
            ast.parse(text, filename=str(fpath))
            symtable.symtable(text, str(fpath), "exec")
            with fpath.open("rb") as fh:
                for tok_info in tokenize.tokenize(fh.readline):
                    if tok_info.type == tokenize.COMMENT:
                        assert "!" not in tok_info.string, (
                            f"Exclamation mark in comment at {fpath}:{tok_info.start[0]}"
                        )
