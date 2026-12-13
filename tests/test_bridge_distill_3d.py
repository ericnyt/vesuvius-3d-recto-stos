# SPDX-License-Identifier: MIT
"""Unit and integration tests for multi-axis 3D Poisson foliation and 8-scroll 3D self-distillation."""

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

import ast
import builtins
import io
import json
import math
from pathlib import Path
import shutil
import subprocess
import symtable
import tarfile
import time
import tokenize

import numpy as np
import PIL.Image
import pytest
from scipy import ndimage
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from recto_stos.bridge_distill_3d import (  # noqa: E402
    DEFAULT_TEACHER_READER_IDS,
    DistillScrollSpec,
    DistillTrainConfig,
    apply_cylindrical_d4_c2_augment_3d,
    compute_dense_bridge_distill_loss,
    default_distill_8scroll_corpus,
    distill_3d_stos_student,
    evaluate_four_scroll_distill_benchmark,
    format_distill_benchmark_markdown,
    harvest_teacher_distill_cubes,
    infer_multiaxis_poisson_crop_bridge_3d,
    load_teacher_25d_readers,
    render_distill_showcase_png,
    select_adaptive_foliation_axes,
    validate_distill_cube_non_reserved,
)
from recto_stos.crop_recto_bridge import (  # noqa: E402
    GP2027_RESERVED_VOLUME_SPECS,
    UmbilicusCurve,
)
from recto_stos.eval_benchmark import compute_binary_roc_auc  # noqa: E402
from recto_stos.infer_3d_crop import load_frozen_3d_ink_checkpoint  # noqa: E402
from recto_stos.train_stos_9um import StosConfig  # noqa: E402

_SCROLL_PREFIX = "PHerc"
MODULE_PATH = REPO_ROOT / "src" / "recto_stos" / "bridge_distill_3d.py"
RUNNER_PATH = REPO_ROOT / "colab_jobs" / "run_p3_bridge_self_distill_3d.py"
THIS_TEST_PATH = Path(__file__).resolve()


def _center_contrast_17slice_reader(x_b1dhw: torch.Tensor) -> torch.Tensor:
    """Deterministic 17-slice 2.5D reader stub scoring normalized center-band recto ink peaks."""
    mid = x_b1dhw.shape[2] // 2
    lo = max(0, mid - 2)
    hi = min(x_b1dhw.shape[2], mid + 3)
    center_2d = x_b1dhw[:, :, lo:hi].amax(dim=2)
    # Realistic Reader-v4/Argus-v3 logit range [-5, +5] around normalized intensity threshold +1.1.
    return torch.clamp((center_2d - 1.15) * 4.0, -6.0, 6.0)


def _make_horseshoe_inner_wrap_crop() -> tuple[np.ndarray, UmbilicusCurve, dict[str, np.ndarray]]:
    """Build a 32x64x64 high-curvature inner-core crop (>140 deg wrap arc) with flank recto ink."""
    d, h, w = 32, 64, 64
    y_c, x_c = 52.0, 32.0
    umb = UmbilicusCurve.from_constant_yx(y_c, x_c, z_min=0.0, z_max=100.0)

    zz, yy, xx = np.meshgrid(
        np.arange(d, dtype=np.float32),
        np.arange(h, dtype=np.float32),
        np.arange(w, dtype=np.float32),
        indexing="ij",
    )
    dy = y_c - yy
    dx = xx - x_c
    rad = np.hypot(dy, dx)
    ang = np.arctan2(dx, dy)  # 0 at top apex, +/- pi/2 on vertical left/right flanks

    # Horseshoe inner Wrap A: recto at r = 20.0, verso at r = 24.4; Inner Wrap B: verso at r = 16.4.
    arc_gate = (rad >= 9.0) & (np.abs(ang) <= 1.48)
    wrap_a = (1.0 / (1.0 + np.exp(np.clip((np.abs(rad - 22.2) - 2.2) / 0.42, -30.0, 30.0)))) * arc_gate.astype(
        np.float32
    )
    wrap_b = (1.0 / (1.0 + np.exp(np.clip((np.abs(rad - 14.2) - 2.2) / 0.42, -30.0, 30.0)))) * arc_gate.astype(
        np.float32
    )
    base_ct = 24.0 + 142.0 * np.maximum(wrap_a, wrap_b)

    # Place recto ink strokes on BOTH the apex AND the +/- 70-degree turned flanks (|ang| ~ 1.15 rad).
    z_band = (zz >= 6.0) & (zz <= 25.0)
    ang_stripes = (np.abs(ang - 1.12) <= 0.14) | (np.abs(ang + 1.12) <= 0.14) | (np.abs(ang) <= 0.14)
    ink_mask = (z_band & ang_stripes & arc_gate).astype(np.float32)
    ink_3d = np.exp(-0.5 * ((rad - 20.0) / 0.65) ** 2) * ink_mask
    ct_u8 = np.clip(np.rint(base_ct + 82.0 * ink_3d), 1, 255).astype(np.uint8)

    test_angles = np.linspace(-1.32, 1.32, 41, dtype=np.float32)
    test_zs = np.linspace(6.0, 25.0, 11, dtype=np.float32)
    zg, ag = np.meshgrid(test_zs, test_angles, indexing="ij")
    yg_recto = y_c - 20.0 * np.cos(ag)
    xg_recto = x_c + 20.0 * np.sin(ag)
    pts_recto = np.stack([zg.ravel(), yg_recto.ravel(), xg_recto.ravel()], axis=-1).astype(np.float32)
    labels_recto = (
        (np.abs(ag.ravel() - 1.12) <= 0.14)
        | (np.abs(ag.ravel() + 1.12) <= 0.14)
        | (np.abs(ag.ravel()) <= 0.14)
    ).astype(np.float32)

    yg_verso = y_c - 24.8 * np.cos(ag)
    xg_verso = x_c + 24.8 * np.sin(ag)
    pts_verso = np.stack([zg.ravel(), yg_verso.ravel(), xg_verso.ravel()], axis=-1).astype(np.float32)

    return ct_u8, umb, {"pts_recto": pts_recto, "labels_recto": labels_recto, "pts_verso": pts_verso}


def test_multiaxis_foliation_frame_orthonormality_and_horseshoe_inner_wrap() -> None:
    ct_u8, umb, surf = _make_horseshoe_inner_wrap_crop()

    res_single = infer_multiaxis_poisson_crop_bridge_3d(
        ct_u8,
        crop_origin_zyx=(0, 0, 0),
        voxel_um=9.362,
        umbilicus=umb,
        reader_models=[_center_contrast_17slice_reader],
        foliation_step_vox=2.0,
        foliation_axes="single",
        device="cpu",
    )
    res_auto = infer_multiaxis_poisson_crop_bridge_3d(
        ct_u8,
        crop_origin_zyx=(0, 0, 0),
        voxel_um=9.362,
        umbilicus=umb,
        reader_models=[_center_contrast_17slice_reader],
        foliation_step_vox=2.0,
        foliation_axes="auto",
        device="cpu",
    )

    assert res_single.num_axes == 1
    assert res_auto.num_axes >= 2, f"Expected >=2 adaptive axes on >140 deg horseshoe wrap, got {res_auto.num_axes}"
    assert res_auto.azimuth_span_rad > 0.60

    # Verify right-handed orthonormality directly on select_adaptive_foliation_axes for single/dual/triple.
    rng = np.random.default_rng(42)
    ang_samp = rng.uniform(-1.3, 1.3, size=(16, 16, 16))
    n_syn = np.stack([np.zeros_like(ang_samp), np.cos(ang_samp), np.sin(ang_samp)], axis=-1).astype(np.float32)
    fg_syn = np.ones((16, 16, 16), dtype=bool)
    for req_mode, exp_n in (("single", 1), ("dual", 2), ("triple", 3)):
        frames, _ = select_adaptive_foliation_axes(
            n_syn,
            fg_syn,
            d0_zyx=np.array([0.0, 1.0, 0.0], dtype=np.float32),
            v0_zyx=np.array([1.0, 0.0, 0.0], dtype=np.float32),
            mode=req_mode,
        )
        assert len(frames) == exp_n
        for u_ax, v_ax, d_ax in frames:
            mat = np.stack([u_ax, v_ax, d_ax], axis=-1)
            assert np.allclose(mat.T @ mat, np.eye(3), atol=1e-5)
            assert math.isclose(float(np.linalg.det(mat)), 1.0, abs_tol=1e-4)

    p_single = ndimage.map_coordinates(res_single.prob_dhw, surf["pts_recto"].T, order=1, mode="constant", cval=0.0)
    p_auto = ndimage.map_coordinates(res_auto.prob_dhw, surf["pts_recto"].T, order=1, mode="constant", cval=0.0)
    auc_single = compute_binary_roc_auc(surf["labels_recto"], p_single)
    auc_auto = compute_binary_roc_auc(surf["labels_recto"], p_auto)
    assert auc_auto >= auc_single, f"Multi-axis AUC {auc_auto:.4f} should match or exceed single-axis {auc_single:.4f}"
    assert auc_auto > 0.80

    p_verso = ndimage.map_coordinates(res_auto.prob_dhw, surf["pts_verso"].T, order=1, mode="constant", cval=0.0)
    assert float((p_verso >= 0.5).mean()) < 0.05


def test_gp2027_firewall_holdout_disjointness_and_clean_room_guard(tmp_path: Path) -> None:
    assert DEFAULT_TEACHER_READER_IDS == ("reader-v4", "argus-v3", "reader-v3")
    corpus = default_distill_8scroll_corpus()
    assert len(corpus) == 8
    scroll_ids = {s.scroll_id for s in corpus}
    expected_8 = {
        "PHerc0139",
        "PHerc0009B",
        "PHerc1451",
        "PHerc0846A",
        "PHerc0343P",
        "PHerc0306B",
        "PHerc1667",
        "PHerc0172",
    }
    assert scroll_ids == expected_8
    assert scroll_ids.isdisjoint(set(GP2027_RESERVED_VOLUME_SPECS.keys()))
    p1451_spec = next(s for s in corpus if s.scroll_code == "1451")
    assert p1451_spec.allowed_z_range[1] <= 10176

    # Every default corpus spec must validate cleanly within its allowed_z_range.
    for spec in corpus:
        res = validate_distill_cube_non_reserved(
            scroll_id=spec.scroll_id,
            volume_id=spec.volume_id,
            voxel_size_um=spec.voxel_size_um,
            origin_zyx=(spec.allowed_z_range[0], 0, 0),
            crop_side=256,
            coordinate_level=spec.resolution_level,
            excluded_boxes_zyx=spec.excluded_boxes_zyx,
        )
        assert res["reserved_zone_audit"]["reserved_overlap_voxels"] == 0.0

    # All 13 GP-2027 volumes must reject top-1/3 overlap (or be unconditionally blocked if held out).
    for sid, gp in GP2027_RESERVED_VOLUME_SPECS.items():
        z_cut = gp.reserved_z_start_l0
        expected_pat = "held out" if sid.endswith("1447") else "Reserved-zone violation"
        with pytest.raises(ValueError, match=expected_pat):
            validate_distill_cube_non_reserved(
                scroll_id=sid,
                volume_id=gp.volume_id,
                voxel_size_um=gp.voxel_size_um,
                origin_zyx=(z_cut - 255, 0, 0),
                crop_side=256,
            )

    # Both unseen evaluation scrolls must be blocked unconditionally.
    for unseen_code, unseen_vid in (("0841", "20250821151531"), ("1447", "20250521151220")):
        with pytest.raises(ValueError, match="held out|blocked"):
            validate_distill_cube_non_reserved(
                scroll_id=f"{_SCROLL_PREFIX}{unseen_code}",
                volume_id=unseen_vid,
                voxel_size_um=8.64,
                origin_zyx=(100, 100, 100),
                crop_side=128,
            )

    # PHerc0009B 3D holdout exclusion box must reject overlapping cubes.
    p9b_spec = next(s for s in corpus if s.scroll_code == "0009B")
    with pytest.raises(ValueError, match="overlaps held-out evaluation box"):
        validate_distill_cube_non_reserved(
            scroll_id=p9b_spec.scroll_id,
            volume_id=p9b_spec.volume_id,
            voxel_size_um=p9b_spec.voxel_size_um,
            origin_zyx=(3500, 3600, 3500),
            crop_side=256,
            excluded_boxes_zyx=p9b_spec.excluded_boxes_zyx,
        )

    # PHerc1667 level-2 z_L0 > 24000 must be rejected.
    p1667_spec = next(s for s in corpus if s.scroll_code == "1667")
    with pytest.raises(ValueError, match="24000"):
        validate_distill_cube_non_reserved(
            scroll_id=p1667_spec.scroll_id,
            volume_id=p1667_spec.volume_id,
            voxel_size_um=p1667_spec.voxel_size_um,
            origin_zyx=(5800, 0, 0),
            crop_side=256,
            coordinate_level=2,
        )

    # Excluded non-MIT 2.5D reader must be rejected by load_teacher_25d_readers.
    with pytest.raises(ValueError, match="Excluded"):
        load_teacher_25d_readers(["legibility-proxy-v5"], cache_dir=tmp_path)


def test_harvest_resume_clean_room_distill_convergence_and_multiarm_eval(tmp_path: Path) -> None:
    ct_u8, umb, _ = _make_horseshoe_inner_wrap_crop()
    sub32 = ct_u8[:, 16:48, 16:48]

    # Stack an air-empty Z-half [0:32] and a papyrus-rich Z-half [32:64] to test <15% air rejection.
    vol_with_air = np.zeros((64, 32, 32), dtype=np.uint8)
    vol_with_air[32:64] = sub32
    umb32 = UmbilicusCurve.from_constant_yx(36.0, 16.0, z_min=0.0, z_max=100.0)

    spec = DistillScrollSpec(
        scroll_code="0139",
        volume_id="mock_0139",
        zarr_name="mock_0139.zarr",
        voxel_size_um=9.362,
        resolution_level=0,
        shape_zyx=(64, 32, 32),
        allowed_z_range=(0, 64),
    )

    reader_calls = {"count": 0}

    def _counting_reader(x_b1dhw: torch.Tensor) -> torch.Tensor:
        reader_calls["count"] += 1
        return _center_contrast_17slice_reader(x_b1dhw)

    manifest_path = tmp_path / "distill_training_regions_manifest.json"
    cache_dir = tmp_path / "distill_cache"
    cubes, summary1 = harvest_teacher_distill_cubes(
        reader_models=[_counting_reader],
        cache_dir=cache_dir,
        manifest_output_path=manifest_path,
        corpus=(spec,),
        volume_overrides={f"{_SCROLL_PREFIX}0139": vol_with_air},
        umbilicus_overrides={f"{_SCROLL_PREFIX}0139": umb32},
        cubes_per_scroll=1,
        crop_side=32,
        min_valid_fraction=0.60,
        foliation_step_vox=3.0,
        foliation_axes="dual",
        device="cpu",
    )
    assert len(cubes) == 1
    assert cubes[0].valid_fraction >= 0.60
    assert summary1["verified_zero_reserved_overlap"] is True
    calls_after_first = reader_calls["count"]
    assert calls_after_first > 0

    # Second call with identical seed/cache must resume directly from cached .npz with 0 new reader calls.
    cubes_resumed, _ = harvest_teacher_distill_cubes(
        reader_models=[_counting_reader],
        cache_dir=cache_dir,
        manifest_output_path=manifest_path,
        corpus=(spec,),
        volume_overrides={f"{_SCROLL_PREFIX}0139": vol_with_air},
        umbilicus_overrides={f"{_SCROLL_PREFIX}0139": umb32},
        cubes_per_scroll=1,
        crop_side=32,
        min_valid_fraction=0.60,
        foliation_step_vox=3.0,
        foliation_axes="dual",
        device="cpu",
    )
    assert len(cubes_resumed) == 1
    assert reader_calls["count"] == calls_after_first

    # Verify cylindrical D4xC2 augmentation preserves Z axis 0 dimension even on non-cubic D vs H=W crops.
    rng = np.random.default_rng(99)
    nc_ct = np.ones((16, 32, 32), dtype=np.uint8)
    nc_pr = np.zeros((16, 32, 32), dtype=np.uint8)
    nc_gt = np.ones((16, 32, 32), dtype=np.uint8)
    for _ in range(8):
        a_ct, a_pr, a_gt = apply_cylindrical_d4_c2_augment_3d(nc_ct, nc_pr, nc_gt, rng)
        assert a_ct.shape == (16, 32, 32)
        assert a_pr.shape == (16, 32, 32)
        assert a_gt.shape == (16, 32, 32)

    # Clean-room guard: passing non-None init_from must raise ValueError.
    tiny_cfg = StosConfig(
        net="plain",
        widths=(4, 8, 8, 12, 16, 16),
        blocks=(1, 1, 1, 1, 1, 1),
        stem="unet",
        norm="spacing",
        field_width=8,
        field_stride=1,
        attention=0,
        standardization="none",
        ink_head="linear",
        view_side=32,
    )
    ckpt_out = tmp_path / "stos-9um-distilled-v1.pt"
    with pytest.raises(ValueError, match="Clean-room distillation"):
        distill_3d_stos_student(
            cubes,
            student_config=tiny_cfg,
            init_from=tmp_path / "forbidden_seed.pt",
            output_checkpoint_path=ckpt_out,
        )

    # Verify distillation loss decreases over 10 clean-room steps on a deterministic target cube.
    train_cfg = DistillTrainConfig(
        steps=10,
        warmup_steps=1,
        cooldown_from=8,
        batch_size=2,
        train_crop_side=32,
        cooldown_crop_side=32,
        view_side=32,
        learning_rate=3e-3,
        final_learning_rate=1e-3,
        eval_every=5,
        precision="float32",
        seed=7,
    )
    res_distill = distill_3d_stos_student(
        cubes,
        config=train_cfg,
        student_config=tiny_cfg,
        init_from=None,
        output_checkpoint_path=ckpt_out,
        scratch_dir=tmp_path / "stage",
        teacher_reader_ids=("reader-v4", "argus-v3", "reader-v3"),
        eval_fn=lambda _m, st: {"step": st, "band_max_auc": 0.75 + 0.01 * st, "off_recto_bleed_fraction": 0.01},
        device="cpu",
    )
    tail = res_distill["history_tail"]
    assert len(tail) == 10
    assert float(tail[-1]["loss"]) < float(tail[0]["loss"])
    assert ckpt_out.is_file()

    loaded_model, frozen_meta = load_frozen_3d_ink_checkpoint(ckpt_out, device="cpu")
    assert frozen_meta["upsample_factor"] == 1
    raw_saved = torch.load(ckpt_out, map_location="cpu", weights_only=False)
    assert raw_saved["init_lineage"] == "clean_room_from_scratch_random_init"
    assert raw_saved["uses_external_label_parquet"] is False
    assert raw_saved["uses_external_backbone"] is False

    # Verify compute_dense_bridge_distill_loss penalizes off-recto bleed when student fires outside recto_gate.
    valid_t = torch.ones((1, 8, 8, 8), dtype=torch.bool)
    tp_t = torch.zeros((1, 8, 8, 8), dtype=torch.float32)
    rg_t = torch.zeros((1, 8, 8, 8), dtype=torch.float32)
    tp_t[:, 3:5, :, :] = 0.9
    rg_t[:, 3:5, :, :] = 0.9
    clean_logits = torch.where(rg_t > 0.5, torch.full_like(tp_t, 3.0), torch.full_like(tp_t, -5.0))
    bleeding_logits = torch.full_like(tp_t, 3.0)
    loss_clean, parts_clean = compute_dense_bridge_distill_loss(clean_logits, tp_t, rg_t, valid_t)
    loss_bleed, parts_bleed = compute_dense_bridge_distill_loss(bleeding_logits, tp_t, rg_t, valid_t)
    assert float(loss_bleed.item()) > float(loss_clean.item()) + 0.25
    assert parts_bleed["bleed_pen"] > parts_clean["bleed_pen"] + 0.10

    # Verify single-pass multi-arm 4-scroll benchmark + Markdown + PNG showcase.
    pts_q = np.array([[16.0, 16.0, 10.0], [16.0, 16.0, 14.0], [16.0, 16.0, 18.0], [16.0, 16.0, 22.0]], dtype=np.float32)
    nrm_q = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (4, 1))
    lbl_q = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32)
    seg_mock = [{"segment_id": "m0", "points_zyx": pts_q, "normals_zyx": nrm_q, "labels": lbl_q}]
    report = evaluate_four_scroll_distill_benchmark(
        distilled_stos_model=loaded_model,
        reader_models=[_center_contrast_17slice_reader],
        scroll_bundles={
            f"{_SCROLL_PREFIX}0841": (seg_mock, sub32, umb32, 9.366),
            f"{_SCROLL_PREFIX}1447": (seg_mock, sub32, umb32, 8.640),
        },
        crop_side=32,
        foliation_step_vox=4.0,
        device="cpu",
    )
    assert set(report["macro_summary_by_arm"].keys()) == {
        "pure_3d_distilled_stos",
        "multiaxis_25d_teacher",
        "fused_75_25",
        "fused_85_15",
    }
    json_str = json.dumps(report, allow_nan=False)
    assert "PHerc0841" in json_str and "PHerc1447" in json_str
    md_text = format_distill_benchmark_markdown(report)
    assert md_text.isascii() and "fused_75_25" in md_text

    png_out = render_distill_showcase_png(
        tmp_path / "showcase.png",
        ct_u8_dhw=sub32,
        teacher_prob_dhw=np.zeros_like(sub32, dtype=np.float32),
        student_prob_dhw=np.zeros_like(sub32, dtype=np.float32),
        fused_prob_dhw=np.zeros_like(sub32, dtype=np.float32),
    )
    with PIL.Image.open(png_out) as im:
        assert im.mode == "RGB" and im.size[0] > 800 and im.size[1] > 200


def _collect_undefined_globals(py_path: Path) -> list[str]:
    src = py_path.read_text(encoding="utf-8")
    top = symtable.symtable(src, str(py_path), "exec")
    top_defs = {sym.get_name() for sym in top.get_symbols() if sym.is_imported() or sym.is_assigned()}
    builtin_names = set(dir(builtins)) | {
        "__file__",
        "__name__",
        "__doc__",
        "__package__",
        "__spec__",
        "__annotations__",
        "__conditional_annotations__",
    }
    missing: list[str] = []

    def _walk(tbl: symtable.SymbolTable) -> None:
        for sym in tbl.get_symbols():
            if sym.is_global() and sym.is_referenced() and not (sym.is_assigned() or sym.is_imported()):
                name = sym.get_name()
                if name not in top_defs and name not in builtin_names:
                    missing.append(f"{tbl.get_name()}:{name}")
        for child in tbl.get_children():
            _walk(child)

    _walk(top)
    return missing


def test_colab_cell6_isolated_work_dir_bootstrap(tmp_path: Path) -> None:
    """Simulate Colab Cell-6 copying ONLY the runner script into /content/scratch/work/<run_id>/."""
    drive_dir = tmp_path / "drive"
    scratch_dir = tmp_path / "scratch"
    work_dir = scratch_dir / "work" / "20261211_05a_distill"
    work_dir.mkdir(parents=True)
    proj_dir = drive_dir / "projects" / "05_p3_recto_stos"
    proj_dir.mkdir(parents=True)

    # Pack a minimal p3_bundle.tar.gz on Drive containing src/recto_stos and colab_jobs/p3_eval_io.py.
    bundle_tar = proj_dir / "p3_bundle.tar.gz"
    with tarfile.open(bundle_tar, "w:gz") as tf:
        for py_f in sorted((REPO_ROOT / "src" / "recto_stos").glob("*.py")):
            tf.add(py_f, arcname=f"vesuvius-3d-recto-stos/src/recto_stos/{py_f.name}")
        s2_runner = REPO_ROOT / "colab_jobs" / "p3_eval_io.py"
        if s2_runner.is_file():
            tf.add(s2_runner, arcname=f"vesuvius-3d-recto-stos/colab_jobs/{s2_runner.name}")

    isolated_runner = work_dir / RUNNER_PATH.name
    shutil.copy2(RUNNER_PATH, isolated_runner)

    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["VESUVIUS_DRIVE_ROOT"] = str(drive_dir)
    env["VESUVIUS_SCRATCH_DIR"] = str(scratch_dir)
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    for flag, expected_status in (("--dry-run", "dry_run_ok"), ("--mock-smoke", "mock_smoke_ok")):
        proc = subprocess.run(
            [sys.executable, "-B", str(isolated_runner), flag],
            cwd=str(work_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert proc.returncode == 0, f"Isolated Cell-6 {flag} failed: {proc.stderr}"
        payload = json.loads(proc.stdout)
        assert payload["status"] == expected_status
        extracted_src = Path(payload["runtime"]["src_root"])
        assert scratch_dir.resolve() in extracted_src.resolve().parents


def test_cli_dry_run_mock_smoke_and_hygiene_audit() -> None:
    for flag, expected_status in (("--dry-run", "dry_run_ok"), ("--mock-smoke", "mock_smoke_ok")):
        t0 = time.monotonic()
        proc = subprocess.run(
            [sys.executable, "-B", str(RUNNER_PATH), flag],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        elapsed = time.monotonic() - t0
        assert proc.returncode == 0, f"{flag} failed (rc={proc.returncode}): {proc.stderr}"
        payload = json.loads(proc.stdout)
        assert payload["status"] == expected_status
        assert payload["pr2912_compliant"] is True
        assert payload["clean_room_from_scratch"] is True
        assert payload["uses_external_label_parquet"] is False
        assert payload["uses_external_backbone"] is False
        assert elapsed < 90.0, f"Expected {flag} < 90s on CPU, took {elapsed:.2f}s"
        if flag == "--mock-smoke":
            assert len(payload["evaluated_scrolls"]) == 4

    if os.name == "nt":
        assert not Path("C:/content").exists()

    # Enforce zero unread GP-2027 / First-Letters scroll IDs (even bare numeric codes) across all 3 owned files.
    unread_gp_codes = tuple(
        sid.removeprefix("PHerc")
        for sid in GP2027_RESERVED_VOLUME_SPECS
        if not sid.endswith("1447")
    )
    forbidden_tokens = [
        *(f"PHerc{c}" for c in unread_gp_codes),
        "Shared" + "Memory",
        "/" + "dev" + "/" + "shm",
        "recto" + "-field-" + "snap",
        "recto" + "_field_" + "snap",
        "stephen" + "-side",
    ]

    for fpath in (MODULE_PATH, RUNNER_PATH, THIS_TEST_PATH):
        raw = fpath.read_bytes()
        assert all(b < 128 for b in raw), f"Non-ASCII byte in {fpath}"
        assert b"\r\n" not in raw, f"CRLF line ending found in {fpath}"
        text = raw.decode("ascii")
        assert text.splitlines()[0] == "# SPDX-License-Identifier: MIT", f"Missing SPDX header in {fpath}"
        ast.parse(text, filename=str(fpath))
        assert _collect_undefined_globals(fpath) == []
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.COMMENT:
                assert "!" not in tok.string, f"Exclamation mark in comment at {fpath}:{tok.start[0]}"
        low = text.lower()
        for bad in forbidden_tokens:
            assert bad.lower() not in low, f"Forbidden token {bad!r} in {fpath}"
        for bare_code in unread_gp_codes:
            assert f'"{bare_code.lower()}"' not in low, f"Bare unread scroll code {bare_code!r} in {fpath}"
            assert f"'{bare_code.lower()}'" not in low, f"Bare unread scroll code {bare_code!r} in {fpath}"
