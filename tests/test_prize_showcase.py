# SPDX-License-Identifier: MIT
"""Tests for clean-holdout benchmark, prize showcase, reserved-zone guards, and VolumeSliceSource cache scope."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("MPLBACKEND", "Agg")

import ast
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import time
import tokenize

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
RUNNER_PATH = REPO_ROOT / "colab_jobs" / "run_p3_prize_showcase_4scroll.py"
if str(RUNNER_PATH.parent) not in sys.path:
    sys.path.insert(0, str(RUNNER_PATH.parent))
THIS_TEST_PATH = Path(__file__).resolve()
UMB_DIR = REPO_ROOT / "configs" / "umbilicus"

import run_p3_prize_showcase_4scroll as rps  # noqa: E402
from recto_stos.bridge_distill_3d import infer_multiaxis_poisson_crop_bridge_3d  # noqa: E402
from recto_stos.crop_recto_bridge import GP2027_RESERVED_VOLUME_SPECS, UmbilicusCurve  # noqa: E402
from recto_stos.infer_3d_crop import VolumeSliceSource  # noqa: E402

_P = "PHerc"


def test_select_showcase_window_rectangular_and_accept_fn() -> None:
    valid = np.ones((200, 320), dtype=bool)
    pos = np.zeros((200, 320), dtype=bool)
    pos[20:70, 180:300] = True
    win = rps.select_showcase_window(valid, pos, window_hw=(80, 140), stride_px=20, min_class_px=16)
    assert win is not None
    assert (win["y1"] - win["y0"]) == 80 and (win["x1"] - win["x0"]) == 140
    assert win["n_pos"] > 0 and win["n_neg"] > 0 and win["x1"] > 180
    win2 = rps.select_showcase_window(
        valid, pos, window_hw=(80, 140), stride_px=20, min_class_px=16, accept_fn=lambda y0, y1, x0, x1: x1 <= 150
    )
    assert win2 is None
    win3 = rps.select_showcase_window(
        valid, pos, window_hw=(80, 140), stride_px=20, min_class_px=16, accept_fn=lambda y0, y1, x0, x1: y0 >= 40
    )
    assert win3 is not None and win3["y0"] >= 40 and win3["num_rejected_by_accept_fn"] >= 1


def test_compute_window_roi_margin_clip_and_max_side() -> None:
    pts = np.array([[10.0, 20.0, 30.0], [50.0, 400.0, 60.0], [np.nan, 0.0, 0.0]])
    lo, hi = rps.compute_window_roi(pts, volume_shape_zyx=(100, 1000, 1000), margin_vox=8, max_side_vox=256)
    assert lo[0] == 2 and hi[0] == 59
    assert hi[1] - lo[1] == 256
    assert lo[2] == 22 and hi[2] == 69
    with pytest.raises(ValueError):
        rps.compute_window_roi(np.full((3, 3), np.nan), volume_shape_zyx=(10, 10, 10))


def test_plan_active_tiles_covers_every_in_roi_point() -> None:
    rng = np.random.default_rng(0)
    roi = (300, 520, 520)
    yy = rng.uniform(0, 519, 4000)
    xx = rng.uniform(0, 519, 4000)
    zz = 150.0 + 40.0 * np.sin(yy / 90.0)
    pts = np.stack([zz, yy, xx], axis=1)
    tiles = rps.plan_active_tiles(pts, roi, side=256, stride=192, inset_vox=8)
    assert tiles and len(tiles) == len(set(tiles))
    covered = np.zeros(len(pts), dtype=bool)
    for oz, oy, ox in tiles:
        covered |= (
            (pts[:, 0] >= oz) & (pts[:, 0] < oz + 256) & (pts[:, 1] >= oy) & (pts[:, 1] < oy + 256) & (pts[:, 2] >= ox) & (pts[:, 2] < ox + 256)
        )
    assert covered.all()
    assert len(tiles) <= 18


def test_empty_crop_local_skip_and_throughput_report() -> None:
    empty_cube = np.zeros((64, 64, 64), dtype=np.uint8)
    is_emp, frac = rps.is_crop_locally_empty(empty_cube)
    assert is_emp is True and frac == 0.0
    filled = np.full((64, 64, 64), 120, dtype=np.uint8)
    filled[:, :, ::2] = 90
    is_emp2, frac2 = rps.is_crop_locally_empty(filled)
    assert is_emp2 is False and frac2 > 0.5
    tp = rps.compute_throughput_and_gpu_hours_report(
        tile_side=256, tile_stride=192, measured_active_tile_secs=[36.0, 40.0], empty_crop_check_ms=1.5
    )
    assert tp["mean_active_tile_sec"] == pytest.approx(38.0)
    assert tp["empty_crop_skip_pr2912_crop_local"] is True
    assert len(tp["gp2027_volumes"]) == 13
    assert tp["mean_a100_gpu_hours_per_gp2027_top_third_stride256"] < tp["mean_a100_gpu_hours_per_gp2027_top_third_stride192"]


def test_blend_tiles_constant_and_deadline() -> None:
    roi = (40, 50, 60)
    tiles = [(0, 0, 0), (0, 0, 28), (0, 18, 0), (0, 18, 28)]

    def _fn(_o):
        return np.full((32, 32, 32), 7, dtype=np.uint8), np.full((32, 32, 32), 0.25, dtype=np.float32), False

    out = rps.blend_tiles_into_roi(roi, tiles, _fn, side=32)
    assert out["tiles_done"] == 4 and out["tiles_active"] == 4 and not out["stopped_early"]
    cov = out["covered"]
    assert cov.any() and np.allclose(out["prob"][cov], 0.25, atol=1e-5)
    out2 = rps.blend_tiles_into_roi(roi, tiles, _fn, side=32, deadline_monotonic=time.monotonic() - 1.0)
    assert out2["tiles_done"] == 0 and out2["stopped_early"]


def test_single_pass_axes_ablation_matches_standalone_modes() -> None:
    syn = rps._synthetic_scroll_and_surface(n=48, radius=15.0)
    umb = UmbilicusCurve.from_constant_yx(float(syn["center_yx"][0]), float(syn["center_yx"][1]), z_min=0.0, z_max=100.0)

    def _stub(x_b1dhw: torch.Tensor) -> torch.Tensor:
        mid = x_b1dhw.shape[2] // 2
        return torch.clamp((x_b1dhw[:, :, max(0, mid - 2) : mid + 3].amax(dim=2) - 1.15) * 4.0, -6.0, 6.0)

    pts = syn["zyx_hw3"].reshape(-1, 3)[::17]
    scores, stats = rps.score_3d_points_axes_modes_single_pass(
        pts,
        volume_source=syn["ct"],
        umbilicus=umb,
        voxel_um=9.362,
        reader_models=[_stub],
        axes_modes=("single", "auto", "dual"),
        crop_side=48,
        foliation_step_vox=4.0,
        normal_nms_radius_vox=1.5,
        device="cpu",
    )
    assert stats["active_cubes"] == 1
    from scipy import ndimage

    for mode in ("single", "auto", "dual"):
        ref_prob = infer_multiaxis_poisson_crop_bridge_3d(
            syn["ct"],
            crop_origin_zyx=(0, 0, 0),
            voxel_um=9.362,
            umbilicus=umb,
            reader_models=[_stub],
            foliation_step_vox=4.0,
            foliation_axes=mode,
            normal_nms_radius_vox=1.5,
            weight_25d=1.0,
            weight_3d=0.0,
            device="cpu",
        ).prob_dhw
        ref_pts = np.clip(ndimage.map_coordinates(ref_prob, pts.astype(np.float64).T, order=1, mode="constant", cval=0.0), 0.0, 1.0)
        np.testing.assert_allclose(scores[mode], ref_pts, atol=1e-5)


def test_contamination_audit_flags() -> None:
    rows = {(r["scroll"], r["segment_id"]): r["status"] for r in rps.contamination_audit()["segments"]}
    assert rows[(f"{_P}0139", "20250223000000")] == "in_reader_v2_labels"
    assert rows[(f"{_P}0139", "20260206000001")] == "clean_by_id"
    assert rows[(f"{_P}0009B", "20250919130642")] == "in_reader_v2_labels"
    assert rows[(f"{_P}0009B", "20250510172639")] == "spatial_overlap_suspected"
    assert rows[(f"{_P}0841", "20260220213127")] == "clean_by_id"
    train_0139 = set(rps.READER_V2_LABELS_TRAINING_IDS[f"{_P}0139"])
    for spec in rps.CLEAN_EVAL_SCROLLS:
        for zid, _ in spec.get("segments", ()):
            assert zid not in train_0139
    for t in rps.SHOWCASE_TARGETS:
        assert t["segment_id"] not in train_0139


def test_precomputed_umbilicus_files_load_and_resolve(tmp_path: Path) -> None:
    json_files = sorted(UMB_DIR.glob("*.json"))
    assert len(json_files) >= 4
    for fp in json_files:
        raw = fp.read_bytes()
        assert all(b < 128 for b in raw) and b"\r\n" not in raw
        umb = UmbilicusCurve.load(fp)
        assert len(umb.z_l0) >= 5
        shp = json.loads(raw)["metadata"]["volume_shape_zyx"]
        assert 0 < float(np.min(umb.y_l0)) and float(np.max(umb.y_l0)) < shp[1]
        assert 0 < float(np.min(umb.x_l0)) and float(np.max(umb.x_l0)) < shp[2]
    umb, prov = rps.resolve_umbilicus(f"{_P}0139", None, drive_root=tmp_path / "drive", scratch_root=tmp_path / "scratch")
    assert prov["kind"] == "precomputed_file" and prov["path"].endswith(rps.UMBILICUS_FILES[f"{_P}0139"])
    for scroll_id, fname in rps.UMBILICUS_FILES.items():
        vid = fname.split("__", 1)[1].removesuffix(".json")
        _, prov_v = rps.resolve_umbilicus(
            scroll_id, None, drive_root=tmp_path / "drive", scratch_root=tmp_path / "scratch", volume_id=vid, allow_estimate=False
        )
        assert prov_v["kind"] == "precomputed_file" and prov_v["path"].endswith(fname)
    with pytest.raises(FileNotFoundError):
        rps.resolve_umbilicus("", None, drive_root=tmp_path / "drive", scratch_root=tmp_path / "scratch", allow_estimate=False)


def _write_raw_zarr(root: Path, value: int) -> None:
    lvl = root / "0"
    lvl.mkdir(parents=True)
    meta = {"shape": [8, 8, 8], "chunks": [8, 8, 8], "dtype": "|u1", "compressor": None, "order": "C", "zarr_format": 2}
    (lvl / ".zarray").write_text(json.dumps(meta), encoding="utf-8")
    (lvl / "0" / "0").mkdir(parents=True)
    (lvl / "0" / "0" / "0").write_bytes(np.full((8, 8, 8), value, dtype=np.uint8).tobytes())


def test_volume_slice_source_cache_scoped_per_volume(tmp_path: Path) -> None:
    a, b = tmp_path / "vol_a.zarr", tmp_path / "vol_b.zarr"
    _write_raw_zarr(a, 11)
    _write_raw_zarr(b, 99)
    shared = tmp_path / "shared_cache"
    shared.mkdir()
    (shared / "0_0_0.bin").write_bytes(np.full((8, 8, 8), 5, dtype=np.uint8).tobytes())
    va = VolumeSliceSource(a, resolution=0, cache_dir=shared)
    vb = VolumeSliceSource(b, resolution=0, cache_dir=shared)
    assert Path(va._cache_dir) != Path(vb._cache_dir)
    assert Path(va._cache_dir).parent == shared and Path(va._cache_dir).name.startswith("vol_")
    assert int(va.read_padded_cube(0, 0, 0, 8)[0, 0, 0]) == 11
    assert int(vb.read_padded_cube(0, 0, 0, 8)[0, 0, 0]) == 99
    assert Path(VolumeSliceSource(a, resolution=0, cache_dir=shared)._cache_dir) == Path(va._cache_dir)


def _run_cli(args: list[str], *, env: dict[str, str], cwd: Path | None = None, timeout: int = 240) -> dict:
    proc = subprocess.run(
        [sys.executable, "-B", str(args[0]), *args[1:]],
        cwd=str(cwd) if cwd else None,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    return json.loads(proc.stdout)


def test_cli_dry_run_both_modes_and_mock_smoke(tmp_path: Path) -> None:
    env = os.environ.copy()
    env["VESUVIUS_DRIVE_ROOT"] = str(tmp_path / "drive")
    env["VESUVIUS_SCRATCH_DIR"] = str(tmp_path / "scratch")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for extra in (
        ["--mode", "showcase", "--window-yx", "512", "1280"],
        ["--mode", "clean-eval", "--clean-scrolls", f"{_P}0139_w047_clean", "--ablation-axes", "single,auto,dual"],
    ):
        dry = _run_cli([str(RUNNER_PATH), "--dry-run", *extra], env=env)
        assert dry["status"] == "dry_run_ok" and dry["pr2912_compliant"] is True
        assert all(dry["umbilicus_files_in_repo"].values())
        assert dry["uses_external_label_parquet"] is False and dry["uses_external_backbone"] is False
    mock = _run_cli([str(RUNNER_PATH), "--mock-smoke"], env=env)
    assert mock["status"] == "mock_smoke_ok"
    assert mock["throughput_gp2027_count"] == 13
    assert mock["axes_ablation_modes_scored"] == ["auto", "dual", "single"]
    assert mock["uses_external_label_parquet"] is False and mock["uses_external_backbone"] is False


def test_colab_cell6_isolated_work_dir_bootstrap(tmp_path: Path) -> None:
    drive_dir = tmp_path / "drive"
    scratch_dir = tmp_path / "scratch"
    work_dir = scratch_dir / "work" / "20261212_07a"
    work_dir.mkdir(parents=True)
    proj = drive_dir / "projects" / "05_p3_recto_stos"
    proj.mkdir(parents=True)
    with tarfile.open(proj / "p3_bundle.tar.gz", "w:gz") as tf:
        for f in sorted((REPO_ROOT / "src" / "recto_stos").glob("*.py")):
            tf.add(f, arcname=f"vesuvius-3d-recto-stos/src/recto_stos/{f.name}")
        for uf in sorted(UMB_DIR.glob("*.json")):
            tf.add(uf, arcname=f"vesuvius-3d-recto-stos/configs/umbilicus/{uf.name}")
        s2 = REPO_ROOT / "colab_jobs" / "p3_eval_io.py"
        if s2.is_file():
            tf.add(s2, arcname=f"vesuvius-3d-recto-stos/colab_jobs/{s2.name}")
    iso = work_dir / RUNNER_PATH.name
    shutil.copy2(RUNNER_PATH, iso)
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["VESUVIUS_DRIVE_ROOT"] = str(drive_dir)
    env["VESUVIUS_SCRATCH_DIR"] = str(scratch_dir)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    out = _run_cli([str(iso), "--dry-run", "--mode", "clean-eval"], env=env, cwd=work_dir, timeout=120)
    assert out["status"] == "dry_run_ok"
    assert scratch_dir.resolve() in Path(out["runtime"]["src_root"]).resolve().parents
    _, prov = rps.resolve_umbilicus(f"{_P}0139", None, drive_root=drive_dir, scratch_root=scratch_dir, allow_estimate=False)
    assert prov["kind"] == "precomputed_file" and str(scratch_dir) in prov["path"]


def test_hygiene_ascii_spdx_no_forbidden_tokens() -> None:
    unread_gp = tuple(sid.removeprefix(_P) for sid in GP2027_RESERVED_VOLUME_SPECS if not sid.endswith("1447"))
    forbidden = [
        *(f"{_P}{c}" for c in unread_gp),
        "recto" + "-field-" + "snap",
        "stephen" + "-side",
        "stos_ink" + "_labels",
        "/" + "dev" + "/" + "shm",
        "confi" + "dential",
        "dino" + "vol",
        "CC-BY" + "-NC",
        "v3" + "-nc",
        "umbilicus" + "_2025",
        "#29" + "32",
        "#29" + "46",
        "private" + "_gp2027",
        "gp2027-top3" + "-private",
    ]
    for fpath in (RUNNER_PATH, THIS_TEST_PATH):
        raw = fpath.read_bytes()
        assert all(b < 128 for b in raw), f"non-ASCII byte in {fpath}"
        assert b"\r\n" not in raw
        text = raw.decode("ascii")
        assert text.splitlines()[0] == "# SPDX-License-Identifier: MIT"
        ast.parse(text, filename=str(fpath))
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.COMMENT:
                assert "!" not in tok.string, f"exclamation mark in comment {fpath}:{tok.start[0]}"
        low = text.lower()
        for bad in forbidden:
            assert bad.lower() not in low, f"forbidden token {bad!r} in {fpath}"


def test_batched_foliation_matches_per_leaf_instancenorm_and_depth_jitter() -> None:
    import torch
    from recto_stos.crop_recto_bridge import (
        Local3DStem2DUNet,
        _sample_vol3d_trilinear,
        predict_25d_reader_logits_on_slab32,
        score_foliation_leaves_batched_25d,
    )

    torch.manual_seed(2027)
    rm_a = Local3DStem2DUNet(
        input_depth=17,
        stem_channels=4,
        features_per_stage=(8, 16, 32),
        n_blocks_per_stage=(1, 1, 1),
        strides=(1, 2, 2),
    ).eval()
    rm_b = Local3DStem2DUNet(
        input_depth=17,
        stem_channels=4,
        features_per_stage=(8, 16, 32),
        n_blocks_per_stage=(1, 1, 1),
        strides=(1, 2, 2),
    ).eval()

    rng = np.random.default_rng(42)
    d, h, w = 48, 56, 60
    ct_f = rng.uniform(0.05, 0.95, size=(d, h, w)).astype(np.float32)
    n_raw = rng.normal(0.0, 1.0, size=(d, h, w, 3)).astype(np.float32)
    n_raw[..., 1] += 2.5
    n_phi = n_raw / np.maximum(np.linalg.norm(n_raw, axis=-1, keepdims=True), 1e-6)
    n_phi_dev = [n_phi[..., ci] for ci in range(3)]
    crop_stats = (0.05, 0.95, 0.50, 0.22)

    # Heterogeneous leaf sizes hitting multiple (h_pad, w_pad) buckets (64x64, 64x96, 96x96).
    leaf_shapes = [(0, 4, 54, 2, 52), (1, 6, 58, 0, 70), (2, 0, 74, 3, 79), (3, 10, 56, 8, 55)]
    leaves = []
    for k_i, vf0, vf1, uf0, uf1 in leaf_shapes:
        hf, wf = vf1 - vf0, uf1 - uf0
        pz = rng.uniform(12.0, 35.0, size=(hf, wf)).astype(np.float32)
        py = rng.uniform(12.0, 43.0, size=(hf, wf)).astype(np.float32)
        px = rng.uniform(12.0, 47.0, size=(hf, wf)).astype(np.float32)
        pts_hw3 = np.stack([pz, py, px], axis=-1)
        valid_hw = rng.uniform(0.0, 1.0, size=(hf, wf)) > 0.15
        w_full = rng.uniform(-10.0, 10.0, size=(hf, wf)).astype(np.float32)
        leaves.append((k_i, vf0, vf1, uf0, uf1, pts_hw3, valid_hw, w_full))

    for use_tta in (False, True):
        for r_weights in (None, (0.75, 0.25)):
            l_batched = np.full((4, 80, 84), -8.0, dtype=np.float32)
            m_batched = np.zeros((4, 80, 84), dtype=np.float32)
            w_batched = np.zeros((4, 80, 84), dtype=np.float32)
            n_sc = score_foliation_leaves_batched_25d(
                leaves,
                ct_sample_src=ct_f,
                n_phi_dev=n_phi_dev,
                reader_models=[rm_a, rm_b],
                crop_stats=crop_stats,
                use_tta=use_tta,
                dev=torch.device("cpu"),
                l_leaves=l_batched,
                m_leaves=m_batched,
                w_leaves=w_batched,
                depth_offsets=(0.0,),
                reader_weights=r_weights,
                leaf_batch_size=2,
                allow_bf16=False,
            )
            assert n_sc == len(leaves)

            l_ref = np.full((4, 80, 84), -8.0, dtype=np.float32)
            taus17 = np.arange(-8, 9, dtype=np.float32)[:, None, None]
            for k_i, vf0, vf1, uf0, uf1, pts_hw3, valid_hw, _ in leaves:
                n_hw3 = np.stack(
                    [
                        _sample_vol3d_trilinear(
                            n_phi_dev[ci], pts_hw3[..., 0], pts_hw3[..., 1], pts_hw3[..., 2], nearest_border=True
                        )
                        for ci in range(3)
                    ],
                    axis=-1,
                ).astype(np.float32)
                n_hw3 /= np.maximum(np.linalg.norm(n_hw3, axis=-1, keepdims=True), 1e-6)
                slab17 = _sample_vol3d_trilinear(
                    ct_f,
                    pts_hw3[None, ..., 0] + taus17 * n_hw3[None, ..., 0],
                    pts_hw3[None, ..., 1] + taus17 * n_hw3[None, ..., 1],
                    pts_hw3[None, ..., 2] + taus17 * n_hw3[None, ..., 2],
                    cval=0.0,
                    nearest_border=False,
                )
                slab17 = np.where(valid_hw[None], slab17, 0.0).astype(np.float32)
                ref_leaf = predict_25d_reader_logits_on_slab32(
                    slab17,
                    valid_hw,
                    [rm_a, rm_b],
                    windows_17=((0, 17),),
                    crop_stats=crop_stats,
                    reader_weights=r_weights,
                    tta_flips=use_tta,
                    device="cpu",
                )
                l_ref[k_i, vf0:vf1, uf0:uf1] = np.where(valid_hw, ref_leaf, -8.0)

            np.testing.assert_allclose(l_batched, l_ref, atol=1e-5, rtol=1e-5)

    # Verify (-2, 0, +2) 3-window depth-jitter matches the exact 3-window slab21 average.
    l_jit = np.full((4, 80, 84), -8.0, dtype=np.float32)
    score_foliation_leaves_batched_25d(
        leaves[:2],
        ct_sample_src=ct_f,
        n_phi_dev=n_phi_dev,
        reader_models=[rm_a],
        crop_stats=crop_stats,
        use_tta=True,
        dev=torch.device("cpu"),
        l_leaves=l_jit,
        depth_offsets="-2,0,2",
        leaf_batch_size=3,
        allow_bf16=False,
    )
    taus21 = np.arange(-10, 11, dtype=np.float32)[:, None, None]
    for k_i, vf0, vf1, uf0, uf1, pts_hw3, valid_hw, _ in leaves[:2]:
        n_hw3 = np.stack(
            [
                _sample_vol3d_trilinear(
                    n_phi_dev[ci], pts_hw3[..., 0], pts_hw3[..., 1], pts_hw3[..., 2], nearest_border=True
                )
                for ci in range(3)
            ],
            axis=-1,
        ).astype(np.float32)
        n_hw3 /= np.maximum(np.linalg.norm(n_hw3, axis=-1, keepdims=True), 1e-6)
        slab21 = _sample_vol3d_trilinear(
            ct_f,
            pts_hw3[None, ..., 0] + taus21 * n_hw3[None, ..., 0],
            pts_hw3[None, ..., 1] + taus21 * n_hw3[None, ..., 1],
            pts_hw3[None, ..., 2] + taus21 * n_hw3[None, ..., 2],
            cval=0.0,
            nearest_border=False,
        )
        slab21 = np.where(valid_hw[None], slab21, 0.0).astype(np.float32)
        ref21 = predict_25d_reader_logits_on_slab32(
            slab21,
            valid_hw,
            [rm_a],
            windows_17=((0, 17), (2, 19), (4, 21)),
            crop_stats=crop_stats,
            tta_flips=True,
            device="cpu",
        )
        np.testing.assert_allclose(l_jit[k_i, vf0:vf1, uf0:uf1], np.where(valid_hw, ref21, -8.0), atol=1e-5)


def test_global_grid_overlap_parity_and_multilevel_umbilicus_and_05a_filter(tmp_path: Path) -> None:
    import torch
    from recto_stos.crop_recto_bridge import infer_bridge_volume_z_roi
    from recto_stos.infer_3d_crop import tile_starts

    g_full = tile_starts(0, 100, 32, 24)
    assert g_full == [0, 24, 48, 68]
    g_sub_a = tile_starts(0, 60, 32, 24, global_grid=True, volume_stop=100)
    g_sub_b = tile_starts(32, 100, 32, 24, global_grid=True, volume_stop=100)
    assert g_sub_a == [0, 24, 48]
    assert g_sub_b == [24, 48, 68]

    rng = np.random.default_rng(77)
    vol_u8 = rng.integers(25, 220, size=(64, 32, 32), dtype=np.uint8)
    umb = UmbilicusCurve.from_constant_yx(16.0, 16.0, z_min=0.0, z_max=100.0)

    def _tiny_stub(x_b1dhw: torch.Tensor) -> torch.Tensor:
        return (x_b1dhw[:, :, 8] - 0.5) * 2.0

    p_full = infer_bridge_volume_z_roi(
        vol_u8,
        umbilicus=umb,
        z_roi=(0, 64),
        voxel_um=9.0,
        crop_side=32,
        step=16,
        reader_models=[_tiny_stub],
        sheet_extractor="nms_charts",
        global_grid=True,
    )
    p_mid = infer_bridge_volume_z_roi(
        vol_u8,
        umbilicus=umb,
        z_roi=(20, 44),
        voxel_um=9.0,
        crop_side=32,
        step=16,
        reader_models=[_tiny_stub],
        sheet_extractor="nms_charts",
        global_grid=True,
    )
    np.testing.assert_allclose(p_mid, p_full[20:44], atol=1e-6, rtol=1e-6)

    # Multi-level pyramid UmbilicusCurve.estimate_from_volume_l3 scaling for resolution=2 (L5 -> L2 is 8x, not 32x).
    zroot = tmp_path / "pyr.zarr"
    for lvl, shp, cy, cx in ((2, (64, 160, 160), 80, 96), (5, (8, 20, 20), 10, 12)):
        ldir = zroot / str(lvl)
        ldir.mkdir(parents=True)
        arr = np.zeros(shp, dtype=np.uint8)
        r = 24 if lvl == 2 else 3
        yy, xx = np.ogrid[: shp[1], : shp[2]]
        mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= r**2
        arr[:, mask] = 180
        meta = {"shape": list(shp), "chunks": list(shp), "dtype": "|u1", "compressor": None, "order": "C", "zarr_format": 2}
        (ldir / ".zarray").write_text(json.dumps(meta), encoding="utf-8")
        (ldir / "0" / "0").mkdir(parents=True)
        (ldir / "0" / "0" / "0").write_bytes(arr.tobytes())
    v_l2 = VolumeSliceSource(zroot, resolution=2)
    umb_l2 = UmbilicusCurve.estimate_from_volume_l3(v_l2)
    cy_est, cx_est = umb_l2.center_yx(32.0)
    assert abs(float(cy_est) - 83.5) <= 6.0 and abs(float(cx_est) - 99.5) <= 6.0

    # Verify ingest_clean_05a_scrolls omits stale _from_05a entries for scrolls actively evaluated in wanted_scrolls.
    ev_dir = tmp_path / "eval"
    ev_dir.mkdir()
    fake_05a = {
        "scrolls": {
            f"{_P}0841": {"arms": {"multiaxis_25d_teacher": {"band_max_auc": 0.6833}}},
            f"{_P}1447": {"arms": {"multiaxis_25d_teacher": {"band_max_auc": 0.7446}}},
        }
    }
    (ev_dir / f"{rps.CLEAN_05A_REPORT_STEM}.json").write_text(json.dumps(fake_05a), encoding="utf-8")
    assert len(rps.ingest_clean_05a_scrolls(ev_dir, wanted_scrolls={f"{_P}0139_w047_clean"})) == 2
    assert rps.ingest_clean_05a_scrolls(
        ev_dir, wanted_scrolls={f"{_P}0139_w047_clean", f"{_P}1447_w058_w060_clean", f"{_P}0841"}
    ) == {}
    assert rps.ingest_clean_05a_scrolls(ev_dir, wanted_scrolls={"all"}) == {}


def test_multiaxis_kwarg_forwarding_and_auto_triple_selection() -> None:
    from recto_stos.bridge_distill_3d import select_adaptive_foliation_axes

    d0 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    v0 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    fg = np.ones((8, 12, 12), dtype=bool)

    def _normals_with_half_sweep(half_rad: float) -> np.ndarray:
        angs = np.linspace(-half_rad, half_rad, fg.size, dtype=np.float32).reshape(fg.shape)
        return np.stack([np.zeros_like(angs), np.cos(angs), -np.sin(angs)], axis=-1)

    f_flat, sp_flat = select_adaptive_foliation_axes(_normals_with_half_sweep(0.15), fg, d0_zyx=d0, v0_zyx=v0, mode="auto")
    assert len(f_flat) == 1 and sp_flat <= 0.60

    f_mod, sp_mod = select_adaptive_foliation_axes(_normals_with_half_sweep(0.65), fg, d0_zyx=d0, v0_zyx=v0, mode="auto")
    assert len(f_mod) == 2 and 0.60 < sp_mod <= 1.85

    n_uturn = _normals_with_half_sweep(1.25)
    f_uturn, sp_uturn = select_adaptive_foliation_axes(n_uturn, fg, d0_zyx=d0, v0_zyx=v0, mode="auto")
    f_triple, _ = select_adaptive_foliation_axes(n_uturn, fg, d0_zyx=d0, v0_zyx=v0, mode="triple")
    assert len(f_uturn) == 3 and sp_uturn > 1.85
    for idx in range(3):
        for comp in range(3):
            np.testing.assert_allclose(f_uturn[idx][comp], f_triple[idx][comp], atol=1e-6)

    syn = rps._synthetic_scroll_and_surface(n=40, radius=13.0)
    umb = UmbilicusCurve.from_constant_yx(float(syn["center_yx"][0]), float(syn["center_yx"][1]), z_min=0.0, z_max=100.0)
    seen_batches: list[int] = []

    def _rm_pos(x_b1dhw: torch.Tensor) -> torch.Tensor:
        seen_batches.append(int(x_b1dhw.shape[0]))
        return torch.full((x_b1dhw.shape[0], 1, x_b1dhw.shape[3], x_b1dhw.shape[4]), 4.5, dtype=x_b1dhw.dtype)

    def _rm_neg(x_b1dhw: torch.Tensor) -> torch.Tensor:
        return torch.full((x_b1dhw.shape[0], 1, x_b1dhw.shape[3], x_b1dhw.shape[4]), -4.5, dtype=x_b1dhw.dtype)

    common_kw = dict(
        crop_origin_zyx=(0, 0, 0),
        voxel_um=9.362,
        umbilicus=umb,
        reader_models=[_rm_pos, _rm_neg],
        foliation_step_vox=5.0,
        foliation_axes="dual",
        normal_nms_radius_vox=1.5,
        tta_flips=False,
        leaf_batch_size=2,
        weight_25d=1.0,
        weight_3d=0.0,
        device="cpu",
    )
    res_hi = infer_multiaxis_poisson_crop_bridge_3d(syn["ct"], reader_weights=(1.0, 0.0), **common_kw)
    res_75 = infer_multiaxis_poisson_crop_bridge_3d(syn["ct"], reader_weights=(0.75, 0.25), **common_kw)
    res_lo = infer_multiaxis_poisson_crop_bridge_3d(syn["ct"], reader_weights=(0.0, 1.0), **common_kw)
    assert res_hi.num_axes == 2 and seen_batches and max(seen_batches) <= 2
    hi_max = float(res_hi.reader_logit_dhw.max())
    mid_max = float(res_75.reader_logit_dhw.max())
    lo_max = float(res_lo.reader_logit_dhw.max())
    assert hi_max > 4.0 and 1.5 < mid_max < 3.0 and lo_max < -4.0

    call_counter = {"n": 0}

    def _rm_depth_probe(x_b1dhw: torch.Tensor) -> torch.Tensor:
        call_counter["n"] += int(x_b1dhw.shape[0])
        # Asymmetric depth combination so (-2, 0, +2) depth windows differ from (0,) alone.
        return (x_b1dhw[:, :, 0] * 3.0 - x_b1dhw[:, :, -1] * 2.0 + x_b1dhw[:, :, 8] * 0.5)

    res_d0 = infer_multiaxis_poisson_crop_bridge_3d(
        syn["ct"],
        crop_origin_zyx=(0, 0, 0),
        voxel_um=9.362,
        umbilicus=umb,
        reader_models=[_rm_depth_probe],
        foliation_step_vox=5.0,
        foliation_axes="dual",
        depth_offsets=(0.0,),
        tta_flips=False,
        leaf_batch_size=3,
        weight_25d=1.0,
        weight_3d=0.0,
        device="cpu",
    )
    n_single_win = call_counter["n"]
    call_counter["n"] = 0
    res_d3 = infer_multiaxis_poisson_crop_bridge_3d(
        syn["ct"],
        crop_origin_zyx=(0, 0, 0),
        voxel_um=9.362,
        umbilicus=umb,
        reader_models=[_rm_depth_probe],
        foliation_step_vox=5.0,
        foliation_axes="dual",
        depth_offsets="-2,0,2",
        tta_flips=False,
        leaf_batch_size=3,
        weight_25d=1.0,
        weight_3d=0.0,
        device="cpu",
    )
    assert call_counter["n"] == 3 * n_single_win and n_single_win > 0
    assert not np.allclose(res_d0.reader_logit_dhw, res_d3.reader_logit_dhw, atol=1e-4)


