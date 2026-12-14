# SPDX-License-Identifier: MIT
"""Tests for bounded-RAM streaming Hann z-ROI output, BigTIFF/OME-Zarr writers, and CLI smoke flags."""

from __future__ import annotations

import builtins
import json
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
import pytest
import tifffile

REPO_ROOT = Path(__file__).resolve().parents[1]
for extra in (REPO_ROOT / "src", REPO_ROOT / "colab_jobs"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import p3_eval_io as eio  # noqa: E402
from recto_stos.crop_recto_bridge import (  # noqa: E402
    UmbilicusCurve,
    infer_bridge_volume_z_roi,
    stream_bridge_volume_z_roi,
)
from recto_stos.infer_3d_crop import VolumeSliceSource, tile_starts  # noqa: E402
from recto_stos.streaming_volume_io import (  # noqa: E402
    StreamingHannVolumeRunner,
    build_hann_window_3d_f32,
    stream_write_bigtiff_u8,
    stream_write_ome_zarr_u8,
)


@pytest.mark.parametrize("global_grid", [False, True])
@pytest.mark.parametrize("stride", [8, 16])
def test_streaming_hann_runner_matches_full_inmemory_exact(
    tmp_path: Path,
    global_grid: bool,
    stride: int,
) -> None:
    vol_shape = (52, 60, 66)
    z_roi = (6, 46)
    yx_bounds = (5, 53, 7, 61)
    eff = (24, 24, 24)

    starts_z = tile_starts(z_roi[0], z_roi[1], eff[0], stride, global_grid=global_grid, volume_stop=vol_shape[0])
    starts_y = tile_starts(yx_bounds[0], yx_bounds[1], eff[1], stride, global_grid=global_grid, volume_stop=vol_shape[1])
    starts_x = tile_starts(yx_bounds[2], yx_bounds[3], eff[2], stride, global_grid=global_grid, volume_stop=vol_shape[2])

    tile_cache: dict[tuple[int, int, int], np.ndarray] = {}
    for oz in starts_z:
        for oy in starts_y:
            for ox in starts_x:
                seed = (oz * 73856093) ^ (oy * 19349663) ^ (ox * 83492791)
                rng = np.random.default_rng(seed & 0xFFFFFFFF)
                tile_cache[(oz, oy, ox)] = rng.random(eff, dtype=np.float32)

    # Reference full in-memory float32 Hann overlap-add.
    z0, z1 = z_roi
    y0, y1, x0, x1 = yx_bounds
    tot_p = np.zeros((z1 - z0, y1 - y0, x1 - x0), dtype=np.float32)
    tot_w = np.zeros_like(tot_p)
    win = build_hann_window_3d_f32(eff)
    for oz in starts_z:
        for oy in starts_y:
            for ox in starts_x:
                p_tile = tile_cache[(oz, oy, ox)]
                iz0, iz1 = max(z0, oz), min(z1, oz + eff[0])
                iy0, iy1 = max(y0, oy), min(y1, oy + eff[1])
                ix0, ix1 = max(x0, ox), min(x1, ox + eff[2])
                lz0, lz1 = iz0 - oz, iz1 - oz
                ly0, ly1 = iy0 - oy, iy1 - oy
                lx0, lx1 = ix0 - ox, ix1 - ox
                w_sub = win[lz0:lz1, ly0:ly1, lx0:lx1]
                tot_p[iz0 - z0 : iz1 - z0, iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] += (
                    w_sub * p_tile[lz0:lz1, ly0:ly1, lx0:lx1]
                )
                tot_w[iz0 - z0 : iz1 - z0, iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] += w_sub
    ref_prob = np.clip(np.where(tot_w > 0.0, tot_p / np.maximum(tot_w, 1e-12), 0.0), 0.0, 1.0)
    ref_u8 = np.rint(ref_prob * 255.0).astype(np.uint8)

    with StreamingHannVolumeRunner(
        z_roi=z_roi,
        yx_bounds=yx_bounds,
        eff_shape=eff,
        starts_z=starts_z,
        starts_y=starts_y,
        starts_x=starts_x,
        scratch_dir=tmp_path,
        ram_band_limit_bytes=8 * 1024 * 1024,
        force_memmap=True,
    ) as runner:
        out_u8, stats = runner.run(lambda oz, oy, ox, _i, _n: tile_cache[(oz, oy, ox)])
        assert stats.used_disk_memmap is True
        assert stats.output_shape == ref_u8.shape
        assert stats.tiles_evaluated == len(tile_cache)
        np.testing.assert_array_equal(np.asarray(out_u8), ref_u8)


def test_stream_bigtiff_and_ome_zarr_writers_and_stdlib_bigtiff_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(42)
    arr = rng.integers(0, 256, size=(10, 28, 34), dtype=np.uint8)

    tif_p = tmp_path / "streamed.tif"
    stream_write_bigtiff_u8(tif_p, arr, bigtiff=True)
    with tifffile.TiffFile(str(tif_p)) as tf:
        assert tf.is_bigtiff is True
        assert tf.series[0].shape == arr.shape
    np.testing.assert_array_equal(tifffile.imread(str(tif_p)), arr)

    # Verify pure-stdlib 64-bit BigTIFF (magic 43) fallback when tifffile is absent.
    real_import = builtins.__import__

    def _no_tifffile(name: str, *args, **kwargs):
        if name == "tifffile" or name.startswith("tifffile."):
            raise ImportError("masked tifffile for stdlib fallback test")
        return real_import(name, *args, **kwargs)

    stdlib_tif = tmp_path / "stdlib_big.tif"
    with monkeypatch.context() as mp:
        mp.setattr(builtins, "__import__", _no_tifffile)
        stream_write_bigtiff_u8(stdlib_tif, arr, bigtiff=True)
    hdr = stdlib_tif.read_bytes()[:8]
    byte_order, magic, off_bytes, reserved = struct.unpack("<2sHHH", hdr)
    assert byte_order == b"II" and magic == 43 and off_bytes == 8 and reserved == 0
    np.testing.assert_array_equal(tifffile.imread(str(stdlib_tif)), arr)

    # Verify streaming multiscale OME-Zarr v0.4 writer and yx_origin translation metadata.
    zarr_p = tmp_path / "streamed.ome.zarr"
    stream_write_ome_zarr_u8(
        zarr_p,
        arr,
        voxel_um=9.366,
        z_roi=(8000, 8010),
        yx_origin=(120, 240),
        overwrite=True,
        levels=3,
        scratch_dir=tmp_path,
    )
    meta = json.loads((zarr_p / ".zattrs").read_text(encoding="utf-8"))
    trans = meta["multiscales"][0]["datasets"][0]["coordinateTransformations"][1]["translation"]
    assert trans == pytest.approx([8000 * 9.366, 120 * 9.366, 240 * 9.366])
    rb = VolumeSliceSource(zarr_p, resolution=0).read_padded_cube(0, 0, 0, 34)[:10, :28, :34]
    np.testing.assert_array_equal(rb, arr)


def test_stream_bridge_volume_z_roi_matches_inmemory_bridge(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    vol_u8 = rng.integers(30, 210, size=(28, 36, 36), dtype=np.uint8)
    umb = UmbilicusCurve.from_constant_yx(60.0, 18.0, z_min=0.0, z_max=100.0)

    def _stub_reader(x_b1dhw):
        return (x_b1dhw.mean(dim=2) - 0.5) * 2.0

    ref_prob = infer_bridge_volume_z_roi(
        vol_u8,
        umbilicus=umb,
        z_roi=(4, 24),
        voxel_um=9.366,
        yx_bounds=(2, 30, 4, 32),
        crop_side=20,
        step=12,
        reader_models=[_stub_reader],
        sheet_extractor="nms_charts",
        weight_25d=1.0,
        weight_3d=0.0,
        device="cpu",
    )
    ref_u8 = np.rint(np.clip(ref_prob, 0.0, 1.0) * 255.0).astype(np.uint8)

    out_tif = tmp_path / "bridge_stream.tif"
    out_zarr = tmp_path / "bridge_stream.ome.zarr"
    stats = stream_bridge_volume_z_roi(
        vol_u8,
        umbilicus=umb,
        z_roi=(4, 24),
        voxel_um=9.366,
        yx_bounds=(2, 30, 4, 32),
        crop_side=20,
        step=12,
        reader_models=[_stub_reader],
        sheet_extractor="nms_charts",
        foliation_axes="legacy",
        weight_25d=1.0,
        weight_3d=0.0,
        output_tif=out_tif,
        output_zarr=out_zarr,
        scratch_dir=tmp_path,
        force_memmap=True,
        device="cpu",
    )
    assert stats.used_disk_memmap is True
    assert stats.output_shape == ref_u8.shape
    np.testing.assert_array_equal(tifffile.imread(str(out_tif)), ref_u8)


def test_all_readme_runners_accept_dry_run_and_mock_smoke() -> None:
    assert all(mod != "sklearn" for mod, _ in eio.COLAB_EVAL_PIP_DEPS)
    env = dict(**__import__("os").environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")

    cmds = [
        [sys.executable, "-m", "recto_stos.infer_3d_crop", "--dry-run"],
        [sys.executable, "-m", "recto_stos.infer_3d_crop", "--mock-smoke"],
        [sys.executable, str(REPO_ROOT / "scripts" / "run_pr2877_exact_benchmark.py"), "--dry-run"],
        [sys.executable, str(REPO_ROOT / "scripts" / "run_pr2877_exact_benchmark.py"), "--mock-smoke"],
        [sys.executable, str(REPO_ROOT / "colab_jobs" / "run_p3_crop_recto_25d_bridge.py"), "--dry-run", "--foliation-axes", "auto"],
        [sys.executable, str(REPO_ROOT / "colab_jobs" / "run_p3_crop_recto_25d_bridge.py"), "--mock-smoke"],
        [sys.executable, str(REPO_ROOT / "colab_jobs" / "run_p3_prize_showcase_4scroll.py"), "--dry-run"],
        [sys.executable, str(REPO_ROOT / "colab_jobs" / "run_p3_prize_showcase_4scroll.py"), "--mock-smoke"],
        [sys.executable, str(REPO_ROOT / "colab_jobs" / "run_p3_bridge_self_distill_3d.py"), "--dry-run"],
        [sys.executable, str(REPO_ROOT / "colab_jobs" / "run_p3_bridge_self_distill_3d.py"), "--mock-smoke"],
    ]
    for cmd in cmds:
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=120)
        assert proc.returncode == 0, f"Command failed ({cmd}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
