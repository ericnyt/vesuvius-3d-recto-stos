# SPDX-License-Identifier: MIT
"""Offline tests for colab_jobs/p3_eval_io.py (local .tifxyz loading, pins, mask alignment)."""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for extra in (REPO_ROOT / "src", REPO_ROOT / "colab_jobs"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import p3_eval_io as eio  # noqa: E402


def _write_tifxyz(seg_dir: Path, shape: tuple[int, int]) -> None:
    import tifffile

    seg_dir.mkdir(parents=True, exist_ok=True)
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]].astype(np.float32)
    tifffile.imwrite(str(seg_dir / "x.tif"), xx * 2.0)
    tifffile.imwrite(str(seg_dir / "y.tif"), yy * 2.0)
    tifffile.imwrite(str(seg_dir / "z.tif"), np.full(shape, 100.0, dtype=np.float32))
    (seg_dir / "meta.json").write_text('{"scale": [0.5, 0.5]}\n', encoding="utf-8")


def test_local_tifxyz_load_and_sha256_pins(tmp_path: Path) -> None:
    seg = tmp_path / "seg.tifxyz"
    _write_tifxyz(seg, (6, 9))
    patch = eio._stage_and_load_tifxyz_patch(
        str(seg), cache_dir=tmp_path / "cache", cache_key="k", default_voxel_size_um=9.362
    )
    assert patch.x.shape == patch.y.shape == patch.z.shape == (6, 9)
    assert patch.x.dtype == np.float32
    assert float(patch.x[0, 4]) == 8.0 and float(patch.z.mean()) == 100.0

    good = {"x.tif": hashlib.sha256((seg / "x.tif").read_bytes()).hexdigest()}
    eio._stage_and_load_tifxyz_patch(
        str(seg), cache_dir=tmp_path / "cache", cache_key="k", default_voxel_size_um=9.362, sha256_pins=good
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        eio._stage_and_load_tifxyz_patch(
            str(seg),
            cache_dir=tmp_path / "cache",
            cache_key="k",
            default_voxel_size_um=9.362,
            sha256_pins={"x.tif": "0" * 64},
        )


def test_dependency_check_without_install_and_volume_uri() -> None:
    calls: list[list[str]] = []
    rep = eio.ensure_colab_eval_dependencies(
        install_missing=False, find_spec_fn=lambda name: None, pip_runner=calls.append
    )
    assert calls == [] and rep["installed_specs"] == [] and rep["missing_before_check"]
    uri = eio._normalize_volume_uri("PHerc0841", "20250821151531-9.366um-1.2m-113keV-masked.zarr")
    assert uri.startswith(eio.S3_HTTPS_ROOT + "/PHerc0841/volumes/")
    assert eio._normalize_volume_uri("PHerc0841", "https://example.org/v.zarr/") == "https://example.org/v.zarr"


def test_compact_eval_pixel_selection_is_balanced() -> None:
    valid = np.ones((1024, 1024), dtype=bool)
    pos = np.zeros_like(valid)
    pos[:512, :256] = True
    idx = eio._select_compact_eval_pixels(valid, pos, max_points=5000, tile_px=512, max_tiles=1)
    assert 0 < len(idx) <= 5000
    assert idx[:, 0].max() < 512 and idx[:, 1].max() < 512
