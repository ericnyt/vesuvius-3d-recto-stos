# SPDX-License-Identifier: MIT
"""Bounded-RAM 3D Hann streaming volume accumulator and BigTIFF / OME-Zarr writers."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import shutil
import struct
import tempfile
from typing import Any, Callable, Iterator, Sequence

import numpy as np


DEFAULT_RAM_BAND_LIMIT_BYTES = 256 * 1024 * 1024
DEFAULT_INMEM_U8_VOXEL_LIMIT = 16 * 1024 * 1024


@dataclass(frozen=True)
class StreamingVolumeStats:
    """Summary statistics collected in O(1) RAM while streaming a 3D prediction volume."""

    output_shape: tuple[int, int, int]
    voxel_count: int
    prob_max: float
    prob_p995: float
    tiles_evaluated: int
    used_disk_memmap: bool


def _hann_1d_f32(length: int) -> np.ndarray:
    n = int(length)
    if n <= 0:
        raise ValueError(f"Hann window length must be positive, got {length}")
    if n == 1:
        return np.ones((1,), dtype=np.float32)
    return np.hanning(n + 2)[1:-1].astype(np.float32)


def build_hann_window_3d_f32(shape_zyx: tuple[int, int, int], *, floor_val: float = 1e-3) -> np.ndarray:
    """Construct separable 3D float32 Hann blending weights with a small positive floor."""
    dz, dy, dx = (int(v) for v in shape_zyx)
    wz = _hann_1d_f32(dz)
    wy = _hann_1d_f32(dy)
    wx = _hann_1d_f32(dx)
    win = wz[:, None, None] * wy[None, :, None] * wx[None, None, :]
    return np.maximum(win, float(floor_val)).astype(np.float32)


def _percentile_from_u8_hist(hist_256: np.ndarray, q_pct: float) -> float:
    total = int(hist_256.sum())
    if total <= 0:
        return 0.0
    target_rank = float(np.clip(q_pct, 0.0, 100.0)) / 100.0 * float(total - 1)
    csum = np.cumsum(hist_256, dtype=np.int64)
    bin_idx = int(np.searchsorted(csum, int(math.floor(target_rank)) + 1, side="left"))
    bin_idx = min(max(bin_idx, 0), 255)
    return float(bin_idx) / 255.0


class StreamingHannVolumeRunner:
    """Two-frontier (Z x Y) 3D Hann overlap-add accumulator with strictly bounded RAM.

    Instead of allocating two float64 arrays over the full (Z, H, W) output ROI
    (which takes 24 bytes/voxel = 364.5 GB RAM on a 256 x 7703 x 7703 scroll slab),
    this runner maintains only:
      1. The active Y-band (<= eff_z x eff_y x W_roi) in float32 (backed by memmap if > ram_limit).
      2. The Z-overlap carry slices (<= (eff_z - stride_z) x H_roi x W_roi, 0 bytes when len(starts_z) == 1).
      3. The finalized quantized uint8 output volume (1 byte/voxel, backed by memmap when large).
    """

    def __init__(
        self,
        *,
        z_roi: tuple[int, int],
        yx_bounds: tuple[int, int, int, int],
        eff_shape: tuple[int, int, int],
        starts_z: Sequence[int],
        starts_y: Sequence[int],
        starts_x: Sequence[int],
        scratch_dir: str | Path | None = None,
        ram_band_limit_bytes: int = DEFAULT_RAM_BAND_LIMIT_BYTES,
        inmem_u8_voxel_limit: int = DEFAULT_INMEM_U8_VOXEL_LIMIT,
        force_memmap: bool = False,
    ) -> None:
        self.z0, self.z1 = int(z_roi[0]), int(z_roi[1])
        self.y0, self.y1, self.x0, self.x1 = (int(v) for v in yx_bounds)
        self.eff_z, self.eff_y, self.eff_x = (int(v) for v in eff_shape)
        if self.z1 <= self.z0 or self.y1 <= self.y0 or self.x1 <= self.x0:
            raise ValueError(f"Empty ROI z={z_roi} yx={yx_bounds}")

        self.starts_z = sorted(int(v) for v in starts_z)
        self.starts_y = sorted(int(v) for v in starts_y)
        self.starts_x = sorted(int(v) for v in starts_x)
        if not self.starts_z or not self.starts_y or not self.starts_x:
            raise ValueError("Tile start sequences must be non-empty")

        self.dz = self.z1 - self.z0
        self.dy = self.y1 - self.y0
        self.dx = self.x1 - self.x0
        self.out_shape = (self.dz, self.dy, self.dx)
        self.ram_band_limit_bytes = int(max(ram_band_limit_bytes, 8 * 1024 * 1024))

        base_tmp = Path(scratch_dir) if scratch_dir is not None else None
        if base_tmp is not None:
            base_tmp.mkdir(parents=True, exist_ok=True)
        self._tmp_dir_obj = tempfile.TemporaryDirectory(
            prefix="recto_stos_zroi_",
            dir=str(base_tmp) if base_tmp is not None else None,
        )
        self.work_dir = Path(self._tmp_dir_obj.name)

        total_vox = int(self.dz) * int(self.dy) * int(self.dx)
        self.used_disk_memmap = bool(force_memmap or total_vox > int(inmem_u8_voxel_limit))
        if self.used_disk_memmap:
            self.out_u8: np.ndarray = np.memmap(
                self.work_dir / "final_prob_u8.mmap",
                mode="w+",
                dtype=np.uint8,
                shape=self.out_shape,
            )
        else:
            self.out_u8 = np.zeros(self.out_shape, dtype=np.uint8)

        self._closed = False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if isinstance(self.out_u8, np.memmap):
            try:
                self.out_u8._mmap.close()  # type: ignore[attr-defined]
            except Exception:
                pass
        self.out_u8 = np.zeros((0, 0, 0), dtype=np.uint8)
        shutil.rmtree(self.work_dir, ignore_errors=True)
        try:
            self._tmp_dir_obj.cleanup()
        except Exception:
            pass

    def __enter__(self) -> StreamingHannVolumeRunner:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _alloc_f32_pair(self, tag: str, shape: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
        nbytes_pair = 2 * 4 * int(shape[0]) * int(shape[1]) * int(shape[2])
        if nbytes_pair <= self.ram_band_limit_bytes:
            return np.zeros(shape, dtype=np.float32), np.zeros(shape, dtype=np.float32)
        self.used_disk_memmap = True
        p_num = self.work_dir / f"{tag}_num.mmap"
        p_den = self.work_dir / f"{tag}_den.mmap"
        num = np.memmap(p_num, mode="w+", dtype=np.float32, shape=shape)
        den = np.memmap(p_den, mode="w+", dtype=np.float32, shape=shape)
        return num, den

    @staticmethod
    def _release_pair(pair: tuple[np.ndarray, np.ndarray] | None, work_dir: Path, tag: str) -> None:
        if pair is None:
            return
        for arr in pair:
            if isinstance(arr, np.memmap):
                try:
                    arr._mmap.close()  # type: ignore[attr-defined]
                except Exception:
                    pass
        for suffix in ("_num.mmap", "_den.mmap"):
            p = work_dir / f"{tag}{suffix}"
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass

    def run(
        self,
        eval_tile_fn: Callable[[int, int, int, int, int], np.ndarray],
    ) -> tuple[np.ndarray, StreamingVolumeStats]:
        """Execute streaming 3D Hann overlap-add across all tiles.

        `eval_tile_fn(oz, oy, ox, tile_idx, n_tiles_tot)` must return float32 probabilities
        of shape `(eff_z, eff_y, eff_x)` in `[0, 1]`.
        """
        win_3d = build_hann_window_3d_f32((self.eff_z, self.eff_y, self.eff_x))
        hist_256 = np.zeros((256,), dtype=np.int64)
        prob_max = 0.0
        n_tiles_tot = len(self.starts_z) * len(self.starts_y) * len(self.starts_x)
        tile_idx = 0

        carry_pair: tuple[np.ndarray, np.ndarray] | None = None
        carry_z0 = self.z0
        carry_dz = 0
        carry_gen = 0

        for iz, oz in enumerate(self.starts_z):
            iz0 = max(self.z0, oz)
            iz1 = min(self.z1, oz + self.eff_z)
            if iz1 <= iz0:
                continue

            act_z0 = carry_z0 if carry_dz > 0 else iz0
            act_z1 = max(iz1, carry_z0 + carry_dz)
            act_dz = act_z1 - act_z0

            if iz + 1 < len(self.starts_z):
                next_iz0 = max(self.z0, self.starts_z[iz + 1])
                flush_z1 = min(act_z1, max(act_z0, next_iz0))
            else:
                flush_z1 = act_z1

            flush_dz = flush_z1 - act_z0
            next_carry_dz = act_z1 - flush_z1

            next_carry_tag = f"zcarry_{carry_gen + 1}"
            next_carry_pair: tuple[np.ndarray, np.ndarray] | None = None
            if next_carry_dz > 0:
                next_carry_pair = self._alloc_f32_pair(next_carry_tag, (next_carry_dz, self.dy, self.dx))

            yband_tag = f"yband_{iz}"
            yband_cap = min(self.eff_y, self.dy)
            band_num, band_den = self._alloc_f32_pair(yband_tag, (act_dz, yband_cap, self.dx))
            y_carry_y0 = self.y0
            y_carry_dy = 0

            for iy, oy in enumerate(self.starts_y):
                iy0 = max(self.y0, oy)
                iy1 = min(self.y1, oy + self.eff_y)
                if iy1 <= iy0:
                    continue

                act_y0 = y_carry_y0 if y_carry_dy > 0 else iy0
                act_y1 = max(iy1, y_carry_y0 + y_carry_dy)
                act_dy = act_y1 - act_y0
                if act_dy > band_num.shape[1]:
                    new_num, new_den = self._alloc_f32_pair(f"{yband_tag}_ext_{iy}", (act_dz, act_dy, self.dx))
                    if y_carry_dy > 0:
                        new_num[:, :y_carry_dy, :] = band_num[:, :y_carry_dy, :]
                        new_den[:, :y_carry_dy, :] = band_den[:, :y_carry_dy, :]
                    self._release_pair((band_num, band_den), self.work_dir, yband_tag)
                    yband_tag = f"{yband_tag}_ext_{iy}"
                    band_num, band_den = new_num, new_den

                band_num[:, y_carry_dy:act_dy, :] = 0.0
                band_den[:, y_carry_dy:act_dy, :] = 0.0

                if carry_pair is not None and carry_dz > 0 and act_dy > y_carry_dy:
                    c_num, c_den = carry_pair
                    c_off = carry_z0 - act_z0
                    ry0 = (act_y0 + y_carry_dy) - self.y0
                    ry1 = act_y1 - self.y0
                    band_num[c_off : c_off + carry_dz, y_carry_dy:act_dy, :] += c_num[:, ry0:ry1, :]
                    band_den[c_off : c_off + carry_dz, y_carry_dy:act_dy, :] += c_den[:, ry0:ry1, :]

                lz0 = iz0 - oz
                lz1 = iz1 - oz
                bz0 = iz0 - act_z0
                bz1 = iz1 - act_z0
                ly0 = iy0 - oy
                ly1 = iy1 - oy
                by0 = iy0 - act_y0
                by1 = iy1 - act_y0

                for ox in self.starts_x:
                    tile_idx += 1
                    ix0 = max(self.x0, ox)
                    ix1 = min(self.x1, ox + self.eff_x)
                    if ix1 <= ix0:
                        continue
                    tile_prob = np.asarray(
                        eval_tile_fn(oz, oy, ox, tile_idx, n_tiles_tot),
                        dtype=np.float32,
                    )
                    lx0 = ix0 - ox
                    lx1 = ix1 - ox
                    bx0 = ix0 - self.x0
                    bx1 = ix1 - self.x0

                    w_sub = win_3d[lz0:lz1, ly0:ly1, lx0:lx1]
                    p_sub = tile_prob[lz0:lz1, ly0:ly1, lx0:lx1]
                    band_num[bz0:bz1, by0:by1, bx0:bx1] += w_sub * p_sub
                    band_den[bz0:bz1, by0:by1, bx0:bx1] += w_sub

                if iy + 1 < len(self.starts_y):
                    next_iy0 = max(self.y0, self.starts_y[iy + 1])
                    flush_y1 = min(act_y1, max(act_y0, next_iy0))
                else:
                    flush_y1 = act_y1

                f_dy = flush_y1 - act_y0
                if f_dy > 0:
                    ry0 = act_y0 - self.y0
                    ry1 = flush_y1 - self.y0
                    if flush_dz > 0:
                        num_f = band_num[:flush_dz, :f_dy, :]
                        den_f = band_den[:flush_dz, :f_dy, :]
                        prob_f = np.where(den_f > 0.0, num_f / np.maximum(den_f, 1e-12), 0.0)
                        prob_f = np.clip(prob_f, 0.0, 1.0)
                        cur_max = float(prob_f.max()) if prob_f.size > 0 else 0.0
                        if cur_max > prob_max:
                            prob_max = cur_max
                        u8_f = np.rint(prob_f * 255.0).astype(np.uint8)
                        hist_256 += np.bincount(u8_f.ravel(), minlength=256)
                        rz0 = act_z0 - self.z0
                        rz1 = flush_z1 - self.z0
                        self.out_u8[rz0:rz1, ry0:ry1, :] = u8_f

                    if next_carry_pair is not None and next_carry_dz > 0:
                        nc_num, nc_den = next_carry_pair
                        nc_num[:, ry0:ry1, :] = band_num[flush_dz:act_dz, :f_dy, :]
                        nc_den[:, ry0:ry1, :] = band_den[flush_dz:act_dz, :f_dy, :]

                rem_dy = act_y1 - flush_y1
                if rem_dy > 0:
                    tmp_n = np.array(band_num[:, f_dy:act_dy, :], copy=True)
                    tmp_d = np.array(band_den[:, f_dy:act_dy, :], copy=True)
                    band_num[:, :rem_dy, :] = tmp_n
                    band_den[:, :rem_dy, :] = tmp_d
                y_carry_y0 = flush_y1
                y_carry_dy = rem_dy

            self._release_pair((band_num, band_den), self.work_dir, yband_tag)
            if carry_pair is not None:
                self._release_pair(carry_pair, self.work_dir, f"zcarry_{carry_gen}")
            carry_pair = next_carry_pair
            carry_z0 = flush_z1
            carry_dz = next_carry_dz
            carry_gen += 1

        if carry_pair is not None:
            self._release_pair(carry_pair, self.work_dir, f"zcarry_{carry_gen}")

        if isinstance(self.out_u8, np.memmap):
            self.out_u8.flush()

        stats = StreamingVolumeStats(
            output_shape=self.out_shape,
            voxel_count=int(self.dz) * int(self.dy) * int(self.dx),
            prob_max=round(float(prob_max), 5),
            prob_p995=round(_percentile_from_u8_hist(hist_256, 99.5), 5),
            tiles_evaluated=tile_idx,
            used_disk_memmap=self.used_disk_memmap,
        )
        return self.out_u8, stats


def stream_write_bigtiff_u8(
    output_path: str | Path,
    data_u8_dhw: np.ndarray,
    *,
    bigtiff: bool | None = None,
    compression: str | None = "zlib",
) -> Path:
    """Stream a 3D uint8 volume (ndarray or memmap) slice-by-slice to TIFF / BigTIFF without full RAM load."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    if data_u8_dhw.ndim != 3:
        raise ValueError(f"Expected 3D uint8 volume for TIFF writer, got shape {data_u8_dhw.shape}")
    d, h, w = (int(v) for v in data_u8_dhw.shape)
    total_bytes = d * h * w
    use_bigtiff = bool(total_bytes >= (1 << 31)) if bigtiff is None else bool(bigtiff)

    try:
        import tifffile

        def _plane_iter() -> Iterator[np.ndarray]:
            for z in range(d):
                yield np.ascontiguousarray(data_u8_dhw[z], dtype=np.uint8)

        tifffile.imwrite(
            str(out_file),
            _plane_iter(),
            shape=(d, h, w),
            dtype=np.uint8,
            bigtiff=use_bigtiff,
            compression=compression,
            photometric="minisblack",
        )
        return out_file
    except ImportError:
        pass

    # Pure-stdlib streaming 64-bit BigTIFF (magic 43) or 32-bit Classic TIFF fallback.
    with out_file.open("wb") as fh:
        if use_bigtiff:
            fh.write(struct.pack("<2sHHHQ", b"II", 43, 8, 0, 16))
            offset = 16
            n_tags = 8
            ifd_size = 8 + n_tags * 20 + 8
            for z in range(d):
                plane = np.ascontiguousarray(data_u8_dhw[z], dtype=np.uint8).tobytes(order="C")
                data_offset = offset + ifd_size
                next_ifd = (data_offset + len(plane)) if (z + 1 < d) else 0
                tags = [
                    struct.pack("<HHQQ", 256, 16, 1, w),
                    struct.pack("<HHQQ", 257, 16, 1, h),
                    struct.pack("<HHQQ", 258, 3, 1, 8),
                    struct.pack("<HHQQ", 259, 3, 1, 1),
                    struct.pack("<HHQQ", 262, 3, 1, 1),
                    struct.pack("<HHQQ", 273, 16, 1, data_offset),
                    struct.pack("<HHQQ", 278, 16, 1, h),
                    struct.pack("<HHQQ", 279, 16, 1, len(plane)),
                ]
                fh.write(struct.pack("<Q", n_tags))
                for t_bytes in tags:
                    fh.write(t_bytes)
                fh.write(struct.pack("<Q", next_ifd))
                fh.write(plane)
                offset = data_offset + len(plane)
        else:
            fh.write(struct.pack("<2sHI", b"II", 42, 8))
            offset = 8
            n_tags = 8
            ifd_size = 2 + n_tags * 12 + 4
            for z in range(d):
                plane = np.ascontiguousarray(data_u8_dhw[z], dtype=np.uint8).tobytes(order="C")
                data_offset = offset + ifd_size
                next_ifd = (data_offset + len(plane)) if (z + 1 < d) else 0
                tags = [
                    struct.pack("<HHII", 256, 4, 1, w),
                    struct.pack("<HHII", 257, 4, 1, h),
                    struct.pack("<HHII", 258, 3, 1, 8),
                    struct.pack("<HHII", 259, 3, 1, 1),
                    struct.pack("<HHII", 262, 3, 1, 1),
                    struct.pack("<HHII", 273, 4, 1, data_offset),
                    struct.pack("<HHII", 278, 4, 1, h),
                    struct.pack("<HHII", 279, 4, 1, len(plane)),
                ]
                fh.write(struct.pack("<H", n_tags))
                for t_bytes in tags:
                    fh.write(t_bytes)
                fh.write(struct.pack("<I", next_ifd))
                fh.write(plane)
                offset = data_offset + len(plane)
    return out_file


def _downsample_2x_streaming_u8(
    cur_u8: np.ndarray,
    *,
    work_dir: Path,
    level_idx: int,
    ram_limit_bytes: int = DEFAULT_RAM_BAND_LIMIT_BYTES,
) -> np.ndarray | None:
    pz = (int(cur_u8.shape[0]) // 2) * 2
    py = (int(cur_u8.shape[1]) // 2) * 2
    px = (int(cur_u8.shape[2]) // 2) * 2
    if pz < 2 or py < 2 or px < 2:
        return None
    out_shape = (pz // 2, py // 2, px // 2)
    out_bytes = out_shape[0] * out_shape[1] * out_shape[2]
    if out_bytes <= ram_limit_bytes:
        nxt: np.ndarray = np.empty(out_shape, dtype=np.uint8)
    else:
        nxt = np.memmap(work_dir / f"pyr_lvl_{level_idx}.mmap", mode="w+", dtype=np.uint8, shape=out_shape)

    # Downsample 2 Z-slices at a time so peak RAM is 2 * H * W bytes (< 130 MB even at 8000 x 8000).
    for oz in range(out_shape[0]):
        pair_u16 = (
            cur_u8[2 * oz, :py, :px].astype(np.uint16)
            + cur_u8[2 * oz + 1, :py, :px].astype(np.uint16)
        )
        blk = pair_u16.reshape(py // 2, 2, px // 2, 2).sum(axis=(1, 3), dtype=np.uint32)
        nxt[oz] = ((blk + 4) // 8).astype(np.uint8)
    if isinstance(nxt, np.memmap):
        nxt.flush()
    return nxt


def stream_write_ome_zarr_u8(
    output_path: str | Path,
    data_u8_dhw: np.ndarray,
    *,
    voxel_um: float,
    z_roi: tuple[int, int],
    yx_origin: tuple[int, int] = (0, 0),
    overwrite: bool = False,
    levels: int = 3,
    scratch_dir: str | Path | None = None,
) -> Path:
    """Stream multiscale OME-Zarr v0.4 (128^3 chunks, zstd when installed) with bounded RAM."""
    out_dir = Path(output_path)
    if out_dir.exists() and not overwrite:
        raise FileExistsError(f"output already exists: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        import zstandard as zstd

        cctx = zstd.ZstdCompressor(level=3)
        compressor_meta: dict[str, Any] | None = {"id": "zstd", "level": 3}
    except Exception:
        cctx = None
        compressor_meta = None

    (out_dir / ".zgroup").write_text(json.dumps({"zarr_format": 2}, indent=2), encoding="utf-8")
    datasets_meta: list[dict[str, Any]] = []

    base_tmp = Path(scratch_dir) if scratch_dir is not None else None
    if base_tmp is not None:
        base_tmp.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(
        prefix="recto_stos_zarr_pyr_",
        dir=str(base_tmp) if base_tmp is not None else None,
    ) as tmp_pyr:
        pyr_dir = Path(tmp_pyr)
        cur: np.ndarray = data_u8_dhw if data_u8_dhw.dtype == np.uint8 else np.asarray(data_u8_dhw, dtype=np.uint8)
        temp_mmaps: list[np.memmap] = []
        try:
            for lvl in range(max(int(levels), 1)):
                scale = float(2**lvl) * float(voxel_um)
                datasets_meta.append(
                    {
                        "path": str(lvl),
                        "coordinateTransformations": [
                            {"type": "scale", "scale": [scale, scale, scale]},
                            {
                                "type": "translation",
                                "translation": [
                                    float(z_roi[0]) * float(voxel_um),
                                    float(yx_origin[0]) * float(voxel_um),
                                    float(yx_origin[1]) * float(voxel_um),
                                ],
                            },
                        ],
                    }
                )
                lvl_dir = out_dir / str(lvl)
                lvl_dir.mkdir(parents=True, exist_ok=True)
                shape = [int(v) for v in cur.shape]
                chunks = [min(128, max(s, 1)) for s in shape]
                zarray = {
                    "chunks": chunks,
                    "compressor": compressor_meta,
                    "dimension_separator": "/",
                    "dtype": "|u1",
                    "fill_value": 0,
                    "filters": None,
                    "order": "C",
                    "shape": shape,
                    "zarr_format": 2,
                }
                (lvl_dir / ".zarray").write_text(json.dumps(zarray, indent=2), encoding="utf-8")
                (lvl_dir / ".zattrs").write_text(
                    json.dumps({"_ARRAY_DIMENSIONS": ["z", "y", "x"]}, indent=2),
                    encoding="utf-8",
                )

                cz_s, cy_s, cx_s = chunks
                buf = np.zeros((cz_s, cy_s, cx_s), dtype=np.uint8)
                for cz in range(0, (shape[0] + cz_s - 1) // cz_s):
                    z_a, z_b = cz * cz_s, min((cz + 1) * cz_s, shape[0])
                    for cy in range(0, (shape[1] + cy_s - 1) // cy_s):
                        y_a, y_b = cy * cy_s, min((cy + 1) * cy_s, shape[1])
                        for cx in range(0, (shape[2] + cx_s - 1) // cx_s):
                            x_a, x_b = cx * cx_s, min((cx + 1) * cx_s, shape[2])
                            sub = cur[z_a:z_b, y_a:y_b, x_a:x_b]
                            if not np.any(sub):
                                continue
                            buf.fill(0)
                            buf[: sub.shape[0], : sub.shape[1], : sub.shape[2]] = sub
                            raw_bytes = buf.tobytes(order="C")
                            payload = cctx.compress(raw_bytes) if cctx is not None else raw_bytes
                            cpath = lvl_dir / str(cz) / str(cy) / str(cx)
                            cpath.parent.mkdir(parents=True, exist_ok=True)
                            cpath.write_bytes(payload)

                if lvl + 1 < levels:
                    nxt = _downsample_2x_streaming_u8(cur, work_dir=pyr_dir, level_idx=lvl + 1)
                    if nxt is None:
                        break
                    if isinstance(nxt, np.memmap):
                        temp_mmaps.append(nxt)
                    cur = nxt
        finally:
            for mm in temp_mmaps:
                try:
                    mm._mmap.close()  # type: ignore[attr-defined]
                except Exception:
                    pass

    zattrs = {
        "multiscales": [
            {
                "version": "0.4",
                "name": out_dir.stem,
                "axes": [
                    {"name": "z", "type": "space", "unit": "micrometer"},
                    {"name": "y", "type": "space", "unit": "micrometer"},
                    {"name": "x", "type": "space", "unit": "micrometer"},
                ],
                "datasets": datasets_meta,
            }
        ],
        "evaluated_z_roi": [int(z_roi[0]), int(z_roi[1])],
        "evaluated_yx_origin": [int(yx_origin[0]), int(yx_origin[1])],
        "voxel_um": float(voxel_um),
    }
    (out_dir / ".zattrs").write_text(json.dumps(zattrs, indent=2), encoding="utf-8")
    return out_dir
