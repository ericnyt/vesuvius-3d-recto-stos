# SPDX-License-Identifier: MIT
"""Standalone ScrollPrize/villa PR #2877 exact PHerc0841 (60,213-point) 9.366 um evaluator.

Reproduces the ScrollPrize/villa PR #2877 (DeepakEz) `surface_benchmark` protocol bit-for-bit
across all three held-out PHerc0841 segments (`20260220213127-w00`, `20260220214732`,
`20260221022814`; `30,905 + 18,750 + 10,558 = 60,213` strict validation points, normal offsets
`-4..+4` voxels at `9.366 um`) while strictly enforcing the 3D Ink Detection Prize rules
(`ScrollPrize/villa` PR #2912):
  - Zero mesh or surface input passed to crop inference.
  - Every prediction runs inside a single `<= 2.5 mm` (`256^3` at `9.366 um`) 3D CT crop using
    only the precomputed umbilicus file (`Exception 1`) and overlap tent blending (`Exception 2`).

Examples:
  python scripts/run_pr2877_exact_benchmark.py --self-check
  python scripts/run_pr2877_exact_benchmark.py --arms stock --out eval/pr2877_pherc0841_exact.json
"""

from __future__ import annotations

import os
import sys

os.environ["MPLBACKEND"] = "Agg"

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import struct
import tempfile
import time
from typing import Any, Callable, Sequence
import urllib.request

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if SRC_ROOT.is_dir() and str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841"
SCANS: dict[str, tuple[str, str]] = {
    "2.403um": ("20260319124803", f"{BUCKET}/volumes/20260319124803-2.403um-0.2m-77keV-masked.zarr"),
    "9.366um": ("20250821151531", f"{BUCKET}/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr"),
}
PHERC0841_9UM_VOXEL_UM = 9.366
DEFAULT_UMBILICUS_REL = Path("configs") / "umbilicus" / "PHerc0841__20250821151531.json"

SEGMENTS: tuple[str, ...] = (
    "20260220213127-w00",
    "20260220214732-auto_grown_20260220144552896",
    "20260221022814-auto_grown_20260220174252405",
)
LABELS = "ink-labels/2.403um-volume-20260319124803/20260918"
OFFSETS_9UM: tuple[int, ...] = tuple(range(-4, 5))
TILE = 104
DEFAULT_TILES: dict[str, list[list[int]]] = {
    "20260220213127-w00": [[312, 624], [416, 624], [520, 520]],
    "20260220214732-auto_grown_20260220144552896": [[520, 312], [156, 416]],
    "20260221022814-auto_grown_20260220174252405": [[208, 468]],
}
PR2877_REFERENCE_TABLE: dict[str, dict[str, float | int]] = {
    "20260220213127-w00": {
        "points": 30905,
        "ink_fraction_3dp": 0.240,
        "stos_9p366um_point": 0.503,
        "stos_9p366um_band_max": 0.495,
        "reader_v3_9p366um_render": 0.914,
    },
    "20260220214732-auto_grown_20260220144552896": {
        "points": 18750,
        "ink_fraction_3dp": 0.326,
        "stos_9p366um_point": 0.562,
        "stos_9p366um_band_max": 0.550,
        "reader_v3_9p366um_render": 0.879,
    },
    "20260221022814-auto_grown_20260220174252405": {
        "points": 10558,
        "ink_fraction_3dp": 0.236,
        "stos_9p366um_point": 0.586,
        "stos_9p366um_band_max": 0.592,
        "reader_v3_9p366um_render": 0.830,
    },
}

ARM_ALIASES: dict[str, str] = {
    "stock": "stock",
    "bridge": "stock",
}
VALID_ARMS: tuple[str, ...] = ("stock",)
LOG_EVERY_S = 30.0

try:
    from compression import zstd as _stdlib_zstd

    def _zstd_decompress(data: bytes) -> bytes:
        return _stdlib_zstd.decompress(data)

except ImportError:
    try:
        import zstandard as _zstd_pkg

        def _zstd_decompress(data: bytes) -> bytes:
            return _zstd_pkg.ZstdDecompressor().decompress(data)

    except ImportError:
        import numcodecs as _numcodecs

        def _zstd_decompress(data: bytes) -> bytes:
            return bytes(_numcodecs.Zstd().decode(data))


def _log(msg: str) -> None:
    print(f"[pr2877-bench] {msg}", file=sys.stderr, flush=True)


def _atomic_write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(text, encoding="utf-8", newline="\n")
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return path


def _http_get(url: str, byte_range: tuple[int, int] | None = None, retries: int = 4) -> bytes:
    headers = {"User-Agent": "recto-stos-pr2877-benchmark/1.0"}
    if byte_range is not None:
        lo, hi = byte_range
        headers["Range"] = f"bytes={lo}-{hi}" if lo >= 0 else f"bytes={lo}"
    last_err: Exception | None = None
    for att in range(max(1, int(retries))):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.read()
        except Exception as exc:
            last_err = exc
            if att + 1 < retries:
                time.sleep(1.5 * (2**att))
    assert last_err is not None
    raise last_err


def _download(url: str, dest: Path) -> Path:
    if not dest.is_file():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        tmp.write_bytes(_http_get(url))
        tmp.replace(dest)
    return dest


def _blosc1_decompress(buf: bytes) -> bytes:
    try:
        import blosc as _c_blosc

        return bytes(_c_blosc.decompress(buf))
    except ImportError:
        pass

    _ver, _ver_lz, flags, typesize, nbytes, blocksize, _cbytes = struct.unpack("<BBBBiii", buf[:16])
    dosplit = bool(flags & 0x10)
    domemcpy = bool(flags & 0x02)
    doshuffle = bool(flags & 0x01)
    dobitshuffle = bool(flags & 0x04)
    if domemcpy:
        return buf[16 : 16 + nbytes]

    nblocks = nbytes // blocksize
    leftover = nbytes % blocksize
    totblocks = nblocks + (1 if leftover > 0 else 0)
    bstarts = struct.unpack(f"<{totblocks}i", buf[16 : 16 + 4 * totblocks])
    out_parts: list[bytes] = []

    for bi in range(totblocks):
        bsize = leftover if (bi == nblocks and leftover > 0) else blocksize
        pos = bstarts[bi]
        if dosplit and typesize > 1 and not dobitshuffle:
            streams = []
            for _s in range(typesize):
                csz = struct.unpack("<i", buf[pos : pos + 4])[0]
                pos += 4
                if csz <= 0:
                    streams.append(b"\x00" * (bsize // typesize))
                else:
                    streams.append(_zstd_decompress(buf[pos : pos + csz]))
                    pos += csz
            dec = b"".join(streams)
        else:
            csz = struct.unpack("<i", buf[pos : pos + 4])[0]
            pos += 4
            dec = _zstd_decompress(buf[pos : pos + csz]) if csz > 0 else (b"\x00" * bsize)

        if dobitshuffle:
            elem_bytes = typesize
            n_elem = bsize // elem_bytes
            n_aligned = (n_elem // 8) * 8
            out_blk = bytearray(bsize)
            if n_aligned > 0:
                plane_bytes = n_aligned // 8
                planes = np.frombuffer(dec[: elem_bytes * 8 * plane_bytes], dtype=np.uint8).reshape(
                    elem_bytes, 8, plane_bytes
                )
                bits = np.unpackbits(planes, axis=2, bitorder="little")
                elem_u8 = np.packbits(bits.transpose(2, 0, 1), axis=2, bitorder="little").reshape(-1)
                out_blk[: n_aligned * elem_bytes] = elem_u8.tobytes()
            rem_start = n_aligned * elem_bytes
            if rem_start < bsize:
                out_blk[rem_start:] = dec[rem_start:bsize]
            dec = bytes(out_blk)
        elif doshuffle and typesize > 1:
            dec = np.frombuffer(dec, dtype=np.uint8).reshape(typesize, -1).T.reshape(-1).tobytes()
        out_parts.append(dec)
    return b"".join(out_parts)


def read_zarr_v3_sharded_2d_uint8(
    array_url: str,
    cache_path: Path,
    *,
    roi_yx: tuple[int, int, int, int] | None = None,
) -> tuple[np.ndarray, tuple[int, int]]:
    meta_file = cache_path / "zarr.json"
    if not meta_file.is_file():
        meta_file.parent.mkdir(parents=True, exist_ok=True)
        meta_file.write_bytes(_http_get(f"{array_url}/zarr.json"))
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    h_full, w_full = int(meta["shape"][0]), int(meta["shape"][1])
    outer_h, outer_w = (int(x) for x in meta["chunk_grid"]["configuration"]["chunk_shape"])
    inner_h, inner_w = (int(x) for x in meta["codecs"][0]["configuration"]["chunk_shape"])
    fill_val = int(meta.get("fill_value", 0))

    y0, y1, x0, x1 = (
        (0, h_full, 0, w_full)
        if roi_yx is None
        else (
            max(0, int(roi_yx[0])),
            min(h_full, int(roi_yx[1])),
            max(0, int(roi_yx[2])),
            min(w_full, int(roi_yx[3])),
        )
    )
    out = np.full((y1 - y0, x1 - x0), fill_val, dtype=np.uint8)
    n_iy = (outer_h + inner_h - 1) // inner_h
    n_ix = (outer_w + inner_w - 1) // inner_w
    index_nbytes = n_iy * n_ix * 16 + 4

    sy0, sy1 = y0 // outer_h, max(y1 - 1, y0) // outer_h
    sx0, sx1 = x0 // outer_w, max(x1 - 1, x0) // outer_w

    for sy in range(sy0, sy1 + 1):
        for sx in range(sx0, sx1 + 1):
            shard_url = f"{array_url}/c/{sy}/{sx}"
            idx_cache = cache_path / f"shard_{sy}_{sx}.idx"
            if not idx_cache.is_file():
                idx_cache.parent.mkdir(parents=True, exist_ok=True)
                idx_cache.write_bytes(_http_get(shard_url, (-index_nbytes, -1)))
            table = np.frombuffer(idx_cache.read_bytes()[:-4], dtype="<u8").reshape(n_iy, n_ix, 2)

            iy_lo = max(0, (y0 - sy * outer_h) // inner_h)
            iy_hi = min(n_iy - 1, (y1 - 1 - sy * outer_h) // inner_h)
            ix_lo = max(0, (x0 - sx * outer_w) // inner_w)
            ix_hi = min(n_ix - 1, (x1 - 1 - sx * outer_w) // inner_w)

            wanted = [
                (int(table[iy, ix, 0]), int(table[iy, ix, 1]), iy, ix)
                for iy in range(iy_lo, iy_hi + 1)
                for ix in range(ix_lo, ix_hi + 1)
                if int(table[iy, ix, 0]) != (1 << 64) - 1 and int(table[iy, ix, 1]) > 0
            ]
            if not wanted:
                continue
            wanted.sort()
            groups: list[list[tuple[int, int, int, int]]] = [[wanted[0]]]
            for item in wanted[1:]:
                prev_end = groups[-1][-1][0] + groups[-1][-1][1]
                if item[0] - prev_end <= 65536 and (item[0] + item[1] - groups[-1][0][0]) <= 8 * 1024 * 1024:
                    groups[-1].append(item)
                else:
                    groups.append([item])

            for grp in groups:
                g_lo = grp[0][0]
                g_hi = grp[-1][0] + grp[-1][1] - 1
                span_cache = cache_path / f"span_{sy}_{sx}_{g_lo}_{g_hi}.bin"
                if not span_cache.is_file():
                    span_cache.parent.mkdir(parents=True, exist_ok=True)
                    span_cache.write_bytes(_http_get(shard_url, (g_lo, g_hi)))
                span_bytes = span_cache.read_bytes()
                for off, nby, iy, ix in grp:
                    tile = np.frombuffer(
                        _blosc1_decompress(span_bytes[off - g_lo : off - g_lo + nby]),
                        dtype=np.uint8,
                    ).reshape(inner_h, inner_w)
                    gy0, gx0 = sy * outer_h + iy * inner_h, sx * outer_w + ix * inner_w
                    gy1, gx1 = min(h_full, gy0 + inner_h), min(w_full, gx0 + inner_w)
                    iy0_c, iy1_c = max(y0, gy0), min(y1, gy1)
                    ix0_c, ix1_c = max(x0, gx0), min(x1, gx1)
                    if iy1_c > iy0_c and ix1_c > ix0_c:
                        out[iy0_c - y0 : iy1_c - y0, ix0_c - x0 : ix1_c - x0] = tile[
                            iy0_c - gy0 : iy1_c - gy0, ix0_c - gx0 : ix1_c - gx0
                        ]
    return out, (h_full, w_full)


def fetch_mesh(segment: str, scan: str, cache_dir: Path) -> Path:
    stamp = segment.split("-")[0]
    volume_id = SCANS[scan][0]
    out = cache_dir / segment / f"mesh_{scan}.tifxyz"
    for name in ("meta.json", "x.tif", "y.tif", "z.tif"):
        _download(f"{BUCKET}/segments/{segment}/mesh/{stamp}-on-{volume_id}-{scan}.tifxyz/{name}", out / name)
    return out


def read_mesh(location: Path) -> tuple[np.ndarray, float]:
    meta = json.loads((location / "meta.json").read_text(encoding="utf-8"))
    scale_y = float(meta["scale"][0])
    xyz_f32 = np.stack([np.asarray(Image.open(location / f"{c}.tif"), dtype=np.float32) for c in ("x", "y", "z")], axis=-1)
    valid = (
        np.isfinite(xyz_f32).all(axis=-1)
        & (xyz_f32[..., 0] >= 0.0)
        & (xyz_f32[..., 1] >= 0.0)
        & (xyz_f32[..., 2] >= 0.0)
    )
    xyz_hw3 = xyz_f32.astype(np.float64)
    xyz_hw3[~valid] = np.nan
    return xyz_hw3, scale_y


def bilinear(grid_hwc: np.ndarray, fy: np.ndarray, fx: np.ndarray) -> np.ndarray:
    h_grid, w_grid = grid_hwc.shape[:2]
    y0 = np.floor(fy).astype(np.int64)
    x0 = np.floor(fx).astype(np.int64)
    inside = (y0 >= 0) & (x0 >= 0) & (y0 + 1 < h_grid) & (x0 + 1 < w_grid)
    y0 = np.clip(y0, 0, h_grid - 2)
    x0 = np.clip(x0, 0, w_grid - 2)
    wy = (fy - y0)[..., None]
    wx = (fx - x0)[..., None]
    out = (
        grid_hwc[y0, x0] * (1 - wy) * (1 - wx)
        + grid_hwc[y0 + 1, x0] * wy * (1 - wx)
        + grid_hwc[y0, x0 + 1] * (1 - wy) * wx
        + grid_hwc[y0 + 1, x0 + 1] * wy * wx
    )
    out[~inside] = np.nan
    return out


def normals(xyz_hw3: np.ndarray) -> np.ndarray:
    n_hw3 = np.cross(np.gradient(xyz_hw3, axis=1), np.gradient(xyz_hw3, axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return n_hw3 / np.linalg.norm(n_hw3, axis=-1, keepdims=True)


def roc_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Mann-Whitney ROC-AUC with half-tie ranks matching PR #2877 `surface_benchmark.py`."""
    pos = np.asarray(pos, dtype=np.float64).ravel()
    neg = np.asarray(neg, dtype=np.float64).ravel()
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    values = np.concatenate([pos, neg])
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    starts = np.r_[0, np.flatnonzero(sorted_values[1:] != sorted_values[:-1]) + 1]
    ends = np.r_[starts[1:], len(values)]
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.repeat((starts + ends + 1) / 2.0, ends - starts)
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def tile_mask(shape: tuple[int, int], tiles: Sequence[Sequence[int]]) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    for y, x in tiles:
        mask[int(y) : int(y) + TILE, int(x) : int(x) + TILE] = True
    return mask


def prepare_pr2877_pooled_queries(cache_dir: Path) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Build exact PR #2877 pooled 3-segment query array (60,213 strict points x 9 normal offsets)."""
    prepared: list[dict[str, Any]] = []
    chunks: list[np.ndarray] = []

    for seg in SEGMENTS:
        t_list = DEFAULT_TILES[seg]
        xyz24, scale24 = read_mesh(fetch_mesh(seg, "2.403um", cache_dir))
        xyz9, _scale9 = read_mesh(fetch_mesh(seg, "9.366um", cache_dir))
        h24, w24 = xyz24.shape[:2]
        h9, w9 = xyz9.shape[:2]
        iy, ix = np.meshgrid(np.arange(h24), np.arange(w24), indexing="ij")
        g9y, g9x = (iy + 0.5) * (h9 / h24) - 0.5, (ix + 0.5) * (w9 / w24) - 0.5
        xyz9_on24 = bilinear(xyz9, g9y, g9x)
        defined = np.isfinite(xyz24).all(-1) & np.isfinite(xyz9_on24).all(-1)

        t_mask_opt = tile_mask((h24, w24), t_list)
        ty, tx = np.nonzero(t_mask_opt)
        roi_yx = (
            max(0, int(np.floor(ty.min() / scale24)) - 2),
            int(np.ceil(ty.max() / scale24)) + 4,
            max(0, int(np.floor(tx.min() / scale24)) - 2),
            int(np.ceil(tx.max() / scale24)) + 4,
        )
        fetched: dict[str, np.ndarray] = {}
        hc = wc = 0
        for key in ("inklabels", "supervision", "validation"):
            url = f"{BUCKET}/segments/{seg}/{LABELS}/{key}.zarr/0"
            arr, (hc, wc) = read_zarr_v3_sharded_2d_uint8(url, cache_dir / seg / f"{key}_zarr", roi_yx=roi_yx)
            fetched[key] = arr > 0
        cy = np.clip(np.rint(iy / scale24).astype(np.int64), 0, hc - 1)
        cx = np.clip(np.rint(ix / scale24).astype(np.int64), 0, wc - 1)
        cy_loc = np.clip(cy - roi_yx[0], 0, fetched["inklabels"].shape[0] - 1)
        cx_loc = np.clip(cx - roi_yx[2], 0, fetched["inklabels"].shape[1] - 1)
        ink_hw = np.zeros((h24, w24), dtype=bool)
        sup_hw = np.zeros((h24, w24), dtype=bool)
        val_hw = np.zeros((h24, w24), dtype=bool)
        ink_hw[t_mask_opt] = fetched["inklabels"][cy_loc[t_mask_opt], cx_loc[t_mask_opt]]
        sup_hw[t_mask_opt] = fetched["supervision"][cy_loc[t_mask_opt], cx_loc[t_mask_opt]]
        val_hw[t_mask_opt] = fetched["validation"][cy_loc[t_mask_opt], cx_loc[t_mask_opt]]

        strict = sup_hw & val_hw & defined
        points_hw = strict & t_mask_opt
        nrm = normals(xyz9_on24)
        scan_points_hw = points_hw & np.isfinite(nrm).all(-1)

        valid_rc = np.argwhere(scan_points_hw)
        pts_xyz = xyz9_on24[scan_points_hw]
        nrm_xyz = nrm[scan_points_hw]
        shifted_xyz = pts_xyz[None, :, :] + np.asarray(OFFSETS_9UM, dtype=np.float64)[:, None, None] * nrm_xyz[None, :, :]
        shifted_zyx_flat = shifted_xyz[..., [2, 1, 0]].reshape(-1, 3)

        ref = PR2877_REFERENCE_TABLE[seg]
        n_pts = int(len(pts_xyz))
        ink_frac = float(ink_hw[scan_points_hw].mean())
        if n_pts != int(ref["points"]):
            raise RuntimeError(f"{seg}: expected {ref['points']} points, got {n_pts}")
        if round(ink_frac, 3) != float(ref["ink_fraction_3dp"]):
            raise RuntimeError(f"{seg}: expected ink fraction {ref['ink_fraction_3dp']}, got {ink_frac:.4f}")

        prepared.append(
            {
                "segment": seg,
                "ink_hw": ink_hw,
                "points_hw": points_hw,
                "valid_rc": valid_rc,
                "n_pts": n_pts,
            }
        )
        chunks.append(shifted_zyx_flat)

    pooled_zyx = np.concatenate(chunks, axis=0)
    total_pts = sum(int(p["n_pts"]) for p in prepared)
    if total_pts != 60213:
        raise RuntimeError(f"Expected 60,213 total points, got {total_pts}")
    return prepared, pooled_zyx


def score_flat_arm_pr2877(prepared: Sequence[dict[str, Any]], flat_probs: np.ndarray) -> dict[str, Any]:
    n_off = len(OFFSETS_9UM)
    flat_arr = np.asarray(flat_probs, dtype=np.float64)
    cursor = 0
    rows: dict[str, Any] = {}
    seg_names = [str(item["segment"]) for item in prepared]
    for item in prepared:
        seg = str(item["segment"])
        n_pts = int(item["n_pts"])
        ink_hw = item["ink_hw"]
        points_hw = item["points_hw"]
        valid_rc = item["valid_rc"]

        seg_probs_on = flat_arr[cursor : cursor + n_off * n_pts].reshape(n_off, n_pts)
        cursor += n_off * n_pts

        band_ohw = np.full((n_off, *points_hw.shape), np.nan, dtype=np.float32)
        rr, cc = valid_rc[:, 0], valid_rc[:, 1]
        band_ohw[:, rr, cc] = seg_probs_on.astype(np.float32)

        at_pt = band_ohw[OFFSETS_9UM.index(0)]
        b_max = band_ohw.max(axis=0)
        ok = points_hw & np.isfinite(at_pt) & np.isfinite(b_max)
        n_ok = int(ok.sum())
        auc_pt = roc_auc(at_pt[ok & ink_hw], at_pt[ok & ~ink_hw])
        auc_bm = roc_auc(b_max[ok & ink_hw], b_max[ok & ~ink_hw])
        ref = PR2877_REFERENCE_TABLE.get(
            seg,
            {"stos_9p366um_band_max": 0.546, "reader_v3_9p366um_render": 0.875},
        )
        rows[seg] = {
            "points": n_ok,
            "ink_fraction": round(float(ink_hw[ok].mean()), 5),
            "9.366um_at_point": round(float(auc_pt), 5),
            "9.366um_band_max": round(float(auc_bm), 5),
            "pr2877_stos_band_max": float(ref["stos_9p366um_band_max"]),
            "pr2877_reader_v3_render": float(ref["reader_v3_9p366um_render"]),
            "delta_vs_stos": round(float(auc_bm) - float(ref["stos_9p366um_band_max"]), 4),
            "per_offset_auc": {
                str(o): round(float(roc_auc(band_ohw[i][ok & ink_hw], band_ohw[i][ok & ~ink_hw])), 4)
                for i, o in enumerate(OFFSETS_9UM)
            },
        }
    mean_pt = float(np.mean([rows[s]["9.366um_at_point"] for s in seg_names]))
    mean_bm = float(np.mean([rows[s]["9.366um_band_max"] for s in seg_names]))
    return {
        "total_points": int(sum(rows[s]["points"] for s in seg_names)),
        "mean_at_point_auc": round(mean_pt, 5),
        "mean_band_max_auc": round(mean_bm, 5),
        "official_stos_9p366um_mean": {"at_point": 0.550, "band_max": 0.546, "reader_v3_render": 0.875},
        "delta_band_max_vs_stos": round(mean_bm - 0.546, 4),
        "segments": rows,
    }


def score_pooled_queries_via_cube_fn(
    query_zyx: np.ndarray,
    *,
    volume_source: Any,
    cube_infer_multiarm_fn: Callable[[np.ndarray, tuple[int, int, int]], dict[str, np.ndarray]],
    arm_names: Sequence[str],
    crop_side: int = 256,
    crop_stride: int = 192,
    global_grid: bool = True,
    label: str = "stock",
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Run crop-local (`<= 2.5 mm`) cube inference across active global-grid cubes covering `query_zyx`."""
    from scipy import ndimage
    from recto_stos.infer_3d_crop import VolumeSliceSource, tile_starts

    vol = volume_source if isinstance(volume_source, VolumeSliceSource) else VolumeSliceSource(volume_source)
    q = np.asarray(query_zyx, dtype=np.float64)
    vol_d, vol_h, vol_w = (int(v) for v in vol.shape)
    q_min = np.floor(q.min(axis=0)).astype(np.int64)
    q_max = np.ceil(q.max(axis=0)).astype(np.int64)
    lo_z, lo_y, lo_x = max(0, int(q_min[0]) - 8), max(0, int(q_min[1]) - 8), max(0, int(q_min[2]) - 8)
    hi_z, hi_y, hi_x = min(vol_d, int(q_max[0]) + 9), min(vol_h, int(q_max[1]) + 9), min(vol_w, int(q_max[2]) + 9)

    z_starts = tile_starts(lo_z, hi_z, crop_side, crop_stride, global_grid=global_grid, volume_stop=vol_d)
    y_starts = tile_starts(lo_y, hi_y, crop_side, crop_stride, global_grid=global_grid, volume_stop=vol_h)
    x_starts = tile_starts(lo_x, hi_x, crop_side, crop_stride, global_grid=global_grid, volume_stop=vol_w)

    active_cubes: list[tuple[int, int, int, np.ndarray]] = []
    for z0 in z_starts:
        z1 = min(vol_d, z0 + crop_side)
        mz = (q[:, 0] >= z0) & (q[:, 0] < z1)
        if not np.any(mz):
            continue
        for y0 in y_starts:
            y1 = min(vol_h, y0 + crop_side)
            mzy = mz & (q[:, 1] >= y0) & (q[:, 1] < y1)
            if not np.any(mzy):
                continue
            for x0 in x_starts:
                x1 = min(vol_w, x0 + crop_side)
                m = mzy & (q[:, 2] >= x0) & (q[:, 2] < x1)
                idx = np.flatnonzero(m)
                if len(idx) > 0:
                    active_cubes.append((z0, y0, x0, idx))

    _log(f"[{label}] {len(active_cubes)} active global-grid {crop_side}^3 cubes covering {len(q)} query points")

    acc_num = {a: np.zeros((len(q),), dtype=np.float64) for a in arm_names}
    acc_den = np.zeros((len(q),), dtype=np.float64)
    t_start = time.monotonic()
    last_log = t_start
    cube_secs: list[float] = []

    for ci, (z0, y0, x0, idx) in enumerate(active_cubes, start=1):
        tc0 = time.monotonic()
        z1 = min(vol_d, z0 + crop_side)
        y1 = min(vol_h, y0 + crop_side)
        x1 = min(vol_w, x0 + crop_side)
        cube_u8 = np.asarray(
            vol.read_padded_cube(z0, y0, x0, crop_side)[: z1 - z0, : y1 - y0, : x1 - x0],
            dtype=np.uint8,
        )
        sd, sh, sw = cube_u8.shape
        loc_z = np.clip(q[idx, 0] - float(z0), 0.0, float(max(0, sd - 1)))
        loc_y = np.clip(q[idx, 1] - float(y0), 0.0, float(max(0, sh - 1)))
        loc_x = np.clip(q[idx, 2] - float(x0), 0.0, float(max(0, sw - 1)))

        # PR #2912 Exception 2: overlap tent weighting toward cube interior.
        wz = np.minimum(loc_z + 1.0, float(sd) - loc_z) / max(1.0, 0.5 * sd)
        wy = np.minimum(loc_y + 1.0, float(sh) - loc_y) / max(1.0, 0.5 * sh)
        wx = np.minimum(loc_x + 1.0, float(sw) - loc_x) / max(1.0, 0.5 * sw)
        blend_w = np.clip(wz * wy * wx, 1e-3, 1.0)

        arm_vols = cube_infer_multiarm_fn(cube_u8, (z0, y0, x0))
        coords = np.vstack([loc_z, loc_y, loc_x])
        for a in arm_names:
            sampled = ndimage.map_coordinates(arm_vols[a], coords, order=1, mode="nearest")
            acc_num[a][idx] += blend_w * sampled.astype(np.float64)
        acc_den[idx] += blend_w
        cube_secs.append(time.monotonic() - tc0)

        now = time.monotonic()
        if (now - last_log) >= LOG_EVERY_S or ci == len(active_cubes):
            mean_s = float(np.mean(cube_secs))
            eta_m = mean_s * (len(active_cubes) - ci) / 60.0
            _log(f"[{label}] cube {ci}/{len(active_cubes)} | mean {mean_s:.2f}s/cube | ETA {eta_m:.1f}m")
            last_log = now

    out_flat = {
        a: np.where(acc_den > 0.0, acc_num[a] / np.maximum(acc_den, 1e-12), np.nan).astype(np.float32)
        for a in arm_names
    }
    stats = {
        "active_cubes": len(active_cubes),
        "elapsed_sec": round(time.monotonic() - t_start, 2),
        "mean_cube_sec": round(float(np.mean(cube_secs)), 3) if cube_secs else 0.0,
    }
    return out_flat, stats


def parse_arms(raw: str) -> list[str]:
    arms: list[str] = []
    for tok in str(raw).split(","):
        key = tok.strip().lower()
        if not key:
            continue
        if key not in ARM_ALIASES:
            raise ValueError(f"Unknown arm {tok!r}; allowed: {sorted(ARM_ALIASES)}")
        canon = ARM_ALIASES[key]
        if canon not in arms:
            arms.append(canon)
    if not arms:
        raise ValueError("At least one arm must be specified")
    return arms


def format_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# Exact ScrollPrize/villa PR #2877 PHerc0841 Benchmark (60,213 pts, 9.366 um)",
        "",
        f"- Generated UTC: `{report['generated_utc']}`",
        f"- Protocol: `{report['protocol']}`",
        "- Official PR #2877 `stos` 9.366 um mean: `band_max = 0.546`, `at_point = 0.550` (`reader-v3` surface render = `0.875`).",
        "",
        "| Arm | Mean Point AUC | Mean Band-Max AUC | Delta vs `stos` | w00 (`30,905`) | 214732 (`18,750`) | 022814 (`10,558`) | Cubes | Mean s/cube |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm_name, data in report.get("arms", {}).items():
        segs = data["segments"]
        st = data.get("runtime", {})
        lines.append(
            f"| `{arm_name}` | {data['mean_at_point_auc']:.4f} | **{data['mean_band_max_auc']:.4f}** | "
            f"{data['delta_band_max_vs_stos']:+.4f} | "
            f"{segs[SEGMENTS[0]]['9.366um_band_max']:.4f} | "
            f"{segs[SEGMENTS[1]]['9.366um_band_max']:.4f} | "
            f"{segs[SEGMENTS[2]]['9.366um_band_max']:.4f} | "
            f"{st.get('active_cubes', '-')} | {st.get('mean_cube_sec', '-')} |"
        )
    return "\n".join(lines) + "\n"


def _resolve_umbilicus_path(raw: str | None) -> Path:
    if raw:
        p = Path(raw)
        if not p.is_file():
            raise FileNotFoundError(f"Umbilicus file not found: {p}")
        return p.resolve()
    cand = REPO_ROOT / DEFAULT_UMBILICUS_REL
    if not cand.is_file():
        raise FileNotFoundError(f"Default PHerc0841 umbilicus file not found: {cand}")
    return cand.resolve()


def run_self_check() -> dict[str, Any]:
    """Offline deterministic CPU verification of PR #2877 scoring, umbilicus load, and crop bridge."""
    import torch
    from torch import nn
    from recto_stos import bridge_distill_3d as bd3
    from recto_stos import crop_recto_bridge as crb

    # 1. Verify Mann-Whitney ROC-AUC with ties.
    auc_ties = roc_auc(np.array([0.8, 0.5]), np.array([0.5, 0.2]))
    if not abs(auc_ties - 0.875) < 1e-9:
        raise AssertionError(f"Unexpected tie ROC-AUC: {auc_ties}")

    # 2. Verify PHerc0841 precomputed umbilicus file loads and <= 2.5 mm crop bound holds.
    umb_path = _resolve_umbilicus_path(None)
    umb0841 = crb.UmbilicusCurve.load(umb_path)
    ext_um = crb.validate_bridge_crop_shape((256, 256, 256), PHERC0841_9UM_VOXEL_UM)

    # 3. Verify pooled query cube scorer + multi-axis Poisson bridge on a synthetic crop.
    class _TinyStubReader(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input_depth = 17
            self.total_stride = 4

        def forward(self, x_b1dhw: torch.Tensor) -> torch.Tensor:
            center_2d = x_b1dhw[:, :, 5:12].amax(dim=2)
            med = center_2d.flatten(start_dim=2).median(dim=2).values[:, :, None, None]
            return (center_2d - (med + 0.20)) * 12.0

    d, h, w = 24, 48, 48
    y_c, x_c = 64.0, 24.0
    umb_syn = crb.UmbilicusCurve.from_constant_yx(y_c, x_c, z_min=0.0, z_max=100.0)
    zz, yy, xx = np.meshgrid(
        np.arange(d, dtype=np.float32),
        np.arange(h, dtype=np.float32),
        np.arange(w, dtype=np.float32),
        indexing="ij",
    )
    rad = np.hypot(y_c - yy, x_c - xx)
    sheet = 1.0 / (1.0 + np.exp((np.abs(rad - 42.0) - 2.2) / 0.45))
    stripe = ((zz >= 6) & (zz <= 18) & (np.abs(xx - 24.0) <= 4.0)).astype(np.float32)
    ink = np.exp(-0.5 * ((rad - 39.8) / 0.7) ** 2) * stripe
    ct_u8 = np.clip(np.rint(30.0 + 145.0 * sheet + 75.0 * ink), 1, 255).astype(np.uint8)

    hg, wg = 9, 13
    q_zs = np.linspace(5.0, 19.0, hg, dtype=np.float64)
    q_xs = np.linspace(14.0, 34.0, wg, dtype=np.float64)
    zg, xg = np.meshgrid(q_zs, q_xs, indexing="ij")
    yg = y_c - np.sqrt(np.maximum(39.8**2 - (x_c - xg) ** 2, 1.0))
    xyz_hw3 = np.stack([xg, yg, zg], axis=-1)
    nrm_hw3 = normals(xyz_hw3)
    pts_hw = np.isfinite(nrm_hw3).all(axis=-1)
    ink_hw = pts_hw & (zg >= 6.0) & (zg <= 18.0) & (np.abs(xg - 24.0) <= 4.0)
    valid_rc = np.argwhere(pts_hw)
    pts_xyz = xyz_hw3[pts_hw]
    nrm_xyz = nrm_hw3[pts_hw]
    shifted_xyz = pts_xyz[None, :, :] + np.asarray(OFFSETS_9UM, dtype=np.float64)[:, None, None] * nrm_xyz[None, :, :]
    pooled_zyx = shifted_xyz[..., [2, 1, 0]].reshape(-1, 3)

    stub_reader = _TinyStubReader().eval()
    arms_checked = ["stock"]

    def _infer_syn(cube_u8: np.ndarray, origin_zyx: tuple[int, int, int]) -> dict[str, np.ndarray]:
        res_s = bd3.infer_multiaxis_poisson_crop_bridge_3d(
            cube_u8,
            crop_origin_zyx=origin_zyx,
            voxel_um=PHERC0841_9UM_VOXEL_UM,
            umbilicus=umb_syn,
            reader_models=[stub_reader],
            foliation_step_vox=3.0,
            foliation_axes="auto",
            depth_offsets=(0.0,),
            leaf_batch_size=8,
            device="cpu",
        )
        return {"stock": res_s.prob_dhw}

    flat, st = score_pooled_queries_via_cube_fn(
        pooled_zyx,
        volume_source=ct_u8,
        cube_infer_multiarm_fn=_infer_syn,
        arm_names=arms_checked,
        crop_side=24,
        crop_stride=16,
        label="self_check",
    )
    prep_syn = [
        {
            "segment": SEGMENTS[0],
            "ink_hw": ink_hw,
            "points_hw": pts_hw,
            "valid_rc": valid_rc,
            "n_pts": int(len(pts_xyz)),
        }
    ]
    scores = {a: score_flat_arm_pr2877(prep_syn, flat[a])["mean_band_max_auc"] for a in arms_checked}
    if not all(np.isfinite(v) and v > 0.70 for v in scores.values()):
        raise AssertionError(f"Synthetic self-check band-max AUC too low: {scores}")

    return {
        "status": "self_check_ok",
        "pr2912_compliant": True,
        "pherc0841_umbilicus_points": int(umb0841.z_l0.size),
        "crop_extents_um_at_256": [round(v, 2) for v in ext_um],
        "arms_checked": arms_checked,
        "synthetic_band_max_auc": scores,
        "active_cubes": st["active_cubes"],
    }


def _normalize_cli_argv(argv: Sequence[str] | None) -> list[str]:
    raw = list(sys.argv[1:] if argv is None else argv)
    out: list[str] = []
    i = 0
    while i < len(raw):
        if raw[i] == "--depth-offsets" and (i + 1) < len(raw):
            out.append(f"--depth-offsets={raw[i + 1]}")
            i += 2
        else:
            out.append(raw[i])
            i += 1
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Standalone ScrollPrize/villa PR #2877 exact PHerc0841 benchmark CLI.")
    p.add_argument("--arms", type=str, default="stock", help="Comma-separated arms (default: stock).")
    p.add_argument("--volume", type=str, default=SCANS["9.366um"][1], help="PHerc0841 9.366 um OME-Zarr URL or local path.")
    p.add_argument("--umbilicus", type=str, default=None, help="Precomputed PHerc0841 umbilicus JSON/TXT path.")
    p.add_argument("--reader-models", type=str, default="argus-v3", help="Comma-separated MIT 2.5D reader IDs.")
    p.add_argument("--reader-weights", type=str, default="", help="Optional comma-separated reader blend weights.")
    p.add_argument("--stock-foliation-step", type=float, default=4.0)
    p.add_argument("--foliation-axes", type=str, default="auto")
    p.add_argument("--depth-offsets", type=str, default="0")
    p.add_argument("--leaf-batch-size", type=int, default=16)
    p.add_argument("--crop-side", type=int, default=256)
    p.add_argument("--crop-stride", type=int, default=192)
    p.add_argument(
        "--cache-dir",
        type=str,
        default=str(Path(tempfile.gettempdir()) / "recto_stos_pr2877_cache"),
        help="Local cache directory for S3 meshes, sharded labels, Zarr chunks, and MIT reader weights.",
    )
    p.add_argument("--out", type=str, default=None, help="Output JSON report path.")
    p.add_argument("--out-md", type=str, default=None, help="Optional Markdown summary output path.")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--self-check", action="store_true", help="Run offline deterministic CPU verification and exit.")
    p.add_argument("--mock-smoke", action="store_true", help="Alias for --self-check offline CPU verification.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(_normalize_cli_argv(argv))
    arms = parse_arms(args.arms)

    if args.self_check or args.mock_smoke:
        print(json.dumps(run_self_check(), indent=2), flush=True)
        return 0

    from recto_stos import crop_recto_bridge as crb

    umb_path = _resolve_umbilicus_path(args.umbilicus)
    umb = crb.UmbilicusCurve.load(umb_path)
    crop_um = crb.validate_bridge_crop_shape(
        (int(args.crop_side), int(args.crop_side), int(args.crop_side)),
        PHERC0841_9UM_VOXEL_UM,
    )

    if args.dry_run:
        payload = {
            "status": "dry_run_ok",
            "pr2912_compliant": True,
            "arms": arms,
            "volume": str(args.volume),
            "umbilicus": str(umb_path),
            "umbilicus_points": int(umb.z_l0.size),
            "crop_side_vox": int(args.crop_side),
            "crop_extents_um": [round(v, 2) for v in crop_um],
        }
        print(json.dumps(payload, indent=2), flush=True)
        return 0

    import torch
    from recto_stos import bridge_distill_3d as bd3
    from recto_stos.infer_3d_crop import VolumeSliceSource

    dev = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else str(args.device)
    cache_root = Path(args.cache_dir).resolve()
    cache_root.mkdir(parents=True, exist_ok=True)

    reader_ids = [tok.strip() for tok in str(args.reader_models).split(",") if tok.strip()]
    reader_weights = (
        [float(w) for w in str(args.reader_weights).split(",") if w.strip()]
        if str(args.reader_weights).strip()
        else None
    )
    readers_list, loaded_ids, skipped_ids = bd3.load_teacher_25d_readers(
        reader_ids,
        cache_dir=cache_root / "reader_weights",
        device=dev,
        allow_partial_fallback=False,
    )
    depth_offs = crb.parse_depth_offsets(args.depth_offsets)

    _log(f"Preparing exact PR #2877 PHerc0841 60,213-point query set on {dev} | arms={arms}")
    prepared, pooled_zyx = prepare_pr2877_pooled_queries(cache_root / "pr2877_s3_labels")
    vol_src = VolumeSliceSource(args.volume, cache_dir=cache_root / "zarr_0841_9p366um")

    report: dict[str, Any] = {
        "report_stem": Path(args.out).stem if args.out else "pr2877_pherc0841_exact",
        "protocol": "ScrollPrize/villa PR #2877 exact PHerc0841 9.366um surface_benchmark (60,213 pts, 3 segments)",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "device": dev,
        "config": {
            "arms": arms,
            "volume": str(args.volume),
            "umbilicus_json": str(umb_path),
            "readers_loaded": loaded_ids,
            "reader_weights": reader_weights,
            "readers_skipped": skipped_ids,
            "stock_foliation_step": float(args.stock_foliation_step),
            "foliation_axes": str(args.foliation_axes),
            "depth_offsets": list(depth_offs),
            "leaf_batch_size": int(args.leaf_batch_size),
            "crop_side": int(args.crop_side),
            "crop_stride": int(args.crop_stride),
            "global_grid": True,
        },
        "arms": {},
    }

    def _flush_outputs() -> None:
        report["generated_utc"] = datetime.now(timezone.utc).isoformat()
        if args.out:
            _atomic_write_text(Path(args.out), json.dumps(report, indent=2) + "\n")
        if args.out_md:
            _atomic_write_text(Path(args.out_md), format_markdown_report(report))

    if "stock" in arms:
        def _infer_stock(cube_u8: np.ndarray, origin_zyx: tuple[int, int, int]) -> dict[str, np.ndarray]:
            res = bd3.infer_multiaxis_poisson_crop_bridge_3d(
                cube_u8,
                crop_origin_zyx=origin_zyx,
                voxel_um=PHERC0841_9UM_VOXEL_UM,
                umbilicus=umb,
                reader_models=readers_list,
                reader_weights=reader_weights,
                foliation_step_vox=float(args.stock_foliation_step),
                foliation_axes=str(args.foliation_axes),
                depth_offsets=depth_offs,
                leaf_batch_size=int(args.leaf_batch_size),
                device=dev,
            )
            return {"stock": res.prob_dhw}

        flat, st = score_pooled_queries_via_cube_fn(
            pooled_zyx,
            volume_source=vol_src,
            cube_infer_multiarm_fn=_infer_stock,
            arm_names=["stock"],
            crop_side=int(args.crop_side),
            crop_stride=int(args.crop_stride),
            label="stock",
        )
        scored = score_flat_arm_pr2877(prepared, flat["stock"])
        scored["runtime"] = st
        report["arms"]["stock"] = scored
        _flush_outputs()

    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
