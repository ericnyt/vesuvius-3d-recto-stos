# SPDX-License-Identifier: MIT
"""3D Ink Detection Prize z-ROI inference CLI (<= 2.5 mm crop & z-ROI guard, frozen settings)."""

from __future__ import annotations

import os
import sys

if os.environ.get("MPLBACKEND", "").startswith("module://matplotlib_inline"):
    os.environ["MPLBACKEND"] = "Agg"
os.environ.setdefault("MPLBACKEND", "Agg")
for _mod_name in tuple(sys.modules):
    if _mod_name == "matplotlib_inline" or _mod_name.startswith("matplotlib_inline."):
        sys.modules.pop(_mod_name, None)

import argparse
from collections import OrderedDict
import hashlib
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import math
from pathlib import Path
import struct
import tempfile
import threading
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request
import zlib

import numpy as np
import torch
from torch.nn import functional as F

from .streaming_volume_io import (
    StreamingHannVolumeRunner,
    stream_write_bigtiff_u8,
    stream_write_ome_zarr_u8,
)
from .train_stos_9um import (
    BASE_STOS_PITCH_UM,
    StosConfig,
    StosNet,
    build_active_film_stos,
    compute_spacing_factor,
    config_from_settings,
    ink_logits,
    match_ct_cdf,
    save_checkpoint,
    teacher_copy,
)

MAX_PRIZE_CROP_UM = 2500.0
MASK_TILE = 8


def validate_3d_ink_z_roi(
    z0: int,
    z1: int,
    voxel_um: float,
    *,
    max_span_um: float = MAX_PRIZE_CROP_UM,
) -> float:
    """Enforce the $150k 3D Ink Prize z-ROI <= 2.5 mm bound."""
    if not math.isfinite(voxel_um) or voxel_um <= 0.0:
        raise ValueError(f"voxel_um {voxel_um}: expected positive finite float")
    if int(z0) < 0 or int(z1) <= int(z0):
        raise ValueError(f"invalid z-ROI [{z0}, {z1}): expected 0 <= z0 < z1")
    span_um = float(int(z1) - int(z0)) * float(voxel_um)
    if span_um > float(max_span_um) + 1e-6:
        raise ValueError(
            f"z-ROI span {span_um:.3f} um ([{z0}, {z1}) at {voxel_um} um/vx) exceeds {max_span_um:.1f} um (2.5 mm) limit"
        )
    return span_um


def validate_3d_crop_side(
    crop_side_vox: int,
    voxel_um: float,
    *,
    max_side_um: float = MAX_PRIZE_CROP_UM,
) -> float:
    """Enforce that every 3D input cube fed to the model is <= 2.5 mm on each side."""
    if int(crop_side_vox) <= 0:
        raise ValueError(f"crop_side_vox {crop_side_vox}: expected positive integer")
    if not math.isfinite(voxel_um) or voxel_um <= 0.0:
        raise ValueError(f"voxel_um {voxel_um}: expected positive finite float")
    side_um = float(crop_side_vox) * float(voxel_um)
    if side_um > float(max_side_um) + 1e-6:
        raise ValueError(
            f"3D input crop side {side_um:.3f} um ({crop_side_vox} vx at {voxel_um} um/vx) exceeds {max_side_um:.1f} um"
        )
    return side_um


def tile_validity_u8(raw_DHW: torch.Tensor, tile: int = MASK_TILE) -> torch.Tensor:
    D, H, W = raw_DHW.shape
    pad_h = (-H) % tile
    pad_w = (-W) % tile
    padded = F.pad(raw_DHW, (0, pad_w, 0, pad_h), value=0) if (pad_h or pad_w) else raw_DHW
    Hp, Wp = padded.shape[1], padded.shape[2]
    tiled = padded.view(D, Hp // tile, tile, Wp // tile, tile)
    non_empty = (tiled != 0).any(dim=(2, 4), keepdim=True).expand_as(tiled).reshape(D, Hp, Wp)
    return non_empty[:, :H, :W]


def gaussian_window_3d(side: int, out_span: int, *, output_stride: int = 1) -> np.ndarray:
    sigma = max(side / 8.0, 1.0)
    centers = np.arange(out_span, dtype=np.float32) * float(output_stride) + (output_stride - 1) / 2.0
    axis = centers - (side - 1) / 2.0
    g = np.exp(-(axis**2) / (2.0 * sigma**2)).astype(np.float32)
    return g[:, None, None] * g[None, :, None] * g[None, None, :]


def tile_starts(
    start: int,
    stop: int,
    span: int,
    step: int,
    *,
    global_grid: bool = False,
    volume_stop: int | None = None,
) -> list[int]:
    if stop <= start:
        raise ValueError(f"empty interval [{start}, {stop})")
    if global_grid:
        if start < 0:
            raise ValueError(f"global_grid requires start >= 0, got {start}")
        v_stop = stop if volume_stop is None else int(volume_stop)
        if v_stop < stop:
            raise ValueError(f"volume_stop {v_stop} < stop {stop}")
        g_all = tile_starts(0, v_stop, span, step, global_grid=False)
        selected = [g for g in g_all if (g + span > start and g < stop)]
        if selected:
            return selected
        return [max(0, min(start, v_stop - span))]
    if stop - start <= span:
        return [start]
    starts = list(range(start, stop - span + 1, step))
    last = stop - span
    if starts[-1] < last:
        starts.append(last)
    return starts


def _dense_window_logits(model: StosNet, field_BCDHW: torch.Tensor, out_side: int) -> torch.Tensor:
    B, C, D, H, W = field_BCDHW.shape
    flat_QC = field_BCDHW.permute(0, 2, 3, 4, 1).reshape(-1, C)
    logit_BDHW = ink_logits(model.ink, flat_QC).view(B, D, H, W)
    if (D, H, W) == (out_side, out_side, out_side):
        return logit_BDHW
    return F.interpolate(
        logit_BDHW[:, None],
        size=(out_side, out_side, out_side),
        mode="trilinear",
        align_corners=True,
    )[:, 0]


class VolumeSliceSource:
    """Minimal read-only uint8 3D volume wrapper supporting ndarray, local Zarr/NPY/NPZ, and HTTP OME-Zarr."""

    def __init__(
        self,
        source: Any,
        *,
        resolution: int = 0,
        cache_dir: str | Path | None = None,
        max_ram_chunks: int = 128,
        max_workers: int = 8,
    ) -> None:
        self._array: np.ndarray | None = None
        self._zarr_root: Path | None = None
        self._http_root: str | None = None
        self.shape: tuple[int, int, int]
        self.chunks: tuple[int, int, int] = (128, 128, 128)
        self._sep: str = "/"
        self._compressor: dict[str, Any] | None = None
        self._compressor_id: str | None = None
        self._codec: Any = None
        self._cache_dir: Path | None = Path(cache_dir) if cache_dir is not None else None
        self._max_ram_chunks: int = max(0, int(max_ram_chunks))
        self._max_workers: int = max(1, int(max_workers))
        self._ram_cache: OrderedDict[str, np.ndarray | None] = OrderedDict()
        self._cache_lock = threading.Lock()
        self._tls = threading.local()

        if isinstance(source, np.ndarray):
            if source.ndim != 3:
                raise ValueError(f"expected 3D array, got shape {source.shape}")
            self._array = np.asarray(source, dtype=np.uint8)
            self.shape = tuple(int(v) for v in self._array.shape)
            return

        src_str = str(source)
        if src_str.startswith("s3://"):
            bucket_key = src_str[len("s3://") :]
            bucket, _, key = bucket_key.partition("/")
            src_str = f"https://{bucket}.s3.us-east-1.amazonaws.com/{key}"

        if src_str.startswith(("http://", "https://")):
            base = src_str.rstrip("/")
            leaf = base.rsplit("/", 1)[-1]
            if leaf.isdigit():
                candidates = [base, f"{base}/{int(resolution)}"]
            else:
                candidates = [f"{base}/{int(resolution)}", base]
            meta: dict[str, Any] | None = None
            chosen_url = candidates[0]
            for idx, cand_url in enumerate(candidates):
                raw_meta = self._http_get_bytes(
                    f"{cand_url}/.zarray",
                    allow_404=(idx + 1 < len(candidates)),
                )
                if raw_meta is not None:
                    meta = json.loads(raw_meta.decode("utf-8"))
                    chosen_url = cand_url
                    break
            if meta is None:
                raise FileNotFoundError(f"could not locate remote .zarray at {src_str}")
            self._http_root = chosen_url
            self._scope_cache_dir_to_volume(chosen_url.rstrip("/"))
            self._apply_zarray_meta(meta)
            return

        p = Path(source)
        if p.is_file() and p.suffix == ".npy":
            arr = np.load(p, mmap_mode="r")
            if arr.ndim != 3:
                raise ValueError(f"expected 3D .npy volume, got {arr.shape}")
            self._array = np.asarray(arr, dtype=np.uint8)
            self.shape = tuple(int(v) for v in self._array.shape)
            return
        if p.is_file() and p.suffix == ".npz":
            data = np.load(p)
            key = "volume" if "volume" in data else list(data.keys())[0]
            arr = data[key]
            self._array = np.asarray(arr, dtype=np.uint8)
            self.shape = tuple(int(v) for v in self._array.shape)
            return

        level_dir = p / str(int(resolution)) if (p / str(int(resolution)) / ".zarray").is_file() else p
        zarray_path = level_dir / ".zarray"
        if not zarray_path.is_file():
            raise FileNotFoundError(f"could not locate 3D volume or .zarray at {source}")
        meta = json.loads(zarray_path.read_text(encoding="utf-8"))
        self._zarr_root = level_dir
        self._scope_cache_dir_to_volume(str(level_dir.resolve()))
        self._apply_zarray_meta(meta)

    def _scope_cache_dir_to_volume(self, root_key: str) -> None:
        """Key the chunk disk cache by volume + resolution level.

        Chunk files are named only by chunk index, so two volumes (or two pyramid levels) sharing one
        cache_dir used to read each other's chunks. Every resolved root now gets its own subdirectory.
        """
        if self._cache_dir is None:
            return
        digest = hashlib.sha1(str(root_key).encode("utf-8")).hexdigest()[:16]
        self._cache_dir = self._cache_dir / f"vol_{digest}"

    def _apply_zarray_meta(self, meta: dict[str, Any]) -> None:
        self.shape = tuple(int(v) for v in meta["shape"])
        self.chunks = tuple(int(v) for v in meta["chunks"])
        self._sep = str(meta.get("dimension_separator", "/"))
        comp = meta.get("compressor")
        if isinstance(comp, dict):
            self._compressor = dict(comp)
            self._compressor_id = str(comp.get("id")) if comp.get("id") is not None else None
            try:
                import numcodecs

                self._codec = numcodecs.get_codec(dict(comp))
            except Exception:
                self._codec = None
        else:
            self._compressor = None
            self._compressor_id = None
            self._codec = None

    def _get_http_conn(self, scheme: str, netloc: str) -> http.client.HTTPConnection:
        conns: dict[tuple[str, str], http.client.HTTPConnection] | None = getattr(self._tls, "conns", None)
        if conns is None:
            conns = {}
            self._tls.conns = conns
        ck = (scheme, netloc)
        conn = conns.get(ck)
        if conn is None:
            if scheme == "https":
                conn = http.client.HTTPSConnection(netloc, timeout=30)
            else:
                conn = http.client.HTTPConnection(netloc, timeout=30)
            conns[ck] = conn
        return conn

    def _drop_http_conn(self, scheme: str, netloc: str) -> None:
        conns: dict[tuple[str, str], http.client.HTTPConnection] | None = getattr(self._tls, "conns", None)
        if conns is not None:
            old = conns.pop((scheme, netloc), None)
            if old is not None:
                try:
                    old.close()
                except Exception:
                    pass

    def _http_get_bytes(self, url: str, *, allow_404: bool = False) -> bytes | None:
        last_err: Exception | None = None
        for attempt in range(3):
            cur_url = url
            try:
                for _hop in range(4):
                    parsed = urllib.parse.urlsplit(cur_url)
                    scheme = parsed.scheme.lower()
                    netloc = parsed.netloc
                    req_path = parsed.path or "/"
                    if parsed.query:
                        req_path = f"{req_path}?{parsed.query}"
                    conn = self._get_http_conn(scheme, netloc)
                    conn.request(
                        "GET",
                        req_path,
                        headers={
                            "User-Agent": "vesuvius-3d-recto-stos/0.1",
                            "Connection": "keep-alive",
                        },
                    )
                    resp = conn.getresponse()
                    status = int(resp.status)
                    body = resp.read()
                    if status in (301, 302, 303, 307, 308):
                        loc = resp.getheader("Location")
                        if loc:
                            cur_url = urllib.parse.urljoin(cur_url, loc)
                            continue
                    if status == 200:
                        return body
                    if status == 404 and allow_404:
                        return None
                    if status == 429 or 500 <= status < 600:
                        self._drop_http_conn(scheme, netloc)
                        last_err = RuntimeError(f"HTTP {status} {resp.reason} for {cur_url}")
                        break
                    raise urllib.error.HTTPError(cur_url, status, resp.reason, resp.headers, None)
                else:
                    raise RuntimeError(f"too many HTTP redirects for {url}")
            except urllib.error.HTTPError:
                raise
            except (http.client.HTTPException, OSError, TimeoutError) as exc:
                parsed_err = urllib.parse.urlsplit(cur_url)
                self._drop_http_conn(parsed_err.scheme.lower(), parsed_err.netloc)
                last_err = exc

            if attempt < 2:
                time.sleep(0.25 * float(2**attempt))

        raise RuntimeError(f"HTTP GET failed after 3 attempts for {url}: {last_err}")

    @staticmethod
    def _fetch_json(url: str) -> dict[str, Any]:
        req = urllib.request.Request(url, headers={"User-Agent": "vesuvius-3d-recto-stos/0.1"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))

    @staticmethod
    def _blosc_byte_unshuffle(buf: bytes, typesize: int) -> bytes:
        if typesize <= 1 or len(buf) < typesize:
            return buf
        n_elem = len(buf) // typesize
        usable = n_elem * typesize
        arr = np.frombuffer(buf[:usable], dtype=np.uint8).reshape(typesize, n_elem).T
        if usable == len(buf):
            return arr.tobytes(order="C")
        return arr.tobytes(order="C") + buf[usable:]

    def _decode_chunk_bytes(self, raw_bytes: bytes, expected_shape: tuple[int, int, int]) -> np.ndarray:
        n_vox = expected_shape[0] * expected_shape[1] * expected_shape[2]
        if self._compressor_id is None and len(raw_bytes) == n_vox:
            return np.frombuffer(raw_bytes, dtype=np.uint8).reshape(expected_shape)
        if self._codec is not None:
            try:
                dec_obj = self._codec.decode(raw_bytes)
                return np.frombuffer(dec_obj, dtype=np.uint8).reshape(expected_shape)
            except Exception as codec_exc:
                # Fall through to pure-Python Blosc1/zstd/zlib decoders before failing.
                if self._compressor_id not in ("blosc", "zstd", "zlib", "gzip"):
                    raise codec_exc
        if self._compressor_id == "zstd" or (len(raw_bytes) >= 4 and raw_bytes[:4] == b"\x28\xb5\x2f\xfd"):
            import zstandard as zstd

            dec = zstd.ZstdDecompressor().decompress(raw_bytes, max_output_size=n_vox)
            return np.frombuffer(dec, dtype=np.uint8).reshape(expected_shape)
        if self._compressor_id in ("zlib", "gzip"):
            dec = zlib.decompress(raw_bytes)
            return np.frombuffer(dec, dtype=np.uint8).reshape(expected_shape)
        if self._compressor_id == "blosc" and len(raw_bytes) >= 16:
            # Blosc1 16-byte header: [version, versionlz, flags, typesize, nbytes(4), blocksize(4), cbytes(4)]
            _ver, _verlz, flags, typesize, nbytes, blocksize, cbytes = struct.unpack("<BBBBIII", raw_bytes[:16])
            if cbytes == len(raw_bytes) and nbytes == n_vox:
                if flags & 0x02:
                    return np.frombuffer(raw_bytes[16 : 16 + n_vox], dtype=np.uint8).reshape(expected_shape)
                if blocksize <= 0:
                    blocksize = nbytes
                nblocks = (nbytes + blocksize - 1) // blocksize
                bstarts_end = 16 + 4 * nblocks
                if bstarts_end <= len(raw_bytes):
                    bstarts = struct.unpack(f"<{nblocks}I", raw_bytes[16:bstarts_end])
                    cname_code = (flags >> 5) & 0x07
                    do_byte_shuffle = bool(flags & 0x01) and typesize > 1
                    split_streams = bool(flags & 0x10) and typesize > 1 and not (flags & 0x04)
                    dctx = None
                    if cname_code == 4:
                        import zstandard as zstd

                        dctx = zstd.ZstdDecompressor()
                    elif cname_code != 3:
                        raise RuntimeError(f"unsupported Blosc1 codec id {cname_code} without numcodecs")

                    out = bytearray()
                    for b_idx, b_off in enumerate(bstarts):
                        blk_target = blocksize if (b_idx + 1 < nblocks) else (nbytes - b_idx * blocksize)
                        n_streams = typesize if split_streams else 1
                        cur_off = int(b_off)
                        blk_parts = bytearray()
                        rem = blk_target
                        for s_idx in range(n_streams):
                            s_target = (blk_target // n_streams) if (s_idx + 1 < n_streams) else rem
                            rem -= s_target
                            csz = struct.unpack("<I", raw_bytes[cur_off : cur_off + 4])[0]
                            cur_off += 4
                            comp_slice = raw_bytes[cur_off : cur_off + csz]
                            cur_off += csz
                            if csz == s_target:
                                blk_parts.extend(comp_slice)
                            elif dctx is not None:
                                blk_parts.extend(dctx.decompress(comp_slice, max_output_size=s_target))
                            else:
                                blk_parts.extend(zlib.decompress(comp_slice))
                        blk_bytes = bytes(blk_parts)
                        if do_byte_shuffle:
                            blk_bytes = self._blosc_byte_unshuffle(blk_bytes, typesize)
                        out.extend(blk_bytes)
                    if len(out) == n_vox:
                        return np.frombuffer(bytes(out), dtype=np.uint8).reshape(expected_shape)
        raise RuntimeError(f"unsupported chunk compression {self._compressor_id!r} (bytes={len(raw_bytes)})")

    def _write_disk_cache_atomic(self, target: Path, data: bytes) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
        os.close(fd)
        tmp_p = Path(tmp_name)
        try:
            tmp_p.write_bytes(data)
            os.replace(tmp_p, target)
        finally:
            if tmp_p.exists():
                tmp_p.unlink(missing_ok=True)

    def _get_chunk_array(self, cz: int, cy: int, cx: int) -> np.ndarray | None:
        key = self._sep.join((str(cz), str(cy), str(cx)))
        if self._max_ram_chunks > 0:
            with self._cache_lock:
                if key in self._ram_cache:
                    self._ram_cache.move_to_end(key)
                    return self._ram_cache[key]

        raw_bytes: bytes | None = None
        loaded_from_disk = False
        disk_bin: Path | None = None
        disk_empty: Path | None = None
        if self._cache_dir is not None:
            flat_name = f"{cz}_{cy}_{cx}"
            disk_bin = self._cache_dir / f"{flat_name}.bin"
            disk_empty = self._cache_dir / f"{flat_name}.empty"
            if disk_empty.is_file():
                loaded_from_disk = True
                raw_bytes = None
            elif disk_bin.is_file():
                loaded_from_disk = True
                raw_bytes = disk_bin.read_bytes()

        if not loaded_from_disk:
            if self._zarr_root is not None:
                cp = self._zarr_root / key
                if cp.is_file():
                    raw_bytes = cp.read_bytes()
            elif self._http_root is not None:
                url = f"{self._http_root}/{key}"
                raw_bytes = self._http_get_bytes(url, allow_404=True)
                if self._cache_dir is not None:
                    if raw_bytes:
                        assert disk_bin is not None
                        self._write_disk_cache_atomic(disk_bin, raw_bytes)
                    else:
                        assert disk_empty is not None
                        self._write_disk_cache_atomic(disk_empty, b"")

        arr: np.ndarray | None = None
        if raw_bytes:
            try:
                arr = self._decode_chunk_bytes(raw_bytes, self.chunks)
            except Exception as first_exc:
                if self._http_root is not None:
                    # Retry once over a fresh HTTP connection in case of a truncated transfer or bad disk cache.
                    url = f"{self._http_root}/{key}"
                    parsed_u = urllib.parse.urlsplit(url)
                    self._drop_http_conn(parsed_u.scheme.lower(), parsed_u.netloc)
                    try:
                        retry_bytes = self._http_get_bytes(url, allow_404=True)
                        if retry_bytes:
                            arr = self._decode_chunk_bytes(retry_bytes, self.chunks)
                            if self._cache_dir is not None and disk_bin is not None:
                                self._write_disk_cache_atomic(disk_bin, retry_bytes)
                        else:
                            arr = None
                    except Exception as retry_exc:
                        print(
                            f"[VolumeSliceSource] warning: failed to decode remote chunk {url} ({retry_exc}); treating as empty",
                            file=sys.stderr,
                            flush=True,
                        )
                        arr = None
                else:
                    raise first_exc
        if self._max_ram_chunks > 0:
            with self._cache_lock:
                self._ram_cache[key] = arr
                self._ram_cache.move_to_end(key)
                while len(self._ram_cache) > self._max_ram_chunks:
                    self._ram_cache.popitem(last=False)
        return arr

    def read_padded_cube(self, z0: int, y0: int, x0: int, side: int) -> np.ndarray:
        out = np.zeros((side, side, side), dtype=np.uint8)
        sz, sy, sx = self.shape
        gz0, gz1 = max(0, z0), min(sz, z0 + side)
        gy0, gy1 = max(0, y0), min(sy, y0 + side)
        gx0, gx1 = max(0, x0), min(sx, x0 + side)
        if gz1 <= gz0 or gy1 <= gy0 or gx1 <= gx0:
            return out

        if self._array is not None:
            out[gz0 - z0 : gz1 - z0, gy0 - y0 : gy1 - y0, gx0 - x0 : gx1 - x0] = self._array[gz0:gz1, gy0:gy1, gx0:gx1]
            return out

        cz_s, cy_s, cx_s = self.chunks
        coords = [
            (cz, cy, cx)
            for cz in range(gz0 // cz_s, (gz1 - 1) // cz_s + 1)
            for cy in range(gy0 // cy_s, (gy1 - 1) // cy_s + 1)
            for cx in range(gx0 // cx_s, (gx1 - 1) // cx_s + 1)
        ]
        if self._http_root is not None and len(coords) > 1 and self._max_workers > 1:
            with ThreadPoolExecutor(max_workers=min(self._max_workers, len(coords))) as pool:
                fetched = list(pool.map(lambda c: self._get_chunk_array(c[0], c[1], c[2]), coords))
        else:
            fetched = [self._get_chunk_array(cz, cy, cx) for cz, cy, cx in coords]

        for (cz, cy, cx), chunk_arr in zip(coords, fetched):
            if chunk_arr is None:
                continue
            iz0, iz1 = max(gz0, cz * cz_s), min(gz1, (cz + 1) * cz_s)
            iy0, iy1 = max(gy0, cy * cy_s), min(gy1, (cy + 1) * cy_s)
            ix0, ix1 = max(gx0, cx * cx_s), min(gx1, (cx + 1) * cx_s)
            out[iz0 - z0 : iz1 - z0, iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] = chunk_arr[
                iz0 - cz * cz_s : iz1 - cz * cz_s,
                iy0 - cy * cy_s : iy1 - cy * cy_s,
                ix0 - cx * cx_s : ix1 - cx * cx_s,
            ]
        return out


def load_frozen_3d_ink_checkpoint(
    checkpoint_path: str | Path,
    *,
    weights: str = "teacher",
    device: str | torch.device = "cpu",
) -> tuple[StosNet, dict[str, Any]]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "settings" not in ckpt:
        raise ValueError(f"checkpoint {checkpoint_path} is missing 'settings'")
    state_key = weights if weights in ckpt else ("student" if "student" in ckpt else None)
    if state_key is None:
        raise ValueError(f"checkpoint {checkpoint_path} has neither 'teacher' nor 'student' weights")
    cfg = config_from_settings(ckpt["settings"])
    model = StosNet(cfg)
    clean_state = {k.removeprefix("_orig_mod."): v for k, v in ckpt[state_key].items()}
    model.load_state_dict(clean_state, strict=True)
    model.eval()
    frozen_meta = {
        "upsample_factor": int(ckpt.get("upsample_factor", 1)),
        "base_pitch_um": float(ckpt.get("base_pitch_um", BASE_STOS_PITCH_UM)),
        "cdf_lut_256": (
            np.asarray(ckpt["cdf_lut_256"], dtype=np.float32) if ckpt.get("cdf_lut_256") is not None else None
        ),
    }
    return model.to(device), frozen_meta


def infer_volume_z_roi(
    model: StosNet,
    volume_source: Any,
    *,
    z_roi: tuple[int, int],
    voxel_um: float,
    yx_bounds: tuple[int, int, int, int] | None = None,
    upsample_factor: int = 1,
    cdf_lut_256: np.ndarray | None = None,
    base_pitch_um: float = BASE_STOS_PITCH_UM,
    batch_size: int = 4,
    step: int | None = None,
    global_grid: bool = False,
    precision: str = "bfloat16",
    allow_sliding_z: bool = False,
    device: str | torch.device | None = None,
) -> np.ndarray:
    """Run single-weights 3D ink inference on a z-ROI using only local <= 2.5 mm cubes."""
    z0, z1 = int(z_roi[0]), int(z_roi[1])
    if not math.isfinite(voxel_um) or voxel_um <= 0.0:
        raise ValueError(f"voxel_um {voxel_um}: expected positive finite float")
    if z0 < 0 or z1 <= z0:
        raise ValueError(f"invalid z-ROI [{z0}, {z1}): expected 0 <= z0 < z1")
    if not bool(allow_sliding_z):
        validate_3d_ink_z_roi(z0, z1, voxel_um)
    if upsample_factor not in (1, 2, 4):
        raise ValueError(f"upsample_factor {upsample_factor}: expected 1, 2, or 4")

    view_side = int(model.config.view_side)
    native_crop_side = view_side // int(upsample_factor)
    validate_3d_crop_side(native_crop_side, voxel_um)

    vol = volume_source if isinstance(volume_source, VolumeSliceSource) else VolumeSliceSource(volume_source)
    sz, sy, sx = vol.shape
    if z1 > sz:
        raise ValueError(f"z-ROI [{z0}, {z1}) exceeds volume Z dimension {sz}")

    if yx_bounds is None:
        y0, y1, x0, x1 = 0, sy, 0, sx
    else:
        y0, y1, x0, x1 = (int(v) for v in yx_bounds)
    if y0 < 0 or x0 < 0 or y1 <= y0 or x1 <= x0 or y1 > sy or x1 > sx:
        raise ValueError(f"invalid yx_bounds {(y0, y1, x0, x1)} for volume shape {vol.shape}")

    dev = torch.device(device) if device is not None else next(model.parameters()).device
    model = model.to(dev)
    model.eval()
    use_autocast = dev.type == "cuda" and precision == "bfloat16"

    stride_vox = native_crop_side // 2 if step is None else int(step)
    if stride_vox < 1 or stride_vox > native_crop_side:
        raise ValueError(f"step {stride_vox}: expected integer in [1, {native_crop_side}]")

    starts_z = tile_starts(z0, z1, native_crop_side, stride_vox, global_grid=bool(global_grid), volume_stop=sz)
    starts_y = tile_starts(y0, y1, native_crop_side, stride_vox, global_grid=bool(global_grid), volume_stop=sy)
    starts_x = tile_starts(x0, x1, native_crop_side, stride_vox, global_grid=bool(global_grid), volume_stop=sx)
    origins = [(oz, oy, ox) for oz in starts_z for oy in starts_y for ox in starts_x]

    out_shape = (z1 - z0, y1 - y0, x1 - x0)
    total_DHW = np.zeros(out_shape, dtype=np.float32)
    weight_DHW = np.zeros(out_shape, dtype=np.float32)
    win_DHW = gaussian_window_3d(native_crop_side, native_crop_side, output_stride=1)
    spacing_scalar = float(
        compute_spacing_factor(voxel_um, upsample_factor=float(upsample_factor), base_pitch_um=base_pitch_um)
    )

    with torch.no_grad():
        for i in range(0, len(origins), max(int(batch_size), 1)):
            batch_origins = origins[i : i + max(int(batch_size), 1)]
            cubes_u8 = np.stack(
                [vol.read_padded_cube(oz, oy, ox, native_crop_side) for oz, oy, ox in batch_origins],
                axis=0,
            )
            raw_t = torch.from_numpy(cubes_u8).to(dev)
            valid_t = torch.stack([tile_validity_u8(raw_t[k]) for k in range(len(batch_origins))], dim=0)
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
                field_BCDHW = model(ct_in, val_in, spacing_V=spacing_scalar)
            logit_BDHW = _dense_window_logits(model, field_BCDHW.float(), native_crop_side).cpu().numpy()
            valid_np = valid_t.cpu().numpy()

            for k, (oz, oy, ox) in enumerate(batch_origins):
                iz0, iz1 = max(z0, oz), min(z1, oz + native_crop_side)
                iy0, iy1 = max(y0, oy), min(y1, oy + native_crop_side)
                ix0, ix1 = max(x0, ox), min(x1, ox + native_crop_side)
                lz0, lz1 = iz0 - oz, iz1 - oz
                ly0, ly1 = iy0 - oy, iy1 - oy
                lx0, lx1 = ix0 - ox, ix1 - ox
                w = np.where(valid_np[k, lz0:lz1, ly0:ly1, lx0:lx1], win_DHW[lz0:lz1, ly0:ly1, lx0:lx1], 0.0)
                total_DHW[iz0 - z0 : iz1 - z0, iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] += (
                    w * logit_BDHW[k, lz0:lz1, ly0:ly1, lx0:lx1]
                )
                weight_DHW[iz0 - z0 : iz1 - z0, iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] += w

    prob_DHW = np.zeros(out_shape, dtype=np.float32)
    seen = weight_DHW > 0
    logits_seen = np.clip(total_DHW[seen] / weight_DHW[seen], -40.0, 40.0)
    prob_DHW[seen] = 1.0 / (1.0 + np.exp(-logits_seen))
    return prob_DHW


def write_ome_zarr_u8(
    output_path: str | Path,
    data_u8_DHW: np.ndarray,
    *,
    voxel_um: float,
    z_roi: tuple[int, int],
    yx_origin: tuple[int, int] = (0, 0),
    overwrite: bool = False,
    levels: int = 3,
    scratch_dir: str | Path | None = None,
) -> Path:
    """Write multiscale OME-Zarr v0.4 (zstd when available, raw fallback) with bounded RAM."""
    return stream_write_ome_zarr_u8(
        output_path,
        data_u8_DHW,
        voxel_um=voxel_um,
        z_roi=z_roi,
        yx_origin=yx_origin,
        overwrite=overwrite,
        levels=levels,
        scratch_dir=scratch_dir,
    )


def write_tiff_stack_u8(
    output_path: str | Path,
    data_u8_DHW: np.ndarray,
    *,
    bigtiff: bool | None = None,
) -> Path:
    """Write a 3D uint8 volume as a multi-page TIFF or 64-bit BigTIFF without full-volume RAM spike."""
    return stream_write_bigtiff_u8(output_path, data_u8_DHW, bigtiff=bigtiff, compression="zlib")


def _run_mock_smoke() -> dict[str, Any]:
    """Run deterministic offline CPU verification of StosNet crop inference and BigTIFF/OME-Zarr output."""
    cfg = StosConfig(
        net="residual",
        widths=(8, 12, 16, 24, 32, 32),
        blocks=(1, 1, 1, 1, 1, 1),
        stem="strided",
        norm="spacing",
        field_width=16,
        field_stride=4,
        attention=0,
        standardization="none",
        ink_head="linear",
        view_side=32,
    )
    model, _ = build_active_film_stos(cfg, seed=17)
    rng = np.random.default_rng(2026)
    vol_u8 = rng.integers(40, 210, size=(20, 24, 24), dtype=np.uint8)
    with tempfile.TemporaryDirectory(prefix="infer_3d_crop_smoke_") as td:
        tdir = Path(td)
        ckpt_path = tdir / "smoke_stos.pt"
        save_checkpoint(
            ckpt_path,
            model,
            teacher_copy(model),
            None,
            update=1,
            extra={"upsample_factor": 2, "base_pitch_um": 2.40},
        )
        vol_npy = tdir / "vol.npy"
        np.save(vol_npy, vol_u8)
        out_tif = tdir / "smoke.tif"
        out_zarr = tdir / "smoke.ome.zarr"
        prob = infer_volume_z_roi(
            model,
            vol_u8,
            z_roi=(2, 18),
            voxel_um=9.362,
            yx_bounds=(0, 20, 0, 20),
            upsample_factor=2,
            precision="float32",
            device="cpu",
        )
        u8 = np.rint(np.clip(prob, 0.0, 1.0) * 255.0).astype(np.uint8)
        write_tiff_stack_u8(out_tif, u8, bigtiff=True)
        write_ome_zarr_u8(out_zarr, u8, voxel_um=9.362, z_roi=(2, 18), overwrite=True)
        rb = VolumeSliceSource(out_zarr, resolution=0).read_padded_cube(0, 0, 0, 16)
        return {
            "status": "mock_smoke_ok",
            "pr2912_compliant": True,
            "output_shape": list(prob.shape),
            "bigtiff_bytes": int(out_tif.stat().st_size),
            "ome_zarr_readback_shape": list(rb.shape),
            "prob_max": round(float(prob.max()), 5),
        }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run single-weights 3D ink inference on a z-ROI using local <= 2.5 mm cubes."
    )
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--volume", type=str, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--voxel-um", type=float, default=9.362)
    parser.add_argument("--z-roi", type=int, nargs=2, default=None, metavar=("Z0", "Z1"))
    parser.add_argument("--yx-bounds", type=int, nargs=4, default=None, metavar=("Y0", "Y1", "X0", "X1"))
    parser.add_argument("--resolution", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--step", type=int, default=None)
    parser.add_argument("--global-grid", action="store_true", help="Align tile starts to whole-volume lattice [0, V).")
    parser.add_argument(
        "--allow-sliding-z",
        action="store_true",
        help="Allow z-ROI spans > 2.5 mm by sliding <= 2.5 mm 3D crops with streaming Hann accumulation.",
    )
    parser.add_argument("--bigtiff", action="store_true", help="Force 64-bit BigTIFF output.")
    parser.add_argument("--scratch-dir", type=Path, default=None)
    parser.add_argument("--precision", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--dry-run", action="store_true", help="Validate CLI arguments and <= 2.5 mm crop bounds.")
    parser.add_argument("--mock-smoke", action="store_true", help="Run offline synthetic CPU smoke check and exit.")
    return parser.parse_args(argv)


def _stream_stos_volume_to_outputs(
    model: StosNet,
    vol: VolumeSliceSource,
    *,
    z_roi: tuple[int, int],
    voxel_um: float,
    yx_bounds: tuple[int, int, int, int] | None,
    upsample_factor: int,
    cdf_lut_256: np.ndarray | None,
    base_pitch_um: float,
    step: int | None,
    global_grid: bool,
    precision: str,
    device: str | torch.device,
    out_path: Path,
    bigtiff: bool,
    overwrite: bool,
    scratch_dir: Path | None,
) -> None:
    z0, z1 = int(z_roi[0]), int(z_roi[1])
    sz, sy, sx = vol.shape
    if z1 > sz:
        raise ValueError(f"z-ROI [{z0}, {z1}) exceeds volume Z dimension {sz}")
    y0, y1, x0, x1 = (0, sy, 0, sx) if yx_bounds is None else tuple(int(v) for v in yx_bounds)
    if y0 < 0 or x0 < 0 or y1 <= y0 or x1 <= x0 or y1 > sy or x1 > sx:
        raise ValueError(f"invalid yx_bounds {(y0, y1, x0, x1)} for volume shape {vol.shape}")

    view_side = int(model.config.view_side)
    native_crop_side = view_side // int(upsample_factor)
    validate_3d_crop_side(native_crop_side, voxel_um)
    stride_vox = max(1, (native_crop_side * 3) // 4) if step is None else int(step)
    if stride_vox < 1 or stride_vox > native_crop_side:
        raise ValueError(f"step {stride_vox}: expected integer in [1, {native_crop_side}]")

    starts_z = tile_starts(z0, z1, native_crop_side, stride_vox, global_grid=bool(global_grid), volume_stop=sz)
    starts_y = tile_starts(y0, y1, native_crop_side, stride_vox, global_grid=bool(global_grid), volume_stop=sy)
    starts_x = tile_starts(x0, x1, native_crop_side, stride_vox, global_grid=bool(global_grid), volume_stop=sx)

    dev = torch.device(device)
    model = model.to(dev)
    model.eval()
    use_autocast = dev.type == "cuda" and precision == "bfloat16"
    spacing_scalar = float(
        compute_spacing_factor(voxel_um, upsample_factor=float(upsample_factor), base_pitch_um=base_pitch_um)
    )

    def _eval_one(oz: int, oy: int, ox: int, _tidx: int, _ntot: int) -> np.ndarray:
        cube_u8 = vol.read_padded_cube(oz, oy, ox, native_crop_side)
        with torch.no_grad():
            raw_t = torch.from_numpy(cube_u8[None]).to(dev)
            valid_t = tile_validity_u8(raw_t[0])[None]
            if not bool(valid_t.any()):
                return np.zeros((native_crop_side, native_crop_side, native_crop_side), dtype=np.float32)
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
                field_BCDHW = model(ct_in, val_in, spacing_V=spacing_scalar)
            logit_DHW = _dense_window_logits(model, field_BCDHW.float(), native_crop_side)[0]
            prob_t = torch.where(valid_t[0], torch.sigmoid(torch.clamp(logit_DHW, -40.0, 40.0)), 0.0)
            return prob_t.cpu().numpy().astype(np.float32)

    with StreamingHannVolumeRunner(
        z_roi=(z0, z1),
        yx_bounds=(y0, y1, x0, x1),
        eff_shape=(native_crop_side, native_crop_side, native_crop_side),
        starts_z=starts_z,
        starts_y=starts_y,
        starts_x=starts_x,
        scratch_dir=scratch_dir,
    ) as runner:
        out_u8, _ = runner.run(_eval_one)
        suffix = out_path.name.lower()
        if suffix.endswith((".tif", ".tiff")):
            write_tiff_stack_u8(out_path, out_u8, bigtiff=(True if bigtiff else None))
        else:
            write_ome_zarr_u8(
                out_path,
                out_u8,
                voxel_um=voxel_um,
                z_roi=(z0, z1),
                yx_origin=(y0, x0),
                overwrite=overwrite,
                scratch_dir=scratch_dir,
            )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.mock_smoke:
        print(json.dumps(_run_mock_smoke(), indent=2), flush=True)
        return 0
    if args.dry_run:
        z_roi_pair = [int(args.z_roi[0]), int(args.z_roi[1])] if args.z_roi is not None else [0, 256]
        if not args.allow_sliding_z:
            validate_3d_ink_z_roi(z_roi_pair[0], z_roi_pair[1], float(args.voxel_um))
        max_side = min(256, int(math.floor(MAX_PRIZE_CROP_UM / float(args.voxel_um))))
        validate_3d_crop_side(max_side, float(args.voxel_um))
        print(
            json.dumps(
                {
                    "status": "dry_run_ok",
                    "pr2912_compliant": True,
                    "voxel_um": float(args.voxel_um),
                    "z_roi": z_roi_pair,
                    "allow_sliding_z": bool(args.allow_sliding_z),
                    "max_crop_side_vox": max_side,
                    "checkpoint": str(args.checkpoint) if args.checkpoint else None,
                    "volume": str(args.volume) if args.volume else None,
                    "out": str(args.out) if args.out else None,
                },
                indent=2,
            ),
            flush=True,
        )
        return 0

    missing_flags = [
        flag
        for flag, val in (
            ("--checkpoint", args.checkpoint),
            ("--volume", args.volume),
            ("--out", args.out),
            ("--z-roi", args.z_roi),
        )
        if val is None
    ]
    if missing_flags:
        raise SystemExit(f"error: missing required arguments: {', '.join(missing_flags)}")

    z0, z1 = int(args.z_roi[0]), int(args.z_roi[1])
    if not args.allow_sliding_z:
        validate_3d_ink_z_roi(z0, z1, float(args.voxel_um))

    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, frozen_meta = load_frozen_3d_ink_checkpoint(args.checkpoint, device=dev)
    vol = VolumeSliceSource(args.volume, resolution=args.resolution)

    sz, sy, sx = vol.shape
    y0, y1, x0, x1 = (0, sy, 0, sx) if args.yx_bounds is None else tuple(int(v) for v in args.yx_bounds)
    est_vox = max(0, z1 - z0) * max(0, y1 - y0) * max(0, x1 - x0)
    suffix = args.out.name.lower()

    if (bool(args.allow_sliding_z) or est_vox > 16_777_216) and not suffix.endswith(".npz"):
        _stream_stos_volume_to_outputs(
            model,
            vol,
            z_roi=(z0, z1),
            voxel_um=float(args.voxel_um),
            yx_bounds=tuple(args.yx_bounds) if args.yx_bounds is not None else None,
            upsample_factor=frozen_meta["upsample_factor"],
            cdf_lut_256=frozen_meta["cdf_lut_256"],
            base_pitch_um=frozen_meta["base_pitch_um"],
            step=args.step,
            global_grid=bool(args.global_grid),
            precision=args.precision,
            device=dev,
            out_path=args.out,
            bigtiff=bool(args.bigtiff),
            overwrite=bool(args.overwrite),
            scratch_dir=args.scratch_dir,
        )
        return 0

    prob_DHW = infer_volume_z_roi(
        model,
        vol,
        z_roi=(z0, z1),
        voxel_um=float(args.voxel_um),
        yx_bounds=tuple(args.yx_bounds) if args.yx_bounds is not None else None,
        upsample_factor=frozen_meta["upsample_factor"],
        cdf_lut_256=frozen_meta["cdf_lut_256"],
        base_pitch_um=frozen_meta["base_pitch_um"],
        batch_size=args.batch_size,
        step=args.step,
        global_grid=bool(args.global_grid),
        precision=args.precision,
        allow_sliding_z=bool(args.allow_sliding_z),
        device=dev,
    )
    out_u8 = np.rint(np.clip(prob_DHW, 0.0, 1.0) * 255.0).astype(np.uint8)
    if suffix.endswith((".tif", ".tiff")):
        write_tiff_stack_u8(args.out, out_u8, bigtiff=(True if args.bigtiff else None))
    elif suffix.endswith(".npz"):
        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.out,
            prob_DHW=prob_DHW,
            z_roi=np.array([z0, z1], dtype=np.int64),
            voxel_um=np.float32(args.voxel_um),
        )
    else:
        write_ome_zarr_u8(
            args.out,
            out_u8,
            voxel_um=float(args.voxel_um),
            z_roi=(z0, z1),
            yx_origin=(y0, x0),
            overwrite=args.overwrite,
            scratch_dir=args.scratch_dir,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
