# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ericnyt
"""Evaluation data I/O shared by the Colab runners.

Fetches public `.tifxyz` eval segments from the Vesuvius Challenge open-data S3 bucket and
the matching ink-label / train-mask PNGs from `jeff-j-chen/HercUeNet` (MIT), caches them
locally, and turns them into `(points_zyx, normals_zyx, labels)` point sets for
`recto_stos.eval_benchmark`. No training data is produced here.
"""

from __future__ import annotations

import gc
import hashlib
import importlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET


S3_HTTPS_ROOT = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"


HERCUENET_RAW_ROOT = "https://raw.githubusercontent.com/jeff-j-chen/HercUeNet/main"


GIT_LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"


COLAB_EVAL_PIP_DEPS: tuple[tuple[str, str], ...] = (
    ("numpy", "numpy>=1.26"),
    ("scipy", "scipy>=1.11"),
    ("PIL", "Pillow>=10.0"),
    ("zstandard", "zstandard>=0.22"),
    ("numcodecs", "numcodecs>=0.12"),
    ("tifffile", "tifffile>=2023.7"),
    ("jsonschema", "jsonschema>=4.18"),
    ("sklearn", "scikit-learn>=1.3"),
)


def _log_stderr(message: str) -> None:
    print(f"[p3-eval-io] {message}", file=sys.stderr, flush=True)


def ensure_colab_eval_dependencies(
    *,
    install_missing: bool = True,
    find_spec_fn: Callable[[str], Any] | None = None,
    pip_runner: Callable[[list[str]], Any] | None = None,
) -> dict[str, Any]:
    """Ensure lightweight base-Python wheels are installed on Colab without villa venv packages."""
    spec_finder = find_spec_fn if find_spec_fn is not None else importlib.util.find_spec
    present: list[str] = []
    missing_modules: list[str] = []
    missing_specs: list[str] = []
    for mod_name, pip_spec in COLAB_EVAL_PIP_DEPS:
        if spec_finder(mod_name) is not None:
            present.append(mod_name)
        else:
            missing_modules.append(mod_name)
            missing_specs.append(pip_spec)

    installed: list[str] = []
    if missing_specs and install_missing:
        _log_stderr(f"installing missing base-Python wheels: {missing_specs}")
        cmd = [sys.executable, "-m", "pip", "install", "-q", *missing_specs]
        if pip_runner is not None:
            pip_runner(cmd)
        else:
            subprocess.run(cmd, check=True, timeout=240)
        importlib.invalidate_caches()
        installed = list(missing_specs)

    return {
        "checked_modules": [m for m, _ in COLAB_EVAL_PIP_DEPS],
        "already_present": present,
        "missing_before_check": missing_modules,
        "installed_specs": installed,
        "install_enabled": bool(install_missing),
    }


def _is_git_lfs_pointer_file(path: Path) -> bool:
    if not path.is_file():
        return False
    size = path.stat().st_size
    if size <= 0 or size > 512:
        return False
    with open(path, "rb") as fh:
        head = fh.read(64)
    return head.startswith(GIT_LFS_POINTER_PREFIX)


def _rewrite_github_lfs_media_url(url: str) -> str | None:
    raw_prefix = "https://raw.githubusercontent.com/"
    if not url.startswith(raw_prefix):
        return None
    rest = url[len(raw_prefix) :]
    parts = rest.split("/", 3)
    if len(parts) < 4:
        return None
    org, repo, ref, rel_path = parts
    if ref == "refs":
        ref_parts = rest.split("/", 5)
        if len(ref_parts) == 6 and ref_parts[3] in ("heads", "tags"):
            return f"https://media.githubusercontent.com/media/{org}/{repo}/{ref_parts[4]}/{ref_parts[5]}"
    return f"https://media.githubusercontent.com/media/{org}/{repo}/{ref}/{rel_path}"


def _download_url_to_temp(url: str, tmp_path: Path, *, allow_404: bool) -> bool:
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "vesuvius-3d-recto-stos/0.1"})
            with urllib.request.urlopen(req, timeout=180) as resp, open(tmp_path, "wb") as out_fh:
                while True:
                    chunk = resp.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    out_fh.write(chunk)
            return True
        except urllib.error.HTTPError as exc:
            if allow_404 and exc.code == 404:
                return False
            if exc.code == 429 or 500 <= exc.code < 600:
                last_err = exc
            else:
                raise
        except (OSError, TimeoutError) as exc:
            last_err = exc
        if attempt < 2:
            time.sleep(1.0 * float(2**attempt))
    assert last_err is not None
    raise last_err


def _download_cached_file(url: str, dest: Path, *, allow_404: bool = False) -> Path | None:
    if dest.is_file() and dest.stat().st_size > 0 and not _is_git_lfs_pointer_file(dest):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".part", dir=str(dest.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        ok = _download_url_to_temp(url, tmp_path, allow_404=allow_404)
        if not ok:
            return None
        if _is_git_lfs_pointer_file(tmp_path):
            media_url = _rewrite_github_lfs_media_url(url)
            if media_url is None:
                raise RuntimeError(f"Received unresolved Git LFS pointer from non-GitHub URL: {url}")
            ok_media = _download_url_to_temp(media_url, tmp_path, allow_404=allow_404)
            if not ok_media:
                return None
            if _is_git_lfs_pointer_file(tmp_path):
                raise RuntimeError(f"Git LFS media URL still returned pointer text: {media_url}")
        os.replace(tmp_path, dest)
        return dest
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _is_git_symlink_pointer(path: Path) -> str | None:
    """Return relative target filename when raw.githubusercontent.com served a Git symlink text blob."""
    try:
        size = path.stat().st_size
        if size <= 0 or size > 512:
            return None
        raw = path.read_bytes()
    except OSError:
        return None
    if raw.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"II*\x00", b"MM\x00*", GIT_LFS_POINTER_PREFIX)):
        return None
    try:
        text = raw.decode("ascii").strip()
    except UnicodeDecodeError:
        return None
    if not text or "\n" in text or "\r" in text or " " in text or text.startswith(("http://", "https://", "/")):
        return None
    low = text.lower()
    if low.endswith((".png", ".tif", ".tiff", ".jpg", ".jpeg", ".json")):
        return text
    return None


def _load_png_mask(url: str, cache_path: Path, *, max_symlink_hops: int = 4) -> Any:
    import numpy as np
    from PIL import Image, UnidentifiedImageError

    Image.MAX_IMAGE_PIXELS = None
    cur_url = url
    cur_cache = cache_path
    for _hop in range(max(1, int(max_symlink_hops)) + 1):
        fetched = _download_cached_file(cur_url, cur_cache, allow_404=True)
        if fetched is None:
            return None
        sym_target = _is_git_symlink_pointer(fetched)
        if sym_target is not None:
            cur_url = urllib.parse.urljoin(cur_url, sym_target)
            target_name = Path(urllib.parse.urlparse(cur_url).path).name or "symlink_target.png"
            cur_cache = cur_cache.parent / target_name
            continue
        try:
            with Image.open(fetched) as img:
                return np.array(img.convert("L"), dtype=np.uint8)
        except (UnidentifiedImageError, OSError) as exc:
            _log_stderr(f"warning: unreadable image mask at {cur_url} ({exc}); skipping candidate")
            return None
    _log_stderr(f"warning: exceeded max Git symlink hops ({max_symlink_hops}) resolving {url}")
    return None


def _probe_hercuenet_mask(
    rel_candidates: list[str],
    cache_root: Path,
    *,
    min_positive_value: int | None = None,
) -> Any:
    """Probe `jeff-j-chen/HercUeNet` relative PNG paths in priority order (`zarr_id` before `segment_id`)."""
    seen: set[str] = set()
    for rel in rel_candidates:
        clean_rel = str(rel).strip("/")
        if not clean_rel or clean_rel in seen:
            continue
        seen.add(clean_rel)
        arr = _load_png_mask(f"{HERCUENET_RAW_ROOT}/{clean_rel}", cache_root / clean_rel)
        if arr is not None:
            if min_positive_value is not None and not bool((arr >= int(min_positive_value)).any()):
                continue
            return arr
    return None


def _align_mask_to_shape(
    mask: Any,
    target_hw: tuple[int, int],
    *,
    max_delta_px: int = 64,
    fill_value: int = 0,
) -> Any:
    """Center-crop or center-pad a secondary mask when within `<= max_delta_px` of `target_hw`."""
    if mask is None:
        return None
    import numpy as np

    arr = np.asarray(mask, dtype=np.uint8)
    th, tw = int(target_hw[0]), int(target_hw[1])
    sh, sw = int(arr.shape[0]), int(arr.shape[1])
    if (sh, sw) == (th, tw):
        return arr
    if abs(sh - th) > int(max_delta_px) or abs(sw - tw) > int(max_delta_px):
        _log_stderr(f"dropping mismatched secondary mask shape {(sh, sw)} vs primary {(th, tw)}")
        return None

    out = np.full((th, tw), int(fill_value), dtype=np.uint8)
    src_y0 = max(0, (sh - th) // 2)
    src_x0 = max(0, (sw - tw) // 2)
    dst_y0 = max(0, (th - sh) // 2)
    dst_x0 = max(0, (tw - sw) // 2)
    copy_h = min(sh - src_y0, th - dst_y0)
    copy_w = min(sw - src_x0, tw - dst_x0)
    out[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w] = arr[
        src_y0 : src_y0 + copy_h,
        src_x0 : src_x0 + copy_w,
    ]
    return out


def _verify_sha256_pins(target: Path, sha256_pins: Any) -> None:
    """Check `{relative_file_name: sha256_hex}` pins for a cached file or `.tifxyz` directory."""
    pins = dict(sha256_pins)
    for rel_name, want in pins.items():
        f = target / rel_name if target.is_dir() else target
        h = hashlib.sha256()
        with f.open("rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
        if h.hexdigest().lower() != str(want).strip().lower():
            raise ValueError(f"SHA-256 mismatch for {f}: {h.hexdigest()} != {want}")


def _read_tifxyz_dir(seg_dir: Path) -> Any:
    """Read `x.tif`, `y.tif`, `z.tif` of a `.tifxyz` directory into float32 arrays."""
    import numpy as np
    import tifffile

    arrs = [np.asarray(tifffile.imread(str(seg_dir / f"{ax}.tif")), dtype=np.float32) for ax in ("x", "y", "z")]
    if not (arrs[0].shape == arrs[1].shape == arrs[2].shape):
        raise ValueError(f"Inconsistent tifxyz grid shapes in {seg_dir}: {[a.shape for a in arrs]}")
    return SimpleNamespace(x=arrs[0], y=arrs[1], z=arrs[2], path=str(seg_dir))


def _stage_and_load_tifxyz_patch(
    tifxyz_uri: str,
    *,
    cache_dir: Path,
    cache_key: str,
    default_voxel_size_um: float,
    sha256_pins: Any | None = None,
) -> Any:
    """Download/cache a `.tifxyz` segment (resolving Git LFS pointers) and return its x/y/z grids."""
    del default_voxel_size_um
    src_str = str(tifxyz_uri).strip()
    if not src_str.startswith(("http://", "https://")):
        local_p = Path(src_str)
        if sha256_pins:
            _verify_sha256_pins(local_p, sha256_pins)
        return _read_tifxyz_dir(local_p)

    safe_key = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in cache_key)
    local_dir = cache_dir / "tifxyz" / safe_key
    base_url = src_str.rstrip("/")
    for fname in ("meta.json", "x.tif", "y.tif", "z.tif"):
        fetched = _download_cached_file(f"{base_url}/{fname}", local_dir / fname, allow_404=False)
        if fetched is None:
            raise FileNotFoundError(f"Missing {fname} at {base_url}/{fname}")
    if sha256_pins:
        _verify_sha256_pins(local_dir, sha256_pins)
    return _read_tifxyz_dir(local_dir)


def _normalize_volume_uri(scroll_id: str, volume_or_url: str) -> str:
    """Normalize a Zarr basename, local path, or full HTTPS/S3 URL without double-prefixing."""
    raw = str(volume_or_url).strip()
    if raw.startswith(("http://", "https://", "s3://")):
        return raw.rstrip("/")
    cand_p = Path(raw)
    if cand_p.exists():
        return str(cand_p.resolve())
    base_zarr = raw.split("/")[0]
    return f"{S3_HTTPS_ROOT}/{scroll_id}/volumes/{base_zarr}"


def resolve_s3_tifxyz_uri(
    raw_path: str,
    *,
    coarse_volume_id: str | None = None,
    list_xml_fetcher: Any | None = None,
) -> str:
    """Resolve an `http(s)://` URL, `HercUeNet` repo path, `.tifxyz` path, or S3 segment container."""
    cleaned = str(raw_path).strip()
    if cleaned.startswith(("http://", "https://")):
        return cleaned.rstrip("/")
    if cleaned.startswith(("tifxyz/", "utils/")):
        return f"{HERCUENET_RAW_ROOT}/{cleaned}"

    rel = cleaned.strip("/")
    if rel.endswith(".tifxyz") or "/mesh/" in rel:
        return f"{S3_HTTPS_ROOT}/{rel}"

    mesh_prefix = f"{rel}/mesh/"
    list_url = f"{S3_HTTPS_ROOT}/?list-type=2&prefix={urllib.parse.quote(mesh_prefix, safe='/')}"
    if list_xml_fetcher is not None:
        xml_text = str(list_xml_fetcher(list_url))
    else:
        req = urllib.request.Request(list_url, headers={"User-Agent": "vesuvius-3d-recto-stos/0.1"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            xml_text = resp.read().decode("utf-8", errors="replace")

    root_el = ET.fromstring(xml_text)
    meta_dirs: list[str] = []
    for elem in root_el.iter():
        if elem.tag.endswith("Key") and elem.text:
            key_str = elem.text.strip()
            if key_str.endswith("/meta.json"):
                meta_dirs.append(key_str[: -len("/meta.json")])

    if not meta_dirs:
        return f"{S3_HTTPS_ROOT}/{rel}"

    coarse_ts = ""
    if coarse_volume_id:
        vol_leaf = str(coarse_volume_id).rstrip("/").split("/")[-1]
        if not vol_leaf.endswith(".zarr"):
            parts = [p for p in str(coarse_volume_id).split("/") if p.endswith(".zarr")]
            vol_leaf = parts[-1] if parts else str(coarse_volume_id).split("/", 1)[0]
        coarse_ts = vol_leaf.split("-", 1)[0]

    tifxyz_dirs = [d for d in meta_dirs if d.endswith(".tifxyz")]
    if coarse_ts:
        matched = [d for d in tifxyz_dirs if coarse_ts in d.rsplit("/", 1)[-1]]
        non_t2 = [d for d in matched if not d.endswith("-t2.tifxyz")]
        if non_t2:
            return f"{S3_HTTPS_ROOT}/{sorted(non_t2)[0]}"
        if matched:
            return f"{S3_HTTPS_ROOT}/{sorted(matched)[0]}"

    any_non_t2 = [d for d in tifxyz_dirs if not d.endswith("-t2.tifxyz")]
    if any_non_t2:
        return f"{S3_HTTPS_ROOT}/{sorted(any_non_t2)[0]}"
    if tifxyz_dirs:
        return f"{S3_HTTPS_ROOT}/{sorted(tifxyz_dirs)[0]}"

    orig_candidates = [d for d in meta_dirs if d.endswith("mesh/intermediate/tifxyz_original")]
    if orig_candidates:
        return f"{S3_HTTPS_ROOT}/{sorted(orig_candidates)[0]}"
    return f"{S3_HTTPS_ROOT}/{sorted(meta_dirs)[0]}"


def _select_compact_eval_pixels(
    eval_valid_hw: Any,
    pos_hw: Any,
    *,
    max_points: int = 30_100,
    tile_px: int = 512,
    max_tiles: int = 3,
) -> Any:
    """Sample evaluation pixels from compact `~5 mm` (`512x512` px) supervised tiles with balanced ink + background."""
    import numpy as np

    valid_mask = np.asarray(eval_valid_hw, dtype=bool)
    pos_mask = valid_mask & np.asarray(pos_hw, dtype=bool)
    h, w = valid_mask.shape
    scored_tiles: list[tuple[float, int, int, int, int]] = []
    for y0 in range(0, h, int(tile_px)):
        y1 = min(h, y0 + int(tile_px))
        for x0 in range(0, w, int(tile_px)):
            x1 = min(w, x0 + int(tile_px))
            v_sub = valid_mask[y0:y1, x0:x1]
            n_v = int(v_sub.sum())
            if n_v < 256:
                continue
            n_p = int(pos_mask[y0:y1, x0:x1].sum())
            n_n = n_v - n_p
            if n_p >= 32 and n_n >= 32:
                # Favor tiles with strong positive & negative balance (matching PR #2877 5 mm eval patches).
                balance = float(min(n_p, n_n)) + 0.05 * float(n_v)
                scored_tiles.append((balance, y0, y1, x0, x1))

    if scored_tiles:
        scored_tiles.sort(key=lambda t: t[0], reverse=True)
        chosen_rc_parts: list[Any] = []
        for _score, y0, y1, x0, x1 in scored_tiles[: max(1, int(max_tiles))]:
            sub_rc = np.argwhere(valid_mask[y0:y1, x0:x1])
            sub_rc[:, 0] += y0
            sub_rc[:, 1] += x0
            chosen_rc_parts.append(sub_rc)
        valid_idx = np.concatenate(chosen_rc_parts, axis=0)
    else:
        valid_idx = np.argwhere(valid_mask)

    if len(valid_idx) > int(max_points):
        step_s = max(1, len(valid_idx) // int(max_points))
        valid_idx = valid_idx[::step_s][: int(max_points)]
    return valid_idx


def _load_benchmark_suite(
    *,
    scratch_root: Path,
    eval_overrides: dict[str, Any],
) -> dict[str, tuple[list[dict[str, Any]], Any]]:
    """Load `(segments, VolumeSliceSource)` for `PHerc0841`, `PHerc0139`, and `PHerc0009B`."""
    import numpy as np

    infer_mod = importlib.import_module("recto_stos.infer_3d_crop")
    eval_mod = importlib.import_module("recto_stos.eval_benchmark")

    bench_ov = eval_overrides.get("benchmarks")
    if bench_ov is not None:
        suite: dict[str, tuple[list[dict[str, Any]], Any]] = {}
        for key in ("pherc0841", "pherc0139", "pherc0009b"):
            cfg_b = bench_ov[key]
            vol_src = infer_mod.VolumeSliceSource(cfg_b["volume"])
            segs: list[dict[str, Any]] = []
            for npz_str in cfg_b["segment_npz_files"]:
                with np.load(Path(npz_str), allow_pickle=False) as d:
                    segs.append(
                        {
                            "segment_id": str(d["segment_id"].item()),
                            "points_zyx": np.array(d["points_zyx"], dtype=np.float32),
                            "normals_zyx": np.array(d["normals_zyx"], dtype=np.float32),
                            "labels": np.array(d["labels"], dtype=bool),
                        }
                    )
            suite[key] = (segs, vol_src)
        return suite

    cache_dir = scratch_root / "eval_cache"
    zarr_cache_root = scratch_root / "zarr_chunk_cache"

    def _fetch_s3_eval_segs(
        scroll_id: str,
        volume_url_or_name: str,
        vox_um: float,
        seg_specs: list[tuple[str, str]],
        *,
        max_points_per_seg: int = 30_100,
    ) -> tuple[list[dict[str, Any]], Any]:
        vol_uri = _normalize_volume_uri(scroll_id, volume_url_or_name)
        vol_src = infer_mod.VolumeSliceSource(
            vol_uri,
            cache_dir=zarr_cache_root / f"eval_{scroll_id}",
        )
        loaded_segs: list[dict[str, Any]] = []
        for zarr_id, s3_rel in seg_specs:
            tifxyz_uri = resolve_s3_tifxyz_uri(s3_rel, coarse_volume_id=vol_uri)
            patch = _stage_and_load_tifxyz_patch(
                tifxyz_uri,
                cache_dir=cache_dir,
                cache_key=f"eval_{scroll_id}_{zarr_id}",
                default_voxel_size_um=vox_um,
            )
            mask = _probe_hercuenet_mask(
                [
                    f"inklabels/{zarr_id}.png",
                    f"inklabels/2_4um/{zarr_id}.png",
                    f"dilated_inklabels/{zarr_id}.png",
                ],
                cache_dir,
                min_positive_value=128,
            )
            if mask is None:
                continue
            tmask = _probe_hercuenet_mask(
                [
                    f"train_masks/{zarr_id}.png",
                    f"masks/{zarr_id}.png",
                ],
                cache_dir,
            )
            tmask = _align_mask_to_shape(tmask, mask.shape, fill_value=0)
            xyz_stored = np.stack([patch.x, patch.y, patch.z], axis=-1)
            zyx_hw3, nrm_hw3, val_hw = eval_mod.sample_tifxyz_centered_grid(
                xyz_stored,
                mask.shape,
                scale_yx=None,
            )
            if tmask is not None and bool((tmask >= 100).any()):
                eval_valid = val_hw & (tmask >= 100)
            else:
                eval_valid = val_hw
            if not bool(eval_valid.any()):
                eval_valid = val_hw

            valid_idx = _select_compact_eval_pixels(
                eval_valid,
                mask >= 128,
                max_points=max_points_per_seg,
                tile_px=512,
                max_tiles=3,
            )
            if len(valid_idx) == 0:
                continue
            rr, cc = valid_idx[:, 0], valid_idx[:, 1]
            loaded_segs.append(
                {
                    "segment_id": zarr_id,
                    "points_zyx": zyx_hw3[rr, cc].astype(np.float32),
                    "normals_zyx": nrm_hw3[rr, cc].astype(np.float32),
                    "labels": (mask[rr, cc] >= 128),
                }
            )
            del patch, mask, tmask, xyz_stored, zyx_hw3, nrm_hw3, val_hw
            gc.collect()
        if not loaded_segs:
            raise RuntimeError(f"Loaded 0 held-out benchmark segments for {scroll_id} (vol={vol_uri})")
        return loaded_segs, vol_src

    s_0841 = _fetch_s3_eval_segs(
        "PHerc0841",
        eval_mod.PHERC0841_VOLUME_9UM,
        eval_mod.PHERC0841_VOXEL_UM,
        [
            ("20260220213127", "PHerc0841/segments/20260220213127-w00/mesh/20260220213127-on-20250821151531-9.366um.tifxyz"),
            (
                "20260221022814",
                "PHerc0841/segments/20260221022814-auto_grown_20260220174252405/mesh/20260221022814-on-20250821151531-9.366um.tifxyz",
            ),
        ],
    )
    s_0139 = _fetch_s3_eval_segs(
        "PHerc0139",
        eval_mod.PHERC0139_VOLUME_9UM,
        eval_mod.PHERC0139_VOXEL_UM,
        [
            ("20251226000000", "PHerc0139/segments/20251226000000-w055_2025122611"),
            ("20260115000001", "PHerc0139/segments/20260115000001-w056_2026011514"),
            ("20260210000000", "PHerc0139/segments/20260210000000-w058_2026021020"),
            ("20250223000000", "PHerc0139/segments/20250223000000-w059_2025022312"),
        ],
        max_points_per_seg=15_000,
    )
    s_0009b = _fetch_s3_eval_segs(
        "PHerc0009B",
        eval_mod.PHERC0009B_VOLUME_8P64UM,
        eval_mod.PHERC0009B_VOXEL_UM,
        [
            (
                "20250919130642",
                "PHerc0009B/segments/20250919130642-auto_grown_20250919060642061/mesh/20250919130642-on-20250521125136-8.64um.tifxyz",
            ),
            ("20250510172639", "PHerc0009B/segments/20250510172639/mesh/20250510172639-on-20250521125136-8.64um.tifxyz"),
        ],
        max_points_per_seg=20_000,
    )
    return {"pherc0841": s_0841, "pherc0139": s_0139, "pherc0009b": s_0009b}
