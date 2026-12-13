# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ericnyt
"""Clean-holdout benchmark and prize-format legibility showcase runner.

Supports two modes for CropRecto25DBridge (3-head multi-axis 3D Poisson foliation + 1.5-vx normal NMS):

1. Mode `clean-eval` (job 07a):
   - Scores zero-leak clean holdout PHerc0139 w047 (20260206000001) using its precomputed Exception-1
     umbilicus JSON, and merges 05a's clean PHerc0841 + PHerc1447 rows from Drive when available.
   - Runs a single-pass foliation-axes ablation (single vs auto vs dual) on PHerc0009B inner curved
     segment 20250510172639 with its precomputed umbilicus JSON, reported in a separate section flagged
     as 3D-bbox-adjacent to reader-v2-labels training segment 20250510172804.

2. Mode `showcase` (job 07b):
   - On clean non-reserved regions (PHerc0841 213127, PHerc0139 w047, PHerc1447 w058 & w060), selects the
     best-balanced labelled multi-letter strip, infers <= 2.5 mm crops with crop-local empty-crop skipping,
     and writes prize-format z-ROI uint8 3D TIFF + multiscale OME-Zarr zip + precomputed umbilicus JSON +
     4-panel flattened legibility PNGs (CT | label | 3-head bridge | stretched) + 4-scroll montage.
   - Benchmarks crop-local empty-crop skipping and reports active throughput (vox/s, mm3/min) plus
     extrapolated A100 GPU-hours per top-1/3 z-ROI and per full scroll.

Every inference ROI is checked against the GP-2027 highest-z 1/3 reserved zones and refused if it touches one.
"""

from __future__ import annotations

import os
import sys

os.environ["MPLBACKEND"] = "Agg"
for _mod_name in list(sys.modules):
    if _mod_name.startswith("matplotlib_inline") or _mod_name == "matplotlib.backends.backend_inline":
        sys.modules.pop(_mod_name, None)

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import importlib
import json
import math
from pathlib import Path
import shutil
import tarfile
import tempfile
import time
import traceback
from typing import Any, Callable, Mapping, Sequence
import zipfile

PROJECT_SUBPATH = Path("projects") / "05_p3_recto_stos"
BUNDLE_TAR_FILENAME = "p3_bundle.tar.gz"
_SCROLL_PREFIX = "PHerc"
LOG_EVERY_S = 30.0

# Precomputed per-scroll umbilicus files (PR #2912 Exception 1), looked up on Drive, then in repo configs.
UMBILICUS_FILES: dict[str, str] = {
    f"{_SCROLL_PREFIX}0841": "PHerc0841__20250821151531.json",
    f"{_SCROLL_PREFIX}0139": "PHerc0139__20250728140407.json",
    f"{_SCROLL_PREFIX}0009B": "PHerc0009B__20250521125136.json",
    f"{_SCROLL_PREFIX}1447": "PHerc1447__20250521151220.json",
}

_SEG_0841_A = ("20260220213127", "PHerc0841/segments/20260220213127-w00/mesh/20260220213127-on-20250821151531-9.366um.tifxyz")
_SEG_0841_B = (
    "20260221022814",
    "PHerc0841/segments/20260221022814-auto_grown_20260220174252405/mesh/20260221022814-on-20250821151531-9.366um.tifxyz",
)
_SEG_0139_W047 = ("20260206000001", "PHerc0139/segments/20260206000001-w047_2026020613")
_SEG_0009B_INNER = ("20250510172639", "PHerc0009B/segments/20250510172639/mesh/20250510172639-on-20250521125136-8.64um.tifxyz")
CLEAN_05A_REPORT_STEM = "crossres_3head_dualaxis_4scroll_step4"

# Public showcase targets (07b): strictly clean, non-reserved segments outside reader-v2-labels.
SHOWCASE_TARGETS: tuple[dict[str, Any], ...] = (
    {
        "key": "PHerc0841_20260220213127",
        "scroll": f"{_SCROLL_PREFIX}0841",
        "bundle": "s3_eval",
        "segment_id": _SEG_0841_A[0],
        "s3_rel": _SEG_0841_A[1],
        "volume_attr": "PHERC0841_VOLUME_9UM",
        "voxel_um": 9.366,
        "volume_id": "20250821151531",
    },
    {
        "key": "PHerc0139_w047_20260206000001",
        "scroll": f"{_SCROLL_PREFIX}0139",
        "bundle": "s3_eval",
        "segment_id": _SEG_0139_W047[0],
        "s3_rel": _SEG_0139_W047[1],
        "volume_attr": "PHERC0139_VOLUME_9UM",
        "voxel_um": 9.362,
        "volume_id": "20250728140407",
    },
    {
        "key": "PHerc1447_w058",
        "scroll": f"{_SCROLL_PREFIX}1447",
        "bundle": "pherc1447",
        "segment_id": "w058",
        "voxel_um": 8.640,
        "volume_id": "20250521151220",
    },
    {
        "key": "PHerc1447_w060",
        "scroll": f"{_SCROLL_PREFIX}1447",
        "bundle": "pherc1447",
        "segment_id": "w060",
        "voxel_um": 8.640,
        "volume_id": "20250521151220",
    },
)

# Clean-eval scroll specs (07a defaults to PHerc0139_w047_clean; 0841 & 1447 are clean in 05a and optional).
CLEAN_EVAL_SCROLLS: tuple[dict[str, Any], ...] = (
    {
        "label": f"{_SCROLL_PREFIX}0139_w047_clean",
        "scroll": f"{_SCROLL_PREFIX}0139",
        "bundle": "s3_eval",
        "volume_attr": "PHERC0139_VOLUME_9UM",
        "voxel_um": 9.362,
        "volume_id": "20250728140407",
        "segments": (_SEG_0139_W047,),
        "max_points_per_seg": 15000,
    },
    {
        "label": f"{_SCROLL_PREFIX}1447_w058_w060_clean",
        "scroll": f"{_SCROLL_PREFIX}1447",
        "bundle": "pherc1447",
        "voxel_um": 8.640,
        "volume_id": "20250521151220",
        "max_points_per_seg": 20000,
    },
    {
        "label": f"{_SCROLL_PREFIX}0841",
        "scroll": f"{_SCROLL_PREFIX}0841",
        "bundle": "s3_eval",
        "volume_attr": "PHERC0841_VOLUME_9UM",
        "voxel_um": 9.366,
        "volume_id": "20250821151531",
        "segments": (_SEG_0841_A, _SEG_0841_B),
        "max_points_per_seg": 30100,
    },
)

INNER_0009B_ABLATION_SPEC: dict[str, Any] = {
    "label": f"{_SCROLL_PREFIX}0009B_20250510172639_inner",
    "scroll": f"{_SCROLL_PREFIX}0009B",
    "bundle": "s3_eval",
    "volume_attr": "PHERC0009B_VOLUME_8P64UM",
    "voxel_um": 8.640,
    "volume_id": "20250521125136",
    "segments": (_SEG_0009B_INNER,),
    "max_points_per_seg": 20000,
    "leakage_status": "possible_leakage_3d_bbox_adjacent_to_reader_v2_labels_20250510172804",
}

# Segment IDs in HF domenicor046/reader-v2-labels (training corpus of reader-v3 / reader-v4 / argus-v3).
READER_V2_LABELS_TRAINING_IDS: dict[str, tuple[str, ...]] = {
    f"{_SCROLL_PREFIX}0139": (
        "20250108000000", "20250108000001", "20250108000002", "20250108000003", "20250108000005",
        "20250223000000", "20251226000000", "20260112000000", "20260115000001", "20260126000000",
        "20260127000000", "20260130000000", "20260203000000", "20260206000000", "20260206000002",
        "20260210000000", "20260219000000", "20260219000001", "20260227000000", "20260302000001",
    ),
    f"{_SCROLL_PREFIX}0009B": (
        "20250510172804", "20250511200236", "20250919064353", "20250919123506", "20250919124722",
        "20250919124917", "20250919125302", "20250919125605", "20250919130642", "20250919131352",
        "20250919131642", "20250919132115", "20250919135433", "20250919135915",
    ),
}
SPATIAL_OVERLAP_SUSPECT_IDS: dict[str, tuple[str, ...]] = {f"{_SCROLL_PREFIX}0009B": ("20250510172639",)}


# ---------------------------------------------------------------------------
# 0. Runtime bootstrap (Colab Cell-6 copies ONLY this script into the work dir)
# ---------------------------------------------------------------------------


def _log(msg: str) -> None:
    print(f"[p3-prize-showcase] {msg}", file=sys.stderr, flush=True)


def _is_windows_colab_path(raw: str | Path) -> bool:
    if os.name != "nt":
        return False
    norm = str(raw).replace("\\", "/")
    if norm == "/content" or norm.startswith("/content/"):
        return True
    try:
        parts = Path(raw).resolve().parts
    except OSError:
        return False
    return len(parts) >= 2 and parts[1].lower() == "content"


def resolve_drive_root(arg: str | Path | None) -> Path:
    if arg is not None:
        cand = Path(arg)
        if _is_windows_colab_path(cand):
            raise ValueError(f"Refusing Linux Colab path on Windows: {cand}")
        return cand.resolve()
    env_drive = os.environ.get("VESUVIUS_DRIVE_ROOT", "").strip()
    if env_drive and not _is_windows_colab_path(env_drive):
        return Path(env_drive).resolve()
    if os.name != "nt":
        colab_drive = Path("/content/drive/MyDrive/vesuvius")
        if colab_drive.parent.is_dir():
            return colab_drive
    return (Path(tempfile.gettempdir()) / "vesuvius_p3_drive").resolve()


def resolve_scratch_root(arg: str | Path | None) -> Path:
    if arg is not None:
        cand = Path(arg)
        if _is_windows_colab_path(cand):
            raise ValueError(f"Refusing Linux Colab scratch path on Windows: {cand}")
        return cand.resolve()
    env_scratch = os.environ.get("VESUVIUS_SCRATCH_DIR", "").strip()
    if env_scratch and not _is_windows_colab_path(env_scratch):
        return Path(env_scratch).resolve()
    if os.name != "nt" and Path("/content").is_dir():
        return Path("/content/scratch")
    return (Path(tempfile.gettempdir()) / "vesuvius_p3_scratch").resolve()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_text(path: Path, text: str) -> Path:
    if _is_windows_colab_path(path):
        raise ValueError(f"Refusing Linux Colab output path on Windows: {path}")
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


def _json_default(obj: Any) -> Any:
    try:
        import numpy as np

        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except Exception:
        pass
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def _atomic_write_json(path: Path, payload: Any) -> Path:
    return _atomic_write_text(path, json.dumps(payload, indent=2, default=_json_default) + "\n")


def _copy_with_retry(src: Path, dst: Path, *, attempts: int = 3) -> bool:
    if _is_windows_colab_path(dst):
        raise ValueError(f"Refusing Linux Colab output path on Windows: {dst}")
    for att in range(1, attempts + 1):
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.resolve() == dst.resolve():
                return True
            shutil.copy2(src, dst)
            return True
        except Exception as exc:
            _log(f"copy {src.name} -> {dst} failed (attempt {att}/{attempts}): {exc}")
            time.sleep(2.0 * att)
    return False


def _safe_extract_tar_gz(tar_path: Path, dest_dir: Path) -> int:
    dest_resolved = dest_dir.resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tf:
        members = tf.getmembers()
        for mem in members:
            norm_parts = Path(mem.name).parts
            if not norm_parts or Path(mem.name).is_absolute() or ".." in norm_parts:
                raise ValueError(f"Unsafe tar member path rejected: {mem.name!r}")
            target = (dest_resolved / mem.name).resolve()
            if dest_resolved not in (target, *target.parents):
                raise ValueError(f"Tar member escapes destination root: {mem.name!r}")
            if mem.issym() or mem.islnk():
                raise ValueError(f"Tar symlink/hardlink rejected: {mem.name!r}")
        try:
            tf.extractall(dest_dir, filter="data")
        except TypeError:
            tf.extractall(dest_dir)
        return len(members)


def bootstrap_p3_runtime(drive_root: Path, scratch_root: Path) -> dict[str, Any]:
    """Extract Drive p3_bundle.tar.gz (when its sha changes) and put recto_stos + colab_jobs on sys.path."""
    runtime_dir = scratch_root / "p3_runtime"
    bundle_tar = drive_root / PROJECT_SUBPATH / BUNDLE_TAR_FILENAME
    bundle_sha = None
    if bundle_tar.is_file():
        bundle_sha = _sha256_file(bundle_tar)
        stamp = runtime_dir / ".bundle_sha256"
        if not stamp.is_file() or stamp.read_text(encoding="utf-8").strip() != bundle_sha:
            if runtime_dir.exists():
                shutil.rmtree(runtime_dir, ignore_errors=True)
            _safe_extract_tar_gz(bundle_tar, runtime_dir)
            stamp.write_text(bundle_sha + "\n", encoding="utf-8")

    here = Path(__file__).resolve().parent
    ws_guess = here.parent.parent
    selected_src: Path | None = None
    # Prefer extracted runtime bundle on Colab when present so hot-dropped fixes take effect immediately.
    cand_order = (
        (
            runtime_dir / "vesuvius-3d-recto-stos" / "src",
            here.parent / "src",
            ws_guess / "vesuvius-3d-recto-stos" / "src",
        )
        if bundle_tar.is_file()
        else (
            here.parent / "src",
            runtime_dir / "vesuvius-3d-recto-stos" / "src",
            ws_guess / "vesuvius-3d-recto-stos" / "src",
        )
    )
    for cand in cand_order:
        if (cand / "recto_stos" / "bridge_distill_3d.py").is_file():
            selected_src = cand.resolve()
            break
    if selected_src is None:
        raise FileNotFoundError("Could not locate recto_stos/bridge_distill_3d.py in workspace or p3_bundle.tar.gz")
    if str(selected_src) not in sys.path:
        sys.path.insert(0, str(selected_src))
    for aux in (
        selected_src.parent / "colab_jobs",
        here,
    ):
        if aux.is_dir() and str(aux.resolve()) not in sys.path:
            sys.path.append(str(aux.resolve()))
    importlib.invalidate_caches()
    return {
        "src_root": str(selected_src),
        "bundle_tar": str(bundle_tar) if bundle_tar.is_file() else None,
        "bundle_sha256": bundle_sha,
    }


def _select_device(requested: str) -> str:
    import torch

    req = str(requested or "auto").strip().lower()
    if req == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return req


class ProgressLogger:
    """Emit a log line on the first call, the last call, and at least every `every_s` seconds."""

    def __init__(self, label: str, total: int, *, every_s: float = LOG_EVERY_S) -> None:
        self.label = label
        self.total = max(int(total), 1)
        self.every_s = float(every_s)
        self.t0 = time.monotonic()
        self.t_last = -1.0e9

    def tick(self, done: int, extra: str = "") -> bool:
        now = time.monotonic()
        if done <= 1 or done >= self.total or (now - self.t_last) >= self.every_s:
            el = now - self.t0
            eta = (el / max(done, 1)) * max(self.total - done, 0)
            _log(f"{self.label} {done}/{self.total} ({el:.0f}s elapsed, ~{eta / 60.0:.1f}m left) {extra}".rstrip())
            self.t_last = now
            return True
        return False


# ---------------------------------------------------------------------------
# 1. Pure geometry, tiling, rendering, and reserved-zone guard helpers
# ---------------------------------------------------------------------------


def _integral_image(mask_hw: Any) -> Any:
    import numpy as np

    m = np.asarray(mask_hw, dtype=np.int64)
    ii = np.zeros((m.shape[0] + 1, m.shape[1] + 1), dtype=np.int64)
    ii[1:, 1:] = m.cumsum(axis=0).cumsum(axis=1)
    return ii


def _box_sum(ii: Any, y0: int, y1: int, x0: int, x1: int) -> int:
    return int(ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0])


def select_showcase_window(
    eval_valid_hw: Any,
    pos_hw: Any,
    *,
    window_px: int = 640,
    window_hw: tuple[int, int] | None = None,
    stride_px: int = 64,
    min_valid_fraction: float = 0.35,
    min_class_px: int = 64,
    accept_fn: Callable[[int, int, int, int], bool] | None = None,
) -> dict[str, Any] | None:
    """Pick the window with the best ink/background balance (PR #2877 eval-tile score) that `accept_fn` allows."""
    import numpy as np

    valid = np.asarray(eval_valid_hw, dtype=bool)
    pos = valid & np.asarray(pos_hw, dtype=bool)
    h, w = valid.shape
    req_h, req_w = (int(window_hw[0]), int(window_hw[1])) if window_hw is not None else (int(window_px), int(window_px))
    win_h = min(req_h, h)
    win_w = min(req_w, w)
    if win_h < 8 or win_w < 8:
        return None
    ii_v = _integral_image(valid)
    ii_p = _integral_image(pos)
    st = max(1, int(stride_px))
    ys = list(range(0, h - win_h + 1, st))
    xs = list(range(0, w - win_w + 1, st))
    if ys[-1] != h - win_h:
        ys.append(h - win_h)
    if xs[-1] != w - win_w:
        xs.append(w - win_w)
    area = float(win_h * win_w)
    cands: list[tuple[float, int, int, int, int, int]] = []
    for y0 in ys:
        for x0 in xs:
            nv = _box_sum(ii_v, y0, y0 + win_h, x0, x0 + win_w)
            if nv < min_valid_fraction * area:
                continue
            npos = _box_sum(ii_p, y0, y0 + win_h, x0, x0 + win_w)
            nneg = nv - npos
            if npos < min_class_px or nneg < min_class_px:
                continue
            cands.append((float(min(npos, nneg)) + 0.05 * float(nv), y0, x0, nv, npos, nneg))
    cands.sort(key=lambda c: (-c[0], c[1], c[2]))
    n_rejected = 0
    for score, y0, x0, nv, npos, nneg in cands:
        y1, x1 = y0 + win_h, x0 + win_w
        if accept_fn is not None and not accept_fn(y0, y1, x0, x1):
            n_rejected += 1
            continue
        return {
            "y0": int(y0),
            "y1": int(y1),
            "x0": int(x0),
            "x1": int(x1),
            "score": float(score),
            "n_valid": int(nv),
            "n_pos": int(npos),
            "n_neg": int(nneg),
            "ink_fraction": float(npos) / float(max(nv, 1)),
            "num_candidates": len(cands),
            "num_rejected_by_accept_fn": n_rejected,
        }
    return None


def compute_window_roi(
    points_zyx_N3: Any,
    *,
    volume_shape_zyx: Sequence[int],
    margin_vox: int = 32,
    max_side_vox: int = 1536,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Return (lo, hi) integer ROI bounds around finite points (+margin), clipped to volume and max side."""
    import numpy as np

    pts = np.asarray(points_zyx_N3, dtype=np.float64).reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) == 0:
        raise ValueError("compute_window_roi: no finite points")
    shp = np.asarray([int(v) for v in volume_shape_zyx], dtype=np.int64)
    lo = np.floor(pts.min(axis=0)).astype(np.int64) - int(margin_vox)
    hi = np.ceil(pts.max(axis=0)).astype(np.int64) + int(margin_vox) + 1
    med = np.floor(np.median(pts, axis=0)).astype(np.int64)
    for ax in range(3):
        if hi[ax] - lo[ax] > int(max_side_vox):
            lo[ax] = med[ax] - int(max_side_vox) // 2
            hi[ax] = lo[ax] + int(max_side_vox)
    lo = np.clip(lo, 0, shp - 1)
    hi = np.clip(hi, lo + 1, shp)
    return (int(lo[0]), int(lo[1]), int(lo[2])), (int(hi[0]), int(hi[1]), int(hi[2]))


def _axis_starts(n: int, side: int, stride: int) -> list[int]:
    if n <= side:
        return [0]
    starts = list(range(0, n - side + 1, max(1, int(stride))))
    if starts[-1] != n - side:
        starts.append(n - side)
    return starts


def plan_active_tiles(
    points_local_N3: Any,
    roi_shape_zyx: Sequence[int],
    *,
    side: int = 256,
    stride: int = 192,
    inset_vox: int = 8,
    roi_origin_zyx: Sequence[int] = (0, 0, 0),
    volume_shape_zyx: Sequence[int] | None = None,
    global_grid: bool = False,
) -> list[tuple[int, int, int]]:
    """List ROI-local cube origins whose inset interior contains at least one surface point."""
    import numpy as np
    from recto_stos.infer_3d_crop import tile_starts

    pts = np.asarray(points_local_N3, dtype=np.float64).reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(axis=1)]
    shp = [int(v) for v in roi_shape_zyx]
    inside_roi = np.all((pts >= 0.0) & (pts <= np.asarray(shp, dtype=np.float64) - 1.0), axis=1)
    pts = pts[inside_roi]
    if len(pts) == 0:
        return []
    if global_grid and volume_shape_zyx is not None:
        starts = [
            [
                int(g) - int(roi_origin_zyx[a])
                for g in tile_starts(
                    int(roi_origin_zyx[a]),
                    int(roi_origin_zyx[a]) + shp[a],
                    min(int(side), int(volume_shape_zyx[a])),
                    max(1, int(stride)),
                    global_grid=True,
                    volume_stop=int(volume_shape_zyx[a]),
                )
            ]
            for a in range(3)
        ]
    else:
        starts = [_axis_starts(shp[a], side, stride) for a in range(3)]
    inset = float(max(0, min(int(inset_vox), side // 4)))
    origins: list[tuple[int, int, int]] = []
    covered = np.zeros(len(pts), dtype=bool)
    for oz in starts[0]:
        mz = (pts[:, 0] >= oz + inset) & (pts[:, 0] < oz + side - inset)
        if not mz.any():
            continue
        for oy in starts[1]:
            my = mz & (pts[:, 1] >= oy + inset) & (pts[:, 1] < oy + side - inset)
            if not my.any():
                continue
            for ox in starts[2]:
                m = my & (pts[:, 2] >= ox + inset) & (pts[:, 2] < ox + side - inset)
                if m.any():
                    origins.append((int(oz), int(oy), int(ox)))
                    covered |= m
    if not covered.all():
        rest = pts[~covered]
        for oz in starts[0]:
            for oy in starts[1]:
                for ox in starts[2]:
                    if (oz, oy, ox) in origins:
                        continue
                    m = (
                        (rest[:, 0] >= oz)
                        & (rest[:, 0] < oz + side)
                        & (rest[:, 1] >= oy)
                        & (rest[:, 1] < oy + side)
                        & (rest[:, 2] >= ox)
                        & (rest[:, 2] < ox + side)
                    )
                    if m.any():
                        origins.append((int(oz), int(oy), int(ox)))
                        rest = rest[~m]
                        if len(rest) == 0:
                            break
                if len(rest) == 0:
                    break
            if len(rest) == 0:
                break

    def _count(o: tuple[int, int, int]) -> int:
        return int(
            np.sum(
                (pts[:, 0] >= o[0])
                & (pts[:, 0] < o[0] + side)
                & (pts[:, 1] >= o[1])
                & (pts[:, 1] < o[1] + side)
                & (pts[:, 2] >= o[2])
                & (pts[:, 2] < o[2] + side)
            )
        )

    origins.sort(key=lambda o: (-_count(o), o))
    return origins


def is_crop_locally_empty(cube_u8: Any, *, min_valid_fraction: float = 0.015) -> tuple[bool, float]:
    """Strictly crop-local PR #2912 empty-crop check using 8^3 masked-tile validity."""
    import numpy as np
    import torch
    from recto_stos.infer_3d_crop import MASK_TILE, tile_validity_u8

    arr = np.asarray(cube_u8, dtype=np.uint8)
    d, h, w = arr.shape
    if not bool(arr.any()):
        return True, 0.0
    valid_t = tile_validity_u8(torch.from_numpy(arr), min(MASK_TILE, d, h, w))
    frac = float(valid_t.float().mean().item())
    return bool(frac < float(min_valid_fraction)), frac


def blend_tiles_into_roi(
    roi_shape_zyx: Sequence[int],
    tile_origins: Sequence[tuple[int, int, int]],
    tile_fn: Callable[[tuple[int, int, int]], Any],
    *,
    side: int,
    deadline_monotonic: float | None = None,
    label: str = "tiles",
) -> dict[str, Any]:
    """Hann-window blend of per-tile probabilities into an ROI volume.

    `tile_fn(origin)` returns `(ct_u8, prob)` or `(ct_u8, prob, was_empty_skipped)`.
    """
    import numpy as np

    shp = tuple(int(v) for v in roi_shape_zyx)
    tot = np.zeros(shp, dtype=np.float32)
    wsum = np.zeros(shp, dtype=np.float32)
    ct_roi = np.zeros(shp, dtype=np.uint8)
    win1 = np.hanning(side + 2)[1:-1].astype(np.float32)
    prog = ProgressLogger(label, len(tile_origins))
    done = 0
    empty_skipped = 0
    stopped_early = False
    tile_secs: list[float] = []
    active_secs: list[float] = []
    empty_secs: list[float] = []
    for oz, oy, ox in tile_origins:
        if deadline_monotonic is not None and time.monotonic() > deadline_monotonic:
            stopped_early = True
            _log(f"{label}: time budget reached after {done}/{len(tile_origins)} tiles; writing partial output")
            break
        t_tile = time.monotonic()
        res = tile_fn((oz, oy, ox))
        if len(res) == 3:
            ct_cube, prob, was_skipped = res
        else:
            ct_cube, prob = res
            was_skipped = False
        dt = time.monotonic() - t_tile
        prob = np.asarray(prob, dtype=np.float32)
        ct_cube = np.asarray(ct_cube, dtype=np.uint8)
        z0_r, y0_r, x0_r = max(0, oz), max(0, oy), max(0, ox)
        z1_r = min(shp[0], oz + min(side, prob.shape[0]))
        y1_r = min(shp[1], oy + min(side, prob.shape[1]))
        x1_r = min(shp[2], ox + min(side, prob.shape[2]))
        if z1_r > z0_r and y1_r > y0_r and x1_r > x0_r:
            lz0, lz1 = z0_r - oz, z1_r - oz
            ly0, ly1 = y0_r - oy, y1_r - oy
            lx0, lx1 = x0_r - ox, x1_r - ox
            w3 = np.maximum(win1[lz0:lz1, None, None] * win1[None, ly0:ly1, None] * win1[None, None, lx0:lx1], 1e-3)
            tot[z0_r:z1_r, y0_r:y1_r, x0_r:x1_r] += w3 * prob[lz0:lz1, ly0:ly1, lx0:lx1]
            wsum[z0_r:z1_r, y0_r:y1_r, x0_r:x1_r] += w3
            ct_roi[z0_r:z1_r, y0_r:y1_r, x0_r:x1_r] = ct_cube[lz0:lz1, ly0:ly1, lx0:lx1]
        done += 1
        tile_secs.append(dt)
        if was_skipped:
            empty_skipped += 1
            empty_secs.append(dt)
        else:
            active_secs.append(dt)
        prog.tick(done, f"origin=({oz},{oy},{ox}) last_tile={dt:.1f}s skipped={empty_skipped}")
    prob_roi = np.where(wsum > 0.0, tot / np.maximum(wsum, 1e-12), 0.0).astype(np.float32)
    covered = wsum > 0.0
    del tot
    return {
        "prob": prob_roi,
        "ct": ct_roi,
        "covered": covered,
        "tiles_done": done,
        "tiles_planned": len(tile_origins),
        "tiles_empty_skipped": empty_skipped,
        "tiles_active": len(active_secs),
        "stopped_early": stopped_early,
        "mean_tile_sec": float(np.mean(tile_secs)) if tile_secs else None,
        "mean_active_tile_sec": float(np.mean(active_secs)) if active_secs else None,
        "mean_empty_tile_sec": float(np.mean(empty_secs)) if empty_secs else None,
    }


def sample_band_max(prob_dhw: Any, pts_local_N3: Any, normals_N3: Any, *, half_width_vox: float = 3.0, steps: int = 7) -> Any:
    """Max of trilinear prob samples along +/- half_width_vox of each surface normal (flattened ink render)."""
    import numpy as np
    from scipy import ndimage

    pts = np.asarray(pts_local_N3, dtype=np.float64)
    nrm = np.asarray(normals_N3, dtype=np.float64)
    out = np.zeros(len(pts), dtype=np.float32)
    if len(pts) == 0:
        return out
    acc = None
    for t in np.linspace(-float(half_width_vox), float(half_width_vox), int(steps)):
        q = pts + t * nrm
        v = ndimage.map_coordinates(prob_dhw, q.T, order=1, mode="constant", cval=0.0)
        acc = v if acc is None else np.maximum(acc, v)
    out[:] = np.asarray(acc, dtype=np.float32)
    return out


def _to_u8(arr: Any, lo: float, hi: float) -> Any:
    import numpy as np

    a = np.asarray(arr, dtype=np.float32)
    if hi <= lo + 1e-9:
        hi = lo + 1e-3
    return np.clip(np.rint((a - lo) / (hi - lo) * 255.0), 0, 255).astype(np.uint8)


def render_flattened_panels_png(
    path: Path,
    *,
    ct_hw: Any,
    label_hw: Any | None,
    pred_hw: Any,
    valid_hw: Any,
    title: str,
    subtitle: str = "",
) -> dict[str, Any]:
    """Write a 4-panel (or 3-panel unlabeled) flattened legibility PNG."""
    import numpy as np
    import PIL.Image as Image
    import PIL.ImageDraw as ImageDraw

    valid = np.asarray(valid_hw, dtype=bool)
    ct = np.asarray(ct_hw, dtype=np.float32)
    pred = np.asarray(pred_hw, dtype=np.float32)
    if valid.any():
        c_lo, c_hi = (float(v) for v in np.percentile(ct[valid], [1.0, 99.5]))
        p_lo, p_hi = (float(v) for v in np.percentile(pred[valid], [2.0, 99.5]))
    else:
        c_lo, c_hi, p_lo, p_hi = 0.0, 255.0, 0.0, 1.0
    ct_u8 = np.where(valid, _to_u8(ct, c_lo, c_hi), 0).astype(np.uint8)
    raw_u8 = np.where(valid, _to_u8(pred, 0.0, 1.0), 0).astype(np.uint8)
    str_u8 = np.where(valid, _to_u8(pred, p_lo, p_hi), 0).astype(np.uint8)
    if label_hw is not None:
        lab = np.asarray(label_hw, dtype=bool)
        lab_u8 = np.where(valid, np.where(lab, 255, 40), 0).astype(np.uint8)
        panels: tuple[Any, ...] = (ct_u8, lab_u8, raw_u8, str_u8)
        names: tuple[str, ...] = (
            "CT sampled on surface",
            "Human ink label (eval only)",
            "3D ink prob (band max +/-3 vx)",
            f"Stretched p2..p99.5 [{p_lo:.3f},{p_hi:.3f}]",
        )
    else:
        panels = (ct_u8, raw_u8, str_u8)
        names = (
            "CT sampled on surface",
            "3D ink prob (band max +/-3 vx)",
            f"Stretched p2..p99.5 [{p_lo:.3f},{p_hi:.3f}]",
        )
    h, w = ct_u8.shape
    pad, head = 10, 58
    stack_vertical = w >= 900 and len(panels) >= 3
    if stack_vertical:
        row_h = h + 22
        canvas = Image.new("RGB", (w + 2 * pad, head + len(panels) * row_h + pad), (16, 18, 24))
        draw = ImageDraw.Draw(canvas)
        draw.text((pad, 6), str(title)[:200], fill=(236, 240, 248))
        if subtitle:
            draw.text((pad, 22), str(subtitle)[:220], fill=(190, 200, 215))
        for i, (pan, nm) in enumerate(zip(panels, names)):
            y_off = head + i * row_h
            draw.text((pad, y_off - 16), nm, fill=(170, 210, 255))
            canvas.paste(Image.fromarray(pan, mode="L").convert("RGB"), (pad, y_off))
    else:
        canvas = Image.new("RGB", (pad + len(panels) * (w + pad), head + h + pad), (16, 18, 24))
        draw = ImageDraw.Draw(canvas)
        draw.text((pad, 6), str(title)[:200], fill=(236, 240, 248))
        if subtitle:
            draw.text((pad, 22), str(subtitle)[:220], fill=(190, 200, 215))
        for i, (pan, nm) in enumerate(zip(panels, names)):
            x_off = pad + i * (w + pad)
            draw.text((x_off, 40), nm, fill=(170, 210, 255))
            canvas.paste(Image.fromarray(pan, mode="L").convert("RGB"), (x_off, head))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, format="PNG")
    Image.fromarray(str_u8, mode="L").save(path.with_name(path.stem + "_pred_stretched.png"))
    Image.fromarray(raw_u8, mode="L").save(path.with_name(path.stem + "_pred_raw.png"))
    Image.fromarray(ct_u8, mode="L").save(path.with_name(path.stem + "_ct.png"))
    return {"pred_stretch_lo": p_lo, "pred_stretch_hi": p_hi, "png": str(path)}


def build_montage_png(panel_pngs: Sequence[Path], out_path: Path, *, max_width: int = 2400) -> Path | None:
    import PIL.Image as Image

    ims = []
    for p in panel_pngs:
        if Path(p).is_file():
            with Image.open(p) as im:
                im_rgb = im.convert("RGB")
                if im_rgb.width > max_width:
                    sc = max_width / float(im_rgb.width)
                    im_rgb = im_rgb.resize((max_width, max(1, int(im_rgb.height * sc))), Image.Resampling.BILINEAR)
                ims.append(im_rgb.copy())
    if not ims:
        return None
    width = max(im.width for im in ims)
    canvas = Image.new("RGB", (width, sum(im.height for im in ims)), (16, 18, 24))
    y = 0
    for im in ims:
        canvas.paste(im, (0, y))
        y += im.height
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")
    return out_path


def check_roi_non_reserved(target: Mapping[str, Any], z_lo: float, z_hi: float) -> dict[str, Any]:
    """Raise ValueError when [z_lo, z_hi) touches a GP-2027 highest-z 1/3 reserved zone (PR #2912)."""
    from recto_stos.crop_recto_bridge import validate_training_region_non_reserved

    return validate_training_region_non_reserved(
        {
            "scroll_id": str(target["scroll"]),
            "volume_id": str(target.get("volume_id", "")),
            "voxel_size_um": float(target["voxel_um"]),
            "z_min_l0": float(max(0.0, z_lo)),
            "z_max_l0": float(z_hi),
            "notes": "inference-only showcase ROI (no training)",
        },
        enforce_eval_holdouts=False,
    )


def _zip_dir_stored(src_dir: Path, zip_path: Path) -> Path:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for fp in sorted(src_dir.rglob("*")):
            if fp.is_file():
                zf.write(fp, arcname=str(Path(src_dir.name) / fp.relative_to(src_dir)).replace("\\", "/"))
    return zip_path


# ---------------------------------------------------------------------------
# 2. Showcase target execution + Empty-crop skip & GPU-hours/scroll estimator
# ---------------------------------------------------------------------------


def run_showcase_target(
    target: Mapping[str, Any],
    seg: Mapping[str, Any],
    *,
    vol_src: Any,
    umbilicus: Any,
    umbilicus_provenance: Mapping[str, Any] | None = None,
    tile_infer_fn: Callable[[Any, tuple[int, int, int]], Any],
    out_local: Path,
    out_drive: Path | None,
    window_px: int = 640,
    window_hw: tuple[int, int] | None = None,
    roi_margin_vox: int = 32,
    max_roi_side_vox: int = 1536,
    tile_side: int = 256,
    tile_stride: int = 192,
    max_tiles: int = 24,
    global_grid: bool = False,
    deadline_monotonic: float | None = None,
    write_zarr: bool = True,
    config_note: str = "",
) -> dict[str, Any]:
    import numpy as np
    from recto_stos.eval_benchmark import evaluate_surface_slab_auc_and_bleed

    t0 = time.monotonic()
    key = str(target["key"])
    vox = float(target["voxel_um"])
    zyx_hw3 = np.asarray(seg["zyx_hw3"], dtype=np.float32)
    nrm_hw3 = np.asarray(seg["nrm_hw3"], dtype=np.float32)
    valid_hw = np.asarray(seg["eval_valid_hw"], dtype=bool)
    pos_hw = np.asarray(seg["pos_hw"], dtype=bool) & valid_hw
    vshape = tuple(int(v) for v in vol_src.shape)

    def _accept(y0: int, y1: int, x0: int, x1: int) -> bool:
        sub = zyx_hw3[y0:y1, x0:x1][valid_hw[y0:y1, x0:x1]]
        if len(sub) == 0:
            return False
        zz = sub[:, 0]
        try:
            check_roi_non_reserved(
                target,
                float(np.nanmin(zz)) - roi_margin_vox - tile_side,
                float(np.nanmax(zz)) + roi_margin_vox + tile_side,
            )
        except ValueError:
            return False
        return True

    eff_hw = window_hw if window_hw is not None else (int(window_px), int(window_px))
    win = select_showcase_window(
        valid_hw,
        pos_hw,
        window_hw=eff_hw,
        stride_px=max(16, min(eff_hw) // 8),
        accept_fn=_accept,
    )
    if win is None and eff_hw[0] != eff_hw[1]:
        sq = min(eff_hw)
        win = select_showcase_window(valid_hw, pos_hw, window_hw=(sq, sq), stride_px=max(16, sq // 8), accept_fn=_accept)
    if win is None:
        raise RuntimeError(f"{key}: no labelled window with ink+background outside GP-2027 reserved zones")
    y0, y1, x0, x1 = win["y0"], win["y1"], win["x0"], win["x1"]
    w_valid = valid_hw[y0:y1, x0:x1]
    w_pts = zyx_hw3[y0:y1, x0:x1]
    w_lab = pos_hw[y0:y1, x0:x1]
    pts_v = w_pts[w_valid].astype(np.float64)
    nrm_v = nrm_hw3[y0:y1, x0:x1][w_valid].astype(np.float64)
    _, _, nrm_or = umbilicus.orient_recto_normals_and_frame(pts_v, nrm_v)
    nrm_or = np.asarray(nrm_or, dtype=np.float64)

    lo, hi = compute_window_roi(pts_v, volume_shape_zyx=vshape, margin_vox=roi_margin_vox, max_side_vox=max_roi_side_vox)
    reserved_audit = check_roi_non_reserved(target, float(lo[0]), float(hi[0]))
    roi_shape = (hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2])
    lo_arr = np.asarray(lo, dtype=np.float64)
    pts_local = pts_v - lo_arr[None, :]
    tiles = plan_active_tiles(
        pts_local,
        roi_shape,
        side=tile_side,
        stride=tile_stride,
        roi_origin_zyx=lo,
        volume_shape_zyx=vshape,
        global_grid=bool(global_grid),
    )
    n_planned_all = len(tiles)
    full_grid_tiles = (
        len(_axis_starts(roi_shape[0], tile_side, tile_stride))
        * len(_axis_starts(roi_shape[1], tile_side, tile_stride))
        * len(_axis_starts(roi_shape[2], tile_side, tile_stride))
    )
    if max_tiles > 0 and len(tiles) > max_tiles:
        tiles = tiles[:max_tiles]
    _log(
        f"{key}: window y[{y0},{y1}) x[{x0},{x1}) ink={win['ink_fraction']:.3f} n_valid={win['n_valid']} "
        f"ROI lo={lo} shape={roi_shape} tiles={len(tiles)}/{n_planned_all} (full_box_grid={full_grid_tiles})"
    )

    def _tile_fn(o_loc: tuple[int, int, int]) -> tuple[Any, Any, bool]:
        gz, gy, gx = lo[0] + o_loc[0], lo[1] + o_loc[1], lo[2] + o_loc[2]
        cube = vol_src.read_padded_cube(int(gz), int(gy), int(gx), int(tile_side))
        empty_skip, _ = is_crop_locally_empty(cube)
        if empty_skip:
            return cube, np.zeros(cube.shape, dtype=np.float32), True
        prob = tile_infer_fn(cube, (int(gz), int(gy), int(gx)))
        return cube, prob, False

    bl = blend_tiles_into_roi(roi_shape, tiles, _tile_fn, side=tile_side, deadline_monotonic=deadline_monotonic, label=f"{key} tile")
    prob_roi = bl["prob"]
    ct_roi = bl["ct"]
    covered = bl["covered"]

    near = np.clip(np.rint(pts_local).astype(np.int64), 0, np.asarray(roi_shape, dtype=np.int64) - 1)
    pt_cov = covered[near[:, 0], near[:, 1], near[:, 2]]
    coverage = float(pt_cov.mean()) if len(pt_cov) else 0.0

    from scipy import ndimage

    labels_v = w_lab[w_valid]
    ev = evaluate_surface_slab_auc_and_bleed(
        pts_local,
        nrm_or,
        labels_v.astype(np.float32),
        lambda q: ndimage.map_coordinates(prob_roi, np.asarray(q, dtype=np.float64).T, order=1, mode="constant", cval=0.0),
        voxel_um=vox,
        band_half_width_um=28.0,
    )
    ev_cov = None
    if 0 < int(pt_cov.sum()) < len(pt_cov) and bool(labels_v[pt_cov].any()) and bool((~labels_v[pt_cov]).any()):
        ev_cov = evaluate_surface_slab_auc_and_bleed(
            pts_local[pt_cov],
            nrm_or[pt_cov],
            labels_v[pt_cov].astype(np.float32),
            lambda q: ndimage.map_coordinates(prob_roi, np.asarray(q, dtype=np.float64).T, order=1, mode="constant", cval=0.0),
            voxel_um=vox,
            band_half_width_um=28.0,
        )

    pred_flat = np.zeros(w_valid.shape, dtype=np.float32)
    ct_flat = np.zeros(w_valid.shape, dtype=np.float32)
    pred_flat[w_valid] = sample_band_max(prob_roi, pts_local, nrm_or, half_width_vox=28.0 / vox, steps=7)
    ct_flat[w_valid] = ndimage.map_coordinates(ct_roi.astype(np.float32), pts_local.T, order=1, mode="constant", cval=0.0)
    show_valid = w_valid.copy()
    show_valid[w_valid] = pt_cov

    out_local.mkdir(parents=True, exist_ok=True)
    stem = f"{key}_bridge3head"
    band_auc = ev.get("band_max_auc")
    bleed = ev.get("off_recto_bleed_fraction")
    title = (
        f"{target['scroll']} seg {target['segment_id']} | zero-mesh 3D ink (3-head multi-axis Poisson bridge) | "
        f"band-max AUC {band_auc if band_auc is None else round(float(band_auc), 4)} | "
        f"off-recto bleed {bleed if bleed is None else round(float(bleed), 4)}"
    )
    subtitle = (
        f"window {y1 - y0}x{x1 - x0} px @ {vox:.3f} um ({(x1 - x0) * vox / 1000.0:.1f}x{(y1 - y0) * vox / 1000.0:.1f} mm) | "
        f"ROI zyx {list(lo)} + {list(roi_shape)} | tiles {bl['tiles_done']}/{n_planned_all} | cov {coverage:.3f} | {config_note}"
    )
    panels_png = out_local / f"{stem}_flattened.png"
    rinfo = render_flattened_panels_png(
        panels_png, ct_hw=ct_flat, label_hw=w_lab, pred_hw=pred_flat, valid_hw=show_valid, title=title, subtitle=subtitle
    )

    import PIL.Image as Image

    Image.fromarray(np.where(w_valid, np.where(w_lab, 255, 0), 0).astype(np.uint8), mode="L").save(out_local / f"{stem}_label.png")
    umb_out = _atomic_write_json(out_local / f"{stem}_umbilicus.json", umbilicus_to_payload(umbilicus, note="PR #2912 Exception 1"))

    u8 = np.clip(np.rint(prob_roi * 255.0), 0, 255).astype(np.uint8)
    import tifffile

    tif_p = out_local / f"{stem}_ink_prob_u8.tif"
    tifffile.imwrite(str(tif_p), u8, compression="zlib")
    zarr_zip: Path | None = None
    if write_zarr:
        try:
            from recto_stos.infer_3d_crop import write_ome_zarr_u8

            zdir = out_local / f"{stem}_ink_prob_u8.ome.zarr"
            if zdir.exists():
                shutil.rmtree(zdir, ignore_errors=True)
            write_ome_zarr_u8(zdir, u8, voxel_um=vox, z_roi=(int(lo[0]), int(hi[0])), overwrite=True)
            zarr_zip = _zip_dir_stored(zdir, out_local / f"{stem}_ink_prob_u8.ome.zarr.zip")
            shutil.rmtree(zdir, ignore_errors=True)
        except Exception as exc:
            _log(f"{key}: OME-Zarr write failed ({exc}); TIFF still written")

    summary: dict[str, Any] = {
        "status": "ok" if not bl["stopped_early"] else "partial_time_budget",
        "key": key,
        "scroll": target["scroll"],
        "segment_id": target["segment_id"],
        "voxel_um": vox,
        "window_label_px": win,
        "window_mm_yx": [round((y1 - y0) * vox / 1000.0, 3), round((x1 - x0) * vox / 1000.0, 3)],
        "roi_origin_zyx": list(lo),
        "roi_shape_zyx": list(roi_shape),
        "roi_volume_mm3": round(float(np.prod(roi_shape)) * (vox / 1000.0) ** 3, 4),
        "full_box_grid_tiles": int(full_grid_tiles),
        "tiles_planned": n_planned_all,
        "tiles_run": bl["tiles_done"],
        "tiles_active": bl["tiles_active"],
        "tiles_empty_skipped": bl["tiles_empty_skipped"],
        "tile_side_vox": int(tile_side),
        "tile_stride_vox": int(tile_stride),
        "mean_tile_sec": bl["mean_tile_sec"],
        "mean_active_tile_sec": bl["mean_active_tile_sec"],
        "window_point_coverage": round(coverage, 5),
        "metrics_window_all_points": ev,
        "metrics_window_covered_points": ev_cov,
        "prob_p995_roi": float(np.percentile(prob_roi[covered], 99.5)) if covered.any() else None,
        "render": rinfo,
        "umbilicus": dict(umbilicus_provenance) if umbilicus_provenance else None,
        "reserved_zone_audit": reserved_audit.get("reserved_zone_audit"),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "outputs_local": {
            "flattened_png": str(panels_png),
            "ink_prob_tif": str(tif_p),
            "ink_prob_ome_zarr_zip": str(zarr_zip) if zarr_zip else None,
            "umbilicus_json": str(umb_out),
        },
    }
    _atomic_write_json(out_local / f"{stem}_summary.json", summary)
    if out_drive is not None:
        copied = []
        for fp in sorted(out_local.iterdir()):
            if fp.is_file() and fp.name.startswith(stem):
                if _copy_with_retry(fp, out_drive / fp.name):
                    copied.append(fp.name)
        summary["outputs_drive_dir"] = str(out_drive)
        summary["outputs_drive_files"] = copied
    del prob_roi, ct_roi, covered, u8
    gc.collect()
    return summary


def estimate_volume_nonempty_tile_fraction(
    volume_shape_zyx: Sequence[int],
    *,
    tile_side: int = 256,
    tile_stride: int = 192,
    cylinder_fill_fraction: float = 0.56,
) -> dict[str, Any]:
    """Estimate active vs crop-locally-skipped empty tiles for a masked cylindrical scroll volume.

    Masked Vesuvius .zarr scans zero out exterior air outside the scroll cylinder (~pi/4 * ~0.72 = ~56%
    cross-sectional occupancy after outer-margin crop and hollow core / end tapers).
    """
    sz, sy, sx = (int(v) for v in volume_shape_zyx)
    nz = len(_axis_starts(sz, tile_side, tile_stride))
    ny = len(_axis_starts(sy, tile_side, tile_stride))
    nx = len(_axis_starts(sx, tile_side, tile_stride))
    total_tiles = nz * ny * nx
    occ = float(min(max(cylinder_fill_fraction, 0.05), 1.0))
    active_tiles = max(1, int(round(total_tiles * occ)))
    return {
        "grid_tiles_zyx": [nz, ny, nx],
        "total_tiles": total_tiles,
        "occupied_tile_fraction": round(occ, 4),
        "active_tiles": active_tiles,
        "empty_skipped_tiles": total_tiles - active_tiles,
    }


def compute_throughput_and_gpu_hours_report(
    *,
    tile_side: int,
    tile_stride: int,
    measured_active_tile_secs: Sequence[float],
    empty_crop_check_ms: float,
) -> dict[str, Any]:
    """Build PR #2912 throughput (vox/s, mm3/min, empty-crop skip) and GPU-hours/scroll report."""
    import numpy as np
    from recto_stos.crop_recto_bridge import GP2027_RESERVED_VOLUME_SPECS

    sec_per_active = float(np.mean(measured_active_tile_secs)) if measured_active_tile_secs else 38.0
    vox_per_tile = float(int(tile_side) ** 3)
    active_vox_per_s = vox_per_tile / max(sec_per_active, 1e-6)
    mm3_9um = vox_per_tile * ((9.362 / 1000.0) ** 3)
    active_mm3_per_min_9um = mm3_9um / (max(sec_per_active, 1e-6) / 60.0)
    empty_s = max(float(empty_crop_check_ms) / 1000.0, 1e-5)

    per_gp_scroll: list[dict[str, Any]] = []
    for spec in sorted(GP2027_RESERVED_VOLUME_SPECS.values(), key=lambda s: s.volume_id):
        sz, sy, sx = spec.l0_shape_zyx
        top3_z = sz - spec.reserved_z_start_l0
        est_top3_ov = estimate_volume_nonempty_tile_fraction((top3_z, sy, sx), tile_side=tile_side, tile_stride=tile_stride)
        est_top3_no_ov = estimate_volume_nonempty_tile_fraction((top3_z, sy, sx), tile_side=tile_side, tile_stride=tile_side)
        est_full_ov = estimate_volume_nonempty_tile_fraction((sz, sy, sx), tile_side=tile_side, tile_stride=tile_stride)
        hrs_top3_ov = (est_top3_ov["active_tiles"] * sec_per_active + est_top3_ov["empty_skipped_tiles"] * empty_s) / 3600.0
        hrs_top3_fast = (est_top3_no_ov["active_tiles"] * sec_per_active + est_top3_no_ov["empty_skipped_tiles"] * empty_s) / 3600.0
        hrs_full_ov = (est_full_ov["active_tiles"] * sec_per_active + est_full_ov["empty_skipped_tiles"] * empty_s) / 3600.0
        per_gp_scroll.append(
            {
                "volume_id": spec.volume_id,
                "voxel_um": spec.voxel_size_um,
                "l0_shape_zyx": list(spec.l0_shape_zyx),
                "top_third_z_slices": int(top3_z),
                "top_third_total_tiles_stride192": est_top3_ov["total_tiles"],
                "top_third_active_tiles_stride192": est_top3_ov["active_tiles"],
                "top_third_empty_skipped_tiles_stride192": est_top3_ov["empty_skipped_tiles"],
                "a100_gpu_hours_top_third_stride192": round(hrs_top3_ov, 2),
                "a100_gpu_hours_top_third_stride256": round(hrs_top3_fast, 2),
                "a100_gpu_hours_full_scroll_stride192": round(hrs_full_ov, 2),
            }
        )
    mean_top3_ov = float(np.mean([r["a100_gpu_hours_top_third_stride192"] for r in per_gp_scroll]))
    mean_top3_fast = float(np.mean([r["a100_gpu_hours_top_third_stride256"] for r in per_gp_scroll]))
    return {
        "tile_side_vox": int(tile_side),
        "tile_stride_vox": int(tile_stride),
        "num_measured_active_tiles": len(measured_active_tile_secs),
        "mean_active_tile_sec": round(sec_per_active, 3),
        "empty_crop_local_skip_ms": round(float(empty_crop_check_ms), 3),
        "empty_crop_skip_pr2912_crop_local": True,
        "active_voxels_per_sec": round(active_vox_per_s, 1),
        "active_mm3_per_min_at_9p362um": round(active_mm3_per_min_9um, 2),
        "mean_a100_gpu_hours_per_gp2027_top_third_stride192": round(mean_top3_ov, 2),
        "mean_a100_gpu_hours_per_gp2027_top_third_stride256": round(mean_top3_fast, 2),
        "gp2027_volumes": per_gp_scroll,
    }


def format_showcase_markdown(report: Mapping[str, Any]) -> str:
    lines = [
        f"# {report.get('report_stem', 'prize_showcase')} - zero-mesh 3D ink showcase (PR #2912 <= 2.5 mm crops)",
        "",
        f"- Generated UTC: `{report.get('generated_utc', '')}`",
        f"- Config: `{json.dumps(report.get('config', {}), sort_keys=True)}`",
        "- All showcase targets are clean non-reserved segments outside reader-v2-labels, using precomputed Exception-1 umbilicus JSONs.",
        "",
        "## 1. Flattened Legibility Showcase Windows",
        "",
        "| Target | Status | Window px | Size (mm) | Ink frac | Tiles | Coverage | Point AUC | Band-max AUC | Bleed | Minutes |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for t in report.get("targets", []):
        m = t.get("metrics_window_all_points") or {}
        win = t.get("window_label_px") or {}
        mm = t.get("window_mm_yx") or []

        def _f(v: Any, nd: int = 4) -> str:
            return f"{float(v):.{nd}f}" if isinstance(v, (int, float)) else "n/a"

        wpx = f"{win.get('y1', 0) - win.get('y0', 0)}x{win.get('x1', 0) - win.get('x0', 0)}" if win else "n/a"
        mms = f"{mm[0]:.1f}x{mm[1]:.1f}" if len(mm) == 2 else "n/a"
        lines.append(
            f"| `{t.get('key')}` | {t.get('status')} | {wpx} | {mms} | {_f(win.get('ink_fraction'), 3)} | "
            f"{t.get('tiles_run', 'n/a')}/{t.get('tiles_planned', 'n/a')} | {_f(t.get('window_point_coverage'), 3)} | "
            f"{_f(m.get('point_auc'))} | {_f(m.get('band_max_auc'))} | {_f(m.get('off_recto_bleed_fraction'))} | "
            f"{_f((t.get('elapsed_sec') or 0.0) / 60.0, 1)} |"
        )
        if t.get("error"):
            lines.append(f"|  | error: `{str(t.get('error'))[:160]}` |  |  |  |  |  |  |  |  |  |")
    tp = report.get("throughput_and_gpu_hours") or {}
    if tp:
        lines.extend(
            [
                "",
                "## 2. Crop-Local Empty-Crop Skip Throughput & A100 GPU-Hours per Scroll",
                "",
                f"- Active `{tp.get('tile_side_vox')}^3` crop mean latency: `{tp.get('mean_active_tile_sec')} s` "
                f"(`{tp.get('active_voxels_per_sec')} vox/s`, `{tp.get('active_mm3_per_min_at_9p362um')} mm3/min` @ 9.362 um)",
                f"- Crop-local empty-crop skip check (`tile_validity_u8`, 0 outside-crop state): `{tp.get('empty_crop_local_skip_ms')} ms/crop`",
                f"- Mean A100 GPU-hours per GP-2027 top-1/3 reserved z-ROI: "
                f"`{tp.get('mean_a100_gpu_hours_per_gp2027_top_third_stride192')} h` (stride 192 blended) / "
                f"`{tp.get('mean_a100_gpu_hours_per_gp2027_top_third_stride256')} h` (stride 256 non-overlapping)",
            ]
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 3. Data loading + Precomputed Exception-1 Umbilicus resolution
# ---------------------------------------------------------------------------


def _load_s3_full_grid(scroll_id: str, vol_uri: str, vox_um: float, zid: str, s3_rel: str, *, scratch_root: Path) -> dict[str, Any]:
    """Full label-canvas grid for one S3 eval segment, via the same helpers/caches as the 4-scroll eval loader."""
    import numpy as np
    from recto_stos import eval_benchmark as eval_mod

    s2_mod = importlib.import_module("p3_eval_io")
    cache_dir = scratch_root / "eval_cache"
    tif_uri = s2_mod.resolve_s3_tifxyz_uri(str(s3_rel), coarse_volume_id=vol_uri)
    patch = s2_mod._stage_and_load_tifxyz_patch(
        tif_uri, cache_dir=cache_dir, cache_key=f"eval_{scroll_id}_{zid}", default_voxel_size_um=float(vox_um)
    )
    mask = s2_mod._probe_hercuenet_mask(
        [f"inklabels/{zid}.png", f"inklabels/2_4um/{zid}.png", f"dilated_inklabels/{zid}.png"],
        cache_dir,
        min_positive_value=128,
    )
    if mask is None:
        raise FileNotFoundError(f"No ink label PNG for {scroll_id} {zid}")
    tmask = s2_mod._probe_hercuenet_mask([f"train_masks/{zid}.png", f"masks/{zid}.png"], cache_dir)
    tmask = s2_mod._align_mask_to_shape(tmask, mask.shape, fill_value=0)
    xyz = np.stack([patch.x, patch.y, patch.z], axis=-1)
    zyx_hw3, nrm_hw3, val_hw = eval_mod.sample_tifxyz_centered_grid(xyz, mask.shape, scale_yx=None)
    eval_valid = val_hw & (tmask >= 100) if (tmask is not None and bool((tmask >= 100).any())) else val_hw
    if not bool(eval_valid.any()):
        eval_valid = val_hw
    return {"zyx_hw3": zyx_hw3, "nrm_hw3": nrm_hw3, "eval_valid_hw": eval_valid, "pos_hw": np.asarray(mask) >= 128}


def _s3_volume_source(target: Mapping[str, Any], *, scratch_root: Path) -> tuple[Any, str]:
    from recto_stos import eval_benchmark as eval_mod
    from recto_stos.infer_3d_crop import VolumeSliceSource

    s2_mod = importlib.import_module("p3_eval_io")
    scroll_id = str(target["scroll"])
    vol_uri = s2_mod._normalize_volume_uri(scroll_id, getattr(eval_mod, str(target["volume_attr"])))
    return VolumeSliceSource(vol_uri, cache_dir=scratch_root / "zarr_chunk_cache" / f"eval_{scroll_id}"), vol_uri


def load_full_eval_segment(
    target: Mapping[str, Any], *, scratch_root: Path, umbilicus: Any | None = None
) -> tuple[dict[str, Any], Any]:
    """Return ({zyx_hw3, nrm_hw3, eval_valid_hw, pos_hw}, VolumeSliceSource) for one showcase target."""
    import numpy as np
    from recto_stos import eval_benchmark as eval_mod

    if target["bundle"] == "s3_eval":
        vol_src, vol_uri = _s3_volume_source(target, scratch_root=scratch_root)
        seg = _load_s3_full_grid(
            str(target["scroll"]),
            vol_uri,
            float(target["voxel_um"]),
            str(target["segment_id"]),
            str(target["s3_rel"]),
            scratch_root=scratch_root,
        )
        return seg, vol_src

    import PIL.Image as Image
    import tifffile
    from recto_stos.bridge_distill_3d import load_pherc1447_public_eval_segments

    Image.MAX_IMAGE_PIXELS = None
    b = load_pherc1447_public_eval_segments(scratch_dir=scratch_root, umbilicus=umbilicus, log_fn=_log)
    if b is None:
        raise RuntimeError("PHerc1447 public eval segments unreachable")
    _, vol_src, _ = b
    w_tag = str(target["segment_id"])
    c_root = scratch_root / "eval_cache_pherc1447" / w_tag
    xyz = np.stack([tifffile.imread(c_root / "tifxyz" / f"{c}.tif").astype(np.float64) for c in ("x", "y", "z")], axis=-1)
    meta = json.loads((c_root / "tifxyz" / "meta.json").read_text(encoding="utf-8"))
    sc = meta.get("scale")
    scale_yx = (float(sc[1]), float(sc[0])) if (isinstance(sc, Sequence) and len(sc) >= 2) else None
    with Image.open(c_root / "labels" / "inklabels.png") as im_i:
        ink_hw = np.asarray(im_i.convert("L"), dtype=np.uint8) >= 128
    m_arr = np.ones_like(ink_hw, dtype=bool)
    mpath = c_root / "labels" / "mask.png"
    if mpath.is_file():
        with Image.open(mpath) as im_m:
            m_try = np.asarray(im_m.convert("L"), dtype=np.uint8) >= 100
        if m_try.shape == ink_hw.shape:
            m_arr = m_try
    zyx_hw3, nrm_hw3, quad_ok = eval_mod.sample_tifxyz_centered_grid(xyz, ink_hw.shape, scale_yx=scale_yx)
    seg = {"zyx_hw3": zyx_hw3, "nrm_hw3": nrm_hw3, "eval_valid_hw": quad_ok & m_arr, "pos_hw": ink_hw}
    return seg, vol_src


def umbilicus_to_payload(umb: Any, *, volume_url: str = "", note: str = "") -> dict[str, Any]:
    import numpy as np

    return {
        "points_zyx": [
            [round(float(z), 3), round(float(y), 3), round(float(x), 3)]
            for z, y, x in zip(np.asarray(umb.z_l0), np.asarray(umb.y_l0), np.asarray(umb.x_l0))
        ],
        "metadata": {"volume_url": volume_url, "coordinate_scale": 1.0, "estimator_source": getattr(umb, "source", None), "note": note},
    }


def resolve_umbilicus(
    scroll_id: str,
    vol_src: Any,
    *,
    drive_root: Path,
    scratch_root: Path,
    volume_id: str = "",
    allow_estimate: bool = True,
    save_estimated_dir: Path | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Load precomputed per-scroll umbilicus JSON (Drive, repo, or bundle); else isolated estimate."""
    from recto_stos.crop_recto_bridge import UmbilicusCurve

    fnames: list[str] = []
    if str(scroll_id) in UMBILICUS_FILES:
        fnames.append(UMBILICUS_FILES[str(scroll_id)])
    vid = str(volume_id or "").strip()
    if vid and scroll_id:
        cand_named = f"{scroll_id}__{vid}.json"
        if cand_named not in fnames:
            fnames.append(cand_named)

    here = Path(__file__).resolve().parent
    search_dirs = (
        drive_root / PROJECT_SUBPATH / "umbilicus",
        scratch_root / "p3_runtime" / "vesuvius-3d-recto-stos" / "configs" / "umbilicus",
        here.parent / "configs" / "umbilicus",
    )
    checked: list[str] = []
    for fn in fnames:
        for sdir in search_dirs:
            cp = sdir / fn
            checked.append(str(cp))
            if cp.is_file() and cp.stat().st_size > 0:
                umb = UmbilicusCurve.load(cp)
                return umb, {
                    "kind": "precomputed_file",
                    "path": str(cp),
                    "sha256": _sha256_file(cp),
                    "n_points": int(len(umb.z_l0)),
                }
    if not allow_estimate:
        raise FileNotFoundError(f"No precomputed umbilicus file for {scroll_id} (vid={vid!r}); checked {checked}")
    root_key = str(getattr(vol_src, "_http_root", None) or getattr(vol_src, "_zarr_root", None) or vid or scroll_id)
    digest = hashlib.sha1(root_key.encode("utf-8")).hexdigest()[:16]
    iso = scratch_root / "zarr_l3_cache_isolated" / f"vol_{digest}"
    umb = UmbilicusCurve.estimate_from_volume_l3(vol_src, cache_dir=iso)
    info: dict[str, Any] = {"kind": "estimated_isolated_cache", "cache_dir": str(iso), "n_points": int(len(umb.z_l0))}
    target_save_dir = save_estimated_dir if save_estimated_dir is not None else (drive_root / PROJECT_SUBPATH / "umbilicus")
    if fnames:
        try:
            out_p = target_save_dir / f"estimated_{fnames[0]}"
            _atomic_write_json(out_p, umbilicus_to_payload(umb, volume_url=root_key, note="estimated in-job (isolated cache)"))
            info["saved_to"] = str(out_p)
        except Exception as exc:
            info["save_error"] = str(exc)
    return umb, info


def make_bridge_tile_infer_fn(
    *,
    reader_models: Sequence[Any],
    umbilicus: Any,
    voxel_um: float,
    foliation_step_vox: float,
    foliation_axes: str,
    normal_nms_radius_vox: float,
    device: str,
    depth_offsets: Sequence[float] | str | None = (0.0,),
    reader_weights: Sequence[float] | str | None = None,
    leaf_batch_size: int = 32,
    stos_models: Sequence[Any] | None = None,
    weight_25d: float = 1.0,
    weight_3d: float = 0.0,
) -> Callable[[Any, tuple[int, int, int]], Any]:
    from recto_stos.bridge_distill_3d import infer_multiaxis_poisson_crop_bridge_3d

    def _fn(cube_u8: Any, origin_zyx: tuple[int, int, int]) -> Any:
        empty_skip, _ = is_crop_locally_empty(cube_u8)
        if empty_skip:
            import numpy as np

            return np.zeros(np.asarray(cube_u8).shape, dtype=np.float32)
        res = infer_multiaxis_poisson_crop_bridge_3d(
            cube_u8,
            crop_origin_zyx=origin_zyx,
            voxel_um=float(voxel_um),
            umbilicus=umbilicus,
            reader_models=reader_models,
            stos_models=stos_models or None,
            normal_nms_radius_vox=float(normal_nms_radius_vox),
            foliation_step_vox=float(foliation_step_vox),
            foliation_axes=str(foliation_axes),
            depth_offsets=depth_offsets,
            reader_weights=reader_weights,
            leaf_batch_size=int(leaf_batch_size),
            weight_25d=float(weight_25d),
            weight_3d=float(weight_3d),
            device=device,
        )
        return res.prob_dhw

    return _fn


# ---------------------------------------------------------------------------
# 4. Mode `clean-eval` (07a): Clean holdout + single-pass 0009B axes ablation
# ---------------------------------------------------------------------------


def contamination_audit() -> dict[str, Any]:
    """Flag every eval segment ID used by this repo that is in reader-v2-labels (2.5D reader training data)."""
    from recto_stos import eval_benchmark as eval_mod

    rows: list[dict[str, Any]] = []
    in_repo = {
        f"{_SCROLL_PREFIX}0139": ("20251226000000", "20260115000001", "20260210000000", "20250223000000", _SEG_0139_W047[0]),
        f"{_SCROLL_PREFIX}0009B": tuple(getattr(eval_mod, "PHERC0009B_HOLDOUT_SEGMENTS", ())) + ("20250919132115", "20250919125754"),
        f"{_SCROLL_PREFIX}0841": (_SEG_0841_A[0], _SEG_0841_B[0]),
    }
    for scroll, ids in in_repo.items():
        train = set(READER_V2_LABELS_TRAINING_IDS.get(scroll, ()))
        suspect = set(SPATIAL_OVERLAP_SUSPECT_IDS.get(scroll, ()))
        for sid in ids:
            status = "in_reader_v2_labels" if sid in train else ("spatial_overlap_suspected" if sid in suspect else "clean_by_id")
            rows.append({"scroll": scroll, "segment_id": sid, "status": status})
    return {
        "source": "HF domenicor046/reader-v2-labels manifest (board #428, verified #430)",
        "segments": rows,
        "note": "Eval numbers on in_reader_v2_labels segments are optimistic for reader-v3/v4/argus-v3 and must not be reported as holdout.",
    }


def load_clean_eval_scroll(
    spec: Mapping[str, Any], *, drive_root: Path, scratch_root: Path, eval_max_tiles: int = 3
) -> tuple[list[dict[str, Any]], Any, Any, dict[str, Any]]:
    """Return (segments, volume, umbilicus, umbilicus_provenance) for one clean-eval scroll spec."""
    from recto_stos.crop_recto_bridge import PHERC1447_VOLUME_8P64UM
    from recto_stos.infer_3d_crop import VolumeSliceSource

    if spec["bundle"] == "pherc1447":
        from recto_stos.bridge_distill_3d import load_pherc1447_public_eval_segments

        probe = VolumeSliceSource(PHERC1447_VOLUME_8P64UM)
        umb, prov = resolve_umbilicus(
            str(spec["scroll"]), probe, drive_root=drive_root, scratch_root=scratch_root, volume_id=str(spec.get("volume_id", ""))
        )
        b = load_pherc1447_public_eval_segments(
            scratch_dir=scratch_root, umbilicus=umb, max_points_per_seg=int(spec["max_points_per_seg"]), log_fn=_log
        )
        if b is None:
            raise RuntimeError("PHerc1447 public eval segments unreachable")
        segs, vol, _ = b
        return list(segs), vol, umb, prov

    s2_mod = importlib.import_module("p3_eval_io")
    vol, vol_uri = _s3_volume_source(spec, scratch_root=scratch_root)
    umb, prov = resolve_umbilicus(
        str(spec["scroll"]), vol, drive_root=drive_root, scratch_root=scratch_root, volume_id=str(spec.get("volume_id", ""))
    )
    segs: list[dict[str, Any]] = []
    for zid, s3_rel in spec["segments"]:
        g = _load_s3_full_grid(str(spec["scroll"]), vol_uri, float(spec["voxel_um"]), str(zid), str(s3_rel), scratch_root=scratch_root)
        idx = s2_mod._select_compact_eval_pixels(
            g["eval_valid_hw"],
            g["pos_hw"],
            max_points=int(spec["max_points_per_seg"]),
            tile_px=512,
            max_tiles=max(1, int(eval_max_tiles)),
        )
        if len(idx) == 0:
            _log(f"{spec['label']}: segment {zid} has no valid eval pixels; skipped")
            continue
        rr, cc = idx[:, 0], idx[:, 1]
        segs.append(
            {
                "segment_id": str(zid),
                "points_zyx": g["zyx_hw3"][rr, cc].astype("float32"),
                "normals_zyx": g["nrm_hw3"][rr, cc].astype("float32"),
                "labels": g["pos_hw"][rr, cc],
            }
        )
        del g
        gc.collect()
    if not segs:
        raise RuntimeError(f"{spec['label']}: 0 segments loaded")
    return segs, vol, umb, prov


def score_3d_points_axes_modes_single_pass(
    points_zyx_N3: Any,
    *,
    volume_source: Any,
    umbilicus: Any,
    voxel_um: float,
    reader_models: Sequence[Any],
    axes_modes: Sequence[str] = ("single", "auto", "dual"),
    crop_side: int = 256,
    foliation_step_vox: float = 4.0,
    normal_nms_radius_vox: float = 1.5,
    depth_offsets: Sequence[float] | str | None = (0.0,),
    reader_weights: Sequence[float] | str | None = None,
    leaf_batch_size: int = 32,
    global_grid: bool = False,
    device: str = "cpu",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Score continuous 3D query points for {single, auto, dual} in ONE active-cube pass.

    Exploits the exact identity in `select_adaptive_foliation_axes`:
      - when `auto` chooses 1 axis (`az_span <= 0.60`), `auto` is bit-identical to `single`;
      - when `auto` chooses 2 axes (`az_span > 0.60`), `auto` is bit-identical to `dual`.
    Each active cube is therefore read once and runs at most `single` (1 axis) + `dual` (2 axes) = 3 axis passes
    instead of 5, cutting wall-time by ~40% with zero approximation.
    """
    import numpy as np
    from scipy import ndimage
    from recto_stos.bridge_distill_3d import infer_multiaxis_poisson_crop_bridge_3d
    from recto_stos.crop_recto_bridge import validate_bridge_crop_shape
    from recto_stos.infer_3d_crop import MAX_PRIZE_CROP_UM, VolumeSliceSource, tile_starts, validate_3d_crop_side

    pts = np.asarray(points_zyx_N3, dtype=np.float64)
    modes = [str(m).strip().lower() for m in axes_modes]
    if len(pts) == 0:
        return ({m: np.empty(0, dtype=np.float32) for m in modes}, {"active_cubes": 0, "auto_dual_cubes": 0})
    vol = volume_source if isinstance(volume_source, VolumeSliceSource) else VolumeSliceSource(volume_source)
    sz, sy, sx = (int(v) for v in vol.shape)
    finite = np.isfinite(pts).all(axis=1)
    if not np.any(finite):
        return ({m: np.full(len(pts), np.nan, dtype=np.float32) for m in modes}, {"active_cubes": 0, "auto_dual_cubes": 0})

    v_idx = np.flatnonzero(finite)
    vpts = pts[v_idx]
    max_vox_side = int(math.floor(MAX_PRIZE_CROP_UM / float(voxel_um)))
    side = min(int(crop_side), max_vox_side)
    validate_3d_crop_side(side, voxel_um)
    eff_z, eff_y, eff_x = min(side, sz), min(side, sy), min(side, sx)
    validate_bridge_crop_shape((eff_z, eff_y, eff_x), voxel_um)
    if sz <= eff_z and sy <= eff_y and sx <= eff_x:
        starts_z, starts_y, starts_x = [0], [0], [0]
    else:
        stride_z = max(1, max(eff_z // 2, eff_z - 64))
        stride_y = max(1, max(eff_y // 2, eff_y - 64))
        stride_x = max(1, max(eff_x // 2, eff_x - 64))
        pad_margin = min(20, max(4, min(eff_z, eff_y, eff_x) // 8))
        lo_z = max(0, int(math.floor(float(vpts[:, 0].min()))) - pad_margin)
        hi_z = min(sz, int(math.ceil(float(vpts[:, 0].max()))) + pad_margin + 1)
        lo_y = max(0, int(math.floor(float(vpts[:, 1].min()))) - pad_margin)
        hi_y = min(sy, int(math.ceil(float(vpts[:, 1].max()))) + pad_margin + 1)
        lo_x = max(0, int(math.floor(float(vpts[:, 2].min()))) - pad_margin)
        hi_x = min(sx, int(math.ceil(float(vpts[:, 2].max()))) + pad_margin + 1)
        starts_z = tile_starts(lo_z, hi_z, eff_z, stride_z, global_grid=bool(global_grid), volume_stop=sz)
        starts_y = tile_starts(lo_y, hi_y, eff_y, stride_y, global_grid=bool(global_grid), volume_stop=sy)
        starts_x = tile_starts(lo_x, hi_x, eff_x, stride_x, global_grid=bool(global_grid), volume_stop=sx)

    reach_z, reach_y, reach_x = float(eff_z - 1), float(eff_y - 1), float(eff_x - 1)
    active_origins: list[tuple[int, int, int, Any]] = []
    for oz in starts_z:
        mz = (vpts[:, 0] >= oz) & (vpts[:, 0] <= oz + reach_z)
        if not mz.any():
            continue
        for oy in starts_y:
            my = mz & (vpts[:, 1] >= oy) & (vpts[:, 1] <= oy + reach_y)
            if not my.any():
                continue
            for ox in starts_x:
                m = my & (vpts[:, 2] >= ox) & (vpts[:, 2] <= ox + reach_x)
                if m.any():
                    active_origins.append((int(oz), int(oy), int(ox), np.flatnonzero(m)))

    totals = {m: np.zeros(len(v_idx), dtype=np.float64) for m in modes}
    weights = np.zeros(len(v_idx), dtype=np.float64)
    half_z, half_y, half_x = 0.5 * reach_z, 0.5 * reach_y, 0.5 * reach_x
    sig_z, sig_y, sig_x = max(eff_z / 5.0, 1.0), max(eff_y / 5.0, 1.0), max(eff_x / 5.0, 1.0)
    cube_side = max(eff_z, eff_y, eff_x)
    prog = ProgressLogger("axes-ablation cube", len(active_origins))
    auto_dual_cubes = 0
    az_spans: list[float] = []

    for c_i, (oz, oy, ox, q_idx) in enumerate(active_origins, start=1):
        ct_sub = vol.read_padded_cube(oz, oy, ox, cube_side)[:eff_z, :eff_y, :eff_x]
        cube_probs: dict[str, Any] = {}
        res_auto = infer_multiaxis_poisson_crop_bridge_3d(
            ct_sub,
            crop_origin_zyx=(oz, oy, ox),
            voxel_um=voxel_um,
            umbilicus=umbilicus,
            reader_models=reader_models,
            normal_nms_radius_vox=normal_nms_radius_vox,
            foliation_step_vox=foliation_step_vox,
            foliation_axes="auto",
            depth_offsets=depth_offsets,
            reader_weights=reader_weights,
            leaf_batch_size=leaf_batch_size,
            weight_25d=1.0,
            weight_3d=0.0,
            device=device,
        )
        az_spans.append(float(res_auto.azimuth_span_rad))
        if res_auto.num_axes >= 2:
            auto_dual_cubes += 1
        if "auto" in modes:
            cube_probs["auto"] = res_auto.prob_dhw
        if "single" in modes:
            if res_auto.num_axes == 1:
                cube_probs["single"] = res_auto.prob_dhw
            else:
                cube_probs["single"] = infer_multiaxis_poisson_crop_bridge_3d(
                    ct_sub,
                    crop_origin_zyx=(oz, oy, ox),
                    voxel_um=voxel_um,
                    umbilicus=umbilicus,
                    reader_models=reader_models,
                    normal_nms_radius_vox=normal_nms_radius_vox,
                    foliation_step_vox=foliation_step_vox,
                    foliation_axes="single",
                    depth_offsets=depth_offsets,
                    reader_weights=reader_weights,
                    leaf_batch_size=leaf_batch_size,
                    weight_25d=1.0,
                    weight_3d=0.0,
                    device=device,
                ).prob_dhw
        if "dual" in modes:
            if res_auto.num_axes == 2:
                cube_probs["dual"] = res_auto.prob_dhw
            else:
                cube_probs["dual"] = infer_multiaxis_poisson_crop_bridge_3d(
                    ct_sub,
                    crop_origin_zyx=(oz, oy, ox),
                    voxel_um=voxel_um,
                    umbilicus=umbilicus,
                    reader_models=reader_models,
                    normal_nms_radius_vox=normal_nms_radius_vox,
                    foliation_step_vox=foliation_step_vox,
                    foliation_axes="dual",
                    depth_offsets=depth_offsets,
                    reader_weights=reader_weights,
                    leaf_batch_size=leaf_batch_size,
                    weight_25d=1.0,
                    weight_3d=0.0,
                    device=device,
                ).prob_dhw
        for extra_m in modes:
            if extra_m not in cube_probs:
                cube_probs[extra_m] = infer_multiaxis_poisson_crop_bridge_3d(
                    ct_sub,
                    crop_origin_zyx=(oz, oy, ox),
                    voxel_um=voxel_um,
                    umbilicus=umbilicus,
                    reader_models=reader_models,
                    normal_nms_radius_vox=normal_nms_radius_vox,
                    foliation_step_vox=foliation_step_vox,
                    foliation_axes=extra_m,
                    depth_offsets=depth_offsets,
                    reader_weights=reader_weights,
                    leaf_batch_size=leaf_batch_size,
                    weight_25d=1.0,
                    weight_3d=0.0,
                    device=device,
                ).prob_dhw

        loc_q = vpts[q_idx] - np.array([oz, oy, ox], dtype=np.float64)[None, :]
        w_q = np.maximum(
            np.exp(
                -0.5
                * (
                    ((loc_q[:, 0] - half_z) / sig_z) ** 2
                    + ((loc_q[:, 1] - half_y) / sig_y) ** 2
                    + ((loc_q[:, 2] - half_x) / sig_x) ** 2
                )
            ),
            1e-4,
        )
        for m in modes:
            sampled = ndimage.map_coordinates(cube_probs[m], loc_q.T, order=1, mode="constant", cval=0.0)
            totals[m][q_idx] += w_q * sampled
        weights[q_idx] += w_q
        prog.tick(c_i, f"az_span={res_auto.azimuth_span_rad:.2f}rad auto_axes={res_auto.num_axes}")

    scored = weights > 0.0
    outputs: dict[str, Any] = {}
    for m in modes:
        arr = np.full(len(pts), np.nan, dtype=np.float32)
        arr[v_idx[scored]] = np.clip(totals[m][scored] / np.maximum(weights[scored], 1e-12), 0.0, 1.0).astype(np.float32)
        outputs[m] = arr
    stats = {
        "active_cubes": len(active_origins),
        "auto_dual_cubes": auto_dual_cubes,
        "auto_dual_fraction": round(auto_dual_cubes / float(max(len(active_origins), 1)), 4),
        "mean_azimuth_span_rad": round(float(np.mean(az_spans)), 4) if az_spans else 0.0,
        "max_azimuth_span_rad": round(float(np.max(az_spans)), 4) if az_spans else 0.0,
    }
    return outputs, stats


def ingest_clean_05a_scrolls(eval_dir: Path, *, wanted_scrolls: set[str] | None = None) -> dict[str, Any]:
    """Read clean PHerc0841 & PHerc1447 multiaxis_25d_teacher rows from 05a report only when not directly evaluated."""
    p = eval_dir / f"{CLEAN_05A_REPORT_STEM}.json"
    if not p.is_file():
        return {}
    if wanted_scrolls is not None and "all" in wanted_scrolls:
        return {}
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}
    out: dict[str, Any] = {}
    for s_name, s_doc in (doc.get("scrolls") or {}).items():
        if "0841" not in s_name and "1447" not in s_name:
            continue
        if wanted_scrolls:
            if "0841" in s_name and any("0841" in w for w in wanted_scrolls):
                continue
            if "1447" in s_name and any("1447" in w for w in wanted_scrolls):
                continue
        arm = (s_doc.get("arms") or {}).get("multiaxis_25d_teacher")
        if isinstance(arm, Mapping) and arm.get("band_max_auc") is not None:
            row = dict(arm)
            row["status"] = "ok_from_05a_fresh_vm"
            row["source_report"] = str(p)
            row["umbilicus"] = {
                "kind": "05a_fresh_vm_verified_clean",
                "note": "0841 ran first on fresh VM; 1447 used dedicated eval_cache_pherc1447/zarr_l3",
            }
            out[f"{s_name}_from_05a"] = row
    return out


def format_clean_eval_markdown(report: Mapping[str, Any]) -> str:
    lines = [
        f"# {report.get('report_stem')} - Zero-Leak Holdout Benchmark & Inner-Wrap Foliation Axes Ablation",
        "",
        f"- Generated UTC: `{report.get('generated_utc', '')}`",
        f"- Config: `{json.dumps(report.get('config', {}), sort_keys=True)}`",
        "- Primary table excludes all segments in `domenicor046/reader-v2-labels` (see `contamination_audit` in JSON).",
        "- PR #2877 stock `stos` PHerc0841 band-max AUC baseline: `0.546`; Lift9 competitor: `0.582`.",
        "",
        "## 1. Zero-Leak Clean Holdout Scrolls (Precomputed Exception-1 Umbilicus)",
        "",
        "| Scroll | Segment | Points | Point AUC | Band-max AUC | Off-recto bleed | Umbilicus | Minutes |",
        "|---|---|---:|---:|---:|---:|---|---:|",
    ]

    def _f(v: Any, nd: int = 4) -> str:
        return f"{float(v):.{nd}f}" if isinstance(v, (int, float)) else "n/a"

    for s_name, s_doc in (report.get("scrolls") or {}).items():
        st = str(s_doc.get("status", ""))
        if not st.startswith("ok"):
            lines.append(
                f"| `{s_name}` | - | - | - | - | - | - | {_f((s_doc.get('elapsed_sec') or 0.0) / 60.0, 1)} | "
                f"error: `{str(s_doc.get('error'))[:120]}` |"
            )
            continue
        umb_kind = (s_doc.get("umbilicus") or {}).get("kind", "n/a")
        mins = _f((s_doc.get("elapsed_sec") or 0.0) / 60.0, 1) if s_doc.get("elapsed_sec") else "05a"
        for row in s_doc.get("segments") or []:
            lines.append(
                f"| `{s_name}` | `{row.get('segment_id')}` | {row.get('n_points')} | {_f(row.get('point_auc'))} | "
                f"{_f(row.get('band_max_auc'))} | {_f(row.get('off_recto_bleed_fraction'))} | {umb_kind} | {mins} |"
            )
        lines.append(
            f"| `{s_name}` | **mean** | {s_doc.get('total_points')} | {_f(s_doc.get('mean_point_auc'))} | "
            f"{_f(s_doc.get('band_max_auc'))} | {_f(s_doc.get('off_recto_bleed_fraction'))} | {umb_kind} | {mins} |"
        )
    macro = report.get("macro_clean") or {}
    lines.extend(
        [
            "",
            f"Macro over {macro.get('num_scrolls', 0)} zero-leak clean scroll(s): "
            f"point AUC `{_f(macro.get('macro_point_auc'))}`, "
            f"band-max AUC `{_f(macro.get('macro_band_max_auc'))}`, "
            f"off-recto bleed `{_f(macro.get('macro_off_recto_bleed_fraction'))}`.",
        ]
    )

    abl = report.get("pherc0009b_inner_axes_ablation")
    if isinstance(abl, Mapping) and abl:
        lines.extend(
            [
                "",
                "## 2. PHerc0009B Inner Curved Segment `20250510172639` Foliation-Axes Ablation (Separate / Possible Leakage)",
                "",
                f"- Leakage flag: `{abl.get('leakage_status')}` (excluded from Section 1 zero-leak macro).",
                f"- Precomputed umbilicus: `{(abl.get('umbilicus') or {}).get('kind', 'n/a')}` "
                f"(replaces 02b/05a shared-cache off-center umbilicus that was shifted by ~1,305 vx).",
                f"- Cube curvature stats: `{json.dumps(abl.get('cube_stats', {}), sort_keys=True)}`",
                "",
                "| Foliation Axes | Status | Points | Point AUC | Band-max AUC | Off-recto bleed |",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        for mode, arm in (abl.get("arms") or {}).items():
            lines.append(
                f"| `{mode}` | {arm.get('status')} | {arm.get('n_points', 'n/a')} | {_f(arm.get('point_auc'))} | "
                f"{_f(arm.get('band_max_auc'))} | {_f(arm.get('off_recto_bleed_fraction'))} |"
            )
    lines.append("")
    return "\n".join(lines)


def run_clean_eval(args: argparse.Namespace, drive_root: Path, scratch_root: Path, boot_info: dict[str, Any]) -> dict[str, Any]:
    import numpy as np
    from recto_stos.bridge_distill_3d import load_teacher_25d_readers, score_3d_points_multiarm_single_pass
    from recto_stos.eval_benchmark import PR2877_STOS_9UM_BASELINE, _evaluate_segment_collection, evaluate_pherc0009b_holdout

    s2_mod = importlib.import_module("p3_eval_io")
    if hasattr(s2_mod, "ensure_colab_eval_dependencies"):
        s2_mod.ensure_colab_eval_dependencies(install_missing=(os.name != "nt"))
    t_all = time.monotonic()
    dev = _select_device(args.device)
    cfg = _config_from_args(args)
    stem = str(args.report_stem).strip() or "clean_holdout_0139w047_and_0009b_axes"
    eval_dir = drive_root / PROJECT_SUBPATH / "eval"
    local_out = scratch_root / "clean_eval" / stem
    readers, loaded_ids, skipped = load_teacher_25d_readers(
        cfg["reader_models"], cache_dir=scratch_root / "reader_weights", device=dev, allow_partial_fallback=True, log_fn=_log
    )
    eff_reader_weights = _resolve_loaded_reader_weights(cfg["reader_models"], cfg["reader_weights"], loaded_ids)
    cfg["reader_models_loaded"] = loaded_ids
    cfg["reader_models_skipped"] = skipped
    cfg["reader_weights_effective"] = eff_reader_weights
    wanted = set(cfg["clean_scrolls"])
    report: dict[str, Any] = {
        "schema_version": "clean_holdout_benchmark_v2",
        "report_stem": stem,
        "device": dev,
        "config": cfg,
        "runtime": boot_info,
        "baseline_pr2877_pherc0841": dict(PR2877_STOS_9UM_BASELINE),
        "contamination_audit": contamination_audit(),
        "scrolls": ingest_clean_05a_scrolls(eval_dir, wanted_scrolls=wanted),
        "pherc0009b_inner_axes_ablation": None,
    }

    def _flush() -> None:
        ok_rows = [
            s for s in report["scrolls"].values()
            if str(s.get("status", "")).startswith("ok") and s.get("band_max_auc") is not None
        ]
        aucs = [float(s["band_max_auc"]) for s in ok_rows]
        paucs = [float(s["mean_point_auc"]) for s in ok_rows if s.get("mean_point_auc") is not None]
        blds = [float(s["off_recto_bleed_fraction"]) for s in ok_rows if s.get("off_recto_bleed_fraction") is not None]
        report["macro_clean"] = {
            "num_scrolls": len(aucs),
            "macro_band_max_auc": float(np.mean(aucs)) if aucs else None,
            "macro_point_auc": float(np.mean(paucs)) if paucs else None,
            "macro_off_recto_bleed_fraction": float(np.mean(blds)) if blds else None,
        }
        report["generated_utc"] = datetime.now(timezone.utc).isoformat()
        report["total_elapsed_sec"] = round(time.monotonic() - t_all, 2)
        lj = _atomic_write_json(local_out / f"{stem}.json", report)
        lm = _atomic_write_text(local_out / f"{stem}.md", format_clean_eval_markdown(report))
        _copy_with_retry(lj, eval_dir / lj.name)
        _copy_with_retry(lm, eval_dir / lm.name)

    _flush()
    deadline = t_all + 60.0 * float(args.time_budget_min) if float(args.time_budget_min) > 0 else None
    for spec in CLEAN_EVAL_SCROLLS:
        label = str(spec["label"])
        if wanted and "all" not in wanted and label not in wanted:
            continue
        if "none" in wanted:
            continue
        if deadline is not None and time.monotonic() > deadline:
            report["scrolls"][label] = {"status": "skipped_time_budget"}
            _flush()
            continue
        t0 = time.monotonic()
        _log(f"=== clean-eval {label} ===")
        try:
            segs, vol, umb, prov = load_clean_eval_scroll(
                spec, drive_root=drive_root, scratch_root=scratch_root, eval_max_tiles=int(args.eval_max_tiles)
            )
            vox = float(spec["voxel_um"])

            def _scorer_for(_seg: Mapping[str, Any], _vol: Any = vol, _umb: Any = umb, _vox: float = vox) -> Callable[[Any], Any]:
                def _score(q_pts: Any) -> Any:
                    return score_3d_points_multiarm_single_pass(
                        q_pts,
                        volume_source=_vol,
                        umbilicus=_umb,
                        voxel_um=_vox,
                        reader_models=readers,
                        distilled_stos_model=None,
                        fusion_weights=(("multiaxis_25d_teacher", 1.0, 0.0),),
                        crop_side=int(args.tile_side),
                        foliation_step_vox=cfg["foliation_step_vox"],
                        foliation_axes=cfg["foliation_axes"],
                        depth_offsets=cfg["depth_offsets"],
                        reader_weights=eff_reader_weights,
                        leaf_batch_size=cfg["leaf_batch_size"],
                        global_grid=cfg["global_grid"],
                        normal_nms_radius_vox=cfg["normal_nms_radius_vox"],
                        device=dev,
                    )["multiaxis_25d_teacher"]

                return _score

            rep = _evaluate_segment_collection(
                segs,
                _scorer_for,
                scroll_name=label,
                voxel_um=vox,
                baseline_ref=PR2877_STOS_9UM_BASELINE if label == f"{_SCROLL_PREFIX}0841" else None,
            )
            rep["status"] = "ok"
            rep["umbilicus"] = prov
            rep["umbilicus_points_zyx"] = umbilicus_to_payload(umb)["points_zyx"]
            rep["elapsed_sec"] = round(time.monotonic() - t0, 2)
            report["scrolls"][label] = rep
            _log(
                f"{label}: band_max_auc={rep.get('band_max_auc')} point_auc={rep.get('mean_point_auc')} "
                f"bleed={rep.get('off_recto_bleed_fraction')} in {rep['elapsed_sec'] / 60.0:.1f}m"
            )
            del segs, vol
        except Exception as exc:
            _log(f"{label}: FAILED {exc}")
            report["scrolls"][label] = {
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-4000:],
                "elapsed_sec": round(time.monotonic() - t0, 2),
            }
        gc.collect()
        _flush()

    if not bool(args.skip_0009b_axes_ablation):
        t_ab = time.monotonic()
        modes = cfg["ablation_axes_modes"]
        _log(f"=== PHerc0009B inner seg 20250510172639 single-pass axes ablation ({modes}) ===")
        try:
            segs9, vol9, umb9, prov9 = load_clean_eval_scroll(
                INNER_0009B_ABLATION_SPEC,
                drive_root=drive_root,
                scratch_root=scratch_root,
                eval_max_tiles=int(args.eval_max_tiles),
            )
            cached_scores: dict[int, tuple[dict[str, Any], dict[str, Any]]] = {}

            def _get_cached(q_pts: Any) -> tuple[dict[str, Any], dict[str, Any]]:
                k = int(len(q_pts))
                if k not in cached_scores:
                    cached_scores[k] = score_3d_points_axes_modes_single_pass(
                        q_pts,
                        volume_source=vol9,
                        umbilicus=umb9,
                        voxel_um=float(INNER_0009B_ABLATION_SPEC["voxel_um"]),
                        reader_models=readers,
                        axes_modes=modes,
                        crop_side=int(args.tile_side),
                        foliation_step_vox=cfg["foliation_step_vox"],
                        normal_nms_radius_vox=cfg["normal_nms_radius_vox"],
                        depth_offsets=cfg["depth_offsets"],
                        reader_weights=eff_reader_weights,
                        leaf_batch_size=cfg["leaf_batch_size"],
                        global_grid=cfg["global_grid"],
                        device=dev,
                    )
                return cached_scores[k]

            arms_out: dict[str, Any] = {}
            cube_stats: dict[str, Any] = {}
            for m in modes:
                rep_m = evaluate_pherc0009b_holdout(segs9, score_points_fn=lambda q, _m=m: _get_cached(q)[0][_m])
                if cached_scores:
                    cube_stats = next(iter(cached_scores.values()))[1]
                srow = (rep_m.get("segments") or [{}])[0]
                arms_out[m] = {
                    "status": "ok",
                    "n_points": srow.get("n_points"),
                    "n_pos": srow.get("n_pos"),
                    "point_auc": srow.get("point_auc"),
                    "band_max_auc": srow.get("band_max_auc"),
                    "off_recto_bleed_fraction": srow.get("off_recto_bleed_fraction"),
                }
            report["pherc0009b_inner_axes_ablation"] = {
                "status": "ok",
                "segment_id": _SEG_0009B_INNER[0],
                "leakage_status": INNER_0009B_ABLATION_SPEC["leakage_status"],
                "umbilicus": prov9,
                "cube_stats": cube_stats,
                "arms": arms_out,
                "elapsed_sec": round(time.monotonic() - t_ab, 2),
            }
            _log(f"0009B 20250510172639 axes ablation done in {(time.monotonic() - t_ab) / 60.0:.1f}m: {json.dumps(arms_out)}")
            del segs9, vol9
        except Exception as exc:
            _log(f"0009B axes ablation FAILED: {exc}")
            report["pherc0009b_inner_axes_ablation"] = {
                "status": "error",
                "segment_id": _SEG_0009B_INNER[0],
                "leakage_status": INNER_0009B_ABLATION_SPEC["leakage_status"],
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-4000:],
                "elapsed_sec": round(time.monotonic() - t_ab, 2),
            }
        gc.collect()
        _flush()

    return {
        "status": "ok",
        "mode": "clean-eval",
        "report_json": str(eval_dir / f"{stem}.json"),
        "scrolls": {
            k: {kk: v.get(kk) for kk in ("status", "band_max_auc", "mean_point_auc", "off_recto_bleed_fraction")}
            for k, v in report["scrolls"].items()
        },
        "macro_clean": report.get("macro_clean"),
        "pherc0009b_inner_axes_ablation": (
            report["pherc0009b_inner_axes_ablation"].get("arms")
            if isinstance(report.get("pherc0009b_inner_axes_ablation"), Mapping)
            else None
        ),
        "total_elapsed_sec": round(time.monotonic() - t_all, 2),
        "runtime": boot_info,
    }


# ---------------------------------------------------------------------------
# 5. Mode `showcase` (07b): Public clean showcase + empty-crop skip throughput
# ---------------------------------------------------------------------------


def run_showcase(args: argparse.Namespace, drive_root: Path, scratch_root: Path, boot_info: dict[str, Any]) -> dict[str, Any]:
    import numpy as np
    from recto_stos.bridge_distill_3d import load_teacher_25d_readers

    s2_mod = importlib.import_module("p3_eval_io")
    if hasattr(s2_mod, "ensure_colab_eval_dependencies"):
        s2_mod.ensure_colab_eval_dependencies(install_missing=(os.name != "nt"))

    t_all = time.monotonic()
    deadline = t_all + 60.0 * float(args.time_budget_min) if float(args.time_budget_min) > 0 else None
    dev = _select_device(args.device)
    cfg = _config_from_args(args)
    stem = str(args.report_stem).strip() or "prize_showcase_clean_4panel"
    eval_dir = drive_root / PROJECT_SUBPATH / "eval"
    drive_out = eval_dir / "public_demo" / stem
    local_out = scratch_root / "prize_showcase" / stem
    readers, loaded_ids, skipped = load_teacher_25d_readers(
        cfg["reader_models"], cache_dir=scratch_root / "reader_weights", device=dev, allow_partial_fallback=True, log_fn=_log
    )
    eff_reader_weights = _resolve_loaded_reader_weights(cfg["reader_models"], cfg["reader_weights"], loaded_ids)
    cfg["reader_models_loaded"] = loaded_ids
    cfg["reader_models_skipped"] = skipped
    cfg["reader_weights_effective"] = eff_reader_weights
    note = (
        f"readers={'+'.join(loaded_ids)} axes={cfg['foliation_axes']} step={cfg['foliation_step_vox']} "
        f"offsets={cfg['depth_offsets']} nms={cfg['normal_nms_radius_vox']}"
    )

    # Measure crop-local empty-crop skip latency on an empty 256^3 array (0 network, 0 outside-crop state).
    empty_probe = np.zeros((int(args.tile_side), int(args.tile_side), int(args.tile_side)), dtype=np.uint8)
    t_ep = time.monotonic()
    for _ in range(5):
        is_crop_locally_empty(empty_probe)
    empty_check_ms = (time.monotonic() - t_ep) * 1000.0 / 5.0

    report: dict[str, Any] = {
        "schema_version": "prize_showcase_4scroll_v2",
        "report_stem": stem,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "device": dev,
        "config": cfg,
        "runtime": boot_info,
        "pr2912_zero_mesh_inference": True,
        "targets": [],
        "throughput_and_gpu_hours": None,
    }
    panel_pngs: list[Path] = []
    measured_active_secs: list[float] = []

    def _flush() -> None:
        report["throughput_and_gpu_hours"] = compute_throughput_and_gpu_hours_report(
            tile_side=int(args.tile_side),
            tile_stride=int(args.tile_stride),
            measured_active_tile_secs=measured_active_secs,
            empty_crop_check_ms=empty_check_ms,
        )
        report["generated_utc"] = datetime.now(timezone.utc).isoformat()
        report["total_elapsed_sec"] = round(time.monotonic() - t_all, 2)
        lj = _atomic_write_json(local_out / f"{stem}.json", report)
        lm = _atomic_write_text(local_out / f"{stem}.md", format_showcase_markdown(report))
        _copy_with_retry(lj, drive_out / lj.name)
        _copy_with_retry(lm, drive_out / lm.name)
        _copy_with_retry(lj, eval_dir / lj.name)
        _copy_with_retry(lm, eval_dir / lm.name)
        mont = build_montage_png(panel_pngs, local_out / f"{stem}_montage.png")
        if mont is not None:
            _copy_with_retry(mont, drive_out / mont.name)

    win_hw = tuple(cfg["window_yx"])
    for tgt in _resolve_targets(cfg["targets"]):
        key = tgt["key"]
        if deadline is not None and time.monotonic() > deadline:
            report["targets"].append({"key": key, "status": "skipped_time_budget"})
            _flush()
            continue
        t_tgt = time.monotonic()
        _log(f"=== showcase target {key} ===")
        try:
            if tgt["bundle"] == "pherc1447":
                from recto_stos.crop_recto_bridge import PHERC1447_VOLUME_8P64UM
                from recto_stos.infer_3d_crop import VolumeSliceSource

                umb, umb_prov = resolve_umbilicus(
                    str(tgt["scroll"]),
                    VolumeSliceSource(PHERC1447_VOLUME_8P64UM),
                    drive_root=drive_root,
                    scratch_root=scratch_root,
                    volume_id=str(tgt.get("volume_id", "")),
                )
                seg, vol_src = load_full_eval_segment(tgt, scratch_root=scratch_root, umbilicus=umb)
            else:
                seg, vol_src = load_full_eval_segment(tgt, scratch_root=scratch_root)
                umb, umb_prov = resolve_umbilicus(
                    str(tgt["scroll"]),
                    vol_src,
                    drive_root=drive_root,
                    scratch_root=scratch_root,
                    volume_id=str(tgt.get("volume_id", "")),
                )
            _log(f"{key}: umbilicus {umb_prov.get('kind')} {umb_prov.get('path', umb_prov.get('cache_dir'))}")
            tile_fn = make_bridge_tile_infer_fn(
                reader_models=readers,
                umbilicus=umb,
                voxel_um=float(tgt["voxel_um"]),
                foliation_step_vox=cfg["foliation_step_vox"],
                foliation_axes=cfg["foliation_axes"],
                normal_nms_radius_vox=cfg["normal_nms_radius_vox"],
                depth_offsets=cfg["depth_offsets"],
                reader_weights=eff_reader_weights,
                leaf_batch_size=cfg["leaf_batch_size"],
                device=dev,
            )
            summ = run_showcase_target(
                tgt,
                seg,
                vol_src=vol_src,
                umbilicus=umb,
                umbilicus_provenance=umb_prov,
                tile_infer_fn=tile_fn,
                out_local=local_out / key,
                out_drive=drive_out / key,
                window_hw=(int(win_hw[0]), int(win_hw[1])),
                roi_margin_vox=cfg["roi_margin_vox"],
                max_roi_side_vox=cfg["max_roi_side_vox"],
                tile_side=cfg["tile_side_vox"],
                tile_stride=cfg["tile_stride_vox"],
                max_tiles=cfg["max_tiles_per_target"],
                global_grid=cfg["global_grid"],
                deadline_monotonic=deadline,
                write_zarr=not bool(args.no_zarr),
                config_note=note,
            )
            if summ.get("mean_active_tile_sec") is not None and int(summ.get("tiles_active", 0)) > 0:
                measured_active_secs.extend([float(summ["mean_active_tile_sec"])] * int(summ["tiles_active"]))
            report["targets"].append(summ)
            panel_pngs.append(Path(summ["outputs_local"]["flattened_png"]))
            m = summ.get("metrics_window_all_points") or {}
            _log(
                f"{key}: done in {summ['elapsed_sec'] / 60.0:.1f}m band_max_auc={m.get('band_max_auc')} "
                f"bleed={m.get('off_recto_bleed_fraction')} coverage={summ['window_point_coverage']}"
            )
            del seg, vol_src
        except Exception as exc:
            _log(f"{key}: FAILED {exc}")
            report["targets"].append(
                {
                    "key": key,
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc()[-4000:],
                    "elapsed_sec": round(time.monotonic() - t_tgt, 2),
                }
            )
        gc.collect()
        _flush()

    _flush()
    return {
        "status": "ok",
        "mode": "showcase",
        "report_json": str(eval_dir / f"{stem}.json"),
        "targets": [{"key": t.get("key"), "status": t.get("status")} for t in report["targets"]],
        "throughput_and_gpu_hours": {
            k: report["throughput_and_gpu_hours"].get(k)
            for k in (
                "mean_active_tile_sec",
                "active_voxels_per_sec",
                "active_mm3_per_min_at_9p362um",
                "empty_crop_local_skip_ms",
                "mean_a100_gpu_hours_per_gp2027_top_third_stride192",
            )
        },
        "total_elapsed_sec": round(time.monotonic() - t_all, 2),
        "runtime": boot_info,
    }


# ---------------------------------------------------------------------------
# 6. Config, Dry-run, Mock-smoke, and CLI entrypoint
# ---------------------------------------------------------------------------


def _resolve_loaded_reader_weights(
    requested_ids: Sequence[str],
    requested_weights: Sequence[float] | None,
    loaded_ids: Sequence[str],
) -> list[float] | None:
    if not requested_weights:
        return None
    if len(requested_weights) != len(requested_ids):
        raise ValueError(
            f"--reader-weights length ({len(requested_weights)}) must match --reader-models length ({len(requested_ids)})"
        )
    by_id = {str(rid): float(w) for rid, w in zip(requested_ids, requested_weights)}
    out = [float(by_id[str(lid)]) for lid in loaded_ids]
    tot = sum(out)
    if tot <= 0.0:
        raise ValueError(f"Effective reader_weights sum must be > 0, got {out}")
    return [w / tot for w in out]


def _config_from_args(args: argparse.Namespace) -> dict[str, Any]:
    win_yx = [int(args.window_yx[0]), int(args.window_yx[1])] if args.window_yx is not None else [int(args.window_px), int(args.window_px)]
    r_models = [t.strip() for t in str(args.reader_models).split(",") if t.strip()]
    d_offs = [float(t.strip()) for t in str(args.depth_offsets).split(",") if t.strip()] or [0.0]
    r_wts_toks = [t.strip() for t in str(args.reader_weights).split(",") if t.strip()]
    r_wts = [float(t) for t in r_wts_toks] if r_wts_toks else None
    if r_wts is not None:
        if len(r_wts) != len(r_models):
            raise ValueError(f"--reader-weights length ({len(r_wts)}) must match --reader-models length ({len(r_models)})")
        if any((not math.isfinite(w)) or w < 0.0 for w in r_wts) or sum(r_wts) <= 0.0:
            raise ValueError(f"--reader-weights must be finite >= 0 with positive sum, got {r_wts}")
    return {
        "mode": str(args.mode),
        "reader_models": r_models,
        "reader_weights": r_wts,
        "depth_offsets": d_offs,
        "leaf_batch_size": max(1, int(args.leaf_batch_size)),
        "global_grid": bool(args.global_grid),
        "foliation_step_vox": float(args.foliation_step),
        "foliation_axes": str(args.foliation_axes),
        "normal_nms_radius_vox": float(args.normal_nms_radius),
        "weight_25d": 1.0,
        "weight_3d": 0.0,
        "window_px": int(args.window_px),
        "window_yx": win_yx,
        "roi_margin_vox": int(args.roi_margin),
        "max_roi_side_vox": int(args.max_roi_side),
        "tile_side_vox": int(args.tile_side),
        "tile_stride_vox": int(args.tile_stride),
        "max_tiles_per_target": int(args.max_tiles_per_target),
        "eval_max_tiles": int(args.eval_max_tiles),
        "time_budget_min": float(args.time_budget_min),
        "targets": [t.strip() for t in str(args.targets).split(",") if t.strip()],
        "clean_scrolls": [t.strip() for t in str(args.clean_scrolls).split(",") if t.strip()],
        "ablation_axes_modes": [t.strip() for t in str(args.ablation_axes).split(",") if t.strip()],
        "skip_0009b_axes_ablation": bool(args.skip_0009b_axes_ablation),
        "uses_external_label_parquet": False,
        "uses_external_backbone": False,
    }


def _resolve_targets(names: Sequence[str]) -> list[dict[str, Any]]:
    by_key = {t["key"]: dict(t) for t in SHOWCASE_TARGETS}
    if not names or list(names) == ["all"]:
        return [dict(t) for t in SHOWCASE_TARGETS]
    out = []
    for n in names:
        if n not in by_key:
            raise ValueError(f"Unknown showcase target {n!r}; choose from {sorted(by_key)}")
        out.append(by_key[n])
    return out


def run_dry_run(args: argparse.Namespace, boot_info: dict[str, Any], drive_root: Path, scratch_root: Path) -> dict[str, Any]:
    """Validate config, target specs, umbilicus files, and GP-2027 reserved-zone guards with 0 network/GPU access."""
    from recto_stos.bridge_distill_3d import infer_multiaxis_poisson_crop_bridge_3d, select_adaptive_foliation_axes
    from recto_stos.crop_recto_bridge import GP2027_RESERVED_VOLUME_SPECS, WHITELISTED_READER_MODELS
    from recto_stos.infer_3d_crop import validate_3d_crop_side

    cfg = _config_from_args(args)
    if cfg["foliation_axes"] not in ("single", "auto", "dual", "triple"):
        raise ValueError(f"bad --foliation-axes {cfg['foliation_axes']}")
    for m in cfg["ablation_axes_modes"]:
        if m not in ("single", "auto", "dual", "triple"):
            raise ValueError(f"bad --ablation-axes entry {m}")
    for rid in cfg["reader_models"]:
        if rid not in WHITELISTED_READER_MODELS:
            raise ValueError(f"reader {rid!r} is not whitelisted MIT")
    known_clean = {str(s["label"]) for s in CLEAN_EVAL_SCROLLS} | {"all", "none"}
    for lbl in cfg["clean_scrolls"]:
        if lbl not in known_clean:
            raise ValueError(f"unknown --clean-scrolls entry {lbl!r}")
    for spec in CLEAN_EVAL_SCROLLS:
        if str(spec["scroll"]) not in UMBILICUS_FILES:
            raise ValueError(f"no umbilicus file mapping for {spec['scroll']}")
    here = Path(__file__).resolve().parent
    umb_dirs = (
        drive_root / PROJECT_SUBPATH / "umbilicus",
        scratch_root / "p3_runtime" / "vesuvius-3d-recto-stos" / "configs" / "umbilicus",
        here.parent / "configs" / "umbilicus",
    )
    umb_files_local = {k: any((d / v).is_file() for d in umb_dirs) for k, v in UMBILICUS_FILES.items()}

    targets = _resolve_targets(cfg["targets"])
    audits = []
    for t in targets:
        vox = float(t["voxel_um"])
        validate_3d_crop_side(int(args.tile_side), vox)
        spec_gp = GP2027_RESERVED_VOLUME_SPECS.get(str(t["scroll"]))
        if spec_gp is not None:
            safe_hi = float(spec_gp.reserved_z_start_l0) - 1.0
            check_roi_non_reserved(t, safe_hi - 256.0, safe_hi)
            try:
                check_roi_non_reserved(t, float(spec_gp.reserved_z_start_l0) - 10.0, float(spec_gp.reserved_z_start_l0) + 10.0)
                raise AssertionError(f"reserved-zone guard failed to reject {t['key']}")
            except ValueError:
                pass
            audits.append({"key": t["key"], "gp2027": True, "reserved_z_start_l0": spec_gp.reserved_z_start_l0})
        else:
            check_roi_non_reserved(t, 0.0, 1000.0)
            audits.append({"key": t["key"], "gp2027": False})

    assert callable(infer_multiaxis_poisson_crop_bridge_3d) and callable(select_adaptive_foliation_axes)
    side, stride = int(args.tile_side), int(args.tile_stride)
    if not (0 < stride <= side):
        raise ValueError("--tile-stride must be in (0, tile_side]")
    wy, wx = cfg["window_yx"]
    est_tiles = (
        len(_axis_starts(wy + 2 * int(args.roi_margin), side, stride))
        * len(_axis_starts(wx + 2 * int(args.roi_margin), side, stride))
        * 2
    )
    return {
        "status": "dry_run_ok",
        "mode": cfg["mode"],
        "config": cfg,
        "targets": [t["key"] for t in targets],
        "clean_scrolls": [str(s["label"]) for s in CLEAN_EVAL_SCROLLS],
        "umbilicus_files_in_repo": umb_files_local,
        "contamination_audit": contamination_audit(),
        "reserved_zone_audit": audits,
        "est_tiles_per_target_upper": est_tiles,
        "pr2912_compliant": True,
        "uses_external_label_parquet": False,
        "uses_external_backbone": False,
        "runtime": boot_info,
    }


def _synthetic_scroll_and_surface(n: int = 96, radius: float = 30.0) -> dict[str, Any]:
    """Synthetic cylindrical sheet (axis along z) with recto ink letters and a matching tifxyz-like grid."""
    import numpy as np

    zz, yy, xx = np.meshgrid(np.arange(n, dtype=np.float32), np.arange(n, dtype=np.float32), np.arange(n, dtype=np.float32), indexing="ij")
    yc = xc = (n - 1) / 2.0
    r = np.hypot(yy - yc, xx - xc)
    ang = np.arctan2(xx - xc, -(yy - yc))
    sheet = np.exp(-0.5 * ((r - radius) / 1.6) ** 2)
    sheet2 = np.exp(-0.5 * ((r - (radius - 8.0)) / 1.6) ** 2)
    ink = ((((zz // 10) % 2) == 0) & (((ang * radius) // 9) % 2 == 0) & (np.abs(ang) < 1.2) & (zz > 8) & (zz < n - 8)).astype(np.float32)
    ink3 = np.exp(-0.5 * ((r - (radius - 1.2)) / 0.8) ** 2) * ink
    ct = np.clip(np.rint(20.0 + 140.0 * np.maximum(sheet, sheet2) + 80.0 * ink3), 1, 255).astype(np.uint8)
    hh, ww = 64, 72
    vv = np.linspace(10.0, n - 11.0, hh)
    aa = np.linspace(-1.3, 1.3, ww)
    vg, ag = np.meshgrid(vv, aa, indexing="ij")
    pz = vg
    py = yc - radius * np.cos(ag)
    px = xc + radius * np.sin(ag)
    zyx = np.stack([pz, py, px], axis=-1).astype(np.float32)
    nrm = np.stack([np.zeros_like(ag), np.cos(ag), -np.sin(ag)], axis=-1).astype(np.float32)
    lab = ((((pz // 10) % 2) == 0) & (((ag * radius) // 9) % 2 == 0) & (np.abs(ag) < 1.2) & (pz > 8) & (pz < n - 8))
    return {"ct": ct, "zyx_hw3": zyx, "nrm_hw3": nrm, "eval_valid_hw": np.ones((hh, ww), dtype=bool), "pos_hw": lab, "center_yx": (yc, xc)}


def run_mock_smoke(args: argparse.Namespace, boot_info: dict[str, Any], scratch_root: Path) -> dict[str, Any]:
    """CPU end-to-end smoke test covering showcase, throughput report, clean-eval markdown, and single-pass axes ablation."""
    import numpy as np
    import scipy.ndimage as ndi
    import torch
    from recto_stos.crop_recto_bridge import UmbilicusCurve
    from recto_stos.eval_benchmark import _evaluate_segment_collection
    from recto_stos.infer_3d_crop import VolumeSliceSource

    def _stub_reader(x_b1dhw: torch.Tensor) -> torch.Tensor:
        mid = x_b1dhw.shape[2] // 2
        c2 = x_b1dhw[:, :, max(0, mid - 2) : mid + 3].amax(dim=2)
        return torch.clamp((c2 - 1.15) * 4.0, -6.0, 6.0)

    syn = _synthetic_scroll_and_surface()
    vol = VolumeSliceSource(syn["ct"])
    umb = UmbilicusCurve.from_constant_yx(float(syn["center_yx"][0]), float(syn["center_yx"][1]), z_min=0.0, z_max=200.0)
    tgt = {"key": "MOCK_synthetic", "scroll": "MOCK0001", "segment_id": "mock", "voxel_um": 9.362, "volume_id": "mock"}
    tile_fn = make_bridge_tile_infer_fn(
        reader_models=[_stub_reader],
        umbilicus=umb,
        voxel_um=9.362,
        foliation_step_vox=float(args.foliation_step),
        foliation_axes=str(args.foliation_axes),
        normal_nms_radius_vox=float(args.normal_nms_radius),
        device="cpu",
    )
    out_local = scratch_root / "prize_showcase_mock" / "MOCK_synthetic"
    out_drive = scratch_root / "prize_showcase_mock_drive" / "MOCK_synthetic"
    summ = run_showcase_target(
        tgt,
        syn,
        vol_src=vol,
        umbilicus=umb,
        umbilicus_provenance={"kind": "mock"},
        tile_infer_fn=tile_fn,
        out_local=out_local,
        out_drive=out_drive,
        window_hw=(48, 56),
        roi_margin_vox=8,
        max_roi_side_vox=96,
        tile_side=64,
        tile_stride=48,
        max_tiles=16,
        deadline_monotonic=None,
        write_zarr=True,
        config_note="mock stub reader",
    )
    tp = compute_throughput_and_gpu_hours_report(
        tile_side=256, tile_stride=192, measured_active_tile_secs=[38.0], empty_crop_check_ms=1.2
    )
    md = format_showcase_markdown({"report_stem": "mock", "targets": [summ], "config": {"mock": True}, "throughput_and_gpu_hours": tp})

    umb_payload = umbilicus_to_payload(umb, volume_url="mock")
    umb_rt = UmbilicusCurve.load(umb_payload)
    pts = syn["zyx_hw3"].reshape(-1, 3)
    labs = syn["pos_hw"].reshape(-1)
    nrm = syn["nrm_hw3"].reshape(-1, 3)
    segs = [{"segment_id": "mock_a", "points_zyx": pts[::9], "normals_zyx": nrm[::9], "labels": labs[::9]}]

    # Exercise single-pass axes ablation (`single`, `auto`, `dual`) on synthetic 3D scroll.
    scores_by_mode, ax_stats = score_3d_points_axes_modes_single_pass(
        segs[0]["points_zyx"],
        volume_source=vol,
        umbilicus=umb_rt,
        voxel_um=9.362,
        reader_models=[_stub_reader],
        axes_modes=("single", "auto", "dual"),
        crop_side=64,
        foliation_step_vox=float(args.foliation_step),
        normal_nms_radius_vox=float(args.normal_nms_radius),
        device="cpu",
    )
    prob_full = tile_fn(syn["ct"], (0, 0, 0))
    rep = _evaluate_segment_collection(
        segs,
        lambda _s: (lambda q: ndi.map_coordinates(prob_full, np.asarray(q, dtype=np.float64).T, order=1, mode="constant", cval=0.0)),
        scroll_name="MOCK_clean",
        voxel_um=9.362,
    )
    rep["status"] = "ok"
    rep["umbilicus"] = {"kind": "precomputed_file", "path": "mock"}
    clean_md = format_clean_eval_markdown(
        {
            "report_stem": "mock",
            "config": {},
            "scrolls": {"MOCK_clean": rep, "MOCK_err": {"status": "error", "error": "x"}},
            "macro_clean": {"num_scrolls": 1},
            "pherc0009b_inner_axes_ablation": {
                "leakage_status": "mock",
                "umbilicus": {"kind": "precomputed_file"},
                "cube_stats": ax_stats,
                "arms": {"single": {"status": "ok", "n_points": len(segs[0]["points_zyx"]), "point_auc": 0.6, "band_max_auc": 0.65, "off_recto_bleed_fraction": 0.01}},
            },
        }
    )

    audit = contamination_audit()
    return {
        "status": "mock_smoke_ok",
        "showcase": {k: v for k, v in summ.items() if k not in ("render",)},
        "showcase_markdown_ascii": md.isascii(),
        "throughput_gp2027_count": len(tp["gp2027_volumes"]),
        "clean_eval_mock": {k: rep.get(k) for k in ("band_max_auc", "mean_point_auc", "off_recto_bleed_fraction", "total_points")},
        "axes_ablation_modes_scored": sorted(scores_by_mode.keys()),
        "clean_markdown_ascii": clean_md.isascii(),
        "umbilicus_roundtrip_max_err": float(np.max(np.abs(np.asarray(umb_rt.y_l0) - np.asarray(umb.y_l0)))),
        "contamination_audit_rows": len(audit["segments"]),
        "pr2912_compliant": True,
        "uses_external_label_parquet": False,
        "uses_external_backbone": False,
        "runtime": boot_info,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="CropRecto25DBridge clean-holdout benchmark and prize-format legibility showcase."
    )
    p.add_argument("--drive-root", type=str, default=None)
    p.add_argument("--scratch-root", type=str, default=None)
    p.add_argument("--mode", type=str, default="showcase", choices=("showcase", "clean-eval"))
    p.add_argument("--reader-models", type=str, default="reader-v4,argus-v3,reader-v3")
    p.add_argument("--reader-weights", type=str, default="", help="Optional comma-separated reader weights (e.g. '0.75,0.25').")
    p.add_argument("--depth-offsets", type=str, default="0", help="Comma-separated normal depth-jitter offsets (e.g. '-2,0,2').")
    p.add_argument("--leaf-batch-size", type=int, default=32, help="Max GPU batch size for batched 2.5D foliation leaves.")
    p.add_argument("--global-grid", action="store_true", help="Align tile starts to whole-volume global lattice.")
    p.add_argument("--foliation-step", type=float, default=4.0)
    p.add_argument("--foliation-axes", type=str, default="auto", choices=("single", "auto", "dual", "triple"))
    p.add_argument("--normal-nms-radius", type=float, default=1.5)
    p.add_argument("--targets", type=str, default="all", help="Comma-separated showcase target keys or 'all'.")
    p.add_argument("--clean-scrolls", type=str, default="PHerc0139_w047_clean", help="Comma-separated clean-eval labels, 'all', or 'none'.")
    p.add_argument("--ablation-axes", type=str, default="single,auto,dual")
    p.add_argument("--skip-0009b-axes-ablation", action="store_true")
    p.add_argument("--eval-max-tiles", type=int, default=3)
    p.add_argument("--window-px", type=int, default=640, help="Square fallback showcase window side in label pixels.")
    p.add_argument("--window-yx", type=int, nargs=2, default=None, metavar=("H_PX", "W_PX"))
    p.add_argument("--roi-margin", type=int, default=32)
    p.add_argument("--max-roi-side", type=int, default=1536)
    p.add_argument("--tile-side", type=int, default=256)
    p.add_argument("--tile-stride", type=int, default=192)
    p.add_argument("--max-tiles-per-target", type=int, default=22)
    p.add_argument("--time-budget-min", type=float, default=0.0, help="Stop starting new tiles/scrolls after this many minutes (0 = off).")
    p.add_argument("--no-zarr", action="store_true")
    p.add_argument("--report-stem", type=str, default="")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--mock-smoke", action="store_true")
    return p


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


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(_normalize_cli_argv(argv))
    drive_root = resolve_drive_root(args.drive_root)
    scratch_root = resolve_scratch_root(args.scratch_root)
    boot_info = bootstrap_p3_runtime(drive_root, scratch_root)
    if args.dry_run:
        res = run_dry_run(args, boot_info, drive_root, scratch_root)
    elif args.mock_smoke:
        res = run_mock_smoke(args, boot_info, scratch_root)
    elif args.mode == "clean-eval":
        res = run_clean_eval(args, drive_root, scratch_root, boot_info)
    else:
        res = run_showcase(args, drive_root, scratch_root, boot_info)
    res["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    print(json.dumps(res, indent=2, default=_json_default), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
