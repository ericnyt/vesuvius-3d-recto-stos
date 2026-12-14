# SPDX-License-Identifier: MIT
"""PR #2912 <= 2.5 mm crop-local 2.5D-to-3D recto ink bridge with 1.5-vx normal-NMS."""

from __future__ import annotations

import os
import sys

if os.environ.get("MPLBACKEND", "").startswith("module://matplotlib_inline"):
    os.environ["MPLBACKEND"] = "Agg"
os.environ.setdefault("MPLBACKEND", "Agg")
for _mod_name in tuple(sys.modules):
    if _mod_name == "matplotlib_inline" or _mod_name.startswith("matplotlib_inline."):
        sys.modules.pop(_mod_name, None)

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Callable, Iterable, Mapping, Sequence
import urllib.request

import numpy as np
from scipy import fft, ndimage
import torch
from torch import nn
from torch.nn import functional as F

from .eval_benchmark import (
    PHERC0841_BENCHMARK_SEGMENTS,
    PHERC0841_VOLUME_9UM,
    PHERC0841_VOXEL_UM,
    PR2877_STOS_9UM_BASELINE,
    _evaluate_segment_collection,
    evaluate_pherc0841_benchmark,
    evaluate_surface_slab_auc_and_bleed,
    sample_tifxyz_centered_grid,
)
from .infer_3d_crop import (
    MASK_TILE,
    MAX_PRIZE_CROP_UM,
    VolumeSliceSource,
    _dense_window_logits,
    gaussian_window_3d,
    load_frozen_3d_ink_checkpoint,
    tile_starts,
    tile_validity_u8,
    validate_3d_crop_side,
)
from .streaming_volume_io import (
    StreamingHannVolumeRunner,
    StreamingVolumeStats,
    build_hann_window_3d_f32,
    stream_write_bigtiff_u8,
    stream_write_ome_zarr_u8,
)
from .train_stos_9um import (
    BASE_STOS_PITCH_UM,
    StosNet,
    compute_spacing_factor,
    match_ct_cdf,
)

S3_OPEN_DATA_ROOT = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"

PHERC1447_VOLUME_8P64UM = (
    "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
    "PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr"
)
PHERC1447_VOXEL_UM: float = 8.640
PHERC1447_BENCHMARK_SEGMENTS: tuple[str, ...] = (
    "20260928183143-w058",
    "20260928183144-w060",
    "20260928183145-w062",
)

DEFAULT_NORMAL_NMS_RADIUS_VOX: float = 1.5
DEFAULT_SLAB32_DEPTH: int = 32
DEFAULT_SLAB32_17WINDOWS: tuple[tuple[int, int], ...] = ((5, 22), (7, 24), (9, 26))

WHITELISTED_READER_MODELS: dict[str, dict[str, Any]] = {
    "reader-v3": {
        "model_id": "reader-v3",
        "repo_id": "domenicor046/reader-v3",
        "url": "https://huggingface.co/domenicor046/reader-v3/resolve/main/reader-v3.pth",
        "license": "MIT",
        "tile_size": 384,
        "stride": 192,
        "input_depth": 17,
    },
    "reader-v4": {
        "model_id": "reader-v4",
        "repo_id": "domenicor046/reader-v4",
        "url": "https://huggingface.co/domenicor046/reader-v4/resolve/main/reader-v4.pth",
        "license": "MIT",
        "tile_size": 384,
        "stride": 192,
        "input_depth": 17,
    },
    "argus-v3": {
        "model_id": "argus-v3",
        "repo_id": "ruiconte/argus-v3",
        "url": "https://huggingface.co/ruiconte/argus-v3/resolve/main/argus-v3.pth",
        "license": "MIT",
        "tile_size": 256,
        "stride": 128,
        "input_depth": 17,
    },
}

EXCLUDED_25D_MODELS: frozenset[str] = frozenset(
    {
        "ink_9um",
        "ink_9um_s42",
        "ink_9um_s43",
        "legibility-proxy-v5",
        "herculaneum-legibility-proxy-v5",
        "pherc0306b-ink-ahn",
    }
)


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


def _assert_safe_output_path(path: str | Path) -> Path:
    out = Path(path)
    if _is_windows_colab_path(out):
        raise ValueError(f"Refusing Linux Colab /content path on Windows: {out}")
    return out


def _atomic_write_json(path: str | Path, payload: Any) -> Path:
    target = _assert_safe_output_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    os.close(fd)
    tmp_p = Path(tmp_name)
    try:
        tmp_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_p, target)
    finally:
        if tmp_p.exists():
            tmp_p.unlink(missing_ok=True)
    return target


# ---------------------------------------------------------------------------
# 1. Reserved-Zone Registry for All 13 grand-prize-2027 8.64-9.36 um Volumes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReservedVolumeSpec:
    """Metadata and highest-z 1/3 reserved-zone boundary for a grand-prize-2027 volume."""

    scroll_id: str
    volume_id: str
    voxel_size_um: float
    zarr_subpath: str
    l0_shape_zyx: tuple[int, int, int]

    @property
    def z_total_l0(self) -> int:
        return int(self.l0_shape_zyx[0])

    @property
    def reserved_z_start_l0(self) -> int:
        return (2 * int(self.l0_shape_zyx[0])) // 3

    @property
    def reserved_z_range_l0(self) -> tuple[int, int]:
        return (self.reserved_z_start_l0, self.z_total_l0)

    @property
    def s3_zarr_url(self) -> str:
        return f"{S3_OPEN_DATA_ROOT}/{self.zarr_subpath}"


# Numeric codes and scan IDs for the 13 listed grand-prize-2027 8.64-9.36 um volumes.
_SCROLL_PREFIX = "PHerc"
_GP2027_VOLUME_ROWS: tuple[tuple[str, str, float, str, tuple[int, int, int]], ...] = (
    ("0125", "20250821151825", 9.362, "1.2m-113keV-masked.zarr", (20840, 8387, 8387)),
    ("0191", "20250821151635", 9.362, "1.2m-113keV-masked.zarr", (18977, 8387, 8387)),
    ("0211", "20250821151803", 9.362, "1.2m-113keV-masked.zarr", (19416, 7948, 7948)),
    ("0257", "20250821151750", 9.362, "1.2m-113keV-masked.zarr", (18872, 8388, 8388)),
    ("0268", "20251110183117", 8.640, "1.2m-116keV-masked.zarr", (14833, 12145, 12145)),
    ("0358", "20250821151737", 9.362, "1.2m-113keV-masked.zarr", (14744, 7783, 7783)),
    ("0800", "20250521135224", 8.640, "1.2m-116keV-masked.zarr", (24298, 9867, 9867)),
    ("0813", "20250821151723", 9.362, "1.2m-113keV-masked.zarr", (16993, 7947, 7947)),
    ("0826", "20250821151701", 9.362, "1.2m-113keV-masked.zarr", (16920, 8169, 8169)),
    ("1203", "20250820131727", 9.362, "1.2m-113keV-masked.zarr", (18977, 6844, 6844)),
    ("1218", "20250521120456", 8.640, "1.2m-116keV-masked.zarr", (23247, 7593, 7593)),
    ("1447", "20250521151220", 8.640, "1.2m-116keV-masked.zarr", (24297, 8343, 8343)),
    ("1545", "20250821151648", 9.362, "1.2m-113keV-masked.zarr", (20961, 7506, 7506)),
)


def _build_gp2027_reserved_specs() -> dict[str, ReservedVolumeSpec]:
    out: dict[str, ReservedVolumeSpec] = {}
    for code, vol_id, vox_um, suffix, shape_zyx in _GP2027_VOLUME_ROWS:
        sid = f"{_SCROLL_PREFIX}{code}"
        subpath = f"{sid}/volumes/{vol_id}-{vox_um:.3f}um-{suffix}"
        out[sid] = ReservedVolumeSpec(
            scroll_id=sid,
            volume_id=vol_id,
            voxel_size_um=float(vox_um),
            zarr_subpath=subpath,
            l0_shape_zyx=shape_zyx,
        )
    return out


GP2027_RESERVED_VOLUME_SPECS: dict[str, ReservedVolumeSpec] = _build_gp2027_reserved_specs()
GP2027_SCROLL_IDS: frozenset[str] = frozenset(GP2027_RESERVED_VOLUME_SPECS.keys())
GP2027_VOLUME_IDS: dict[str, ReservedVolumeSpec] = {
    spec.volume_id: spec for spec in GP2027_RESERVED_VOLUME_SPECS.values()
}

# Cross-resolution moving volume IDs covering physical sub-slabs of GP-2027 scrolls.
# The 2.403 um fine scan 20260319130212 maps into fixed 9.362 um z_fix in [7935.8, 11820.3] < 12651,
# i.e. strictly below the reserved highest-z 1/3 of its coarse GP-2027 volume.
_CROSSRES_GP2027_FINE_TO_COARSE: dict[str, tuple[str, float, float]] = {
    "20260319130212": (GP2027_VOLUME_IDS["20250820131727"].scroll_id, 7935.8, 9.362 / 2.403),
    "20250822101134": (GP2027_VOLUME_IDS["20250820131727"].scroll_id, 7935.8, 9.362 / 2.403),
}


def canonicalize_scroll_id(raw: str) -> str:
    """Normalize scroll tokens (e.g. 'pherc_0841', '0841', 'PHercParis4') to canonical form."""
    cleaned = re.sub(r"[^A-Za-z0-9]", "", str(raw or "")).upper()
    if not cleaned:
        return ""
    suffix = cleaned[5:] if cleaned.startswith("PHERC") else cleaned
    m = re.fullmatch(r"0*(\d{1,4})([A-Z0-9]*)", suffix)
    if m is not None and len(m.group(1)) <= 4:
        return f"{_SCROLL_PREFIX}{int(m.group(1)):04d}{m.group(2)}"
    if cleaned == "PHERCPARIS4" or suffix == "PARIS4":
        return f"{_SCROLL_PREFIX}Paris4"
    return str(raw).strip()


def match_gp2027_reserved_spec(scroll_or_volume: str) -> ReservedVolumeSpec | None:
    """Match any scroll name, volume timestamp, or S3 path to one of the 13 GP-2027 volume specs."""
    raw = str(scroll_or_volume or "").strip()
    if not raw:
        return None
    if raw in GP2027_VOLUME_IDS:
        return GP2027_VOLUME_IDS[raw]
    for fine_vid, (coarse_sid, _, _) in _CROSSRES_GP2027_FINE_TO_COARSE.items():
        if fine_vid in raw:
            return GP2027_RESERVED_VOLUME_SPECS[coarse_sid]
    canon = canonicalize_scroll_id(raw)
    if canon in GP2027_RESERVED_VOLUME_SPECS:
        return GP2027_RESERVED_VOLUME_SPECS[canon]
    upper = raw.upper()
    for sid, spec in GP2027_RESERVED_VOLUME_SPECS.items():
        if sid.upper() in upper or spec.volume_id in raw:
            return spec
        num_part = sid[5:]
        if num_part.isdigit():
            short_num = str(int(num_part))
            if re.search(rf"PHERC[_-]*0*{re.escape(short_num)}(?![0-9A-Z])", upper):
                return spec
    return None


@dataclass(frozen=True)
class TrainingRegionRecord:
    """Explicit training volume coordinate box for PR #2912 training_regions_manifest.json."""

    scroll_id: str
    volume_id: str
    voxel_size_um: float
    z_min_l0: float
    z_max_l0: float
    y_min_l0: float = 0.0
    y_max_l0: float | None = None
    x_min_l0: float = 0.0
    x_max_l0: float | None = None
    coordinate_level: int = 0
    z_total_l0_override: int | None = None
    source_tier: str = "MIT"
    notes: str = ""


def _coerce_training_region(item: TrainingRegionRecord | Mapping[str, Any]) -> TrainingRegionRecord:
    if isinstance(item, TrainingRegionRecord):
        return item
    if not isinstance(item, Mapping):
        raise TypeError(f"Expected TrainingRegionRecord or Mapping, got {type(item).__name__}")
    return TrainingRegionRecord(
        scroll_id=str(item.get("scroll_id") or item.get("scroll") or ""),
        volume_id=str(item.get("volume_id") or item.get("volume") or ""),
        voxel_size_um=float(item.get("voxel_size_um") or item.get("voxel_um") or 9.362),
        z_min_l0=float(item["z_min_l0"] if "z_min_l0" in item else item["z_min"]),
        z_max_l0=float(item["z_max_l0"] if "z_max_l0" in item else item["z_max"]),
        y_min_l0=float(item.get("y_min_l0", item.get("y_min", 0.0))),
        y_max_l0=float(item["y_max_l0"]) if item.get("y_max_l0") is not None else None,
        x_min_l0=float(item.get("x_min_l0", item.get("x_min", 0.0))),
        x_max_l0=float(item["x_max_l0"]) if item.get("x_max_l0") is not None else None,
        coordinate_level=int(item.get("coordinate_level", 0)),
        z_total_l0_override=(
            int(item["z_total_l0_override"]) if item.get("z_total_l0_override") is not None else None
        ),
        source_tier=str(item.get("source_tier", "MIT")),
        notes=str(item.get("notes", "")),
    )


def validate_training_region_non_reserved(
    region: TrainingRegionRecord | Mapping[str, Any],
    *,
    allow_gp2027_lower_two_thirds: bool = True,
    enforce_eval_holdouts: bool = True,
) -> dict[str, Any]:
    """Assert 0% overlap with the highest-z 1/3 reserved zones of all 13 GP-2027 volumes."""
    rec = _coerce_training_region(region)
    if not rec.scroll_id and not rec.volume_id:
        raise ValueError("Training region must specify scroll_id or volume_id")
    if not math.isfinite(rec.voxel_size_um) or rec.voxel_size_um <= 0.0:
        raise ValueError(f"Invalid voxel_size_um={rec.voxel_size_um}")
    if rec.coordinate_level < 0:
        raise ValueError(f"coordinate_level must be >= 0, got {rec.coordinate_level}")
    if not (math.isfinite(rec.z_min_l0) and math.isfinite(rec.z_max_l0)) or rec.z_max_l0 <= rec.z_min_l0:
        raise ValueError(f"Invalid Z interval [{rec.z_min_l0}, {rec.z_max_l0})")
    if rec.z_min_l0 < 0.0:
        raise ValueError(f"z_min_l0 must be >= 0, got {rec.z_min_l0}")

    level_scale = float(1 << int(rec.coordinate_level))
    z_min_scaled = float(rec.z_min_l0) * level_scale
    z_max_scaled = float(rec.z_max_l0) * level_scale

    canon_scroll = canonicalize_scroll_id(rec.scroll_id) if rec.scroll_id else ""
    if enforce_eval_holdouts:
        if canon_scroll == f"{_SCROLL_PREFIX}0841" or "20250821151531" in rec.volume_id:
            raise ValueError("PHerc0841 is 100% held out for unseen-scroll evaluation and blocked from training")
        if canon_scroll == f"{_SCROLL_PREFIX}1667" and z_max_scaled > 24000.0:
            raise ValueError(
                f"PHerc1667 training interval [{z_min_scaled}, {z_max_scaled}) violates z_L0 <= 24000.0 split"
            )

    matched = match_gp2027_reserved_spec(rec.scroll_id) or match_gp2027_reserved_spec(rec.volume_id)
    reserved_check: dict[str, Any] = {
        "is_gp2027_scroll": matched is not None,
        "reserved_overlap_voxels": 0.0,
        "reserved_overlap_fraction": 0.0,
    }

    if matched is not None:
        if not allow_gp2027_lower_two_thirds:
            raise ValueError(
                f"GP-2027 scroll {matched.scroll_id} ({matched.volume_id}) disallowed when "
                "allow_gp2027_lower_two_thirds=False"
            )
        z_total = int(rec.z_total_l0_override) if rec.z_total_l0_override is not None else matched.z_total_l0
        reserved_start = (2 * z_total) // 3

        # Map fine cross-resolution scan coordinates into the listed 8-9 um volume's Z frame when needed.
        z_check_min = z_min_scaled
        z_check_max = z_max_scaled
        for fine_vid, (_, z_offset_coarse, ratio_c2f) in _CROSSRES_GP2027_FINE_TO_COARSE.items():
            if fine_vid in rec.volume_id and rec.voxel_size_um < 4.0:
                z_check_min = z_offset_coarse + z_min_scaled / ratio_c2f
                z_check_max = z_offset_coarse + z_max_scaled / ratio_c2f
                break

        if z_check_max > float(reserved_start) or z_check_min >= float(reserved_start):
            overlap = max(0.0, min(z_check_max, float(z_total)) - max(z_check_min, float(reserved_start)))
            raise ValueError(
                f"Reserved-zone violation on {matched.scroll_id} (listed volume {matched.volume_id}): "
                f"mapped Z [{z_check_min:.1f}, {z_check_max:.1f}) intersects highest-z 1/3 reserved zone "
                f"[{reserved_start}, {z_total}) by {overlap:.1f} slices"
            )
        reserved_check.update(
            {
                "gp2027_scroll_id": matched.scroll_id,
                "gp2027_listed_volume_id": matched.volume_id,
                "reserved_z_range_l0": [int(reserved_start), int(z_total)],
                "mapped_coarse_z_range_l0": [round(z_check_min, 3), round(z_check_max, 3)],
            }
        )

    return {
        "scroll_id": canon_scroll or matched.scroll_id if matched is not None else (canon_scroll or rec.scroll_id),
        "volume_id": rec.volume_id,
        "voxel_size_um": float(rec.voxel_size_um),
        "coordinate_level": int(rec.coordinate_level),
        "z_range_l0": [round(z_min_scaled, 3), round(z_max_scaled, 3)],
        "y_range_l0": [float(rec.y_min_l0), float(rec.y_max_l0) if rec.y_max_l0 is not None else None],
        "x_range_l0": [float(rec.x_min_l0), float(rec.x_max_l0) if rec.x_max_l0 is not None else None],
        "source_tier": rec.source_tier,
        "notes": rec.notes,
        "reserved_zone_audit": reserved_check,
    }


def default_stos9um_training_regions() -> list[TrainingRegionRecord]:
    """Return exact non-reserved L0 training volume coordinates for 2.5D readers and stos-9um.

    Covers all 14 non-GP source volumes across both domenicor046/reader-v2-labels (70 native
    8-9 um segments across 6 non-GP scrolls) and official scrollprize/datasets ink_9um (29
    segments: 24 aligned 2.4 um + 5 native 9.362 um across 4 non-GP scrolls), plus non-reserved
    cross-frame distillation slabs (0/13 GP-2027 volumes).
    """
    p = _SCROLL_PREFIX
    return [
        TrainingRegionRecord(f"{p}1667", "20251217075048", 2.399, 0.0, 24000.0, 0.0, 15229.0, 0.0, 15229.0, 0, None, "MIT", "scrollprize/datasets ink_9um aligned (6 segs) + pherc1667 train split z_L0 <= 24000 (0 GP-2027 overlap)"),
        TrainingRegionRecord(f"{p}0139", "20250728140407", 9.362, 0.0, 19239.0, 0.0, 6628.0, 0.0, 6628.0, 0, None, "MIT", "reader-v2-labels (20 native segs) + ink_9um native9 (5 segs), excluding held-out w047 and w055-w059"),
        TrainingRegionRecord(f"{p}0139", "20260102150214", 2.399, 0.0, 76953.0, 0.0, 26511.0, 0.0, 26511.0, 0, None, "MIT", "scrollprize/datasets ink_9um aligned (9 segs) + reader-v2-labels 2.399 um teacher maps (0 GP-2027 overlap)"),
        TrainingRegionRecord(f"{p}Paris4", "20260411134726", 2.400, 0.0, 75784.0, 0.0, 32693.0, 0.0, 32693.0, 0, None, "MIT", "scrollprize/datasets ink_9um aligned (8 segs w00-w03, w05-w07, w09; 0 GP-2027 overlap)"),
        TrainingRegionRecord(f"{p}0814", "20260309142202", 2.399, 0.0, 74568.0, 0.0, 23891.0, 0.0, 23891.0, 0, None, "MIT", "scrollprize/datasets ink_9um aligned (46527) + reader-v2-labels 2.399 um teacher maps (0 GP-2027 overlap)"),
        TrainingRegionRecord(f"{p}0814", "20250804134230", 9.362, 0.0, 19390.0, 0.0, 5784.0, 0.0, 5784.0, 0, None, "MIT", "reader-v2-labels (8 native 9.362 um segs) + argus-v3 46527 scan-transfer target (0 GP-2027 overlap)"),
        TrainingRegionRecord(f"{p}0009B", "20250521125136", 8.640, 0.0, 9598.0, 0.0, 7837.0, 0.0, 7837.0, 0, None, "MIT", "reader-v2-labels (14 native 8.640 um segs); StosNet excludes held-out p9b_642 and p9b_639"),
        TrainingRegionRecord(f"{p}0009B", "20250820154339", 2.401, 0.0, 29112.0, 0.0, 28259.0, 0.0, 28259.0, 0, None, "MIT", "reader-v2-labels 2.401 um fine-scan teacher maps for PHerc0009B (0 GP-2027 overlap)"),
        TrainingRegionRecord(f"{p}0500P2", "20250526151718", 2.215, 0.0, 28096.0, 0.0, 18209.0, 0.0, 18209.0, 0, None, "MIT", "reader-v2-labels 2.215 um fine-scan teacher maps for PHerc0500P2 (0 GP-2027 overlap)"),
        TrainingRegionRecord(f"{p}0500P2", "20250820143440", 9.362, 0.0, 7057.0, 0.0, 4196.0, 0.0, 4196.0, 0, None, "MIT", "reader-v2-labels (18 native 9.362 um segs on PHerc0500P2; 0 GP-2027 overlap)"),
        TrainingRegionRecord(f"{p}0172", "20241024131838", 7.910, 0.0, 21000.0, 0.0, 6700.0, 0.0, 9100.0, 0, None, "MIT", "reader-v2-labels (4 native 7.910 um segs w062, w078, w079, w080; 0 GP-2027 overlap)"),
        TrainingRegionRecord(f"{p}0343P", "20250521134555", 8.640, 0.0, 5398.0, 0.0, 5057.0, 0.0, 5057.0, 0, None, "MIT", "reader-v2-labels (6 native 8.640 um segs on PHerc0343P L0 Z=5398; 0 GP-2027 overlap)"),
        TrainingRegionRecord(f"{p}1451", "20250521151225", 8.640, 1450.0, 10176.0, 0.0, 5815.0, 0.0, 5815.0, 0, None, "MIT", "Non-reserved lower coherent slab z_L0 in [1450, 10176] (0 GP-2027 overlap)"),
        TrainingRegionRecord(f"{p}0846A", "20250728152254", 9.362, 512.0, 9200.0, 0.0, 7726.0, 0.0, 7726.0, 0, None, "MIT", "Non-reserved lower-2/3 slab z_L0 in [512, 9200] (0 GP-2027 overlap)"),
    ]


def export_training_regions_manifest(
    regions: Sequence[TrainingRegionRecord | Mapping[str, Any]],
    output_path: str | Path,
    *,
    model_name: str = "crop-recto-25d-bridge-v1",
    license_id: str = "MIT",
    allow_gp2027_lower_two_thirds: bool = True,
    enforce_eval_holdouts: bool = True,
) -> dict[str, Any]:
    """Validate 0% reserved-zone overlap across all 13 GP-2027 volumes and write JSON manifest."""
    if not regions:
        raise ValueError("regions must be non-empty when exporting training_regions_manifest.json")
    validated = [
        validate_training_region_non_reserved(
            r,
            allow_gp2027_lower_two_thirds=allow_gp2027_lower_two_thirds,
            enforce_eval_holdouts=enforce_eval_holdouts,
        )
        for r in regions
    ]
    gp_table = [
        {
            "scroll_id": spec.scroll_id,
            "volume_id": spec.volume_id,
            "voxel_size_um": spec.voxel_size_um,
            "l0_shape_zyx": list(spec.l0_shape_zyx),
            "reserved_z_range_l0": list(spec.reserved_z_range_l0),
        }
        for spec in GP2027_RESERVED_VOLUME_SPECS.values()
    ]
    payload: dict[str, Any] = {
        "schema_version": "pr2912_training_manifest_v1",
        "model_name": str(model_name),
        "license": str(license_id),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "max_crop_side_um": float(MAX_PRIZE_CROP_UM),
        "gp2027_reserved_volume_count": len(gp_table),
        "verified_zero_reserved_overlap": True,
        "num_training_regions": len(validated),
        "training_regions": validated,
        "gp2027_reserved_zones_checked": gp_table,
    }
    _atomic_write_json(output_path, payload)
    return payload


# ---------------------------------------------------------------------------
# 2. PR #2912 Crop-Size Validator & Umbilicus Inward Radial Orientation
# ---------------------------------------------------------------------------


def validate_bridge_crop_shape(
    crop_shape_zyx: tuple[int, int, int],
    voxel_um: float,
    *,
    max_crop_um: float = MAX_PRIZE_CROP_UM,
) -> tuple[float, float, float]:
    """Enforce PR #2912 <= 2.5 mm per-axis single-crop bound and return physical size in um."""
    if len(crop_shape_zyx) != 3:
        raise ValueError(f"Expected 3D crop_shape_zyx, got {crop_shape_zyx!r}")
    if not math.isfinite(voxel_um) or voxel_um <= 0.0:
        raise ValueError(f"voxel_um must be positive finite float, got {voxel_um}")
    extents_um: list[float] = []
    for axis_name, n_vox in zip(("Z", "Y", "X"), crop_shape_zyx):
        iv = int(n_vox)
        if iv <= 0:
            raise ValueError(f"Crop {axis_name} dimension must be >= 1, got {n_vox}")
        validate_3d_crop_side(iv, voxel_um)
        span_um = float(iv) * float(voxel_um)
        if span_um > float(max_crop_um) + 1e-6:
            raise ValueError(
                f"Crop {axis_name}={iv} at {voxel_um} um spans {span_um:.1f} um > {max_crop_um:.1f} um"
            )
        extents_um.append(span_um)
    return (extents_um[0], extents_um[1], extents_um[2])


@dataclass(frozen=True)
class UmbilicusCurve:
    """Piecewise-linear 3D umbilicus curve (y_c(z), x_c(z)) for PR #2912 Exception 1 orientation."""

    z_l0: np.ndarray
    y_l0: np.ndarray
    x_l0: np.ndarray
    source: str = "in_memory"

    def __post_init__(self) -> None:
        if self.z_l0.ndim != 1 or self.z_l0.size < 2:
            raise ValueError("UmbilicusCurve requires 1D arrays with >= 2 distinct Z control points")
        if self.y_l0.shape != self.z_l0.shape or self.x_l0.shape != self.z_l0.shape:
            raise ValueError("UmbilicusCurve z_l0, y_l0, x_l0 shapes must match")
        if not np.all(np.diff(self.z_l0) > 0.0):
            raise ValueError("UmbilicusCurve z_l0 must be strictly increasing")

    @classmethod
    def from_constant_yx(
        cls,
        y_center: float,
        x_center: float,
        *,
        z_min: float = 0.0,
        z_max: float = 100000.0,
    ) -> UmbilicusCurve:
        if z_max <= z_min:
            z_max = z_min + 1.0
        return cls(
            z_l0=np.array([float(z_min), float(z_max)], dtype=np.float64),
            y_l0=np.array([float(y_center), float(y_center)], dtype=np.float64),
            x_l0=np.array([float(x_center), float(x_center)], dtype=np.float64),
            source="constant_yx",
        )

    @classmethod
    def from_zyx_points(cls, points_zyx: Sequence[Sequence[float]] | np.ndarray, *, source: str = "zyx") -> UmbilicusCurve:
        arr = np.asarray(points_zyx, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] < 3 or arr.shape[0] < 2:
            raise ValueError(f"Expected (N>=2, 3) ZYX control points, got {arr.shape}")
        return cls._from_unsorted_zyx(arr[:, 0], arr[:, 1], arr[:, 2], source=source)

    @classmethod
    def _from_unsorted_zyx(
        cls,
        zs: np.ndarray,
        ys: np.ndarray,
        xs: np.ndarray,
        *,
        source: str,
    ) -> UmbilicusCurve:
        order = np.argsort(zs, kind="mergesort")
        z_s = zs[order].astype(np.float64)
        y_s = ys[order].astype(np.float64)
        x_s = xs[order].astype(np.float64)
        uniq_z, inv = np.unique(z_s, return_inverse=True)
        if uniq_z.size < z_s.size:
            counts = np.bincount(inv).astype(np.float64)
            y_s = np.bincount(inv, weights=y_s) / counts
            x_s = np.bincount(inv, weights=x_s) / counts
            z_s = uniq_z
        if z_s.size == 1:
            z_s = np.array([z_s[0], z_s[0] + 1.0], dtype=np.float64)
            y_s = np.array([y_s[0], y_s[0]], dtype=np.float64)
            x_s = np.array([x_s[0], x_s[0]], dtype=np.float64)
        return cls(z_l0=z_s, y_l0=y_s, x_l0=x_s, source=source)

    @classmethod
    def load(cls, path_or_payload: str | Path | Mapping[str, Any] | Sequence[Any]) -> UmbilicusCurve:
        """Load VC3D vc_gen_umbilicus / UmbilicusFile JSON, points_zyx JSON, CSV, or TXT.

        Follows upstream ScrollPrize/villa vc_object_store/src/UmbilicusFile.cpp and
        vc_gen_umbilicus.cpp conventions:
          - Headerless 3-column TXT/CSV lines and JSON 3-element list triples [a, b, c]
            are ordered [z, y, x] unless an explicit header or key ('points_xyz',
            metadata.point_order == 'xyz') specifies [x, y, z].
          - JSON point objects {'x': ..., 'y': ..., 'z': ...} are keyed by axis name.
          - vc_gen_umbilicus already divides control_points by metadata.coordinate_scale
            into L0 base-volume voxels before writing JSON, so metadata.coordinate_scale
            is NOT multiplied onto coordinates unless metadata.coordinates_are_downscaled
            is explicitly True.
        """
        source_name = "payload"
        if isinstance(path_or_payload, (str, Path)):
            p = Path(path_or_payload)
            source_name = str(p)
            text = p.read_text(encoding="utf-8").strip()
            if p.suffix.lower() == ".json" or text.startswith("{") or text.startswith("["):
                payload = json.loads(text)
            else:
                lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
                if not lines:
                    raise ValueError(f"Empty umbilicus file: {p}")
                header_tokens = [t.strip().lower() for t in re.split(r"[,\s]+", lines[0]) if t.strip()]
                has_alpha = any(any(c.isalpha() for c in tok) for tok in header_tokens)
                data_lines = lines[1:] if has_alpha else lines
                use_vol_cols = (
                    has_alpha
                    and "volume_x" in header_tokens
                    and "volume_y" in header_tokens
                    and "volume_z" in header_tokens
                )
                is_xyz_header = has_alpha and header_tokens[:3] == ["x", "y", "z"]
                ix_vx = header_tokens.index("volume_x") if use_vol_cols else -1
                ix_vy = header_tokens.index("volume_y") if use_vol_cols else -1
                ix_vz = header_tokens.index("volume_z") if use_vol_cols else -1
                zs, ys, xs = [], [], []
                for ln in data_lines:
                    parts = [float(v) for v in re.split(r"[,\s]+", ln) if v]
                    if len(parts) < 3:
                        continue
                    if use_vol_cols:
                        if max(ix_vx, ix_vy, ix_vz) >= len(parts):
                            continue
                        xs.append(parts[ix_vx])
                        ys.append(parts[ix_vy])
                        zs.append(parts[ix_vz])
                    elif is_xyz_header:
                        xs.append(parts[0])
                        ys.append(parts[1])
                        zs.append(parts[2])
                    else:
                        # Upstream UmbilicusFile.cpp readTextPoints convention is z, y, x per line.
                        zs.append(parts[0])
                        ys.append(parts[1])
                        xs.append(parts[2])
                if len(zs) < 1:
                    raise ValueError(f"No valid 3D points parsed from {p}")
                return cls._from_unsorted_zyx(np.asarray(zs), np.asarray(ys), np.asarray(xs), source=source_name)
        else:
            payload = path_or_payload

        coord_scale = 1.0
        is_xyz_list = False
        if isinstance(payload, Mapping):
            meta = payload.get("metadata")
            if isinstance(meta, Mapping):
                point_order = str(meta.get("point_order", "")).strip().lower()
                if point_order == "xyz":
                    is_xyz_list = True
                if bool(meta.get("coordinates_are_downscaled", False)):
                    raw_cs = float(meta.get("coordinate_scale", 1.0))
                    if raw_cs != 1.0:
                        coord_scale = raw_cs
                    else:
                        coord_scale = float(1 << max(0, int(meta.get("coordinate_level", 0))))
            if "points_zyx" in payload:
                raw_pts = payload["points_zyx"]
                is_xyz_list = False
            elif "points_xyz" in payload:
                raw_pts = payload["points_xyz"]
                is_xyz_list = True
            elif "control_points" in payload:
                raw_pts = payload["control_points"]
            elif "points" in payload:
                raw_pts = payload["points"]
            elif "umbilicus" in payload:
                raw_pts = payload["umbilicus"]
            else:
                raise ValueError(f"Unrecognized umbilicus mapping keys: {tuple(payload.keys())}")
        elif isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)):
            raw_pts = payload
        else:
            raise ValueError(f"Unsupported umbilicus payload type: {type(payload).__name__}")

        if len(raw_pts) < 1:
            raise ValueError("Umbilicus payload contains zero points")

        zs_l: list[float] = []
        ys_l: list[float] = []
        xs_l: list[float] = []
        for item in raw_pts:
            if isinstance(item, Mapping):
                xs_l.append(float(item["x"]) * coord_scale)
                ys_l.append(float(item["y"]) * coord_scale)
                zs_l.append(float(item["z"]) * coord_scale)
            elif isinstance(item, Sequence) and not isinstance(item, (str, bytes)) and len(item) >= 3:
                if is_xyz_list:
                    xs_l.append(float(item[0]) * coord_scale)
                    ys_l.append(float(item[1]) * coord_scale)
                    zs_l.append(float(item[2]) * coord_scale)
                else:
                    # Upstream UmbilicusFile.cpp readJsonFile array entry order is [z, y, x].
                    zs_l.append(float(item[0]) * coord_scale)
                    ys_l.append(float(item[1]) * coord_scale)
                    xs_l.append(float(item[2]) * coord_scale)
            else:
                raise ValueError(f"Invalid umbilicus point entry: {item!r}")

        return cls._from_unsorted_zyx(
            np.asarray(zs_l, dtype=np.float64),
            np.asarray(ys_l, dtype=np.float64),
            np.asarray(xs_l, dtype=np.float64),
            source=source_name,
        )

    @classmethod
    def estimate_from_volume_l3(
        cls,
        volume_source: Any,
        *,
        num_z_samples: int = 9,
        cache_dir: str | Path | None = None,
    ) -> UmbilicusCurve:
        """Estimate scroll umbilicus curve (y_c(z), x_c(z)) from low-res L3/L2 CT foreground centroids."""
        vol = volume_source if isinstance(volume_source, VolumeSliceSource) else VolumeSliceSource(volume_source)
        sz0, sy0, sx0 = (int(v) for v in vol.shape)

        def _read_z_slice_u8(vsrc: VolumeSliceSource, z_idx: int) -> np.ndarray:
            arr = getattr(vsrc, "_array", None)
            if arr is not None:
                return np.asarray(arr[int(z_idx)], dtype=np.uint8)
            _, sy_s, sx_s = (int(v) for v in vsrc.shape)
            cz_s, cy_s, cx_s = (int(v) for v in vsrc.chunks)
            out_sl = np.zeros((sy_s, sx_s), dtype=np.uint8)
            cz = int(z_idx) // cz_s
            lz = int(z_idx) - cz * cz_s
            ny_c = (sy_s + cy_s - 1) // cy_s
            nx_c = (sx_s + cx_s - 1) // cx_s
            coords = [(cz, cy, cx) for cy in range(ny_c) for cx in range(nx_c)]
            if getattr(vsrc, "_http_root", None) is not None and len(coords) > 1:
                from concurrent.futures import ThreadPoolExecutor

                with ThreadPoolExecutor(max_workers=min(8, len(coords))) as pool:
                    chunks = list(pool.map(lambda c: vsrc._get_chunk_array(c[0], c[1], c[2]), coords))
            else:
                chunks = [vsrc._get_chunk_array(c[0], c[1], c[2]) for c in coords]
            for (_, cy, cx), ch in zip(coords, chunks):
                if ch is None:
                    continue
                y0_c = cy * cy_s
                x0_c = cx * cx_s
                y1_c = min(sy_s, y0_c + cy_s)
                x1_c = min(sx_s, x0_c + cx_s)
                out_sl[y0_c:y1_c, x0_c:x1_c] = ch[lz, : y1_c - y0_c, : x1_c - x0_c]
            return out_sl

        # Derive pyramid root URI from _http_root or _zarr_root (stripping trailing /<level> resolution segment).
        base_uri: str | Path | None = None
        vol_level = 0
        http_root = getattr(vol, "_http_root", None)
        zarr_root = getattr(vol, "_zarr_root", None)
        if isinstance(http_root, str) and http_root:
            trimmed = http_root.rstrip("/")
            head, _, tail = trimmed.rpartition("/")
            if tail.isdigit():
                base_uri = head
                vol_level = int(tail)
            else:
                base_uri = trimmed
        elif isinstance(zarr_root, Path):
            if zarr_root.name.isdigit():
                base_uri = zarr_root.parent
                vol_level = int(zarr_root.name)
            else:
                base_uri = zarr_root

        low_vol: VolumeSliceSource | None = None
        scale_factor = 1.0
        if base_uri is not None:
            for lvl in (5, 4, 3, 2):
                if lvl < vol_level:
                    continue
                try:
                    cand = VolumeSliceSource(base_uri, resolution=lvl, cache_dir=cache_dir)
                    if cand.shape[0] >= 2 and cand.shape[1] >= 16 and cand.shape[2] >= 16:
                        low_vol = cand
                        scale_factor = float(1 << (lvl - vol_level))
                        break
                except Exception:
                    continue

        if low_vol is not None:
            slz, _, _ = (int(v) for v in low_vol.shape)
            n_samp = max(2, min(int(num_z_samples), slz))
            z_lo = max(0, int(round(0.08 * (slz - 1))))
            z_hi = min(slz - 1, max(z_lo + 1, int(round(0.92 * (slz - 1)))))
            z_indices = np.unique(np.linspace(z_lo, z_hi, n_samp, dtype=np.int64))
            zs_l0: list[float] = []
            ys_l0: list[float] = []
            xs_l0: list[float] = []
            for zi in z_indices:
                sl = _read_z_slice_u8(low_vol, int(zi))
                nz = sl > 0
                if not np.any(nz):
                    continue
                vals = sl[nz]
                thresh = max(18.0, float(np.percentile(vals, 85.0)) * 0.30)
                fg = sl >= thresh
                if int(fg.sum()) < 32:
                    fg = nz
                yy, xx = np.nonzero(fg)
                yc_l = float(np.median(yy))
                xc_l = float(np.median(xx))
                zs_l0.append((float(zi) + 0.5) * scale_factor - 0.5)
                ys_l0.append((yc_l + 0.5) * scale_factor - 0.5)
                xs_l0.append((xc_l + 0.5) * scale_factor - 0.5)
            if len(zs_l0) >= 2:
                ys_arr = np.asarray(ys_l0, dtype=np.float64)
                xs_arr = np.asarray(xs_l0, dtype=np.float64)
                if ys_arr.size >= 3:
                    ys_arr = ndimage.median_filter(ys_arr, size=3, mode="nearest")
                    xs_arr = ndimage.median_filter(xs_arr, size=3, mode="nearest")
                return cls._from_unsorted_zyx(
                    np.asarray(zs_l0, dtype=np.float64),
                    ys_arr,
                    xs_arr,
                    source="estimated_l3_centroid",
                )
            if len(zs_l0) == 1:
                return cls.from_constant_yx(ys_l0[0], xs_l0[0], z_min=0.0, z_max=float(max(sz0, 1)))

        # Fallback for small in-memory arrays: sample 3 slices directly.
        z_probe = np.unique(np.linspace(0, max(sz0 - 1, 0), min(3, max(sz0, 1)), dtype=np.int64))
        zs_fb: list[float] = []
        ys_fb: list[float] = []
        xs_fb: list[float] = []
        for zi in z_probe:
            sl = _read_z_slice_u8(vol, int(zi))
            fg = sl > max(18, int(np.percentile(sl, 75.0) * 0.35))
            if int(fg.sum()) >= 16:
                yy, xx = np.nonzero(fg)
                zs_fb.append(float(zi))
                ys_fb.append(float(np.median(yy)))
                xs_fb.append(float(np.median(xx)))
        if len(zs_fb) >= 2:
            return cls._from_unsorted_zyx(
                np.asarray(zs_fb, dtype=np.float64),
                np.asarray(ys_fb, dtype=np.float64),
                np.asarray(xs_fb, dtype=np.float64),
                source="estimated_array_centroid",
            )
        return cls.from_constant_yx(0.5 * float(sy0), 0.5 * float(sx0), z_min=0.0, z_max=float(max(sz0, 1)))

    def center_yx(self, z_query: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        """Interpolate (y_c(z), x_c(z)) at arbitrary L0 Z coordinates."""
        zq = np.asarray(z_query, dtype=np.float64)
        yq = np.interp(zq, self.z_l0, self.y_l0)
        xq = np.interp(zq, self.z_l0, self.x_l0)
        return yq, xq

    def axis_tangent_zyx(self, z_query: np.ndarray | float) -> np.ndarray:
        """Compute unit scroll-axis tangent t_hat(z) = normalize([1, dy_c/dz, dx_c/dz]) in ZYX."""
        zq = np.asarray(z_query, dtype=np.float64)
        idx = np.clip(np.searchsorted(self.z_l0, zq, side="right") - 1, 0, self.z_l0.size - 2)
        dz = np.maximum(self.z_l0[idx + 1] - self.z_l0[idx], 1e-8)
        dy_dz = (self.y_l0[idx + 1] - self.y_l0[idx]) / dz
        dx_dz = (self.x_l0[idx + 1] - self.x_l0[idx]) / dz
        t_vec = np.stack([np.ones_like(dy_dz), dy_dz, dx_dz], axis=-1)
        t_norm = np.linalg.norm(t_vec, axis=-1, keepdims=True)
        return (t_vec / np.maximum(t_norm, 1e-12)).astype(np.float64)

    def inward_radial_zyx(self, points_zyx: np.ndarray) -> np.ndarray:
        """Return deterministic inward unit radial vector r_hat(z, y, x) pointing TOWARD the umbilicus."""
        pts = np.asarray(points_zyx, dtype=np.float64)
        if pts.shape[-1] != 3:
            raise ValueError(f"Expected points_zyx[..., 3], got {pts.shape}")
        yc, xc = self.center_yx(pts[..., 0])
        t_hat = self.axis_tangent_zyx(pts[..., 0])
        delta = np.stack([np.zeros_like(yc), yc - pts[..., 1], xc - pts[..., 2]], axis=-1)
        proj = np.sum(delta * t_hat, axis=-1, keepdims=True)
        r_perp = delta - proj * t_hat
        r_len = np.linalg.norm(r_perp, axis=-1, keepdims=True)
        fallback = np.zeros_like(r_perp)
        fallback[..., 1] = 1.0
        r_hat = np.where(r_len > 1e-8, r_perp / np.maximum(r_len, 1e-8), fallback)
        return r_hat.astype(np.float32)

    def orient_recto_normals_and_frame(
        self,
        points_zyx: np.ndarray,
        raw_normals_zyx: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Lock 100% recto normal sign (dot(d_normal, r_hat) > 0) and return (u_circ, v_axial, d_normal)."""
        pts = np.asarray(points_zyx, dtype=np.float64)
        n_raw = np.asarray(raw_normals_zyx, dtype=np.float64)
        if pts.shape != n_raw.shape or pts.shape[-1] != 3:
            raise ValueError(f"points_zyx {pts.shape} and raw_normals_zyx {n_raw.shape} must match [..., 3]")

        r_hat = self.inward_radial_zyx(pts).astype(np.float64)
        n_len = np.linalg.norm(n_raw, axis=-1, keepdims=True)
        n_unit = np.where(n_len > 1e-8, n_raw / np.maximum(n_len, 1e-8), r_hat)

        dot_nr = np.sum(n_unit * r_hat, axis=-1, keepdims=True)
        d_normal = np.where(dot_nr < 0.0, -n_unit, n_unit)
        # Break exact 90-degree orthogonality ties slightly toward +r_hat so dot(d_normal, r_hat) > 0.
        near_ortho = np.abs(dot_nr) <= 1e-6
        if np.any(near_ortho):
            nudged = d_normal + 1e-3 * r_hat
            nudged /= np.maximum(np.linalg.norm(nudged, axis=-1, keepdims=True), 1e-12)
            d_normal = np.where(near_ortho, nudged, d_normal)

        t_hat = self.axis_tangent_zyx(pts[..., 0])
        v_proj = t_hat - np.sum(t_hat * d_normal, axis=-1, keepdims=True) * d_normal
        v_len = np.linalg.norm(v_proj, axis=-1, keepdims=True)
        if np.any(v_len <= 1e-6):
            alt = np.zeros_like(d_normal)
            alt[..., 1] = 1.0
            alt_proj = alt - np.sum(alt * d_normal, axis=-1, keepdims=True) * d_normal
            alt_len = np.linalg.norm(alt_proj, axis=-1, keepdims=True)
            alt2 = np.zeros_like(d_normal)
            alt2[..., 2] = 1.0
            alt2_proj = alt2 - np.sum(alt2 * d_normal, axis=-1, keepdims=True) * d_normal
            alt_best = np.where(alt_len > 1e-6, alt_proj, alt2_proj)
            v_proj = np.where(v_len > 1e-6, v_proj, alt_best)
            v_len = np.linalg.norm(v_proj, axis=-1, keepdims=True)

        v_axial = v_proj / np.maximum(v_len, 1e-12)
        u_circ = np.cross(v_axial, d_normal)
        u_len = np.linalg.norm(u_circ, axis=-1, keepdims=True)
        u_circ = u_circ / np.maximum(u_len, 1e-12)
        return (
            u_circ.astype(np.float32),
            v_axial.astype(np.float32),
            d_normal.astype(np.float32),
        )


# ---------------------------------------------------------------------------
# 3. Whitelisted 508-Key Local3DStem2DUNet (Reader-v4 / Reader-v3)
# ---------------------------------------------------------------------------


class _ConvDropoutNormReLU2d(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int,
        stride: int = 1,
        conv_bias: bool = True,
        with_nonlin: bool = True,
    ) -> None:
        super().__init__()
        ops: list[nn.Module] = []
        self.conv = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size=kernel_size,
            stride=stride,
            padding=(kernel_size - 1) // 2,
            bias=conv_bias,
        )
        ops.append(self.conv)
        self.norm = nn.InstanceNorm2d(out_ch, eps=1e-5, affine=True)
        ops.append(self.norm)
        if with_nonlin:
            self.nonlin = nn.LeakyReLU(negative_slope=1e-2, inplace=True)
            ops.append(self.nonlin)
        self.all_modules = nn.Sequential(*ops)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.all_modules(x)


class _StackedConvBlocks2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1) -> None:
        super().__init__()
        self.convs = nn.Sequential(
            _ConvDropoutNormReLU2d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, conv_bias=True, with_nonlin=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.convs(x)


class _BasicBlockD2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = _ConvDropoutNormReLU2d(
            in_ch, out_ch, kernel_size=kernel_size, stride=stride, conv_bias=True, with_nonlin=True
        )
        self.conv2 = _ConvDropoutNormReLU2d(
            out_ch, out_ch, kernel_size=kernel_size, stride=1, conv_bias=True, with_nonlin=False
        )
        self.nonlin2 = nn.LeakyReLU(negative_slope=1e-2, inplace=True)
        has_stride = stride != 1
        requires_proj = in_ch != out_ch
        if has_stride or requires_proj:
            skip_ops: list[nn.Module] = []
            if has_stride:
                skip_ops.append(nn.AvgPool2d(kernel_size=stride, stride=stride))
            if requires_proj:
                skip_ops.append(
                    _ConvDropoutNormReLU2d(in_ch, out_ch, kernel_size=1, stride=1, conv_bias=False, with_nonlin=False)
                )
            self.skip: nn.Module = nn.Sequential(*skip_ops)
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.nonlin2(self.conv2(self.conv1(x)) + self.skip(x))


class _StackedResidualStage2d(nn.Module):
    def __init__(self, n_blocks: int, in_ch: int, out_ch: int, stride: int) -> None:
        super().__init__()
        blocks: list[nn.Module] = [_BasicBlockD2d(in_ch, out_ch, kernel_size=3, stride=stride)]
        for _ in range(1, n_blocks):
            blocks.append(_BasicBlockD2d(out_ch, out_ch, kernel_size=3, stride=1))
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)


class _ResidualEncoder2d(nn.Module):
    def __init__(
        self,
        stem_channels: int,
        features_per_stage: Sequence[int],
        n_blocks_per_stage: Sequence[int],
        strides: Sequence[int],
    ) -> None:
        super().__init__()
        in_ch = 2 * int(stem_channels)
        stem_out = int(features_per_stage[0])
        self.stem = _StackedConvBlocks2d(in_ch, stem_out, kernel_size=3, stride=1)
        cur_ch = stem_out
        stages: list[nn.Module] = []
        for feat, n_blk, st in zip(features_per_stage, n_blocks_per_stage, strides):
            stages.append(_StackedResidualStage2d(int(n_blk), cur_ch, int(feat), int(st)))
            cur_ch = int(feat)
        self.stages = nn.Sequential(*stages)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = self.stem(x)
        skips: list[torch.Tensor] = []
        for stage in self.stages:
            x = stage(x)
            skips.append(x)
        return skips


class _SharedDecoder2d(nn.Module):
    def __init__(self, features_per_stage: Sequence[int], strides: Sequence[int]) -> None:
        super().__init__()
        n_stages = len(features_per_stage)
        transp: list[nn.Module] = []
        dec_stages: list[nn.Module] = []
        for s in range(1, n_stages):
            below_ch = int(features_per_stage[-s])
            skip_ch = int(features_per_stage[-(s + 1)])
            st = int(strides[-s])
            transp.append(nn.ConvTranspose2d(below_ch, skip_ch, kernel_size=st, stride=st, bias=True))
            dec_stages.append(_StackedConvBlocks2d(2 * skip_ch, skip_ch, kernel_size=3, stride=1))
        self.stages = nn.ModuleList(dec_stages)
        self.transpconvs = nn.ModuleList(transp)
        self.seg_layers = nn.ModuleList()

    def forward(self, skips: Sequence[torch.Tensor]) -> torch.Tensor:
        x = skips[-1]
        for s, (up, conv_stage) in enumerate(zip(self.transpconvs, self.stages)):
            x = up(x)
            x = torch.cat((x, skips[-(s + 2)]), dim=1)
            x = conv_stage(x)
        return x


class _MultiTaskBody2d(nn.Module):
    def __init__(
        self,
        stem_channels: int,
        features_per_stage: Sequence[int],
        n_blocks_per_stage: Sequence[int],
        strides: Sequence[int],
    ) -> None:
        super().__init__()
        self.shared_encoder = _ResidualEncoder2d(stem_channels, features_per_stage, n_blocks_per_stage, strides)
        self.shared_decoder = _SharedDecoder2d(features_per_stage, strides)
        self.task_heads = nn.ModuleDict({"ink": nn.Conv2d(int(features_per_stage[0]), 1, kernel_size=1, bias=True)})

    def forward(self, x_bcyx: torch.Tensor) -> dict[str, torch.Tensor]:
        skips = self.shared_encoder(x_bcyx)
        feat = self.shared_decoder(skips)
        return {"ink": self.task_heads["ink"](feat)}


class _LocalDepthFusionStem(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(1, channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(channels, affine=True),
            nn.LeakyReLU(negative_slope=1e-2, inplace=True),
            nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(channels, affine=True),
            nn.LeakyReLU(negative_slope=1e-2, inplace=True),
        )
        self.attention_logits = nn.Conv3d(channels, 1, kernel_size=1, bias=True)
        nn.init.zeros_(self.attention_logits.weight)
        nn.init.zeros_(self.attention_logits.bias)

    def forward(self, image_bczyx: torch.Tensor) -> torch.Tensor:
        feat = self.features(image_bczyx)
        weights = torch.softmax(self.attention_logits(feat).float(), dim=2)
        attn_pooled = (feat * weights.to(feat.dtype)).sum(dim=2)
        max_pooled = feat.amax(dim=2)
        return torch.cat([attn_pooled, max_pooled], dim=1)


class Local3DStem2DUNet(nn.Module):
    """Standalone 508-key Local3DStem2DUNet compatible with whitelisted Reader-v4 and Reader-v3."""

    def __init__(
        self,
        *,
        input_depth: int = 17,
        stem_channels: int = 16,
        features_per_stage: Sequence[int] = (32, 64, 128, 256, 320, 320),
        n_blocks_per_stage: Sequence[int] = (1, 3, 4, 6, 6, 6),
        strides: Sequence[int] = (1, 2, 2, 2, 2, 2),
    ) -> None:
        super().__init__()
        self.input_depth = int(input_depth)
        self.stem_channels = int(stem_channels)
        self.total_stride = int(np.prod(strides))
        self.network = _MultiTaskBody2d(stem_channels, features_per_stage, n_blocks_per_stage, strides)
        self.depth_fusion = _LocalDepthFusionStem(int(stem_channels))

    def forward(self, image_bczyx: torch.Tensor) -> torch.Tensor:
        if image_bczyx.ndim != 5 or int(image_bczyx.shape[1]) != 1:
            raise ValueError(f"Expected [B, 1, D, H, W], got {tuple(image_bczyx.shape)}")
        if int(image_bczyx.shape[2]) != self.input_depth:
            raise ValueError(f"Expected input_depth={self.input_depth}, got {int(image_bczyx.shape[2])}")
        return self.network(self.depth_fusion(image_bczyx))["ink"]


def load_whitelisted_25d_reader(
    model_id_or_path: str | Path,
    *,
    cache_dir: str | Path | None = None,
    device: str | torch.device = "cpu",
) -> tuple[Local3DStem2DUNet, dict[str, Any]]:
    """Load whitelisted MIT Reader-v4 / Reader-v3 / Argus-v3 checkpoint or local .pth weights."""
    raw = str(model_id_or_path).strip()
    if raw in EXCLUDED_25D_MODELS:
        raise ValueError(f"Excluded non-MIT or dominated 2.5D model rejected: {raw!r}")

    if raw in WHITELISTED_READER_MODELS:
        spec = WHITELISTED_READER_MODELS[raw]
        cdir = _assert_safe_output_path(
            cache_dir if cache_dir is not None else (Path(tempfile.gettempdir()) / "vesuvius_p3_reader_weights")
        )
        cdir.mkdir(parents=True, exist_ok=True)
        local_ckpt = cdir / f"{spec['model_id']}.pth"
        if not local_ckpt.is_file() or local_ckpt.stat().st_size == 0:
            req = urllib.request.Request(spec["url"], headers={"User-Agent": "recto-stos/0.1"})
            with urllib.request.urlopen(req, timeout=240.0) as resp:
                data = resp.read()
            local_ckpt.write_bytes(data)
    else:
        local_ckpt = Path(model_id_or_path)

    payload = torch.load(str(local_ckpt), map_location="cpu", weights_only=False)
    state: Mapping[str, Any] | None = None
    if isinstance(payload, Mapping):
        for key in ("ema_model", "model", "state_dict", "model_state_dict"):
            cand = payload.get(key)
            if isinstance(cand, Mapping) and len(cand) > 0:
                state = cand
                break
        if state is None and all(isinstance(v, torch.Tensor) for v in payload.values()):
            state = payload
    if state is None:
        raise ValueError(f"Unsupported 2.5D reader checkpoint structure: {local_ckpt}")

    def _parse_stride_entry(val: Any) -> int:
        if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
            if not val:
                raise ValueError("Empty stride entry in reader model_config")
            return int(val[0])
        return int(val)

    cleaned = {(str(k)[7:] if str(k).startswith("module.") else str(k)): v for k, v in state.items()}
    cfg = payload.get("config", {}) if isinstance(payload, Mapping) else {}
    mcfg = cfg.get("model_config", cfg.get("model", {})) if isinstance(cfg, Mapping) else {}
    patch_sz = cfg.get("patch_size", mcfg.get("crop_size", [17, 384, 384])) if isinstance(cfg, Mapping) else [17, 384, 384]
    stem_ch = int(mcfg.get("stem_channels", 16)) if isinstance(mcfg, Mapping) else 16
    depth = int(patch_sz[0]) if isinstance(patch_sz, Sequence) and len(patch_sz) == 3 else 17
    feats = tuple(int(v) for v in mcfg.get("features_per_stage", (32, 64, 128, 256, 320, 320)))
    n_blks = tuple(int(v) for v in mcfg.get("n_blocks_per_stage", (1, 3, 4, 6, 6, 6)))
    strides = tuple(_parse_stride_entry(v) for v in mcfg.get("strides", (1, 2, 2, 2, 2, 2)))

    model = Local3DStem2DUNet(
        input_depth=depth,
        stem_channels=stem_ch,
        features_per_stage=feats,
        n_blocks_per_stage=n_blks,
        strides=strides,
    )
    model.load_state_dict(cleaned, strict=True)
    model.to(device)
    model.eval()
    return model, {"source": str(local_ckpt), "input_depth": depth, "stem_channels": stem_ch}


def compute_crop_slab_norm_stats(
    charts: Sequence[Any],
    *,
    windows_17: Sequence[tuple[int, int]] = DEFAULT_SLAB32_17WINDOWS,
) -> tuple[float, float, float, float] | None:
    """Compute crop-local (p_lo, p_hi, median, scale) across all valid tangent-chart 17-slice windows."""
    samples: list[np.ndarray] = []
    for ch in charts:
        if not np.any(ch.valid_hw):
            continue
        for s0, s1 in windows_17:
            if 0 <= int(s0) < int(s1) <= ch.slab32_f32.shape[0]:
                samples.append(ch.slab32_f32[int(s0) : int(s1), ch.valid_hw].ravel())
    if not samples:
        return None
    vals = np.concatenate(samples)
    if vals.size == 0 or not np.any(vals != 0.0):
        return None
    p_lo_arr, p_hi_arr = np.percentile(vals, [0.5, 99.9])
    p_lo, p_hi = float(p_lo_arr), float(p_hi_arr)
    if p_hi <= p_lo + 1e-6:
        p_lo, p_hi = float(vals.min()), float(vals.max())
    clipped = np.clip(vals, p_lo, p_hi)
    med = float(np.median(clipped))
    mad = float(np.median(np.abs(clipped - med)))
    std = float(np.std(clipped))
    scale = 1.4826 * mad
    if scale < max(1e-5, 0.1 * std):
        scale = max(std, 1e-4)
    return (float(p_lo), float(p_hi), med, float(scale))


def robust_mad_normalize_slab(
    slab_dhw: np.ndarray,
    valid_hw: np.ndarray | None = None,
    *,
    crop_stats: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    """Apply [p1, p99] clip + 1.4826*MAD normalization per [17, H, W] window matching Reader-v4/v3."""
    patch = np.asarray(slab_dhw, dtype=np.float32)
    if crop_stats is not None:
        p_lo, p_hi, med, scale = crop_stats
        clipped = np.clip(patch, p_lo, p_hi)
        normed = (clipped - med) / max(scale, 1e-6)
        if valid_hw is not None:
            normed = np.where(valid_hw[None, :, :], normed, 0.0)
        return normed.astype(np.float32)

    if valid_hw is not None and np.any(valid_hw):
        vals = patch[:, valid_hw]
    else:
        vals = patch.ravel()
    if vals.size == 0 or not np.any(vals != 0.0):
        return np.zeros_like(patch, dtype=np.float32)
    p_lo_a, p_hi_a = np.percentile(vals, [0.5, 99.9])
    p_lo_f, p_hi_f = float(p_lo_a), float(p_hi_a)
    if p_hi_f <= p_lo_f + 1e-6:
        clipped = patch
    else:
        clipped = np.clip(patch, p_lo_f, p_hi_f)
    c_vals = clipped[:, valid_hw] if (valid_hw is not None and np.any(valid_hw)) else clipped.ravel()
    med = float(np.median(c_vals))
    mad = float(np.median(np.abs(c_vals - med)))
    std = float(np.std(c_vals))
    scale = 1.4826 * mad
    if scale < max(1e-5, 0.1 * std):
        scale = max(std, 1e-4)
    normed = (clipped - med) / scale
    if valid_hw is not None:
        normed = np.where(valid_hw[None, :, :], normed, 0.0)
    return normed.astype(np.float32)


def parse_depth_offsets(depth_offsets: Sequence[float] | str | None) -> tuple[float, ...]:
    """Parse normal depth-jitter offsets (e.g. (-2.0, 0.0, 2.0) or '-2,0,2'); defaults to (0.0,)."""
    if depth_offsets is None:
        return (0.0,)
    if isinstance(depth_offsets, str):
        toks = [t.strip() for t in depth_offsets.split(",") if t.strip()]
        if not toks:
            return (0.0,)
        vals = tuple(float(t) for t in toks)
    else:
        vals = tuple(float(v) for v in depth_offsets)
        if not vals:
            return (0.0,)
    for v in vals:
        if not math.isfinite(v):
            raise ValueError(f"Non-finite depth offset: {v!r}")
    return vals


def normalize_reader_weights(
    reader_models: Sequence[Any],
    reader_weights: Sequence[float] | str | None = None,
) -> tuple[float, ...]:
    """Validate and normalize per-reader ensemble weights to sum to 1.0 (equal weights when None/empty)."""
    n_models = len(reader_models)
    if n_models == 0:
        return ()
    if reader_weights is None:
        return tuple([1.0 / float(n_models)] * n_models)
    if isinstance(reader_weights, str):
        toks = [t.strip() for t in reader_weights.split(",") if t.strip()]
        if not toks:
            return tuple([1.0 / float(n_models)] * n_models)
        raw = [float(t) for t in toks]
    else:
        raw = [float(v) for v in reader_weights]
        if not raw:
            return tuple([1.0 / float(n_models)] * n_models)
    if len(raw) != n_models:
        raise ValueError(
            f"reader_weights length ({len(raw)}) must match active reader_models count ({n_models})"
        )
    for w in raw:
        if not math.isfinite(w) or w < 0.0:
            raise ValueError(f"reader_weights entries must be finite and >= 0, got {raw!r}")
    tot = float(sum(raw))
    if tot <= 0.0:
        raise ValueError(f"reader_weights sum must be > 0, got {raw!r}")
    return tuple(float(w) / tot for w in raw)


def _compute_reader_pad_shape(
    h: int,
    w: int,
    reader_models: Sequence[nn.Module | Callable[[torch.Tensor], torch.Tensor]],
) -> tuple[int, int, int, int]:
    """Return (pad_h, pad_w, h_pad, w_pad) preserving exact InstanceNorm2d spatial dimensions."""
    max_div = 1
    for rm in reader_models:
        div = int(getattr(rm, "total_stride", 32)) if isinstance(rm, nn.Module) else 1
        max_div = max(max_div, div)
    pad_h = ((h + max_div - 1) // max_div) * max_div - h
    pad_w = ((w + max_div - 1) // max_div) * max_div - w
    min_hw = max(2 * max_div, 64) if max_div >= 8 else max(max_div, 8)
    if h + pad_h < min_hw:
        pad_h = min_hw - h
    if w + pad_w < min_hw:
        pad_w = min_hw - w
    return pad_h, pad_w, h + pad_h, w + pad_w


def predict_25d_reader_logits_on_slab32(
    slab32_f32: np.ndarray,
    valid_hw: np.ndarray,
    reader_models: Sequence[nn.Module | Callable[[torch.Tensor], torch.Tensor]],
    *,
    windows_17: Sequence[tuple[int, int]] = DEFAULT_SLAB32_17WINDOWS,
    crop_stats: tuple[float, float, float, float] | None = None,
    reader_weights: Sequence[float] | str | None = None,
    tta_flips: bool = False,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Evaluate one or more 17-slice 2.5D Reader models across depth windows of a [D>=17, H, W] tangent slab."""
    if slab32_f32.ndim != 3 or slab32_f32.shape[0] < 17:
        raise ValueError(f"Expected slab32_f32 [D>=17, H, W], got {slab32_f32.shape}")
    raw_slab = np.asarray(slab32_f32, dtype=np.float32)
    _, h, w = raw_slab.shape
    if not reader_models or not np.any(valid_hw):
        return np.full((h, w), -8.0, dtype=np.float32)

    dev = torch.device(device)
    use_bf16 = dev.type == "cuda"
    r_weights = normalize_reader_weights(reader_models, reader_weights)
    pad_h, pad_w, _, _ = _compute_reader_pad_shape(h, w, reader_models)

    valid_windows: list[tuple[int, int]] = []
    for s0, s1 in windows_17:
        if 0 <= int(s0) < int(s1) <= raw_slab.shape[0]:
            valid_windows.append((int(s0), int(s1)))
    if not valid_windows:
        mid = raw_slab.shape[0] // 2
        valid_windows = [(max(0, mid - 8), min(raw_slab.shape[0], max(0, mid - 8) + 17))]

    acc_logits = np.zeros((h, w), dtype=np.float64)
    w_sum = 0.0
    with torch.no_grad():
        for rm, rm_w in zip(reader_models, r_weights):
            if float(rm_w) <= 0.0:
                continue
            if isinstance(rm, nn.Module):
                rm.eval()
            expected_d = int(getattr(rm, "input_depth", 17))
            batch_slices: list[np.ndarray] = []
            for s0, s1 in valid_windows:
                win_raw = raw_slab[s0:s1]
                if win_raw.shape[0] != expected_d:
                    if raw_slab.shape[0] >= expected_d:
                        c0 = max(0, (s0 + s1) // 2 - expected_d // 2)
                        c0 = min(c0, raw_slab.shape[0] - expected_d)
                        win_raw = raw_slab[c0 : c0 + expected_d]
                    else:
                        continue
                win = robust_mad_normalize_slab(win_raw, valid_hw, crop_stats=crop_stats)
                if pad_h > 0 or pad_w > 0:
                    mode = "reflect" if (h > 1 and w > 1 and pad_h < h and pad_w < w) else "edge"
                    win = np.pad(win, ((0, 0), (0, pad_h), (0, pad_w)), mode=mode)
                batch_slices.append(win)
            if not batch_slices:
                continue
            inp = torch.from_numpy(np.stack(batch_slices, axis=0)[:, None]).to(dev, dtype=torch.float32)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = rm(inp)
                if isinstance(out, Mapping):
                    out = out["ink"]
                pred = out[:, 0, :h, :w].float()
                if tta_flips:
                    out_fh = rm(torch.flip(inp, dims=(-1,)))
                    if isinstance(out_fh, Mapping):
                        out_fh = out_fh["ink"]
                    pred_fh = torch.flip(out_fh[:, 0], dims=(-1,))[:, :h, :w].float()
                    pred = 0.5 * (pred + pred_fh)
            out_np = pred.detach().cpu().numpy().astype(np.float64)
            acc_logits += float(rm_w) * out_np.mean(axis=0)
            w_sum += float(rm_w)

    if w_sum <= 0.0:
        return np.full((h, w), -8.0, dtype=np.float32)
    mean_logits = acc_logits / w_sum
    return np.where(valid_hw, np.clip(mean_logits, -30.0, 30.0), -8.0).astype(np.float32)


def score_foliation_leaves_batched_25d(
    leaves: Sequence[tuple[int, int, int, int, int, np.ndarray, np.ndarray, np.ndarray | None]],
    *,
    ct_sample_src: torch.Tensor | np.ndarray,
    n_phi_dev: Sequence[torch.Tensor | np.ndarray],
    reader_models: Sequence[nn.Module | Callable[[torch.Tensor], torch.Tensor]],
    crop_stats: tuple[float, float, float, float],
    use_tta: bool,
    dev: torch.device,
    l_leaves: np.ndarray,
    m_leaves: np.ndarray | None = None,
    w_leaves: np.ndarray | None = None,
    depth_offsets: Sequence[float] | str | None = (0.0,),
    reader_weights: Sequence[float] | str | None = None,
    leaf_batch_size: int = 32,
    allow_bf16: bool = True,
) -> int:
    """GPU-batched foliation leaf scorer preserving 100% InstanceNorm2d padded-shape & reflect-pad parity.

    Groups active foliation leaves by exact (h_pad, w_pad) bucket (typically 2-4 buckets per 256^3 crop),
    samples normals & tangent slabs on GPU, applies crop_stats MAD normalization + exact per-leaf reflect/edge
    padding on GPU, evaluates depth_offsets (e.g. (-2, 0, +2)) and horizontal-flip TTA in batched bf16 forward
    passes of up to `leaf_batch_size`, and writes results into `l_leaves` (plus optional `m_leaves`, `w_leaves`).
    """
    if not leaves or not reader_models:
        return 0

    offsets = parse_depth_offsets(depth_offsets)
    r_weights = normalize_reader_weights(reader_models, reader_weights)
    active_readers = [(rm, float(rw)) for rm, rw in zip(reader_models, r_weights) if float(rw) > 0.0]
    if not active_readers:
        return 0
    w_total = sum(rw for _, rw in active_readers)
    active_readers = [(rm, rw / w_total) for rm, rw in active_readers]

    for rm, _ in active_readers:
        if isinstance(rm, nn.Module):
            rm.eval()

    max_expected_d = max(int(getattr(rm, "input_depth", 17)) for rm, _ in active_readers)
    half_d = max_expected_d // 2
    min_off = min(offsets)
    rel_offs = [float(o) - float(min_off) for o in offsets]
    is_int_spaced = all(abs(r - round(r)) <= 1e-5 for r in rel_offs)
    if is_int_spaced:
        int_shifts = [int(round(r)) for r in rel_offs]
        max_shift = max(int_shifts)
        taus_1d = (float(min_off) + np.arange(-half_d, -half_d + max_expected_d + max_shift, dtype=np.float32)).astype(
            np.float32
        )
    else:
        int_shifts = []
        taus_1d = np.concatenate(
            [
                float(o) + np.arange(-half_d, -half_d + max_expected_d, dtype=np.float32)
                for o in offsets
            ]
        ).astype(np.float32)
    d_slab = int(taus_1d.shape[0])

    def _window_starts(rm_d: int) -> list[int]:
        c_pad = max(0, (max_expected_d - int(rm_d)) // 2)
        if is_int_spaced:
            return [int(sh) + c_pad for sh in int_shifts]
        return [o_i * max_expected_d + c_pad for o_i in range(len(offsets))]

    buckets: dict[tuple[int, int], list[tuple[int, int, int, int, int, np.ndarray, np.ndarray, np.ndarray | None, int, int]]] = {}
    for k_i, vf0, vf1, uf0, uf1, pts_hw3, valid_hw, w_full in leaves:
        hf, wf = int(vf1 - vf0), int(uf1 - uf0)
        pad_h, pad_w, h_pad, w_pad = _compute_reader_pad_shape(hf, wf, reader_models)
        buckets.setdefault((h_pad, w_pad), []).append(
            (int(k_i), int(vf0), int(vf1), int(uf0), int(uf1), pts_hw3, valid_hw, w_full, pad_h, pad_w)
        )

    use_cuda = dev.type == "cuda"
    use_bf16 = use_cuda and bool(allow_bf16)
    eff_batch = max(1, int(leaf_batch_size))
    p_lo, p_hi, med, scale = (float(v) for v in crop_stats)
    inv_scale = 1.0 / max(scale, 1e-6)

    ct_t: torch.Tensor | None = None
    n_phi_3_t: torch.Tensor | None = None
    taus_t: torch.Tensor | None = None
    if use_cuda:
        if isinstance(ct_sample_src, torch.Tensor):
            ct_t = ct_sample_src.to(device=dev, dtype=torch.float32)
            if ct_t.ndim == 3:
                ct_t = ct_t[None, None]
        else:
            ct_t = torch.from_numpy(np.ascontiguousarray(ct_sample_src, dtype=np.float32))[None, None].to(dev)
        n_parts: list[torch.Tensor] = []
        for comp in n_phi_dev:
            if isinstance(comp, torch.Tensor):
                ct_c = comp.to(device=dev, dtype=torch.float32)
                if ct_c.ndim == 3:
                    ct_c = ct_c[None, None]
                n_parts.append(ct_c)
            else:
                n_parts.append(torch.from_numpy(np.ascontiguousarray(comp, dtype=np.float32))[None, None].to(dev))
        n_phi_3_t = torch.cat(n_parts, dim=1)
        taus_t = torch.from_numpy(taus_1d).to(dev, dtype=torch.float32)

    n_scored = 0
    with torch.no_grad():
        for (h_pad, w_pad), b_items in buckets.items():
            n_b = len(b_items)
            if use_cuda:
                assert ct_t is not None and n_phi_3_t is not None and taus_t is not None
                dd, hh, ww = int(ct_t.shape[2]), int(ct_t.shape[3]), int(ct_t.shape[4])
                pts_cat = np.concatenate([it[5].reshape(-1, 3) for it in b_items], axis=0).astype(np.float32, copy=False)
                val_cat = np.concatenate([it[6].reshape(-1) for it in b_items], axis=0)
                m_pts = int(pts_cat.shape[0])
                pts_all_t = torch.from_numpy(pts_cat).to(dev, dtype=torch.float32)
                val_all_t = torch.from_numpy(val_cat).to(dev, dtype=torch.bool)

                # 1. Sample 3-channel Poisson normal field for all points in the bucket in 1 grid_sample call.
                n_all_t = torch.empty((m_pts, 3), device=dev, dtype=torch.float32)
                n_pt_chunk = 1_048_576
                for p0 in range(0, m_pts, n_pt_chunk):
                    p1 = min(m_pts, p0 + n_pt_chunk)
                    sub_p = pts_all_t[p0:p1]
                    nx_n = (2.0 * sub_p[:, 2] / max(ww - 1, 1)) - 1.0 if ww > 1 else torch.zeros_like(sub_p[:, 2])
                    ny_n = (2.0 * sub_p[:, 1] / max(hh - 1, 1)) - 1.0 if hh > 1 else torch.zeros_like(sub_p[:, 1])
                    nz_n = (2.0 * sub_p[:, 0] / max(dd - 1, 1)) - 1.0 if dd > 1 else torch.zeros_like(sub_p[:, 0])
                    grid_n = torch.stack([nx_n, ny_n, nz_n], dim=-1).view(1, 1, 1, p1 - p0, 3)
                    n_sub = F.grid_sample(
                        n_phi_3_t,
                        grid_n,
                        mode="bilinear",
                        padding_mode="border",
                        align_corners=True,
                    )[0, :, 0, 0, :].transpose(0, 1)
                    n_all_t[p0:p1] = n_sub / torch.clamp(torch.linalg.norm(n_sub, dim=-1, keepdim=True), min=1e-6)

                # 2. Sample D_slab tangent CT slices + apply crop_stats MAD normalization & valid mask on GPU.
                slab_flat_t = torch.empty((m_pts, d_slab), device=dev, dtype=torch.float32)
                ct_pt_chunk = max(16384, min(262144, (4_194_304 // max(d_slab, 1))))
                for p0 in range(0, m_pts, ct_pt_chunk):
                    p1 = min(m_pts, p0 + ct_pt_chunk)
                    q_pts = pts_all_t[p0:p1, None, :] + taus_t[None, :, None] * n_all_t[p0:p1, None, :]
                    qf = q_pts.reshape(-1, 3)
                    nx_c = (2.0 * qf[:, 2] / max(ww - 1, 1)) - 1.0 if ww > 1 else torch.zeros_like(qf[:, 2])
                    ny_c = (2.0 * qf[:, 1] / max(hh - 1, 1)) - 1.0 if hh > 1 else torch.zeros_like(qf[:, 1])
                    nz_c = (2.0 * qf[:, 0] / max(dd - 1, 1)) - 1.0 if dd > 1 else torch.zeros_like(qf[:, 0])
                    grid_c = torch.stack([nx_c, ny_c, nz_c], dim=-1).view(1, 1, 1, qf.shape[0], 3)
                    sampled_c = F.grid_sample(
                        ct_t,
                        grid_c,
                        mode="bilinear",
                        padding_mode="zeros",
                        align_corners=True,
                    ).view(p1 - p0, d_slab)
                    normed_c = (torch.clamp(sampled_c, min=p_lo, max=p_hi) - med) * inv_scale
                    normed_c = torch.where(val_all_t[p0:p1, None], normed_c, torch.zeros_like(normed_c))
                    slab_flat_t[p0:p1] = normed_c

                # 3. Reshape each leaf to [1, D_slab, hf, wf] and apply exact per-leaf reflect/replicate pad.
                bucket_slabs_t = torch.empty((n_b, d_slab, h_pad, w_pad), device=dev, dtype=torch.float32)
                cursor = 0
                for b_i, (_, vf0, vf1, uf0, uf1, _, _, _, pad_h, pad_w) in enumerate(b_items):
                    hf, wf = vf1 - vf0, uf1 - uf0
                    n_pix = hf * wf
                    leaf_dhw = slab_flat_t[cursor : cursor + n_pix].transpose(0, 1).contiguous().view(1, d_slab, hf, wf)
                    cursor += n_pix
                    if pad_h > 0 or pad_w > 0:
                        pmode = "reflect" if (hf > 1 and wf > 1 and pad_h < hf and pad_w < wf) else "replicate"
                        leaf_dhw = F.pad(leaf_dhw, (0, pad_w, 0, pad_h), mode=pmode)
                    bucket_slabs_t[b_i] = leaf_dhw[0]
                del pts_all_t, val_all_t, n_all_t, slab_flat_t
            else:
                padded_list: list[np.ndarray] = []
                taus_col = taus_1d[:, None, None]
                for _, vf0, vf1, uf0, uf1, pts_hw3, valid_hw, _, pad_h, pad_w in b_items:
                    hf, wf = vf1 - vf0, uf1 - uf0
                    n_hw3 = np.stack(
                        [
                            _sample_vol3d_trilinear(
                                n_phi_dev[ci],
                                pts_hw3[..., 0],
                                pts_hw3[..., 1],
                                pts_hw3[..., 2],
                                nearest_border=True,
                                device=dev,
                            )
                            for ci in range(3)
                        ],
                        axis=-1,
                    ).astype(np.float32)
                    n_hw3 /= np.maximum(np.linalg.norm(n_hw3, axis=-1, keepdims=True), 1e-6)
                    q_z = pts_hw3[None, ..., 0] + taus_col * n_hw3[None, ..., 0]
                    q_y = pts_hw3[None, ..., 1] + taus_col * n_hw3[None, ..., 1]
                    q_x = pts_hw3[None, ..., 2] + taus_col * n_hw3[None, ..., 2]
                    slab_d = _sample_vol3d_trilinear(
                        ct_sample_src,
                        q_z,
                        q_y,
                        q_x,
                        cval=0.0,
                        nearest_border=False,
                        device=dev,
                    )
                    slab_d = np.where(valid_hw[None], slab_d, 0.0).astype(np.float32)
                    norm_d = robust_mad_normalize_slab(slab_d, valid_hw, crop_stats=crop_stats)
                    if pad_h > 0 or pad_w > 0:
                        mode = "reflect" if (hf > 1 and wf > 1 and pad_h < hf and pad_w < wf) else "edge"
                        norm_d = np.pad(norm_d, ((0, 0), (0, pad_h), (0, pad_w)), mode=mode)
                    padded_list.append(norm_d)
                bucket_slabs_t = torch.from_numpy(np.stack(padded_list, axis=0)).to(dev, dtype=torch.float32)

            # 4. Batched 2.5D reader inference across depth_offsets + TTA + weighted reader heads.
            acc_bucket_t = torch.zeros((n_b, h_pad, w_pad), device=dev, dtype=torch.float32)
            for rm, rm_w in active_readers:
                rm_d = int(getattr(rm, "input_depth", 17))
                starts = _window_starts(rm_d)
                n_win = len(starts)
                wins_t = torch.stack([bucket_slabs_t[:, s0 : s0 + rm_d] for s0 in starts], dim=1).reshape(
                    n_b * n_win, 1, rm_d, h_pad, w_pad
                )
                total_w = int(wins_t.shape[0])
                pred_wins_t = torch.empty((total_w, h_pad, w_pad), device=dev, dtype=torch.float32)
                step_b = max(1, eff_batch // 2) if use_tta else eff_batch
                for b0 in range(0, total_w, step_b):
                    b1 = min(total_w, b0 + step_b)
                    inp_c = wins_t[b0:b1]
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        if use_tta:
                            cat_c = torch.cat([inp_c, torch.flip(inp_c, dims=(-1,))], dim=0)
                            out_c = rm(cat_c)
                            if isinstance(out_c, Mapping):
                                out_c = out_c["ink"]
                            nb_c = b1 - b0
                            p_orig = out_c[:nb_c, 0].float()
                            p_flip = torch.flip(out_c[nb_c:, 0], dims=(-1,)).float()
                            pred_wins_t[b0:b1] = 0.5 * (p_orig + p_flip)
                        else:
                            out_c = rm(inp_c)
                            if isinstance(out_c, Mapping):
                                out_c = out_c["ink"]
                            pred_wins_t[b0:b1] = out_c[:, 0].float()
                acc_bucket_t += float(rm_w) * pred_wins_t.view(n_b, n_win, h_pad, w_pad).mean(dim=1)
                del wins_t, pred_wins_t

            acc_np = torch.clamp(acc_bucket_t, -30.0, 30.0).detach().cpu().numpy().astype(np.float32)
            del bucket_slabs_t, acc_bucket_t
            for b_i, (k_i, vf0, vf1, uf0, uf1, _, valid_hw, w_full, _, _) in enumerate(b_items):
                hf, wf = vf1 - vf0, uf1 - uf0
                l_leaves[k_i, vf0:vf1, uf0:uf1] = np.where(valid_hw, acc_np[b_i, :hf, :wf], -8.0)
                if m_leaves is not None:
                    m_leaves[k_i, vf0:vf1, uf0:uf1] = np.where(valid_hw, 1.0, 0.0)
                if w_leaves is not None and w_full is not None:
                    w_leaves[k_i, vf0:vf1, uf0:uf1] = np.where(valid_hw, w_full, 0.0)
                n_scored += 1

    return n_scored


# ---------------------------------------------------------------------------
# 4. Crop-Local Structure-Tensor Sheet Extraction & 1.5-vx Directional NMS
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CropSheetField:
    """Crop-local recto normal field, recto score, and 1.5-vx directional normal-NMS peaks."""

    ct_norm_dhw: np.ndarray
    valid_dhw: np.ndarray
    u_circ_dhw3: np.ndarray
    v_axial_dhw3: np.ndarray
    d_normal_dhw3: np.ndarray
    dI_dn_dhw: np.ndarray
    recto_score_dhw: np.ndarray
    nms_mask_dhw: np.ndarray
    nms_score_dhw: np.ndarray
    subvoxel_tau_dhw: np.ndarray


def _dominant_eigenvector_3x3_sym(
    j_zz: np.ndarray,
    j_yy: np.ndarray,
    j_xx: np.ndarray,
    j_zy: np.ndarray,
    j_zx: np.ndarray,
    j_yx: np.ndarray,
) -> np.ndarray:
    """Compute dominant unit eigenvector of a batch of 3x3 symmetric structure tensors."""
    shape = j_zz.shape
    n = j_zz.size
    mats = np.empty((n, 3, 3), dtype=np.float32)
    mats[:, 0, 0] = j_zz.ravel()
    mats[:, 1, 1] = j_yy.ravel()
    mats[:, 2, 2] = j_xx.ravel()
    mats[:, 0, 1] = mats[:, 1, 0] = j_zy.ravel()
    mats[:, 0, 2] = mats[:, 2, 0] = j_zx.ravel()
    mats[:, 1, 2] = mats[:, 2, 1] = j_yx.ravel()
    _, vecs = np.linalg.eigh(mats)
    dom = vecs[:, :, 2].reshape(*shape, 3)
    return dom.astype(np.float32)


def directional_normal_nms_3d(
    recto_score_dhw: np.ndarray,
    d_normal_dhw3: np.ndarray,
    *,
    radius_vox: float = DEFAULT_NORMAL_NMS_RADIUS_VOX,
    min_score: float = 0.025,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """1D directional Non-Maximum Suppression along inward recto normal d_normal within |tau| <= radius_vox."""
    score = np.asarray(recto_score_dhw, dtype=np.float32)
    nrm = np.asarray(d_normal_dhw3, dtype=np.float32)
    d, h, w = score.shape
    cand = score >= float(min_score)
    if not np.any(cand):
        return (
            np.zeros_like(cand, dtype=bool),
            np.zeros_like(score, dtype=np.float32),
            np.zeros_like(score, dtype=np.float32),
        )

    cz, cy, cx = np.nonzero(cand)
    s0 = score[cz, cy, cx]
    nz = nrm[cz, cy, cx, 0]
    ny = nrm[cz, cy, cx, 1]
    nx = nrm[cz, cy, cx, 2]

    rad = max(float(radius_vox), 0.5)
    taus = np.array([-rad, -0.66 * rad, -0.33 * rad, 0.33 * rad, 0.66 * rad, rad], dtype=np.float32)
    keep = np.ones(cz.size, dtype=bool)
    sampled_by_tau: list[np.ndarray] = []

    for tau in taus:
        qz = cz.astype(np.float32) + tau * nz
        qy = cy.astype(np.float32) + tau * ny
        qx = cx.astype(np.float32) + tau * nx
        coords = np.vstack([qz, qy, qx])
        st = ndimage.map_coordinates(score, coords, order=1, mode="nearest")
        sampled_by_tau.append(st)
        if tau < 0.0:
            keep &= s0 >= st
        else:
            keep &= s0 > (st - 1e-7)

    # Sub-voxel parabolic peak offset using (-0.66*rad, 0, +0.66*rad).
    sm = sampled_by_tau[1]
    sp = sampled_by_tau[4]
    step_h = 0.66 * rad
    denom = sm - 2.0 * s0 + sp
    sub_tau = np.where(
        np.abs(denom) > 1e-6,
        np.clip(0.5 * (sm - sp) / np.where(np.abs(denom) > 1e-6, denom, 1.0), -0.5, 0.5) * step_h,
        0.0,
    )

    nms_mask = np.zeros((d, h, w), dtype=bool)
    nms_score = np.zeros((d, h, w), dtype=np.float32)
    subvoxel_tau = np.zeros((d, h, w), dtype=np.float32)
    kz, ky, kx = cz[keep], cy[keep], cx[keep]
    nms_mask[kz, ky, kx] = True
    nms_score[kz, ky, kx] = s0[keep]
    subvoxel_tau[kz, ky, kx] = sub_tau[keep].astype(np.float32)
    return nms_mask, nms_score, subvoxel_tau


def extract_crop_local_sheet_field(
    ct_u8_dhw: np.ndarray,
    *,
    crop_origin_zyx: tuple[int, int, int],
    voxel_um: float,
    umbilicus: UmbilicusCurve,
    surface_m7_prob_dhw: np.ndarray | None = None,
    cdf_lut_256: np.ndarray | None = None,
    sigma_grad_vox: float = 0.9,
    sigma_tensor_vox: float = 1.6,
    structure_stride: int | None = None,
    normal_nms_radius_vox: float = DEFAULT_NORMAL_NMS_RADIUS_VOX,
    min_recto_score: float = 0.025,
) -> CropSheetField:
    """Extract crop-local inward recto normals, recto boundary score, and 1.5-vx normal-NMS ridges."""
    ct_u8 = np.asarray(ct_u8_dhw, dtype=np.uint8)
    if ct_u8.ndim != 3:
        raise ValueError(f"Expected 3D ct_u8_dhw, got {ct_u8.shape}")
    validate_bridge_crop_shape(ct_u8.shape, voxel_um)
    d, h, w = ct_u8.shape

    raw_t = torch.from_numpy(ct_u8)
    valid_t = tile_validity_u8(raw_t, min(MASK_TILE, d, h, w))
    if cdf_lut_256 is not None:
        ct_norm = match_ct_cdf(raw_t, cdf_lut_256, valid_t).numpy().astype(np.float32)
    else:
        ct_norm = np.where(valid_t.numpy(), ct_u8.astype(np.float32) / 255.0, 0.0).astype(np.float32)
    valid_np = valid_t.numpy()

    if surface_m7_prob_dhw is not None:
        m7 = np.clip(np.asarray(surface_m7_prob_dhw, dtype=np.float32), 0.0, 1.0)
        if m7.shape != ct_u8.shape:
            raise ValueError(f"surface_m7_prob_dhw shape {m7.shape} != crop shape {ct_u8.shape}")
        orient_src = 0.5 * ct_norm + 0.5 * m7
    else:
        m7 = None
        orient_src = ct_norm

    gz = ndimage.gaussian_filter(orient_src, sigma=sigma_grad_vox, order=(1, 0, 0), mode="nearest")
    gy = ndimage.gaussian_filter(orient_src, sigma=sigma_grad_vox, order=(0, 1, 0), mode="nearest")
    gx = ndimage.gaussian_filter(orient_src, sigma=sigma_grad_vox, order=(0, 0, 1), mode="nearest")

    j_zz = ndimage.gaussian_filter(gz * gz, sigma=sigma_tensor_vox, mode="nearest")
    j_yy = ndimage.gaussian_filter(gy * gy, sigma=sigma_tensor_vox, mode="nearest")
    j_xx = ndimage.gaussian_filter(gx * gx, sigma=sigma_tensor_vox, mode="nearest")
    j_zy = ndimage.gaussian_filter(gz * gy, sigma=sigma_tensor_vox, mode="nearest")
    j_zx = ndimage.gaussian_filter(gz * gx, sigma=sigma_tensor_vox, mode="nearest")
    j_yx = ndimage.gaussian_filter(gy * gx, sigma=sigma_tensor_vox, mode="nearest")

    st = (2 if max(d, h, w) > 96 else 1) if structure_stride is None else max(1, int(structure_stride))
    if st == 1:
        n_raw = _dominant_eigenvector_3x3_sym(j_zz, j_yy, j_xx, j_zy, j_zx, j_yx)
    else:
        n_coarse = _dominant_eigenvector_3x3_sym(
            j_zz[::st, ::st, ::st],
            j_yy[::st, ::st, ::st],
            j_xx[::st, ::st, ::st],
            j_zy[::st, ::st, ::st],
            j_zx[::st, ::st, ::st],
            j_yx[::st, ::st, ::st],
        )
        # Align coarse signs locally toward crop-center inward direction before trilinear upsampling.
        oz, oy, ox = (int(v) for v in crop_origin_zyx)
        zc = oz + np.arange(0, d, st, dtype=np.float32)
        yc = oy + np.arange(0, h, st, dtype=np.float32)
        xc = ox + np.arange(0, w, st, dtype=np.float32)
        zz_c, yy_c, xx_c = np.meshgrid(zc, yc, xc, indexing="ij")
        pts_c = np.stack([zz_c, yy_c, xx_c], axis=-1)
        _, _, n_aligned_c = umbilicus.orient_recto_normals_and_frame(pts_c, n_coarse)
        n_t = torch.from_numpy(n_aligned_c.transpose(3, 0, 1, 2)[None])
        n_up = F.interpolate(n_t, size=(d, h, w), mode="trilinear", align_corners=True)[0]
        n_raw = n_up.permute(1, 2, 3, 0).numpy()

    oz, oy, ox = (int(v) for v in crop_origin_zyx)
    zz, yy, xx = np.meshgrid(
        oz + np.arange(d, dtype=np.float32),
        oy + np.arange(h, dtype=np.float32),
        ox + np.arange(w, dtype=np.float32),
        indexing="ij",
    )
    pts_dhw3 = np.stack([zz, yy, xx], axis=-1)
    u_circ, v_axial, d_normal = umbilicus.orient_recto_normals_and_frame(pts_dhw3, n_raw)

    ct_gz = ndimage.gaussian_filter(ct_norm, sigma=sigma_grad_vox, order=(1, 0, 0), mode="nearest")
    ct_gy = ndimage.gaussian_filter(ct_norm, sigma=sigma_grad_vox, order=(0, 1, 0), mode="nearest")
    ct_gx = ndimage.gaussian_filter(ct_norm, sigma=sigma_grad_vox, order=(0, 0, 1), mode="nearest")
    dI_dn = (ct_gz * d_normal[..., 0] + ct_gy * d_normal[..., 1] + ct_gx * d_normal[..., 2]).astype(np.float32)

    if m7 is not None:
        # Smooth binary surface_m7_nnunet masks slightly so normal-NMS peaks cleanly at sheet centers.
        m7_smooth = ndimage.gaussian_filter(m7, sigma=0.9, mode="nearest")
        recto_score = (m7_smooth * valid_np.astype(np.float32)).astype(np.float32)
    else:
        # Moving along +d_normal (inward toward umbilicus):
        # - Verso face (air -> papyrus) has dI_dn > 0 -> rejected (0.0).
        # - Recto face (papyrus -> inner inter-wrap gap/cleft) has -dI_dn > 0 while papyrus intensity is present.
        ct_smooth = ndimage.gaussian_filter(ct_norm, sigma=0.7, mode="nearest")
        valid_vals = ct_smooth[valid_np]
        bg_floor = float(np.percentile(valid_vals, 25)) if valid_vals.size > 0 else 0.05
        papyrus_gate = np.clip((ct_smooth - bg_floor) / max(0.15, 1e-4), 0.0, 1.0)
        recto_score = (np.maximum(-dI_dn, 0.0) * papyrus_gate * valid_np.astype(np.float32)).astype(np.float32)

    nms_mask, nms_score, sub_tau = directional_normal_nms_3d(
        recto_score,
        d_normal,
        radius_vox=normal_nms_radius_vox,
        min_score=min_recto_score,
    )
    return CropSheetField(
        ct_norm_dhw=ct_norm,
        valid_dhw=valid_np,
        u_circ_dhw3=u_circ,
        v_axial_dhw3=v_axial,
        d_normal_dhw3=d_normal,
        dI_dn_dhw=dI_dn,
        recto_score_dhw=recto_score,
        nms_mask_dhw=nms_mask,
        nms_score_dhw=nms_score,
        subvoxel_tau_dhw=sub_tau,
    )


# ---------------------------------------------------------------------------
# 5. Single-Sheet Local Tangent Chart Partitioning, 32-Slice Resampling &
#    1.5-vx Normal-NMS Zero-Bleed 3D Splatting
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LocalTangentChart:
    """Single-wrap local 2D tangent chart (v_axial, u_circ) extracted inside one <= 2.5 mm crop."""

    chart_id: int
    origin_local_zyx: np.ndarray
    u_axis_zyx: np.ndarray
    v_axis_zyx: np.ndarray
    d_axis_zyx: np.ndarray
    valid_hw: np.ndarray
    points_local_hw3: np.ndarray
    normals_local_hw3: np.ndarray
    slab32_f32: np.ndarray


def _group_nms_points_into_single_sheet_layers(
    v_idx: np.ndarray,
    u_idx: np.ndarray,
    w_depth: np.ndarray,
    scores: np.ndarray,
    *,
    max_step_depth_vox: float = 1.75,
    min_pixels: int = 12,
) -> list[np.ndarray]:
    """Partition NMS recto voxels into disjoint single-sheet 2D layers without merging adjacent wraps."""
    n_pts = v_idx.size
    if n_pts == 0:
        return []

    # First deduplicate multiple points landing in the same (v, u) cell if within 1.5 vx, keeping highest score;
    # points in the same (v, u) separated by > 1.5 vx belong to distinct wraps and stay separate nodes.
    order = np.argsort(-scores, kind="mergesort")
    cell_buckets: dict[tuple[int, int], list[int]] = {}
    kept_nodes: list[int] = []
    for idx in order:
        key = (int(v_idx[idx]), int(u_idx[idx]))
        existing = cell_buckets.get(key)
        if existing is None:
            cell_buckets[key] = [int(idx)]
            kept_nodes.append(int(idx))
        else:
            w_cur = float(w_depth[idx])
            if all(abs(w_cur - float(w_depth[e])) > DEFAULT_NORMAL_NMS_RADIUS_VOX for e in existing):
                existing.append(int(idx))
                kept_nodes.append(int(idx))

    node_arr = np.asarray(kept_nodes, dtype=np.int64)
    m = node_arr.size
    node_pos_in_list: dict[int, int] = {int(orig_i): k for k, orig_i in enumerate(node_arr)}

    visited = np.zeros(m, dtype=bool)
    components: list[np.ndarray] = []
    for start_k in range(m):
        if visited[start_k]:
            continue
        visited[start_k] = True
        queue = [start_k]
        comp_orig: list[int] = []
        used_cells: set[tuple[int, int]] = set()
        head = 0
        while head < len(queue):
            cur_k = queue[head]
            head += 1
            orig_i = int(node_arr[cur_k])
            cv, cu = int(v_idx[orig_i]), int(u_idx[orig_i])
            if (cv, cu) in used_cells:
                continue
            used_cells.add((cv, cu))
            comp_orig.append(orig_i)
            cw = float(w_depth[orig_i])
            for dv in (-1, 0, 1):
                for du in (-1, 0, 1):
                    if dv == 0 and du == 0:
                        continue
                    nb_list = cell_buckets.get((cv + dv, cu + du))
                    if not nb_list:
                        continue
                    best_nb = None
                    best_dw = max_step_depth_vox + 1.0
                    for nb_orig in nb_list:
                        nb_k = node_pos_in_list[nb_orig]
                        if visited[nb_k]:
                            continue
                        dw = abs(float(w_depth[nb_orig]) - cw)
                        if dw <= max_step_depth_vox and dw < best_dw:
                            best_dw = dw
                            best_nb = nb_k
                    if best_nb is not None:
                        visited[best_nb] = True
                        queue.append(best_nb)
        if len(comp_orig) >= int(min_pixels):
            components.append(np.asarray(comp_orig, dtype=np.int64))
    return components


def build_crop_tangent_charts_32(
    sheet_field: CropSheetField,
    *,
    slab_depth: int = DEFAULT_SLAB32_DEPTH,
    slab_step_vox: float = 1.0,
    min_chart_pixels: int = 12,
    isolate_single_sheet_slab: bool = True,
) -> list[LocalTangentChart]:
    """Extract per-wrap 2D tangent charts and resample 32-slice CDF-matched single-sheet slabs."""
    if int(slab_depth) < 17:
        raise ValueError(f"slab_depth must be >= 17, got {slab_depth}")
    pz, py, px = np.nonzero(sheet_field.nms_mask_dhw)
    if pz.size < int(min_chart_pixels):
        return []

    sub_tau = sheet_field.subvoxel_tau_dhw[pz, py, px]
    n_pts = sheet_field.d_normal_dhw3[pz, py, px]
    u_pts = sheet_field.u_circ_dhw3[pz, py, px]
    v_pts = sheet_field.v_axial_dhw3[pz, py, px]
    scores = sheet_field.nms_score_dhw[pz, py, px]

    pts_exact = np.stack([pz, py, px], axis=-1).astype(np.float32) + sub_tau[:, None] * n_pts

    # Split points into up to 4 azimuthal sectors by their inward recto normal XY/ZYX direction
    # so curved wraps inside a tight-radius inner crop never fold back on a single tangent plane.
    mean_v = v_pts.mean(axis=0)
    mean_v /= max(float(np.linalg.norm(mean_v)), 1e-8)
    ref_a = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    if abs(float(np.dot(mean_v, ref_a))) > 0.9:
        ref_a = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    e1 = ref_a - float(np.dot(ref_a, mean_v)) * mean_v
    e1 /= max(float(np.linalg.norm(e1)), 1e-8)
    e2 = np.cross(mean_v, e1)
    angles = np.arctan2(n_pts @ e2, n_pts @ e1)
    ang_span = float(angles.max() - angles.min()) if angles.size > 1 else 0.0
    if ang_span > 1.2:
        sector_ids = np.floor((angles + math.pi) / (0.5 * math.pi)).astype(np.int32) % 4
    else:
        sector_ids = np.zeros(pz.size, dtype=np.int32)

    charts: list[LocalTangentChart] = []
    center_offset = 0.5 * float(slab_depth - 1)
    taus = ((np.arange(slab_depth, dtype=np.float32) - center_offset) * float(slab_step_vox))[:, None, None]

    for sec in np.unique(sector_ids):
        sec_idx = np.flatnonzero(sector_ids == sec)
        if sec_idx.size < int(min_chart_pixels):
            continue
        p_sec = pts_exact[sec_idx]
        n_sec = n_pts[sec_idx]
        u_sec = u_pts[sec_idx]
        v_sec = v_pts[sec_idx]
        s_sec = scores[sec_idx]

        origin = p_sec.mean(axis=0)
        d_ax = n_sec.mean(axis=0)
        d_ax /= max(float(np.linalg.norm(d_ax)), 1e-8)
        v_ax = v_sec.mean(axis=0) - float(np.dot(v_sec.mean(axis=0), d_ax)) * d_ax
        if float(np.linalg.norm(v_ax)) <= 1e-6:
            v_ax = u_sec.mean(axis=0)
        v_ax /= max(float(np.linalg.norm(v_ax)), 1e-8)
        u_ax = np.cross(v_ax, d_ax)
        u_ax /= max(float(np.linalg.norm(u_ax)), 1e-8)

        rel = p_sec - origin[None, :]
        u_coord = rel @ u_ax
        v_coord = rel @ v_ax
        w_coord = rel @ d_ax

        u_min = math.floor(float(u_coord.min()))
        v_min = math.floor(float(v_coord.min()))
        u_bin = np.rint(u_coord - u_min).astype(np.int32)
        v_bin = np.rint(v_coord - v_min).astype(np.int32)

        layers = _group_nms_points_into_single_sheet_layers(
            v_bin,
            u_bin,
            w_coord,
            s_sec,
            max_step_depth_vox=1.75,
            min_pixels=min_chart_pixels,
        )

        for comp in layers:
            vb = v_bin[comp]
            ub = u_bin[comp]
            wb = w_coord[comp]
            nb = n_sec[comp]

            v0, v1 = int(vb.min()), int(vb.max()) + 1
            u0, u1 = int(ub.min()), int(ub.max()) + 1
            hc, wc = v1 - v0, u1 - u0
            if hc < 2 or wc < 2:
                continue

            raw_mask = np.zeros((hc, wc), dtype=np.float32)
            raw_w = np.zeros((hc, wc), dtype=np.float32)
            raw_n = np.zeros((hc, wc, 3), dtype=np.float32)
            lv = vb - v0
            lu = ub - u0
            raw_mask[lv, lu] = 1.0
            raw_w[lv, lu] = wb
            raw_n[lv, lu] = nb

            # Fill 1-voxel discretization pinholes inside the detected sheet patch without growing outward > 1 px.
            closed_valid = ndimage.binary_closing(raw_mask > 0.5, structure=np.ones((3, 3), dtype=bool))
            closed_valid |= raw_mask > 0.5
            smooth_den = ndimage.gaussian_filter(raw_mask, sigma=1.0, mode="constant", cval=0.0)
            valid_hw = closed_valid & (smooth_den > 0.08)
            if int(valid_hw.sum()) < int(min_chart_pixels):
                continue

            w_interp = ndimage.gaussian_filter(raw_w, sigma=1.0, mode="constant", cval=0.0) / np.maximum(
                smooth_den, 1e-6
            )
            n_interp = np.stack(
                [
                    ndimage.gaussian_filter(raw_n[..., c], sigma=1.0, mode="constant", cval=0.0)
                    / np.maximum(smooth_den, 1e-6)
                    for c in range(3)
                ],
                axis=-1,
            )
            n_len = np.linalg.norm(n_interp, axis=-1, keepdims=True)
            n_unit = np.where(n_len > 1e-6, n_interp / np.maximum(n_len, 1e-6), d_ax[None, None, :])

            vg, ug = np.meshgrid(
                (v_min + v0) + np.arange(hc, dtype=np.float32),
                (u_min + u0) + np.arange(wc, dtype=np.float32),
                indexing="ij",
            )
            pts_hw3 = (
                origin[None, None, :]
                + ug[..., None] * u_ax[None, None, :]
                + vg[..., None] * v_ax[None, None, :]
                + w_interp[..., None] * d_ax[None, None, :]
            ).astype(np.float32)

            sz_q = pts_hw3[None, ..., 0] + taus * n_unit[None, ..., 0]
            sy_q = pts_hw3[None, ..., 1] + taus * n_unit[None, ..., 1]
            sx_q = pts_hw3[None, ..., 2] + taus * n_unit[None, ..., 2]
            q_coords = np.stack([sz_q, sy_q, sx_q], axis=0).reshape(3, -1)

            slab = ndimage.map_coordinates(
                sheet_field.ct_norm_dhw,
                q_coords,
                order=1,
                mode="constant",
                cval=0.0,
            ).reshape(slab_depth, hc, wc)

            if isolate_single_sheet_slab:
                # Sample dI_dn along the same normal ray to detect inter-wrap cleft crossings
                # and mask out neighboring wraps beyond |tau| > 1.5 vx.
                dIdn_slab = ndimage.map_coordinates(
                    sheet_field.dI_dn_dhw,
                    q_coords,
                    order=1,
                    mode="constant",
                    cval=0.0,
                ).reshape(slab_depth, hc, wc)
                c_idx = int(round(center_offset))
                # Forward (+d_normal, inward air gap): once dI_dn > +0.025 (entering next inner wrap's verso),
                # clamp subsequent slices to the cleft minimum intensity.
                cleft_val_fwd = slab[min(c_idx + 1, slab_depth - 1)].copy()
                hit_next_wrap = np.zeros((hc, wc), dtype=bool)
                for k in range(c_idx + 2, slab_depth):
                    entering_verso = dIdn_slab[k] > 0.02
                    cleft_val_fwd = np.where(~hit_next_wrap & ~entering_verso, np.minimum(cleft_val_fwd, slab[k]), cleft_val_fwd)
                    hit_next_wrap |= entering_verso
                    slab[k] = np.where(hit_next_wrap, cleft_val_fwd, slab[k])

                # Backward (-d_normal, across current sheet interior -> outer air -> outer wrap):
                # first let ray cross current sheet's verso (dI_dn > 0), then once it hits an outer wrap's
                # falling recto (-dI_dn > 0.02 at tau <= -3), clamp deeper outer slices to outer cleft minimum.
                passed_own_verso = np.zeros((hc, wc), dtype=bool)
                hit_outer_wrap = np.zeros((hc, wc), dtype=bool)
                cleft_val_bwd = slab[max(c_idx - 2, 0)].copy()
                for k in range(c_idx - 2, -1, -1):
                    passed_own_verso |= dIdn_slab[k] > 0.02
                    if (c_idx - k) * slab_step_vox >= 2.5:
                        entering_outer_recto = passed_own_verso & (dIdn_slab[k] < -0.02)
                        cleft_val_bwd = np.where(
                            passed_own_verso & ~hit_outer_wrap & ~entering_outer_recto,
                            np.minimum(cleft_val_bwd, slab[k]),
                            cleft_val_bwd,
                        )
                        hit_outer_wrap |= entering_outer_recto
                        slab[k] = np.where(hit_outer_wrap, cleft_val_bwd, slab[k])

            slab = np.where(valid_hw[None, :, :], slab, 0.0).astype(np.float32)
            charts.append(
                LocalTangentChart(
                    chart_id=len(charts),
                    origin_local_zyx=origin.astype(np.float32),
                    u_axis_zyx=u_ax.astype(np.float32),
                    v_axis_zyx=v_ax.astype(np.float32),
                    d_axis_zyx=d_ax.astype(np.float32),
                    valid_hw=valid_hw,
                    points_local_hw3=pts_hw3,
                    normals_local_hw3=n_unit.astype(np.float32),
                    slab32_f32=slab,
                )
            )
    return charts


def splat_charts_to_3d_with_normal_nms(
    charts: Sequence[LocalTangentChart],
    chart_logits_2d: Sequence[np.ndarray],
    crop_shape_zyx: tuple[int, int, int],
    *,
    dI_dn_dhw: np.ndarray | None = None,
    normal_radius_vox: float = DEFAULT_NORMAL_NMS_RADIUS_VOX,
    normal_sigma_vox: float = 0.60,
    background_logit: float = -8.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Splat 2.5D chart logits into 3D strictly within |tau| <= 1.5 vx with Voronoi ownership & verso veto."""
    d, h, w = (int(v) for v in crop_shape_zyx)
    if not charts:
        return (
            np.full((d, h, w), float(background_logit), dtype=np.float32),
            np.zeros((d, h, w), dtype=np.float32),
        )

    best_dist_sq = np.full((d, h, w), np.inf, dtype=np.float32)
    owner_logit = np.full((d, h, w), float(background_logit), dtype=np.float32)
    owner_gate = np.zeros((d, h, w), dtype=np.float32)

    rad = float(normal_radius_vox)
    sig = max(float(normal_sigma_vox), 0.15)
    n_steps = max(3, int(math.ceil(rad / 0.35)) * 2 + 1)
    taus = np.linspace(-rad, rad, n_steps, dtype=np.float32)

    for chart, logits_hw in zip(charts, chart_logits_2d):
        vhw = chart.valid_hw
        if not np.any(vhw):
            continue
        pts = chart.points_local_hw3[vhw]  # (M, 3)
        nrms = chart.normals_local_hw3[vhw]  # (M, 3)
        lvals = np.asarray(logits_hw, dtype=np.float32)[vhw]  # (M,)

        for tau in taus:
            w_tau = float(math.exp(-0.5 * (float(tau) / sig) ** 2))
            q = pts + tau * nrms
            # Splat onto the 8 surrounding grid vertices with trilinear proximity check |tau_eff| <= rad.
            q0 = np.floor(q).astype(np.int32)
            for dz in (0, 1):
                qz = q0[:, 0] + dz
                in_z = (qz >= 0) & (qz < d)
                if not np.any(in_z):
                    continue
                for dy in (0, 1):
                    qy = q0[:, 1] + dy
                    in_zy = in_z & (qy >= 0) & (qy < h)
                    if not np.any(in_zy):
                        continue
                    for dx in (0, 1):
                        qx = q0[:, 2] + dx
                        in_box = in_zy & (qx >= 0) & (qx < w)
                        if not np.any(in_box):
                            continue
                        idx = np.flatnonzero(in_box)
                        gz_i = qz[idx]
                        gy_i = qy[idx]
                        gx_i = qx[idx]
                        p_src = pts[idx]
                        n_src = nrms[idx]
                        diff_z = gz_i.astype(np.float32) - p_src[:, 0]
                        diff_y = gy_i.astype(np.float32) - p_src[:, 1]
                        diff_x = gx_i.astype(np.float32) - p_src[:, 2]
                        tau_proj = diff_z * n_src[:, 0] + diff_y * n_src[:, 1] + diff_x * n_src[:, 2]
                        tang_sq = np.maximum(
                            diff_z * diff_z + diff_y * diff_y + diff_x * diff_x - tau_proj * tau_proj,
                            0.0,
                        )
                        within_band = (np.abs(tau_proj) <= rad + 1e-5) & (tang_sq <= 0.85)
                        if dI_dn_dhw is not None:
                            # Veto voxels that have crossed an inter-wrap cleft onto an adjacent wrap's verso face.
                            verso_flank = (tau_proj > 0.65) & (dI_dn_dhw[gz_i, gy_i, gx_i] > 0.025)
                            within_band &= ~verso_flank
                            outer_verso = (tau_proj < -0.95) & (dI_dn_dhw[gz_i, gy_i, gx_i] > 0.025)
                            within_band &= ~outer_verso
                        if not np.any(within_band):
                            continue

                        gz_v = gz_i[within_band]
                        gy_v = gy_i[within_band]
                        gx_v = gx_i[within_band]
                        tau_v = tau_proj[within_band]
                        dist_sq_v = tau_v * tau_v + tang_sq[within_band]
                        log_v = lvals[idx[within_band]]
                        abs_tau = np.abs(tau_v)
                        flat_half = 0.55 * rad
                        taper_span = max(rad - flat_half, 1e-4)
                        taper_phase = np.clip((abs_tau - flat_half) / taper_span, 0.0, 1.0)
                        gate_v = (0.5 * (1.0 + np.cos(np.pi * taper_phase))).astype(np.float32)

                        # Keep closest recto surface point per voxel (Voronoi normal-NMS sheet ownership).
                        ord_d = np.argsort(dist_sq_v, kind="mergesort")
                        gz_s, gy_s, gx_s = gz_v[ord_d], gy_v[ord_d], gx_v[ord_d]
                        dsq_s = dist_sq_v[ord_d]
                        log_s = log_v[ord_d]
                        gate_s = gate_v[ord_d]
                        lin = gz_s * (h * w) + gy_s * w + gx_s
                        _, first_pos = np.unique(lin, return_index=True)
                        gz_u, gy_u, gx_u = gz_s[first_pos], gy_s[first_pos], gx_s[first_pos]
                        dsq_u, log_u, gate_u = dsq_s[first_pos], log_s[first_pos], gate_s[first_pos]

                        better = dsq_u < best_dist_sq[gz_u, gy_u, gx_u]
                        if np.any(better):
                            bz, by, bx = gz_u[better], gy_u[better], gx_u[better]
                            best_dist_sq[bz, by, bx] = dsq_u[better]
                            owner_logit[bz, by, bx] = log_u[better]
                            owner_gate[bz, by, bx] = gate_u[better]

    return owner_logit, owner_gate


# ---------------------------------------------------------------------------
# 6. StosNet 3D Crop Evaluation & Calibrated 2.5D + 3D Logit Fusion
# ---------------------------------------------------------------------------

_NON_MIT_NAME_TOKEN = re.compile(r"(^|[-_.])nc([-_.]|$)")


def load_stos_checkpoint_or_ensemble(
    checkpoint_or_manifest: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> tuple[list[StosNet], dict[str, Any]]:
    """Load a single stos-9um .pt checkpoint or a 3-seed stos-9um ensemble .json manifest.

    Only MIT-track weights are accepted; any checkpoint whose file name carries a
    non-commercial marker token (``nc``) is refused.
    """
    path = Path(checkpoint_or_manifest)
    if _NON_MIT_NAME_TOKEN.search(path.name.lower()):
        raise ValueError(f"Refusing non-MIT checkpoint {path.name!r}: this repository is MIT-only")
    if path.suffix.lower() == ".json":
        manifest = json.loads(path.read_text(encoding="utf-8"))
        member_paths = list(manifest.get("member_checkpoints") or [])
        if not member_paths:
            for m in manifest.get("members", []):
                if not isinstance(m, Mapping):
                    continue
                cand_name = (
                    m.get("checkpoint_path")
                    or m.get("ckpt_path")
                    or m.get("filename")
                    or m.get("ckpt_filename")
                )
                if cand_name:
                    member_paths.append(str(cand_name))
        if not member_paths and isinstance(manifest.get("v1_fallback"), Mapping):
            fb_name = manifest["v1_fallback"].get("filename") or manifest["v1_fallback"].get("checkpoint_path")
            if fb_name:
                member_paths.append(str(fb_name))
        if not member_paths:
            raise ValueError(f"No member checkpoints listed in ensemble manifest: {path}")
        models: list[StosNet] = []
        meta0: dict[str, Any] = {}
        for mp in member_paths:
            resolved = Path(mp) if Path(mp).is_absolute() else (path.parent / mp)
            mdl, meta = load_frozen_3d_ink_checkpoint(resolved, device=device)
            models.append(mdl)
            if not meta0:
                meta0 = dict(meta)
        if "upsample_factor" in manifest and manifest["upsample_factor"] is not None:
            meta0["upsample_factor"] = int(manifest["upsample_factor"])
        meta0["ensemble_size"] = len(models)
        meta0["license_track"] = "MIT"
        return models, meta0

    mdl, meta = load_frozen_3d_ink_checkpoint(path, device=device)
    meta = dict(meta)
    meta["ensemble_size"] = 1
    meta["license_track"] = "MIT"
    return [mdl], meta


def predict_stos3d_crop_logits(
    stos_models: Sequence[StosNet],
    ct_u8_dhw: np.ndarray,
    *,
    voxel_um: float,
    upsample_factor: int = 1,
    cdf_lut_256: np.ndarray | None = None,
    base_pitch_um: float = BASE_STOS_PITCH_UM,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Evaluate one or more StosNet models on a single <= 2.5 mm 3D crop and return dense 3D logits."""
    if not stos_models:
        raise ValueError("stos_models must be non-empty")
    ct_u8 = np.asarray(ct_u8_dhw, dtype=np.uint8)
    validate_bridge_crop_shape(ct_u8.shape, voxel_um)
    d, h, w = ct_u8.shape
    dev = torch.device(device)

    acc = np.zeros((d, h, w), dtype=np.float64)
    spacing_scalar = float(
        compute_spacing_factor(voxel_um, upsample_factor=float(upsample_factor), base_pitch_um=base_pitch_um)
    )

    with torch.no_grad():
        for mdl in stos_models:
            mdl = mdl.to(dev)
            mdl.eval()
            view_side = int(mdl.config.view_side)
            native_side = view_side // int(upsample_factor)
            # Pad crop if smaller than native_side, while verifying native_side <= 2.5 mm when crop == native_side.
            pad_d = max(0, native_side - d)
            pad_h = max(0, native_side - h)
            pad_w = max(0, native_side - w)
            if pad_d > 0 or pad_h > 0 or pad_w > 0:
                cube = np.pad(ct_u8, ((0, pad_d), (0, pad_h), (0, pad_w)), mode="constant", constant_values=0)
            else:
                cube = ct_u8

            if cube.shape == (native_side, native_side, native_side):
                raw_t = torch.from_numpy(cube[None]).to(dev)
                val_t = tile_validity_u8(raw_t[0], min(MASK_TILE, native_side))[None]
                if not bool(val_t.any()):
                    acc += -8.0
                    continue
                ct_t = (
                    match_ct_cdf(raw_t, cdf_lut_256, val_t)
                    if cdf_lut_256 is not None
                    else torch.where(val_t, raw_t.float() / 255.0, 0.0)
                )
                if upsample_factor > 1:
                    ct_in = F.interpolate(
                        ct_t[:, None], size=(view_side, view_side, view_side), mode="trilinear", align_corners=True
                    )[:, 0]
                    val_in = (
                        F.interpolate(val_t[:, None].float(), size=(view_side, view_side, view_side), mode="nearest")[
                            :, 0
                        ]
                        > 0.5
                    )
                else:
                    ct_in, val_in = ct_t, val_t
                field = mdl(ct_in, val_in, spacing_V=spacing_scalar).float()
                logits_full = _dense_window_logits(mdl, field, native_side)[0].cpu().numpy()
                acc += logits_full[:d, :h, :w].astype(np.float64)
            else:
                # Tile strictly within the <= 2.5 mm crop if model view_side < crop dimension.
                sz = tile_starts(0, d, native_side, max(1, native_side // 2))
                sy = tile_starts(0, h, native_side, max(1, native_side // 2))
                sx = tile_starts(0, w, native_side, max(1, native_side // 2))
                win = gaussian_window_3d(native_side, native_side, output_stride=1)
                tot = np.zeros((d, h, w), dtype=np.float64)
                wgt = np.zeros((d, h, w), dtype=np.float64)
                for oz in sz:
                    for oy in sy:
                        for ox in sx:
                            sub = cube[oz : oz + native_side, oy : oy + native_side, ox : ox + native_side]
                            raw_t = torch.from_numpy(sub[None]).to(dev)
                            val_t = tile_validity_u8(raw_t[0], min(MASK_TILE, native_side))[None]
                            if not bool(val_t.any()):
                                continue
                            ct_t = (
                                match_ct_cdf(raw_t, cdf_lut_256, val_t)
                                if cdf_lut_256 is not None
                                else torch.where(val_t, raw_t.float() / 255.0, 0.0)
                            )
                            if upsample_factor > 1:
                                ct_in = F.interpolate(
                                    ct_t[:, None],
                                    size=(view_side, view_side, view_side),
                                    mode="trilinear",
                                    align_corners=True,
                                )[:, 0]
                                val_in = (
                                    F.interpolate(
                                        val_t[:, None].float(),
                                        size=(view_side, view_side, view_side),
                                        mode="nearest",
                                    )[:, 0]
                                    > 0.5
                                )
                            else:
                                ct_in, val_in = ct_t, val_t
                            field = mdl(ct_in, val_in, spacing_V=spacing_scalar).float()
                            lg = _dense_window_logits(mdl, field, native_side)[0].cpu().numpy()
                            ez, ey, ex = min(d, oz + native_side), min(h, oy + native_side), min(w, ox + native_side)
                            lz, ly, lx = ez - oz, ey - oy, ex - ox
                            tot[oz:ez, oy:ey, ox:ex] += win[:lz, :ly, :lx] * lg[:lz, :ly, :lx]
                            wgt[oz:ez, oy:ey, ox:ex] += win[:lz, :ly, :lx]
                acc += np.where(wgt > 0, tot / np.maximum(wgt, 1e-8), -8.0)

    return (acc / float(len(stos_models))).astype(np.float32)


def fuse_25d_and_stos3d_logits(
    *,
    reader_logit_dhw: np.ndarray | None,
    recto_gate_dhw: np.ndarray,
    stos_logit_dhw: np.ndarray | None,
    weight_25d: float = 0.65,
    weight_3d: float = 0.35,
    logit_temperature: float = 1.0,
    off_recto_floor_logit: float = -8.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Calibrated logit fusion of 1.5-vx normal-NMS 2.5D Reader logits with 3D stos-9um logits."""
    gate = np.clip(np.asarray(recto_gate_dhw, dtype=np.float32), 0.0, 1.0)
    temp = max(float(logit_temperature), 1e-3)
    in_band = gate > 1e-4

    if reader_logit_dhw is not None and stos_logit_dhw is not None:
        w_sum = max(float(weight_25d) + float(weight_3d), 1e-6)
        w25 = float(weight_25d) / w_sum
        w3d = float(weight_3d) / w_sum
        blended = (w25 * np.asarray(reader_logit_dhw, dtype=np.float32) + w3d * np.asarray(stos_logit_dhw, dtype=np.float32)) / temp
    elif reader_logit_dhw is not None:
        blended = np.asarray(reader_logit_dhw, dtype=np.float32) / temp
    elif stos_logit_dhw is not None:
        blended = np.asarray(stos_logit_dhw, dtype=np.float32) / temp
    else:
        raise ValueError("At least one of reader_logit_dhw or stos_logit_dhw must be provided")

    # Convert recto band probability gate into normal-NMS off-recto suppression so prob outside |tau| <= 1.5 vx -> 0.
    probs_in_band = 1.0 / (1.0 + np.exp(-np.clip(blended, -30.0, 30.0)))
    gated_prob = np.where(in_band, probs_in_band * gate, 0.0).astype(np.float32)
    eps = 1e-6
    p_clip = np.clip(gated_prob, eps, 1.0 - eps)
    fused_logit = np.where(
        in_band,
        np.log(p_clip / (1.0 - p_clip)),
        float(off_recto_floor_logit),
    ).astype(np.float32)
    return fused_logit, gated_prob


@dataclass(frozen=True)
class CropBridgeResult:
    """Complete output of CropRecto25DBridge on a single <= 2.5 mm 3D crop."""

    prob_dhw: np.ndarray
    logit_dhw: np.ndarray
    recto_gate_dhw: np.ndarray
    num_charts: int
    nms_voxel_count: int
    crop_extents_um: tuple[float, float, float]


def solve_poisson_foliation_3d(
    normals_zyx_dhw3: np.ndarray,
    *,
    grid_stride: float = 4.0,
) -> np.ndarray:
    """Solve min_phi ||grad(phi) - n||^2 with Neumann BCs via exact 3D DCT-II."""
    nz = np.asarray(normals_zyx_dhw3[..., 0], dtype=np.float64)
    ny = np.asarray(normals_zyx_dhw3[..., 1], dtype=np.float64)
    nx = np.asarray(normals_zyx_dhw3[..., 2], dtype=np.float64)
    d, h, w = nz.shape

    rhs = np.zeros((d, h, w), dtype=np.float64)
    if d > 1:
        rhs[:-1, :, :] -= nz[:-1, :, :]
        rhs[1:, :, :] += nz[:-1, :, :]
    if h > 1:
        rhs[:, :-1, :] -= ny[:, :-1, :]
        rhs[:, 1:, :] += ny[:, :-1, :]
    if w > 1:
        rhs[:, :, :-1] -= nx[:, :, :-1]
        rhs[:, :, 1:] += nx[:, :, :-1]
    rhs *= float(grid_stride)

    rhs_hat = fft.dctn(rhs, type=2, norm="ortho")
    kz = np.arange(d, dtype=np.float64)[:, None, None]
    ky = np.arange(h, dtype=np.float64)[None, :, None]
    kx = np.arange(w, dtype=np.float64)[None, None, :]
    eig = (
        (2.0 - 2.0 * np.cos(np.pi * kz / max(d, 1)))
        + (2.0 - 2.0 * np.cos(np.pi * ky / max(h, 1)))
        + (2.0 - 2.0 * np.cos(np.pi * kx / max(w, 1)))
    )
    eig[0, 0, 0] = 1.0
    phi_hat = rhs_hat / eig
    phi_hat[0, 0, 0] = 0.0
    return fft.idctn(phi_hat, type=2, norm="ortho").astype(np.float32)


def _gaussian_kernel1d_torch(
    sigma: float,
    order: int = 0,
    truncate: float = 4.0,
    *,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, int]:
    """Build 1D Gaussian (or 1st-derivative) conv1d kernel matching scipy.ndimage.gaussian_filter."""
    sig = float(sigma)
    rad = int(float(truncate) * sig + 0.5)
    x = np.arange(-rad, rad + 1, dtype=np.float64)
    phi = np.exp(-0.5 * (x / sig) ** 2)
    phi /= phi.sum()
    if order == 0:
        kern = phi
    elif order == 1:
        kern = (x / (sig * sig)) * phi
    else:
        raise ValueError(f"Unsupported Gaussian derivative order: {order}")
    return torch.from_numpy(kern.astype(np.float32)).to(device=device, dtype=dtype), rad


def _gaussian_filter3d_torch(
    vol_ncdhw: torch.Tensor,
    sigma: float,
    *,
    order: tuple[int, int, int] = (0, 0, 0),
    stride: tuple[int, int, int] = (1, 1, 1),
    truncate: float = 4.0,
) -> torch.Tensor:
    """Separable 1D conv3d Gaussian filter matching scipy.ndimage.gaussian_filter(mode='nearest')."""
    ch = int(vol_ncdhw.shape[1])
    out = vol_ncdhw
    dev = out.device
    dt = out.dtype
    for axis, (ord_i, st_i) in enumerate(zip(order, stride)):
        k, r = _gaussian_kernel1d_torch(sigma, order=int(ord_i), truncate=truncate, device=dev, dtype=dt)
        if axis == 0:
            out = F.pad(out, (0, 0, 0, 0, r, r), mode="replicate")
            w_k = k.view(1, 1, -1, 1, 1).expand(ch, 1, -1, 1, 1)
            out = F.conv3d(out, w_k, stride=(int(st_i), 1, 1), groups=ch)
        elif axis == 1:
            out = F.pad(out, (0, 0, r, r, 0, 0), mode="replicate")
            w_k = k.view(1, 1, 1, -1, 1).expand(ch, 1, 1, -1, 1)
            out = F.conv3d(out, w_k, stride=(1, int(st_i), 1), groups=ch)
        else:
            out = F.pad(out, (r, r, 0, 0, 0, 0), mode="replicate")
            w_k = k.view(1, 1, 1, 1, -1).expand(ch, 1, 1, 1, -1)
            out = F.conv3d(out, w_k, stride=(1, 1, int(st_i)), groups=ch)
    return out


def _sample_vol3d_trilinear_dev(
    vol_11dhw: torch.Tensor,
    gz: torch.Tensor,
    gy: torch.Tensor,
    gx: torch.Tensor,
) -> torch.Tensor:
    """In-device border-padded trilinear lookup matching map_coordinates(order=1, mode='nearest')."""
    dd, hh, ww = int(vol_11dhw.shape[2]), int(vol_11dhw.shape[3]), int(vol_11dhw.shape[4])
    nx = (2.0 * gx / max(ww - 1, 1)) - 1.0 if ww > 1 else torch.zeros_like(gx)
    ny = (2.0 * gy / max(hh - 1, 1)) - 1.0 if hh > 1 else torch.zeros_like(gy)
    nz = (2.0 * gz / max(dd - 1, 1)) - 1.0 if dd > 1 else torch.zeros_like(gz)
    grid = torch.stack([nx, ny, nz], dim=-1).unsqueeze(0)
    return F.grid_sample(vol_11dhw, grid, mode="bilinear", padding_mode="border", align_corners=True)[0, 0]


def _sample_vol3d_trilinear(
    vol_dhw: np.ndarray | torch.Tensor,
    qz: np.ndarray,
    qy: np.ndarray,
    qx: np.ndarray,
    *,
    cval: float = 0.0,
    nearest_border: bool = False,
    device: torch.device | None = None,
) -> np.ndarray:
    """Fast trilinear sampling matching scipy.ndimage.map_coordinates(order=1), accelerated via GPU grid_sample."""
    out_shape = qz.shape
    if device is not None and device.type == "cuda":
        if isinstance(vol_dhw, torch.Tensor):
            v_t = vol_dhw.to(device=device, dtype=torch.float32)
            if v_t.ndim == 3:
                v_t = v_t[None, None]
        else:
            v_t = torch.from_numpy(np.asarray(vol_dhw, dtype=np.float32))[None, None].to(device)
        dd, hh, ww = int(v_t.shape[2]), int(v_t.shape[3]), int(v_t.shape[4])
        gz = torch.from_numpy(np.asarray(qz, dtype=np.float32).ravel()).to(device)
        gy = torch.from_numpy(np.asarray(qy, dtype=np.float32).ravel()).to(device)
        gx = torch.from_numpy(np.asarray(qx, dtype=np.float32).ravel()).to(device)
        # grid_sample expects (X, Y, Z) normalized to [-1, 1] with align_corners=True.
        nx = (2.0 * gx / max(ww - 1, 1)) - 1.0 if ww > 1 else torch.zeros_like(gx)
        ny = (2.0 * gy / max(hh - 1, 1)) - 1.0 if hh > 1 else torch.zeros_like(gy)
        nz = (2.0 * gz / max(dd - 1, 1)) - 1.0 if dd > 1 else torch.zeros_like(gz)
        n_pts = int(gx.numel())
        grid = torch.stack([nx, ny, nz], dim=-1).view(1, 1, 1, n_pts, 3)
        pad_mode = "border" if nearest_border else "zeros"
        if nearest_border or abs(float(cval)) <= 1e-8:
            sampled = F.grid_sample(v_t, grid, mode="bilinear", padding_mode=pad_mode, align_corners=True)
            out = sampled.view(-1)
        else:
            shifted = v_t - float(cval)
            sampled = F.grid_sample(shifted, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
            out = sampled.view(-1) + float(cval)
        return out.cpu().numpy().reshape(out_shape).astype(np.float32)

    vol_np = vol_dhw.detach().cpu().numpy() if isinstance(vol_dhw, torch.Tensor) else np.asarray(vol_dhw, dtype=np.float32)
    coords = np.stack([qz.ravel(), qy.ravel(), qx.ravel()], axis=0)
    mode = "nearest" if nearest_border else "constant"
    return ndimage.map_coordinates(vol_np, coords, order=1, mode=mode, cval=float(cval)).reshape(out_shape).astype(np.float32)


def infer_poisson_foliation_crop_bridge_3d(
    ct_u8_dhw: np.ndarray,
    *,
    crop_origin_zyx: tuple[int, int, int],
    voxel_um: float,
    umbilicus: UmbilicusCurve,
    reader_models: Sequence[nn.Module | Callable[[torch.Tensor], torch.Tensor]],
    stos_models: Sequence[StosNet] | None = None,
    surface_m7_prob_dhw: np.ndarray | None = None,
    cdf_lut_256: np.ndarray | None = None,
    stos_upsample_factor: int = 1,
    stos_base_pitch_um: float = BASE_STOS_PITCH_UM,
    normal_nms_radius_vox: float = DEFAULT_NORMAL_NMS_RADIUS_VOX,
    foliation_step_vox: float = 4.0,
    depth_offsets: Sequence[float] | str | None = (0.0,),
    reader_weights: Sequence[float] | str | None = None,
    leaf_batch_size: int = 32,
    weight_25d: float = 0.65,
    weight_3d: float = 0.35,
    tta_flips: bool | None = None,
    device: str | torch.device = "cpu",
) -> CropBridgeResult:
    """PR #2912 <= 2.5 mm crop-local 3D Poisson foliation bridge with 1.5-vx normal-peak NMS."""
    ct_u8 = np.asarray(ct_u8_dhw, dtype=np.uint8)
    extents_um = validate_bridge_crop_shape(ct_u8.shape, voxel_um)
    d, h, w = ct_u8.shape
    dev = torch.device(device)
    use_tta = (dev.type == "cuda") if tta_flips is None else bool(tta_flips)

    raw_t = torch.from_numpy(ct_u8)
    valid_t = tile_validity_u8(raw_t, min(MASK_TILE, d, h, w))
    valid_np = valid_t.numpy()
    if cdf_lut_256 is not None:
        ct_f = match_ct_cdf(raw_t, cdf_lut_256, valid_t).numpy().astype(np.float32)
    else:
        ct_f = np.where(valid_np, ct_u8.astype(np.float32) / 255.0, 0.0).astype(np.float32)

    if not np.any(valid_np):
        empty_f = np.zeros((d, h, w), dtype=np.float32)
        empty_l = np.full((d, h, w), -8.0, dtype=np.float32)
        return CropBridgeResult(
            prob_dhw=empty_f,
            logit_dhw=empty_l,
            recto_gate_dhw=empty_f,
            num_charts=0,
            nms_voxel_count=0,
            crop_extents_um=extents_um,
        )

    # 1. Dense smooth structure tensor -> sign-locked inward normal field n(z, y, x).
    #    Uses separable F.conv3d on CUDA/CPU (bit-exact < 2e-7 vs scipy.ndimage.gaussian_filter).
    st = 4 if min(d, h, w) >= 64 else max(1, min(d, h, w) // 16)
    sig_t = 4.5 if min(d, h, w) >= 64 else 2.0
    with torch.no_grad():
        ct_dev_t = torch.from_numpy(ct_f)[None, None].to(dev)
        if surface_m7_prob_dhw is not None:
            m7_np = np.clip(np.asarray(surface_m7_prob_dhw, dtype=np.float32), 0.0, 1.0)
            m7_dev = _gaussian_filter3d_torch(torch.from_numpy(m7_np)[None, None].to(dev), 0.9)
            orient_dev = 0.60 * ct_dev_t + 0.40 * m7_dev
        else:
            orient_dev = ct_dev_t

        gz_t = _gaussian_filter3d_torch(orient_dev, 1.1, order=(1, 0, 0))
        gy_t = _gaussian_filter3d_torch(orient_dev, 1.1, order=(0, 1, 0))
        gx_t = _gaussian_filter3d_torch(orient_dev, 1.1, order=(0, 0, 1))
        j_stack = torch.cat(
            [gz_t * gz_t, gy_t * gy_t, gx_t * gx_t, gz_t * gy_t, gz_t * gx_t, gy_t * gx_t],
            dim=1,
        )
        j_smooth = _gaussian_filter3d_torch(j_stack, sig_t, stride=(st, st, st))[0].cpu().numpy()
        j_zz, j_yy, j_xx, j_zy, j_zx, j_yx = (j_smooth[i] for i in range(6))
        del orient_dev, gz_t, gy_t, gx_t, j_stack

    n_c = _dominant_eigenvector_3x3_sym(j_zz, j_yy, j_xx, j_zy, j_zx, j_yx)
    oz, oy, ox = (int(v) for v in crop_origin_zyx)
    zc = oz + np.arange(0, d, st, dtype=np.float32)
    yc = oy + np.arange(0, h, st, dtype=np.float32)
    xc = ox + np.arange(0, w, st, dtype=np.float32)
    zz_c, yy_c, xx_c = np.meshgrid(zc, yc, xc, indexing="ij")
    _, _, n_aligned_c = umbilicus.orient_recto_normals_and_frame(np.stack([zz_c, yy_c, xx_c], axis=-1), n_c)
    for ci in range(3):
        n_aligned_c[..., ci] = ndimage.gaussian_filter(n_aligned_c[..., ci], sigma=1.2, mode="nearest")
    n_aligned_c /= np.maximum(np.linalg.norm(n_aligned_c, axis=-1, keepdims=True), 1e-6)

    # 2. Exact 3D DCT-II Poisson integration: grad(phi) approximates n_aligned_c everywhere.
    phi_c = solve_poisson_foliation_3d(n_aligned_c, grid_stride=float(st))
    phi_full = (
        F.interpolate(torch.from_numpy(phi_c[None, None]), size=(d, h, w), mode="trilinear", align_corners=True)[0, 0]
        .numpy()
        .astype(np.float32)
    )
    pgz, pgy, pgx = np.gradient(phi_full)
    n_phi = np.stack([pgz, pgy, pgx], axis=-1).astype(np.float32)
    n_phi /= np.maximum(np.linalg.norm(n_phi, axis=-1, keepdims=True), 1e-6)

    # 3. Canonical radial coordinate frame (d_ax = r_hat inward, v_ax = +Z_perp, u_ax = v x d).
    center_world = np.array([[oz + 0.5 * d, oy + 0.5 * h, ox + 0.5 * w]], dtype=np.float64)
    d_ax = umbilicus.inward_radial_zyx(center_world)[0].astype(np.float32)
    d_ax /= max(float(np.linalg.norm(d_ax)), 1e-8)
    z_unit = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    v_ax = z_unit - float(np.dot(z_unit, d_ax)) * d_ax
    if float(np.linalg.norm(v_ax)) < 1e-6:
        v_ax = np.array([0.0, 1.0, 0.0], dtype=np.float32) - float(d_ax[1]) * d_ax
    v_ax /= max(float(np.linalg.norm(v_ax)), 1e-8)
    u_ax = np.cross(v_ax, d_ax)
    u_ax /= max(float(np.linalg.norm(u_ax)), 1e-8)

    center_loc = np.array([0.5 * (d - 1), 0.5 * (h - 1), 0.5 * (w - 1)], dtype=np.float32)
    corners = (
        np.array([[cz, cy, cx] for cz in (0, d - 1) for cy in (0, h - 1) for cx in (0, w - 1)], dtype=np.float32)
        - center_loc
    )
    u_lo, u_hi = int(math.floor(float((corners @ u_ax).min()))), int(math.ceil(float((corners @ u_ax).max())))
    v_lo, v_hi = int(math.floor(float((corners @ v_ax).min()))), int(math.ceil(float((corners @ v_ax).max())))
    w_lo, w_hi = int(math.floor(float((corners @ d_ax).min()))), int(math.ceil(float((corners @ d_ax).max())))

    coarse_uv = 2 if min(d, h, w) >= 64 else 1
    us_s = np.arange(u_lo, u_hi + 1, coarse_uv, dtype=np.float32)
    vs_s = np.arange(v_lo, v_hi + 1, coarse_uv, dtype=np.float32)
    ws_s = np.arange(w_lo, w_hi + 1, coarse_uv, dtype=np.float32)
    pts_vu = center_loc[None, None, :] + vs_s[:, None, None] * v_ax[None, None, :] + us_s[None, :, None] * u_ax[None, None, :]
    pts_wvu = pts_vu[None] + ws_s[:, None, None, None] * d_ax[None, None, None, :]
    in_b = (
        (pts_wvu[..., 0] >= 0)
        & (pts_wvu[..., 0] <= d - 1)
        & (pts_wvu[..., 1] >= 0)
        & (pts_wvu[..., 1] <= h - 1)
        & (pts_wvu[..., 2] >= 0)
        & (pts_wvu[..., 2] <= w - 1)
    )
    phi_wvu = _sample_vol3d_trilinear(
        phi_full,
        pts_wvu[..., 0],
        pts_wvu[..., 1],
        pts_wvu[..., 2],
        cval=0.0,
        nearest_border=False,
        device=dev,
    )
    phi_wvu = np.where(in_b, phi_wvu, np.nan)

    finite_phi = phi_wvu[np.isfinite(phi_wvu)]
    if finite_phi.size < 16:
        empty_f = np.zeros((d, h, w), dtype=np.float32)
        empty_l = np.full((d, h, w), -8.0, dtype=np.float32)
        return CropBridgeResult(
            prob_dhw=empty_f,
            logit_dhw=empty_l,
            recto_gate_dhw=empty_f,
            num_charts=0,
            nms_voxel_count=0,
            crop_extents_um=extents_um,
        )

    step_phi = max(1.0, float(foliation_step_vox))
    phi_min = float(np.percentile(finite_phi, 1.0))
    phi_max = float(np.percentile(finite_phi, 99.0))
    levels = np.arange(phi_min, phi_max + 0.5 * step_phi, step_phi, dtype=np.float32)
    k_total = len(levels)

    # Crop-local robust MAD statistics matching Reader-v4/v3 [p1, p99] normalization.
    ct_pos = ct_f[valid_np]
    p1_v, p99_v = np.percentile(ct_pos, [1.0, 99.0])
    p1_f, p99_f = float(p1_v), float(p99_v)
    if p99_f <= p1_f + 1e-6:
        p1_f, p99_f = float(ct_pos.min()), float(ct_pos.max())
    cl_all = np.clip(ct_pos, p1_f, p99_f)
    med_f = float(np.median(cl_all))
    mad_f = float(np.median(np.abs(cl_all - med_f)))
    std_f = float(np.std(cl_all))
    sc_f = 1.4826 * mad_f
    if sc_f < max(1e-5, 0.1 * std_f):
        sc_f = max(std_f, 1e-4)
    crop_stats = (p1_f, p99_f, med_f, float(sc_f))

    # Stage CT and normal volumes on GPU once when running on CUDA (ct_dev_t already allocated above).
    ct_sample_src: torch.Tensor | np.ndarray = ct_dev_t if dev.type == "cuda" else ct_f
    n_phi_dev: list[torch.Tensor | np.ndarray] = [
        (torch.from_numpy(np.ascontiguousarray(n_phi[..., ci]))[None, None].to(dev) if dev.type == "cuda" else n_phi[..., ci])
        for ci in range(3)
    ]

    us_full = np.arange(u_lo, u_hi + 1, dtype=np.float32)
    vs_full = np.arange(v_lo, v_hi + 1, dtype=np.float32)
    v_all, u_all = len(vs_full), len(us_full)

    l_leaves = np.full((k_total, v_all, u_all), -8.0, dtype=np.float32)
    p0_w = phi_wvu[:-1]
    p1_w = phi_wvu[1:]
    valid_seg = np.isfinite(p0_w) & np.isfinite(p1_w) & (p1_w > p0_w + 1e-4)
    min_coarse_pts = 80 if min(d, h, w) >= 64 else 16
    min_full_pts = 400 if min(d, h, w) >= 64 else 32
    extracted_leaves: list[tuple[int, int, int, int, int, np.ndarray, np.ndarray, np.ndarray | None]] = []

    for k_i, c_lvl in enumerate(levels):
        cross = valid_seg & (p0_w <= c_lvl) & (p1_w >= c_lvl)
        has_c = cross.any(axis=0)
        if int(has_c.sum()) < min_coarse_pts:
            continue
        k_idx = np.argmax(cross, axis=0)
        vv_g, uu_g = np.nonzero(has_c)
        kk_g = k_idx[vv_g, uu_g]
        v0_val = p0_w[kk_g, vv_g, uu_g]
        v1_val = p1_w[kk_g, vv_g, uu_g]
        frac = np.clip((c_lvl - v0_val) / np.maximum(v1_val - v0_val, 1e-6), 0.0, 1.0)
        w_cross = ws_s[kk_g] + frac * float(coarse_uv)

        vc0, vc1 = int(vv_g.min()), int(vv_g.max()) + 1
        uc0, uc1 = int(uu_g.min()), int(uu_g.max()) + 1
        hc_c, wc_c = vc1 - vc0, uc1 - uc0
        if hc_c < 4 or wc_c < 4:
            continue
        w_grid = np.zeros((hc_c, wc_c), dtype=np.float32)
        m_grid = np.zeros((hc_c, wc_c), dtype=np.float32)
        w_grid[vv_g - vc0, uu_g - uc0] = w_cross
        m_grid[vv_g - vc0, uu_g - uc0] = 1.0

        vf0 = int(vc0 * coarse_uv)
        vf1 = min(v_all, int((vc1 - 1) * coarse_uv) + 1)
        uf0 = int(uc0 * coarse_uv)
        uf1 = min(u_all, int((uc1 - 1) * coarse_uv) + 1)
        hf, wf = vf1 - vf0, uf1 - uf0
        if hf < 8 or wf < 8:
            continue
        den = ndimage.gaussian_filter(m_grid, sigma=0.8, mode="constant", cval=0.0)
        w_s = ndimage.gaussian_filter(w_grid, sigma=0.8, mode="constant", cval=0.0) / np.maximum(den, 1e-6)
        if coarse_uv > 1:
            gy_f = (np.arange(hf, dtype=np.float32) / float(coarse_uv))[:, None]
            gx_f = (np.arange(wf, dtype=np.float32) / float(coarse_uv))[None, :]
            gc_xy = np.stack([np.broadcast_to(gy_f, (hf, wf)).ravel(), np.broadcast_to(gx_f, (hf, wf)).ravel()], axis=0)
            w_full = ndimage.map_coordinates(w_s, gc_xy, order=1, mode="nearest").reshape(hf, wf)
            valid_f = ndimage.map_coordinates(m_grid, gc_xy, order=1, mode="constant", cval=0.0).reshape(hf, wf) > 0.45
        else:
            w_full = w_s
            valid_f = m_grid > 0.45

        pts_hw3 = (
            center_loc[None, None, :]
            + vs_full[vf0:vf1, None, None] * v_ax[None, None, :]
            + us_full[None, uf0:uf1, None] * u_ax[None, None, :]
            + w_full[..., None] * d_ax[None, None, :]
        ).astype(np.float32)
        in_c2d = (
            (pts_hw3[..., 0] >= 0)
            & (pts_hw3[..., 0] <= d - 1)
            & (pts_hw3[..., 1] >= 0)
            & (pts_hw3[..., 1] <= h - 1)
            & (pts_hw3[..., 2] >= 0)
            & (pts_hw3[..., 2] <= w - 1)
        )
        valid_hw = valid_f & in_c2d
        if int(valid_hw.sum()) < min_full_pts:
            continue
        extracted_leaves.append((k_i, vf0, vf1, uf0, uf1, pts_hw3, valid_hw, None))

    n_scored = score_foliation_leaves_batched_25d(
        extracted_leaves,
        ct_sample_src=ct_sample_src,
        n_phi_dev=n_phi_dev,
        reader_models=reader_models,
        crop_stats=crop_stats,
        use_tta=use_tta,
        dev=dev,
        l_leaves=l_leaves,
        depth_offsets=depth_offsets,
        reader_weights=reader_weights,
        leaf_batch_size=leaf_batch_size,
    )

    # 4. Vectorized 3D pull-back of continuous foliation logits L_3d(z, y, x).
    zz_rel, yy_rel, xx_rel = np.meshgrid(
        np.arange(d, dtype=np.float32) - center_loc[0],
        np.arange(h, dtype=np.float32) - center_loc[1],
        np.arange(w, dtype=np.float32) - center_loc[2],
        indexing="ij",
    )
    v_vox = zz_rel * v_ax[0] + yy_rel * v_ax[1] + xx_rel * v_ax[2] - float(v_lo)
    u_vox = zz_rel * u_ax[0] + yy_rel * u_ax[1] + xx_rel * u_ax[2] - float(u_lo)
    k_vox = (phi_full - float(phi_min)) / step_phi
    l_3d = _sample_vol3d_trilinear(
        l_leaves,
        k_vox,
        v_vox,
        u_vox,
        cval=-8.0,
        nearest_border=False,
        device=dev,
    )

    # 5. 1.5-vx Directional Normal-Peak NMS along n_phi suppresses cross-wrap halo bleed to near zero.
    rad = max(float(normal_nms_radius_vox), 0.5)
    ring_offsets = (-5.5 * rad, -4.0 * rad, -2.8 * rad, -2.0 * rad, 2.0 * rad, 2.8 * rad, 4.0 * rad, 5.5 * rad)
    air_cut = float(np.percentile(ct_pos, 15.0))

    if dev.type == "cuda":
        with torch.no_grad():
            l_3d_t = torch.from_numpy(l_3d)[None, None].to(dev)
            n_phi_t = torch.from_numpy(n_phi).to(dev)
            zz0_t, yy0_t, xx0_t = torch.meshgrid(
                torch.arange(d, device=dev, dtype=torch.float32),
                torch.arange(h, device=dev, dtype=torch.float32),
                torch.arange(w, device=dev, dtype=torch.float32),
                indexing="ij",
            )
            near_max_t = l_3d_t[0, 0].clone()
            for tau in (-rad, rad):
                val_n_t = _sample_vol3d_trilinear_dev(
                    l_3d_t,
                    zz0_t + tau * n_phi_t[..., 0],
                    yy0_t + tau * n_phi_t[..., 1],
                    xx0_t + tau * n_phi_t[..., 2],
                )
                torch.maximum(near_max_t, val_n_t, out=near_max_t)

            ring_max_t = torch.full((d, h, w), -20.0, device=dev, dtype=torch.float32)
            for tau in ring_offsets:
                val_r_t = _sample_vol3d_trilinear_dev(
                    l_3d_t,
                    zz0_t + tau * n_phi_t[..., 0],
                    yy0_t + tau * n_phi_t[..., 1],
                    xx0_t + tau * n_phi_t[..., 2],
                )
                torch.maximum(ring_max_t, val_r_t, out=ring_max_t)

            gate_peak_t = torch.sigmoid(torch.clamp((near_max_t - ring_max_t) * 8.0, -20.0, 20.0))
            ct_sm_t = _gaussian_filter3d_torch(ct_dev_t, 1.1)[0, 0]
            papyrus_gate_t = torch.sigmoid(torch.clamp((ct_sm_t - air_cut) / 0.04, -20.0, 20.0))
            gate_np = (gate_peak_t * papyrus_gate_t).cpu().numpy().astype(np.float32)
            recto_gate_dhw = np.where(valid_np, gate_np, 0.0).astype(np.float32)
            del l_3d_t, n_phi_t, zz0_t, yy0_t, xx0_t, near_max_t, ring_max_t, gate_peak_t, ct_sm_t, papyrus_gate_t
    else:
        zz0, yy0, xx0 = np.meshgrid(
            np.arange(d, dtype=np.float32),
            np.arange(h, dtype=np.float32),
            np.arange(w, dtype=np.float32),
            indexing="ij",
        )
        near_max = l_3d.copy()
        for tau in (-rad, rad):
            val_n = _sample_vol3d_trilinear(
                l_3d,
                zz0 + tau * n_phi[..., 0],
                yy0 + tau * n_phi[..., 1],
                xx0 + tau * n_phi[..., 2],
                nearest_border=True,
                device=dev,
            )
            np.maximum(near_max, val_n, out=near_max)

        ring_max = np.full((d, h, w), -20.0, dtype=np.float32)
        for tau in ring_offsets:
            val_r = _sample_vol3d_trilinear(
                l_3d,
                zz0 + tau * n_phi[..., 0],
                yy0 + tau * n_phi[..., 1],
                xx0 + tau * n_phi[..., 2],
                nearest_border=True,
                device=dev,
            )
            np.maximum(ring_max, val_r, out=ring_max)

        margin = near_max - ring_max
        gate_peak = (1.0 / (1.0 + np.exp(-np.clip(margin * 8.0, -20.0, 20.0)))).astype(np.float32)

        with torch.no_grad():
            ct_sm = _gaussian_filter3d_torch(ct_dev_t, 1.1)[0, 0].numpy()
        papyrus_gate = (1.0 / (1.0 + np.exp(-np.clip((ct_sm - air_cut) / 0.04, -20.0, 20.0)))).astype(np.float32)
        recto_gate_dhw = np.where(valid_np, gate_peak * papyrus_gate, 0.0).astype(np.float32)

    stos_logit_dhw: np.ndarray | None = None
    if stos_models:
        stos_logit_dhw = predict_stos3d_crop_logits(
            stos_models,
            ct_u8,
            voxel_um=voxel_um,
            upsample_factor=stos_upsample_factor,
            cdf_lut_256=cdf_lut_256,
            base_pitch_um=stos_base_pitch_um,
            device=dev,
        )

    logit_dhw, prob_dhw = fuse_25d_and_stos3d_logits(
        reader_logit_dhw=l_3d,
        recto_gate_dhw=recto_gate_dhw,
        stos_logit_dhw=stos_logit_dhw,
        weight_25d=weight_25d,
        weight_3d=weight_3d,
    )
    return CropBridgeResult(
        prob_dhw=prob_dhw,
        logit_dhw=logit_dhw,
        recto_gate_dhw=recto_gate_dhw,
        num_charts=n_scored,
        nms_voxel_count=int((recto_gate_dhw >= 0.5).sum()),
        crop_extents_um=extents_um,
    )


def infer_crop_bridge_3d(
    ct_u8_dhw: np.ndarray,
    *,
    crop_origin_zyx: tuple[int, int, int],
    voxel_um: float,
    umbilicus: UmbilicusCurve,
    reader_models: Sequence[nn.Module | Callable[[torch.Tensor], torch.Tensor]] | None = None,
    stos_models: Sequence[StosNet] | None = None,
    surface_m7_prob_dhw: np.ndarray | None = None,
    cdf_lut_256: np.ndarray | None = None,
    stos_upsample_factor: int = 1,
    stos_base_pitch_um: float = BASE_STOS_PITCH_UM,
    normal_nms_radius_vox: float = DEFAULT_NORMAL_NMS_RADIUS_VOX,
    min_recto_score: float = 0.025,
    min_chart_pixels: int = 12,
    weight_25d: float = 0.65,
    weight_3d: float = 0.35,
    sheet_extractor: str = "auto",
    foliation_step_vox: float = 4.0,
    foliation_axes: str = "legacy",
    depth_offsets: Sequence[float] | str | None = (0.0,),
    reader_weights: Sequence[float] | str | None = None,
    leaf_batch_size: int = 32,
    tta_flips: bool | None = None,
    device: str | torch.device = "cpu",
) -> CropBridgeResult:
    """Run PR #2912 <= 2.5 mm crop-local 2.5D-to-3D recto bridge inference on one 3D cube."""
    if not reader_models and not stos_models:
        raise ValueError("infer_crop_bridge_3d requires reader_models and/or stos_models")
    extents_um = validate_bridge_crop_shape(ct_u8_dhw.shape, voxel_um)

    mode = str(sheet_extractor or "auto").strip().lower()
    if mode not in ("auto", "poisson_foliation", "nms_charts"):
        raise ValueError(f"Unsupported sheet_extractor {sheet_extractor!r}; expected auto, poisson_foliation, or nms_charts")

    axes_mode = str(foliation_axes or "legacy").strip().lower()
    if axes_mode not in ("legacy", "single", "auto", "dual", "triple"):
        raise ValueError(f"Unsupported foliation_axes {foliation_axes!r}; expected legacy, single, auto, dual, or triple")

    use_poisson = (
        bool(reader_models)
        and (
            mode == "poisson_foliation"
            or (mode == "auto" and min(ct_u8_dhw.shape) >= 96)
        )
    )
    if use_poisson:
        assert reader_models is not None
        if axes_mode != "legacy":
            from .bridge_distill_3d import infer_multiaxis_poisson_crop_bridge_3d

            ma_res = infer_multiaxis_poisson_crop_bridge_3d(
                ct_u8_dhw,
                crop_origin_zyx=crop_origin_zyx,
                voxel_um=voxel_um,
                umbilicus=umbilicus,
                reader_models=reader_models,
                stos_models=stos_models,
                surface_m7_prob_dhw=surface_m7_prob_dhw,
                cdf_lut_256=cdf_lut_256,
                stos_upsample_factor=stos_upsample_factor,
                stos_base_pitch_um=stos_base_pitch_um,
                normal_nms_radius_vox=normal_nms_radius_vox,
                foliation_step_vox=foliation_step_vox,
                foliation_axes=axes_mode,
                depth_offsets=depth_offsets,
                reader_weights=reader_weights,
                leaf_batch_size=leaf_batch_size,
                weight_25d=weight_25d,
                weight_3d=weight_3d,
                tta_flips=tta_flips,
                device=device,
            )
            return CropBridgeResult(
                prob_dhw=ma_res.prob_dhw,
                logit_dhw=ma_res.logit_dhw,
                recto_gate_dhw=ma_res.recto_gate_dhw,
                num_charts=ma_res.num_charts,
                nms_voxel_count=ma_res.nms_voxel_count,
                crop_extents_um=ma_res.crop_extents_um,
            )
        return infer_poisson_foliation_crop_bridge_3d(
            ct_u8_dhw,
            crop_origin_zyx=crop_origin_zyx,
            voxel_um=voxel_um,
            umbilicus=umbilicus,
            reader_models=reader_models,
            stos_models=stos_models,
            surface_m7_prob_dhw=surface_m7_prob_dhw,
            cdf_lut_256=cdf_lut_256,
            stos_upsample_factor=stos_upsample_factor,
            stos_base_pitch_um=stos_base_pitch_um,
            normal_nms_radius_vox=normal_nms_radius_vox,
            foliation_step_vox=foliation_step_vox,
            depth_offsets=depth_offsets,
            reader_weights=reader_weights,
            leaf_batch_size=leaf_batch_size,
            weight_25d=weight_25d,
            weight_3d=weight_3d,
            tta_flips=tta_flips,
            device=device,
        )

    sheet_field = extract_crop_local_sheet_field(
        ct_u8_dhw,
        crop_origin_zyx=crop_origin_zyx,
        voxel_um=voxel_um,
        umbilicus=umbilicus,
        surface_m7_prob_dhw=surface_m7_prob_dhw,
        cdf_lut_256=cdf_lut_256,
        normal_nms_radius_vox=normal_nms_radius_vox,
        min_recto_score=min_recto_score,
    )

    # Single-sheet slab clamping helps closely spaced synthetic slabs (<96 vx), while real 9 um
    # Readers expect unmodified local CT neighborhood context.
    charts = build_crop_tangent_charts_32(
        sheet_field,
        slab_depth=DEFAULT_SLAB32_DEPTH,
        min_chart_pixels=min_chart_pixels,
        isolate_single_sheet_slab=(min(ct_u8_dhw.shape) < 96),
    )

    reader_logit_dhw: np.ndarray | None = None
    if reader_models:
        crop_stats = compute_crop_slab_norm_stats(charts)
        chart_logits = [
            predict_25d_reader_logits_on_slab32(
                ch.slab32_f32,
                ch.valid_hw,
                reader_models,
                crop_stats=crop_stats,
                reader_weights=reader_weights,
                tta_flips=bool(tta_flips),
                device=device,
            )
            for ch in charts
        ]
        reader_logit_dhw, recto_gate_dhw = splat_charts_to_3d_with_normal_nms(
            charts,
            chart_logits,
            ct_u8_dhw.shape,
            dI_dn_dhw=sheet_field.dI_dn_dhw,
            normal_radius_vox=normal_nms_radius_vox,
        )
    else:
        dummy_logits = [np.zeros(ch.valid_hw.shape, dtype=np.float32) for ch in charts]
        _, recto_gate_dhw = splat_charts_to_3d_with_normal_nms(
            charts,
            dummy_logits,
            ct_u8_dhw.shape,
            dI_dn_dhw=sheet_field.dI_dn_dhw,
            normal_radius_vox=normal_nms_radius_vox,
        )

    stos_logit_dhw: np.ndarray | None = None
    if stos_models:
        stos_logit_dhw = predict_stos3d_crop_logits(
            stos_models,
            ct_u8_dhw,
            voxel_um=voxel_um,
            upsample_factor=stos_upsample_factor,
            cdf_lut_256=cdf_lut_256,
            base_pitch_um=stos_base_pitch_um,
            device=device,
        )

    logit_dhw, prob_dhw = fuse_25d_and_stos3d_logits(
        reader_logit_dhw=reader_logit_dhw,
        recto_gate_dhw=recto_gate_dhw,
        stos_logit_dhw=stos_logit_dhw,
        weight_25d=weight_25d,
        weight_3d=weight_3d,
    )
    return CropBridgeResult(
        prob_dhw=prob_dhw,
        logit_dhw=logit_dhw,
        recto_gate_dhw=recto_gate_dhw,
        num_charts=len(charts),
        nms_voxel_count=int(sheet_field.nms_mask_dhw.sum()),
        crop_extents_um=extents_um,
    )


def infer_bridge_volume_z_roi(
    volume_source: Any,
    *,
    umbilicus: UmbilicusCurve,
    z_roi: tuple[int, int],
    voxel_um: float,
    yx_bounds: tuple[int, int, int, int] | None = None,
    crop_side: int | None = None,
    step: int | None = None,
    reader_models: Sequence[nn.Module | Callable[[torch.Tensor], torch.Tensor]] | None = None,
    stos_models: Sequence[StosNet] | None = None,
    surface_m7_source: Any | None = None,
    cdf_lut_256: np.ndarray | None = None,
    stos_upsample_factor: int = 1,
    stos_base_pitch_um: float = BASE_STOS_PITCH_UM,
    normal_nms_radius_vox: float = DEFAULT_NORMAL_NMS_RADIUS_VOX,
    weight_25d: float = 0.65,
    weight_3d: float = 0.35,
    sheet_extractor: str = "auto",
    foliation_step_vox: float = 4.0,
    foliation_axes: str = "legacy",
    depth_offsets: Sequence[float] | str | None = (0.0,),
    reader_weights: Sequence[float] | str | None = None,
    leaf_batch_size: int = 32,
    global_grid: bool = False,
    tta_flips: bool | None = None,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Run PR #2912 crop-local inference across [z_min, z_max) using pure overlap blending of <= 2.5 mm cubes."""
    vol = volume_source if isinstance(volume_source, VolumeSliceSource) else VolumeSliceSource(volume_source)
    m7_vol = (
        None
        if surface_m7_source is None
        else (surface_m7_source if isinstance(surface_m7_source, VolumeSliceSource) else VolumeSliceSource(surface_m7_source))
    )
    sz, sy, sx = vol.shape
    z0, z1 = int(z_roi[0]), int(z_roi[1])
    if z0 < 0 or z1 <= z0 or z1 > sz:
        raise ValueError(f"Invalid z_roi [{z0}, {z1}) for volume Z={sz}")

    y0, y1, x0, x1 = (0, sy, 0, sx) if yx_bounds is None else tuple(int(v) for v in yx_bounds)
    if y0 < 0 or x0 < 0 or y1 <= y0 or x1 <= x0 or y1 > sy or x1 > sx:
        raise ValueError(f"Invalid yx_bounds {(y0, y1, x0, x1)} for volume shape {vol.shape}")

    max_vox_side = int(math.floor(MAX_PRIZE_CROP_UM / float(voxel_um)))
    side = min(256, max_vox_side) if crop_side is None else int(crop_side)
    validate_3d_crop_side(side, voxel_um)
    if global_grid:
        eff_z = min(side, sz)
        eff_y = min(side, sy)
        eff_x = min(side, sx)
    else:
        eff_z = min(side, z1 - z0)
        eff_y = min(side, y1 - y0)
        eff_x = min(side, x1 - x0)
    validate_bridge_crop_shape((eff_z, eff_y, eff_x), voxel_um)

    stride_z = max(1, (eff_z * 3) // 4) if step is None else min(int(step), eff_z)
    stride_y = max(1, (eff_y * 3) // 4) if step is None else min(int(step), eff_y)
    stride_x = max(1, (eff_x * 3) // 4) if step is None else min(int(step), eff_x)

    starts_z = tile_starts(z0, z1, eff_z, stride_z, global_grid=bool(global_grid), volume_stop=sz)
    starts_y = tile_starts(y0, y1, eff_y, stride_y, global_grid=bool(global_grid), volume_stop=sy)
    starts_x = tile_starts(x0, x1, eff_x, stride_x, global_grid=bool(global_grid), volume_stop=sx)

    out_shape = (z1 - z0, y1 - y0, x1 - x0)
    tot_prob = np.zeros(out_shape, dtype=np.float32)
    tot_w = np.zeros(out_shape, dtype=np.float32)
    win_3d = build_hann_window_3d_f32((eff_z, eff_y, eff_x))

    cube_side = max(eff_z, eff_y, eff_x)
    n_tiles_tot = len(starts_z) * len(starts_y) * len(starts_x)
    t_zroi = time.monotonic()
    tile_idx = 0
    for oz in starts_z:
        for oy in starts_y:
            for ox in starts_x:
                tile_idx += 1
                ct_sub = vol.read_padded_cube(oz, oy, ox, cube_side)[:eff_z, :eff_y, :eff_x]
                m7_sub = None
                if m7_vol is not None:
                    raw_m7 = m7_vol.read_padded_cube(oz, oy, ox, cube_side)[:eff_z, :eff_y, :eff_x]
                    m7_sub = (
                        raw_m7.astype(np.float32) / 255.0
                        if raw_m7.dtype == np.uint8
                        else np.clip(raw_m7.astype(np.float32), 0.0, 1.0)
                    )
                res = infer_crop_bridge_3d(
                    ct_sub,
                    crop_origin_zyx=(oz, oy, ox),
                    voxel_um=voxel_um,
                    umbilicus=umbilicus,
                    reader_models=reader_models,
                    stos_models=stos_models,
                    surface_m7_prob_dhw=m7_sub,
                    cdf_lut_256=cdf_lut_256,
                    stos_upsample_factor=stos_upsample_factor,
                    stos_base_pitch_um=stos_base_pitch_um,
                    normal_nms_radius_vox=normal_nms_radius_vox,
                    weight_25d=weight_25d,
                    weight_3d=weight_3d,
                    sheet_extractor=sheet_extractor,
                    foliation_step_vox=foliation_step_vox,
                    foliation_axes=foliation_axes,
                    depth_offsets=depth_offsets,
                    reader_weights=reader_weights,
                    leaf_batch_size=leaf_batch_size,
                    tta_flips=tta_flips,
                    device=device,
                )
                if tile_idx == 1 or tile_idx == n_tiles_tot or (tile_idx % 4) == 0:
                    print(
                        f"[p3-crop-bridge] z-ROI tile {tile_idx}/{n_tiles_tot} "
                        f"origin=({oz},{oy},{ox}) elapsed={time.monotonic() - t_zroi:.1f}s",
                        file=sys.stderr,
                        flush=True,
                    )
                iz0, iz1 = max(z0, oz), min(z1, oz + eff_z)
                iy0, iy1 = max(y0, oy), min(y1, oy + eff_y)
                ix0, ix1 = max(x0, ox), min(x1, ox + eff_x)
                lz0, lz1 = iz0 - oz, iz1 - oz
                ly0, ly1 = iy0 - oy, iy1 - oy
                lx0, lx1 = ix0 - ox, ix1 - ox
                w_sub = win_3d[lz0:lz1, ly0:ly1, lx0:lx1]
                tot_prob[iz0 - z0 : iz1 - z0, iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] += (
                    w_sub * res.prob_dhw[lz0:lz1, ly0:ly1, lx0:lx1]
                )
                tot_w[iz0 - z0 : iz1 - z0, iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] += w_sub

    out = np.where(tot_w > 0.0, tot_prob / np.maximum(tot_w, 1e-12), 0.0)
    return out.astype(np.float32)


def stream_bridge_volume_z_roi(
    volume_source: Any,
    *,
    umbilicus: UmbilicusCurve,
    z_roi: tuple[int, int],
    voxel_um: float,
    yx_bounds: tuple[int, int, int, int] | None = None,
    crop_side: int | None = None,
    step: int | None = None,
    reader_models: Sequence[nn.Module | Callable[[torch.Tensor], torch.Tensor]] | None = None,
    stos_models: Sequence[StosNet] | None = None,
    surface_m7_source: Any | None = None,
    cdf_lut_256: np.ndarray | None = None,
    stos_upsample_factor: int = 1,
    stos_base_pitch_um: float = BASE_STOS_PITCH_UM,
    normal_nms_radius_vox: float = DEFAULT_NORMAL_NMS_RADIUS_VOX,
    weight_25d: float = 0.65,
    weight_3d: float = 0.35,
    sheet_extractor: str = "auto",
    foliation_step_vox: float = 4.0,
    foliation_axes: str = "auto",
    depth_offsets: Sequence[float] | str | None = (0.0,),
    reader_weights: Sequence[float] | str | None = None,
    leaf_batch_size: int = 32,
    global_grid: bool = False,
    tta_flips: bool | None = None,
    output_tif: str | Path | None = None,
    output_zarr: str | Path | None = None,
    overwrite_zarr: bool = True,
    scratch_dir: str | Path | None = None,
    force_memmap: bool = False,
    device: str | torch.device = "cpu",
) -> StreamingVolumeStats:
    """Bounded-RAM streaming z-ROI / whole-scroll inference writing BigTIFF and/or OME-Zarr."""
    vol = volume_source if isinstance(volume_source, VolumeSliceSource) else VolumeSliceSource(volume_source)
    m7_vol = (
        None
        if surface_m7_source is None
        else (surface_m7_source if isinstance(surface_m7_source, VolumeSliceSource) else VolumeSliceSource(surface_m7_source))
    )
    sz, sy, sx = vol.shape
    z0, z1 = int(z_roi[0]), int(z_roi[1])
    if z0 < 0 or z1 <= z0 or z1 > sz:
        raise ValueError(f"Invalid z_roi [{z0}, {z1}) for volume Z={sz}")

    y0, y1, x0, x1 = (0, sy, 0, sx) if yx_bounds is None else tuple(int(v) for v in yx_bounds)
    if y0 < 0 or x0 < 0 or y1 <= y0 or x1 <= x0 or y1 > sy or x1 > sx:
        raise ValueError(f"Invalid yx_bounds {(y0, y1, x0, x1)} for volume shape {vol.shape}")

    max_vox_side = int(math.floor(MAX_PRIZE_CROP_UM / float(voxel_um)))
    side = min(256, max_vox_side) if crop_side is None else int(crop_side)
    validate_3d_crop_side(side, voxel_um)
    if global_grid:
        eff_z = min(side, sz)
        eff_y = min(side, sy)
        eff_x = min(side, sx)
    else:
        eff_z = min(side, z1 - z0)
        eff_y = min(side, y1 - y0)
        eff_x = min(side, x1 - x0)
    validate_bridge_crop_shape((eff_z, eff_y, eff_x), voxel_um)

    stride_z = max(1, (eff_z * 3) // 4) if step is None else min(int(step), eff_z)
    stride_y = max(1, (eff_y * 3) // 4) if step is None else min(int(step), eff_y)
    stride_x = max(1, (eff_x * 3) // 4) if step is None else min(int(step), eff_x)

    starts_z = tile_starts(z0, z1, eff_z, stride_z, global_grid=bool(global_grid), volume_stop=sz)
    starts_y = tile_starts(y0, y1, eff_y, stride_y, global_grid=bool(global_grid), volume_stop=sy)
    starts_x = tile_starts(x0, x1, eff_x, stride_x, global_grid=bool(global_grid), volume_stop=sx)

    cube_side = max(eff_z, eff_y, eff_x)
    t_zroi = time.monotonic()

    def _eval_tile(oz: int, oy: int, ox: int, tidx: int, ntot: int) -> np.ndarray:
        ct_sub = vol.read_padded_cube(oz, oy, ox, cube_side)[:eff_z, :eff_y, :eff_x]
        m7_sub = None
        if m7_vol is not None:
            raw_m7 = m7_vol.read_padded_cube(oz, oy, ox, cube_side)[:eff_z, :eff_y, :eff_x]
            m7_sub = (
                raw_m7.astype(np.float32) / 255.0
                if raw_m7.dtype == np.uint8
                else np.clip(raw_m7.astype(np.float32), 0.0, 1.0)
            )
        res = infer_crop_bridge_3d(
            ct_sub,
            crop_origin_zyx=(oz, oy, ox),
            voxel_um=voxel_um,
            umbilicus=umbilicus,
            reader_models=reader_models,
            stos_models=stos_models,
            surface_m7_prob_dhw=m7_sub,
            cdf_lut_256=cdf_lut_256,
            stos_upsample_factor=stos_upsample_factor,
            stos_base_pitch_um=stos_base_pitch_um,
            normal_nms_radius_vox=normal_nms_radius_vox,
            weight_25d=weight_25d,
            weight_3d=weight_3d,
            sheet_extractor=sheet_extractor,
            foliation_step_vox=foliation_step_vox,
            foliation_axes=foliation_axes,
            depth_offsets=depth_offsets,
            reader_weights=reader_weights,
            leaf_batch_size=leaf_batch_size,
            tta_flips=tta_flips,
            device=device,
        )
        if tidx == 1 or tidx == ntot or (tidx % 4) == 0:
            print(
                f"[p3-crop-bridge] streaming z-ROI tile {tidx}/{ntot} "
                f"origin=({oz},{oy},{ox}) elapsed={time.monotonic() - t_zroi:.1f}s",
                file=sys.stderr,
                flush=True,
            )
        return res.prob_dhw

    with StreamingHannVolumeRunner(
        z_roi=(z0, z1),
        yx_bounds=(y0, y1, x0, x1),
        eff_shape=(eff_z, eff_y, eff_x),
        starts_z=starts_z,
        starts_y=starts_y,
        starts_x=starts_x,
        scratch_dir=scratch_dir,
        force_memmap=force_memmap,
    ) as runner:
        out_u8, stats = runner.run(_eval_tile)
        if output_tif is not None:
            stream_write_bigtiff_u8(output_tif, out_u8, bigtiff=True, compression="zlib")
        if output_zarr is not None:
            stream_write_ome_zarr_u8(
                output_zarr,
                out_u8,
                voxel_um=float(voxel_um),
                z_roi=(z0, z1),
                yx_origin=(y0, x0),
                overwrite=bool(overwrite_zarr),
                scratch_dir=scratch_dir,
            )
        return stats


def score_3d_points_with_bridge(
    points_zyx_N3: np.ndarray,
    *,
    volume_source: Any,
    umbilicus: UmbilicusCurve,
    voxel_um: float,
    crop_side: int | None = None,
    step: int | None = None,
    reader_models: Sequence[nn.Module | Callable[[torch.Tensor], torch.Tensor]] | None = None,
    stos_models: Sequence[StosNet] | None = None,
    surface_m7_source: Any | None = None,
    cdf_lut_256: np.ndarray | None = None,
    stos_upsample_factor: int = 1,
    stos_base_pitch_um: float = BASE_STOS_PITCH_UM,
    normal_nms_radius_vox: float = DEFAULT_NORMAL_NMS_RADIUS_VOX,
    weight_25d: float = 0.65,
    weight_3d: float = 0.35,
    sheet_extractor: str = "auto",
    foliation_step_vox: float = 4.0,
    foliation_axes: str = "legacy",
    depth_offsets: Sequence[float] | str | None = (0.0,),
    reader_weights: Sequence[float] | str | None = None,
    leaf_batch_size: int = 32,
    global_grid: bool = False,
    tta_flips: bool | None = None,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Evaluate continuous 3D query points using sparse active <= 2.5 mm CropRecto25DBridge cubes."""
    pts = np.asarray(points_zyx_N3, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Expected points_zyx_N3 shape (N, 3), got {pts.shape}")
    if len(pts) == 0:
        return np.empty(0, dtype=np.float32)

    vol = volume_source if isinstance(volume_source, VolumeSliceSource) else VolumeSliceSource(volume_source)
    m7_vol = (
        None
        if surface_m7_source is None
        else (surface_m7_source if isinstance(surface_m7_source, VolumeSliceSource) else VolumeSliceSource(surface_m7_source))
    )
    sz, sy, sx = (int(v) for v in vol.shape)
    finite = np.isfinite(pts).all(axis=1)
    if not np.any(finite):
        return np.full(len(pts), np.nan, dtype=np.float32)

    v_idx = np.flatnonzero(finite)
    vpts = pts[v_idx]
    max_vox_side = int(math.floor(MAX_PRIZE_CROP_UM / float(voxel_um)))
    side = min(256, max_vox_side) if crop_side is None else int(crop_side)
    validate_3d_crop_side(side, voxel_um)

    eff_z = min(side, sz)
    eff_y = min(side, sy)
    eff_x = min(side, sx)
    validate_bridge_crop_shape((eff_z, eff_y, eff_x), voxel_um)

    # For tiny in-memory synthetic cubes that already fit inside one crop, run a single direct pass.
    if sz <= eff_z and sy <= eff_y and sx <= eff_x:
        ct_full = vol.read_padded_cube(0, 0, 0, max(eff_z, eff_y, eff_x))[:eff_z, :eff_y, :eff_x]
        m7_full = None
        if m7_vol is not None:
            raw_m7 = m7_vol.read_padded_cube(0, 0, 0, max(eff_z, eff_y, eff_x))[:eff_z, :eff_y, :eff_x]
            m7_full = raw_m7.astype(np.float32) / 255.0 if raw_m7.dtype == np.uint8 else np.clip(raw_m7.astype(np.float32), 0.0, 1.0)
        res = infer_crop_bridge_3d(
            ct_full,
            crop_origin_zyx=(0, 0, 0),
            voxel_um=voxel_um,
            umbilicus=umbilicus,
            reader_models=reader_models,
            stos_models=stos_models,
            surface_m7_prob_dhw=m7_full,
            cdf_lut_256=cdf_lut_256,
            stos_upsample_factor=stos_upsample_factor,
            stos_base_pitch_um=stos_base_pitch_um,
            normal_nms_radius_vox=normal_nms_radius_vox,
            weight_25d=weight_25d,
            weight_3d=weight_3d,
            sheet_extractor=sheet_extractor,
            foliation_step_vox=foliation_step_vox,
            foliation_axes=foliation_axes,
            depth_offsets=depth_offsets,
            reader_weights=reader_weights,
            leaf_batch_size=leaf_batch_size,
            tta_flips=tta_flips,
            device=device,
        )
        sampled = ndimage.map_coordinates(res.prob_dhw, vpts.T, order=1, mode="constant", cval=0.0)
        out = np.full(len(pts), np.nan, dtype=np.float32)
        out[v_idx] = np.clip(sampled, 0.0, 1.0).astype(np.float32)
        return out

    # Active-cube sparse tiling avoids allocating dense full-scroll bounding boxes (0 OOM on real scrolls).
    stride_z = max(1, max(eff_z // 2, eff_z - 64)) if step is None else min(int(step), eff_z)
    stride_y = max(1, max(eff_y // 2, eff_y - 64)) if step is None else min(int(step), eff_y)
    stride_x = max(1, max(eff_x // 2, eff_x - 64)) if step is None else min(int(step), eff_x)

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

    reach_z = float(eff_z - 1)
    reach_y = float(eff_y - 1)
    reach_x = float(eff_x - 1)
    cell_w = float(max(eff_z, eff_y, eff_x))

    cz_pts = np.floor(vpts[:, 0] / cell_w).astype(np.int64)
    cy_pts = np.floor(vpts[:, 1] / cell_w).astype(np.int64)
    cx_pts = np.floor(vpts[:, 2] / cell_w).astype(np.int64)
    p_order = np.lexsort((cx_pts, cy_pts, cz_pts))
    s_cz, s_cy, s_cx = cz_pts[p_order], cy_pts[p_order], cx_pts[p_order]
    splits = np.flatnonzero((s_cz[1:] != s_cz[:-1]) | (s_cy[1:] != s_cy[:-1]) | (s_cx[1:] != s_cx[:-1])) + 1
    c_starts = np.r_[0, splits]
    c_stops = np.r_[splits, len(p_order)]

    sz_arr = np.asarray(starts_z, dtype=np.float64)
    sy_arr = np.asarray(starts_y, dtype=np.float64)
    sx_arr = np.asarray(starts_x, dtype=np.float64)
    active_grid = np.zeros((len(starts_z), len(starts_y), len(starts_x)), dtype=bool)
    cell_map: dict[tuple[int, int, int], np.ndarray] = {}

    for a_i, b_i in zip(c_starts, c_stops):
        cz_k, cy_k, cx_k = int(s_cz[a_i]), int(s_cy[a_i]), int(s_cx[a_i])
        pts_in_cell = p_order[a_i:b_i]
        cell_map[(cz_k, cy_k, cx_k)] = pts_in_cell
        sub_pts = vpts[pts_in_cell]
        p_min = sub_pts.min(axis=0)
        p_max = sub_pts.max(axis=0)
        iz0 = int(np.searchsorted(sz_arr, p_min[0] - reach_z, side="left"))
        iz1 = int(np.searchsorted(sz_arr, p_max[0], side="right"))
        iy0 = int(np.searchsorted(sy_arr, p_min[1] - reach_y, side="left"))
        iy1 = int(np.searchsorted(sy_arr, p_max[1], side="right"))
        ix0 = int(np.searchsorted(sx_arr, p_min[2] - reach_x, side="left"))
        ix1 = int(np.searchsorted(sx_arr, p_max[2], side="right"))
        if iz0 < iz1 and iy0 < iy1 and ix0 < ix1:
            active_grid[iz0:iz1, iy0:iy1, ix0:ix1] = True

    total_m = np.zeros(len(v_idx), dtype=np.float64)
    weight_m = np.zeros(len(v_idx), dtype=np.float64)
    half_z = 0.5 * float(eff_z - 1)
    half_y = 0.5 * float(eff_y - 1)
    half_x = 0.5 * float(eff_x - 1)
    sig_z = max(float(eff_z) / 5.0, 1.0)
    sig_y = max(float(eff_y) / 5.0, 1.0)
    sig_x = max(float(eff_x) / 5.0, 1.0)
    cube_side = max(eff_z, eff_y, eff_x)

    active_coords = np.argwhere(active_grid)
    n_active_tot = len(active_coords)
    t_score_start = time.monotonic()
    t_last_log = t_score_start
    cubes_scored = 0

    for c_idx, (iz, iy, ix) in enumerate(active_coords, start=1):
        oz, oy, ox = starts_z[int(iz)], starts_y[int(iy)], starts_x[int(ix)]
        c_z0, c_z1 = int(math.floor(oz / cell_w)), int(math.floor((oz + reach_z) / cell_w))
        c_y0, c_y1 = int(math.floor(oy / cell_w)), int(math.floor((oy + reach_y) / cell_w))
        c_x0, c_x1 = int(math.floor(ox / cell_w)), int(math.floor((ox + reach_x) / cell_w))
        buckets = [
            cell_map[ck]
            for cz_q in range(c_z0, c_z1 + 1)
            for cy_q in range(c_y0, c_y1 + 1)
            for cx_q in range(c_x0, c_x1 + 1)
            if (ck := (cz_q, cy_q, cx_q)) in cell_map
        ]
        if not buckets:
            continue
        pool_idx = buckets[0] if len(buckets) == 1 else np.concatenate(buckets)
        pts_pool = vpts[pool_idx]
        inside = (
            (pts_pool[:, 0] >= oz)
            & (pts_pool[:, 0] <= oz + reach_z)
            & (pts_pool[:, 1] >= oy)
            & (pts_pool[:, 1] <= oy + reach_y)
            & (pts_pool[:, 2] >= ox)
            & (pts_pool[:, 2] <= ox + reach_x)
        )
        if not inside.any():
            continue
        q_idx = pool_idx[inside]
        loc_q = vpts[q_idx] - np.array([oz, oy, ox], dtype=np.float64)[None, :]

        ct_sub = vol.read_padded_cube(oz, oy, ox, cube_side)[:eff_z, :eff_y, :eff_x]
        m7_sub = None
        if m7_vol is not None:
            raw_m7 = m7_vol.read_padded_cube(oz, oy, ox, cube_side)[:eff_z, :eff_y, :eff_x]
            m7_sub = (
                raw_m7.astype(np.float32) / 255.0
                if raw_m7.dtype == np.uint8
                else np.clip(raw_m7.astype(np.float32), 0.0, 1.0)
            )

        res = infer_crop_bridge_3d(
            ct_sub,
            crop_origin_zyx=(oz, oy, ox),
            voxel_um=voxel_um,
            umbilicus=umbilicus,
            reader_models=reader_models,
            stos_models=stos_models,
            surface_m7_prob_dhw=m7_sub,
            cdf_lut_256=cdf_lut_256,
            stos_upsample_factor=stos_upsample_factor,
            stos_base_pitch_um=stos_base_pitch_um,
            normal_nms_radius_vox=normal_nms_radius_vox,
            weight_25d=weight_25d,
            weight_3d=weight_3d,
            sheet_extractor=sheet_extractor,
            foliation_step_vox=foliation_step_vox,
            foliation_axes=foliation_axes,
            depth_offsets=depth_offsets,
            reader_weights=reader_weights,
            leaf_batch_size=leaf_batch_size,
            tta_flips=tta_flips,
            device=device,
        )
        sampled = ndimage.map_coordinates(res.prob_dhw, loc_q.T, order=1, mode="constant", cval=0.0)
        w_q = np.exp(
            -0.5
            * (
                ((loc_q[:, 0] - half_z) / sig_z) ** 2
                + ((loc_q[:, 1] - half_y) / sig_y) ** 2
                + ((loc_q[:, 2] - half_x) / sig_x) ** 2
            )
        )
        w_q = np.maximum(w_q, 1e-4)
        total_m[q_idx] += w_q * sampled
        weight_m[q_idx] += w_q
        cubes_scored += 1
        now_t = time.monotonic()
        if cubes_scored == 1 or c_idx == n_active_tot or (now_t - t_last_log) >= 30.0:
            t_last_log = now_t
            el = now_t - t_score_start
            print(
                f"[p3-crop-bridge] scored {cubes_scored} cubes (scan {c_idx}/{n_active_tot}) "
                f"in {el:.1f}s ({el / max(cubes_scored, 1):.2f}s/cube)",
                file=sys.stderr,
                flush=True,
            )

    out = np.full(len(pts), np.nan, dtype=np.float32)
    scored = weight_m > 0.0
    out[v_idx[scored]] = np.clip(total_m[scored] / np.maximum(weight_m[scored], 1e-12), 0.0, 1.0).astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# 7. PR #2877 PHerc0841 & PHerc1447 Benchmark Evaluation Hooks
# ---------------------------------------------------------------------------


def load_local_tifxyz_eval_segment(
    segment_dir: str | Path,
    *,
    inklabels_path: str | Path | None = None,
    umbilicus: UmbilicusCurve | None = None,
    stride: int = 8,
    max_points: int = 25000,
) -> dict[str, Any]:
    """Load a local .tifxyz directory + inklabels PNG/TIFF into an eval_benchmark segment dict."""
    import PIL.Image
    import tifffile

    seg_p = Path(segment_dir)
    x_arr = tifffile.imread(seg_p / "x.tif").astype(np.float64)
    y_arr = tifffile.imread(seg_p / "y.tif").astype(np.float64)
    z_arr = tifffile.imread(seg_p / "z.tif").astype(np.float64)
    xyz_stored = np.stack([x_arr, y_arr, z_arr], axis=-1)

    scale_yx: tuple[float, float] | None = None
    meta_file = seg_p / "meta.json"
    if meta_file.is_file():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        sc = meta.get("scale")
        if isinstance(sc, Sequence) and len(sc) >= 2:
            scale_yx = (float(sc[1]), float(sc[0]))

    lbl_file: Path | None = Path(inklabels_path) if inklabels_path is not None else None
    if lbl_file is None:
        for cand in (
            seg_p / "inklabels.png",
            seg_p / "inklabels.tif",
            seg_p.parent / f"{seg_p.name}_inklabels.png",
        ):
            if cand.is_file():
                lbl_file = cand
                break
    if lbl_file is None or not lbl_file.is_file():
        raise FileNotFoundError(f"No inklabels mask found for {seg_p}")

    with PIL.Image.open(lbl_file) as im:
        lbl_hw = np.asarray(im.convert("L"), dtype=np.uint8) > 127

    pts_zyx, nrm_zyx, valid_hw = sample_tifxyz_centered_grid(xyz_stored, lbl_hw.shape, scale_yx=scale_yx)
    st = max(1, int(stride))
    sub_valid = valid_hw[::st, ::st]
    pts_sub = pts_zyx[::st, ::st][sub_valid]
    nrm_sub = nrm_zyx[::st, ::st][sub_valid]
    lbl_sub = lbl_hw[::st, ::st][sub_valid].astype(np.float32)

    if umbilicus is not None and len(pts_sub) > 0:
        _, _, nrm_sub = umbilicus.orient_recto_normals_and_frame(pts_sub, nrm_sub)

    if len(pts_sub) > int(max_points):
        rng = np.random.default_rng(1337)
        sel = np.sort(rng.choice(len(pts_sub), size=int(max_points), replace=False))
        pts_sub, nrm_sub, lbl_sub = pts_sub[sel], nrm_sub[sel], lbl_sub[sel]

    return {
        "segment_id": seg_p.name,
        "points_zyx": pts_sub.astype(np.float32),
        "normals_zyx": nrm_sub.astype(np.float32),
        "labels": lbl_sub.astype(np.float32),
    }


def evaluate_bridge_pherc1447_benchmark(
    segments: Sequence[dict[str, Any]],
    *,
    score_points_fn: Callable[[np.ndarray], np.ndarray],
    voxel_um: float = PHERC1447_VOXEL_UM,
    target_band_max_auc: float = 0.72,
    target_bleed_max: float = 0.10,
) -> dict[str, Any]:
    """Evaluate PR #2877 surface slab band-max AUC and off-recto bleed on held-out PHerc1447 (8.640 um)."""
    return _evaluate_segment_collection(
        segments,
        lambda _seg: score_points_fn,
        scroll_name=f"{_SCROLL_PREFIX}1447",
        voxel_um=voxel_um,
        target_band_max_auc=target_band_max_auc,
        target_bleed_max=target_bleed_max,
    )


def evaluate_bridge_on_pherc0841_and_pherc1447(
    *,
    pherc0841_segments: Sequence[dict[str, Any]] | None = None,
    pherc1447_segments: Sequence[dict[str, Any]] | None = None,
    pherc0841_umbilicus: UmbilicusCurve | None = None,
    pherc1447_umbilicus: UmbilicusCurve | None = None,
    pherc0841_volume: Any | None = None,
    pherc1447_volume: Any | None = None,
    pherc0841_surface_m7: Any | None = None,
    pherc1447_surface_m7: Any | None = None,
    reader_models: Sequence[nn.Module | Callable[[torch.Tensor], torch.Tensor]] | None = None,
    stos_models: Sequence[StosNet] | None = None,
    cdf_lut_256: np.ndarray | None = None,
    stos_upsample_factor: int = 1,
    stos_base_pitch_um: float = BASE_STOS_PITCH_UM,
    normal_nms_radius_vox: float = DEFAULT_NORMAL_NMS_RADIUS_VOX,
    weight_25d: float = 0.65,
    weight_3d: float = 0.35,
    crop_side: int | None = None,
    step: int | None = None,
    sheet_extractor: str = "auto",
    foliation_step_vox: float = 4.0,
    foliation_axes: str = "legacy",
    depth_offsets: Sequence[float] | str | None = (0.0,),
    reader_weights: Sequence[float] | str | None = None,
    leaf_batch_size: int = 32,
    global_grid: bool = False,
    tta_flips: bool | None = None,
    target_band_max_auc: float = 0.72,
    target_bleed_max: float = 0.10,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Run PR #2877 point_auc, band_max_auc, and off_recto_bleed_fraction on PHerc0841 & PHerc1447."""
    results: dict[str, Any] = {
        "benchmark_schema": "pr2877_bridge_eval_v1",
        "baseline_pr2877_pherc0841": dict(PR2877_STOS_9UM_BASELINE),
        "scrolls": {},
    }

    if pherc0841_segments is not None:
        if pherc0841_umbilicus is None:
            raise ValueError("pherc0841_umbilicus is required when evaluating pherc0841_segments")
        vol_0841 = pherc0841_volume if pherc0841_volume is not None else PHERC0841_VOLUME_9UM

        def _score_0841(q_pts: np.ndarray) -> np.ndarray:
            return score_3d_points_with_bridge(
                q_pts,
                volume_source=vol_0841,
                umbilicus=pherc0841_umbilicus,
                voxel_um=PHERC0841_VOXEL_UM,
                crop_side=crop_side,
                step=step,
                reader_models=reader_models,
                stos_models=stos_models,
                surface_m7_source=pherc0841_surface_m7,
                cdf_lut_256=cdf_lut_256,
                stos_upsample_factor=stos_upsample_factor,
                stos_base_pitch_um=stos_base_pitch_um,
                normal_nms_radius_vox=normal_nms_radius_vox,
                weight_25d=weight_25d,
                weight_3d=weight_3d,
                sheet_extractor=sheet_extractor,
                foliation_step_vox=foliation_step_vox,
                foliation_axes=foliation_axes,
                depth_offsets=depth_offsets,
                reader_weights=reader_weights,
                leaf_batch_size=leaf_batch_size,
                global_grid=global_grid,
                tta_flips=tta_flips,
                device=device,
            )

        results["scrolls"][f"{_SCROLL_PREFIX}0841"] = evaluate_pherc0841_benchmark(
            pherc0841_segments,
            score_points_fn=_score_0841,
            target_band_max_auc=target_band_max_auc,
            target_bleed_max=target_bleed_max,
        )

    if pherc1447_segments is not None:
        if pherc1447_umbilicus is None:
            raise ValueError("pherc1447_umbilicus is required when evaluating pherc1447_segments")
        vol_1447 = pherc1447_volume if pherc1447_volume is not None else PHERC1447_VOLUME_8P64UM

        def _score_1447(q_pts: np.ndarray) -> np.ndarray:
            return score_3d_points_with_bridge(
                q_pts,
                volume_source=vol_1447,
                umbilicus=pherc1447_umbilicus,
                voxel_um=PHERC1447_VOXEL_UM,
                crop_side=crop_side,
                step=step,
                reader_models=reader_models,
                stos_models=stos_models,
                surface_m7_source=pherc1447_surface_m7,
                cdf_lut_256=cdf_lut_256,
                stos_upsample_factor=stos_upsample_factor,
                stos_base_pitch_um=stos_base_pitch_um,
                normal_nms_radius_vox=normal_nms_radius_vox,
                weight_25d=weight_25d,
                weight_3d=weight_3d,
                sheet_extractor=sheet_extractor,
                foliation_step_vox=foliation_step_vox,
                foliation_axes=foliation_axes,
                depth_offsets=depth_offsets,
                reader_weights=reader_weights,
                leaf_batch_size=leaf_batch_size,
                global_grid=global_grid,
                tta_flips=tta_flips,
                device=device,
            )

        results["scrolls"][f"{_SCROLL_PREFIX}1447"] = evaluate_bridge_pherc1447_benchmark(
            pherc1447_segments,
            score_points_fn=_score_1447,
            voxel_um=PHERC1447_VOXEL_UM,
            target_band_max_auc=target_band_max_auc,
            target_bleed_max=target_bleed_max,
        )

    return results
