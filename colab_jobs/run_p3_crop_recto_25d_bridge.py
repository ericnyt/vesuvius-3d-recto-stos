# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ericnyt
"""PR #2912 <= 2.5 mm crop-local 2.5D-to-3D recto ink bridge CLI runner for the $150k 3D Ink Prize.

Runs strictly <= 2.5 mm (<= 256^3 at 9 um) crop-local inference with zero whole-scroll meshes:
  - Uses --umbilicus (PR #2912 Exception 1) inward radial unit vectors r_hat(z, y, x) to lock
    100% recto normal orientation (dot(n, r_hat) > 0) and canonical (u_circ, v_axial, d_normal) frames.
  - Resamples crop-local 32-slice CDF-matched single-sheet tangent slabs for whitelisted Reader-v4 / Reader-v3.
  - Splats back to 3D via 1.5-vx directional normal-NMS (eliminating cross-sheet bleed) and fuses
    calibrated logits with an MIT stos-9um 3D checkpoint (single model or 3-seed ensemble manifest).
  - Enforces 0% overlap with the highest-z 1/3 reserved zones across all 13 grand-prize-2027 volumes
    and exports training_regions_manifest.json.
  - Supports PR #2877 PHerc0841 & PHerc1447 quantitative evaluation hooks, --dry-run, and --mock-smoke.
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
import hashlib
import json
import math
from pathlib import Path
import shutil
import tarfile
import tempfile
import time
from typing import Any, Sequence

PROJECT_SUBPATH = Path("projects") / "05_p3_recto_stos"
BUNDLE_TAR_FILENAME = "p3_bundle.tar.gz"


def _log(msg: str) -> None:
    print(f"[p3-crop-bridge] {msg}", file=sys.stderr, flush=True)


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


def _atomic_write_json(path: Path, payload: Any) -> None:
    if _is_windows_colab_path(path):
        raise ValueError(f"Refusing Linux Colab output path on Windows: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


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
    for cand in (
        here.parent / "src",
        runtime_dir / "vesuvius-3d-recto-stos" / "src",
        ws_guess / "vesuvius-3d-recto-stos" / "src",
    ):
        if (cand / "recto_stos" / "crop_recto_bridge.py").is_file():
            selected_src = cand.resolve()
            break
    if selected_src is None:
        raise FileNotFoundError("Could not locate recto_stos/crop_recto_bridge.py in workspace or p3_bundle.tar.gz")
    if str(selected_src) not in sys.path:
        sys.path.insert(0, str(selected_src))
    for aux_src in (selected_src.parent / "colab_jobs", here):
        if aux_src.is_dir() and str(aux_src.resolve()) not in sys.path:
            sys.path.append(str(aux_src.resolve()))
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


def _write_prob_tiff_u8(path: Path, prob_dhw: Any) -> Path:
    import numpy as np
    from recto_stos.streaming_volume_io import stream_write_bigtiff_u8

    if _is_windows_colab_path(path):
        raise ValueError(f"Refusing Linux Colab output path on Windows: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    u8 = np.clip(np.rint(np.asarray(prob_dhw, dtype=np.float32) * 255.0), 0.0, 255.0).astype(np.uint8)
    return stream_write_bigtiff_u8(path, u8, bigtiff=True, compression="zlib")


def _build_synthetic_double_wrap_volume() -> tuple[Any, Any, Any, Any, Any]:
    """Construct a synthetic 3D scroll subvolume with two tightly spaced wraps and recto-only ink."""
    import numpy as np
    from recto_stos.crop_recto_bridge import UmbilicusCurve

    d, h, w = 24, 48, 48
    y_c, x_c = 64.0, 24.0
    umb = UmbilicusCurve.from_constant_yx(y_c, x_c, z_min=0.0, z_max=200.0)

    zz, yy, xx = np.meshgrid(
        np.arange(d, dtype=np.float32),
        np.arange(h, dtype=np.float32),
        np.arange(w, dtype=np.float32),
        indexing="ij",
    )
    rad = np.hypot(y_c - yy, x_c - xx)

    # Outer Wrap A: radial shell [41.0, 46.0], inward recto face at r = 41.0 (facing umbilicus r -> 0).
    # Inner Wrap B: radial shell [33.5, 38.5], separated by a 2.5-voxel cleft [38.5, 41.0].
    wrap_a = 1.0 / (1.0 + np.exp((np.abs(rad - 43.5) - 2.4) / 0.45))
    wrap_b = 1.0 / (1.0 + np.exp((np.abs(rad - 36.0) - 2.4) / 0.45))
    base_ct = 30.0 + 150.0 * np.maximum(wrap_a, wrap_b)

    # Synthetic high-contrast ink strokes localized exclusively on Wrap A's inward recto face (r ~ 41.0).
    stroke_pattern = ((zz >= 6) & (zz <= 18) & (((xx.astype(np.int32) // 4) % 2) == 0)).astype(np.float32)
    ink_shell = np.exp(-0.5 * ((rad - 41.0) / 0.7) ** 2) * stroke_pattern
    ct_u8 = np.clip(np.rint(base_ct + 65.0 * ink_shell), 1, 255).astype(np.uint8)

    # Build evaluation surface queries on Wrap A's recto face for PHerc0841 / PHerc1447 hook smoke test.
    q_xs = np.linspace(12.0, 36.0, 13, dtype=np.float32)
    q_zs = np.linspace(4.0, 20.0, 9, dtype=np.float32)
    zg, xg = np.meshgrid(q_zs, q_xs, indexing="ij")
    yg = y_c - np.sqrt(np.maximum(41.0**2 - (x_c - xg) ** 2, 1.0))
    pts_zyx = np.stack([zg.ravel(), yg.ravel(), xg.ravel()], axis=-1).astype(np.float32)
    raw_n = np.stack([np.zeros_like(zg.ravel()), (y_c - yg.ravel()), (x_c - xg.ravel())], axis=-1)
    _, _, nrm_zyx = umb.orient_recto_normals_and_frame(pts_zyx, raw_n)
    labels = ((pts_zyx[:, 0] >= 6.0) & (pts_zyx[:, 0] <= 18.0) & (((pts_zyx[:, 2].astype(np.int32) // 4) % 2) == 0)).astype(
        np.float32
    )
    return ct_u8, umb, pts_zyx, nrm_zyx, labels


def run_dry_run(args: argparse.Namespace, boot_info: dict[str, Any]) -> dict[str, Any]:
    from recto_stos.crop_recto_bridge import (
        DEFAULT_NORMAL_NMS_RADIUS_VOX,
        GP2027_RESERVED_VOLUME_SPECS,
        UmbilicusCurve,
        default_stos9um_training_regions,
        validate_bridge_crop_shape,
        validate_training_region_non_reserved,
    )
    from recto_stos.infer_3d_crop import MAX_PRIZE_CROP_UM

    vox_um = float(args.voxel_um)
    max_side = min(256, int(math.floor(MAX_PRIZE_CROP_UM / vox_um)))
    side = max_side if args.crop_side is None else int(args.crop_side)
    crop_um = validate_bridge_crop_shape((side, side, side), vox_um)

    regions = default_stos9um_training_regions()
    validated = [validate_training_region_non_reserved(r) for r in regions]

    # Verify the reserved-zone firewall actively rejects top-1/3 coordinates across all 13 GP-2027 volumes.
    blocked_count = 0
    for spec in GP2027_RESERVED_VOLUME_SPECS.values():
        try:
            validate_training_region_non_reserved(
                {
                    "scroll_id": spec.scroll_id,
                    "volume_id": spec.volume_id,
                    "voxel_size_um": spec.voxel_size_um,
                    "z_min_l0": float(spec.reserved_z_start_l0),
                    "z_max_l0": float(spec.reserved_z_start_l0 + 16),
                }
            )
        except ValueError:
            blocked_count += 1
    if blocked_count != len(GP2027_RESERVED_VOLUME_SPECS):
        raise RuntimeError(
            f"Reserved-zone self-check failed: blocked {blocked_count}/{len(GP2027_RESERVED_VOLUME_SPECS)}"
        )

    umb_status = "not_supplied"
    if args.umbilicus:
        umb = UmbilicusCurve.load(args.umbilicus)
        umb_status = f"loaded_{umb.z_l0.size}_pts"

    return {
        "status": "dry_run_ok",
        "pr2912_compliant": True,
        "voxel_um": vox_um,
        "crop_side_vox": side,
        "crop_extents_um": list(crop_um),
        "normal_nms_radius_vox": float(args.normal_nms_radius or DEFAULT_NORMAL_NMS_RADIUS_VOX),
        "umbilicus_status": umb_status,
        "gp2027_reserved_volumes_verified": blocked_count,
        "default_training_regions_validated": len(validated),
        "runtime": boot_info,
    }


def run_mock_smoke(args: argparse.Namespace, boot_info: dict[str, Any]) -> dict[str, Any]:
    import torch
    from recto_stos.crop_recto_bridge import (
        Local3DStem2DUNet,
        default_stos9um_training_regions,
        evaluate_bridge_on_pherc0841_and_pherc1447,
        export_training_regions_manifest,
        infer_bridge_volume_z_roi,
    )
    from recto_stos.train_stos_9um import StosNet, stos_config

    torch.manual_seed(1337)
    ct_u8, umb, pts_zyx, nrm_zyx, labels = _build_synthetic_double_wrap_volume()

    # Tiny deterministic Local3DStem2DUNet + StosNet models for offline end-to-end verification.
    tiny_reader = Local3DStem2DUNet(
        input_depth=17,
        stem_channels=4,
        features_per_stage=(8, 16),
        n_blocks_per_stage=(1, 1),
        strides=(1, 2),
    ).eval()
    # Bias final 1x1 head positively toward high center-slice contrast so synthetic ink strokes score higher.
    with torch.no_grad():
        tiny_reader.network.task_heads["ink"].bias.fill_(0.25)

    tiny_stos = StosNet(
        stos_config(
            widths=(4, 8, 8, 16, 16, 16),
            blocks=(1, 1, 1, 1, 1, 1),
            field_width=8,
            field_stride=4,
            view_side=32,
        )
    ).eval()

    with tempfile.TemporaryDirectory(prefix="p3_bridge_smoke_") as tmp_dir:
        tmp_p = Path(tmp_dir)
        manifest_path = tmp_p / "training_regions_manifest.json"
        manifest = export_training_regions_manifest(
            default_stos9um_training_regions(),
            manifest_path,
        )

        prob_dhw = infer_bridge_volume_z_roi(
            ct_u8,
            umbilicus=umb,
            z_roi=(0, ct_u8.shape[0]),
            voxel_um=9.366,
            crop_side=24,
            reader_models=[tiny_reader],
            stos_models=[tiny_stos],
            normal_nms_radius_vox=1.5,
            device="cpu",
        )
        tif_out = _write_prob_tiff_u8(tmp_p / "mock_bridge_prob.tif", prob_dhw)

        seg_fixture = [{"segment_id": "mock_w00", "points_zyx": pts_zyx, "normals_zyx": nrm_zyx, "labels": labels}]
        bench = evaluate_bridge_on_pherc0841_and_pherc1447(
            pherc0841_segments=seg_fixture,
            pherc1447_segments=seg_fixture,
            pherc0841_umbilicus=umb,
            pherc1447_umbilicus=umb,
            pherc0841_volume=ct_u8,
            pherc1447_volume=ct_u8,
            reader_models=[tiny_reader],
            stos_models=[tiny_stos],
            crop_side=24,
            device="cpu",
        )

        return {
            "status": "mock_smoke_ok",
            "pr2912_compliant": True,
            "prob_shape": list(prob_dhw.shape),
            "prob_max": round(float(prob_dhw.max()), 5),
            "prob_nonzero_fraction": round(float((prob_dhw > 0.0).mean()), 5),
            "manifest_verified_zero_overlap": bool(manifest["verified_zero_reserved_overlap"]),
            "manifest_gp2027_count": int(manifest["gp2027_reserved_volume_count"]),
            "tiff_bytes": int(tif_out.stat().st_size),
            "benchmarks_evaluated": sorted(bench["scrolls"].keys()),
            "pherc0841_bleed": bench["scrolls"]["PHerc0841"]["off_recto_bleed_fraction"],
            "pherc1447_bleed": bench["scrolls"]["PHerc1447"]["off_recto_bleed_fraction"],
            "runtime": boot_info,
        }


def _render_pherc0841_public_showcase(
    *,
    eval_dir: Path,
    scratch_root: Path,
    vol_0841: Any,
    umb_0841: Any,
    reader_models: list[Any],
    stos_models: list[Any],
    stos_meta: dict[str, Any],
    sheet_extractor: str,
    foliation_step_vox: float,
    normal_nms_radius: float,
    weight_25d: float,
    weight_3d: float,
    device: str,
) -> dict[str, Any]:
    """Render public PHerc0841 before/after showcase PNGs and a compliant <= 2.4 mm 3D TIFF sample."""
    import numpy as np
    import PIL.Image as Image
    from scipy import ndimage
    import tifffile
    from recto_stos.crop_recto_bridge import infer_crop_bridge_3d
    from recto_stos.eval_benchmark import (
        PHERC0841_VOXEL_UM,
        evaluate_surface_slab_auc_and_bleed,
        sample_tifxyz_centered_grid,
    )

    demo_dir = eval_dir / "public_demo"
    demo_dir.mkdir(parents=True, exist_ok=True)
    cache_root = scratch_root / "eval_cache"
    showcase_specs = [
        ("20260220213127", "eval_PHerc0841_20260220213127", 2800, 2600),
        ("20260221022814", "eval_PHerc0841_20260221022814", 1100, 2600),
    ]
    rows: list[np.ndarray] = []
    panel_metrics: list[dict[str, Any]] = []
    sample_tif_written: str | None = None

    for sid, tkey, y0, x0 in showcase_specs:
        tdir = cache_root / "tifxyz" / tkey
        lbl_p = cache_root / "inklabels" / f"{sid}.png"
        tm_p = cache_root / "train_masks" / f"{sid}.png"
        if not (tdir.is_dir() and (tdir / "x.tif").is_file() and lbl_p.is_file()):
            continue
        xyz = np.stack([tifffile.imread(tdir / f"{c}.tif").astype(np.float64) for c in ("x", "y", "z")], axis=-1)
        with Image.open(lbl_p) as im_l:
            mask = np.asarray(im_l.convert("L"), dtype=np.uint8)
        if tm_p.is_file():
            with Image.open(tm_p) as im_t:
                tmask = np.asarray(im_t.convert("L"), dtype=np.uint8)
        else:
            tmask = np.full(mask.shape, 255, dtype=np.uint8)

        zyx, nrm, val = sample_tifxyz_centered_grid(xyz, mask.shape, scale_yx=None)
        ev = val & (tmask >= 100)
        y1 = min(mask.shape[0], y0 + 384)
        x1 = min(mask.shape[1], x0 + 384)
        t_zyx = zyx[y0:y1, x0:x1]
        t_nrm = nrm[y0:y1, x0:x1]
        t_ev = ev[y0:y1, x0:x1]
        t_lbl = mask[y0:y1, x0:x1] >= 128
        if not bool(t_ev.any()) or not bool(t_lbl[t_ev].any()):
            continue

        pts = t_zyx[t_ev]
        inw = umb_0841.inward_radial_zyx(pts)
        dot_in = float(np.median((t_nrm[t_ev] * inw).sum(axis=-1)))
        t_nrm_inw = t_nrm * (1.0 if dot_in >= 0.0 else -1.0)

        c0 = np.floor(pts.mean(axis=0)).astype(int) - 128
        cube256 = vol_0841.read_padded_cube(int(c0[0]), int(c0[1]), int(c0[2]), 256)
        res = infer_crop_bridge_3d(
            cube256,
            crop_origin_zyx=(int(c0[0]), int(c0[1]), int(c0[2])),
            voxel_um=PHERC0841_VOXEL_UM,
            umbilicus=umb_0841,
            reader_models=reader_models or None,
            stos_models=stos_models or None,
            cdf_lut_256=stos_meta.get("cdf_lut_256"),
            stos_upsample_factor=int(stos_meta.get("upsample_factor", 1)),
            stos_base_pitch_um=float(stos_meta.get("base_pitch_um", 2.40)),
            normal_nms_radius_vox=normal_nms_radius,
            weight_25d=weight_25d,
            weight_3d=weight_3d,
            sheet_extractor=sheet_extractor,
            foliation_step_vox=foliation_step_vox,
            device=device,
        )
        if sample_tif_written is None:
            tif_p = _write_prob_tiff_u8(demo_dir / f"pherc0841_{sid}_bridge_256cube_prob.tif", res.prob_dhw)
            sample_tif_written = str(tif_p)

        loc_hw3 = t_zyx - c0[None, None, :]
        inb_hw = t_ev & np.all((loc_hw3 >= 14) & (loc_hw3 < 242), axis=-1)
        qp, qn, ql = loc_hw3[inb_hw], t_nrm_inw[inb_hw], t_lbl[inb_hw]
        ev28 = evaluate_surface_slab_auc_and_bleed(
            qp,
            qn,
            ql,
            lambda qa: ndimage.map_coordinates(res.prob_dhw, qa.T, order=1, mode="constant", cval=0.0),
            voxel_um=PHERC0841_VOXEL_UM,
            band_half_width_um=28.0,
        )
        ct_surf = np.zeros(t_lbl.shape, dtype=np.float32)
        pred_surf = np.zeros(t_lbl.shape, dtype=np.float32)
        ct_surf[inb_hw] = ndimage.map_coordinates(cube256.astype(np.float32), qp.T, order=1, mode="constant", cval=0.0)
        p28 = np.max(
            [ndimage.map_coordinates(res.prob_dhw, (qp + t * qn).T, order=1, mode="constant", cval=0.0) for t in np.linspace(-3.0, 3.0, 7)],
            axis=0,
        )
        pred_surf[inb_hw] = p28 * 255.0

        row = np.concatenate(
            [
                np.clip(ct_surf, 0.0, 255.0).astype(np.uint8),
                (t_lbl.astype(np.uint8) * 255),
                np.clip(pred_surf, 0.0, 255.0).astype(np.uint8),
            ],
            axis=1,
        )
        seg_png = demo_dir / f"bridge_pherc0841_{sid}_showcase.png"
        Image.fromarray(row, mode="L").save(seg_png)
        rows.append(row)
        panel_metrics.append(
            {
                "segment_id": sid,
                "crop_origin_zyx": [int(c0[0]), int(c0[1]), int(c0[2])],
                "crop_extents_um": list(res.crop_extents_um),
                "point_auc": ev28["point_auc"],
                "band_max_auc": ev28["band_max_auc"],
                "off_recto_bleed_fraction": ev28["off_recto_bleed_fraction"],
                "png": str(seg_png),
            }
        )

    montage_path: str | None = None
    if rows:
        min_w = min(r.shape[1] for r in rows)
        montage = np.concatenate([r[:, :min_w] for r in rows], axis=0)
        mp = demo_dir / "crop_recto_bridge_pherc0841_showcase.png"
        Image.fromarray(montage, mode="L").save(mp)
        montage_path = str(mp)
    return {
        "montage_png": montage_path,
        "sample_256cube_tif": sample_tif_written,
        "panels": panel_metrics,
    }


def _resolve_precomputed_eval_umbilicus(
    explicit_path: str | None,
    default_filename: str,
    boot_info: dict[str, Any],
    drive_project_dir: Path,
    flag_name: str,
) -> Any:
    from recto_stos.crop_recto_bridge import UmbilicusCurve

    if explicit_path:
        return UmbilicusCurve.load(explicit_path)
    src_root = Path(str(boot_info.get("src_root", "")))
    for cand in (
        src_root.parent / "configs" / "umbilicus" / default_filename,
        drive_project_dir / "configs" / "umbilicus" / default_filename,
    ):
        if cand.is_file():
            return UmbilicusCurve.load(cand)
    raise ValueError(
        f"Missing precomputed umbilicus {default_filename}; pass {flag_name} <file> or precompute one "
        "offline via --estimate-umbilicus-out <umbilicus.json> (PR #2912 L222-226 inference firewall)."
    )


def run_estimate_umbilicus_prestep(
    args: argparse.Namespace,
    scratch_root: Path,
    boot_info: dict[str, Any],
) -> dict[str, Any]:
    """Dedicated pre-inference offline step estimating an L0 umbilicus file from --volume."""
    from recto_stos.crop_recto_bridge import UmbilicusCurve
    from recto_stos.infer_3d_crop import VolumeSliceSource

    if not args.volume:
        raise ValueError("--estimate-umbilicus-out requires --volume <zarr-or-tif>")
    out_path = Path(str(args.estimate_umbilicus_out))
    vol = VolumeSliceSource(args.volume, cache_dir=scratch_root / "zarr_chunks")
    umb = UmbilicusCurve.estimate_from_volume_l3(vol, cache_dir=scratch_root / "zarr_l3_cache")
    pts_zyx = [
        [round(float(z), 3), round(float(y), 3), round(float(x), 3)]
        for z, y, x in zip(umb.z_l0, umb.y_l0, umb.x_l0)
    ]
    ctrl_pts = [
        {"x": round(float(x), 3), "y": round(float(y), 3), "z": round(float(z), 3)}
        for z, y, x in zip(umb.z_l0, umb.y_l0, umb.x_l0)
    ]
    payload = {
        "points_zyx": pts_zyx,
        "control_points": ctrl_pts,
        "metadata": {
            "volume": str(args.volume),
            "volume_shape_zyx": [int(v) for v in vol.shape],
            "voxelsize_um": float(args.voxel_um),
            "coordinate_scale": 1.0,
            "coordinate_level": 0,
            "estimator_source": str(umb.source),
            "pr2912_exception": "Exception 1: precomputed umbilicus file supplied from outside the crop",
        },
    }
    _atomic_write_json(out_path, payload)
    return {
        "status": "umbilicus_estimated_ok",
        "pr2912_compliant": True,
        "volume": str(args.volume),
        "umbilicus_out": str(out_path),
        "num_control_points": len(pts_zyx),
        "runtime": boot_info,
    }


def run_production_inference(
    args: argparse.Namespace,
    drive_root: Path,
    scratch_root: Path,
    boot_info: dict[str, Any],
) -> dict[str, Any]:
    from recto_stos.crop_recto_bridge import (
        UmbilicusCurve,
        default_stos9um_training_regions,
        evaluate_bridge_on_pherc0841_and_pherc1447,
        export_training_regions_manifest,
        load_local_tifxyz_eval_segment,
        load_stos_checkpoint_or_ensemble,
        load_whitelisted_25d_reader,
        score_3d_points_with_bridge,
        stream_bridge_volume_z_roi,
    )
    from recto_stos.eval_benchmark import (
        PHERC0009B_VOXEL_UM,
        PHERC0139_VOXEL_UM,
        evaluate_pherc0009b_holdout,
        evaluate_pherc0139_holdout,
    )
    from recto_stos.infer_3d_crop import VolumeSliceSource
    import numpy as np

    dev = _select_device(args.device)
    t0 = time.monotonic()
    project_dir = drive_root / PROJECT_SUBPATH
    eval_dir = project_dir / "eval"
    ckpt_dir = project_dir / "checkpoints"

    manifest_out_path = (
        Path(args.export_training_manifest)
        if args.export_training_manifest
        else (eval_dir / "training_regions_manifest.json")
    )
    regions = default_stos9um_training_regions()
    m_payload = export_training_regions_manifest(
        regions,
        manifest_out_path,
        license_id="MIT",
    )
    manifest_summary: dict[str, Any] | None = {
        "path": str(manifest_out_path),
        "num_training_regions": m_payload["num_training_regions"],
        "verified_zero_reserved_overlap": m_payload["verified_zero_reserved_overlap"],
    }
    _log(f"Exported PR #2912 training manifest -> {manifest_out_path}")

    reader_models = []
    reader_ids = [tok.strip() for tok in str(args.reader_models or "").split(",") if tok.strip()]
    weights_cache = scratch_root / "reader_weights"
    for rid in reader_ids:
        if rid.lower() == "none":
            continue
        mdl, _ = load_whitelisted_25d_reader(rid, cache_dir=weights_cache, device=dev)
        reader_models.append(mdl)
        _log(f"Loaded 2.5D reader model: {rid}")

    resolved_stos_ckpt: Path | None = Path(args.stos_ckpt) if args.stos_ckpt else None
    if resolved_stos_ckpt is None and not bool(args.no_stos_auto):
        for cand_ckpt in (ckpt_dir / "stos-9um-v2-ensemble.json", ckpt_dir / "stos-9um-v1.pt"):
            if cand_ckpt.is_file() and cand_ckpt.stat().st_size > 0:
                resolved_stos_ckpt = cand_ckpt
                break

    stos_models = []
    stos_meta: dict[str, Any] = {}
    if resolved_stos_ckpt is not None:
        stos_models, stos_meta = load_stos_checkpoint_or_ensemble(
            resolved_stos_ckpt,
            device=dev,
        )
        _log(f"Loaded stos-9um model(s) from {resolved_stos_ckpt} (n={len(stos_models)})")

    if not reader_models and not stos_models:
        raise ValueError("At least one of --reader-models or --stos-ckpt must be supplied for inference")

    infer_summary: dict[str, Any] | None = None
    if args.volume:
        if not args.umbilicus:
            raise ValueError(
                "--umbilicus is required for <= 2.5 mm crop inference (PR #2912 L222-226 firewall: "
                "crop inference cannot estimate an umbilicus by reading whole-volume slices outside the crop). "
                "Precompute an umbilicus file offline first with --estimate-umbilicus-out <umbilicus.json> "
                "or supply a precomputed umbilicus file via --umbilicus <path>."
            )
        vol = VolumeSliceSource(args.volume, cache_dir=scratch_root / "zarr_chunks")
        umb = UmbilicusCurve.load(args.umbilicus)
        z0 = 0 if args.z_min is None else int(args.z_min)
        z1 = min(z0 + 256, vol.shape[0]) if args.z_max is None else int(args.z_max)
        yx_bounds = tuple(int(v) for v in args.yx_bounds) if args.yx_bounds is not None else None

        if args.output_tif and _is_windows_colab_path(Path(args.output_tif)):
            raise ValueError(f"Refusing Linux Colab output path on Windows: {args.output_tif}")
        if args.output_zarr and _is_windows_colab_path(Path(args.output_zarr)):
            raise ValueError(f"Refusing Linux Colab output path on Windows: {args.output_zarr}")

        t_zroi_0 = time.monotonic()
        stream_stats = stream_bridge_volume_z_roi(
            vol,
            umbilicus=umb,
            z_roi=(z0, z1),
            voxel_um=float(args.voxel_um),
            yx_bounds=yx_bounds,
            crop_side=args.crop_side,
            step=args.step,
            reader_models=reader_models or None,
            stos_models=stos_models or None,
            surface_m7_source=args.surface_m7_volume,
            cdf_lut_256=stos_meta.get("cdf_lut_256"),
            stos_upsample_factor=int(stos_meta.get("upsample_factor", 1)),
            stos_base_pitch_um=float(stos_meta.get("base_pitch_um", 2.40)),
            normal_nms_radius_vox=float(args.normal_nms_radius),
            weight_25d=float(args.weight_25d),
            weight_3d=float(args.weight_3d),
            sheet_extractor=str(args.sheet_extractor),
            foliation_step_vox=float(args.foliation_step),
            foliation_axes=str(args.foliation_axes),
            depth_offsets=args.depth_offsets,
            reader_weights=args.reader_weights or None,
            leaf_batch_size=int(args.leaf_batch_size),
            global_grid=bool(args.global_grid),
            output_tif=Path(args.output_tif) if args.output_tif else None,
            output_zarr=Path(args.output_zarr) if args.output_zarr else None,
            overwrite_zarr=True,
            scratch_dir=scratch_root / "zroi_stream",
            device=dev,
        )
        zroi_elapsed_s = max(time.monotonic() - t_zroi_0, 1e-6)
        vol_mm3 = (
            float(stream_stats.output_shape[0])
            * float(stream_stats.output_shape[1])
            * float(stream_stats.output_shape[2])
            * ((float(args.voxel_um) / 1000.0) ** 3)
        )
        infer_summary = {
            "volume": str(args.volume),
            "umbilicus_source": umb.source,
            "z_roi": [z0, z1],
            "yx_bounds": list(yx_bounds) if yx_bounds is not None else None,
            "output_shape": list(stream_stats.output_shape),
            "volume_mm3": round(vol_mm3, 4),
            "elapsed_s": round(zroi_elapsed_s, 3),
            "throughput_mm3_per_min": round(vol_mm3 / (zroi_elapsed_s / 60.0), 4),
            "prob_max": stream_stats.prob_max,
            "prob_p995": stream_stats.prob_p995,
            "tiles_evaluated": stream_stats.tiles_evaluated,
            "used_disk_memmap": stream_stats.used_disk_memmap,
            "sheet_extractor": str(args.sheet_extractor),
            "foliation_step_vox": float(args.foliation_step),
            "foliation_axes": str(args.foliation_axes),
        }
        if args.output_tif:
            infer_summary["output_tif"] = str(Path(args.output_tif))
        if args.output_zarr:
            infer_summary["output_zarr"] = str(Path(args.output_zarr))
        if args.report_name:
            zroi_report = eval_dir / f"{str(args.report_name).strip()}.json"
            _atomic_write_json(zroi_report, infer_summary)
            infer_summary["report_json"] = str(zroi_report)

    eval_summary: dict[str, Any] | None = None
    showcase_summary: dict[str, Any] | None = None
    run_default_slot3_eval = (
        not args.volume
        and not args.eval_pherc0841_segments_dir
        and not args.eval_pherc1447_segments_dir
    )
    if args.eval_pherc0841_segments_dir or args.eval_pherc1447_segments_dir or run_default_slot3_eval:
        segs_0841 = None
        vol_0841: Any | None = None
        eval_bundles: dict[str, Any] = {}
        umb_0841 = (
            _resolve_precomputed_eval_umbilicus(
                args.pherc0841_umbilicus,
                "PHerc0841__20250821151531.json",
                boot_info,
                project_dir,
                "--pherc0841-umbilicus",
            )
            if (args.pherc0841_umbilicus or args.eval_pherc0841_segments_dir or run_default_slot3_eval)
            else None
        )
        if args.eval_pherc0841_segments_dir:
            sdir = Path(args.eval_pherc0841_segments_dir)
            segs_0841 = [
                load_local_tifxyz_eval_segment(p, umbilicus=umb_0841)
                for p in sorted(sdir.iterdir())
                if p.is_dir() and (p / "x.tif").is_file()
            ]
        elif run_default_slot3_eval:
            here = Path(__file__).resolve().parent
            for mod_dir in (
                here,
                scratch_root / "p3_runtime" / "vesuvius-3d-recto-stos" / "colab_jobs",
                project_dir,
            ):
                if mod_dir.is_dir() and str(mod_dir) not in sys.path:
                    sys.path.insert(0, str(mod_dir))
            import importlib

            s2_mod = importlib.import_module("p3_eval_io")
            if hasattr(s2_mod, "ensure_colab_eval_dependencies"):
                s2_mod.ensure_colab_eval_dependencies(install_missing=bool(args.install_missing_deps))
            eval_bundles = s2_mod._load_benchmark_suite(scratch_root=scratch_root, eval_overrides={})
            segs_0841, vol_0841 = eval_bundles["pherc0841"]

        segs_1447 = None
        umb_1447 = UmbilicusCurve.load(args.pherc1447_umbilicus) if args.pherc1447_umbilicus else None
        cand_1447_dir = (
            Path(args.eval_pherc1447_segments_dir)
            if args.eval_pherc1447_segments_dir
            else (project_dir / "eval_segments" / "PHerc1447")
        )
        if cand_1447_dir.is_dir():
            if umb_1447 is None:
                umb_1447 = _resolve_precomputed_eval_umbilicus(
                    None,
                    "PHerc1447__20250521151220.json",
                    boot_info,
                    project_dir,
                    "--pherc1447-umbilicus",
                )
            segs_1447 = [
                load_local_tifxyz_eval_segment(p, umbilicus=umb_1447)
                for p in sorted(cand_1447_dir.iterdir())
                if p.is_dir() and (p / "x.tif").is_file()
            ] or None

        eval_summary = evaluate_bridge_on_pherc0841_and_pherc1447(
            pherc0841_segments=segs_0841,
            pherc1447_segments=segs_1447,
            pherc0841_umbilicus=umb_0841,
            pherc1447_umbilicus=umb_1447,
            pherc0841_volume=vol_0841,
            reader_models=reader_models or None,
            stos_models=stos_models or None,
            cdf_lut_256=stos_meta.get("cdf_lut_256"),
            stos_upsample_factor=int(stos_meta.get("upsample_factor", 1)),
            stos_base_pitch_um=float(stos_meta.get("base_pitch_um", 2.40)),
            normal_nms_radius_vox=float(args.normal_nms_radius),
            weight_25d=float(args.weight_25d),
            weight_3d=float(args.weight_3d),
            crop_side=args.crop_side,
            step=args.step,
            sheet_extractor=str(args.sheet_extractor),
            foliation_step_vox=float(args.foliation_step),
            foliation_axes=str(args.foliation_axes),
            depth_offsets=args.depth_offsets,
            reader_weights=args.reader_weights or None,
            leaf_batch_size=int(args.leaf_batch_size),
            global_grid=bool(args.global_grid),
            device=dev,
        )
        eval_summary["config"] = {
            "reader_models": reader_ids,
            "reader_weights": args.reader_weights or None,
            "depth_offsets": args.depth_offsets,
            "leaf_batch_size": int(args.leaf_batch_size),
            "global_grid": bool(args.global_grid),
            "stos_ckpt": str(resolved_stos_ckpt) if resolved_stos_ckpt is not None else None,
            "sheet_extractor": str(args.sheet_extractor),
            "foliation_step_vox": float(args.foliation_step),
            "foliation_axes": str(args.foliation_axes),
            "normal_nms_radius_vox": float(args.normal_nms_radius),
            "weight_25d": float(args.weight_25d),
            "weight_3d": float(args.weight_3d),
            "pherc0841_umbilicus_source": umb_0841.source if umb_0841 is not None else None,
        }

        if bool(args.eval_multi_scroll) and eval_bundles:
            for b_key, s_label, vox_u, eval_fn, umb_fname in (
                ("pherc0139", "PHerc0139_holdout", PHERC0139_VOXEL_UM, evaluate_pherc0139_holdout, "PHerc0139__20250728140407.json"),
                ("pherc0009b", "PHerc0009B_holdout", PHERC0009B_VOXEL_UM, evaluate_pherc0009b_holdout, "PHerc0009B__20250521125136.json"),
            ):
                if b_key not in eval_bundles:
                    continue
                b_segs, b_vol = eval_bundles[b_key]
                b_umb = _resolve_precomputed_eval_umbilicus(
                    None,
                    umb_fname,
                    boot_info,
                    project_dir,
                    "--umbilicus",
                )
                _log(f"Evaluating {s_label} (umbilicus={b_umb.source}, n_segs={len(b_segs)})")

                def _score_extra(q_pts: np.ndarray, _vol=b_vol, _umb=b_umb, _vu=vox_u) -> np.ndarray:
                    return score_3d_points_with_bridge(
                        q_pts,
                        volume_source=_vol,
                        umbilicus=_umb,
                        voxel_um=_vu,
                        crop_side=args.crop_side,
                        step=args.step,
                        reader_models=reader_models or None,
                        stos_models=stos_models or None,
                        cdf_lut_256=stos_meta.get("cdf_lut_256"),
                        stos_upsample_factor=int(stos_meta.get("upsample_factor", 1)),
                        stos_base_pitch_um=float(stos_meta.get("base_pitch_um", 2.40)),
                        normal_nms_radius_vox=float(args.normal_nms_radius),
                        weight_25d=float(args.weight_25d),
                        weight_3d=float(args.weight_3d),
                        sheet_extractor=str(args.sheet_extractor),
                        foliation_step_vox=float(args.foliation_step),
                        foliation_axes=str(args.foliation_axes),
                        depth_offsets=args.depth_offsets,
                        reader_weights=args.reader_weights or None,
                        leaf_batch_size=int(args.leaf_batch_size),
                        global_grid=bool(args.global_grid),
                        device=dev,
                    )

                eval_summary["scrolls"][s_label] = eval_fn(b_segs, score_points_fn=_score_extra)

        if bool(args.render_public_showcase) and vol_0841 is not None and umb_0841 is not None:
            showcase_summary = _render_pherc0841_public_showcase(
                eval_dir=eval_dir,
                scratch_root=scratch_root,
                vol_0841=vol_0841,
                umb_0841=umb_0841,
                reader_models=reader_models,
                stos_models=stos_models,
                stos_meta=stos_meta,
                sheet_extractor=str(args.sheet_extractor),
                foliation_step_vox=float(args.foliation_step),
                normal_nms_radius=float(args.normal_nms_radius),
                weight_25d=float(args.weight_25d),
                weight_3d=float(args.weight_3d),
                device=dev,
            )
            eval_summary["public_showcase"] = showcase_summary

        report_stem = str(args.report_name or "crop_recto_25d_bridge_benchmark").strip()
        report_out = eval_dir / f"{report_stem}.json"
        _atomic_write_json(report_out, eval_summary)
        md_lines = [
            f"# {report_stem} (PR #2912 <= 2.5 mm, Poisson Foliation + 1.5-vx Normal-Peak NMS)",
            "",
            "| Scroll | Voxel (um) | Point AUC | Band-Max AUC | Off-Recto Bleed | Bleed < 0.10 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for skey, sdoc in sorted(eval_summary.get("scrolls", {}).items()):
            pa = sdoc.get("mean_point_auc")
            ba = sdoc.get("band_max_auc")
            bl = sdoc.get("off_recto_bleed_fraction")
            pa_s = f"{float(pa):.4f}" if isinstance(pa, (int, float)) else "n/a"
            ba_s = f"{float(ba):.4f}" if isinstance(ba, (int, float)) else "n/a"
            bl_s = f"{float(bl):.4f}" if isinstance(bl, (int, float)) else "n/a"
            md_lines.append(
                f"| `{skey}` | {float(sdoc.get('voxel_um', 0.0)):.3f} | {pa_s} | {ba_s} | {bl_s} | "
                f"{bool(sdoc.get('passes_bleed_target', False))} |"
            )
        report_md = eval_dir / f"{report_stem}.md"
        report_md.parent.mkdir(parents=True, exist_ok=True)
        report_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return {
        "status": "ok",
        "device": dev,
        "elapsed_s": round(time.monotonic() - t0, 3),
        "training_manifest": manifest_summary,
        "inference": infer_summary,
        "evaluation": eval_summary,
        "public_showcase": showcase_summary,
        "runtime": boot_info,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="PR #2912 <= 2.5 mm CropRecto25DBridge inference & benchmark runner.")
    p.add_argument("--drive-root", type=str, default=None)
    p.add_argument("--scratch-root", type=str, default=None)
    p.add_argument("--volume", type=str, default=None, help="Input OME-Zarr path/URL or 3D TIFF volume.")
    p.add_argument("--umbilicus", type=str, default=None, help="PR #2912 Exception 1 umbilicus JSON/CSV/TXT path (required for --volume inference).")
    p.add_argument(
        "--estimate-umbilicus-out",
        type=str,
        default=None,
        help="Offline pre-step: estimate L0 umbilicus JSON from --volume and exit without running crop inference.",
    )
    p.add_argument("--z-min", type=int, default=None)
    p.add_argument("--z-max", type=int, default=None)
    p.add_argument("--yx-bounds", type=int, nargs=4, default=None, metavar=("Y0", "Y1", "X0", "X1"))
    p.add_argument("--voxel-um", type=float, default=9.362)
    p.add_argument("--crop-side", type=int, default=None, help="Single-crop side in voxels (<= 2.5 mm).")
    p.add_argument("--step", type=int, default=None, help="Overlap-blending stride in voxels.")
    p.add_argument("--stos-ckpt", type=str, default=None, help="stos-9um .pt or v2-ensemble.json path.")
    p.add_argument("--no-stos-auto", action="store_true", help="Do not auto-load Drive stos-9um checkpoints.")
    p.add_argument("--reader-models", type=str, default="reader-v4,reader-v3")
    p.add_argument("--reader-weights", type=str, default="", help="Optional comma-separated reader weights (e.g. '0.75,0.25').")
    p.add_argument("--depth-offsets", type=str, default="0", help="Comma-separated normal depth-jitter offsets (e.g. '-2,0,2').")
    p.add_argument("--leaf-batch-size", type=int, default=32, help="Max GPU batch size for batched 2.5D foliation leaves.")
    p.add_argument("--global-grid", action="store_true", help="Align tile starts to whole-volume global lattice.")
    p.add_argument("--surface-m7-volume", type=str, default=None)
    p.add_argument("--sheet-extractor", type=str, default="auto", choices=("auto", "poisson_foliation", "nms_charts"))
    p.add_argument("--foliation-step", type=float, default=4.0, help="Poisson foliation leaf spacing in voxels.")
    p.add_argument(
        "--foliation-axes",
        type=str,
        default="auto",
        choices=("auto", "single", "dual", "triple", "legacy"),
        help="Multi-axis foliation solver mode for curved inner wraps.",
    )
    p.add_argument(
        "--install-missing-deps",
        action="store_true",
        help="Opt-in runtime pip install for missing optional Colab eval wheels.",
    )
    p.add_argument("--normal-nms-radius", type=float, default=1.5)
    p.add_argument("--weight-25d", type=float, default=0.65)
    p.add_argument("--weight-3d", type=float, default=0.35)
    p.add_argument("--output-tif", type=str, default=None)
    p.add_argument("--output-zarr", type=str, default=None)
    p.add_argument("--export-training-manifest", type=str, default=None)
    p.add_argument("--eval-pherc0841-segments-dir", type=str, default=None)
    p.add_argument("--eval-pherc1447-segments-dir", type=str, default=None)
    p.add_argument("--pherc0841-umbilicus", type=str, default=None)
    p.add_argument("--pherc1447-umbilicus", type=str, default=None)
    p.add_argument("--eval-multi-scroll", action="store_true", help="Also evaluate PHerc0139 & PHerc0009B holdouts.")
    p.add_argument("--render-public-showcase", action="store_true", help="Save public PHerc0841 showcase PNGs and 3D TIF.")
    p.add_argument("--report-name", type=str, default="crop_recto_25d_bridge_benchmark")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--overrides-json", type=str, default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--mock-smoke", action="store_true")
    return p


def _apply_overrides(args: argparse.Namespace) -> None:
    if not args.overrides_json:
        return
    ov = json.loads(args.overrides_json)
    if not isinstance(ov, dict):
        raise ValueError("--overrides-json must decode to a JSON object")
    for k, v in ov.items():
        attr = k.replace("-", "_")
        if hasattr(args, attr):
            setattr(args, attr, v)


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
    parser = build_arg_parser()
    args = parser.parse_args(_normalize_cli_argv(argv))
    _apply_overrides(args)

    drive_root = resolve_drive_root(args.drive_root)
    scratch_root = resolve_scratch_root(args.scratch_root)
    boot_info = bootstrap_p3_runtime(drive_root, scratch_root)

    if args.dry_run:
        res = run_dry_run(args, boot_info)
    elif args.mock_smoke:
        res = run_mock_smoke(args, boot_info)
    elif args.estimate_umbilicus_out:
        res = run_estimate_umbilicus_prestep(args, scratch_root, boot_info)
    else:
        res = run_production_inference(args, drive_root, scratch_root, boot_info)

    res["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    print(json.dumps(res, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
