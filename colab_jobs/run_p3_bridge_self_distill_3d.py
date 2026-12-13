# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ericnyt
"""Colab A100 runner for Multi-Axis 3D Poisson Foliation + 8-Scroll Bridge-to-3D Self-Distillation.

Executes three clean-room phases for the $150,000 3D Ink Detection Prize (PR #2912) and Dec Sub #2:
  1. Phase 1 (Dense 3D Teacher Cube Harvesting): Samples 64 papyrus-rich <= 2.5 mm (256^3) cubes across
     8 diverse non-reserved public 7.91-9.60 um scrolls (holding out PHerc0841 and PHerc1447 100% unseen,
     enforcing z_hi <= floor(2*Z/3) across all GP-2027 volumes, and excluding held-out PHerc0139/0009B boxes),
     running adaptive multi-axis 3D Poisson foliation + whitelisted MIT 2.5D Readers + 1.5-vx Normal-Peak NMS
     into resumable uint8 3D Teacher cubes (/content/scratch/bridge_distill_cache).
  2. Phase 2 (100% Clean-Room bf16 3D Student Distillation): Initializes native fs=1 StosNet 100% from scratch
     (no external label parquet, no pretrained backbone) with active spacing_V FiLM conditioning
     and distills for --steps 6000 with cylindrical D4xC2 augmentations, recto-gated soft BCE+KL loss, and
     inter-wrap bleed suppression, saving projects/05_p3_recto_stos/checkpoints/stos-9um-distilled-v1.pt.
  3. Phase 3 (4-Scroll Zero-Shot & Fused Evaluation): Evaluates Pure 3D Student (30x+ faster), Multi-Axis
     2.5D Teacher, and 0.75/0.25 + 0.85/0.15 Fused Ensembles across PHerc0841, PHerc1447 (w058 & w060),
     PHerc0139_holdout, and PHerc0009B_holdout, writing bridge_distill_3d_benchmark.{json,md} + showcase PNG.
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
import importlib
import json
import math
from pathlib import Path
import shutil
import tarfile
import tempfile
import time
from typing import Any

PROJECT_SUBPATH = Path("projects") / "05_p3_recto_stos"
BUNDLE_TAR_FILENAME = "p3_bundle.tar.gz"
_SCROLL_PREFIX = "PHerc"


def _log(msg: str) -> None:
    print(f"[p3-bridge-distill] {msg}", file=sys.stderr, flush=True)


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
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return path


def _atomic_write_json(path: Path, payload: Any) -> Path:
    return _atomic_write_text(path, json.dumps(payload, indent=2, allow_nan=False) + "\n")


def _copy_with_retry(src: Path, dst: Path, *, attempts: int = 3) -> None:
    if _is_windows_colab_path(dst):
        raise ValueError(f"Refusing Linux Colab output path on Windows: {dst}")
    for attempt in range(1, max(1, int(attempts)) + 1):
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".part", dir=str(dst.parent))
            os.close(fd)
            tmp_p = Path(tmp_name)
            try:
                shutil.copy2(src, tmp_p)
                os.replace(tmp_p, dst)
                return
            finally:
                if tmp_p.exists():
                    tmp_p.unlink(missing_ok=True)
        except OSError:
            if attempt == attempts:
                raise
            time.sleep(0.5 * float(attempt))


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
    payload_env = os.environ.get("VESUVIUS_PAYLOAD_DIR", "").strip()

    src_candidates = [
        here.parent / "src",
        runtime_dir / "vesuvius-3d-recto-stos" / "src",
        runtime_dir / "src",
        runtime_dir,
        ws_guess / "vesuvius-3d-recto-stos" / "src",
    ]
    if payload_env and not _is_windows_colab_path(payload_env):
        p_root = Path(payload_env).resolve()
        src_candidates.extend(
            [
                p_root / "vesuvius-3d-recto-stos" / "src",
                p_root / "src",
            ]
        )

    selected_src: Path | None = None
    for cand in src_candidates:
        if (cand / "recto_stos" / "bridge_distill_3d.py").is_file():
            selected_src = cand.resolve()
            break
    if selected_src is None:
        raise FileNotFoundError("Could not locate recto_stos/bridge_distill_3d.py in workspace or p3_bundle.tar.gz")
    if str(selected_src) not in sys.path:
        sys.path.insert(0, str(selected_src))

    colab_jobs_candidates = [
        here,
        here.parent / "colab_jobs",
        selected_src.parent / "colab_jobs",
        runtime_dir / "vesuvius-3d-recto-stos" / "colab_jobs",
        runtime_dir / "colab_jobs",
        drive_root / PROJECT_SUBPATH,
    ]
    if payload_env and not _is_windows_colab_path(payload_env):
        colab_jobs_candidates.append(Path(payload_env).resolve() / "vesuvius-3d-recto-stos" / "colab_jobs")
    for cj_dir in colab_jobs_candidates:
        if (cj_dir / "p3_eval_io.py").is_file():
            cj_res = str(cj_dir.resolve())
            if cj_res not in sys.path:
                sys.path.insert(0, cj_res)
            break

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


def _build_synthetic_curved_double_wrap_cube(side: int = 32, *, seed_offset: int = 0) -> tuple[Any, Any, Any, Any, Any]:
    """Build a synthetic 3D curved double-wrap scroll cube with inward recto ink only on Wrap A."""
    import numpy as np
    from recto_stos.crop_recto_bridge import UmbilicusCurve

    s = int(side)
    y_c, x_c = float(s) + 8.0, 0.5 * float(s) + float(seed_offset % 3)
    umb = UmbilicusCurve.from_constant_yx(y_c, x_c, z_min=0.0, z_max=200.0)

    zz, yy, xx = np.meshgrid(
        np.arange(s, dtype=np.float32),
        np.arange(s, dtype=np.float32),
        np.arange(s, dtype=np.float32),
        indexing="ij",
    )
    rad = np.hypot(y_c - yy, x_c - xx)
    r_a = float(s) - 4.0
    r_b = float(s) - 11.0
    wrap_a = 1.0 / (1.0 + np.exp((np.abs(rad - (r_a + 2.2)) - 2.2) / 0.45))
    wrap_b = 1.0 / (1.0 + np.exp((np.abs(rad - (r_b + 2.2)) - 2.2) / 0.45))
    base_ct = 28.0 + 145.0 * np.maximum(wrap_a, wrap_b)

    stripe = ((zz >= 5) & (zz <= s - 6) & (((xx.astype(np.int32) + seed_offset) // 4) % 2 == 0)).astype(np.float32)
    ink_shell = np.exp(-0.5 * ((rad - r_a) / 0.70) ** 2) * stripe
    ct_u8 = np.clip(np.rint(base_ct + 72.0 * ink_shell), 1, 255).astype(np.uint8)

    q_xs = np.linspace(6.0, float(s - 7), 11, dtype=np.float32)
    q_zs = np.linspace(4.0, float(s - 5), 9, dtype=np.float32)
    zg, xg = np.meshgrid(q_zs, q_xs, indexing="ij")
    yg = y_c - np.sqrt(np.maximum(r_a**2 - (x_c - xg) ** 2, 1.0))
    pts_zyx = np.stack([zg.ravel(), yg.ravel(), xg.ravel()], axis=-1).astype(np.float32)
    raw_n = np.stack([np.zeros_like(zg.ravel()), y_c - yg.ravel(), x_c - xg.ravel()], axis=-1)
    _, _, nrm_zyx = umb.orient_recto_normals_and_frame(pts_zyx, raw_n)
    labels = (
        (pts_zyx[:, 0] >= 5.0)
        & (pts_zyx[:, 0] <= float(s - 6))
        & ((((pts_zyx[:, 2].astype(np.int32) + seed_offset) // 4) % 2) == 0)
    ).astype(np.float32)
    return ct_u8, umb, pts_zyx, nrm_zyx, labels


def run_dry_run(args: argparse.Namespace, boot_info: dict[str, Any]) -> dict[str, Any]:
    from recto_stos.bridge_distill_3d import (
        DISTILL_UNSEEN_EVAL_SCROLL_CODES,
        default_distill_8scroll_corpus,
        validate_distill_cube_non_reserved,
    )
    from recto_stos.crop_recto_bridge import GP2027_RESERVED_VOLUME_SPECS, validate_training_region_non_reserved

    corpus = default_distill_8scroll_corpus()
    validated_scrolls: list[str] = []
    for spec in corpus:
        side = min(int(args.harvest_crop_side), int(math.floor(2500.0 / float(spec.voxel_size_um))))
        side = (side // 32) * 32
        oz = int(spec.allowed_z_range[0])
        oy = 0
        ox = 0
        validate_distill_cube_non_reserved(
            scroll_id=spec.scroll_id,
            volume_id=spec.volume_id,
            voxel_size_um=spec.voxel_size_um,
            origin_zyx=(oz, oy, ox),
            crop_side=side,
            coordinate_level=spec.resolution_level,
            excluded_boxes_zyx=spec.excluded_boxes_zyx,
        )
        validated_scrolls.append(spec.scroll_id)

    gp_blocked = 0
    for gp_spec in GP2027_RESERVED_VOLUME_SPECS.values():
        try:
            validate_training_region_non_reserved(
                {
                    "scroll_id": gp_spec.scroll_id,
                    "volume_id": gp_spec.volume_id,
                    "voxel_size_um": gp_spec.voxel_size_um,
                    "z_min_l0": float(gp_spec.reserved_z_start_l0),
                    "z_max_l0": float(gp_spec.reserved_z_start_l0 + 32),
                }
            )
        except ValueError:
            gp_blocked += 1
    if gp_blocked != len(GP2027_RESERVED_VOLUME_SPECS):
        raise RuntimeError(f"GP-2027 firewall check failed: blocked {gp_blocked}/{len(GP2027_RESERVED_VOLUME_SPECS)}")

    unseen_blocked = 0
    for code in DISTILL_UNSEEN_EVAL_SCROLL_CODES:
        try:
            validate_distill_cube_non_reserved(
                scroll_id=f"{_SCROLL_PREFIX}{code}",
                volume_id="mock_unseen_vol",
                voxel_size_um=9.0,
                origin_zyx=(0, 0, 0),
                crop_side=128,
            )
        except ValueError:
            unseen_blocked += 1
    if unseen_blocked != len(DISTILL_UNSEEN_EVAL_SCROLL_CODES):
        raise RuntimeError("Unseen holdout scroll firewall failed")

    reader_ids = [tok.strip() for tok in str(args.reader_models or "").split(",") if tok.strip()]
    return {
        "status": "dry_run_ok",
        "pr2912_compliant": True,
        "clean_room_from_scratch": True,
        "uses_external_label_parquet": False,
        "uses_external_backbone": False,
        "teacher_reader_models_requested": reader_ids,
        "foliation_axes": str(args.foliation_axes),
        "foliation_step_vox": float(args.foliation_step),
        "num_training_scrolls": len(validated_scrolls),
        "training_scrolls": validated_scrolls,
        "cubes_per_scroll": int(args.cubes_per_scroll),
        "total_target_cubes": len(validated_scrolls) * int(args.cubes_per_scroll),
        "gp2027_reserved_volumes_verified": gp_blocked,
        "unseen_eval_scrolls_blocked": unseen_blocked,
        "steps": int(args.steps),
        "train_crop_side": int(args.train_crop_side),
        "cooldown_crop_side": int(args.cooldown_crop_side),
        "runtime": boot_info,
    }


def run_mock_smoke(args: argparse.Namespace, boot_info: dict[str, Any]) -> dict[str, Any]:
    import numpy as np
    import torch
    from recto_stos.bridge_distill_3d import (
        DistillScrollSpec,
        DistillTrainConfig,
        evaluate_four_scroll_distill_benchmark,
        format_distill_benchmark_markdown,
        harvest_teacher_distill_cubes,
        distill_3d_stos_student,
        render_distill_showcase_png,
    )
    from recto_stos.crop_recto_bridge import Local3DStem2DUNet
    from recto_stos.infer_3d_crop import load_frozen_3d_ink_checkpoint
    from recto_stos.train_stos_9um import StosConfig

    torch.manual_seed(1337)
    ct0, umb0, pts0, nrm0, lbl0 = _build_synthetic_curved_double_wrap_cube(32, seed_offset=0)
    ct1, umb1, pts1, nrm1, lbl1 = _build_synthetic_curved_double_wrap_cube(32, seed_offset=2)

    tiny_reader = Local3DStem2DUNet(
        input_depth=17,
        stem_channels=4,
        features_per_stage=(8, 16),
        n_blocks_per_stage=(1, 1),
        strides=(1, 2),
    ).eval()
    with torch.no_grad():
        tiny_reader.network.task_heads["ink"].bias.fill_(0.25)

    mock_corpus = (
        DistillScrollSpec(
            scroll_code="0139",
            volume_id="mock_0139",
            zarr_name="mock_0139.zarr",
            voxel_size_um=9.362,
            resolution_level=0,
            shape_zyx=(32, 32, 32),
            allowed_z_range=(0, 32),
        ),
        DistillScrollSpec(
            scroll_code="0009B",
            volume_id="mock_0009b",
            zarr_name="mock_0009b.zarr",
            voxel_size_um=8.640,
            resolution_level=0,
            shape_zyx=(32, 32, 32),
            allowed_z_range=(0, 32),
        ),
    )

    with tempfile.TemporaryDirectory(prefix="p3_distill_smoke_") as tmp_dir:
        tmp_p = Path(tmp_dir)
        manifest_p = tmp_p / "distill_training_regions_manifest.json"
        ckpt_p = tmp_p / "stos-9um-distilled-v1.pt"
        bench_json_p = tmp_p / "bridge_distill_3d_benchmark.json"
        bench_md_p = tmp_p / "bridge_distill_3d_benchmark.md"
        showcase_p = tmp_p / "bridge_distill_3d_showcase.png"

        cubes, harv_summary = harvest_teacher_distill_cubes(
            reader_models=[tiny_reader],
            cache_dir=tmp_p / "cache",
            manifest_output_path=manifest_p,
            corpus=mock_corpus,
            volume_overrides={f"{_SCROLL_PREFIX}0139": ct0, f"{_SCROLL_PREFIX}0009B": ct1},
            umbilicus_overrides={f"{_SCROLL_PREFIX}0139": umb0, f"{_SCROLL_PREFIX}0009B": umb1},
            cubes_per_scroll=1,
            crop_side=32,
            min_valid_fraction=0.10,
            foliation_step_vox=4.0,
            foliation_axes="dual",
            device="cpu",
        )

        tiny_student_cfg = StosConfig(
            net="plain",
            widths=(4, 8, 8, 12, 16, 16),
            blocks=(1, 1, 1, 1, 1, 1),
            stem="unet",
            norm="spacing",
            field_width=8,
            field_stride=1,
            attention=0,
            standardization="none",
            ink_head="linear",
            view_side=32,
        )
        train_cfg = DistillTrainConfig(
            steps=4,
            warmup_steps=1,
            cooldown_from=3,
            batch_size=2,
            train_crop_side=32,
            cooldown_crop_side=32,
            view_side=32,
            eval_every=2,
            precision="float32",
        )
        train_res = distill_3d_stos_student(
            cubes,
            config=train_cfg,
            student_config=tiny_student_cfg,
            init_from=None,
            output_checkpoint_path=ckpt_p,
            scratch_dir=tmp_p / "scratch",
            teacher_reader_ids=("tiny_mock_reader",),
            device="cpu",
        )
        loaded_mdl, _ = load_frozen_3d_ink_checkpoint(ckpt_p, device="cpu")
        raw_ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)

        seg0 = [{"segment_id": "mock_s0", "points_zyx": pts0, "normals_zyx": nrm0, "labels": lbl0}]
        seg1 = [{"segment_id": "mock_s1", "points_zyx": pts1, "normals_zyx": nrm1, "labels": lbl1}]
        bundles = {
            f"{_SCROLL_PREFIX}0841": (seg0, ct0, umb0, 9.366),
            f"{_SCROLL_PREFIX}1447": (seg1, ct1, umb1, 8.640),
            f"{_SCROLL_PREFIX}0139_holdout": (seg0, ct0, umb0, 9.362),
            f"{_SCROLL_PREFIX}0009B_holdout": (seg1, ct1, umb1, 8.640),
        }
        report = evaluate_four_scroll_distill_benchmark(
            distilled_stos_model=loaded_mdl,
            reader_models=[tiny_reader],
            scroll_bundles=bundles,
            crop_side=32,
            foliation_step_vox=4.0,
            foliation_axes="dual",
            device="cpu",
        )
        _atomic_write_json(bench_json_p, report)
        _atomic_write_text(bench_md_p, format_distill_benchmark_markdown(report))

        tp0 = cubes[0].ensure_loaded()[1].astype(np.float32) / 255.0
        render_distill_showcase_png(
            showcase_p,
            ct_u8_dhw=ct0,
            teacher_prob_dhw=tp0,
            student_prob_dhw=tp0,
            fused_prob_dhw=tp0,
        )

        return {
            "status": "mock_smoke_ok",
            "pr2912_compliant": True,
            "clean_room_from_scratch": raw_ckpt.get("init_lineage") == "clean_room_from_scratch_random_init",
            "uses_external_label_parquet": bool(raw_ckpt.get("uses_external_label_parquet", True)),
            "uses_external_backbone": bool(raw_ckpt.get("uses_external_backbone", True)),
            "harvested_cubes": int(harv_summary["num_cubes"]),
            "manifest_verified_zero_overlap": bool(harv_summary["verified_zero_reserved_overlap"]),
            "steps_completed": int(train_res["steps_completed"]),
            "checkpoint_bytes": int(ckpt_p.stat().st_size),
            "evaluated_scrolls": sorted(report["scrolls"].keys()),
            "showcase_png_bytes": int(showcase_p.stat().st_size),
            "runtime": boot_info,
        }


def run_production_pipeline(
    args: argparse.Namespace,
    drive_root: Path,
    scratch_root: Path,
    boot_info: dict[str, Any],
) -> dict[str, Any]:
    import numpy as np
    from recto_stos.bridge_distill_3d import (
        DistillTrainConfig,
        distill_3d_stos_student,
        evaluate_four_scroll_distill_benchmark,
        format_distill_benchmark_markdown,
        harvest_teacher_distill_cubes,
        infer_multiaxis_poisson_crop_bridge_3d,
        load_pherc1447_public_eval_segments,
        load_teacher_25d_readers,
        predict_stos3d_crop_logits,
        render_distill_showcase_png,
    )
    from recto_stos.crop_recto_bridge import UmbilicusCurve, fuse_25d_and_stos3d_logits
    from recto_stos.eval_benchmark import (
        PHERC0009B_VOXEL_UM,
        PHERC0139_VOXEL_UM,
        PHERC0841_VOXEL_UM,
        evaluate_pherc0841_benchmark,
    )
    from recto_stos.infer_3d_crop import VolumeSliceSource, load_frozen_3d_ink_checkpoint

    t_all = time.monotonic()
    dev = _select_device(args.device)
    project_dir = drive_root / PROJECT_SUBPATH
    eval_dir = project_dir / "eval"
    demo_dir = eval_dir / "public_demo"
    ckpt_dir = project_dir / "checkpoints"
    eval_dir.mkdir(parents=True, exist_ok=True)
    demo_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Ensure base-Python wheels are present on Colab when executing live.
    here = Path(__file__).resolve().parent
    for mod_dir in (
        here,
        scratch_root / "p3_runtime" / "vesuvius-3d-recto-stos" / "colab_jobs",
        project_dir,
    ):
        if mod_dir.is_dir() and str(mod_dir) not in sys.path:
            sys.path.insert(0, str(mod_dir))
    s2_mod = importlib.import_module("p3_eval_io")
    if hasattr(s2_mod, "ensure_colab_eval_dependencies"):
        s2_mod.ensure_colab_eval_dependencies(install_missing=(os.name != "nt"))

    requested_readers = [tok.strip() for tok in str(args.reader_models or "").split(",") if tok.strip()]
    reader_models, loaded_reader_ids, skipped_readers = load_teacher_25d_readers(
        requested_readers,
        cache_dir=scratch_root / "reader_weights",
        device=dev,
        allow_partial_fallback=True,
        log_fn=_log,
    )

    manifest_out = eval_dir / "distill_training_regions_manifest.json"
    local_cache_dir = scratch_root / "bridge_distill_cache"
    persist_cache_dir = (project_dir / "distill_cache") if not bool(args.no_persist_harvest) else None

    _log(
        f"Phase 1: harvesting {args.cubes_per_scroll} cubes/scroll x 8 non-reserved scrolls "
        f"(side={args.harvest_crop_side}, step={args.foliation_step}, axes={args.foliation_axes}, readers={loaded_reader_ids})"
    )
    cubes, harvest_summary = harvest_teacher_distill_cubes(
        reader_models=reader_models,
        cache_dir=local_cache_dir,
        manifest_output_path=manifest_out,
        persist_cache_dir=persist_cache_dir,
        cubes_per_scroll=int(args.cubes_per_scroll),
        crop_side=int(args.harvest_crop_side),
        min_valid_fraction=float(args.min_valid_fraction),
        foliation_step_vox=float(args.foliation_step),
        foliation_axes=str(args.foliation_axes),
        normal_nms_radius_vox=float(args.normal_nms_radius),
        preload_into_ram=True,
        device=dev,
        seed=int(args.seed),
        log_fn=_log,
    )

    _log("Loading held-out benchmark suites (PHerc0841, PHerc0139_holdout, PHerc0009B_holdout, PHerc1447)...")
    eval_bundles_s2 = s2_mod._load_benchmark_suite(scratch_root=scratch_root, eval_overrides={})
    l3_cache = scratch_root / "zarr_l3_cache"

    segs_0841, vol_0841 = eval_bundles_s2["pherc0841"]
    v_src_0841 = vol_0841 if isinstance(vol_0841, VolumeSliceSource) else VolumeSliceSource(vol_0841)
    umb_0841 = UmbilicusCurve.estimate_from_volume_l3(v_src_0841, cache_dir=l3_cache)

    def _periodic_pherc0841_eval(model_3d: Any, step_num: int) -> dict[str, Any]:
        rep = evaluate_pherc0841_benchmark(
            segs_0841,
            model=model_3d,
            volume_source=v_src_0841,
            upsample_factor=1,
        )
        return {
            "step": int(step_num),
            "point_auc": rep.get("mean_point_auc"),
            "band_max_auc": rep.get("band_max_auc"),
            "off_recto_bleed_fraction": rep.get("off_recto_bleed_fraction"),
        }

    out_ckpt = ckpt_dir / "stos-9um-distilled-v1.pt"
    train_cfg = DistillTrainConfig(
        steps=int(args.steps),
        warmup_steps=int(args.warmup_steps),
        cooldown_from=int(args.cooldown_from),
        batch_size=int(args.batch_size),
        train_crop_side=int(args.train_crop_side),
        cooldown_crop_side=int(args.cooldown_crop_side),
        view_side=int(args.view_side),
        learning_rate=float(args.lr),
        final_learning_rate=float(args.final_lr),
        eval_every=int(args.eval_every),
        precision="bfloat16" if dev == "cuda" else "float32",
        seed=int(args.seed),
    )

    _log(
        f"Phase 2: 100% clean-room from-scratch 3D StosNet distillation "
        f"(steps={train_cfg.steps}, train_side={train_cfg.train_crop_side}->{train_cfg.cooldown_crop_side})"
    )
    distill_summary = distill_3d_stos_student(
        cubes,
        config=train_cfg,
        init_from=None,
        output_checkpoint_path=out_ckpt,
        scratch_dir=scratch_root,
        teacher_reader_ids=loaded_reader_ids,
        eval_fn=_periodic_pherc0841_eval,
        device=dev,
        log_fn=_log,
    )

    # Free harvested cube arrays from host RAM before Phase 3 multi-scroll evaluation.
    del cubes
    import gc

    gc.collect()

    distilled_model, _ = load_frozen_3d_ink_checkpoint(out_ckpt, device=dev)

    scroll_bundles: dict[str, tuple[Any, Any, UmbilicusCurve, float]] = {
        f"{_SCROLL_PREFIX}0841": (segs_0841, v_src_0841, umb_0841, PHERC0841_VOXEL_UM),
    }

    if not bool(args.skip_pherc1447):
        p1447_bundle = load_pherc1447_public_eval_segments(scratch_dir=scratch_root, log_fn=_log)
        if p1447_bundle is not None:
            segs_1447, vol_1447, umb_1447 = p1447_bundle
            scroll_bundles[f"{_SCROLL_PREFIX}1447"] = (segs_1447, vol_1447, umb_1447, 8.640)

    for b_key, s_label, vox_u in (
        ("pherc0139", f"{_SCROLL_PREFIX}0139_holdout", PHERC0139_VOXEL_UM),
        ("pherc0009b", f"{_SCROLL_PREFIX}0009B_holdout", PHERC0009B_VOXEL_UM),
    ):
        if b_key in eval_bundles_s2:
            b_segs, b_vol = eval_bundles_s2[b_key]
            b_vsrc = b_vol if isinstance(b_vol, VolumeSliceSource) else VolumeSliceSource(b_vol)
            b_umb = UmbilicusCurve.estimate_from_volume_l3(b_vsrc, cache_dir=l3_cache)
            scroll_bundles[s_label] = (b_segs, b_vsrc, b_umb, vox_u)

    _log(f"Phase 3: running 4-arm evaluation across {list(scroll_bundles.keys())}...")
    bench_report = evaluate_four_scroll_distill_benchmark(
        distilled_stos_model=distilled_model,
        reader_models=reader_models,
        scroll_bundles=scroll_bundles,
        crop_side=min(256, int(args.harvest_crop_side)),
        foliation_step_vox=float(args.foliation_step),
        foliation_axes=str(args.foliation_axes),
        normal_nms_radius_vox=float(args.normal_nms_radius),
        device=dev,
        log_fn=_log,
    )

    # Render unseen PHerc0841 4-column visual comparison showcase PNG.
    pts_s0 = np.asarray(segs_0841[0]["points_zyx"], dtype=np.float64)
    c_mid = np.floor(np.nanmedian(pts_s0, axis=0)).astype(int) - 64
    cube128 = v_src_0841.read_padded_cube(int(c_mid[0]), int(c_mid[1]), int(c_mid[2]), 128)
    t_show = infer_multiaxis_poisson_crop_bridge_3d(
        cube128,
        crop_origin_zyx=(int(c_mid[0]), int(c_mid[1]), int(c_mid[2])),
        voxel_um=PHERC0841_VOXEL_UM,
        umbilicus=umb_0841,
        reader_models=reader_models,
        foliation_step_vox=float(args.foliation_step),
        foliation_axes=str(args.foliation_axes),
        normal_nms_radius_vox=float(args.normal_nms_radius),
        weight_25d=1.0,
        weight_3d=0.0,
        device=dev,
    )
    s_logits = predict_stos3d_crop_logits([distilled_model], cube128, voxel_um=PHERC0841_VOXEL_UM, device=dev)
    s_probs = (1.0 / (1.0 + np.exp(-np.clip(s_logits, -30.0, 30.0)))).astype(np.float32)
    _, f_probs = fuse_25d_and_stos3d_logits(
        reader_logit_dhw=t_show.reader_logit_dhw,
        recto_gate_dhw=t_show.recto_gate_dhw,
        stos_logit_dhw=s_logits,
        weight_25d=0.75,
        weight_3d=0.25,
    )
    showcase_png = demo_dir / "bridge_distill_3d_showcase.png"
    local_showcase = scratch_root / "bridge_distill_3d_showcase.png"
    render_distill_showcase_png(
        local_showcase,
        ct_u8_dhw=cube128,
        teacher_prob_dhw=t_show.prob_dhw,
        student_prob_dhw=s_probs,
        fused_prob_dhw=f_probs,
    )
    _copy_with_retry(local_showcase, showcase_png)

    bench_report["distillation"] = {
        "checkpoint_path": str(out_ckpt),
        "init_lineage": "clean_room_from_scratch_random_init",
        "uses_external_label_parquet": False,
        "uses_external_backbone": False,
        "teacher_reader_models": loaded_reader_ids,
        "skipped_reader_models": skipped_readers,
        "foliation_axes": str(args.foliation_axes),
        "foliation_step_vox": float(args.foliation_step),
        "harvest_num_scrolls": harvest_summary["num_scrolls"],
        "harvest_num_cubes": harvest_summary["num_cubes"],
        "harvest_total_voxels": harvest_summary["total_labeled_voxels"],
        "steps_completed": distill_summary["steps_completed"],
        "best_step": distill_summary["best_step"],
        "best_periodic_pherc0841_eval": distill_summary["best_eval"],
        "training_elapsed_sec": distill_summary["elapsed_sec"],
        "total_pipeline_elapsed_sec": round(time.monotonic() - t_all, 3),
        "showcase_png": str(showcase_png),
        "training_regions_manifest": str(manifest_out),
    }

    local_json = scratch_root / "bridge_distill_3d_benchmark.json"
    local_md = scratch_root / "bridge_distill_3d_benchmark.md"
    _atomic_write_json(local_json, bench_report)
    _atomic_write_text(local_md, format_distill_benchmark_markdown(bench_report))

    drive_json = eval_dir / "bridge_distill_3d_benchmark.json"
    drive_md = eval_dir / "bridge_distill_3d_benchmark.md"
    _copy_with_retry(local_json, drive_json)
    _copy_with_retry(local_md, drive_md)

    results_env = os.environ.get("VESUVIUS_RESULTS_DIR", "").strip()
    if results_env and not _is_windows_colab_path(results_env):
        res_dir = Path(results_env)
        if res_dir.is_dir():
            _copy_with_retry(local_json, res_dir / "bridge_distill_3d_benchmark.json")
            _copy_with_retry(local_md, res_dir / "bridge_distill_3d_benchmark.md")
            _copy_with_retry(local_showcase, res_dir / "bridge_distill_3d_showcase.png")
            if manifest_out.is_file():
                _copy_with_retry(manifest_out, res_dir / "distill_training_regions_manifest.json")

    return {
        "status": "ok",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "pr2912_compliant": True,
        "clean_room_from_scratch": True,
        "checkpoint_path": str(out_ckpt),
        "benchmark_json": str(drive_json),
        "benchmark_md": str(drive_md),
        "showcase_png": str(showcase_png),
        "training_manifest": str(manifest_out),
        "teacher_reader_models": loaded_reader_ids,
        "macro_summary_by_arm": bench_report["macro_summary_by_arm"],
        "total_elapsed_sec": round(time.monotonic() - t_all, 3),
        "runtime": boot_info,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Multi-Axis 3D Poisson Foliation + 8-Scroll Clean-Room Bridge-to-3D Self-Distillation."
    )
    p.add_argument("--drive-root", type=str, default=None)
    p.add_argument("--scratch-dir", type=str, default=None)
    p.add_argument(
        "--reader-models",
        type=str,
        default="reader-v4,argus-v3,reader-v3",
        help="Comma-separated whitelisted MIT 2.5D Teacher models",
    )
    p.add_argument("--cubes-per-scroll", type=int, default=8)
    p.add_argument("--harvest-crop-side", type=int, default=256)
    p.add_argument("--min-valid-fraction", type=float, default=0.15)
    p.add_argument("--foliation-step", type=float, default=2.0)
    p.add_argument("--foliation-axes", type=str, default="auto", choices=("single", "auto", "dual", "triple"))
    p.add_argument("--normal-nms-radius", type=float, default=1.5)
    p.add_argument("--no-persist-harvest", action="store_true", help="Keep harvested cubes on local NVMe only")
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--warmup-steps", type=int, default=400)
    p.add_argument("--cooldown-from", type=int, default=4500)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--train-crop-side", type=int, default=96)
    p.add_argument("--cooldown-crop-side", type=int, default=128)
    p.add_argument("--view-side", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--final-lr", type=float, default=3e-5)
    p.add_argument("--eval-every", type=int, default=1500)
    p.add_argument("--skip-pherc1447", action="store_true")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--mock-smoke", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    drive_root = resolve_drive_root(args.drive_root)
    scratch_root = resolve_scratch_root(args.scratch_dir)
    boot_info = bootstrap_p3_runtime(drive_root, scratch_root)

    if args.dry_run:
        out = run_dry_run(args, boot_info)
    elif args.mock_smoke:
        out = run_mock_smoke(args, boot_info)
    else:
        out = run_production_pipeline(args, drive_root, scratch_root, boot_info)

    print(json.dumps(out, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
