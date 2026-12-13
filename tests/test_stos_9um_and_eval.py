# SPDX-License-Identifier: MIT
"""Unit tests for Slice 4: active-FiLM stos-9um, <=2.5 mm z-ROI inference, and PHerc0841 benchmark."""

from __future__ import annotations

import builtins
import importlib
import json
import os
from pathlib import Path
import re
import symtable
import sys

os.environ["MPLBACKEND"] = "module://matplotlib_inline.backend_inline"
sys.modules["matplotlib_inline"] = type(sys)("matplotlib_inline")
sys.modules["matplotlib_inline.backend_inline"] = type(sys)("matplotlib_inline.backend_inline")

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import numpy as np
import pytest
import torch

import recto_stos
from recto_stos.eval_benchmark import (
    PHERC0841_BENCHMARK_SEGMENTS,
    assert_zero_eval_leakage,
    compute_binary_roc_auc,
    evaluate_pherc0009b_holdout,
    evaluate_pherc0139_holdout,
    evaluate_pherc0841_benchmark,
    evaluate_surface_slab_auc_and_bleed,
    sample_tifxyz_centered_grid,
    score_3d_points_with_stos,
    write_benchmark_report_json,
)
from recto_stos.infer_3d_crop import (
    VolumeSliceSource,
    infer_volume_z_roi,
    main as infer_cli_main,
    validate_3d_crop_side,
    validate_3d_ink_z_roi,
)
from recto_stos.train_stos_9um import (
    CurriculumConfig,
    KillSwitchTriggered,
    Norm,
    ScaleAblationArm,
    StosConfig,
    StosNet,
    build_active_film_stos,
    compute_scribble_query_weights,
    compute_spacing_factor,
    fit_ct_cdf_lut,
    ink_loss,
    load_checkpoint,
    match_ct_cdf,
    run_scale_ablation,
    sample_field_batch,
    save_checkpoint,
    teacher_copy,
    train_stos_9um_curriculum,
)


def _tiny_config(stem: str = "strided", field_stride: int = 4, view_side: int = 32) -> StosConfig:
    return StosConfig(
        net="residual",
        widths=(8, 12, 16, 24, 32, 32),
        blocks=(1, 1, 1, 1, 1, 1),
        stem=stem,
        norm="spacing",
        field_width=16,
        field_stride=field_stride,
        attention=0,
        standardization="none",
        ink_head="linear",
        view_side=view_side,
    )


def test_mplbackend_guard_and_production_param_parity() -> None:
    # Re-run the package import guard: another test module may have imported recto_stos first.
    os.environ["MPLBACKEND"] = "module://matplotlib_inline.backend_inline"
    sys.modules["matplotlib_inline"] = type(sys)("matplotlib_inline")
    importlib.reload(recto_stos)
    assert os.environ.get("MPLBACKEND") == "Agg"
    assert "matplotlib_inline" not in sys.modules
    assert recto_stos.__version__ == "0.1.0"

    # Production scrollprize/stos linear checkpoint has exact 25,572,369 parameters across 319 tensors.
    prod_cfg = StosConfig(
        net="residual",
        widths=(16, 32, 64, 128, 160, 160),
        stem="strided",
        norm="spacing",
        field_width=48,
        field_stride=4,
        ink_head="linear",
        view_side=128,
    )
    prod_model = StosNet(prod_cfg)
    assert sum(p.numel() for p in prod_model.parameters()) == 25_572_369
    assert len(prod_model.state_dict()) == 319


def test_active_spacing_film_identity_delta_and_gradients(tmp_path: Path) -> None:
    assert compute_spacing_factor(2.40) == pytest.approx(1.0)
    assert compute_spacing_factor(9.36) == pytest.approx(3.9)
    assert compute_spacing_factor(9.36, upsample_factor=2.0) == pytest.approx(1.95)
    with pytest.raises(ValueError):
        compute_spacing_factor(0.0)

    cfg = _tiny_config()
    raw_model = StosNet(cfg)
    woken_model, info = build_active_film_stos(cfg, seed=42)
    # Sync base non-FiLM weights so we also test exact cold-init equivalence at spacing_V == 1.0.
    raw_state = raw_model.state_dict()
    woken_state = woken_model.state_dict()
    for k, v in raw_state.items():
        if not k.endswith(".film.2.weight"):
            woken_state[k] = v.clone()
    woken_model.load_state_dict(woken_state, strict=True)
    assert info["woken_film_heads"] > 0

    torch.manual_seed(7)
    ct = torch.rand(2, 32, 32, 32, dtype=torch.float32)
    valid = torch.ones(2, 32, 32, 32, dtype=torch.bool)

    woken_model.eval()
    raw_model.eval()
    with torch.no_grad():
        out_raw_none = raw_model(ct, valid, spacing_V=None)
        out_woken_none = woken_model(ct, valid, spacing_V=None)
        out_woken_one = woken_model(ct, valid, spacing_V=1.0)
        out_woken_9um = woken_model(ct, valid, spacing_V=3.9)

    # 1. Bit-exact identity at spacing_V == 1.0 vs spacing_V == None AND vs untouched upstream init.
    assert torch.equal(out_woken_one, out_woken_none)
    assert torch.equal(out_woken_one, out_raw_none)

    # 2. Strictly non-zero FiLM modulation at native 9.36 um (spacing_V = 3.9).
    delta_9um = float((out_woken_9um - out_woken_one).abs().max().item())
    assert delta_9um > 1e-4

    # 3. Non-zero step-0 gradient into BOTH film[0].weight and film[2].weight at spacing_V = 3.9.
    woken_model.train()
    woken_model.zero_grad(set_to_none=True)
    field_39 = woken_model(ct, valid, spacing_V=torch.tensor([3.9, 3.6]))
    vox = torch.tensor([[[8.0, 8.0, 8.0], [16.0, 16.0, 16.0]], [[12.0, 12.0, 12.0], [20.0, 20.0, 20.0]]])
    feats = sample_field_batch(field_39, vox, cfg.field_stride)
    targets = torch.tensor([1.0, 0.0, 1.0, 0.0])
    loss = ink_loss(woken_model.ink, feats.flatten(0, 1), targets)
    loss.backward()

    film0_grad_norms = []
    film2_grad_norms = []
    for mod in woken_model.modules():
        if isinstance(mod, Norm):
            assert mod.film[0].weight.grad is not None
            assert mod.film[2].weight.grad is not None
            film0_grad_norms.append(float(mod.film[0].weight.grad.abs().max().item()))
            film2_grad_norms.append(float(mod.film[2].weight.grad.abs().max().item()))
    assert max(film0_grad_norms) > 0.0
    assert max(film2_grad_norms) > 0.0

    # 4. Checkpoint save/load round-trip preserves bit-exact spacing_V=1.0 output.
    ckpt_path = tmp_path / "stos_test.pt"
    save_checkpoint(ckpt_path, woken_model, teacher_copy(woken_model), None, update=5)
    reloaded, _ = load_checkpoint(ckpt_path, weights="teacher")
    reloaded.eval()
    with torch.no_grad():
        assert torch.equal(reloaded(ct, valid, spacing_V=1.0), reloaded(ct, valid, spacing_V=None))


def test_cdf_matching_scale_ablation_and_10k_killswitch(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    src_u8 = rng.integers(90, 210, size=(4096,), dtype=np.uint8)
    tgt_u8 = rng.integers(30, 150, size=(4096,), dtype=np.uint8)
    src_u8[:128] = 0
    lut = fit_ct_cdf_lut(src_u8, tgt_u8)
    assert lut.shape == (256,)
    assert lut[0] == 0.0
    assert np.all(np.diff(lut) >= -1e-7)

    cube_u8 = rng.integers(0, 255, size=(2, 32, 32, 32), dtype=np.uint8)
    cube_u8[:, :, :4, :4] = 0
    matched_t = match_ct_cdf(torch.from_numpy(cube_u8), lut)
    assert matched_t.dtype == torch.float32
    assert float(matched_t[:, :, :4, :4].abs().max().item()) == 0.0

    # Verify per-scribble 1/count weighting + bleed upweighting.
    w_q = compute_scribble_query_weights(
        category_Q=np.array([0, 0, 1, 2, 4]),
        scribble_id_Q=np.array([10, 10, 20, 30, 40]),
        recto_bleed_penalty_weight=0.25,
    )
    assert w_q.shape == (5,)
    assert float(w_q.sum().item()) == pytest.approx(1.0, abs=1e-5)
    assert float(w_q[0].item()) == pytest.approx(float(w_q[1].item()))

    # Save a strided fs=4 init checkpoint, then run 3-arm scale ablation (incl. partial transfer to unet fs=1).
    base_cfg = _tiny_config(stem="strided", field_stride=4, view_side=32)
    init_model, _ = build_active_film_stos(base_cfg, seed=11)
    init_ckpt = tmp_path / "init_fs4.pt"
    save_checkpoint(init_ckpt, init_model, teacher_copy(init_model), None, update=10)

    def _batch_gen(_arm: ScaleAblationArm):
        while True:
            yield {
                "ct_VDHW": torch.rand(2, 32, 32, 32),
                "valid_VDHW": torch.ones(2, 32, 32, 32, dtype=torch.bool),
                "voxel_VQ3": torch.rand(2, 6, 3) * 24.0,
                "ink_VQ": torch.tensor([[1.0, 0.0, 1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 1.0, 0.0]]),
                "off_recto_VQ": torch.tensor([[False, False, False, True, True, False], [True, False, True, False, False, True]]),
                "voxel_pitch_um": 9.362,
            }

    arm_scores = {"strided_fs4_up4x": 0.71, "strided_fs4_up2x": 0.78, "unet_fs1_native": 0.74}
    ablation = run_scale_ablation(
        _batch_gen,
        lambda _m, arm: {"band_max_auc": arm_scores[arm.name], "off_recto_bleed_fraction": 0.05},
        base_config=base_cfg,
        init_from=init_ckpt,
        updates_per_arm=2,
        seed=99,
    )
    assert ablation["winner"]["arm"] == "strided_fs4_up2x"
    unet_row = next(r for r in ablation["arms"] if r["arm"] == "unet_fs1_native")
    assert unet_row["load_info"]["loaded_tensors"] > 50

    # Test curriculum trainer kill-switch at step 2 when AUC < 0.65.
    student_low, _ = build_active_film_stos(base_cfg, seed=21)
    with pytest.raises(KillSwitchTriggered):
        train_stos_9um_curriculum(
            student_low,
            _batch_gen(ScaleAblationArm("strided_fs4_up2x", "strided", 4, 2)),
            curriculum=CurriculumConfig(
                updates=5,
                warmup_updates=1,
                cooldown_from=3,
                upsample_factor=2,
                killswitch_step=2,
                killswitch_min_auc=0.65,
                raise_on_killswitch=True,
                checkpoint_every=5,
            ),
            run_dir=tmp_path / "run_kill",
            eval_fn=lambda _t, _s: {"band_max_auc": 0.58, "off_recto_bleed_fraction": 0.14},
            cdf_lut_256=lut,
        )
    assert (tmp_path / "run_kill" / "checkpoint-killswitch-2.pt").is_file()


def test_infer_3d_crop_2p5mm_guards_and_zarr_tiff_outputs(tmp_path: Path) -> None:
    # 267 slices at 9.362 um = 2499.654 um (<= 2500 um OK); 268 slices = 2509.016 um (> 2500 um ValueError).
    assert validate_3d_ink_z_roi(100, 367, 9.362) == pytest.approx(2499.654)
    with pytest.raises(ValueError, match="2.5 mm"):
        validate_3d_ink_z_roi(100, 368, 9.362)
    with pytest.raises(ValueError, match="exceeds"):
        validate_3d_crop_side(280, 9.362)

    cfg = _tiny_config(stem="strided", field_stride=4, view_side=32)
    model, _ = build_active_film_stos(cfg, seed=5)
    ckpt_path = tmp_path / "frozen_9um.pt"
    save_checkpoint(
        ckpt_path,
        model,
        teacher_copy(model),
        None,
        update=12,
        extra={"upsample_factor": 2, "base_pitch_um": 2.40},
    )

    vol_u8 = np.random.default_rng(7).integers(40, 200, size=(40, 36, 36), dtype=np.uint8)
    vol_npy = tmp_path / "vol.npy"
    np.save(vol_npy, vol_u8)

    # Reject > 2.5 mm z-ROI through both Python API and CLI.
    with pytest.raises(ValueError, match="2.5 mm"):
        infer_volume_z_roi(model, vol_u8, z_roi=(0, 300), voxel_um=9.362, upsample_factor=2)
    with pytest.raises(ValueError, match="2.5 mm"):
        infer_cli_main(
            [
                "--checkpoint",
                str(ckpt_path),
                "--volume",
                str(vol_npy),
                "--out",
                str(tmp_path / "bad.ome.zarr"),
                "--voxel-um",
                "9.362",
                "--z-roi",
                "0",
                "270",
            ]
        )

    # Valid <= 2.5 mm z-ROI inference to OME-Zarr and 3D TIFF.
    out_zarr = tmp_path / "pred.ome.zarr"
    rc_zarr = infer_cli_main(
        [
            "--checkpoint",
            str(ckpt_path),
            "--volume",
            str(vol_npy),
            "--out",
            str(out_zarr),
            "--voxel-um",
            "9.362",
            "--z-roi",
            "4",
            "28",
            "--yx-bounds",
            "0",
            "32",
            "0",
            "32",
            "--precision",
            "float32",
        ]
    )
    assert rc_zarr == 0
    read_back = VolumeSliceSource(out_zarr, resolution=0).read_padded_cube(0, 0, 0, 24)
    assert read_back.shape == (24, 24, 24)
    assert read_back.max() > 0

    out_tif = tmp_path / "pred.tif"
    rc_tif = infer_cli_main(
        [
            "--checkpoint",
            str(ckpt_path),
            "--volume",
            str(vol_npy),
            "--out",
            str(out_tif),
            "--voxel-um",
            "9.362",
            "--z-roi",
            "4",
            "20",
            "--yx-bounds",
            "0",
            "24",
            "0",
            "24",
            "--precision",
            "float32",
        ]
    )
    assert rc_tif == 0
    assert out_tif.is_file() and out_tif.stat().st_size > 16 * 24 * 24


def test_eval_benchmark_pherc0841_band_max_auc_bleed_and_leakage_guard(tmp_path: Path) -> None:
    # Exact tie-aware AUC sanity checks.
    assert compute_binary_roc_auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert compute_binary_roc_auc(np.array([0, 1]), np.array([0.5, 0.5])) == pytest.approx(0.5)
    assert np.isnan(compute_binary_roc_auc(np.array([1, 1, 1]), np.array([0.2, 0.4, 0.9])))

    # Leakage guard catches PHerc0841, w055-w059, and p9b_642/639.
    assert_zero_eval_leakage(["PHerc0139_w030", "PHerc0846A_9um", "PHerc1451"])
    for leaked in ("PHerc0841_9um", PHERC0841_BENCHMARK_SEGMENTS[0], "PHerc0139_w057", "20250919130642"):
        with pytest.raises(ValueError, match="leaked"):
            assert_zero_eval_leakage(["PHerc0846A_9um", leaked])

    # Centered .tifxyz grid upsampling check (0 invalid-quad bleed).
    yy, xx = np.meshgrid(np.linspace(10.0, 50.0, 6), np.linspace(20.0, 60.0, 6), indexing="ij")
    zz = np.full_like(xx, 30.0)
    stored_xyz = np.stack([xx, yy, zz], axis=-1)
    stored_xyz[0, 0] = -1.0
    pts_zyx, nrm_zyx, quad_ok = sample_tifxyz_centered_grid(stored_xyz, (12, 12), scale_yx=(0.5, 0.5))
    assert pts_zyx.shape == (12, 12, 3)
    assert not bool(quad_ok[0, 0])
    assert bool(quad_ok[6, 6])
    assert abs(float(nrm_zyx[6, 6, 0])) == pytest.approx(1.0, abs=1e-4)

    # Synthetic recto slab at z = 50.0 with ink shifted +1.5 vx (+14 um) along +z normal:
    # tau = 0 misses peak slightly, while band_max (+/- 28 um) recovers AUC = 1.0.
    rng = np.random.default_rng(2026)
    N = 120
    labels = np.array([1] * 60 + [0] * 60, dtype=np.uint8)
    xs = np.linspace(10.0, 130.0, N)
    pts = np.stack([np.full(N, 50.0), np.full(N, 40.0), xs], axis=1)
    normals = np.tile(np.array([[1.0, 0.0, 0.0]]), (N, 1))
    ink_xs = xs[labels == 1]

    def _clean_recto_scorer(q_zyx: np.ndarray) -> np.ndarray:
        dz = q_zyx[:, 0] - 51.5
        dx_min = np.min(np.abs(q_zyx[:, 2:3] - ink_xs[None, :]), axis=1)
        on_ink_col = dx_min < 0.35
        on_slab = np.exp(-0.5 * (dz / 0.8) ** 2)
        base = np.where(on_ink_col, 0.92 * on_slab, 0.03 * on_slab)
        return np.clip(base, 0.0, 1.0).astype(np.float32)

    def _bleeding_scorer(q_zyx: np.ndarray) -> np.ndarray:
        dx_min = np.min(np.abs(q_zyx[:, 2:3] - ink_xs[None, :]), axis=1)
        on_ink_col = dx_min < 0.35
        # Bleeds across neighboring wraps even at |dz| = 5..15 voxels.
        return np.where(on_ink_col, 0.88, 0.04).astype(np.float32)

    seg_clean = [{"segment_id": PHERC0841_BENCHMARK_SEGMENTS[0], "points_zyx": pts, "normals_zyx": normals, "labels": labels}]
    rep_clean = evaluate_pherc0841_benchmark(seg_clean, score_points_fn=_clean_recto_scorer)
    assert rep_clean["band_max_auc"] == pytest.approx(1.0)
    assert rep_clean["off_recto_bleed_fraction"] == pytest.approx(0.0)
    assert rep_clean["passes_target_gate"] is True
    assert rep_clean["delta_band_max_auc_vs_baseline"] > 0.40

    rep_bleed = evaluate_pherc0841_benchmark(seg_clean, score_points_fn=_bleeding_scorer)
    assert rep_bleed["band_max_auc"] == pytest.approx(1.0)
    assert rep_bleed["off_recto_bleed_fraction"] > 0.80
    assert rep_bleed["passes_bleed_target"] is False
    assert rep_bleed["passes_target_gate"] is False

    # Also test StosNet point scorer + PHerc0139/0009B wrappers + strict JSON writer on single-class segment.
    cfg = _tiny_config()
    model, _ = build_active_film_stos(cfg, seed=3)
    vol = rng.integers(30, 220, size=(48, 48, 48), dtype=np.uint8)
    probs = score_3d_points_with_stos(model, vol, np.array([[20.2, 20.5, 20.7], [24.0, 24.0, 24.0]]), voxel_um=9.366)
    assert probs.shape == (2,) and np.isfinite(probs).all()

    single_class_seg = [
        {"segment_id": "w055", "points_zyx": pts[:10], "normals_zyx": normals[:10], "labels": np.ones(10, dtype=np.uint8)}
    ]
    rep_0139 = evaluate_pherc0139_holdout(single_class_seg, score_points_fn=_clean_recto_scorer)
    rep_0009b = evaluate_pherc0009b_holdout(seg_clean, score_points_fn=_clean_recto_scorer)
    assert rep_0139["band_max_auc"] is None
    assert rep_0009b["passes_target_gate"] is True

    report_file = write_benchmark_report_json(tmp_path / "bench.json", {"r841": rep_clean, "r139": rep_0139})
    parsed = json.loads(report_file.read_text(encoding="utf-8"))
    assert parsed["r139"]["band_max_auc"] is None


def test_symtable_and_style_hygiene_slice4() -> None:
    py_files = [
        SRC_ROOT / "recto_stos" / "__init__.py",
        SRC_ROOT / "recto_stos" / "train_stos_9um.py",
        SRC_ROOT / "recto_stos" / "infer_3d_crop.py",
        SRC_ROOT / "recto_stos" / "eval_benchmark.py",
        Path(__file__).resolve(),
    ]
    builtin_names = set(dir(builtins)) | {
        "__file__",
        "__name__",
        "__doc__",
        "__package__",
        "__spec__",
        "__annotations__",
    }

    def _walk(tbl: symtable.SymbolTable, enclosing: set[str], rel_name: str) -> list[str]:
        local_defs = {s.get_name() for s in tbl.get_symbols() if s.is_local() or s.is_imported() or s.is_parameter()}
        visible = enclosing | local_defs | builtin_names
        undef: list[str] = []
        for sym in tbl.get_symbols():
            if sym.is_global() and not sym.is_imported() and not sym.is_assigned():
                if sym.get_name() not in visible:
                    undef.append(f"{rel_name}:{tbl.get_name()}:{sym.get_name()}")
        for child in tbl.get_children():
            undef.extend(_walk(child, visible, rel_name))
        return undef

    for pf in py_files:
        src = pf.read_text(encoding="utf-8")
        src.encode("ascii")
        top = symtable.symtable(src, str(pf), "exec")
        top_defs = {s.get_name() for s in top.get_symbols() if s.is_local() or s.is_imported()}
        missing = _walk(top, top_defs, pf.name)
        assert not missing, f"Undefined symbols in {pf.name}: {missing}"
        if pf != Path(__file__).resolve():
            for lineno, line in enumerate(src.splitlines(), 1):
                stripped = line.lstrip()
                if stripped.startswith("#"):
                    assert "!" not in stripped, f"Exclamation in comment {pf.name}:{lineno}"


def _encode_synthetic_blosc1_zstd(raw_u8: np.ndarray, *, typesize: int = 1, shuffle: bool = False) -> bytes:
    import struct
    import zstandard as zstd

    payload = np.ascontiguousarray(raw_u8, dtype=np.uint8).tobytes(order="C")
    nbytes = len(payload)
    blocksize = max(typesize, nbytes // 2)
    nblocks = (nbytes + blocksize - 1) // blocksize
    cctx = zstd.ZstdCompressor(level=1)

    encoded_blocks: list[bytes] = []
    for b_idx in range(nblocks):
        blk = payload[b_idx * blocksize : min(nbytes, (b_idx + 1) * blocksize)]
        if shuffle and typesize > 1:
            n_el = len(blk) // typesize
            arr = np.frombuffer(blk[: n_el * typesize], dtype=np.uint8).reshape(n_el, typesize).T
            blk = arr.tobytes(order="C") + blk[n_el * typesize :]
        comp = cctx.compress(blk)
        encoded_blocks.append(struct.pack("<I", len(comp)) + comp)

    # Permute physical block order (simulating multi-threaded c-blosc out-of-order bstarts).
    perm = list(reversed(range(nblocks)))
    header_and_bstarts = 16 + 4 * nblocks
    phys_offsets: dict[int, int] = {}
    body = bytearray()
    cursor = header_and_bstarts
    for logical_idx in perm:
        phys_offsets[logical_idx] = cursor
        body.extend(encoded_blocks[logical_idx])
        cursor += len(encoded_blocks[logical_idx])

    bstarts = [phys_offsets[i] for i in range(nblocks)]
    flags = (4 << 5) | (0x01 if shuffle else 0x00)
    cbytes = header_and_bstarts + len(body)
    header = struct.pack("<BBBBIII", 2, 1, flags, typesize, nbytes, blocksize, cbytes)
    return header + struct.pack(f"<{nblocks}I", *bstarts) + bytes(body)


def test_volume_slice_source_blosc_bstarts_cache_and_http_retry(tmp_path: Path) -> None:
    import http.server
    import threading
    from recto_stos.infer_3d_crop import VolumeSliceSource

    chunk_data = np.arange(8 * 8 * 8, dtype=np.uint16).astype(np.uint8).reshape(8, 8, 8)
    blosc_bytes = _encode_synthetic_blosc1_zstd(chunk_data, typesize=2, shuffle=True)
    zarray_bytes = json.dumps(
        {
            "chunks": [8, 8, 8],
            "compressor": {"id": "blosc", "cname": "zstd", "clevel": 1, "shuffle": 1},
            "dimension_separator": "/",
            "dtype": "|u1",
            "fill_value": 0,
            "filters": None,
            "order": "C",
            "shape": [16, 16, 16],
            "zarr_format": 2,
        }
    ).encode("utf-8")

    counts: dict[str, int] = {}

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            counts[self.path] = counts.get(self.path, 0) + 1
            if self.path == "/vol.zarr/2/.zarray":
                self.send_response(200)
                self.send_header("Content-Length", str(len(zarray_bytes)))
                self.end_headers()
                self.wfile.write(zarray_bytes)
                return
            if self.path == "/vol.zarr/2/0/0/0":
                if counts[self.path] == 1:
                    self.send_response(503)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(blosc_bytes)))
                self.end_headers()
                self.wfile.write(blosc_bytes)
                return
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, fmt: str, *args: object) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        cache_dir = tmp_path / "zarr_cache"
        src = VolumeSliceSource(f"http://127.0.0.1:{port}/vol.zarr/2", resolution=2, cache_dir=cache_dir)
        # Disabling numcodecs codec forces pure-Python Blosc1 out-of-order bstarts + byte-unshuffle path.
        src._codec = None
        cube = src.read_padded_cube(0, 0, 0, 16)
        np.testing.assert_array_equal(cube[:8, :8, :8], chunk_data)
        assert int(cube[8:, 8:, 8:].sum()) == 0
        assert counts["/vol.zarr/2/0/0/0"] == 2
        # Chunk cache is scoped to a per-volume+level subdirectory (shared cache_dir collision fix, board #421).
        vol_cache = Path(src._cache_dir)
        assert vol_cache.parent == cache_dir and vol_cache.name.startswith("vol_")
        assert (vol_cache / "0_0_0.bin").is_file()
        assert (vol_cache / "1_1_1.empty").is_file()
        # A different pyramid level of the same store must NOT see level-2 chunks.
        other_lvl = VolumeSliceSource(f"http://127.0.0.1:{port}/vol.zarr/2", resolution=2, cache_dir=cache_dir)
        assert Path(other_lvl._cache_dir) == vol_cache
        other_vol_dir = cache_dir / "other_volume.zarr"
        (other_vol_dir / "0").mkdir(parents=True)
        zarray_meta = {"shape": [16, 16, 16], "chunks": [8, 8, 8], "dtype": "|u1", "compressor": None, "order": "C"}
        (other_vol_dir / "0" / ".zarray").write_text(json.dumps(zarray_meta), encoding="utf-8")
        local_src = VolumeSliceSource(other_vol_dir, resolution=0, cache_dir=cache_dir)
        assert Path(local_src._cache_dir) != vol_cache

        # A fresh VolumeSliceSource sharing cache_dir must read chunks + .empty sentinels from NVMe without HTTP chunk hits.
        src2 = VolumeSliceSource(f"http://127.0.0.1:{port}/vol.zarr", resolution=2, cache_dir=cache_dir)
        src2._codec = None
        prev_000 = counts["/vol.zarr/2/0/0/0"]
        prev_111 = counts.get("/vol.zarr/2/1/1/1", 0)
        cube2 = src2.read_padded_cube(0, 0, 0, 16)
        np.testing.assert_array_equal(cube2, cube)
        assert counts["/vol.zarr/2/0/0/0"] == prev_000
        assert counts.get("/vol.zarr/2/1/1/1", 0) == prev_111
    finally:
        server.shutdown()
        server.server_close()


def test_curriculum_midrun_checkpoint_resume_and_bf16_norm(tmp_path: Path) -> None:
    from recto_stos.train_stos_9um import CurriculumConfig, Norm, build_active_film_stos, shown_ct, train_stos_9um_curriculum

    norm = Norm(8, "spacing", 1.0)
    x_f32 = torch.randn(2, 8, 8, 8, 8, dtype=torch.float32)
    sp = torch.tensor([2.0, 3.9], dtype=torch.float32)
    out_bf16 = norm(x_f32.to(torch.bfloat16), sp)
    assert out_bf16.dtype == torch.bfloat16
    assert torch.isfinite(out_bf16).all()
    val_m = torch.ones((2, 8, 8, 8), dtype=torch.bool)
    std_bf16 = shown_ct(x_f32[:, 0].to(torch.bfloat16), val_m, "view")
    assert std_bf16.dtype == torch.bfloat16 and torch.isfinite(std_bf16).all()

    cfg = _tiny_config()
    latest_ckpt = tmp_path / "latest_curric.pt"

    def _batches() -> Any:
        while True:
            yield {
                "ct_VDHW": torch.rand(2, 32, 32, 32),
                "valid_VDHW": torch.ones(2, 32, 32, 32, dtype=torch.bool),
                "voxel_VQ3": torch.rand(2, 16, 3) * 24.0,
                "ink_VQ": torch.randint(0, 2, (2, 16)).float(),
                "voxel_pitch_um": 9.362,
            }

    s1, _ = build_active_film_stos(cfg, seed=11)
    r1 = train_stos_9um_curriculum(
        s1,
        _batches(),
        curriculum=CurriculumConfig(updates=3, warmup_updates=1, cooldown_from=2, checkpoint_every=3, killswitch_step=99),
        latest_checkpoint_path=latest_ckpt,
    )
    assert r1["updates_completed"] == 3
    assert latest_ckpt.is_file()

    s2, _ = build_active_film_stos(cfg, seed=99)
    r2 = train_stos_9um_curriculum(
        s2,
        _batches(),
        curriculum=CurriculumConfig(updates=6, warmup_updates=1, cooldown_from=4, checkpoint_every=2, killswitch_step=99),
        resume_from=latest_ckpt,
        latest_checkpoint_path=latest_ckpt,
    )
    assert r2["resumed_from_step"] == 3
    assert r2["updates_completed"] == 6
    assert [row["update"] for row in r2["history"]] == [1, 2, 3, 4, 5, 6]
