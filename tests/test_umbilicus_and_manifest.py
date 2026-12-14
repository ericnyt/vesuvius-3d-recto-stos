# SPDX-License-Identifier: MIT
"""Unit tests for upstream VC3D UmbilicusCurve formats, L250 training manifest, and PR #2877 CLI."""

from __future__ import annotations

import os
import sys

os.environ["MPLBACKEND"] = "Agg"

import json
from pathlib import Path
import subprocess

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from recto_stos.crop_recto_bridge import (  # noqa: E402
    GP2027_RESERVED_VOLUME_SPECS,
    GP2027_SCROLL_IDS,
    GP2027_VOLUME_IDS,
    Local3DStem2DUNet,
    UmbilicusCurve,
    default_stos9um_training_regions,
    export_training_regions_manifest,
    match_gp2027_reserved_spec,
)


def test_vc_gen_umbilicus_json_zyx_lists_and_l0_coordinate_scale(tmp_path: Path) -> None:
    # 1. vc_gen_umbilicus control_points as [z, y, x] triples already in L0 with metadata.coordinate_scale=4.0.
    vc_list_json = tmp_path / "vc_gen_list_l0.json"
    vc_list_json.write_text(
        json.dumps(
            {
                "metadata": {
                    "tool": "vc_gen_umbilicus",
                    "plane": "xy",
                    "coordinate_scale": 4.0,
                },
                "control_points": [
                    [500.0, 4120.0, 3840.0],
                    [2500.0, 4160.0, 3920.0],
                    [4500.0, 4200.0, 4000.0],
                ],
            }
        ),
        encoding="utf-8",
    )
    u_list = UmbilicusCurve.load(vc_list_json)
    assert np.allclose(u_list.z_l0, [500.0, 2500.0, 4500.0])
    assert np.allclose(u_list.y_l0, [4120.0, 4160.0, 4200.0])
    assert np.allclose(u_list.x_l0, [3840.0, 3920.0, 4000.0])

    # 2. vc_gen_umbilicus control_points as {"x", "y", "z"} objects already in L0 with coordinate_scale=0.25.
    vc_obj_json = tmp_path / "vc_gen_obj_l0.json"
    vc_obj_json.write_text(
        json.dumps(
            {
                "metadata": {
                    "tool": "vc_gen_umbilicus",
                    "coordinate_scale": 0.25,
                },
                "control_points": [
                    {"x": 3840.0, "y": 4120.0, "z": 500.0, "estimates": 3, "inside": True},
                    {"x": 4000.0, "y": 4200.0, "z": 4500.0, "estimates": 3, "inside": True},
                ],
            }
        ),
        encoding="utf-8",
    )
    u_obj = UmbilicusCurve.load(vc_obj_json)
    yc, xc = u_obj.center_yx(2500.0)
    assert np.isclose(float(yc), 4160.0)
    assert np.isclose(float(xc), 3920.0)

    # 3. Top-level array [[z, y, x], ...] matching UmbilicusFile.cpp readJsonFile.
    u_top = UmbilicusCurve.load([[100.0, 3100.0, 2900.0], [900.0, 3300.0, 3100.0]])
    assert np.allclose(u_top.z_l0, [100.0, 900.0])
    assert np.allclose(u_top.y_l0, [3100.0, 3300.0])
    assert np.allclose(u_top.x_l0, [2900.0, 3100.0])

    # 4. Explicit opt-in downscaled coordinates and explicit points_xyz key.
    u_down = UmbilicusCurve.load(
        {
            "metadata": {"coordinates_are_downscaled": True, "coordinate_scale": 4.0},
            "points_xyz": [[960.0, 1030.0, 125.0], [1000.0, 1050.0, 1125.0]],
        }
    )
    assert np.allclose(u_down.z_l0, [500.0, 4500.0])
    assert np.allclose(u_down.y_l0, [4120.0, 4200.0])
    assert np.allclose(u_down.x_l0, [3840.0, 4000.0])


def test_headerless_txt_zyx_and_csv_headers(tmp_path: Path) -> None:
    # Headerless comma-separated and whitespace-separated TXT files parse as [z, y, x] per UmbilicusFile.cpp.
    txt_comma = tmp_path / "umb_comma.txt"
    txt_comma.write_text(
        "# VC3D text umbilicus: z, y, x\n300.0, 4100.0, 3700.0\n1300.0, 4300.0, 3900.0\n",
        encoding="utf-8",
    )
    u_comma = UmbilicusCurve.load(txt_comma)
    assert np.allclose(u_comma.z_l0, [300.0, 1300.0])
    assert np.allclose(u_comma.y_l0, [4100.0, 4300.0])
    assert np.allclose(u_comma.x_l0, [3700.0, 3900.0])

    txt_ws = tmp_path / "umb_ws.txt"
    txt_ws.write_text("1300.0 4300.0 3900.0\n300.0 4100.0 3700.0\n", encoding="utf-8")
    u_ws = UmbilicusCurve.load(txt_ws)
    assert np.allclose(u_ws.z_l0, [300.0, 1300.0])
    assert np.allclose(u_ws.y_l0, [4100.0, 4300.0])
    assert np.allclose(u_ws.x_l0, [3700.0, 3900.0])

    # Explicit x,y,z header and vc_gen_umbilicus --csv header.
    csv_xyz = tmp_path / "umb_xyz.csv"
    csv_xyz.write_text("x,y,z\n3700.0,4100.0,300.0\n3900.0,4300.0,1300.0\n", encoding="utf-8")
    u_xyz = UmbilicusCurve.load(csv_xyz)
    assert np.allclose(u_xyz.z_l0, [300.0, 1300.0])
    assert np.allclose(u_xyz.y_l0, [4100.0, 4300.0])
    assert np.allclose(u_xyz.x_l0, [3700.0, 3900.0])

    csv_vc = tmp_path / "vc_estimates.csv"
    csv_vc.write_text(
        "slice,repeat,seed,grid_x,grid_y,volume_x,volume_y,volume_z,grid_width,grid_height,inside\n"
        "75,0,1,925.0,1025.0,3700.0,4100.0,300.0,2000,2000,1\n"
        "325,0,1,975.0,1075.0,3900.0,4300.0,1300.0,2000,2000,1\n",
        encoding="utf-8",
    )
    u_vc = UmbilicusCurve.load(csv_vc)
    assert np.allclose(u_vc.z_l0, [300.0, 1300.0])
    assert np.allclose(u_vc.y_l0, [4100.0, 4300.0])
    assert np.allclose(u_vc.x_l0, [3700.0, 3900.0])


def test_all_repo_umbilicus_json_files_preserve_exact_l0_coordinates() -> None:
    umb_dir = REPO_ROOT / "configs" / "umbilicus"
    json_files = sorted(umb_dir.glob("*.json"))
    assert len(json_files) == 4
    for jf in json_files:
        raw = json.loads(jf.read_text(encoding="utf-8"))
        umb = UmbilicusCurve.load(jf)
        expected = np.asarray(raw["points_zyx"], dtype=np.float64)
        expected = expected[np.argsort(expected[:, 0], kind="mergesort")]
        assert np.allclose(umb.z_l0, expected[:, 0], atol=1e-9), f"Z mismatch in {jf.name}"
        assert np.allclose(umb.y_l0, expected[:, 1], atol=1e-9), f"Y mismatch in {jf.name}"
        assert np.allclose(umb.x_l0, expected[:, 2], atol=1e-9), f"X mismatch in {jf.name}"


def test_default_training_regions_cover_all_reader_sources_with_zero_gp2027_overlap(tmp_path: Path) -> None:
    regions = default_stos9um_training_regions()
    assert len(regions) == 14

    vol_ids = {r.volume_id for r in regions}
    for required_vid in ("20250804134230", "20250820143440", "20260102150214", "20250820154339"):
        assert required_vid in vol_ids, f"Missing required reader source volume {required_vid}"

    rec_0343p = next(r for r in regions if r.volume_id == "20250521134555")
    assert rec_0343p.z_max_l0 == 5398.0
    assert rec_0343p.y_max_l0 == 5057.0
    assert rec_0343p.x_max_l0 == 5057.0

    assert len(GP2027_RESERVED_VOLUME_SPECS) == 13
    for r in regions:
        assert r.volume_id not in GP2027_VOLUME_IDS
        assert r.scroll_id not in GP2027_SCROLL_IDS
        assert match_gp2027_reserved_spec(r.scroll_id) is None
        assert match_gp2027_reserved_spec(r.volume_id) is None

    notes_blob = " ".join(r.notes for r in regions)
    assert "reader-v2-labels" in notes_blob
    assert "ink_9um" in notes_blob

    out_manifest = tmp_path / "manifest.json"
    exported = export_training_regions_manifest(regions, out_manifest, allow_gp2027_lower_two_thirds=False)
    assert exported["verified_zero_reserved_overlap"] is True
    assert exported["num_training_regions"] == 14
    assert all(tr["reserved_zone_audit"]["is_gp2027_scroll"] is False for tr in exported["training_regions"])


def test_inference_cli_requires_umbilicus_and_supports_prestep(tmp_path: Path) -> None:
    runner = REPO_ROOT / "colab_jobs" / "run_p3_crop_recto_25d_bridge.py"
    vol_npy = tmp_path / "syn_scroll.npy"
    yy, xx = np.meshgrid(np.arange(32), np.arange(32), indexing="ij")
    vol_arr = np.zeros((16, 32, 32), dtype=np.uint8)
    vol_arr[:, ((yy - 12) ** 2 + (xx - 20) ** 2) <= 7**2] = 190
    np.save(vol_npy, vol_arr)

    tiny_reader = Local3DStem2DUNet(
        input_depth=17,
        stem_channels=4,
        features_per_stage=(8, 16),
        n_blocks_per_stage=(1, 1),
        strides=(1, 2),
    ).eval()
    ckpt_path = tmp_path / "tiny_reader.pth"
    torch.save(
        {
            "model": tiny_reader.state_dict(),
            "config": {
                "patch_size": [17, 64, 64],
                "model_config": {
                    "stem_channels": 4,
                    "features_per_stage": [8, 16],
                    "n_blocks_per_stage": [1, 1],
                    "strides": [1, 2],
                },
            },
        },
        ckpt_path,
    )

    proc_fail = subprocess.run(
        [
            sys.executable,
            "-B",
            str(runner),
            "--volume",
            str(vol_npy),
            "--reader-models",
            str(ckpt_path),
            "--no-stos-auto",
            "--export-training-manifest",
            str(tmp_path / "m_fail.json"),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc_fail.returncode != 0
    assert "--umbilicus is required" in proc_fail.stderr
    assert "--estimate-umbilicus-out" in proc_fail.stderr

    est_json = tmp_path / "precomputed_umb.json"
    proc_est = subprocess.run(
        [
            sys.executable,
            "-B",
            str(runner),
            "--volume",
            str(vol_npy),
            "--estimate-umbilicus-out",
            str(est_json),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc_est.returncode == 0, proc_est.stderr
    est_res = json.loads(proc_est.stdout)
    assert est_res["status"] == "umbilicus_estimated_ok"
    umb = UmbilicusCurve.load(est_json)
    cy, cx = umb.center_yx(8.0)
    assert abs(float(cy) - 12.0) <= 1.5
    assert abs(float(cx) - 20.0) <= 1.5


def test_pr2877_standalone_script_and_saved_eval_json() -> None:
    script = REPO_ROOT / "scripts" / "run_pr2877_exact_benchmark.py"
    saved_json = REPO_ROOT / "eval" / "pr2877_pherc0841_exact.json"
    assert script.is_file()
    assert saved_json.is_file()

    saved = json.loads(saved_json.read_text(encoding="utf-8"))
    stock_doc = saved["arms"]["stock"]
    assert stock_doc["total_points"] == 60213
    assert abs(float(stock_doc["mean_band_max_auc"]) - 0.81166) < 1e-5
    assert abs(float(stock_doc["mean_at_point_auc"]) - 0.75032) < 1e-5

    for flag, expected_status in (("--self-check", "self_check_ok"), ("--dry-run", "dry_run_ok")):
        proc = subprocess.run(
            [sys.executable, "-B", str(script), flag],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert proc.returncode == 0, f"{flag} failed: {proc.stderr}"
        payload = json.loads(proc.stdout)
        assert payload["status"] == expected_status
        assert payload["pr2912_compliant"] is True
