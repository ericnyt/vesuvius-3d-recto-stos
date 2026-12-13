# SPDX-License-Identifier: MIT
"""Repository-wide release hygiene checks for the public MIT release."""

from __future__ import annotations

import io
from pathlib import Path
import sys
import tokenize

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from recto_stos.crop_recto_bridge import GP2027_RESERVED_VOLUME_SPECS  # noqa: E402

TEXT_SUFFIXES = {".py", ".md", ".toml", ".json", ".txt", ".cfg", ".ini", ".yaml", ".yml"}
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".venv", "build", "dist"}

PUBLIC_UMBILICUS_FILES = {
    "PHerc0841__20250821151531.json",
    "PHerc0139__20250728140407.json",
    "PHerc1447__20250521151220.json",
    "PHerc0009B__20250521125136.json",
}


def _release_files() -> list[Path]:
    out: list[Path] = []
    for p in sorted(REPO_ROOT.rglob("*")):
        if not p.is_file() or any(part in SKIP_DIRS or part.endswith(".egg-info") for part in p.parts):
            continue
        if p.suffix.lower() in TEXT_SUFFIXES or p.name == "LICENSE":
            out.append(p)
    return out


def _forbidden_tokens() -> list[str]:
    # Built by concatenation so this file does not contain the literal tokens it bans.
    prefix = "PH" + "erc"
    unread_gp_names = [sid for sid in GP2027_RESERVED_VOLUME_SPECS if not sid.endswith("1447")]
    assert len(unread_gp_names) == 12 and all(s.startswith(prefix) for s in unread_gp_names)
    return [
        *unread_gp_names,
        "stos_ink" + "_labels",
        "cc-by" + "-nc",
        "cc_by" + "_nc",
        "v3" + "-nc",
        "dino" + "vol",
        "stephen" + "-side",
        "recto" + "-field-" + "snap",
        "recto" + "_field_" + "snap",
        "/" + "dev" + "/" + "shm",
        "private" + "_gp2027",
        "gp2027" + "-top3-" + "private",
        "allow" + "_private",
        "umbilicus" + "_2025",
        "conf" + "idential",
        "half" + "scroll",
        "run_p3" + "_stage",
        "crossres" + "_volreg",
        "harvest" + "_and_project",
        "volreg" + "-130",
        "#" + "2932",
        "#" + "2946",
    ]


def test_release_text_files_ascii_lf_and_no_forbidden_tokens() -> None:
    files = _release_files()
    assert any(p.name == "README.md" for p in files)
    bad = _forbidden_tokens()
    for fpath in files:
        raw = fpath.read_bytes()
        rel = fpath.relative_to(REPO_ROOT).as_posix()
        assert all(b < 128 for b in raw), f"Non-ASCII byte in {rel}"
        assert b"\r" not in raw, f"CR / CRLF line ending in {rel}"
        low = raw.decode("ascii").lower()
        for tok in bad:
            assert tok.lower() not in low, f"Forbidden token {tok!r} in {rel}"


def test_python_files_spdx_header_and_no_bang_comments() -> None:
    py_files = [p for p in _release_files() if p.suffix == ".py"]
    assert len(py_files) >= 10
    for fpath in py_files:
        rel = fpath.relative_to(REPO_ROOT).as_posix()
        text = fpath.read_text(encoding="ascii")
        lines = text.splitlines()
        first = lines[1] if lines and lines[0].startswith("#!") else (lines[0] if lines else "")
        assert first == "# SPDX-License-Identifier: MIT", f"Missing SPDX MIT header in {rel}"
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.COMMENT and not (tok.start[0] == 1 and tok.string.startswith("#!")):
                assert "!" not in tok.string, f"Exclamation mark in comment at {rel}:{tok.start[0]}"


def test_only_public_umbilicus_configs_ship() -> None:
    umb_dir = REPO_ROOT / "configs" / "umbilicus"
    shipped = {p.name for p in umb_dir.iterdir() if p.is_file()}
    assert shipped == PUBLIC_UMBILICUS_FILES
    assert not (REPO_ROOT / "configs" / ("volreg" + "_130_crossres")).exists()


def test_license_is_mit() -> None:
    lic = (REPO_ROOT / "LICENSE").read_text(encoding="ascii")
    assert lic.startswith("MIT License")
    toml = (REPO_ROOT / "pyproject.toml").read_text(encoding="ascii")
    assert 'license = { text = "MIT" }' in toml
