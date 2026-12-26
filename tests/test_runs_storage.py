"""Exercise offline migration using synthetic data only."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from archive.runs_storage import paths, validate

SCRIPT = Path(__file__).resolve().parents[1] / "archive" / "runs_storage.py"


def test_invalid_inventory(tmp_path):
    for plan in ({"a": ["../escape"]}, {"../x": ["a"]}, {"a": ["x"], "b": ["x/y"]}):
        with pytest.raises(ValueError):
            validate(plan)
    (tmp_path / "alias").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError):
        list(paths(tmp_path, ["alias"]))
    with pytest.raises(ValueError):
        list(paths(tmp_path, ["alias/x"]))


@pytest.mark.skipif(
    not shutil.which("zstd") or not shutil.which("tar"), reason="needs GNU tar and zstd"
)
def test_restore_independent_groups_and_detect_corruption(tmp_path):
    def cli(op, *args, ok=True):
        cmd = [sys.executable, SCRIPT, op, packs, *args]
        p = subprocess.run(cmd, check=False, capture_output=True)
        assert (p.returncode == 0) == ok, p.stderr.decode()

    root, packs, restored = (tmp_path / p for p in ("runs", "packs", "restored"))
    (root / "first" / "empty").mkdir(parents=True)
    (root / "second").mkdir()
    name = "first/文件 with spaces"
    (root / name).write_bytes(b"\x00data")
    os.link(root / name, root / "second" / "linked")
    (root / "other").write_text("metadata")
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"slice": ["first", "second"], "small": ["other"]}))
    cli("pack", "--plan", plan, "--source", root)
    cli("verify", "--source", root)
    cli("restore", "--out", restored, "--group", "slice", "--source", root)
    assert not (restored / "other").exists()
    assert (restored / "first/empty").is_dir()
    assert (restored / name).read_bytes() == b"\x00data"
    assert (restored / name).samefile(restored / "second/linked")
    cli("restore", "--out", restored, ok=False)
    (root / "other").write_text("changed")
    cli("verify", "--source", root, ok=False)
    (packs / "small.tar.zst").write_bytes(b"bad")
    cli("restore", "--out", tmp_path / "bad", "--group", "small", ok=False)
    assert not (tmp_path / "bad/other").exists()
