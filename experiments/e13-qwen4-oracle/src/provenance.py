"""Run-configuration fingerprinting, input manifest verification, and safe JSONL recovery for E13."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .prompts import PROMPT_VERSION, SYSTEM_PROMPT_FILTER, SYSTEM_PROMPT_JOIN


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def verify_e11_manifest(e11_root: Path) -> dict[str, Any]:
    """Verify frozen E11 validation-seed42-v1 manifest and table/domain/queries checksums."""
    mpath = e11_root / "manifest.json"
    if not mpath.exists():
        raise FileNotFoundError(f"Missing E11 manifest: {mpath}")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    # Verify queries.json exists and matches artifact sha256 if recorded
    artifacts = manifest.get("artifacts") or []
    entries: list[tuple[str, str]] = []
    if isinstance(artifacts, dict):
        entries = [(str(k), str(v)) for k, v in artifacts.items()]
    elif isinstance(artifacts, list):
        for item in artifacts:
            if isinstance(item, dict) and "path" in item and "sha256" in item:
                entries.append((str(item["path"]), str(item["sha256"])))
    for rel, expected_sha in entries:
        if rel == "labels.parquet":
            # Never open labels during labeling
            continue
        p = e11_root / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing E11 artifact: {p}")
        if len(expected_sha) == 64 and sha256_file(p) != expected_sha:
            raise RuntimeError(f"E11 artifact checksum mismatch: {p}")
    return manifest


def verify_semceb_e02_manifest(e02_dir: Path) -> dict[str, Any]:
    """Verify frozen E02 SemCEB data/manifest.json, queries_89.jsonl, and 5 slice parquets."""
    mpath = e02_dir / "data" / "manifest.json"
    if not mpath.exists():
        raise FileNotFoundError(f"Missing E02 data manifest: {mpath}")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    q_info = manifest["queries_file"]
    q_path = e02_dir / q_info["path"]
    if not q_path.exists() or sha256_file(q_path) != q_info["sha256"]:
        raise RuntimeError(f"E02 queries checksum mismatch: {q_path}")
    for sname, sinfo in manifest["slices"].items():
        sp = e02_dir / sinfo["path"]
        if not sp.exists() or sha256_file(sp) != sinfo["sha256"]:
            raise RuntimeError(f"E02 slice '{sname}' checksum mismatch: {sp}")
    return manifest


def build_stage_snapshot(
    stage: str,
    cfg: dict[str, Any],
    input_checksums: dict[str, str],
) -> dict[str, Any]:
    """Canonical snapshot of all parameters affecting label semantics for one stage."""
    llm = cfg["llm"]
    return {
        "experiment": str(cfg["experiment"]),
        "stage": str(stage),
        "seed": int(cfg["seed"]),
        "prompt_version": str(cfg.get("prompt_version", PROMPT_VERSION)),
        "system_prompt_filter_sha256": sha256_text(SYSTEM_PROMPT_FILTER),
        "system_prompt_join_sha256": sha256_text(SYSTEM_PROMPT_JOIN),
        "input_checksums": dict(sorted(input_checksums.items())),
        "llm": {
            "model": str(llm["model"]),
            "reasoning_effort": str(llm["reasoning_effort"]),
            "temperature": float(llm["temperature"]),
            "max_tokens": int(llm["max_tokens"]),
            "repair_on_truncation": bool(llm["repair_on_truncation"]),
            "repair_max_tokens": int(llm["repair_max_tokens"]),
            "repair_reasoning_tail_chars": int(llm["repair_reasoning_tail_chars"]),
        },
    }


def compute_run_fingerprint(snapshot: dict[str, Any]) -> str:
    canonical = json.dumps(snapshot, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def freeze_or_verify_stage_manifest(
    raw_dir: Path,
    stage: str,
    cfg: dict[str, Any],
    input_checksums: dict[str, str],
    allow_create: bool = True,
) -> tuple[str, dict[str, Any]]:
    snapshot = build_stage_snapshot(stage, cfg, input_checksums)
    fp = compute_run_fingerprint(snapshot)
    mpath = raw_dir / "run_manifest.json"
    if mpath.exists():
        existing = json.loads(mpath.read_text(encoding="utf-8"))
        if existing.get("run_fingerprint") != fp:
            raise RuntimeError(
                f"Run fingerprint mismatch against {mpath}!\n"
                f"  existing={existing.get('run_fingerprint')}\n"
                f"  current ={fp}\n"
                "Refusing to mix labels under different model/prompt/decoding/input configs."
            )
        return fp, existing
    if not allow_create:
        return fp, {"run_fingerprint": fp, "snapshot": snapshot}
    raw_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_fingerprint": fp,
        "snapshot": snapshot,
    }
    tmp = mpath.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(mpath)
    return fp, payload


def repair_jsonl_append_boundary(jsonl_path: Path, evidence_path: Path) -> list[dict[str, Any]]:
    """Log any corrupted lines to evidence_path and ensure a trailing newline before appending."""
    if not jsonl_path.exists():
        return []
    raw_bytes = jsonl_path.read_bytes()
    if not raw_bytes:
        return []

    corrupted: list[dict[str, Any]] = []
    lines = raw_bytes.splitlines(keepends=True)
    offset = 0
    for lineno, line_bytes in enumerate(lines, start=1):
        stripped = line_bytes.strip()
        if stripped:
            try:
                json.loads(stripped.decode("utf-8"))
            except Exception as exc:
                corrupted.append(
                    {
                        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                        "source_file": str(jsonl_path),
                        "line_number": lineno,
                        "byte_offset": offset,
                        "missing_trailing_newline": not line_bytes.endswith(b"\n"),
                        "error": str(exc),
                        "raw_text": line_bytes.decode("utf-8", errors="replace"),
                    }
                )
        offset += len(line_bytes)

    needs_newline = not raw_bytes.endswith(b"\n")
    if corrupted:
        evidence_path.parent.mkdir(parents=True, exist_ok=True)
        with evidence_path.open("a", encoding="utf-8") as ef:
            for item in corrupted:
                ef.write(json.dumps(item, ensure_ascii=False) + "\n")
            ef.flush()
    if needs_newline:
        with jsonl_path.open("ab") as fh:
            fh.write(b"\n")
            fh.flush()
    return corrupted


def read_jsonl_records(jsonl_path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read valid JSON object lines without ever raising JSONDecodeError."""
    valid: list[dict[str, Any]] = []
    corrupted: list[dict[str, Any]] = []
    if not jsonl_path.exists():
        return valid, corrupted
    with jsonl_path.open("rb") as f:
        for lineno, raw_line in enumerate(f, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped.decode("utf-8"))
                if not isinstance(obj, dict):
                    raise ValueError(f"Expected JSON object, got {type(obj).__name__}")
                valid.append(obj)
            except Exception as exc:
                corrupted.append(
                    {
                        "line_number": lineno,
                        "error": str(exc),
                        "raw_text": raw_line.decode("utf-8", errors="replace")[:500],
                    }
                )
    return valid, corrupted
