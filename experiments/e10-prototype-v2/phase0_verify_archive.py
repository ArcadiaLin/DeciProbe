#!/usr/bin/env python3
"""Phase 0: Full SHA-256 manifest for durable scratch archive and cross-check vs E09 report."""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/home/lzx/projs/textual-view")
ARCHIVE_ROOT = REPO_ROOT / "runs/archive/scratch-2026-12-02"
OUT_DIR = REPO_ROOT / "runs/e10-prototype-v2"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _hash_worker(rel_and_abs: tuple[str, str]) -> tuple[str, str, int]:
    rel, absp = rel_and_abs
    p = Path(absp)
    return rel, sha256_file(p), p.stat().st_size


def check_manifest_internal_hash(manifest_path: Path) -> dict[str, Any]:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    file_sha = sha256_file(manifest_path)
    res: dict[str, Any] = {
        "exists": True,
        "file_sha256_16": file_sha[:16],
        "hash_field": None,
        "recorded": None,
        "recomputed": None,
        "consistent": None,
    }
    for key in ("manifest_sha256", "config_sha256", "sha256"):
        if key in data and isinstance(data[key], str):
            recorded = data[key]
            copy = {k: v for k, v in data.items() if k != key}
            recomputed = hashlib.sha256(
                json.dumps(copy, sort_keys=True, ensure_ascii=False).encode("utf-8")
            ).hexdigest()
            res["hash_field"] = key
            res["recorded"] = recorded
            res["recomputed"] = recomputed
            res["consistent"] = (recomputed == recorded)
            if not res["consistent"]:
                # Try indent=2 or compact separators in case original used different json formatting
                for kw in (
                    {"sort_keys": True, "separators": (",", ":")},
                    {"sort_keys": True, "indent": 2},
                    {"sort_keys": False},
                ):
                    alt = hashlib.sha256(
                        json.dumps(copy, **kw).encode("utf-8")
                    ).hexdigest()
                    if alt == recorded:
                        res["recomputed"] = alt
                        res["consistent"] = True
                        break
            break
    if res["hash_field"] is None and "doc_ids_sha256" in data:
        res["hash_field"] = "doc_ids_sha256"
        res["recorded"] = data["doc_ids_sha256"]
        res["consistent"] = None  # metadata-only field
    return res


def main() -> None:
    t0 = time.time()
    assert ARCHIVE_ROOT.is_dir(), f"Missing archive dir: {ARCHIVE_ROOT}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest_path = ARCHIVE_ROOT / "sha256_manifest.json"
    if manifest_path.exists() and "--rehash" not in os.sys.argv:
        manifest_obj = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_entries = manifest_obj["files"]
        total_bytes = manifest_obj["total_bytes"]
        manifest_sha = sha256_file(manifest_path)
        print(f"[Phase 0] Loaded existing {manifest_path} ({len(manifest_entries):,} files, {total_bytes/1e6:.1f} MB); sha256={manifest_sha[:16]}")
    else:
        # 1. Enumerate all files in archive (exclude sha256_manifest.json itself if re-run)
        files: list[tuple[str, str]] = []
        for root, dirs, filenames in os.walk(ARCHIVE_ROOT):
            dirs.sort()
            filenames.sort()
            for fn in filenames:
                if root == str(ARCHIVE_ROOT) and fn == "sha256_manifest.json":
                    continue
                absp = os.path.join(root, fn)
                rel = os.path.relpath(absp, ARCHIVE_ROOT)
                files.append((rel, absp))

        print(f"[Phase 0] Hashing {len(files):,} files in {ARCHIVE_ROOT} ...")
        manifest_entries = {}
        total_bytes = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            for rel, digest, sz in ex.map(_hash_worker, files, chunksize=256):
                manifest_entries[rel] = {"sha256": digest, "bytes": sz}
                total_bytes += sz

        manifest_obj = {
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "archive_root": str(ARCHIVE_ROOT),
            "file_count": len(manifest_entries),
            "total_bytes": total_bytes,
            "files": manifest_entries,
        }
        manifest_path.write_text(json.dumps(manifest_obj, sort_keys=True), encoding="utf-8")
        manifest_sha = sha256_file(manifest_path)
        print(f"[Phase 0] Wrote {manifest_path} ({len(manifest_entries):,} files, {total_bytes/1e6:.1f} MB) in {time.time()-t0:.1f}s; sha256={manifest_sha[:16]}")

    # 2. Cross-check against E09 report recorded hashes (section 2.1 & section 7.2)
    e09_expected_prefixes: dict[str, str] = {
        # Frozen splits & E2
        "runs/operator-zoo/frozen_splits.json": "cfac91d3aa792105",
        "experiments/e02-semceb-oracle/outputs/dataset/filter_labels.parquet": "83004086",
        "experiments/e02-semceb-oracle/outputs/dataset/join_labels.parquet": "94b249c6",
        "experiments/e02-semceb-oracle/data/queries_89.jsonl": "2e999b6b",
        # E09 code & outputs
        "experiments/e09-optimizer-minimal-loop/config.json": "80a8c4b782e86c8c",
        "experiments/e09-optimizer-minimal-loop/optimizer.py": "2d9de762089db4b7",
        "experiments/e09-optimizer-minimal-loop/run_e09.py": "f039059683402f12",
        "experiments/e09-optimizer-minimal-loop/test_e09.py": "b64c97ea2e0570a5",
        "runs/e09-optimizer-minimal-loop/e09_results.json": "08dc64da077ad7fe",
        "runs/e09-reconciliation/a3_determinism.json": "cf721cada7b0b7b5",
        "runs/e09-reconciliation/c3_human_audit_blind.csv": "0b163037f933e916",
        "runs/e09-reconciliation/c3_human_audit_key.json": "373abc7865e94908",
        # Archived OP-01 D-only parquets
        "runs/archive/scratch-2026-12-02/op01_explore/results/tacit_9b/Q063_D_train_A.parquet": "a2901ff9",
        "runs/archive/scratch-2026-12-02/op01_explore/results/tacit_9b/Q063_D_cal.parquet": "0688a7b1",
        "runs/archive/scratch-2026-12-02/op01_explore/results/tacit_9b/Q064_D_train_A.parquet": "7f197120",
        "runs/archive/scratch-2026-12-02/op01_explore/results/tacit_9b/Q064_D_cal.parquet": "a8fb155b",
        "runs/archive/scratch-2026-12-02/op01_explore/results/gemini_dm/Q063_D_train_A.parquet": "4b431bb2",
        "runs/archive/scratch-2026-12-02/op01_explore/results/gemini_dm/Q064_D_cal.parquet": "d3ddf689",
        # Archived file-SHA manifests without internal hash field (E09 §2.1)
        "runs/archive/scratch-2026-12-02/op12_explore/val_frozen/frozen_val_manifest.json": "f54f958f021cd7c2",
        "runs/archive/scratch-2026-12-02/op13_explore/val_frozen/frozen_val_manifest.json": "3ea4d787d09a4f5d",
        "runs/archive/scratch-2026-12-02/op16_explore/val_frozen/frozen_val_manifest.json": "cf980589326511ed",
        "runs/archive/scratch-2026-12-02/op18_explore/val_frozen/frozen_val_manifest.json": "ca68d47c3356074e",
    }

    e09_manifest_recorded_prefixes: dict[str, str] = {
        "op01": "77149945f03e9d78",
        "op02": "05078bbbd52b",
        "op03": "5c95b6f8f50f",
        "op04": "04ddb961f7a1",
        "op05": "ad33b3e2cfa6",
        "op06": "7ea7f15418bb",
        "op07": "51dd8caa2aec",
        "op08": "e282cdc3637cea56",
        "op09": "215aa2eba6a389ca",
        "op10": "0bfbf1e517af10ad",
        "op11": "6f4043ce2979fa3b",
        "op14": "5f01eb569a0eaa94",
        "op15": "7cc6e11943f44d3c",
        "op17": "bb09cf72044a0e5f",
        "op19": "216297892b865e98",
        "op20": "7dcc9288fc051cdf",
        "op21": "7f7c9d87d1d9aa33",
        "op22": "4f3a737a887d3674",
    }

    file_checks: list[dict[str, Any]] = []
    mismatches: list[str] = []
    for rel, pref in e09_expected_prefixes.items():
        p = REPO_ROOT / rel
        if not p.exists():
            file_checks.append({"path": rel, "expected_prefix": pref, "actual": None, "match": False})
            mismatches.append(f"MISSING: {rel}")
            continue
        actual = sha256_file(p)
        ok = actual.startswith(pref)
        file_checks.append({"path": rel, "expected_prefix": pref, "actual": actual, "match": ok})
        if not ok:
            mismatches.append(f"HASH MISMATCH: {rel} expected={pref} actual={actual[:16]}")

    op_manifest_checks: dict[str, Any] = {}
    for i in range(1, 23):
        op = f"op{i:02d}"
        mp = ARCHIVE_ROOT / f"{op}_explore/val_frozen/frozen_val_manifest.json"
        if not mp.exists():
            op_manifest_checks[op] = {"exists": False}
            mismatches.append(f"MISSING MANIFEST: {mp}")
            continue
        info = check_manifest_internal_hash(mp)
        if op in e09_manifest_recorded_prefixes:
            pref = e09_manifest_recorded_prefixes[op]
            info["e09_expected_prefix"] = pref
            info["e09_match"] = bool(info["recorded"] and info["recorded"].startswith(pref))
            if not info["e09_match"]:
                mismatches.append(f"OP MANIFEST E09 MISMATCH: {op} expected={pref} got={info['recorded']}")
        op_manifest_checks[op] = info

    # 3. Also cross-check all 8 E2 files against E08 preflight/input-verification.json
    e08_preflight = REPO_ROOT / "runs/operator-zoo-independent/v1/preflight/input-verification.json"
    e2_checks: list[dict[str, Any]] = []
    if e08_preflight.exists():
        pf = json.loads(e08_preflight.read_text(encoding="utf-8"))
        items = pf if isinstance(pf, list) else pf.get("files", [])
        for item in items:
            p = Path(item["path"]) if os.path.isabs(item["path"]) else (REPO_ROOT / item["path"])
            actual = sha256_file(p) if p.exists() else None
            ok = (actual == item["sha256"])
            e2_checks.append({"path": item["path"], "expected": item["sha256"], "actual": actual, "match": ok})
            if not ok:
                mismatches.append(f"E2 PREFLIGHT MISMATCH: {item['path']}")

    # Count cache files per subdir in archive
    cache_counts: dict[str, int] = {}
    for sub in (
        "op01_explore/results/gemini_dm/cache",
        "zoo_common/cache/qwen35_9b",
        "zoo_common/cache/tacit_9b",
        "zoo_common/cache/qwen27b",
        "zoo_common/cache/qwen3_embed_8b",
    ):
        cnt = sum(1 for k in manifest_entries if k.startswith(sub + "/"))
        cache_counts[sub] = cnt

    summary = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "archive_root": str(ARCHIVE_ROOT),
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_sha,
        "total_archived_files": len(manifest_entries),
        "total_archived_bytes": total_bytes,
        "cache_file_counts": cache_counts,
        "e09_file_checks_total": len(file_checks),
        "e09_file_checks_passed": sum(1 for c in file_checks if c["match"]),
        "e09_op_manifests_checked": len(op_manifest_checks),
        "e09_op_manifests_recorded_matched": sum(
            1 for v in op_manifest_checks.values() if v.get("e09_match") is True
        ),
        "e2_preflight_checks_total": len(e2_checks),
        "e2_preflight_checks_passed": sum(1 for c in e2_checks if c["match"]),
        "mismatches": mismatches,
        "file_checks": file_checks,
        "op_manifest_checks": op_manifest_checks,
        "e2_checks": e2_checks,
    }
    out_path = OUT_DIR / "phase0_verification.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Phase 0] Verification summary saved to {out_path}")
    print(f"  E09 file checks: {summary['e09_file_checks_passed']}/{summary['e09_file_checks_total']}")
    print(f"  E09 OP manifests recorded match: {summary['e09_op_manifests_recorded_matched']}/{len(e09_manifest_recorded_prefixes)}")
    print(f"  E2 preflight checks: {summary['e2_preflight_checks_passed']}/{summary['e2_preflight_checks_total']}")
    print(f"  Cache counts: {cache_counts}")
    print(f"  Mismatches: {len(mismatches)}")
    for m in mismatches:
        print("  !!", m)


if __name__ == "__main__":
    main()
