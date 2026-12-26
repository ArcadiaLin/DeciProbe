"""Lossless cold storage for three historical Main4 runs. Python 3.12+, stdlib only.

    python archive/main4_store.py pack COLD --source runs/main4 --jobs 6
    python archive/main4_store.py verify COLD [--source runs/main4] --jobs 6
    python archive/main4_store.py restore COLD --out NEW_MAIN4 [--task movie_same]

Paths are relative to Main4, NOT to runs/. Restore creates a new directory only.
Each ZIP member's comment is its original SHA-256. The pin printed by pack is
for manifest.json, which covers every ZIP. No source file is moved or deleted.
"""

import argparse
import json
import os
import stat
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import file_digest, sha256
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

RUNS = ("replay-a-v1", "replay-a-v2", "adaptive-pointwise-v1")
FORMAT = "main4-cold-1"


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def inventory(source):
    """Group by run and task; keep certificates, errors, logs and locks too."""
    groups = defaultdict(list)

    def fail(exc):
        raise exc

    for run in RUNS:
        root = source / run
        check(root.is_dir() and not root.is_symlink(), root)
        for base, dirs, names in os.walk(root, onerror=fail):
            for name in dirs:
                check(not (Path(base) / name).is_symlink(), name)
            rel = Path(base).relative_to(source)
            parts = rel.parts
            task = parts[4] if len(parts) >= 5 and parts[1] in ("cal", "test") else "_meta"
            for name in names:
                groups[run, task].append(str(rel / name))
    return {key: sorted(names) for key, names in groups.items()}


def pack_one(args):
    folder, source, run, task, paths = args
    target = folder / f"{run}--{task}.zip"
    size = 0
    with ZipFile(target, "x", allowZip64=True) as z:
        for rel in paths:
            p = source / rel
            check(stat.S_ISREG(p.lstat().st_mode), p)
            data = p.read_bytes()
            info = ZipInfo(rel)
            info.comment = sha256(data).hexdigest().encode()
            # .trace already contains a zstd frame. Don't recompress it.
            codec = ZIP_STORED if rel.endswith(".trace") else ZIP_DEFLATED
            z.writestr(info, data, compress_type=codec, compresslevel=2)
            size += len(data)
    return {
        "name": target.name,
        "task": task,
        "run": run,
        "count": len(paths),
        "size": size,
        "sha256": digest(target),
    }


def load(folder):
    manifest = json.loads((folder / "manifest.json").read_bytes())
    check(manifest["format"] == FORMAT, "not a Main4 cold archive")
    shards = manifest["shards"]
    check(len({s["name"] for s in shards}) == len(shards), "duplicate shard")
    for s in shards:
        check(
            s["name"] == f"{s['run']}--{s['task']}.zip"
            and s["run"] in RUNS
            and Path(s["name"]).name == s["name"],
            s["name"],
        )
    return shards


def read_member(z, info):
    rel = PurePosixPath(info.filename)
    check(
        not rel.is_absolute()
        and ".." not in rel.parts
        and "\\" not in info.filename
        and rel.parts[0] in RUNS
        and str(rel) == info.filename,
        info.filename,
    )
    data = z.read(info)
    check(sha256(data).hexdigest().encode() == info.comment, info.filename)
    return data


def restore_one(args):
    folder, s, output, source, paths = args
    p = folder / s["name"]
    check(digest(p) == s["sha256"], p)
    size = 0
    with ZipFile(p) as z:
        names = z.namelist()
        check(len(names) == len(set(names)) == s["count"], p)
        if paths is not None:
            check(names == paths, f"source file list changed: {p}")
        for info in z.infolist():
            data = read_member(z, info)
            size += len(data)
            if source:
                check((source / info.filename).read_bytes() == data, info.filename)
            if output:
                dest = output / info.filename
                dest.parent.mkdir(exist_ok=True, parents=True)
                with dest.open("xb") as f:
                    f.write(data)
    check(size == s["size"], p)
    return s


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("operation", choices=["pack", "verify", "restore"])
    ap.add_argument("folder", type=Path)
    ap.add_argument("--source", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--task", help="one task plus run metadata; restore only")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    folder, source = args.folder, args.source
    if (args.operation == "restore") != bool(args.out) or (args.task and not args.out):
        ap.error("use --out and optional --task only for restore")
    if args.operation == "pack" and not source:
        ap.error("pack requires --source")
    os.umask(0o077)
    groups = inventory(source) if source else None
    if args.operation == "pack":
        folder.mkdir(parents=True)
        jobs = [(folder, source, *key, names) for key, names in groups.items()]
        jobs.sort(key=lambda job: -len(job[-1]))
        worker = pack_one
    else:
        shards = load(folder)
        if groups is not None:
            check(set(groups) == {(s["run"], s["task"]) for s in shards}, "source shards changed")
        if args.task:
            check(any(s["task"] == args.task for s in shards), "unknown task")
            shards = [s for s in shards if s["task"] in (args.task, "_meta")]
        if args.out:
            args.out.mkdir(parents=True)
        jobs = [
            (folder, s, args.out, source, groups[s["run"], s["task"]] if groups else None)
            for s in sorted(shards, key=lambda s: -s["size"])
        ]
        worker = restore_one
    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(worker, jobs))
    manifest = folder / "manifest.json"
    if args.operation == "pack":
        doc = {"format": FORMAT, "shards": sorted(results, key=lambda r: r["name"])}
        with manifest.open("x") as f:
            json.dump(doc, f, indent=2)
    print(
        args.operation,
        len(results),
        "shards,",
        sum(s["count"] for s in results),
        "files,",
        sum(s["size"] for s in results),
        "bytes; manifest sha256:",
        digest(manifest),
    )


if __name__ == "__main__":
    main()
