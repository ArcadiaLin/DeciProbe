"""Lossless, independent runs/ groups. Requires Python >=3.12, GNU tar and zstd.

python archive/runs_storage.py pack PACKS --source runs --plan plan.json --jobs 4
python archive/runs_storage.py verify PACKS [--source runs] [--group NAME ...]
python archive/runs_storage.py restore PACKS --out NEW_RUNS [--group NAME ...]

Plan: {"name": ["relative/root", ...]}. Roots must be disjoint. No globbing,
no symlinks, no in-place extraction, and no automatic removal of originals.
Restore only trusted archives. Verify the external manifest pin before transport.
"""

import argparse
import gzip
import hashlib
import json
import os
import re
import stat
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

FORMAT = "runs-tar-zstd-v1"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate(groups):
    seen = set()
    require(groups, "empty plan")
    for group, roots in groups.items():
        require(re.fullmatch("[a-z0-9][a-z0-9_-]*", group), group)
        require(isinstance(roots, list) and roots, group)
        for rel in roots:
            p = Path(rel)
            require(p.parts and str(p) == rel and not p.is_absolute() and ".." not in p.parts, rel)
            require(p not in seen, rel)
            seen.add(p)
    for p in seen:
        require(seen.isdisjoint(p.parents), f"overlapping roots: {p}")


def paths(base, roots):
    def walk(rel):
        mode = os.lstat(base / rel).st_mode
        require(stat.S_ISREG(mode) or stat.S_ISDIR(mode), f"unsupported file: {rel}")
        yield rel
        if stat.S_ISDIR(mode):
            for name in sorted(os.listdir(base / rel)):
                yield from walk(f"{rel}/{name}")

    for root in sorted(roots):
        for parent in Path(root).parents:
            require(not (base / parent).is_symlink(), parent)
        yield from walk(root)


def inventory(base, names):
    # Inode numbers are not portable; represent hard links by their first path.
    links = {}
    for rel in names:
        path = base / rel
        s = path.lstat()
        first = None
        digest = None
        if stat.S_ISREG(s.st_mode):
            if s.st_nlink > 1:
                first = links.setdefault((s.st_dev, s.st_ino), rel)
            digest = sha(path)
        else:
            require(stat.S_ISDIR(s.st_mode), path)
        row = [
            rel,
            digest,
            s.st_size if digest else 0,
            stat.S_IMODE(s.st_mode),
            s.st_mtime_ns,
            first,
        ]
        yield row


def pack(job):
    base, folder, key, roots = job
    names = list(paths(base, roots))
    tar = folder / f"{key}.tar.zst"
    index = folder / f"{key}.jsonl.gz"
    count = size = 0
    with gzip.GzipFile(str(index), "xb", mtime=0, compresslevel=3) as f:
        for row in inventory(base, names):
            f.write(json.dumps(row, separators=(",", ":")).encode() + b"\n")
            count += int(row[1] is not None)
            size += row[2]
    # Interleave equivalent filenames from successive V3 runs to exploit the
    # zstd window, without discarding even one file or changing its bytes.
    if key.startswith("slice"):
        names.sort(key=lambda name: name.partition("/")[2])
    subprocess.run(
        [
            "tar",
            "--format=pax",
            "--pax-option=delete=atime,delete=ctime",
            "--numeric-owner",
            "-I",
            "zstd -T3 -8 --long=27",
            "-cf",
            tar,
            "-C",
            base,
            "--no-recursion",
            "--null",
            "--files-from=-",
        ],
        input=b"".join(os.fsencode(n) + b"\0" for n in names),
        check=True,
    )
    print("packed", key, count, size, tar.stat().st_size, flush=True)
    return {
        "roots": roots,
        "entries": len(names),
        "files": count,
        "bytes": size,
        "archive_sha256": sha(tar),
        "index_sha256": sha(index),
        "compressed": tar.stat().st_size,
    }


def compare(base, roots, index, count):
    n = 0
    with gzip.open(index, "rb") as lines:
        for row, line in zip(inventory(base, paths(base, roots)), lines, strict=True):
            require(row == json.loads(line), f"changed: {base / row[0]}")
            n += 1
    require(n == count, index)


def unpack(job):
    base, folder, key, record, out = job
    tar = folder / f"{key}.tar.zst"
    index = folder / f"{key}.jsonl.gz"
    require(sha(tar) == record["archive_sha256"], tar)
    require(sha(index) == record["index_sha256"], index)
    if out is not None:
        subprocess.run(
            [
                "tar",
                "--zstd",
                "--keep-old-files",
                "--delay-directory-restore",
                "--no-same-owner",
                "--same-permissions",
                "-xf",
                tar,
                "-C",
                out,
            ],
            check=True,
        )
        compare(out, record["roots"], index, record["entries"])
    else:
        subprocess.run(["zstd", "-qt", tar], check=True)
    if base is not None:
        compare(base, record["roots"], index, record["entries"])
    print("checked", key, record["files"], flush=True)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("action", choices=["pack", "verify", "restore"])
    ap.add_argument("folder", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--source", type=Path)
    ap.add_argument("--plan", type=Path)
    ap.add_argument("--group", action="append")
    ap.add_argument("--jobs", type=int, default=2)
    args = ap.parse_args()
    os.umask(0o077)
    for var in ("TAR_OPTIONS", "ZSTD_CLEVEL", "ZSTD_NBTHREADS"):
        os.environ.pop(var, None)
    folder = args.folder.resolve()
    base = args.source.resolve() if args.source else None
    manifest = folder / "manifest.json"
    packing = args.action == "pack"
    require(bool(args.out) == (args.action == "restore"), "--out is for restore only")
    if packing:
        require(args.plan and base and not args.group, "pack needs --plan and --source, no --group")
        require(not folder.is_relative_to(base), "keep archives outside source")
        plan = json.loads(args.plan.read_bytes())
        validate(plan)
        folder.mkdir(parents=True)
        jobs = [(base, folder, k, v) for k, v in plan.items()]
        with ProcessPoolExecutor(args.jobs) as pool:
            groups = dict(zip(plan, pool.map(pack, jobs), strict=True))
        with manifest.open("x") as f:
            json.dump({"format": FORMAT, "groups": groups}, f, indent=2)
    else:
        require(not args.plan, "--plan is for pack only")
        doc = json.loads(manifest.read_bytes())
        require(doc["format"] == FORMAT, "wrong manifest format")
        groups = doc["groups"]
        validate({k: v["roots"] for k, v in groups.items()})
        if args.group:
            groups = {k: groups[k] for k in args.group}
        if args.out:
            args.out.mkdir(parents=True)
        jobs = [(base, folder, k, v, args.out) for k, v in groups.items()]
        with ProcessPoolExecutor(args.jobs) as pool:
            list(pool.map(unpack, jobs))
    print(
        args.action,
        len(groups),
        "groups",
        sum(v["files"] for v in groups.values()),
        "files, manifest sha256:",
        sha(manifest),
    )


if __name__ == "__main__":
    main()
