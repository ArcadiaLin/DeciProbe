# /// script
# requires-python = ">=3.12"
# dependencies = ["pyarrow==26.0.1", "msgspec==0.21.1"]
# ///
"""Derive a portable, read-only execution view from a verified Main4 cold archive.

uv run archive/main4_compact.py COLD NEW_FOLDER --jobs 12
uv run archive/main4_compact.py COLD FOLDER --check-existing --jobs 12

Check mode recomputes the projection from original files and compares each row.
It can finish a complete build missing only its manifest. Never overwrites one.

Read runs/*.parquet with PyArrow. One row per original cal/test pair; path is
relative to Main4 without suffix. summary is the exact JSON file. execution is
UTF-8 JSON using the original snapshot-relative indices and '=' references
(see bundle/runtime/experiments/main4/traces.py). Unlike a .trace it is NOT an
input to the old auditor. Read requests in order, split by waves[].requests.
Selected original bytes are in diagnostics/*.parquet, joined on path. Metadata
ZIPs include the original protocols, selection, reports and certificates.
Use main4_store.py restore with COLD for exact originals, never infer omissions.
"""

import argparse
import json
import os
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import msgspec as ms
import pyarrow as pa
import pyarrow.parquet as pq
from main4_store import check, digest, load, read_member

ZSTD = pa.Codec("zstd")
RAW = dict[str, ms.Raw]
SCHEMA = pa.schema(
    [
        ("path", pa.string()),
        ("task", pa.string()),
        ("split", pa.string()),
        ("arm", pa.string()),
        ("seed", pa.int64()),
        ("stop_reason", pa.string()),
        ("n_waves", pa.int64()),
        ("n_requests", pa.int64()),
        ("n_returned", pa.int64()),
        ("total_cost", pa.float64()),
        ("reference_utility", pa.float64()),
        ("gold_utility", pa.float64()),
        ("exception", pa.bool_()),
        ("full", pa.bool_()),
        ("summary", pa.binary()),
        ("execution", pa.binary()),
    ]
)
DETAIL = pa.schema([("path", pa.string()), ("trace", pa.binary())])


def project(data, row):
    """Copy retained raw JSON values without rounding receipts or ledger balances."""
    raw = ZSTD.decompress(data[8:], int.from_bytes(data[:8], "big"), asbytes=True)
    packed = ms.json.decode(raw, type=RAW)
    if bytes(packed.get("format", b"")) != b'"main4-trace-v1"':
        return None  # keep unexpected/raw shapes intact, not as index-based records
    doc = ms.json.decode(packed["doc"], type=RAW)
    rq = ms.json.decode(packed["requests"], type=RAW)
    decisions = ms.json.decode(doc["decisions"], type=RAW)
    waves = ms.json.decode(doc["waves"], type=list[RAW])
    for wave in waves:
        wave.pop("policy", None)
    checks = row["audit"]["checks"]
    n = sum(int(bytes(w.get("requests", b"0"))) for w in waves)
    check(n == checks["dispatched"] == len(ms.json.decode(rq.get("key", b"[]"))), "action count")
    check(len(waves) == row["n_waves"], "wave count")
    check(len(ms.json.decode(doc["returned"])) == row["metrics"]["n_returned"], "return count")
    check(ms.json.decode(doc["ledger"]) == row["ledger"], "ledger")
    check(ms.json.decode(doc["stop_reason"]) == row["stop_reason"], "stop reason")
    # Keep exceptions to implicit dependencies, closures and failed evidence.
    doc["decisions"] = {k: decisions[k] for k in ("closed_by", "deps", "failed") if k in decisions}
    doc["waves"] = waves
    rq.pop("gain", None)
    return ms.json.encode(
        {
            "format": "main4-execution-v1",
            "source_digest": packed["original"],
            "doc": doc,
            "requests": rq,
            "results": packed["results"],
        }
    )


def make_row(path, summary, trace):
    s = ms.json.decode(summary)
    check(sha256(trace).hexdigest() == s["trace_sha256"] and len(trace) == s["trace_bytes"], path)
    audit, metrics, cell = s["audit"], s["metrics"], s["cell"]
    execution = project(trace, s)
    issue = bool(
        execution is None
        or not audit["ok"]
        or audit["warnings"]
        or audit["failures"]
        or audit["checks"]["n_failures"]
        or s["overruns"]
        or s["unfulfilled"]
        or s["n_unverified"]
    )
    primary = (
        s["split"] == "test"
        and cell["objective"] == "U_bal"
        and cell["backend"] == "primary_wave_surface"
        and s["arm"] in ("main_optimizer", "abl_fixed_batch_w32")
    )
    return {
        "path": path,
        "task": cell["task"],
        "split": s["split"],
        "arm": s["arm"],
        "seed": s["seed"],
        "stop_reason": s["stop_reason"],
        "n_waves": s["n_waves"],
        "n_requests": audit["checks"]["dispatched"],
        "n_returned": metrics["n_returned"],
        "total_cost": metrics["total_cost"],
        "reference_utility": metrics["reference"]["utility"],
        "gold_utility": None if metrics["gold"] is None else metrics["gold"]["utility"],
        "exception": issue,
        "full": issue or primary,
        "summary": summary,
        "execution": execution,
    }


def chunks(cold, out, shard, verifying):
    """Bound shard sizes and keep every unpaired failure artifact."""
    src = cold / shard["name"]
    check(digest(src) == shard["sha256"], src)
    if shard["task"] == "_meta":
        if not verifying:
            shutil.copyfile(src, out / "metadata" / src.name)
        check(digest(out / "metadata" / src.name) == shard["sha256"], src)
        return []
    jobs = []
    with ZipFile(src) as z:
        names = set(z.namelist())
        size = 0
        start = 0
        count = 0
        for info in z.infolist():
            name = info.filename
            if not name.endswith(".trace"):
                continue
            names.remove(name)
            names.remove(name[:-6] + ".json")
            size += info.file_size
            count += 1
            if size >= 256 << 20:
                jobs.append((src, out, start, count))
                start = count
                size = 0
        if start < count:
            jobs.append((src, out, start, count))
        for name in sorted(names):
            check(".error-" in name, name)
            data = read_member(z, z.getinfo(name))
            dest = out / "errors" / name
            if not verifying:
                dest.parent.mkdir(parents=True, exist_ok=True)
                with dest.open("xb") as f:
                    f.write(data)
            check(dest.read_bytes() == data, name)
    return jobs


def write_chunk(args, verifying):
    src, out, start, end = args
    name = f"{src.stem}--{start:06}.parquet"
    runs = out / "runs" / name
    details = out / "diagnostics" / name
    counts = Counter()
    # Hash logical values, not Arrow buffer bytes: padding and slots under
    # nulls (e.g. no external gold on cal) are deliberately unspecified.
    expected = sha256()
    with ZipFile(src) as z, ExitStack() as stack:
        writer = extra = None
        if not verifying:
            writer = stack.enter_context(
                pq.ParquetWriter(
                    runs,
                    SCHEMA,
                    compression="zstd",
                    compression_level=3,
                    use_dictionary=["arm", "task", "split", "stop_reason"],
                    write_statistics=["path", "task", "arm", "split", "seed", "full", "exception"],
                    write_batch_size=16,
                    data_page_size=4 << 20,
                )
            )
            extra = stack.enter_context(
                pq.ParquetWriter(
                    details,
                    DETAIL,
                    compression=None,
                    use_dictionary=False,
                    write_statistics=["path"],
                )
            )
        paths = [i for i in z.infolist() if i.filename.endswith(".trace")][start:end]
        rows = []
        full = []
        size = 0
        for ix, info in enumerate(paths):
            path = info.filename[:-6]
            trace = read_member(z, info)
            summary = read_member(z, z.getinfo(path + ".json"))
            try:
                row = make_row(path, summary, trace)
            except Exception as exc:
                raise ValueError(path) from exc
            rows.append(row)
            counts.update(
                rows=1,
                full=int(row["full"]),
                exceptions=int(row["exception"]),
                fallback=int(row["execution"] is None),
                requests=row["n_requests"],
            )
            if row["full"]:
                full.append({"path": path, "trace": trace})
                size += len(trace)
            size += len(summary) + len(row["execution"] or b"")
            if size >= 16 << 20 or ix + 1 == len(paths):
                for batch, schema, w in [(rows, SCHEMA, writer), (full, DETAIL, extra)]:
                    if batch:
                        table = pa.Table.from_pylist(batch, schema=schema)
                        if w is not None:
                            w.write_table(table)
                        expected.update(ms.msgpack.encode(table.to_pydict()))
                        batch.clear()
                size = 0
    check(counts["rows"] == end - start, name)
    # Read back row groups in the same order, even when only some have details.
    actual = sha256()
    a = pq.ParquetFile(runs)
    b = pq.ParquetFile(details) if details.exists() else None
    j = 0
    for i in range(a.num_row_groups):
        t = a.read_row_group(i, use_threads=False).to_pydict()
        actual.update(ms.msgpack.encode(t))
        if any(t["full"]):
            check(b is not None, details)
            actual.update(ms.msgpack.encode(b.read_row_group(j, use_threads=False).to_pydict()))
            j += 1
    check(b is None or j == b.num_row_groups, details)
    check(expected.digest() == actual.digest(), f"readback: {name}")
    if not j and not verifying:
        details.unlink()
    return name, counts


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("cold", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--check-existing", action="store_true")
    args = ap.parse_args()
    cold, out = args.cold, args.out
    os.umask(0o077)
    if not args.check_existing:
        out.mkdir(parents=True)
        for folder in ["metadata", "runs", "diagnostics"]:
            (out / folder).mkdir()
    counts = Counter()
    source = load(cold)
    with ProcessPoolExecutor(args.jobs) as pool:
        work = []
        for s in sorted(source, key=lambda s: -s["size"]):
            for job in chunks(cold, out, s, args.check_existing):
                work.append(pool.submit(write_chunk, job, args.check_existing))
        for i, future in enumerate(as_completed(work), 1):
            name, stats = future.result()
            counts.update(stats)
            if i % 10 == 0:
                print(i, len(work), name, counts, flush=True)
    manifest = out / "manifest.json"
    files = {
        str(p.relative_to(out)): digest(p)
        for p in sorted(out.rglob("*"))
        if p.is_file() and p != manifest
    }
    doc = {
        "format": "main4-execution-v1",
        "cold_sha256": digest(cold / "manifest.json"),
        "script_sha256": digest(Path(__file__)),
        "pyarrow": pa.__version__,
        "msgspec": ms.__version__,
        "counts": counts,
        "files": files,
    }
    if args.check_existing and manifest.exists():
        previous = json.loads(manifest.read_bytes())
        for key in ("format", "cold_sha256", "counts", "files"):
            check(previous[key] == doc[key], key)
    else:
        with manifest.open("x") as f:
            json.dump(doc, f, indent=2)
    print(counts, digest(out / "manifest.json"))


if __name__ == "__main__":
    main()
