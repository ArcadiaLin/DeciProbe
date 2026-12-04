"""Read-only dataset inspection, shared by the notebook and the inventory CLI."""
from __future__ import annotations

import argparse
import ast
import html
import itertools
import json
from pathlib import Path
import zipfile

import pandas as pd
import pyarrow.parquet as pq


def find_repo_root(start: Path | None = None) -> Path:
    start = (start or Path(__file__)).resolve()
    start = start.parent if start.is_file() else start
    for candidate in (start, *start.parents):
        if (candidate / "AGENTS.md").is_file() and (candidate / "references").is_dir():
            return candidate
    raise FileNotFoundError("未找到仓库根目录；请从 textual-view 内启动。")


REPO_ROOT = find_repo_root()
DATA_ROOT = REPO_ROOT / "references/datasets"
MANIFEST_PATH = DATA_ROOT / "_source_metadata/baseline-benchmarks-20261203/manifest.json"
STRETTO_ROOT = DATA_ROOT / "stretto-benchmarks"
STRETTO_EVAL = STRETTO_ROOT / "reasondb/evaluation"
STRETTO_FILES = STRETTO_EVAL / "benchmarks/files"
STRETTO_LABELS = STRETTO_EVAL / "ground_truth"


def load_manifest() -> dict:
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"缺少下载清单：{MANIFEST_PATH}")
    return json.loads(MANIFEST_PATH.read_text())


def file_inventory() -> pd.DataFrame:
    """Check current file presence/size; do not rehash the 1.7 GB ZIP on every preview."""
    rows = []
    for item in load_manifest()["files"]:
        path = DATA_ROOT / item["path"]
        size = path.stat().st_size if path.is_file() else None
        rows.append({
            "dataset": item["group"], "file": item["relative"],
            "bytes": size, "size_MB": round(size / 1e6, 3) if size is not None else None,
            "present_size_matches": size == item["bytes"],
            "records_at_download": item.get("parquet_records", item.get("jsonl_records", item.get("csv_records"))),
            "sha256_at_download": item["sha256"],
        })
    return pd.DataFrame(rows)


def read_jsonl_head(path: Path, limit: int = 3) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        records = (json.loads(line) for line in stream if line.strip())
        return list(itertools.islice(records, limit))


def biodex_splits() -> pd.DataFrame:
    rows = []
    for path in sorted((DATA_ROOT / "biodex-reactions/data").glob("*.parquet")):
        pf = pq.ParquetFile(path)
        rows.append({"split": path.name.split("-")[0], "file": path.name,
                     "rows": pf.metadata.num_rows, "columns": len(pf.schema_arrow),
                     "size_MB": round(path.stat().st_size / 1e6, 3)})
    if not rows:
        raise FileNotFoundError("缺少 BioDEX Parquet 文件。")
    return pd.DataFrame(rows)


def biodex_schema() -> pd.DataFrame:
    path = sorted((DATA_ROOT / "biodex-reactions/data").glob("train-*.parquet"))[0]
    return pd.DataFrame([{"field": f.name, "arrow_type": str(f.type), "nullable": f.nullable}
                         for f in pq.ParquetFile(path).schema_arrow])


def biodex_head(split: str = "train", limit: int = 3) -> pd.DataFrame:
    paths = sorted((DATA_ROOT / "biodex-reactions/data").glob(f"{split}-*.parquet"))
    if not paths:
        raise FileNotFoundError(f"缺少 BioDEX {split} 文件。")
    if limit <= 0:
        raise ValueError("limit 必须大于 0。")
    batches = pq.ParquetFile(paths[0]).iter_batches(batch_size=limit)
    return next(batches).to_pandas()


def dataframe_schema(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name in frame.columns:
        series = frame[name]
        nonempty = series.dropna()
        value = nonempty.iloc[0] if len(nonempty) else None
        rows.append({"field": name, "pandas_dtype": str(series.dtype),
                     "missing_in_loaded_rows": int(series.isna().sum()),
                     "example": str(value)[:160] if value is not None else None})
    return pd.DataFrame(rows)


def show_record(record: dict, max_chars: int = 1800) -> None:
    """Escape all source text; display clipping never changes the loaded record."""
    from IPython.display import HTML, display

    parts = ["<div style='max-width:1100px'>"]
    for field, value in record.items():
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str, indent=2)
        clipped = text[:max_chars]
        suffix = f"\n… 展示前 {max_chars:,} / {len(text):,} 字符；内存中的原值未截断。" if len(text) > max_chars else ""
        parts.append(f"<details open><summary><b>{html.escape(str(field))}</b> · {len(text):,} 字符</summary>"
                     "<pre style='white-space:pre-wrap;overflow-wrap:anywhere;max-height:22em;overflow:auto;"
                     "padding:10px;border:1px solid #ccc'>"
                     f"{html.escape(clipped + suffix)}</pre></details>")
    display(HTML("".join(parts) + "</div>"))


def read_enron(index: int = 0) -> dict:
    labels = pd.read_csv(STRETTO_LABELS / "emails/enron-eval.csv").sort_values("_index_emails")
    row = labels.loc[labels["_index_emails"] == index]
    if len(row) != 1:
        raise ValueError(f"邮件索引 {index} 没有唯一对应标签。")
    record = row.iloc[0].to_dict()
    name = record["filename"]
    if Path(name).name != name:
        raise ValueError("邮件清单包含非文件名路径。")
    path = STRETTO_ROOT / "palimpzest/testdata/enron-eval" / name
    record["raw_email"] = path.read_text(encoding="utf-8", errors="replace")
    return record


def query_expressions(dataset: str, limit: int = 12) -> pd.DataFrame:
    """Inspect published query literals via AST, without importing Stretto or running it."""
    path = STRETTO_EVAL / "benchmarks" / f"{dataset}.py"
    source = path.read_text()
    rows = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        for kw in node.keywords:
            if kw.arg == "expression" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                kind = node.func.id if isinstance(node.func, ast.Name) else ast.unparse(node.func)
                rows.append({"source_line": node.lineno, "source_constructor": kind, "expression": kw.value.value})
    return pd.DataFrame(sorted(rows, key=lambda x: x["source_line"])[:limit])


def fever_evidence_rows(claim: dict) -> pd.DataFrame:
    rows = []
    for set_index, evidence_set in enumerate(claim.get("evidence", [])):
        for annotation_id, evidence_id, page_id, sentence_id in evidence_set:
            rows.append({"evidence_set": set_index, "annotation_id": annotation_id,
                         "evidence_id": evidence_id, "page_id": page_id, "sentence_id": sentence_id})
    return pd.DataFrame(rows)


def wiki_head(limit: int = 2) -> tuple[dict, list[dict]]:
    """Read only a few nonempty records from the first real ZIP member; skip macOS metadata."""
    path = DATA_ROOT / "fever/wiki-pages.zip"
    with zipfile.ZipFile(path) as archive:
        members = [
            i for i in sorted(archive.infolist(), key=lambda i: i.filename)
            if i.filename.startswith("wiki-pages/") and i.filename.endswith(".jsonl")
        ]
        summary = {"zip_bytes": path.stat().st_size, "wiki_shards": len(members),
                   "wiki_uncompressed_bytes": sum(i.file_size for i in members),
                   "preview_shard": members[0].filename}
        records = []
        with archive.open(members[0]) as stream:
            for line in stream:
                record = json.loads(line)
                if record.get("id") and record.get("text"):
                    records.append(record)
                if len(records) >= limit:
                    break
        return summary, records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    inventory = file_inventory()
    payload = {"source_manifest": str(MANIFEST_PATH.relative_to(REPO_ROOT)),
               "sources": load_manifest()["sources"],
               "biodex_splits": biodex_splits().to_dict("records"),
               "files": json.loads(inventory.to_json(orient="records"))}
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
        print(f"已保存：{args.output}")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
