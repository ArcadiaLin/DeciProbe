"""Build nested, seed-frozen external workloads; never infer missing source labels."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import subprocess
import unicodedata
import zipfile

import pandas as pd

from preview import DATA_ROOT, MANIFEST_PATH, REPO_ROOT, STRETTO_FILES, STRETTO_LABELS, STRETTO_ROOT

EXPERIMENT = Path(__file__).resolve().parent
CONFIG_PATH = EXPERIMENT / "construction_config.json"
DEFAULT_OUTPUT = REPO_ROOT / "runs/e11-dataset-construction/validation-seed42-v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def shuffled(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    # Exactly the permutation primitive used by SemCEB's _shuffle_products.
    return frame.sample(frac=1.0, replace=False, random_state=seed).reset_index(drop=True)


def pairs(left: pd.DataFrame, right: pd.DataFrame | None = None) -> pd.DataFrame:
    if right is None:
        return pd.DataFrame({"left_doc_id": left.doc_id, "right_doc_id": ""})
    return pd.DataFrame([(a, b) for a in left.doc_id for b in right.doc_id],
                        columns=["left_doc_id", "right_doc_id"])


class Builder:
    def __init__(self, output: Path, config: dict):
        self.output, self.config, self.seed = output, config, config["seed"]
        self.sources: dict[str, dict] = {}
        self.source_manifest = json.loads(MANIFEST_PATH.read_text())
        self.expected = {item["path"]: item for item in self.source_manifest["files"]}
        self.queries: list[dict] = []
        self.labels: list[pd.DataFrame] = []
        self.summary: list[dict] = []
        self.selections: dict[str, dict] = {}
        self.diagnostics: dict[str, object] = {}

    def source(self, path: Path) -> Path:
        relative = path.relative_to(DATA_ROOT).as_posix()
        if relative not in self.sources:
            digest = sha256(path)
            expected = self.expected.get(relative)
            if expected is not None and (digest != expected["sha256"] or path.stat().st_size != expected["bytes"]):
                raise ValueError(f"Source changed since acquisition: {relative}")
            self.sources[relative] = {"path": relative, "sha256": digest, "bytes": path.stat().st_size,
                                      "url": expected.get("url") if expected else None}
        return path

    def csv(self, path: Path) -> pd.DataFrame:
        return pd.read_csv(self.source(path))

    def table(self, name: str, frame: pd.DataFrame) -> str:
        if not frame.doc_id.is_unique or frame.doc_id.isna().any():
            raise ValueError(f"Non-unique/missing document IDs: {name}")
        path = f"tables/{name}.parquet"
        (self.output / path).parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(self.output / path, index=False)
        return name

    def select(self, name: str, frame: pd.DataFrame, unit: str, source_split: str) -> pd.DataFrame:
        result = shuffled(frame, self.seed)
        self.selections[name] = {"sampling_unit": unit, "source_split": source_split,
                                 "eligible_count": len(frame), "ordered_doc_ids": result.doc_id.tolist()}
        return result

    def add_query(self, query_id: str, op: str, predicate: str, left_table: str,
                  left_fields: list[str], domain: pd.DataFrame, labels: list,
                  reference: dict, *, right_table: str | None = None,
                  right_fields: list[str] | None = None, domain_kind: str = "all_rows",
                  stage: str = "single", pipeline: str | None = None) -> None:
        domain = domain.reset_index(drop=True).copy()
        if len(labels) != len(domain) or domain.duplicated(["left_doc_id", "right_doc_id"]).any():
            raise ValueError(f"Invalid candidate domain: {query_id}")
        domain.insert(0, "candidate_id", [f"{query_id}:{i:06d}" for i in range(len(domain))])
        domain_path = f"domains/{query_id}.parquet"
        (self.output / domain_path).parent.mkdir(parents=True, exist_ok=True)
        domain.to_parquet(self.output / domain_path, index=False)
        label_frame = domain.copy()
        label_frame.insert(0, "query_id", query_id)
        label_frame["label"] = pd.array(labels, dtype="Int8")
        label_frame["label_status"] = ["unknown" if pd.isna(v) else "source_reference" for v in labels]
        self.labels.append(label_frame)
        bindings = {"a": {"table": left_table, "fields": left_fields}}
        if right_table:
            bindings["b"] = {"table": right_table, "fields": right_fields}
        query = {"id": query_id, "op": op, "filter": predicate,
                 "datasets": ", ".join(f"{alias}:{binding['table']}" for alias, binding in bindings.items()),
                 "bindings": bindings, "candidate_domain": domain_path, "domain_kind": domain_kind,
                 "stage": stage, "pipeline": pipeline, "reference": reference,
                 "evidence_rule": "Use only bindings.fields; provenance and labels must never be model inputs.",
                 "prompt_structure": "R/E/U/G -> P/B/D/O -> optional A; see docs/designs/prompt_structure.md"}
        self.queries.append(query)
        known = label_frame.label.notna()
        self.summary.append({"query_id": query_id, "op": op, "stage": stage,
                             "left_rows": len(pd.read_parquet(self.output / f"tables/{left_table}.parquet")),
                             "right_rows": len(pd.read_parquet(self.output / f"tables/{right_table}.parquet")) if right_table else 0,
                             "candidates": len(domain), "labeled": int(known.sum()),
                             "unknown": int((~known).sum()), "positives": int(label_frame.label.sum()),
                             "selectivity_known": float(label_frame.label[known].mean()) if known.any() else None,
                             "domain_kind": domain_kind})

    def movie(self) -> None:
        source = self.csv(STRETTO_FILES / self.config["movie"]["source"])
        labels = self.csv(STRETTO_LABELS / "movie/movie_reviews_huge.csv")
        if not labels._index_reviews.is_unique or set(labels._index_reviews) != set(range(len(source))):
            raise ValueError("Movie source-label alignment failed")
        labels = labels.set_index("_index_reviews").loc[range(len(source))]
        if not (labels.is_positive + labels.is_negative).eq(1).all():
            raise ValueError("Movie sentiment labels are not binary complements")
        frame = pd.DataFrame({"doc_id": [f"movie_row_{i:05d}" for i in range(len(source))],
                              "source_row": range(len(source)), "review_id": source.reviewid,
                              "review_text": source.reviewtext})
        if frame.review_text.isna().any():
            raise ValueError("Missing Movie review text")
        frame = self.select("movie", frame, "review", "published 10000-review benchmark")
        for size in self.config["filter_sizes"]:
            part = frame.head(size)
            table = self.table(f"movie_sf{size}", part)
            for polarity in ("positive", "negative"):
                self.add_query(f"movie_{polarity}_sf{size}", "filter",
                               f"The review {{a.review_text}} expresses an overall {polarity} opinion of the movie.",
                               table, ["review_text"], pairs(part),
                               labels.loc[part.source_row, f"is_{polarity}"].astype(int).tolist(),
                               {"kind": "published sentiment annotation", "field": f"is_{polarity}",
                                "caveat": "Source sentiment is a reference, not a new independent text-only oracle."})

    def enron(self) -> None:
        labels = self.csv(STRETTO_LABELS / "emails/enron-eval.csv").sort_values("_index_emails")
        if labels._index_emails.tolist() != list(range(len(labels))) or not labels.filename.is_unique:
            raise ValueError("Enron indices/filenames are not unique and contiguous")
        if not labels.mentions_entity.isin([0, 1]).all() or not labels.fraudulent.isin([0, 1]).all():
            raise ValueError("Enron labels are not binary")
        if (labels.fraudulent > labels.mentions_entity).any():
            raise ValueError("Enron final positives outside first-stage survivors")
        emails = []
        for name in labels.filename:
            if Path(name).name != name:
                raise ValueError("Unsafe email filename")
            path = self.source(STRETTO_ROOT / "palimpzest/testdata/enron-eval" / name)
            emails.append(path.read_text(encoding="utf-8", errors="strict"))
        frame = pd.DataFrame({"doc_id": [f"enron:{name}" for name in labels.filename],
                              "source_row": labels._index_emails.tolist(),
                              "filename": labels.filename.tolist(), "email_text": emails})
        frame = self.select("enron", frame, "email", "published enron-eval benchmark")
        labels = labels.set_index("_index_emails")
        for size in self.config["filter_sizes"]:
            part = frame.head(size)
            table = self.table(f"enron_sf{size}", part)
            entity = labels.loc[part.source_row, "mentions_entity"].astype(int).tolist()
            final = labels.loc[part.source_row, "fraudulent"].astype(int).tolist()
            first = "The email {a.email_text} refers to a fraudulent Enron scheme or entity (e.g., Raptor or LJM)."
            second = "The email {a.email_text} does not quote a news article or outside source."
            pipeline = f"enron_scheme_then_nonnews_sf{size}"
            reference = {"kind": "published Enron annotation", "field": "mentions_entity"}
            self.add_query(f"enron_entity_sf{size}", "filter", first, table, ["email_text"],
                           pairs(part), entity, reference, stage="first", pipeline=pipeline)
            conditional = [value if passed else None for value, passed in zip(final, entity)]
            self.add_query(f"enron_nonnews_sf{size}", "filter", second, table, ["email_text"],
                           pairs(part), conditional,
                           {"kind": "conditional published annotation", "field": "fraudulent",
                            "valid_only_when": "mentions_entity == 1",
                            "caveat": "Unknown outside the gold first-stage branch; cannot score unrestricted reordering."},
                           stage="conditional_second", pipeline=pipeline)
            self.add_query(f"enron_pipeline_sf{size}", "filter", f"({first}) AND ({second})", table,
                           ["email_text"], pairs(part), final,
                           {"kind": "published conjunction result", "field": "fraudulent"},
                           stage="final_conjunction", pipeline=pipeline)

    def biodex(self) -> None:
        parser_info = self.config["biodex"]["parser_source"]
        parser_path = DATA_ROOT / "_source_metadata/baseline-benchmarks-20261203/biodex-reaction-extraction.ipynb"
        self.source(parser_path)
        if sha256(parser_path) != parser_info["sha256"]:
            raise ValueError("BioDEX official parser source changed")
        self.sources[parser_path.relative_to(DATA_ROOT).as_posix()]["url"] = (
            f"{parser_info['repository']}/blob/{parser_info['revision']}/{parser_info['path']}")
        train_paths = sorted((DATA_ROOT / "biodex-reactions/data").glob("train-*.parquet"))
        frequency: Counter = Counter()
        for path in train_paths:
            for value in pd.read_parquet(self.source(path), columns=["reactions"]).reactions:
                frequency.update(set(value.split(", ")))
        vocabulary = sorted(frequency, key=lambda name: (-frequency[name], name))[:self.config["biodex"]["vocabulary_size"]]
        if any(not name or "," in name for name in vocabulary):
            raise ValueError("BioDEX reaction serialization differs from the documented source parser")
        vocab = pd.DataFrame({"doc_id": ["reaction:" + hashlib.sha256(name.encode()).hexdigest()[:20] for name in vocabulary],
                              "name": vocabulary, "train_article_frequency": [frequency[name] for name in vocabulary]})
        vocab = self.select("biodex_reactions", vocab, "train-defined reaction", "train only; top 100 by document frequency")
        paths = sorted((DATA_ROOT / "biodex-reactions/data").glob("test-*.parquet"))
        source = pd.concat([pd.read_parquet(self.source(path), columns=["pmid", "reactions", "title", "fulltext_processed"])
                            for path in paths], ignore_index=True)
        if not source.pmid.is_unique or source.fulltext_processed.isna().any():
            raise ValueError("BioDEX article identity or text is missing")
        source.insert(0, "doc_id", "biodex_pmid_" + source.pmid)
        source.insert(1, "source_row", range(len(source)))
        frame = self.select("biodex_articles", source.drop(columns="reactions"), "article", "official test split")
        annotation = {f"biodex_pmid_{row.pmid}": set(row.reactions.split(", ")) for row in source.itertuples()}
        self.table("biodex_train_vocabulary100", vocab)
        coverage = []
        for size in self.config["join_sizes"]:
            left, right = frame.head(size), vocab.head(size)
            lt = self.table(f"biodex_articles_sf{size}", left)
            rt = self.table(f"biodex_reactions_sf{size}", right)
            domain = pairs(left, right)
            names = right.set_index("doc_id").name.to_dict()
            values = [int(names[b] in annotation[a]) for a, b in zip(domain.left_doc_id, domain.right_doc_id)]
            self.add_query(f"biodex_reaction_sf{size}", "join",
                           "The article {a.title} and {a.fulltext_processed} reports an adverse reaction corresponding to {b.name}.",
                           lt, ["title", "fulltext_processed"], domain, values,
                           {"kind": "source reaction annotation membership", "field": "reactions",
                            "negative_policy": "absent from source annotation within frozen vocabulary",
                            "caveat": "Not certified semantic negatives; full-vocabulary recall and annotation completeness are not established."},
                           right_table=rt, right_fields=["name"], domain_kind="full_cartesian")
            total = sum(len(annotation[a]) for a in left.doc_id)
            inside = sum(len(annotation[a] & set(right.name)) for a in left.doc_id)
            coverage.append({"size": size, "annotated_terms_total": total, "annotated_terms_in_domain": inside,
                             "annotation_vocabulary_coverage": inside / total if total else None})
        self.diagnostics["biodex"] = {"train_vocabulary_terms": len(frequency), "vocabulary_policy": self.config["biodex"]["vocabulary"],
                                       "coverage": coverage, "article_text_truncated": False}

    def rotowire(self) -> None:
        reports = self.csv(STRETTO_FILES / "reports.csv")
        players = self.csv(STRETTO_FILES / "players.csv")
        links = self.csv(STRETTO_FILES / "players_to_games.csv")
        labels = self.csv(STRETTO_LABELS / "rotowire/rotowire_players_ground_truth.csv")
        reports.insert(0, "source_row", range(len(reports)))
        reports.insert(0, "doc_id", [f"rotowire_report_{i:04d}" for i in range(len(reports))])
        players.insert(0, "source_row", range(len(players)))
        players.insert(0, "doc_id", [f"rotowire_player_{i:04d}" for i in range(len(players))])
        if not players.name.is_unique or not reports.game_id.is_unique:
            raise ValueError("Rotowire structural keys not unique")
        joined = links.merge(reports[["game_id", "source_row"]].rename(columns={"source_row": "_index_reports"}),
                             on="game_id", validate="many_to_one").merge(
                                 players[["name", "source_row"]].rename(columns={"source_row": "_index_players"}),
                                 on="name", validate="many_to_one")
        keys = ["_index_reports", "_index_players"]
        if len(joined) != len(links) or joined.duplicated(keys).any() or labels.duplicated(keys).any():
            raise ValueError("Rotowire structural join lost or duplicated rows")
        linked_keys = set(map(tuple, joined[keys].itertuples(index=False, name=None)))
        if not set(map(tuple, labels[keys].itertuples(index=False, name=None))) <= linked_keys:
            raise ValueError("Rotowire source labels outside structural domain")
        reports = self.select("rotowire_reports", reports, "report", "published 728-report benchmark")
        self.table("rotowire_players", players)
        self.selections["rotowire_players"] = {"sampling_unit": "FK-dependent player", "source_split": "all players",
                                                "eligible_count": len(players), "ordered_doc_ids": players.doc_id.tolist()}
        for size in self.config["rotowire"]["report_sizes"]:
            part = reports.head(size)
            lt = self.table(f"rotowire_reports_sf{size}", part)
            rank = {value: i for i, value in enumerate(part.source_row)}
            domain = joined.loc[joined._index_reports.isin(rank)].copy()
            domain["report_rank"] = domain._index_reports.map(rank)
            domain = domain.sort_values(["report_rank", "_index_players"]).merge(labels[keys + ["Points"]],
                                                                                  on=keys, how="left", validate="one_to_one", sort=False)
            domain["left_doc_id"] = domain._index_reports.map(lambda i: f"rotowire_report_{i:04d}")
            domain["right_doc_id"] = domain._index_players.map(lambda i: f"rotowire_player_{i:04d}")
            values = [None if pd.isna(p) else int(p >= self.config["rotowire"]["points_threshold"]) for p in domain.Points]
            self.add_query(f"rotowire_points20_sf{size}", "join",
                           "The report {a.report} states that player {b.name} scored at least 20 points in this game.",
                           lt, ["report"], domain[["left_doc_id", "right_doc_id"]], values,
                           {"kind": "threshold derived from published Points annotation", "threshold": 20,
                            "missing_policy": "unknown, never negative",
                            "caveat": "Only the structural game-player domain; this does not evaluate full-Cartesian blocking recall."},
                           right_table="rotowire_players", right_fields=["name"], domain_kind="structural_game_player_join")

    def fever(self) -> None:
        source = self.source(DATA_ROOT / "fever" / self.config["fever"]["source_split"])
        records, groups = [], {}
        original = Counter()
        with source.open() as stream:
            for line_number, line in enumerate(stream):
                record = json.loads(line)
                original[record["label"]] += 1
                if record["label"] not in self.config["fever"]["eligible_labels"]:
                    continue
                chosen = next(((index, group) for index, group in enumerate(record["evidence"])
                               if group and all(len(e) == 4 and isinstance(e[2], str) and e[2]
                                                and isinstance(e[3], int) and e[3] >= 0 for e in group)), None)
                if chosen is None:
                    raise ValueError(f"FEVER {record['id']} has no complete evidence group")
                doc_id = f"fever_claim_{record['id']}"
                groups[doc_id] = {"group_index": chosen[0], "pointers": chosen[1], "label": record["label"]}
                records.append({"doc_id": doc_id, "source_row": line_number, "claim_id": record["id"],
                                "claim_text": record["claim"]})
        frame = self.select("fever", pd.DataFrame(records), "claim plus complete evidence group", "official shared-task dev; SUPPORTS/REFUTES only")
        selected = frame.head(max(self.config["filter_sizes"])).copy()
        needed: dict[str, set[int]] = {}
        for doc_id in selected.doc_id:
            for _, _, page_id, sentence_id in groups[doc_id]["pointers"]:
                needed.setdefault(unicodedata.normalize("NFC", page_id), set()).add(sentence_id)
        resolved, members, wiki_ids = {}, {}, {}
        # Wiki lines begin with id. Parse just that header for non-target pages,
        # rather than decoding several GB of irrelevant article bodies.
        decoder = json.JSONDecoder()
        archive_path = self.source(DATA_ROOT / "fever/wiki-pages.zip")
        with zipfile.ZipFile(archive_path) as archive:
            shard_number = 0
            for member in sorted(archive.namelist()):
                if not member.startswith("wiki-pages/") or not member.endswith(".jsonl"):
                    continue
                with archive.open(member) as stream:
                    for raw in stream:
                        if not raw.startswith(b'{"id": '):
                            raise ValueError("FEVER wiki header changed; refusing unsafe page matching")
                        try:
                            page_id, _ = decoder.raw_decode(raw[7:512].decode("utf-8", errors="ignore"))
                        except json.JSONDecodeError:
                            page_id = json.loads(raw)["id"]
                        wiki_id = page_id
                        page_id = unicodedata.normalize("NFC", page_id)
                        if page_id not in needed or page_id in resolved:
                            continue
                        page = json.loads(raw)
                        lines = {}
                        for line in page["lines"].splitlines():
                            parts = line.split("\t")
                            if len(parts) >= 2 and parts[0].isdigit():
                                lines[int(parts[0])] = parts[1]
                        missing = needed[page_id] - lines.keys()
                        if missing:
                            raise ValueError(f"Missing FEVER evidence: {page_id} {missing}")
                        resolved[page_id] = {sid: lines[sid] for sid in needed[page_id]}
                        members[page_id] = member
                        wiki_ids[page_id] = wiki_id
                shard_number += 1
                if shard_number % 10 == 0 or len(resolved) == len(needed):
                    print(f"FEVER evidence: {len(resolved)}/{len(needed)} pages after {member}", flush=True)
                if len(resolved) == len(needed):
                    break
        if set(resolved) != set(needed):
            raise ValueError(f"Missing FEVER pages: {sorted(set(needed) - set(resolved))}")
        bundles, provenance = [], []
        for doc_id in selected.doc_id:
            group = groups[doc_id]
            pointers = list(dict.fromkeys((e[2], e[3]) for e in group["pointers"]))
            evidence = [{"page_id": page, "sentence_id": sid,
                         "text": resolved[unicodedata.normalize("NFC", page)][sid],
                         "wiki_page_id": wiki_ids[unicodedata.normalize("NFC", page)],
                         "wiki_member": members[unicodedata.normalize("NFC", page)]} for page, sid in pointers]
            bundles.append("\n".join(f"[{e['page_id']}:{e['sentence_id']}] {e['text']}" for e in evidence))
            provenance.append({"doc_id": doc_id, "source_label": group["label"],
                               "group_index": group["group_index"], "raw_pointers": group["pointers"], "evidence": evidence})
        selected["evidence_text"] = bundles
        json_write(self.output / "fever_evidence_provenance.json", provenance)
        for size in self.config["filter_sizes"]:
            part = selected.head(size)
            table = self.table(f"fever_sf{size}", part)
            for label, verb in [("SUPPORTS", "supports"), ("REFUTES", "refutes")]:
                self.add_query(f"fever_{verb}_sf{size}", "filter",
                               f"The evidence {{a.evidence_text}} {verb} the claim {{a.claim_text}}.",
                               table, ["claim_text", "evidence_text"], pairs(part),
                               [int(groups[doc_id]["label"] == label) for doc_id in part.doc_id],
                               {"kind": "official FEVER claim label with a complete gold evidence group",
                                "field": "label", "positive_value": label,
                                "caveat": "Evidence-conditioned verification; not retrieval, arbitrary claim-page Join, or NEI evaluation."})
        self.diagnostics["fever"] = {"original_labels": dict(original), "selected_claims": len(selected),
                                      "resolved_pages": len(resolved), "unresolved_pages": 0,
                                      "evidence_text_truncated": False}

    def finish(self) -> None:
        labels = pd.concat(self.labels, ignore_index=True)
        labels.to_parquet(self.output / "labels.parquet", index=False)
        pd.DataFrame(self.summary).to_csv(self.output / "query_summary.csv", index=False)
        json_write(self.output / "queries.json", self.queries)
        json_write(self.output / "selections.json", self.selections)
        json_write(self.output / "diagnostics.json", self.diagnostics)
        json_write(self.output / "construction_config.json", self.config)
        sources = {name: sha256(EXPERIMENT / name) for name in ["build_validation.py", "construction_config.json", "preview.py"]}
        source_manifest_digest = sha256(MANIFEST_PATH)
        identity = {"config": self.config, "code_sha256": sources, "source_manifest_sha256": source_manifest_digest,
                    "runtime": {"python": platform.python_version(),
                                **{name: importlib.metadata.version(name) for name in ("pandas", "pyarrow", "numpy")}}}
        fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        artifact_files = [{"path": path.relative_to(self.output).as_posix(), "bytes": path.stat().st_size, "sha256": sha256(path)}
                          for path in sorted(self.output.rglob("*")) if path.is_file()]
        manifest = {"status": "constructed; no model evaluation performed", "build_fingerprint": fingerprint,
                    **identity, "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip(),
                    "source_versions": self.source_manifest["sources"], "source_files": list(self.sources.values()),
                    "artifacts": artifact_files, "queries": len(self.queries), "candidate_query_units": len(labels),
                    "labeled_query_units": int(labels.label.notna().sum()), "unknown_query_units": int(labels.label.isna().sum()),
                    "note": "Counts include nested slices, complementary predicates and Enron stage views; they are not independent examples."}
        json_write(self.output / "manifest.json", manifest)
        validate(self.output)
        print(pd.DataFrame(self.summary).to_string(index=False))
        print(f"Validated: {self.output}\nBuild fingerprint: {fingerprint}", flush=True)


def validate(output: Path) -> dict:
    """Check artifacts, keys, label domains, field visibility and nested selection."""
    manifest = json.loads((output / "manifest.json").read_text())
    for item in manifest["artifacts"]:
        path = output / item["path"]
        if path.stat().st_size != item["bytes"] or sha256(path) != item["sha256"]:
            raise ValueError(f"Artifact checksum mismatch: {item['path']}")
    queries = json.loads((output / "queries.json").read_text())
    labels = pd.read_parquet(output / "labels.parquet")
    if labels.candidate_id.duplicated().any() or not labels.label.dropna().isin([0, 1]).all():
        raise ValueError("Duplicate candidate IDs or invalid label values")
    if not labels.label.isna().eq(labels.label_status.eq("unknown")).all():
        raise ValueError("Unknown labels misclassified")
    selections = json.loads((output / "selections.json").read_text())
    for query in queries:
        domain = pd.read_parquet(output / query["candidate_domain"])
        reference = labels.loc[labels.query_id.eq(query["id"])]
        if domain.candidate_id.tolist() != reference.candidate_id.tolist():
            raise ValueError(f"Label-domain mismatch: {query['id']}")
        tables = {}
        for alias, binding in query["bindings"].items():
            table = pd.read_parquet(output / f"tables/{binding['table']}.parquet")
            if not table.doc_id.is_unique or not set(binding["fields"]) <= set(table.columns):
                raise ValueError(f"Invalid bindings: {query['id']}")
            tables[alias] = table
            doc_col = "left_doc_id" if alias == "a" else "right_doc_id"
            if not set(domain[doc_col]) <= set(table.doc_id):
                raise ValueError(f"Orphan candidate: {query['id']}")
        placeholders = re.findall(r"\{([ab])\.([^}]+)\}", query["filter"])
        if any(field not in query["bindings"][alias]["fields"] for alias, field in placeholders):
            raise ValueError(f"Predicate field not in visible bindings: {query['id']}")
        if query["domain_kind"] == "full_cartesian" and not domain.equals(
                domain[["candidate_id"]].join(pairs(tables["a"], tables["b"]))):
            raise ValueError("Join does not preserve complete Cartesian input")
        for binding in query["bindings"].values():
            name = binding["table"]
            family = next((prefix for prefix in selections if name.startswith(prefix + "_sf")), None)
            if family:
                actual = pd.read_parquet(output / f"tables/{name}.parquet").doc_id.tolist()
                if actual != selections[family]["ordered_doc_ids"][:len(actual)]:
                    raise ValueError(f"Slice is not a nested prefix: {name}")
    if len(labels) != manifest["candidate_query_units"]:
        raise ValueError("Manifest count mismatch")
    return {"queries": len(queries), "candidate_query_units": len(labels),
            "unknown_query_units": int(labels.label.isna().sum())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify", action="store_true", help="Verify existing output without rebuilding")
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(validate(args.output), indent=2))
        return
    if args.output.exists():
        raise FileExistsError(f"Preserve existing build: {args.output}; use --verify or a different --output")
    args.output.mkdir(parents=True)
    config = json.loads(CONFIG_PATH.read_text())
    builder = Builder(args.output, config)
    for name in ("movie", "enron", "biodex", "rotowire", "fever"):
        print(f"Building {name} ...", flush=True)
        getattr(builder, name)()
    builder.finish()


if __name__ == "__main__":
    main()
