"""Read constructed workloads with strict separation of model inputs and labels."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

import pandas as pd

from build_validation import DEFAULT_OUTPUT


class ValidationDataset:
    def __init__(self, root: Path = DEFAULT_OUTPUT):
        self.root = Path(root)
        if not (self.root / "manifest.json").is_file():
            raise FileNotFoundError("先运行 experiments/e11-dataset-construction/build_validation.py 构建数据集。")
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        self.queries = {q["id"]: q for q in json.loads((self.root / "queries.json").read_text())}
        self.summary = pd.read_csv(self.root / "query_summary.csv")

    def iter_inputs(self, query_id: str) -> Iterator[dict]:
        """Yield candidate keys and ONLY explicitly allowed model-visible fields.

        This method never opens labels.parquet or source annotation files.
        """
        query = self.queries[query_id]
        domain = pd.read_parquet(self.root / query["candidate_domain"])
        tables = {alias: pd.read_parquet(self.root / f"tables/{binding['table']}.parquet").set_index("doc_id")
                  for alias, binding in query["bindings"].items()}
        for candidate in domain.itertuples(index=False):
            inputs = {}
            for alias, binding in query["bindings"].items():
                doc_id = candidate.left_doc_id if alias == "a" else candidate.right_doc_id
                inputs[alias] = tables[alias].loc[doc_id, binding["fields"]].to_dict()
            yield {"candidate_id": candidate.candidate_id, "predicate": query["filter"], "inputs": inputs}

    def references(self, query_id: str) -> pd.DataFrame:
        """Return nullable source references separately, for evaluation only."""
        return pd.read_parquet(self.root / "labels.parquet", filters=[("query_id", "=", query_id)])

    def example(self, query_id: str) -> dict:
        example = next(self.iter_inputs(query_id))
        reference = self.references(query_id).iloc[0]
        example["evaluation_only"] = {"reference_label": None if pd.isna(reference.label) else int(reference.label),
                                      "label_status": reference.label_status,
                                      "reference_contract": self.queries[query_id]["reference"]}
        return example
