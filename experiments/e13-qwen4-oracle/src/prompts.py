"""Prompt builders for E13 aligned with E2's frozen `e2_v1_4rules` protocol.

- SemCEB: 100% reuses E2's exact SYSTEM_PROMPT_FILTER / SYSTEM_PROMPT_JOIN /
  build_filter_prompt / build_join_prompt / render_field_value / parse_verdict.
- E11: uses the exact same `e2_v1_4rules` 4 rules and output tag format, with
  readable field headings and lossless plain-text rendering of ValidationDataset.iter_inputs().
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
E02_PROMPTS_PATH = REPO_ROOT / "experiments" / "e02-semceb-oracle" / "src" / "prompts.py"


def _load_e02_prompts():
    spec = importlib.util.spec_from_file_location("e02_prompts_readonly", E02_PROMPTS_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load E02 prompts from {E02_PROMPTS_PATH}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_E02 = _load_e02_prompts()

PROMPT_VERSION: str = _E02.PROMPT_VERSION
ANSWER_TAG_RE = _E02.ANSWER_TAG_RE
PLACEHOLDER_RE = _E02.PLACEHOLDER_RE
SYSTEM_PROMPT_FILTER: str = _E02.SYSTEM_PROMPT_FILTER
SYSTEM_PROMPT_JOIN: str = _E02.SYSTEM_PROMPT_JOIN

# SemCEB exact reuse
render_field_value = _E02.render_field_value
parse_dataset_aliases = _E02.parse_dataset_aliases
extract_filter_columns = _E02.extract_filter_columns
extract_join_columns = _E02.extract_join_columns
build_semceb_filter_prompt = _E02.build_filter_prompt
build_semceb_join_prompt = _E02.build_join_prompt
parse_verdict = _E02.parse_verdict

# E11 readable field labels (lossless plain text; NO JSON unpacking or text rewriting)
E11_FIELD_LABELS: dict[tuple[str, str], str] = {
    ("movie", "review_text"): "Review",
    ("enron", "email_text"): "Email",
    ("fever", "claim_text"): "Claim",
    ("fever", "evidence_text"): "Evidence",
    ("biodex", "title"): "Article Title",
    ("biodex", "fulltext_processed"): "Article Full Text",
    ("biodex", "name"): "Adverse Reaction",
    ("rotowire", "report"): "Game Report",
    ("rotowire", "name"): "Player Name",
}


def _e11_dataset_family(query_id: str) -> str:
    return query_id.split("_", 1)[0]


def _render_e11_plain_value(val: Any) -> str:
    if val is None:
        return "(empty)"
    # Handle float NaN without importing pandas if possible
    if isinstance(val, float) and val != val:
        return "(empty)"
    text = str(val).strip()
    return text if text else "(empty)"


def build_e11_prompt(query_meta: dict[str, Any], candidate_item: dict[str, Any]) -> tuple[str, str]:
    """Build (system_prompt, user_prompt) for one E11 candidate from ValidationDataset.iter_inputs().

    Strictly consumes ONLY `candidate_item["inputs"]` and `query_meta["bindings"]`;
    never modifies underlying text payloads (lossless plain-text rendering).
    """
    qid = str(query_meta["id"])
    op = str(query_meta["op"])
    family = _e11_dataset_family(qid)
    raw_pred = str(candidate_item["predicate"])
    bindings = query_meta["bindings"]
    inputs = candidate_item["inputs"]

    if op == "filter":
        alias = "a"
        fields = list(bindings[alias]["fields"])
        cond = PLACEHOLDER_RE.sub(lambda m: f"[{m.group(1).split('.')[-1]}]", raw_pred)
        blocks = []
        for col in fields:
            label = E11_FIELD_LABELS.get((family, col), col)
            blocks.append(f"### {label} ({col})\n{_render_e11_plain_value(inputs[alias][col])}")
        user_prompt = (
            f"[Condition]\n{cond}\n\n"
            f"[Record Fields]\n" + "\n\n".join(blocks) + "\n\n"
            "[Task]\nDoes the record satisfy [Condition] based strictly on [Record Fields]?\n"
            "End with <answer>TRUE</answer> or <answer>FALSE</answer>."
        )
        return SYSTEM_PROMPT_FILTER, user_prompt

    if op == "join":
        l_alias, r_alias = "a", "b"
        l_fields = list(bindings[l_alias]["fields"])
        r_fields = list(bindings[r_alias]["fields"])
        cond = PLACEHOLDER_RE.sub(lambda m: f"[{m.group(1)}]", raw_pred)
        l_blocks = [
            f"### {l_alias}.{col} ({E11_FIELD_LABELS.get((family, col), col)})\n"
            f"{_render_e11_plain_value(inputs[l_alias][col])}"
            for col in l_fields
        ]
        r_blocks = [
            f"### {r_alias}.{col} ({E11_FIELD_LABELS.get((family, col), col)})\n"
            f"{_render_e11_plain_value(inputs[r_alias][col])}"
            for col in r_fields
        ]
        user_prompt = (
            f"[Condition]\n{cond}\n\n"
            f"[Left Record ({l_alias})]\n" + "\n\n".join(l_blocks) + "\n\n"
            f"[Right Record ({r_alias})]\n" + "\n\n".join(r_blocks) + "\n\n"
            "[Task]\nDoes the (Left, Right) record pair satisfy [Condition] based strictly on the fields above?\n"
            "End with <answer>TRUE</answer> or <answer>FALSE</answer>."
        )
        return SYSTEM_PROMPT_JOIN, user_prompt

    raise ValueError(f"Unsupported E11 op={op!r} for query {qid}")
