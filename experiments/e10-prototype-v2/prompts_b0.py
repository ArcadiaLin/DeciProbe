"""Unified B0 prompt & readout builders aligned with docs/designs/prompt_structure.md."""
from __future__ import annotations

from typing import Any

# Qwen3 chat template (matches Qwen3.5-9B & Qwen3.8-27B tokenizer apply_chat_template)
def render_qwen_chat(system: str, user: str, assistant_prefix: str) -> str:
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n{assistant_prefix}"
    )


def _binding_line(item: dict[str, Any]) -> str:
    if not item["is_join"]:
        cols = ", ".join(item["cols"])
        return f"Record := single row; visible fields := {cols}."
    l_cols = ", ".join(item["l_cols"])
    r_cols = ", ".join(item["r_cols"])
    return (
        f"{item['l_alias']} := Left (visible fields := {l_cols}); "
        f"{item['r_alias']} := Right (visible fields := {r_cols})."
    )


def _famA_data_block(item: dict[str, Any]) -> str:
    """Legacy OP-01/prompt_structure §3.1 literal Left.col: / Right.col: data rendering."""
    from src.data import render_field_value

    if not item["is_join"]:
        lines = [f"Record.{c}: {render_field_value(c, item['raw_row'][c])}" for c in item["cols"]]
        return "\n".join(lines)
    lines = []
    for c in item["l_cols"]:
        lines.append(f"Left.{c}: {render_field_value(c, item['raw_left'][c])}")
    for c in item["r_cols"]:
        lines.append(f"Right.{c}: {render_field_value(c, item['raw_right'][c])}")
    return "\n".join(lines)


LLM_VARIANTS = {
    "L1_famA_XML_TF": {
        "prompt_structure_compliant": True,
        "pos_labels": ["TRUE"],
        "neg_labels": ["FALSE"],
        "assistant_prefix": "<think>\n\n</think>\n\n<answer>",
        "desc": "prompt_structure.md §3.1 literal (<answer> prefill + TRUE/FALSE + Left.col:)",
    },
    "L2_spec_9seg_YN": {
        "prompt_structure_compliant": True,
        "pos_labels": ["Y"],
        "neg_labels": ["N"],
        "assistant_prefix": "<think>\n\n</think>\n\n",
        "desc": "prompt_structure.md 9-seg order + clean record markers + single-char Y/N (no <answer>)",
    },
    "L3_famB_g5_YN": {
        "prompt_structure_compliant": False,
        "pos_labels": ["Y"],
        "neg_labels": ["N"],
        "assistant_prefix": "<think>\n\n</think>\n\n",
        "desc": "zoo_common/g5_data.py natural format + single-char Y/N",
    },
    "L4_spec_9seg_TF_noXML": {
        "prompt_structure_compliant": True,
        "pos_labels": ["TRUE"],
        "neg_labels": ["FALSE"],
        "assistant_prefix": "<think>\n\n</think>\n\n",
        "desc": "Diagnostic ablation: identical to L2 9-seg order + clean markers, but TRUE/FALSE without <answer>",
    },
}


def build_llm_prompt(variant: str, item: dict[str, Any]) -> dict[str, Any]:
    """Return {'system', 'user', 'assistant_prefix', 'full_prompt', 'pos_labels', 'neg_labels'}."""
    is_join = item["is_join"]
    cond = item["cond"]
    role = "Judge an ordered semantic join." if is_join else "Judge a semantic filter on a single record."
    e_rule = "Use only the supplied fields. Require support for every constraint."
    u_rule = (
        "Missing evidence does not establish a positive assertion. "
        "For an explicit 'not mentioned' condition, inspect the complete allowed field view."
    )
    binding = _binding_line(item)

    if variant == "L1_famA_XML_TF":
        sys_p = (
            f"[R] {role}\n"
            f"[E] {e_rule}\n"
            f"[U] {u_rule}\n"
            "[G] Return exactly <answer>TRUE</answer> or <answer>FALSE</answer>."
        )
        d_blk = _famA_data_block(item)
        user_p = (
            f"[P] {cond}\n"
            f"[B] {binding}\n"
            f"[D]\n{d_blk}\n"
            "[O] TRUE means [P] is established under [E] and [U]. "
            "FALSE means it is false or not established under those rules."
        )
    elif variant == "L2_spec_9seg_YN":
        sys_p = (
            f"[R] {role}\n"
            f"[E] {e_rule}\n"
            f"[U] {u_rule}\n"
            "[G] Answer with a single character: Y for TRUE, N for FALSE. Output ONLY Y or N."
        )
        rec = item["rec_text"] if is_join else f"[Record Fields]\n{item['rec_text']}"
        user_p = (
            f"[P] {cond}\n"
            f"[B] {binding}\n"
            f"[D]\n{rec}\n"
            "[O] Y means [P] is established under [E] and [U]. "
            "N means [P] is false or not established under those rules.\n"
            "Answer (Y or N):"
        )
    elif variant == "L3_famB_g5_YN":
        sys_p = (
            "You are a precise semantic query judge. Judge strictly from the provided fields "
            "(do not assume unstated facts; missing fields do not satisfy existence requirements). "
            "Answer with a single character: Y for TRUE, N for FALSE. Output ONLY Y or N."
        )
        rec = item["rec_text"] if is_join else f"[Record Fields]\n{item['rec_text']}"
        user_p = f"[Condition]\n{cond}\n\n{rec}\n\nAnswer (Y or N):"
    elif variant == "L4_spec_9seg_TF_noXML":
        sys_p = (
            f"[R] {role}\n"
            f"[E] {e_rule}\n"
            f"[U] {u_rule}\n"
            "[G] Answer with a single word: TRUE or FALSE. Output ONLY TRUE or FALSE."
        )
        rec = item["rec_text"] if is_join else f"[Record Fields]\n{item['rec_text']}"
        user_p = (
            f"[P] {cond}\n"
            f"[B] {binding}\n"
            f"[D]\n{rec}\n"
            "[O] TRUE means [P] is established under [E] and [U]. "
            "FALSE means [P] is false or not established under those rules.\n"
            "Answer (TRUE or FALSE):"
        )
    else:
        raise ValueError(f"Unknown LLM variant: {variant}")

    meta = LLM_VARIANTS[variant]
    ap = meta["assistant_prefix"]
    return {
        "system": sys_p,
        "user": user_p,
        "assistant_prefix": ap,
        "full_prompt": render_qwen_chat(sys_p, user_p, ap),
        "pos_labels": meta["pos_labels"],
        "neg_labels": meta["neg_labels"],
    }


DM_VARIANTS = {
    "D1_famA_9seg": {
        "prompt_structure_compliant": True,
        "desc": "prompt_structure.md §3.2 literal ([P][B][D] Left.col: in input/state, [R][E][U] in instructions/question)",
    },
    "D2_famB_g5": {
        "prompt_structure_compliant": False,
        "desc": "zoo_common/g5_data.py (Tacit: clean state + cond in question; Gemini: [P][D] + short [R][U], hits archived cache)",
    },
    "D3_spec_9seg_clean": {
        "prompt_structure_compliant": True,
        "desc": "prompt_structure.md §3.2 modular prefix with clean [Left Record]/[Record Fields] rendering",
    },
    "D4_spec_9seg_qpred": {
        "prompt_structure_compliant": True,
        "desc": "prompt_structure.md §3.2 L74 cross-predicate mode ([B][D] in state/input; [R][E][U][P] in question/instructions)",
    },
}


def build_tacit_item(variant: str, item: dict[str, Any]) -> dict[str, Any]:
    is_join = item["is_join"]
    cond = item["cond"]
    role = "Judge an ordered semantic join." if is_join else "Judge a semantic filter on a single record."
    e_rule = "Use only the supplied fields. Require support for every constraint."
    u_rule = (
        "Missing evidence does not establish a positive assertion. "
        "For an explicit 'not mentioned' condition, inspect the complete allowed field view."
    )
    binding = _binding_line(item)
    rec = item["rec_text"] if is_join else f"[Record Fields]\n{item['rec_text']}"

    if variant == "D1_famA_9seg":
        state = f"[P] {cond}\n[B] {binding}\n[D]\n{_famA_data_block(item)}"
        question = (
            f"[R] {role} Does [P] hold?\n"
            f"[E] {e_rule}\n"
            f"[U] {u_rule}"
        )
    elif variant == "D2_famB_g5":
        state = rec
        if is_join:
            question = f"Does this (Left, Right) record pair satisfy the condition strictly from the given fields? Condition: {cond}"
        else:
            question = f"Does this record satisfy the condition strictly from the given fields? Condition: {cond}"
    elif variant == "D3_spec_9seg_clean":
        state = f"[P] {cond}\n[B] {binding}\n[D]\n{rec}"
        question = (
            f"[R] {role}\n"
            f"[E] {e_rule}\n"
            f"[U] {u_rule}\n"
            "Does [P] hold strictly under [E] and [U]?"
        )
    elif variant == "D4_spec_9seg_qpred":
        state = f"[B] {binding}\n[D]\n{rec}"
        question = (
            f"[R] {role}\n"
            f"[E] {e_rule}\n"
            f"[U] {u_rule}\n"
            f"[P] {cond}\n"
            "Does [P] hold strictly under [E] and [U]?"
        )
    else:
        raise ValueError(f"Unknown DM variant: {variant}")

    return {"state": state, "question": question, "kind": "yes_no"}


def build_gemini_dm_payload(variant: str, item: dict[str, Any], raw_cond_for_g5: str | None = None) -> dict[str, Any]:
    is_join = item["is_join"]
    cond = item["cond"]
    role = "Judge an ordered semantic join." if is_join else "Judge a semantic filter on a single record."
    e_rule = "Use only the supplied fields. Require support for every constraint."
    u_rule = (
        "Missing evidence does not establish a positive assertion. "
        "For an explicit 'not mentioned' condition, inspect the complete allowed field view."
    )
    binding = _binding_line(item)
    rec = item["rec_text"] if is_join else f"[Record Fields]\n{item['rec_text']}"

    if variant == "D1_famA_9seg":
        inp = f"[P] {cond}\n[B] {binding}\n[D]\n{_famA_data_block(item)}"
        instr = f"[R] {role}\n[E] {e_rule}\n[U] {u_rule}"
        t_desc = "[P] is established under [E] and [U]."
        f_desc = "[P] is false or not established under [E] and [U]."
    elif variant == "D2_famB_g5":
        # Exact match with zoo_common/collect_g5_gemini.py to maximize archived 77k cache hits!
        c_str = raw_cond_for_g5 if raw_cond_for_g5 is not None else cond
        raw_text = item["rec_text"]
        inp = f"[P] {c_str}\n[D]\n{raw_text}"
        instr = (
            "[R] Judge strictly from [D] whether the record"
            + (" pair" if is_join else "")
            + " satisfies [P].\n"
            "[U] Missing evidence does not satisfy positive requirements."
        )
        t_desc = "The predicate [P] is clearly established from [D]."
        f_desc = "The predicate [P] is false or not established from [D]."
    elif variant == "D3_spec_9seg_clean":
        inp = f"[P] {cond}\n[B] {binding}\n[D]\n{rec}"
        instr = f"[R] {role}\n[E] {e_rule}\n[U] {u_rule}"
        t_desc = "[P] is established under [E] and [U]."
        f_desc = "[P] is false or not established under [E] and [U]."
    elif variant == "D4_spec_9seg_qpred":
        inp = f"[B] {binding}\n[D]\n{rec}"
        instr = f"[R] {role}\n[E] {e_rule}\n[U] {u_rule}\n[P] {cond}"
        t_desc = "[P] is established under [E] and [U]."
        f_desc = "[P] is false or not established under [E] and [U]."
    else:
        raise ValueError(f"Unknown DM variant: {variant}")

    return {
        "model": "gemini-decision-1",
        "input": inp,
        "questions": {
            "verdict": {
                "type": "noul",
                "instructions": instr,
                "criteria": {
                    "true_description": t_desc,
                    "false_description": f_desc,
                },
            }
        },
    }
