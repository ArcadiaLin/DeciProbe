"""E15 utility-v2: shared semantic contract and immutable provenance.

Historical E14 B0 prompts/artifacts are not changed. R/E/U/G are system rules;
P/B/D/O are in the user message. No task-specific prompt tuning is performed.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[3]
EXP_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = EXP_DIR / "config/default.yaml"
PROMPT_VERSION = "e15-utility-v2-neutral-1"
SYSTEM = (
    "[R] Evaluate the supplied condition for the supplied records.\n"
    "[E] Use only the supplied fields and respect the stated bindings and direction. "
    "A positive assertion requires support for every required constraint.\n"
    "[U] Missing evidence does not establish a positive assertion. "
    "For explicit absence conditions, inspect the complete supplied field view.\n"
    "[G] The final response must be exactly <answer>TRUE</answer> or "
    "<answer>FALSE</answer>. This format requirement applies to the final response, "
    "not to internal reasoning."
)
ANSWER = re.compile(r"\s*<answer>\s*(TRUE|FALSE)\s*</answer>\s*", re.I)


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def load_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    cfg = yaml.safe_load(path.read_text())
    allowed = {"experiment", "version", "seed", "scope", "paths", "sampling", "inference", "models", "tiers", "analysis"}
    if set(cfg) - allowed:
        raise ValueError(f"Unknown config sections: {set(cfg) - allowed}")
    if cfg.get("version") != "utility-v2" or cfg.get("scope") != "utility_only":
        raise ValueError("Expected the utility-v2, utility_only configuration")
    inf, analysis = cfg["inference"], cfg["analysis"]
    if set(inf) != {"concurrency", "temperature", "max_tokens", "timeout_s", "transport_attempts", "repair_policy"}:
        raise ValueError("Unknown or missing inference settings")
    if inf["repair_policy"] != "none" or inf["temperature"] != 0.0:
        raise ValueError("utility-v2 requires deterministic decoding and no cross-tier repairs")
    for key in ("concurrency", "max_tokens", "transport_attempts"):
        if not isinstance(inf[key], int) or inf[key] < 1:
            raise ValueError(f"inference.{key} must be a positive integer")
    if inf["timeout_s"] <= 0:
        raise ValueError("timeout_s must be positive")
    for key in ("n_boot", "n_permutations", "min_items", "min_groups"):
        if not isinstance(analysis[key], int) or analysis[key] < 2:
            raise ValueError(f"analysis.{key} must be an integer >= 2")
    if not 0 < analysis["alpha"] < 1 or analysis["failure_policy"] != "worst_error_regret":
        raise ValueError("Invalid statistical/failure policy")
    limit = cfg["sampling"]["max_items_per_task"]
    if limit is not None and (not isinstance(limit, int) or limit < 1):
        raise ValueError("max_items_per_task must be null or a positive integer")
    if not cfg["sampling"]["tasks"] or not cfg["sampling"]["splits"]:
        raise ValueError("Select at least one task and split")
    for name, obj in analysis["objectives"].items():
        if obj["R_TP"] <= 0 or min(obj["L_FP"], obj["L_FN"]) < 0:
            raise ValueError(f"Invalid objective: {name}")
    for name, tier in cfg["tiers"].items():
        if tier["model"] not in cfg["models"]:
            raise ValueError(f"Unknown model for {name}")
        if tier["readout"] not in ("generate", "label_probability", "native_probability"):
            raise ValueError(f"Unknown readout for {name}")
        if "reasoning_source" in tier:
            src = cfg["tiers"][tier["reasoning_source"]]
            if src["readout"] != "generate" or src.get("effort") != tier.get("effort") or src["model"] != tier["model"]:
                raise ValueError(f"Invalid reasoning dependency for {name}")
    for pair in analysis["pairs"]:
        if len(pair) != 2 or any(x not in cfg["tiers"] for x in pair):
            raise ValueError(f"Invalid comparison: {pair}")
    return cfg


def selected_items(cfg: dict[str, Any]) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    root = resolve(cfg["paths"]["dataset_dir"])
    tasks = {t["id"]: t for t in json.loads((root / "tasks.json").read_text())}
    frames = {}
    for tid in cfg["sampling"]["tasks"]:
        frame = pd.read_parquet(root / "items" / f"{tid}.parquet")
        frame = frame[frame["split"].isin(cfg["sampling"]["splits"]) & frame["label"].notna()].copy()
        frame = frame.sort_values("candidate_id").reset_index(drop=True)
        limit = cfg["sampling"]["max_items_per_task"]
        if limit is not None and len(frame) > limit:
            frame = frame.sample(n=limit, random_state=cfg["seed"]).sort_values("candidate_id")
        if frame.empty or frame.candidate_id.duplicated().any():
            raise ValueError(f"Empty or non-unique candidate pool: {tid}")
        frames[tid] = frame.reset_index(drop=True)
    return tasks, frames


def build_messages(meta: dict[str, Any], inputs: dict[str, Any]) -> tuple[str, str]:
    binding_lines, data_lines = [], []
    for alias, binding in meta["bindings"].items():
        binding_lines.append(f"{alias}: fields = {', '.join(binding['fields'])}")
        for field in binding["fields"]:
            data_lines.append(f"{alias}.{field}: {canonical(inputs[alias].get(field))}")
    user = (
        f"[P] {meta['predicate']}\n[B]\n" + "\n".join(binding_lines)
        + "\n[D]\n" + "\n".join(data_lines)
        + "\n[O] TRUE: the condition is established under [E] and [U]. "
        "FALSE: the condition is false or not established under [E] and [U]."
    )
    return SYSTEM, user


def parse_answer(content: str | None, finish_reason: str | None) -> tuple[int, str | None]:
    if finish_reason != "stop":
        return -1, f"finish_reason:{finish_reason}"
    match = ANSWER.fullmatch(content or "")
    if not match:
        return -1, "missing_or_noncanonical_final_answer"
    return int(match[1].upper() == "TRUE"), None


def probability_prompt(tok: Any, system: str, user: str, effort: str, reasoning: str | None = None) -> str:
    base = tok.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        tokenize=False, add_generation_prompt=True, reasoning_effort=effort,
    )
    if effort == "off":
        return base + "<answer>"
    if not reasoning or not reasoning.strip():
        raise ValueError("Missing source reasoning; never substitute an off result")
    if "</think>" in reasoning or "<answer>" in reasoning:
        raise ValueError("Source reasoning contains a control delimiter")
    # Only reasoning is reused. The source final content/answer is excluded.
    return base + reasoning + "</think>\n<answer>"


def make_manifest(cfg: dict[str, Any]) -> dict[str, Any]:
    tasks, frames = selected_items(cfg)
    dataset = resolve(cfg["paths"]["dataset_dir"])
    sources = {str(dataset / "tasks.json"): file_hash(dataset / "tasks.json")}
    for tid in frames:
        p = dataset / "items" / f"{tid}.parquet"
        sources[str(p)] = file_hash(p)
    code = {str(p.relative_to(EXP_DIR)): file_hash(p) for p in sorted(EXP_DIR.rglob("*.py"))}
    model_files = {}
    for name, model in cfg["models"].items():
        root = resolve(model["model_dir"])
        files = [root / x for x in ("config.json", "configuration.json", "new256-profile.json", "tokenizer.json",
                                   "tokenizer_config.json", "chat_template.jinja", "model.safetensors.index.json")]
        model_files[name] = {str(p.relative_to(root)): file_hash(p) for p in files if p.is_file()}
    tok = resolve(cfg["paths"]["reference_tokenizer"])
    tokenizer = {str(p): file_hash(p) for p in sorted(tok.glob("*")) if p.is_file() and p.suffix in (".json", ".jinja")}
    identity = {"config": cfg, "prompt_version": PROMPT_VERSION, "system": SYSTEM,
                "dataset_sha256": sources, "code_sha256": code, "model_config_sha256": model_files,
                "tokenizer_sha256": tokenizer,
                "selection": {tid: frame.candidate_id.tolist() for tid, frame in frames.items()}}
    try:
        git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except subprocess.CalledProcessError:
        git_commit = None
    examples = {tid: dict(zip(("system", "user"), build_messages(tasks[tid], json.loads(frame.iloc[0].inputs_json)))) for tid, frame in frames.items()}
    return {"protocol_id": digest(identity), **identity, "git_commit": git_commit,
            "prompt_examples": examples, "status": "prepared", "model_calls_during_prepare": 0}


def freeze_manifest(cfg: dict[str, Any]) -> dict[str, Any]:
    manifest = make_manifest(cfg)
    out = resolve(cfg["paths"]["run_dir"])
    path = out / "protocol.json"
    if path.exists():
        existing = json.loads(path.read_text())
        if existing["protocol_id"] != manifest["protocol_id"]:
            raise ValueError("Config/code/data changed: choose a new run_dir; existing artifacts are immutable")
        return existing
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest
