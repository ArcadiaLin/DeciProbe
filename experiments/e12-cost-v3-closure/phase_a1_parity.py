#!/usr/bin/env python3
"""Phase A1: Engine Accuracy Parity Check (SGLang v0.5.22 vs PyTorch BF16 + FP32-GDN Reference).

Checks:
1. Smoke check (10 real D-explore items: 5 Filter + 5 Join, D1_famA_9seg) against verified PyTorch ref (max |dp| <= 0.005).
2. Expanded fixed D-explore check (60 items: short/long, borderline, Filter/Join, concurrency=1 vs 16) for noul.
3. Multi-primitive parity (choice 4-option & score 5-level) on 20 D-explore items: SGLang v0.5.22 vs PyTorch FP32-GDN ref.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoModelForImageTextToText, AutoTokenizer
from transformers.masking_utils import (
    create_bidirectional_mask,
    create_recurrent_attention_mask,
)

import types

REPO_ROOT = Path("/home/lzx/projs/textual-view")
E10_DIR = REPO_ROOT / "experiments" / "e10-prototype-v2"
E12_DIR = REPO_ROOT / "experiments" / "e12-cost-v3-closure"
sys.path.insert(0, str(E10_DIR))
sys.path.insert(0, str(E12_DIR))

if "httpx" not in sys.modules:
    try:
        import httpx  # noqa: F401
    except ImportError:
        sys.modules["httpx"] = types.ModuleType("httpx")

from ledger import CONFIG, RUN_DIR, record_event, utc_now
from phase1_b0_freeze import load_phase1_dataset
from prompts_b0 import DM_VARIANTS, build_tacit_item

LABELS = tuple(
    """
A B C D E F G H I J K L M N O P Q R S T U V W X Y Z AA AB AC AD AE AF AG AH AI AJ AK AL AM AN
AO AP AQ AR AS AT AU AV AW AX AY AZ BA BB BC BD BE BF BG BH BI BJ BK BL BM BN BO BP BR BS BT
BU BV BW BX BY CA CB CC CD CE CF CG CH CI CK CL CM CN CO CP CR CS CT CU CV CW CX CY DA DB DC
DD DE DF DG DH DI DJ DK DL DM DN DO DP DR DS DT DU DV DW DX DY EA EB EC ED EE EF EG EH EI EK
EL EM EN EO EP EQ ER ES ET EU EV EW EX EZ FA FB FC FD FE FF FG FH FI FK FL FM FN FO FP FR FS
FT FU FW FX FY GA GB GC GD GE GF GG GH GI GL GM GN GO GP GR GS GT GU GV GW GX GY HA HB HC HD
HE HF HG HH HI HK HL HM HN HO HP HQ HR HS HT HU HV HW HX HY HZ IA IB IC ID IE IF IG IH II IJ
IK IL IM IN IO IP IQ IR IS IT IU IV IW IX IZ JA JB JC JD JE JI JJ JK JM JO JP JR JS JT JU
""".split()
)


def _json_canon(v: Any) -> str:
    return json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http_post_json(url: str, payload: dict[str, Any], timeout: float = 180.0) -> Any:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_get_json(url: str, timeout: float = 10.0) -> Any:
    with _NO_PROXY_OPENER.open(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class SGLangTDecisionClient:
    """Pure-stdlib + transformers implementation of official tdecision_adapter.py for SGLang."""

    def __init__(self, base_url: str, model_dir: Path):
        self.base_url = base_url.rstrip("/")
        self.model_dir = Path(model_dir)
        self.info = http_get_json(f"{self.base_url}/model_info")
        profile = json.loads((self.model_dir / "new256-profile.json").read_text(encoding="utf-8"))
        assert profile.get("contract_id") == "oss-new256-ascii-v1"
        assert profile.get("status") == "verified"
        self.token_ids: list[int] = [int(x) for x in profile["token_ids"]]
        assert len(self.token_ids) == len(LABELS)
        self.tok = AutoTokenizer.from_pretrained(str(self.model_dir))

    def build_prompt_and_ids(
        self, state: Any, instructions: str, options: dict[str, str]
    ) -> tuple[str, list[int], list[int]]:
        state_str = _json_canon(state)
        codes = LABELS[: len(options)]
        choices = [str(v) if v not in (None, "") else str(k) for k, v in options.items()]
        content = (
            "Decide using the state below. Return only the label of the best option.\n"
            f"State:\n{state_str}\nQuestion:\n{instructions}\nOptions:\n"
            + "\n".join(f"{code}: {choice}" for code, choice in zip(codes, choices))
        )
        prompt = self.tok.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        input_ids = self.tok.encode(prompt, add_special_tokens=False)
        extensions = self.tok([prompt + code for code in codes], add_special_tokens=False)["input_ids"]
        if any(not ids or ids[:-1] != input_ids for ids in extensions):
            raise ValueError("New256 single-token invariant violated")
        ids = [int(x[-1]) for x in extensions]
        if ids != self.token_ids[: len(codes)]:
            raise ValueError("New256 token IDs differ from profile")
        return prompt, input_ids, ids

    def score_batch(
        self,
        items: list[tuple[Any, str, dict[str, str]]],
        *,
        concurrency: int = 1,
        sglang_batch: int = 1,
    ) -> list[dict[str, Any]]:
        """Score items via SGLang /generate using exact official adapter payload."""
        built = [self.build_prompt_and_ids(st, inst, opts) for st, inst, opts in items]

        def run_chunk(chunk_indices: list[int]) -> list[tuple[int, dict[str, Any]]]:
            if sglang_batch == 1 and len(chunk_indices) == 1:
                idx = chunk_indices[0]
                _, input_ids, label_ids = built[idx]
                payload = {
                    "input_ids": [input_ids],
                    "token_ids_logprob": [label_ids],
                    "return_logprob": True,
                    "logprob_start_len": -1,
                    "stream": False,
                    "sampling_params": {
                        "max_new_tokens": 1,
                        "temperature": 1.0,
                        "top_p": 1.0,
                        "top_k": -1,
                        "min_p": 0.0,
                    },
                }
            else:
                payload = {
                    "input_ids": [built[i][1] for i in chunk_indices],
                    "token_ids_logprob": [built[i][2] for i in chunk_indices],
                    "return_logprob": True,
                    "logprob_start_len": -1,
                    "stream": False,
                    "sampling_params": {
                        "max_new_tokens": 1,
                        "temperature": 1.0,
                        "top_p": 1.0,
                        "top_k": -1,
                        "min_p": 0.0,
                    },
                }
            rows = http_post_json(f"{self.base_url}/generate", payload)
            out_pairs = []
            for idx, row in zip(chunk_indices, rows):
                label_ids = built[idx][2]
                opts = items[idx][2]
                meta = row["meta_info"]
                [entries] = meta["output_token_ids_logprobs"]
                scores = {int(tok_id): float(val) for val, tok_id, *_ in entries}
                raw = [scores[t] for t in label_ids]
                invalid = any(not math.isfinite(p) or p > 1e-6 for p in raw)
                peak = max(raw)
                weights = [math.exp(p - peak) for p in raw]
                total = math.fsum(weights)
                probs = [w / total for w in weights]
                dist = dict(zip(opts.keys(), probs))
                out_pairs.append(
                    (
                        idx,
                        {
                            "probs": probs,
                            "dist": dist,
                            "prob_true": dist.get("true", probs[-1]),
                            "mass": math.exp(peak) * total,
                            "prompt_tokens": int(meta["prompt_tokens"]),
                            "cached_tokens": int(meta.get("cached_tokens", 0)),
                            "invalid": invalid,
                        },
                    )
                )
            return out_pairs

        chunks = [
            list(range(s, min(len(items), s + sglang_batch)))
            for s in range(0, len(items), sglang_batch)
        ]
        results: list[dict[str, Any] | None] = [None] * len(items)
        if concurrency <= 1:
            for ch in chunks:
                for idx, r in run_chunk(ch):
                    results[idx] = r
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
                for res_list in ex.map(run_chunk, chunks):
                    for idx, r in res_list:
                        results[idx] = r
        return [r for r in results if r is not None]


@torch.inference_mode()
def run_pytorch_multi_primitive(
    model_dir: Path,
    items: list[tuple[Any, str, dict[str, str]]],
    gpu_index: int = 0,
) -> list[dict[str, Any]]:
    """Run verified PyTorch BF16 + FP32-GDN + explicit bidirectional mask reference."""
    profile = json.loads((model_dir / "new256-profile.json").read_text(encoding="utf-8"))
    token_ids = [int(x) for x in profile["token_ids"]]
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    device = torch.device(f"cuda:{gpu_index}")
    model = AutoModelForImageTextToText.from_pretrained(str(model_dir), dtype=torch.bfloat16).to(device).eval()

    idx_map = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    restored = 0
    for name, param in model.named_parameters():
        if "linear_attn.norm.weight" in name:
            key = name if name in idx_map else f"model.{name}"
            with safe_open(model_dir / idx_map[key], framework="pt", device="cpu") as f:
                t = f.get_tensor(key)
            param.data = t.to(device=param.device, dtype=torch.float32)
            restored += 1

    lm = model.model.language_model
    for layer in lm.layers:
        if hasattr(layer, "self_attn"):
            layer.self_attn.is_causal = False

    results = []
    for st, inst, opts in items:
        state_str = _json_canon(st)
        codes = LABELS[: len(opts)]
        choices = [str(v) if v not in (None, "") else str(k) for k, v in opts.items()]
        content = (
            "Decide using the state below. Return only the label of the best option.\n"
            f"State:\n{state_str}\nQuestion:\n{inst}\nOptions:\n"
            + "\n".join(f"{code}: {choice}" for code, choice in zip(codes, choices))
        )
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        enc = tok([prompt], return_tensors="pt", add_special_tokens=False).to(device)
        input_ids = enc["input_ids"]
        attn_2d = enc["attention_mask"]
        pos = attn_2d.long().cumsum(dim=-1) - 1
        pos.masked_fill_(attn_2d == 0, 0)
        inputs_embeds = lm.embed_tokens(input_ids)
        bidir_mask = create_bidirectional_mask(config=lm.config, inputs_embeds=inputs_embeds, attention_mask=attn_2d)
        rec_mask = create_recurrent_attention_mask(config=lm.config, inputs_embeds=inputs_embeds, attention_mask=attn_2d)
        out = lm(
            inputs_embeds=inputs_embeds,
            attention_mask={"full_attention": bidir_mask, "linear_attention": rec_mask},
            position_ids=pos,
            use_cache=False,
        )
        logits = model.lm_head(out.last_hidden_state[:, -1:, :])[:, -1, :].float()
        log_probs_full = torch.log_softmax(logits, dim=-1)[0]
        label_ids = token_ids[: len(codes)]
        raw = [float(log_probs_full[t].item()) for t in label_ids]
        peak = max(raw)
        weights = [math.exp(p - peak) for p in raw]
        total = math.fsum(weights)
        probs = [w / total for w in weights]
        dist = dict(zip(opts.keys(), probs))
        results.append(
            {
                "probs": probs,
                "dist": dist,
                "prob_true": dist.get("true", probs[-1]),
                "mass": math.exp(peak) * total,
                "prompt_tokens": int(attn_2d.sum().item()),
                "fp32_gdn_restored": restored,
            }
        )
    del model
    torch.cuda.empty_cache()
    return results


def summarize_prob_diffs(ref_probs: list[float], cand_probs: list[float]) -> dict[str, Any]:
    ref = np.asarray(ref_probs, dtype=float)
    cand = np.asarray(cand_probs, dtype=float)
    diffs = np.abs(cand - ref)
    flips_05 = int(np.sum((ref >= 0.5) != (cand >= 0.5)))
    flips_033 = int(np.sum((ref >= 1.0 / 3.0) != (cand >= 1.0 / 3.0)))
    return {
        "n": int(len(ref)),
        "max_abs_diff": float(np.max(diffs)),
        "p99_abs_diff": float(np.quantile(diffs, 0.99)),
        "p95_abs_diff": float(np.quantile(diffs, 0.95)),
        "median_abs_diff": float(np.median(diffs)),
        "mean_abs_diff": float(np.mean(diffs)),
        "decision_flips_05": flips_05,
        "decision_flip_rate_05": float(flips_05 / max(1, len(ref))),
        "decision_flips_033": flips_033,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:30010")
    ap.add_argument("--model-tag", default="t_decision_1_9b")
    ap.add_argument("--model-dir", default="/srv/models/t-tech/T-Decision-1-9B")
    ap.add_argument("--ref-json", default=str(Path(CONFIG["paths"]["tdecision_prev_scratch"]) / "tdecision_9b_out.json"))
    ap.add_argument("--variant", default="D1_famA_9seg")
    ap.add_argument("--skip-expanded", action="store_true")
    ap.add_argument("--pytorch-gpu", type=int, default=3, help="Idle GPU index for PyTorch multi-primitive reference")
    ap.add_argument("--output", default=str(RUN_DIR / "phase_a1_parity_tdecision_9b.json"))
    args = ap.parse_args()

    t_start = time.perf_counter()
    model_dir = Path(args.model_dir)
    client = SGLangTDecisionClient(args.url, model_dir)
    ds = load_phase1_dataset()

    # Reconstruct exact dm_index mapping into tdecision_*_out.json if ref-json provided
    ref_lookup: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    if args.ref_json and Path(args.ref_json).exists():
        raw_ref = json.loads(Path(args.ref_json).read_text(encoding="utf-8"))["results"]
        ptr = 0
        for var in DM_VARIANTS:
            for qid, sp_dict in ds.items():
                for subsplit, pack in sp_dict.items():
                    for idx in range(len(pack["items"])):
                        ref_lookup[(var, qid, subsplit, idx)] = raw_ref[ptr]
                        ptr += 1
        assert ptr == len(raw_ref)

    noul_opts = {"false": "False", "true": "True"}

    # 1. Smoke check: 10 real D-explore items (1 per query across all 5 Filter + 5 Join)
    smoke_keys = [(args.variant, qid, "D-explore", 0) for qid in CONFIG["phase1_queries"]]
    smoke_inputs = []
    for var, qid, sp, idx in smoke_keys:
        it = build_tacit_item(var, ds[qid][sp]["items"][idx])
        smoke_inputs.append((it["state"], it["question"], noul_opts))

    t0 = time.perf_counter()
    smoke_sg = client.score_batch(smoke_inputs, concurrency=1, sglang_batch=1)
    smoke_sglang_s = time.perf_counter() - t0

    if ref_lookup:
        smoke_ref_probs = [float(ref_lookup[k]["prob"]) for k in smoke_keys]
        smoke_ref_toks = [int(ref_lookup[k]["prompt_tokens"]) for k in smoke_keys]
    else:
        smoke_pt = run_pytorch_multi_primitive(model_dir, smoke_inputs, gpu_index=args.pytorch_gpu)
        smoke_ref_probs = [float(r["prob_true"]) for r in smoke_pt]
        smoke_ref_toks = [int(r["prompt_tokens"]) for r in smoke_pt]

    smoke_sg_probs = [float(r["prob_true"]) for r in smoke_sg]
    smoke_sg_toks = [int(r["prompt_tokens"]) for r in smoke_sg]
    smoke_stats = summarize_prob_diffs(smoke_ref_probs, smoke_sg_probs)
    smoke_stats["token_exact_match"] = (smoke_ref_toks == smoke_sg_toks)
    smoke_stats["min_label_mass"] = float(min(r["mass"] for r in smoke_sg))
    smoke_stats["invalid_count"] = int(sum(1 for r in smoke_sg if r["invalid"]))
    smoke_stats["cached_tokens_sum"] = int(sum(r["cached_tokens"] for r in smoke_sg))
    smoke_stats["pass_005"] = bool(smoke_stats["max_abs_diff"] <= 0.005 and smoke_stats["invalid_count"] == 0)
    smoke_stats["wall_s"] = round(smoke_sglang_s, 3)
    smoke_stats["per_item"] = [
        {
            "qid": k[1],
            "ref_prob": rp,
            "sglang_prob": sp,
            "abs_diff": abs(sp - rp),
            "ref_tok": rt,
            "sglang_tok": st,
            "mass": sg["mass"],
        }
        for k, rp, sp, rt, st, sg in zip(smoke_keys, smoke_ref_probs, smoke_sg_probs, smoke_ref_toks, smoke_sg_toks, smoke_sg)
    ]

    print(
        f"[A1 Smoke {args.model_tag}] max_diff={smoke_stats['max_abs_diff']:.6f} "
        f"mean_diff={smoke_stats['mean_abs_diff']:.6f} flips={smoke_stats['decision_flips_05']} "
        f"tok_match={smoke_stats['token_exact_match']} cached={smoke_stats['cached_tokens_sum']} "
        f"PASS(<=0.005)={smoke_stats['pass_005']}",
        flush=True,
    )

    out: dict[str, Any] = {
        "created_utc": utc_now(),
        "model_tag": args.model_tag,
        "model_dir": str(model_dir),
        "sglang_url": args.url,
        "sglang_model_info": client.info,
        "variant": args.variant,
        "smoke_10": smoke_stats,
    }

    if not args.skip_expanded:
        # 2. Expanded 60-item D-explore noul check: short + long + borderline across all 10 queries
        exp_keys: list[tuple[str, str, str, int]] = []
        for qid in CONFIG["phase1_queries"]:
            pack = ds[qid]["D-explore"]["items"]
            n_q = len(pack)
            lens = [len(it["rec_text"]) for it in pack]
            short_i = int(np.argmin(lens))
            long_i = int(np.argmax(lens))
            chosen = [short_i, long_i]
            # Add up to 4 borderline items if ref_lookup exists, else evenly spaced
            if ref_lookup:
                border = sorted(
                    range(n_q),
                    key=lambda i: abs(float(ref_lookup[(args.variant, qid, "D-explore", i)]["prob"]) - 0.5),
                )
                for bi in border:
                    if bi not in chosen:
                        chosen.append(bi)
                    if len(chosen) >= 6:
                        break
            else:
                for bi in np.linspace(0, n_q - 1, 6, dtype=int).tolist():
                    if bi not in chosen:
                        chosen.append(bi)
            for idx in chosen[:6]:
                exp_keys.append((args.variant, qid, "D-explore", idx))

        exp_inputs = []
        for var, qid, sp, idx in exp_keys:
            it = build_tacit_item(var, ds[qid][sp]["items"][idx])
            exp_inputs.append((it["state"], it["question"], noul_opts))

        sg_c1 = client.score_batch(exp_inputs, concurrency=1, sglang_batch=1)
        sg_c16 = client.score_batch(exp_inputs, concurrency=16, sglang_batch=1)
        sg_b8 = client.score_batch(exp_inputs, concurrency=4, sglang_batch=8)

        if ref_lookup:
            exp_ref_probs = [float(ref_lookup[k]["prob"]) for k in exp_keys]
        else:
            exp_pt = run_pytorch_multi_primitive(model_dir, exp_inputs, gpu_index=args.pytorch_gpu)
            exp_ref_probs = [float(r["prob_true"]) for r in exp_pt]

        out["expanded_noul_60"] = {
            "n_items": len(exp_keys),
            "sglang_c1_vs_pytorch": summarize_prob_diffs(exp_ref_probs, [r["prob_true"] for r in sg_c1]),
            "sglang_c16_vs_pytorch": summarize_prob_diffs(exp_ref_probs, [r["prob_true"] for r in sg_c16]),
            "sglang_b8_vs_pytorch": summarize_prob_diffs(exp_ref_probs, [r["prob_true"] for r in sg_b8]),
            "sglang_c16_vs_c1": summarize_prob_diffs([r["prob_true"] for r in sg_c1], [r["prob_true"] for r in sg_c16]),
            "sglang_b8_vs_c1": summarize_prob_diffs([r["prob_true"] for r in sg_c1], [r["prob_true"] for r in sg_b8]),
            "min_label_mass_c1": float(min(r["mass"] for r in sg_c1)),
            "cached_tokens_sum_all": int(sum(r["cached_tokens"] for r in sg_c1 + sg_c16 + sg_b8)),
            "invalid_count_all": int(sum(1 for r in sg_c1 + sg_c16 + sg_b8 if r["invalid"])),
        }

        # 3. Multi-primitive parity: choice (4-way) & score (5-level) on 20 D-explore items
        choice_opts = {
            "opt_00": "Neither record satisfies the relationship.",
            "opt_01": "Only weak or partial evidence supports the condition.",
            "opt_02": "Strong but indirect evidence supports the condition.",
            "opt_03": "Explicit, unambiguous evidence satisfies every constraint.",
        }
        score_opts = {
            "0": "Level 1 (lowest): Contradicts or lacks all required detail.",
            "1": "Level 2: Weak or partial evidence.",
            "2": "Level 3: Moderate or borderline support.",
            "3": "Level 4: Strong support for required constraints.",
            "4": "Level 5 (highest): Explicit unambiguous support for all constraints.",
        }
        mp_keys = exp_keys[:20]
        choice_inputs = []
        score_inputs = []
        for var, qid, sp, idx in mp_keys:
            it = build_tacit_item(var, ds[qid][sp]["items"][idx])
            choice_inputs.append((it["state"], it["question"], choice_opts))
            score_inputs.append((it["state"], it["question"], score_opts))

        sg_choice = client.score_batch(choice_inputs, concurrency=8, sglang_batch=1)
        sg_score = client.score_batch(score_inputs, concurrency=8, sglang_batch=1)

        t_pt0 = time.perf_counter()
        pt_mp = run_pytorch_multi_primitive(model_dir, choice_inputs + score_inputs, gpu_index=args.pytorch_gpu)
        pt_mp_s = time.perf_counter() - t_pt0
        pt_choice = pt_mp[: len(choice_inputs)]
        pt_score = pt_mp[len(choice_inputs) :]

        # Flatten all option probabilities for strict distribution parity
        choice_ref_flat = [p for r in pt_choice for p in r["probs"]]
        choice_sg_flat = [p for r in sg_choice for p in r["probs"]]
        choice_top_flips = sum(
            int(np.argmax(a["probs"]) != np.argmax(b["probs"])) for a, b in zip(pt_choice, sg_choice)
        )

        score_ref_flat = [p for r in pt_score for p in r["probs"]]
        score_sg_flat = [p for r in sg_score for p in r["probs"]]
        score_exp_ref = [sum(i * p for i, p in enumerate(r["probs"])) for r in pt_score]
        score_exp_sg = [sum(i * p for i, p in enumerate(r["probs"])) for r in sg_score]
        score_exp_diffs = [abs(a - b) for a, b in zip(score_exp_ref, score_exp_sg)]

        out["expanded_choice_20"] = {
            **summarize_prob_diffs(choice_ref_flat, choice_sg_flat),
            "n_items": len(choice_inputs),
            "n_options": len(choice_opts),
            "argmax_flips": int(choice_top_flips),
            "min_label_mass": float(min(r["mass"] for r in sg_choice)),
        }
        out["expanded_score_20"] = {
            **summarize_prob_diffs(score_ref_flat, score_sg_flat),
            "n_items": len(score_inputs),
            "n_levels": len(score_opts),
            "max_expected_score_diff": float(max(score_exp_diffs)),
            "mean_expected_score_diff": float(np.mean(score_exp_diffs)),
            "min_label_mass": float(min(r["mass"] for r in sg_score)),
        }
        record_event(
            "phase_a1",
            f"parity_pytorch_ref_{args.model_tag}",
            num_gpus=1,
            wall_sec=pt_mp_s,
            meta={"n_mp_items": len(choice_inputs) + len(score_inputs)},
        )

    out["total_wall_s"] = round(time.perf_counter() - t_start, 3)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "sglang_model_info"}, indent=2))


if __name__ == "__main__":
    main()
