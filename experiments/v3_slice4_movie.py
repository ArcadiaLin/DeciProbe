"""Movie S4 structural check. Real topology and tokenization, simulated responses only.

Use the preinstalled collect extra and a local tokenizer. Never load weights.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict
from fractions import Fraction
from hashlib import sha256
from importlib.metadata import version
from itertools import accumulate
from math import inf, nextafter
from pathlib import Path
from statistics import median

import yaml

from experiments.v3_pilot import LOW, PRICING, SNAPSHOT, SURFACE, load, write
from experiments.v3_slice4 import WA, features
from system.contracts import ActionSpec, Observation
from system.hardware_cost import HardwareCostSurface
from system.layer2.acquisition.common import PROFILE, P, Request, digest, file_hash
from system.layer2.acquisition.snapshot import Snapshot
from system.v2.catalog_build import fit_logistic
from system.v2.contract import Budgets, QueryContract, ReferenceProtocol
from system.v2.extensions import REGISTRY
from system.v3.batching import ordered_batches
from system.v3.contract import Contract, compile_contract
from system.v3.score_primitive import (
    DECLARED_SEMANTICS,
    CalibrationPair,
    Pair,
    ScoreClause,
    ScoreSession,
    ScoreTerms,
    chunks,
    fit_score_map,
    repair_curve,
    residual_hold,
    wave_bill,
)
from system.v3.waves import Prices

TASK = "movie_opposite"
MODEL = Path("/srv/models/t-tech/T-Decision-1-0.8B")
RUBRIC = "Based only on this review, how does the reviewer feel about the movie overall?"
LEVELS = ("Strongly negative", "Negative", "Mixed or unclear", "Positive", "Strongly positive")
TERMS = ScoreTerms(0.10, 0.25, 0.35, width=32)
OPTIONS = {str(i): x for i, x in enumerate(LEVELS)}
INPUT = WA / "inputs" / f"{TASK}.jsonl"


def layout(root):
    from transformers import AutoTokenizer

    profile = load(root / "new256-profile.json")
    if (
        profile["contract_id"] != PROFILE
        or profile["status"] != "verified"
        or profile["labels"][:5] != list(P.NEW256_LABELS[:5])
    ):
        raise ValueError("unrecognized tokenizer profile")
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    hashes = {
        k: file_hash(root / k)
        for k in (
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
            "new256-profile.json",
        )
    }
    return tokenizer, profile["token_ids"], hashes


def domain():
    meta = next(
        t
        for t in yaml.safe_load((WA / "acquisition.yaml").read_text())["dataset"]["tasks"]
        if t["task_id"] == TASK
    )
    if file_hash(INPUT) != meta["sha256"]:
        raise ValueError("changed movie inputs")
    splits = {}
    for split in ("cal", "test"):
        ids, _ = features(TASK, split)
        pairs, texts = {}, {}
        with INPUT.open() as f:
            for line in f:
                row = json.loads(line)
                if row["split"] != split:
                    continue
                a, b = row["shared_id"], row["id"]
                film, _, left = a.rpartition(":")
                if b in pairs or b not in ids or not b.startswith(a + ":"):
                    raise ValueError("bad review pair binding")
                right = b.removeprefix(a + ":")
                if not int(left) < int(right):
                    raise ValueError("require an unordered pair in canonical order")
                pairs[b] = (a, film + ":" + right)
                for e, k in zip(pairs[b], ("a", "b"), strict=True):
                    text = row["inputs"][k]["review_text"]
                    if not text or texts.setdefault(e, text) != text:
                        raise ValueError("entity identity mismatch")
        counts = Counter(e.rsplit(":", 1)[0] for e in texts)
        if (
            ids.keys() != pairs.keys()
            or len(texts) != len(set(texts.values()))
            or len(pairs) != sum(n * (n - 1) // 2 for n in counts.values())
        ):
            raise ValueError("incomplete movie graph")
        splits[split] = pairs, texts
    cal, test = splits["cal"][1], splits["test"][1]
    if (
        cal.keys() & test.keys()
        or set(cal.values()) & set(test.values())
        or {k.rsplit(":", 1)[0] for k in cal} & {k.rsplit(":", 1)[0] for k in test}
    ):
        raise ValueError("overlapping calibration topology")
    return meta["predicate"], splits


def score_requests(split, texts, tokenizer, token_ids, scope):
    requests = {}
    for e, text in sorted(texts.items()):
        prompt = (text, RUBRIC, OPTIONS)
        rendered, ids, _ = P.encode_new256_prompt(tokenizer, *prompt, token_ids, True)
        identity = P.sha256_text(P.render_new256_user_content(*prompt))
        key = Request(TASK, split, "S4", identity, (), prompt).fingerprint(
            scope, P.sha256_text(rendered)
        )
        requests[e] = ActionSpec(key, "S4", LOW, (), len(ids), 0, entity_key=e, fingerprint=key)
    return requests


def direct_requests(snap):
    direct, inventory = {}, Counter()
    for a in snap.rows(TASK):
        if a["structure"] == "S4":
            inventory[a["split"], a["tier"]] += 1
        if a["structure"] == "S0" and a["split"] == "test" and a["tier"] == LOW:
            c, key = a["candidate_id"], a["fingerprint"]
            if c in direct:
                raise ValueError("duplicate direct action")
            direct[c] = ActionSpec(key, "S0", LOW, (c,), a["prompt_tokens"], 0, fingerprint=key)
    if inventory:
        raise ValueError("new score inventory requires a separate evidence protocol")
    return direct


def simulated(entity):
    # Reproducible private states of the synthetic backend. No sentiment labels.
    raw = sha256(("controlled/v1/" + entity).encode()).digest()
    sign = bool(raw[0] & 1)
    probs = (0.01, 0.02, 0.02, 0.26, 0.69) if raw[1] % 8 else (0.05, 0.06, 0.73, 0.07, 0.09)
    return sign, probs if sign else probs[::-1]


def training(pairs, texts):
    synthetic = {e: simulated(e) for e in texts}
    for c, (a, b) in sorted(pairs.items()):
        x, u = synthetic[a]
        y, v = synthetic[b]
        yield CalibrationPair(c, u, v, 0.97 if x != y else 0.03, float(x != y))


def direct_bill(direct, prices):
    plan = ordered_batches(direct, prices, 1e8)
    if plan.count != len(direct):
        raise ValueError("incomplete direct plan")
    j = 0
    cost = Fraction()
    for width in plan.widths:
        cost += wave_bill(direct[j : j + width], prices)
        j += width
    return cost


def crossing(direct, entity, baseline, prices):
    """Largest uniform count with a sufficient *every-subset* saving certificate."""
    width = TERMS.width
    prefix = list(
        accumulate(
            sorted((Fraction(prices(a, width)) for a in direct), reverse=True), initial=Fraction()
        )
    )
    extra = residual_hold(direct, width, prices, width) - prefix[width]
    n = max(i for i, x in enumerate(prefix) if i >= width and x + extra + entity < baseline)
    return {
        "limit": n,
        "hold": str(entity + prefix[n] + extra),
        "next_hold": str(entity + prefix[n + 1] + extra) if n < len(direct) else None,
    }


def certify_counts(pairs, scores, cal, prices, entity, baseline):
    """A worst-subset statement under this tariff, independent of simulated outcomes."""
    queue = [p.direct for p in pairs.values()]
    curve = repair_curve(queue, prices)
    if baseline != curve.best_lower[-1]:
        raise ValueError("direct baseline no longer attains the lower bound")
    result = curve.compare(entity, baseline)
    r = result["guaranteed_through"]
    bad = result["counterexample_count"]
    no_gain = result["no_saving_from"]
    if r is None or bad != r + 1 or no_gain is None:
        raise ValueError("the two sides no longer identify the worst-subset threshold")
    p = compile_contract(
        Contract(
            QueryContract(
                op="join",
                self_join=True,
                join_left="Reviews",
                join_right="Reviews",
                budgets=Budgets(exec=nextafter(float(baseline), inf)),
            )
        )
    )

    def unpaid(_batch):
        raise AssertionError("a quote cannot read evidence")

    session = ScoreSession(p, cal.clause, cal, TERMS, prices, unpaid)
    hold = session.quote(pairs, scores, r)
    if hold.entity != entity or hold.total >= baseline or session.book.used["exec"]:
        raise ValueError("S4 count certificate not available before dispatch")
    return result | {
        "guaranteed_hold": str(hold.total),
        "counterexample_lower": str(entity + curve.worst_lower[bad]),
        "counterexample_keys": digest(curve.expensive_first[:bad]),
        "no_saving_suffix_lower": str(entity + min(curve.best_lower[no_gain:])),
    }


def exercise(pairs, scores, cal, prices, limit, cap, *, stress=False):
    def read(batch):
        def response(a):
            if a.kind == "S4":
                return (0.0, 0.0, 1.0, 0.0, 0.0) if stress else simulated(a.entity_key)[1]
            pair = pairs[a.members[0]]
            diff = simulated(pair.left)[0] != simulated(pair.right)[0]
            return (0.03, 0.97) if diff else (0.97, 0.03)

        return tuple(Observation(a.key, response(a)) for a in batch)

    p = compile_contract(
        Contract(
            QueryContract(
                op="join",
                self_join=True,
                join_left="Reviews",
                join_right="Reviews",
                budgets=Budgets(exec=nextafter(float(cap), inf)),
            )
        )
    )
    session = ScoreSession(p, cal.clause, cal, TERMS, prices, read)
    hold = session.extend(pairs, scores, limit)
    summary = session.freeze(pairs)
    spent = summary["gpu_s"]
    levels = Counter(tag for tag, _ in session.evidence.values())
    charges = [k for batch, _ in session.waves for k in batch]
    if (
        spent > hold.total
        or hold.total > p.cap
        or len(charges) != len(set(charges))
        or len(session.calls) != len(scores)
        or session.book.overrun
        or not summary["complete"]
        or levels["direct"] > limit
    ):
        raise ValueError("violated S4 preflight")
    return {
        "limit": limit,
        "cap": p.cap,
        "hold": str(hold.total),
        "gpu_s": str(spent),
        "residual_gpu_s": str(spent - hold.entity),
        "residual": levels["direct"],
        "composed": levels["composed"],
        "unresolved": len(summary["unresolved"]),
        "returned": len(summary["returned"]),
        "waves": [[keys, str(fee)] for keys, fee in session.waves],
        "frozen": digest(summary["returned"]),
    }


def run(model):
    if REGISTRY["S4"].declared_semantics != DECLARED_SEMANTICS:
        raise ValueError("incompatible S4 registration")
    snap = Snapshot(WA / "snapshot")
    surface = HardwareCostSurface.load(SURFACE)
    if (
        snap.version != SNAPSHOT
        or surface.version != PRICING
        or snap.meta["checkpoints"] != load(SURFACE / "manifest.json")["checkpoints"]
    ):
        raise ValueError("unrecognized source or tariff")
    prices = Prices(surface.call_cost)
    predicate, splits = domain()
    tokenizer, token_ids, hashes = layout(model)
    scope = digest([hashes, snap.meta["checkpoints"][LOW], RUBRIC, LEVELS, PROFILE])
    clause = ScoreClause(
        predicate, scope, ("review_a", "review_b"), LEVELS, "opposite", (-1, -1, 0, 1, 1), True
    )
    cal = fit_score_map(
        clause,
        LOW,
        ReferenceProtocol(),
        training(*splits["cal"]),
        split="cal",
        provenance="controlled/v1 synthetic cal graph",
        fit_logistic=fit_logistic,
    )
    inventory, menus = {}, {}
    for split, (edges, texts) in splits.items():
        requests = score_requests(split, texts, tokenizer, token_ids, scope)
        menus[split] = requests
        lengths = [a.tokens for a in requests.values()]
        bill = sum(wave_bill(b, prices) for b in chunks(list(requests.values()), TERMS.width))
        inventory[split] = {
            "entities": len(texts),
            "pairs": len(edges),
            "missing": len(requests),
            "films": len({e.rsplit(":", 1)[0] for e in texts}),
            "tokens": [min(lengths), median(lengths), max(lengths), sum(lengths)],
            "gpu_s": str(bill),
            "ordered": [[e, a.key, a.tokens] for e, a in requests.items()],
        }
    requests = menus["test"]
    bill = Fraction(inventory["test"]["gpu_s"])
    direct = direct_requests(snap)
    if direct.keys() != splits["test"][0].keys():
        raise ValueError("pair menu differs from direct snapshot")
    pairs = {c: Pair(*splits["test"][0][c], direct[c]) for c in sorted(direct)}
    queue = [pair.direct for pair in pairs.values()]
    cost = direct_bill(queue, prices)
    M = len(queue)
    r = 2 * M // 5
    full_cap = residual_hold(queue, M, prices, TERMS.width) + bill
    return {
        "scope": "controlled S4 and S0 responses on real Movie topology, offline v2 tariff",
        "input": file_hash(INPUT),
        "snapshot": SNAPSHOT,
        "surface": PRICING,
        "tokenizer": hashes,
        "transformers": version("transformers"),
        "rubric": RUBRIC,
        "code": {
            p: file_hash(Path(p))
            for p in (
                "system/v3/score_primitive.py",
                "system/v3/calibration.py",
                "system/v2/catalog_build.py",
                "system/v2/extensions.py",
                "system/v3/contract.py",
                "system/v3/model.py",
                "system/v3/waves.py",
                "system/hardware_cost.py",
                "experiments/v3_slice4.py",
                "experiments/v3_pilot.py",
                "experiments/v3_slice4_movie.py",
                "system/v3/tuning.py",
                "system/v3/batching.py",
                "uv.lock",
            )
        },
        "calibration": asdict(cal),
        "terms": asdict(TERMS),
        "inventory": inventory,
        "baseline": str(cost),
        "crossing": crossing(queue, bill, cost, prices),
        "count_certificate": certify_counts(pairs, requests, cal, prices, bill, cost),
        "paths": {
            "controlled": exercise(pairs, requests, cal, prices, r, cost),
            "capped_ambiguous": exercise(pairs, requests, cal, prices, r, cost, stress=True),
            "all_ambiguous": exercise(pairs, requests, cal, prices, M, full_cap, stress=True),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = run(args.model)
    if args.verify:
        if digest(load(args.out)) != digest(result):
            raise ValueError("S4 control changed")
        print("PASS topology, CPU tokens, synthetic responses, holds and actual-width bills")
    else:
        write(args.out, result)


if __name__ == "__main__":
    main()
