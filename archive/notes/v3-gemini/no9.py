"""Separate sensitivity. No 9B feature is an input to any Gemini selection."""

from __future__ import annotations

import numpy as np
from anchors import OUTPUT, paired
from frames import CELLS, PROGS, check, file_id, frame, load_json, table, write_json
from scipy.special import expit
from select_cal import CAL_LOCK, policies, score_rows
from signals import clipped, decisions, fit
from spec import HERE, TASKS, WORK

from experiments.v3_unified.data import ordered, surface
from experiments.v3_unified.protocol import TIERS
from system.v3.prefix_cost import prefix_table, prices_ns

NO9 = WORK / "three_tier.json"
NAMES = tuple(f"{t}{m}.256" for m in ("H", "S") for t in ("9", "G1", "G2"))
POOL = [p for p in PROGS if not p.endswith("3")]


def choose(f, data, idx, y, head):
    check(data.shape == (3, f.n) and len(y) == len(idx) == 256 and f.split == "cal", "three tiers")
    X = clipped(data.T)
    w, e = fit(X[idx], y, False)
    q = expit(X @ np.array(w[:-1]) + w[-1])
    ab = []
    for tier in range(3):
        coef, _ = fit(X[idx, tier], y, True)
        check(np.allclose(coef, head["ab"][tier], atol=1e-9, rtol=1e-9), "inconsistent single tier")
        ab.append(coef)
    # Reconstruct the three-tier paths without ever presenting a tier-3 score.
    from dataclasses import replace

    view = replace(f, rows=[r for r in f.rows if r["tier"] < 3])
    out = decisions(view, data, {"kind": "fit", "ab": ab})
    used = {(r["queue"], r["cell"], r["tier"]): x for r, x in zip(view.rows, out, strict=True)}
    fill = [
        used.get((r["queue"], r["cell"], r["tier"]), np.array([], dtype=np.int64)) for r in f.rows
    ]
    counts, fees = score_rows(f, fill)
    selected = {}
    for k, (cell, (penalty, _)) in enumerate(CELLS.items()):
        values = counts[k] @ ((2 + penalty) * q - penalty)
        ht = counts[k][:, idx] @ ((2 + penalty) * y - penalty) * (f.n / len(y))
        selected[cell] = {}
        for estimator, z in (("panel", values), ("sample", ht)):
            score = {p: float(z[PROGS.index(p)] / 5) for p in POOL}
            best = min(POOL, key=lambda p: (-score[p], int(fees[k, PROGS.index(p)]), p))
            selected[cell][estimator] = {"scores": score, "choice": best}
    return {"w": w, "fit_error": e, "selected": selected}


def matched_price(task, keys):
    rows = table("s0", task, "cal", ["cid", "prompt_tokens"], tier=TIERS[3])
    lengths = ordered(rows, "cid", keys)["prompt_tokens"].to_numpy()
    bill = prefix_table(prices_ns(surface(), TIERS[3], "S0", lengths))
    return int(bill.costs[len(keys)])


def main():
    bundle = load_json(OUTPUT)
    results = {}
    for task in TASKS:
        f = frame(task, "cal")
        policy = policies(task)
        idx, g = paired(f, bundle["data"])
        student = []
        for tier in TIERS[:3]:
            rows = table("s0", task, "cal", ["cid", "prob_true"], tier=tier)
            student.append(ordered(rows, "cid", f.cids)["prob_true"].to_numpy())
        student = np.array(student, dtype=float)
        # Compare with 9B under the same set of student features and anchor IDs.
        k = f.cids[idx]
        ref = ordered(table("s0", task, "cal", ["cid", "prob_true"], tier=TIERS[3]), "cid", k)[
            "prob_true"
        ].to_numpy()
        targets = {"G1": g[0], "G2": g[1], "9": ref}
        task_result = {"anchor_ns": matched_price(task, k)}
        for name in NAMES:
            base = name.split(".")[0]
            z = targets[base[:-1]]
            y = z if base[-1] == "S" else (z >= 0.5).astype(float)
            task_result[name] = choose(f, student, idx, y, policy["calibration"][name])
        results[task] = task_result
    write_json(
        NO9,
        {
            "cal": file_id(CAL_LOCK),
            "declaration": file_id(HERE / "no9.md"),
            "code": file_id(HERE / "no9.py"),
            "policies": results,
        },
    )
    print("restricted", file_id(NO9))


if __name__ == "__main__":
    main()
