"""Summarize a V2 smoke run directory into markdown tables (stdout)."""

import csv
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path


def f(x, nd=1):
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return "—"


def main(path):
    with (Path(path) / "results.csv").open() as fp:
        rows = list(csv.DictReader(fp))
    ok = [r for r in rows if r["status"] == "ok"]
    print(f"runs={len(rows)} ok={len(ok)} audit_ok={sum(r['audit_ok'] == 'True' for r in ok)} "
          f"errors={len(rows) - len(ok)} overrun_runs={sum(int(r['overruns'] or 0) > 0 for r in ok)}")
    warn = [r for r in ok if r.get("audit_warnings")]
    print(f"audit warnings: {len(warn)}", *(f"{r['cell']}: {r['audit_warnings']}" for r in warn[:10]), sep="\n  ")
    tasks = sorted({r["task"] for r in rows})
    # main strategies: U_ref by task for each (budget, limit)
    strategies = ["optimizer", "fixed_0p8b", "fixed_lexical_0p8b", "band_cascade", "interleaved_cascade", "probe_then_freeze"]
    for mult in ("0.3", "1.0"):
        for lim in ("", "20"):
            print(f"\n### U_ref (9B 参考口径), budget={mult}×c08, K={'∞' if not lim else lim}\n")
            print("| task | " + " | ".join(strategies) + " |")
            print("|---" * (len(strategies) + 1) + "|")
            for t in tasks:
                vals = []
                for s in strategies:
                    r = next((r for r in ok if r["task"] == t and r["variant"] == s and r["budget_mult"] == mult and r["limit"] == lim), None)
                    vals.append(f(r["u_ref"], 0) if r else "—")
                print(f"| {t} | " + " | ".join(vals) + " |")
    print("\n### 消融与扩展（U_ref / U_gold / exec / 其他科目）\n")
    variants = sorted({r["variant"] for r in ok if r["variant"].startswith(("abl_", "ext_"))})
    print("| variant | " + " | ".join(tasks) + " |")
    print("|---" * (len(tasks) + 1) + "|")
    for v in variants:
        cells = []
        for t in tasks:
            r = next((r for r in ok if r["task"] == t and r["variant"] == v), None)
            if not r:
                cells.append("—")
                continue
            extra = []
            for k in ("part_settled", "tune_settled", "audit_settled"):
                if float(r[k] or 0) > 0:
                    extra.append(f"{k[0]}={f(r[k], 2)}")
            if r["certificate"]:
                extra.append(r["certificate"][:5])
            predicted = r.get("predicted_floor_met", r.get("floor_met"))
            if predicted:
                realized = r.get("realized_floor_met") or "?"
                extra.append(f"预测达标={predicted[0]} 实际达标={realized[0]}")
            if int(r.get("reference_missing") or 0):
                extra.append(f"参考缺失={r['reference_missing']}")
            cells.append(f"{f(r['u_ref'], 0)}/{f(r['u_gold'], 0)} {' '.join(extra)}")
        print(f"| {v} | " + " | ".join(cells) + " |")
    print("\n### CPU 调度（优化器类运行）\n")
    print("| task | runs | median waves | median ms/wave | max ms/wave | max cpu s |")
    print("|---|---|---|---|---|---|")
    for t in tasks:
        rs = [r for r in ok if r["task"] == t and (r["variant"] in ("optimizer", "probe_then_freeze") or r["variant"].startswith(("abl_", "ext_")))]
        if not rs:
            continue
        mw = [float(r["cpu_ms_per_wave"]) for r in rs]
        print(f"| {t} | {len(rs)} | {st.median(int(r['waves']) for r in rs)} | {st.median(mw):.1f} | {max(mw):.1f} | {max(float(r['cpu_s']) for r in rs):.1f} |")
    stops = defaultdict(int)
    for r in ok:
        stops[r["stop_reason"]] += 1
    print("\nstop reasons:", json.dumps(stops))
    # optimizer vs fixed 0.8B paired wins on the reference lens
    wins = losses = ties = 0
    for r in ok:
        if r["variant"] != "optimizer":
            continue
        b = next((x for x in ok if x["task"] == r["task"] and x["variant"] == "fixed_0p8b" and x["budget_mult"] == r["budget_mult"] and x["limit"] == r["limit"]), None)
        if b and r["u_ref"] and b["u_ref"]:
            d = float(r["u_ref"]) - float(b["u_ref"])
            wins += d > 0
            losses += d < 0
            ties += d == 0
    print(f"optimizer vs fixed_0p8b (U_ref): wins={wins} losses={losses} ties={ties}")


if __name__ == "__main__":
    main(sys.argv[1])
