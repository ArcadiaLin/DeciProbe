"""Strong constant-tier envelopes. All comparisons are retrospective."""

from statistics import fmean

from library import A, N, R, group, output, pick_a, reader, to_int


def alignment(programs, scale):
    r = [to_int(p["ref_u"]) for p in programs]
    g = [to_int(p["gold_u"]) for p in programs]
    on_top = [g[i] for i, z in enumerate(r) if z == max(r)]
    closest = max(r[i] for i, z in enumerate(g) if z == max(g))
    return {
        "ref_top": len(on_top),
        "on_ref_min": min(on_top) * scale / N,
        "on_ref_max": max(on_top) * scale / N,
        "gold_gap": (max(g) - max(on_top)) * scale / N,
        "gold_tie_width": (max(on_top) - min(on_top)) * scale / N,
        "ref_to_gold": (max(r) - closest) * scale / N,
    }


def c_alignment(out):
    cases = group(
        [r for r in reader(R / "arms.csv") if r["case"] in ("bal", "limit", "cold", "transfer")],
        "task",
        "case",
        "pool",
    )
    rows = []
    for (task, case, pool), g in cases.items():
        chosen = next(r for r in g if r["selected"] == "True")
        base = next(r for r in g if r["selected_baseline"] == "True")
        scale = 1 if case == "limit" else 1000 / int(chosen["n"])
        rows.append(
            {
                "task": task,
                "source": chosen["source"],
                "case": case,
                "pool": pool,
                "chosen": scale * float(chosen["gold_u"]),
                "baseline": scale * float(base["gold_u"]),
                "best_gold": scale * max(float(r["gold_u"]) for r in g),
                **alignment(g, scale),
            }
        )
    output(out, "C_alignment.csv", rows)


def inspect(out):
    c_alignment(out)
    rows = []
    a = group(reader(A / "test.csv"), "task", "cell")
    b = group(reader(A / "cal.csv"), "task", "cell")
    for task, cell in sorted(a):
        if cell.startswith("epsilon"):
            continue
        after = {r["program"]: r for r in a[task, cell]}
        before = {r["program"]: r for r in b[task, cell]}
        seed = a[task, cell][0]
        for grades in ("0123", "012", "01", "02", "03", "13"):
            for order in ("both", "lexical", "random"):
                programs = [
                    p
                    for p, r in after.items()
                    if len(r["tiers"]) == 1
                    and r["tiers"] in grades
                    and (order == "both" or p.startswith(order + "-"))
                ]
                pick = pick_a([before[p] for p in programs], False)
                scale = 1 if cell.startswith("limit") else 1000 / int(seed["n"])
                data = {
                    "task": task,
                    "source": seed["source"],
                    "cell": cell,
                    "grades": "T" + grades,
                    "order": order,
                    "selected": pick,
                    "k": seed["limit"],
                    "ref": float(after[pick]["ref_u"]) * scale,
                    "gold": float(after[pick]["gold_u"]) * scale,
                }
                data.update(alignment([after[p] for p in programs], scale))
                for metric in ["ref", "gold"]:
                    data[f"{metric}_oracle"] = (
                        max(float(after[p][metric + "_u"]) for p in programs) * scale
                    )
                    for t in grades:
                        options = [p for p in programs if after[p]["tiers"] == t]
                        best = pick_a([before[p] for p in options], False)
                        data[f"{metric}_locked_{t}"] = float(after[best][metric + "_u"]) * scale
                        data[f"{metric}_best_{t}"] = (
                            max(float(after[p][metric + "_u"]) for p in options) * scale
                        )
                rows.append(data)
    output(out, "routing_by_task.csv", rows)
    report = []
    for (cell, pool, order), g in group(rows, "cell", "grades", "order").items():
        assert len(g) == 27
        sources = sorted({r["source"] for r in g})
        assert len(sources) == 12
        grades = pool[1:]
        for scheme in ("task", "source", "no_biodex"):
            subset = [r for r in g if scheme != "no_biodex" or r["source"] != "biodex"]
            blocks = list(group(subset, "source" if scheme == "source" else "task").values())

            def avg(key, blocks=blocks):
                return fmean(fmean(r[key] for r in part) for part in blocks)

            fields = {
                "cell": cell,
                "grades": pool,
                "order": order,
                "weight": scheme,
                "tasks": len(subset),
                "units": len(blocks),
            }
            for metric in ["ref", "gold"]:
                score = avg(metric)
                best = avg(metric + "_oracle")
                fields[metric + "_route"] = score
                fields[metric + "_regret"] = best - score
                for how in ("best", "locked"):
                    fixed = {t: avg(f"{metric}_{how}_{t}") for t in grades}
                    win = max(fixed, key=fixed.get)
                    fields[f"{metric}_{how}_tier"] = win
                    fields[f"{metric}_vs_{how}"] = score - fixed[win]
                    if how == "best":
                        fields[metric + "_room"] = best - fixed[win]
                        assert best >= fixed[win] - 1e-8
                        assert (
                            abs(
                                fields[metric + "_room"]
                                - fields[metric + "_regret"]
                                - (score - fixed[win])
                            )
                            < 1e-7
                        )
                    if how == "locked" and metric == "ref":
                        fields["gold_vs_ref_champ"] = avg("gold") - avg("gold_locked_" + win)
                if scheme == "task":
                    omissions = {}
                    for source in sources:
                        rest = [r for r in g if r["source"] != source]
                        constant = max(fmean(r[f"{metric}_best_{t}"] for r in rest) for t in grades)
                        omissions[source] = fmean(r[metric] for r in rest) - constant
                    fields[metric + "_worst_drop"] = min(omissions, key=omissions.get)
                    fields[metric + "_drop_min"] = min(omissions.values())
            for k in ("on_ref_min", "on_ref_max", "gold_gap", "gold_tie_width", "ref_to_gold"):
                fields[k] = avg(k)
            for edge in ("min", "max"):
                fields["on_ref_" + edge + "_vs_locked"] = avg("on_ref_" + edge) - avg(
                    "gold_locked_" + fields["ref_locked_tier"]
                )
                fields["on_ref_" + edge + "_vs_best"] = avg("on_ref_" + edge) - avg(
                    "gold_best_" + fields["gold_best_tier"]
                )
            fields["conflict"] = sum(r["gold_gap"] > 0 for r in subset)
            fields["divergent_ties"] = sum(r["gold_tie_width"] > 0 for r in subset)
            report.append(fields)
    output(out, "routing.csv", report)
