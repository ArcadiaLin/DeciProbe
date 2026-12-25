"""Deployable batch variants and selection of complete programs on calibration only."""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum, isfinite

from system.contract.compiler import Problem


@dataclass(frozen=True)
class Baseline:
    source: str
    batching: str

    @property
    def name(self):
        return f"{self.batching}/{self.source}"


def baseline_pool(problem: Problem, strategies: dict):
    """Preserve queue semantics. A DP stage must be known before its first call."""
    problem.require_additive()
    pool, excluded = [], {}
    for scheduler in ("B", "B64", "B_opt_batch"):
        for name, strategy in strategies.items():
            b = Baseline(name, scheduler)
            kind, args = strategy["name"], strategy["args"]
            fixed = kind in ("fixed_tier", "fixed_lexical")
            if not fixed and kind not in ("band_cascade", "interleaved_cascade"):
                raise ValueError("unregistered queue")
            if scheduler == "B_opt_batch" and kind == "interleaved_cascade":
                excluded[b.name] = "next queue depends on unpaid observations"
            elif problem.contract.coverage == "reference_full" and (
                not fixed or args["tier"] != problem.query.reference.tier
            ):
                excluded[b.name] = "does not guarantee reference coverage"
            elif (
                fixed
                and not problem.full
                and problem.contract.evidence == "reference_only"
                and args["tier"] != problem.query.reference.tier
            ):
                excluded[b.name] = "no eligible result or follow-up, stop is weakly better"
            else:
                pool.append(b)
    return tuple(pool), excluded


def select(
    problem: Problem, records, seeds, baselines: tuple[Baseline, ...], challengers: tuple[str, ...]
):
    """A single cal decision for all test permutations, including the comparator."""
    problem.require_additive()
    names = [b.name for b in baselines] + list(challengers)
    if not seeds or len(set(seeds)) != len(seeds) or len(set(names)) != len(names):
        raise ValueError("need distinct seeds and complete program identities")
    by_name = {name: {} for name in names}
    for r in records:
        name, seed = r["program"], r["seed"]
        if r["split"] != "cal" or name not in by_name or seed in by_name[name]:
            raise ValueError("selection requires unique calibration records")
        by_name[name][seed] = r
    scores, blocked = {}, {}
    for name, table in by_name.items():
        if set(table) != set(seeds):
            raise ValueError("incomplete calibration seeds")
        if any(not r["audit_ok"] for r in table.values()):
            raise ValueError("unverified calibration execution")
        cost = fsum(table[s]["exec_cost"] for s in seeds)
        utility = fsum(table[s]["utility"] for s in seeds)
        loss = fsum(table[s]["loss"] for s in seeds) / len(seeds)
        if not all(map(isfinite, (cost, utility, loss))) or loss < 0:
            raise ValueError("invalid calibration metrics")
        scores[name] = {"utility_sum": utility, "cost_sum": cost, "mean_loss": loss}
        if problem.minimize and problem.margin(loss) < 0:
            blocked[name] = "calibration mean reference loss exceeds tolerance"

    def rank(name):
        r = scores[name]
        return (
            (r["cost_sum"], -r["utility_sum"])
            if problem.minimize
            else (-r["utility_sum"], r["cost_sum"])
        )

    def pick(candidates):
        eligible = [n for n in candidates if n not in blocked]
        return min(eligible, key=rank, default=None)

    base = pick(b.name for b in baselines)
    if base is None:
        raise ValueError("no qualified calibration incumbent, feasibility unresolved")
    families = {
        k: pick(b.name for b in baselines if b.batching == k)
        for k in dict.fromkeys(b.batching for b in baselines)
    }
    if problem.minimize:
        families["optimal_batch_scan"] = pick(
            b.name
            for b in baselines
            if b.batching == "B_opt_batch" and b.source.startswith(("fixed_", "lexical_"))
        )
        families["fixed_band"] = pick(
            b.name for b in baselines if b.source.startswith(("band_cascade_", "loss_band_"))
        )
    nominal = protected = base
    guard = {}
    for name in challengers:
        if name in blocked:
            continue
        rows = by_name[name]
        if problem.minimize:
            safe = all(
                problem.margin(rows[s]["loss"]) >= 0
                and rows[s]["exec_cost"] <= by_name[base][s]["exec_cost"]
                for s in seeds
            )
        else:

            def totals(arm):
                return [
                    fsum(col)
                    for col in zip(*(by_name[arm][s]["fold_gain"] for s in seeds), strict=True)
                ]

            delta = [x - y for x, y in zip(totals(name), totals(base), strict=True)]
            if (
                not delta
                or abs(fsum(delta) - (scores[name]["utility_sum"] - scores[base]["utility_sum"]))
                > 1e-7
            ):
                raise ValueError("inconsistent calibration fold gains")
            safe = min(delta) >= 0
        guard[name] = safe
        # On a tie in the primary objective, retain the incumbent.
        if rank(name)[0] < rank(nominal)[0]:
            nominal = name
        if safe and rank(name)[0] < rank(protected)[0]:
            protected = name

    return {
        "baseline": base,
        "families": families,
        "expected": nominal,
        "protected": protected,
        "selected": protected if problem.contract.risk == "protected" else nominal,
        "guard": guard,
        "scores": scores,
        "blocked": blocked,
    }
