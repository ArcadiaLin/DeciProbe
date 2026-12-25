"""Physical/calibration tradeoffs. Prices alone. No new execution."""

from fractions import Fraction

import numpy as np
from library import A, C, N, group, output, read, reader, to_int

from system.v3.prefix_cost import prefix_table


def floor_cost(reference, unavoidable, skip):
    # Price optimistic LP, q expected unreferenced items. Fractional q allowed.
    assert Fraction(0) <= skip <= len(reference)
    extra = np.sort(reference - unavoidable)[::-1]
    assert extra[-1] >= 0
    k = int(skip)
    total = int(reference.sum() - extra[:k].sum())
    return Fraction(total) - (skip - k) * (int(extra[k]) if k < len(reference) else 0)


def need_unobserved(reference, unavoidable, target):
    # Least omitted mass compatible with the price relaxation, infinity if
    # even skipping every reference would cost more than the proposed target.
    required = int(reference.sum()) - target
    if required <= 0:
        return Fraction(0)
    cum = np.sort(reference - unavoidable)[::-1].cumsum()
    k = int(cum.searchsorted(required))
    if k == len(cum):
        return None
    before = int(cum[k - 1]) if k else 0
    return k + Fraction(required - before, int(cum[k]) - before)


def tradeoff(menu, direct, logical, source, task, ref_price, low_price, tariff):
    n = menu.n
    ref = menu.costs[3].min(1)
    assert len(direct) == n and np.all(ref >= direct) and np.all(direct >= logical)
    bound = Fraction(n, 50)
    worst = bound * Fraction(3, 2)
    hard = int(bound)
    # Independent of any reference truth. Use a guaranteed set of cheap
    # direct calls for <=floor(epsilon/2) rows, cover the rest with 9B.
    light = np.stack([menu.costs[t][:, 63] for t in range(3)])
    omit = np.argsort(-(ref - light.min(0)), kind="stable")[: int(bound / 2)]
    assigned = np.full(n, 3, dtype=np.int8)
    assigned[omit] = light[:, omit].argmin(0)
    plan = sum(
        int(prefix_table(menu.costs[t][assigned == t]).costs[-1])
        for t in menu.tiers
        if np.any(assigned == t)
    )
    key9 = int(prefix_table(menu.costs[3]).costs[-1])
    cap = ref_price * 150 // 100
    static = [
        to_int(r["mean_ns"])
        for r in tariff
        if r["tiers"] == "3"
        and r["cell"] == "epsilon-150"
        and r["qualified"] == "True"
        and r["executed"] == "5"
        and to_int(r["ref_loss"]) == 0
    ]
    assert len(static) == 2 and max(static) <= N * cap
    pure = min(Fraction(min(static), N), key9 if key9 <= cap else cap + 1)
    candidate = min(pure, plan if plan <= cap else cap + 1)
    partial = Fraction(n, 5) * Fraction(7, 10)
    qjoint = floor_cost(ref, np.zeros(n, dtype=np.int64), partial)
    threshold = low_price * 30 // 100
    required = need_unobserved(ref, np.zeros(n, dtype=np.int64), threshold)
    res = {
        "task": task,
        "source": source,
        "n": n,
        "cap_ns": cap,
        "ref32_ns": ref_price,
        "full_ref_ns": float(pure),
        "partial_static_ns": plan,
        "guaranteed_direct_ns": float(candidate),
        "worst_skip": float(worst),
        "joint_lb_ns": float(qjoint),
        "joint_cap_ns": threshold,
        "joint_impossible": qjoint > threshold,
        "joint_required_skip": float(required),
        "joint_residual": float(Fraction(n, 5) / required) if required else None,
    }
    for name, fees in [("direct", direct), ("logical", logical)]:
        lb = floor_cost(ref, fees, worst)
        path = floor_cost(ref, fees, Fraction(hard))
        assert lb <= path <= candidate
        res.update(
            {
                name + "_robust_lb_ns": float(lb),
                name + "_path_lb_ns": float(path),
                name + "_room_vs_ref": float(1 - lb / pure),
                name + "_room_vs_cheap": float(1 - lb / candidate),
                name + "_path_room_vs_ref": float(1 - path / pure),
            }
        )
        for part in (90, 70, 60, 50):
            target = int(pure * part / 100)
            q = need_unobserved(ref, fees, target)
            res[f"{name}_skip_{part}"] = float(q) if q is not None else None
            res[f"{name}_residual_{part}"] = float(bound / q) if q else None
            res[f"{name}_unaffordable_{part}"] = q is None
            if q and q < n:
                assert floor_cost(ref, fees, q) == target
    return res


def reach(out, physical, arms, prices):
    # A hindsight upper bound on *all* plans requiring individual confirmation.
    cells = group(reader(A / "test.csv"), "task", "cell")
    static = {(r["task"], r["cell"]): r for r in reader(A / "pools.csv") if r["pool"] == "all"}
    rows = []
    for b in physical:
        task = b["task"]
        for case in ("bal", "limit", "transfer", "cold", "joint"):
            cell = ("hp" if case == "joint" else "limit" if case == "limit" else "bal") + "-30"
            base = static[task, cell]
            state = read(C / "plan" / task / (case + "-30__all.json"))["locked"]
            n = b["n"]
            k = state["limit"] or n
            assert state["cap"] == b["low_32_ns"] * 30 // 100
            h = min(k, b["ref_m"])
            pos = min(k, b["ref_affordable_30"])
            attainable = 2 * pos - h
            details = arms[task, case]
            record = {
                "task": task,
                "source": b["source"],
                "case": case,
                "n": n,
                "k": state["limit"],
                "slots": h,
                "max_tp": pos,
                "max_u": attainable,
                "loss_floor": h - attainable,
                "epsilon": state["epsilon"],
                "status": state["decision"]["status"],
                "infeasible": bool(state["epsilon"] and h - attainable > state["epsilon"]),
                "prior": state["source"],
            }
            for r in details:
                assert to_int(r["ref_u"]) <= N * attainable
            for key, subset in [
                ("baseline", [r for r in details if r["is_baseline"] == "True"]),
                ("selected", [r for r in details if r["selected"] == "True"]),
                ("comparator", [r for r in details if r["selected_baseline"] == "True"]),
                ("tested", details),
            ]:
                if subset:
                    record[key + "_potential"] = attainable - max(float(r["ref_u"]) for r in subset)
            if case in ("bal", "limit", "joint"):
                # Static, price-matched controls (same cal) available in both menus.
                direct = max(float(r["ref_u"]) for r in cells[task, cell] if len(r["tiers"]) == 1)
                stripe = float(base["all_ref_u"])
                assert direct <= stripe <= attainable
                record["best_single"] = direct
                record["best_static"] = stripe
                if case == "joint":
                    record["static_witness"] = h - stripe <= state["epsilon"]
                elif details:
                    highest_b = max(
                        float(r["ref_u"]) for r in details if r["is_baseline"] == "True"
                    )
                    best = max(float(r["ref_u"]) for r in details)
                    chosen = next(float(r["ref_u"]) for r in details if r["selected"] == "True")
                    scale = 1 if case == "limit" else 1000 / n
                    record["G_add_singles"] = max(0, best - max(direct, highest_b)) * scale
                    record["G_add_static"] = max(0, best - max(stripe, highest_b)) * scale
                    record["chosen_over_static"] = (chosen - max(stripe, highest_b)) * scale
            rows.append(record)
    output(out, "reach.csv", rows)
    output(out, "robust.csv", prices)
