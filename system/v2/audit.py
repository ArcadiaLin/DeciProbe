"""Independent trace audit for System V2 runs (system-execution-workflow §5).

Re-checks an exported RunResult against the replay bundle without importing controller code:
dispatch uniqueness and integrity, charges and per-account/pool ledgers, probe cap, evidence
provenance and probability reconstruction, eligibility and top-K admission, coverage, witness
rule, obligations and stop records.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from math import exp, inf, isclose, isfinite, log

from .data import PAID_FEATURES, paid_group_dependencies
from .gates import existence, witness_gate


@dataclass
class AuditReport:
    ok: bool
    failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    checks: dict = field(default_factory=dict)


def _sig(x):
    return 1 / (1 + exp(-x)) if x >= 0 else exp(x) / (1 + exp(x))


def _logit(p, xi=1e-6):
    p = min(1 - xi, max(xi, p))
    return log(p / (1 - p))


def _num(x):
    if x == "inf":
        return inf
    return x


def audit_result(doc: dict, bundle, *, tol: float = 1e-6) -> AuditReport:
    """``doc`` is RunResult.to_json() (or the exported JSON); ``bundle`` the ReplayBundle."""
    fails: list[str] = []
    warns: list[str] = []
    checks: dict = {}
    specs = {a.key: a for a in bundle.actions}
    obs = {o.key: o for o in bundle.observations}
    cands = {c.candidate_id for c in bundle.candidates}
    cfg = doc["config"]
    contract = cfg["contract"]
    budgets = contract["budgets"]
    A = contract["r_tp"] + contract["l_fn"]
    F = contract["l_fp"]
    K = inf if contract["limit"] is None else contract["limit"]
    ref = contract["reference"]
    gates_cfg = dict({"theta_open": 0.5, "theta0": 0.9, "theta1": 0.95}, **(cfg.get("catalog_gates") or {}))

    # 1. dispatch uniqueness, paid-view prerequisites & observation/gate integrity --------------
    seen: dict[str, int] = {}
    per_account = defaultdict(float)
    per_purpose = defaultdict(float)
    extra_charge = 0.0
    s0_seen: dict[str, tuple[int, float | None]] = {}
    # Replay eligibility at wave boundaries. A reference can be bought as an
    # anchor even when it is outside the policy's execution tiers.
    rank = {t: i for i, t in enumerate(cfg["tiers"])}
    rank[ref["tier"]] = len(rank)
    direct = defaultdict(dict)  # cid -> tier -> wave of valid S0
    failed = set()
    closed = set()
    required = {}  # (group, cid) -> (gate wave, tier, branch)
    declared = {}
    locked = {}  # candidate -> (owning group, tier), until discharged
    reports = {(u["group"], u["cid"]): u for u in doc["unfulfilled"]}
    mats = doc.get("stats", {}).get("materializations")
    paid_feats: set[str] = (
        set(PAID_FEATURES) | set(cfg.get("paid_features", ()))
        | {f for f, v in getattr(bundle, "feature_costs", ()) if v > 0}
        | {m["feature"] for m in (mats or []) if "feature" in m}
    )
    bindings = dict(cfg.get("bucket_features", {}))
    bindings.update(json.loads(dict(bundle.provenance).get("bucket_features", "{}")))
    fees = {k: _num(v) for k, v in cfg.get("feature_fees", {}).items()}
    fees.update(dict(bundle.feature_costs))
    paid = defaultdict(float)
    full_wave = {}
    if mats is not None:
        for m in sorted(mats, key=lambda m: m["wave"]):
            ch = m.get("charge", 0.0)
            feature = m["feature"]
            fee = fees.get(feature, inf)
            if ch is None or not isfinite(ch) or ch < 0:
                fails.append(f"invalid materialization charge {m.get('key')}")
            else:
                per_account["part"] += ch
                per_purpose[m["purpose"]] += ch
                n = m.get("n_cids", 0)
                full = m.get("scope") == "full"
                expected = max(0.0, fee - paid[feature]) if full else fee * n / max(1, len(cands))
                if (
                    not isfinite(fee) or fee <= 0 or feature in full_wave
                    or m.get("scope") not in ("sample", "full")
                    or m["purpose"] != "materialize_" + m["scope"]
                    or not 0 <= n <= len(cands) or (full and n != len(cands))
                    or not isclose(ch, expected, abs_tol=1e-12)
                ):
                    fails.append(f"invalid materialization payment for {feature}")
                    continue
                paid[feature] += ch
                if full and isclose(paid[feature], fee, abs_tol=1e-12):
                    full_wave[feature] = m["wave"]
    else:
        for purp in ("materialize_sample", "materialize_full"):
            if purp in doc.get("by_purpose", {}):
                per_account["part"] += doc["by_purpose"][purp]
                per_purpose[purp] += doc["by_purpose"][purp]
    for w in doc["waves"]:
        res = {r["key"]: r for r in w.get("results", [])}
        wave = w["wave"]
        settled = []
        newly_closed = set()
        claimed = {}
        point_calls = set()
        probe_members = set()
        for rq in w.get("requests", []):
            k = rq["key"]
            if k in seen:
                fails.append(f"duplicate dispatch {k} (waves {seen[k]} and {w['wave']})")
            seen[k] = w["wave"]
            a = specs.get(k)
            if a is None:
                fails.append(f"unknown action {k}")
                continue
            if a.tier not in rank:
                fails.append(f"action outside configured tiers {k}")
                continue
            if a.kind != rq["kind"] or a.tier != rq["tier"] or list(a.members) != rq["members"]:
                fails.append(f"altered action {k}")
            r = res.get(k)
            if r is None:
                fails.append(f"missing result {k}")
                continue
            ch = r["charge"]
            if ch is None or not isfinite(ch) or ch < 0:
                fails.append(f"invalid charge {k}")
                continue
            per_account[rq["account"]] += ch
            per_purpose[rq["purpose"]] += ch
            if rq["extra"]:
                extra_charge += ch
            if rq["extra"] != (rq["purpose"] in ("probe_group", "probe_pair")):
                fails.append(f"probe charge flag mismatch {k}")
            o = obs.get(k)
            if o is not None and r["valid"] != (bool(o.probabilities) and not o.invalid):
                fails.append(f"observation validity mismatch {k}")
            if a.kind == "S0":
                if o is not None and r["valid"] and o.probabilities and not isclose(o.probabilities[1], r["q"], abs_tol=1e-12):
                    fails.append(f"observation mismatch {k}")
                s0_seen[k] = (w["wave"], r["q"] if r["valid"] else None)
                cid = a.members[0]
                point_calls.add((a.tier, cid))
                if claimed.get(cid) == a.tier:
                    fails.append(f"direct/group member conflict {cid} in wave {wave}")
                if cid in locked and rq["purpose"] != "verify":
                    fails.append(f"locked obligation member conflict {cid} in wave {wave}")
                settled.append((cid, a.tier, r["valid"]))
                if rq["purpose"] == "verify":
                    pair = (rq["reason"].removeprefix("obligation:"), cid)
                    obligation = required.get(pair)
                    if not obligation or wave <= obligation[0] or a.tier != obligation[1]:
                        fails.append(f"verification without prior matching obligation {k}")
            elif a.kind in ("S1", "S2"):
                for pf in paid_group_dependencies(a.bucket, paid_feats, bindings):
                    if pf not in full_wave or full_wave[pf] > w["wave"]:
                        fails.append(f"paid-view group {k} dispatched before full materialization of {pf}")
                fresh = tuple(
                    j for j, c in enumerate(a.members)
                    if rq["extra"] or (
                        c not in closed and (c, a.tier) not in failed
                        and not any(rank[t] >= rank[a.tier] for t in direct.get(c, ()))
                    )
                )
                if tuple(rq.get("fresh", ())) != fresh:
                    fails.append(f"fresh member mismatch {k}")
                gt = r.get("gate")
                if a.kind == "S1":
                    if o is not None and r["valid"] and o.probabilities and not isclose(o.probabilities[1], r["q"], abs_tol=1e-12):
                        fails.append(f"S1 observation mismatch {k}")
                    g_exp = existence(r["q"] if r["valid"] else None, fresh, gates_cfg["theta_open"])
                    if gt is None or gt.get("branch") != g_exp.branch or gt.get("verify") != list(g_exp.verify):
                        fails.append(f"S1 gate mismatch {k}")
                else:
                    rp = r.get("probs")
                    if o is not None and r["valid"] and o.probabilities and (
                        rp is None
                        or len(rp) != len(o.probabilities)
                        or any(not isclose(x, y, abs_tol=1e-12) for x, y in zip(o.probabilities, rp))
                    ):
                        fails.append(f"S2 observation mismatch {k}")
                    g_exp = witness_gate(tuple(rp) if (r["valid"] and rp) else None, fresh, gates_cfg["theta0"], gates_cfg["theta1"])
                    if (
                        gt is None
                        or gt.get("branch") != g_exp.branch
                        or gt.get("verify") != list(g_exp.verify)
                        or gt.get("witness") != g_exp.witness
                    ):
                        fails.append(f"S2 gate mismatch {k}")
                if rq["extra"]:
                    probe_members.update((a.tier, c) for c in a.members)
                    if any(c in locked for c in a.members):
                        fails.append(f"locked obligation member conflict in probe {k} in wave {wave}")
                if not rq["extra"]:
                    for j in fresh:
                        c = a.members[j]
                        if c in claimed or c in locked or (a.tier, c) in point_calls:
                            fails.append(f"group member conflict {c} in wave {wave}")
                        claimed[c] = a.tier
                        if j in g_exp.verify:
                            required[k, c] = (wave, a.tier, g_exp.branch)
                        elif not direct.get(c):
                            newly_closed.add(c)
            if rq["account"] == "tune" and (a.kind != "S0" or a.tier != ref["tier"]):
                fails.append(f"tuning charge on non-reference action {k}")
        for tier, cid in sorted(probe_members):
            if claimed.get(cid) == tier:
                fails.append(f"probe/group member conflict {cid} in wave {wave}")
        for ob in w.get("obligations_new", []):
            group = ob["commit"].removeprefix("commit:")
            for c in ob["members"]:
                pair = (group, c)
                if pair in declared:
                    fails.append(f"duplicate obligation {group}:{c}")
                declared[pair] = (wave, ob["branch"])
                if pair in required:
                    if c in locked:
                        fails.append(f"overlapping verification commitments for {c}")
                    locked[c] = (group, required[pair][1])
        closed.update(newly_closed)
        for cid, tier, valid in settled:
            if cid in locked:
                _, target = locked[cid]
                if tier == target or (valid and rank[tier] > rank[target]):
                    del locked[cid]
            if valid:
                direct[cid][tier] = wave
                closed.discard(cid)
            else:
                failed.add((cid, tier))
        for cid, (group, _) in list(locked.items()):
            if reports.get((group, cid), {}).get("wave") == wave:
                del locked[cid]
    cert = doc.get("certificate") or {}
    for d in cert.get("draws", []):  # post-freeze audit draws are charged to B_audit only
        per_account["audit"] += d["charge"]
        per_purpose["audit"] += d["charge"]
    checks["dispatched"] = len(seen)

    # 2. ledgers -------------------------------------------------------------------------------
    led = doc["ledger"]
    releases = [w["tune_release"]["amount"] for w in doc["waves"] if "tune_release" in w]
    if len(releases) > 1 or (releases and (
        not budgets.get("release_unused_tune") or not 0 < releases[0] <= _num(budgets["tune"])
    )):
        fails.append("invalid tune release")
    released = sum(releases)
    checks["tune_released"] = released
    for acc, v in led.items():
        delta = {"exec": released, "tune": -released}.get(acc, 0.0)
        if not isclose(_num(v["cap"]), _num(budgets[acc]) + delta, abs_tol=1e-9):
            fails.append(f"cap mismatch {acc}")
        if not isclose(v["settled"], per_account.get(acc, 0.0), rel_tol=1e-9, abs_tol=1e-9):
            fails.append(f"ledger mismatch {acc}: {v['settled']} vs {per_account.get(acc, 0.0)}")
        for st in ("inflight", "committed", "new"):
            if abs(v[st]) > 1e-9:
                fails.append(f"non-zero {st} at freeze in {acc}")
        cap = _num(v["cap"])
        if v["settled"] > cap + 1e-9:
            if not any(o[1] == acc for o in doc["overruns"]):
                fails.append(f"unreported overrun in {acc}")
            else:
                warns.append(f"reported overrun in {acc}: {v['settled'] - cap:.6g}")
    for p in budgets.get("pools", []):
        tot = sum(led[a]["settled"] for a in p["accounts"])
        if tot > _num(p["cap"]) + 1e-9 and not any(str(o[1]).startswith("pool:") for o in doc["overruns"]):
            fails.append(f"unreported pool overrun {p['name']}")
    for purpose, val in doc["by_purpose"].items():
        if purpose in per_purpose and not isclose(val, per_purpose[purpose], rel_tol=1e-9, abs_tol=1e-9):
            fails.append(f"purpose total mismatch {purpose}")
    checks["per_account"] = dict(per_account)

    # 3. probe cap ------------------------------------------------------------------------------
    alpha = cfg["mechanisms"].get("probe_alpha", 0.0)
    b_exec = _num(budgets["exec"])
    cap = alpha * b_exec
    checks["extra_charge"] = extra_charge
    if not isclose(extra_charge, doc["extra_used"], abs_tol=1e-9):
        fails.append("extra charge total mismatch")
    if extra_charge > cap + 1e-9:
        if alpha == 0:
            fails.append("probe charges with probe_alpha=0")
        else:
            warns.append(f"settled probe charges exceed cap by {extra_charge - cap:.6g} (prediction drift)")

    # 4. evidence provenance & probability reconstruction ---------------------------------------
    decisions = doc["decisions"]
    if set(decisions) != cands:
        fails.append("decisions do not cover the candidate domain exactly")
    n_bad_p = 0
    for cid, d in decisions.items():
        evidence = direct.get(cid, {})
        if evidence and (d["status"] != "judged" or d["best"] != max(evidence, key=rank.get)):
            fails.append(f"valid highest-priority S0 ignored for {cid}")
            continue
        if d["status"] not in ("judged", "unjudged", "closed"):
            fails.append(f"bad status {cid}")
        if d["status"] != "judged":
            continue
        deps = d["deps"]
        if not deps or any(k not in s0_seen for k in deps):
            fails.append(f"judged {cid} without dispatched S0 evidence")
            continue
        if any(specs[k].members[0] != cid or specs[k].kind != "S0" for k in deps):
            fails.append(f"foreign evidence for {cid}")
        best = d["best"]
        bk = [k for k in deps if specs[k].tier == best]
        if len(bk) != 1 or s0_seen[bk[0]][1] is None:
            fails.append(f"best-tier evidence missing for {cid}")
            continue
        q = s0_seen[bk[0]][1]
        if not isclose(q, d["q"], abs_tol=1e-12):
            fails.append(f"q mismatch for {cid}")
        cal = d["calib"]
        if best == ref["tier"]:
            p = float(q >= ref["threshold"]) if ref.get("tie_rule", "ge") == "ge" else float(q > ref["threshold"])
        else:
            _, a, b, da, db, ver = cal
            p0 = _sig(a * _logit(q) + b)
            p = p0 if ver == 0 else _sig((1 + da) * _logit(p0) + db)
        if not isclose(p, d["p"], abs_tol=1e-9):
            n_bad_p += 1
    if n_bad_p:
        fails.append(f"{n_bad_p} probabilities cannot be reconstructed from evidence")

    # 5. eligibility & admission ------------------------------------------------------------------
    elig = []
    for cid, d in decisions.items():
        if d["status"] == "judged":
            gval = A * d["p"] - F * (1 - d["p"])
            if gval >= 0:
                elig.append((-gval, cid))
    elig.sort()
    k = len(elig) if K == inf else int(min(K, len(elig)))
    expect = [c for _, c in elig[:k]] if K > 0 else []
    if list(doc["returned"]) != expect:
        fails.append("returned set differs from top-K re-admission")
    if K != inf and len(doc["returned"]) > K:
        fails.append("|R| > K")
    for c in doc["returned"]:
        if decisions[c]["status"] != "judged":
            fails.append(f"returned ineligible {c}")

    # 6. returned diffs replay ----------------------------------------------------------------------
    cur: set[str] = set()
    for w in doc["waves"]:
        cur |= set(w.get("returned_added", []))
        cur -= set(w.get("returned_removed", []))
    if doc["waves"] and any("returned_size" in w for w in doc["waves"]) and cur != set(doc["returned"]):
        fails.append("per-wave return diffs do not reproduce the frozen set")

    # 7. Gate-derived obligations, including members refused at commitment time.
    checks["required_verifications"] = len(required)
    for pair in sorted((declared.keys() | reports.keys()) - required.keys()):
        fails.append(f"unexpected obligation {pair}")
    for pair, (wave, tier, branch) in required.items():
        group, cid = pair
        report = reports.get(pair)
        immediate = report and report["wave"] == wave and report["reason"] in (
            "witness_unaffordable", "verification_unaffordable"
        )
        if not immediate and declared.get(pair) != (wave, branch):
            fails.append(f"missing or altered obligation {group}:{cid}")
        if report and report["wave"] < wave:
            fails.append(f"premature obligation report {group}:{cid}")
        # A concurrent direct judgment or an independently acquired stronger
        # judgment can discharge a residual without a second paid request.
        resolved = any(
            when >= wave and rank[t] >= rank[tier] for t, when in direct.get(cid, {}).items()
        )
        if not resolved and not report:
            fails.append(f"obligation {group}:{cid} neither verified nor reported")

    # 8. stop record --------------------------------------------------------------------------------
    if not doc.get("stop_reason"):
        fails.append("missing stop reason")
    checks["n_failures"] = len(fails)
    return AuditReport(not fails, fails, warns, checks)
