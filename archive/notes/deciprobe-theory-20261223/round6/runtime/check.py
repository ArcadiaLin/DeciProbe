"""Offline replay of the *evidence and ledger* in a round-six Run.

This code never constructs an optimizer, accesses a backend, or asks for an
unobserved outcome. Given the public menu and the trace, it checks admissibility,
receipts, recourse, conservation, calibration, freeze and audit. It does not
prove optimality, authenticate service receipts, or certify internal CPU timers.
An honestly recorded operational failure can pass this check and still have
Run.valid == False. For an unknown settlement the open liability must remain.
"""

from __future__ import annotations

import json
from bisect import bisect_right
from collections import Counter, defaultdict, deque
from dataclasses import asdict
from fractions import Fraction
from math import ceil, comb, floor, fsum, inf, isfinite, nextafter, sqrt
from random import Random

import numpy as np

from system.v2.calibration import map_fit
from system.v2.contract import ACCOUNTS
from system.v2.data import FREE_FEATURES, PAID_FEATURES, WORKLOAD_TASKS, paid_group_dependencies
from system.v2.utility import logit, platt, sigmoid

_NORMAL = {"STOP", "FLOOR_MET", "REFERENCE_FILLED", "PLANNING_TIME", "PLANNING_QUOTES"}
_PRECHECK = {
    "NEED_DIRECT_GUARANTEE",
    "NO_FUNDED_WITNESS",
    "POSITIVE_FLOOR_NEEDS_LAW",
    "INFEASIBLE_COUNT",
    "INFEASIBLE_COVERAGE_IN_MENU",
    "INFEASIBLE_UTILITY_CEILING",
    "NEED_AUDIT_FRAME",
    "NO_FUNDED_AUDIT_WITNESS",
    "NO_JOINT_WITNESS",
}
_ROLES = {"scan", "upgrade", "explore", "verify", "cover", "group", "anchor", "audit"}


def _require(condition, why):
    if not condition:
        raise ValueError(why)


def _ns(x):
    _require(isfinite(x) and x >= 0, "invalid physical bill")
    return ceil(Fraction(str(x)) * 10**9)


def _cap(x):
    return inf if x == inf else floor(Fraction(str(x)) * 10**9)


class _Accounts:
    """Consume the supplied event stream independently of the runtime ledger."""

    def __init__(self, job, events):
        b = job.q.budgets
        _require(
            len(b.units) == len(ACCOUNTS) and all(b.unit(a) == "gpu_s" for a in ACCOUNTS),
            "expected gpu_s",
        )
        _require(not b.release_unused_tune or isfinite(b.tune), "unbounded tune share")
        self.limits = {a: _cap(getattr(b, a)) for a in ACCOUNTS}
        self.pools = [(p.accounts, _cap(p.cap)) for p in b.pools]
        _require(all(len(set(m)) == len(m) for m, _ in self.pools), "duplicate pool member")
        self.events = deque(events)
        self.used = dict.fromkeys(ACCOUNTS, 0)
        self.purpose = Counter()
        self.transfer = b.release_unused_tune
        self.hold = 0
        self.active = None

    def room(self, a):
        amounts = [self.limits[a] - self.used[a]]
        for members, cap in self.pools:
            if a in members:
                amounts.append(cap - sum(self.used[i] for i in members))
        return min(amounts)

    def event(self, *record):
        got = self.events.popleft()
        _require(
            got == record and all(type(x) is type(y) for x, y in zip(got, record, strict=True)),
            f"ledger {record[0]}",
        )

    def release_tune(self):
        if self.events and self.events[0][0] == "release_tune":
            _require(self.transfer and not self.hold and not self.active, "tune release")
            freed = self.limits["tune"] - self.used["tune"]
            _require(type(freed) is int and freed >= 0, "unbounded tune transfer")
            self.event("release_tune", freed)
            self.limits["tune"] -= freed
            self.limits["exec"] += freed
            self.transfer = False

    def start(self, account, reserve, follow=0, draw=False):
        _require(
            not self.active and self.room(account) >= reserve + follow, "unfunded account or pool"
        )
        _require(
            self.hold >= reserve if draw else not self.hold, "unfunded or bypassed verification"
        )
        self.event("reserve", account, reserve, follow, self.hold)
        self.active = (account, reserve, follow, draw)

    def pay(self, phase, actual):
        account, reserve, follow, draw = self.active
        self.active = None
        self.used[account] += actual
        self.purpose[phase] += actual
        self.hold = self.hold - reserve if draw else follow
        self.event("settle", account, actual, self.hold)
        return actual <= reserve and self.room(account) >= self.hold

    def release(self):
        if self.hold:
            self.event("release", "exec", self.hold)
            self.hold = 0


def _outcome(q, size, tp, missed, *, lower=True):
    deficit, fp = int(min(q.K, tp + missed)) - tp, size - tp
    r = Fraction(str(q.r_tp))
    loss = Fraction(str(q.l_fn)) * deficit + Fraction(str(q.l_fp)) * fp

    def report(x):
        if x.denominator == 1:
            return int(x)
        y = float(x)
        diff = Fraction(str(y)) - x
        if lower and diff > 0:
            return nextafter(y, -inf)
        if not lower and diff < 0:
            return nextafter(y, inf)
        return y

    return report(r * tp - loss), report(-r * deficit - loss)


def _certificate(q, size, tp, fp, missed, remaining):
    # 'remaining' is the number of unobserved reference labels outside the set.
    low = _outcome(q, size, tp, missed + remaining)
    high = _outcome(q, size, size - fp, missed, lower=False)
    return {"utility": (low[0], high[0]), "paired": (low[1], high[1])}


def _meets(q, cert):
    return (q.utility_floor is None or cert["utility"][0] >= q.utility_floor) and (
        q.epsilon_ref is None or cert["paired"][0] >= -q.epsilon_ref
    )


def _upper(n, draws, hits, delta):
    # Test the reported integer boundary by inverting the conditional
    # hypergeometric CDF using the equivalent distribution of draw positions
    # among the M positives. Equality at the cutoff is admissible.
    if hits == draws or draws == n:
        return n - draws + hits
    lo, hi = hits, n - draws + hits
    while lo < hi:
        m = (lo + hi + 1) // 2
        tail = sum(
            comb(draws, j) * comb(n - draws, m - j) for j in range(max(0, m + draws - n), hits + 1)
        )
        if tail * delta.denominator >= comb(n, m) * delta.numerator:
            lo = m
        else:
            hi = m - 1
    return lo


def _branch(a, probs, gates):
    k = len(a.members)
    if a.kind == "S1":
        if probs is not None and probs[1] < gates["theta_open"]:
            return "closed", ()
        return "open", tuple(range(k))
    if probs is not None:
        j = max(range(k + 2), key=probs.__getitem__)
        if j == 0 and probs[0] > gates["theta0"]:
            return "close", ()
        if 1 <= j <= k and probs[0] + probs[j] >= gates["theta1"]:
            return "one", (j - 1,)
    return "expand", tuple(range(k))


def _reference_count(q, n):
    # Keep only certified positives. Test all counts independently of the
    # controller's binary search. Zero positives is the worst completion.
    if q.utility_floor is not None and q.utility_floor > 0:
        return None
    return next(k for k in range(n + 1) if _meets(q, _certificate(q, 0, 0, 0, 0, n - k)))


class _Witness:
    """Check an exhibited fallback, never search for or choose one."""

    def __init__(self, review):
        self.r = r = review
        self.data = r.stats["backup"]
        self.ref_count = _reference_count(r.q, r.n)
        self.level = r.rule.coverage
        self.guaranteed = r.job.guarantees.success
        self.rows, self.owner = {}, {}
        self.total = 0
        self.released = None
        self.change = None
        initial = self.data["initial"]
        _require(type(initial) is tuple, "missing initial completion")
        if r.result.status in _PRECHECK:
            _require(not initial, "preflight rejection with an active completion")
            return
        _require(self.ref_count is not None, "missing quality law")
        need = max(self.ref_count, r.rule.need(r.n))
        for j, keys in enumerate(initial):
            _require(type(keys) is tuple and 0 < len(keys) <= r.w, "invalid fallback packet")
            actions = tuple(r.actions[k] for k in keys)
            for a in actions:
                i = a.members[0]
                _require(
                    a.kind == "S0"
                    and a.tier in self.guaranteed
                    and (self.level != "reference" or a.tier == r.ref)
                    and i not in self.owner,
                    "insufficient or duplicate completion evidence",
                )
                self.owner[i] = (j, a.tier)
            bill = r._bill(actions)[1]
            self.rows[j] = actions, bill
            self.total += bill
        _require(len(self.owner) == need, "wrong initial coverage commitment")
        _require(
            sum(tier == r.ref for _, tier in self.owner.values()) >= self.ref_count,
            "insufficient reference commitment",
        )
        _require(self.total <= r.book.room("exec"), "unfunded initial completion")

    def project(self, phase, actions):
        # Credit only evidence assured by this action. A gate can close the
        # entire group, hence cannot guarantee even one reference judgment.
        _require(self.change is None, "completion changed during verification")
        if phase == "cover":
            _require(
                self.rows and actions == next(iter(self.rows.values()))[0],
                "wrong completion packet or order",
            )
        touched = defaultdict(set)
        for a in actions:
            for i in a.members:
                if i not in self.owner:
                    continue
                j, tier = self.owner[i]
                protected = self.level == "reference" or (self.ref_count and tier == self.r.ref)
                direct = a.kind == "S0"
                earns = a.tier in self.guaranteed and (
                    (direct and a.tier == self.r.ref)
                    if protected
                    else (direct or self.level == "logical")
                )
                _require(earns or tier != a.tier, "would consume a promised direct key")
                if earns:
                    touched[j].add(i)
        changed = {}
        suffix = self.total
        for j, done in touched.items():
            old, before = self.rows[j]
            keep = tuple(a for a in old if a.members[0] not in done)
            after = self.r._bill(keep)[1] if keep else 0
            changed[j] = keep, after
            suffix += after - before
        self.change = suffix, touched, changed
        return suffix

    def insure(self, wave, actions, invoice):
        r, phase = self.r, wave["phase"]
        if phase == "verify":
            # No new credit. Commit a group only once all confirmations settle.
            _require(
                self.change is not None and r.book.hold + self.change[0] <= r.book.room("exec"),
                "unfunded group settlement",
            )
            return
        suffix = self.total if phase == "materialize" else self.project(phase, actions)
        _require(
            type(wave["remaining_witness_ns"]) is int and wave["remaining_witness_ns"] == suffix,
            "stale fallback price",
        )
        account = wave["account"]
        book = r.book
        _require(
            suffix + (invoice if account == "exec" else 0) <= book.room("exec"),
            "execution account cannot fund the residual fallback",
        )
        for members, cap in book.pools:
            if "exec" in members and account in members:
                _require(
                    sum(book.used[i] for i in members) + invoice + suffix <= cap,
                    "shared pool cannot fund the residual fallback",
                )

    def complete(self, emitted):
        # An invalid guaranteed or missing settlement never reaches this point.
        self.total, touched, changed = self.change
        self.change = None
        for j, (actions, fee) in changed.items():
            for i in touched[j]:
                del self.owner[i]
            if actions:
                self.rows[j] = actions, fee
            else:
                del self.rows[j]
        r = self.r
        if not self.rows or r.q.has_floor or r.rule.goal == "cost" or r.q.K == 0:
            return
        # The runtime stops before release when K is filled with known hits.
        if r._coverage() < r.rule.need(r.n) or (r.q.K < inf and sum(r.known.values()) >= r.q.K):
            return
        self.released = emitted
        self.rows.clear()
        self.owner.clear()
        self.total = 0

    def freeze(self):
        _require(
            self.data["released_at"] == self.released and self.data["final_ns"] == self.total,
            "wrong fallback release or final reserve",
        )


class _Review:
    def __init__(self, job, bundle, cat, costs, result):
        self.job, self.q, self.cfg = job, job.q, job.controls
        self.rule, self.cat, self.costs = job.contract, cat, costs
        self.result, self.stats = result, result.stats
        self.book = _Accounts(job, result.events)
        self.w = self.cfg.widths[-1]
        self.ratio = job.guarantees.max_charge_ratio
        self.ref = job.q.reference.tier
        self.ids = tuple(c.candidate_id for c in bundle.candidates)
        self.n = len(self.ids)
        self.status = None
        self.applied = set()
        self.todo = deque()
        self.gates, self.history = [], defaultdict(Counter)
        self.pending, self.failed = {}, {}
        self.ev = defaultdict(dict)
        self.known, self.closed = {}, set()
        self.pairs, self.theta = defaultdict(dict), {}
        self.fits = []
        self.anchors = 0
        self.signal = []
        self.routed = False
        self.emitted = 0
        self.order = sorted(self.ids)
        Random(self.cfg.seed).shuffle(self.order)
        self.pilot = deque(self.order[: self.cfg.probe])
        self._menu(bundle)
        self._issuance()
        self.features = {c.candidate_id: dict(c.features) for c in bundle.candidates}
        self.samples = {}
        self.bucket = dict.fromkeys(self.ids, "all")
        self.bound = self.materialized = False
        self.winners = deque()
        self.wave_lower = None
        self.terminal = False
        offers = 0
        for record in result.routes:
            _require(record["phase"] in {"pilot", "route"}, "unknown route phase")
            _require(type(record["quotes"]) is int and record["quotes"] >= 0, "invalid offers")
            self._terminal_record(record)
            self._scores(record)
            offers += record["quotes"]
            if self.cfg.detail:
                _require(len(record["menu"]) == record["quotes"], "incomplete menu")
            if record["winner"] and not record.get("truncated"):
                _require(record["quotes"] > 0, "missing offer")
                self.winners.append(record)
        _require(offers <= self.stats["quotes"], "unpriced offers")

    def _scores(self, record):
        """Validate reported arithmetic without fitting a law or generating any offers."""
        price = record["lambda"]
        exploratory = record["phase"] == "pilot"
        cost_mode = self.rule.goal == "cost" and not exploratory

        def numeric(x):
            return not isinstance(x, bool) and isfinite(x)

        def valid(o):
            f = o["facts"]
            c, v, score = o["expected_s"], o["value"], o["objective_value"]
            _require(
                type(o["capacity"]) is int
                and 0 < o["capacity"] <= self.n
                and numeric(c)
                and c > 0
                and numeric(v)
                and numeric(o["per_second"])
                and v / c == o["per_second"]
                and numeric(score)
                and numeric(o["net"])
                and type(o["reserve_ns"]) is int
                and o["reserve_ns"] > 0
                and type(o["remaining_witness_ns"]) is int
                and o["remaining_witness_ns"] >= 0
                and o["reserve_ns"] + o["remaining_witness_ns"] <= record["exec_room_ns"],
                "invalid offer capacity, cost or rate",
            )
            if "pi" in f:
                _require(numeric(f["pi"]) and 0 <= f["pi"] <= 1, "invalid selection rate")
            for key in ("floor", "ranked"):
                if key in f:
                    bound = f[key]
                    _require(
                        numeric(bound["lower"])
                        and numeric(bound["upper"])
                        and bound["lower"] == v <= bound["upper"]
                        and bound["max_work"] == self.cfg.rank_work,
                        "invalid payoff interval",
                    )
            joint = f.get("law") == "length_margins"
            _require(o["joint_lower"] is joint, "unexpected joint pricing")
            if not joint:
                _require(o["net"] == v - price * c, "inconsistent net gain")
            if "law" in f:
                lo, hi = f["payoff"]
                low_cost, high_cost = f["separate_cost"]
                tol = 1e-12 * max(1, abs(lo), abs(hi), abs(price * c))
                _require(
                    lo == v
                    and numeric(hi)
                    and lo <= hi + tol
                    and numeric(low_cost)
                    and 0 < low_cost <= high_cost == c
                    and lo - price * c - tol <= o["net"] <= hi - price * low_cost + tol,
                    "invalid gate quote interval",
                )
            relative = "nominal_release_s" in f
            objective = "priced_completion" if relative else "priced_gain"
            expected = o["net"]
            if relative:
                released = f["nominal_release_s"]
                _require(not exploratory and numeric(released), "invalid witness credit")
                expected = expected + price * released if joint else v + price * (released - c)
            if cost_mode:
                _require(relative and type(o["reserve_change_ns"]) is int, "missing charge release")
                objective, expected = "completion_savings", f["nominal_release_s"] - c
            else:
                _require(o["reserve_change_ns"] is None, "unexpected reserve change")
            _require(o["objective"] == objective and score == expected, "offer objective mismatch")
            if cost_mode:
                return score > 0
            return exploratory or (
                (v > 0 or (relative and score > 0)) and (self.cfg.price is None or score > 0)
            )

        winner, second = record["winner"], record["runner_up"]
        if winner:
            _require(valid(winner), "invalid reported winner")
        if second:
            _require(
                winner
                and valid(second)
                and winner["name"] != second["name"]
                and winner["objective_value"] >= second["objective_value"]
                and record["quotes"] >= 2,
                "invalid runner up",
            )
        if self.cfg.detail:
            eligible = [o for o in record["menu"] if valid(o)]
            best = min(
                eligible,
                key=lambda o: (-o["objective_value"], -o["value"], o["expected_s"], o["name"]),
                default=None,
            )
            _require(winner == best, "inconsistent winner in supplied menu")
            remaining = [o for o in eligible if o is not best]
            other = max(
                remaining,
                key=lambda o: (o["objective_value"], o["value"], -o["expected_s"]),
                default=None,
            )
            _require(other == second, "inconsistent runner up in supplied menu")

    def _terminal_record(self, record):
        """T135. Audit a reported lower bound even if its offer was declined."""
        low, room = record["wave_lower_ns"], record["exec_room_ns"]
        _require(isfinite(record["lambda"]) and record["lambda"] >= 0, "invalid shadow price")
        if self.cfg.price is not None:
            _require(record["lambda"] == self.cfg.price, "exogenous price mismatch")
        _require(
            (type(room) is int or room == inf) and room >= 0 and type(record["terminal"]) is bool,
            "invalid terminal decision",
        )
        if low is not None and self.wave_lower is None:
            unique = {}
            for a in self.actions.values():
                key = (a.tier, a.kind, a.tokens, a.cost if self.costs.mode == "static" else None)
                unique[key] = a
            self.wave_lower = min(
                (w * _ns(self._price(a, w)) for w in range(1, self.w + 1) for a in unique.values()),
                default=0,
            )
        _require(low == self.wave_lower, "incorrect last-wave lower bound")
        if record["terminal"]:
            _require(
                low is not None
                and room < 2 * low
                and record["lambda"] == (self.cfg.price or 0)
                and record["quotes"]
                and record["phase"] == "route"
                and self._last_enabled(),
                "unsupported terminal route",
            )

    def _last_enabled(self):
        return (
            self.cfg.terminal
            and self.job.guarantees.scope == "tariff-replay"
            and self.rule.goal == "utility"
        )

    def _menu(self, bundle):
        s, cat = self.stats, self.cat
        _require(not bundle.observations and not bundle.calibration, "non-public menu")
        _require(s["query"] == asdict(self.job) and s["scope"] == dict(bundle.provenance), "scope")
        _require(s["catalog"] == cat.version and s["pricing"] == self.costs.version, "versions")
        _require(cat.version == cat.digest(), "catalog content mismatch")
        _require(
            s["source"].get("surface_version", self.costs.version) == self.costs.version,
            "backend tariff",
        )
        _require(cat.reference == asdict(self.q.reference), "reference protocol")
        pv = dict(bundle.provenance)
        _require(len(pv) == len(bundle.provenance), "ambiguous provenance")
        if self.cfg.completion_only:
            _require(
                not self.result.routes
                and not s["access"]
                and not s["quotes"]
                and all(w["phase"] in ("cover", "audit") for w in self.result.waves),
                "unplanned exploration on a completion-only route",
            )
        else:
            _require(not cat.notes.get("cold_start"), "missing statistical law")
        _require(pv.get("split") in (None, "cal", "synthetic"), "invalid split")
        for key, value in (
            ("task", cat.task),
            ("catalog", cat.version),
            ("protocol", self.q.reference.protocol),
            ("op", self.q.op),
            ("surface", self.costs.version),
        ):
            _require(pv.get(key, value) == value, "mismatched physical menu")
        if pv.get("split") == "cal":
            _require(
                cat.task in WORKLOAD_TASKS
                and WORKLOAD_TASKS[cat.task]["op"] == self.q.op
                and pv["catalog"] == cat.version
                and pv["surface"] == self.costs.version
                and pv["projection"]
                and pv["models"],
                "unbound cal domain",
            )
            cat.validate_sources(
                task=cat.task,
                snapshot_version=pv["snapshot"],
                models=json.loads(pv["models"]),
                require_sources=True,
            )
            _require(
                s["source"].get("snapshot", pv["snapshot"]) == pv["snapshot"], "wrong snapshot"
            )
            _require(
                pv.get("pricing") != "surface_w32" or self.costs.mode == "surface",
                "tariff mismatch",
            )
        else:
            cat.validate_sources()
        _require(
            len(set(self.ids)) == s["n"] == self.n and all(type(i) is str and i for i in self.ids),
            "candidate domain",
        )
        paid = set(PAID_FEATURES) | {f for f, price in bundle.feature_costs if price > 0}
        bindings = {k: v["feature"] for k, v in cat.bucket_specs.items()}
        for key, feature in json.loads(pv.get("bucket_features", "{}")).items():
            _require(bindings.setdefault(key, feature) == feature, "inconsistent feature binding")
        for c in bundle.candidates:
            _require(
                not c.text
                and c.prior is None
                and len(dict(c.features)) == len(c.features)
                and all(
                    k in FREE_FEATURES and k not in paid and isfinite(v) for k, v in c.features
                ),
                "private feature",
            )
        self.rank = {t: i for i, t in enumerate(sorted(cat.tiers, key=lambda t: t == self.ref))}
        tiers = set(self.cfg.tiers or cat.tiers)
        self.tiers = tuple(t for t in self.rank if t in tiers)
        branches = (self.cfg.route_tiers, *(ts for _, ts in self.cfg.reactions))
        _require(
            (tiers | set(self.job.guarantees.success)) <= self.rank.keys()
            and all(set(ts) <= tiers for ts in branches)
            and (not self.cfg.probe_tier or self.cfg.probe_tier in tiers),
            "unregistered tier",
        )
        self.actions, self.direct = {}, {}
        domain = set(self.ids)
        seen = set()
        _require(len({a.key for a in bundle.actions}) == len(bundle.actions), "duplicate action")
        for a in bundle.actions:
            if pv.get("split") == "cal":
                _require(
                    a.fingerprint and a.rate_source.startswith("surface_w32:"),
                    "unbound cal request",
                )
            _require(
                a.tier in self.rank
                and a.key
                and self.costs.batch_key(a) == a.tier
                and a.members
                and set(a.members) <= domain
                and len(set(a.members)) == len(a.members)
                and not paid_group_dependencies(a.bucket, paid, bindings),
                "action identity",
            )
            if a.kind == "S0":
                pair = (a.tier, a.members[0])
                _require(len(a.members) == 1 and pair not in seen, "ambiguous S0")
                seen.add(pair)
            elif a.kind in ("S1", "S2"):
                _require(2 <= len(a.members) <= a.k, "invalid group")
                if a.kind not in self.cfg.groups:
                    continue
            else:
                continue
            if a.tier not in tiers:
                continue
            _require(type(a.tokens) is int, "invalid token length")
            if not self.costs.dispatchable(a):
                continue
            if a.tier != self.ref and a.tier not in cat.platt:
                continue
            if a.kind == "S0":
                self.direct[a.tier, a.members[0]] = a
            self.actions[a.key] = a

    def _issuance(self):
        """Independently enumerate all sample sizes and reprice each possible tail."""
        status, hold = "OPTIONAL", 0
        rule = self.rule
        if rule.require_audit:
            refs = [self.direct.get((self.ref, i)) for i in self.ids]
            if refs and (self.ref not in self.job.guarantees.success or not all(refs)):
                status, hold = "NEED_AUDIT_FRAME", None
            else:
                k = min(rule.audit_n, self.n)
                if rule.coverage == "reference":
                    k = min(k, max(0, self.n - rule.need(self.n)))
                costs = [0]
                for width in range(1, min(self.w, k) + 1):
                    costs.append(width * max(_ns(self.ratio * self._price(a, width)) for a in refs))
                for count in range(1, k + 1):
                    blocks, tail = divmod(count, self.w)
                    hold = max(hold, (costs[self.w] * blocks if blocks else 0) + costs[tail])
                if hold > self.book.room("audit"):
                    status = "NO_FUNDED_AUDIT_WITNESS"
                else:
                    status = "GUARDED"
                    guards = [
                        (tuple(i for i in members if i != "audit"), cap - hold)
                        for members, cap in self.book.pools
                        if "audit" in members and len(members) > 1
                    ]
                    self.book.pools.extend(guards)
        _require(
            self.stats["issuance"] == {"status": status, "reserve_ns": hold},
            "issuance guard differs from audit frame",
        )
        self.issue_status = status
        self.issue_hold = hold
        if status not in {"OPTIONAL", "GUARDED"}:
            _require(self.result.status in _PRECHECK, "unfunded mandatory issuance")

    def _bins(self, spec):
        if spec is None:
            return dict.fromkeys(self.ids, "all")
        if spec["feature"] == "bge_m3_cos":
            access = self.stats["access"]
            _require(self.materialized and "paid_buckets" in access, "need paid bucket ids")
            bins = access["paid_buckets"]
            legal = {f"b{k}" for k in range(len(spec["edges"]) + 1)}
            if spec["zero"]:
                legal.add("zero")
            _require(
                bins.keys() == set(self.ids) and set(bins.values()) <= legal,
                "invalid paid bucket assignments",
            )
            return bins
        bins = {}
        for i in self.ids:
            x = self.features[i].get(spec["feature"])
            bins[i] = (
                "missing"
                if x is None
                else "zero"
                if spec["zero"] and x <= 0
                else f"b{bisect_right(spec['edges'], x)}"
            )
        return bins

    def _loo(self, bins, w):
        by = defaultdict(list)
        for i, score in self.samples.items():
            by[bins[i]].append(score)
        errors = []
        for scores in by.values():
            total, n = fsum(scores), len(scores) - 1
            for score in scores:
                prior = self.cat.selectivity_prior
                predicted = prior if w + n == 0 else (w * prior + (total - score)) / (w + n)
                errors.append((score - min(1.0, max(0.0, predicted))) ** 2)
        return fsum(errors)

    def _bind(self):
        # The planner selects access once, after its paid pilot. Deferred binding
        # prevents feature-derived evidence from being used before the charge.
        if self.bound:
            return
        access = self.stats["access"]
        cfg, cat = self.cfg, self.cat
        _require(access and access["requested"] == cfg.access, "wrong access request")
        available = {f for row in self.features.values() for f in row}
        permitted = {
            "auto": available & {"bm25", "keyword_overlap"},
            "single": set(),
            "paid": {"bge_m3_cos"} if self.materialized else set(),
        }.get(cfg.access, {cfg.access} & available)
        specs = {k: s for k, s in cat.bucket_specs.items() if s["feature"] in permitted}
        if cfg.access in {"single", "auto"} or not specs:
            specs["single"] = None
        if self.materialized:
            _require("single" not in specs, "unused paid feature")
        else:
            _require("paid_buckets" not in access, "unpaid feature-derived ids")
        losses = access["loo_sse"]
        w = cfg.prior_weight if cfg.prior_weight is not None else cat.selectivity_n
        _require(access["prior_weight"] == w and losses.keys() == specs.keys(), "access menu")
        self.scheme = access["chosen"]
        for name, spec in specs.items():
            if self.materialized and name != self.scheme:
                # Only the selected view's membership is recorded.
                _require(0 <= losses[name] <= len(self.samples), "invalid private loss")
                continue
            bins = self._bins(spec)
            _require(losses[name] == self._loo(bins, w), "access loss")
            if name == self.scheme:
                self.bucket = bins
        chosen = min(losses, key=lambda name: (losses[name], name != "single", name))
        _require(chosen == self.scheme, "access choice")
        spec = specs[chosen]
        self._directions(spec and spec["feature"], access["directions"])
        self._reaction()
        self.bound = True

    def _directions(self, feature, directions):
        self.buckets = defaultdict(list)
        self.queues = {}
        for i in self.order:
            self.buckets[self.bucket[i]].append(i)
        _require(directions.keys() == self.buckets.keys(), "incomplete partition")
        for name, ids in self.buckets.items():
            row = directions[name]
            paid = [
                i
                for i in ids
                if i in self.samples and (self.materialized or feature in self.features[i])
            ]
            n, rho, sign = len(paid), row["rho"], row["sign"]
            _require(
                row["n"] == n
                and -1 <= rho <= 1
                and sign == (-1 if rho * sqrt(max(0, n - 1)) < -1.2816 else 1),
                "scan direction or unobserved pilot",
            )
            if n < 3 or len({self.samples[i] for i in paid}) < 2:
                _require(rho == 0, "insufficient direction evidence")
            if self.materialized:
                continue

            def value(i):
                return self.features[i].get(feature, 0.0)

            if (
                n >= 3
                and len({self.samples[i] for i in paid}) >= 2
                and len({value(i) for i in paid}) >= 2
            ):
                # V2 uses stable ordinal ranks, including on ties.
                x = {i: j for j, i in enumerate(sorted(paid, key=value))}
                y = sorted(paid, key=self.samples.get)
                expected = 1 - 6 * sum((x[i] - j) ** 2 for j, i in enumerate(y)) / (n * (n * n - 1))
                _require(abs(rho - expected) < 1e-12, "wrong rank correlation")
            else:
                _require(rho == 0, "constant direction evidence")
            ids.sort(key=lambda i: -sign * value(i))

    def _scan(self, actions):
        if self.materialized:
            return  # Private scores are intentionally absent.
        bucket = self.bucket[actions[0].members[0]]
        tier = actions[0].tier
        if (bucket, tier) not in self.queues:
            self.queues[bucket, tier] = deque(self.buckets[bucket])
        queue = self.queues[bucket, tier]
        for action in actions:
            while queue:
                i = queue.popleft()
                item = self.direct.get((tier, i))
                if (
                    i not in self.ev
                    and i not in self.closed
                    and item
                    and item.key not in self.applied
                ):
                    _require(action.key == item.key, "scan bypassed visible order")
                    break
            else:
                raise ValueError("no remaining scan prefix")

    def _best(self, i):
        return max(self.ev.get(i, ()), key=self.rank.get, default=None)

    def _direct(self, phase, actions, rows):
        touched = set()
        for a, row in zip(actions, rows, strict=True):
            if a.key in self.failed:
                if phase == "explore":
                    self.signal.append(-1)
                continue
            i, t, p = a.members[0], a.tier, row["probabilities"][1]
            if phase == "verify":
                del self.pending[a.key]
            self.ev[i][t] = p
            self.closed.discard(i)
            if t == self.ref:
                self.known[i] = self.q.reference.decide(p)
            if phase == "explore":
                self.samples[i] = self.known[i] if t == self.ref else platt(p, *self.cat.platt[t])
                self.signal.append(int(self.samples[i] >= 0.5))
            if self.cfg.local_map and i in self.known and self.bucket:
                for lo, raw in self.ev[i].items():
                    if lo != self.ref and lo in self.cat.map_prior:
                        key = self.bucket[i], lo
                        if i in self.pairs[key]:
                            continue  # Later cover calls cannot relabel a paid anchor.
                        z = logit(platt(raw, *self.cat.platt[lo]))
                        self.pairs[key][i] = (z, self.known[i], phase == "anchor")
                        touched.add(key)
        if phase == "anchor":
            self.anchors += len(actions)
        # Independently reconstruct each training set. Share only the numerical
        # V2 MAP estimator, never the optimizer's fitted state or feedback code.
        threshold = logit(self.q.F / (self.q.A + self.q.F))
        for key in sorted(touched):
            data = self.pairs[key]
            x = [z for z, _, is_anchor in data.values() if not is_anchor]
            enough = len(x) >= self.cfg.reuse_min_pairs and min(x) < threshold <= max(x)
            used = [(z, y) for _, (z, y, is_anchor) in sorted(data.items()) if enough or is_anchor]
            if not used:
                continue
            bucket, lo = key
            xs, ys = zip(*used)
            fit = map_fit(np.asarray(xs), np.asarray(ys), *self.cat.map_prior[lo])
            self.theta[key] = fit.theta
            self.fits.append(
                {
                    "bucket": bucket,
                    "tier": lo,
                    "n": len(used),
                    "exec": len(x) if enough else 0,
                    "theta": fit.theta,
                    "interior": fit.interior,
                }
            )

    def _price(self, a, width):
        if self.costs.mode == "static":
            price = a.cost
        else:
            price = self.costs.surface.call_cost(a.tier, a.kind, a.tokens, wave_size=width)
        _require(isfinite(price) and price > 0, "unpriced action")
        return float(price)

    def _bill(self, actions):
        widths = Counter(a.tier for a in actions)
        prices = tuple(self._price(a, widths[a.tier]) for a in actions)
        return prices, sum(_ns(self.ratio * p) for p in prices)

    def _follow(self, actions):
        members = [i for a in actions for i in a.members]
        _require(
            len({(a.kind, a.tier, a.k, len(a.members)) for a in actions}) == 1
            and len(set(members)) == len(members)
            and not self.closed.intersection(members)
            and not any(i in self.ev for i in members),
            "group freshness",
        )
        fee = 0
        for a in actions:
            direct = tuple(self.direct[a.tier, i] for i in a.members)
            _require(all(x.key not in self.applied for x in direct), "missing verification")
            full = sum(self._bill(direct[i : i + self.w])[1] for i in range(0, len(direct), self.w))
            worst = (
                max(_ns(self.ratio * self._price(x, 1)) for x in direct) if a.kind == "S2" else 0
            )
            fee += max(full, worst)
        return fee

    def _gates(self, wave, actions, rows):
        branches = []
        for a, r in zip(actions, rows, strict=True):
            branch, verify = _branch(
                a, None if a.key in self.failed else r["probabilities"], self.cat.gates
            )
            branches.append(branch)
            if self.cfg.gate_weight is not None and a.tier == self.ref:
                self.gates.append((a, branch, verify, a.key in self.failed))
            for j, i in enumerate(a.members):
                if j in verify:
                    key = self.direct[a.tier, i].key
                    self.todo.append(key)
                    self.pending[key] = a.key
                else:
                    self.closed.add(i)
        _require(
            wave["branch"] == (branches[0] if len(actions) == 1 else tuple(branches))
            and wave["verify"] == tuple(self.todo),
            "gate verdict or confirmation order",
        )

    def _stratum(self, a):
        return self.bucket[a.members[0]], a.kind, a.tier, a.k, len(a.members)

    def _history(self):
        if self.cfg.gate_weight is None:
            _require("history" not in self.stats, "undeclared gate history")
            return
        strata = []
        for (bucket, kind, tier, k, length), counts in sorted(self.history.items()):
            events = [
                {"branch": b, "position": j, "hits": h, "invalid_gate": f, "count": n}
                for (b, j, h, f), n in sorted(counts.items())
            ]
            strata.append(
                {
                    "bucket": bucket,
                    "kind": kind,
                    "tier": tier,
                    "k": k,
                    "length": length,
                    "n": counts.total(),
                    "events": events,
                }
            )
        expected = {
            "n": sum(row["n"] for row in strata),
            "kappa": float(self.cfg.gate_weight),
            "strata": strata,
        }
        _require(self.stats["history"] == expected, "gate summary includes unpaid events")

    def _reaction(self):
        access = self.stats["access"]
        signal = tuple(self.signal)
        law = dict(self.cfg.reactions)
        allowed = law.get(signal, self.cfg.route_tiers)
        tiers = tuple(t for t in self.tiers if not allowed or t in allowed)
        _require(
            access["signal"] == signal
            and access["tiers"] == tiers
            and access["off_support"] == bool(law and signal not in law),
            "mismatched paid signal or reaction",
        )
        return tiers

    def _route(self, phase, actions, prices, reserve, follow):
        """Check the dispatched offer against the repriced historical fallback."""
        record = self.winners.popleft()
        _require(record["phase"] == ("pilot" if phase == "explore" else "route"), "route order")
        room = self.book.room("exec")
        _require(room == record["exec_room_ns"], "incorrect executable balance")
        enabled = (
            self._last_enabled()
            and phase != "explore"
            and room != inf
            and not self.book.transfer
            and not self.backup.rows
            and (self.anchors >= self.cfg.anchors or self.book.room("tune") <= 0)
        )
        if enabled:
            _require(record["wave_lower_ns"] is not None, "missing terminal lower bound")
        self.terminal = enabled and room < 2 * self.wave_lower
        _require(record["terminal"] == self.terminal, "wrong terminal switch")
        win = record["winner"]
        facts = win["facts"]
        if self.terminal and self.q.has_floor:
            floor = facts.get("floor", {})
            _require(
                phase in {"scan", "upgrade"}
                and floor.get("scope") == "freeze_after_wave"
                and floor.get("lower") == win["value"]
                and isfinite(floor["upper"])
                and floor["lower"] <= floor["upper"]
                and floor["max_work"] == self.cfg.rank_work,
                "missing terminal quality valuation",
            )
        elif self.q.has_floor:
            _require(facts.get("valuation") == "before_quality_filter", "unmarked ranking proxy")
        else:
            _require("floor" not in facts and "valuation" not in facts, "unexpected floor")
        unit = "scan" if phase == "group" else phase
        name = win["name"].split("/", 1)[0]
        first = actions[0]
        if self.bucket or phase == "explore":
            bucket = "all" if phase == "explore" else self.bucket[first.members[0]]
            _require(name == f"{unit}:{bucket}", "route bucket")
        size = sum(len(a.members) for a in actions)
        _require(
            name.startswith(unit + ":")
            and win["name"] == f"{name}/{first.kind}/{first.tier}/{size}/{first.key}",
            "dispatched offer",
        )
        _require(
            win["reserve_ns"] == reserve + follow
            and win["remaining_witness_ns"] == self.backup.change[0],
            "offer would break the promised completion",
        )
        if phase == "group":
            facts = win["facts"]
            prior = self.history.get(self._stratum(first), Counter()).total()
            observed = facts.get("history", {}).get("n", facts.get("history_n", 0))
            _require(observed == prior, "gate history before settlement")
            _require(
                facts["follow_ns"] == follow
                and facts["separate_cost"][1] == win["expected_s"]
                and facts["payoff"][0] == win["value"],
                "route recourse",
            )
        else:
            _require(win["expected_s"] == fsum(prices), "route price")
        price, cost, gain = record["lambda"], win["expected_s"], win["value"]
        _require(
            isfinite(cost)
            and cost > 0
            and isfinite(price)
            and isfinite(gain)
            and gain / cost == win["per_second"],
            "route units",
        )
        _require(type(win["joint_lower"]) is bool and isfinite(win["net"]), "invalid net price")
        joint = phase == "group" and win["facts"].get("law") == "length_margins"
        _require(win["joint_lower"] == joint, "unexpected joint lower bound")
        if not joint:
            _require(gain - price * cost == win["net"], "route net")
        else:
            top = win["facts"]["payoff"][1] - price * win["facts"]["separate_cost"][0]
            bottom = gain - price * cost
            tol = 1e-12 * max(1, abs(top), abs(bottom), abs(gain), abs(price * cost))
            _require(
                first.tier == self.ref and bottom - tol <= win["net"] <= top + tol,
                "joint net outside separate bounds",
            )
        savings = self.rule.goal == "cost" and phase != "explore"
        relative = bool(self.backup.total and phase != "explore")
        if savings or relative:
            terms = []
            for j, (keep, _) in self.backup.change[2].items():
                terms.extend(self._bill(self.backup.rows[j][0])[0])
                terms.extend(-x for x in self._bill(keep)[0])
            released = fsum(terms)
            saving = released - cost
            _require(
                win["facts"]["nominal_release_s"] == released,
                "wrong nominal release",
            )
        else:
            _require("nominal_release_s" not in facts, "unexpected release")
        if savings:
            _require(
                win["reserve_change_ns"]
                == self.backup.total - self.backup.change[0] - reserve - follow,
                "mixed nominal and reserved fees",
            )
            _require(
                win["objective"] == "completion_savings"
                and win["objective_value"] == saving
                and saving > 0,
                "wrong fallback savings",
            )
        else:
            score = win["net"]
            if relative:
                score = score + price * released if joint else gain + price * saving
            _require(
                win["objective"] == ("priced_completion" if relative else "priced_gain")
                and win["objective_value"] == score
                and win["reserve_change_ns"] is None
                and (
                    phase == "explore"
                    or (
                        (gain > 0 or (relative and score > 0))
                        and (self.cfg.price is None or score > 0)
                    )
                ),
                "wrong priced gain",
            )
        if self.cfg.detail:
            _require(win in record["menu"], "chosen offer absent from route")

    def _legal(self, phase, actions):
        if phase == "explore":
            _require(not self.routed, "exploration after routing")
        else:
            self.routed = True
            if self.stats["access"] or phase in {"scan", "upgrade", "group", "anchor"}:
                self._bind()
        if phase in {"scan", "upgrade", "group"}:
            _require(actions[0].tier in self._reaction(), "tier outside paid reaction")
        if phase == "scan":
            self._scan(actions)
        if phase == "group":
            _require(
                self.rule.coverage in {"best", "logical"}
                and all(a.kind in self.cfg.groups for a in actions)
                and (
                    not (self.q.has_floor or self.rule.need(self.n))
                    or actions[0].tier in self.job.guarantees.success
                ),
                "gate forbidden",
            )
            for a in actions:
                parts = a.bucket.split("::")
                _require((parts[1] if len(parts) > 1 else "single") == self.scheme, "foreign group")
        else:
            _require(all(a.kind == "S0" for a in actions), "wrong primitive")
        if phase == "verify":
            _require(
                tuple(self.todo.popleft() for _ in actions) == tuple(a.key for a in actions),
                "verification order",
            )
        else:
            _require(not self.todo and not self.pending, "bypassed verification")
        if phase in {"scan", "upgrade", "group", "explore"}:
            _require(len({a.tier for a in actions}) == 1, "mixed scan tiers")
            if self.bucket and phase != "explore":
                _require(
                    len({self.bucket[i] for a in actions for i in a.members}) == 1,
                    "mixed action buckets",
                )
        for a in actions:
            i = a.members[0]
            best = self._best(i)
            if phase in {"scan", "explore"}:
                _require(best is None and i not in self.closed, "not a new item")
            if phase == "explore":
                _require(
                    self.pilot.popleft() == i and self.cfg.probe_tier in (None, a.tier),
                    "exploration prefix",
                )
            elif phase == "upgrade":
                _require(
                    self.cfg.upgrades and best is not None and self.rank[a.tier] > self.rank[best],
                    "invalid upgrade",
                )
            elif phase == "anchor":
                _require(
                    self.cfg.local_map
                    and self.anchors + len(actions) <= self.cfg.anchors
                    and a.tier == self.ref
                    and best != self.ref
                    and best in self.cat.map_prior,
                    "unpaired or excess anchor",
                )
            elif phase == "audit":
                _require(a.tier == self.ref and i not in self.known, "non-reference audit")

    def _receipts(self, phase, wave, actions, prices):
        rows = wave["receipts"]
        _require(tuple(r["key"] for r in rows) == wave["keys"], "receipt identity")
        paid = tuple(_ns(r["card_seconds"]) for r in rows)
        _require(
            type(wave["charged_ns"]) is int and wave["charged_ns"] == sum(paid), "charged amount"
        )
        source = self.stats["source"]
        if source.get("backend") in ("CalBackend", "SyntheticEndpoint"):
            ratio = float(source.get("charge_ratio", 1.0))
            _require(
                all(r["card_seconds"] == ratio * p for r, p in zip(rows, prices, strict=True)),
                "inconsistent deterministic settlement",
            )
        ok = self.book.pay(phase, sum(paid))
        if not ok or any(c > _ns(p * self.ratio) for p, c in zip(prices, paid, strict=True)):
            self.status = "PRICE_BREACH"
            return
        if self.job.guarantees.scope == "tariff-replay" and tuple(map(_ns, prices)) != paid:
            self.status = "TARIFF_MISMATCH"
            return
        for a, row in zip(actions, rows, strict=True):
            if row["invalid"] or row["overflow"]:
                self.failed[a.key] = row["error"] or ("overflow" if row["overflow"] else "invalid")
                if a.kind == "S0" and a.tier in self.job.guarantees.success:
                    self.status = "SUCCESS_BREACH"
                    return
                if (row["error"] or "").startswith("SUPPORT_FAILURE"):
                    self.status = "SUPPORT_FAILURE"
                    return
            else:
                probs = row["probabilities"]
                try:
                    valid = (
                        len(probs) == (len(a.members) + 2 if a.kind == "S2" else 2)
                        and all(0 <= x <= 1 for x in probs)
                        and abs(fsum(probs) - 1) <= 1e-6
                    )
                except (TypeError, ValueError):
                    valid = False
                if not valid:
                    self.status = "INVALID_RECEIPT"
                    return
        return rows

    def wave(self, wave, *, audit=False):
        _require(not self.status, "dispatch after terminal fault")
        _require(not self.terminal or audit, "another paid wave after a terminal dispatch")
        self.emitted += 1
        phase, account = wave["phase"], wave["account"]
        if not audit:
            self.book.release_tune()
        if phase == "materialize":
            _require(
                not audit
                and self.cfg.access == "paid"
                and account == "part"
                and wave is self.result.waves[0]
                and wave["id"]
                and any(s["feature"] == "bge_m3_cos" for s in self.cat.bucket_specs.values())
                and not {"receipts", "values", "keys", "scores", "paid_buckets"}.intersection(wave),
                "materialization",
            )
            amount = wave["charged_ns"]
            _require(type(amount) is int and amount > 0, "view bill")
            self.backup.insure(wave, (), amount)
            self.book.start(account, amount)
            self.book.pay(phase, amount)
            if self.result.status == "MATERIALIZATION_FAILED":
                self.status = self.result.status
                _require(
                    not self.stats["access"] and not self.result.routes, "view used after failure"
                )
            else:
                self.materialized = True
            return
        _require(phase in _ROLES and (phase == "audit") == audit, "freeze boundary")
        expected = {"anchor": "tune", "audit": "audit"}.get(phase, "exec")
        _require(
            account == expected and wave["draw"] is (phase == "verify"), "wrong account or hold"
        )
        keys = wave["keys"]
        _require(
            0 < len(keys) <= self.w
            and len(set(keys)) == len(keys)
            and self.applied.isdisjoint(keys)
            and (phase == "group" or ("branch" not in wave and "verify" not in wave)),
            "wave width or repeated action",
        )
        actions = tuple(self.actions[k] for k in keys)
        self._legal(phase, actions)
        prices, reserve = self._bill(actions)
        follow = self._follow(actions) if phase == "group" else 0
        _require(
            prices == wave["price"]
            and type(wave["reserve_ns"]) is int
            and type(wave["follow_ns"]) is int
            and reserve == wave["reserve_ns"]
            and follow == wave["follow_ns"],
            "quote, reservation or recourse",
        )
        if not audit:
            self.backup.insure(wave, actions, reserve + follow)
        if phase in {"explore", "scan", "upgrade", "group"}:
            self._route(phase, actions, prices, reserve, follow)
        self.book.start(account, reserve, follow, phase == "verify")
        self.applied.update(keys)
        if "error" in wave:
            _require(
                wave["error"]
                and not {"charged_ns", "receipts", "branch", "verify"}.intersection(wave),
                "ambiguous settlement",
            )
            self.status = "SETTLEMENT_UNKNOWN"
            return
        rows = self._receipts(phase, wave, actions, prices)
        if self.status or audit:
            _require("branch" not in wave and "verify" not in wave, "branch after failure")
            return rows
        if phase == "group":
            self._gates(wave, actions, rows)
        else:
            self._direct(phase, actions, rows)
        if phase in ("group", "verify") and not self.todo:
            self.book.release()
            if self.pending:
                self.status = "UNFULFILLED_VERIFICATION"
        if not self.status and not self.todo:
            self.backup.complete(self.emitted)
            for a, branch, verify, failed in self.gates:
                position = verify[0] if branch == "one" else None
                hits = sum(self.known[a.members[j]] for j in verify)
                self.history[self._stratum(a)][branch, position, hits, failed] += 1
            self.gates.clear()

    def _coverage(self):
        if self.rule.coverage == "reference":
            return len(self.known)
        return len(self.ev) + (0 if self.rule.coverage == "direct" else len(self.closed))

    def _freeze(self):
        q, r, f = self.q, self.rule, self.result.frozen
        if self.stats["access"]:
            self._bind()
        _require(
            self.fits == self.stats["map"] and self.anchors == self.stats["anchors"],
            "calibration data or fitted weights",
        )
        _require(tuple(sorted(self.known.items())) == f.known, "unpaid or missing reference")
        coverage = self._coverage()
        _require(f.covered == coverage, "coverage")
        rank = []
        for i, signals in self.ev.items():
            if i in self.known:
                posterior = self.known[i]
            elif r.eligibility == "reference":
                continue
            else:
                top = self._best(i)
                posterior = platt(signals[top], *self.cat.platt[top])
                key = (self.bucket[i] if self.bucket else None, top)
                if key in self.theta:
                    da, db = self.theta[key]
                    posterior = sigmoid((1 + da) * logit(posterior) + db)
            value = q.A * posterior - q.F * (1 - posterior)
            if value >= 0:
                rank.append((-value, i))
        selected = tuple(i for _, i in sorted(rank)[: q.limit])
        total = sum(self.known.values())
        if q.has_floor:
            positive = tuple(sorted(i for i, y in self.known.items() if y))[: q.limit]
            optional = tuple(i for i in selected if i not in self.known)
            size = len(positive)
            for count in range(len(optional) + 1):
                if size + count > q.K:
                    break
                cert = _certificate(
                    q,
                    size + count,
                    size,
                    0,
                    total - size,
                    self.n - len(self.known) - count,
                )
                if _meets(q, cert):
                    selected = positive + optional[:count]
        _require(f.returned == selected, "ineligible, reordered or changed frozen result")
        self.returned = set(selected)
        known_in = self.returned.intersection(self.known)
        self.tp = sum(self.known[i] for i in known_in)
        self.fp = len(known_in) - self.tp
        self.missed = total - self.tp
        self.inside = len(selected) - len(known_in)
        self.outside = self.n - len(self.known) - self.inside
        cert = _certificate(q, len(selected), self.tp, self.fp, self.missed, self.outside)
        _require(cert == f.quality, "frozen quality interval")
        _require(f.met == (coverage >= r.need(self.n) and _meets(q, cert)), "contract verdict")

    def _audit(self, post):
        r, q = self.rule, self.q
        if not r.audit_n:
            _require(not post, "audit disabled")
            return {"status": "DISABLED"}
        sample = [i for i in self.ids if i not in self.known]
        if not sample:
            _require(not post, "complete references")
            return {"status": "EXACT", "n": 0, "quality": self.result.frozen.quality}
        frame = [self.direct.get((self.ref, i)) for i in sample]
        if any(x is None or x.key in self.applied for x in frame):
            _require(not post, "incomplete sampling frame")
            return {"status": "NO_SAMPLING_FRAME"}
        n = min(r.audit_n, len(frame))
        widths = Counter(min(self.w, n - i) for i in range(0, n, self.w))
        worst = sum(
            chunks * w * max(_ns(self.ratio * self._price(a, w)) for a in frame)
            for w, chunks in widths.items()
        )
        if self.book.room("audit") < worst:
            _require(not post, "unfunded audit")
            return {"status": "UNFUNDED", "required_ns": worst}
        draw = Random(r.audit_seed).sample(sample, n)
        responses = {}
        for ix, wave in enumerate(post):
            start = ix * self.w
            ids = draw[start : start + self.w]
            _require(
                wave["keys"] == tuple(self.direct[self.ref, i].key for i in ids), "audit design"
            )
            rows = self.wave(wave, audit=True)
            if self.status:
                _require(ix + 1 == len(post), "continued after audit fault")
                return {"status": "ABORTED"}
            for i, row in zip(ids, rows, strict=True):
                if row["key"] not in self.failed:
                    responses[i] = q.reference.decide(row["probabilities"][1])
        _require(len(post) == sum(widths.values()), "incomplete audit")
        if len(responses) < n:
            return {"status": "SAMPLE_FAILURE", "n": n}
        n_in = len(self.returned.intersection(responses))
        fp = sum(1 - y for i, y in responses.items() if i in self.returned)
        missed = sum(y for i, y in responses.items() if i not in self.returned)
        d = Fraction(str(r.audit_delta)) / 2
        upper_fp = self.fp + _upper(self.inside, n_in, fp, d)
        upper_miss = self.missed + _upper(self.outside, n - n_in, missed, d)
        size = len(self.returned)
        u, paired = _outcome(q, size, size - upper_fp, upper_miss)
        return {
            "status": "BOUND",
            "n": n,
            "inside": n_in,
            "utility_lower": u,
            "paired_lower": paired,
            "delta": r.audit_delta,
            "reference_fp_upper": upper_fp,
            "missed_upper": upper_miss,
        }

    def _precheck(self):
        # A partial plan search may be inconclusive. Only the count and priced
        # coverage exclusions purport to be impossibility proofs here.
        status, q, r = self.result.status, self.q, self.rule
        _require(
            not self.result.waves
            and not self.result.routes
            and not self.stats["access"]
            and not self.stats["quotes"]
            and not self.stats["planning_ns"],
            "execution after preflight rejection",
        )
        n, need = self.n, r.need(self.n)
        if q.utility_floor is not None and q.utility_floor > 0:
            ceiling = Fraction(str(q.r_tp)) * int(min(n, q.K))
            expected = (
                "INFEASIBLE_UTILITY_CEILING"
                if Fraction(str(q.utility_floor)) > ceiling
                else "POSITIVE_FLOOR_NEEDS_LAW"
            )
            _require(status == expected, "incorrect absolute utility exclusion")
            return
        if need > n:
            _require(status == "INFEASIBLE_COUNT", "impossible count")
            return
        if self.issue_status not in {"OPTIONAL", "GUARDED"}:
            _require(status == self.issue_status, "missing audit precondition")
            return
        room = self.book.room("exec")
        if need and self.job.guarantees.scope == "tariff-replay":
            # The exclusion is a claim about the whole feasible menu, so a
            # smaller *initial* execution envelope cannot by itself prove it.
            # Optimistically allow all unused tune funds to be transferred.
            b = self.book
            combined = b.limits["exec"] + b.limits["tune"]
            if b.transfer:
                room = min([combined] + [cap for members, cap in b.pools if "exec" in members])
            if r.coverage == "reference" and self.cfg.anchors:
                # A paid reference anchor can itself count towards coverage.
                # Overestimating this spending allowance is conservative.
                room = min(
                    [combined, room + b.room("tune")]
                    + [cap for members, cap in b.pools if {"exec", "tune"} <= set(members)]
                )
            low = dict.fromkeys(self.ids, inf)
            for a in self.actions.values():
                if r.coverage == "reference" and a.tier != self.ref:
                    continue
                if r.coverage != "logical" and a.kind != "S0":
                    continue
                fraction = min(_ns(self._price(a, w)) for w in range(1, self.w + 1)) // len(
                    a.members
                )
                for i in a.members:
                    low[i] = min(low[i], fraction)
            if sum(sorted(low.values())[:need]) > room:
                expected = "NO_JOINT_WITNESS" if self.issue_hold else "INFEASIBLE_COVERAGE_IN_MENU"
                _require(status == expected, "coverage lower bound")
                return
            _require(
                status != "INFEASIBLE_COVERAGE_IN_MENU",
                "coverage exclusion not proved after accounting for available tune funds",
            )

        need = max(need, self.backup.ref_count)
        require_ref = self.backup.level == "reference"
        supported = {
            i
            for t, i in self.direct
            if t in self.job.guarantees.success and (not require_ref or t == self.ref)
        }
        strict = need if require_ref else self.backup.ref_count
        ref_support = sum(
            t == self.ref and t in self.job.guarantees.success for t, _ in self.direct
        )
        incomplete = len(supported) < need or ref_support < strict
        expected = "NEED_DIRECT_GUARANTEE" if incomplete else "NO_FUNDED_WITNESS"
        _require(need and status == expected, "inconsistent support claim")

    def review(self):
        s, t = self.stats, self.result
        cut = s["frozen_after_wave"]
        _require(type(cut) is int and 0 <= cut <= len(t.waves), "invalid freeze marker")
        self.book.release_tune()
        self.backup = _Witness(self)
        for wave in t.waves[:cut]:
            self.wave(wave)
        if not self.status:
            self.book.release_tune()
            _require(
                not self.pending and not self.todo and not self.book.hold, "incomplete verification"
            )
        self.backup.freeze()
        self._history()
        _require(tuple(self.signal) == s["pilot_signal"], "pilot not supported by paid responses")
        self._freeze()
        report = {"status": "NOT_RUN"}
        if self.status or t.status in _PRECHECK or not t.frozen.met:
            _require(cut == len(t.waves), "audit before success")
            if not self.status:
                if t.status in _PRECHECK:
                    self._precheck()
                else:
                    _require(t.status == "UNMET_CONTRACT", "uncertified completion")
        else:
            report = self._audit(t.waves[cut:])
            if not self.status:
                _require(t.status in _NORMAL, "unsupported successful status")
                if self.rule.require_audit:
                    _require(report["status"] in {"BOUND", "EXACT"}, "missing mandatory audit")
                if t.status == "REFERENCE_FILLED":
                    _require(
                        len(t.returned) == self.q.K
                        and all(self.known.get(i) == 1 for i in t.returned),
                        "reference quota not filled",
                    )
                if t.status == "FLOOR_MET":
                    _require(self.q.has_floor, "unexpected quality stop")
                if t.status == "PLANNING_QUOTES":
                    _require(s["quotes"] == self.cfg.max_quotes, "unexhausted quote allowance")
                if t.status == "PLANNING_TIME":
                    _require(
                        self.cfg.cpu_ms is not None and s["planning_ns"] >= self.cfg.cpu_ms * 10**6,
                        "unexhausted time allowance",
                    )
        _require(not self.status or self.status == t.status, "incorrect terminal fault")
        _require(not self.winners, "missing dispatch")
        _require(t.audit == report, "wrong audit result")
        _require(
            s["calls"] == len(self.applied) and s["failures"] == self.failed,
            "request or failure count",
        )
        _require(
            self.pending == s["pending"]
            and self.book.hold == s["held_ns"]
            and self.book.active == s["unsettled"],
            "missing liability",
        )
        _require(
            not self.book.events
            and t.spent_ns == self.book.used
            and all(type(ns) is int for ns in (*t.spent_ns.values(), *s["purpose_ns"].values()))
            and s["purpose_ns"] == dict(self.book.purpose),
            "account totals or event order",
        )
        _require(
            type(s["quotes"]) is int
            and 0 <= s["planning_ns"] <= s["total_cpu_ns"]
            and (self.cfg.max_quotes is None or s["quotes"] <= self.cfg.max_quotes),
            "planning overrun",
        )
        bill = None if self.book.active else sum(self.book.used.values()) / 10**9
        _require(
            t.cost == bill
            and t.returned == t.frozen.returned
            and t.valid == (t.status in _NORMAL and t.frozen.met),
            "inconsistent public summary",
        )


def check(job, bundle, cat, costs, result) -> None:
    """Raise ValueError on inconsistent or uncheckable traces, including hidden liabilities."""
    try:
        _Review(job, bundle, cat, costs, result).review()
    except (
        AttributeError,
        ArithmeticError,
        IndexError,
        KeyError,
        StopIteration,
        TypeError,
    ) as error:
        raise ValueError("incomplete or malformed trace") from error
