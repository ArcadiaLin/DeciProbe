"""Generate a bounded family of executable next waves from public and settled data."""

from collections import Counter, defaultdict, deque
from functools import partial
from heapq import heappop, heappush
from itertools import islice
from math import fsum, inf
from time import process_time_ns

from system.v2.utility import g

from ..applicability.cover import funded
from ..applicability.gates import gate_range, joint_lower
from ..operators.board import Packet
from ..operators.verify import followup
from ..runtime.ledger import debit
from ..statistics.behavior import MissingEvidence, _rational, price_intervals
from ..statistics.gate_history import GateHistory
from .floor_value import barred_unknowns, floor_delta
from .frontier import Offer, choose
from .quota import Boundary, Hit, collapse
from .ranked import Item, ranked_delta


class Planner:
    def __init__(self, board, ledger, feedback, backup):
        self.b, self.ledger, self.e, self.backup = board, ledger, feedback, backup
        self.cfg, self.q = board.job.controls, board.job.q
        self.r = board.job.contract
        self.seen = set()
        self.stats = Counter()
        self.quotes = self.cpu = 0
        self.exhausted = None
        self.explore = deque(feedback.order[: self.cfg.probe])
        self.direct = {}
        self.direct_ids = {}
        self.up_ids = defaultdict(set)
        self.group_ids = defaultdict(Counter)
        self.member_groups = defaultdict(list)
        self.inactive = set()
        self.fresh = {}
        self.up = defaultdict(list)
        self.version = Counter()
        self.groups = defaultdict(deque)
        self.gate_stats = {}
        self.tiers = board.tiers
        self.rate_cache = {}
        self.trace = []
        self.wave_lower = None
        self.terminal_floor = False
        self.ref_wave_lower = inf
        self.floor_room = None
        self.no_unknown_return = False
        self.history = (
            None if self.cfg.gate_weight is None else GateHistory(board, kappa=self.cfg.gate_weight)
        )

    def bind(self):
        self.e.assign()
        law = dict(self.cfg.reactions)
        signal = tuple(self.e.signal)
        selected = law.get(signal, self.cfg.route_tiers)
        self.tiers = tuple(t for t in self.b.tiers if not selected or t in selected)
        self.e.access_log.update(
            signal=signal, tiers=self.tiers, off_support=bool(law and signal not in law)
        )
        self.fresh = {k: set(v) for k, v in self.e.buckets.items()}
        # The ordered action identity already fixes its scope, permutation and tier.
        for a in self.b.groups:
            if a.tier not in self.tiers:
                continue
            scheme = a.bucket.split("::")[1] if "::" in a.bucket else "single"
            buckets = {self.e.store.items[i].bucket for i in a.members}
            if scheme == self.e.scheme.name and len(buckets) == 1:
                family = next(iter(buckets)), a.tier, a.kind, a.k, len(a.members)
                self.groups[family].append(a)
                fallback = self.b.fallback(a)
                if fallback and not any(f.key in self.seen for f in fallback):
                    self.group_ids[family].update(a.members)
                    for i in a.members:
                        self.member_groups[i].append((family, a))
            else:
                self.stats["group_outside_access"] += 1
        for name, ids in self.e.buckets.items():
            for t in self.b.tiers:
                self.direct[name, t] = deque(i for i in ids if (t, i) in self.b.point)
                self.direct_ids[name, t] = {
                    i for i in self.direct[name, t] if self.b.point[t, i].key not in self.seen
                }
        self.refresh(self.e.probes)

    def refresh(self, changed):
        if not self.e.pilot_finished:
            return
        for cid in sorted(changed):
            item = self.e.store.items[cid]
            self.version[cid] += 1
            judged = item.status != "unjudged"
            if judged:
                self.fresh[item.bucket].discard(cid)
            for t in self.tiers:
                self.up_ids[item.bucket, t].discard(cid)
                direct = self.b.point.get((t, cid))
                if judged or (direct and direct.key in self.seen):
                    self.direct_ids[item.bucket, t].discard(cid)
            for family, a in self.member_groups.get(cid, ()):
                if a.key in self.inactive:
                    continue
                if judged or a.key in self.seen or self.b.point[a.tier, cid].key in self.seen:
                    self.inactive.add(a.key)
                    counts = self.group_ids[family]
                    for i in a.members:
                        counts[i] -= 1
                        if not counts[i]:
                            del counts[i]
            if item.best is None or item.best == self.b.ref or not self.cfg.upgrades:
                continue
            # Queue priority is an option-value screen. Recompute actual signed
            # transition values and quota displacement on each selected prefix.
            old = max(0.0, g(item.p, self.q.A, self.q.F)) if self.e.qualifies(cid) else 0.0
            option = max(0.0, self.q.A * item.p - old)
            for t in self.tiers:
                a = self.b.point.get((t, cid))
                if (
                    a is None
                    or a.key in self.seen
                    or self.e.store.rank[t] <= self.e.store.rank[item.best]
                ):
                    continue
                priority = -option / self.b.quote(a, 1)
                self.up_ids[item.bucket, t].add(cid)
                heappush(self.up[item.bucket, t], (priority, cid, self.version[cid]))

    def _widths(self, n):
        return sorted({min(n, w) for w in self.cfg.widths}) if n else []

    def _prefix(self, bucket, tier, is_upgrade):
        top = self.cfg.widths[-1]
        rows = []
        if is_upgrade:
            heap = self.up[bucket, tier]
            keep = []
            while heap and len(rows) < top:
                entry = heappop(heap)
                _, i, ver = entry
                a = self.b.point[tier, i]
                if ver == self.version[i] and a.key not in self.seen:
                    rows.append(a)
                    keep.append(entry)
            for entry in keep:
                heappush(heap, entry)
            capacity = len(self.up_ids[bucket, tier])
        else:
            queue = self.direct[bucket, tier]
            while queue and len(rows) < top:
                i = queue.popleft()
                a = self.b.point[tier, i]
                if i in self.fresh[bucket] and a.key not in self.seen:
                    rows.append(a)
            queue.extendleft(a.members[0] for a in reversed(rows))
            capacity = len(self.direct_ids[bucket, tier])
        return tuple(rows), capacity

    def _remaining(self, started, *, quote=False):
        if (
            self.cfg.cpu_ms is not None
            and self.cpu + process_time_ns() - started >= self.cfg.cpu_ms * 1_000_000
        ):
            self.exhausted = "PLANNING_TIME"
        if quote and self.cfg.max_quotes is not None and self.quotes >= self.cfg.max_quotes:
            self.exhausted = "PLANNING_QUOTES"
        return self.exhausted is None

    def _direct_value(self, actions, bucket):
        q, e = self.q, self.e
        if self.terminal_floor:
            value = floor_delta(self, actions, bucket)
            return value.lower, {"floor": value.report()}
        tier = actions[0].tier
        boundary = Boundary(e.store, q.K, [a.members[0] for a in actions])
        pi = e.pi(bucket)
        theta = e.theta(bucket, tier)
        hits = []
        items = []
        multi_rank = False
        source = set()
        dtp = dfp = 0.0
        if q.K == 0 or (self.r.eligibility == "reference" and tier != self.b.ref):
            return boundary.delta(()), {"evidence": "no admission"}
        for a in actions:
            i = a.members[0]
            it = e.store.items[i]
            mu, tie = boundary.threshold(i)
            if it.best is None:
                key = (pi, tier, mu, tie, theta)
                estimate = self.rate_cache.get(key)
                if estimate is None:
                    estimate = self.b.model.scan(tier, pi, q.A, q.F, mu, theta=theta, win_ties=tie)
                    self.rate_cache[key] = estimate
            else:
                estimate = self.b.model.upgrade(
                    it.best,
                    tier,
                    it.p0,
                    it.p,
                    q.A,
                    q.F,
                    mu,
                    theta=theta,
                    eligible=e.qualifies(i),
                    win_ties=tie,
                )
            p = pi if it.best is None else it.p
            if tier == self.b.ref:
                # Even for F=0, reference negatives have rank and payoff
                # zero. Here the remaining incumbents pay their rank.
                hits.append(Hit(i, p * estimate.accept_y1, q.A, q.A))
            elif self.cfg.ranked and estimate.unique_admitted_rank is not None:
                hits.append(
                    Hit(
                        i,
                        estimate.accept_mass,
                        estimate.unique_admitted_rank,
                        g(estimate.admit_p, q.A, q.F),
                    )
                )
            else:
                multi_rank |= estimate.accept_mass > 0
                hits.append(collapse(i, estimate, q.A, q.F, mu))
            items.append(Item(i, p, it.best, it.p0, estimate))
            source.add(estimate.source)
            dtp += estimate.delta_tp
            dfp += estimate.delta_fp
        facts = {
            "pi": pi,
            "source": sorted(source),
            "theta": theta,
            "mu_fixed": -boundary.cut[0] if boundary.cut else 0.0,
            "tp_before_competition": dtp,
            "fp_before_competition": dfp,
        }
        if (
            self.cfg.ranked
            and multi_rank
            and tier != self.b.ref
            and len(items) > 1
            and boundary.k < len(items) + len(boundary.fixed)
        ):
            value = ranked_delta(
                self.b.model,
                boundary,
                tier,
                items,
                q.A,
                q.F,
                theta=theta,
                max_work=self.cfg.rank_work,
            )
            facts["ranked"] = value.report()
            return value.lower, facts
        return boundary.delta(hits), facts

    def _direct_offers(self, bucket, unit, actions, capacity, started):
        for width in self._widths(len(actions)):
            if not self._remaining(started, quote=True):
                return
            self.quotes += 1
            packet = Packet(actions[:width], unit)
            prices = self.b.prices(packet.actions)
            reserve = self.ledger.reserve(prices)
            residual = self.backup.reserve_after(packet)
            if not funded(self.ledger, "exec", reserve, residual):
                self.stats["reserve"] += 1
                continue
            if not self.terminal_floor and self._barred(packet.actions[0].tier, reserve):
                self.stats["no_return_without_reference"] += 1
                continue
            try:
                value, facts = self._direct_value(packet.actions, bucket)
                if self.q.has_floor and "floor" not in facts:
                    facts["valuation"] = "before_quality_filter"
            except MissingEvidence as exc:
                self.stats[str(exc)] += 1
                continue
            yield Offer(
                packet, f"{unit}:{bucket}", value, fsum(prices), reserve, residual, capacity, facts
            )

    def reference_values(self, k):
        # For each number of successful 9B confirmations recompute actual displacement.
        q, idx = self.q, self.e.store.index
        # Exact ranks preserve concavity even for large non-integral
        # rewards and almost equal boundaries. Cache within this proposal.
        values = self.rate_cache.setdefault("reference_values", [_rational(0)])
        full = _rational(q.A)
        for n in range(len(values), k + 1):
            if n > q.K:
                values.append(values[-1])
            else:
                price = 0 if q.K == inf else _rational(idx.kth(int(q.K) - n + 1))
                values.append(values[-1] + max(0, full - price))
        return values[: k + 1]

    def _gate(self, actions, bills, bucket):
        prices = self.b.prices(actions)
        follow = sum(x.reserve for x in bills)
        packet = Packet(actions, "group")
        reserve = self.ledger.reserve(prices) + follow
        residual = self.backup.reserve_after(packet)
        if not funded(self.ledger, "exec", reserve, residual):
            raise MissingEvidence("reserve_gate_and_verification")
        # Closing a nonreference group can avoid its whole fallback. Only the
        # mandatory gate price can eliminate every future reference purchase.
        if self._barred(actions[0].tier, reserve - follow):
            raise MissingEvidence("no_return_without_reference")
        lo, hi, c_lo, c_hi, facts = gate_range(self, actions, bills, bucket)
        lo_c, hi_c = fsum(prices) + c_lo, fsum(prices) + c_hi
        facts = facts | {"payoff": (lo, hi), "separate_cost": (lo_c, hi_c), "follow_ns": follow}
        net = None
        if self.q.has_floor:
            facts["valuation"] = "before_quality_filter"
        if facts["law"] == "length_margins":
            net = partial(joint_lower, self, actions, tuple(bills), bucket, fsum(prices))
        return Offer(
            packet,
            f"scan:{bucket}",
            lo,
            hi_c,
            reserve,
            residual,
            len(
                self.group_ids[
                    bucket, actions[0].tier, actions[0].kind, actions[0].k, len(actions[0].members)
                ]
            ),
            facts,
            net,
        )

    def _group_offers(self, started):
        if self.r.coverage in ("direct", "reference"):
            return
        for (bucket, tier, _, _, _), queue in self.groups.items():
            if (
                self.q.has_floor or self.r.need(len(self.b.ids))
            ) and tier not in self.b.job.guarantees.success:
                self.stats["uninsured_verification"] += 1
                continue
            if not self._remaining(started):
                return
            selected, keep, bills, used = [], [], [], set()
            while queue and len(selected) < self.cfg.widths[-1]:
                a = queue.popleft()
                if a.key in self.seen or not self.fresh[bucket].issuperset(a.members):
                    continue
                try:
                    bill = followup(self.b, self.ledger, a)
                except MissingEvidence as exc:
                    self.stats[str(exc)] += 1
                    continue
                if not self.backup.compatible(a, bill.direct):
                    self.stats["conflict_with_completion"] += 1
                    keep.append(a)
                    continue
                if any(x.key in self.seen for x in bill.direct):
                    self.stats["failed_confirmation"] += 1
                    continue
                keep.append(a)
                if used.isdisjoint(a.members):
                    used.update(a.members)
                    selected.append(a)
                    bills.append(bill)
            queue.extendleft(reversed(keep))
            for w in self._widths(len(selected)):
                if not self._remaining(started, quote=True):
                    return
                self.quotes += 1
                try:
                    yield self._gate(tuple(selected[:w]), bills[:w], bucket)
                except MissingEvidence as exc:
                    self.stats[str(exc)] += 1

    def _candidates(self, started, exploring):
        if exploring:
            ids = tuple(islice(self.explore, self.cfg.widths[-1]))
            for t in self.b.tiers:
                if self.cfg.probe_tier and self.cfg.probe_tier != t:
                    continue
                rows = []
                for i in ids:
                    if (t, i) not in self.b.point:
                        break
                    rows.append(self.b.point[t, i])
                yield from self._direct_offers(
                    "all", "explore", tuple(rows), len(self.b.ids) - len(self.e.probes), started
                )
            return
        for bucket in self.e.buckets:
            for t in self.tiers:
                for up in (False, True) if self.cfg.upgrades else (False,):
                    if not self._remaining(started):
                        return
                    actions, n = self._prefix(bucket, t, up)
                    yield from self._direct_offers(
                        bucket, "upgrade" if up else "scan", actions, n, started
                    )
        yield from self._group_offers(started)

    def _barred(self, tier, necessary_cost):
        return (
            self.no_unknown_return
            and tier != self.b.ref
            and self.floor_room - necessary_cost < self.ref_wave_lower
        )

    def _last_wave(self, room, exploring):
        """T135. Rule out two nonempty paid waves even at the best tariff."""
        self.floor_room = None
        self.no_unknown_return = False
        if (
            not self.cfg.terminal
            or exploring
            or room == inf
            or self.b.job.guarantees.scope != "tariff-replay"
            or self.backup.jobs
            or self.r.goal != "utility"
            or self.ledger.release
            or (self.cfg.anchors > self.e.anchors and self.ledger.room("tune") > 0)
        ):
            return False
        if self.wave_lower is None:
            # For each same-tier sub-batch of size w, even w copies of its
            # cheapest member must cost at least this much. Retain used
            # requests for a cheaper relaxation that is valid at every step.
            unique = {}
            for a in self.b.by_key.values():
                unique.setdefault(
                    (a.tier, a.kind, a.tokens, a.cost if self.b.costs.mode == "static" else 0), a
                )
            self.wave_lower = min(
                (
                    w * debit(self.b.quote(a, w))
                    for a in unique.values()
                    for w in range(1, self.cfg.widths[-1] + 1)
                ),
                default=0,
            )
            if self.q.has_floor:
                self.ref_wave_lower = min(
                    (
                        w * debit(self.b.quote(a, w))
                        for a in unique.values()
                        if a.tier == self.b.ref and a.kind == "S0"
                        for w in range(1, self.cfg.widths[-1] + 1)
                    ),
                    default=inf,
                )
        if self.q.has_floor and len(self.e.covered) >= self.r.need(len(self.b.ids)):
            self.floor_room = room
            n = len(self.b.ids)
            self.no_unknown_return = barred_unknowns(
                self.q, n, sum(self.e.known.values()), n - len(self.e.known)
            )
        return room < 2 * self.wave_lower

    def propose(self):
        """One call, no backend access. Never spend an uncompleted optional search result."""
        if self.cfg.completion_only or self.exhausted:
            return self.backup.first()
        started = process_time_ns()
        try:
            while self._remaining(started):
                exploring = bool(self.explore)
                if not exploring and not self.e.pilot_finished:
                    self.bind()
                    if self.cfg.anchors and self.e.probes:
                        # Allow tuning from the paid pilot before ranking the
                        # first normal wave, even if no execution budget remains.
                        return Packet((), "bind")
                self.rate_cache.clear()
                room = self.ledger.room("exec")
                final = self._last_wave(room, exploring)
                self.terminal_floor = final and self.q.has_floor
                offers = list(self._candidates(started, exploring))
                final = bool(offers) and final
                if not exploring and (self.r.goal == "cost" or self.backup.total):
                    for offer in offers:
                        offer.facts["nominal_release_s"] = self.backup.nominal_release(offer.packet)
                winner, price, alternate = choose(
                    offers, self.b.job, room, self.backup.total, explore=exploring, terminal=final
                )
                savings = self.backup.total if self.r.goal == "cost" and not exploring else None
                record = {
                    "phase": "pilot" if exploring else "route",
                    "quotes": len(offers),
                    "lambda": price,
                    "terminal": final,
                    "wave_lower_ns": self.wave_lower,
                    "exec_room_ns": room,
                    "winner": winner.describe(price, saving_from=savings) if winner else None,
                    "runner_up": alternate.describe(price, saving_from=savings)
                    if alternate
                    else None,
                }
                if self.cfg.detail:
                    record["menu"] = [o.describe(price, saving_from=savings) for o in offers]
                    if savings is None and not any(o.joint for o in offers):
                        local = {
                            x.name: (
                                x.gain,
                                _rational(x.cost) - _rational(x.facts.get("nominal_release_s", 0)),
                            )
                            for x in offers
                        }
                        if not exploring:
                            local["complete" if self.backup.jobs else "stop"] = (0, 0)
                        # A common shift preserves all price breakpoints,
                        # including net savings from a shorter suffix.
                        shift = min((c for _, c in local.values()), default=0)
                        local = {k: (v, c - shift) for k, (v, c) in local.items()}
                        record["affine_price_intervals"] = {
                            name: (str(lo), None if hi is None else str(hi))
                            for name, (lo, hi) in price_intervals(local).items()
                        }
                self.trace.append(record)
                if self.cfg.cpu_ms is not None and (
                    self.cpu + process_time_ns() - started >= self.cfg.cpu_ms * 1_000_000
                ):
                    self.exhausted = "PLANNING_TIME"
                if self.exhausted:
                    record["truncated"] = self.exhausted
                    return self.backup.first()
                if winner:
                    if exploring:
                        for _ in winner.packet.actions:
                            self.explore.popleft()
                    return winner.packet
                if not exploring:
                    break
                self.explore.clear()
            return self.backup.first()
        finally:
            self.cpu += process_time_ns() - started
