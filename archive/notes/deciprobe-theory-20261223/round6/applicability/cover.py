"""T126. Maintain an executable completion, repricing partially consumed batches."""

from collections import defaultdict
from math import fsum, inf

from ..operators.board import Packet
from ..operators.verify import optimal_cuts
from ..runtime.ledger import debit
from .assignment import mixed_waves


def coverage_lower(board, required, level):
    """Lower bound allowing each legal item to choose its own cheapest width."""
    if not required:
        return 0
    lower = dict.fromkeys(board.ids, inf)
    # A request can contribute at most its member count. Split its charge equally.
    for a in board.by_key.values():
        if level == "reference" and a.tier != board.ref:
            continue
        if level != "logical" and a.kind != "S0":
            continue
        w = board.job.controls.widths[-1]
        low = min(debit(board.quote(a, width)) for width in range(1, w + 1))
        for i in a.members:
            lower[i] = min(lower[i], low // len(a.members))
    return sum(sorted(lower.values())[:required]) if required <= len(lower) else inf


class Completion:
    """Independent batches constitute the backup. Only touched ones need repricing."""

    def __init__(self, board, ledger, *, reference_count=0):
        self.board, self.ledger = board, ledger
        self.jobs = {}
        self.owner = {}
        self.total = 0
        self.issue = None
        self.lower = 0
        c = board.job.contract
        self.level = c.coverage
        self.protected = set()
        n = len(board.ids)
        need = max(reference_count, c.need(n))
        if c.need(n) > n:
            self.issue = "INFEASIBLE_COUNT"
            return
        if need == 0:
            return
        strict = need if self.level == "reference" else reference_count
        tiers = [
            t
            for t in board.tiers
            if t in board.job.guarantees.success and (strict < need or t == board.ref)
        ]
        lists = [[board.point[t, i] for i in board.ids if (t, i) in board.point] for t in tiers]
        cheapest = {}
        for row in lists:
            for a in row:
                i = a.members[0]
                if i not in cheapest or self.cost((a,)) < self.cost((cheapest[i],)):
                    cheapest[i] = a
        lists.append(sorted(cheapest.values(), key=lambda a: self.cost((a,))))
        best = None
        if 0 < strict < need and board.ref in tiers:
            best = mixed_waves(board, ledger, cheapest, need, strict)
        for row in lists:
            if len(row) < need or (
                strict and sum(a.tier == board.ref for a in row[:need]) < strict
            ):
                continue
            if all(a.tier == row[0].tier for a in row[:need]):
                fee, waves = optimal_cuts(board, ledger, tuple(row[:need]), allow_tail=True)
                if best is None or (fee, len(waves)) < (best[0], len(best[1])):
                    best = fee, waves
                continue
            for w in board.job.controls.widths:
                waves = [tuple(row[j : min(need, j + w)]) for j in range(0, need, w)]
                fee = sum(self.cost(actions) for actions in waves)
                if best is None or (fee, len(waves)) < (best[0], len(best[1])):
                    best = fee, waves
        # If the direct certificate would otherwise fail, give it priority
        # over optional tuning. Independent caps are never transferred.
        if ledger.release and (
            not board.job.controls.anchors or (best is not None and best[0] > ledger.room("exec"))
        ):
            ledger.release_tune()
        if best is None or best[0] > ledger.room("exec"):
            self.lower = coverage_lower(board, c.need(n), c.coverage)
            # The lower bound is for the actual coverage clause only, never a
            # surrogate reference route chosen to protect a quality constraint.
            # Count even *potential* anchors towards reference coverage.
            # A non-reference anchor candidate already has a direct judgment.
            room = ledger.room("exec")
            combined = ledger.caps["exec"] + ledger.caps["tune"]
            if ledger.release:
                room = min([combined] + [p for members, p in ledger.pools if "exec" in members])
            if c.coverage == "reference" and board.job.controls.anchors:
                room = min(
                    [combined, room + ledger.room("tune")]
                    + [p for members, p in ledger.pools if {"exec", "tune"} <= set(members)]
                )
            if self.lower > room and board.job.guarantees.scope == "tariff-replay":
                self.issue = "INFEASIBLE_COVERAGE_IN_MENU"
            else:
                self.issue = "NEED_DIRECT_GUARANTEE" if best is None else "NO_FUNDED_WITNESS"
            return
        self.total, waves = best
        for ix, actions in enumerate(waves):
            self.jobs[ix] = (actions, self.cost(actions))
            for a in actions:
                self.owner[a.members[0]] = ix
                if strict and a.tier == board.ref:
                    self.protected.add(a.members[0])

    def cost(self, actions):
        return self.ledger.reserve(self.board.prices(actions))

    def first(self):
        return Packet(next(iter(self.jobs.values()))[0], "cover") if self.jobs else None

    def preview(self, done):
        """Net release can be negative. Price the remaining packets at their new widths."""
        by_wave = defaultdict(set)
        for i in done:
            if i in self.owner:
                by_wave[self.owner[i]].add(i)
        replacements = {}
        delta = 0
        for ix, ids in by_wave.items():
            original, old = self.jobs[ix]
            new = tuple(a for a in original if a.members[0] not in ids)
            charge = self.cost(new) if new else 0
            replacements[ix] = new, charge
            delta += old - charge
        return delta, replacements

    def credit(self, packet):
        cids = set()
        for a in packet.actions:
            if a.tier not in self.board.job.guarantees.success:
                continue
            for i in a.members:
                if i in self.protected:
                    if a.kind == "S0" and a.tier == self.board.ref:
                        cids.add(i)
                elif a.kind == "S0" or self.level == "logical":
                    cids.add(i)
        return cids

    def compatible(self, group, fallback):
        """A branch must never consume a key still promised by the backup."""
        if not self.jobs:
            return True
        credit = self.credit(Packet((group,), "group"))
        for a in fallback:
            i = a.members[0]
            ix = self.owner.get(i)
            if ix is not None and i not in credit and a in self.jobs[ix][0]:
                return False
        return True

    def nominal_release(self, packet):
        """Nominal tariff no longer owed after credit. Exclude the safety multiplier."""
        _, changes = self.preview(self.credit(packet))
        terms = []
        for ix, (new, _) in changes.items():
            terms.extend(self.board.prices(self.jobs[ix][0]))
            terms.extend(-x for x in self.board.prices(new))
        return fsum(terms)

    def reserve_after(self, packet):
        if not self.jobs:
            return 0
        return self.total - self.preview(self.credit(packet))[0]

    def complete(self, done):
        if not self.jobs:
            return
        delta, replacements = self.preview(done)
        for i in done:
            self.owner.pop(i, None)
            self.protected.discard(i)
        for ix, (actions, fee) in replacements.items():
            if actions:
                self.jobs[ix] = actions, fee
            else:
                del self.jobs[ix]
        self.total -= delta

    def release(self):
        self.owner.clear()
        self.protected.clear()
        self.jobs.clear()
        self.total = 0


def funded(ledger, account, invoice, suffix):
    """All same-unit pools must simultaneously admit this step and the backup."""
    if account == "exec":
        return invoice + suffix <= ledger.room(account)
    return (
        suffix <= ledger.room("exec")
        and invoice <= ledger.room(account)
        and all(
            invoice + suffix + sum(ledger.used[a] for a in members) <= cap
            for members, cap in ledger.pools
            if account in members and "exec" in members
        )
    )
