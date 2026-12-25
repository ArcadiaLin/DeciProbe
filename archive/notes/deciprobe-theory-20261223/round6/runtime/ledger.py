"""Four integer ledgers. A ticket commits its full conditional follow-up before dispatch."""

from decimal import Decimal
from functools import lru_cache
from math import ceil, floor, inf, isfinite

from system.v2.contract import ACCOUNTS

NS = 10**9


@lru_cache(maxsize=65536)
def debit(amount):
    if not isfinite(amount) or amount < 0:
        raise ValueError("invalid settlement")
    return ceil(Decimal(str(amount)) * NS)


def cap(x):
    if x == inf:
        return inf
    if not isfinite(x) or x < 0:
        raise ValueError("invalid cap")
    return floor(Decimal(str(x)) * NS)


class Ledger:
    def __init__(self, job):
        b = job.q.budgets
        if len(b.units) != len(ACCOUNTS) or any(b.unit(a) != "gpu_s" for a in ACCOUNTS):
            raise ValueError("R6 requires same-unit gpu_s accounts")
        self.caps = {a: cap(getattr(b, a)) for a in ACCOUNTS}
        self.pools = []
        for p in b.pools:
            if len(set(p.accounts)) != len(p.accounts):
                raise ValueError("duplicate account in pool")
            self.pools.append((p.accounts, cap(p.cap)))
        self.ratio = job.guarantees.max_charge_ratio
        self.used = dict.fromkeys(ACCOUNTS, 0)
        self.release = b.release_unused_tune
        if self.release and not isfinite(self.caps["tune"]):
            raise ValueError("cannot release an unbounded share")
        self.hold = 0
        self.active = None
        self.events = []

    def room(self, account):
        room = self.caps[account] - self.used[account]
        for members, maximum in self.pools:
            if account in members:
                room = min(room, maximum - sum(self.used[a] for a in members))
        return room

    def reserve(self, prices):
        return sum(debit(self.ratio * x) for x in prices)

    def start(self, account, reserved, follow=0, *, draw=False):
        if self.active or min(reserved, follow) < 0 or (follow and account != "exec"):
            raise ValueError("invalid reservation")
        if draw:
            if account != "exec" or reserved > self.hold or follow:
                raise ValueError("unfunded verification")
        elif self.hold:
            raise ValueError("settle obligations before new actions")
        if reserved + follow > self.room(account):
            raise ValueError("unfunded dispatch")
        self.active = (account, reserved, follow, draw)
        self.events.append(("reserve", account, reserved, follow, self.hold))

    def settle(self, real):
        account, reserved, follow, draw = self.active
        self.active = None
        if real < 0 or type(real) is not int:
            raise ValueError("invalid bill")
        self.used[account] += real
        self.hold = self.hold - reserved if draw else follow
        self.events.append(("settle", account, real, self.hold))
        return real <= reserved and self.room(account) >= self.hold

    def clear(self):
        if self.active is not None:
            raise ValueError("unsettled wave")
        if self.hold:
            self.events.append(("release", "exec", self.hold))
        self.hold = 0

    def release_tune(self):
        if self.release:
            if self.active or self.hold:
                raise ValueError("in-flight queries cannot transfer")
            freed = self.caps["tune"] - self.used["tune"]
            self.caps["exec"] += freed
            self.caps["tune"] -= freed
            self.release = False
            self.events.append(("release_tune", freed))
