"""Four-account resource ledger with reservation states (系统描述 §1.2, §4.2, §5.1).

Each account j keeps mutually exclusive states: settled S_j, in-flight I_j, committed P_j and
this-wave new reservations N_j. A reservation is admitted only if S_j + I_j + P_j + N_j <= B_j
for its account and for every same-unit pool containing it. Committed verification moves
P -> N on dispatch, N -> I on launch and I -> S on settlement at the actual charge.
Extra (probe-only) charges are tagged so the cumulative probe cap of §5.1 can be checked
over settled + in-flight + committed + new extra entries.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import fsum, inf, isfinite

from .contract import ACCOUNTS, Budgets

STATES = ("new", "inflight", "committed", "settled")


@dataclass
class Entry:
    key: str
    account: str
    state: str
    amount: float
    purpose: str
    extra: bool = False
    predicted: float | None = None


@dataclass(frozen=True)
class AccountBalance:
    account: str
    unit: str
    cap: float
    settled: float
    inflight: float
    committed: float
    new: float

    @property
    def used(self) -> float:
        return self.settled + self.inflight + self.committed + self.new


@dataclass
class Ledger:
    budgets: Budgets
    entries: dict[str, Entry] = field(default_factory=dict)
    overruns: list[tuple[str, str, float]] = field(default_factory=list)
    events: list[tuple[str, str, str, float]] = field(default_factory=list)
    _tot: dict[tuple[str, str], float] = field(default_factory=dict)

    def __post_init__(self):
        # Preserve insertion order and fsum rounding while avoiding a scan
        # of the much larger ordinary execution ledger at every reservation.
        self._extras = {k: e for k, e in self.entries.items() if e.extra}
        for a in ACCOUNTS:
            for s in STATES:
                self._tot[a, s] = 0.0

    # -- bookkeeping -------------------------------------------------------------------------
    def _insert(self, e: Entry) -> None:
        self.entries[e.key] = e
        if e.extra:
            self._extras[e.key] = e
        self._add(e, +1)

    def _add(self, e: Entry, sign: float) -> None:
        self._tot[e.account, e.state] += sign * e.amount

    def used(self, account: str) -> float:
        return fsum(self._tot[account, s] for s in STATES)

    def settled(self, account: str) -> float:
        return self._tot[account, "settled"]

    def balance(self, account: str) -> AccountBalance:
        return AccountBalance(
            account,
            self.budgets.unit(account),
            self.budgets.cap(account),
            self._tot[account, "settled"],
            self._tot[account, "inflight"],
            self._tot[account, "committed"],
            self._tot[account, "new"],
        )

    def balances(self) -> dict[str, AccountBalance]:
        return {a: self.balance(a) for a in ACCOUNTS}

    def available(self, account: str) -> float:
        """Headroom for new reservations in `account`, honoring every pool containing it."""
        room = self.budgets.cap(account) - self.used(account)
        for p in self.budgets.pools:
            if account in p.accounts:
                room = min(room, p.cap - fsum(self.used(a) for a in p.accounts))
        return room

    def extra_used(self) -> float:
        return fsum(e.amount for e in self._extras.values())

    def release_tune(self) -> float:
        """One-way transfer of unused auto-reserved funds, never independent caps."""
        b = self.budgets
        if not b.release_unused_tune:
            return 0.0
        amount = b.tune - self.used("tune")
        if amount <= 1e-12:
            return 0.0
        self.budgets = replace(
            b, exec=b.exec + amount, tune=self.used("tune"), release_unused_tune=False
        )
        return amount

    def total_settled(self, unit: str | None = None) -> float:
        if unit is None and len({self.budgets.unit(a) for a in ACCOUNTS}) > 1:
            raise ValueError("specify a unit for a mixed-unit ledger")
        return fsum(
            self._tot[a, "settled"]
            for a in ACCOUNTS
            if unit is None or self.budgets.unit(a) == unit
        )

    # -- transitions -------------------------------------------------------------------------
    def can_reserve(self, account: str, amount: float) -> bool:
        return amount <= self.available(account) + 1e-12

    def reserve(
        self,
        key: str,
        account: str,
        amount: float,
        *,
        purpose: str,
        extra: bool = False,
        followup: tuple[str, float] | None = None,
    ) -> bool:
        """Reserve `amount` as N_j plus an optional committed follow-up (P_j) atomically."""
        if key in self.entries:
            raise ValueError(f"duplicate ledger key {key}")
        if not (isfinite(amount) and amount >= 0):
            raise ValueError("invalid reservation amount")
        need = amount + (followup[1] if followup else 0.0)
        if not self.can_reserve(account, need):
            return False
        e = Entry(key, account, "new", float(amount), purpose, extra, predicted=float(amount))
        self._insert(e)
        self.events.append(("reserve", key, account, amount))
        if followup:
            fk, fa = followup
            if fk in self.entries:
                raise ValueError(f"duplicate follow-up key {fk}")
            c = Entry(fk, account, "committed", float(fa), "commitment", extra)
            self._insert(c)
            self.events.append(("commit", fk, account, fa))
        return True

    def commit(self, key: str, account: str, amount: float, *, purpose: str = "commitment", extra=False) -> bool:
        if key in self.entries:
            raise ValueError(f"duplicate commitment {key}")
        if not self.can_reserve(account, amount):
            return False
        c = Entry(key, account, "committed", float(amount), purpose, extra)
        self._insert(c)
        self.events.append(("commit", key, account, amount))
        return True

    def adjust_commitment(self, key: str, amount: float) -> bool:
        """Top up or shrink a commitment to the actual residual cost (§4.2). False if unaffordable."""
        c = self.entries[key]
        if c.state != "committed":
            raise ValueError("not a commitment")
        delta = amount - c.amount
        if delta > 0 and not self.can_reserve(c.account, delta):
            return False
        self._add(c, -1)
        c.amount = float(amount)
        self._add(c, +1)
        self.events.append(("adjust", key, c.account, amount))
        return True

    def draw_commitment(
        self, commit_key: str, action_key: str, amount: float, *, purpose: str, extra=False, account: str = "exec"
    ) -> bool:
        """Dispatch a committed verification: move (part of) P_j into N_j for `action_key`.

        A fully drawn commitment stays at zero until the obligation is closed; a missing one is
        treated as a zero commitment (the whole charge must fit the free balance).
        """
        c = self.entries.get(commit_key)
        if c is None:
            return self.reserve(action_key, account, amount, purpose=purpose, extra=extra)
        if c.state != "committed":
            raise ValueError(f"{commit_key} is not a commitment")
        if action_key in self.entries:
            raise ValueError(f"duplicate ledger key {action_key}")
        take = min(c.amount, amount)
        short = amount - take
        if short > 1e-12 and not self.can_reserve(c.account, short):
            return False
        self._add(c, -1)
        c.amount -= take
        self._add(c, +1)
        e = Entry(action_key, c.account, "new", float(amount), purpose, extra or c.extra, predicted=amount)
        self._insert(e)
        self.events.append(("draw", action_key, c.account, amount))
        return True

    def release(self, key: str) -> float:
        """Release a commitment or cancel an undispatched new reservation."""
        e = self.entries.get(key)
        if e is None:
            return 0.0
        if e.state not in ("committed", "new"):
            raise ValueError(f"cannot release {e.state} entry {key}")
        self._add(e, -1)
        del self.entries[key]
        if e.extra:
            del self._extras[key]
        self.events.append(("release", key, e.account, e.amount))
        return e.amount

    def launch(self, keys) -> None:
        """N -> I for the dispatched wave."""
        for k in keys:
            e = self.entries[k]
            if e.state != "new":
                raise ValueError(f"launch of {e.state} entry {k}")
            self._add(e, -1)
            e.state = "inflight"
            self._add(e, +1)

    def settle(self, key: str, actual: float) -> None:
        """I -> S at the measured charge. Overruns are recorded, never hidden."""
        if not (isfinite(actual) and actual >= 0):
            raise ValueError("invalid actual charge")
        e = self.entries[key]
        if e.state != "inflight":
            raise ValueError(f"settle of {e.state} entry {key}")
        self._add(e, -1)
        e.state = "settled"
        e.amount = float(actual)
        self._add(e, +1)
        self.events.append(("settle", key, e.account, actual))
        cap = self.budgets.cap(e.account)
        if self.used(e.account) > cap + 1e-9:
            self.overruns.append((key, e.account, self.used(e.account) - cap))
        for p in self.budgets.pools:
            if e.account in p.accounts:
                tot = fsum(self.used(a) for a in p.accounts)
                if tot > p.cap + 1e-9:
                    self.overruns.append((key, f"pool:{p.name}", tot - p.cap))

    def settle_auxiliary(self, key: str, account: str, amount: float, *, purpose: str, extra=False) -> bool:
        """Reserve-launch-settle a CPU-side or materialization charge in one step."""
        if not self.reserve(key, account, amount, purpose=purpose, extra=extra):
            return False
        self.launch([key])
        self.settle(key, amount)
        return True

    def commitments(self) -> dict[str, Entry]:
        return {k: e for k, e in self.entries.items() if e.state == "committed"}

    def snapshot(self) -> dict[str, dict[str, float]]:
        return {
            a: {
                "cap": self.budgets.cap(a),
                "settled": self._tot[a, "settled"],
                "inflight": self._tot[a, "inflight"],
                "committed": self._tot[a, "committed"],
                "new": self._tot[a, "new"],
            }
            for a in ACCOUNTS
        }

    def by_purpose(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for e in self.entries.values():
            if e.state == "settled":
                out[e.purpose] = out.get(e.purpose, 0.0) + e.amount
        return out


def finite_or_none(x: float) -> float | None:
    return None if x == inf else x
