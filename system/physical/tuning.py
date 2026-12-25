"""Query-local CPU replay of GPU-second execution and tuning accounts.

The immutable parent contract retains the original caps. The terminal compiler
gets only the clauses it understands. All dispatches go through the live book.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from math import inf, isfinite, nextafter

from system.contract.compiler import Contract, Problem, UnsupportedContract, compile_contract


def exact(x) -> Fraction:
    """Use the value actually quoted, including the exact bits of binary64 tariffs."""
    if isinstance(x, bool) or not isinstance(x, (int, float, Fraction)):
        raise TypeError("require a finite numeric amount")
    if isinstance(x, float) and not isfinite(x):
        raise ValueError("nonfinite amount")
    return Fraction(x)


def nonnegative(x) -> Fraction:
    value = exact(x)
    if value < 0:
        raise ValueError("negative amount")
    return value


def affordable(amount: Fraction) -> float:
    """A safe input to the fixed-queue DP, including at a one-ulp boundary."""
    x = float(amount)
    return nextafter(x, -inf) if x > amount else x


@dataclass(frozen=True)
class LocalProblem:
    contract: Contract
    terminal: Problem

    def accounts(self) -> LocalAccounts:
        return LocalAccounts(self.contract.query.budgets)


def compile_local(contract: Contract) -> LocalProblem:
    q = contract.query
    b = q.budgets
    _validate(b)
    fixed = replace(b, tune=0.0, release_unused_tune=False)
    terminal = compile_contract(replace(contract, query=replace(q, budgets=fixed)))
    return LocalProblem(replace(contract, query=replace(terminal.query, budgets=b)), terminal)


def _validate(b):
    if b.part or b.audit or any(b.unit(a) != "gpu_s" for a in ("exec", "tune")):
        raise UnsupportedContract("local execution and tuning require GPU seconds only")
    if not isfinite(b.exec) or not isfinite(b.tune):
        raise ValueError("require finite local caps")
    for pool in b.pools:
        if len(set(pool.accounts)) != len(pool.accounts):
            raise ValueError("duplicate account in a pool")


class LocalAccounts:
    """Reserve, then pay up to the quote, including failure. No cross-run state."""

    def __init__(self, budgets):
        _validate(budgets)
        self.original = budgets
        self.caps = {a: exact(budgets.cap(a)) for a in ("exec", "tune")}
        self.used = dict.fromkeys(self.caps, Fraction())
        self.settled = self.used.copy()
        self.holds: dict[str, tuple[str, Fraction]] = {}
        self._keys = set()
        self.refund = Fraction()
        self.tuning_closed = False
        self.overrun = False

    def available(self, account: str) -> Fraction:
        room = self.caps[account] - self.used[account]
        for p in self.original.pools:
            if account in p.accounts and isfinite(p.cap):
                room = min(room, exact(p.cap) - sum(self.used.get(a, 0) for a in p.accounts))
        return room

    def reserve(self, key: str, account: str, maximum) -> None:
        amount = nonnegative(maximum)
        if not key or key in self._keys or account not in self.caps:
            raise ValueError("duplicate or invalid reservation")
        if self.overrun or (self.tuning_closed and account == "tune"):
            raise RuntimeError("closed account")
        if amount > self.available(account):
            raise ValueError("reservation exceeds hard cap")
        self.used[account] += amount
        self.holds[key] = account, amount
        self._keys.add(key)

    def settle(self, key: str, actual) -> None:
        amount = nonnegative(actual)
        if key not in self.holds:
            raise ValueError("no matching reservation")
        account, hold = self.holds.pop(key)
        self.used[account] += amount - hold
        self.settled[account] += amount
        if amount > hold:
            self.overrun = True
            raise RuntimeError("backend exceeded its quote, charge recorded")

    def close_tuning(self) -> Fraction:
        if self.tuning_closed or not self.original.release_unused_tune:
            self.tuning_closed = True
            return Fraction()
        self.tuning_closed = True
        self.refund = max(Fraction(), self.caps["tune"] - self.used["tune"])
        self.caps["tune"] -= self.refund
        self.caps["exec"] += self.refund
        return self.refund
