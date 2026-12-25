"""Register an explicitly authorized, whole-Join S4 policy for offline replay.

Only ScoreOption is public to the optimizer. The host keeps the corresponding
ScoreReader until dispatch. A registration binds one contract, role, tariff,
ordered candidate domain and tier. A restricted view can drop unrelated tiers.
The host attests that the named fingerprints implement the declared predicate
and that its read callback addresses those requests in the declared split.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from math import isfinite
from types import MappingProxyType

import numpy as np

from system.contract.compiler import Problem, UnsupportedContract
from system.contract.query import Budgets
from system.dm.records import ActionSpec, Observation
from system.physical.hardware_cost import HardwareCostSurface
from system.physical.menu import Menu, compile_query, ns
from system.physical.prefix_cost import prices_ns
from system.physical.waves import Prices

from .score_primitive import Pair, ScoreClause, ScoreMap, ScoreSession, ScoreTerms
from .session import Frozen, Wave

Read = Callable[[tuple[ActionSpec, ...]], tuple[Observation, ...]]


class ScoreExecutionError(ValueError):
    """A replay failure after dispatch still has a bill and no valid freeze."""

    def __init__(self, reason: str, waves: list[Wave]):
        super().__init__(reason)
        self.waves = tuple(waves)
        self.spent = sum(w.fee for w in waves)


class _Nanoseconds(Budgets):
    """Preserve integer caps when the legacy replay ledger asks for a float."""

    def cap(self, account):
        return getattr(self, account)


def _physical(problem: Problem) -> Problem:
    # No transfers or purchases outside exec. Its effective cap already
    # intersects every shared pool. Carry the quality test on the whole
    # program in execute(), before any read. The primitive only schedules it.
    q = replace(problem.query, budgets=_Nanoseconds(exec=ns(problem.cap)), epsilon_ref=None)
    return compile_query(replace(problem.contract, query=q, objective="max_utility_under_budget"))


def _no_read(batch):
    raise RuntimeError("quotation cannot read a receipt")


@dataclass(frozen=True, slots=True, eq=False)
class ScoreOption:
    """Public manifest. S4 wave indices refer to entities, S0 to menu.keys.

    In Frozen, judged counts successful S0 repairs and closed counts pairs
    resolved by authorized composite evidence, including eligible positives.
    Neither a missing response nor an unattempted repair counts as coverage.
    """

    name: str
    tier: int
    clause: ScoreClause
    score_map: ScoreMap
    terms: ScoreTerms
    repair_limit: int
    calibration: bool
    surface_version: str
    _problem: Problem
    _origin: np.ndarray = field(repr=False)
    _pairs: Mapping[str, Pair] = field(repr=False)
    _scores: Mapping[str, ActionSpec] = field(repr=False)
    _prices: Mapping[tuple[str, int], tuple[int, ...]] = field(repr=False)

    @property
    def tiers(self) -> tuple[int, ...]:
        return (self.tier,)

    @property
    def entities(self) -> tuple[str, ...]:
        return tuple(self._scores)

    @property
    def policy_key(self) -> tuple:
        """Match a calibration program to a separate deployment registration."""
        return (
            self.name,
            self.tier,
            self.clause,
            self.score_map,
            self.terms,
            "all" if self.repair_limit == len(self._pairs) else self.repair_limit,
            self.surface_version,
        )

    def validate(self, problem: Problem, menu: Menu) -> None:
        if self._problem != problem or compile_query(problem.contract) != problem:
            raise ValueError("changed S4 query contract or budget")
        if (
            problem.query.op != "join"
            or problem.contract.risk != "expected"
            or not problem.may_close
            or problem.contract.evidence != "any_direct"
            or not self.clause.accept_composed
        ):
            raise UnsupportedContract("S4 requires an authorized composite-evidence Join")
        if self.tier not in menu.tiers or menu.tier_names[self.tier] != self.score_map.tier:
            raise ValueError("disabled or changed score tier")
        if (
            self.score_map.clause != self.clause
            or self.score_map.reference != problem.query.reference
            or self.score_map.disagreement > self.terms.maximum_disagreement
        ):
            raise ValueError("unqualified score mapping")
        if type(self.repair_limit) is not int or not 0 <= self.repair_limit <= menu.n:
            raise ValueError("invalid repair limit")
        if problem.full and self.repair_limit != menu.n:
            raise UnsupportedContract("logical coverage needs full repair capacity")
        # Menu.restrict shares the original tariff storage. This additional
        # identity guard rejects a foreign replay with coincidentally equal IDs.
        if (
            menu.costs[self.tier] is not self._origin
            or menu.keys != tuple(self._pairs)
            or menu.entities != tuple((p.left, p.right) for p in self._pairs.values())
        ):
            raise ValueError("changed S4 candidate domain or ordered endpoints")
        direct = [self._prices["S0", p.direct.tokens] for p in self._pairs.values()]
        if not np.array_equal(menu.costs[self.tier], direct):
            raise ValueError("S0 tariff mismatch")

    def _session(self, read: Read) -> ScoreSession:
        def quote(tier, kind, tokens, width):
            if tier != self.score_map.tier:
                raise ValueError("unregistered replay tier")
            return self._prices[kind, tokens][width - 1]

        return ScoreSession(
            _physical(self._problem), self.clause, self.score_map, self.terms, Prices(quote), read
        )

    def reserve(self, problem: Problem, menu: Menu) -> int:
        """Return the whole-policy hold in ns, even if it exceeds the current cap."""
        self.validate(problem, menu)
        quote = self._session(_no_read).quote(self._pairs, self._scores, self.repair_limit)
        return int(quote.total)

    def execute(
        self,
        problem: Problem,
        menu: Menu,
        *,
        read: ScoreReader,
        forecast: float | None,
        calibration: bool = False,
    ) -> Frozen:
        if not isinstance(read, ScoreReader) or not read.matches(self):
            raise ValueError("missing or foreign S4 reader")
        if calibration is not self.calibration:
            raise ValueError("wrong S4 calibration role")
        hold = self.reserve(problem, menu)
        if hold > ns(problem.cap):
            raise ValueError("unfunded S4 program")
        if forecast is not None and (
            isinstance(forecast, (bool, np.bool_)) or not isfinite(forecast) or forecast < 0
        ):
            raise ValueError("invalid S4 policy loss forecast")
        if problem.query.has_floor and not calibration:
            margin = problem.margin(forecast)
            if margin is None or margin < 0:
                raise ValueError("missing ex ante qualification for S4")

        waves = []
        pair_index = {k: i for i, k in enumerate(menu.keys)}
        entity_index = {k: i for i, k in enumerate(self.entities)}
        spent = 0

        def paid(batch):
            nonlocal spent
            kind = batch[0].kind
            fee = sum(self._prices[kind, a.tokens][len(batch) - 1] for a in batch)
            if spent + fee > hold:
                raise ValueError("wave exceeded S4 reserve")
            if kind == "S4":
                ids = tuple(entity_index[a.entity_key] for a in batch)
                purpose = "score"
            else:
                ids = tuple(pair_index[a.members[0]] for a in batch)
                purpose = "repair"
            spent += fee
            waves.append(Wave(kind, self.tier, purpose, ids, fee, hold - spent))
            return read._fetch(self, batch)

        session = self._session(paid)
        try:
            session.extend(self._pairs, self._scores, self.repair_limit)
            frozen = session.freeze(menu.keys)
            if not frozen["complete"] or frozen["unprocessed"]:
                raise ValueError("incomplete mandatory S4 coverage")
            if frozen["gpu_s"] != spent:
                raise ValueError("inconsistent S4 replay ledger")
        except Exception as exc:
            raise ScoreExecutionError(str(exc), waves) from exc

        composed = tuple(
            pair_index[k] for k, (reason, _) in session.evidence.items() if reason == "composed"
        )
        unresolved = {pair_index[k]: v for k, v in frozen["unresolved"].items()}
        events = (
            {
                "kind": "score_scope",
                "after": 0,
                "name": self.name,
                "hold": hold,
                "surface": self.surface_version,
                "protocol": self.clause.protocol,
                "predicate": self.clause.predicate,
                "calibration": self.score_map.provenance,
                "entities": self.entities,
            },
            {
                "kind": "score_completion",
                "after": len(waves),
                "composed": composed,
                "unresolved": unresolved,
                "released": hold - spent,
            },
        )
        return Frozen(
            tuple(pair_index[k] for k in frozen["returned"]),
            "score_partial" if unresolved else "score_complete",
            spent,
            0,
            len(session.evidence) - len(composed),
            len(composed),
            forecast,
            tuple(waves),
            events,
        )


class ScoreReader:
    """Host-only endpoint. A bare reader conveys no execution authority."""

    __slots__ = ("__owner", "__source")

    def __init__(self, read: Read):
        self.__owner = None
        self.__source = read

    @classmethod
    def _registered(cls, option: ScoreOption, read: Read) -> ScoreReader:
        endpoint = cls(read)
        endpoint.__owner = option
        return endpoint

    def matches(self, option: ScoreOption) -> bool:
        return self.__owner is option

    def _fetch(self, option, batch):
        if not self.matches(option):
            raise ValueError("wrong S4 registration")
        return self.__source(batch)


def register_score(
    problem: Problem,
    menu: Menu,
    *,
    name: str,
    clause: ScoreClause,
    score_map: ScoreMap,
    terms: ScoreTerms,
    pairs: Mapping[str, Pair],
    scores: Mapping[str, ActionSpec],
    repair_limit: int,
    surface: HardwareCostSurface,
    read: Read,
    calibration: bool = False,
) -> tuple[ScoreOption, ScoreReader]:
    """Bind all physical request identities without calling the replay backend.

    The same policy needs separate registrations on calibration and deployment
    domains. The repair queue uses menu order. S4 purchases each endpoint once.
    """
    if not isinstance(clause, ScoreClause) or not isinstance(score_map, ScoreMap):
        raise TypeError("explicit clause and calibrated score map required")
    if not isinstance(terms, ScoreTerms) or not isinstance(surface, HardwareCostSurface):
        raise TypeError("explicit S4 terms and hardware surface required")
    if not surface.version or score_map.tier not in surface.tables:
        raise ValueError("missing S4 tariff")
    if not callable(read) or type(calibration) is not bool:
        raise ValueError("missing S4 backend or invalid role")
    if not isinstance(name, str) or not name.removeprefix("S4/").strip():
        raise ValueError("missing S4 program name")
    if score_map.tier not in menu.tier_names:
        raise ValueError("unknown score tier")
    tier = menu.tier_names.index(score_map.tier)
    if tier not in menu.tiers:
        raise ValueError("disabled score tier")
    if set(pairs) != set(menu.keys):
        raise ValueError("missing or foreign candidate pairs")
    ordered = {k: pairs[k] for k in menu.keys}
    needed = {e for pair in ordered.values() for e in (pair.left, pair.right)}
    if set(scores) != needed:
        raise ValueError("missing or foreign entity requests")
    entities = {k: scores[k] for k in sorted(needed)}
    prices = {}
    for kind, requests in (("S0", [p.direct for p in ordered.values()]), ("S4", entities.values())):
        if any(type(a.tokens) is not int for a in requests):
            raise ValueError("invalid token count")
        lengths = np.array(sorted({a.tokens for a in requests}), dtype=np.int64)
        matrix = prices_ns(surface, score_map.tier, kind, lengths)
        for tok, row in zip(lengths, matrix, strict=True):
            prices[kind, int(tok)] = tuple(row.tolist())
    option = ScoreOption(
        "S4/" + name.removeprefix("S4/"),
        tier,
        clause,
        score_map,
        terms,
        repair_limit,
        calibration,
        surface.version,
        problem,
        menu.costs[tier],
        MappingProxyType(ordered),
        MappingProxyType(entities),
        MappingProxyType(prices),
    )
    # ScoreSession.quote also checks all physical keys, fingerprints and scopes.
    option.reserve(problem, menu)
    return option, ScoreReader._registered(option, read)
