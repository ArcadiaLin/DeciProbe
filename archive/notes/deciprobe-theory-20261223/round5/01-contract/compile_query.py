"""Public inputs for the finite planning language. No observation backend."""

from collections.abc import Callable
from dataclasses import dataclass

from generate import generate
from optimizer import _laws
from physical import Bill, Feedback, Missing, ordered

from .contract import Contract
from .coordinates import Coordinates
from .dependencies import validate as validate_dependencies
from .graph import Model, UnknownAction
from .guards import Board, Stock, regular
from .running import _observation
from .stats import Catalog, Source


@dataclass(frozen=True)
class Capabilities:
    version: str
    tiers: tuple[int, ...]
    width: int
    admit: Callable  # authorized physical availability, before outcome
    price: Callable  # hard per-request ceilings, after fixing the wave
    hard: bool
    layouts: tuple = ()
    extra: tuple = ()
    anchors: tuple = ()
    guaranteed: frozenset[str] = frozenset()
    shape: Callable = regular
    probes: frozenset[str] = frozenset()
    probe_cap: int | None = None
    derive: Callable | None = None  # additional layouts from the public prefix alone
    choice_error: object = 0  # explicit absolute tolerance on an S2 probability sum

    def __post_init__(self):
        for name in ("tiers", "layouts", "extra", "anchors"):
            object.__setattr__(self, name, ordered(getattr(self, name)))
        for name in ("guaranteed", "probes"):
            entries = getattr(self, name)
            if type(entries) not in (set, frozenset, tuple, list) or any(
                type(k) is not str or not k.strip() for k in entries
            ):
                raise ValueError("declare sets of explicit request keys")
            object.__setattr__(self, name, frozenset(entries))

    def bind(self, contract: Contract):
        validate_dependencies(contract, self)

        def offers(state):
            # Do not call admit or disclose failed keys for a locked layout.
            layouts = self.layouts
            if self.derive:
                layouts += ordered(self.derive(state))
            paid = state.paid

            def unlocked(request):
                return all(paid.get(k) for k in request.needs) and all(
                    k in paid and paid[k] == v for k, v in request.when
                )

            missing = []

            def admit(r):
                status = self.admit(r)
                if status == "UNOBSERVED":
                    missing.append((r.key, r.kind))
                return status

            active = tuple(layout for layout in layouts if unlocked(layout))
            registry = generate(
                contract.domain,
                self.tiers,
                active,
                admit=admit,
                extra=tuple(r for r in self.extra if unlocked(r)),
                anchors=self.anchors,
            )
            return Stock(registry, self.guaranteed, tuple(missing))

        return Board(
            contract,
            self.version,
            self.width,
            offers,
            self.price,
            self.hard,
            self.shape,
            self.probes,
            self.probe_cap,
            choice_error=self.choice_error,
            closed_menu=self.derive is None
            and all(not r.needs and not r.when for r in self.extra + self.layouts),
        )


@dataclass(frozen=True)
class Hypotheses:
    """Static hypothetical rows plus optional affine restrictions on model weights.

    The adapter binds a frozen scope and device version. Static readouts are a
    sublanguage. For history-dependent or dynamic outcomes use Model directly.
    """

    source: Source
    rows: tuple
    protocol: str
    version: str
    complete: bool
    exact_prices: bool
    settle: Callable | None = None
    summaries: tuple | None = None

    def __post_init__(self):
        object.__setattr__(self, "rows", ordered(self.rows))
        if self.summaries is not None:
            rows = tuple((ordered(v), lo, hi) for v, lo, hi in ordered(self.summaries))
            object.__setattr__(self, "summaries", rows)

    def bind(self, board):
        if type(self.exact_prices) is not bool:
            raise ValueError("explicit price convention required")
        if self.summaries is not None and self.source.kind != "envelope":
            raise Missing("explicit mixtures and moment constraints need an envelope source")
        if self.exact_prices is not True and self.settle is None:
            raise Missing("B2 ceilings alone do not specify the realized cost law")
        if self.exact_prices is True and self.settle is not None:
            raise ValueError("declare exact prices or a settlement law")
        rows, vertices, by_row = _laws(self.rows, self.summaries)
        axes = None if vertices is None else Coordinates(vertices, self.summaries, by_row)
        catalog = Catalog(self.source, tuple(w.mass for w in rows))
        # Validate static declarations on all currently known keys even if the price,
        # language or work limit happens to exclude a contradictory request.
        f = board.frame()
        c = board.contract
        declared = []
        for row in rows:
            if len(row.truth) != c.n:
                raise ValueError("reference vector and domain disagree")
            items = []
            for key, raw in row.reads.items():
                r = f.spec.get(key)
                if r is None:
                    continue  # locked or unavailable, no request identity is inferred
                if not _observation(r, raw, key in f.good, board.choice_error):
                    raise Missing("B2 invalid static readout or failure of a guaranteed request")
                if r.kind == "S0" and r.tier == c.ref:
                    i = r.ids[0]
                    bit = int(c.mapped(c.ref, i, raw[0])) if raw else None
                    if bit is not None and bit != row.truth[i]:
                        raise Missing("B2 static reference conflicts with the declared layout")
                    items.append((key, bit))
            declared.append(tuple(items))

        def predict(i, f, wave):
            row = rows[i]
            if not set(wave.keys) <= row.reads.keys():
                raise UnknownAction(k for k in wave.keys if k not in row.reads)
            observations = tuple(row.reads[k] for k in wave.keys)
            bill = (
                board.quote(f, wave)
                if self.exact_prices
                else self.settle(f, wave, observations, row.mode)
            )
            if type(bill) is not Bill:
                raise Missing("B2 settlement must declare each account separately")
            return Feedback(observations, bill)

        return Model(
            catalog,
            tuple(w.truth for w in rows),
            predict,
            self.protocol,
            self.version,
            self.complete,
            at_quote=self.exact_prices,
            declared_reference=tuple(declared),
            axes=axes,
        )
