from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from ..contracts import Candidate, Decision


class ViewProvider(Protocol):
    def provide(self, candidate: Candidate, tier: str, catalog): ...


class RawTextView:
    def provide(self, candidate, tier, catalog):
        return candidate.text


class ScoreVecView:
    def provide(self, candidate, tier, catalog):
        return tuple(
            catalog.entities[tier, key]
            for key in dict.fromkeys(candidate.entities)
            if catalog.entities[tier, key].key not in catalog.paid
        )


@dataclass(frozen=True)
class ResolvedRuleView:
    rule: Callable[[Candidate], bool | None]
    evidence: str

    def provide(self, candidate, tier, catalog):
        result = self.rule(candidate)
        if result is None:
            return None
        if type(result) is not bool or not self.evidence:
            raise ValueError("missing rule evidence")
        return Decision(candidate.candidate_id, float(result), "rule", (self.evidence,))
