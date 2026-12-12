"""Equivalence and strict partial-order closure with support tracking and conflict rollback (§3.3)."""

import hashlib
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

from ..contracts import Decision

RelationKind = Literal["equivalence", "strict_order"]


def _normalize_pair_map(
    raw: Mapping[str, tuple[str, str]] | list | tuple,
) -> tuple[tuple[str, tuple[str, str]], ...]:
    items = raw.items() if isinstance(raw, Mapping) else raw
    normalized: list[tuple[str, tuple[str, str]]] = []
    seen: set[str] = set()
    for cid_raw, pair_raw in items:
        cid = str(cid_raw)
        if cid in seen:
            raise ValueError(f"duplicate candidate_id in pair_map: {cid}")
        if not isinstance(pair_raw, (tuple, list)) or len(pair_raw) != 2:
            raise ValueError(f"pair_map[{cid!r}] must be a (left_entity, right_entity) pair")
        left, right = str(pair_raw[0]), str(pair_raw[1])
        if not left or not right:
            raise ValueError(f"pair_map[{cid!r}] contains empty entity id")
        seen.add(cid)
        normalized.append((cid, (left, right)))
    return tuple(sorted(normalized, key=lambda item: item[0]))


@dataclass(frozen=True)
class ClosureSpec:
    """Configuration for equivalence or strict partial-order closure over candidate entity pairs."""

    kind: RelationKind
    pair_map: Mapping[str, tuple[str, str]] | tuple[tuple[str, tuple[str, str]], ...]
    pos_threshold: float = 0.95
    neg_threshold: float = 0.05
    basis: str = ""
    allowed_tiers: tuple[str, ...] | None = None
    repair_tier: str | None = None
    recompute_on_conflict: bool = True

    def __post_init__(self):
        if self.kind not in ("equivalence", "strict_order"):
            raise ValueError(f"unknown relation kind {self.kind!r}")
        if (
            not 0.0 <= self.neg_threshold < self.pos_threshold <= 1.0
            or self.pos_threshold <= 0.5
            or self.neg_threshold >= 0.5
        ):
            raise ValueError("closure thresholds must satisfy 0 <= neg < 0.5 < pos <= 1")
        norm = _normalize_pair_map(self.pair_map)
        object.__setattr__(self, "pair_map", norm)
        if self.allowed_tiers is not None and not isinstance(self.allowed_tiers, tuple):
            object.__setattr__(self, "allowed_tiers", tuple(self.allowed_tiers))

    def pair_dict(self) -> dict[str, tuple[str, str]]:
        return dict(self.pair_map)


@dataclass(frozen=True)
class ClosureConflict:
    wave: int
    trigger_key: str
    support_keys: tuple[str, ...]
    rolled_back: tuple[str, ...]
    reason: str


@dataclass
class RelationClosureEngine:
    """Incremental direct-S0 closure engine with minimal support chains and conflict circuit break."""

    spec: ClosureSpec
    halted: bool = False
    processed_s0_keys: set[str] = field(default_factory=set)
    pos_edges_count: int = 0
    neg_edges_count: int = 0
    inferred_pos_count: int = 0
    inferred_neg_count: int = 0
    rolled_back_count: int = 0
    conflicts: list[ClosureConflict] = field(default_factory=list)
    _pair_by_cid: dict[str, tuple[str, str]] = field(init=False, default_factory=dict)
    _cids_by_pair: dict[tuple[str, str], list[str]] = field(init=False, default_factory=dict)
    _eq_adj: dict[str, list[tuple[str, str]]] = field(init=False, default_factory=dict)
    _eq_neg_bridges: list[tuple[str, str, str]] = field(init=False, default_factory=list)
    _ord_adj: dict[str, list[tuple[str, str]]] = field(init=False, default_factory=dict)
    _ord_neg_obs: dict[tuple[str, str], str] = field(init=False, default_factory=dict)

    def __post_init__(self):
        self._pair_by_cid = self.spec.pair_dict()
        for cid, pair in self.spec.pair_map:
            self._cids_by_pair.setdefault(pair, []).append(cid)

    @property
    def source_tag(self) -> str:
        return f"closure:{self.spec.kind}"

    def validate_candidates(self, candidates: Mapping[str, object]) -> None:
        unknown = [cid for cid in self._pair_by_cid if cid not in candidates]
        if unknown:
            raise ValueError(f"closure pair_map references unknown candidates: {unknown[:5]}")

    def _bfs_path(
        self, adj: dict[str, list[tuple[str, str]]], src: str, dst: str
    ) -> tuple[str, ...] | None:
        if src == dst:
            return ()
        if src not in adj:
            return None
        visited = {src}
        queue: deque[tuple[str, tuple[str, ...]]] = deque([(src, ())])
        while queue:
            node, keys = queue.popleft()
            for nxt, edge_key in adj.get(node, ()):
                if nxt == dst:
                    return tuple(sorted(set(keys) | {edge_key}))
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append((nxt, (*keys, edge_key)))
        return None

    def _pending_cids(self, state) -> set[str]:
        return {act.members[0] for act in state.pending.values() if act.members}

    def _rollback_affected(
        self, state, conflict_keys: tuple[str, ...], wave: int, trigger_key: str, reason: str
    ) -> tuple[str, ...]:
        self.halted = True
        affected_cids: set[str] = set()
        for k in conflict_keys:
            affected_cids.update(state.affected(k))
        # Also catch any closure inference sharing any dependency with conflict_keys
        conflict_set = set(conflict_keys)
        for cid, dec in state.decisions.items():
            if dec.source == self.source_tag and conflict_set.intersection(dec.dependencies):
                affected_cids.add(cid)

        rolled: list[str] = []
        for cid in sorted(affected_cids):
            dec = state.decisions[cid]
            if dec.source != self.source_tag:
                continue
            prior_p = state.candidates[cid].prior
            trig = tuple(sorted(set(dec.dependencies) | {trigger_key}))
            state.update(Decision(cid, prior_p, "prior", (), True, trig))
            rolled.append(cid)
        self.rolled_back_count += len(rolled)
        rolled_tuple = tuple(rolled)
        self.conflicts.append(
            ClosureConflict(wave, trigger_key, conflict_keys, rolled_tuple, reason)
        )
        return rolled_tuple

    def rollback_all_unverified(self, state, trigger_keys: tuple[str, ...] = ()) -> tuple[str, ...]:
        """Roll back all remaining closure-inferred decisions (e.g. on spot-audit circuit break)."""
        self.halted = True
        rolled: list[str] = []
        for cid in sorted(state.decisions):
            dec = state.decisions[cid]
            if dec.source != self.source_tag:
                continue
            prior_p = state.candidates[cid].prior
            trig = tuple(sorted(set(dec.dependencies) | set(trigger_keys)))
            state.update(Decision(cid, prior_p, "prior", (), True, trig))
            rolled.append(cid)
        self.rolled_back_count += len(rolled)
        return tuple(rolled)

    def _ingest_equivalence_edge(
        self, state, u: str, v: str, prob: float, s0_key: str, wave: int
    ) -> tuple[str, ...] | None:
        if prob >= self.spec.pos_threshold:
            self.pos_edges_count += 1
            for a, b, neg_key in self._eq_neg_bridges:
                p_ua = self._bfs_path(self._eq_adj, u, a)
                p_vb = self._bfs_path(self._eq_adj, v, b)
                if p_ua is not None and p_vb is not None:
                    ck = tuple(sorted(set(p_ua) | set(p_vb) | {s0_key, neg_key}))
                    return self._rollback_affected(
                        state, ck, wave, s0_key, "equivalence positive/negative bridge conflict"
                    )
                p_ub = self._bfs_path(self._eq_adj, u, b)
                p_va = self._bfs_path(self._eq_adj, v, a)
                if p_ub is not None and p_va is not None:
                    ck = tuple(sorted(set(p_ub) | set(p_va) | {s0_key, neg_key}))
                    return self._rollback_affected(
                        state, ck, wave, s0_key, "equivalence positive/negative bridge conflict"
                    )
            if u != v and self._bfs_path(self._eq_adj, u, v) is None:
                self._eq_adj.setdefault(u, []).append((v, s0_key))
                self._eq_adj.setdefault(v, []).append((u, s0_key))
        elif prob <= self.spec.neg_threshold:
            self.neg_edges_count += 1
            if u == v:
                return self._rollback_affected(
                    state, (s0_key,), wave, s0_key, "equivalence irreflexive negative self-pair"
                )
            existing = self._bfs_path(self._eq_adj, u, v)
            if existing is not None:
                ck = tuple(sorted(set(existing) | {s0_key}))
                return self._rollback_affected(
                    state, ck, wave, s0_key, "equivalence intra-cluster negative edge conflict"
                )
            self._eq_neg_bridges.append((u, v, s0_key))
        return None

    def _ingest_strict_order_edge(
        self, state, u: str, v: str, prob: float, s0_key: str, wave: int
    ) -> tuple[str, ...] | None:
        if prob >= self.spec.pos_threshold:
            self.pos_edges_count += 1
            if u == v:
                return self._rollback_affected(
                    state, (s0_key,), wave, s0_key, "strict_order irreflexivity conflict"
                )
            rev = self._bfs_path(self._ord_adj, v, u)
            if rev is not None:
                ck = tuple(sorted(set(rev) | {s0_key}))
                return self._rollback_affected(
                    state, ck, wave, s0_key, "strict_order cycle detected"
                )
            for (a, b), neg_key in self._ord_neg_obs.items():
                p_au = self._bfs_path(self._ord_adj, a, u)
                p_vb = self._bfs_path(self._ord_adj, v, b)
                if p_au is not None and p_vb is not None:
                    ck = tuple(sorted(set(p_au) | set(p_vb) | {s0_key, neg_key}))
                    return self._rollback_affected(
                        state, ck, wave, s0_key, "strict_order contradicts direct negative S0"
                    )
            self._ord_adj.setdefault(u, []).append((v, s0_key))
        elif prob <= self.spec.neg_threshold:
            self.neg_edges_count += 1
            if u != v:
                fwd = self._bfs_path(self._ord_adj, u, v)
                if fwd is not None:
                    ck = tuple(sorted(set(fwd) | {s0_key}))
                    return self._rollback_affected(
                        state, ck, wave, s0_key, "strict_order negative contradicts positive chain"
                    )
            self._ord_neg_obs.setdefault((u, v), s0_key)
        return None

    def apply_wave(self, state, catalog, wave: int) -> tuple[str, ...]:
        """Ingest newly paid direct high-confidence S0 edges; infer closure or roll back on conflict."""
        if self.halted:
            return ()

        # Collect newly settled direct S0 decisions on mapped candidate pairs in deterministic order
        new_direct: list[tuple[str, tuple[str, str], float, str]] = []
        for cid, pair in self.spec.pair_map:
            dec = state.decisions.get(cid)
            if dec is None or dec.source != "S0" or dec.probability is None or not dec.eligible:
                continue
            if len(dec.dependencies) != 1:
                continue
            s0_key = dec.dependencies[0]
            if s0_key in self.processed_s0_keys:
                continue
            act = catalog.actions.get(s0_key)
            if act is None or act.kind != "S0":
                continue
            if self.spec.allowed_tiers is not None and act.tier not in self.spec.allowed_tiers:
                continue
            self.processed_s0_keys.add(s0_key)
            new_direct.append((cid, pair, float(dec.probability), s0_key))

        for _cid, (u, v), prob, s0_key in new_direct:
            if self.spec.kind == "equivalence":
                rolled = self._ingest_equivalence_edge(state, u, v, prob, s0_key, wave)
            else:
                rolled = self._ingest_strict_order_edge(state, u, v, prob, s0_key, wave)
            if rolled is not None:
                return rolled

        if self.halted:
            return ()

        # Index negative bridges by equivalence components once per wave.
        roots = {}

        def root(x):
            while x in roots:
                x = roots[x]
            return x

        for a, neighbors in self._eq_adj.items():
            for b, _ in neighbors:
                if root(a) != root(b):
                    roots[root(b)] = root(a)
        bridges = {}
        for a, b, key in self._eq_neg_bridges:
            bridges.setdefault(frozenset((root(a), root(b))), []).append((a, b, key))
        pending_cids = self._pending_cids(state)
        for cid, (u, v) in self.spec.pair_map:
            cur = state.decisions[cid]
            if cur.source in ("S0", "rule", "invalid") or cid in pending_cids:
                continue
            inferred: tuple[float, tuple[str, ...]] | None = None
            if self.spec.kind == "equivalence":
                if u != v:
                    pos_sup = self._bfs_path(self._eq_adj, u, v)
                    if pos_sup:
                        inferred = (1.0, pos_sup)
                if inferred is None:
                    best_neg: tuple[str, ...] | None = None
                    for a, b, neg_key in bridges.get(frozenset((root(u), root(v))), ()):
                        p1 = self._bfs_path(self._eq_adj, u, a)
                        p2 = self._bfs_path(self._eq_adj, v, b)
                        if p1 is not None and p2 is not None:
                            cand_sup = tuple(sorted(set(p1) | set(p2) | {neg_key}))
                            if best_neg is None or (len(cand_sup), cand_sup) < (
                                len(best_neg),
                                best_neg,
                            ):
                                best_neg = cand_sup
                        p3 = self._bfs_path(self._eq_adj, u, b)
                        p4 = self._bfs_path(self._eq_adj, v, a)
                        if p3 is not None and p4 is not None:
                            cand_sup = tuple(sorted(set(p3) | set(p4) | {neg_key}))
                            if best_neg is None or (len(cand_sup), cand_sup) < (
                                len(best_neg),
                                best_neg,
                            ):
                                best_neg = cand_sup
                    if best_neg:
                        inferred = (0.0, best_neg)
            else:
                if u != v:
                    fwd_sup = self._bfs_path(self._ord_adj, u, v)
                    if fwd_sup:
                        inferred = (1.0, fwd_sup)
                    else:
                        rev_sup = self._bfs_path(self._ord_adj, v, u)
                        if rev_sup:
                            inferred = (0.0, rev_sup)

            if inferred is None:
                continue
            inf_prob, sup_keys = inferred
            if (
                cur.source == self.source_tag
                and cur.probability == inf_prob
                and cur.dependencies == sup_keys
            ):
                continue
            if cur.source != self.source_tag:
                if inf_prob == 1.0:
                    self.inferred_pos_count += 1
                else:
                    self.inferred_neg_count += 1
            state.update(Decision(cid, inf_prob, self.source_tag, sup_keys, True, sup_keys))

        return ()

    def sample_probe_triples(self, seed: int) -> list[tuple[str, str, str]]:
        """Deterministically enumerate (ab_cid, bc_cid, ac_cid) triples for transitivity probing."""
        outgoing: dict[str, list[tuple[str, str]]] = {}
        for cid, (u, v) in self.spec.pair_map:
            if u != v:
                outgoing.setdefault(u, []).append((v, cid))
        triples: list[tuple[str, str, str]] = []
        seen_triples: set[tuple[str, str, str]] = set()
        for cid_ab, (u, v) in self.spec.pair_map:
            if u == v:
                continue
            for w, cid_bc in outgoing.get(v, ()):
                if w in (u, v):
                    continue
                target_cids = list(self._cids_by_pair.get((u, w), ()))
                if self.spec.kind == "equivalence":
                    for sym_cid in self._cids_by_pair.get((w, u), ()):
                        if sym_cid not in target_cids:
                            target_cids.append(sym_cid)
                for cid_ac in target_cids:
                    t_key = (cid_ab, cid_bc, cid_ac)
                    if t_key not in seen_triples:
                        seen_triples.add(t_key)
                        triples.append(t_key)
        # Also include symmetric (u,v)-(v,u) pairs if no 3-entity triples or after triples
        for cid_uv, (u, v) in self.spec.pair_map:
            if u == v:
                continue
            for cid_vu in self._cids_by_pair.get((v, u), ()):
                if cid_uv < cid_vu:
                    triples.append((cid_uv, cid_uv, cid_vu))

        def rank(t: tuple[str, str, str]) -> bytes:
            return hashlib.sha256(f"closure_probe|{seed}|{t[0]}|{t[1]}|{t[2]}".encode()).digest()

        return sorted(triples, key=rank)

    def summary(self, *, admitted: bool) -> dict[str, object]:
        return {
            "kind": self.spec.kind,
            "admitted": admitted,
            "halted": self.halted,
            "pos_threshold": self.spec.pos_threshold,
            "neg_threshold": self.spec.neg_threshold,
            "direct_pos_edges": self.pos_edges_count,
            "direct_neg_edges": self.neg_edges_count,
            "inferred_pos": self.inferred_pos_count,
            "inferred_neg": self.inferred_neg_count,
            "rolled_back": self.rolled_back_count,
            "conflicts": [
                {
                    "wave": c.wave,
                    "trigger_key": c.trigger_key,
                    "support_keys": list(c.support_keys),
                    "rolled_back": list(c.rolled_back),
                    "reason": c.reason,
                }
                for c in self.conflicts
            ],
        }
