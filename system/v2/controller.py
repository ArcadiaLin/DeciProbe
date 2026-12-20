"""Layer 3 wave engine of System V2 (§4.3) and the shared execution/accounting/admission path.

The engine owns cross-wave state: the evidence store, the four-account ledger, verification
obligations, bucket statistics, structure online statistics, calibration state and the trace.
A policy (optimizer or baseline) only proposes ranked requests for the next wave; every policy
shares the same reservation, dispatch, settlement, gating and admission rules.

Per wave: (1) honor locked verification obligations, (2) let the policy re-estimate and rank
requests, (3) add tuning anchors from B_tune, (4) reserve under the tail guard and dispatch,
(5) settle, decode, gate, update evidence/statistics and re-select the returned set.
"""

from __future__ import annotations

import heapq
import time
from collections import defaultdict
from dataclasses import dataclass, field
from math import fsum, inf, isfinite, sqrt

import numpy as np

from ..contracts import ActionSpec, group_required_paid_features
from .batching import TailGuard
from .budget import Ledger
from .calibration import AnchorSelector, map_fit, segment_of
from .catalog import Catalog
from .config import Mechanisms, Params, to_dict
from .contract import QueryContract
from .costs import CostModel
from .gates import existence, witness_gate
from .layer1 import Bucket, Scheme, StructOnline, seeded_permutation
from .layer2 import Executor, Request, Result
from .state import EvidenceStore
from .trace import RunResult
from .utility import expected_min_K_M, logit, platt

ANCHOR_COUNT_UNITS = ("anchors", "calls", "count")


@dataclass
class Proposal:
    requests: list[Request] = field(default_factory=list)  # ranked: probes first, then normal
    w: int = 32
    stop: str | None = None
    diag: dict = field(default_factory=dict)


class Engine:
    def __init__(
        self,
        contract: QueryContract,
        catalog: Catalog,
        bundle,
        backend,
        *,
        policy,
        mechanisms: Mechanisms | None = None,
        params: Params | None = None,
        cost_model: CostModel | None = None,
        vault=None,
        bucket_specs: dict | None = None,
        provenance: dict | None = None,
    ):
        t0 = time.process_time()
        self.contract = contract
        self.catalog = catalog
        self.m = mechanisms or Mechanisms()
        self.P = params or Params()
        self.policy = policy
        self.costs = cost_model or CostModel(mode="static")
        self.vault = vault
        self.bucket_specs = dict(bucket_specs or catalog.bucket_specs or {})
        self.provenance = dict(provenance or {})
        self.cands = tuple(c.candidate_id for c in bundle.candidates)
        self.features = {c.candidate_id: dict(c.features) for c in bundle.candidates}
        self.revealed: dict[str, dict[str, float]] = defaultdict(dict)  # paid feature values
        self.materialized: set[str] = set()
        self.actions = {a.key: a for a in bundle.actions}
        self.point: dict[tuple[str, str], ActionSpec] = {}
        for a in bundle.actions:
            if a.kind == "S0":
                self.point[a.tier, a.members[0]] = a
        avail_tiers = {t for t, _ in self.point}
        allowed = self.m.tiers or catalog.tiers
        self.tiers = tuple(t for t in catalog.tiers if t in avail_tiers and t in allowed)
        if not self.tiers:
            raise ValueError("no executable tier")
        self.ref = contract.reference
        cref = catalog.reference
        if (
            cref.get("tie_rule", "ge") != self.ref.tie_rule
            or cref.get("tier") != self.ref.tier
            or float(cref.get("threshold", 0.5)) != self.ref.threshold
            or cref.get("protocol") not in (None, "", self.ref.protocol)
        ):
            raise ValueError(f"catalog reference {cref} does not match the query reference protocol {self.ref.key}")
        fees = getattr(vault, "fees", {}) if vault is not None else {}
        self.paid_feats = {f for f, v in fees.items() if v > 0}
        self.groups_all = [
            a for a in bundle.actions if a.kind in ("S1", "S2") and len(a.members) >= 2
        ]
        self.store = EvidenceStore(self.cands, catalog.tiers, catalog, contract)
        self.ledger = Ledger(contract.budgets)
        self.executor = Executor(backend, catalog.gates)
        self.tail = TailGuard(enabled=self.P.tail_guard, z=self.P.tail_z, prior=tuple(catalog.cost_ratio_prior))
        self._cdir: dict[tuple[str, str], float] = {}
        self.obligations: dict[str, dict] = {}
        self.group_inflight: set[str] = set()
        self.used_groups: set[str] = set()
        self.buckets: dict[str, Bucket] = {}
        self.scheme = Scheme("single")
        self.waves: list[dict] = []
        self.wave = 0
        self.pending_probes: list[dict] = []
        self.unverified: dict[str, str] = {}
        self.unfulfilled: list[dict] = []
        self.map_version = 0
        self.map_fits: dict[tuple[str, str], dict] = {}
        self.anchor_selector = AnchorSelector(contract.A, contract.F, seed=self.P.seed, batch=self.P.anchor_batch)
        self.perm = seeded_permutation(self.cands, self.P.seed)
        self.perm_pos = {c: i for i, c in enumerate(self.perm)}
        self.stop_reason = ""
        self.cpu = 0.0
        self.last_mu = 0.0
        self.last_returned_n = 0
        self.req_meta: dict[str, dict] = {}
        self.dispatched: set[str] = set()
        self.predicted_last: dict = {}
        self.stats = defaultdict(float)
        self.touched_wave: set[str] = set()  # candidates whose state changed in the last wave
        self.dirty: set[str] = set()  # candidates whose re-check valuation may have changed
        self.entity_scores: dict[tuple[str, str], tuple | None] = {}
        self.has_reference = any(t == self.ref.tier for t, _ in self.point)
        ref_costs = [
            min(self.costs.call(a, 1), self.costs.call(a, 64))
            for (t, _), a in self.point.items()
            if t == self.ref.tier and self.costs.dispatchable(a)
        ]
        self._min_ref_cost = min(ref_costs) if ref_costs else inf
        # (bucket, lower tier) -> candidate -> (frozen logit, reference decision, source)
        self._pairs: dict[tuple[str, str], dict[str, tuple[float, int, str]]] = defaultdict(dict)
        self._prev_returned: set[str] = set()
        self.sample_skipped: dict[str, str] = {}
        self.materialization_log: list[dict] = []
        self.set_partition(Scheme("single"), {"all": list(self.cands)})
        self.cpu += time.process_time() - t0

    # ------------------------------------------------------------------ costs & availability
    def c_dir(self, tier: str, cid: str, w: int | None = None) -> float:
        if w is None:
            key = (tier, cid)
            v = self._cdir.get(key)
            if v is None:
                a = self.point.get(key)
                v = inf if a is None or not self.costs.dispatchable(a) else self.costs.call(a, self.P.reference_w)
                self._cdir[key] = v
            return v
        a = self.point.get((tier, cid))
        return inf if a is None or not self.costs.dispatchable(a) else self.costs.call(a, w)

    def scan_available(self, cid: str) -> bool:
        it = self.store.items[cid]
        return it.status == "unjudged" and not it.inflight and cid not in self.group_inflight and not it.witness_of

    def group_unlocked(self, a: ActionSpec) -> bool:
        reqs = group_required_paid_features(a.bucket, self.paid_feats)
        return all(f in self.materialized for f in reqs)

    def fresh_positions(self, g: ActionSpec, tier: str) -> tuple[int, ...]:
        out = []
        for j, c in enumerate(g.members):
            it = self.store.items[c]
            if not self.store.needs_tier(c, tier) or c in self.group_inflight:
                continue
            if it.status == "closed" or it.witness_of:
                continue
            out.append(j)
        return tuple(out)

    def group_known_positive(self, g: ActionSpec, tier: str) -> bool:
        """A same-tier pointwise positive already satisfies the existence gate (skip the S1 call)."""
        a, b = self.catalog.platt_ab(tier)
        for c in g.members:
            ev = self.store.items[c].ev.get(tier)
            if ev is not None and platt(ev[0], a, b) >= 0.5:
                return True
        return False

    # ------------------------------------------------------------------ partitions
    def set_partition(self, scheme: Scheme, assignment: dict[str, list[str]], directions=None) -> None:
        """Fix bucket boundaries (full coverage, mutually exclusive) and scan orders."""
        seen = [c for ids in assignment.values() for c in ids]
        if len(seen) != len(self.cands) or set(seen) != set(self.cands):
            raise AssertionError("partition must cover every candidate exactly once")
        self.scheme = scheme
        old = self.buckets
        self.buckets = {}
        for b, ids in assignment.items():
            B = Bucket(b, tuple(ids))
            d = (directions or {}).get(b, (1, 0.0))
            B.direction, B.rho = d
            B.order = self._scan_order(scheme, ids, B.direction)
            B.random_order = not self._directed(scheme)
            B.kappa = self.P.kappa
            for t in self.tiers:
                B.cost_sum[t] = 0.0
            B.pos = {c: i for i, c in enumerate(B.members)}
            B.costs = {t: np.array([self.c_dir(t, c) for c in B.members], dtype=float) for t in self.tiers}
            B.avail = np.array([self.store.items[c].status == "unjudged" for c in B.members], dtype=bool)
            for c in ids:
                self.store.assign_bucket(c, b)
                it = self.store.items[c]
                if it.sampled and it.status == "judged":
                    B.n_sample += 1
                    B.sample_sum += it.p
                elif it.status == "judged" and it.p is not None:
                    B.scanned_n += 1
                    B.scanned_sum += it.p
                    B.scanned_p[c] = it.p
                elif it.status == "closed" and it.p_closed is not None:
                    B.closed.append(c)
                    B.closed_p[c] = it.p_closed
                    B.closed_sum += it.p_closed
                if it.status == "unjudged":
                    B.n_rem += 1
                    for t in self.tiers:
                        B.cost_sum[t] += self._finite(self.c_dir(t, c))
            self.buckets[b] = B
        if self._pairs:
            repaired: dict[tuple[str, str], dict[str, tuple[float, int, str]]] = defaultdict(dict)
            for (_old_b, t), cmap in self._pairs.items():
                for cid, val in cmap.items():
                    repaired[self.store.items[cid].bucket, t][cid] = val
            self._pairs = repaired
        del old
        self._index_groups()

    @staticmethod
    def _finite(x: float) -> float:
        return x if isfinite(x) else 0.0

    def proxy_values(self, feature: str | None) -> dict[str, float]:
        if feature is None:
            return {}
        if feature in self.paid_feats:
            return dict(self.revealed.get(feature, {}))
        return {c: f[feature] for c, f in self.features.items() if feature in f}

    def _directed(self, scheme: Scheme) -> bool:
        feat = scheme.feature if scheme.feature else (self.P.single_proxy if self.m.direction else None)
        return bool(self.m.direction and feat is not None)

    def _scan_order(self, scheme: Scheme, ids, direction: int) -> list[str]:
        feat = scheme.feature if scheme.feature else (self.P.single_proxy if self.m.direction else None)
        if not self.m.direction or feat is None:
            return sorted(ids, key=lambda c: self.perm_pos[c])
        vals = self.proxy_values(feat)
        return sorted(ids, key=lambda c: (-direction * vals.get(c, 0.0), self.perm_pos[c]))

    def _index_groups(self) -> None:
        bucket_of = {c: self.store.items[c].bucket for c in self.cands}
        self.group_index: dict[tuple[str, str, str, int], list[ActionSpec]] = defaultdict(list)
        allowed = {(k, n) for k, n in self.m.groups}
        for a in self.groups_all:
            if (a.kind, a.k) not in allowed or a.tier not in self.tiers or not self.group_unlocked(a):
                continue
            bs = {bucket_of[c] for c in a.members}
            if len(bs) != 1:
                continue  # a partition boundary never truncates a frozen group
            self.group_index[next(iter(bs)), a.kind, a.tier, a.k].append(a)
        for key, lst in self.group_index.items():
            B = self.buckets[key[0]]
            pos = {c: i for i, c in enumerate(B.order)}
            lst.sort(key=lambda a: (min(pos.get(c, 1 << 30) for c in a.members), a.key))

    def remove_from_pool(self, cid: str) -> None:
        B = self.buckets[self.store.items[cid].bucket]
        pos = B.pos[cid]
        if not B.avail[pos]:
            return
        B.avail[pos] = False
        B.n_rem = max(0, B.n_rem - 1)
        for t in self.tiers:
            B.cost_sum[t] = max(0.0, B.cost_sum[t] - self._finite(self.c_dir(t, cid)))

    def sorted_costs(self, bucket: str, tier: str) -> np.ndarray:
        """Cheapest-first per-call costs (reference batch) of the bucket's available items."""
        B = self.buckets[bucket]
        a = B.costs[tier][B.avail]
        return np.sort(a[np.isfinite(a)])

    def next_scan(self, bucket: str, n: int, *, start_from_ptr: bool = True) -> list[str]:
        B = self.buckets[bucket]
        out = []
        i = B.ptr
        while i < len(B.order) and len(out) < n:
            c = B.order[i]
            if self.scan_available(c):
                out.append(c)
            elif i == B.ptr and not self._may_return(c):
                B.ptr += 1
            i += 1
        return out

    def iter_scan(self, bucket: str):
        """Available candidates of a bucket in scan order, starting at the pointer (lazy)."""
        B = self.buckets[bucket]
        i = B.ptr
        while i < len(B.order):
            c = B.order[i]
            if self.scan_available(c):
                yield c
            elif i == B.ptr and not self._may_return(c):
                B.ptr += 1
            i += 1

    def _may_return(self, cid: str) -> bool:
        """An item skipped at the pointer may become scannable again (in flight / pending)."""
        it = self.store.items[cid]
        return it.status == "unjudged" and (bool(it.inflight) or cid in self.group_inflight or bool(it.witness_of))

    def closed_available(self, bucket: str) -> list[str]:
        B = self.buckets[bucket]
        return [c for c in B.closed if self.store.items[c].status == "closed" and not self.store.items[c].inflight]

    # ------------------------------------------------------------------ predictions
    def pi_bar(self) -> float:
        """p̄: mean calibrated probability of the valid uniform sample (catalog prior if none)."""
        n = sum(B.n_sample for B in self.buckets.values())
        s = sum(B.sample_sum for B in self.buckets.values())
        if n == 0:
            return self.catalog.selectivity_prior
        # Missing sample slots due to context overflow / readout failure shrink conservatively to prior (§2.2).
        k0 = self.P.pbar_prior_weight + len(self.sample_skipped)
        return (k0 * self.catalog.selectivity_prior + s) / (k0 + n)

    def refresh_bucket_stats(self) -> None:
        pbar = self.pi_bar()
        for B in self.buckets.values():
            B.pi_rand = (self.P.kappa * pbar + B.sample_sum) / (self.P.kappa + B.n_sample)

    def predicted_utility(self, pis: dict[str, float], *, unjudged_buckets=None) -> dict:
        """E[U | H] = V_K(H) - L_FN E[min(K, M*) | H] and the paired reference difference."""
        m_det = 0
        mean_rand = var_rand = 0.0
        item_ps: list[float] = []
        for it in self.store.items.values():
            if it.status == "judged" and it.p is not None:
                item_ps.append(it.p)
                if it.best == self.ref.tier:
                    m_det += int(it.p >= 0.5)
                else:
                    mean_rand += it.p
                    var_rand += it.p * (1.0 - it.p)
            elif it.status == "closed" and it.p_closed is not None:
                item_ps.append(it.p_closed)
                mean_rand += it.p_closed
                var_rand += it.p_closed * (1.0 - it.p_closed)
        bucket_rows = (
            [(b, float(n_u), int(n_s), pis[b]) for b, (n_u, n_s) in unjudged_buckets.items()]
            if unjudged_buckets is not None
            else [(b, float(B.n_rem), B.n_sample, pis.get(b, B.pi_rand)) for b, B in self.buckets.items()]
        )
        unjudged_blocks: list[tuple[float, float]] = []
        for _b, n_u, n_s, pi in bucket_rows:
            if n_u <= 0:
                continue
            mean_rand += n_u * pi
            var_rand += n_u * pi * (1.0 - pi) + n_u * n_u * pi * (1.0 - pi) / (self.P.kappa + n_s + 1.0)
            unjudged_blocks.append((pi, n_u))
        mean = m_det + mean_rand
        K = self.contract.K
        if K == inf:
            emk = mean
        elif K <= 0:
            emk = 0.0
        else:
            k_int = int(K)
            k_rem = max(0.0, K - m_det)
            emk_raw = min(K, float(m_det)) + expected_min_K_M(mean_rand, var_rand, k_rem)
            top_items = heapq.nlargest(k_int, item_ps) if len(item_ps) > 2 * k_int else sorted(item_ps, reverse=True)[:k_int]
            blocks = [(p_val, 1.0) for p_val in top_items] + unjudged_blocks
            blocks.sort(key=lambda x: -x[0])
            rem_k = float(K)
            lb = 0.0
            for p_val, cnt in blocks:
                if rem_k <= 1e-12 or p_val <= 0.0:
                    break
                take = min(rem_k, cnt)
                lb += p_val * take
                rem_k -= take
            ub = min(K, mean)
            emk = min(ub, max(lb, emk_raw))
        V = self.store.index.V()
        u = V - self.contract.l_fn * emk
        d_ref = V - self.contract.A * emk
        if -1e-12 < d_ref < 1e-12:
            d_ref = 0.0
        return {"V": V, "E_M": mean, "Var_M": var_rand, "M_det": m_det, "E_minKM": emk, "utility": u, "paired_vs_reference": d_ref}

    def floor_gap(self, pred: dict) -> float | None:
        """Required additional expected gain to meet the floor (<= 0 means met)."""
        c = self.contract
        if c.utility_floor is not None:
            return c.utility_floor - pred["utility"]
        if c.epsilon_ref is not None:
            return -c.epsilon_ref - pred["paired_vs_reference"]
        return None

    # ------------------------------------------------------------------ paid views (B_part)
    def pay_feature_sample(self, feature: str, cids) -> bool:
        if self.vault is None or feature not in self.paid_feats:
            return False
        fee_total = self.vault.fees[feature]
        new = [c for c in cids if c not in self.revealed.get(feature, {})]
        fee = fee_total * len(new) / max(1, len(self.cands))
        key = f"feature:{feature}:sample:{self.wave}"
        if not self.ledger.settle_auxiliary(key, "part", fee, purpose="materialize_sample"):
            return False
        self.revealed[feature].update(self.vault.reveal(feature, new))
        self.stats[f"feature_sample_{feature}"] += fee
        self.materialization_log.append(
            {"key": key, "wave": self.wave, "feature": feature, "scope": "sample", "purpose": "materialize_sample", "charge": fee, "n_cids": len(new)}
        )
        return True

    def pay_feature_full(self, feature: str) -> bool:
        if feature in self.materialized:
            return True
        fee_total = self.vault.fees[feature]
        paid = fsum(e.amount for k, e in self.ledger.entries.items() if k.startswith(f"feature:{feature}:"))
        fee = max(0.0, fee_total - paid)
        key = f"feature:{feature}:full"
        if not self.ledger.settle_auxiliary(key, "part", fee, purpose="materialize_full"):
            return False
        self.revealed[feature].update(self.vault.reveal(feature, self.cands))
        self.materialized.add(feature)
        self.materialization_log.append(
            {"key": key, "wave": self.wave, "feature": feature, "scope": "full", "purpose": "materialize_full", "charge": fee, "n_cids": len(self.cands)}
        )
        return True

    # ------------------------------------------------------------------ main loop
    def run(self) -> RunResult:
        t0 = time.process_time()
        if self.contract.limit == 0:
            self.stop_reason = "limit_zero"
            return self.freeze(t0)
        while self.wave < self.P.max_waves:
            self.wave += 1
            rec = {"wave": self.wave}
            if not self._can_buy_anchors():
                self._release_tune(rec, "disabled_or_below_minimum")
            self.refresh_bucket_stats()
            obligations = self._obligation_requests()
            prop = self.policy.propose(self, rec)
            # Fit only after the initial sample has been assigned to its final buckets.
            finished = prop.stop in ("floor_reached", "quota_filled")
            anchors = []
            if not finished and rec.get("phase") != "explore" and self._can_buy_anchors():
                anchors = self._anchor_requests(rec)
            dispatched = self._reserve(obligations, prop, anchors, rec)
            if not dispatched:
                if not finished and self._release_tune(rec, "no_dispatch"):
                    rec["policy"] = prop.diag
                    self.waves.append(rec)
                    continue  # replan once with the released execution balance
                pending = [k for k in self.obligations]
                self.stop_reason = prop.stop or ("unaffordable_obligations" if pending else "no_affordable_action")
                rec["stop"] = self.stop_reason
                rec["policy"] = prop.diag
                self.waves.append(rec)
                break
            self._execute(dispatched, rec)
            rec["policy"] = prop.diag
            self.waves.append(rec)
        else:
            self.stop_reason = "max_waves"
        return self.freeze(t0)

    # ------------------------------------------------------------------ obligations
    def _obligation_requests(self) -> list[Request]:
        out = []
        for ck in sorted(self.obligations):
            ob = self.obligations[ck]
            kept = []
            for cid in ob["members"]:
                if not self.store.needs_tier(cid, ob["tier"]):
                    self.store.items[cid].witness_of = ""
                    continue
                a = self.point.get((ob["tier"], cid))
                if a is None or not self.costs.dispatchable(a) or a.key in self.dispatched:
                    self.store.items[cid].witness_of = ""
                    self.unverified.setdefault(cid, f"verification_unavailable:{ob['group']}")
                    self.unfulfilled.append({"group": ob["group"], "cid": cid, "reason": "verification_unavailable", "wave": self.wave})
                    continue
                kept.append(cid)
                out.append(Request(a, "verify", "exec", 0.0, gain=0.0, reason=f"obligation:{ob['group']}", commit_key=ck))
            ob["members"] = kept
            if not kept:
                self._finish_obligation(ck)
        return out

    # ------------------------------------------------------------------ tuning anchors
    def _release_tune(self, rec, reason: str) -> bool:
        amount = self.ledger.release_tune()
        if not amount:
            return False
        rec["tune_release"] = {"amount": amount, "reason": reason}
        self.stats["tune_released"] += amount
        return True

    def _tune_is_count(self) -> bool:
        return self.ledger.budgets.unit("tune") in ANCHOR_COUNT_UNITS

    def _can_buy_anchors(self) -> bool:
        # local reference anchors may be capped in the execution unit or by anchor count (§1.2);
        # a differently priced (e.g. money) calibration service uses extensions.PricedExternalOracle
        b = self.ledger.budgets
        if b.unit("tune") == b.unit("exec"):
            min_tune = self._min_ref_cost
        elif self._tune_is_count():
            min_tune = 1.0
        else:
            return False
        return (
            self.m.calibration
            and self.has_reference
            and self.P.anchor_batch > 0
            and b.tune > 0
            and self.ledger.available("tune") >= min_tune - 1e-12
            and any(t != self.ref.tier and t in self.catalog.map_prior for t in self.tiers)
        )

    def _anchor_requests(self, rec) -> list[Request]:
        pools: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
        for (b, t), cids in self.store.support.items():
            if t == self.ref.tier or t not in self.catalog.map_prior:
                continue
            for c in cids:
                it = self.store.items[c]
                ref_action = self.point.get((self.ref.tier, c))
                if (
                    it.status != "judged" or self.ref.tier in it.ev or it.inflight
                    or ref_action is None or ref_action.key in self.dispatched
                    or not self.costs.dispatchable(ref_action)
                ):
                    continue
                pools[b][t].append((c, it.z0))
        picks = self.anchor_selector.select({b: dict(v) for b, v in pools.items()})
        out = []
        for b, t, c in picks:
            a = self.point[self.ref.tier, c]
            out.append(Request(a, "anchor", "tune", 0.0, reason=f"anchor:{b}:{t}"))
        rec["anchor_candidates"] = sum(len(v) for tiers in pools.values() for v in tiers.values())
        return out

    def _collect_pairs(self, cid: str, tier: str, touched: set) -> None:
        """Index only settled, valid pairs, regardless of observation order."""
        it = self.store.items[cid]
        if self.ref.tier not in it.ev:
            return
        q, key, _ = it.ev[self.ref.tier]
        source = self.ledger.entries[key].account
        if source == "exec" and not self.m.reuse_exec_pairs:
            return
        lower_tiers = it.ev if tier == self.ref.tier else (tier,)
        for t in lower_tiers:
            if t == self.ref.tier or t not in self.catalog.map_prior:
                continue
            pair = (it.bucket, t)
            z = logit(platt(it.ev[t][0], *self.catalog.platt_ab(t)))
            self._pairs[pair][cid] = (z, self.ref.decide(q), source)
            touched.add(pair)

    def _refresh_map(self, touched: set[tuple[str, str]], rec) -> None:
        """Screen policy-selected pairs separately from stratified paid anchors."""
        fits = []
        for b, t in sorted(touched):
            pairs = self._pairs[b, t]
            segments = [0] * 4
            for z, _, source in pairs.values():
                if source == "exec":
                    segments[segment_of(z, self.anchor_selector.z_star)] += 1
            reuse = (
                sum(segments) >= self.P.reuse_min_pairs and any(segments[:2]) and any(segments[2:])
            )
            n_exec = sum(segments) if reuse else 0
            n_tune = len(pairs) - sum(segments)
            info = {"bucket": b, "tier": t, "exec_segments": segments, "n_exec": n_exec, "n_tune": n_tune}
            rec.setdefault("map_coverage", []).append(info)
            if n_exec + n_tune == self.map_fits.get((b, t), {}).get("n", 0):
                continue
            rows = [pairs[c] for c in sorted(pairs) if reuse or pairs[c][2] == "tune"]
            zs, ys, _ = zip(*rows)
            m, cov = self.catalog.map_prior[t]
            fit = map_fit(np.array(zs), np.array(ys), m, cov)
            self.map_version += 1
            changed = self.store.set_map(b, t, fit.theta[0], fit.theta[1], self.map_version)
            for cid, old, new in changed:
                self._on_p_change(cid, old, new)
            self.map_fits[b, t] = {
                **info,
                "theta": fit.theta,
                "hessian": fit.hessian,
                "n": fit.n,
                "interior": fit.interior,
                "version": self.map_version,
            }
            fits.append({**info, "theta": fit.theta, "n": fit.n, "version": self.map_version, "changed": len(changed)})
        if fits:
            rec["calibration"] = fits

    # ------------------------------------------------------------------ reservation
    def _followup_amount(self, g: ActionSpec, fresh: tuple[int, ...]) -> float:
        cs = [self.c_dir(g.tier, g.members[j]) for j in fresh]
        cs = [c for c in cs if isfinite(c)]
        if not cs:
            return 0.0
        mode = self.P.reservation
        if mode == "cover_all":
            return fsum(cs)
        if mode == "cover_max":
            return max(cs)
        return min(cs)

    def _reserve(self, obligations, prop: Proposal, anchors, rec) -> list[Request]:
        seen = {r.action.key for r in obligations} | self.dispatched
        new = []
        for r in prop.requests:  # one request per action; never re-dispatch a paid action
            if r.action.key in seen:
                continue
            seen.add(r.action.key)
            new.append(r)
        anchors = [r for r in anchors if r.action.key not in seen]
        cap_new = max(0, int(prop.w))
        probes = [r for r in new if r.extra]
        normal = [r for r in new if not r.extra][:cap_new]
        new = probes + normal
        gamma = self.tail.gamma()
        rejected: list[tuple[str, str]] = []
        alpha_cap = self.m.probe_alpha * self.contract.budgets.exec
        count_tune = self._tune_is_count()

        def drop_last_probe(reason_tag: str) -> None:
            p_groups = [r for r in probes if r.purpose == "probe_group"]
            if p_groups:
                victim = p_groups[-1]
                probes.remove(victim)
                new.remove(victim)
                rejected.append((victim.action.key, reason_tag))
                still_needed = {
                    (g.action.tier, c)
                    for g in probes
                    if g.purpose == "probe_group"
                    for c in g.action.members
                }
                for op in [
                    r for r in probes
                    if r.purpose == "probe_pair" and (r.action.tier, r.action.members[0]) not in still_needed
                ]:
                    probes.remove(op)
                    new.remove(op)
                    rejected.append((op.action.key, reason_tag))
            else:
                r = probes.pop()
                new.remove(r)
                rejected.append((r.action.key, reason_tag))

        while True:
            acts = [r.action for r in obligations + new + anchors]
            pred = self.costs.wave(acts)
            rem_commit = {
                ck: (self.ledger.entries[ck].amount if ck in self.ledger.entries else 0.0)
                for ck in {r.commit_key for r in obligations if r.commit_key}
            }
            short = 0.0
            for r in obligations:
                have = rem_commit.get(r.commit_key, 0.0)
                take = min(have, pred[r.action.key])
                if r.commit_key in rem_commit:
                    rem_commit[r.commit_key] = have - take
                short += pred[r.action.key] - take
            follow = fsum(self._followup_amount(r.action, r.fresh) for r in new if r.action.kind in ("S1", "S2") and not r.extra)
            new_cost = fsum(pred[r.action.key] for r in new)
            extra_new = fsum(pred[r.action.key] for r in new if r.extra)
            exec_need = gamma * (new_cost + follow) + short
            ok_exec = exec_need <= self.ledger.available("exec") + 1e-12
            ok_probe = self.ledger.extra_used() + extra_new <= alpha_cap + 1e-12 or extra_new == 0
            tune_cost = float(len(anchors)) if count_tune else fsum(pred[r.action.key] for r in anchors)
            ok_tune = tune_cost <= self.ledger.available("tune") + 1e-12
            ok_pools = True
            for pool in self.ledger.budgets.pools:
                room = pool.cap - fsum(self.ledger.used(a) for a in pool.accounts)
                need_pool = (exec_need if "exec" in pool.accounts else 0.0) + (tune_cost if "tune" in pool.accounts else 0.0)
                if need_pool > room + 1e-12:
                    ok_pools = False
                    break
            if ok_exec and ok_probe and ok_tune and ok_pools:
                break
            if (not ok_tune or not ok_pools) and anchors:
                rejected.append((anchors.pop().action.key, "tune_budget" if not ok_tune else "pool_budget"))
                continue
            if not ok_probe and probes:
                drop_last_probe("probe_cap")
                continue
            if (not ok_exec or not ok_pools) and probes:
                drop_last_probe("tail_guard" if gamma > 1 else "exec_budget")
                continue
            if new:
                r = new.pop()
                rejected.append((r.action.key, "tail_guard" if gamma > 1 else "exec_budget"))
                continue
            if obligations:
                # obligations exceed what is affordable: keep the commitments, dispatch what fits
                r = obligations.pop()
                rejected.append((r.action.key, "obligation_unaffordable"))
                continue
            break
        out = []
        for r in obligations:
            p = pred[r.action.key]
            if self.ledger.draw_commitment(r.commit_key, r.action.key, p, purpose="verify"):
                out.append(Request(r.action, r.purpose, "exec", p, r.fresh, r.extra, r.gain, r.reason, r.commit_key))
            else:
                rejected.append((r.action.key, "obligation_unaffordable"))
        for r in new:
            p = pred[r.action.key]
            fu = None
            if r.action.kind in ("S1", "S2") and not r.extra:
                fu = (f"commit:{r.action.key}", self._followup_amount(r.action, r.fresh))
            if self.ledger.reserve(r.action.key, "exec", p, purpose=r.purpose, extra=r.extra, followup=fu):
                out.append(Request(r.action, r.purpose, "exec", p, r.fresh, r.extra, r.gain, r.reason, probe_id=r.probe_id))
            else:
                rejected.append((r.action.key, "reservation_failed"))
        for r in anchors:
            p = 1.0 if count_tune else pred[r.action.key]
            if self.ledger.reserve(r.action.key, "tune", p, purpose="anchor"):
                out.append(Request(r.action, "anchor", "tune", p, reason=r.reason))
            else:
                rejected.append((r.action.key, "tune_budget"))
        rec["gamma"] = gamma
        rec["rejected"] = rejected
        rec["ledger_reserved"] = self.ledger.snapshot()
        return out

    # ------------------------------------------------------------------ execution & updates
    def _execute(self, reqs: list[Request], rec) -> None:
        keys = [r.action.key for r in reqs]
        if set(keys) & self.dispatched:
            raise AssertionError("duplicate dispatch")
        self.ledger.launch(keys)
        for r in reqs:
            a = r.action
            self.dispatched.add(a.key)
            if a.kind == "S0":
                it = self.store.items[a.members[0]]
                if it.status == "unjudged" and r.purpose in ("explore", "scan", "probe_pair"):
                    self.remove_from_pool(a.members[0])
                it.inflight.add(a.tier)
                self.dirty.add(a.members[0])
            elif a.kind in ("S1", "S2"):
                self.used_groups.add(a.key)
                if not r.extra:
                    for j in r.fresh:
                        c = a.members[j]
                        self.group_inflight.add(c)
                        self.remove_from_pool(c)
        results = self.executor.execute(reqs)
        exec_unit = self.ledger.budgets.unit("exec")
        count_tune = self._tune_is_count()
        pred_total = fsum(r.predicted for r in reqs if self.ledger.budgets.unit(r.account) == exec_unit)
        act_total = 0.0
        settled_charges: dict[str, float] = {}
        updates, closed, new_obl = [], [], []
        touched_map: set[tuple[str, str]] = set()
        for res in results:
            r = res.request
            a = r.action
            charge = 1.0 if (r.account == "tune" and count_tune) else res.charge
            settled_charges[a.key] = charge
            self.ledger.settle(a.key, charge)
            if self.ledger.budgets.unit(r.account) == exec_unit:
                act_total += charge
            self.stats[f"cost_{r.purpose}"] += charge
            if a.kind == "S0":
                cid = a.members[0]
                was_closed = cid in self.buckets[self.store.items[cid].bucket].closed_p
                before, after = self.store.record_s0(cid, a.tier, res.q, a.key, self.wave)
                if res.q is None:
                    self.unverified[cid] = f"invalid_readout:{a.key}"
                    it = self.store.items[cid]
                    if it.status == "unjudged" and not it.ev:
                        self._return_to_pool(cid)
                elif self.m.calibration:
                    self._collect_pairs(cid, a.tier, touched_map)
                updates.append({"cid": cid, "tier": a.tier, "key": a.key, "purpose": r.purpose, "p_before": before, "p_after": after})
                self._on_p_change(cid, before, after, purpose=r.purpose, was_closed=was_closed)
                if r.purpose == "verify" and r.commit_key in self.obligations:
                    ob = self.obligations[r.commit_key]
                    ob["verify_charge"] = ob.get("verify_charge", 0.0) + charge
                    ob["members"] = [
                        c
                        for c in ob["members"]
                        if ob["tier"] in self.store.items[c].inflight or self.store.needs_tier(c, ob["tier"])
                    ]
                    if not ob["members"]:
                        self._finish_obligation(r.commit_key)
            elif a.kind == "S4":
                self.entity_scores[a.tier, a.entity_key] = res.probs
            elif a.kind in ("S1", "S2"):
                if r.extra:
                    self.pending_probes.append({"group": a, "probs": res.probs, "q": res.q, "bucket": self.store.items[a.members[0]].bucket, "charge": res.charge, "wave": self.wave})
                else:
                    c_, o_ = self._apply_group(res, rec)
                    closed += c_
                    new_obl += o_
        self.tail.observe(pred_total, act_total)
        self._resolve_probes(rec)
        if touched_map:
            self._refresh_map(touched_map, rec)
        ret = self.store.returned()
        prev = self._prev_returned
        self._prev_returned = set(ret)
        rec["requests"] = [
            {
                "key": r.action.key,
                "kind": r.action.kind,
                "tier": r.action.tier,
                "members": list(r.action.members),
                "purpose": r.purpose,
                "account": r.account,
                "predicted": r.predicted,
                "extra": r.extra,
                "gain": r.gain,
                "reason": r.reason,
                "fresh": list(r.fresh),
            }
            for r in reqs
        ]
        rec["results"] = [
            {
                "key": x.request.action.key,
                "valid": x.valid,
                "charge": settled_charges[x.request.action.key],
                "q": x.q,
                "probs": list(x.probs) if x.probs else None,
                "gate": None if x.gate is None else {"verify": list(x.gate.verify), "branch": x.gate.branch, "witness": x.gate.witness},
            }
            for x in results
        ]
        rec["updates"] = updates
        rec["closed"] = closed
        touched = {m for r in reqs for m in r.action.members} | set(closed)
        touched |= {u["cid"] for u in updates}
        self.touched_wave = touched
        rec["obligations_new"] = new_obl
        rec["predicted_cost"] = pred_total
        rec["actual_cost"] = act_total
        rec["ledger"] = self.ledger.snapshot()
        rec["extra_used"] = self.ledger.extra_used()
        rec["returned_size"] = len(ret)
        rec["returned_added"] = sorted(set(ret) - prev)
        rec["returned_removed"] = sorted(prev - set(ret))
        rec["V"] = self.store.index.V()
        rec["mu_K"] = self.store.index.mu_K()

    def _return_to_pool(self, cid: str) -> None:
        B = self.buckets[self.store.items[cid].bucket]
        pos = B.pos[cid]
        if B.avail[pos]:
            return
        B.avail[pos] = True
        B.n_rem += 1
        for t in self.tiers:
            B.cost_sum[t] += self._finite(self.c_dir(t, cid))

    def _on_p_change(self, cid, before, after, purpose: str = "", *, was_closed: bool = False) -> None:
        self.dirty.add(cid)
        it = self.store.items[cid]
        B = self.buckets[it.bucket]
        if after is None:
            return
        if cid in B.closed_p:
            was_closed = True
            B.closed_sum = max(0.0, B.closed_sum - B.closed_p.pop(cid))
        if it.sampled or (purpose == "scan" and B.random_order and not was_closed and before is None) or cid in B.random_ids:
            # uniform draws: the initial sample, and unscreened scans of buckets visited in random order
            if before is None:
                B.n_sample += 1
                B.sample_sum += after
                if not it.sampled:
                    B.random_ids.add(cid)
            else:
                B.sample_sum += after - before
        elif cid in B.scanned_p:
            # MAP and upgrades revise the existing non-sample item, never append a new sample.
            B.scanned_sum += after - B.scanned_p[cid]
            B.scanned_p[cid] = after
        elif before is None:
            # First judgment of a non-sample item; only unscreened directed scans enter `recent` (§2.2).
            B.scanned_n += 1
            B.scanned_sum += after
            B.scanned_p[cid] = after
            if purpose == "scan" and not B.random_order and not was_closed:
                B.recent.append(cid)

    def _struct_online(self, bucket: str, skey) -> StructOnline:
        B = self.buckets[bucket]
        if skey not in B.structs:
            B.structs[skey] = StructOnline()
        return B.structs[skey]

    def _closed_posterior(self, kind, tier, k, bucket) -> float:
        st = self.catalog.structure(kind, tier, k)
        pi = self.buckets[bucket].pi_rand
        if st is None:
            return pi * 0.5
        s1 = st.skip_rates(pi, 1, None)
        s0 = st.skip_rates(pi, 0, None)
        den = pi * s1 + (1 - pi) * s0
        return pi * s1 / den if den > 0 else pi

    def _apply_group(self, res: Result, rec) -> tuple[list, list]:
        r = res.request
        a = r.action
        gate = res.gate
        bucket = self.store.items[a.members[0]].bucket
        skey = (a.kind, a.tier, a.k)
        so = self._struct_online(bucket, skey)
        so.n_groups += 1
        so.branches[gate.branch] += 1
        deq = fsum(self._finite(self.c_dir(a.tier, a.members[j])) for j in r.fresh)
        for j in r.fresh:
            self.group_inflight.discard(a.members[j])
        verify = set(gate.verify)
        closed = []
        fkey = f"commit:{a.key}"
        # closed members: group-level evidence only (never eligible, never "confirmed negative")
        p_closed = self._closed_posterior(a.kind, a.tier, a.k, bucket)
        for j in r.fresh:
            c = a.members[j]
            if j in verify:
                continue
            if a.kind == "S2" and gate.branch == "one" and gate.witness == j:
                continue
            if self.store.items[c].status != "judged":
                self.store.close(c, a.key, p_closed)
                B = self.buckets[bucket]
                if c not in B.closed_p:
                    B.closed.append(c)
                B.closed_sum += p_closed - B.closed_p.get(c, 0.0)
                B.closed_p[c] = p_closed
                closed.append(c)
        new_obl = []
        members = [a.members[j] for j in sorted(verify)]
        if gate.branch == "one" and gate.witness is not None and gate.witness not in r.fresh:
            rec.setdefault("witness_reused", []).append({"group": a.key, "witness": a.members[gate.witness]})
        if not members:
            self.ledger.release(fkey)
        else:
            need = [(self._finite(self.c_dir(a.tier, c)), c) for c in members]
            total = fsum(x for x, _ in need)
            if fkey not in self.ledger.entries:
                ok = self.ledger.commit(fkey, "exec", total, purpose="commitment")
            else:
                ok = self.ledger.adjust_commitment(fkey, total)
            kept = members
            if not ok:
                # commit the affordable cheapest subset; S2 witness stays unjudged if unaffordable
                kept = []
                budget = self.ledger.available("exec") + (self.ledger.entries[fkey].amount if fkey in self.ledger.entries else 0.0)
                acc = 0.0
                for x, c in sorted(need):
                    if acc + x <= budget + 1e-12:
                        kept.append(c)
                        acc += x
                if kept:
                    if fkey in self.ledger.entries:
                        self.ledger.adjust_commitment(fkey, acc)
                    else:
                        self.ledger.commit(fkey, "exec", acc)
                else:
                    self.ledger.release(fkey)
                for _, c in need:
                    if c not in kept:
                        reason = "witness_unaffordable" if a.kind == "S2" and gate.branch == "one" else "verification_unaffordable"
                        self.unverified[c] = f"{reason}:{a.key}"
                        self.unfulfilled.append({"group": a.key, "cid": c, "reason": reason, "wave": self.wave})
                        if self.store.items[c].status == "unjudged":
                            self._return_to_pool(c)
            if kept:
                self.obligations[fkey] = {
                    "group": a.key,
                    "struct": skey,
                    "bucket": bucket,
                    "members": list(kept),
                    "tier": a.tier,
                    "branch": gate.branch,
                    "group_charge": res.charge,
                    "verify_charge": 0.0,
                    "direct_equiv": deq,
                }
                for c in kept:
                    if a.kind == "S2" and gate.branch == "one":
                        self.store.items[c].witness_of = a.key
                        self.dirty.add(c)
                new_obl.append({"commit": fkey, "members": list(kept), "branch": gate.branch})
            else:
                so.realized_cost += res.charge
                so.direct_equiv += deq
                self._check_exit(bucket, skey)
        if not members:
            so.realized_cost += res.charge
            so.direct_equiv += deq
            self._check_exit(bucket, skey)
        return closed, new_obl

    def _finish_obligation(self, ck: str) -> None:
        ob = self.obligations.pop(ck)
        self.ledger.release(ck)
        so = self._struct_online(ob["bucket"], ob["struct"])
        so.realized_cost += ob.get("group_charge", 0.0) + ob.get("verify_charge", 0.0)
        so.direct_equiv += ob.get("direct_equiv", 0.0)
        self._check_exit(ob["bucket"], ob["struct"])

    def _check_exit(self, bucket, skey) -> None:
        if not self.m.struct_exit:
            return
        so = self._struct_online(bucket, skey)
        pending = sum(1 for ob in self.obligations.values() if ob["bucket"] == bucket and ob["struct"] == skey)
        if so.exited or (so.n_groups - pending) < self.P.exit_min_groups or so.direct_equiv <= 0:
            return
        if so.realized_cost / so.direct_equiv >= self.P.exit_ratio:
            so.exited = True
            so.exit_reason = f"realized/direct={so.realized_cost / so.direct_equiv:.3f}>={self.P.exit_ratio}"

    def _resolve_probes(self, rec) -> None:
        """Paired structure probes: compare the gate with same-tier direct judgments (§5.1)."""
        keep = []
        done = []
        for pr in self.pending_probes:
            a: ActionSpec = pr["group"]
            its = [self.store.items[c] for c in a.members]
            if any(a.tier not in it.ev and a.tier not in it.failed for it in its):
                keep.append(pr)
                continue
            fresh = tuple(range(len(a.members)))
            if a.kind == "S1":
                gate = existence(pr["q"], fresh, self.catalog.gates["theta_open"])
            else:
                gate = witness_gate(pr["probs"], fresh, self.catalog.gates["theta0"], self.catalog.gates["theta1"])
            ab = self.catalog.platt_ab(a.tier)
            pos = [j for j, it in enumerate(its) if a.tier in it.ev and platt(it.ev[a.tier][0], *ab) >= 0.5]
            so = self._struct_online(pr["bucket"], (a.kind, a.tier, a.k))
            so.paired_n += 1
            so.branches[gate.branch] += 1
            so.n_groups += 1
            closed = not gate.verify and gate.branch in ("closed", "close")
            if closed:
                so.paired_closed += 1
                so.paired_closed_pos += int(bool(pos))
            event = "empty" if not pos else ("unique" if len(pos) == 1 else "multi")
            disagree = (
                (closed and pos)
                or (gate.branch == "one" and (event != "unique" or pos[0] != gate.witness))
                or (gate.branch in ("open", "expand") and event == "empty")
            )
            so.disagreements += int(bool(disagree))
            done.append({"group": a.key, "branch": gate.branch, "event": event, "positives": pos, "disagree": bool(disagree)})
        self.pending_probes = keep
        if done:
            rec["probe_results"] = done

    # ------------------------------------------------------------------ freeze
    def freeze(self, t0: float) -> RunResult:
        for ck in list(self.obligations):
            ob = self.obligations.pop(ck)
            so = self._struct_online(ob["bucket"], ob["struct"])
            so.realized_cost += ob.get("group_charge", 0.0) + ob.get("verify_charge", 0.0)
            so.direct_equiv += ob.get("direct_equiv", 0.0)
            for c in ob["members"]:
                self.unverified.setdefault(c, f"obligation_unfulfilled:{ob['group']}")
                self.unfulfilled.append({"group": ob["group"], "cid": c, "reason": "stopped_before_verification", "wave": self.wave})
        for k, e in list(self.ledger.entries.items()):
            if e.state == "committed":
                self.ledger.release(k)
        self.cpu += time.process_time() - t0
        pis = {b: B.local_pi(self.P.kappa_local) for b, B in self.buckets.items()}
        pred = self.predicted_utility(pis)
        gap = self.floor_gap(pred)
        pred["floor_gap"] = gap
        pred["floor_met"] = None if gap is None else gap <= 0
        returned = self.store.returned()
        decisions = {c: self.store.decision_record(c) for c in self.cands}
        counts = defaultdict(int)
        for d in decisions.values():
            counts[d["status"]] += 1
        stats = dict(self.stats)
        stats.update({f"n_{k}": v for k, v in counts.items()})
        stats["waves"] = self.wave
        stats["scheme"] = self.scheme.name
        stats["materializations"] = list(self.materialization_log)
        stats["map_fits"] = {f"{b}|{t}": v for (b, t), v in self.map_fits.items()}
        stats["structs"] = {
            f"{b}|{k[0]}|{k[1]}|{k[2]}": {
                "n_groups": s.n_groups,
                "branches": dict(s.branches),
                "realized_cost": s.realized_cost,
                "direct_equiv": s.direct_equiv,
                "paired_n": s.paired_n,
                "paired_closed": s.paired_closed,
                "paired_closed_pos": s.paired_closed_pos,
                "disagreements": s.disagreements,
                "exited": s.exited,
                "exit_reason": s.exit_reason,
            }
            for b, B in self.buckets.items()
            for k, s in B.structs.items()
        }
        return RunResult(
            returned=returned,
            decisions=decisions,
            waves=self.waves,
            ledger=self.ledger.snapshot(),
            by_purpose=self.ledger.by_purpose(),
            overruns=list(self.ledger.overruns),
            stop_reason=self.stop_reason,
            predicted=pred,
            unfulfilled=self.unfulfilled,
            unverified=self.unverified,
            provenance=self.provenance
            | {"catalog_version": self.catalog.version, "cost_model": self.costs.version, "seed": self.P.seed},
            config={
                "contract": to_dict(self.contract),
                "mechanisms": to_dict(self.m),
                "params": to_dict(self.P),
                "policy": getattr(self.policy, "name", type(self.policy).__name__),
                "tiers": list(self.tiers),
                "paid_features": sorted(self.paid_feats),
                "catalog_platt": {t: list(v) for t, v in self.catalog.platt.items()},
                "catalog_gates": dict(self.catalog.gates),
            },
            extra_used=self.ledger.extra_used(),
            cpu_seconds=self.cpu,
            stats=stats,
        )


def bucket_uncertainty(B: Bucket, kappa: float) -> float:
    """Relative sd of the bucket selectivity estimate."""
    pi = max(B.pi_rand, 1e-6)
    return sqrt(pi * (1 - pi) / (kappa + B.n_sample)) / pi
