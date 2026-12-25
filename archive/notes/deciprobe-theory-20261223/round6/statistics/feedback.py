"""Query-local evidence, selection rates and MAP. Only ingest settled direct judgments."""

from collections import defaultdict
from math import fsum, isfinite

import numpy as np

from system.v2.calibration import AnchorSelector, map_fit
from system.v2.layer1 import Scheme, direction, schemes_from_specs, seeded_permutation
from system.v2.state import EvidenceStore
from system.v2.utility import logit, platt


def _mix(weight, base, n, total):
    if weight + n == 0:
        return base
    return min(1.0, max(0.0, (weight * base + total) / (weight + n)))


class Feedback:
    def __init__(self, board):
        self.board = board
        self.cfg = cfg = board.job.controls
        self.store = EvidenceStore(board.ids, board.tiers, board.cat, board.job.q)
        self.ref = board.ref
        self.order = seeded_permutation(board.ids, cfg.seed)
        self.probes = set()
        self.signal = []
        self.known = {}
        self.pairs = defaultdict(dict)
        self.fits = []
        self.totals = defaultdict(float)
        self.count = defaultdict(int)
        if cfg.completion_only:
            self.prior = self.weight = None
        else:
            if board.cat.notes.get("cold_start"):
                raise ValueError(
                    "cold start needs a reference certificate or explicit statistical input"
                )
            self.prior = board.cat.selectivity_prior
            if not isfinite(self.prior) or not 0 <= self.prior <= 1:
                raise ValueError("invalid or missing prior")
            self.weight = (
                cfg.prior_weight if cfg.prior_weight is not None else board.cat.selectivity_n
            )
            if self.weight < 0 or not isfinite(self.weight):
                raise ValueError("invalid prior strength")
        self.covered = set()
        self.selector = AnchorSelector(
            board.job.q.A,
            board.job.q.F,
            seed=cfg.seed,
            batch=max(1, min(cfg.anchors, cfg.widths[-1])),
        )
        self.pilot_finished = False
        self.scheme = Scheme("single")
        self.buckets = {"all": self.order}
        self.access_log = {}
        self.anchors = 0
        self.view = {}

    def pi(self, bucket):
        if self.prior is None:
            raise RuntimeError("reference completion must never request a prior")
        return _mix(self.weight, self.prior, self.count[bucket], self.totals[bucket])

    def theta(self, bucket, t):
        entry = self.store.map_theta.get((bucket, t))
        return entry[:2] if entry else None

    def qualifies(self, cid):
        return self.store.eligible(cid) and (
            self.board.job.contract.eligibility == "direct" or cid in self.known
        )

    def assign(self):
        """One selection on the paid pilot. No outcome-conditioned choice of pilot identities."""
        if self.pilot_finished:
            raise ValueError("access already bound")
        b, chosen = self.board, self.cfg.access
        samples = {i: self.store.items[i].p for i in sorted(self.probes)}
        values = {
            f: {i: d[f] for i, d in b.features.items() if f in d}
            for f in ("bm25", "keyword_overlap")
        }
        if self.view:
            values["bge_m3_cos"] = self.view
        specs = {
            key: x
            for key, x in b.cat.bucket_specs.items()
            if values.get(x["feature"]) and (x["feature"] != "bge_m3_cos" or chosen == "paid")
        }
        schemes = schemes_from_specs(specs, sorted(specs))
        requested = "bge_m3_cos" if chosen == "paid" else chosen
        if requested == "single":
            schemes = [Scheme("single")]
        elif requested != "auto":
            selected = [s for s in schemes if s.feature == requested]
            schemes = selected or [Scheme("single")]
        losses = {}
        for s in schemes:
            parts = s.assign(samples, values.get(s.feature, {}))
            errors = []
            for ids in parts.values():
                total = fsum(samples[i] for i in ids)
                for i in ids:
                    pred = _mix(self.weight, self.prior, len(ids) - 1, total - samples[i])
                    errors.append((samples[i] - pred) ** 2)
            losses[s.name] = fsum(errors)
        scheme = min(schemes, key=lambda s: (losses[s.name], s.name != "single", s.name))
        feature = values.get(scheme.feature, {})
        assignments = scheme.assign(self.order, feature)
        directions = {}
        for key, ids in assignments.items():
            paid = [i for i in ids if i in samples and i in feature]
            sign, rho = direction([feature[i] for i in paid], [samples[i] for i in paid])
            directions[key] = {"sign": sign, "rho": rho, "n": len(paid)}
            if feature:
                ids.sort(key=lambda i: -sign * feature.get(i, 0.0))
            for cid in ids:
                self.store.assign_bucket(cid, key)
        self.scheme, self.buckets = scheme, assignments
        self.totals.clear()
        self.count.clear()
        for i in sorted(self.probes):
            it = self.store.items[i]
            self.totals[it.bucket] += it.p
            self.count[it.bucket] += 1
            self._qualify(i)
        self.access_log = {
            "chosen": scheme.name,
            "requested": chosen,
            "loo_sse": losses,
            "directions": directions,
            "prior_weight": self.weight,
        }
        if scheme.paid:
            self.access_log["paid_buckets"] = {
                cid: name for name, ids in assignments.items() for cid in ids
            }
        self.pilot_finished = True

    def _qualify(self, i):
        if not self.qualifies(i):
            self.store.index.update(i, None)

    def direct(self, action, q, wave, purpose):
        cid, tier = action.members[0], action.tier
        it = self.store.items[cid]
        before, after = self.store.record_s0(cid, tier, q, action.key, wave)
        if purpose == "explore":
            self.signal.append(-1 if q is None else int(after >= 0.5))
        if q is None:
            return set()
        if tier == self.ref:
            self.known[cid] = self.board.job.q.reference.decide(q)
        self._qualify(cid)
        if purpose == "explore":
            self.probes.add(cid)
        if self.board.job.contract.coverage != "reference" or cid in self.known:
            self.covered.add(cid)
        self.count[it.bucket] += int(before is None)
        self.totals[it.bucket] += after - (before or 0.0)
        pairs = set()
        if self.cfg.local_map and cid in self.known:
            for t, (raw, _, _) in it.ev.items():
                if t == self.ref or t not in self.board.cat.map_prior:
                    continue
                key = (it.bucket, t)
                if cid in self.pairs[key]:
                    continue  # Never overwrite the original acquisition purpose.
                z = logit(platt(raw, *self.board.cat.platt_ab(t)))
                self.pairs[key][cid] = (z, self.known[cid], purpose == "anchor")
                pairs.add(key)
        return pairs

    def update(self, pairs):
        changed = set()
        for bucket, t in sorted(pairs):
            entries = self.pairs[bucket, t]
            zs = [z for z, _, anchor in entries.values() if not anchor]
            reuse = len(zs) >= self.cfg.reuse_min_pairs and min(zs) < self.selector.z_star <= max(
                zs
            )
            rows = [(z, y) for _, (z, y, anchor) in sorted(entries.items()) if anchor or reuse]
            if not rows:
                continue
            x, y = zip(*rows)
            prior, cov = self.board.cat.map_prior[t]
            fit = map_fit(np.array(x), np.array(y), prior, cov)
            if not all(isfinite(v) for v in fit.theta):
                raise ValueError("invalid MAP fit")
            self.fits.append(
                {
                    "bucket": bucket,
                    "tier": t,
                    "n": fit.n,
                    "exec": len(zs) if reuse else 0,
                    "theta": fit.theta,
                    "interior": fit.interior,
                }
            )
            for cid, old, new in self.store.set_map(bucket, t, *fit.theta, len(self.fits)):
                self.totals[bucket] += new - old
                changed.add(cid)
            # V2 reindexes every supported ID, even when the fitted MAP is
            # the identity. Its index does not know the stricter R6 contract.
            if self.board.job.contract.eligibility == "reference":
                for cid in sorted(self.store.support.get((bucket, t), ())):
                    self._qualify(cid)
        return changed

    def anchor_candidates(self, sent):
        pools = defaultdict(lambda: defaultdict(list))
        for i in self.order:
            it = self.store.items[i]
            ref = self.board.point.get((self.ref, i))
            if (
                ref
                and ref.key not in sent
                and it.best in self.board.cat.map_prior
                and it.best != self.ref
            ):
                pools[it.bucket][it.best].append((i, it.z0))
        picks = self.selector.select(pools)
        return tuple(
            self.board.point[self.ref, i] for _, _, i in picks[: self.cfg.anchors - self.anchors]
        )
