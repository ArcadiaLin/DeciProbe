"""The System V2 optimizer policy (§2.2, §3, §4, §5.1).

Phases:
  explore  uniform seeded sample of size m_0; per wave the tier maximizes Ĝ_init - λ_0 Ĉ_init,
           λ_0 coming from the whole-domain single-bucket frontier;
  select   compare partition schemes by predicted returned utility at the remaining exec budget
           (single bucket always eligible), fix bucket boundaries and scan directions;
  execute  per wave: rebuild bucket plan frontiers (direct / cascade / reduced, closed pools,
           per-candidate re-check units), compute λ, choose each bucket's plan, rank next steps by
           Ĝ/Ĉ, admit amortizable structure probes, pick the adaptive wave size.
"""

from __future__ import annotations

import heapq
from math import ceil, inf, sqrt

import numpy as np

from .batching import beta_H, choose_wave_size
from .controller import Engine, Proposal, bucket_uncertainty
from .frontier import DEFER, PlanPoint, allocate, standalone_gain, upper_hull
from .layer1 import direction, m0_size, schemes_from_specs
from .layer2 import Request
from .utility import G_first, tau_K
from .valuation import (
    ValuationParams,
    cascade_bins,
    cascade_bonus_net,
    cascade_points,
    reduced_point,
    scan_point,
    signal_branches,
    structure_estimate,
    upgrade_unit_points,
)


class OptimizerPolicy:
    name = "optimizer"

    def __init__(self, *, freeze_after_waves: int = 1):
        self.phase = "explore"
        self.m0: int | None = None
        self.sample: list[str] = []
        self.sample_skipped: dict[str, str] = {}
        self.frozen: dict | None = None
        self.exec_waves = 0
        self.freeze_after_waves = freeze_after_waves
        self._up_cache: dict[str, tuple] = {}
        self._gptr: dict = {}
        self._wcache: dict = {}

    # ================================================================== entry
    def propose(self, E: Engine, rec) -> Proposal:
        rec["phase"] = self.phase
        if self.phase == "explore":
            if E.m.exploration:
                p = self._explore(E, rec)
                if p is not None:
                    return p
            self.phase = "select"
        if self.phase == "select":
            self._select_scheme(E, rec)
            self.phase = "execute"
            rec["phase"] = "select+execute"
        return self._execute(E, rec)

    # ================================================================== helpers
    def _K(self, E):
        return E.contract.K

    def _existing(self, E):
        return E.store.index.positives_desc() if E.contract.K != inf else None

    def _mu(self, E):
        return E.store.index.mu_K() if E.m.mu else 0.0

    def _unit_points(self, E: Engine, unit: str, arrs: dict, pi: float, mu, existing):
        """Plan points of one unit. ``arrs`` maps tier -> cheapest-first per-call cost array.

        Direct plans are offered at several cheapest-first coverage levels so that the frontier
        sees the within-bucket cost heterogeneity that execution exploits (c_max filter).
        """
        A, F, K, cat = E.contract.A, E.contract.F, E.contract.K, E.catalog
        pts = []
        levels = E.P.coverage_levels
        cums = {t: np.cumsum(a) for t, a in arrs.items() if a is not None and len(a)}
        for t in E.tiers:
            if t not in cums:
                continue
            a = arrs[t]
            for f in levels:
                n_f = max(1, ceil(f * len(a) - 1e-9))
                pts.append(
                    scan_point(
                        unit, t, n_f, float(cums[t][n_f - 1]), pi, mu, cat, A, F, K, existing,
                        name=f"direct:{t}:{f:g}", detail={"c_max": float(a[n_f - 1]), "coverage": f},
                    )
                )
        if E.m.cascade_plans and E.m.upgrades:
            for i, lo in enumerate(E.tiers):
                if lo == E.ref.tier or lo not in cums:
                    continue
                his = {hi: float(arrs[hi].mean()) for hi in E.tiers[i + 1 :] if hi in cums}
                if not his:
                    continue
                bins = cascade_bins(cat, lo, list(his), pi, mu, A, F, his)
                if not bins:
                    continue
                a = arrs[lo]
                for f in levels:
                    n_f = max(1, ceil(f * len(a) - 1e-9))
                    pts += cascade_points(
                        unit, lo, n_f, float(cums[lo][n_f - 1]), pi, mu, cat, A, F, K, existing, his,
                        max_points=2, bins=bins, tag=f":{f:g}", detail={"c_max": float(a[n_f - 1]), "coverage": f},
                    )
        return pts

    def _bucket_arrays(self, E: Engine, b: str) -> dict:
        return {t: E.sorted_costs(b, t) for t in E.tiers}

    def _allocate(self, E: Engine, hulls, rec, *, need=None):
        K = E.contract.K
        existing = self._existing(E)
        if E.contract.mode == "utility":
            req = None if need is None else max(0.0, need)
            return allocate(hulls, inf, K=K, existing=existing, need=req)
        alloc = allocate(hulls, E.ledger.available("exec"), K=K, existing=existing)
        if need is not None:
            alloc.feasible = alloc.value >= need - 1e-12
        return alloc

    # ================================================================== exploration
    def _explore(self, E: Engine, rec) -> Proposal | None:
        if self.m0 is None:
            P = E.P
            self.m0 = m0_size(len(E.cands), P.m0_cap, P.m0_floor, P.m0_frac)
            self.sample = E.perm[: self.m0]
            for c in self.sample:
                E.store.items[c].sampled = True
        tiers = list(E.tiers) if E.m.adaptive_init_tier or not E.m.init_tier else [E.m.init_tier]
        raw_rem = [c for c in self.sample if E.scan_available(c) and c not in self.sample_skipped]
        remaining = []
        for c in raw_rem:
            it = E.store.items[c]
            ok_t = [
                t
                for t in tiers
                if E.point.get((t, c)) is not None
                and E.costs.dispatchable(E.point[t, c])
                and t not in it.failed
            ]
            if ok_t:
                remaining.append(c)
            else:
                any_disp = any(
                    E.point.get((t, c)) is not None and E.costs.dispatchable(E.point[t, c])
                    for t in tiers
                )
                reason = "all_tiers_failed" if any_disp else "context_overflow"
                self.sample_skipped[c] = reason
                E.sample_skipped[c] = reason
                E.unverified.setdefault(c, f"explore_{reason}")
        if not remaining:
            if self.sample_skipped:
                rec["explore_skipped"] = dict(self.sample_skipped)
            return None
        mu = self._mu(E)
        existing = self._existing(E)
        pi0 = E.pi_bar()
        arrs = {t: np.sort(np.concatenate([E.sorted_costs(b, t) for b in E.buckets])) for t in E.tiers}
        hulls = {"all": upper_hull(self._unit_points(E, "all", arrs, pi0, mu, existing), "all")}
        gap = None
        if E.contract.has_floor:
            gap = E.floor_gap(E.predicted_utility({b: pi0 for b in E.buckets}))
            if E.contract.mode == "utility" and gap is not None and gap <= 0:
                rec["explore_end"] = "floor_reached"
                return None
        alloc = self._allocate(E, hulls, rec, need=gap)
        lam0 = alloc.lam
        A, F, K, cat = E.contract.A, E.contract.F, E.contract.K, E.catalog
        lead = remaining[0]
        per_item = []
        for t in tiers:
            if t in E.store.items[lead].failed:
                continue
            c = E.c_dir(t, lead)
            if c == inf:
                continue
            _, gf, _ = signal_branches(pi0, t, mu, cat, A, F)
            per_item.append((gf - lam0 * c, -c, t))
        if not per_item:
            return None
        t_lead = max(per_item)[2]
        w, wdiag = choose_wave_size(
            E.P.batch,
            lambda w_: E.c_dir(t_lead, lead, w_),
            K,
            len(E.store.returned()),
            pi0,
            beta_H(E.P.batch, True, False, False),
            len(remaining),
        )
        S = remaining[: max(1, min(w, len(remaining)))]
        gamma = E.tail.gamma()
        avail = E.ledger.available("exec")
        cands = []
        while S:
            cands = []
            for t in tiers:
                acts = [E.point.get((t, c)) for c in S]
                if any(a is None or not E.costs.dispatchable(a) or t in E.store.items[a.members[0]].failed for a in acts):
                    continue
                C = E.costs.wave_total(acts)
                if gamma * C > avail + 1e-12:
                    continue
                br, gf, _ = signal_branches(pi0, t, mu, cat, A, F)
                admits = tuple((v, len(S) * pz) for v, pz, _ in br if v >= 0)
                G = standalone_gain(admits, 0.0, K, existing) if K != inf else len(S) * gf
                cands.append({"tier": t, "G": G, "C": C, "net": G - lam0 * C})
            if cands:
                break
            if len(S) == 1:
                rec["explore_end"] = "single_item_unaffordable"
                return None
            S = S[: len(S) // 2]
        best = max(cands, key=lambda d: (d["net"], -d["C"]))
        t = best["tier"]
        reqs = [Request(E.point[t, c], "explore", gain=best["G"] / len(S), reason=f"explore:lambda0={lam0:.4g}") for c in S]
        diag = {
            "phase": "explore",
            "lambda0": lam0,
            "pi0": pi0,
            "m0": self.m0,
            "batch": wdiag,
            "init_tier_candidates": cands,
            "init_tier": t,
            "adaptive_init_tier": E.m.adaptive_init_tier,
        }
        if self.sample_skipped:
            diag["sample_skipped"] = dict(self.sample_skipped)
        return Proposal(reqs, len(reqs), None, diag)

    # ================================================================== scheme selection
    def _select_scheme(self, E: Engine, rec) -> None:
        names = list(E.m.schemes) if E.m.partition else ["single"]
        if E.m.partition and E.m.paid_view and E.m.paid_view not in names:
            names.append(E.m.paid_view)
        schemes = schemes_from_specs(E.bucket_specs, names, tuple(E.paid_feats))
        sample = [c for c in self.sample if E.store.items[c].status == "judged"]
        mu = self._mu(E)
        existing = self._existing(E)
        pbar = E.pi_bar()
        unjudged = [c for c in E.cands if E.store.items[c].status == "unjudged"]
        evals = []
        for sc in schemes:
            if sc.paid and not E.pay_feature_sample(sc.feature, self.sample):
                evals.append({"scheme": sc.name, "skipped": "part_budget"})
                continue
            vals = E.proxy_values(sc.feature)
            if sc.paid:
                # only sample values are known: bucket sizes are estimated from the sample
                s_assign = sc.assign([c for c in self.sample if c in vals], vals)
                n_s = max(1, sum(len(v) for v in s_assign.values()))
                sizes = {b: len(v) / n_s * len(unjudged) for b, v in s_assign.items()}
                all_c = {t: np.sort(np.array([E.c_dir(t, c) for c in unjudged], float)) for t in E.tiers}
                bucket_cost = {
                    b: {t: np.quantile(all_c[t][np.isfinite(all_c[t])], (np.arange(max(1, round(sz))) + 0.5) / max(1, round(sz))) for t in E.tiers}
                    for b, sz in sizes.items()
                }
                bucket_sample = {b: [c for c in v if c in set(sample)] for b, v in s_assign.items()}
            else:
                assign = sc.assign(E.cands, vals)
                sizes, bucket_cost, bucket_sample = {}, {}, {}
                sset = set(sample)
                for b, ids in assign.items():
                    un = [c for c in ids if E.store.items[c].status == "unjudged"]
                    sizes[b] = len(un)
                    arr = {t: np.sort(np.array([E.c_dir(t, c) for c in un], float)) for t in E.tiers}
                    bucket_cost[b] = {t: v[np.isfinite(v)] for t, v in arr.items()}
                    bucket_sample[b] = [c for c in ids if c in sset]
            hulls, pis = {}, {}
            for b in sizes:
                ps = [E.store.items[c].p for c in bucket_sample[b]]
                pis[b] = (E.P.kappa * pbar + sum(ps)) / (E.P.kappa + len(ps))
                hulls[b] = upper_hull(self._unit_points(E, b, bucket_cost[b], pis[b], mu, existing), b)
            gap = None
            if E.contract.has_floor:
                ub_info = {b: (sizes[b], len(bucket_sample[b])) for b in sizes}
                gap = E.floor_gap(E.predicted_utility(pis, unjudged_buckets=ub_info))
            alloc = self._allocate(E, hulls, rec, need=gap)
            evals.append(
                {
                    "scheme": sc.name,
                    "value": alloc.value,
                    "spent": alloc.spent,
                    "feasible": alloc.feasible,
                    "gap": gap,
                    "lambda": alloc.lam,
                    "pis": pis,
                    "sizes": sizes,
                    "n_buckets": len(sizes),
                }
            )
        valid = [e for e in evals if "value" in e]

        def _scheme_rank(e: dict) -> tuple:
            if E.contract.mode == "utility":
                gap_rem = max(0.0, (e["gap"] or 0.0) - e["value"])
                if e["feasible"]:
                    return (1, -round(e["spent"], 12), -round(gap_rem, 12), -e["n_buckets"])
                return (0, -round(gap_rem, 12), -round(e["spent"], 12), -e["n_buckets"])
            if E.contract.mode == "dual":
                return (int(bool(e["feasible"])), round(e["value"], 12), -round(e["spent"], 12), -e["n_buckets"])
            return (round(e["value"], 12), -round(e["spent"], 12), -e["n_buckets"])

        best = max(valid, key=_scheme_rank) if valid else {"scheme": "single"}
        chosen = next(s for s in schemes if s.name == best["scheme"])
        if chosen.paid and not E.pay_feature_full(chosen.feature):
            chosen = next(s for s in schemes if s.feature is None)
        vals = E.proxy_values(chosen.feature)
        assign = chosen.assign(E.cands, vals)
        # scan direction: sample rank correlation between proxy and p̂ (reverse only on significant
        # negative evidence); buckets with enough own samples use their own estimate.
        feat = chosen.feature or (E.P.single_proxy if E.m.direction else None)
        directions = {}
        fv = E.proxy_values(feat) if feat else {}
        xs = [fv[c] for c in sample if c in fv]
        ps = [E.store.items[c].p for c in sample if c in fv]
        g_dir = direction(xs, ps, E.P.direction_z) if feat and E.m.direction else (1, 0.0)
        for b, ids in assign.items():
            sb = [c for c in sample if c in set(ids) and c in fv]
            if E.m.direction and feat and len(sb) >= 8:
                directions[b] = direction([fv[c] for c in sb], [E.store.items[c].p for c in sb], E.P.direction_z)
            else:
                directions[b] = g_dir
        E.set_partition(chosen, assign, directions)
        E.refresh_bucket_stats()
        cov = {
            "target_m0": len(self.sample),
            "valid_judged": len(sample),
            "skipped": dict(self.sample_skipped),
            "missing": max(0, len(self.sample) - len(sample)),
            "complete": len(sample) == len(self.sample) and not self.sample_skipped,
            "biased": bool(self.sample_skipped),
        }
        E.stats["sample_coverage"] = cov
        rec["scheme_selection"] = {
            "evaluations": evals,
            "chosen": chosen.name,
            "directions": directions,
            "global_direction": g_dir,
            "sample_coverage": cov,
        }

    # ================================================================== execution
    def _execute(self, E: Engine, rec) -> Proposal:
        self.exec_waves += 1
        if self.frozen is not None:
            return self._execute_frozen(E, rec)
        K = E.contract.K
        vp: ValuationParams = E.P.valuation
        mu = self._mu(E)
        existing = self._existing(E)
        pis = {b: B.local_pi(E.P.kappa_local) for b, B in E.buckets.items()}
        points: dict[str, list[PlanPoint]] = {}
        meta: dict[str, dict] = {}
        for b, B in E.buckets.items():
            if B.n_rem > 0:
                points[b] = self._unit_points(E, b, self._bucket_arrays(E, b), pis[b], mu, existing)
                meta[b] = {"kind": "bucket", "bucket": b}
            cl = E.closed_available(b)
            if cl:
                pc = sum(E.store.items[c].p_closed or 0 for c in cl) / len(cl)
                u = f"{b}|closed"
                carr = {t: np.sort(np.array([c_ for c_ in (E.c_dir(t, c) for c in cl) if c_ != inf], float)) for t in E.tiers}
                points[u] = self._unit_points(E, u, carr, pc, mu, existing)
                meta[u] = {"kind": "closed", "bucket": b, "ids": cl}
        up_units = self._upgrade_units(E, mu) if E.m.upgrades else {}
        hulls = {u: upper_hull(p, u) for u, p in points.items()}
        hulls.update(up_units)  # already hulls
        pred = E.predicted_utility(pis) if E.contract.has_floor else None
        gap = E.floor_gap(pred) if pred is not None else None
        if E.contract.mode == "utility" and gap is not None and gap <= 0:
            return Proposal([], 0, "floor_reached", {"phase": "execute", "predicted": pred, "floor_gap": gap})
        alloc = self._allocate(E, hulls, rec, need=gap)
        lam_d = alloc.lam
        # ---- reduced plans: admitted only if Δ_b(s;d) > 0 at λ_d after the physical prescreen
        red_diag = []
        admitted: dict[str, list[PlanPoint]] = {}
        group_windows: dict[tuple, list] = {}
        if E.m.groups:
            for b, B in E.buckets.items():
                if B.n_rem <= 0:
                    continue
                d_pts = {p.tier: p for p in points.get(b, []) if p.name.startswith("direct:") and p.detail.get("coverage") == 1.0}
                for kind, k in E.m.groups:
                    for t in E.tiers:
                        ev = self._eval_reduced(E, b, B, kind, t, k, pis[b], mu, existing, lam_d, d_pts.get(t), vp)
                        if ev is None:
                            continue
                        red_diag.append(ev["diag"])
                        if ev["admitted"]:
                            admitted.setdefault(b, []).append(ev["point"])
                            group_windows[b, kind, t, k] = ev["groups"]
        lam = lam_d
        used_alloc = alloc
        if admitted:
            hulls2 = dict(hulls)
            for b, pts in admitted.items():
                hulls2[b] = upper_hull(points.get(b, []) + pts, b)
            alloc2 = self._allocate(E, hulls2, rec, need=gap)
            ch2 = self._choices(hulls2, alloc2)
            if any(p.structure in ("S1", "S2") for p in ch2.values()):
                hulls, used_alloc, lam = hulls2, alloc2, alloc2.lam
            # else: no reduction would be dispatched -> keep the groups-off schedule exactly
        choices = self._choices(hulls, used_alloc)
        reqs, bucket_diag = self._next_steps(E, choices, meta, lam, mu, group_windows, pis)
        reqs.sort(key=lambda r: (-(r.gain / max(r.predicted, 1e-15)), r.action.key))
        stop = None
        if not reqs:
            reqs = self._optimistic(E, pis, mu, lam, rec)
            if not reqs:
                stop = "no_positive_gain" if E.ledger.available("exec") > 0 else "budget_exhausted"
                if all(B.n_rem == 0 for B in E.buckets.values()) and not up_units:
                    stop = "domain_exhausted"
        # ---- adaptive wave size
        lead = reqs[0] if reqs else None
        w, wdiag = (E.P.batch.fixed, {"mode": "none"})
        if lead is not None:
            lb = E.store.items[lead.action.members[0]].bucket
            unc = any(bucket_uncertainty(B, E.P.kappa) > E.P.batch.uncertain_rel_sd for B in E.buckets.values() if B.n_rem)
            ratios = sorted((r.gain / max(r.predicted, 1e-15) for r in reqs[:2]), reverse=True)
            close = len(ratios) == 2 and ratios[0] > 0 and (ratios[0] - ratios[1]) / ratios[0] < E.P.batch.close_ratio
            boundary = K != inf and (abs(mu - E.last_mu) > 1e-12 or (E.last_returned_n < K <= len(E.store.returned())))
            w, wdiag = choose_wave_size(
                E.P.batch,
                lambda w_: E.costs.call(lead.action, w_),
                K,
                len(E.store.returned()),
                pis.get(lb, 0.2),
                beta_H(E.P.batch, unc, close, boundary),
                len(reqs),
            )
        E.last_mu = mu
        E.last_returned_n = len(E.store.returned())
        probes, probe_diag = self._probes(E, choices, lam, mu, pis, reqs[:w], vp) if lam > 0 else ([], {"skipped": "lambda=0"})
        diag = {
            "phase": "execute",
            "lambda": lam,
            "lambda_direct_only": lam_d,
            "mu_K": mu,
            "scheme": E.scheme.name,
            "alloc": {"value": used_alloc.value, "spent": used_alloc.spent, "feasible": used_alloc.feasible, "increments": used_alloc.increments},
            "buckets": bucket_diag,
            "reduced": red_diag,
            "frontier": {
                u: [(p.name, round(float(p.G), 6), round(float(p.C), 6)) for p in h]
                for u, h in hulls.items()
                if not u.startswith("up:")
            },
            "n_upgrade_units": len(up_units),
            "batch": wdiag,
            "probes": probe_diag,
            "predicted": pred,
            "floor_gap": gap,
        }
        if not E.m.rewave and self.exec_waves >= self.freeze_after_waves and self.frozen is None:
            self.frozen = {
                "lam": lam,
                "choices": {u: p for u, p in choices.items() if not u.startswith("up:")},
                "pis": dict(pis),
            }
            diag["frozen"] = True
        return Proposal(probes + reqs, w, stop, diag)

    def _choices(self, hulls, alloc) -> dict[str, PlanPoint]:
        out = {}
        for u, h in hulls.items():
            j = alloc.reached.get(u, 0)
            if alloc.partial and alloc.partial[0] == u:
                j = alloc.partial[1]
            if j > 0:
                out[u] = h[j]
        return out

    # ------------------------------------------------------------------ reduced plans
    def _group_window(self, E: Engine, b, kind, t, k, limit=None):
        """Next eligible frozen groups in scan order (cached until a window member changes)."""
        key = (b, kind, t, k)
        cached = self._wcache.get(key)
        if cached is not None and not (cached[3] & E.touched_wave) and E.map_version == cached[4]:
            return cached[0], cached[1], cached[2]
        res = self._group_window_scan(E, b, kind, t, k, limit)
        members = {c for g, _, _, _ in res[0] for c in g.members}
        self._wcache[key] = (*res, members | res[3], E.map_version)
        return res[0], res[1], res[2]

    def _group_window_scan(self, E: Engine, b, kind, t, k, limit=None):
        limit = limit or E.P.group_window
        seen_members: set[str] = set()
        lst = E.group_index.get((b, kind, t, k), [])
        key = (b, kind, t, k)
        i = self._gptr.get(key, 0)
        out, scanned = [], 0
        def dead(g):  # used, non-dispatchable, or fewer than two members can ever need a same-tier judgment
            if g.key in E.used_groups or not E.costs.dispatchable(g):
                return True
            r_t = E.store.rank[t]
            live = 0
            for c in g.members:
                it = E.store.items[c]
                if (
                    it.status != "closed"
                    and t not in it.ev
                    and t not in it.failed
                    and (it.best is None or E.store.rank[it.best] < r_t)
                ):
                    live += 1
            return live < 2

        while i < len(lst) and dead(lst[i]):
            i += 1
        self._gptr[key] = i
        j = i
        while j < len(lst) and scanned < limit:
            g = lst[j]
            j += 1
            if g.key in E.used_groups or not E.costs.dispatchable(g):
                continue
            scanned += 1
            seen_members.update(g.members)
            if kind == "S1" and E.group_known_positive(g, t):
                continue  # an existing same-tier positive already opens the group: price members directly
            fr = E.fresh_positions(g, t)
            if len(fr) < 2:
                continue
            cd = [E.c_dir(t, g.members[x]) for x in fr]
            if any(c == inf for c in cd):
                continue
            cg = E.costs.call(g, E.P.reference_w)
            out.append((g, fr, cg, cd))
        # unused groups left in scan order, extrapolated from the window (no full-list pass)
        remaining = scanned if j >= len(lst) else round((len(lst) - i) * scanned / max(1, j - i))
        return out, scanned, remaining, seen_members

    def _eval_reduced(self, E: Engine, b, B, kind, t, k, pi, mu, existing, lam, d_point, vp):
        stats = E.catalog.structure(kind, t, k)
        if stats is None or d_point is None or not E.group_index.get((b, kind, t, k)):
            return None
        so = B.structs.get((kind, t, k))
        base = {"bucket": b, "kind": kind, "tier": t, "k": k}
        if so is not None and so.exited:
            return {"admitted": False, "diag": base | {"reason": f"exited:{so.exit_reason}"}, "groups": []}
        window, scanned, remaining = self._group_window(E, b, kind, t, k)
        rho_ok = [x for x in window if x[2] / sum(x[3]) < vp.rho_max]
        if not rho_ok:
            return {"admitted": False, "diag": base | {"reason": "physical_prescreen", "window": len(window)}, "groups": []}
        A, F, K, cat = E.contract.A, E.contract.F, E.contract.K, E.catalog
        tau = tau_K(mu, A, F)
        est = structure_estimate(stats, so, pi, tau, k, vp)
        # extrapolate the window to the bucket's remaining eligible groups
        scale = max(1.0, remaining / max(1, scanned))
        n_mem_w = sum(len(x[1]) for x in rho_ok)
        n_mem = min(float(B.n_rem), n_mem_w * scale)
        f = n_mem / max(1, n_mem_w)
        c_groups = f * sum(cg + est.q_verify * sum(cd) for _, _, cg, cd in rho_ok)
        cost_members = f * sum(sum(cd) for _, _, _, cd in rho_ok)
        rest_n = max(0, round(B.n_rem - n_mem))
        rest_cost = max(0.0, B.cost_sum[t] - cost_members)
        lost = 0.0
        if vp.lost_upgrade and E.m.upgrades and t != E.ref.tier:
            i = E.tiers.index(t)
            his = {hi: B.cost_sum[hi] / max(1, B.n_rem) for hi in E.tiers[i + 1 :] if B.cost_sum.get(hi, 0) > 0}
            if his:
                lost = cascade_bonus_net(cascade_bins(cat, t, list(his), pi, mu, A, F, his, lam), lam)
        pt = reduced_point(b, est, n_mem, c_groups, rest_n, rest_cost, pi, mu, cat, A, F, K, existing, lost)
        delta = (pt.G - d_point.G) + lam * (d_point.C - pt.C)
        admitted = delta > 0
        diag = base | {
            "G_s": pt.G,
            "C_s": pt.C,
            "G_d": d_point.G,
            "C_d": d_point.C,
            "delta": delta,
            "lambda": lam,
            "q_verify": est.q_verify,
            "r1": est.r1,
            "r0": est.r0,
            "risk_factor": est.risk_factor,
            "window_groups": len(rho_ok),
            "n_members_est": n_mem,
            "rho_phys_mean": sum(x[2] / sum(x[3]) for x in rho_ok) / len(rho_ok),
            # implied shared-cost fraction under the affine model: ρ = 1 - σ (1 - 1/k)
            "sigma_implied": (1 - sum(x[2] / sum(x[3]) for x in rho_ok) / len(rho_ok)) / max(1e-9, 1 - 1 / k),
            "admitted": admitted,
            "reason": "delta>0" if admitted else "delta<=0",
        }
        per_group = []
        _, gfirst, _ = signal_branches(pi, t, mu, cat, A, F)
        for g, fr, cg, cd in rho_ok:
            m = len(fr)
            du = pt.detail["delta_u_members"] / max(1e-12, pt.detail["n_members"])
            gain = m * gfirst + m * du - lost * est.skip * m
            cost = cg + est.q_verify * sum(cd)
            per_group.append((g, fr, gain, cost))
        return {"admitted": admitted, "point": pt, "diag": diag, "groups": per_group}

    # ------------------------------------------------------------------ upgrades
    def _upgrade_units(self, E: Engine, mu_global: float) -> dict[str, list[PlanPoint]]:
        """Per-candidate re-check units.

        Hulls are cached per candidate and only recomputed for candidates touched since the last
        wave (new evidence, calibration, dispatch) unless the quota boundary values that define
        μ_{-i} moved, which triggers a full refresh. No per-wave full-table re-valuation.
        """
        A, F, cat = E.contract.A, E.contract.F, E.catalog
        idx = E.store.index
        sig = (idx.kth(int(idx.K)), idx.kth(int(idx.K) + 1)) if (E.m.mu and idx.K != inf) else None
        if sig != getattr(self, "_up_sig", "init") or not hasattr(self, "_up_active"):
            todo = [c for (_b, t), cids in E.store.support.items() if t != E.ref.tier for c in cids]
            self._up_active = {}
            self._up_sig = sig
        else:
            todo = list(E.dirty)
        E.dirty.clear()
        for cid in todo:
            it = E.store.items[cid]
            self._up_active.pop(cid, None)
            t = it.best
            if it.status != "judged" or t is None or t == E.ref.tier or it.inflight or it.witness_of:
                continue
            i = E.store.rank.get(t, -1)
            his_t = [hi for hi in E.tiers if E.store.rank.get(hi, -1) > i]
            if not his_t:
                continue
            mu = E.store.mu_minus(cid) if E.m.mu else 0.0
            his = {hi: E.c_dir(hi, cid) for hi in his_t if hi not in it.ev and hi not in it.failed and E.c_dir(hi, cid) != inf}
            pts = upgrade_unit_points(cid, t, it.p, it.p0, mu, his, cat, A, F) if his else []
            if pts:
                self._up_active[cid] = (max(p.G / p.C for p in pts), upper_hull(pts, f"up:{cid}"))
        if len(self._up_active) > E.P.max_upgrade_units:
            keep = heapq.nsmallest(E.P.max_upgrade_units, ((-v[0], c) for c, v in self._up_active.items()))
            return {f"up:{c}": self._up_active[c][1] for _, c in keep}
        return {f"up:{cid}": v[1] for cid, v in self._up_active.items()}

    # ------------------------------------------------------------------ next steps
    def _next_steps(self, E: Engine, choices, meta, lam, mu, group_windows, pis):
        reqs: list[Request] = []
        diag = {}
        look = E.P.scan_lookahead
        for u, p in sorted(choices.items()):
            if u.startswith("up:"):
                cid = u[3:]
                a = E.point[p.tier, cid]
                reqs.append(Request(a, "upgrade", gain=p.G, predicted=p.C, reason=f"{p.name} G_up={p.G:.4g} lam={lam:.4g}"))
                continue
            info = meta.get(u, {})
            b = info.get("bucket", u)
            diag[u] = {"plan": p.name, "G": p.G, "C": p.C, "net": p.G - lam * p.C, "pi": pis.get(b), "n": p.detail.get("n")}
            c_max = p.detail.get("c_max", inf)
            if info.get("kind") == "closed":
                n_plan = p.detail.get("n", 1)
                up_cost = p.detail.get("upgrade_cost", 0.0) / max(1, n_plan)
                g_item = p.G / max(1, n_plan)
                for c in info["ids"][:look]:
                    self._scan_req(E, reqs, c, p.tier, g_item, up_cost, lam, f"{u}:{p.name}", c_max)
                continue
            if p.structure in ("S1", "S2"):
                key = (b, p.structure, p.tier, int(p.name.split(":k")[-1]))
                for g, fr, gain, cost in group_windows.get(key, [])[: max(1, look // max(1, key[3]))]:
                    if gain > 0 and gain - lam * cost >= -1e-12:
                        reqs.append(Request(g, "group", gain=gain, predicted=cost, fresh=fr, reason=f"{p.name}"))
                rest_n = p.detail.get("rest_n", 0)
                if rest_n > 0:
                    _, gfirst, _ = signal_branches(pis[b], p.tier, mu, E.catalog, E.contract.A, E.contract.F)
                    in_groups = {g.members[j] for g, fr, _, _ in group_windows.get(key, []) for j in fr}
                    for c in E.next_scan(b, look):
                        if c in in_groups:
                            continue
                        self._scan_req(E, reqs, c, p.tier, gfirst, 0.0, lam, f"{p.name}:rest")
                continue
            # direct / cascade
            n_plan = p.detail.get("n", 1)
            up_cost = p.detail.get("upgrade_cost", 0.0) / max(1, n_plan)
            g_item = p.G / max(1, n_plan)
            # walk the scan order until `look` items pass the plan's cost cap (c_max coverage)
            got = 0
            for c in E.iter_scan(b):
                n0 = len(reqs)
                self._scan_req(E, reqs, c, p.tier, g_item, up_cost, lam, p.name, c_max)
                got += len(reqs) - n0
                if got >= look:
                    break
        return reqs, diag

    def _scan_req(self, E, reqs, c, tier, g_item, extra_cost, lam, reason, c_max=inf):
        a = E.point.get((tier, c))
        if a is None or not E.costs.dispatchable(a) or tier in E.store.items[c].failed:
            return
        cost = E.c_dir(tier, c)
        if cost > c_max * (1 + 1e-9):
            return
        if g_item > 0 and g_item - lam * (cost + extra_cost) >= -1e-12:
            reqs.append(Request(a, "scan", gain=g_item, predicted=cost + extra_cost, reason=reason))

    def _optimistic(self, E: Engine, pis, mu, lam, rec) -> list[Request]:
        """Optimistic (UCB) first-judgment gains guard against premature small-sample exits."""
        A, F, cat = E.contract.A, E.contract.F, E.catalog
        out = []
        z = E.P.optimistic_z
        avail = E.ledger.available("exec")
        for b, B in E.buckets.items():
            if B.n_rem <= 0:
                continue
            pi = pis[b]
            ucb = min(1.0, pi + z * sqrt(max(pi * (1 - pi), 1e-6) / (E.P.kappa + B.n_sample + 1)))
            best = None
            for t in E.tiers:
                if B.cost_sum[t] <= 0:
                    continue
                c = B.cost_sum[t] / B.n_rem
                h1, f1 = cat.h1f1(t, tau_K(mu, A, F))
                gu = G_first(ucb, h1, f1, mu, A, F)
                if gu - lam * c > 0 and c <= avail and (best is None or (gu - lam * c) / c > best[0]):
                    best = ((gu - lam * c) / c, t, gu)
            if best:
                for c_ in E.next_scan(b, 8):
                    self._scan_req(E, out, c_, best[1], best[2], 0.0, lam, f"optimistic:{b}:ucb={ucb:.3g}")
        if out:
            rec["optimistic"] = len(out)
        return out

    # ------------------------------------------------------------------ probes (§5.1)
    def _probes(self, E: Engine, choices, lam, mu, pis, scheduled, vp):
        alpha = E.m.probe_alpha
        cap = alpha * E.contract.budgets.exec
        diag = {"cap": cap, "used": E.ledger.extra_used(), "considered": []}
        if alpha <= 0 or not E.m.groups or cap - E.ledger.extra_used() <= 0:
            diag["skipped"] = "alpha=0" if alpha <= 0 else "cap_exhausted"
            return [], diag
        A, F, cat = E.contract.A, E.contract.F, E.catalog
        sched = {(r.action.tier, r.action.members[0]) for r in scheduled if r.action.kind == "S0"}
        out = []
        budget_left = cap - E.ledger.extra_used()
        opt_vp = ValuationParams(
            cascade=vp.cascade,
            conservative_z=-abs(vp.conservative_z),
            struct_prior_n=vp.struct_prior_n,
            rho_max=vp.rho_max,
            risk_factor_bounds=vp.risk_factor_bounds,
            lost_upgrade=vp.lost_upgrade,
        )
        n_probes = 0
        for u, p in sorted(choices.items()):
            if u.startswith("up:") or "|" in u or n_probes >= E.P.probes_per_wave:
                continue
            b = u
            B = E.buckets[b]
            t = p.tier
            for kind, k in E.m.groups:
                stats = cat.structure(kind, t, k)
                if stats is None:
                    continue
                so = B.structs.get((kind, t, k))
                if so is not None and (so.exited or so.paired_n >= E.P.probe_min_pairs):
                    continue
                lst = [g for g in E.group_index.get((b, kind, t, k), []) if g.key not in E.used_groups]
                if not lst:
                    continue
                pi = pis[b]
                est = structure_estimate(stats, so, pi, tau_K(mu, A, F), k, opt_vp)
                best = None
                for g in lst[:64]:
                    if not E.costs.dispatchable(g):
                        continue
                    cd = [E.c_dir(t, c) for c in g.members]
                    if any(c == inf for c in cd):
                        continue
                    cg = E.costs.call(g, E.P.reference_w)
                    if cg / sum(cd) >= vp.rho_max:
                        continue
                    if any(
                        E.store.items[c].status == "closed"
                        or c in E.group_inflight
                        or t in E.store.items[c].failed
                        for c in g.members
                    ):
                        continue
                    missing = [c for c in g.members if t not in E.store.items[c].ev and (t, c) not in sched and t not in E.store.items[c].inflight]
                    c_extra = cg + sum(E.c_dir(t, c) for c in missing)
                    if best is None or c_extra < best[0]:
                        best = (c_extra, g, missing, cg, cd)
                if best is None:
                    continue
                c_extra, g, missing, cg, cd = best
                m = len(g.members)
                h1, f1 = cat.h1f1(t, tau_K(mu, A, F))
                admit_branch = pi * h1 * (A - mu) - (1 - pi) * f1 * (F + mu) > 0
                d_gain = m * ((F + mu) * (1 - pi) * min(est.r0, f1) - (A - mu) * pi * min(est.r1, h1)) if admit_branch else 0.0
                d_cost = sum(cd) - (cg + est.q_verify * sum(cd))
                delta_opt = d_gain + lam * d_cost
                # If the bucket currently runs a superior non-direct plan (e.g. cascade or another
                # reduction), deduct its per-item net advantage over same-tier direct (§5.1).
                surplus = 0.0
                if not p.name.startswith(f"direct:{t}:") and B.n_rem > 0:
                    cov_f = float(p.detail.get("coverage", 1.0))
                    arr_t = E.sorted_costs(b, t)
                    if len(arr_t):
                        n_d = max(1, ceil(cov_f * len(arr_t) - 1e-9))
                        d_cov = scan_point(b, t, n_d, float(arr_t[:n_d].sum()), pi, mu, cat, A, F, E.contract.K, self._existing(E))
                        net_cur_item = (p.G - lam * p.C) / max(1, p.detail.get("n", 1))
                        net_dir_item = (d_cov.G - lam * d_cov.C) / n_d
                        surplus = max(0.0, net_cur_item - net_dir_item)
                delta_vs_cur = delta_opt - m * surplus
                per_group_cost = cg + est.q_verify * sum(cd)
                pz1 = pi * h1 + (1.0 - pi) * f1
                quota_groups = (E.contract.K / max(m * pz1, 1e-6)) if (E.contract.K != inf and admit_branch) else inf
                cap_groups = max(0.0, B.n_rem / max(1, m) - 1.0)
                n_rem = min(
                    float(len(lst) - 1),
                    cap_groups,
                    quota_groups,
                    E.ledger.available("exec") / max(per_group_cost, 1e-12),
                )
                lhs = n_rem * max(0.0, delta_vs_cur)
                rhs = lam * c_extra
                row = {
                    "bucket": b,
                    "kind": kind,
                    "tier": t,
                    "k": k,
                    "delta_opt": delta_opt,
                    "delta_vs_current": delta_vs_cur,
                    "n_rem": n_rem,
                    "lhs": lhs,
                    "rhs": rhs,
                    "c_extra": c_extra,
                }
                ok = lhs > rhs and c_extra <= budget_left
                row["admitted"] = ok
                diag["considered"].append(row)
                if not ok:
                    continue
                out.append(Request(g, "probe_group", fresh=tuple(range(m)), extra=True, predicted=cg, reason=f"probe:{kind}:{t}:k{k}", probe_id=g.key))
                for c in missing:
                    sched.add((t, c))
                    out.append(Request(E.point[t, c], "probe_pair", extra=True, predicted=E.c_dir(t, c), reason=f"probe_pair:{g.key[:16]}", probe_id=g.key))
                budget_left -= c_extra
                n_probes += 1
                if n_probes >= E.P.probes_per_wave:
                    break
        return out, diag

    # ------------------------------------------------------------------ frozen execution
    def _execute_frozen(self, E: Engine, rec) -> Proposal:
        """Probe-then-freeze / no re-wave ablation: reuse the first plan and λ."""
        lam = self.frozen["lam"]
        K = E.contract.K
        mu = self._mu(E)
        pis = {b: self.frozen.get("pis", {}).get(b, B.pi_rand) for b, B in E.buckets.items()}
        pred = E.predicted_utility(pis) if E.contract.has_floor else None
        gap = E.floor_gap(pred) if pred is not None else None
        if E.contract.mode == "utility" and gap is not None and gap <= 0:
            return Proposal([], 0, "floor_reached", {"phase": "execute_frozen", "lambda": lam, "predicted": pred, "floor_gap": gap})
        reqs: list[Request] = []
        look = E.P.scan_lookahead
        bucket_diag = {}
        for u, p in sorted(self.frozen["choices"].items()):
            if u.startswith("up:") or p.name == DEFER:
                continue
            n_plan = max(1, p.detail.get("n", 1))
            c_max = p.detail.get("c_max", inf)
            if u.endswith("|closed"):
                b = u.split("|", 1)[0]
                ids = E.closed_available(b)
                if not ids:
                    continue
                up_cost = p.detail.get("upgrade_cost", 0.0) / n_plan
                g_item = p.G / n_plan
                bucket_diag[u] = {"plan": p.name, "frozen": True}
                for c in ids[:look]:
                    self._scan_req(E, reqs, c, p.tier, g_item, up_cost, lam, f"frozen:{u}:{p.name}", c_max)
                continue
            b = u
            B = E.buckets.get(b)
            if B is None or B.n_rem <= 0:
                continue
            bucket_diag[u] = {"plan": p.name, "frozen": True}
            if p.structure in ("S1", "S2"):
                k = int(p.name.split(":k")[-1])
                so = B.structs.get((p.structure, p.tier, k))
                _, gfirst, _ = signal_branches(pis[b], p.tier, mu, E.catalog, E.contract.A, E.contract.F)
                if so is not None and so.exited:
                    bucket_diag[u]["fallback"] = f"exited:{so.exit_reason}"
                    got = 0
                    for c in E.iter_scan(b):
                        n0 = len(reqs)
                        self._scan_req(E, reqs, c, p.tier, gfirst, 0.0, lam, f"frozen_exit:{p.name}")
                        got += len(reqs) - n0
                        if got >= look:
                            break
                    continue
                window, _, _ = self._group_window(E, b, p.structure, p.tier, k)
                rho_ok = [x for x in window if x[2] / sum(x[3]) < E.P.valuation.rho_max]
                q_verify = float(p.detail.get("q_verify", 1.0))
                n_mem_p = max(1e-12, float(p.detail.get("n_members", 1.0)))
                du = float(p.detail.get("delta_u_members", 0.0)) / n_mem_p
                loss_m = float(p.detail.get("lost_upgrade", 0.0)) / n_mem_p
                for g, fr, cg, cd in rho_ok[: max(1, look // max(1, k))]:
                    m = len(fr)
                    gain = m * (gfirst + du + loss_m)
                    cost = cg + q_verify * sum(cd)
                    if gain > 0 and gain - lam * cost >= -1e-12:
                        reqs.append(Request(g, "group", gain=gain, predicted=cost, fresh=fr, reason=f"frozen:{p.name}"))
                if p.detail.get("rest_n", 0) > 0 or not rho_ok:
                    in_groups = {g.members[j] for g, fr, _, _ in rho_ok for j in fr}
                    for c in E.next_scan(b, look):
                        if c in in_groups:
                            continue
                        self._scan_req(E, reqs, c, p.tier, gfirst, 0.0, lam, f"frozen:{p.name}:rest")
                continue
            up_cost = p.detail.get("upgrade_cost", 0.0) / n_plan
            g_item = p.G / n_plan
            got = 0
            for c in E.iter_scan(b):
                n0 = len(reqs)
                self._scan_req(E, reqs, c, p.tier, g_item, up_cost, lam, f"frozen:{p.name}", c_max)
                got += len(reqs) - n0
                if got >= look:
                    break
        up_units = self._upgrade_units(E, mu) if E.m.upgrades else {}
        for u, hull in up_units.items():
            best = max(hull[1:], key=lambda pt: (pt.G - lam * pt.C, -pt.C))
            if best.G - lam * best.C >= 0:
                reqs.append(Request(E.point[best.tier, u[3:]], "upgrade", gain=best.G, predicted=best.C, reason=f"frozen:{best.name}"))
        reqs.sort(key=lambda r: (-(r.gain / max(r.predicted, 1e-15)), r.action.key))
        stop = None
        if not reqs:
            stop = "no_positive_gain" if E.ledger.available("exec") > 0 else "budget_exhausted"
            if all(B.n_rem == 0 for B in E.buckets.values()) and not up_units:
                stop = "domain_exhausted"
        lead = reqs[0] if reqs else None
        w, wdiag = (E.P.batch.fixed, {"mode": "none"})
        if lead is not None:
            lb = E.store.items[lead.action.members[0]].bucket
            unc = any(bucket_uncertainty(B, E.P.kappa) > E.P.batch.uncertain_rel_sd for B in E.buckets.values() if B.n_rem)
            ratios = sorted((r.gain / max(r.predicted, 1e-15) for r in reqs[:2]), reverse=True)
            close = len(ratios) == 2 and ratios[0] > 0 and (ratios[0] - ratios[1]) / ratios[0] < E.P.batch.close_ratio
            boundary = K != inf and (abs(mu - E.last_mu) > 1e-12 or (E.last_returned_n < K <= len(E.store.returned())))
            w, wdiag = choose_wave_size(
                E.P.batch,
                lambda w_: E.costs.call(lead.action, w_),
                K,
                len(E.store.returned()),
                pis.get(lb, 0.2),
                beta_H(E.P.batch, unc, close, boundary),
                len(reqs),
            )
        E.last_mu = mu
        E.last_returned_n = len(E.store.returned())
        return Proposal(reqs, w, stop, {"phase": "execute_frozen", "lambda": lam, "buckets": bucket_diag, "batch": wdiag, "predicted": pred, "floor_gap": gap})
