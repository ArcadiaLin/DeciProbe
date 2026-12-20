"""Plan valuation for one selection unit (§3.1, §3.2, §3.3).

Builds (cost, gain) points for a bucket's remaining work:
  * direct(t)        first-judgment scan at tier t (binary-signal Ĝ_first; joint top-K admits),
  * cascade(t->t')   direct(t) plus selective upgrade of low-score bins with positive Ĝ_up,
  * reduced(s,t,k)   existence / unique-witness reduction with conditional fallback cost,
plus per-candidate cross-tier re-check units. All estimates use only catalog statistics, paid
observations and online counts.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import inf, sqrt

from .catalog import Catalog, StructureStats
from .catalog_build import TRANSITION_EDGES
from .frontier import PlanPoint, standalone_gain
from .layer1 import StructOnline
from .utility import G_first, G_up, g, tau_K, transition_deltas


@dataclass(frozen=True)
class ValuationParams:
    cascade: bool = True
    conservative_z: float = 1.0
    struct_prior_n: float = 4.0
    rho_max: float = 1.0
    risk_factor_bounds: tuple[float, float] = (0.25, 4.0)
    lost_upgrade: bool = True
    quota_mode: str = "mass"  # mass | independent | auto (only with slot contention)
    dp_max_items: int = 32
    incremental_quota: bool = False
    multi_branch: bool = False

    def __post_init__(self):
        if self.quota_mode not in ("mass", "independent", "auto") or self.dp_max_items < 1:
            raise ValueError("invalid quota_mode or dp_max_items")


def signal_branches(pi: float, tier: str, mu: float, cat: Catalog, A: float, F: float):
    """Per-item first-judgment admits [(g(p_z), P(z))] and Ĝ_first at the boundary τ_K(μ)."""
    tau = tau_K(mu, A, F)
    h1, f1 = cat.h1f1(tier, tau)
    out = []
    for h, f in ((h1, f1), (1 - h1, 1 - f1)):
        pz = pi * h + (1 - pi) * f
        if pz <= 0:
            continue
        pY = pi * h / pz
        out.append((g(pY, A, F), pz, pY))
    return out, G_first(pi, h1, f1, mu, A, F), (h1, f1, tau)


def scan_point(unit, tier, n, cost, pi, mu, cat, A, F, K, existing, *, name=None, G_other=0.0, detail=None):
    br, gfirst, (h1, f1, tau) = signal_branches(pi, tier, mu, cat, A, F)
    admits = tuple((v, n * pz) for v, pz, _ in br if v >= 0)
    G = standalone_gain(admits, G_other, K, existing) if K != inf else n * gfirst + G_other
    d = {"n": n, "pi": pi, "h1": h1, "f1": f1, "tau": tau, "g_first": gfirst, "mu": mu}
    if detail:
        d.update(detail)
    return PlanPoint(unit, name or f"direct:{tier}", G, cost, tier, "S0", admits, G_other, d)


def _bin_masses(cat: Catalog, tier: str, pi: float):
    edges = TRANSITION_EDGES
    m1, m0 = cat.bin_masses(tier, edges)
    out = []
    for j in range(len(edges) - 1):
        pb = pi * m1[j] + (1 - pi) * m0[j]
        if pb <= 0:
            continue
        out.append((j, 0.5 * (edges[j] + min(edges[j + 1], 1.0)), pb, pi * m1[j] / pb))
    return out


def _upgrade_outcomes(cat, lo, hi, p0, p, mu, A, F, a1, a0, multi_branch):
    """Final gains per trial. The binary control retains only its accepted branch."""
    outcomes = (_admission(p * a1, (1 - p) * a0, A, F),)
    if multi_branch and hi != cat.ref_tier:
        h, f = cat.transition_masses(lo, hi, p0, TRANSITION_EDGES)
        if min(sum(h), sum(f)) >= 1 - 1e-9:
            branches = [(_admission(p * x, (1 - p) * y, A, F), x, y)
                        for x, y in zip(h, f, strict=True) if x or y]
            outcomes = tuple(pair for pair, _, _ in branches if pair[1] > 0)
            a1 = sum(x for (v, _), x, _ in branches if v >= mu)
            a0 = sum(y for (v, _), _, y in branches if v >= mu)
    dp, dm = transition_deltas(p, p >= tau_K(mu, A, F), a1, a0)
    return outcomes, G_up(dp, dm, mu, A, F), dp, dm


def cascade_bins(cat, lo, hi_tiers, pi, mu, A, F, hi_costs, lam_hint=0.0, *, multi_branch=False):
    """Per low-score bin: best upgrade target and its (mass, gain, cost) per item."""
    tau = tau_K(mu, A, F)
    masses = _bin_masses(cat, lo, pi)
    centers = tuple(c for _, c, _, _ in masses)
    acc = {hi: cat.hi_accept_bins(lo, hi, tau, centers) for hi in hi_tiers}
    bins = []
    for idx, (j, center, pb, pY) in enumerate(masses):
        best = None
        for hi in hi_tiers:
            a1, a0 = acc[hi][0][idx], acc[hi][1][idx]
            outcomes, gu, _, _ = _upgrade_outcomes(cat, lo, hi, center, pY, mu, A, F, a1, a0, multi_branch)
            c = hi_costs[hi]
            if gu > 0 and c > 0 and (best is None or gu - lam_hint * c > best[1] - lam_hint * best[2]):
                best = (hi, gu, c, outcomes)
        if best:
            hi, gain, cost, outcomes = best
            bins.append({"bin": j, "center": center, "mass": pb, "pY": pY, "hi": hi,
                         "gain": gain, "cost": cost, "outcomes": outcomes})
    bins.sort(key=lambda b: -b["gain"] / b["cost"])
    return bins


def _admission(tp, fp, A, F):
    """Expected gain and count of a branch, given its joint class masses."""
    mass = tp + fp
    return (g(tp / mass, A, F), mass) if mass > 0 else (0.0, 0.0)


def _cascade_admits(cat, lo, pi, tau, selected, n, A, F):
    # Subtract upgraded bins from BOTH binary scan branches. A bin may
    # straddle tau, so split it using the frozen class-conditional scores.
    h, f = cat.h1f1(lo, tau)
    high = [pi * h, (1 - pi) * f]
    low = [pi * (1 - h), (1 - pi) * (1 - f)]
    above = cat.bin_masses(lo, tuple(max(tau, edge) for edge in TRANSITION_EDGES))
    admits = []
    for b in selected:
        tp = pi * above[0][b["bin"]]
        fp = (1 - pi) * above[1][b["bin"]]
        pos = b["mass"] * b["pY"]
        neg = b["mass"] - pos
        high[0] -= tp
        high[1] -= fp
        low[0] -= pos - tp
        low[1] -= neg - fp
        admits.extend((v, b["mass"] * q) for v, q in b["outcomes"])
    for pos, neg in (high, low):
        admits.append(_admission(max(0.0, pos), max(0.0, neg), A, F))
    return tuple((v, n * mass) for v, mass in admits if v >= 0 and mass > 0)


def cascade_points(unit, lo, n, cost_lo, pi, mu, cat, A, F, K, existing, hi_costs, max_points=4, *, bins=None, tag="", detail=None):
    """direct(lo) followed by upgrade of the best-ratio bins (cumulative points)."""
    bins = bins if bins is not None else cascade_bins(cat, lo, list(hi_costs), pi, mu, A, F, hi_costs)
    if not bins:
        return []
    pts = []
    step = max(1, len(bins) // max_points)
    acc_g = acc_c = 0.0
    used = []
    for idx, b in enumerate(bins):
        acc_g += n * b["mass"] * b["gain"]
        acc_c += n * b["mass"] * hi_costs[b["hi"]]
        used.append(b["bin"])
        if (idx + 1) % step == 0 or idx == len(bins) - 1:
            d = {"upgrade_bins": list(used), "upgrade_cost": acc_c, "upgrade_gain": acc_g}
            if detail:
                d.update(detail)
            pt = scan_point(
                unit, lo, n, cost_lo + acc_c, pi, mu, cat, A, F, K, existing,
                name=f"cascade:{lo}:{len(used)}{tag}", G_other=acc_g if K == inf else 0.0, detail=d,
            )
            if K != inf:
                admits = _cascade_admits(cat, lo, pi, pt.detail["tau"], bins[:idx + 1], n, A, F)
                gain = standalone_gain(admits, 0.0, K, existing)
                pt = replace(pt, G=gain, admits=admits, detail=pt.detail | {"upgrade_gain": gain - pt.G})
            pts.append(pt)
    return pts


def cascade_bonus_net(bins, lam: float) -> float:
    """Per-item net value of the upgrade continuation at price λ (for lost-opportunity loss)."""
    return sum(b["mass"] * max(0.0, b["gain"] - lam * b["cost"]) for b in bins)


@dataclass
class StructEstimate:
    kind: str
    tier: str
    k: int
    q_verify: float  # P(i ∈ D_G) for a fresh member
    branch: dict[str, float]
    r1: float
    r0: float
    skip: float
    risk_factor: float
    n_obs: int
    detail: dict = field(default_factory=dict)
    skip1: float = 0.0
    skip0: float = 0.0


def structure_estimate(
    stats: StructureStats, online: StructOnline | None, pi: float, tau: float, k_eff: int, params: ValuationParams
) -> StructEstimate:
    """Blend catalog conditional gate statistics with online branch counts (conservatively)."""
    bp = stats.branch_probs(pi, stats.k)
    n_obs = online.n_groups if online else 0
    n0 = params.struct_prior_n
    if online and n_obs:
        tot = sum(online.branches.values())
        bp = {b: (n0 * bp[b] + online.branches.get(b, 0)) / (n0 + tot) for b in bp}
    z = params.conservative_z
    n_eff = n0 + n_obs
    if stats.kind == "S1":
        q = bp["open"]
        q_cons = min(1.0, q + z * sqrt(max(q * (1 - q), 1e-6) / n_eff))
        q_verify = q_cons
    else:
        q1, qa = bp["one"], bp["expand"]
        qa_c = min(1.0, qa + z * sqrt(max(qa * (1 - qa), 1e-6) / n_eff))
        q_verify = min(1.0, q1 / max(1, stats.k) + qa_c)
    # Risk: closed groups that contain a same-tier direct positive (Beta posterior from probes).
    prior_r = stats.risk_mean()
    a, b = stats.risk_alpha, stats.risk_beta
    if online and online.paired_closed:
        a += online.paired_closed_pos
        b += online.paired_closed - online.paired_closed_pos
    post = a / (a + b)
    post_u = min(1.0, post + z * sqrt(post * (1 - post) / (a + b + 1)))
    lo, hi = params.risk_factor_bounds
    factor = min(hi, max(lo, post_u / max(prior_r, 1e-6)))
    r1 = min(1.0, factor * stats.skip_rates(pi, 1, tau, stats.k))
    r0 = min(1.0, factor * stats.skip_rates(pi, 0, tau, stats.k))
    skip1 = min(1.0, factor * stats.skip_rates(pi, 1, None, stats.k))
    skip0 = min(1.0, factor * stats.skip_rates(pi, 0, None, stats.k))
    skip = min(1.0, pi * skip1 + (1 - pi) * skip0)
    return StructEstimate(
        stats.kind, stats.tier, stats.k, q_verify, bp, r1, r0, skip, factor, n_obs,
        {"risk_post": post, "risk_prior": prior_r, "k_eff": k_eff},
        skip1=skip1,
        skip0=skip0,
    )


def reduced_point(
    unit: str,
    est: StructEstimate,
    n_mem: float,
    c_groups: float,
    rest_n: int,
    rest_cost: float,
    pi: float,
    mu: float,
    cat: Catalog,
    A: float,
    F: float,
    K: float,
    existing,
    lost_bonus: float,
    detail: dict | None = None,
) -> PlanPoint:
    """reduced(s, t, k) over contained groups + direct(t) over the bucket's other items.

    c_groups = Σ_G Ĉ_s(G) with Ĉ_s(G) = c_s(G) + Σ_{i∈F_G} P(i∈D_G) c_dir,i ;
    E[U_s - U_d] over n_mem fresh members = n_mem [(F+μ)(1-π) r_0 - (A-μ) π r_1] ;
    the lost re-check opportunity is charged per skipped member at the current price.
    """
    tier = est.tier
    _, gfirst, (h1, f1, _) = signal_branches(pi, tier, mu, cat, A, F)
    h0, f0 = 1.0 - h1, 1.0 - f1
    n = n_mem + rest_n
    r1, r0 = min(est.r1, h1), min(est.r0, f1)
    r1_z0 = min(h0, max(0.0, est.skip1 - r1))
    r0_z0 = min(f0, max(0.0, est.skip0 - r0))
    # skipping only matters where the direct plan would admit (same branch rule as Ĝ_first)
    admit_z1 = pi * h1 * (A - mu) - (1 - pi) * f1 * (F + mu) > 0
    admit_z0 = pi * h0 * (A - mu) - (1 - pi) * f0 * (F + mu) > 0
    delta_u = 0.0
    if admit_z1:
        delta_u += n_mem * ((F + mu) * (1 - pi) * r0 - (A - mu) * pi * r1)
    if admit_z0:
        delta_u += n_mem * ((F + mu) * (1 - pi) * r0_z0 - (A - mu) * pi * r1_z0)
    loss_extra = -lost_bonus * est.skip * n_mem
    # admits: first-touch composition on both signal branches minus members skipped although direct would admit
    admits_list = []
    for keep1, keep0 in (
        (pi * h1 * n - pi * r1 * n_mem, (1 - pi) * f1 * n - (1 - pi) * r0 * n_mem),
        (pi * h0 * n - pi * r1_z0 * n_mem, (1 - pi) * f0 * n - (1 - pi) * r0_z0 * n_mem),
    ):
        if keep1 + keep0 > 0:
            v = g(keep1 / (keep1 + keep0), A, F)
            if v >= 0:
                admits_list.append((v, keep1 + keep0))
    admits = tuple(admits_list)
    if K == inf:
        G = n * gfirst + delta_u + loss_extra
    else:
        G = standalone_gain(admits, loss_extra, K, existing)
    d = {
        "n": n,
        "n_members": n_mem,
        "rest_n": rest_n,
        "q_verify": est.q_verify,
        "branch": est.branch,
        "r1": r1,
        "r0": r0,
        "skip": est.skip,
        "risk_factor": est.risk_factor,
        "delta_u_members": delta_u,
        "lost_upgrade": loss_extra,
        "G_direct_members": n_mem * gfirst,
        "C_groups": c_groups,
        "n_obs": est.n_obs,
    }
    if detail:
        d.update(detail)
    return PlanPoint(unit, f"reduced:{est.kind}:{tier}:k{est.k}", G, c_groups + rest_cost, tier, est.kind, admits, loss_extra, d)


def upgrade_unit_points(
    cid: str,
    lo: str,
    p: float,
    p0: float,
    mu: float,
    hi_costs: dict[str, float],
    cat: Catalog,
    A: float,
    F: float,
    *,
    multi_branch: bool = False,
) -> list[PlanPoint]:
    """Cross-tier re-check options of one judged candidate (§3.1): Ĝ_up at τ_K(μ_{-i})."""
    tau = tau_K(mu, A, F)
    pts = []
    for hi, c in hi_costs.items():
        a1 = cat.hi_accept(lo, hi, p0, 1, tau)
        a0 = cat.hi_accept(lo, hi, p0, 0, tau)
        outcomes, gu, dp, dm = _upgrade_outcomes(cat, lo, hi, p0, p, mu, A, F, a1, a0, multi_branch)
        if gu > 0 and c > 0:
            pts.append(
                PlanPoint(
                    f"up:{cid}", f"upgrade:{lo}->{hi}", gu, c, hi, "S0", outcomes, 0.0,
                    {"cid": cid, "lo": lo, "p": p, "mu": mu, "tau": tau, "d_plus": dp, "d_minus": dm},
                    replaces=g(p, A, F),
                )
            )
    return pts
