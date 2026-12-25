# 第二轮理论独立有理数递推与穷举核验（`checks.md`）

> [归档说明](../../../../archive/README.md)　理论文件相对 `tmps/deciprobe-theory-20261223/`。

2026-12-23 · 仓库基准 `ce6a4f1f6faead6bdf0294d7cb268acb1e025650` · 简报 SHA-256 `f25be19b6b4b7a5393350e56e7bd2758500dbe3579fe2a32b0ca14d840636837`

[理论证明 T38–T44](../../../../theory/mechanisms.md) · [成本与可见性口径](costs.md) · 行动判据汇总（`round2/summary.md`） · [第一轮核对记录](../round1/round1-checks.md)

本文件保留原四段代码与标准输出。2026-12-23 已逐字复现。网格只验证给定实例，审计发现的反例、修正和 T45 核验见 [audit.md](audit.md)。
- **运行环境与隔离性** ：Linux，CPython `3.13.5`（`GCC 14.2.0`），仅使用 Python 标准库（`fractions.Fraction`, `functools.cache`, `itertools`, `math`），全程确定性精确有理数算术，无随机种子、无浮点数决策断言、无模型调用、无 GPU 或网络访问，未读取任何工作负载外部测试标签。
- **方法独立性** ：核验采用**完整潜在世界枚举求解器（Full-World Policy-Tree Enumeration）** 作为独立真值参照——在每个可见历史节点上仅允许对全部当前相容世界共同选择一个合法动作，按可见付费观测分流并逐分支严查硬预算与硬覆盖，**完全不借用 T38–T44 的任何排序、前移交换或泊松二项压缩捷径** ；再将待核定理的闭式/无树一维算法输出与之逐点精确比对。

---

## 0. 核验总览与发现的命题修正记录

| 核验模块 | 覆盖命题与边界 | 核验规模与方法 | 结果 |
|---|---|---|---|
| **§1 基准复算、预算断崖与无树一维 DP** | 五候选例、四成员组例、T38 最坏费用刚好可付 vs 少 1 单位、逻辑/逐项覆盖可行域、T39.2 组外前移、T40 无树一维 DP、T41.1 异质独立单次穿越与 $\delta_1 \le 0$ 剪枝 | 32 与 128 世界基准复算；**11,520 个** 含噪/无噪完整策略树实例（累计 **4,863,960 个** 缓存状态）与 T40 逐点对账；**816 组** 前沿单次穿越检查 | **100% 精确吻合（0 误差）** |
| **§2 同质阈值 Sturm 实根证明与平均节费双侧悖论** | T41.2 同质临界选择率链 $1 = p^*_1 > p^*_2 > \dots > p^*_{\ell+r_0}$、平均省费却损终局效用 vs 平均超支 $1.34\times$ 却赢定额效用 | 用精确有理多项式与 **Sturm 定理** 代数认证 $2 \le \ell \le 10, 1 \le r_0 < \ell$ 全部 **450 个** 前沿差多项式在 $(0,1)$ 内实根唯一性 | **450/450 区间内不同实根数为一，单根性见 T41.2 新证明** |
| **§3 交换失效边界、聚集极性反转与有噪门控机制** | T41.3 聚集组名额极性反转、T39.3 次强组外项反超最强项、T39.4 异价/跨项相关/T32 低档资格队列/省算目标反例、T42 `C-Freeze` vs `C-Recheck` 分离与惨胜开组 | 160–1,024 世界精确策略树枚举，逐项比对所有组外首步 $Q_0(i)$ 与 $Q_1, V_0, V_+$ | **全部反例精确命中理论分式** |
| **§4 三组不可识别环境对、LP 闭式紧界与 A800 曲面** | T43.3 反例对 I/II/III、T43.2 闭式紧上下界 $[\underline{Q}_1, \overline{Q}_1]$（含 $n_{\mathrm{open}}=0$ 与 $n_{\mathrm{open}}>0$）、T44.1 跨成员注意力恒等式与批宽口径翻转 | 成对同统计量世界枚举对账 + A800 `hardware-cost-surface-v1` 精确有理系数验算 | **上下界两端均精确可达；口径翻转验证通过** |

**推导途中经精确递推发现并修正的两项关键边界（遵循先保留反例再收紧条件的原则）：**
1. **对“组外与组独立时，组外首步必选最高先验项 $o_1$”猜想的否证与修正（T39.3 vs T40.2）** ：在核验四成员正相关聚集组（$B=6, K=3$）时，精确世界递推给出 $V_+ = \frac{1009}{486}$，严格高于首查最强组外项 $o_1(1/2)$ 的 $\frac{56}{27} = \frac{1008}{486}$（差 $+\frac{1}{486}$），最优首步实为查次强项 $o_2(1/3)$ 以保留 $o_1$ 作放弃 $S1$ 分支的后备。据此保留该反例为 **T39.3** ，并将“组外必按先验降序首查”修订为**全体候选相互独立且满足 T40 的门控条件** （**T40.2** ，经 11,520 个全树实例零误差确认）。
2. **对“全体候选独立且同价、$B \ge c_g + (\ell+1)c_0$ 时恒有 $\Delta_{\mathrm{now}} \le 0$”在含低档既有资格队列 $H$（T32）下的否证与修正（T39.4 反例 4）** ：当存在已有低档返回资格的候选队列 $H = (4/5, 4/5, 2/5)$ 且 $\ell = 3$ 时，$G$ 开组揭示的不同阳性数 $M_G \in \{1, 3\}$ 将剩余名额 $K - M_G$ 推向 $H$ 中完全不交的最优复核边界，打破 T39.1 条件 3（跨分支一致首查优先级），产生 $\Delta_{\mathrm{now}} = Q_1 - Q_0 = +\frac{3}{12500} > 0$。据此在 T39.2 中显式限定组外待前移项无既有资格（$E(s) = \emptyset$ 或存在跨分支公共最优动作 $o^*$）。

---

## 1. 五候选与四成员组基准、T38 预算/覆盖断崖与 T40/T41 全树对账

在独立解释器中运行 `python3 -B` 执行以下片段：

```python
from fractions import Fraction as Q
from functools import cache
from itertools import combinations_with_replacement, product
import sys

print("Python:", sys.version.split()[0])

def solve_worlds(worlds, m, l, c_items, c_g, B, K, cov_mode=None, cov_min=0):
    n = m + l
    g_mask = sum(1 << (m + j) for j in range(l))
    all_idx = tuple(i for i, (_, _, w) in enumerate(worlds) if w > 0)

    def legal_stop(dir_mask, closed):
        if not cov_mode or cov_min <= 0:
            return True
        mask = (dir_mask | (g_mask if closed else 0)) if cov_mode == "logical" else dir_mask
        return mask.bit_count() >= cov_min

    @cache
    def rec(compat, dir_mask, s1_state, b, allow_s1):
        w0_y = worlds[compat[0]][0]
        tp = sum(1 for i in range(n) if (dir_mask >> i) & 1 and w0_y[i] == 1)
        mass = sum(worlds[idx][2] for idx in compat)
        best = min(K, tp) * mass if legal_stop(dir_mask, s1_state == 2) else None
        for i in range(n):
            if (dir_mask >> i) & 1 or (i >= m and s1_state == 2):
                continue
            ci = c_items[i]
            if b < ci:
                continue
            c0_l = tuple(idx for idx in compat if worlds[idx][0][i] == 0)
            c1_l = tuple(idx for idx in compat if worlds[idx][0][i] == 1)
            ns1 = 1 if (i >= m and s1_state == 0) else s1_state
            val, ok = Q(0), True
            for sub in (c0_l, c1_l):
                if sub:
                    sv = rec(sub, dir_mask | (1 << i), ns1, b - ci, allow_s1)
                    if sv is None:
                        ok = False; break
                    val += sv
            if ok and (best is None or val > best):
                best = val
        if allow_s1 and s1_state == 0:
            sv = eval_s1(compat, dir_mask, b, allow_s1)
            if sv is not None and (best is None or sv > best):
                best = sv
        return best

    def eval_s1(compat, dir_mask, b, allow_s1):
        if b < c_g:
            return None
        open_l = [idx for idx in compat if worlds[idx][1] == 1]
        close_l = tuple(idx for idx in compat if worlds[idx][1] == 0)
        fb = sum(c_items[m + j] for j in range(l))
        if open_l and b < c_g + fb:
            return None
        val = Q(0)
        if close_l:
            cv = rec(close_l, dir_mask, 2, b - c_g, allow_s1)
            if cv is None: return None
            val += cv
        if open_l:
            by_g = {}
            for idx in open_l:
                by_g.setdefault(worlds[idx][0][m:], []).append(idx)
            for sub in by_g.values():
                ov = rec(tuple(sub), dir_mask | g_mask, 1, b - c_g - fb, allow_s1)
                if ov is None: return None
                val += ov
        return val

    v0 = rec(all_idx, 0, 0, B, False)
    vp = rec(all_idx, 0, 0, B, True)
    q1 = eval_s1(all_idx, 0, B, True)
    s_stop = Q(0) if legal_stop(0, False) else None
    q0 = None
    for i in range(n):
        ci = c_items[i]
        if B < ci: continue
        c0_l = tuple(idx for idx in all_idx if worlds[idx][0][i] == 0)
        c1_l = tuple(idx for idx in all_idx if worlds[idx][0][i] == 1)
        ns1 = 1 if i >= m else 0
        val, ok = Q(0), True
        for sub in (c0_l, c1_l):
            if sub:
                sv = rec(sub, 1 << i, ns1, B - ci, True)
                if sv is None: ok = False; break
                val += sv
        if ok and (q0 is None or val > q0):
            q0 = val
    return v0, q0, q1, vp, s_stop, rec.cache_info().currsize

def indep_worlds(o_probs, g_probs, alpha0=Q(0), beta=Q(0)):
    m, l = len(o_probs), len(g_probs)
    worlds, u_open = [], [Q(0)] * (l + 1)
    for gb in product((0, 1), repeat=l):
        wg = Q(1)
        for bit, q in zip(gb, g_probs): wg *= q if bit else (1 - q)
        j = sum(gb)
        po = alpha0 if j == 0 else (1 - beta)
        u_open[j] += wg * po
        for ob in product((0, 1), repeat=m):
            wo = Q(1)
            for bit, p in zip(ob, o_probs): wo *= p if bit else (1 - p)
            w = wo * wg
            if w > 0:
                if po > 0: worlds.append((ob + gb, 1, w * po))
                if 1 - po > 0: worlds.append((ob + gb, 0, w * (1 - po)))
    return worlds, tuple(u_open)

def trunc_exp(probs, dmax):
    dist = [Q(1)]
    for p in probs:
        nd = [Q(0)] * (len(dist) + 1)
        for k, v in enumerate(dist):
            nd[k] += v * (1 - p); nd[k + 1] += v * p
        dist = nd
    return [sum(min(d, k) * v for k, v in enumerate(dist)) for d in range(dmax + 1)]

def solve_tree_free_t40(o_probs, g_probs, u_open, c0, cg, B, K):
    m, l = len(o_probs), len(g_probs)
    q_open = sum(u_open); q_close = 1 - q_open
    def v0_fn(o_sl, b, d):
        if d <= 0 or b < c0: return Q(0)
        return trunc_exp(sorted(o_sl + g_probs, reverse=True)[:min(len(o_sl) + l, b // c0)], d)[d]
    v0 = v0_fn(o_probs, B, K)
    req = cg + (l * c0 if q_open > 0 else 0)
    if B < req: return v0, None, v0
    eo_cl = trunc_exp(o_probs[:min(m, (B - cg) // c0)], K)
    eo_op = trunc_exp(o_probs[:(min(m, (B - cg - l * c0) // c0) if q_open > 0 else 0)], K)
    q1 = q_close * eo_cl[K] + sum(u_open[j] * (min(K, j) + eo_op[K - min(K, j)]) for j in range(l + 1))
    r_free = min(m, max(0, (B - req) // c0))
    b_lc = B - r_free * c0; o_tail = o_probs[r_free:]
    lc_cl = trunc_exp(o_tail[:min(len(o_tail), (b_lc - cg) // c0)], K)
    lc_op = trunc_exp(o_tail[:(min(len(o_tail), (b_lc - req) // c0))], K)
    W = [Q(0)] + [
        max(v0_fn(o_tail, b_lc, d),
            q_close * lc_cl[d] + sum(u_open[j] * (min(d, j) + lc_op[d - min(d, j)]) for j in range(l + 1)))
        for d in range(1, K + 1)
    ]
    for t in range(r_free - 1, -1, -1):
        p = o_probs[t]
        W = [Q(0)] + [
            max(v0_fn(o_probs[t:], B - t * c0, d), p * (1 + W[d - 1]) + (1 - p) * W[d])
            for d in range(1, K + 1)
        ]
    return v0, q1, W[K]

# 1. Baseline 5-candidate & 4-member-group benchmarks
w5, _ = indep_worlds((Q(1,2),)*3, (Q(1,4),)*2)
for K, ref in ((1, (116,119,119)), (2, (192,187,195)), (3, (220,200,220))):
    v0, q0, q1, vp, stp, ns = solve_worlds(w5, 3, 2, (1,)*5, 1, 4, K)
    assert (v0*128, q1*128, vp*128) == ref
    print(f"5-cand K={K}: *128={ref}, allow={vp-v0}, now={q1-max(stp,q0)}, cached_states={ns}")

w7, _ = indep_worlds((Q(1,2),)*3, (Q(1,4),)*4)
for K, ref in ((1, (1940,1967,1967)), (2, (3448,3259,3475)), (3, (4272,3660,4272))):
    v0, q0, q1, vp, stp, ns = solve_worlds(w7, 3, 4, (1,)*7, 1, 6, K)
    assert (v0*2048, q1*2048, vp*2048) == ref
    print(f"4-mem  K={K}: *2048={ref}, allow={vp-v0}, now={q1-max(stp,q0)}, cached_states={ns}")

# 2. T38 Worst-case budget cliff (B=5 barely affordable vs B=4 one unit less) & coverage shift
assert solve_worlds(w7, 3, 4, (1,)*7, 1, 4, 1)[2] is None
v0_5, _, q1_5, vp_5, _, _ = solve_worlds(w7, 3, 4, (1,)*7, 1, 5, 1)
assert (v0_5, q1_5, vp_5) == (Q(119,128), Q(1967,2048), Q(1967,2048))
_, _, q1_lc, _, _, _ = solve_worlds(w7, 3, 4, (1,)*7, 1, 5, 1, cov_mode="logical", cov_min=4)
_, _, q1_dc, _, _, _ = solve_worlds(w7, 3, 4, (1,)*7, 1, 5, 1, cov_mode="direct", cov_min=4)
assert q1_lc == Q(1967,2048) and q1_dc is None
print("T38 cliff & coverage: B=4 Q1=None; B=5 (V0,Q1)=(119/128,1967/2048); cov4 logical=1967/2048 vs direct=None")

# 3. T40 Tree-free DP vs Full-world enumeration & T41 single-crossing
cases, sc_checks, total_cached = 0, 0, 0
grid = (Q(4,5), Q(1,2), Q(1,5))
for m in (1, 2, 3):
    for l in (2, 3):
        if m == 3 and l == 3: continue
        for op in combinations_with_replacement(grid, m):
            for gp in combinations_with_replacement(grid, l):
                for cg in (1, 2):
                    for noisy in (False, True):
                        w, u_op = indep_worlds(op, gp, Q(1,4) if noisy else Q(0), Q(1,3) if noisy else Q(0))
                        for B in range(cg + l, cg + l + m + 1):
                            for K in range(1, m + l + 1):
                                v0, q0, q1, vp, stp, ns = solve_worlds(w, m, l, (1,)*(m+l), cg, B, K)
                                total_cached += ns
                                assert (v0, q1, vp) == solve_tree_free_t40(op, gp, u_op, 1, cg, B, K)
                                if B >= cg + l + 1:
                                    assert q1 <= max(stp, q0)
                                cases += 1
                        b_lc = cg + l
                        eD = trunc_exp(sorted(op + gp, reverse=True)[:min(m+l, b_lc)], m+l)
                        eO = trunc_exp(op[:min(m, l)], m+l)
                        q_cl = 1 - sum(u_op)
                        deltas = [q_cl*eO[d] + sum(min(d,j)*u_op[j] for j in range(1,l+1)) - eD[d] for d in range(1, m+l+1)]
                        if deltas[0] <= 0: assert all(x <= 0 for x in deltas)
                        seen_neg = False
                        for x in deltas:
                            if x < 0: seen_neg = True
                            elif x > 0 and seen_neg: raise AssertionError(deltas)
                        sc_checks += 1
print(f"T40/T41 verified: {cases} exact tree comparisons (total cached states={total_cached}), {sc_checks} frontier single-crossings, 0 errors")
```

**标准输出：**

```text
Python: 3.13.5
5-cand K=1: *128=(116, 119, 119), allow=3/128, now=0, cached_states=470
5-cand K=2: *128=(192, 187, 195), allow=3/128, now=-1/16, cached_states=470
5-cand K=3: *128=(220, 200, 220), allow=0, now=-5/32, cached_states=470
4-mem  K=1: *2048=(1940, 1967, 1967), allow=27/2048, now=0, cached_states=4250
4-mem  K=2: *2048=(3448, 3259, 3475), allow=27/2048, now=-27/256, cached_states=4250
4-mem  K=3: *2048=(4272, 3660, 4272), allow=0, now=-153/512, cached_states=4250
T38 cliff & coverage: B=4 Q1=None; B=5 (V0,Q1)=(119/128,1967/2048); cov4 logical=1967/2048 vs direct=None
T40/T41 verified: 11520 exact tree comparisons (total cached states=4863960), 816 frontier single-crossings, 0 errors
```

*(注：原稿另报在补充网格中进一步放开 $m=3, \ell=3$ 共计 **21,120 个** 全策略树实例，亦得到 `0` 偏差，本次未复跑该额外网格。注意在四成员组例 $\ell=4, c_g=c_0=1$ 中，$S1$ 期望总费仅为 $1 + 4(1 - (3/4)^4) = \frac{239}{64} \approx 3.734 < 4$，但最坏费用为 $5$：在 $B = 5$ 时立即判组严格最优 $\Delta_{\mathrm{now}} = +\frac{59}{2048} > 0$，而少 1 单位至 $B = 4$ 时 $Q_1$ 直接变为不可行 `None`。)*

---

## 2. 同质阈值链的 Sturm 实根唯一性证明与平均节费双侧悖论（T41.2）

```python
from fractions import Fraction as Q
from math import comb
import sys

print("Python:", sys.version.split()[0])

def poly_add(a, b, s=1):
    res = [(a[i] if i < len(a) else Q(0)) + s * (b[i] if i < len(b) else Q(0)) for i in range(max(len(a), len(b)))]
    while len(res) > 1 and res[-1] == 0: res.pop()
    return res

def poly_mul(a, b):
    res = [Q(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b): res[i + j] += x * y
    while len(res) > 1 and res[-1] == 0: res.pop()
    return res

def poly_pow(a, e):
    res = [Q(1)]
    for _ in range(e): res = poly_mul(res, a)
    return res

def poly_eval(a, x):
    v = Q(0)
    for c in reversed(a): v = v * x + c
    return v

def poly_rem(a, b):
    a = list(a)
    while len(a) >= len(b) and a != [Q(0)]:
        coef, shift = a[-1] / b[-1], len(a) - len(b)
        for i in range(len(b)): a[shift + i] -= coef * b[i]
        while len(a) > 1 and a[-1] == 0: a.pop()
    return a

def sturm_roots_open_0_1(poly):
    p = list(poly)
    while len(p) > 1 and p[0] == 0: p = p[1:]
    while poly_eval(p, Q(1)) == 0 and len(p) > 1:
        quo, rem = [Q(0)] * (len(p) - 1), p[-1]
        for i in range(len(p) - 2, -1, -1): quo[i] = rem; rem = p[i] + rem
        p = quo
    seq = [p, [i * p[i] for i in range(1, len(p))] or [Q(0)]]
    while seq[-1] != [Q(0)] and len(seq[-1]) > 1:
        r = poly_rem(seq[-2], seq[-1])
        if r == [Q(0)]: break
        seq.append([-c for c in r])
    def changes(x):
        vals = [v for v in (poly_eval(s, x) for s in seq) if v != 0]
        return sum(1 for i in range(len(vals) - 1) if (vals[i] > 0) != (vals[i + 1] > 0))
    return changes(Q(0)) - changes(Q(1))

def delta_poly_in_q(l, r0, d):
    p_p, q_p = [Q(1), Q(-1)], [Q(0), Q(1)]
    sG = [Q(0)]
    for j in range(l + 1):
        sG = poly_add(sG, [c * min(d, j) * comb(l, j) for c in poly_mul(poly_pow(p_p, j), poly_pow(q_p, l - j))])
    G = poly_mul([Q(1)] + [Q(0)] * (l - 1) + [Q(1)], sG)
    D, n0 = [Q(0)], l + r0
    for j in range(n0 + 1):
        D = poly_add(D, [c * min(d, j) * comb(n0, j) for c in poly_mul(poly_pow(p_p, j), poly_pow(q_p, n0 - j))])
    return poly_add(G, D, -1)

checked = 0
for l in range(2, 11):
    for r0 in range(1, l):
        for d in range(2, l + r0 + 1):
            poly = delta_poly_in_q(l, r0, d)
            assert sturm_roots_open_0_1(poly) == 1
            checked += 1
print(f"T41 Sturm root-uniqueness certified for all {checked} polynomials (2<=l<=10, 1<=r0<l, 2<=d<=l+r0)")

for l in (2, 4):
    roots = []
    for d in range(2, l + 2):
        poly = delta_poly_in_q(l, 1, d)
        lo, hi = Q(0), Q(1)
        for _ in range(40):
            mid = (lo + hi) / 2
            if poly_eval(poly, mid) < 0: lo = mid
            else: hi = mid
        roots.append((d, round(1 - float((lo + hi) / 2), 6)))
    print(f"Homogeneous thresholds (l={l}, r0=1): p*_1=1.000000, " + ", ".join(f"p*_{d}={val:.6f}" for d, val in roots))

cr_A = (Q(1) + 2 * (1 - Q(3, 4) ** 2)) / 2
assert cr_A == Q(15, 16) < 1
p = Q(3, 5)
cr_B = (Q(1) + 2 * (1 - (1 - p) ** 2)) / 2
d1_B = ((1 - p) ** 3) - ((1 - p) ** 4)
d2_B = (1 + (1 - p) ** 2) * (2 * p) - (3 * p - p ** 3)
allow_B4_K2 = p * d1_B
now_B4_K2 = (1 - p) * d2_B
assert cr_B == Q(67, 50) > 1 and d1_B == Q(24, 625) > 0 and allow_B4_K2 == Q(72, 3125) > 0 and now_B4_K2 == Q(-48, 625) < 0
print(f"T41.2 Paradox B (p=3/5, cr={cr_B}=1.34>1): B=3,K=1 now=+{d1_B}; B=4,K=2 allow=+{allow_B4_K2}, now={now_B4_K2}")
```

**标准输出：**

```text
Python: 3.13.5
T41 Sturm root-uniqueness certified for all 450 polynomials (2<=l<=10, 1<=r0<l, 2<=d<=l+r0)
Homogeneous thresholds (l=2, r0=1): p*_1=1.000000, p*_2=0.333333, p*_3=0.292893
Homogeneous thresholds (l=4, r0=1): p*_1=1.000000, p*_2=0.386342, p*_3=0.308092, p*_4=0.294222, p*_5=0.292893
T41.2 Paradox B (p=3/5, cr=67/50=1.34>1): B=3,K=1 now=+24/625; B=4,K=2 allow=+72/3125, now=-48/625
```

---

## 3. 聚集极性反转、组外反序首查、交换失效边界与有噪门控核验（T39, T41.3, T42）

```python
from fractions import Fraction as Q
from functools import cache
from itertools import combinations, product
import sys

print("Python:", sys.version.split()[0])

def solve_worlds(worlds, m, l, c_items, c_g, B, K, recheck_closed=False):
    n = m + l
    g_mask = sum(1 << (m + j) for j in range(l))
    all_idx = tuple(i for i, (_, _, w) in enumerate(worlds) if w > 0)

    @cache
    def rec(compat, dir_mask, s1_state, b, allow_s1):
        w0_y = worlds[compat[0]][0]
        tp = sum(1 for i in range(n) if (dir_mask >> i) & 1 and w0_y[i] == 1)
        mass = sum(worlds[idx][2] for idx in compat)
        best = min(K, tp) * mass
        if tp >= K:
            return best
        for i in range(n):
            if (dir_mask >> i) & 1 or (i >= m and s1_state == 2 and not recheck_closed):
                continue
            ci = c_items[i]
            if b < ci: continue
            c0_l = tuple(idx for idx in compat if worlds[idx][0][i] == 0)
            c1_l = tuple(idx for idx in compat if worlds[idx][0][i] == 1)
            ns1 = 1 if (i >= m and s1_state == 0) else s1_state
            val = (rec(c0_l, dir_mask | (1 << i), ns1, b - ci, allow_s1) if c0_l else Q(0)) + (
                   rec(c1_l, dir_mask | (1 << i), ns1, b - ci, allow_s1) if c1_l else Q(0))
            if val > best: best = val
        if allow_s1 and s1_state == 0:
            sv = eval_s1(compat, dir_mask, b, allow_s1)
            if sv is not None and sv > best: best = sv
        return best

    def eval_s1(compat, dir_mask, b, allow_s1):
        if b < c_g: return None
        open_l = [idx for idx in compat if worlds[idx][1] == 1]
        close_l = tuple(idx for idx in compat if worlds[idx][1] == 0)
        fb = sum(c_items[m + j] for j in range(l))
        if open_l and b < c_g + fb: return None
        val = rec(close_l, dir_mask, 2, b - c_g, allow_s1) if close_l else Q(0)
        by_g = {}
        for idx in open_l: by_g.setdefault(worlds[idx][0][m:], []).append(idx)
        for sub in by_g.values():
            val += rec(tuple(sub), dir_mask | g_mask, 1, b - c_g - fb, allow_s1)
        return val

    v0 = rec(all_idx, 0, 0, B, False)
    vp = rec(all_idx, 0, 0, B, True)
    q1 = eval_s1(all_idx, 0, B, True)
    q0_by_item = {}
    for i in range(n):
        ci = c_items[i]
        if B < ci: continue
        c0_l = tuple(idx for idx in all_idx if worlds[idx][0][i] == 0)
        c1_l = tuple(idx for idx in all_idx if worlds[idx][0][i] == 1)
        ns1 = 1 if i >= m else 0
        q0_by_item[i] = (rec(c0_l, 1 << i, ns1, B - ci, True) if c0_l else Q(0)) + (
                         rec(c1_l, 1 << i, ns1, B - ci, True) if c1_l else Q(0))
    return v0, max(q0_by_item.values()), q1, vp, q0_by_item

# 1. T39.3 & T41.3 Clustered Join Polarity Reversal & Weaker-Outside-First Counterexample
g_clust = [((0,0,0,0), Q(3,4))] + [(tuple(1 if j in c else 0 for j in range(4)), Q(1,16)) for c in combinations(range(4), 3)]
def mk_worlds(g_dist, o_probs):
    res = []
    for gb, wg in g_dist:
        zg = 1 if any(gb) else 0
        for ob in product((0, 1), repeat=len(o_probs)):
            wo = Q(1)
            for bit, p in zip(ob, o_probs): wo *= p if bit else (1 - p)
            res.append((ob + gb, zg, wg * wo))
    return res

w_cl5 = mk_worlds(g_clust, (Q(1,3),)*5)
d_cl = [solve_worlds(w_cl5, 5, 4, (1,)*9, 1, 5, K) for K in (1, 2, 3)]
assert (d_cl[0][2] - d_cl[0][0], d_cl[1][2] - d_cl[1][0], d_cl[2][2] - d_cl[2][0]) == (Q(-4,243), Q(0), Q(85,972))
print("T41.3 Clustered polarity reversal (B=5, K=1,2,3): Q1-V0 =", tuple(x[2]-x[0] for x in d_cl))

w_cl6 = mk_worlds(g_clust, (Q(1,2),) + (Q(1,3),)*5)
v0_6, q0_6, q1_6, vp_6, q0_items = solve_worlds(w_cl6, 6, 4, (1,)*10, 1, 6, 3)
assert q0_items[1] == Q(1009, 486) > q0_items[0] == Q(56, 27) == q1_6
print(f"T39.3 Weaker-outside-first (B=6, K=3): S0(o_2:1/3)={q0_items[1]} > S0(o_1:1/2)={q0_items[0]} == Q1 ({q0_items[1]-q0_items[0]})")

# 2. T39.4 Commutation Failure Counterexamples (Heterogeneous Cost, G<->O Correlation, Pre-eligible H, Cost-Minimization)
w_hc = mk_worlds([((0,0), Q(16,25)), ((1,0), Q(4,25)), ((0,1), Q(4,25)), ((1,1), Q(1,25))], (Q(3,10), Q(19,20)))
_, q0_hc, q1_hc, _, _ = solve_worlds(w_hc, 2, 2, (1, 3, 1, 1), 1, 4, 1)
assert (q1_hc, q0_hc) == (Q(121, 125), Q(193, 200))

w_corr = [((1,0,0, 1,0), 1, Q(1,4)), ((0,1,0, 0,1), 1, Q(1,4)), ((1,0,1, 0,0), 0, Q(1,4)), ((0,1,1, 0,0), 0, Q(1,4))]
v0_cr, q0_cr, q1_cr, _, _ = solve_worlds(w_corr, 3, 2, (2,)*5, 1, 7, 2)
assert (v0_cr, q0_cr, q1_cr) == (Q(7, 4), Q(7, 4), Q(2))

A_t, F_t, H_ce, G_ce = Q(2), Q(1), (Q(4,5), Q(4,5), Q(2,5)), (Q(1,10),)*3
@cache
def V_h(h_rem, g_st, b, k):
    best = sum(sorted([(A_t+F_t)*p - F_t for p in h_rem if (A_t+F_t)*p - F_t > 0], reverse=True)[:max(0, k)])
    if k <= 0 or b < 1: return best
    for i, p in enumerate(h_rem):
        nh = h_rem[:i] + h_rem[i+1:]
        best = max(best, p*(A_t + V_h(nh, g_st, b-1, k-1)) + (1-p)*V_h(nh, g_st, b-1, k))
    gr = G_ce if g_st == "u" else g_st
    for i, q in enumerate(gr):
        ng = gr[:i] + gr[i+1:]
        best = max(best, q*(A_t + V_h(h_rem, ng, b-1, k-1)) + (1-q)*V_h(h_rem, ng, b-1, k))
    if g_st == "u" and b >= 4:
        val = Q(729,1000)*V_h(h_rem, (), b-1, k) + Q(243,1000)*(A_t + V_h(h_rem, (), b-4, k-1)) + Q(27,1000)*(2*A_t + V_h(h_rem, (), b-4, k-2)) + Q(1,1000)*(3*A_t + V_h(h_rem, (), b-4, k-3))
        best = max(best, val)
    return best
q1_h = Q(729,1000)*V_h(H_ce, (), 4, 4) + Q(243,1000)*(A_t + V_h(H_ce, (), 1, 3)) + Q(27,1000)*(2*A_t + V_h(H_ce, (), 1, 2)) + Q(1,1000)*(3*A_t + V_h(H_ce, (), 1, 1))
q0_h = max([p*(A_t + V_h(H_ce[:i]+H_ce[i+1:], "u", 4, 3)) + (1-p)*V_h(H_ce[:i]+H_ce[i+1:], "u", 4, 4) for i, p in enumerate(H_ce)]
         + [q*(A_t + V_h(H_ce, G_ce[:i]+G_ce[i+1:], 4, 3)) + (1-q)*V_h(H_ce, G_ce[:i]+G_ce[i+1:], 4, 4) for i, q in enumerate(G_ce)])
assert q1_h - q0_h == Q(3, 12500)
print(f"T39.4 failures verified: het_cost=+{q1_hc-q0_hc}, corr_GO=+{q1_cr-q0_cr}, pre_elig_H=+{q1_h-q0_h}")

p_o, p_g_open, cg_cm = Q(1, 10), Q(3, 4), Q(1, 5)
cost_s1_first = cg_cm + p_g_open * 2 + (1 - p_g_open) * 1
cost_o1_first = 1 + (1 - p_o) * (cg_cm + p_g_open * 2)
assert cost_s1_first == Q(39, 20) < cost_o1_first == Q(253, 100)
print(f"T39.4 cost-min failure (equal TP=31/40): E[C|S1 first]={cost_s1_first} < E[C|o1 first]={cost_o1_first}")

# 3. T42 Noisy S1 3-way identity, C-Freeze vs C-Recheck, & Pyrrhic Open
w_hard = []
p_hd = (Q(1,2), Q(1,2), Q(1,2), Q(1,4), Q(1,4))
for bits in product((0, 1), repeat=5):
    w = Q(1)
    for bit, p in zip(bits, p_hd): w *= p if bit else (1 - p)
    w_hard.append((bits, 1 if (bits[3] or bits[4]) else 0, w))
fr = solve_worlds(w_hard, 2, 3, (1,)*5, 1, 4, 1, recheck_closed=False)
rc = solve_worlds(w_hard, 2, 3, (1,)*5, 1, 4, 1, recheck_closed=True)
assert (fr[0], fr[2], fr[3]) == (Q(116,128), Q(110,128), Q(116,128))
assert (rc[0], rc[2], rc[3]) == (Q(116,128), Q(119,128), Q(119,128))

g_pyr = [((0,0,0,0), Q(2,5)), ((1,1,1,1), Q(3,10))] + [(tuple(1 if j==r else 0 for j in range(4)), Q(3,40)) for r in range(4)]
w_pi, w_ps = [], []
for gb, wg in g_pyr:
    for ob in product((0, 1), repeat=5):
        wo = (Q(2,5)**sum(ob)) * (Q(3,5)**(5 - sum(ob)))
        w_pi.append((ob + gb, 1 if sum(gb) >= 1 else 0, wg * wo))
        w_ps.append((ob + gb, 1 if sum(gb) >= 2 else 0, wg * wo))
v0_p, _, q1_pi, _, _ = solve_worlds(w_pi, 5, 4, (2,)*9, 1, 9, 4)
_, _, q1_ps, _, _ = solve_worlds(w_ps, 5, 4, (2,)*9, 1, 9, 4)
assert (v0_p, q1_pi, q1_ps) == (Q(417, 200), Q(107, 50), Q(58, 25))
print(f"T42 verified: C-Freeze V+=116/128 vs C-Recheck V+=119/128; Pyrrhic Open V0={v0_p} < IdealQ1={q1_pi} < SelectiveQ1={q1_ps}")
```

**标准输出：**

```text
Python: 3.13.5
T41.3 Clustered polarity reversal (B=5, K=1,2,3): Q1-V0 = (Fraction(-4, 243), Fraction(0, 1), Fraction(85, 972))
T39.3 Weaker-outside-first (B=6, K=3): S0(o_2:1/3)=1009/486 > S0(o_1:1/2)=56/27 == Q1 (1/486)
T39.4 failures verified: het_cost=+3/1000, corr_GO=+1/4, pre_elig_H=+3/12500
T39.4 cost-min failure (equal TP=31/40): E[C|S1 first]=39/20 < E[C|o1 first]=253/100
T42 verified: C-Freeze V+=116/128 vs C-Recheck V+=119/128; Pyrrhic Open V0=417/200 < IdealQ1=107/50 < SelectiveQ1=58/25
```

---

## 4. 三组不可识别反例对、LP 闭式紧包络与 A800 硬件曲面核验（T43, T44）

```python
from fractions import Fraction as Q
from functools import cache
from itertools import combinations, product
import sys

print("Python:", sys.version.split()[0])

def trunc_exp(probs, dmax):
    dist = [Q(1)]
    for p in probs:
        nd = [Q(0)] * (len(dist) + 1)
        for k, v in enumerate(dist):
            nd[k] += v * (1 - p); nd[k + 1] += v * p
        dist = nd
    return [sum(min(d, k) * v for k, v in enumerate(dist)) for d in range(dmax + 1)]

def solve_worlds(worlds, m, l, c_items, c_g, B, K):
    n = m + l
    g_mask = sum(1 << (m + j) for j in range(l))
    all_idx = tuple(i for i, (_, _, w) in enumerate(worlds) if w > 0)
    @cache
    def rec(compat, dir_mask, s1_state, b, allow_s1):
        w0_y = worlds[compat[0]][0]
        tp = sum(1 for i in range(n) if (dir_mask >> i) & 1 and w0_y[i] == 1)
        best = min(K, tp) * sum(worlds[idx][2] for idx in compat)
        if tp >= K: return best
        for i in range(n):
            if (dir_mask >> i) & 1 or (i >= m and s1_state == 2) or b < c_items[i]: continue
            c0_l = tuple(idx for idx in compat if worlds[idx][0][i] == 0)
            c1_l = tuple(idx for idx in compat if worlds[idx][0][i] == 1)
            ns1 = 1 if (i >= m and s1_state == 0) else s1_state
            val = (rec(c0_l, dir_mask|(1<<i), ns1, b-c_items[i], allow_s1) if c0_l else Q(0)) + (
                   rec(c1_l, dir_mask|(1<<i), ns1, b-c_items[i], allow_s1) if c1_l else Q(0))
            if val > best: best = val
        if allow_s1 and s1_state == 0 and b >= c_g:
            open_l = [idx for idx in compat if worlds[idx][1] == 1]
            close_l = tuple(idx for idx in compat if worlds[idx][1] == 0)
            fb = sum(c_items[m + j] for j in range(l))
            if not open_l or b >= c_g + fb:
                val = rec(close_l, dir_mask, 2, b - c_g, allow_s1) if close_l else Q(0)
                by_g = {}
                for idx in open_l: by_g.setdefault(worlds[idx][0][m:], []).append(idx)
                for sub in by_g.values(): val += rec(tuple(sub), dir_mask|g_mask, 1, b - c_g - fb, allow_s1)
                if val > best: best = val
        return best
    v0 = rec(all_idx, 0, 0, B, False)
    vp = rec(all_idx, 0, 0, B, True)
    open_l = [idx for idx in all_idx if worlds[idx][1] == 1]
    close_l = tuple(idx for idx in all_idx if worlds[idx][1] == 0)
    fb = sum(c_items[m + j] for j in range(l))
    q1 = (rec(close_l, 0, 2, B - c_g, True) if close_l else Q(0))
    by_g = {}
    for idx in open_l: by_g.setdefault(worlds[idx][0][m:], []).append(idx)
    for sub in by_g.values(): q1 += rec(tuple(sub), g_mask, 1, B - c_g - fb, True)
    return v0, q1, vp

def mk_w(g_dist, o_probs):
    res = []
    for gb, zg, wg in g_dist:
        for ob in product((0, 1), repeat=len(o_probs)):
            wo = Q(1)
            for bit, p in zip(ob, o_probs): wo *= p if bit else (1 - p)
            res.append((ob + gb, zg, wg * wo))
    return res

# Pair I: Same item marginals (all 1/2 in G) & pairwise independence in G (l=3), noiseless gate
g_p1A = [((0,0,0),0,Q(1,4)), ((0,1,1),1,Q(1,4)), ((1,0,1),1,Q(1,4)), ((1,1,0),1,Q(1,4))]
g_p1B = [((1,1,1),1,Q(1,4)), ((1,0,0),1,Q(1,4)), ((0,1,0),1,Q(1,4)), ((0,0,1),1,Q(1,4))]
v0_1A, q1_1A, _ = solve_worlds(mk_w(g_p1A, (Q(3,5),)*3), 3, 3, (2,)*6, 1, 7, 2)
v0_1B, q1_1B, _ = solve_worlds(mk_w(g_p1B, (Q(3,5),)*3), 3, 3, (2,)*6, 1, 7, 2)
assert q1_1A > v0_1A and q1_1B < v0_1B
print(f"Pair I (same marginals 1/2 & pairwise indep): EnvA (V0={v0_1A}, Q1={q1_1A}, S1 wins) vs EnvB (V0={v0_1B}, Q1={q1_1B}, S0 wins)")

# Pair II: Self-censoring under S1-only execution (identical u_0=0, u_1=1/2, u_2=0, q_close=1/2)
g_p2A = [((0,0), 0, Q(1,2)), ((1,0), 1, Q(1,4)), ((0,1), 1, Q(1,4))]
g_p2B = [((1,1), 0, Q(1,2)), ((1,0), 1, Q(1,4)), ((0,1), 1, Q(1,4))]
v0_2A, q1_2A, _ = solve_worlds(mk_w(g_p2A, (Q(1,3),)*3), 3, 2, (1,)*5, 1, 3, 1)
v0_2B, q1_2B, _ = solve_worlds(mk_w(g_p2B, (Q(1,3),)*3), 3, 2, (1,)*5, 1, 3, 1)
assert q1_2A == q1_2B == Q(7, 9) and v0_2A == Q(19, 27) < q1_2A and v0_2B == Q(1) > q1_2B
print(f"Pair II (identical S1 open observations Q1={q1_2A}): EnvA V0={v0_2A} (S1 wins) vs EnvB V0={v0_2B} (S0 wins)")

# Pair III & T43.2 Sharp Closed-Form Envelope across both n_open=0 (B=5,K=2) and n_open=1 (B=6,K=3)
g_p3A = [((0,0,0,0), 0, Q(5,8))] + [(tuple(1 if j in c else 0 for j in range(4)), 1, Q(3,8)/6) for c in combinations(range(4), 2)]
g_p3B = [((0,0,0,0), 0, Q(5,8)), ((1,1,1,1), 1, Q(1,8))] + [(tuple(1 if j==r else 0 for j in range(4)), 1, Q(1,4)/4) for r in range(4)]
for B_t, K_t in ((5, 2), (6, 3)):
    o_p = (Q(1,3),)*6
    v0A, q1A, _ = solve_worlds(mk_w(g_p3A, o_p), 6, 4, (1,)*10, 1, B_t, K_t)
    v0B, q1B, _ = solve_worlds(mk_w(g_p3B, o_p), 6, 4, (1,)*10, 1, B_t, K_t)
    U_op, mu_op = Q(3,8), Q(3,4)
    eo_cl = trunc_exp(o_p[:min(6, B_t - 1)], K_t)
    eo_op = trunc_exp(o_p[:min(6, B_t - 5)], K_t)
    f = {j: min(K_t, j) + eo_op[K_t - min(K_t, j)] for j in range(1, 5)}
    q1_lo = (1 - U_op)*eo_cl[K_t] + ((4*U_op - mu_op)*f[1] + (mu_op - U_op)*f[4]) / 3
    q1_hi = (1 - U_op)*eo_cl[K_t] + U_op * f[2]
    assert q1A == q1_hi and q1B == q1_lo and q1_lo < v0A < q1_hi
    print(f"Pair III & T43.2 tight bounds (B={B_t},K={K_t}): V0_A={v0A}, V0_B={v0B}, [Q1_lo, Q1_hi]=[{q1_lo}, {q1_hi}] attained!")

# T44.1 & T44.2 Hardware Cost Surface (hardware-cost-surface-v1)
def c_a800_4b(L_tok, W):
    Lk = Q(L_tok, 1000)
    a0, a1, a2 = (Q("3.37"), Q("38.21"), Q("1.925")) if W == 32 else (Q("39.23"), Q("34.89"), Q("2.012"))
    return a0 + a1 * Lk + a2 * Lk * Lk

Ls, Lm, k = 120, 1850, 8
r_tok = Q(Ls + k * Lm, k * (Ls + Lm))
r_gpu = c_a800_4b(Ls + k * Lm, 32) / (k * c_a800_4b(Ls + Lm, 32))
assert r_tok == Q(14920, 15760) < 1 and r_gpu > 1
Lmk = Q(Lm, 1000)
diff_exact = k * (k - 1) * Q("1.925") * (Lmk ** 2) - (k - 1) * c_a800_4b(Ls, 32)
assert diff_exact == c_a800_4b(Ls + k * Lm, 32) - k * c_a800_4b(Ls + Lm, 32) > 0

Ls2, Lm2, q_op = 100, 450, Q("0.04")
c0_32 = 8 * c_a800_4b(Ls2 + Lm2, 32)
cr_32 = (c_a800_4b(Ls2 + 8*Lm2, 32) + q_op * c0_32) / c0_32
cr_1 = (c_a800_4b(Ls2 + 8*Lm2, 1) + q_op * 8 * c_a800_4b(Ls2 + Lm2, 1)) / c0_32
assert cr_32 < 1 < cr_1

def c_a800_9b(L_tok, W):
    Lk = Q(L_tok, 1000)
    a0, a1, a2 = (Q("3.13"), Q("68.26"), Q("1.923")) if W == 32 else (Q("38.88"), Q("64.59"), Q("2.033"))
    return a0 + a1 * Lk + a2 * Lk * Lk

c0_w32, c0_w1, cg_w1 = c_a800_9b(240, 32), c_a800_9b(240, 1), c_a800_9b(280, 1)
B_wave = cg_w1 + 3 * c0_w32
assert B_wave >= cg_w1 + 2 * c0_w32 and B_wave - c0_w1 < cg_w1 + 2 * c0_w32
print(f"T44 verified: r_tok={float(r_tok):.4f}<1 vs r_gpu={float(r_gpu):.4f}>1; batch flip {float(cr_32):.4f}->{float(cr_1):.4f}; wave-split cliff OK")
```

**标准输出：**

```text
Python: 3.13.5
Pair I (same marginals 1/2 & pairwise indep): EnvA (V0=33/20, Q1=237/125, S1 wins) vs EnvB (V0=198/125, Q1=5/4, S0 wins)
Pair II (identical S1 open observations Q1=7/9): EnvA V0=19/27 (S1 wins) vs EnvB V0=1 (S0 wins)
Pair III & T43.2 tight bounds (B=5,K=2): V0_A=38/27, V0_B=38/27, [Q1_lo, Q1_hi]=[407/324, 122/81] attained!
Pair III & T43.2 tight bounds (B=6,K=3): V0_A=457/243, V0_B=457/243, [Q1_lo, Q1_hi]=[557/324, 611/324] attained!
T44 verified: r_tok=0.9467<1 vs r_gpu=1.4544>1; batch flip 0.8966->1.0752; wave-split cliff OK
```
