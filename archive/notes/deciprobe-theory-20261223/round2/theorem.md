# DeciProbe 第二轮理论证明　硬预算与共享名额下存在性约简 S1 的最优使用时机（T38–T44）

2026-12-23 · 接续 [T0–T37 证明汇总](../proof-status.md) 与 [核对表](../proof-audit.md) · 成本与可识别性对照见 [costs.md](costs.md) · 独立有理数核验见 [checks.md](checks.md) · 行动判据汇总见 [summary.md](summary.md)

本篇在同一查询契约、决策模型（DM）原语语义、统计不确定性与硬资源上限下，建立同档逐项判断 **S0** 与一次存在性约简 **S1** 的最优选择与择时理论。本次复核修正了 T38、T40、T41、T42、T43、T44 的适用范围。特别是 T40 原先允许任意噪声的排序结论已被反例推翻。见 [复核记录与新增核验](audit.md)。所有数例为合成或据注明的曲面系数计算，有限网格只作回归检查。

**统一计值。** 下文 $J$ 取期望返回贡献，除去共同缺额项。用剩余名额计算时扣除已确认项的固定贡献，跨后继比较时加回。除特别声明，按尽力执行、参考阳性才可返回、无失败、时域足够、费用确定可加、只观测二元结果、关组 `C-Freeze` 求解。每个履约分支必须完成，已满额也不能免除已触发的核验。

---

## 1. 冻结模型、状态空间与符号约定

固定单个语义 Filter 或语义 Join 的有限候选域 $\Omega$（$|\Omega| = N$）、谓词 $P$ 与统一直接参考协议的二元判决向量 $\mathbf{Y} = (Y_i)_{i\in\Omega} \in \{0, 1\}^N$，记全域参考阳性数 $M = \sum_{i\in\Omega} Y_i$。

1. **查询契约与终局效用。** 返回集合 $R \subseteq E(H)$ 受当前可见历史 $H$ 下的返回资格集合 $E(H)$ 与结果上限 $K \in \mathbb{Z}_{\ge 1}$ 约束（允许少返 $|R| \le K$，全额查询等价取 $K = N$）。给定 $R_{\mathrm{TP}} > 0$，$L_{\mathrm{FN}} \ge 0$，$F = L_{\mathrm{FP}} \ge 0$，记 $A = R_{\mathrm{TP}} + L_{\mathrm{FN}} > 0$，$\tau = F / (A + F)$，$g(p) = (A + F)p - F$。由 [T0](../proofs.md)，

$$
U(R, \mathbf{Y}) = A\,\mathrm{TP}_R - F\,\mathrm{FP}_R - L_{\mathrm{FN}}\min(K, M), \qquad
\mathbb{E}[U(R, \mathbf{Y}) \mid H] = \sum_{i\in R} g(p_i) - L_{\mathrm{FN}}\mathbb{E}[\min(K, M) \mid H],
$$

其中 $p_i = P(Y_i = 1 \mid H)$。同一查询同一初态下的任意两条合法策略共享缺额项 $-L_{\mathrm{FN}}\mathbb{E}[\min(K, M) \mid H]$，故比较期望效用差等价于比较返回贡献 $\mathbb{E}[A\,\mathrm{TP}_R - F\,\mathrm{FP}_R \mid H]$。当仅允许经同档参考 S0 直接确认的阳性进入 $R$ 时，必有 $\mathrm{FP}_R = 0$，此时期望返回真阳数 $\mathbb{E}[\mathrm{TP}_R]$ 乘以常数 $A$ 即给出全部合法策略的精确效用差。

2. **候选划分与单组约简协议。** 考察当前可见状态 $s$ 下一个尚未动过的冻结有序组 $G = (g_1, \dots, g_\ell)$（$\ell \ge 2$，成员与组内物理顺序固定，初始均无返回资格 $E(s) \cap G = \emptyset$）以及组外候选池 $O = \Omega_{\mathrm{rem}} \setminus G$。在基础模型中，$O = \{o_1, \dots, o_m\}$ 亦为尚未取得资格的待查项；仅在 T39.4 队列例中进一步放宽至含已有低档资格队列 $H$（同 [T32](../scan-or-verify.md)）。
   - **逐项直接判断 $S0(i)$** ：对未做过同档直接判断的候选 $i$ 支付费用 $c_{0,i} > 0$（同价时记为 $c_0 > 0$），无失败揭示其参考位 $Y_i \in \{0, 1\}$，使 $i$ 进入逐项覆盖集合 $C_{\mathrm{dir}}$ 与逻辑处理集合 $C_{\mathrm{done}}$，并在 $Y_i = 1$ 时赋予参考阳性确认资格。**若 $i \in G$ 且 $G$ 尚未判组，先对任一组内成员执行 $S0(i)$ 将永久取消本次冻结组 $G$ 上的 $S1$ 动作** （遵守冻结提示与顺序契约，不允许运行期临时裁组重拼）。
   - **同档存在性约简 $S1(G)$** ：仅当 $G$ 全体成员均未做过同档判断时至多调用一次，支付门控费 $c_g > 0$ 并观察门控输出 $Z_G \in \{0, 1\}$（`0` 为关组，`1` 为开组）：
     - **开组分支（$Z_G = 1$）** ：立即产生对 $G$ 全部 $\ell$ 个成员执行同档 S0 直接核验的**强制回退义务** ，额外支付回退费 $C_{\mathrm{fb}}(G) = \sum_{j=1}^\ell c_{0, g_j}$（同价且可加时为 $\ell c_0$），揭示完整向量 $\mathbf{Y}_G = (Y_{g_1}, \dots, Y_{g_\ell})$，全体成员进入 $C_{\mathrm{dir}}$ 与 $C_{\mathrm{done}}$，其中 $Y_{g_j} = 1$ 者获得返回资格。
     - **关组分支（$Z_G = 0$）** ：残余核验费为 $0$，关组本身不赋予任何未判成员返回资格，亦不将其计为已确认参考阴性；全体成员进入逻辑处理集合 $C_{\mathrm{done}}$，但**不进入** 逐项覆盖集合 $C_{\mathrm{dir}}$。关组后是否允许再用 $S0$ 单独重查组内成员，在 T42 中分别记为标准冻结处置契约 **`C-Freeze`** （关组即完成该组同档处置，不再排入同档 S0）与允许重查契约 **`C-Recheck`** （保留条件后验 $P(\mathbf{Y}_G \mid Z_G = 0, H)$ 并允许付费 $c_{0,g_j}$ 重查），给出二者等价的充分条件与严格分离反例。无噪理想门控满足 $Z_G = \mathbf{1}\{M_G \ge 1\}$（其中 $M_G = \sum_{j=1}^\ell Y_{g_j}$），此时关组后 $P(M_G = 0 \mid Z_G = 0) = 1$，两种契约恒等。

3. **两类策略空间与两个核心比较量。** 在同一可见状态 $s$（含剩余硬预算 $B$、尚未被已确认参考阳性占用的剩余名额 $K$、覆盖要求与可见历史）：
   - 记 $\Pi_0(s)$ 为从 $s$ 出发仅允许使用 S0 与合法停机、且在**每一正概率可见分支** 上均能清偿强制义务并满足硬预算与覆盖约束的可执行策略集合；记 $\Pi_+(s) \supseteq \Pi_0(s)$ 为同时允许至多一次合法 $S1(G)$ 的可执行策略集合。
   - 定义受限最优值与扩大类最优值：

$$
V_0(s) = \sup_{\pi\in\Pi_0(s)} J(\pi \mid s), \qquad V_+(s) = \sup_{\pi\in\Pi_+(s)} J(\pi \mid s),
$$

其中不可行集合（$\Pi = \emptyset$）按约定取 $-\infty$。在 $\Pi_+(s)$ 中，记 $S(s)$ 为当前状态立即合法停机的终端期望值（当前不允许合法停机时取 $-\infty$），$Q_1(s)$ 为首步执行 $S1(G)$（含强制开组核验）并在各可见分支接最优 $\Pi_+$ 续策的值（首步 $S1$ 不可行时取 $-\infty$），$Q_0(s)$ 为首步执行任一可行 $S0(i)$ 并在各可见分支接最优 $\Pi_+$ 续策（后续仍可按合法性使用或放弃 $S1$）的最大值（无可行 $S0$ 时取 $-\infty$）。由 [T3](../proofs.md) 的有限时域最优递推，

$$
V_+(s) = \max\bigl\{S(s),\ Q_0(s),\ Q_1(s)\bigr\}.
$$

对 $\Pi_0(s) \ne \emptyset$ 的可行状态，定义**原语增值** $\Delta_{\mathrm{allow}}(s)$ 与**立即判组净优势** $\Delta_{\mathrm{now}}(s)$：

$$
\Delta_{\mathrm{allow}}(s) := V_+(s) - V_0(s), \qquad
\Delta_{\mathrm{now}}(s) := Q_1(s) - \max\bigl\{S(s),\ Q_0(s)\bigr\}.
$$

（若 $\Pi_0(s) = \emptyset$ 而 $\Pi_+(s) \ne \emptyset$，按契约单独报告**可行域扩展** ，不计算 $\infty$ 差值；若 $\Pi_+(s) = \emptyset$，报告**全局硬约束无解** 。）

---

## T38　硬可行性断崖与约简择时的六类完备分类

**已证明，一般有限模型。** 设候选、可见分支与时域 $h$ 均有限，费用非负，给定相容联合核。按 [T20](../coverage-and-utility.md) 定义 $\Pi_0$ 与 $\Pi_+$ 下的最低保证完成费用 $D_h^0(s)$ 与 $D_h^+(s)$。记 $p_{\mathrm{open}}(s) = P(Z_G = 1 \mid s, S1(G))$ 为当前执行 $S1(G)$ 的实际开组概率，$C_{\mathrm{wc}}(S1) = c_g + \mathbf{1}\{p_{\mathrm{open}}(s) > 0\} C_{\mathrm{fb}}(G)$ 为完成 $S1(G)$ 及其强制核验的最坏单组费用。

### T38.1　最坏分支预算断崖与覆盖可行域不变性

1. **最坏费用硬门槛。** 在无既有未清义务的尽力执行契约（无硬覆盖下限，$D_h^0(s) = D_h^+(s) = 0$）下，$S1(G)$ 在状态 $s$ 可行当且仅当 $B \ge C_{\mathrm{wc}}(S1)$。当 $p_{\mathrm{open}}(s) > 0$ 且无跨项重叠折扣时，$C_{\mathrm{wc}}(S1) = c_g + \sum_{j=1}^\ell c_{0,g_j} > \sum_{j=1}^\ell c_{0,g_j}$。即便期望总费用 $\mathbb{E}[C_{S1}] = c_g + p_{\mathrm{open}}(s) C_{\mathrm{fb}}(G) \ll B$，只要硬余额从 $B = C_{\mathrm{wc}}(S1)$ 减少任意正量至 $B = C_{\mathrm{wc}}(S1) - \varepsilon$（$\varepsilon > 0$），即有 $Q_1(s) = -\infty$，且因后续任意动作费用非负，所有后继余额均严格低于 $C_{\mathrm{wc}}(S1)$（除非某个后继观测使条件开组率降为精确的 $0$ 且余额仍 $\ge c_g$）。在独立组外模型中 $p_{\mathrm{open}}$ 不随组外观察改变，故 $B < c_g + C_{\mathrm{fb}}(G)$ 直接推出整棵策略树上 $S1$ 永不可用，$\Delta_{\mathrm{allow}}(s) = 0$。
2. **覆盖契约。** 设还需覆盖 $r$ 项，$1\le r\le m+\ell$。所有未查项都能以固定费用直接处理，计数不依赖判决，时域足够完成所有直接请求和一次门控。令 $D(T,k)$ 为 $T$ 中最便宜的 $k$ 项直接费之和，$k\le0$ 时取零，不足取无穷。则 $D_h^0=D(O\cup G,r)$。逐项覆盖下始终有 $D_h^+=D_h^0$。逻辑覆盖下，若 $p_{\rm open}>0$ 亦然。若 $p_{\rm open}=0$，逻辑覆盖下恰有

$$
D_h^+=\min\{D_h^0,\ c_g+D(O,[r-\ell]_+)\}.
$$

**证明。** 第 1 条由 T20 的逐分支检查直接得到，先行假定门控与所需核验都合法且时域足够。逐项覆盖时，每条完成路径本身至少含 $r$ 次直接判断。逻辑覆盖且开组有正概率时，固定一个潜在门控为开的正质量世界。任何合法策略在这个世界要么不用门控，要么开组且核验全部成员，两者都至少付出 $D_h^0$。此论证允许组外观测在其他世界排除开组。潜在门控须与先查组外的次序相容。若必关，使用门控的任何路径还须直接处理至少 $[r-\ell]_+$ 个组外项，先关再选最便宜者可达。纯逐项始终能实现 $D_h^0$，故结论成立。

原先的必关条件比较了全域最便宜的 $\min(r,\ell)$ 项，漏掉已占用的廉价组外项。例如组费 5，两个成员各费 4，一个组外项费 1，$r=3$，必关加组外费 6，直扫费 9，尽管 $5\not<1+4$。若把开组核验封装为一步且另限动作数，$h=1,r=\ell=2$ 时纯直扫可能根本不可行。此时用 T20 原递推。

### T38.2　两个差值的基本夹逼不等式与六类行动分解

对任意 $\Pi_0(s) \ne \emptyset$ 的可行状态 $s$：

1. **基本不等式。** 恒有

$$
\max\bigl\{S(s),\ Q_0(s)\bigr\} \ge V_0(s), \qquad
\Delta_{\mathrm{allow}}(s) \ge \bigl[\Delta_{\mathrm{now}}(s)\bigr]_+ \ge 0, \qquad
V_+(s) - Q_1(s) = \bigl[-\Delta_{\mathrm{now}}(s)\bigr]_+.
$$

2. **完备互斥分类。** 可行状态 $s$ 按 $(\Delta_{\mathrm{allow}}(s), \Delta_{\mathrm{now}}(s))$ 精确划分为六个互斥区域：

| 区域 | $(\Delta_{\mathrm{allow}}, \Delta_{\mathrm{now}})$ 条件 | 最优动作集与策略结构含义 |
|---|---|---|
| **I. 判组当前不可行** | $\Delta_{\mathrm{allow}} = 0,\ \Delta_{\mathrm{now}} = -\infty$（若后续仍能增值则归 IV） | $S1$ 最坏分支越界，仅能停机或走 $S0$ |
| **II. 可放弃，立即判组严格次优** | $\Delta_{\mathrm{allow}} = 0,\ -\infty < \Delta_{\mathrm{now}} < 0$ | 存在全程不用 $S1$ 的全局最优方案；立即执行 $S1$ 严格次优 |
| **III. 立即与永不判组并列** | $\Delta_{\mathrm{allow}} = 0,\ \Delta_{\mathrm{now}} = 0$ | $Q_1(s) = V_0(s) = V_+(s)$；立即判组与全程只做 $S0$ 均达最优（例如连门控加全扫都可付且零误关） |
| **IV. 严格延迟（条件）约简** | $\Delta_{\mathrm{allow}} > 0,\ \Delta_{\mathrm{now}} < 0$ | **每条** 最优策略首步必执行某个 $S0(o)$（$o\notin G$，否则取消 $S1$ 后值至多 $V_0 < V_+$），且在正概率后继历史触发 $S1$ |
| **V. 立即与延迟约简并列** | $\Delta_{\mathrm{allow}} > 0,\ \Delta_{\mathrm{now}} = 0$ | $Q_1(s) = Q_0(s) = V_+(s) > V_0(s)$；$S1$ 严格提效，首步立即判组与先查组外再条件判组打平 |
| **VI. 严格立即约简** | $\Delta_{\mathrm{now}} > 0$（必推出 $\Delta_{\mathrm{allow}} \ge \Delta_{\mathrm{now}} > 0$） | $Q_1(s) > \max\{S(s), Q_0(s)\} \ge V_0(s)$；**每条** 最优策略首步必须立即执行 $S1(G)$ |

**证明。** 任取 $\pi \in \Pi_0(s)$，若 $\pi$ 首步停机则 $J(\pi\mid s) \le S(s)$；若 $\pi$ 首步执行某个 $S0(i)$，其各分支续策属于 $\Pi_0 \subseteq \Pi_+$，故 $J(\pi\mid s) \le Q_0(s)$。取上确界得 $V_0(s) \le \max\{S(s), Q_0(s)\}$。再由 $V_+(s) = \max\{Q_1(s), \max\{S(s), Q_0(s)\}\}$：
- $V_+(s) - Q_1(s) = \max\{0, \max\{S(s), Q_0(s)\} - Q_1(s)\} = [-\Delta_{\mathrm{now}}(s)]_+$；
- $\Delta_{\mathrm{allow}}(s) = V_+(s) - V_0(s) \ge V_+(s) - \max\{S(s), Q_0(s)\} = \max\{\Delta_{\mathrm{now}}(s), 0\} = [\Delta_{\mathrm{now}}(s)]_+$。
六类由 $\Delta_{\mathrm{allow}} \in \{0\} \cup (0, \infty)$ 与 $\Delta_{\mathrm{now}} \in \{-\infty\} \cup (-\infty, 0) \cup \{0\} \cup (0, \infty)$ 结合约束 $\Delta_{\mathrm{now}} > 0 \implies \Delta_{\mathrm{allow}} > 0$ 穷尽。特别在区域 IV 中：首步不能停机（$S(s) \le V_0(s) < V_+(s)$），首步不能选 $S1$（$Q_1(s) < \max\{S(s), Q_0(s)\} = V_+(s)$），首步亦不能选组内项 $S0(g_j)$（$g_j \in G$ 会永久取消 $S1$，使整棵策略退化入 $\Pi_0(s)$，其值 $\le V_0(s) < V_+(s)$）；故首步必为组外项 $S0(o)$（$o \in O$），且至少在一条正概率后继轨迹上实际调用 $S1$（否则整棵树仍属 $\Pi_0(s)$，矛盾）。$\blacksquare$

---

## T39　组外检查前移交换定理与适用边界

本定理回答：**什么时候无需立即做 $S1$，把一次组外 $S0$ 检查移到 $S1$ 之前一定不亏（$\Delta_{\mathrm{now}}(s) \le 0$）？这一前移交换在什么精确边界失效？**

### T39.1　一般前移交换充分条件与择时期权恒等式

**已证明。** 考虑尽力执行、预算内最大化期望终端效用，且路径费用可加（分波执行不改变单次动作费用）。设状态 $s$ 下 $S1(G)$ 可行（余额 $B \ge C_{\mathrm{wc}}(S1)$），且存在一个尚未检查的组外无资格候选 $o^* \in O \setminus E(s)$（$o^* \notin G$），满足以下三条条件：

1. **最坏分支后仍具余量（Slack Beyond Worst-Case S1）** ：
   $$
   B \ge c_{0, o^*} + C_{\mathrm{wc}}(S1).
   $$
2. **局部观测条件独立且无跨波副作用** ：给定 $s$，$S0(o^*)$ 的揭示结果 $Y_{o^*}$ 与 $(Z_G, \mathbf{Y}_G)$ 条件独立，且先执行 $S0(o^*)$ 不改变后续 $S1(G)$ 及其他未查项的转移核与费用。
3. **跨分支一致首查优先级（Branch-Invariant Continuation Priority）** ：在首步执行 $S1(G)$（含开组强制核验）产生的**每一个** 正概率可见结果分支 $z$ 上，设该分支结算后的状态为 $s_z$、剩余未满名额为 $k(z)$，则要么 $k(z) = 0$（已由 $G$ 的确认真阳填满全部名额，且无误报可替换），要么在 $s_z$ 处存在一条以 $S0(o^*)$ 为首个动作的最优续策。

则先执行 $S0(o^*)$ 逐路径可行，且在 $\Pi_+(s)$ 中满足

$$
Q_0(s) \ge V_+\bigl(s \mid a_1 = S0(o^*)\bigr) \ge Q_1(s), \qquad \text{从而 }\ \Delta_{\mathrm{now}}(s) \le 0.
$$

进一步，记 $s^{(1)}, s^{(0)}$ 为先执行 $S0(o^*)$ 观察到 $Y_{o^*} = 1, 0$ 后的两个后继状态（余额均为 $B - c_{0,o^*}$；$s^{(1)}$ 已获 $o^*$ 的确认真阳贡献 $A$、剩余名额减 1），记 $\widetilde{Q}_1(s^{(y)})$ 为在 $s^{(y)}$ 处“若剩余名额为 $0$ 则立即停机、否则立即执行 $S1(G)$ 并接最优续策”的值，则有**择时期权精确分解** ：

$$
V_+\bigl(s \mid a_1 = S0(o^*)\bigr) - Q_1(s)
= p_{o^*}\underbrace{\bigl[V_+(s^{(1)}) - \widetilde{Q}_1(s^{(1)})\bigr]}_{\ge 0}
+ (1 - p_{o^*})\underbrace{\bigl[V_+(s^{(0)}) - \widetilde{Q}_1(s^{(0)})\bigr]}_{\ge 0} \ge 0.
$$

**证明。** 由条件 1，对 $S1(G)$ 的任一正概率分支 $z$，其耗费 $C_{S1}(z) \le C_{\mathrm{wc}}(S1) \le B - c_{0,o^*}$，故分支后余额 $B - C_{S1}(z) \ge c_{0,o^*}$ 均足以支付 $S0(o^*)$；反之先支付 $c_{0,o^*}$ 后余额 $B - c_{0,o^*} \ge C_{\mathrm{wc}}(S1)$ 亦保证 $S1(G)$ 最坏分支可行。在 $Q_1(s)$ 的最优策略树中，对每个分支 $z$：若 $k(z) > 0$，由条件 3 取先查 $S0(o^*)$、再按 $(z, Y_{o^*})$ 接续策 $\pi_{z, y}$ 的最优续策；若 $k(z) = 0$（名额已被确认真阳占满且无误报），在剩余预算 $\ge c_{0,o^*}$ 下插入一次虚拟 $S0(o^*)$ 再停机不改变已满确认真阳数与终端效用。由条件 2，$P(z, Y_{o^*} = y \mid s) = P(Y_{o^*} = y \mid s) P(z \mid s)$，且两条次序 `(S1(G), S0(o^*))` 与 `(S0(o^*), S1(G))` 在执行完两步后到达除次序外等价的可见历史、资格集合与剩余余额 $B - c_{0,o^*} - C_{S1}(z)$。因此，在先查 $S0(o^*)$ 后的两个后继 $s^{(1)}, s^{(0)}$ 上固定采用 $\widetilde{Q}_1(s^{(y)})$（当 $Y_{o^*}=1$ 使初始 $K=1$ 归零时直接停机，与 $Q_1$ 中 $k(z)=0$ 或 $z=\mathrm{close}$ 后命中 $o^*$ 逐世界获得相同 $\mathrm{TP}=1$），其期望值恰等于 $Q_1(s)$。而在 $s^{(y)}$ 处改取全部合法动作的最优值 $V_+(s^{(y)}) \ge \widetilde{Q}_1(s^{(y)})$，相减即得择时期权恒等式及 $Q_0(s) \ge Q_1(s)$。$\blacksquare$

### T39.2　独立组外全新池的最后窗口推论与两项结构不可能性

**推论，已证明。** 设无已有低档资格项（$E(s) = \emptyset$，仅返回 S0 确认真阳），组内直接费也为 $c_0$，全部组外未查项 $O = (o_1, \dots, o_m)$ 同价 $c_0 > 0$、彼此独立且与 $(Z_G, \mathbf{Y}_G)$ 独立（**允许组 $G$ 内部任意相关，允许门控 $Z_G$ 含任意误开与误关** ，关组采用 `C-Freeze`），按真实先验降序排列 $p_1 \ge p_2 \ge \dots \ge p_m$。

1. **高余量区禁止严格立即判组（结构不可能性一）。** 只要 $m \ge 1$ 且 $B \ge c_g + (\ell + 1)c_0$（当 $p_{\mathrm{open}} > 0$），取 $o^* = o_1$ 即满足 T39.1 的全部条件，故**立即执行 $S1$ 绝不可能严格最优** （$\Delta_{\mathrm{now}}(s) \le 0$）。
2. **最后机会窗口禁止延迟判组（结构不可能性二）。** 若 $p_{\mathrm{open}} > 0$ 且所有候选 $S0$ 单价至少为 $c_0$，则当余额落入**最后机会窗口（Last-Chance Window）**
   $$
   c_g + \ell c_0 \le B < c_g + (\ell + 1)c_0
   $$
   时，执行任意一次 $S0$ 后余额 $B - c_0 < c_g + \ell c_0$，后继状态中 $S1$ 恒不可行。故在此窗口内 $Q_0(s) \le V_0(s)$，**延迟约简区域 $\{\Delta_{\mathrm{allow}} > 0,\ \Delta_{\mathrm{now}} < 0\}$ 恒为空集** （要么 $\Delta_{\mathrm{now}} > 0$ 严格立即判组，要么 $\Delta_{\mathrm{now}} = 0$ 并列，要么 $\Delta_{\mathrm{now}} < 0$ 且 $\Delta_{\mathrm{allow}} = 0$ 彻底放弃约简）。

**证明。** 第 1 条：在 `C-Freeze` 下，执行 $S1(G)$（及开组核验）后，$G$ 已全部处置完毕，后继状态仅剩独立同价组外池 $O$；由 [T0b](../proofs.md)，对任意正剩余名额与任意可用预算 $\ge c_0$，以最大概率项 $o_1$ 作为首个 $S0$ 检查均在 $O$ 上最优，满足 T39.1 条件 3。第 2 条由 T38.1 对一步扣费后余额 $B - c_0 < C_{\mathrm{wc}}(S1)$ 直接推出所有 $S0$ 首步均退化入 $\Pi_0(s)$，故 $\max\{S(s), Q_0(s)\} = V_0(s)$，$\Delta_{\mathrm{allow}}(s) = [\Delta_{\mathrm{now}}(s)]_+$，不可能同时满足 $\Delta_{\mathrm{allow}} > 0$ 与 $\Delta_{\mathrm{now}} < 0$。$\blacksquare$

### T39.3　组内正相关聚集下的组外反序首查现象（否证“组外必先查最高概率项”）

**已否证（一般相关组下的组外贪心首查猜想）。** 注意 T39.2 仅证明“先查最高概率组外项 $o_1$ 不劣于立即执行 $S1$”（$V_+(s\mid S0(o_1)) \ge Q_1(s)$），**并不意味着当 $G$ 内部存在正相关聚集时，$S0(o_1)$ 一定在所有组外首步中最优** ！

**反例（[checks.md §3](checks.md) 精确核验）。** 取 $c_0 = c_g = 1$，$\ell = 4$，$m = 6$，硬预算 $B = 6 = c_g + (\ell + 1)c_0$，名额 $K = 3$，无噪 $S1$。组外 6 项相互独立且与 $G$ 独立，概率为 $p_1 = 1/2$，$p_2 = \dots = p_6 = 1/3$。组 $G$ 以概率 $3/4$ 全空 $(0,0,0,0)$，以概率 $1/4$ 在 4 个成员中均匀出现 3 个阳性（4 种三阳模式各占 $1/16$，单项边际均为 $3/16$）。
- 首步立即判组：$Q_1 = 56/27 = 1008/486$。
- 首步查最强组外项 $o_1$（$p_1 = 1/2$）：在后继 $B = 5$ 上，命中（剩 $d = 2$ 席）时 $D_2 = G_2 = 38/27$，未命中（剩 $d = 3$ 席）时 $G_3 = 47/27 > D_3 = 1607/972$，总期望为 $\frac{1}{2}(1 + \frac{38}{27}) + \frac{1}{2}\cdot\frac{47}{27} = \frac{56}{27} = \frac{1008}{486}$。
- **首步改查次强组外项 $o_2$（$p_2 = 1/3 < 1/2$），将最强项 $o_1$ 留作后备** ：精确期望 $\mathrm{TP}$ 为 **$\frac{1009}{486} > \frac{1008}{486}$** （严格高出 $+\frac{1}{486}$）！
- **机理** ：在聚集组中，只有未命中首项（保持 $d = 3$ 席）才会触发 $S1$，而一旦 $G$ 开组即一次涌出 $3$ 个真阳直接填满 $K = 3$，使首步已耗费的检查在开组事件上溢出作废；反之首步命中（降为 $d = 2$ 席）会放弃 $S1$ 改走纯 $S0$。先拿较低概率的 $o_2$ 试探，既在放弃 $S1$ 分支与 $S1$ 关组分支上完整保留了高价值项 $o_1$，又把触发 $S1$ 三阳大奖的概率从 $1 - p_1 = 1/2$ 提高到 $1 - p_2 = 2/3$。T40 的排序需要额外门控条件。即使独立，也不能宣称最高先验项严格唯一最优。

### T39.4　前移交换的失效边界

下表前四行给出预算提效目标下严格立即判组的实例。后三个合成值分别用 [checks.md §3](checks.md) 的世界递推或资格队列递推计算。后两行仅检查费用与目标改变，不声称已比遍所有策略或实例规模最小。

| 改变条件 | 设定 | 结果 |
|---|---|---|
| 最后窗口 | $O=(1/2,1/2),G=(1/4,1/4),c_0=c_g=1,B=3,K=1$ | $\Delta_{\rm now}=3/64$ |
| 组外异价 | 组外费 $(1,3)$、率 $(3/10,19/20)$，组内率 $(1/5,1/5)$、费各 1，$c_g=1,B=4,K=1$ | $Q_1=121/125>Q_0=193/200$。关组后能查大项，先查小项将失去此机会 |
| 跨组相关 | $c_0=2,c_g=1,B=7,K=2$。四等概世界 $(O,G)$ 为 $(100,10),(010,01),(101,00),(011,00)$ | $Q_1=2>Q_0=7/4$。开组核验结果指明该查哪个组外项 |
| 已有低档资格 | 相互独立，$c_0=c_g=1,A=2,F=1,B=5,K=4$。已有资格 $H=(4/5,4/5,2/5)$，全新 $G=(1/10,1/10,1/10)$ | 剩三席与剩一席的最优复核对象不同，$Q_1-Q_0=3/12500$ |
| 拆波 | 9B 曲面，组外 240 token，组请求 280 token。假设回退两项均能搭满批，余额恰为单发门控加三次满批逐项费 | 单拆组外首项后不够再履约，见 §4 脚本。这是指定合批机会的预测算术 |
| 达标省算 | $O=(1/10),G=(1/2,1/2),c_0=1,c_g=1/5,B=4,K=1$，目标命中 $31/40$ | 判组在前与组外在前两条交换路线费用为 $39/20,253/100$。直接按组内优先、命中即停只费 $1+1/2+1/4=7/4$，故此例不能证明达标时应立即判组 |

前四行除标明相关性或资格外均用独立新项、无噪 OR。第三行的字符串按位表示参考结果。

## T40　独立候选族的无树解析约简定理与多项式时间判据

**特例成立（全体候选参考位相互独立、无既有资格 $E(s)=\emptyset$、同价 $c_0 > 0$、路径费用可加、关组 `C-Freeze`）。**
设组外未查项 $O = (o_1, \dots, o_m)$ 按先验降序 $p_1 \ge \dots \ge p_m$，组内未查项 $G = (g_1, \dots, g_\ell)$ 先验为 $q_1 \ge \dots \ge q_\ell$。允许 $S1$ 带噪（条件于 $\mathbf{Y}_G$ 与组外独立），记其开组阳性计数联合质量为 $\mathbf{u}^{\mathrm{open}} = (u_0, u_1, \dots, u_\ell)$，其中 $u_j = P(Z_G = 1, M_G = j)$，$q_{\mathrm{open}} = \sum_{j=0}^\ell u_j$，$q_{\mathrm{close}} = 1 - q_{\mathrm{open}}$（无噪理想 $S1$ 特例为 $u_0 = 0$，$u_j = P(M_G = j)$ 对 $j \ge 1$，$q_{\mathrm{close}} = P_0 = \prod_{j=1}^\ell (1 - q_j)$）。

对任意候选概率多重集 $S$ 及正整数 $n, d$，记 $\Phi_d(S, n) := \mathbb{E}[\min(d, \sum_{x \in \mathrm{Top}_n(S)} Y_x)]$（其中 $\mathrm{Top}_n(S)$ 取最大的 $\min(|S|, n)$ 项；由 [T0b](../proofs.md) 可在 $O(\min(|S|,n)\cdot d)$ 时间内由截断泊松二项递推精确算出）。

### T40.1　独立候选与受限门控下的单前沿公式

**修订条件。** 设 $q_{\rm open}>0$，且对所有正质量 $j\ge1$，$\beta_j=P(Z_G=0\mid M_G=j)$ 随 $j$ 非减，空组误开率任意。更弱的充分条件见 T40.2。若必关，S1 无收益且只会减少可用预算或资格，纯 S0 最优，可单算 $Q_1/A=\Phi_K(O,\lfloor(B-c_g)/c_0\rfloor)$（须 $B\ge c_g$）。约定 $\Phi_0=0$，没有可查项时也取零。组内概率排序只用于计算，不改变冻结请求。

若 $q_{\mathrm{open}} > 0$ 且 $B < c_g + \ell c_0$（或 $q_{\mathrm{open}} = 0$ 且 $B < c_g$），则 $Q_1 = -\infty$，$\Delta_{\mathrm{allow}} = 0$。否则记 $C_{\mathrm{wc}} = c_g + \mathbf{1}\{q_{\mathrm{open}} > 0\}\ell c_0$，定义**可前移自由组外检查次数**

$$
r_{\mathrm{free}} := \min\left(m,\ \left\lfloor \frac{B - C_{\mathrm{wc}}}{c_0} \right\rfloor\right).
$$

无需 $p_{r_{\rm free}}\ge q_1$。

令前 $r_{\mathrm{free}}$ 项组外命中数 $S_{\mathrm{pre}} = \sum_{i=1}^{r_{\mathrm{free}}} Y_{o_i}$，最后机会前沿余额 $b_{\mathrm{LC}} = B - r_{\mathrm{free}} c_0$，剩余组外池 $O' = (o_{r_{\mathrm{free}}+1}, \dots, o_m)$，以及前沿上各剩余名额 $d \in \{1, \dots, K\}$ 的直扫值 $D_d$、判组值 $G_d$ 与前沿差 $\delta_d := G_d - D_d$：

$$
\begin{aligned}
D_d &:= \Phi_d\bigl(O' \cup G,\ \lfloor b_{\mathrm{LC}}/c_0 \rfloor\bigr), \\
G_d &:= q_{\mathrm{close}}\,\Phi_d\bigl(O',\ \lfloor (b_{\mathrm{LC}} - c_g)/c_0 \rfloor\bigr)
+ \sum_{j=0}^\ell u_j \Bigl[\min(d, j) + \Phi_{d - \min(d, j)}\bigl(O',\ \lfloor (b_{\mathrm{LC}} - C_{\mathrm{wc}})/c_0 \rfloor\bigr)\Bigr].
\end{aligned}
$$

（注意当 $r_{\mathrm{free}} < m$ 且 $q_{\mathrm{open}} > 0$ 时，$b_{\mathrm{LC}} \in [c_g + \ell c_0, c_g + (\ell+1)c_0)$，故开组后组外余量 $\lfloor (b_{\mathrm{LC}} - C_{\mathrm{wc}})/c_0 \rfloor = 0$、关组后组外余量 $\lfloor (b_{\mathrm{LC}} - c_g)/c_0 \rfloor = \ell$，上式化为极简式 $G_d = \sum_{j=1}^\ell \min(d, j)u_j + q_{\mathrm{close}}\Phi_d(O', \ell)$！）

记可达正名额集 $\mathcal{D}_{\mathrm{reach}} := \{\max(1, K - r_{\mathrm{free}}), \dots, K\}$，前沿到达权重 $w_d := P(S_{\mathrm{pre}} = K - d)$（$d \in \mathcal{D}_{\mathrm{reach}}$）。则**无须枚举任何策略树** ，有精确闭式恒等式（以 $A$ 为单位，证明见 T40.2）：

$$
\begin{aligned}
V_0(s)/A &= \mathbb{E}[\min(K, S_{\mathrm{pre}})] + \sum_{d\in\mathcal{D}_{\mathrm{reach}}} w_d\, D_d, \\
Q_1(s)/A &= \mathbb{E}[\min(K, S_{\mathrm{pre}})] + \sum_{d\in\mathcal{D}_{\mathrm{reach}}} w_d\, G_d, \\
V_+(s)/A &= \mathbb{E}[\min(K, S_{\mathrm{pre}})] + \sum_{d\in\mathcal{D}_{\mathrm{reach}}} w_d\, \max(D_d, G_d).
\end{aligned}
$$

从而当 $p_i \in (0, 1)$（$1 \le i \le r_{\mathrm{free}}$，使对所有 $d \in \mathcal{D}_{\mathrm{reach}}$ 有 $w_d > 0$）时，得到**充要判据** ：
1. 当 $r_{\mathrm{free}} = 0$ 时：$\Delta_{\mathrm{now}}/A = \delta_K$，$\Delta_{\mathrm{allow}}/A = [\delta_K]_+$；故 $\delta_K > 0 \iff$ **严格立即判组** ，$\delta_K = 0 \iff$ **立即与放弃并列** ，$\delta_K < 0 \iff$ **严格放弃约简** 。
2. 当 $r_{\mathrm{free}} \ge 1$ 时：
   $$
   \frac{\Delta_{\mathrm{allow}}(s)}{A} = \sum_{d\in\mathcal{D}_{\mathrm{reach}}} w_d\,[\delta_d]_+, \qquad
   \frac{\Delta_{\mathrm{now}}(s)}{A} = -\sum_{d\in\mathcal{D}_{\mathrm{reach}}} w_d\,[-\delta_d]_+ \le 0.
   $$
   因此：
   - **放弃约简（$\Delta_{\mathrm{allow}} = 0$）** $\iff \max_{d\in\mathcal{D}_{\mathrm{reach}}} \delta_d \le 0$；
   - **立即与延迟约简并列（$\Delta_{\mathrm{allow}} > 0,\ \Delta_{\mathrm{now}} = 0$）** $\iff \min_{d\in\mathcal{D}_{\mathrm{reach}}} \delta_d \ge 0$ 且 $\max_{d\in\mathcal{D}_{\mathrm{reach}}} \delta_d > 0$；
   - **严格延迟（条件）约简（$\Delta_{\mathrm{allow}} > 0,\ \Delta_{\mathrm{now}} < 0$）** $\iff \min_{d\in\mathcal{D}_{\mathrm{reach}}} \delta_d < 0 < \max_{d\in\mathcal{D}_{\mathrm{reach}}} \delta_d$（即前沿差 $\delta_d$ 在可达名额窗口 $\mathcal{D}_{\mathrm{reach}}$ 内发生严格变号！）。

### T40.2　为什么不需要比较组内最高概率

**结论。** 在 T40.1 条件下，存在最优策略依次检查前 $r_{\rm free}$ 个组外项，满额可停。到前沿后按 $D_d,G_d$ 较大者执行。原稿的一维递推仍正确，其中取纯直扫的分支无需单独比较。

**证明。** 把价值除以 $A$。在还可前移一步的状态，直接预算至少能查 $\ell+1$ 项，强组外项 $x$（同时用字母表示其命中概率）总可入选纯 S0 的最优前缀，因为至多 $\ell$ 个组内项能超过它。立即 S1 由 T39.2 排除为严格最优，先查组内项的值至多是纯 S0 最优值。只须处理先查另一个组外项 $y\le x$ 的策略。

对剩余可前移次数归纳。若先查 $y$ 后仍有前移机会，由归纳假设两条分支都能接 $x$，满额时可插入不改变收益的检查。两步互换即证。若只剩一个组外项则无须比较。余下是先查 $y$ 恰到最后窗口的情形。

设前沿纯直扫容量为 $n\ge\ell$。除 $x,y$ 外的组外池记为 $R$。固定 $T=\mathrm{Top}_{n-1}(R\cup G)$、$C=\mathrm{Top}_{\ell-1}(R)$。把保留的组外项概率看作变量 $z$，考察两个具体续策。

- $D_k(z)$ 直查该项与 $T$。唯一要另处理的情形是 $n=\ell$ 且所有组内项都强于 $x$，此时令 $D_k(z)$ 恒为查全组的值，$T$ 取组内最强的 $\ell-1$ 项。
- $G_k(z)$ 判组，开组查全组，关组查该项与 $C$。

两者都是仿射函数，在 $z=x$ 实现各自最优值，在 $z=y$ 即使有更佳集合也都可行。记 $B_k=E\min(k,M_T)$。关键是对 $k\ge1$ 有

$$
D_k(0)\ge B_k,\qquad D_k(1)\le1+B_{k-1},\qquad G_k(1)\le1+B_{k-1}.
$$

前两式按集合定义成立，例外情形用最后一个组内项至多贡献 1。第三式中，关组时 $M_C$ 由 $M_T$ 随机支配。开组时，正组中的 $M_G-1$ 在给定开组后也由 $M_T$ 支配。先条件于非空组的第一个阳性位置，余下项独立且至多 $\ell-1$ 个，按概率排序后逐项不超过 $T$。再按非增的 $1-\beta_j$ 重加权只会降低任意上尾概率，因为非增权重与上尾指示函数协方差非正。空组误开只会降低收益。合并即得第三式。实际上只需每个这样的前沿满足第三式，可直接用计数谱检查。

设先查 $y$ 后命中接 $L$，未中接 $M$，均从上述两续策中选。在剩余 $d$ 席时，$L_{d-1}(0)\ge B_{d-1}$。若 $d=1$ 或选直查，显然成立。否则 $G_{d-1}(x)\ge D_{d-1}(x)$，而 $D_{d-1}(x)\ge (1-x)B_{d-1}+x(1+B_{d-2})$（例外情形此处只需 $x\le\min_i q_i$）。结合 $G_{d-1}(1)$ 的界及仿射性即得结论。若 $x=1$，命中分支可直接选直查打平或胜出。交换 $x,y$，仍按首项命中与否使用同样两条续策，新值减旧值恰为

$$
(x-y)\,[1+L_{d-1}(0)-M_d(1)]\ \ge\ 0.
$$

故高概率组外项可以先查。归纳基为没有前移机会，组外已空或再查一项即使 S1 不可行。对纯 S0 同样有该最优前缀。对首步 S1，两分支的最优组外扫描都能包含该前缀，满额早停不改变截断值。对前缀命中数取全期望得 T40.1。若某些前缀概率是 0 或 1，只在 $w_d>0$ 上检验符号，若没有正名额可达则两差均为零（有前移时）。

**代价。** 令 $N=m+\ell$。已知开组谱时排序、计算前缀与两个前沿截断分布、对谱求和共 $O(N\log N+NK)$ 时间，排序之外可用 $O(K)$ 工作空间。纯直扫容量可能远大于 $\ell$，故不能无条件把 $N$ 换成 $r_{\rm free}+\ell$。从未知观测核估计谱的代价另算。

**原 T40.1 的反例。** 相互独立，$O=(9/10,4/5,1/2), G=(1/2,1/2)$，$c_0=2,c_g=1,B=7,K=2$。按组内阳性数 $0,1,2$ 的开组概率为 $(1/5,0,1)$。虽有 $r_{\rm free}=1$ 且 $9/10>1/2$，最强组外首查仅 $1851/1000$，次强首查达 $1856/1000$。纯扫、立即判组分别为 $1840/1000,1833/1000$。这里 $G_2(1)=1.55>1+B_1=1.5$，交换失败。见 [独立复算](audit.md)。

---

## T41　名额竞争单次穿越定理、同质精确阈值与平均节费双侧悖论

本定理揭示：**为什么保持物理成本 $(c_0, c_g, B)$ 与概率分布完全不变，仅增大名额 $K$ 会使最优计划依次经历“立即约简 $\to$ 延迟条件约简 $\to$ 完全放弃约简”？而在组内正相关聚集（Join）下，这一名额极性为何会完全反转？**

### T41.1　异质独立候选的泊松二项似然比单次穿越定理

**已证明。** 处于最后机会前沿 $b_{\mathrm{LC}} \in [c_g + \ell c_0, c_g + (\ell+1)c_0)$，设全体剩余候选 $O' \cup G$ 相互独立，且门控满足**非递减条件误关率** $0 \le \beta_1 \le \beta_2 \le \dots \le \beta_\ell \le 1$ 及任意空组误开率 $\alpha_0 \in [0, 1]$（特别包含**任意无噪门控** $\alpha_0 = \beta_j = 0$，以及**常数误关率加任意误开率** $\beta_j \equiv \beta$）。记 $n_0 = \min(|O'|+\ell, \lfloor b_{\mathrm{LC}}/c_0\rfloor) \ge \min(|O'|+\ell, \ell)$，$\bar{\ell} = \min(|O'|, \ell)$，$S_{\mathrm{top}} = \mathrm{Top}_{n_0}(O' \cup G)$。

1. **生存比单调递减与单次穿越（Single-Crossing in Quota $d$）。** 记 $X_{S1}$ 与 $X_{S0} = M_{S_{\mathrm{top}}}$ 分别为前沿上执行 $S1$ 与执行最优 $S0$ 在截断名额前确认的阳性总数，则对所有使 $P(X_{S0} \ge k) > 0$ 的整数 $k \ge 1$，比值
   $$
   \Lambda(k) := \frac{P(X_{S1} \ge k)}{P(X_{S0} \ge k)}
   $$
   **关于 $k$ 单调不增** ！由此推出前沿净优势序列 $\delta_d = G_d - D_d = \sum_{k=1}^d \bigl[P(X_{S1} \ge k) - P(X_{S0} \ge k)\bigr]$（$d = 1, 2, \dots$）至多从正到负穿越零点**一次** ：若存在某个 $d_1 \ge 1$ 使 $\delta_{d_1} \le 0$，则对所有 $d_2 > d_1$ 恒有 $\delta_{d_2} \le \delta_{d_1} \le 0$（只要 $P(X_{S0} \ge d_1 + 1) > 0$ 且 $\Lambda(d_1+1) < 1$ 即严格 $\delta_{d_2} < \delta_{d_1} \le 0$）。
2. **$O(|O'|+\ell)$ 零递推排他判据。** 特别在 $d = 1$ 处，
   $$
   \delta_1 = q_{\mathrm{close}}\Bigl[1 - \prod_{i=1}^{\bar{\ell}}(1 - p'_i)\Bigr] + \sum_{j=1}^\ell u_j - \Bigl[1 - \prod_{x\in S_{\mathrm{top}}}(1 - p_x)\Bigr]
   \quad\Bigl(\text{无噪时 }\delta_1 = \prod_{x\in S_{\mathrm{top}}}(1 - p_x) - P_0\prod_{i=1}^{\bar{\ell}}(1 - p'_i)\Bigr).
   $$
   **若 $\delta_1 \le 0$，则无须运行任何泊松二项递推，对所有名额 $d \ge 1$ 恒有 $\delta_d \le 0$！** 在 T40.1 前提下，这直接给出对一切 $K \ge 1$ 均有 $\Delta_{\mathrm{allow}}(s) = 0$（完全放弃 $S1$）的 $O(|O'|+\ell)$ 解析充分条件。
3. **仅查两端点的延迟择时充要法则。** 在 T40.1（$r_{\mathrm{free}} \ge 1, p_i \in (0,1)$）与上述门控条件下，令 $d_{\min} = \max(1, K - r_{\mathrm{free}})$：
   - $\Delta_{\mathrm{allow}}(s) = 0 \iff \delta_{d_{\min}} \le 0$；
   - $\Delta_{\mathrm{allow}}(s) > 0$ 且 $\Delta_{\mathrm{now}}(s) = 0 \iff \delta_K \ge 0$ 且 $\delta_{d_{\min}} > 0$；
   - **严格延迟约简（$\Delta_{\mathrm{allow}}(s) > 0$ 且 $\Delta_{\mathrm{now}}(s) < 0$）** $\iff \delta_K < 0 < \delta_{d_{\min}}$；且前沿上的全局最优决策是关于剩余名额 $d$ 的**单阈值规则** ：存在按并列选直扫约定的唯一临界名额 $d^* \in \{d_{\min}, \dots, K-1\}$，使得**剩余名额为正时，当且仅当前序组外扫描至少命中 $K - d^*$ 个真阳（使剩余名额 $d \le d^*$）时触发 $S1$，否则放弃 $S1$ 继续直扫** ！

**证明。**
*第一步（泊松二项对数凹性与似然比序 $\le_{\mathrm{lr}}$）。* 称非负整数分布序列 $(c_j)_{j\in\mathbb{Z}}$（正支撑连续，支撑外取 $0$）是对数凹（$\mathrm{PF}_2$）的，若对一切 $j$ 有 $c_j^2 \ge c_{j-1} c_{j+1}$（等价于在连续正支撑上 $c_i c_{j-1} \ge c_j c_{i-1}$ 对所有 $i < j$ 成立）。单点 $c_0 = 1$ 显然对数凹。归纳地，若 $(c_j)$ 对数凹，与独立伯努利 $(1-p, p)$ 卷积得 $c'_j = (1-p)c_j + p c_{j-1}$，则
$$
(c'_j)^2 - c'_{j-1} c'_{j+1} = (1-p)^2(c_j^2 - c_{j-1}c_{j+1}) + p^2(c_{j-1}^2 - c_{j-2}c_j) + p(1-p)(c_j c_{j-1} - c_{j-2}c_{j+1}) \ge 0,
$$
因为对数凹性推出 $c_j / c_{j-1} \le c_{j-1} / c_{j-2}$ 及 $c_{j+1}/c_j \le c_j / c_{j-1}$，相乘（或遇零边界直接非负）得 $c_j c_{j-1} \ge c_{j-2} c_{j+1}$。故任意独立伯努利和均为 $\mathrm{PF}_2$。
再设独立和 $S$ 具有 $\mathrm{PF}_2$ 质量 $(c_j)$，将一项独立伯努利参数从 $q$ 提高至 $p \ge q$。对任意 $i < j$，
$$
P(S + B(p) = j)P(S + B(q) = i) - P(S + B(p) = i)P(S + B(q) = j) = (p - q)(c_{j-1} c_i - c_j c_{i-1}) \ge 0.
$$
故 $S + B(q) \le_{\mathrm{lr}} S + B(p)$（取 $q = 0$ 同时涵盖增加一个独立伯努利项 $S \le_{\mathrm{lr}} S + B(p)$）。
*第二步（分量占优导出尾概率比递减）。* 由 $S_{\mathrm{top}} = \mathrm{Top}_{n_0}(O' \cup G)$ 的定义及 $|G| = \ell \le n_0$（若 $|O'|+\ell < \lfloor b_{\mathrm{LC}}/c_0\rfloor$ 则 $S_{\mathrm{top}} = O'\cup G$，同样有 $|S_{\mathrm{top}}| \ge \ell$ 且 $|S_{\mathrm{top}}| \ge \bar{\ell}$），将 $S_{\mathrm{top}}$、$G$、$O'_{1:\bar{\ell}}$ 各自按概率降序排列后，$S_{\mathrm{top}}$ 的前 $\ell$ 项逐分量不小于 $G$ 的 $\ell$ 项，前 $\bar{\ell}$ 项逐分量不小于 $O'_{1:\bar{\ell}}$ 的 $\bar{\ell}$ 项，外加其余非负独立伯努利项。逐步应用第一步即得 $M_G \le_{\mathrm{lr}} M_{S_{\mathrm{top}}}$ 且 $M_{O'_{1:\bar{\ell}}} \le_{\mathrm{lr}} M_{S_{\mathrm{top}}}$。
若参数含 0 或 1，可先在开区间证明交叉乘积不等式，再取连续极限。分母尾概率为零时两个分子尾概率也为零，对应增量取零。若所有尾概率均为零，直接打平。以下除法只对正分母使用。

对满足 $0 \le \beta_1 \le \dots \le \beta_\ell \le 1$ 的门控，记 $\tilde{u}_j = P(M_G = j)(1 - \beta_j)$（$j \ge 1$）。因 $(1 - \beta_j)$ 关于 $j$ 非增，对 $1 \le i < j$ 且 $P(M_{S_{\mathrm{top}}} = j) > 0$，有 $\tilde{u}_j P(M_{S_{\mathrm{top}}} = i) \le \frac{1-\beta_j}{1-\beta_i} \tilde{u}_i P(M_{S_{\mathrm{top}}} = j) \le \tilde{u}_i P(M_{S_{\mathrm{top}}} = j)$（若 $1-\beta_i = 0$ 则 $1-\beta_j = 0$，两边均为 $0$）。对此交叉不等式对所有 $i = k$ 与 $j \ge k+1$ 求和，得
$$
P(M_{S_{\mathrm{top}}} = k)\sum_{j=k+1}^\ell \tilde{u}_j \le \tilde{u}_k P(M_{S_{\mathrm{top}}} \ge k+1) \implies \frac{\sum_{j=k+1}^\ell \tilde{u}_j}{P(M_{S_{\mathrm{top}}} \ge k+1)} \le \frac{\tilde{u}_k}{P(M_{S_{\mathrm{top}}} = k)} \implies \frac{\sum_{j=k+1}^\ell \tilde{u}_j}{P(M_{S_{\mathrm{top}}} \ge k+1)} \le \frac{\sum_{j=k}^\ell \tilde{u}_j}{P(M_{S_{\mathrm{top}}} \ge k)}.
$$
同理 $\frac{P(M_{O'_{1:\bar{\ell}}} \ge k)}{P(M_{S_{\mathrm{top}}} \ge k)}$ 关于 $k$ 非增。因 $P(X_{S1} \ge k) = \sum_{j=k}^\ell \tilde{u}_j + q_{\mathrm{close}} P(M_{O'_{1:\bar{\ell}}} \ge k)$，两个非增非负序列之和 $\Lambda(k) = \frac{P(X_{S1} \ge k)}{P(X_{S0} \ge k)}$ 关于 $k$ 单调不增！
*第三步（单次穿越与两端点判据）。* 记 $a_k = P(X_{S1} \ge k) - P(X_{S0} \ge k) = P(X_{S0} \ge k)[\Lambda(k) - 1]$。由 $\Lambda(k)$ 非增：
- 若 $\delta_1 = a_1 \le 0$，则 $\Lambda(1) \le 1$，故对所有 $k \ge 1$ 有 $\Lambda(k) \le \Lambda(1) \le 1 \implies a_k \le 0$，累加得对一切 $d \ge 1$ 有 $\delta_d = \sum_{k=1}^d a_k \le \delta_1 \le 0$，证毕第 2 条。
- 若 $\delta_1 = a_1 > 0$，由于 $a_k$ 从 $> 0$ 开始且一旦变负（$\Lambda(k) < 1$）就永远保持 $\le 0$，部分和 $\delta_d = \sum_{k=1}^d a_k$ 先单调不减（在 $a_k \ge 0$ 区间保持 $\ge \delta_1 > 0$），进入 $a_k < 0$ 区间后单调递减，故至多从正到负穿越 $0$ 一次。将此单次穿越性质代入 T40.1 的区间 $\mathcal{D}_{\mathrm{reach}} = \{d_{\min}, \dots, K\}$，最大值必在左端或单峰顶（但符号为正当且仅当 $\delta_{d_{\min}} > 0$！因若 $\delta_{d_{\min}} \le 0$，由前已证其右侧所有 $\delta_d \le 0$），最小值在全正或变负的比较中决定 $\min_{d\in\mathcal{D}_{\mathrm{reach}}} \delta_d$ 的符号恰与 $\delta_K$ 的非负性一致（若 $\delta_K \ge 0$，由单次穿越知对所有 $1 \le d \le K$ 必有 $\delta_d > 0$ 或 $\ge 0$，不可能在 $d < K$ 先变负再回正！）。这证明只需检查 $\delta_{d_{\min}}$ 与 $\delta_K$ 两个端点，且最优前沿策略是单阈值 $d \le d^*$。$\blacksquare$

### T41.2　同质候选族的精确选择率阈值链与平均节费双侧悖论

**定理，已证明。** 考虑同质独立无噪模型：所有候选概率均为 $p \in (0, 1)$，无噪 $S1$，单价 $c_0 = 1$，$c_g = r_0 \in \{1, 2, \dots, \ell - 1\}$（即组门控成本比 $\rho = r_0 / \ell < 1$），组外候选充足（$|O| \ge r_{\mathrm{free}} + \ell + r_0$）。在最后机会前沿 $b_{\mathrm{LC}} = \ell + r_0$ 上：

$$
G_d(p) = \bigl(1 + (1 - p)^\ell\bigr)\,\mathbb{E}\bigl[\min(d, \mathrm{Bin}(\ell, p))\bigr], \qquad
D_d(p) = \mathbb{E}\bigl[\min(d, \mathrm{Bin}(\ell + r_0, p))\bigr].
$$

1. **严格递减临界选择率链。** 对所有 $\ell \ge 2$ 及 $1 \le r_0 < \ell$：
   - 当 $d = 1$ 时，$\delta_1(p) = (1 - p)^{\ell + r_0} - (1 - p)^{2\ell} > 0$ **对一切 $p \in (0, 1)$ 恒成立** （临界点 $p^*_1 = 1$）；
   - 当 $d \ge \ell + r_0$ 时，$\delta_d(p) = \delta_\infty(p) = p\bigl(\ell(1 - p)^\ell - r_0\bigr)$，其在 $(0,1)$ 内的唯一根恰为 [T2](../proofs.md) 的期望省算交点 $p^*_{\ell + r_0} = p^*_\infty := 1 - (r_0 / \ell)^{1/\ell}$；
   - 对每个 $d \in \{2, \dots, \ell + r_0\}$，$\delta_d(p)$ 在 $p \to 0^+$ 时渐近于 $(2\ell - \ell - r_0)p > 0$，在 $p \to 1^-$ 时渐近于 $-\binom{\ell}{d-1}(1-p)^{\ell-d+1} < 0$（对 $d \le \ell$）或 $-(d-\ell) < 0$（对 $d > \ell$），且在 $\delta_d(p) = 0$ 的任意零点处严格有 $\delta_{d-1}(p)>0$，若 $d<\ell+r_0$ 还满足 $\delta_{d+1}(p)<0$（对 $2 \le \ell \le 10$ 的全部 $450$ 个多项式由 Sturm 计数核验在 $(0,1)$ 内只有一个不同实根，单根性由下文证明 $p^*_d$，见 [checks.md §2](checks.md)），形成严格单调阈值链：
     $$
     1 = p^*_1 > p^*_2 > p^*_3 > \dots > p^*_\ell > \dots > p^*_{\ell + r_0} = 1 - \left(\frac{r_0}{\ell}\right)^{1/\ell}.
     $$
     （例如 $\ell = 2, r_0 = 1$ 时，$\delta_2(p) = p(1 - p)(1 - 3p)$ 给出精确闭式根 $p^*_1 = 1 > p^*_2 = \frac{1}{3} > p^*_3 = 1 - \frac{\sqrt{2}}{2} \approx 0.292893$！）
   - **相图。** 当 $r_{\rm free}\ge1$ 时记 $a=p^*_{\min(K,\ell+r_0)}$、$b=p^*_{\min(d_{\min},\ell+r_0)}$，$d_{\min}=\max(1,K-r_{\rm free})$。若 $p<b$ 且 $p\le a$，立即和延迟并列且增值。若 $a<p<b$，严格延迟。若 $p\ge b$，纯直扫最优，其中 $p=a=b$ 时立即也打平，其余立即严格较差。若 $r_{\rm free}=0$，按 $p$ 小于、等于、大于 $a$ 分别为立即、并列、直扫（此时 $a$ 仍按上式定义）。

2. **平均节费与实际终局收益脱钩的双侧悖论（Dual Average-Cost Paradox）。**
   - **方向甲（平均严格省费且零噪声、最坏可付，但终局效用严格受损）** ：五候选基准例（组外 3 项 $p=1/2$，组内 2 项 $q=1/4$，$c_0=c_g=1, B=4$）中，$S1$ 完全准确、最坏费用 $3 \le 4$，期望总成本比 $\rho + q_{\mathrm{open}} = \frac{1}{2} + \frac{7}{16} = \frac{15}{16} < 1$ 严格省钱；但在 $K = 3$ 时开组回退挤占了高价值组外项，使 $\Delta_{\mathrm{allow}} = 0$、$\Delta_{\mathrm{now}} = -5/32 < 0$（强行使用 $S1$ 损失 $20/128$ 期望 $\mathrm{TP}$）。另一极端：若组外仅剩 $m = 1$ 项、$\ell = 3, c_0 = 1, c_g = 1/5, q_j = 1/10, B = 4$，另设 $K=4$、组外率 $1/2$ 且独立。$S1$ 组成本比为 $1/15+271/1000=1013/3000$，但因 $m + \ell = 4 \le B/c_0$，纯 $S0$ 已全扫全域，而 $S1$ 在开组时耗 $3.2$ 导致余额 $0.8 < 1$ 漏查组外唯一项，终局严格变差。
   - **方向乙（平均严重超支 $1.34\times$，但定额终局效用严格胜出）** ：取同质独立池 $p = 3/5, \ell = 2, c_0 = c_g = 1$。$S1$ 的期望成本比为 $\frac{1}{2} + \bigl(1 - (2/5)^2\bigr) = \frac{67}{50} = 1.34 > 1$（平均比逐项 $S0$ 贵 $34\%$，会被任何基于“期望成本比 $< 1$”的静态门限直接淘汰）。然而在 $B = 3, K = 1$ 时，$\Delta_{\mathrm{now}} = (2/5)^3 - (2/5)^4 = +\frac{24}{625} > 0$（**立即 $S1$ 严格最优** ）；在 $B = 4, K = 2$ 时，$\Delta_{\mathrm{allow}} = +\frac{72}{3125} > 0$ 且 $\Delta_{\mathrm{now}} = -\frac{48}{625} < 0$（**先查 1 项组外、命中后转用 $S1$ 的延迟策略严格胜过一切纯 $S0$ 计划** ）。根因是小名额只为**全败路径** 定价：开组的额外费用 $\ell c_0$ 恰好只在组内已经产出真阳、填满最后名额的成功世界上支付，而在真正需要继续找阳性的空组世界上 $S1$ 仅付 $c_g = 1 < 2$，多换出一次救命的组外检查。

**证明。** 将 T41.1 专化至同质二项分布：由精确似然比 $\frac{P(\mathrm{Bin}(\ell+r_0, p)=j)}{P(\mathrm{Bin}(\ell, p)=j)} = (1-p)^{r_0}\prod_{t=0}^{j-1}\bigl(1 + \frac{r_0}{\ell-t}\bigr)$ 对 $0 \le j \le \ell$ **严格递增** （且 $j > \ell$ 时分母为 $0$、分子严格为正），T41.1 证明中的求和引理给出严格不等式 $\Lambda(1) > \Lambda(2) > \dots > \Lambda(\ell) > \Lambda(\ell+1) = 0$。故对固定 $p \in (0,1)$，$a_k(p)$ 严格单次穿过 $0$，$\delta_d(p) = \sum_{k=1}^d a_k(p)$ 从 $\delta_1(p) > 0$ 出发单峰，峰顶可能并列。因此在满足 $\delta_d(p) = 0$（$2 \le d \le \ell + r_0$）的任何点 $p \in (0,1)$，序列必然处于严格下降段（$a_d(p) < 0$ 且 $a_{d+1}(p) < 0$，其中 $d = \ell + r_0$ 时仅需 $a_d(p) < 0$），从而 $\delta_{d-1}(p) = \delta_d(p) - a_d(p) > 0$ 且（当 $d < \ell+r_0$ 时）$\delta_{d+1}(p) = \delta_d(p) + a_{d+1}(p) < 0$。结合两端渐近展开：$p \to 0^+$ 时 $\mathbb{E}[\min(d, \mathrm{Bin}(n, p))] = np + O(p^2)$ 给出 $\delta_d(p) = (\ell - r_0)p + O(p^2) > 0$；$p \to 1^-$（令 $q = 1-p \to 0^+$）时，对 $2 \le d \le \ell$，$\mathbb{E}[\min(d, \mathrm{Bin}(\ell, 1-q))] = d - \binom{\ell}{d-1}q^{\ell-d+1} + O(q^{\ell-d+2})$，乘以 $1 + q^\ell$（注意到 $d \ge 2 \implies \ell - d + 1 \le \ell - 1 < \ell$）得 $G_d(1-q) = d - \binom{\ell}{d-1}q^{\ell-d+1} + O(q^{\ell-d+2})$，而 $D_d(1-q) = d - O(q^{\ell + r_0 - d + 1})$（$r_0 \ge 1$ 使指数严格更高），相减得 $\delta_d(1-q) = -\binom{\ell}{d-1}q^{\ell-d+1} + O(q^{\ell-d+2}) < 0$。这些性质只证明存在根和相邻名额的根不重合，还须排除同一 $d$ 有多根。

**补证任意组宽的唯一性。** 固定 $2\le d\le\ell+r_0$。令 $X,Y$ 独立，分别服从 $\mathrm{Bin}(\ell,p),\mathrm{Bin}(r_0,p)$，$f(t)=\min(d,t)$。写成

$$
\delta_d=(1-p)^\ell E f(X)-E[f(X+Y)-f(X)].
$$

用 $2\ell$ 个独立位表示两项，前半计 $X$，后半前 $r_0$ 位计 $Y$，其余位作填充。置 $x=p/(1-p)$。除以 $(1-p)^{2\ell}$ 后，$x^j$ 的系数为 $a_j-b_j$，其中 $a_j=\binom{\ell}{j}f(j)$ 表示后半全零，$b_j$ 为所有大小 $j$ 的成功位置集合上 $f(X+Y)-f(X)$ 之和。$a_1-b_1=\ell-r_0>0$。给任一集合增添一个后半空位不会降低该差。按以下权重计算所有添加方式。

若原集合有 $h$ 个后半位，则有 $\ell-h$ 种添加方式，每条边给权 $1/(h+1)$。每个超集入边权之和至多 1。因此对 $1\le j<\ell$，

$$
b_{j+1}\ge\sum_{|S|=j}\frac{\ell-h}{h+1}\,[f(X+Y)-f(X)]
\ge\frac{\ell-j}{j+1}\,b_j.
$$

当 $j\ge d$ 时右端倍率就是 $a_{j+1}/a_j$。当 $j<d$ 时直接计数得 $b_j=r_0\binom{2\ell-1}{j-1}$，$a_j=\ell\binom{\ell-1}{j-1}$，这两式一直有效到 $j=d$（限 $j\le\ell$），故 $b_j/a_j$ 在此段也非减。超过 $\ell$ 后系数非正，$j=\ell+1$ 时取前半一个成功、后半全成功，故该系数严格负。系数忽略零项后恰一次由正转负。除以最高正系数所在次幂，所得函数在 $x>0$ 上导数严格负，从正值降至负值，唯一根为单根。结合前述相邻符号即证任意组宽的严格阈值链。$\blacksquare$

### T41.3　组内正相关聚集（Join）对名额单次穿越的极性翻转

**反例与边界，已证明。** T41.1 的“小名额偏爱 $S1$、大名额偏爱 $S0$（$\delta_d$ 从正到负穿越）”使用了独立性与门控条件，单独的计数对数凹性不足以复用这段证明。在语义 Join 常见的**共享实体正例组内聚集** （见 [简报 §7](../theory-grounding-brief.md)）下，名额依赖方向可以**完全反转** ：

复用 T39.3 的四成员聚集组 $G$（以 $3/4$ 全空、以 $1/4$ 均匀出现 3 个阳性，单项边际 $3/16$）与 5 个独立组外项 $p' = 1/3$，在最后机会预算 $B = 5$（$c_0 = c_g = 1$）下精确求解全部自适应策略树（[checks.md §3](checks.md)）：
- **$K = 1$** ：$V_0 = \frac{211}{243} > Q_1 = \frac{207}{243}$，$\delta_1 = -\frac{4}{243} < 0$（**小名额严格放弃 $S1$** ：3 个聚集阳性在 $K=1$ 下被截断浪费为 1 个，开组率 $1/4 < 1/3$ 不敌多查一次组外项）；
- **$K = 2$** ：$V_0 = Q_1 = \frac{38}{27}$，$\delta_2 = 0$（**精确打平** ）；
- **$K = 3$** ：$Q_1 = \frac{47}{27} = \frac{1692}{972} > V_0 = \frac{1607}{972}$，$\delta_3 = +\frac{85}{972} > 0$（**大名额严格立即执行 $S1$** ：名额足以完整吸收组内聚集涌出的 3 个真阳，同时享受 $3/4$ 的高关组率）。
相应地，改用 T39.3 的六个组外项并把初始预算提高至 $B = 6$ 时，延迟约简的触发极性与独立 Filter 恰恰相反：**前序检查未命中（保留大剩余名额 $d = 3$）时才调用 $S1$，前序命中（剩余名额缩至 $d \le 2$）时反而放弃 $S1$** 。

---

## T42　有噪门控（误开与误关）、关组后重查契约与三项精确损失分解

### T42.1　关组后资格与重查契约（`C-Freeze` vs `C-Recheck`）的等价与分离

**已证明。** 设 $S1(G)$ 带噪，关组事件 $Z_G = 0$ 不赋予任何未直接检查成员返回资格，也不将其标记为已确认参考阴性。比较关组后禁止同档重查组内成员的 **`C-Freeze`** 与允许按条件后验付费 $c_0$ 重查组内成员的 **`C-Recheck`** ：

1. **等价充分条件。** 在独立组外池 $O$（同价 $c_0$，降序 $p_1 \ge \dots \ge p_m$，与 $(Z_G, \mathbf{Y}_G)$ 独立）下，记关组后剩余最多可查次数 $n_{\mathrm{cl}} = \lfloor (B - c_g)/c_0 \rfloor$。若 $m \ge n_{\mathrm{cl}}$，且对任意组内子集 $S \subsetneq G$、任意观察向量 $\mathbf{y}_S \in \{0,1\}^{|S|}$ 及任意未查成员 $g \in G \setminus S$，关组条件后验均不超过第 $n_{\mathrm{cl}}$ 个组外候选的先验：
   $$
   P(Y_g = 1 \mid Z_G = 0,\ \mathbf{Y}_S = \mathbf{y}_S) \le p_{n_{\mathrm{cl}}},
   $$
   （特别在无噪 $S1$ 下左端恒为 $0$；或在给定关组后成员仍独立且关组不抬高后验 $q_g^{\mathrm{close}} \le q_g \le p_{n_{\mathrm{cl}}}$ 时自动成立），则关组后任何重查组内成员的续策均被纯组外前缀 $O_{1:n_{\mathrm{cl}}}$ 支配，故 **`C-Freeze` 与 `C-Recheck` 给出完全相等的 $Q_1(s)$ 与 $V_+(s)$** 。
2. **难样本漏关下的严格分离反例。** 取 $c_0 = c_g = 1, B = 4, K = 1$，组外两项 $O = (1/2, 1/2)$，组内三项 $G = (g_1, g_2, g_3)$ 独立且先验为 $(1/2, 1/4, 1/4)$，其中 $g_1$ 为门控完全失明的难样本（门控 $Z_G = \mathbf{1}\{Y_{g_2} = 1 \lor Y_{g_3} = 1\}$，对应 [简报 §4.2](../theory-grounding-brief.md) 低分桶难样本错关机制）：
   - 纯 $S0$ 最优值：$V_0 = 1 - (1/2)^3(3/4) = \frac{116}{128}$；
   - **`C-Freeze` 下** ：关组（概率 $9/16$）永久封死 $g_1$（其关组后验仍高达 $1/2$，而组外仅剩 $2 < n_{\mathrm{cl}} = 3$ 项！），故 $Q_1^{\mathrm{freeze}} = \frac{7}{16} + \frac{9}{16}\bigl(1 - (1/2)^2\bigr) = \frac{110}{128} < V_0$，$V_+^{\mathrm{freeze}} = \frac{116}{128} = V_0$（**$\Delta_{\mathrm{allow}}^{\mathrm{freeze}} = 0$，$S1$ 完全无价值** ）；
   - **`C-Recheck` 下** ：先做 $S1$，若开组（$7/16$）核验全组必中，若关组（$9/16$）用剩余 $3$ 单位预算逐项查 $g_1, o_1, o_2$，得 $Q_1^{\mathrm{recheck}} = V_+^{\mathrm{recheck}} = \frac{7}{16} + \frac{9}{16}\bigl(1 - (1/2)^3\bigr) = \mathbf{\frac{119}{128} > \frac{116}{128}}$（**$\Delta_{\mathrm{allow}}^{\mathrm{recheck}} = \Delta_{\mathrm{now}}^{\mathrm{recheck}} = +\frac{3}{128} > 0$，结论翻转** ）！

**证明。** 仅对正概率条件历史作比较。关组后对可查次数 $n$ 归纳，上界取当前组外最高 $n$ 项的截断期望。若先查组外项，归纳后的上界是某个固定组外集合的值，至多为最优前缀值。若先查组内项，剩余组外不变，两个后继都由同一个最高 $n-1$ 项集合界定。把首项条件命中率增至第 $n$ 个组外概率只会提高该界，恰得最高 $n$ 项值。$n=0$ 时平凡。要由当前 $Q_1$ 相等推出 $V_+$ 相等，还要覆盖所有可能延迟判组的历史。此处已查 $t$ 个组外项后可查次数降至 $n_{\rm cl}-t$，原前缀至少还剩这么多项，且独立性保证组内条件不变，故同一条件自动保持。第 2 条见 [checks.md §3](checks.md)。

### T42.2　有噪门控前沿价值的三项精确分解与“惨胜开组（Pyrrhic Open）”定理

**已证明。** 在 `C-Freeze`、组外独立同价新项与 $(Z_G, \mathbf{Y}_G) \perp O'$ 下，设组内真实阳性数分布为 $P_j = P(M_G = j)$（$0 \le j \le \ell$），门控空组误开率为 $\alpha_0 = P(Z_G = 1 \mid M_G = 0)$，$j$ 阳组条件误关率为 $\beta_j = P(Z_G = 0 \mid M_G = j)$（$1 \le j \le \ell$）。在最后机会前沿 $b_{\mathrm{LC}} \in [c_g + \ell c_0, c_g + (\ell+1)c_0)$（开组组外余量为 $0$，关组组外余量可查 $\bar{\ell} = \min(|O'|, \ell)$ 项，记该组外块在剩余名额 $d$ 下的期望收获为 $\mu_{\mathrm{out}}(d) := \Phi_d(O', \bar{\ell})$）上，有噪门控判组值 $G_d^{\mathrm{noisy}}$ 与无噪理想门控值 $G_d^{\mathrm{ideal}} = \sum_{j=1}^\ell \min(d, j) P_j + P_0 \mu_{\mathrm{out}}(d)$ 满足**精确恒等式** ：

$$
G_d^{\mathrm{noisy}}
= G_d^{\mathrm{ideal}}
- \underbrace{P_0 \alpha_0\,\mu_{\mathrm{out}}(d)}_{\text{误开挤占损失 } L_{\mathrm{FO}}(d) \ge 0}
- \underbrace{\sum_{j=1}^\ell P_j \beta_j \bigl[\min(d, j) - \mu_{\mathrm{out}}(d)\bigr]}_{\text{净误关置换损失 } L_{\mathrm{FC}}(d)}.
$$

**证明。** 代入 $u_0 = P_0 \alpha_0$，$u_j = P_j(1 - \beta_j)$（$j \ge 1$）及 $q_{\mathrm{close}} = P_0(1 - \alpha_0) + \sum_{j=1}^\ell P_j \beta_j$：
$$
G_d^{\mathrm{noisy}} = \sum_{j=1}^\ell \min(d, j) P_j(1 - \beta_j) + \Bigl[P_0(1 - \alpha_0) + \sum_{j=1}^\ell P_j \beta_j\Bigr]\mu_{\mathrm{out}}(d),
$$
按 $P_0$ 与 $P_j \beta_j$ 重新合并同类项即得上式。$\blacksquare$

**推论 T42.3（惨胜开组现象：为什么零误关门控在硬预算下未必是理想门控）。**
观察 $L_{\mathrm{FC}}(d)$ 中第 $j$ 项的系数 $\min(d, j) - \mu_{\mathrm{out}}(d)$：
- **误开（$\alpha_0 > 0$）贡献非正，严格损失还需空组正质量与组外正价值** ：空组开组既不得分，又白耗 $\ell c_0$ 核验预算，挤掉价值 $\mu_{\mathrm{out}}(d)$ 的组外扫描。
- **误关（$\beta_j > 0$）的净效应则取决于组内阳性数 $j$ 与组外机会价值 $\mu_{\mathrm{out}}(d)$ 的差** ：当组外候选较丰富使得 $\mu_{\mathrm{out}}(d) > 1$（要求 $d \ge 2, \bar{\ell} \ge 2$）时，对**仅含单个阳性** 的稀疏组（$j = 1$）开组是一场**惨胜（Pyrrhic Open）** ——花掉 $\ell c_0$ 核验全组虽找回 $1$ 个真阳，却放弃了组外期望高达 $\mu_{\mathrm{out}}(d) > 1$ 的真阳！
- **严格反超无噪 OR 门控与纯 S0 的精确实例（[checks.md §3](checks.md)）** ：取 $\ell = 4, m = 5$（组外独立 $p' = 2/5$），$c_0 = 2, c_g = 1, B = 9 = c_g + \ell c_0, K = 4$。组 $G$ 以 $2/5$ 全空、以 $3/10$ 均匀含 $1$ 个阳性、以 $3/10$ 全为 $4$ 阳。此时关组可查 $4$ 个组外项，$\mu_{\mathrm{out}}(4) = 4 \times \frac{2}{5} = \frac{8}{5} = 1.6 > 1$。精确全树最优值为：
  - 纯 $S0$（含自适应探簇）：$V_0 = \frac{417}{200} = 2.085$；
  - **无噪理想存在性门控** （$\alpha_0 = \beta_1 = \beta_4 = 0$，见阳即开）：$Q_1^{\mathrm{ideal}} = \frac{107}{50} = 2.140$；
  - **选择性关单阳门控** （$\alpha_0 = 0, \beta_1 = 1, \beta_4 = 0$，主动关掉单阳组、仅对多阳簇开组）：**$Q_1^{\mathrm{sel}} = \frac{58}{25} = 2.320 > 2.140 > 2.085$** ！
  这是两种假设通道的存在性比较。若已付读出 $q_G$ 后契约允许自由选择开关，且预留可覆盖所选动作、组外仍独立，则比较 $E[\min(d,M_G)\mid q_G]$ 与 $\mu_{\rm out}(d)$，前者大则开，相等任选。只有条件收益随读出单调时才可写成单一分数门限。若冻结协议已经强制开组，不能事后按未知 $M_G$ 取消义务。

---

## T43　可见统计量、部分摘要紧上下界与三组不可识别反例

本节回答：**在派发前（或仅持有限目录/在线摘要时），最少需要哪些条件统计量才能无偏判定 $\Delta_{\mathrm{allow}}$ 与 $\Delta_{\mathrm{now}}$ 的符号？当缺少高阶组内谱信息时，最紧的严格保证区间是什么？**

### T43.1　计数谱的充分性与可恢复性

**已证明。** 在 `C-Freeze`、同价 $c_0$、路径费用可加且 $(Z_G, \mathbf{Y}_G) \perp O$、组外为相互独立、同价且先验已知的新项（此时 $V_{\mathrm{out}}(b', d') = \Phi_{d'}(O, \lfloor b'/c_0\rfloor)$）下：

1. **评估 $S1$ 分支（$Q_1$ 及所有前沿 $G_d$）的充分统计量** ：无需 $2^{\ell+1}$ 维完整联合分布 $P(Z_G, \mathbf{Y}_G)$；对**任意可行** 预算 $B$ 与**任意** 名额 $K$，$S1$ 的全部价值由 **$({\ell + 1})$ 维开组阳性计数谱**
   $$
   \mathbf{u}^{\mathrm{open}} = (u_0, u_1, \dots, u_\ell), \qquad u_j = P(Z_G = 1, M_G = j)
   $$
   唯一决定（其中 $q_{\mathrm{close}} = 1 - \sum_{j=0}^\ell u_j$）：
   $$
   Q_1(b, d)/A = q_{\mathrm{close}} V_{\mathrm{out}}(b - c_g, d) + u_0 V_{\mathrm{out}}(b - c_g - \ell c_0, d) + \sum_{j=1}^\ell u_j \Bigl[\min(d, j) + V_{\mathrm{out}}\bigl(b - c_g - \ell c_0, [d - j]_+\bigr)\Bigr].
   $$
   这由按开关与核验数分流直接得到，零质量分支整项省略。若要求支持所有组外环境与名额，该谱也能从价值表恢复。取 $b=c_g+\ell c_0$、无组外项，则 $Q_1(b,d)/A$ 的一阶差为 $\sum_{j\ge d}u_j$，还原全部 $u_{j\ge1}$。再加一个必阳组外项、取 $d=1$，价值增量给出 $q_{\rm close}$，从而得到 $u_0$。这说明通用查询需要保留等价信息，不宣称固定状态需要同样多的标量。
2. **两端的维度塌缩** ：
   - 当 **$K = 1$** （$d = 1$）时：对所有 $j \ge 1$ 有 $\min(1, j) = 1$ 且 $[1 - j]_+ = 0$，故 $\mathbf{u}^{\mathrm{open}}$ **精确塌缩为 $2$ 个标量** ：总开组率 $q_{\mathrm{open}} = P(Z_G = 1)$ 与真开组率 $U_{\mathrm{open}} := P(Z_G = 1, M_G \ge 1) = \sum_{j=1}^\ell u_j$（等价于误开质量 $u_0 = q_{\mathrm{open}} - U_{\mathrm{open}}$）。
   - 当**名额充裕无截断** （$K \ge \ell + \lfloor (B - c_g - \ell c_0)/c_0\rfloor$）时：开组分支永不触及名额上限，故 $\mathbf{u}^{\mathrm{open}}$ **同样精确塌缩为 $2$ 个标量** ：总开组率 $q_{\mathrm{open}}$ 与**开组确认真阳均值** $\mu_{\mathrm{open}} := \mathbb{E}[M_G \mathbf{1}\{Z_G = 1\}] = \sum_{j=1}^\ell j u_j$（注意在同质边际 $\pi$ 与成员级漏阳率 $r_1 = P(Z_G = 0 \mid Y_i = 1)$ 下，$\mu_{\mathrm{open}} = \ell \pi (1 - r_1)$ 是总体恒等式。V2 估计的 `skip1` 与带准入线的 `r1` 不可混用，见 [成本映射](costs.md)）。
3. **与 $V_0$ 联合比较的额外需求** ：若组外高优先级候选已足以耗尽直扫预算（$|O| \ge \lfloor B/c_0\rfloor$ 且组外前缀下限支配任意组内历史下未查项的条件命中率，见 T42.1 的归纳），$V_0$ 与 $G$ 完全无关，上述门控统计量即已充分；否则计算 $V_0$ 还需 $G$ 成员在纯 $S0$ 下的边际/子集截断分布（相关时须足以恢复自适应后验，组内独立时为 $\ell$ 个边际 $q_1, \dots, q_\ell$）。

### T43.2　仅有均值级结构摘要 $(q_{\mathrm{open}}, u_0, \mu_{\mathrm{open}})$ 时的 $O(1)$ 闭式紧上下界

**已证明。** 沿用 T43.1 的组外条件。设 $n_{\rm open}=\min(|O|,\lfloor(b-c_g-\ell c_0)/c_0\rfloor)\ge0$。$O(1)$ 指已给定组外价值查询表后的算术量，表本身需预计算。紧性仅相对于所列矩约束，若还固定了完整成员边际、门控规律等信息，两端可能不可达。当 $1 < d < \ell + n_{\mathrm{open}}$ 且系统仅识别出总开组率 $q_{\mathrm{open}}$、真开组质量 $U_{\mathrm{open}} = q_{\mathrm{open}} - u_0 \in (0, q_{\mathrm{open}}]$ 与开组确认真阳均值 $\mu_{\mathrm{open}} \in [U_{\mathrm{open}}, \ell U_{\mathrm{open}}]$（未观测完整谱 $u_1, \dots, u_\ell$）时：
记开组后组外续策随机收获为 $X_{\mathrm{open}}$（其分布仅由组外池与余额 $b_{\mathrm{open}} = b - c_g - \ell c_0$ 决定），对每个 $j \in \{1, \dots, \ell\}$ 定义
$$
f_d(j) := \min(d, j) + V_{\mathrm{out}}\bigl(b_{\mathrm{open}}, [d - j]_+\bigr) = \mathbb{E}\bigl[\min(d, j + X_{\mathrm{open}})\bigr].
$$
令平均每真开组阳性数 $m := \mu_{\mathrm{open}} / U_{\mathrm{open}} \in [1, \ell]$。则在所有与 $(q_{\mathrm{open}}, u_0, \mu_{\mathrm{open}})$ 相容的联合环境上，$Q_1(b, d)/A$ 的**精确可达最紧下界与最紧上界** 为：

$$
\begin{aligned}
\underline{Q}_1(b, d)/A &= q_{\mathrm{close}} V_{\mathrm{out}}(b - c_g, d) + u_0 V_{\mathrm{out}}(b_{\mathrm{open}}, d)
+ \frac{\ell U_{\mathrm{open}} - \mu_{\mathrm{open}}}{\ell - 1}\,f_d(1) + \frac{\mu_{\mathrm{open}} - U_{\mathrm{open}}}{\ell - 1}\,f_d(\ell), \\
\overline{Q}_1(b, d)/A &= q_{\mathrm{close}} V_{\mathrm{out}}(b - c_g, d) + u_0 V_{\mathrm{out}}(b_{\mathrm{open}}, d)
+ U_{\mathrm{open}}\Bigl[\bigl(\lfloor m \rfloor + 1 - m\bigr) f_d(\lfloor m \rfloor) + \bigl(m - \lfloor m \rfloor\bigr) f_d(\min(\ell, \lfloor m \rfloor + 1))\Bigr].
\end{aligned}
$$

特别在最后机会前沿（$n_{\mathrm{open}} = 0 \implies X_{\mathrm{open}} \equiv 0, f_d(j) = \min(d, j)$）且 $1 \le d \le \ell$ 时，两界化为极简纯代数闭式：

$$
\underline{T}_d = U_{\mathrm{open}} + \frac{d - 1}{\ell - 1}(\mu_{\mathrm{open}} - U_{\mathrm{open}}), \qquad
\overline{T}_d = \min(d\,U_{\mathrm{open}},\ \mu_{\mathrm{open}}).
$$

**证明。** 对任意非负整数随机变量 $X_{\mathrm{open}}$，一阶差分 $f_d(j+1) - f_d(j) = \mathbb{E}[\min(d, j+1+X_{\mathrm{open}}) - \min(d, j+X_{\mathrm{open}})] = P(X_{\mathrm{open}} \le d - 1 - j)$ 关于 $j \in \{1, \dots, \ell - 1\}$ 单调不增，故离散序列 $f_d(1), \dots, f_d(\ell)$ 是**凹序列** 。
1. **上界及其紧性** ：连接相邻整数格点 $(j, f_d(j))$ 的分片线性插值函数 $F_{\mathrm{pwl}}(x)$ 在 $[1, \ell]$ 上斜率不增，因而是全局凹函数。对任意满足 $u_j \ge 0, \sum_{j=1}^\ell u_j = U_{\mathrm{open}}, \sum_{j=1}^\ell j u_j = m U_{\mathrm{open}}$ 的分布，由 Jensen 不等式有 $\sum_{j=1}^\ell u_j f_d(j) = U_{\mathrm{open}} \sum_{j=1}^\ell \frac{u_j}{U_{\mathrm{open}}} F_{\mathrm{pwl}}(j) \le U_{\mathrm{open}} F_{\mathrm{pwl}}(m)$，恰为 $\overline{Q}_1$ 的末项；令质量集中于相邻两点 $u_{\lfloor m\rfloor} = (\lfloor m\rfloor + 1 - m)U_{\mathrm{open}}$ 与 $u_{\lfloor m\rfloor + 1} = (m - \lfloor m\rfloor)U_{\mathrm{open}}$（当 $m = \ell$ 时全放于 $u_\ell = U_{\mathrm{open}}$），即严格取等！
2. **下界及其紧性** ：由凹性，对一切 $j \in \{1, \dots, \ell\}$，点 $(j, f_d(j))$ 均位于连接两端点 $(1, f_d(1))$ 与 $(\ell, f_d(\ell))$ 的割线之上：$f_d(j) \ge f_d(1) + \frac{f_d(\ell) - f_d(1)}{\ell - 1}(j - 1)$。对 $u_j$ 求和即得下界；令质量集中于两端点 $u_1 = \frac{\ell U_{\mathrm{open}} - \mu_{\mathrm{open}}}{\ell - 1} \ge 0$ 与 $u_\ell = \frac{\mu_{\mathrm{open}} - U_{\mathrm{open}}}{\ell - 1} \ge 0$，满足全部矩约束且严格取等！当 $X_{\mathrm{open}} \equiv 0$ 时，$F_{\mathrm{pwl}}(m)$ 在 $m \le d$ 段为 $m$、在 $m \ge d$ 段为 $d$，故 $U_{\mathrm{open}} F_{\mathrm{pwl}}(m) = \min(d U_{\mathrm{open}}, \mu_{\mathrm{open}})$，$f_d(1) = 1, f_d(\ell) = d$ 给出 $\underline{T}_d$。$\blacksquare$

**直接行动判据。** 在没有后续判组机会的窗口，若 $\underline Q_1>\overline V_0$ 则严格选 S1，若 $\overline Q_1\le\underline V_0$ 则纯 S0 最优。若要向前推广放弃结论，须能按 T39.2 逐次前移至所有可能的最后窗口（包括任意组外前缀或已证明支配的代表前缀），并在每处排除增值。组外耗尽时纯 S0 可覆盖剩余组。区间交叠只说明该比较未决，因为 $V_0,Q_1$ 可能随环境共同变化。证明不可识别需要两个同时满足可见约束且动作相反的环境。

### T43.3　三组不可识别反例



以下三对环境 $(\mathcal{E}_A, \mathcal{E}_B)$ 均经 [checks.md §4](checks.md) 独立世界枚举验证，在各自声明的全部可见输入上**逐项完全相等** ，但最优首步严格相反：

1. **反例对 I（全体边际概率、组内两两独立相关性、价格与无噪门控均相同，缺组内高阶空组率/阳性重数）** ：
   - 取 $m = 3$ 个独立组外项 $p' = 3/5$，$\ell = 3$ 个组内项，单价 $c_0 = 2, c_g = 1$，硬预算 $B = 7 = c_g + 3c_0$，名额 $K = 2$，无噪 $S1$。
   - **环境 $\mathcal{E}_A$** ：$\mathbf{Y}_G$ 均匀取自 $\{(0,0,0), (0,1,1), (1,0,1), (1,1,0)\}$（各 $1/4$）；**环境 $\mathcal{E}_B$** ：$\mathbf{Y}_G$ 均匀取自 $\{(1,1,1), (1,0,0), (0,1,0), (0,0,1)\}$（各 $1/4$）。
   - **共同可见量** ：两环境中组内每项边际均为 $1/2$，**任意两项 $(Y_{g_i}, Y_{g_j})$ 均精确独立** （协方差全为 $0$）！
   - **相反最优动作** ：$\mathcal{E}_A$ 中 $P_0 = 1/4$ 且开组必得 $2$ 阳，$Q_1 = \frac{237}{125} = 1.896 > V_0 = \frac{33}{20} = 1.65$（**立即 $S1$ 严格最优** ）；$\mathcal{E}_B$ 中 $P_0 = 0$ 且 $3/4$ 概率开组仅得 $1$ 阳，$Q_1 = \frac{5}{4} = 1.25 < V_0 = \frac{198}{125} = 1.584$（**放弃 $S1$ 严格最优** ）。*缺失观测*：组级整组空组率 $P_0$ 与多阳率 $P_{\ge 2}$（按成员单抽样或两两协方差均不可识别，必须按冻结组联合抽样）。

2. **反例对 II（纯 S1 运行的自截断盲区：开组率 $q_{\mathrm{open}}$ 与全部开组内阳性分布 $(u_0, \dots, u_\ell)$ 完全相同，缺关组配对抽查或无偏 S0 锚点）** ：
   - 取 $m = 3$ 个组外项 $p' = 1/3$，$\ell = 2$，$c_0 = c_g = 1, B = 3, K = 1$。
   - 两环境中 $S1$ 均以 $1/2$ 概率开组且开组时均匀出现 $(1,0)$ 或 $(0,1)$（即 $q_{\mathrm{close}} = 1/2, u_0 = 0, u_1 = 1/2, u_2 = 0$ **完全一致** ，$Q_1 = \frac{7}{9}$ 完全相同）。
   - **环境 $\mathcal{E}_A$** ：被关掉的 $1/2$ 组确实全空 $(0,0)$，组内真实边际 $1/4 < 1/3$，故 $V_0 = \frac{19}{27} < \frac{21}{27} = Q_1$（**立即 $S1$ 最优** ）；
   - **环境 $\mathcal{E}_B$** ：被关掉的 $1/2$ 组全为门控漏掉的难样本双阳 $(1,1)$，组内真实边际高达 $3/4$，纯 $S0$ 先查组内两项即百发百中 $V_0 = 1 > \frac{7}{9} = Q_1$（**放弃 $S1$ 最优** ）。*缺失观测*：关组条件下的隐藏阳性质量 $v_j = P(Z_G = 0, M_G = j)$（单靠执行 $S1$ 并核验开组永远产生完全相同的观测分布，必须有覆盖该分区的无偏 $S0$ 抽样或关组配对 $S0$ 探针）。

3. **反例对 III（以下五项总体摘要 $(\pi, q_{\mathrm{open}}, u_0, P(M_G\ge 1\mid Z_G=0), r_1)$ 完全相同，缺开组内阳性重数谱 $(u_1, \dots, u_\ell)$）** ：
   - 取 $m = 6$ 个独立组外项 $p' = 1/3$，$\ell = 4$，$c_0 = c_g = 1, B = 5, K = 2$，**门控完全无噪** （故 $u_0 = 0$，关组风险 $0$，成员级漏阳率 $r_1 = 0$）。两环境中 $G$ 均以 $5/8$ 全空（$q_{\mathrm{open}} = U_{\mathrm{open}} = 3/8$），每个成员边际均为 $\pi = 3/16$，开组确认真阳均值均为 $\mu_{\mathrm{open}} = 3/4$，$V_0$ 均为 $\frac{38}{27} = \frac{456}{324}$：
   - **环境 $\mathcal{E}_A$（双阳均匀型，$u_2 = 3/8$，其余 $u_j = 0$）** ：精确达到 T43.2 上界 $Q_1 = \overline{Q}_1 = \frac{122}{81} = \frac{488}{324} > \frac{456}{324} = V_0$（**$\Delta_{\mathrm{now}} = +\frac{8}{81} > 0$，立即 $S1$ 严格最优** ）；
   - **环境 $\mathcal{E}_B$（单阳与四阳混合型，$u_1 = 1/4, u_4 = 1/8$）** ：精确达到 T43.2 下界 $Q_1 = \underline{Q}_1 = \frac{407}{324} < \frac{456}{324} = V_0$（**$\Delta_{\mathrm{now}} = -\frac{49}{324} < 0, \Delta_{\mathrm{allow}} = 0$，放弃 $S1$ 严格最优** ）。*缺失观测*：开组事件上的截断阳性期望 $\mathbb{E}[\min(d, M_G)\mathbf{1}\{Z_G = 1\}]$（同协议完整日志可累计，外推须另证）。两环境的单阳组比例不同，V2 的 `n_groups` 等字段可能区分它们，不能称为全部实现输入等价。另见 [相同分层的补充反例](audit.md)。

---

## T44　长度—批量硬件成本曲面、口径翻转与分波耦合定理

本节将上述固定单价模型推广到 [简报 §6](../theory-grounding-brief.md) 与 [Main3 §3.0](../../../docs/experiments/main3/external-gold/3.0-cost-surface.md) 实测标定的双向注意力硬件成本曲面（无跨请求前缀缓存 `cached_tokens = 0`）：对档位 $t$、输入长度 $L$（记 $L_k = L / 1000$）与同档子批宽 $W$，单次请求成本为

$$
\hat{c}(t, L, W) = a_0(t, W) + a_1(t, W)\,L_k + a_2(t, W)\,L_k^2, \qquad a_0, a_1, a_2 \ge 0.
$$

### T44.1　跨成员交叉注意力恒等式与 Token 比—卡秒比排序反转

**已证明。** 设组 $G$ 含公共共享前缀（指令及 Join 共享侧）长度 $L_s$ 与 $\ell$ 个成员各自独有长度 $L_{m,1}, \dots, L_{m,\ell}$，逐项 $S0$ 输入长度为 $L_j = L_s + L_{m,j}$，判组 $S1$ 输入长度为 $L_G = L_s + \sum_{j=1}^\ell L_{m,j} + L_{\mathrm{tpl}}$（$L_{\mathrm{tpl}} \ge 0$ 为组包装附加开销，先取 $L_{\mathrm{tpl}} = 0$ 考察纯拼接下界）。在相同子批宽 $W_g = W_0 = W$ 下，同成员逐项总成本 $C_0(G; W) = \sum_{j=1}^\ell \hat{c}(t, L_j, W)$ 与纯判组成本 $C_g(G; W) = \hat{c}(t, L_G, W)$ 之差恒等于：

$$
C_g(G; W) - C_0(G; W)
= \underbrace{2\,a_2(t, W)\sum_{1 \le i < j \le \ell} L_{m,i,k}\,L_{m,j,k}}_{\text{新增 }\binom{\ell}{2}\text{ 对跨成员双向注意力开销}}
-\ \underbrace{(\ell - 1)\,\hat{c}(t, L_s, W)}_{\text{摊销省下的 }\ell - 1\text{ 份共享前缀独立全成本}}
\quad \bigl(+\ \Delta_{\mathrm{tpl}}(L_{\mathrm{tpl}})\bigr).
$$

**证明。** 直接展开二次项平方差：
$$
\Bigl(L_{s,k} + \sum_{j=1}^\ell L_{m,j,k}\Bigr)^2 - \sum_{j=1}^\ell \bigl(L_{s,k} + L_{m,j,k}\bigr)^2
= -(\ell - 1)L_{s,k}^2 + 2\sum_{1 \le i < j \le \ell} L_{m,i,k} L_{m,j,k},
$$
其中交叉项 $2 L_{s,k}\sum_{j=1}^\ell L_{m,j,k}$ 与对角平方项 $\sum_{j=1}^\ell L_{m,j,k}^2$ **恒等完全相消** ！再与常数项 $(1 - \ell)a_0(t, W)$ 和一次项 $-(\ell - 1)a_1(t, W)L_{s,k}$ 合并，恰得 $-(\ell - 1)[a_0 + a_1 L_{s,k} + a_2 L_{s,k}^2] = -(\ell - 1)\hat{c}(t, L_s, W)$。若 $L_{\mathrm{tpl}} > 0$，另加正增量 $\Delta_{\mathrm{tpl}} = a_1 L_{\mathrm{tpl},k} + a_2(2 L_{G,0,k} L_{\mathrm{tpl},k} + L_{\mathrm{tpl},k}^2) \ge 0$。$\blacksquare$

**两条直接物理推论：**
1. **Token 比与 GPU 卡秒比的严格反向排序判据。** 只要 $L_s > L_{\mathrm{tpl}}/(\ell - 1)$，判组总 Token 比 $\rho_{\mathrm{tok}} = L_G / \sum_{j=1}^\ell L_j < 1$ **恒显示“省 Token”** ；然而只要成员侧满足（等长成员 $L_{m,j} \equiv L_m$、$L_{\mathrm{tpl}} = 0$ 时为充要条件）：
   $$
   \ell\,a_2(t, W)\,L_{m,k}^2 \ge \hat{c}(t, L_s, W),
   $$
   此时代价比 $\rho_{\rm gpu}\ge1$。若费用可加、替换不影响其他请求批价、组外与组联合读出独立、允许按相同资格和期限完成直接检查，则能在原判组处改查整个组。开组时仍能覆盖原来查过的项，关组时也能覆盖原组外最优前缀，得到弱支配 $\Delta_{\rm allow}=0,\Delta_{\rm now}\le0$。全扫都可付且门控无误时可打平。若门控额外透露组外信息或批价会变，此剪枝不成立。

代入 A800 `4B` $W=32$ 标定系数（$a_0=3.37, a_1=38.21, a_2=1.925$）与长邮件 Filter 参数（$L_s = 120, L_m = 1850, \ell = 8$），Token 比为 $0.9467 < 1$，而 $\ell a_2 L_{m,k}^2 = 8 \times 1.925 \times 1.85^2 = 52.71\text{ ms} \gg \hat{c}(L_s, 32) = 7.98\text{ ms}$，卡秒比高达 $1.4544 > 1$。
2. **批宽异质性引起的成本口径翻转公式。** 当判组请求子批宽 $W_g$、开组回退子批宽 $W_{\mathrm{fb}}$ 与基准满批 $S0$ 批宽 $W_0$ 不同时（如稀疏尾批或结构子批分裂使 $W_g, W_{\mathrm{fb}} < W_0 = 32$），含回退期望卡秒比等于
   $$
   r_{\mathrm{inc}}(W_g, W_{\mathrm{fb}} \mid W_0)
   = \frac{C_g(G; W_g) + q_{\mathrm{open}}\,C_0(G; W_{\mathrm{fb}})}{C_0(G; W_0)}
   = \rho_{\mathrm{gpu}}(W_0) + q_{\mathrm{open}}
   + \frac{\bigl[\hat{c}(L_G, W_g) - \hat{c}(L_G, W_0)\bigr] + q_{\mathrm{open}}\sum_{j=1}^\ell\bigl[\hat{c}(L_j, W_{\mathrm{fb}}) - \hat{c}(L_j, W_0)\bigr]}{C_0(G; W_0)}.
   $$
   由于 $W = 32 \to 1$ 使 $a_0$ 跳增 $6\text{–}12\times$（如 4B 从 $3.37\text{ ms}$ 增至 $39.23\text{ ms}$），对于稳态费率下仅微弱省算（$\rho_{\mathrm{gpu}}(32) + q_{\mathrm{open}} \in (0.89, 0.96)$）的临界稀疏桶，最后一项正批分裂溢价可直接将含回退成本比推过 $1.00$，改变全覆盖成本排序（对应 [Main2 §2.2](../../../docs/experiments/main2/external-gold/2.2-groups.md) Enron Entity 4B 从稳态比 $0.946$ 到采集分摊比 $1.061$ 的翻转；详见 [costs.md §3](costs.md)）。

### T44.2　批量依赖成本下前移择时的保留边界与最坏预留不变量

**硬可行与保守预留。** 对一个固定履约方案取所有可达分支上总支出的最大值 $C^*$，其中包含强制核验、必要尾批及失败处置。该方案逐路径可付当且仅当 $B\ge C^*$。允许调整履约方案时，应先在可见历史策略上最小化这个最大值（T20）。各项有效上界之和 $\bar C\ge C^*$ 只给出充分条件。若最坏可达费用为 5、上界为 7、余额为 6，则按上界保留会拒绝可行方案。未预锁全费也不自动推出违约，须存在实际不足的必要分支。对动态批价要取可达批形状的联合最大值，不能默认最小批宽必最贵。预测曲面本身不提供真实上界。

**固定拆波附加费的特例。** 取满足 T39.1 的可加参照问题，记 $Q(B)$ 为立即判组值，$P(B)$ 为固定先查 $o^*$ 的最优值，$\Delta_{\rm opt}(B)=P(B)-Q(B)$。若唯一改变是前移路线在每条路径都额外扣同一确定量 $e$，其余可见反馈、后续可行动作与价格完全相同，且 $B-e$ 仍满足交换条件，则

$$
P(B-e)-Q(B)=\Delta_{\rm opt}(B-e)-[Q(B)-Q(B-e)].
$$

这是加减 $Q(B-e)$ 的恒等式。括号项非负，若立即路线有一条最优树在扣费后仍可执行，括号即为零。只看某个尾批中的请求数无法保证整棵树不变。

**动态批价。** 若每条前移策略与参照策略有相同反馈和效用，逐路径总附加费位于 $[e_-,e_+]$，且两个方向的模拟都保持中途可付与预留（含停机、波次数），则真实前移值夹在 $P(B-e_+)$ 与 $P(B-e_-)$ 之间。下界由模拟较小余额策略得到，上界由反向模拟得到。与同口径立即值的上下界比较才能判定。改变波内可见信息、批形状或回退时点时，若无上述模拟，只能用实际整波转移重新比较。曲面示例见 [checks.md §4](checks.md)，没有实机硬保证。

---

## 7. 应用边界

[派发判据](summary.md) 汇总上述各命题的组合条件。新增资格、关联后验、关组重查与动态批价会改变续策，不能把单组参考模型的动作排序直接套入 V2。
