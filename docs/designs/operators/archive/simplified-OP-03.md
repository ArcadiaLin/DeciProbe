# OP-03 概率群组测试

> 可读稿，对照 [03-probabilistic-group-testing-choice.md](03-probabilistic-group-testing-choice.md)。两个变体都是算子候选：`OP-03a` `CW-k`，`OP-03b` `BinSplit-k`。

## 核心思路

稀疏过滤里，绝大多数记录并不符合谓词。逐条问的时候，同一套指令和判定会重复 `k` 次。`OP-03` 把 `k` 条候选放进同一次请求，先问整块的匹配形态。能确定整块都没有符合的，`k` 条一起判不符合，这一块到此结束。不能确定时，只把没把握的部分交给逐条的 `B0`。

两种问法：

- `CW-k` 问得更细：这一块是一条都没有、恰好是哪一条、还是至少两条。高置信时可以直接指出那一条，其余判不符合。
- `BinSplit-k` 只问左右两半各有没有符合的。空的半区跳过，有符合的半区再逐条问。它不在组内点名是哪一条。

稀疏时，收益通常主要来自一次群组判断后，不再为真零块逐条做判定；`CW-k` 还能直接提交唯一见证。群组请求本身仍然读取全部候选正文。经常整块退回 `B0` 时，这次群组请求变成额外开销。

候选按 `doc_id` 升序切块，不按真值组块。两种变体放在一起比较时，`k` 取偶数；上一轮常用 `4` 和 `8`，在阳性基率大约 `2%` 及以下的任务上测试过 `k = 8`。这些是历史候选设置，不是由基率单独决定的通用阈值。Filter 的一块是 `k` 条记录。Join 的一块是 `1` 条锚点加上 `k` 条右表候选。

同一次判定有两种承载：

- **Decision Model** 有 `choice` 原语，一次返回有限个选项上的概率。逐条回退用 `noul`。
- **Causal LLM** 在这里用单步标签读出来承载 `choice`：system prompt 规定合法标签，user 的 `[O]` 定义事件，从下一个 token 的概率读分布。

---

## 收益从哪里来

下面先解释结构上的收益，再给回本条件。这里的公式是带前提的推导，不是新增实测结果。

### 一次群组判定替代了什么

逐条输出 `k` 个布尔值，一共有 $2^k$ 种可能的匹配组合。`CW-k` 把全无、恰好是哪一条这 $k+1$ 种情况分别保留，其余组合统称 `multi`，留给回退处理。稀疏时，真值大多集中在前面这些可直接提交的情况，一次 `choice` 就能确定多条最终结果。`BinSplit-k` 只保留左右半区有没有匹配；信息更粗，阳性半区仍需逐条定位。

两者节省的工作有三部分：

- **公共输入重复**：规则、谓词，以及 Join 的锚点，合在一次输入中提供。Join 的长锚点可能带来较大摊销，Filter 则没有这部分锚点收益。
- **逐项读出与请求开销**：可以直接提交的候选不再分别读一次答案。但模型仍需处理整组正文，并没有省掉这些候选的首次 prefill。
- **后续逐项判定**：零块不展开，`CW-k` 的唯一见证也不展开；`BinSplit-k` 只展开阳性半区。

只数输入 token、暂不考虑缓存时，令 $H$ 为公共规则、谓词与锚点长度，$L_i$ 为候选正文长度，$q$ 为单项判定额外开销，$g(k)$ 为群组判定额外开销。首次请求的输入量近似为：

$$
T_0(k) \approx k(H+q)+\sum_{i=1}^{k}L_i,
\qquad
T_g(k) \approx H+g(k)+\sum_{i=1}^{k}L_i.
$$

差额是 $(k-1)H+kq-g(k)$。候选正文的总量没有减少，群组选项还可能使 $g(k)$ 变大。

**这个 token 差额不能直接当作 GPU 时间收益。** 因果模型的逐项 `B0` 若已命中公共前缀 KV，公共部分不必每次重算；群组长输入又可能增加跨候选注意力计算。已有 `Shared-kB` 也会摊销公共输入。因此，要分别对照逐项 `B0` 和可用的共享输入基线，才能知道 OP-03 还额外省了多少。接口计费上的共享输入，也不等同于已知供应商内部的计算次数。

### 稀疏性为什么有利

令 $M$ 是组内真实匹配数，$\pi$ 是单条候选的真实匹配率。先作一个理想化假设：组内各项独立同分布，群组判定正确，并且真零、真单匹配都能直接提交。此时 `CW-k` 只在至少两条匹配时回退：

$$
\Pr(M=0)=(1-\pi)^k,\qquad
\Pr(M=1)=k\pi(1-\pi)^{k-1},
$$

$$
r_{\mathrm{ideal}}=\Pr(M\ge2)
=1-(1-\pi)^k-k\pi(1-\pi)^{k-1}.
$$

`BinSplit-k` 则要展开所有含匹配的半区。在同样的理想条件下，平均展开候选比例为：

$$
e_{\mathrm{ideal}}=1-(1-\pi)^{k/2}.
$$

例如 $\pi=1\%$、$k=8$，理想 `CW-8` 整块回退率约为 **0.27%**；理想 `BinSplit-8` 平均展开约 **3.94%** 的候选。这说明稀疏性可以减少后续工作，**不表示首次群组请求只需处理这么少的正文**，也不表示 `CW-8` 在实际模型上必然更好：它的选项更多，判断任务也更细。

实际回退还包括低置信、无效标签等原因。按 `doc_id` 分块也可能让阳性集中在少数块；Join 的不同锚点可能有不同匹配率。因此，实际应估计每类块的 $\Pr(M=0)$、$\Pr(M=1)$、回退率与展开比例，不能只由全局 $\pi$ 推算。

### 什么情况下回本

令 $C_0(k)$ 为逐项处理整组的成本，$C_g^{\mathrm{CW}}(k)$、$C_g^{\mathrm{BS}}(k)$ 为两个群组请求自身的成本。$C$ 必须使用同一种口径，例如 GPU 卡秒或 API 费用；并行端到端延迟另行建模。

对于 `CW-k`，后续成本只在回退时发生，因而有：

$$
\mathbb E[C_{\mathrm{CW}}]
=\mathbb E[C_g^{\mathrm{CW}}]+r\,\mathbb E[C_{\mathrm{fb}}\mid\mathrm{FB}].
$$

若比较的是长度相近的块，回退处理整组的费用近似等于 $C_0(k)$，并且逐项费用近似相同、可加，则两个变体可以简写为：

$$
\mathbb E[C_{\mathrm{CW}}]\approx C_g^{\mathrm{CW}}(k)+rC_0(k),
\qquad
\mathbb E[C_{\mathrm{BS}}]\approx C_g^{\mathrm{BS}}(k)+eC_0(k).
$$

这里 $r$ 是实际整块回退率；$e$ 是实际交给 `B0` 的候选比例，包含标签无效导致的整块回退。对应的回本条件是：

$$
\frac{C_g^{\mathrm{CW}}(k)}{C_0(k)}+r<1,
\qquad
\frac{C_g^{\mathrm{BS}}(k)}{C_0(k)}+e<1.
$$

例如群组请求本身已花掉逐项成本的 `80%`，就只剩下 `20%` 的后续工作空间。稀疏降低的是后面的 $r$ 或 $e$；公共输入摊销、读出方式与模型实现决定前面的群组成本。两部分一起决定收益。若候选长短差异大、回退块更难，或回退时缓存状态改变，就应使用条件成本，而不是简单乘以候选比例。

### 节省还要和效用一起看

群组测试首先提供的是减少资源消耗的机会，不保证准确率或效用提高。这里沿用项目的最终结果效用：

$$
U=R_{\mathrm{TP}}\mathrm{TP}-L_{\mathrm{FP}}\mathrm{FP}-L_{\mathrm{FN}}\mathrm{FN}.
$$

若观察到群组响应 $o$ 后决定整块判负，相对于正确分类的期望效用遗憾为：

$$
\mathcal R_{\mathrm{zero}}(o)
=(R_{\mathrm{TP}}+L_{\mathrm{FN}})\,\mathbb E[M\mid o].
$$

漏掉一条阳性既产生 FN 损失，也失去 TP 收益。若只计算错误损失，则对应项是 $L_{\mathrm{FN}}\mathbb E[M\mid o]$，两种口径要分开。唯一见证提交还可能误报被选中的候选、漏掉其余阳性；未展开的半区也可能造成漏检。

因此，提交还是展开，要比较展开相对于当前提交能增加多少期望效用、需要再付多少成本；`B0` 也有误差，不能把展开视为获得真值。采用净效用口径时，相对基线的收益条件为：

$$
\underbrace{\mathbb E[U_{\mathrm{OP03}}]-\mathbb E[U_0]}_{\Delta U}
-\lambda\underbrace{\bigl(\mathbb E[C_{\mathrm{OP03}}]-\mathbb E[C_0]\bigr)}_{\Delta C}>0.
$$

$\lambda$ 把资源成本换算到效用单位；采用预算约束时，则在预算内比较最终期望效用。组大小、提交阈值、分组和回退策略是可选择的变量；组内匹配分布、条件误差、回退率与各阶段实际成本是需要估计的量。这些量确定后，就能推导优势区域，再通过实验检验边界与收益大小。

---

## OP-03a `CW-k`

`k` 条合成一次 `k+2` 选一：全无、恰好是 `Candidate i`（`i` 从 `1` 到 `k`）、至少两条。

### 请求在做什么

```text
CW-k                               每块一次

input:
  [P]  谓词                         怎样算「符合」
  [B]  这 k 条是什么记录
  [D]  Candidate 1 … Candidate k   doc_id 升序
       Anchor                      仅 Join：放在候选前面的那条锚点

k+2 个选项:
  zero      1..k 都不符合
  only_1    只有 Candidate 1 符合
  …
  only_k    只有 Candidate k 符合
  multi     至少两条符合
```

Decision Model 里这几项叫 `opt_00`、`opt_01..opt_0k`、`opt_99`。Causal LLM 里叫 `0`、`A..`（第 `i` 条对第 `i` 个字母）、`Z`。`k = 8` 时字母是 `A..H`，一共 `10` 个标签。

### Decision Model

`questions` 里用 `type: "choice"`。原规范指令里多匹配写成 `opt_multi`，`criteria` 的键是 `opt_99`。下面两处都用 `opt_99`。`opt_02` 到最后一条的写法与 `opt_01` 相同，各有一项。

Filter：

```json
{
  "input": "[P] Predicate P(Candidate): <predicate_text>\n[B] Candidates 1..k := distinct records (<cols>). Evaluate each Candidate i independently.\n[D]\nCandidate 1:\n<fields(r1)>\n...\nCandidate k:\n<fields(rk)>",
  "questions": {
    "group_cw": {
      "type": "choice",
      "instructions": "[R] Count how many of Candidates 1..k satisfy P(Candidate i) and identify the unique match if exactly one holds.\n[E] Inspect EVERY Candidate 1..k carefully using only [D]. Do not overlook brief mentions in middle candidates.\n[U] Choose opt_00 ONLY if NONE of Candidates 1..k satisfies P. If 2 or more candidates satisfy P, choose opt_99.",
      "criteria": {
        "opt_00": "0 matches: NONE of Candidates 1..k satisfies P.",
        "opt_01": "Exactly 1 match: ONLY Candidate 1 satisfies P (all others are FALSE).",
        "opt_0k": "Exactly 1 match: ONLY Candidate k satisfies P (all others are FALSE).",
        "opt_99": "2 or more matches: AT LEAST TWO candidates among 1..k satisfy P."
      }
    }
  }
}
```

Join 的 `choice` 项数不变，谓词改成 `P(Anchor, Candidate i)`。`input` 换成：

```text
[P] Predicate P(Anchor, Candidate): <predicate_text>
[B] Anchor := Left record (<l_cols>); Candidates 1..k := distinct Right records (<r_cols>). Evaluate each Candidate i independently against Anchor.
[D]
Anchor:
<fields(anchor)>

Candidate 1:
<fields(s1)>
...
Candidate k:
<fields(sk)>
```

### Causal LLM

`SYSTEM` 放 `[R][E][U][G]`，`USER` 放 `[P][B][D][O]`，`ASSISTANT` 预填 `<answer>\n`。单步 `max_tokens=1`，`logprobs` 读出合法标签的概率。下面按 `k = 8` 写出；`k` 更小时 `[O]` 只用到第 `k` 个字母。

```text
SYSTEM:
[R] Count how many of Candidates 1..8 satisfy P(Candidate i) and identify the unique match if exactly one holds.
[E] Inspect EVERY Candidate 1..8 carefully using only [D]. Do not overlook brief mentions in middle candidates.
[U] Answer 0 ONLY if NONE of Candidates 1..8 satisfies P. If 2 or more candidates satisfy P, answer Z.
[G] Reply with a single character: 0, A, B, C, D, E, F, G, H, or Z.

USER:
[P] Predicate P(Candidate): <predicate_text>
[B] Candidates 1..8 := distinct records (<cols>). Evaluate each Candidate i independently.
[D]
Candidate 1:
<fields(r1)>
...
Candidate 8:
<fields(r8)>
[O]
0  NONE of Candidates 1..8 satisfies P.
A  ONLY Candidate 1 satisfies P.
B  ONLY Candidate 2 satisfies P.
C  ONLY Candidate 3 satisfies P.
D  ONLY Candidate 4 satisfies P.
E  ONLY Candidate 5 satisfies P.
F  ONLY Candidate 6 satisfies P.
G  ONLY Candidate 7 satisfies P.
H  ONLY Candidate 8 satisfies P.
Z  AT LEAST TWO candidates satisfy P.

ASSISTANT:
<answer>
```

Join 时 `USER` 的 `[P][B][D]` 换成带 `Anchor` 的那一版，`[O]` 的标签不变。

### 判定

Decision Model 的概率来自 `choice`。Causal LLM 对齐为 $0 = \mathrm{opt}_{00}$，$A = \mathrm{opt}_{01}$，依此类推，$Z = \mathrm{opt}_{99}$。

$$
\begin{aligned}
q_0 &= q(\mathrm{opt}_{00}) && \text{整块皆无} \\
q_i &= q(\mathrm{opt}_{0i}) && \text{恰好第 } i \text{ 条} \\
q_{\mathrm{multi}} &= q(\mathrm{opt}_{99}) && \text{至少两条}
\end{aligned}
$$

零提交用的概率。$\sigma$ 是 sigmoid。$(a_0, b_0)$ 在开发集上按任务拟合。

$$
p_0 =
\begin{cases}
q_0 & \text{原始} \\
\sigma\!\left(a_0 \operatorname{logit}(q_0) + b_0\right) & \text{校准}
\end{cases}
$$

```text
Causal LLM：合法标签上的概率质量低于 M_valid
  →  整块 k 条改跑 B0

p0 ≥ τ_zero
  →  k 条全部不符合                 零提交

否则，记 i* 为 qi 最大的那一条
  该条的唯一见证概率 ≥ τ_uniq
  →  只有 Candidate i* 符合，其余不符合

否则
  →  整块 k 条改跑 B0
```

`τ_zero`、`τ_uniq`、`M_valid` 随实验设定。上一轮写进候选配置的是 `τ_zero`；`τ_uniq` 有这一支，没有和那些配置绑成一个公开数字。

```text
Z     零提交
U     唯一见证提交，不再逐条问
FB    整块回退，k 次 B0
```

`FB` 是一次 `CW-k` 再加一整块 `B0`。

---

## OP-03b `BinSplit-k`

`k` 条合成一次四选一。四个选项只回答左右两半各有没有符合的记录。

$$
L = \{1,\ldots,k/2\}, \qquad R = \{k/2+1,\ldots,k\}.
$$

`k = 8` 时就是 $L = \{1,\ldots,4\}$，$R = \{5,\ldots,8\}$。

### 请求在做什么

半区不另起字段。左右边界写在四个选项里。

```text
BinSplit-k                         每块一次

input:
  [P]  谓词                         怎样算「符合」
  [B]  这 k 条是什么记录
  [D]  Candidate 1 … Candidate k   doc_id 升序
       Anchor                      仅 Join：放在候选前面的那条锚点

四个选项:
  00   1..k/2 与 k/2+1..k 都不符合
  01   只有 k/2+1..k 符合              右半
  10   只有 1..k/2 符合                左半
  11   两半都有符合的
```

Decision Model 里这四项叫 `opt_00..opt_03`。Causal LLM 里叫 `A..D`，顺序相同。

### Decision Model

`type: "choice"`。问题键名原规范没有冻结，下面用 `group_bs`。四个 `criteria` 按原规范的语义写成英文。`[E]` 与 `CW-k` 相同。

```json
{
  "input": "[P] Predicate P(Candidate): <predicate_text>\n[B] Candidates 1..k := distinct records (<cols>). Evaluate each Candidate i independently.\n[D]\nCandidate 1:\n<fields(r1)>\n...\nCandidate k:\n<fields(rk)>",
  "questions": {
    "group_bs": {
      "type": "choice",
      "instructions": "[R] Decide whether the Left half [1..k/2] and the Right half [k/2+1..k] each contain at least one Candidate that satisfies P.\n[E] Inspect EVERY Candidate 1..k carefully using only [D]. Do not overlook brief mentions in middle candidates.\n[U] Choose opt_00 ONLY if BOTH halves have no match. A half counts as matched when one or more of its Candidates satisfy P.",
      "criteria": {
        "opt_00": "No match in either half: NONE of Candidates 1..k/2 and NONE of Candidates k/2+1..k satisfy P.",
        "opt_01": "Only the Right half matches: at least one of Candidates k/2+1..k satisfies P, and NONE of Candidates 1..k/2 satisfy P.",
        "opt_02": "Only the Left half matches: at least one of Candidates 1..k/2 satisfies P, and NONE of Candidates k/2+1..k satisfy P.",
        "opt_03": "Both halves match: at least one Candidate in 1..k/2 satisfies P, AND at least one Candidate in k/2+1..k satisfies P."
      }
    }
  }
}
```

Join 的 `input` 与 `CW-k` 的 Join 相同，谓词改成 `P(Anchor, Candidate i)`，四个选项不变。

### Causal LLM

```text
SYSTEM:
[R] Decide whether the Left half [1..k/2] and the Right half [k/2+1..k] each contain at least one Candidate that satisfies P.
[E] Inspect EVERY Candidate 1..k carefully using only [D]. Do not overlook brief mentions in middle candidates.
[U] Answer A ONLY if BOTH halves have no match. A half counts as matched when one or more of its Candidates satisfy P.
[G] Reply with a single letter: A, B, C, or D.

USER:
[P] Predicate P(Candidate): <predicate_text>
[B] Candidates 1..k := distinct records (<cols>). Evaluate each Candidate i independently.
[D]
Candidate 1:
<fields(r1)>
...
Candidate k:
<fields(rk)>
[O]
A  No match in either half.
B  Only the Right half [k/2+1..k] has at least one match.
C  Only the Left half [1..k/2] has at least one match.
D  Both halves have at least one match.

ASSISTANT:
<answer>
```

### 判定

$A = \mathrm{opt}_{00}$，$B = \mathrm{opt}_{01}$，$C = \mathrm{opt}_{02}$，$D = \mathrm{opt}_{03}$。

$$
\begin{aligned}
q_0 &= q(\mathrm{opt}_{00}) && \text{整块皆无} \\
q_L &= q(\mathrm{opt}_{02}) + q(\mathrm{opt}_{03}) && \text{左半有} \\
q_R &= q(\mathrm{opt}_{01}) + q(\mathrm{opt}_{03}) && \text{右半有}
\end{aligned}
$$

$p_0$ 与 `CW-k` 相同：原始取 $q_0$，校准时用 $\sigma(a_0 \operatorname{logit}(q_0) + b_0)$。

```text
Causal LLM：A..D 上的概率质量低于 M_valid
  →  整块 k 条改跑 B0

p0 ≥ τ_zero
  →  k 条全部不符合                 零提交

否则
  qL ≥ τ_half  →  左半 k/2 条交给 B0
  qR ≥ τ_half  →  右半 k/2 条交给 B0
  未展开的半区  →  全部不符合
```

`BinSplit-k` 没有唯一见证。半区内部是哪一条符合，由 `B0` 决定。

```text
Z     零提交
1H    只展开一半，再付 k/2 次 B0
2H    两半都展开，再付 k 次 B0
```

`2H` 是一次 `BinSplit-k` 再加一整块 `B0`。

---

## 展开后的请求 `B0`

`B0` 只发给还没有结论的那些条。`CW-k` 在整块回退时，`k` 条都发。`BinSplit-k` 只发给被展开的半区。

```text
B0                                 一条一次

input:
  [P]  同一个谓词
  [B]  这一条是什么记录
  [D]  这一条候选
       Anchor                      仅 Join

判定:
  符合 / 不符合
```

Decision Model 用 `noul`。原规范没有单独印出这条 JSON。

```json
{
  "input": "[P] Predicate P(Candidate): <predicate_text>\n[B] Candidate := one record (<cols>).\n[D]\nCandidate:\n<fields(r)>",
  "questions": {
    "item": {
      "type": "noul",
      "instructions": "[R] Decide whether this Candidate satisfies P.\n[E] Use only [D].\n[U] YES only if P holds; otherwise NO."
    }
  }
}
```

Causal LLM 把是非题写进 system prompt，下一个 token 读 `YES` / `NO`。

```text
SYSTEM:
[R] Decide whether this Candidate satisfies P.
[E] Use only [D].
[U] YES only if P holds; otherwise NO.
[G] Reply with a single word: YES or NO.

USER:
[P] Predicate P(Candidate): <predicate_text>
[B] Candidate := one record (<cols>).
[D]
Candidate:
<fields(r)>
[O]
YES  This Candidate satisfies P.
NO   This Candidate does not satisfy P.

ASSISTANT:
<answer>
```

Join 时 `input` 改成带 `Anchor` 的单对，谓词为 `P(Anchor, Candidate)`。

---

## 上一轮留下的候选

这一节是上一轮测试的取舍，新实验可以改写。云端 Decision Model 指 `gemini-decision-1`，本地 Decision Model 指历史 `Tacit-9B`，Causal LLM 指 `Qwen3.5-9B`，不代表这些模型类别的普遍结论。未特别注明的倍数沿用原规范的 `Tok` 比值，相对各模型自己的逐条 `B0`；`Tok/TP` 另行标出。它们不是 GPU 时间加速倍数，也不是现役新模型的实测。`fnZ` 是零提交漏掉的真匹配条数。

对照项 `Shared-kB` 不是 `OP-03` 的变体：同一份 `input` 上挂 `k` 个独立 `noul`，每条一个是非，不回退。

```text
极稀疏 Filter（阳性基率 ≲ 2%，k = 8）    两个变体都进入候选

  云端 Decision Model
    首选  BinSplit-8(raw, τ_zero=0.90)
          约 0.40–0.53×，fnZ=0，用原始 q0，不必先拟合 (a0, b0)
    同级  CW-8(D-cal, τ_zero=0.85)
          约 0.45–0.51×，fnZ=0
    两者都少于 Shared-8B 的约 0.74–0.76×

  本地 Decision Model
    CW-8(D-cal, τ_zero=0.85)
    约 0.67–0.75×，fnZ=0

  Causal LLM
    CW-8(D-cal, τ_zero=0.95)
    约 0.64–0.82×，fnZ=0
    BinSplit-8 几乎没有零提交，回退约 90–100%，成本约 1.30–1.51×
    CW-8 的 τ_zero 裸用到 0.80 附近时，回退约 94–99%，成本约 1.55–1.76×
    校准阈值放到 0.85 时，Q024 漏过 2/6 条真匹配，Tok/TP 约 1.04×

稀疏 Join（阳性基率 ≲ 5%）

  云端 Decision Model
    优先 Shared-4B / Shared-8B
    约 0.49–0.62×，fnZ=0
    Shared 召回明显变差时再看 CW-4(raw, τ_zero=0.50)
    Q063 上这一档约 0.74×，F1 0.727，Shared-4B 的 F1 是 0.538

  本地 Decision Model
    较短的商品-评论 Join（Q065）上，CW-4(raw, τ_zero=0.80) 约 0.81×，fnZ=0
    复杂角色 Join（Q063）约 1.53×

  Causal LLM
    Join 上不用 OP-03
    裸阈值回退约 94–100%，成本约 1.3–1.6×
    校准阈值在 Q065 上漏过约 6–8/16 条真匹配，Tok/TP 约 1.02–1.51×

阳性基率 ≥ 15%

  云端 Decision Model、本地 Decision Model、Causal LLM 都改走 B0 或 Shared-kB
  稠密探针 Q064（约 48%）在安全阈值下成本约 1.39–1.63×
  本地 Decision Model 把阈值放到 0.50 时，零提交漏掉 177/184 条真匹配
```
