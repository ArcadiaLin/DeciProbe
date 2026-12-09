# OP-XX <中文名>

> 可读稿，对照 [<源规范>](<源规范.md>)。<有几个变体就写几句>：`OP-XXa` `<英文名>`，`OP-XXb` `<英文名>`。

## 核心思路

<原来逐条做时，哪一段会重复。这个算子把什么合成一次请求，问的是什么。能确定的部分怎样直接提交，不能确定的部分交给哪条回退。>

<省在什么情况占大多数。什么情况下这次请求变成额外开销。>

<输入怎么切、按什么顺序编号。Filter / Join 各是一块什么，没有的那种就删掉。>

只有一个变体时，下面的问法清单删掉，正文只留一节。

- `<变体英文名>` <一句话：这次选择在问什么，能直接提交什么，不能点名什么。>
- `<变体英文名>` <同上。>

同一次判定有两种承载。请求正文不写具体模型名。

- **Decision Model** 有 `<choice / noul / score>` 原语，一次返回 <分布或是非>。回退用 `<noul 或其他原语>`。
- **Causal LLM** 没有上述原语。同样的判定写进 system prompt，从下一个 token 的概率读 `<标签集>`。

槽位：`[P]` 谓词，`[B]` 这些记录是什么，`[D]` 记录正文，`[R]` 要做什么判定，`[E]` 只根据什么看，`[U]` 哪种情况才选保守项，`[G]` 只能输出哪些标签，`[O]` 标签列表。Decision Model 用 `[R][E][U]`。Causal LLM 的 `SYSTEM` 用 `[R][E][U][G]`，`USER` 用 `[P][B][D][O]`，`ASSISTANT` 预填 `<answer>\n`。

原规范没有印出的英文句子，在该小节写明是按这些槽位补的。

---

## OP-XXa `<英文名>`

<一句话：一次请求在哪几个互斥结果里选。>

### 请求在做什么

```text
<英文名>                           <每块一次 / 每条一次 / 每对一次>

input:
  [P]  <谓词在问什么>
  [B]  <这一批记录是什么>
  [D]  <编号从哪到哪，按什么顺序>
       <仅某种查询才有的字段，写明仅 Join / 仅 Filter>

<选项或分数档>:
  <英文键>   <中文：这一项成立时意味着什么>
  <英文键>   <中文>
```

Decision Model 里这几项叫 `<opt_00..>`。Causal LLM 里叫 `<0 / A.. / Z 或 YES / NO>`，顺序与上面相同。

### Decision Model

`<原语用 type: "choice" 或 "noul" 或 "score"。键名规范没冻结时，写明这里用的键名。>`

```json
{
  "input": "[P] <predicate>\n[B] <what the records are>\n[D]\n<records>",
  "questions": {
    "<question_key>": {
      "type": "<choice | noul | score>",
      "instructions": "[R] <what to decide>\n[E] <what may be read>\n[U] <when the conservative option is required>",
      "criteria": {
        "<opt_00>": "<when this option holds>",
        "<opt_01>": "<when this option holds>"
      }
    }
  }
}
```

`<若 Join 只改 input、选项不变，这里只换 `[P][B][D]`，不重贴整份 JSON。>`

### Causal LLM

单步 `max_tokens=1`，用 `logprobs` 读合法标签的概率。标签随 `k` 变化时，先按一个具体 `k` 写全，再写更小时用到哪。

```text
SYSTEM:
[R] <what to decide>
[E] <what may be read>
[U] <when the conservative label is required>
[G] Reply with a single <letter / word>: <legal labels>.

USER:
[P] <predicate>
[B] <what the records are>
[D]
<records>
[O]
<A>  <when this label holds>
<B>  <when this label holds>

ASSISTANT:
<answer>
```

### 判定

```text
<概率名>   q = q(<选项键>)

Causal LLM：合法标签上的概率质量低于 M_valid
  →  <整批改跑哪条回退>

<原始或校准后的概率> ≥ <阈值名>
  →  <直接提交什么，还要不要再发请求>

否则
  →  <交给回退的是整批，还是其中一部分>
```

阈值和校准系数随实验设定。上一轮已经写进候选的数，留到文末，不写进这里。

```text
<账单短名>   <这种块付了什么请求>
```

---

## OP-XXb `<英文名>`

结构与上一节相同：一句问法，`请求在做什么`，Decision Model 的英文请求，Causal LLM 的英文请求，`判定`。没有第二个变体就删掉这一节。

---

## 回退请求 `<B0 或其他英文名>`

<谁会收到这条请求：整批回退的全部记录，或只是没提交的那一部分。组请求不能代替的结论，写明以这条为准。>

```text
<英文名>                           一条一次

input:
  [P]  <同一个谓词>
  [B]  <这一条是什么>
  [D]  <这一条正文>

判定:
  <符合 / 不符合，或其他输出>
```

### Decision Model

```json
{
  "input": "[P] <predicate>\n[B] <one record>\n[D]\n<record>",
  "questions": {
    "<question_key>": {
      "type": "noul",
      "instructions": "[R] <what to decide>\n[E] <what may be read>\n[U] <when to answer NO>"
    }
  }
}
```

### Causal LLM

```text
SYSTEM:
[R] <what to decide>
[E] <what may be read>
[U] <when to answer NO>
[G] Reply with a single word: YES or NO.

USER:
[P] <predicate>
[B] <one record>
[D]
<record>
[O]
YES  <holds>
NO   <does not hold>

ASSISTANT:
<answer>
```

没有回退就删掉这一节。

---

## 上一轮留下的候选

这一节是上一轮测试的取舍，新实验可以改写。请求正文里不出现的具体模型，这里也不写产品名，分成云端 Decision Model、本地 Decision Model、Causal LLM。倍数相对同一类模型自己的逐条基线。用到的计数先用一句话定义。

```text
<适用的查询：稀疏 Filter / 稀疏 Join / …>

  云端 Decision Model
    首选  <变体(raw 或 D-cal, 阈值)>
          <约多少倍，漏检或 fnZ>
    同级  <另一个变体>

  本地 Decision Model
    <变体与阈值>
    <约多少倍>

  Causal LLM
    <变体与阈值>
    <上一轮不成立的变体：回退比例、成本倍数>

<不适用的查询>
  改走 <B0 或对照算子>
  <上一轮在哪条探针上亏损、漏检>
```

对照算子在第一次出现时用三行写清它的请求，不单丢一个名字。没有上一轮结论就删掉这一节。
