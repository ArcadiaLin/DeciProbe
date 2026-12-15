# 主实验一 · 成本效益核算、`noul` 基准与回退风险

2026-12-13 · 开发集报告 · **[外部人工金标版（剔除 SemCEB）](external-gold/README.md)** · [主实验二](../main2/README.md) · [论文 C1](../../../paper/method-narrative-draft.md#53-实验一成本效益核算noul-基准与回退风险支撑-c1) · [核算代码](../../../experiments/main1/README.md)

**先定怎样记账和录取，再测逐项 `noul` 的基础性价比，最后把“低档向高档回退”和“粗结构向 `noul` 回退”的成本、效用转移与风险统计一次算清。** 四档 `T-Decision-1` 的校准 `noul` 在天然金标六任务上构成有竞争力的成本–效用前沿；任何两步回退路径都必须同时计入前置沉没费和非对称错判转移，向后续实验移交实测风险统计量与候选门控，而非未经观测的硬性禁令。

| 小节 | 对照与读图重点 | 开发结果 |
|---|---|---|
| [1.1 怎么算账，校准怎样改变录取](1.1-accounting.md) | 用 E16 4B 逐项费率回测 243 个 4B 结构采集批次；分开统计外部金标与跨题迁移的校准收益 | 4B 结构总账偏差 −1.5% 但短请求 S4 高估 +16.5%；八道外部任务校准使 `U_bal` 升 +0.013–0.026 |
| [1.2 逐项 `noul` 的基础成本效益阶梯](1.2-noul.md) | 六道天然金标任务（20,046 项全额计费）配对五档 DM 与三种 `Qwen4-35B` 用法；拆解 19 道开发查询 | 六任务均值上 `0.8B–9B` 位于前沿且 `27B` 饱和；7 道跨题迁移查询中仅 `9B`（4/7 为正）均值翻正 |
| [1.3 模型之间回退的成本效益与风险](1.3-escalation.md) | 区分异质长度下的成本加权盈亏线与两种成本分母，按四种判断转移拆分八道外部任务的净效用 | `2B→4B` 回退 20% 项挽回 81.3% 等权效用差；`4B→9B` 纠错数多于引错数但总效用净降 −3 |
| [1.4 不同结构朝向 `noul` 回退的成本与风险](1.4-fallback.md) | 剔除无分母切片统计误开率；做固定门控的 `S2` 核验消融，以及 `S4` 中点与效用边界双窗口对比 | 同门控下 `S2` 多付 0.05× `S0` 可将 Q068 4B 误报从 154 降至 4；`S4` 围绕 $\tau^*$ 回看优于围绕 0.5 |

**数据与标签边界。** 六道天然金标配对集共 **20,046 条评测候选**（全部计入推理成本；其中 RotoWire 有 175 条缺标签，效用、AUC 与 ECE 在 **19,871 条有标项**上计算），按 `(left_doc_id, right_doc_id)` 一对一对齐 E16 统一 `D2` 协议五档 DM 与 E14 `Qwen4-35B-A3B`。全开发集评测覆盖 19 道查询（84,622 条候选）：10 道外部查询采用数据集天然金标（8 道标签完整，RotoWire 与 Enron nonnews 为部分标签）；9 道 SemCEB 查询采用冻结 E02（`Qwen3.8-27B`）模型参考标签，仅作开发回归，并严格分为 2 道实体隔离同题校准（Q063、Q064）和 7 道跨题迁移校准。封存确认集全程未触碰。

**服务与计费口径。** 本地五档 `T-Decision-1` 均在单卡（`TP = 1`）、禁用前缀缓存（`cached_tokens = 0`，命中率 `0%`）下按 E16 `task_segment` 实测费率乘以全部评测候选 Token 数计入 GPU 卡秒。外部对照 `Qwen4-35B-A3B` 采用 E14 双卡（`TP = 2`）、**开启 RadixCache（输入 Token 缓存命中率 31.9%–32.7%）** 及投机解码下的任务级实测均耗（含校准与评测侧及思考截断修复调用）。返回集效用为 $U(R,Y) = R_{\mathrm{TP}}\mathrm{TP} - L_{\mathrm{FP}}\mathrm{FP} - L_{\mathrm{FN}}\mathrm{FN}$，覆盖均衡 $(1,1,1)$、重精度 $(1,5,1)$、重召回 $(1,1,5)$ 与重真阳性 $(3,1,1)$。配对区间采用 1,000 次来源组或双端实体聚簇 Bootstrap，种子 20261213。

### 复现

```bash
export OPENBLAS_NUM_THREADS=1
out=runs/main1/reproduction
uv run --locked python -m experiments.main1.run "$out"
uv run --locked python -m experiments.main1.plot "$out" --main2 runs/main2/audited --dest "$out/figures"
uv run --locked pytest -q tests/test_main1.py
```

当前基准结果保存在本地 `runs/main1/audited`，共 14 份 CSV 与记录全部输入、代码及产物摘要的 `manifest.json`。
