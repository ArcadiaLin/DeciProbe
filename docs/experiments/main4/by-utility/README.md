# Main4 的四种效用

[主报告](../final-report.md) · [主表证据及案例](../primary-evidence.md) · [自适应批宽分来源结果](../cohorts/D-vs-B-cohorts.md) · [全套结果索引](../final/README.md)

这里保存当时 `replay-a-v2/analysis/` 逐种效用生成的主表。主对手 A 根据独立 cal 预选逐项策略。B 另允许逐项对手调整批宽。以下每一种效用各审计 36,450 条开发测试路径，观测超支均为零。核验欠账仍按原表保留。

| 目标及原报告 | 未完成核验的路径 | 未完成项 | 原表 |
|---|---:|---:|---|
| [均衡 U_bal](U_bal/primary.md) | 18 | 103 | [分格](U_bal/primary.csv) · [分来源](U_bal/sources.csv) · [成本](U_bal/costs.csv) · [Movie](U_bal/movie.csv) |
| [高精 U_hp](U_hp/primary.md) | 8 | 60 | [分格](U_hp/primary.csv) · [分来源](U_hp/sources.csv) · [成本](U_hp/costs.csv) · [Movie](U_hp/movie.csv) |
| [高召回 U_hr](U_hr/primary.md) | 14 | 51 | [分格](U_hr/primary.csv) · [分来源](U_hr/sources.csv) · [成本](U_hr/costs.csv) · [Movie](U_hr/movie.csv) |
| [高命中奖励 U_htp](U_htp/primary.md) | 18 | 77 | [分格](U_htp/primary.csv) · [分来源](U_htp/sources.csv) · [成本](U_htp/costs.csv) · [Movie](U_htp/movie.csv) |

各份主表的来源聚簇重采样与 BH 范围限于各自声明的主对照。D−B 的[来源等权拆分](../cohorts/D-vs-B-cohorts.csv)是事后诊断。配套有[来源热图](../cohorts/D-vs-B-sources.html)、[分来源与种子数表](../cohorts/D-vs-B-sources.csv)、[工作负载特征](../cohorts/D-vs-B-workload-diagnostics.csv)。复核旧输入前先看[便携包说明](../portable.md)。
