# 历史代码、证明与复现

读比较结果看[实验报告](../docs/experiments/README.md)。找具体文件可查[按阶段排的逐篇目录](../docs/experiments/catalog.md)或[原路径和 SHA-256](evidence.csv)。当前目录另保留[老版系统规格](method/README.md)和[从运行目录找回的报告](field-notes/README.md)。

## 什么时候需要恢复

| 需要什么 | 在哪里 |
|---|---|
| 读报告、交互图、协议和聚合结果 | 当前检出直接可读。引用时沿用原报告的口径和阶段 |
| 查看第一版、V2、原 V3、E02–E17、Main1–4、机制切片代码、六份 notebook 或旧配置 | `03fe46d` 的 `system/`、`experiments/`、`eval/`、`tests/` 和 `docs/designs/` |
| 阅读七轮完整证明、复核脚本、阶段任务书和讨论中形成的独立分析 | `3a9f7d9` 的 `archive/notes/`。恢复后位于 `tmps/`。参见 [T0–T169 索引](../theory/index.md) |
| 找回原先只存在运行目录的 23 份文字记录 | `e899d63` 的 `archive/recorded/`。按下面的 `git show` 命令单独读取，避免向现有运行目录写入部分文件 |
| 重建统一比较冻结时的代码身份 | 基准 `920b145` 加 `03fe46d` 的实际文件。两个值在旧锁中同时出现 |
| 复原更早实验的精确运行条件 | 先查各阶段记录中的版本、命令、锁和本地输入。整理前最后一份程序不一定就是那次运行的版本 |

以上提交都是当前主线祖先。两个本地标记 `archive/pre-consolidation-20261225`、`archive/research-20261225` 分别指向代码和研究资料。恢复工具使用完整提交号，不依赖标记是否同步。

## 不改变现有工作目录

从包含上述提交的完整 Git 仓库根目录执行。源码 ZIP 或缺少这些祖先的浅克隆可以阅读现有材料，无法单独复原旧仓。

~~~bash
git show 03fe46d:system/v2/README.md
git show e899d63:archive/recorded/e14-gold-loss-ladder/REPORT.md
git show 3a9f7d9:archive/notes/deciprobe-theory-20261223/round7/V3.md
python3 archive/restore.py ../DeciProbe-20261225
~~~

[恢复工具](restore.py)使用本地 Git 创建独立副本，拒绝覆盖已有目录。副本停在 `920b145`，再铺入当时尚未提交的代码并恢复研究材料。因此在副本中看到工作区改动是预期行为。工具按[留存的源文件锁](sources.json)检查 A r1 的 12 条与 C r2 的 88 条代码摘要，再逐文件检查 623 份研究材料的完整性。它不下载数据、不派发模型请求，也不检查未随仓分发的原始回执。

可以在该目录运行第七轮的独立检查。运行早期脚本前请先看各自的依赖和资源需求。

~~~bash
(cd ../DeciProbe-20261225/tmps/deciprobe-theory-20261223 && python3 -B round7/verify.py)
~~~

当前 [逐项强基线的回归样本](../tests/optimizer/fixtures/pointwise.json)来自原 V2 的合成轨迹。要重算这些签名，在项目根目录已按[安装说明](../README.md)创建 `.venv` 后执行以下命令。命令只比较，不写回参考样本。

~~~bash
root="$PWD"
(cd ../DeciProbe-20261225 && PYTHONPATH=. "$root/.venv/bin/python" "$root/archive/freeze_pointwise.py") | cmp - tests/optimizer/fixtures/pointwise.json
~~~

## 如何阅读来源清单

- `view` 是当前阅读路径，`original` 是当时的工作树位置。`revision` 为 `3a9f7d9` 时，将原位置的 `tmps/` 前缀改为 `archive/notes/` 即可用 `git show` 读取。`e899d63` 对应 `runs/` 改为 `archive/recorded/`。`local` 表示图和表来自未跟踪的运行目录，原始内容可从当前副本直接或解压读取。
- `sha256` 以来源文件字节计算。研究材料来自已去掉个人绝对目录的归档版本。`format` 说明展示方式。迁移后的 Markdown 补了导航、来源或新入口，仍可按原版本读旧稿。压缩 CSV 解压后核对。离线教师图在原组件外增加了独立页面样式。
- 早期草案、自动生成报告和讨论中的补测都有价值。它们保留生成时的称谓与限制。后续更正、受控比较和事后检查分别列出。表格哈希与轨迹一致性只验证材料是否对得上，无法替代实验结论的独立确认。
- 保存的公开材料覆盖代码、协议、推导、汇总表和图。私有输入、实例全文、模型权重、凭据、会话、逐项回执和完整运行目录继续由本地保管。重建真实执行需要对应的输入、权限和预算。
