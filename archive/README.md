# 研究材料快照 · 2026-12-25

本次提交把七轮证明、核验代码、阶段性报告、补充诊断和按任务汇总的数表收在 `archive/notes/`。原研究工作区中这些文件都位于 `tmps/`。根目录的执行代码对应 `03fe46d`。请在独立副本里恢复旧目录名，隔离当前开发树。实验以各自记录的基准版本、锁、输入和访问权限为准。

- [研究推导](notes/README.md)与[七轮理论的执行边界](notes/deciprobe-theory-20261223/round7/V3.md)
- [经验简报](notes/deciprobe-theory-20261223/theory-grounding-brief.md)、[机制复核](notes/v3-slice1-report.md)、[统一比较补充](notes/v3-unified-comparator-audit.md)
- [优化机会](notes/v3-opportunity/README.md)、[外部教师](notes/v3-gemini/README.md)、[冷启动配对与论文证据](notes/v3-paper-synthesis.md)

只保留研究材料和汇总信息，未打包凭据、会话、输入数据、逐条响应、运行目录、缓存和环境。正文中的个人绝对目录已改为相对路径。历史脚本可能调用云端或本地服务，本次整理未启动采集。核对归档内容可在本提交执行 `(cd archive/notes && sha256sum -c ../notes.sha256)`。
