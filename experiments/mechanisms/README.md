# 机制复核

[先导和四片实证](../../docs/experiments/mechanisms/README.md)保存问题、方法、结果及其适用范围。这里放可独立核对单一机制的代码。实际可参与计划选择的动作见[优化器](../../system/optimizer/README.md)。

| 文件 | 输入和用途 | 默认测试 |
|---|---|---|
| [capacity.py](capacity.py) | 有序前缀的容量界、两条冻结路径的组贡献、宽度折扣能否抵消等待惩罚 | [批宽与容量](../../tests/optimizer/test_capacity.py) |
| [feedback.py](feedback.py) | 已付配对拟合、按派发顺序核对回执、预算与调优退款。5% 是第四片当时的对照设置 | [漂移保护](../../tests/optimizer/test_drift.py) |

独立检查可用 `uv run --locked python -m pytest -q tests/optimizer/test_capacity.py tests/optimizer/test_drift.py`。旧的逐片运行器、CLI 和整条路径审计依赖原目录与旧系统，详见[恢复路径](../../archive/README.md)。
