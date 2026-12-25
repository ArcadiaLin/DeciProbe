# A800 批宽价表

先读[修订报告与原图](../../docs/experiments/calibration/hardware-cost-surface-v2.md)。它记录了原始计时条件、单元格预热、网格外验证与对旧结论的影响。测量来自当时的硬件环境。回放对每个调用按模型、长度和实际批宽报价。

| 价表 | 版本前缀 | 适用的记录 |
|---|---|---|
| `hardware-cost-surface-v1` | `2f2df19ab4402e74` | [早期标定](../../docs/experiments/main3/external-gold/3.0-cost-surface.md)、Main4 的历史计价和负载构建预检 |
| `hardware-cost-surface-v2` | `d95f066768231387` | [统一比较](../unified/protocol.py)、[四片核查](../../docs/experiments/mechanisms/README.md)及相应的补充诊断 |

- [读取器](../../system/physical/hardware_cost.py)接受显式目录，新对照须核对价表版本。历史缺省目录为 v1。
- [标定代码](calibrate_cost_surface_v2.py)包含实机测量入口。新采集需要独立的预算、设备和排他运行条件。
- [曲面对比](compare_surfaces.py)复用冻结的[主负载协议](../workloads/protocol.yaml)。它会读取本机工件并生成对比产物。
- [成本前缀测试](../../tests/optimizer/test_prefix_cost.py)核对切分与标量报价。小型合成检查可运行 `uv run --locked python -m pytest -q tests/optimizer/test_prefix_cost.py`。
