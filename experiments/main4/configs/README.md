# Main 4 冻结实验配置（`main4-protocol-v1`）

本目录保存 System V2 正式实验（Main 4）在启动 GPU 观测采集与大规模评测前**预先冻结**的全部协议、矩阵维度、可部署基线、机制消融与统计汇总口径：

- [`protocol.yaml`](protocol.yaml)：主协议与查询网格冻结文件（锁定 12 来源 27 谓词清单、`runs/main4/workload-a-v1` 输入摘要哈希、统一 9B `D2_famB_g5` 参考协议、`scoped` 见证指令、6 档预算 `0.15×..3.50×`、3 种名额 `null / 10 / 100`、Main3 继承的 4 组权重与 5 个配对执行种子、成本曲面与漂移/实机核验后端，以及按来源聚簇重采样的统计推断规则）。
- [`arms.yaml`](arms.yaml)：主表 `main_optimizer`（保持当前默认开关）、14 个可部署对照臂（含校准侧预选主对照规则）、13 个核心机制单因素消融、7 个 V2 新增估值与离散派发消融、7 类专题制度实验（按 `source` 留一迁移、付费语义视图、共享总额调优预留、独立锚点采购、效用容限最小化成本、双约束与冻结后发证）及事后诊断层级 `(U_0, U_S, U_P, U_A)`。
- [`single_query_template.yaml`](single_query_template.yaml)：与 `system.v2` CLI 直接兼容的单查询运行模板。

## 静态契约与矩阵清点校验

不启动 GPU、不运行实验，离线校验全部配置键、继承合并关系、封存集红线与数据集锁哈希：

```bash
uv run --locked python experiments/main4/validate_configs.py
```
