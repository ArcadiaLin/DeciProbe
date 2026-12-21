# Main 4 Workload A 离线数据构建（12 来源 · 27 谓词）

本目录管理 System V2 正式主负载 A（12 个外部数据源、27 个语义过滤与连接谓词）的离线 CPU 构建、事前上下文窗口准入、免费词法特征与 `cal` 分桶拟合、多分区有序组生成及采集计划清点。**构建全程不调用 GPU 模型，也不接触任何封存确认集。**

## 1. 产物结构与隔离边界

运行 `build_workload_a.py` 后，在 `runs/main4/workload-a-v1/`（受 `.gitignore` 忽略，不入库大文件）下生成：

- `inputs/{task_id}.jsonl`：传给 `system.acquisition`（`Custom` 多任务模式）的无标签投影输入，每行仅含 `id`、`split`、`inputs`、`buckets`（`cal` 为 `single`；`test` 为 `single` + `bm25` + `keyword_overlap` 免费分区，在具备冻结 BGE-M3 费用账本的 11 道任务上另含 `bge_m3_cos__quantile__k4` 付费分区组，未支付 `B_part` 全额物化费前由 `Engine._unlock_groups` 严格锁定）以及 Join 的 `shared_id`（防止相同文本的不同实体误拼组）。
- `features/{task_id}.parquet`、`bucket_definitions.json`、`tasks_meta.json`、`paid_feature_fees.json`：供 `system.v2.data.load_task` 与 `system.v2.api.catalog_for`（含 `leave_source_out=True` 同源留一迁移对照）自动识别并加载的无标签特征与分桶切点。**词法语料统计量（BM25 的 `df / avgdl` 与 TF-IDF 的 `vocab / idf`）按 `cal` 与 `test` 切分严格隔离独立计算，分桶切点仅由 `cal` 拟合，测试集文本分布绝不进入校准阶段。**
- `eval_labels/{task_id}.parquet`：仅离线评测层（`eval/`）可读的来源真值标签，与 `inputs/` 和 `features/` 物理隔离。
- `acquisition.yaml`：冻结 `D2_famB_g5`、`witness_version: scoped` 及 `proposed` 修订谓词的 27 题统一采集配置。
- `manifest.json`：记录原始文件 SHA-256、逐题事前上下文准入统计、跨切分重叠检查、`eval.validate_workload_context` 全请求 `< 32,768` Token 核验结果及 `acquisition plan` 物理请求与卡时估算。

## 2. CPU 线程限流与去重保护

脚本默认将 `OMP / OPENBLAS / MKL / NUMEXPR / RAYON_NUM_THREADS` 与 `pyarrow.set_cpu_count` 限制为 `2` 线程（可通过 `--max-threads` 调整），并在跨谓词共享候选域（如 ESCI 四谓词、MultiEURLEX 五任务、BioDEX 共享长摘要）上复用分词缓存与词法特征计算，避免占满多核服务器 CPU。

## 3. 复现命令

```bash
# 构建全部 27 题、执行四档真实分词器 <32,768 Token 全请求验收并输出采集计划
uv run --locked python experiments/main4/dataset-construction/build_workload_a.py \
  --out runs/main4/workload-a-v1 --max-threads 2

# 直接用统一采集接口查看 27 题请求差集
uv run --locked python -m system.acquisition plan runs/main4/workload-a-v1/acquisition.yaml
```
