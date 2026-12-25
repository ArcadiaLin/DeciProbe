# E11：数据集构造与格式预览

> [归档说明](../../../../archive/README.md)　早期代码与命令以归档版本为准。

提供两个入口：

- `notebook/00_dataset_preview.ipynb`（`experiments/e11-dataset-construction/notebook/00_dataset_preview.ipynb`）：原始数据格式与构造样例。
- `notebook/01_validation_dataset.ipynb`（`experiments/e11-dataset-construction/notebook/01_validation_dataset.ipynb`）：已构造的固定种子切片、查询、输入对象和来源参考标签。

第一版覆盖已下载的 BioDEX-Reactions、Stretto 的 Movie / Rotowire / Enron Email、
Artwork / E-Commerce 元数据，以及 FEVER 标签和 Wikipedia 页面格式。
原始数据从 `references/datasets/` 只读加载；下载版本和校验信息来自
`references/datasets/_source_metadata/baseline-benchmarks-20261203/manifest.json`。
Notebook 固定读取文件开头的少量样本，长文本展示截断只影响预览，不修改原文。
图片本体尚未下载，Wikipedia 直接从 ZIP 读取少量页面。

现已构造五个文本数据集的适用性验证工作负载；没有运行模型标注、优化器调参或
正式性能实验。来源自带标签不等于新谓词经过独立人工审核后的真值。
图片任务仍只提供元数据预览。

## 固定种子构造

配置为 `experiments/e11-dataset-construction/construction_config.json`，构建入口为
`experiments/e11-dataset-construction/build_validation.py`。沿用 SemCEB
`src/semceb/data/loader.py::_shuffle_products` 的抽样原语：
源记录顺序固定后，以 `pandas.sample(frac=1.0, replace=False, random_state=42)`
打乱一次，不同规模取同一排列的前缀；不根据抽样后的阳性数量重抽。
各任务的 `sf` 单位不同，不应解释成跨数据集统一的采样比例。

| 数据集 | 主切片 | 较小嵌套切片 | 查询与参考标签 |
|---|---|---|---|
| Movie | 1,000 条评论 | 100 条 | 正面/负面过滤，来源情感标签 |
| Enron | 全部 1,000 封邮件，固定打乱 | 100 封 | 实体过滤、条件非新闻过滤、最终合取结果 |
| FEVER | 官方 shared-task dev 中 1,000 个 SUPPORTS/REFUTES claim | 100 个 | 每条绑定一个完整官方证据组，支持/反驳过滤 |
| BioDEX | 官方 test 抽 100 篇文章 × 100 个反应，10,000 对 | 10×10 | 右表由 train 中文档频率最高的 100 个反应定义，再打乱；标签为来源标注成员关系 |
| Rotowire | 728 篇报告的全部 4,699 个结构关联候选 | 100 篇报告，617 对 | 得分至少 20；4,354 对有 Points，345 对保持 unknown |

BioDEX 的反应词表仅使用 train。频率相同按名称排序，test 文章独立固定抽样；
不会用 test 的标签补足右表。官方构造代码先清除标签内部逗号，再以 `, `
串行化反应列表，因此这里采用该分隔规则。解析依据固定为
[KarelDO/BioDEX `f6e4f492`](https://github.com/KarelDO/BioDEX/blob/f6e4f4922531f27da2bff5f4e0eb47da5154ed7c/data_creation/reaction_extraction/reaction_extraction.ipynb)，
原始 notebook 保存于下载元数据目录，SHA256 固定在配置中。

在仓库根目录构造，约需顺序扫描一次 Wiki ZIP；不解压整个 Wikipedia，也不调用模型：

```bash
experiments/e11-dataset-construction/.venv/bin/python \
  experiments/e11-dataset-construction/build_validation.py
```

默认产物目录为 `runs/e11-dataset-construction/validation-seed42-v1/`，
目录存在时拒绝覆盖。用 `--output <新目录>` 重建，或检查已有产物：

```bash
experiments/e11-dataset-construction/.venv/bin/python \
  experiments/e11-dataset-construction/build_validation.py --verify
experiments/e11-dataset-construction/.venv/bin/python \
  experiments/e11-dataset-construction/scripts/check_validation.py
```

构造依赖已下载的源文件。若重新下载资料，BioDEX 额外的解析依据文件可按固定版本获取：

```bash
curl -L --fail \
  https://raw.githubusercontent.com/KarelDO/BioDEX/f6e4f4922531f27da2bff5f4e0eb47da5154ed7c/data_creation/reaction_extraction/reaction_extraction.ipynb \
  -o references/datasets/_source_metadata/baseline-benchmarks-20261203/biodex-reaction-extraction.ipynb
```

### 产物与读取接口

- `tables/*.parquet`：记录表，保留稳定 `doc_id` 和来源 ID；正文不截断。
- `queries.json`：Filter/Join 谓词、表别名、允许字段、候选域和标签适用范围。
- `domains/*.parquet`：候选 ID 与左右记录 ID；BioDEX 保留完整笛卡尔积。
- `labels.parquet`：单独保存可空的 0/1 来源参考标签与 `label_status`。
- `selections.json`：符合资格的原始数量、固定排列和全部来源记录 ID。
- `query_summary.csv`：每个查询视图的候选数、已知/未知标签数和选择率。
- `fever_evidence_provenance.json`：原始证据组、句子、页名及 ZIP 分片位置。
- `diagnostics.json`：BioDEX 词表覆盖率、FEVER 证据解析覆盖情况。
- `manifest.json`：源版本、源文件与产物 SHA256、代码/配置哈希、依赖版本和构建指纹。

`queries.json` 使用类似 SemCEB 的 `op`、`datasets`、`filter` 字段，但不是直接替换
官方 SemCEB loader 的格式。通过 `experiments/e11-dataset-construction/validation_dataset.py` 读取：

```python
from validation_dataset import ValidationDataset

dataset = ValidationDataset()
for candidate in dataset.iter_inputs("biodex_reaction_sf100"):
    # inputs 只含绑定中允许的字段，绝不读取标签文件。
    model_inputs = candidate["inputs"]
    break
references = dataset.references("biodex_reaction_sf100")  # 评估时单独读取
```

### 评价范围

Enron 第二阶段只在第一阶段通过的分支上有标签，其他邮件保持 unknown，不能据此
评价任意重排后的第二阶段。最终合取标签可在全域使用。Rotowire 候选由原始
`players_to_games` 外键连接产生，缺失 Points 不转负；它不能证明全笛卡尔积剪枝召回率。
BioDEX 的未标注反应为**来源参考负例**，没有证明它一定是语义负例；词表外反应不计入
本任务召回率。FEVER 是给定官方证据后的验证，不评价 NEI 或检索。

互补查询、Enron 阶段视图及嵌套切片重复使用相同记录。总标签行数不能解释为独立样本数。
当前未另行切分 calibration/evaluation 集，也未定义新的效用权重或运行预算；正式测评时
需要在使用参考标签调参前另行冻结这些条件。

## 打开 notebook

本目录是独立 uv 项目，不依赖其他实验的环境。在仓库根目录运行：

```bash
uv sync --project experiments/e11-dataset-construction --group dev
```

在编辑器中打开 notebook，选择
`experiments/e11-dataset-construction/.venv/bin/python` 作为内核，按顺序运行。
第一段代码中的 `PREVIEW_ROWS`、`TEXT_PREVIEW_CHARS` 可调整样本数和文本展示长度。
从仓库根目录、实验目录或 `notebook/` 启动均可自动定位数据。

## 重现文件清单与检查 notebook

文件规模统计由可复用的 `preview.py` 提供，不依赖 notebook 的运行状态：

```bash
uv run --project experiments/e11-dataset-construction python \
  experiments/e11-dataset-construction/preview.py \
  --output runs/e11-dataset-construction/source_inventory.json
```

Notebook 最后一节展示五种拟构造任务的实际输入样例、来源参考标签与候选规模。
这些是可审核的构造示例，尚不是冻结的完整评测集。可独立重现：

```bash
uv run --project experiments/e11-dataset-construction python \
  experiments/e11-dataset-construction/workload_examples.py \
  --output runs/e11-dataset-construction/workload_examples.json
```

该命令为 FEVER 示例从原 ZIP 查找指定证据句，会顺序扫描分片但不解压落盘。
Notebook 优先读取已经生成的 JSON，以便反复查看。

在全新 Python 内核从头执行 notebook，执行后的副本写到被忽略的 `runs/`：

```bash
uv run --project experiments/e11-dataset-construction --group dev python \
  experiments/e11-dataset-construction/scripts/check_notebook.py
```

构造结果 notebook 的全新内核检查：

```bash
experiments/e11-dataset-construction/.venv/bin/python \
  experiments/e11-dataset-construction/scripts/check_notebook.py \
  --notebook 01_validation_dataset.ipynb
```

新 notebook 保持空输出，执行副本保存在 `runs/`。本工作不改变 SemCEB 数据或已有实验协议。

## SemBench Movie

[官方代码及样本](https://github.com/SemBench/SemBench/tree/c4b2bcff3a5907148f504cfb6faea4c6d3f90e8f/files/movie) 固定于 `c4b2bcff3a5907148f504cfb6faea4c6d3f90e8f`。来源清单（`experiments/e11-dataset-construction/sembench_movie_sources.json`） 记录官方 SF 2000、Q1–Q7 查询及结果、生成和评测代码、[上游 Kaggle v4](https://www.kaggle.com/datasets/andrezaza/clapper-massive-rotten-tomatoes-movies-and-reviews/versions/4) 压缩包的 SHA-256。完整源包共 1,444,963 行影评，1,375,738 行正文非空。官方样本直接使用仓库发布版。只读分析第三方代码。

在仓库根目录恢复本地数据并生成新版本。已有校验匹配的来源无需重下。若已有输出，使用 `--output` 另指定目录，并相应更改下列 `out`。

```bash
python3 - <<'PY'
import hashlib, json, pathlib, subprocess
spec = json.loads(pathlib.Path("experiments/e11-dataset-construction/sembench_movie_sources.json").read_text())
for name, digest in spec["sha256"].items():
    path = pathlib.Path("references/datasets/sembench-movie") / name
    if not path.exists():
        url = spec["archive_url"] if name == "clapper-v4.zip" else f"https://raw.githubusercontent.com/SemBench/SemBench/{spec['commit']}/{name}"
        temp = path.with_suffix(path.suffix + ".part")
        subprocess.run(["curl", "-fsSL", "--retry", "2", "--create-dirs", url, "-o", str(temp)], check=True)
        if hashlib.sha256(temp.read_bytes()).hexdigest() != digest:
            raise ValueError(name)
        temp.rename(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(name)
PY
python3 experiments/e11-dataset-construction/build_sembench_movie.py
out=runs/e11-dataset-construction/sembench-movie-sf2000-v1
uv run --locked python -m system.acquisition plan "$out/movie_same.json"
uv run --locked python -m system.acquisition plan "$out/movie_opposite.json"
uv run --locked pytest -q tests/test_sembench_movie.py
```

构建器（`experiments/e11-dataset-construction/build_sembench_movie.py`） 对照原始 SQL 与发布 CSV，再按影评 ID 规范化无序对。校准从其余电影中排除 `taken_3`，固定种子 20261218，取完整电影直至至少 5,000 对，实收 23 部电影的 5,022 对。评测只用 `ant_man_and_the_wasp_quantumania` 的 8,128 对。详见[查询与答案差异](../../../designs/experimental-workloads.md#sembench-movie-配对对照)。

- `pairs.jsonl` 给两种谓词共用，模型只见两条影评正文。电影和影评 ID 仅用于对齐。离线 `external.csv` 单列来源答案。运行时不得把评分、来源情感标签或旧过滤判断附到输入。
- `manifest.json` 记录构建摘要、SQL 核对、切分、Q5–Q7 对应任务和名额。Q6、Q7 共享反向谓词，分别结算。
- 两个采集配置是**单桶预检**。每档每谓词需 13,150 次逐项、5,147 次存在性和 5,147 次唯一见证判断，合计四档两谓词 187,552 次。多分区观测须另行规划。CPU 逐请求编码共 65,639,424 个输入 Token，最长 1,028。按历史 A800 曲面、批量 32 估计约 2,840 卡秒，未计启动、重试和实际批次偏差。尚未采集模型输出。
