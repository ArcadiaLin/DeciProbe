# DeciProbe 真实 DM 回放资料交接单

可把此页直接交给保存采集快照的主机。目标是让一份可执行的条件计划在 CPU 上按实际派发顺序取得模型回执，检查门控、回退和计费。只清点已有资料，无需重新跑模型、拟合阈值、做正式评测或上传数据。

## 第一批只需确认有哪些现成文件

优先找同一协议的 `biodex_reaction` 和 `enron_entity`。前者包含长共享侧的 Join，后者是长成员的 Filter。补充 `esci_exact` 可以覆盖同一实体跨组、共享名额和紧预算。若只有一道题，优先选**跨档 S0 与同组 S1/S2 均可对齐** 的那道。没有组读出也能先做 S0、选档和升级。不要依照哪条路线胜出选数据。

从 DeciProbe 根目录运行下段，只读三个预定采集清单、成本曲面清单和文件大小。只在这些路径确属获准查看的非封存目录时运行。它不打开模型读出、特征值、原文、外部标签或工作负载总清单。只需返回标准输出与代码版本。若路径有变，在已知授权目录中按实际配置替换路径。文件存在仅代表可以进一步核对。

```bash
git rev-parse HEAD
python3 -B - <<'PY'
import json
from pathlib import Path

work = Path("runs/main4/workload-a-v1")
legacy = Path("runs/e16-bucket-criteria/active_e02_semceb")
targets = ("biodex_reaction", "enron_entity", "esci_exact")
blocked = ("sealed_fresh_holdout", "frozen_splits.json", "old_V")

def allowed(p):
    return not any(s in str(p.resolve()) for s in blocked)

def size(p):
    if not allowed(p):
        return "excluded"
    return p.stat().st_size if p.is_file() else "absent"

for root, features in ((work / "snapshot", work),
                       (Path("runs/acquisition/development-v1"), legacy),
                       (Path("runs/acquisition/external-natural-v1"), legacy)):
    manifest = root / "manifest.json"
    print("snapshot", root, size(manifest))
    if not isinstance(size(manifest), int):
        continue
    meta = json.loads(manifest.read_text(encoding="utf-8"))
    print({k: meta.get(k) for k in ("version", "protocol", "witness_version", "structures")})
    print("tiers", sorted(meta.get("models", {})))
    for t in targets:
        print(t, "listed", t in meta.get("files", {}),
              "jsonl bytes", size(root / (t + ".jsonl")),
              "features bytes", size(features / "features" / (t + ".parquet")))
    for name in ("bucket_definitions.json", "tasks_meta.json", "paid_feature_fees.json"):
        print(name, size(features / name))

surface = Path("runs/calibration/hardware-cost-surface-v1")
for name in ("manifest.json", "surface.json"):
    print(surface / name, size(surface / name))
PY
```

如果只有自定义快照，按上面的字段描述版本、档位、结构、分区和可用文件即可。若只有执行轨迹，请说明原策略、采样设计和覆盖范围。不要填补缺失判决。

## 后续按授权选择最小资料

| 优先级 | 需要什么 | 可以开发什么 |
|---|---|---|
| 1 | 允许用来校准的 `cal` 与单独的开发回放域。各档 S0 有相同 `candidate_id` 及原始 `prob_true`。优先 0.8B、2B、4B、9B，至少一档低档与同协议 9B 即可先做配对 | 直接扫描、概率校准、跨档纠错与引错、选择性升级、固定和交错级联 |
| 2 | 相同候选域的有序组。S1 的 `p_group_positive` 和 S2 的完整 `choice_probs`，含 none、各位置、multi。保留 `group_key`、`member_item_ids`、`requested_k`、`bucket_id`、组内同档 S0 和对应参考 S0 | 改门限后重算空组误开、非空组误关、位置误指、同档回退及最终损失。缺哪种请求就限制相应回放 |
| 3 | `prompt_tokens`、档位、费用来源、硬件曲面 `manifest.json` 与 `surface.json`。若有，再给独立的批宽、长度、实付时长、失败和超窗记录 | 按实际子批重算预计费用。静态费率仅支持固定口径。采集均价和拟合误差都不能证明硬预算上限 |
| 4 | 对应的无标签 `features/<task>.parquet`、`bucket_definitions.json`、`tasks_meta.json`、`paid_feature_fees.json`，Join 保留共享实体键和左右角色 | 排序、跨分区竞争、同一实体相关性、物化视图。付费值及派生组仍须由运行时按预算解锁 |

**优先保留原生采集快照。** 按原路径保留 `snapshot/manifest.json` 与选中任务的 `snapshot/<task>.jsonl`。保留模型、模板、见证版本、切分、原始顺序、请求指纹和输入哈希。不把连续读出改成二元标签。仅复制部分任务时注明是文件子集，原始清单可做逐文件核对，不能声称整份快照已验证。

**隔离校准和回放。** Main4 的单题文件可能含多个切分。若无权移动完整文件，由源端按授权切分单独导出并记录父版本、过滤范围与新校验值，不能冒用原清单。若没有独立的开发回放域，可在授权 `cal` 内按完整实体或组隔离拟合与内部核验，并另查分桶边界等拟合来源。保留跨边界组的不可用记录。正式测试与任何封存集不用于门控调参。历史 `external-natural-v1/test` 仅可作开发回放，旧版谓词和见证模板单独处理。

**两处容易误用的文件。** Main4 的 `snapshot/manifest.json` 是采集清单。其上级工作负载 `manifest.json` 含标签统计，留在原机。当前构建脚本在 `cal` 只建单桶组，多种分区的精确组读出要分别核实。不能用测试侧的分桶判决补校准缺口，也不能把原有组拆开重组后沿用分数。

不需要 `eval_labels/`、原始正文、模型权重、凭证或完整的 `runs/`。模型参考判决可用于授权校准。回放域的所有判决，包括 9B，只能由后端在请求派发后按收费规则返回。缺失、超窗、无效和真实阴性分别记录。已完成快照不能代替失败日志。

核对基准为 DeciProbe `ce6a4f1` 的 `system/layer2/acquisition/snapshot.py`、`system/v2/data.py`、`system/v2/catalog_build.py`、`experiments/main4/configs/protocol.yaml` 和 `experiments/main4/dataset-construction/build_workload_a.py`。实际文件以源端清单为准。
