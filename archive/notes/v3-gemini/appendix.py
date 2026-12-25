"""Build the full paired appendix from the auditable CSV outputs."""

from __future__ import annotations

import pandas as pd
from aggregate import PRESENT, data
from frames import CELLS, check
from spec import HERE, TASKS

LABELS = {"bal-30": "均衡", "hp-30": "高精", "limit-60": "LIMIT"}
STUDENTS = ["08", "2", "4", "9"]
G = ("G1H.256", "G2H.256", "G1S.256", "G2S.256")


def signed(x):
    x = float(x)
    return "0" if abs(x) < 0.0005 else f"{x:+.3f}"


def wl(r):
    return f"{r.win}/{r.tie}/{r.lose}"


def main():
    text = []

    def say(content):
        text.append(content + "\n")

    def table(headers, records):
        def line(row):
            return "| " + " | ".join(map(str, row)) + " |"

        block = [line(headers), line(["---"] + ["---:"] * (len(headers) - 1))]
        for row in records:
            check(len(row) == len(headers), "column mismatch")
            block.append(line(row))
        say("\n".join(block))

    say("# Gemini Decision 校准核对 · 完整数表")
    say(
        "除另注明外，先对同一题的五个执行种子取均值，再对 11 题等权。均衡和高精用每千个全域候选的原始效用，LIMIT 用每次查询的原始效用。正值表示换成表中教师后改善。只有费用、误报数和距离等另行标明的列不按这个方向解释。"
    )
    say(
        "H 以 0.5 为界并在相等时算阳性。S 保留连续分数。G1、G2 分别代表 Gemini Decision 1、2。数字 08、2、4、9 对应本地 0.8B、2B、4B、9B。等量比较默认二值对二值、连续对连续，每题同样 256 个 cal 键。各项小数独立舍入，分解按未舍入值核验。"
    )
    inventory = data("inventory").set_index("task")
    fees = data("fees").set_index(["task", "teacher"])
    triple = data("three_tier")
    costs = triple.drop_duplicates("task").set_index("task").anchor_9_s
    direct = data("teachers")
    teachers = direct.set_index(["task", "teacher"])
    say("## 1. 样本与费用")
    say(
        "cal 和 test 是本地候选数。锚点阳性按外部金标计，仅用于事后诊断。卡秒为按同一哈希序、v2 最优连续排批模拟购买 256 个本地 9B 锚点的价格。云模型用各自的实际回执，美元按官方定价估算。"
    )
    table(
        ["谓词", "cal", "test", "锚点阳性", "G1 token", "G2 token", "9B 卡秒"],
        [
            [
                t,
                inventory.loc[t, "cal"],
                inventory.loc[t, "test"],
                teachers.loc[(t, "9"), "positive"],
                fees.loc[(t, "G1"), "tokens"],
                fees.loc[(t, "G2"), "tokens"],
                f"{costs[t]:.3f}",
            ]
            for t in TASKS
        ]
        + [
            [
                "合计",
                inventory.cal.sum(),
                inventory.test.sum(),
                direct[direct.teacher == "9"].positive.sum(),
                fees.xs("G1", level=1).tokens.sum(),
                fees.xs("G2", level=1).tokens.sum(),
                f"{costs.sum():.3f}",
            ]
        ],
    )
    say("## 2. 教师与本地四档直接判别")
    say(
        "仅在共同的 2,816 个 cal 锚点上评估原始分数。所有教师与学生用同一批外部答案。这里的好坏不能直接替代后面的学生收益。"
    )

    def acc(t, m):
        return f"{100 * teachers.loc[(t, m), 'acc']:.1f}"

    table(
        ["准确率 %", "0.8B", "2B", "4B", "9B", "G1", "G2"],
        [[t, *[acc(t, m) for m in (*STUDENTS, "G1", "G2")]] for t in TASKS]
        + [
            [
                "等权均值",
                *[
                    f"{100 * direct[direct.teacher == m].acc.mean():.2f}"
                    for m in (*STUDENTS, "G1", "G2")
                ],
            ]
        ],
    )
    pairs = data("pairs")
    rows = []
    for s in STUDENTS:
        for t in ("9", "G1", "G2"):
            if s == t:
                continue
            x = pairs[(pairs.base == s) & (pairs.other == t)]
            corr = pd.to_numeric(x.error_corr, errors="coerce")
            rows.append(
                [
                    s + " → " + t,
                    x.both_wrong.sum(),
                    x.fix.sum(),
                    x.harm.sum(),
                    x.disagree.sum(),
                    f"{x.delta_acc.mean() * 100:+.2f}",
                    f"{corr.mean():.3f}",
                    int(corr.notna().sum()),
                ]
            )
    say(
        "纠错和引错分别表示后一模型改对、改错的候选数。相关取逐题二元错误的 Pearson 相关均值，删去某一方无错误变化的未定义格。"
    )
    table(
        ["直接替换", "共同错", "纠错", "引错", "分歧", "准确率差 pp", "错误相关", "有效题数"], rows
    )
    comp = data("comparison")
    matched = comp[comp.track == "matched"]
    say("## 3. 四档本地路由的等量比较")
    say(
        "题均 Δ 为主结果，胜/平/负按相对等量 9B 的金标效用。来源均先按题在来源内平均，再对七个来源平均。去一范围每次删除一个来源，仅作敏感性检查。Δ9 用旧 9B 判据评同一对输出。卡秒变化按题均值列出，负表示省卡。"
    )
    rows = []
    for r in matched[matched.target.isin(G)].itertuples():
        rows.append(
            [
                LABELS[r.cell],
                r.target[:-4],
                signed(r.mean),
                signed(r.median),
                wl(r),
                signed(r.source_mean),
                f"{signed(r.min_leave_one_source)} ~ {signed(r.max_leave_one_source)}",
                int(r.switch),
                int(r.retier),
                signed(r.delta_9),
                signed(r.delta_gpu_s),
            ]
        )
    table(
        [
            "契约",
            "教师",
            "题均 Δ",
            "中位",
            "胜/平/负",
            "来源均",
            "去一范围",
            "改计划",
            "换档",
            "Δ9",
            "Δ卡秒",
        ],
        rows,
    )
    say("## 4. 同一批结果的两种拆分")
    say(
        "前三个分量依次是同一路径换校准、按旧估值重选、在新校准上换估值。旁列的单换参考在旧校准上计算，不能再与前三列相加。最后两列为另一种加法拆分。上限变化看固定校准下八个程序的事后最佳值，选策差距缩小为旧差距减去新差距。"
    )
    table(
        [
            "契约",
            "教师",
            "同路径",
            "旧估值重选",
            "新校准下换参考",
            "单换参考",
            "交互",
            "上限变化",
            "选策差距缩小",
        ],
        [
            [
                LABELS[r.cell],
                r.target[:-4],
                *[
                    signed(getattr(r, k))
                    for k in (
                        "fixed",
                        "replan",
                        "reference",
                        "reference_only",
                        "interaction",
                        "representable",
                        "selection",
                    )
                ],
            ]
            for r in matched[matched.target.isin(G)].itertuples()
        ],
    )
    say("## 5. 全扫同档只换校准")
    say(
        "每列为固定学生，比较同一完整扫描上两套后处理。名额约束仍生效。此处全扫描价独立于有预算的程序选择。"
    )
    student = data("student_summary")
    table(
        ["契约", "教师", "0.8B", "2B", "4B", "9B"],
        [
            [
                LABELS[c],
                m[:-4],
                *[
                    signed(
                        student[(student["map"] == m) & (student.cell == c) & (student.tier == t)][
                            "mean"
                        ].item()
                    )
                    for t in STUDENTS
                ],
            ]
            for c in CELLS
            for m in G
        ],
    )
    brier = data("brier")
    say("Brier 改善取等量 9B 的均方误差减去 Gemini 对应值，使用全部测试项。正值代表概率误差减少。")
    table(
        ["教师", "0.8B", "2B", "4B", "9B"],
        [
            [
                m[:-4],
                *[
                    signed(brier[(brier["map"] == m) & (brier.tier == t)].brier_reduction.mean())
                    for t in STUDENTS
                ],
            ]
            for m in G
        ],
    )
    say("## 6. 直接与原始 Catalog、全量本地教师比较")
    say(
        "cat 保留旧校准、9B 二值排序和原参考效用。rank 只改 9B 已通过候选的名额排序。raw 直接将本地分数当概率。三者均用完整 9B 二值估值。all 表示相同方法重拟合时使用全部本地 cal 目标并直接按完整目标估值。其余使用相应锚点的估值回归。八程序最佳与阈值上限使用冻结后测试结果，只作诊断。"
    )
    ps = data("policies_summary").set_index(["cell", "map"])
    rows = []
    for c in CELLS:
        for m in PRESENT:
            r = ps.loc[c, m]
            rows.append(
                [
                    LABELS[c],
                    m,
                    f"{r.u:.3f}",
                    signed(r["mean"]),
                    f"{r.u_9:.3f}",
                    f"{r.gpu_s:.3f}",
                    f"{r.best_route:.3f}",
                    f"{r.route_gap:.3f}",
                    f"{r.upper_pool:.3f}",
                ]
            )
    table(
        [
            "契约",
            "方案",
            "金标 U",
            "相对 cat",
            "旧参考 U",
            "卡秒",
            "八程序最佳",
            "选择差距",
            "阈值上限",
        ],
        rows,
    )
    say("## 7. 去掉 9B 特征与执行档")
    say(
        "三档只让 0.8B、2B、4B 估值和执行。对照里的 9B 仅贡献 256 个锚点标签。四档和三档的直接估值都只使用被抽到的已返回项，按抽样率放大，与估值回归分列。"
    )
    narrow = data("narrow_summary").set_index(["method", "cell", "map"])
    rows = []
    for r in matched[matched.target.isin(G)].itertuples():
        z = narrow.loc["panel", r.cell, r.target]
        rows.append(
            [
                LABELS[r.cell],
                r.target[:-4],
                signed(r.mean),
                signed(r.sample_delta),
                signed(z["mean"]),
                signed(narrow.loc[("sample", r.cell, r.target), "mean"]),
                wl(z),
                signed(z.source_mean),
                int(z.retier),
                signed(z.delta_cost),
            ]
        )
    table(
        [
            "契约",
            "教师",
            "四档回归",
            "四档直接",
            "三档回归",
            "三档直接",
            "三档回归胜/平/负",
            "来源均",
            "换档",
            "Δ卡秒",
        ],
        rows,
    )
    say("## 8. 换另一个同族本地教师")
    say("以完全相同的校准与估值回归，用 0.8B、2B、4B 分别代替等量 9B 当教师。四档本地执行池不变。")
    kin = matched.set_index(["cell", "target"])
    table(
        ["契约", "类型", "0.8B", "2B", "4B", "G1", "G2"],
        [
            [
                LABELS[c],
                k,
                *[
                    signed(kin.loc[(c, t + k + ".256"), "mean"])
                    for t in ("08", "2", "4", "G1", "G2")
                ],
            ]
            for c in CELLS
            for k in ("H", "S")
        ],
    )
    say("## 9. 锚点数和重新取样")
    say(
        "前四列是嵌套样本。最后三组 64 点与首组 64 点分开拟合。变号题数要求四次中既有严格胜也有严格负。改选题数指四次计划不完全相同。"
    )
    stability = data("stability")
    rows = []
    for r in stability.itertuples():
        rows.append(
            [
                LABELS[r.cell],
                r.teacher,
                *[
                    signed(kin.loc[(r.cell, r.teacher + "." + str(n)), "mean"])
                    for n in (32, 64, 128, 256)
                ],
                signed(r.d_b2),
                signed(r.d_b3),
                signed(r.d_b4),
                r.both_sign,
                r.variable_route,
            ]
        )
    table(
        ["契约", "教师", "32", "64", "128", "256", "第二组", "第三组", "第四组", "变号", "改选"],
        rows,
    )
    change = data("change")
    for i, c in enumerate(CELLS, 10):
        say(f"## {i}. {LABELS[c]}逐题对照")
        x = change[(change.track == "matched") & (change.cell == c)].set_index(["task", "target"])
        rows = []
        for t in TASKS:
            a = x.loc[t, G[0]]
            b = x.loc[t, G[1]]
            rows.append(
                [
                    t,
                    a.p0,
                    a.p1,
                    signed(a.delta),
                    b.p1,
                    signed(b.delta),
                    signed(x.loc[(t, G[2]), "delta"]),
                    signed(x.loc[(t, G[3]), "delta"]),
                ]
            )
        say(
            "程序名末尾 0 至 3 依次为本地 0.8B、2B、4B、9B。lexical 按 BM25 降序，random 用冻结的随机顺序。前五个数据列针对二值监督，最后两列用连续监督对连续 9B。"
        )
        table(["谓词", "9H 计划", "G1H 计划", "G1H Δ", "G2H 计划", "G2H Δ", "G1S Δ", "G2S Δ"], rows)
    say("完整字段和复核方法见 [复现说明](replication.md)。")
    (HERE / "appendix.md").write_text("\n".join(text))


if __name__ == "__main__":
    main()
