"""Run a finite query, inspect a contract switch or reproduce an illustrative paid path."""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from random import Random

from physical import Missing

from .contract import Denied
from .dialogue import emit, run
from .explain import advice_summary, describe, plain, trace
from .scenarios import CASES, batch_sample
from .wire import conflict_sample, loads, mixed_sample, parse, pinned_sample, sample
from .workflow import Work, compare, optimize


def _fmt(x):
    if isinstance(x, (list, tuple)):
        return "(" + ", ".join(map(_fmt, x)) + ")"
    return str(x)


def _readout(info):
    if not info["ready"]:
        return "无派发"
    metric = info["metric"]
    lo, hi = info["lower"], info["upper"]
    if metric == "per_law":
        return "逐模型目标向量 " + _fmt(info["predicted"]["scores"])
    if metric == "negative_cost":
        lo, hi = -hi, -lo
    label = {
        "utility": "效用",
        "negative_cost": "费用",
        "expected_exec_min": "期望费",
        "certified_cost_min": "期望费上界",
        "issue_probability": "发证率",
        "worst_exec_min": "最坏费用",
        "worst_regret_min": "最坏遗憾",
    }.get(metric, metric)
    return label + " " + (str(lo) if lo == hi else f"[{lo}, {hi}]")


def _action(a):
    if a.get("stop"):
        return "冻结" + (_fmt(a["answer"]) if "answer" in a else "")
    return " + ".join(a["keys"])


def _summary(name, e, info):
    label = info["selected_named"]
    if label:
        label = label.split("/(")[0]
    if not label and info["ready"]:
        first = info.get("predicted", {}).get("tickets", info.get("tickets", ()))
        label = (
            " | ".join(str(t["weight"]) + " × " + _action(t["first"]) for t in first)
            or info["method"]
        )
    print(
        "  ".join(
            [name.ljust(10), e.title, info["basis"], info["status"], _readout(info), label or ""]
        )
    )


def _demo(args):
    if args.command is None:
        print("DeciProbe · 第五轮合成验收，费用为构造单位")
        for name, build in CASES.items():
            e = build()
            _summary(name, e, describe(optimize(e.task, work=Work(None))))
        print("用 python3 -B -m engine demo quota --path 0 --resolve 查看逐波比较。")
        return
    e = CASES[args.name]()
    if not 0 <= args.path < len(e.rows):
        raise ValueError(f"示例路径可取 0 到 {len(e.rows) - 1}")
    work = Work(args.states, cpu_ms=args.cpu_ms)
    r = optimize(e.task, work=work)
    plan = describe(r, details=True, resolve=args.resolve)
    if args.resolve:
        if r.status == "NEED_PREFERENCE_OR_SIGNAL":
            plan["advice"] = advice_summary(r, steps=0)
        elif r.method in ("serial", "linked", "certified"):
            plan["restrictions"] = []
            if r.method == "certified" and e.task.target.feedback:
                static = optimize(
                    replace(e.task, target=replace(e.task.target, feedback=False)), work=work
                )
                plan["restrictions"].append(
                    {
                        "disabled": ("条件切换",),
                        "status": static.status,
                        "lower": static.lower,
                        "upper": static.upper,
                        "metric": static.metric,
                        "ready": static.ready,
                        "cpu_ns": static.cpu_ns,
                    }
                )
            tests = (("S4",),) if r.method == "linked" else (("S1",), ("S2",), ("S1", "S2"))
            for kinds in tests:
                disabled = compare(e.task, work=work, kinds=kinds).disabled
                plan["restrictions"].append(
                    {
                        "disabled": kinds,
                        "status": disabled.status,
                        "lower": disabled.lower,
                        "upper": disabled.upper,
                        "metric": disabled.metric,
                        "ready": disabled.ready,
                        "cpu_ns": disabled.cpu_ns,
                    }
                )
        elif r.method == "menu-regret":
            plan["restrictions"] = []
            for option, label in (
                ({"feedback": False}, "按回执改批"),
                ({"randomize": False}, "私有抽签"),
            ):
                alt = optimize(replace(e.task, target=replace(e.task.target, **option)), work=work)
                plan["restrictions"].append(
                    {
                        "disabled": (label,),
                        "status": alt.status,
                        "lower": alt.lower,
                        "upper": alt.upper,
                        "metric": alt.metric,
                        "ready": alt.ready,
                        "cpu_ns": alt.cpu_ns,
                    }
                )
        elif r.method != "finite" or not plan.get("search", {}).get("complete") or not r.ready:
            plan["comparison_scope"] = "No complete finite choice or serial plan to compare"
    output = {
        "synthetic": True,
        "name": args.name,
        "path": args.path,
        "seed": args.seed,
        "planning": plan,
    }
    if r.ready:
        outcome = e.play(r, args.path, randbelow=Random(args.seed).randrange)
        output["execution"] = trace(r, outcome, resolve=args.resolve)
    if args.json:
        print(json.dumps(plain(output), indent=2, ensure_ascii=False))
        return
    _summary(args.name, e, plan)
    print(f"合成路径 {args.path}，示例种子 {args.seed}，规划 CPU {r.cpu_ns / 1e6:.3f} ms")
    if r.interrupted:
        print("规划 CPU 限额已触发")
    for best in r.baseline if isinstance(r.baseline, tuple) else ():
        if best:
            print("已验证单一基线", best[0], "目标向量", _fmt(best[1]))
    if plan.get("comparison_scope"):
        print("本例没有可逐波重解的完整有限图或阶段计划。")
    for option in plan.get("restrictions", ()):
        print(
            "禁用", "+".join(option["disabled"]), "从起点重解", option["status"], _readout(option)
        )
    if not r.ready:
        print(r.reason or r.status)
        if (conflict := plan.get("conflict")) and conflict["kind"] == "no_joint_optimum":
            print("各规律的一个最优见证，目标向量按同一列序，费用分量取负")
            for row in conflict["informed_examples"]:
                moves = " | ".join(
                    str(t["weight"]) + " × " + _action(t["first"]) for t in row["tickets"]
                )
                print("规律", row["law"], "首波", moves, "跨规律得分", _fmt(row["scores"]))
            print("共同达到全部最优水平的检验", conflict["joint_test"])
            if (hint := plan.get("advice")) and "groups" in hint:
                print("完美外部标签数量界", _fmt((hint["lower"], hint["upper"])))
                print("标签对应的规律分组", _fmt([g["laws"] for g in hint["groups"]]))
        elif conflict:
            print("相容模型下的冲突", plain(conflict))
        return
    if args.resolve and r.method == "finite" and not plan.get("comparison_scope"):
        if r.metric == "per_law":
            print("按原目标逐模型核对，标示各首选水平能否共同维持。费用分量取负。")
        else:
            print("备选值从起点重算，固定到本波的动作，其他回执仍可改策。费用分量取负。")
    data = output["execution"]
    if r.method == "certified":
        print("分批全查", r.baseline, "平均参考损失上界", r.result.loss)
        for item in plan["predicted"]["tickets"]:
            print(
                "抽签权重",
                item["weight"],
                "分段",
                " → ".join(item["steps"]),
                "预留",
                item["reserve"],
            )
            for switch in item["triggers"]:
                alternative = " → ".join(map(_action, switch["else"]))
                print(
                    "   前组",
                    switch["lead"],
                    "回退费 ≤",
                    switch["if_fallback_at_most"],
                    "时再问",
                    _action(switch["then"]),
                    "超出则",
                    alternative,
                )
    if r.method == "linked":
        print("全局目标向量", _fmt(r.result.scores))
        for j, spent, held in data["held_after_stage"]:
            print(f"组 {j + 1} 完成，累计花费 {spent}，候补及分列净收益", _fmt(held))
    if r.method == "serial":
        print("具名程序跨组优化", r.baseline, "期望参考损失", r.result.choice.loss)
        for j, offset, program, cash, held in data["stages"]:
            print(f"组 {j + 1}，起始项 {offset}，余额 {cash}，预留 {held}", program)
    for step in data["steps"]:
        print(
            f"第 {step['turn'] + 1} 波",
            *([f"组 {step['stage'] + 1}"] if "stage" in step else []),
            _action(step["action"]),
            "整路预留",
            step["reserve"],
            "实付",
            step["actual"],
            "已付读出",
            _fmt(step.get("settled_reads")),
            "欠验",
            step["owed_after"],
            "本组暂列" if step.get("provisional_scope") == "stage" else "暂列",
            step["provisional_after"],
        )
        before = step.get("before", {})
        if args.resolve:
            branches = list(before.get("branches", ()))
            for ticket in before.get("matching_original_tickets", ()):
                if ticket["action"] == step["action"]:
                    branches.extend(ticket["branches"])
            for row in branches:
                if len(branches) > 1:
                    print(
                        "   假设读出",
                        _fmt(row["hypothetical_reads"]),
                        "条件概率",
                        _fmt(row["probability"]),
                        "下一步",
                        _action(row["next"]),
                    )
        for row in before.get("if_required_from_start", ()):
            print("  ", _action(row["action"]), row["status"], _fmt(row["root_scores"]))
    print(
        "查询",
        data["status"],
        "冻结",
        data["frozen"],
        "未决",
        data["unresolved"],
        "执行账",
        data["spent"],
    )
    if data.get("quality"):
        qual = data["quality"]
        print(
            "冻结时未知参考",
            qual["unknown_reference_count"],
            "参考遗憾上下界",
            _fmt(qual["reference_regret_interval"]),
            "效用上下界",
            _fmt(qual["utility_interval"]),
        )
    if data.get("audit"):
        a = data["audit"]
        print("审计", a["status"], "合计", a["spent_total"])
        if "lower" in a:
            print("审计遗憾上下界", _fmt((a["lower"], a["upper"])), "硬上界", a["hard_upper"])


def main():
    parser = argparse.ArgumentParser(
        description="DeciProbe 第五轮研究原型。默认仅生成合成验收摘要。"
    )
    actions = parser.add_subparsers(dest="command")
    d = actions.add_parser("demo", help="对构造输入求解后，按给定路径执行")
    d.add_argument("name", choices=CASES)
    d.add_argument("--path", type=int, default=0)
    d.add_argument("--seed", type=int, default=95)
    d.add_argument("--states", type=int)
    d.add_argument("--cpu-ms", type=int)
    d.add_argument("--json", action="store_true")
    d.add_argument(
        "--resolve",
        action="store_true",
        help="对完整小图逐动作或对跨组样例禁用门控重解，单独消耗 CPU",
    )
    demo = actions.add_parser("sample", help="打印可编辑的单条合成 JSON 查询")
    formats = demo.add_mutually_exclusive_group()
    formats.add_argument("--pinned", action="store_true", help="先探后固定顺序的具名基线")
    formats.add_argument("--batch", action="store_true", help="根据已付命中调整辅助请求和批宽")
    formats.add_argument("--mixed", action="store_true", help="评分与单项直查混批的最坏遗憾")
    formats.add_argument("--conflict", action="store_true", help="三种相反的最优直查方向")
    formats.add_argument("--serial", action="store_true", help="使用跨组全覆盖示例")
    formats.add_argument("--linked", action="store_true", help="使用跨组名额与共用规律示例")
    formats.add_argument("--conditional", action="store_true", help="使用按前组费用择时的汇总示例")
    formats.add_argument("--calibrated", action="store_true", help="仅用成组校准汇总示例")
    formats.add_argument("--pooled", action="store_true", help="同一来源在两个目标组上重定价")
    for command, help_text in (("plan", "仅规划"), ("run", "逐行收发 JSON 票据与回执")):
        p = actions.add_parser(command, help=help_text)
        p.add_argument("file", nargs="?", default="-", help="查询 JSON 文件。- 从标准输入读取")
        p.add_argument("--details", action="store_true")
        p.add_argument("--resolve", action="store_true", help="对已完成的有限图逐动作重解")
        p.add_argument("--resolve-steps", type=int, help="启用比较并限制备选重解次数")
        p.add_argument(
            "--resolve-cpu-ms", type=int, help="启用比较并另限两次报告合计的诊断 CPU 毫秒"
        )
        if command == "plan":
            p.add_argument("--advice-steps", type=int, help="另限步诊断最少外部标签数")
            p.add_argument(
                "--advice-for", choices=("optimal", "feasible"), help="逐规律最优或仅满足承诺"
            )
            p.add_argument("--advice-cpu-ms", type=int, help="额外标签搜索的 CPU 毫秒限额")
        if command == "run":
            p.add_argument(
                "--compact",
                action="store_true",
                help="已复核的固定价表路线省略逐波完整暂列和欠验快照",
            )
    args = parser.parse_args()
    try:
        if args.command in (None, "demo"):
            _demo(args)
        elif args.command == "sample":
            from .calibrated_example import certified_sample, pooled_sample
            from .serial_example import linked_sample, serial_sample

            builder = (
                pinned_sample
                if args.pinned
                else batch_sample
                if args.batch
                else mixed_sample
                if args.mixed
                else conflict_sample
                if args.conflict
                else pooled_sample
                if args.pooled
                else certified_sample
                if args.calibrated
                else linked_sample
                if args.linked
                else serial_sample
                if args.serial
                else sample
            )
            doc = certified_sample(feedback=True) if args.conditional else builder()
            print(json.dumps(doc, ensure_ascii=False))
        else:
            if args.file == "-":
                raw = sys.stdin.readline() if args.command == "run" else sys.stdin.read()
            else:
                raw = Path(args.file).read_text(encoding="utf-8")
            task, work = parse(loads(raw))
            report = optimize(task, work=work)
            if args.command == "run" and args.compact and report.ready and not report.can_stream:
                raise ValueError("compact trace requires a verified fixed-table schedule")

            def send(line):
                print(line, flush=True)

            info = describe(report, details=args.details)
            if args.command == "plan" and args.advice_steps is not None:
                info["advice"] = advice_summary(
                    report,
                    steps=args.advice_steps,
                    cpu_ms=args.advice_cpu_ms,
                    purpose=args.advice_for or "optimal",
                )
            elif args.command == "plan" and (
                args.advice_cpu_ms is not None or args.advice_for is not None
            ):
                raise ValueError("supply --advice-steps to enable external label diagnosis")
            inspection = None
            if args.resolve or args.resolve_steps is not None or args.resolve_cpu_ms is not None:
                from .inspection import Inspection

                inspection = Inspection(
                    report, steps=args.resolve_steps, cpu_ms=args.resolve_cpu_ms
                )
                inspection.planning(info)
            emit(send, "planning", info)
            if args.command == "run" and report.ready:
                run(report, sys.stdin.readline, send, compact=args.compact, inspection=inspection)
    except (
        KeyError,
        TypeError,
        ValueError,
        AttributeError,
        OSError,
        ZeroDivisionError,
        Missing,
        Denied,
    ) as error:
        print(
            json.dumps({"error": type(error).__name__, "reason": str(error)}, ensure_ascii=False),
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
