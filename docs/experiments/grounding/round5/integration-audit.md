# 统一入口的独立交叉核验

> [归档说明](../../../../archive/README.md)　理论文件相对 `tmps/deciprobe-theory-20261223/`。

针对 `113ac262193bc556c9340b4ad0aa0e6d8349eef9` 的 运行契约（`round5/run.md`） 与 T102（`round5/05-optimizer/workflow.md`）。脚本（`round5/acceptance/integration_audit.py`） 只用合成内存表，不调用模型或读取既有实验数据。以下结果记录该提交，修复后应重新执行 `python3 -B -m acceptance.integration_audit --strict`，并以最后一行零异常作为回归要求。

## 1. 从有序直查日程独立核对遗漏界和反事实

三项可靠直接判断，至少留下一项直接证据，全局一席。每项在宽度 1 与 2 的单项报价依次为 $(4,1),(3,2),(2,1)$，整波加总。八种二值布局按字典序赋质量 $1/36,\ldots,8/36$。效用为返回真阳数。另取标量值为期望效用减期望执行费的 $1/12$，再减首次使用第三项的期望罚分。首波罚 $1/7$，后续首次使用罚 $1/8$。

独立对照枚举预算内所有不重复的有序单人波和双人波组合，包含所有非空前缀。首个命中一旦结清，就既达到效用上限又满足覆盖。再查只会收费，且监测项只能进一步扣分。因此最优程序等价于在全阴路径上选一条日程，其他路径在首次命中后结束。逐布局直接计算费用与得分，求日程最大值即可。这个推导也适用于强制一段全阴前缀后再指定一波或停止的起点评价。

对预算 3 到 9 的全部整数，分别检查完整表、第三项缺双人波报价、第三项缺读出假设。每个设置再看展开 0、1 或全部节点的界，效用和带罚分标量共 126 项。另检查完整图在每条全阴历史上强制下一步的 288 个字典序结果。均与独立对照一致。这里只比较已注册请求的相容补全，未把 `availability=UNOBSERVED` 的未注册请求当成已参与竞争。

## 2. T99.2 适用条件缺口

**已验证误判。** 三项均有可靠参考直查，批宽至多 2，单人波每项费 10，双人波每项费 1。执行账户单独最小化，物化账户上限 1。另有一个已声明视图 `pad`，依赖第一项直查成功，费 1 计入物化。视图不影响真值，也不授予资格。入口使用 `finite-v1`，目标为 `fixed_width_prices=true`。所有直接请求确实只按宽度收费。

起点尚未公开 `pad`。在两人直查后，T95 可以把第三项直查和 `pad` 放在同一波。八种真值布局逐一执行，全部冻结正确，实付为执行 3、物化 1。全阴路径上的直接请求至少三项，每项最低执行费 1，故最坏最小执行费恰为 3。入口只考虑三人拆为二加一的纯直查费用 12，在执行额 3 时误判 `PROMISE_CONFLICT`，在执行额 12 时误报 `OPTIMAL` 且上下界均为 12。

T99.2 参考程序（`round5/05-optimizer/reference.py`） 依赖没有后续解锁的填充请求。`Tariff.uniform` 的内部说明包含这一更强假设，而公开输入本身已经提供了反例。当前 `universal` 只检查初帧 `f.spec`。建议在 能力绑定（`round5/01-contract/compile_query.py`） 保留是否可能出现额外请求的保守标记，参考入口据此拒绝超出适用域的菜单。也可在 JSON 解析（`round5/01-contract/wire.py`） 提前拒绝此类组合，Python 入口另需显式完整保证。核查能力时不应公开未付费请求的身份和内容。

## 3. 参考专用路径未执行原额结算检查

单项可靠直查按 3 报价，`finite-v1` 声明必须原额结算。使用原票和合法读出，回报 3 时正常冻结，回报 4 时正确拒绝并保留实付。回报 0 时同样冻结，偏离承诺。该问题不等于超支，但会让价格假设已经失效的轨迹被误记为正常成功。

统一入口（`round5/engine/workflow.py`） 的参考分支走普通 `run`，仅检查上限。建议在该分支和 实际结算（`round5/engine/running.py`） 间传递原额结算标记，比较四个账户是否逐项等于本波报价，偏离时保留实际账单、返回 `SUPPORT_FAILURE`，不再下发后续波。允许折扣的其他 Python 模式仍按各自契约处理。

## 4. 动作禁用字段的标量误用

把统一样例的 `restrict.disabled` 或 `restrict.disabled_keys` 置为数组 `["view"]`，禁用视图生效，最优效用 $1/2$。若误写成字符串 `"view"`，两种输入均被接受，首波都实际选择了 `view`，最优效用变成 1。字符串被 `frozenset` 转成字符集合，静默改变了权限。

建议 Language（`round5/engine/graph.py`） 拒绝字符串、映射和非字符串成员，原语名使用受支持集合核对。JSON 解析（`round5/01-contract/wire.py`） 也应检查数组类型。尚未公开的未来键仍可预先禁用，无需在初帧查找它们。

## 原提交复算

在 `round5/` 运行 `python3 -B -m acceptance.integration_audit`。默认打印全部诊断，`--strict` 在存在异常时额外返回非零退出码。原提交共三类问题，五次异常。

```text
schedule comparisons 288 cut and omission bounds 126
locked padding 3 certified PROMISE_CONFLICT 12 12 witness 3 FAIL
locked padding 12 certified OPTIMAL 12 12 witness 3 FAIL
exact quote 3, paid 3 FROZEN OK
exact quote 3, paid 0 FROZEN FAIL
exact quote 3, paid 4 SUPPORT_FAILURE OK
disabled scalar ('view',) FAIL
disabled_keys scalar ('view',) FAIL
unexpected outcomes 5
```

## 5. 修复后回归

能力绑定（`round5/01-contract/compile_query.py`） 只在无动态派生、无待解锁的布局和额外请求时声明 `Board.closed_menu`。自定义 Board 默认不给保证。T99.2、T105 和 T106 都要求这一条件。仍然保留 T97 有限语言，可按已付前缀生成新请求。上述反例在两个预算上均退回 B2，见证仍按同一 T95 接口成功执行。由此排除了错误的不可行证书和错误的最优证书。

T95（`round5/engine/running.py`） 在精确价派发上按账户检查原额。接口同时对禁用字段、禁用原语与元素类型做检查，显式列表才能进入 JSON 协议。Python 的 `compare` 也不接受裸字符串，允许预先按键禁用未来动作。

另核验一处结算后风险。两项分母各自可序列化，相加后的精确分母可能超过解释器十进制位数限制。解释器的限制保持原样，过长值用十六进制字段无损返回。模拟可选诊断转换失败时仍要输出最终结算、状态和冻结结果。运行 `python3 -B -m acceptance.integration_audit --strict` 应得到以下记录。

```text
typed permissions, long rationals and final ledger on diagnostic failure OK
schedule comparisons 288 cut and omission bounds 126
locked padding 3 certified MISSING None None witness 3 OK
locked padding 12 certified MISSING None None witness 3 OK
exact quote 3, paid 3 FROZEN OK
exact quote 3, paid 0 SUPPORT_FAILURE OK
exact quote 3, paid 4 SUPPORT_FAILURE OK
disabled scalar rejected
disabled_keys scalar rejected
unexpected outcomes 0
```
