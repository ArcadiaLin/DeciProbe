"""One synthetic handoff end to end. The engine process sees one public query
and the receipts it requests. No files, data services or materialized replay.
"""

import asyncio
import json
import subprocess
import sys
from copy import deepcopy
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = (sys.executable, "-B", "-E", "-m")


def public_template():
    """Source host. Only the count-based query crosses into the planning process."""
    cmd = (*PY, "engine.calibration_export")
    pairs = subprocess.check_output((*cmd, "--sample"), cwd=ROOT, timeout=20)
    return json.loads(subprocess.check_output(cmd, input=pairs, cwd=ROOT, timeout=20))


async def interact(doc, serve):
    """Client for the documented JSONL protocol. Never preload future responses."""
    pipe = asyncio.subprocess.PIPE
    proc = await asyncio.create_subprocess_exec(
        *PY, "engine", "run", "--compact", cwd=ROOT, stdin=pipe, stdout=pipe
    )

    async def write(value):
        proc.stdin.write((json.dumps(value) + "\n").encode())
        await proc.stdin.drain()

    try:
        async with asyncio.timeout(20):
            await write(doc)
            first = json.loads(await proc.stdout.readline())
            assert first.keys() == {"planning"}
            plan = first["planning"]
            end = None
            if plan["ready"]:
                while True:
                    msg = json.loads(await proc.stdout.readline())
                    if msg.keys() == {"execution"}:
                        end = msg["execution"]
                        break
                    assert msg.keys() == {"dispatch"}
                    ticket = msg["dispatch"]
                    reads, paid = serve(ticket)
                    await write({"ticket": ticket, "reads": reads, "bill": paid})
            proc.stdin.close()
            assert not await proc.stdout.read()
            assert await proc.wait() == 0
            return plan, end
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()


async def check(base, budget, k, first, *, change="", expected):
    d = deepcopy(base)
    d["query"]["budget"]["caps"]["exec"] = budget
    d["query"]["k"] = k
    if change == "direct":
        d["query"]["coverage"][0]["kind"] = "direct"
    elif change == "no-data":
        d["target"].pop("calibration")
    elif change == "no-sla":
        d["device"].pop("guaranteed")

    # Only this fixture knows the synthetic layout. Derive charges independently.
    requests = []
    waves = []
    spent = 0

    def serve(t):
        nonlocal spent
        assert t["scope"] == "calibrated-gates" and t["protocol"] == "toy-v1"
        assert t["version"] == "sim-v1" and t["turn"] == len(requests)
        assert t["keys"] and t["turn"] < 6
        width = len(t["keys"])
        cost = 0
        reads = []
        for key, members in zip(t["keys"], t["members"], strict=True):
            if key.startswith("S2"):
                assert key in ("S2.0.L.0.1", "S2.0.L.2.3") and width == 1
                assert members == [int(x) for x in key.split(".")[-2:]]
                assert t["gates"] == [["1/2", "1/2"]]
                raw = [0, 0, 1, 0]
                if first == "missed":
                    raw = [1, 0, 0, 0]
                elif members[0] == 0:
                    raw = {"closed": [1, 0, 0, 0], "failed": [], "second": raw}[first]
                reads.append(raw)
                cost += 3
            else:
                (i,) = members
                assert key == f"S0.0.{i}" and 0 <= i <= 3 and width in (1, 2)
                assert not t["gates"]
                reads.append([int(i in (1, 3))])
                cost += (3, 9, 9, 3)[i] if width == 1 else 5
        paid = {"part": 0, "exec": cost, "tune": 0, "audit": 0}
        assert t["bill"] == paid and spent + cost <= budget
        spent += cost
        waves.append("+".join(t["keys"]))
        requests.append(t)
        return reads, paid

    plan, end = await interact(d, serve)
    row = f"B={budget} K={k} {change or first}"
    if isinstance(expected, str):
        assert not requests and end is None and not plan["ready"]
        assert plan["status"] == expected
        print(row, plan["basis"], plan["status"], "no dispatch")
        return None
    assert plan["status"] == "OPTIMAL" and plan["static_execution"]
    assert plan["baseline"] == 16 and plan["lower"] == plan["upper"]
    prediction = plan["predicted"]
    (ticket,) = prediction["tickets"]
    limit = ticket["reserve"]
    assert Fraction(prediction["mean_loss_upper"]) <= Fraction(1, 16)
    assert Fraction(plan["upper"]) == Fraction(prediction["mean_cost_upper"])
    assert spent <= limit <= budget and end["status"] == "FROZEN"
    assert end["spent"] == {"part": 0, "exec": spent, "tune": 0, "audit": 0}
    assert end["owed"] == [] and end["trace_mode"] == "compact"
    assert (limit, spent, end["frozen"]) == expected
    if first == "missed":
        assert end["quality"]["reference_regret_interval"] == ["0", "1"]
        assert end["quality"]["known_reference_count"] == 0
    print(row, f"reserve={limit} paid={spent}", "->".join(waves), end["frozen"])
    return requests


async def main():
    # One input file is reused. Counterfactuals alter only the named condition.
    base = public_template()
    await check(base, 15, 1, "closed", expected="HARD_INFEASIBLE")
    await check(base, 22, 1, "closed", expected=(16, 16, [1]))
    close = await check(base, 23, 1, "closed", expected=(23, 9, [3]))
    fail = await check(base, 23, 1, "failed", expected=(23, 23, [1]))
    single = await check(base, 23, 1, "second", expected=(23, 22, [1]))
    loose = await check(base, 25, 1, "second", expected=(25, 18, [1]))
    missed = await check(base, 23, 1, "missed", expected=(23, 6, []))
    assert close[:2] == missed and close[0] == fail[0] == single[0]
    assert single[:2] == loose[:2]
    await check(base, 26, 1, "failed", expected=(26, 19, [1]))
    await check(base, 26, 2, "failed", expected=(16, 16, [1, 3]))
    for change in ("direct", "no-data"):
        await check(base, 26, 1, "failed", change=change, expected=(16, 16, [1]))
    await check(base, 26, 1, "failed", change="no-sla", expected="MISSING")


if __name__ == "__main__":
    asyncio.run(main())
