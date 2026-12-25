"""Read only locked policies and replay hosts. Test-time thresholding uses one tier."""

from __future__ import annotations

import numpy as np
from frames import check, file_id, frame, load_json, write_json
from no9 import NO9
from select_cal import CAL_LOCK, policies
from signals import decisions, raw_table
from spec import HERE, TASKS, WORK

FROZEN = WORK / "returns"
RESULT_LOCK = FROZEN / "lock.json"


def freeze(f, policy, raw):
    check(f.split == "test" and policy["task"] == f.task, "replay split")
    names = sorted(policy["calibration"])
    arrays = []
    offsets = [0]
    for name in names:
        for out in decisions(f, raw, policy["calibration"][name]):
            offsets.append(offsets[-1] + len(out))
            arrays.append(out)
    return {
        "names": np.array(names),
        "ids": np.concatenate(arrays),
        "offsets": np.array(offsets, dtype=np.int64),
    }


def decode(f, arrays):
    names = arrays["names"].tolist()
    ids = arrays["ids"]
    offsets = arrays["offsets"]
    count = len(f.rows)
    check(
        offsets[0] == 0 and offsets[-1] == len(ids) and len(offsets) == count * len(names) + 1,
        "offsets",
    )
    check(len(set(names)) == len(names) and np.all(np.diff(offsets) >= 0), "decode")
    return {
        name: [ids[offsets[k] : offsets[k + 1]] for k in range(i * count, (i + 1) * count)]
        for i, name in enumerate(names)
    }


def outputs(f):
    lock = load_json(RESULT_LOCK)
    p = FROZEN / f"{f.task}.npz"
    check(
        f.split == "test" and file_id(CAL_LOCK) == lock["choices"] and file_id(p) == lock[p.name],
        "frozen outputs changed",
    )
    with np.load(p, allow_pickle=False) as pack:
        return decode(f, pack)


def main():
    FROZEN.mkdir(exist_ok=False)
    choices = load_json(CAL_LOCK)
    for name, digest in choices.items():
        if name.endswith((".py", ".md")):
            check(digest == file_id(HERE / name), "selection code mismatch", name)
    narrow = load_json(NO9)
    check(
        narrow["cal"] == file_id(CAL_LOCK)
        and narrow["code"] == file_id(HERE / "no9.py")
        and narrow["declaration"] == file_id(HERE / "no9.md"),
        "three-tier lock",
    )
    lock = {
        "choices": file_id(CAL_LOCK),
        "freeze_outputs.py": file_id(HERE / "freeze_outputs.py"),
        "restricted": file_id(NO9),
    }
    for t in TASKS:
        policy = policies(t)
        f = frame(t, "test")
        arrays = freeze(f, policy, raw_table(f))
        dest = FROZEN / f"{t}.npz"
        np.savez_compressed(dest, **arrays)
        lock[dest.name] = file_id(dest)
        print(t, len(arrays["offsets"]) - 1, len(arrays["ids"]))
    write_json(RESULT_LOCK, lock)
    print("frozen", file_id(RESULT_LOCK))


if __name__ == "__main__":
    main()
