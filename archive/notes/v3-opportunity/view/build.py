"""Pack the review into one local HTML file. No external services or JS dependencies."""

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
HASHES = json.loads((DATA / "checksums.json").read_text())["tables"]


def table(name, cols, keep=lambda r: True):
    p = DATA / (name + ".csv")
    assert hashlib.sha256(p.read_bytes()).hexdigest() == HASHES[p.name]

    def val(x):
        if x == "":
            return None
        if x in ("True", "False"):
            return x == "True"
        try:
            return float(x)
        except ValueError:
            return x

    with p.open() as f:
        return [{k: val(r[k]) for k in cols.split()} for r in csv.DictReader(f) if keep(r)]


def main():
    results = {
        "route": table(
            "routing",
            "cell grades order weight ref_best_tier ref_vs_best ref_room ref_regret gold_vs_best gold_vs_ref_champ on_ref_max_vs_locked conflict tasks",
        ),
        "plans": table(
            "C_value",
            "task source case prior selected_program base_program test_winner G G_hat R R_base net net_gold win_eta win_repair above_best_baseline tested eligible n",
            lambda r: r["pool"] == "all",
        ),
        "laws": table(
            "C_common", "task case G p1_min_lo p5_min_lo p10_min_lo p100_min_lo max_hi unknown"
        ),
        "pairs": table(
            "C_tests",
            "task case contrast d first second pred_margin difference gold_diff unknown lo hi lower_k upper_unique strict_upper_unique worst_risk4 lower_share upper_share paid reveal_for_strict",
            lambda r: not r["contrast"].startswith("quality"),
        ),
        "cost": table(
            "robust",
            "task n full_ref_ns guaranteed_direct_ns direct_room_vs_ref logical_room_vs_ref logical_room_vs_cheap direct_residual_50 direct_residual_70 direct_residual_90",
        ),
        "joint": table(
            "reach",
            "task case status loss_floor epsilon infeasible static_witness",
            lambda r: r["case"] == "joint",
        ),
        "qual": table(
            "C_quality",
            "task case n pick_met pick_predicted pick_loss epsilon",
            lambda r: r["pool"] == "all" and r["case"] != "joint",
        ),
        "A": table(
            "A_value",
            "task cell case comparison selected_program base_program G R net net_gold above_best_baseline win_eta win_repair",
            lambda r: r["pool"] == "all",
        ),
    }
    template = (ROOT / "view/report.html").read_text()
    packed = json.dumps(
        results, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).replace("</", "<\\/")
    assert template.count("/*PAYLOAD*/") == 1
    (ROOT / "index.html").write_text(template.replace("/*PAYLOAD*/", packed))


if __name__ == "__main__":
    main()
