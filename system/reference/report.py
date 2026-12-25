"""A self-contained, script-free view of the same decisions printed by the CLI."""

from html import escape
from pathlib import Path

from .model import NS

FAMILIES = {
    "choice": "Scan or verify",
    "feedback": "Reuse a paid signal",
    "coverage": "Cover the domain",
}
CONTEXT = {
    "choice": (
        "A low-tier judgment gives x probability 0.70. A new item y has probability 0.50. "
        "A reference call costs 2."
    ),
    "feedback": (
        "After a hit on x, the two models give z probabilities 0.90 and 0.30. "
        "After a miss both give 0.10. They always give y 0.60."
    ),
    "coverage": (
        "Each direct scan costs 4. An ideal group test costs 2 and opens one time in four. "
        "Only logical coverage allows a closed group to skip verification."
    ),
}
REASONS = {
    "higher_model_value": "The alternative improves the modeled objective.",
    "incumbent_tied_or_better": "The current plan ties or beats the evaluated alternatives.",
    "protection": "The nominal choice fails the protection rule.",
    "hard_cap": "The alternative cannot reserve its required completion cost.",
    "search_limited": "Search stopped before all alternatives were priced.",
}


def _options(row):
    laws = tuple(row["options"][0]["estimates"])
    heading = "".join(f"<th>{escape(name)}<br>gain</th>" for name in laws)
    lines = []
    for i, option in enumerate(row["options"]):
        first = next(iter(option["estimates"].values()))
        gains = "".join(
            f'<td data-label="{escape(law)} gain">{v["expected_gain"]:.2f}</td>'
            if v
            else "<td>?</td>"
            for law, v in option["estimates"].items()
        )
        cost = f"{first['expected_remaining_gpu_s']:.2f}" if first else "?"
        tags = ["current"] if i == 0 else []
        tags += list(option["issues"])
        if option["protection"]:
            tags.append("protection fails")
        note = escape(" · ".join(tags).replace("_", " "))
        selected = ' class="selected"' if option["selected"] else ""
        lines.append(f"""
        <tr{selected}><th>{escape(option["program"])}<small>{note}</small></th>
        <td data-label="Next">{escape(option["request"])}</td>{gains}
        <td data-label="Est. cost">{cost}</td>
        <td data-label="Reserve">{option["reserve_ns"] / NS:g}</td></tr>""")
    return f"""<div class="scroll"><table>
        <thead><tr><th>Program</th><th>Next</th>{heading}<th>Est.<br>cost</th><th>Reserve</th></tr></thead>
        <tbody>{"".join(lines)}</tbody></table></div>"""


def _readout(probs):
    return f" · q = {probs[1]:g}" if len(probs) == 2 else ""


def _panel(row, index):
    calls = "".join(
        f"""<li><b>{escape(r["request"])}</b> · {escape(r["branch"])}{_readout(r["probabilities"])}
        <small>Held {r["reserved_ns"] / NS:g} · Paid {r["charged_ns"] / NS:g}</small></li>"""
        for r in row["trace"]
    )
    limit = "all" if row["limit"] is None else row["limit"]
    title = "Maximize admission gain" if row["objective"] == "max_gain" else "Minimize cost"
    eligibility = "reference only" if row["reference_only"] else "direct evidence"
    objective = escape(row["coverage"].replace("_", " "))
    reason = escape(REASONS.get(row["reason"], row["reason"]))
    if row["reason"] in ("higher_model_value", "protection"):
        nominal = next(option for option in row["options"] if option["nominal"])
        units = "GPU-s saved" if row["objective"] == "min_cost" else "gain"
        changes = ", ".join(
            f"{v['objective_delta']:+.2f} ({escape(law)} model)"
            for law, v in nominal["estimates"].items()
            if v is not None and v["objective_delta"] is not None
        )
        reason = f"{escape(row['nominal'])} vs current plan · {units} {changes}."
        if row["reason"] == "protection":
            reason += " Protection blocks this switch."
    omitted = f" {row['omitted']} alternatives omitted." if row["omitted"] else ""
    result = escape(", ".join(row["returned"]) or "∅")
    return f"""
    <article id="p{index}" aria-labelledby="l{index}">
      <h2>{title} <em> / {escape(row["case"])}</em></h2>
      <p>{CONTEXT[row["family"]]}</p>
      <p>{objective} · {eligibility} · LIMIT {limit} · FP loss {row["fp_loss"]:g}
      · {escape(row["risk"])} rule</p>
      <div class="actions">
        <div>Nominal<b>{escape(row["nominal"])}</b></div>
        <div>Protected<b>{escape(row["protected"])}</b></div>
        <div>Chosen<b>{escape(row["selected"])}</b></div>
      </div>
      <p class="reason">{reason}{omitted}</p>
      <h3>At decision time <span>{row["already_paid_ns"] / NS:g} of {row["cap_ns"] / NS:g} paid</span></h3>
      {_options(row)}
      <small>Gain is the expected final admission gain. Cost is the nominal remaining cost.
      Reserve includes mandatory follow-ups.</small>
      <h3>Executed path <span>{row["spent_ns"] / NS:g} of {row["cap_ns"] / NS:g} paid</span></h3>
      <ol>{calls}</ol>
      <p>Returned <b>{result}</b> · {escape(row["stop"].replace("_", " "))} · trace verified</p>
    </article>"""


def render(rows: list[dict]) -> str:
    inputs, menu, panels, selectors = [], [], [], []
    family = None
    for i, row in enumerate(rows):
        if row["family"] != family:
            family = row["family"]
            menu.append(f"<h3>{FAMILIES[family]}</h3>")
        checked = " checked" if i == 0 else ""
        inputs.append(f'<input type="radio" id="r{i}" name="example"{checked}>')
        menu.append(f'<label id="l{i}" for="r{i}">{escape(row["case"])}</label>')
        selectors.append(f"""
        #r{i}:checked ~ section #p{i} {{ display:block }}
        #r{i}:checked ~ nav #l{i} {{ background:#193e36; color:white }}
        #r{i}:focus-visible ~ nav #l{i} {{ outline:3px solid #cc6237 }}""")
        panels.append(_panel(row, i))
    css = Path(__file__).with_name("report.css").read_text(encoding="utf-8")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>DeciProbe · Next request</title>
<style>{css}{"".join(selectors)}</style></head>
<body><header><strong>DeciProbe <em>Reference</em></strong><span>Synthetic CPU replay</span></header>
<h1>Which request comes next?</h1>
<p>Choose a scenario to compare the plans. All prices are simulated GPU-seconds.</p>
<main>{"".join(inputs)}<nav aria-label="Scenarios">{"".join(menu)}</nav>
<section aria-label="Decision and receipts">{"".join(panels)}</section></main>
<footer>Fixed replay prices · Synthetic response models · No live measurements</footer>
</body></html>"""
