"""Run the documented exact checks independently in a clean process per script."""

import difflib
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    for suite in ("multi", "identify", "resources", "accept", "blind", "moments"):
        doc = suite if suite in ("multi", "identify", "resources") else "checks"
        sections = re.findall(r"```text\n(.*?)```", (HERE / f"{doc}.md").read_text(), re.DOTALL)
        if doc == "checks":
            expected = sections[("accept", "blind", "moments").index(suite)]
        else:
            expected = sections[-1]
        run = subprocess.run(
            [sys.executable, "-B", "-E", f"{suite}.py"],
            check=False,
            cwd=HERE,
            text=True,
            capture_output=True,
        )
        if run.returncode or run.stderr:
            raise SystemExit(f"{suite} failed\n{run.stdout}{run.stderr}")
        # multi.py records the local Python version as the first line.
        if suite == "multi":
            expected = expected.replace("Python 3.13.5\n", f"Python {sys.version.split()[0]}\n", 1)
        if run.stdout != expected:
            raise SystemExit(
                "".join(
                    difflib.unified_diff(
                        expected.splitlines(True), run.stdout.splitlines(True), doc, suite
                    )
                )
            )
        print(suite, "OK", len(run.stdout.splitlines()), "lines")


if __name__ == "__main__":
    main()
