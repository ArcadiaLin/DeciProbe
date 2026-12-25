"""Keep plans independent of historical runners, experiment data and evaluation labels."""

import ast
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# These are import directions, not prescribed stages of a query.
ALLOWED = {
    "contract": set(),
    "dm": set(),
    "physical": {"contract", "dm"},
    "statistics": {"contract", "dm", "physical"},
    "execution": {"contract", "dm", "physical", "statistics"},
    "optimizer": {"contract", "dm", "physical", "statistics", "execution"},
    "reference": {"contract", "dm"},
    "acquisition": {"dm"},
    "__main__": {"reference", "optimizer"},
    "__init__": set(),
}


def imports(path, package):
    for node in ast.walk(ast.parse(path.read_bytes())):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = importlib.util.resolve_name("." * node.level + (node.module or ""), package)
            yield from (f"{module}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Call) and node.args:
            name = getattr(node.func, "attr", getattr(node.func, "id", None))
            arg = node.args[0]
            if name in ("import_module", "__import__") and isinstance(arg, ast.Constant):
                yield arg.value


def test_dependency_direction():
    for path in sorted((ROOT / "system").rglob("*.py")):
        rel = path.relative_to(ROOT).with_suffix("")
        package = ".".join(rel.parent.parts)
        owner = rel.parts[1]
        assert owner in ALLOWED, rel
        for name in imports(path, package):
            root, _, tail = name.partition(".")
            assert root not in {"eval", "experiments", "tests", "archive", "tmps"}, (rel, name)
            if root == "system" and tail:
                target = tail.partition(".")[0]
                assert target in ALLOWED[owner] | {owner}, (rel, name)


def test_current_hosts_do_not_import_retired_runners():
    for folder in ("experiments", "eval"):
        for path in sorted((ROOT / folder).rglob("*.py")):
            package = ".".join(path.relative_to(ROOT).parent.parts)
            for name in imports(path, package):
                root, _, tail = name.partition(".")
                child = tail.partition(".")[0]
                if root == "system":
                    assert child in ALLOWED, (path, name)
                elif root == "experiments":
                    assert child in {
                        "calibration",
                        "workloads",
                        "mechanisms",
                        "unified",
                        "diagnostics",
                    }, (path, name)
