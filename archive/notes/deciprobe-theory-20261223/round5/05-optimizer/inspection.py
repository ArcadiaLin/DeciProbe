"""Optional, separately metered root-value comparisons for a completed T97 graph."""

from time import process_time_ns

from physical import Missing, count

from .contract import Denied
from .explain import _move, _move_trials, _score_trial
from .solve import Decision
from .workflow import _Expired, _planning_cpu


class Inspection:
    """One root report and one execution report. No device calls or policy changes."""

    def __init__(self, report, *, steps=None, cpu_ms=None):
        self.steps = None if steps is None else count(steps)
        self.cpu_ms = None if cpu_ms is None else count(cpu_ms)
        self.started = self.cpu_ns = self.completed = self.prefixes = 0
        self.root = {}
        self.decision = d = report.result
        self.status = "COMPLETE"
        self.reason = ""
        if not isinstance(d, Decision):
            self.reason = "a finite T97 decision is required"
        elif not d.graph.complete:
            self.reason = "incomplete graph, alternative values are unknown"
        elif d.goal is None or not report.ready:
            self.reason = "no executable plan with a fixed criterion"
        if self.reason:
            self.status = "UNAVAILABLE"

    def _summary(self):
        return {
            "scope": "one original root score per constrained move, all lottery tickets share the prefix",
            "status": self.status,
            "reason": self.reason,
            "step_cap": self.steps,
            "cpu_ms_cap": self.cpu_ms,
            "started": self.started,
            "completed": self.completed,
            "completed_prefixes": self.prefixes,
            "cpu_ns": self.cpu_ns,
        }

    def _fill(self, obj, history):
        obj["comparisons_complete"] = False
        values = obj["if_required_from_start"] = []
        for a, trial in _move_trials(self.decision, history):
            if self.steps is not None and self.started >= self.steps:
                self.status = "STEP_LIMIT"
                return
            self.started += 1
            _, status, scores = _score_trial(self.decision, a, trial)
            values.append({"action": _move(a), "status": status, "root_scores": scores})
            self.completed += 1
        obj["comparisons_complete"] = True
        self.prefixes += 1

    def _run(self, entries):
        if self.status != "COMPLETE":
            return
        start = process_time_ns()
        try:
            remaining = None
            if self.cpu_ms is not None:
                remaining = max(0, self.cpu_ms * 1_000_000 - self.cpu_ns) / 1_000_000
            with _planning_cpu(remaining):
                for obj, history in entries:
                    self._fill(obj, history)
                    if self.status != "COMPLETE":
                        break
        except _Expired:
            self.status = "CPU_LIMIT"
        except Missing as error:
            self.status, self.reason = "UNAVAILABLE", str(error)
        except (ArithmeticError, Denied, KeyError, RecursionError, TypeError, ValueError) as error:
            # This work has no role in the already-verified choice or in settlement.
            self.status, self.reason = "DIAGNOSTIC_ERROR", type(error).__name__
        finally:
            self.cpu_ns += process_time_ns() - start

    def planning(self, info):
        """Populate the initial choices once. Reuse this exact result after settlement."""
        self._run(((self.root, ()),))
        if self.root:
            info.setdefault("initial", {}).update(self.root)
        info["resolution"] = self._summary()

    def execution(self, data, outcome):
        """Only accepted prefixes are inspected. A bad receipt creates no successor."""
        if self.root:
            steps = data["steps"]
            if steps:
                steps[0]["before"].update(self.root)
            elif "terminal" in data:
                data["terminal"].update(self.root)

            def more():
                history = outcome.frame.state.history
                for i, row in enumerate(steps[1:], 1):
                    yield row["before"], history[:i]
                if steps and "terminal" in data:
                    yield data["terminal"], history

            if len(steps) > 1 or (steps and "terminal" in data):
                self._run(more())
        data["resolution"] = self._summary()
