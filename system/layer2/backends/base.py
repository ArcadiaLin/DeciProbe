from typing import Protocol

from ...contracts import ActionSpec, Observation


class ExecutionBackend(Protocol):
    def execute(self, actions: tuple[ActionSpec, ...]) -> tuple[Observation, ...]: ...
