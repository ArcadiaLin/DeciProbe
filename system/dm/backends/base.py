from typing import Protocol

from system.dm.records import ActionSpec, Observation


class ExecutionBackend(Protocol):
    def execute(self, actions: tuple[ActionSpec, ...]) -> tuple[Observation, ...]: ...
