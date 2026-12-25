from system.dm.records import ReplayBundle


class ReplayBackend:
    """Only the dispatcher owns this handle. An entire batch is checked before reveal."""

    def __init__(self, bundle: ReplayBundle):
        self._specs = {a.key: a for a in bundle.actions}
        self.__records = {o.key: o for o in bundle.observations}
        if (
            len(self._specs) != len(bundle.actions)
            or len(self.__records) != len(bundle.observations)
            or self._specs.keys() != self.__records.keys()
        ):
            raise ValueError("missing or duplicate replay records")
        self._used = set()

    def execute(self, actions):
        keys = [a.key for a in actions]
        if len(set(keys)) != len(keys) or any(
            self._specs.get(a.key) != a or a.key in self._used for a in actions
        ):
            raise PermissionError("unknown, altered or already dispatched action")
        self._used.update(keys)
        return tuple(self.__records[k] for k in keys)

    def read(self, key):
        if key not in self._used:
            raise PermissionError("undispatched action")
        return self.__records[key]
