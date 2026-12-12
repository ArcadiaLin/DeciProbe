"""Explicit registry: no dynamic imports from configuration."""

from pathlib import Path


class Registry:
    def __init__(self):
        self.factories = {}

    def register(self, name, factory):
        if name in self.factories:
            raise ValueError(name)
        self.factories[name] = factory
        return self

    def build(self, spec):
        if isinstance(spec, str):
            spec = {"name": spec}
        if not isinstance(spec, dict):
            return spec
        params = dict(spec)
        if "name" not in params:
            return params
        factory = self.factories[params.pop("name")]
        for k, v in params.items():
            if isinstance(v, dict) and "name" in v:
                params[k] = self.build(v)
        return factory(**params)

    def from_yaml(self, path):
        import yaml

        config = yaml.safe_load(Path(path).read_text())
        return {slot: self.build(spec) for slot, spec in config.items()}
