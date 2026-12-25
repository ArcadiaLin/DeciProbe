"""Command-line composition root for offline acquisition."""

import argparse
import json
import logging
from pathlib import Path

import yaml

from system.dm.acquisition.engine import run


def main(argv=None):
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "collect", "verify", "freeze"))
    parser.add_argument("config", type=Path)
    parser.add_argument("--gpu", type=int, help="Override runtime.gpu without editing config")
    parser.add_argument("--port", type=int, help="Override runtime.port without editing config")
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text())
    if args.gpu is not None or args.port is not None:
        runtime = dict(config.get("runtime", {}))
        if args.gpu is not None:
            runtime["gpu"] = args.gpu
        if args.port is not None:
            runtime["port"] = args.port
        config = dict(config, runtime=runtime)
    result = run(config, args.command)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
