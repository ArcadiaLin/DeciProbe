#!/usr/bin/env python3
"""Render utility-only reports from completed, source-separated analysis artifacts."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utility_protocol import DEFAULT_CONFIG, load_config, resolve
from src.utility_reporting import write_report

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--source", choices=["historical", "current"], default="historical")
    args = parser.parse_args()
    cfg = load_config(args.config)
    print(write_report(resolve(cfg["paths"]["run_dir"]) / args.source))

if __name__ == "__main__":
    main()
