#!/usr/bin/env python3
"""Prepare an immutable utility protocol, or execute a bounded inference tier."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utility_protocol import DEFAULT_CONFIG, freeze_manifest, load_config
from src.utility_inference import run_tier

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare", help="Save config/data/code fingerprints and prompt examples; no model calls")
    infer = sub.add_parser("infer")
    infer.add_argument("--tier", required=True)
    infer.add_argument("--max-requests", type=int, required=True, help="Hard HTTP-attempt ceiling for this invocation")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.command == "prepare":
        manifest = freeze_manifest(cfg)
        print(json.dumps({"protocol_id": manifest["protocol_id"], "status": manifest["status"], "items": {t:len(x) for t,x in manifest["selection"].items()}}, indent=2))
    else:
        if args.tier not in cfg["tiers"]:
            parser.error("Unknown tier; choose one of: " + ", ".join(cfg["tiers"]))
        if args.max_requests < 1:
            parser.error("--max-requests must be positive")
        print(json.dumps(run_tier(cfg, args.tier, args.max_requests), indent=2))

if __name__ == "__main__":
    main()
