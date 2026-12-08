#!/usr/bin/env python3
"""Utility-only E15 analysis. Historical and current prompt cohorts are never mixed."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utility_protocol import DEFAULT_CONFIG, load_config
from src.utility_analysis import run_analysis
from src.utility_reporting import write_report

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--source", choices=["historical", "current"], default="historical")
    args = parser.parse_args()
    result = run_analysis(load_config(args.config), args.source)
    report = write_report(Path(result["output_dir"]))
    print(json.dumps({"report": str(report), "n_items": result["n_items"], "analysis_id": result["analysis_id"]}, indent=2))

if __name__ == "__main__":
    main()
