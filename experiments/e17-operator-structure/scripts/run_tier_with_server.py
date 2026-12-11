#!/usr/bin/env python3
"""Run one E17 collection phase with a temporary SGLang container."""
import argparse
import json
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP_DIR))
from src import slices as SL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", required=True)
    parser.add_argument("--config", type=Path, default=EXP_DIR / "config/default.yaml")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--structures", help="Optional comma-separated P2 structure IDs")
    parser.add_argument("--tasks", help="Optional comma-separated P2 task IDs")
    args = parser.parse_args()
    if args.probe and (args.structures or args.tasks):
        parser.error("--structures and --tasks apply to P2 collection")
    cfg = SL.load_config(args.config)
    SL.check_protocol(cfg)
    model = cfg["models"][args.tier]
    server = cfg["serving"]
    port = str(model["port"])
    model_dir = model["model_dir"]
    device = ",".join(map(str, model["gpu_ids"]))
    cid = subprocess.check_output([
        "docker", "run", "--rm", "-d", "--name", f"e17-{args.tier}", "--gpus", f'"device={device}"',
        "--network", "host", "--ipc", "host", "--shm-size", "16g",
        "-v", f"{model_dir}:{model_dir}:ro", server["image_digest"],
        "python3", "-m", "sglang.launch_server", "--model-path", model_dir,
        "--served-model-name", model["model_id"], "--host", "127.0.0.1", "--port", port,
        "--tp-size", str(model["tp"]), *server["common_args"],
    ], text=True).strip()
    def terminate(_signum, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, terminate)
    try:
        client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            try:
                with client.open(f"http://127.0.0.1:{port}/model_info", timeout=3) as response:
                    if Path(json.load(response)["model_path"]).name == Path(model_dir).name:
                        break
            except (urllib.error.URLError, TimeoutError):
                pass
            if subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", cid],
                              capture_output=True, text=True).stdout.strip() != "true":
                raise RuntimeError("E17 model server exited during startup")
            time.sleep(3)
        else:
            raise TimeoutError("E17 model server startup timed out")
        script = "probe_primitives.py" if args.probe else "run_e17_ops.py"
        cmd = [sys.executable, str(EXP_DIR / "scripts" / script), "--config", str(args.config),
               "--tier", args.tier]
        if args.probe:
            cmd += ["--collect", "--analyze"]
        if args.structures:
            cmd += ["--structures", args.structures]
        if args.tasks:
            cmd += ["--tasks", args.tasks]
        subprocess.run(cmd, check=True)
    finally:
        subprocess.run(["docker", "stop", cid], check=True)


if __name__ == "__main__":
    main()
