"""Run the preview in a fresh kernel; keep executed outputs outside version control."""
from __future__ import annotations

import os
import argparse
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

EXPERIMENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENT))
from preview import REPO_ROOT  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--notebook", default="00_dataset_preview.ipynb", choices=["00_dataset_preview.ipynb", "01_validation_dataset.ipynb"])
args = parser.parse_args()
source = EXPERIMENT / "notebook" / args.notebook
notebook = nbformat.read(source, as_version=4)
nbformat.validate(notebook)
destination = REPO_ROOT / "runs/e11-dataset-construction" / f"{source.stem}.executed.ipynb"
destination.parent.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("IPYTHONDIR", str(destination.parent / "ipython"))
os.environ.setdefault("JUPYTER_RUNTIME_DIR", str(destination.parent / "jupyter-runtime"))
client = NotebookClient(notebook, timeout=180, kernel_name="python3", resources={"metadata": {"path": str(EXPERIMENT / "notebook")}})
# Explicitly use this project's interpreter; do not install a global kernelspec.
client.km = client.create_kernel_manager()
client.km.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
client.execute()
nbformat.write(notebook, destination)
print(f"Fresh-kernel execution passed: {len(notebook.cells)} cells")
print(f"Executed notebook: {destination}")
