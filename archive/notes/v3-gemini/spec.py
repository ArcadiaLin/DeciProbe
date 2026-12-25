"""Frozen pilot scope. No credentials, labels, serving or paid calls here."""

from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = Path("runs/v3-gemini-teacher-20261225-a1")
SOURCE = Path("runs/main4/workload-a-v1")
SURFACES = Path("runs/v3-unified-A-20261225-r1")
TASKS = (
    "movie_negative",
    "movie_opposite",
    "fever_supports",
    "fever_refutes",
    "ag_business",
    "esci_exact",
    "esci_irrelevant",
    "esci_complement",
    "dblp_scholar",
    "amazon_google",
    "eurlex_100148",
)
MODELS = ("gemini-decision-1", "gemini-decision-2")
N = 256
SEED = "v3-teacher-a1"
CALL_CAP = 5850
TOKEN_CAP = 5_000_000
ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/decisions"
BASELINE = "v3-20261225-A"
