"""Round 5 research engine. Run from the round5 directory, using Python 3.12+."""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
# Round 4 is an independently reproducible collection of sibling scripts. Use
# the same module objects (in particular the exact types in physical.py).
_REFERENCE = str(_ROOT.parent / "round4")
if _REFERENCE not in sys.path:
    sys.path.insert(0, _REFERENCE)
# Keep local algorithms adjacent to their proofs in the numbered modules.
__path__.extend(
    str(_ROOT / p)
    for p in ("01-contract", "03-uncertainty", "04-applicability", "05-optimizer", "06-runtime")
)
