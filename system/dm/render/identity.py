"""Protocol identity of two byte-checked renderer relocations.

E17 included the literal Python source digest in the protocol. Moving the
imports changed those bytes. Only the following verified source pairs share
their historical *protocol* ID. Edits invalidate the exception automatically.
Code manifests always hash the actual files. See tests/test_renderer.py.
"""

from hashlib import sha256
from pathlib import Path

# filename -> (relocated SHA-256, original SHA-256 at 03fe46d)
_EQUIVALENT = {
    "prompts.py": [
        "9baf960f068f2fec510a447a12718ee4d031ca682fdb0ccf3f0da0946aeeeaaa",
        "64463f57459c16b68cd6f2af833c595808b64574038e6fc91b0ef30366ae748c",
    ],
    "structures.py": [
        "dd9ab522f0d20ccf61bf6604afd439e8235d8f7e2de44d62f189e32247f0f833",
        "074e52890882f687ebe323e4b52718cbfcf5c71b6adc5ffc5e112033e5e56ef0",
    ],
}


def renderer_digest(path: Path) -> str:
    actual = sha256(path.read_bytes()).hexdigest()
    pair = _EQUIVALENT.get(path.name)
    return pair[1] if pair and pair[0] == actual else actual
