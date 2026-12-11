#!/usr/bin/env bash
# Launch SGLang v0.5.22 triton server for one E16 tier, run non-BioDEX + BioDEX (100 -> 250), and always clean up GPU.
set -euo pipefail

TIER="$1"
GPU_ID="$2"
PORT="$3"
MEM_FRAC="$4"
CONC="$5"
BIODEX_MAX="${6:-250}"
CONFIG="${7:-experiments/e16-bucket-criteria/config/active_e02_semceb.yaml}"

PY="experiments/semstats-semceb-sf1000/.venv/bin/python"
IMG="lmsysorg/sglang@sha256:e3a4f06001a29542fc4a8638536d9ffc5eb9c9942b08603c09b19a56eae4a1ae"
CONTAINER="e16-${TIER}"

case "$TIER" in
  tdec_0p8b) MODEL_ID="T-Decision-1-0.8B" ;;
  tdec_2b)   MODEL_ID="T-Decision-1-2B" ;;
  tdec_4b)   MODEL_ID="T-Decision-1-4B" ;;
  tdec_9b)   MODEL_ID="T-Decision-1-9B" ;;
  tdec_27b)  MODEL_ID="T-Decision-1-27B" ;;
  *) echo "Unknown tier: $TIER" >&2; exit 1 ;;
esac
MODEL_DIR="/srv/models/t-tech/${MODEL_ID}"

cleanup() {
  echo "[${TIER}] Cleaning up container ${CONTAINER} on GPU ${GPU_ID}..."
  docker rm -f "${CONTAINER}" >/dev/null 2>&1 || true
}
trap cleanup EXIT

docker rm -f "${CONTAINER}" >/dev/null 2>&1 || true

echo "[${TIER}] Starting ${MODEL_ID} on GPU ${GPU_ID} port ${PORT} (mem_frac=${MEM_FRAC}, conc=${CONC})..."
T0=$(date +%s)
docker run -d --name "${CONTAINER}" --gpus "\"device=${GPU_ID}\"" \
  --network host --ipc host --shm-size 16g \
  -v /srv/models:/srv/models:ro "${IMG}" \
  python3 -m sglang.launch_server \
  --model-path "${MODEL_DIR}" \
  --served-model-name "${MODEL_ID}" \
  --host 127.0.0.1 --port "${PORT}" --tp-size 1 \
  --dtype bfloat16 --context-length 32768 --max-prefill-tokens 49152 \
  --mem-fraction-static "${MEM_FRAC}" \
  --attention-backend triton --disable-radix-cache --chunked-prefill-size -1 \
  --cuda-graph-backend-prefill disabled --cuda-graph-backend-decode disabled \
  --enable-metrics >/dev/null

# Wait for /model_info
"$PY" -c "
import time, urllib.request, json, sys
op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
url = 'http://127.0.0.1:${PORT}/model_info'
for _ in range(180):
    try:
        with op.open(url, timeout=5) as r:
            if json.loads(r.read().decode()):
                sys.exit(0)
    except Exception:
        time.sleep(3)
print('Timed out waiting for SGLang server', file=sys.stderr)
sys.exit(1)
"
T1=$(date +%s)
COLD_S=$((T1 - T0))
echo "[${TIER}] Server ready in ${COLD_S}s. Logging cold_start..."

"$PY" -c "
import json, pathlib
from datetime import datetime, timezone
p = pathlib.Path('runs/e16-bucket-criteria/active_e02_semceb/cost_ledger.jsonl')
p.parent.mkdir(parents=True, exist_ok=True)
rec = {
    'event_type': 'cold_start',
    'tier': '${TIER}',
    'model': '${MODEL_ID}',
    'tp': 1,
    'gpu_ids': [${GPU_ID}],
    'wall_sec': float(${COLD_S}),
    'gpu_card_sec': float(${COLD_S}),
    'mem_fraction_static': float(${MEM_FRAC}),
    'timestamp_utc': datetime.now(timezone.utc).isoformat(),
}
with p.open('a', encoding='utf-8') as f:
    f.write(json.dumps(rec) + '\n')
"

echo "[${TIER}] === Stage 1: Non-BioDEX (9 external + 12 SemCEB) ==="
"$PY" experiments/e16-bucket-criteria/scripts/run_e16_dm.py \
  --config "${CONFIG}" --tier "${TIER}" --port "${PORT}" --concurrency "${CONC}" \
  --exclude-tasks biodex_reaction

echo "[${TIER}] === Stage 2a: BioDEX nested_slice=100 ==="
"$PY" experiments/e16-bucket-criteria/scripts/run_e16_dm.py \
  --config "${CONFIG}" --tier "${TIER}" --port "${PORT}" --concurrency "${CONC}" \
  --tasks biodex_reaction --biodex-max-slice 100

if [ "${BIODEX_MAX}" = "250" ] || [ "${BIODEX_MAX}" = "1000" ]; then
  echo "[${TIER}] === Stage 2b: BioDEX nested_slice=${BIODEX_MAX} ==="
  "$PY" experiments/e16-bucket-criteria/scripts/run_e16_dm.py \
    --config "${CONFIG}" --tier "${TIER}" --port "${PORT}" --concurrency "${CONC}" \
    --tasks biodex_reaction --biodex-max-slice "${BIODEX_MAX}"
fi

echo "[${TIER}] ALL STAGES COMPLETE!"
