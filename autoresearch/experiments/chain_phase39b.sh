#!/bin/bash
# Phase 39b: clean Qwen3-4B register probe.
#
# Split from the sealion re-run because two chain_phase39 instances ended up alive at
# once -- the first had already advanced past its wait loop when chain38 finished, so
# the replacement I launched would have re-run sealion redundantly and raced for the
# card. The sealion re-run is handled by the surviving chain; this does qwen only.
#
# The partial qwen run (184/240, contaminated by the same 503-during-load bug) showed
# register 0.245 -> 0.344 and a filter pass rate near 0.4, against sealion's
# 0.278 -> 0.811 at pass 0.78-0.81 and gpt-oss's 0.219 -> 0.805 at pass 0.92-0.98.
# If that holds on a clean run, Qwen3-4B is not a viable Cirebonese generator and
# SEA-LION is -- the actual answer to "which local model could generate at scale".
cd /home/haznitrama/scale-resources || exit 1
LOG=autoresearch/experiments/chain_phase39.log
PY=.venv/bin/python
BIN=autoresearch/exp/cache/llama.cpp/build/bin/llama-server
GGUF=autoresearch/exp/cache/models/Qwen3-4B-Instruct-2507-Q5_K_M.gguf
say() { echo "[$(date -u +%H:%M:%S)] [p39b] $*" | tee -a "$LOG"; }

say "waiting for the sealion probe and its server to clear"
while pgrep -f "llama-server" >/dev/null 2>&1 \
   || pgrep -f "phase37_register_probe" >/dev/null 2>&1 \
   || pgrep -f "phase21_cirebonese|train.py" >/dev/null 2>&1; do
  sleep 20
done
say "GPU free"

say "serving qwen3_4b"
nohup $BIN -m "$GGUF" -np 8 -c 16384 --port 8080 --host 127.0.0.1 \
  > autoresearch/experiments/llama_server_qwen3_4b_rerun.log 2>&1 &
pid=$!
ready=""
for i in $(seq 1 240); do
  if curl -sf http://127.0.0.1:8080/health 2>/dev/null | grep -q '"status":"ok"'; then ready=1; break; fi
  sleep 2
done
if [ -z "$ready" ]; then say "ABORT: qwen server never reported ok"; kill $pid 2>/dev/null; exit 1; fi
say "qwen3_4b ready after ~$((i*2))s, running probe"
$PY autoresearch/experiments/phase37_register_probe.py \
  --backend local --model qwen3_4b --label qwen3_4b \
  --base-url http://127.0.0.1:8080/v1 --workers 4 \
  >> autoresearch/experiments/phase39_rerun.log 2>&1
say "qwen3_4b probe rc=$?"
kill $pid 2>/dev/null
say "PHASE39B COMPLETE"
