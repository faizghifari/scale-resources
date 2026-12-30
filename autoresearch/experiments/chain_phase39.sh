#!/bin/bash
# Phase 39: clean re-run of BOTH local register probes.
#
# chain_phase38's readiness gate polled `curl -s .../health` and broke on exit 0 --
# but curl without -f exits 0 on a 503, and llama-server answers /health with
# 503 {"status":"loading model"} while reading weights. Both probes therefore
# started firing before their model was up:
#     sealion    157/240 errors -> stood on 83  completions
#     qwen3_4b    56/240 errors -> stood on 184 completions
# Those survivors are not a random subset (they are whichever requests landed after
# loading finished), so both were quarantined as *.PARTIAL_503.json rather than
# reported. The gate here matches the READY PAYLOAD, not merely a response.
#
# The partials pointed in opposite directions and that is what makes a clean re-run
# worth the GPU hour: sealion 0.278 -> 0.811 (matching gpt-oss's 0.219 -> 0.805),
# qwen 0.245 -> 0.344 with a filter pass rate near 0.4. If that holds, SEA-LION is
# the viable local generator and Qwen3-4B is not -- which is the whole question the
# user asked when they said to test the models that could actually run at scale.
cd /home/haznitrama/scale-resources || exit 1
LOG=autoresearch/experiments/chain_phase39.log
PY=.venv/bin/python
BIN=autoresearch/exp/cache/llama.cpp/build/bin/llama-server
MODELS=autoresearch/exp/cache/models
say() { echo "[$(date -u +%H:%M:%S)] [p39] $*" | tee -a "$LOG"; }

say "waiting for any llama-server / training to clear"
while pgrep -f "llama-server" >/dev/null 2>&1 || pgrep -f "phase21_cirebonese|train.py" >/dev/null 2>&1; do
  sleep 20
done

probe() {  # label gguf
  local label=$1 gguf=$2
  if [ ! -s "$gguf" ]; then say "SKIP $label -- weights missing"; return 0; fi
  say "serving $label"
  nohup $BIN -m "$gguf" -np 8 -c 16384 --port 8080 --host 127.0.0.1 \
    > "autoresearch/experiments/llama_server_${label}_rerun.log" 2>&1 &
  local pid=$! ready="" i
  for i in $(seq 1 240); do
    if curl -sf http://127.0.0.1:8080/health 2>/dev/null | grep -q '"status":"ok"'; then ready=1; break; fi
    sleep 2
  done
  if [ -z "$ready" ]; then say "ABORT $label -- never reported ok"; kill $pid 2>/dev/null; return 1; fi
  say "$label ready after ~$((i*2))s, running probe"
  $PY autoresearch/experiments/phase37_register_probe.py \
    --backend local --model "$label" --label "$label" \
    --base-url http://127.0.0.1:8080/v1 --workers 4 \
    >> autoresearch/experiments/phase39_rerun.log 2>&1
  say "$label probe rc=$?"
  kill $pid 2>/dev/null; sleep 8
}

probe sealion   "$MODELS/Gemma-SEA-LION-v4.5-E2B-IT-Q8_0.gguf"
probe qwen3_4b  "$MODELS/Qwen3-4B-Instruct-2507-Q5_K_M.gguf"
say "PHASE39 COMPLETE -- clean local register probes; compare to gpt-oss 0.219 -> 0.805"
