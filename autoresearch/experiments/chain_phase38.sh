#!/bin/bash
# Phase 38 (#74, local backends): does the register fix survive on the models that
# could actually generate at billion-token scale?
#
# gpt-oss-120b answered YES (register score 0.2185 -> 0.8046 from one prompt
# clause, filter pass rate 0.917 -> 0.975). But gpt-oss is hosted and priced out of
# billion-token generation, so the result only matters if it holds on a model we
# can run ourselves. This chain re-runs the identical paired probe against the
# local candidates.
#
# D013: llama-server takes the GPU, so this waits for training to finish first.
cd /home/haznitrama/scale-resources || exit 1
LOG=autoresearch/experiments/chain_phase38.log
PY=.venv/bin/python
BIN=autoresearch/exp/cache/llama.cpp/build/bin/llama-server
MODELS=autoresearch/exp/cache/models
say() { echo "[$(date -u +%H:%M:%S)] [p38] $*" | tee -a "$LOG"; }
busy() { for p in $(pgrep -f "$1" 2>/dev/null); do
    case "$(cat /proc/$p/comm 2>/dev/null)" in python|python3|python3.*) return 0 ;; esac; done; return 1; }

me=$$
for p in $(pgrep -x bash 2>/dev/null); do
  [ "$p" = "$me" ] && continue
  a1=$(tr '\0' '\n' < /proc/$p/cmdline 2>/dev/null | sed -n '2p')
  case "$(basename "$a1" 2>/dev/null)" in
    chain_phase35.sh|chain_phase38.sh) say "ABORT: another chain alive (pid $p)"; exit 1 ;;
  esac
done

say "waiting for the GPU to go quiet (phase35 training)"
while busy "phase21_cirebonese|train.py"; do sleep 60; done
say "GPU free"

probe() {  # label gguf
  local label=$1 gguf=$2
  if [ ! -s "$gguf" ]; then say "SKIP $label -- weights missing: $gguf"; return 0; fi
  say "serving $label"
  nohup $BIN -m "$gguf" -np 8 -c 16384 --port 8080 --host 127.0.0.1 \
    > "autoresearch/experiments/llama_server_$label.log" 2>&1 &
  local pid=$!
  # READINESS, fixed. The first version polled `curl -s .../health` and broke on
  # exit 0 -- but curl without -f exits 0 for a 503 too, and llama-server answers
  # /health with 503 {"status":"loading model"} while the weights are still being
  # read. So the probe started firing immediately and 157 of 240 SEA-LION requests
  # came back "503 Loading model". Match the READY PAYLOAD, not merely a response.
  local ready=""
  for i in $(seq 1 180); do
    if curl -sf http://127.0.0.1:8080/health 2>/dev/null | grep -q '"status":"ok"'; then
      ready=1; break
    fi
    sleep 2
  done
  if [ -z "$ready" ]; then
    say "ABORT $label -- server never reported status ok; see llama_server_$label.log"
    kill $pid 2>/dev/null; return 1
  fi
  say "$label reported ready after ~$((i*2))s"
  say "$label up, running probe"
  $PY autoresearch/experiments/phase37_register_probe.py \
    --backend local --model "$label" --label "$label" \
    --base-url http://127.0.0.1:8080/v1 --workers 4 \
    >> autoresearch/experiments/phase38.log 2>&1
  say "$label probe rc=$?"
  kill $pid 2>/dev/null; sleep 5
}

probe sealion "$MODELS/Gemma-SEA-LION-v4.5-E2B-IT-Q8_0.gguf"
probe qwen3_4b "$MODELS/Qwen3-4B-Instruct-2507-Q5_K_M.gguf"
say "PHASE38 COMPLETE -- compare register scores against gpt-oss 0.2185 -> 0.8046"
