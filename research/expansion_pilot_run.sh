#!/usr/bin/env bash
# min/ace/bug generator pilot on taco GPUs 4-7 (2026-11-09).
# usage (inside the faiz container):  bash expansion_pilot_run.sh untuned
#                                     bash expansion_pilot_run.sh tuned <lang>
# Server + sampler settings are the Balinese production ones (ban_gap_run.sh):
# Q5_K_M base, -c 16384 --parallel 8, temp 0.9, repeat-penalty 1.1, max 512.
# The ONLY difference between arms is --lora. Per-item seeds derive from `i`,
# which is shared by all three bundles, so arms are paired per exemplar.
set -u
ARM=$1; LANGS=${2:-"min ace bug"}
GEN=/root/gen
M=/root/models/bakeoff/Llama-SEA-LION-v3-8B-IT-Q5_K_M.gguf
LOG=$GEN/expansion_pilot.log
GPUS="4 5 6 7"; PB=9004
echo "[$(date -u +%FT%TZ)] start arm=$ARM langs=$LANGS" >> $LOG

stop_servers() {   # ours only: match exe path, never pkill -f (other builds on GPUs 0-3)
  for p in $(ls /proc | grep -E "^[0-9]+$"); do
    exe=$(readlink /proc/$p/exe 2>/dev/null) || continue
    [ "$exe" = /root/llama.cpp/build/bin/llama-server ] && kill "$p"
  done
  sleep 15
}

start_servers() {  # $1 = optional lora gguf
  stop_servers
  ports=""; i=0
  for g in $GPUS; do
    port=$((PB + i))
    CUDA_VISIBLE_DEVICES=$g nohup /root/llama.cpp/build/bin/llama-server \
      -m "$M" ${1:+--lora "$1"} --host 127.0.0.1 --port $port -ngl 999 -c 16384 \
      --parallel 8 -b 2048 -ub 512 -fit off > $GEN/srv_pilot_$port.log 2>&1 &
    ports="${ports:+$ports,}$port"; i=$((i+1))
  done
  for t in $(seq 1 120); do
    n=0
    for p in ${ports//,/ }; do curl -s -m 3 "http://127.0.0.1:$p/health" | grep -q ok && n=$((n+1)); done
    [ "$n" -eq "$i" ] && break; sleep 10
  done
  echo "[$(date -u +%FT%TZ)] servers ready $n/$i lora=${1:-none}" >> $LOG
  [ "$n" -eq "$i" ]
}

gen() {  # lang
  local out=$GEN/pilot_${1}_${ARM}
  python3 $GEN/taco_generate.py --bundle $GEN/bundles_pilot/${1}_pilot_p0_r2_n1000.jsonl.gz \
    --outdir $out --servers "$ports" --workers-per-server 8 \
    --target-tokens 500000000 --passes 1 --temperature 0.9 --repeat-penalty 1.1 \
    --max-tokens 512 --shard-size 5000 >> $GEN/pilot_${1}_${ARM}_gen.log 2>&1
  echo "[$(date -u +%FT%TZ)] $1 $ARM exit=$?" >> $LOG
  touch $GEN/pilot_${1}_${ARM}.finished
}

if [ "$ARM" = untuned ]; then
  start_servers || { echo "ABORT servers" >> $LOG; exit 1; }
  for l in $LANGS; do gen $l; done
else
  for l in $LANGS; do
    start_servers /root/models/bakeoff/${l}-llama-lora-f16.gguf || { echo "ABORT servers $l" >> $LOG; continue; }
    gen $l
  done
fi
stop_servers
echo "[$(date -u +%FT%TZ)] done arm=$ARM" >> $LOG
