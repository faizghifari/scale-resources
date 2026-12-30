#!/usr/bin/env bash
# Expansion production, ONE language at a time on ALL taco GPUs (2026-11-10).
# Replaces the three per-language production stages of expansion_lang_chain.sh
# (user: "utilize all 8 GPUs; focus on 1 language until ban/cbn scale, then the next").
#
#   docker exec -d faiz setsid bash /root/gen/expansion_focus.sh
#
# Order: /root/gen/expansion_queue.txt, one language per line, re-read before each
# language starts -- edit it to reorder without touching this script. A language is
# skipped if it has <lang>_prod.finished, or its decision is not LAUNCH.
# Output goes to the SAME /root/gen/<lang>_prod_<winner>/ directories as the chain:
# taco_generate.py resumes by prompt index and counts existing shards toward the
# est-token target below, so nothing already generated is redone.
# Target (est tokens, whole <lang>_prod dir) is read from /root/gen/expansion_target.txt
# before every run (default 500M, 2026-11-10). Bundles per language: full (i < 1,421,720),
# then ext2 (387,268 extra cbn-FineWeb exemplars) if the target is not yet reached;
# the ext2 step waits for /root/gen/bundles_ext2/unpack.ok.
# GPUs already holding >2 GB at server start (e.g. the Qwen server on 0-3 if it is
# restarted) are left alone. Kills only the llama-servers it started.
set -u
GEN=/root/gen; LOG=$GEN/expansion_chain.log; Q=$GEN/expansion_queue.txt
PY=/root/venv-train/bin/python
BASE_Q=/root/models/bakeoff/Llama-SEA-LION-v3-8B-IT-Q5_K_M.gguf
PORT0=9010
log() { echo "[$(date -u +%FT%TZ)] focus $*" >> $LOG; }
SRV_PIDS=""; PORTS=""
stop_mine() { for p in $SRV_PIDS; do kill "$p" 2>/dev/null; done; sleep 15; SRV_PIDS=""; }
trap 'stop_mine' EXIT

start_all() {  # lora-or-empty ; sets PORTS to the GPUs actually started
  PORTS=""
  for g in $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
             | awk -F', ' '$2 < 2048 {print $1}'); do
    p=$((PORT0+g))
    CUDA_VISIBLE_DEVICES=$g nohup /root/llama.cpp/build/bin/llama-server -m "$BASE_Q" ${1:+--lora "$1"} \
      --host 127.0.0.1 --port $p -ngl 999 -c 16384 --parallel 8 -b 2048 -ub 512 -fit off \
      > $GEN/srv_focus_$p.log 2>&1 &
    SRV_PIDS="$SRV_PIDS $!"; PORTS="$PORTS,$p"
  done
  PORTS=${PORTS#,}
}
ready() {  # all of $PORTS healthy within 20 min
  [ -n "$PORTS" ] || return 1
  for t in $(seq 1 120); do
    n=0; k=0
    for p in ${PORTS//,/ }; do k=$((k+1)); curl -s -m 3 "http://127.0.0.1:$p/health" | grep -q ok && n=$((n+1)); done
    [ "$n" -eq "$k" ] && return 0; sleep 10
  done
  return 1
}
next_lang() {
  for L in $(grep -oE '^[a-z]+' $Q 2>/dev/null); do
    [ -f $GEN/${L}_prod.finished ] && continue
    [ -f $GEN/decision_$L.json ] || continue
    [ "$($PY -c "import json;print(json.load(open('$GEN/decision_$L.json'))['verdict'])")" = LAUNCH ] || continue
    echo $L; return
  done
}

log "start queue=[$(tr '\n' ' ' < $Q 2>/dev/null)]"
while :; do
  L=$(next_lang); [ -z "$L" ] && { log "queue done"; break; }
  WIN=$($PY -c "import json;print(json.load(open('$GEN/decision_$L.json'))['winner'])")
  LORA=""; [ "$WIN" = tuned ] && LORA=/root/models/bakeoff/$L-llama-lora-f16.gguf
  PROD=$GEN/${L}_prod_$WIN
  start_all "$LORA"
  for B in full ext2; do
    [ "$B" = ext2 ] && until [ -f $GEN/bundles_ext2/unpack.ok ]; do sleep 300; done
    for run in 1 2 3 4 5 6; do
      ready || { log "$L servers not ready (run $run) ports=$PORTS"; stop_mine; sleep 60; start_all "$LORA"; continue; }
      TARGET=$(cat $GEN/expansion_target.txt 2>/dev/null || echo 500000000)
      before=$(cat $PROD/shard_*.jsonl 2>/dev/null | wc -l)
      log "$L $B run $run servers=$PORTS lora=${LORA:-none} target=$TARGET lines_before=$before"
      python3 $GEN/taco_generate.py --bundle $GEN/bundles_$B/${L}_p0_r2_$B.jsonl.gz \
        --outdir $PROD --servers $PORTS --workers-per-server 8 \
        --target-tokens $TARGET --passes 1 --temperature 0.9 --repeat-penalty 1.1 \
        --max-tokens 512 --shard-size 5000 >> $GEN/${L}_prod_gen.log 2>&1
      rc=$?
      after=$(cat $PROD/shard_*.jsonl 2>/dev/null | wc -l)
      log "$L $B run $run exit=$rc lines_after=$after"
      [ "$after" -eq "$before" ] && break
      [ -f $GEN/expansion_focus.off ] && { log "$L stopped by expansion_focus.off"; exit 0; }
      stop_mine; start_all "$LORA"
    done
  done
  stop_mine
  touch $GEN/${L}_prod.finished
  log "$L production done lines=$(cat $PROD/shard_*.jsonl 2>/dev/null | wc -l)"
done
