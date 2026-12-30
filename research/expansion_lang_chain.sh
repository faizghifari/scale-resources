#!/usr/bin/env bash
# One expansion language, end to end, on ONE taco GPU (2026-11-09):
#   CPT LoRA -> GGUF -> tuned pilot -> untuned-vs-tuned decision -> production.
# Runs unattended (the local host is off overnight). Every stage is marker-based,
# so re-running the script after a crash or reboot resumes where it stopped.
#
#   docker exec -d faiz setsid bash /root/gen/expansion_lang_chain.sh ace 4 9004 --epochs 3
#   docker exec -d faiz setsid bash /root/gen/expansion_lang_chain.sh bug 5 9005 --epochs 1
#   docker exec -d faiz setsid bash /root/gen/expansion_lang_chain.sh min 6 9006 --epochs 1 --max-steps 1320
#
# Recipe = Balinese production (F83/F44): cpt_lora NF4 r32/a64 lr 1e-4 seq 1024
# eff-batch 16; Q5_K_M base + f16 LoRA, -c 16384 --parallel 8, temp 0.9,
# repeat-penalty 1.1, max 512. Decision rule: expansion_pilot_score.DECIDE_RULE
# (fixed before any tuned output existed). BLOCKED = no production, a person decides.
# GPU 7 joins the production of the FIRST language whose verdict is LAUNCH.
# Never touches GPUs 0-3 or llama-servers it did not start.
set -u
L=$1; G=$2; P=$3; shift 3; TRAIN_ARGS="$*"
W=/root/work; GEN=/root/gen; PY=/root/venv-train/bin/python
BASE_HF=/root/models/hf/Llama-SEA-LION-v3-8B-IT
BASE_Q=/root/models/bakeoff/Llama-SEA-LION-v3-8B-IT-Q5_K_M.gguf
OUT=$W/models/Llama-SEA-LION-8B-$L-lora
GGUF=/root/models/bakeoff/$L-llama-lora-f16.gguf
LOG=$GEN/expansion_chain.log
EXTRA_G=7; EXTRA_P=9007
case $L in ace) CORPUS=ace_real_v7_train;; bug) CORPUS=bug_real_v6_train;; min) CORPUS=min_real_v6_train;;
  *) echo "unknown lang $L"; exit 2;; esac
log() { echo "[$(date -u +%FT%TZ)] $L gpu$G $*" >> $LOG; }
SRV_PIDS=""
stop_mine() { for p in $SRV_PIDS; do kill "$p" 2>/dev/null; done; sleep 10; SRV_PIDS=""; }
trap 'stop_mine' EXIT

srv() {  # lora-or-empty gpu port
  CUDA_VISIBLE_DEVICES=$2 nohup /root/llama.cpp/build/bin/llama-server -m "$BASE_Q" ${1:+--lora "$1"} \
    --host 127.0.0.1 --port $3 -ngl 999 -c 16384 --parallel 8 -b 2048 -ub 512 -fit off \
    > $GEN/srv_${L}_$3.log 2>&1 &
  SRV_PIDS="$SRV_PIDS $!"
}
ready() {  # ports...
  for t in $(seq 1 120); do
    n=0; for p in "$@"; do curl -s -m 3 "http://127.0.0.1:$p/health" | grep -q ok && n=$((n+1)); done
    [ "$n" -eq "$#" ] && return 0; sleep 10
  done
  return 1
}

log "chain start args=[$TRAIN_ARGS]"
until [ -f /root/models/dl_llama_hf.finished ]; do sleep 60; done

# 1. CPT LoRA (up to 3 attempts, each resuming from the newest checkpoint)
for attempt in 1 2 3; do
  [ -f $OUT/cpt_summary.json ] && break
  ck=$(ls -d $OUT/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1)
  log "train attempt $attempt resume=${ck:-none}"
  (cd $W && CUDA_VISIBLE_DEVICES=$G PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$W/src \
    $PY -m scaleres.training.cpt_lora --base $BASE_HF --train dataset/cpt/$CORPUS --out $OUT \
      $TRAIN_ARGS --load-4bit --bos-per-block on --save-steps 200 --eval-batch 2 --seed 42 \
      ${ck:+--resume $ck} >> $GEN/lora_$L.log 2>&1)
  log "train attempt $attempt exit=$?"
done
[ -f $OUT/cpt_summary.json ] || { log "TRAIN FAILED"; touch $GEN/chain_$L.failed; exit 1; }

# 2. GGUF
if [ ! -f $GGUF ]; then
  PYTHONPATH=/root/llama.cpp/gguf-py $PY /root/llama.cpp/convert_lora_to_gguf.py --base $BASE_HF \
    --outtype f16 --outfile ${GGUF%.gguf}.part.gguf $OUT >> $GEN/convert_$L.log 2>&1 \
    && mv ${GGUF%.gguf}.part.gguf $GGUF
fi
[ -f $GGUF ] || { log "CONVERT FAILED"; touch $GEN/chain_$L.failed; exit 1; }
log "gguf ok $(stat -c %s $GGUF) bytes"

# 3. tuned pilot (same 1,000 prompts + seeds as the untuned arm)
if [ ! -f $GEN/pilot_${L}_tuned.finished ]; then
  srv $GGUF $G $P
  ready $P || { log "PILOT SERVER FAILED"; touch $GEN/chain_$L.failed; exit 1; }
  python3 $GEN/taco_generate.py --bundle $GEN/bundles_pilot/${L}_pilot_p0_r2_n1000.jsonl.gz \
    --outdir $GEN/pilot_${L}_tuned --servers $P --workers-per-server 8 \
    --target-tokens 500000000 --passes 1 --temperature 0.9 --repeat-penalty 1.1 \
    --max-tokens 512 --shard-size 5000 >> $GEN/pilot_${L}_tuned_gen.log 2>&1
  log "pilot exit=$?"
  stop_mine
  touch $GEN/pilot_${L}_tuned.finished
fi

# 4. decision
(cd $W && PYTHONPATH=$W/src $PY -m scaleres.eval.expansion_pilot_score --lang $L \
  --ref $W/research/bundles/decide/${L}_ref.json \
  --arm untuned=$GEN/pilot_${L}_untuned --arm tuned=$GEN/pilot_${L}_tuned \
  --decision-out $GEN/decision_$L.json >> $LOG 2>&1)
[ -f $GEN/decision_$L.json ] || { log "DECISION FAILED"; touch $GEN/chain_$L.failed; exit 1; }
VERDICT=$($PY -c "import json;print(json.load(open('$GEN/decision_$L.json'))['verdict'])")
WIN=$($PY -c "import json;print(json.load(open('$GEN/decision_$L.json'))['winner'])")
log "decision verdict=$VERDICT winner=$WIN"
if [ "$VERDICT" != LAUNCH ]; then touch $GEN/chain_$L.blocked; exit 0; fi

# 5. production: every exemplar once, up to ~470M est tokens (Balinese/Cirebonese scale)
until [ -f $GEN/bundles_full/unpack.ok ]; do sleep 60; done
LORA=""; [ "$WIN" = tuned ] && LORA=$GGUF
PORTS=$P
srv "$LORA" $G $P
if mkdir $GEN/gpu${EXTRA_G}.claimed 2>/dev/null; then echo $L > $GEN/gpu${EXTRA_G}.claimed/lang; fi
if [ "$(cat $GEN/gpu${EXTRA_G}.claimed/lang 2>/dev/null)" = "$L" ]; then   # also after a relaunch
  srv "$LORA" $EXTRA_G $EXTRA_P; PORTS="$P,$EXTRA_P"
fi
PROD=$GEN/${L}_prod_$WIN
for run in 1 2 3 4 5 6; do
  ready ${PORTS//,/ } || { log "prod servers not ready (run $run)"; stop_mine; sleep 60;
    srv "$LORA" $G $P; [ "$PORTS" != "$P" ] && srv "$LORA" $EXTRA_G $EXTRA_P; continue; }
  before=$(cat $PROD/shard_*.jsonl 2>/dev/null | wc -l)
  log "production run $run servers=$PORTS lora=${LORA:-none} lines_before=$before"
  python3 $GEN/taco_generate.py --bundle $GEN/bundles_full/${L}_p0_r2_full.jsonl.gz \
    --outdir $PROD --servers $PORTS --workers-per-server 8 \
    --target-tokens 470000000 --passes 1 --temperature 0.9 --repeat-penalty 1.1 \
    --max-tokens 512 --shard-size 5000 >> $GEN/${L}_prod_gen.log 2>&1
  rc=$?
  after=$(cat $PROD/shard_*.jsonl 2>/dev/null | wc -l)
  log "production run $run exit=$rc lines_after=$after"
  [ "$after" -eq "$before" ] && break          # nothing left to do (or nothing works)
  # a run that ended early (server crash -> burst of errors) restarts the servers
  stop_mine; srv "$LORA" $G $P; [ "$PORTS" != "$P" ] && srv "$LORA" $EXTRA_G $EXTRA_P
done
touch $GEN/${L}_prod.finished
log "production done"
