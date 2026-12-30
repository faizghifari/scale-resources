#!/bin/bash
# Cirebonese GPU queue, corrected. Replaces chain_cbn.sh, whose tail referenced
# mixA_100M -- a point that no longer exists after the matched-budget rework.
#
# Also re-queues small/real_16x, which exited rc=143 (SIGTERM) because it was
# collateral damage when the generation run was being resized.
#
# phase21 skips any cell that already has a HEADLINE_ood in its results file, so
# listing completed cells here is harmless and makes the queue restartable.
#
# Arm A cells are gated on generation finishing. mixA_match MUST be built before
# mixC_match: it writes the token budget that mixC_match reads back.
cd /home/haznitrama/scale-resources || exit 1
LOG=autoresearch/experiments/chain_cbn.log
say() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }

busy() {
  for p in $(pgrep -f "$1" 2>/dev/null); do
    case "$(cat /proc/$p/comm 2>/dev/null)" in python|python3|python3.*) return 0 ;; esac
  done
  return 1
}
wait_gpu() { while busy "phase21_cirebonese|phase07_model_size_sweep.py|train.py"; do sleep 30; done; }

run_cell() {
  wait_gpu
  say "training $1"
  nice -n 10 .venv/bin/python autoresearch/experiments/phase21_cirebonese_mixing.py \
    --only "$1" >> autoresearch/experiments/phase21.log 2>&1
  say "$1 rc=$?"
}

# --- Arm C + real cells: independent of generation ---------------------------
for cell in small/real_16x gpt2/real_4x gpt2/real_16x small/mixC_100M gpt2/mixC_100M; do
  run_cell "$cell"
done
say "Arm C and real cells done"

# --- Arm A cells: gated on generation ----------------------------------------
say "waiting for Arm A Cirebonese generation"
while busy "lang cirebonese"; do sleep 120; done
say "generation finished"

if [ ! -s autoresearch/exp/cache/gen_scaled_cirebonese_A.jsonl ]; then
  say "ABORT: no Arm A Cirebonese corpus on disk"; exit 1
fi

# Order matters: mixA_match writes the budget file mixC_match reads.
run_cell small/mixA_match
run_cell gpt2/mixA_match
run_cell small/mixC_match
run_cell gpt2/mixC_match

say "CBN CHAIN COMPLETE"
