#!/bin/bash
# The Cirebonese Arm A vs Arm C matched-budget comparison, on POST-HOC FILTERED
# corpora, plus the javOnly eval-validity diagnostic last.
#
# One chain rather than three. The earlier split (chain_cbn2 + chain_jav +
# chain_javonly) relied on each script's busy() check to keep off the GPU at the
# same time, which worked but left a real race window whenever two chains
# cleared their gates together. Everything remaining is sequential anyway, so a
# single chain enforces D013 structurally instead of by convention.
#
# Order is load-bearing: mixA_match writes armA_budget_tokens.json and
# mixC_match reads it back, so Arm C is cut to Arm A's exact post-filter budget.
# Running mixC_match first would fail with a clear SystemExit rather than
# silently mismatching, but the order below is the intended path.
cd /home/haznitrama/scale-resources || exit 1
LOG=autoresearch/experiments/chain_cbn.log
say() { echo "[$(date -u +%H:%M:%S)] [armA] $*" | tee -a "$LOG"; }

busy() {
  for p in $(pgrep -f "$1" 2>/dev/null); do
    case "$(cat /proc/$p/comm 2>/dev/null)" in python|python3|python3.*) return 0 ;; esac
  done
  return 1
}

run_cell() {
  while busy "phase21_cirebonese|phase07_model_size_sweep.py|train.py"; do sleep 30; done
  say "training $1"
  nice -n 10 .venv/bin/python autoresearch/experiments/phase21_cirebonese_mixing.py \
    --only "$1" >> autoresearch/experiments/phase21.log 2>&1
  rc=$?
  say "$1 rc=$rc"
  if [ "$rc" -ne 0 ]; then say "ABORT: $1 failed"; exit 1; fi
}

if [ ! -s autoresearch/exp/cache/gen_scaled_cirebonese_A.jsonl ]; then
  say "ABORT: no Arm A Cirebonese corpus on disk"; exit 1
fi

run_cell small/mixA_match
run_cell gpt2/mixA_match
run_cell small/mixC_match
run_cell gpt2/mixC_match
run_cell small/javOnly

say "ARMA CHAIN COMPLETE"
