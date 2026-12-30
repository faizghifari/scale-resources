#!/bin/bash
# Benchmark scores (MCQA + short-answer) for every from-scratch checkpoint,
# queued behind the Arm A chain so it never shares the GPU with training (D013).
#
# Gate pattern is anchored to the exact line chain_armA.sh emits, and nothing
# this script logs contains that sentinel -- an earlier chain satisfied its own
# gate by printing the string it was waiting for.
cd /home/haznitrama/scale-resources || exit 1
LOG=autoresearch/experiments/chain_cbn.log
say() { echo "[$(date -u +%H:%M:%S)] [bench] $*" | tee -a "$LOG"; }

busy() {
  for p in $(pgrep -f "$1" 2>/dev/null); do
    case "$(cat /proc/$p/comm 2>/dev/null)" in python|python3|python3.*) return 0 ;; esac
  done
  return 1
}

ARMA_DONE='^\[[0-9:]+\] \[armA\] ARMA CHAIN COMPLETE$'

say "gate armed; holding for the Arm A chain"
while ! grep -qE "$ARMA_DONE" "$LOG" 2>/dev/null; do
  if ! pgrep -f "bash autoresearch/experiments/chain_armA.sh" >/dev/null 2>&1; then
    say "Arm A chain is gone; running anyway"; break
  fi
  sleep 60
done

while busy "phase21_cirebonese|phase07_model_size_sweep.py|train.py"; do sleep 30; done
say "running benchmarks"
nice -n 10 .venv/bin/python autoresearch/experiments/phase23_benchmarks.py \
  >> autoresearch/experiments/phase23.log 2>&1
say "benchmarks rc=$?"
say "BENCH DONE"
