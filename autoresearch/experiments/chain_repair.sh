#!/bin/bash
# Retry any phase21 cell that failed, then run the benchmarks -- strictly after
# all GPU training is done.
#
# WHY THIS EXISTS. gpt2/mixA_match died at step 450 with "CUDA error: unknown
# error", with WSL2's GPU paravirtualisation layer logging
# "dxgk: dxgkio_query_adapter_info: Ioctl failed: -22" around the same time. The
# benchmark sweep was running concurrently, pinned to CPU with
# CUDA_VISIBLE_DEVICES="" -- but it spawns a fresh python process per checkpoint
# and importing torch probes the display adapter even when no CUDA device is
# visible. On WSL2 that probe storm is a plausible cause of the training
# context's death, so "CPU-only is safe alongside GPU training" is NOT a safe
# assumption on this host. Benchmarks now run strictly after training.
#
# Two failure modes were also exposed in the chain scripts themselves:
#   1. phase21 records {"failed": true} and exits 0, so a chain that only checks
#      the process return code sees success. This script reads the results file
#      instead of trusting rc.
#   2. A cell missing "HEADLINE_ood" is not skipped by phase21, so a plain
#      re-invocation retries it -- no cache surgery needed.
cd /home/haznitrama/scale-resources || exit 1
LOG=autoresearch/experiments/chain_cbn.log
RESULTS=autoresearch/experiments/results/phase21_cirebonese.json
PY=.venv/bin/python
say() { echo "[$(date -u +%H:%M:%S)] [repair] $*" | tee -a "$LOG"; }

busy() {
  for p in $(pgrep -f "$1" 2>/dev/null); do
    case "$(cat /proc/$p/comm 2>/dev/null)" in python|python3|python3.*) return 0 ;; esac
  done
  return 1
}

# Anchored to the exact line chain_armA emits; nothing logged here repeats it.
ARMA_DONE='^\[[0-9:]+\] \[armA\] ARMA CHAIN COMPLETE$'

say "gate armed; holding until all training is finished"
while ! grep -qE "$ARMA_DONE" "$LOG" 2>/dev/null; do
  pgrep -f "bash autoresearch/experiments/chain_armA.sh" >/dev/null 2>&1 || {
    say "training chain is gone; proceeding"; break; }
  sleep 60
done
while busy "phase21_cirebonese|phase07_model_size_sweep.py|train.py"; do sleep 30; done

# --- retry failed cells, at most twice each ---------------------------------
for attempt in 1 2; do
  failed=$($PY - <<'PYEOF'
import json, pathlib
p = pathlib.Path("autoresearch/experiments/results/phase21_cirebonese.json")
if p.exists():
    d = json.loads(p.read_text())
    bad = [k for k, v in d.get("points", {}).items()
           if v.get("failed") or "HEADLINE_ood" not in v]
    print(" ".join(k.replace("__", "/", 1) for k in sorted(bad)))
PYEOF
)
  [ -z "$failed" ] && { say "no failed cells"; break; }
  say "attempt $attempt, retrying: $failed"
  for cell in $failed; do
    while busy "phase21_cirebonese|train.py"; do sleep 30; done
    say "retrying $cell"
    nice -n 10 $PY autoresearch/experiments/phase21_cirebonese_mixing.py \
      --only "$cell" >> autoresearch/experiments/phase21.log 2>&1
    say "$cell rc=$?"
  done
done

# --- benchmarks, only now that nothing else touches the GPU -----------------
while busy "phase21_cirebonese|phase07_model_size_sweep.py|train.py"; do sleep 30; done
say "running benchmarks"
nice -n 10 $PY autoresearch/experiments/phase23_benchmarks.py \
  >> autoresearch/experiments/phase23.log 2>&1
say "benchmarks rc=$?"
say "REPAIR AND BENCH DONE"
