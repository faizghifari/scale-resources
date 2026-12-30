#!/bin/bash
# Phase 24: put an error bar and a trend line on the Arm A vs Arm C result.
#
# WHAT IS UNRESOLVED. Phase 21 says Arm A beats Arm C at matched budget
# (88,889,039 vs 88,889,226 synthetic tokens, 187 apart):
#
#     33.5M params    250.31 vs 293.47    Arm A by 43.2
#    125.6M params    231.27 vs 244.53    Arm A by 13.3
#
# Two problems with reporting that as it stands.
#
# 1. EVERY CELL IS n=1. There is no estimate of training noise, so "Arm A by
#    13.3" at 125.6M may be a coin flip. This is the same hole flagged for the
#    Balinese tie in FINDINGS section 6.
# 2. THE ADVANTAGE IS NARROWING and two points cannot tell a trend from two
#    noisy draws. If it is a trend, linear extrapolation puts the crossover near
#    250-350M, which would demote gap guidance to a scarcity aid.
#
# Both are answered by the same axis, so they run as one chain.
#
#   A. seeds 43/44 at 33.5M and 125.6M, both arms -> spread of the gap
#   B. 8.8M and 284.8M, both arms                 -> two more points on the curve
#
# The data is held fixed throughout: prepare() caches one dataset per point, so
# every cell below trains on the identical mixA_match / mixC_match bytes. The
# seed spread is therefore OPTIMISER noise and is a LOWER BOUND on total
# variance -- it does not include which synthetic documents got sampled.
#
# Ordering is by information per GPU-hour, cheapest-and-most-decisive first, so
# an interruption still leaves the important half done. The 284.8M cells go last
# because they are the longest and the most likely to fail.
#
# D013: strictly serial, one training process at a time.
cd /home/haznitrama/scale-resources || exit 1
LOG=autoresearch/experiments/chain_phase24.log
PY=.venv/bin/python
say() { echo "[$(date -u +%H:%M:%S)] [p24] $*" | tee -a "$LOG"; }

busy() {
  for p in $(pgrep -f "$1" 2>/dev/null); do
    case "$(cat /proc/$p/comm 2>/dev/null)" in python|python3|python3.*) return 0 ;; esac
  done
  return 1
}

run_cell() {   # run_cell <size/point> <seed>
  while busy "phase21_cirebonese|phase07_model_size_sweep.py|train.py"; do sleep 30; done
  say "training $1 seed=$2"
  nice -n 10 $PY autoresearch/experiments/phase21_cirebonese_mixing.py \
    --only "$1" --seed "$2" >> autoresearch/experiments/phase24.log 2>&1
  say "$1 seed=$2 rc=$?"
}

say "waiting for any in-flight GPU job"
while busy "phase21_cirebonese|phase07_model_size_sweep.py|train.py"; do sleep 30; done

# --- A. cheapest new size first: 8.8M, ~9 min/cell ---------------------------
run_cell tiny/mixA_match 42
run_cell tiny/mixC_match 42

# --- B. error bar at 33.5M, where the gap is largest, ~34 min/cell -----------
run_cell small/mixA_match 43
run_cell small/mixC_match 43
run_cell small/mixA_match 44
run_cell small/mixC_match 44

# --- C. error bar at 125.6M -- the gap that actually needs it, ~100 min/cell --
run_cell gpt2/mixA_match 43
run_cell gpt2/mixC_match 43
run_cell gpt2/mixA_match 44
run_cell gpt2/mixC_match 44

# --- D. 284.8M, ~2.9h/cell. Measured at 8,945 tok/s, 8.70 GiB peak -----------
run_cell large/mixA_match 42
run_cell large/mixC_match 42

# --- report -----------------------------------------------------------------
say "all cells attempted; summarising"
$PY autoresearch/experiments/phase24_summarise.py >> "$LOG" 2>&1
say "PHASE24 COMPLETE"
