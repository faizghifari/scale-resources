#!/bin/bash
# Phase 30: exemplar diversity first, then Arm C out to ~1B tokens.
#
# STAGE 1 -- DIVERSITY (3 cells, ~4.6h). Holds the token budget at mixA_match's
# exact 88.9M and shrinks the number of distinct documents by restricting gap
# latents, so the remainder tiles to fill the budget:
#
#     mixA_div05     7 latents    48,732 docs   tiled 18.0x
#     mixA_div15    29 latents   138,341 docs   tiled  6.3x
#     mixA_div40    75 latents   352,689 docs   tiled  2.5x
#     mixA_match   182 latents   876,924 docs   tiled  1.0x   (already trained)
#
# Latents are shuffled before selection, not taken largest-first, or the ladder
# would measure latent PRODUCTIVITY instead of latent BREADTH. This is the
# repeat-value decay curve: an 18x span in distinct content at fixed tokens.
# phase29 found Arm A's corpus is NOT measurably repetitive at 1x (zero
# near-duplicates, 2x Arm C's vocabulary), so this deliberately manufactures the
# repetition that scaling would eventually cause and measures what it costs.
#
# STAGE 2 -- ARM C TO ~1B (2 cells, ~43h). mixC_full takes everything that
# survives the filter, ~983.5M tokens. With mixC_match (93.1M, n=3), mixC_100M
# (101.5M), mixC_200M and mixC_400M from phase27, that completes a FIVE-POINT
# ladder spanning 10.6x at 125.6M params -- enough to fit L(D) = E + B*D^-beta
# and ask whether tokens past 1B are worth committing to.
#
# The 284.8M rung is last and is the one to cut if the 125.6M curve has already
# answered the question: it is ~27h on its own.
#
# ORDER IS DELIBERATE. Diversity first because the user asked for it first and
# because it is cheap; the 1B rungs are the long pole and should not block a
# result that lands in an afternoon.
cd /home/haznitrama/scale-resources || exit 1
LOG=autoresearch/experiments/chain_phase30.log
PY=.venv/bin/python
GATE=autoresearch/experiments/chain_phase27.log
say() { echo "[$(date -u +%H:%M:%S)] [p30] $*" | tee -a "$LOG"; }

busy() {
  for p in $(pgrep -f "$1" 2>/dev/null); do
    case "$(cat /proc/$p/comm 2>/dev/null)" in python|python3|python3.*) return 0 ;; esac
  done
  return 1
}

run() {  # size point seed
  local size=$1 point=$2 seed=$3
  say "training $size/$point seed=$seed"
  nice -n 10 $PY autoresearch/experiments/phase21_cirebonese_mixing.py \
    --only "$size/$point" --seed "$seed" \
    >> autoresearch/experiments/phase30.log 2>&1
  say "$size/$point seed=$seed rc=$?"
}

say "gating on phase27"
while ! grep -qE '^\[[0-9:]+\] \[p27\] PHASE27 COMPLETE$' "$GATE" 2>/dev/null; do
  sleep 120
done
say "phase27 finished; waiting for the GPU to go quiet"
while busy "phase21_cirebonese|train.py"; do sleep 30; done

# --- stage 1: diversity at fixed tokens ------------------------------------
run gpt2 mixA_div05 42
run gpt2 mixA_div15 42
run gpt2 mixA_div40 42
say "diversity ladder done"

# --- stage 2: Arm C out to the full corpus ---------------------------------
run gpt2 mixC_full 42
say "125.6M token ladder complete -- fitting"
$PY autoresearch/experiments/phase30_scaling_fit.py gpt2 mixC >> "$LOG" 2>&1

run large mixC_full 42
say "284.8M rung done -- refitting"
$PY autoresearch/experiments/phase30_scaling_fit.py large mixC >> "$LOG" 2>&1

$PY autoresearch/experiments/phase27_summarise.py >> "$LOG" 2>&1
say "PHASE30 COMPLETE"
