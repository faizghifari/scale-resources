#!/bin/bash
# Phase 27: Arm C data scaling above 100M params, using the headroom the
# matched-budget design throws away.
#
# WHY THIS EXISTS. phase24 answers "which recipe is better PER TOKEN" by capping
# Arm C at Arm A's 88.9M-token budget. Arm C's corpus actually holds ~983.5M
# tokens (11.1x the cap), because translation scales with a bilingual lexicon
# while gap guidance is bounded by an exemplar pool of 840,254 items. So the
# matched comparison cannot answer "which recipe should we BUILD", and the two
# answers may already differ:
#
#   gpt2 mixC_match  93.1M tok  253.44 +- 8.20  (3 seeds)
#   gpt2 mixC_100M  101.5M tok  232.87          (1 seed)   <- +9% tokens
#   gpt2 mixA_match  91.2M tok  231.91 +-  3.48 (3 seeds)
#
# A 9% token increase appears to erase a gap that phase24 just certified at
# t=4.19, d=3.42. At 33.5M the same +9% did nothing (288.04 vs 287.20), so the
# effect is size-dependent -- consistent with the phase24 tok/param column,
# where 125.6M sits at 0.74 tok/param against Chinchilla's 20.
#
# ORDER. Cheapest-and-most-decisive first, so an interrupted chain still leaves
# an interpretable result:
#   1. mixC_100M seeds 43,44 at 125.6M -- put an error bar on the one cell that
#      currently rivals Arm A. If 232.87 was a lucky draw the whole premise
#      weakens, and this costs ~3h to find out.
#   2. the 200M/400M rungs at 125.6M -- the dose-response shape.
#   3. the same rungs at 284.8M -- the user's question, "above 100M params".
#   4. mixC_full only if the curve is still descending at 400M.
#
# Training time scales with tokens, so the later rungs are long: at 125.6M a
# 93M-token cell takes ~95 min, so 400M is ~7h and the 284.8M cells are ~2.4x
# that again. Serial per D013 -- one GPU job at a time on the 4060 Ti.
cd /home/haznitrama/scale-resources || exit 1
LOG=autoresearch/experiments/chain_phase27.log
PY=.venv/bin/python
GATE=autoresearch/experiments/chain_phase25.log
say() { echo "[$(date -u +%H:%M:%S)] [p27] $*" | tee -a "$LOG"; }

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
    >> autoresearch/experiments/phase27.log 2>&1
  say "$size/$point seed=$seed rc=$?"
}

# Gate on phase25 rather than phase24: phase25 runs phase06 sampling, which
# loads torch, and on WSL2 a second torch process probing the display adapter is
# what killed gpt2/mixA_match at step 450 with "CUDA error: unknown error".
# This script logs to its own file so it cannot satisfy its own gate.
say "gating on phase25"
while ! grep -qE '^\[[0-9:]+\] \[p25\] PHASE25 (COMPLETE|ABORTED)$' "$GATE" 2>/dev/null; do
  sleep 60
done
say "phase25 finished; waiting for the GPU to go quiet"
while busy "phase21_cirebonese|phase06_generation_audit|phase09_fluency|train.py"; do sleep 30; done

# 1. error bar on the cell that currently rivals Arm A
run gpt2 mixC_100M 43
run gpt2 mixC_100M 44

# 2. dose-response at 125.6M
run gpt2 mixC_200M 42
run gpt2 mixC_400M 42

# 3. the same question above 100M params
run large mixC_100M 42
run large mixC_400M 42

say "ladder complete; summarising"
$PY autoresearch/experiments/phase27_summarise.py >> "$LOG" 2>&1
say "PHASE27 COMPLETE"
