#!/bin/bash
# Phase 30 STAGE 1 ONLY -- the exemplar-diversity ladder (#62).
#
# Split out of chain_phase30.sh on 2026-08-21 because that script ran stage 2
# (mixC_full) automatically after stage 1, and stage 2 IS task #66 -- which the
# user asked to hold. The two stages answer different questions and only stage 1
# is cleared to run, so the chain boundary is now a human decision point rather
# than a sleep.
#
# Holds the token budget at mixA_match's exact 88.9M and shrinks the number of
# DISTINCT documents by restricting gap latents, so the remainder tiles to fill
# the budget:
#
#     mixA_div05     7 latents    48,732 docs   tiled 18.0x
#     mixA_div15    29 latents   138,341 docs   tiled  6.3x
#     mixA_div40    75 latents   352,689 docs   tiled  2.5x
#     mixA_match   182 latents   876,924 docs   tiled  1.0x   (already trained)
#
# Latents are shuffled before selection, not taken largest-first, or the ladder
# would measure latent PRODUCTIVITY instead of latent BREADTH.
#
# WHY THIS MATTERS MORE THAN IT DID YESTERDAY. Phase 27 finished with Arm C
# ahead of Arm A's ceiling by 54.66 ppl at 125.6M and 78.46 at 284.8M, and §8g
# has Arm C ahead on blind fluency at 284.8M too. Arm A's ceiling is set by its
# 840,254-item exemplar pool. This ladder measures what that ceiling is made of:
# if collapsing distinct documents 18x costs little, Arm A is limited by TOKEN
# SUPPLY and fleet regeneration lifts it; if it costs a lot, Arm A is limited by
# EXEMPLAR DIVERSITY and generating more from the same pool buys nothing. That
# is the difference between a fixable ceiling and a real one.
#
# To run stage 2 afterwards, see chain_phase30.sh lines 67-76 -- it is
# deliberately NOT chained here.
cd /home/haznitrama/scale-resources || exit 1
LOG=autoresearch/experiments/chain_phase30.log
PY=.venv/bin/python
say() { echo "[$(date -u +%H:%M:%S)] [p30a] $*" | tee -a "$LOG"; }

busy() {
  for p in $(pgrep -f "$1" 2>/dev/null); do
    case "$(cat /proc/$p/comm 2>/dev/null)" in python|python3|python3.*) return 0 ;; esac
  done
  return 1
}

# Refuse to start if the old combined chain is still alive -- two chains would
# race for the GPU and violate D013.
if pgrep -f "chain_phase30\.sh" >/dev/null 2>&1; then
  say "ABORT: chain_phase30.sh is still running; kill it first or the two race for the GPU"
  exit 1
fi

run() {  # size point seed
  local size=$1 point=$2 seed=$3
  say "training $size/$point seed=$seed"
  nice -n 10 $PY autoresearch/experiments/phase21_cirebonese_mixing.py \
    --only "$size/$point" --seed "$seed" \
    >> autoresearch/experiments/phase30.log 2>&1
  say "$size/$point seed=$seed rc=$?"
}

say "waiting for the GPU to go quiet"
while busy "phase21_cirebonese|train.py"; do sleep 30; done

run gpt2 mixA_div05 42
run gpt2 mixA_div15 42
run gpt2 mixA_div40 42
say "diversity ladder done"

$PY autoresearch/experiments/phase29_corpus_diversity.py >> "$LOG" 2>&1 || true
say "PHASE30A COMPLETE -- stage 2 (mixC_full, task #66) NOT started, awaiting go-ahead"
