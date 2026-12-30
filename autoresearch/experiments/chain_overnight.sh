#!/bin/bash
# Overnight GPU queue. Strictly sequential on the GPU (project rule D013), with
# CPU-only data prep overlapped against GPU work where it is safe.
#
# Order, and why:
#   1. [already running] gpt2/mixC100_4x  -- Arm C 100M dose-response point
#   2. phase52 build      (CPU) -- matched-budget mixtures, needs generation done
#   3. gpt2/mixA_m        (GPU) -- Arm A at its true ban_16k budget
#   4. gpt2/mixC_m        (GPU) -- Arm C cut to THE SAME budget  <- the real control
#   5. gpt2/mixfull4x     (GPU) -- token-supply ceiling (#41), the long tail job
#
# 3 and 4 are the comparison the user asked for (Arm A vs real vs Arm C, no Arm B).
# 5 is last because it is ~16h and must not delay the comparison.
#
# busy() reads /proc/PID/comm so a bash wrapper whose cmdline contains the
# pattern cannot be mistaken for a live interpreter -- that exact confusion
# previously started a duplicate training run into a live output dir.
cd /home/haznitrama/scale-resources || exit 1
LOG=autoresearch/experiments/chain_overnight.log

say() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }

busy() {
  for p in $(pgrep -f "$1" 2>/dev/null); do
    case "$(cat /proc/$p/comm 2>/dev/null)" in python|python3|python3.*) return 0 ;; esac
  done
  return 1
}

gpu_free() { ! busy "phase07_model_size_sweep.py|phase02o_mixing_curve.py|train.py"; }

wait_gpu() { while ! gpu_free; do sleep 60; done; }

# --- Step A: mix_full prep (CPU) in the gap after mixC100_4x -----------------
# Deliberately NOT overlapped with GPU training. This prep writes several GB;
# an earlier IO-thrash episode in this programme wrecked a training run's
# throughput and got it killed. It DOES overlap the tail of Arm A generation,
# which is network-bound, so the gap is still used.
say "waiting for the GPU to free up before mix_full prep (avoids IO contention)"
wait_gpu
if [ ! -d autoresearch/exp/cache/phase02o_data/mix_full_real4x ]; then
  say "starting mix_full prep (CPU)"
  ionice -c 3 nice -n 15 .venv/bin/python autoresearch/experiments/prep_mixfull.py \
    >> autoresearch/experiments/prep_mixfull.log 2>&1
  say "mix_full prep rc=$?"
else
  say "mix_full data dir already present"
fi

# --- Step B: matched mixtures, once generation has finished -------------------
say "waiting for Arm A generation to finish"
while busy "phase12_scale_arms.py"; do sleep 120; done
say "generation finished"

if [ ! -d autoresearch/exp/cache/phase02o_data/mix_armA_matched ] \
   || [ ! -d autoresearch/exp/cache/phase02o_data/mix_armC_matched ]; then
  say "building matched-budget mixtures"
  nice -n 10 .venv/bin/python autoresearch/experiments/phase52_build_matched.py \
    >> autoresearch/experiments/phase52.log 2>&1
  rc=$?
  say "phase52 build rc=$rc"
  if [ $rc -ne 0 ]; then say "ABORT: matched mixtures not built"; exit 1; fi
else
  say "matched mixtures already present"
fi

# --- Step C: the comparison, sequential on the GPU ----------------------------
for recipe in mixA_m mixC_m mixfull4x; do
  d=autoresearch/exp/cache/phase02o_data
  case $recipe in
    mixA_m) dir=$d/mix_armA_matched ;;
    mixC_m) dir=$d/mix_armC_matched ;;
    mixfull4x) dir=$d/mix_full_real4x ;;
  esac
  if [ ! -d "$dir" ]; then say "SKIP gpt2/$recipe -- $dir missing"; continue; fi
  wait_gpu
  say "training gpt2/$recipe"
  TRAIN_COMPACT_BLOCKS=1 nice -n 10 .venv/bin/python \
    autoresearch/experiments/phase07_model_size_sweep.py --only "gpt2/$recipe" \
    >> autoresearch/experiments/phase07.log 2>&1
  say "gpt2/$recipe rc=$?"
done

say "CHAIN COMPLETE"
