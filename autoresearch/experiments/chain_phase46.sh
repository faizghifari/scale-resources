#!/bin/bash
# Phase 46 (#47): put a FLUENCY number on the top of the Arm C ladder.
#
# WHY. #66's scaling verdict and #69's "best model" are perplexity-only, and this
# programme has already been burned by exactly that: on Balinese, perplexity called
# Arm A vs Arm C a tie (282.38 vs 280.94) while blind fluency ranked Arm A LAST
# (1.75 vs 2.33). mixC_full (OOD 155.24) and mixC_400M_jav (OOD 117.03) have never
# been sampled or judged. Calling 117.03 "the best model" on ppl alone is the
# failure mode #47 exists to prevent.
#
# CPU ON PURPOSE. Sampling a 125.6M model is cheap, and the GPU is running the
# seed replication (#70). D013 forbids two heavy GPU jobs, so generation stays on
# CPU and the chains do not contend.
#
# phase09 has per-item resume keyed on a content hash, so it re-judges only the NEW
# items and leaves the existing Cirebonese ratings untouched. Its max_tokens was
# raised 200 -> 800 first: reasoning tokens share the completion budget on
# OpenRouter and were truncating 61 replies mid-token.
cd /home/haznitrama/scale-resources || exit 1
LOG=autoresearch/experiments/chain_phase46.log
PY=.venv/bin/python
FIG=autoresearch/experiments/figures
say() { echo "[$(date -u +%H:%M:%S)] [p46] $*" | tee -a "$LOG"; }

say "waiting for the mixC_full sampling already in flight"
while pgrep -f "phase06_generation_audit" >/dev/null 2>&1; do sleep 20; done

if [ ! -s "$FIG/phase06_cbn_samples__cbn_gpt2__mixC_full.txt" ]; then
  say "ABORT: mixC_full samples missing after generation"; exit 1
fi
say "mixC_full samples ok ($(wc -c < "$FIG/phase06_cbn_samples__cbn_gpt2__mixC_full.txt") bytes)"

say "sampling mixC_400M_jav on CPU"
nice -n 15 $PY autoresearch/experiments/phase06_generation_audit.py \
  --lang cbn --device cpu --only cbn_gpt2__mixC_400M_jav \
  >> autoresearch/experiments/phase46_sampling.log 2>&1
say "mixC_400M_jav sampling rc=$?"
if [ ! -s "$FIG/phase06_cbn_samples__cbn_gpt2__mixC_400M_jav.txt" ]; then
  say "ABORT: mixC_400M_jav samples missing"; exit 1
fi

say "judging (resume: only the new items cost anything)"
$PY autoresearch/experiments/phase09_fluency_judge.py --lang cirebonese --budget 1.50 \
  >> autoresearch/experiments/phase46_judge.log 2>&1
say "judge rc=$?"
say "PHASE46 COMPLETE"
