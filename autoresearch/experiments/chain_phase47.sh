#!/bin/bash
# Phase 47 (#47, restart): sample mixC_400M_jav, then fluency-judge the ladder top.
#
# chain_phase46 stalled 29h at its first wait. Its guard was
#     while pgrep -f "phase06_generation_audit" ...
# and pgrep -f matches ANY process whose command line contains the string --
# including the leftover `bash -c` wrapper that had launched the sampler, which sat
# in the process table long after the sampler itself exited. The sampling had in
# fact finished 23h earlier and written its samples. This is the third time this
# session that a `pgrep -f` guard matched a shell that merely MENTIONED its pattern
# rather than a process actually running it.
#
# THE FIX, used everywhere below: resolve argv[1] from /proc and compare its
# basename. A python process genuinely running the script has the script path as
# argv[1]; a shell that merely mentions it has argv[1] = "-c".
cd /home/haznitrama/scale-resources || exit 1
LOG=autoresearch/experiments/chain_phase47.log
PY=.venv/bin/python
FIG=autoresearch/experiments/figures
say() { echo "[$(date -u +%H:%M:%S)] [p47] $*" | tee -a "$LOG"; }

# running <script-basename> -> 0 if some process is genuinely executing it
running() {
  local want=$1 p a1
  for p in $(ls /proc 2>/dev/null | grep -E '^[0-9]+$'); do
    a1=$(tr '\0' '\n' < /proc/$p/cmdline 2>/dev/null | sed -n '2p')
    [ "$(basename "$a1" 2>/dev/null)" = "$want" ] && return 0
  done
  return 1
}

while running phase06_generation_audit.py; do say "sampler still active"; sleep 20; done

F="$FIG/phase06_cbn_samples__cbn_gpt2__mixC_full.txt"
[ -s "$F" ] || { say "ABORT: mixC_full samples missing"; exit 1; }
say "mixC_full samples present ($(wc -c < "$F") bytes)"

J="$FIG/phase06_cbn_samples__cbn_gpt2__mixC_400M_jav.txt"
if [ -s "$J" ]; then
  say "mixC_400M_jav samples already present, skipping generation"
else
  say "sampling mixC_400M_jav on CPU (GPU is running the seed replication; D013)"
  nice -n 15 $PY autoresearch/experiments/phase06_generation_audit.py \
    --lang cbn --device cpu --only cbn_gpt2__mixC_400M_jav \
    >> autoresearch/experiments/phase47_sampling.log 2>&1
  say "sampling rc=$?"
  [ -s "$J" ] || { say "ABORT: mixC_400M_jav samples missing"; exit 1; }
fi

say "judging -- per-item resume means only the new items cost anything"
$PY autoresearch/experiments/phase09_fluency_judge.py --lang cirebonese --budget 1.50 \
  >> autoresearch/experiments/phase47_judge.log 2>&1
say "judge rc=$?"
say "PHASE47 COMPLETE"
