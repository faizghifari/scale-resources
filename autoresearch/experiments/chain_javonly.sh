#!/bin/bash
# Validity check on cbn_ood_clean, queued behind everything else.
#
# mixJav is 92% Javanese by tokens and beats the 100M synthetic mixture. That is
# only interpretable if the OOD eval discriminates Cirebonese from Javanese, so
# train on Javanese ALONE and score it on the same eval. Near mixJav means the
# eval is measuring the Javanese family; far worse means the Cirebonese data is
# doing real work.
#
# 33.5M only -- this is a diagnostic, not a recipe, and ~15 min is the whole
# point. Runs last so it never competes with the Arm A/Arm C cells (D013).
cd /home/haznitrama/scale-resources || exit 1
LOG=autoresearch/experiments/chain_cbn.log
say() { echo "[$(date -u +%H:%M:%S)] [javonly] $*" | tee -a "$LOG"; }

busy() {
  for p in $(pgrep -f "$1" 2>/dev/null); do
    case "$(cat /proc/$p/comm 2>/dev/null)" in python|python3|python3.*) return 0 ;; esac
  done
  return 1
}

# Gate patterns are anchored to the exact line each chain emits, INCLUDING its
# say() tag. A previous version grepped for the bare sentinel strings and also
# printed them in its own waiting message, which satisfied its own gate the
# moment it started -- and tripped the log monitor's break condition too. Never
# write a sentinel string into the shared log unless it IS the sentinel.
CBN_DONE='^\[[0-9:]+\] CBN CHAIN COMPLETE$'
JAV_DONE='^\[[0-9:]+\] \[jav\] JAV CELLS COMPLETE$'

say "gate armed; holding for both chains"
while true; do
  grep -qE "$CBN_DONE" "$LOG" 2>/dev/null \
    && grep -qE "$JAV_DONE" "$LOG" 2>/dev/null && break
  # If both chains are gone the gate can never be satisfied; run anyway rather
  # than wait forever.
  if ! pgrep -f "chain_cbn2.sh" >/dev/null 2>&1 \
     && ! pgrep -f "chain_jav.sh" >/dev/null 2>&1; then
    say "both chains gone; running anyway"; break
  fi
  sleep 60
done

while busy "phase21_cirebonese|phase07_model_size_sweep.py|train.py"; do sleep 30; done
say "training small/javOnly"
nice -n 10 .venv/bin/python autoresearch/experiments/phase21_cirebonese_mixing.py \
  --only small/javOnly >> autoresearch/experiments/phase21.log 2>&1
say "small/javOnly rc=$?"
say "JAVONLY COMPLETE"
