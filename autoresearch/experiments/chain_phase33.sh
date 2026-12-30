#!/bin/bash
# Phase 33: the dilution ladder -- break the confound in the phase 31 headline.
#
# Synthetic held at 404.9M; real repeats vary 4 -> 16 -> 40. See POINTS in
# phase21_cirebonese_mixing.py for why r16 is the load-bearing cell.
# ~6.6h each (404.9M is 41% of mixC_full's 987M, which took 16.2h).
cd /home/haznitrama/scale-resources || exit 1
LOG=autoresearch/experiments/chain_phase33.log
PY=.venv/bin/python
say() { echo "[$(date -u +%H:%M:%S)] [p33] $*" | tee -a "$LOG"; }

busy() {
  for p in $(pgrep -f "$1" 2>/dev/null); do
    case "$(cat /proc/$p/comm 2>/dev/null)" in python|python3|python3.*) return 0 ;; esac
  done
  return 1
}

me=$$
for p in $(pgrep -x bash 2>/dev/null); do
  [ "$p" = "$me" ] && continue
  a1=$(tr '\0' '\n' < /proc/$p/cmdline 2>/dev/null | sed -n '2p')
  case "$(basename "$a1" 2>/dev/null)" in
    chain_phase31.sh|chain_phase33.sh) say "ABORT: another chain alive (pid $p)"; exit 1 ;;
  esac
done

say "waiting for the GPU to go quiet"
while busy "phase21_cirebonese|train.py"; do sleep 30; done

run() {  # point
  say "training gpt2/$1 seed=42"
  nice -n 10 $PY autoresearch/experiments/phase21_cirebonese_mixing.py \
    --only "gpt2/$1" --seed 42 >> autoresearch/experiments/phase33.log 2>&1
  rc=$?
  say "gpt2/$1 rc=$rc"
  [ "$rc" -ne 0 ] && { say "ABORT: $1 failed rc=$rc"; return 1; }
  return 0
}

run mixC_400M_r16 || exit 1
run mixC_400M_r40 || exit 1
say "PHASE33 COMPLETE -- dilution ladder done"
