#!/bin/bash
# Phase 35 (#69): real Javanese combined with Arm C synthetic, at scale.
# Probe first (400M, ~7h). The full-corpus cell is NOT chained -- decide it from
# whether the probe beats mixC_400M's OOD 177.25.
cd /home/haznitrama/scale-resources || exit 1
LOG=autoresearch/experiments/chain_phase35.log
PY=.venv/bin/python
say() { echo "[$(date -u +%H:%M:%S)] [p35] $*" | tee -a "$LOG"; }
busy() { for p in $(pgrep -f "$1" 2>/dev/null); do
    case "$(cat /proc/$p/comm 2>/dev/null)" in python|python3|python3.*) return 0 ;; esac; done; return 1; }
me=$$
for p in $(pgrep -x bash 2>/dev/null); do
  [ "$p" = "$me" ] && continue
  a1=$(tr '\0' '\n' < /proc/$p/cmdline 2>/dev/null | sed -n '2p')
  case "$(basename "$a1" 2>/dev/null)" in
    chain_phase31.sh|chain_phase33.sh|chain_phase35.sh) say "ABORT: another chain alive (pid $p)"; exit 1 ;;
  esac
done
say "waiting for the GPU to go quiet"
while busy "phase21_cirebonese|train.py"; do sleep 30; done
say "training gpt2/mixC_400M_jav seed=42 (~7h)"
nice -n 10 $PY autoresearch/experiments/phase21_cirebonese_mixing.py \
  --only "gpt2/mixC_400M_jav" --seed 42 >> autoresearch/experiments/phase35.log 2>&1
rc=$?
say "gpt2/mixC_400M_jav rc=$rc"
[ "$rc" -ne 0 ] && { say "ABORT rc=$rc"; exit 1; }
say "PHASE35 PROBE COMPLETE -- compare against mixC_400M OOD 177.25; full cell NOT started"
