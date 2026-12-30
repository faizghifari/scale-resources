#!/bin/bash
# Phase 45 (#70): seed-replicate the load-bearing n=1 cells.
#
# Every headline number in FINDINGS rests on a single training draw, and Arm C is
# the noisier arm (seed sd 8.20 at gpt2, against Arm A's 3.48) yet its large rungs
# have no replication at all. The SIGNS are safe -- 10-22x seed sd -- but the
# numbers that would go in a write-up are not yet defensible.
#
# ORDER IS BY WHAT THE WRITE-UP LEANS ON HARDEST:
#   1 mixC_400M_jav s43  the current best model (OOD 117.03). Newest and least
#                        replicated; a paper would lead with it.
#   2 mixC_full     s43  the scaling-law anchor (155.24) and the 5th fit point,
#                        so beta 0.6386 inherits its noise directly.
#   3 mixC_400M_jav s44  third draw on the headline, giving a real sd rather than
#                        a two-point range.
#   4 mixC_400M     s43  anchors the middle of the ladder (177.25).
#   5 mixC_400M_r16 s43  the dilution REVERSAL (353.60) is a strong claim -- OOD
#                        doubling -- resting on one draw.
# ~45h serial. Cut from the bottom if time is short; the top two carry the most.
#
# train_one already checkpoints every 2,000 steps and passes
# --resume_from_checkpoint, and phase21 now exits nonzero when a cell fails, so a
# kill costs ~32 min rather than the run and a failure cannot be mistaken for
# success. Each cell is retried once from its last checkpoint.
cd /home/haznitrama/scale-resources || exit 1
LOG=autoresearch/experiments/chain_phase45.log
PY=.venv/bin/python
say() { echo "[$(date -u +%H:%M:%S)] [p45] $*" | tee -a "$LOG"; }
busy() { for p in $(pgrep -f "$1" 2>/dev/null); do
    case "$(cat /proc/$p/comm 2>/dev/null)" in python|python3|python3.*) return 0 ;; esac; done; return 1; }

me=$$
for p in $(pgrep -x bash 2>/dev/null); do
  [ "$p" = "$me" ] && continue
  a1=$(tr '\0' '\n' < /proc/$p/cmdline 2>/dev/null | sed -n '2p')
  case "$(basename "$a1" 2>/dev/null)" in
    chain_phase45.sh) say "ABORT: another phase45 chain alive (pid $p)"; exit 1 ;;
  esac
done

say "waiting for the GPU to go quiet"
while busy "phase21_cirebonese|train.py" || pgrep -f llama-server >/dev/null 2>&1; do sleep 30; done

run() {  # point seed
  local point=$1 seed=$2 attempt rc
  for attempt in 1 2; do
    say "training gpt2/$point seed=$seed (attempt $attempt)"
    nice -n 10 $PY autoresearch/experiments/phase21_cirebonese_mixing.py \
      --only "gpt2/$point" --seed "$seed" \
      >> autoresearch/experiments/phase45.log 2>&1
    rc=$?
    say "gpt2/$point s$seed rc=$rc"
    [ "$rc" -eq 0 ] && return 0
    [ "$rc" -eq 137 ] && say "rc=137 SIGKILL -- OOM killer, see dmesg"
    say "retrying from last checkpoint in 60s"
    sleep 60
  done
  say "GIVING UP on gpt2/$point s$seed -- continuing to the next cell"
  return 1
}

run mixC_400M_jav 43
run mixC_full     43
run mixC_400M_jav 44
run mixC_400M     43
run mixC_400M_r16 43
say "PHASE45 COMPLETE -- seed replication done"
