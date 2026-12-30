#!/bin/bash
# Phase 31: the gpt2 mixC_full rung ONLY, plus the scaling fit.
#
# Split out of chain_phase30.sh stage 2 on 2026-08-21. That stage ran two rungs,
# gpt2 (~16h) then large (~27h). Only the gpt2 rung is cleared: the crossing
# found in phase27 lives at 125.6M params, and phase30_scaling_fit needs a FIFTH
# point on that curve before its leave-one-out beta range is tight enough to
# extrapolate past 1B. Whether the large rung is worth 27h is a decision to make
# AFTER reading beta, not before -- if the curve is already flattening it is
# wasted GPU.
#
# Ladder at 125.6M params once this lands:
#     mixC_match    93.1M   n=3   253.44 +- 8.20
#     mixC_100M    101.5M   n=3   242.51 +- 8.55
#     mixC_200M    202.7M   n=1   195.15
#     mixC_400M    404.9M   n=1   177.25
#     mixC_full    ~983.5M  n=1   <- this run
cd /home/haznitrama/scale-resources || exit 1
LOG=autoresearch/experiments/chain_phase31.log
PY=.venv/bin/python
say() { echo "[$(date -u +%H:%M:%S)] [p31] $*" | tee -a "$LOG"; }

busy() {
  for p in $(pgrep -f "$1" 2>/dev/null); do
    case "$(cat /proc/$p/comm 2>/dev/null)" in python|python3|python3.*) return 0 ;; esac
  done
  return 1
}

# D013: never two heavy GPU jobs. The earlier version of this guard grepped the
# full command line for "chain_phase30.sh" and matched ITSELF -- the heredoc that
# wrote this file carries that string in a comment, so pgrep -f saw it in the
# authoring shell's argv and aborted a chain that had nothing to race with. Match
# on the interpreter's argv[1] basename instead of anywhere in the line, and
# exclude our own pid, so only a genuine second chain trips it.
# Matching anywhere in the line is still too loose: the shell that LAUNCHES this
# script also carries the script path in its argv, so it matched as well. A bash
# that is genuinely interpreting the script has the path as argv[1] exactly
# (shebang exec gives argv = [/bin/bash, ./path]); a shell that merely mentions
# it has argv[1] = "-c". So compare argv[1]'s basename, not the whole line.
me=$$
for p in $(pgrep -x bash 2>/dev/null); do
  [ "$p" = "$me" ] && continue
  a1=$(cut -d '' -f2 /proc/$p/cmdline 2>/dev/null)
  case "${a1##*/}" in
    chain_phase30.sh|chain_phase31.sh)
      say "ABORT: another phase30/31 chain is alive (pid $p, $a1)"; exit 1 ;;
  esac
done

say "waiting for the GPU to go quiet"
while busy "phase21_cirebonese|train.py"; do sleep 30; done

# RETRY WITH RESUME. 60,379 steps measured at 1.05 it/s past warmup is ~16h, and
# this box has been OOM-killed three times this month (the early 1.45 s/it reading
# was warmup and overstated it at 24h).
# train_one now checkpoints every 2,000 steps
# and passes --resume_from_checkpoint, so a kill costs at most ~45 minutes of work
# instead of the whole run. Retry a few times rather than surrendering the run to
# one transient kill; each attempt picks up from the last checkpoint.
#
# Only transient failures deserve a retry. A config error would fail identically
# every time, so the loop stops if two attempts fail without the step count
# advancing -- that is a real bug, not bad luck.
say "training gpt2/mixC_full seed=42 (~16h, checkpoint every 2k steps)"
steps_done() { ls -d autoresearch/exp/cache/phase21_models/gpt2__mixC_full/checkpoint-* 2>/dev/null \
  | sed 's/.*checkpoint-//' | sort -n | tail -1; }
rc=1
last_ckpt=-1
for attempt in 1 2 3 4 5; do
  nice -n 10 $PY autoresearch/experiments/phase21_cirebonese_mixing.py \
    --only "gpt2/mixC_full" --seed 42 \
    >> autoresearch/experiments/phase31.log 2>&1
  rc=$?
  now_ckpt=$(steps_done); now_ckpt=${now_ckpt:-0}
  say "attempt $attempt rc=$rc (last checkpoint step ${now_ckpt})"
  [ "$rc" -eq 0 ] && break
  if [ "$rc" -eq 137 ]; then say "rc=137 SIGKILL -- OOM killer, see dmesg"; fi
  if [ "$now_ckpt" -le "$last_ckpt" ]; then
    say "ABORT: attempt $attempt made no progress past step ${now_ckpt} -- not transient"
    break
  fi
  last_ckpt=$now_ckpt
  say "retrying from checkpoint-${now_ckpt} in 60s"
  sleep 60
done
say "gpt2/mixC_full final rc=$rc"

# GATE ON THE TRAINING. The first version of this chain fit unconditionally. When
# the run was OOM-killed (rc=137) it fitted the SAME four points as before and
# printed a confident "scaling past 1B is not worth committing to" verdict built
# on a run that produced nothing -- with beta railed against its 1e9 upper bound.
# A fit on unchanged data is not a result; refuse rather than republish it.
if [ "$rc" -ne 0 ]; then
  say "ABORT: training failed rc=$rc -- NOT fitting."
  [ "$rc" -eq 137 ] && say "rc=137 is SIGKILL; check dmesg for the OOM killer."
  exit 1
fi

say "125.6M ladder complete at 5 points -- fitting"
$PY autoresearch/experiments/phase30_scaling_fit.py gpt2 mixC >> "$LOG" 2>&1
say "PHASE31 COMPLETE -- large/mixC_full NOT started, decide from beta"
