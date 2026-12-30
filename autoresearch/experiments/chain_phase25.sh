#!/bin/bash
# Phase 25: generation-quality measurement for the matched-budget arms (task #55).
#
# WHY IT WAITS. The Arm A vs Arm C claim currently rests on perplexity alone,
# and phase23 showed the quiz benchmarks measure label priors rather than
# language -- so there is exactly one axis under the headline. Blind fluency
# judging adds a second. But gpt2__mixA_m and gpt2__mixC_m have no phase06
# samples yet, and phase06 loads torch; on WSL2 a second torch process probing
# the display adapter is what killed gpt2/mixA_match at step 450 with
# "CUDA error: unknown error". So this does not start until phase24's chain is
# finished, per D013.
#
# The gate reads chain_phase24.log for a line the SUMMARISER writes, and this
# script logs somewhere else entirely, so it cannot satisfy its own gate the way
# chain_javonly.sh did.
#
# ONE PASS, NOT INCREMENTAL. phase09 rebuilds the blind pool from every
# phase06_samples__*.txt on disk and re-runs the control gate over the whole
# set, so judging the new checkpoints separately would compare them against a
# different calibration. Cost of the full pass is ~$0.89 against a $1.20 hard
# stop inside phase09.
cd /home/haznitrama/scale-resources || exit 1
LOG=autoresearch/experiments/chain_phase25.log
PY=.venv/bin/python
GATE=autoresearch/experiments/chain_phase24.log
say() { echo "[$(date -u +%H:%M:%S)] [p25] $*" | tee -a "$LOG"; }

busy() {
  for p in $(pgrep -f "$1" 2>/dev/null); do
    case "$(cat /proc/$p/comm 2>/dev/null)" in python|python3|python3.*) return 0 ;; esac
  done
  return 1
}

say "gating on phase24"
while ! grep -qE '^\[[0-9:]+\] \[p24\] PHASE24 COMPLETE$' "$GATE" 2>/dev/null; do
  sleep 60
done
say "phase24 finished; waiting for the GPU to go quiet"
while busy "phase21_cirebonese|phase07_model_size_sweep.py|train.py"; do sleep 30; done

# --- samples for the two matched-budget arms --------------------------------
say "phase06 sampling gpt2__mixA_m, gpt2__mixC_m"
nice -n 10 $PY autoresearch/experiments/phase06_generation_audit.py \
  --only gpt2__mixA_m,gpt2__mixC_m >> autoresearch/experiments/phase06c.log 2>&1
say "phase06 rc=$?"

for ck in gpt2__mixA_m gpt2__mixC_m; do
  f="autoresearch/experiments/figures/phase06_samples__${ck}.txt"
  [ -s "$f" ] || say "WARNING: $f missing or empty -- phase09 will judge without it"
done

# --- blind judging over the whole pool --------------------------------------
# The key lives in .env, not the shell. `set -a` exports without echoing; do not
# add tracing or a dump here -- this file's contents must never reach a log.
set -a; [ -f .env ] && . ./.env; set +a
if [ -z "$OPENROUTER_API_KEY" ]; then
  say "ERROR: OPENROUTER_API_KEY not set in this environment; phase09 skipped"
  say "PHASE25 ABORTED"
  exit 1
fi
say "phase09 blind fluency judging (~730 items x 2 judges, cap \$1.20)"
nice -n 10 $PY autoresearch/experiments/phase09_fluency_judge.py \
  >> autoresearch/experiments/phase09c.log 2>&1
say "phase09 rc=$?"
$PY autoresearch/experiments/phase09b_judge_analysis.py >> "$LOG" 2>&1
say "PHASE25 COMPLETE"
