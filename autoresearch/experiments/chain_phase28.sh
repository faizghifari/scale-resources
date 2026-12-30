#!/bin/bash
# Phase 28: re-run blind fluency judging after the id-alignment fix.
#
# WHY A RERUN. phase09 assigned item ids by POSITION after a shuffle, and cached
# ratings by that id. The pool grows whenever phase06 writes a new sample file --
# it went from 362 to 755 items on 2026-08-19 -- so the resume path joined old
# ratings to new documents. Nothing errored. The control gate printed
# real 2.70 vs scrambled 2.86, which reads as "the judges cannot tell real
# Cirebonese from word salad" and is in fact a table of ratings attached to the
# wrong texts. phase09b's group means came out all-nan from the same mismatch.
#
# Ids are now sha1(group + text), so a cached rating either matches the exact
# document it was given for or is not used. The 618 pre-fix ratings carry
# positional ids and are discarded on sight rather than mis-joined.
#
# COST. User approved the full 755-item pool on 2026-08-19. Basis is the actual
# $0.4417 spent on 618 ratings = $0.000715/rating, so 755 items x 2 judges =
# 1510 ratings ~ $1.08, against the $1.20 hard stop inside phase09. Batch mode
# was declined earlier for this job: OpenRouter serves the 50%-cheaper batch
# route only through /api/beta/batches, which llm_client (sync chat completions)
# does not speak.
#
# NO GPU. This is API-only and deliberately does NOT gate on phase27, which is
# training on the 4060 Ti. D013 governs GPU contention; there is none here.
cd /home/haznitrama/scale-resources || exit 1
LOG=autoresearch/experiments/chain_phase28.log
PY=.venv/bin/python
say() { echo "[$(date -u +%H:%M:%S)] [p28] $*" | tee -a "$LOG"; }

# The key lives in .env, not the shell. `set -a` exports without echoing; do not
# add tracing or a dump here -- this file's contents must never reach a log.
set -a; [ -f .env ] && . ./.env; set +a
if [ -z "$OPENROUTER_API_KEY" ]; then
  say "ERROR: OPENROUTER_API_KEY not set; nothing spent"
  say "PHASE28 ABORTED"
  exit 1
fi

say "judging 755 items x 2 judges (approved ~\$1.08, cap \$1.20)"
nice -n 10 $PY autoresearch/experiments/phase09_fluency_judge.py --budget 1.20 \
  >> autoresearch/experiments/phase09d.log 2>&1
say "phase09 rc=$?"

say "analysis"
$PY autoresearch/experiments/phase09b_judge_analysis.py >> "$LOG" 2>&1
say "PHASE28 COMPLETE"
