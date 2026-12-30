#!/usr/bin/env bash
# Kill processes by EXECUTABLE PATH plus an argv match, without ever matching
# the caller.
#
# WHY THIS EXISTS. `pgrep -f <pattern>` and `pkill -f <pattern>` match against
# the full command line, and the command line of the script doing the matching
# CONTAINS THE PATTERN -- because the pattern is written in it. This programme
# has been bitten six times:
#   * pgrep -f "research/scan.py"            -- reported itself as running
#   * pgrep -f "filter_synthetic.*ban_100M"  -- same
#   * pkill -f "until grep -aqE"             -- killed its own launcher
#   * pgrep -f "snapshot_download"           -- waited 3.5h on itself
#   * pgrep -cf "pull_score_sweep.sh"        -- counted itself
#   * a kill loop over llama-server matching a GGUF name -- KILLED ITSELF
#     mid-script, leaving GPUs idle, no logs, and no error for 45 minutes
#
# THE FIX that actually generalises is not a better regex. It is to match on
# /proc/PID/exe, the resolved executable. A bash script's exe is /bin/bash, so
# it can never match a binary path no matter what its argv says. $$ is skipped
# too, belt and braces.
#
# Usage:
#   research/killmatch.sh <exe-suffix> [argv-substring]   # kill
#   DRY=1 research/killmatch.sh <exe-suffix> [argv-substring]  # list only
#
#   research/killmatch.sh /llama.cpp/build/bin/llama-server my-model.gguf
#
# Prints one line per process acted on; exits 0 even when nothing matches, so
# it is safe in a pipeline. ALWAYS run with DRY=1 first when the host is shared
# -- on taco, GPUs 0-3 run another team's Hermes server and must not be touched.
set -u
EXE_SUFFIX=${1:?usage: killmatch.sh <exe-suffix> [argv-substring]}
ARGV_MATCH=${2:-}
SELF=$$
n=0
for p in $(ls /proc 2>/dev/null | grep -E '^[0-9]+$'); do
  [ "$p" = "$SELF" ] && continue
  [ "$p" = "$PPID" ] && continue
  exe=$(readlink "/proc/$p/exe" 2>/dev/null) || continue
  case "$exe" in *"$EXE_SUFFIX") ;; *) continue ;; esac
  if [ -n "$ARGV_MATCH" ]; then
    tr '\0' '\n' < "/proc/$p/cmdline" 2>/dev/null \
      | grep -qF -- "$ARGV_MATCH" || continue
  fi
  if [ -n "${DRY:-}" ]; then
    echo "would kill $p  $exe"
  else
    kill "$p" 2>/dev/null && echo "killed $p  $exe"
  fi
  n=$((n+1))
done
[ "$n" -eq 0 ] && echo "no match for exe=*$EXE_SUFFIX argv=${ARGV_MATCH:-<any>}"
exit 0
