#!/usr/bin/env bash
# faiz-gen-guard.sh -- keep the scale-resources Balinese generation alive.
#
# Runs from the haznitrama user crontab every 10 minutes on apple and stew.
# A generation run is started with `docker exec -d`, which does NOT survive a
# host reboot: the container returns under its restart policy but the exec'd
# processes are gone, silently. apple and stew reboot together roughly weekly
# (20 Sep, 28 Sep), so a multi-day run is guaranteed to be interrupted.
#
# This guard relaunches the run after a reboot or crash, and advances it from
# the current exemplar pool (stage 1) to the ext1 pool (stage 2) when stage 1
# ends -- replacing ban_ext1_chain.sh, which was itself a detached process and
# died the same way. Entirely user-level: it writes only under $HOME and
# touches nothing outside the `faiz` container.
#
# Relaunching is safe: generation resumes by completed prompt index and counts
# tokens already on disk toward --target-tokens, so it never re-generates or
# overshoots.
set -u

STATE="$HOME/.local/state/faiz-gen-guard"
CONF="${FAIZ_GEN_CONF:-$HOME/.config/faiz-gen-guard.conf}"
[ -r "$CONF" ] || exit 0
mkdir -p "$STATE"
# shellcheck disable=SC1090
. "$CONF"   # HOST W MARK CMD1 CMD2 PRE2

C=faiz
LOGF="$STATE/guard.log"
STAMP="$STATE/launch.stamp"
WARMUP=1200   # seconds to let llama-servers come up before judging a launch dead

exec 9>"$STATE/guard.lock" || exit 0
flock -n 9 || exit 0

log() { echo "[guard $(date -u +'%F %T')] $*" >> "$LOGF"; }
dex() { docker exec "$C" bash -lc "$1" >/dev/null 2>&1; }

[ "$(docker inspect -f '{{.State.Running}}' "$C" 2>/dev/null)" = true ] || {
  log "container $C is not running -- nothing to do"; exit 0; }

S1="$W/ban_stage1_$HOST.finished"   # guard-owned: stage 1 complete
RAW="$W/$MARK"                      # run-script-owned: the last run completed

launch() {  # $1 = command, $2 = label
  date +%s > "$STAMP"
  log "launching $2"
  docker exec -d "$C" bash -lc "$1"
}

# everything finished?
if dex "test -f '$S1' && test -f '$RAW'"; then exit 0; fi

# stage 1 just completed -> promote its marker and start stage 2
if dex "test -f '$RAW'" && ! dex "test -f '$S1'"; then
  dex "mv '$RAW' '$S1'"
  [ -n "${PRE2:-}" ] && dex "$PRE2"
  launch "$CMD2" "stage2 (ext1 pool) after stage1 completion"
  exit 0
fi

# Is the generator alive? Match on the EXECUTABLE first (must be python3), then
# on the cmdline. Without the exe filter this check matches its own `bash -lc`
# process, whose cmdline contains the search string, and always reports "alive"
# -- the same self-match that pgrep -f causes (registry F78).
if docker exec "$C" bash -lc 'for p in $(ls /proc 2>/dev/null | grep -E "^[0-9]+$"); do
     [ "$p" = "$$" ] && continue
     exe=$(readlink "/proc/$p/exe" 2>/dev/null) || continue
     case "$exe" in *python3*) ;; *) continue ;; esac
     grep -qa taco_generate "/proc/$p/cmdline" 2>/dev/null && exit 0
   done; exit 1' >/dev/null 2>&1; then
  exit 0
fi

# not alive -- but a recent launch may still be bringing its servers up
if [ -r "$STAMP" ]; then
  age=$(( $(date +%s) - $(cat "$STAMP" 2>/dev/null || echo 0) ))
  [ "$age" -lt "$WARMUP" ] && exit 0
fi

if dex "test -f '$S1'"; then
  launch "$CMD2" "stage2 (ext1 pool) -- was not running"
else
  launch "$CMD1" "stage1 (current pool) -- was not running"
fi
