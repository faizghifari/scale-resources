#!/usr/bin/env bash
# Keeps the three expansion chains alive across taco reboots (2026-11-09).
# Run from the HOST user's crontab:
#   */10 * * * * docker start faiz >/dev/null 2>&1; docker exec faiz bash /root/gen/expansion_resume.sh
#   @reboot sleep 120; docker start faiz >/dev/null 2>&1; docker exec faiz bash /root/gen/expansion_resume.sh
# A chain is relaunched only if it has no terminal marker (prod.finished /
# blocked / failed) and no live process. The chain itself resumes from markers,
# checkpoints and completed generation indices. To disable without editing cron:
#   touch /root/gen/expansion_resume.off
GEN=/root/gen
[ -f $GEN/expansion_resume.off ] && exit 0
declare -A SPEC=(
  [ace]="4 9004 --epochs 3"
  [bug]="5 9005 --epochs 1"
  [min]="6 9006 --epochs 1 --max-steps 1320"
)
running() {  # lang -> 0 if a chain process for it is alive (scan /proc, never pgrep -f)
  for p in /proc/[0-9]*; do
    c=$(tr '\0' ' ' < $p/cmdline 2>/dev/null) || continue
    case "$c" in "bash $GEN/expansion_lang_chain.sh $1 "*) return 0;; esac
  done
  return 1
}
for L in ace bug min; do
  for m in ${L}_prod.finished chain_$L.blocked chain_$L.failed; do [ -f $GEN/$m ] && continue 2; done
  running $L && continue
  echo "[$(date -u +%FT%TZ)] resume: relaunching $L" >> $GEN/expansion_chain.log
  setsid nohup bash $GEN/expansion_lang_chain.sh $L ${SPEC[$L]} > /dev/null 2>&1 < /dev/null &
done
