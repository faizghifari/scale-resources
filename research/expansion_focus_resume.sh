#!/usr/bin/env bash
# Relaunch expansion_focus.sh after a taco reboot (2026-11-10). From the host:
#   docker start faiz; docker exec faiz bash /root/gen/expansion_focus_resume.sh
# Disable: touch /root/gen/expansion_focus.off
GEN=/root/gen
[ -f $GEN/expansion_focus.off ] && exit 0
for p in /proc/[0-9]*; do
  c=$(tr '\0' ' ' < $p/cmdline 2>/dev/null) || continue
  case "$c" in "bash $GEN/expansion_focus.sh"*) exit 0;; esac
done
echo "[$(date -u +%FT%TZ)] focus resume: relaunching" >> $GEN/expansion_chain.log
setsid nohup bash $GEN/expansion_focus.sh > /dev/null 2>&1 < /dev/null &
