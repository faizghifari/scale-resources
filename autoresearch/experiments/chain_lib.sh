# Shared guards for chain_*.sh scripts.  Source it:  . autoresearch/experiments/chain_lib.sh
#
# WHY THIS EXISTS. Three separate chains this session stalled or misfired because a
# `pgrep -f <pattern>` guard matched a process whose command line merely MENTIONED
# the pattern rather than one executing it. The failure is silent and expensive:
#
#   1. chain_phase31  refused to start -- `pgrep -f "chain_phase30.sh"` matched the
#                     heredoc that was WRITING chain_phase31, because the pattern
#                     appeared in a comment inside it.
#   2. chain_phase31  refused again -- the same guard matched the parent shell that
#                     had just launched it, since the launcher's argv contains the
#                     script path.
#   3. chain_phase46  waited 29 HOURS for a sampler that had finished 23h earlier,
#                     because `pgrep -f "phase06_generation_audit"` matched a
#                     leftover `bash -c` wrapper that had launched it long before.
#
# THE RULE. A process genuinely running a script has that script as argv[1] (shebang
# exec gives argv = [/bin/bash, ./path] and an interpreter gives [python, path]).
# A shell that merely mentions it has argv[1] = "-c". So compare argv[1]'s basename;
# never grep the whole command line.
#
# Two more traps these guards avoid:
#   - self-match: always skip $$ (and the caller's own pid).
#   - /proc races: a pid can vanish between listing and reading, so every read is
#     guarded and failures are skipped rather than aborting the loop.

# running <script-basename> [pid-to-ignore...]
#   -> 0 if some process is genuinely executing that script
running() {
  local want=$1; shift
  local skip=" $$ $* "
  local p a1
  for p in $(ls /proc 2>/dev/null | grep -E '^[0-9]+$'); do
    case "$skip" in *" $p "*) continue ;; esac
    # `2>/dev/null` on tr does NOT silence a failed `<` redirect -- the SHELL
    # reports that, before tr runs -- and pids vanish constantly, so the naive
    # form spams "/proc/NNN/cmdline: No such file". Redirect the whole group.
    a1=$( { tr '\0' '\n' < "/proc/$p/cmdline" | sed -n '2p'; } 2>/dev/null )
    [ -n "$a1" ] || continue
    if [ "$(basename "$a1" 2>/dev/null)" = "$want" ]; then
      return 0
    fi
  done
  return 1
}

# wait_for_idle <script-basename> [more...]
#   Blocks until none of the named scripts are running. Prints a heartbeat so a
#   stuck wait is visible in the log instead of looking like a hang.
wait_for_idle() {
  local n=0 s
  while :; do
    local any=""
    for s in "$@"; do
      if running "$s"; then any=$s; break; fi
    done
    [ -z "$any" ] && return 0
    n=$((n+1))
    if [ $((n % 30)) -eq 1 ]; then
      echo "[$(date -u +%H:%M:%S)] [chain_lib] still waiting on $any (${n}0s)"
    fi
    sleep 10
  done
}

# gpu_busy -> 0 while a heavy GPU job is running (D013: never two at once)
gpu_busy() {
  running train.py && return 0
  running phase21_cirebonese_mixing.py && return 0
  local p a0
  for p in $(ls /proc 2>/dev/null | grep -E '^[0-9]+$'); do
    a0=$( { tr '\0' '\n' < "/proc/$p/cmdline" | sed -n '1p'; } 2>/dev/null )
    [ -n "$a0" ] || continue
    case "$(basename "$a0" 2>/dev/null)" in llama-server) return 0 ;; esac
  done
  return 1
}
