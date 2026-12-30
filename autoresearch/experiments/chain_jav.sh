#!/bin/bash
# Run the Javanese-auxiliary Cirebonese cells in the GPU gap.
#
# chain_cbn2.sh finishes its Arm C cells ~0.8h before Arm A generation ends, and
# sits idle in a wait loop. These two cells fit almost exactly in that window, so
# they cost ~0.3h of net wall clock rather than ~1.1h.
#
# Both chains share the same wait_gpu discipline (D013): chain_cbn2's wait_gpu
# pattern includes phase21_cirebonese, so it will queue behind these rather than
# collide with them.
cd /home/haznitrama/scale-resources || exit 1
LOG=autoresearch/experiments/chain_cbn.log
say() { echo "[$(date -u +%H:%M:%S)] [jav] $*" | tee -a "$LOG"; }

busy() {
  for p in $(pgrep -f "$1" 2>/dev/null); do
    case "$(cat /proc/$p/comm 2>/dev/null)" in python|python3|python3.*) return 0 ;; esac
  done
  return 1
}

# Wait until the Arm C cell that precedes the gap has finished.
say "waiting for gpt2/mixC_100M to finish"
while ! grep -q "gpt2/mixC_100M rc=" "$LOG" 2>/dev/null; do
  sleep 60
  if ! pgrep -f "chain_cbn2.sh" >/dev/null 2>&1; then
    say "chain_cbn2 is gone; running anyway"; break
  fi
done

for cell in small/mixJav gpt2/mixJav; do
  while busy "phase21_cirebonese|phase07_model_size_sweep.py|train.py"; do sleep 30; done
  say "training $cell"
  nice -n 10 .venv/bin/python autoresearch/experiments/phase21_cirebonese_mixing.py \
    --only "$cell" >> autoresearch/experiments/phase21.log 2>&1
  say "$cell rc=$?"
done

say "JAV CELLS COMPLETE"
