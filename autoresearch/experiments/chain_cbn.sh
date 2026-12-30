#!/bin/bash
# Cirebonese GPU queue. Sequential on the GPU (D013). Arm A generation runs
# concurrently on the API and is NOT a GPU job, so it does not gate these.
#
# Cheap cells first so the shape of the result is visible early:
#   small/real_4x     ~2 min      gpt2/real_4x      ~4 min
#   small/real_16x    ~6 min      gpt2/real_16x    ~17 min
#   small/mixC_100M  ~40 min      gpt2/mixC_100M   ~1.8h
# then mixA_100M at both sizes once the Arm A corpus exists.
cd /home/haznitrama/scale-resources || exit 1
LOG=autoresearch/experiments/chain_cbn.log
say() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }

busy() {
  for p in $(pgrep -f "$1" 2>/dev/null); do
    case "$(cat /proc/$p/comm 2>/dev/null)" in python|python3|python3.*) return 0 ;; esac
  done
  return 1
}
wait_gpu() { while busy "phase07_model_size_sweep.py|phase21_cirebonese|train.py"; do sleep 30; done; }

for cell in small/real_4x small/real_16x gpt2/real_4x gpt2/real_16x \
            small/mixC_100M gpt2/mixC_100M; do
  wait_gpu
  say "training $cell"
  nice -n 10 .venv/bin/python autoresearch/experiments/phase21_cirebonese_mixing.py \
    --only "$cell" >> autoresearch/experiments/phase21.log 2>&1
  say "$cell rc=$?"
done

say "Arm C cells done; waiting for Arm A Cirebonese generation"
while busy "lang cirebonese"; do sleep 120; done
say "generation finished"

for cell in small/mixA_100M gpt2/mixA_100M; do
  wait_gpu
  say "training $cell"
  nice -n 10 .venv/bin/python autoresearch/experiments/phase21_cirebonese_mixing.py \
    --only "$cell" >> autoresearch/experiments/phase21.log 2>&1
  say "$cell rc=$?"
done

say "CBN CHAIN COMPLETE"
