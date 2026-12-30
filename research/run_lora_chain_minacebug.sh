#!/usr/bin/env bash
# Generator LoRA CPT for the min/ace/bug pilot (2026-11-09). Balinese recipe
# (models/Llama-SEA-LION-8B-ban-lora/cpt_summary.json): Llama-SEA-LION-v3-8B-IT,
# NF4, r32/a64, lr 1e-4, seq 1024, eff batch 16, bos-per-block on.
# Epochs: 1 for bug (~15M tok) and min (~32M); 3 for ace (~5M), following the
# small-corpus Cirebonese precedent. Order ace -> bug -> min so the smallest
# adapter lands first. Each run writes cpt_summary.json at the very end: that
# file is the per-language finish marker. Resume a killed run with
#   --resume models/Llama-SEA-LION-8B-<lang>-lora/checkpoint-N
cd "$(dirname "$0")/.."
export PYTHONPATH=src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=logs/lora_chain_minacebug.log
run() {  # lang corpus epochs
  local out=models/Llama-SEA-LION-8B-$1-lora
  if [ -f "$out/cpt_summary.json" ]; then echo "$(date -u +%FT%TZ) skip $1 (done)" >>"$LOG"; return; fi
  echo "$(date -u +%FT%TZ) start $1" >>"$LOG"
  .venv/bin/python -m scaleres.training.cpt_lora \
    --base models/base/Llama-SEA-LION-v3-8B-IT --train "$2" --out "$out" \
    --epochs "$3" --load-4bit --bos-per-block on --save-steps 200 \
    --eval-batch 2 --seed 42 >"logs/lora_$1.log" 2>&1
  echo "$(date -u +%FT%TZ) end $1 exit=$?" >>"$LOG"
}
run ace dataset/cpt/ace_real_v7_train 3
run bug dataset/cpt/bug_real_v6_train 1
run min dataset/cpt/min_real_v6_train 1
echo "$(date -u +%FT%TZ) CHAIN DONE" >>"$LOG"
