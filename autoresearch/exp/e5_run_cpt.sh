#!/usr/bin/env bash
# E5 -- continued pretraining per arm, reusing train.py (NOT cpt_unsloth.py, unsloth is
# not installed -- see DECISIONS D009) with --init_from_path_or_id to continue from the
# existing models/Balinese-SmallLM-FilteredAll checkpoint. Run from repo root
# (/home/haznitrama/scale-resources). One arg: arm in {D,A,B,C}.
#
# IMPORTANT: stop the llama-server before running this (GPU contention) --
#   kill $(pgrep -f llama-server) ; restart after with the command in ralph/STATUS.md.
set -euo pipefail
ARM="$1"
ROOT=/home/haznitrama/scale-resources
PY="$ROOT/.venv/bin/python"
BASE_CKPT="$ROOT/models/Balinese-SmallLM-FilteredAll"
DATA_DIR="$ROOT/autoresearch/exp/cache/e5_data"
OUT_DIR="$ROOT/autoresearch/exp/cache/e5_models/ban_${ARM}"

cd "$ROOT"
"$PY" train.py \
  --tokenizer_path_or_id "$BASE_CKPT" \
  --init_from_path_or_id "$BASE_CKPT" \
  --train_dirs "$DATA_DIR/ban_${ARM}" \
  --val_dirs "$DATA_DIR/ban_val" \
  --output_dir "$OUT_DIR" \
  --seq_len 512 \
  --num_train_epochs 1 \
  --per_device_train_batch_size 2 \
  --per_device_eval_batch_size 2 \
  --gradient_accumulation_steps 8 \
  --save_strategy epoch \
  --eval_strategy epoch \
  --disable_early_stopping \
  --report_to none \
  --seed 42 \
  --dataloader_num_workers 2 \
  --run_name "e5_ban_${ARM}"

echo "=== eval_ppl for arm $ARM ==="
"$PY" eval_ppl.py \
  --model_path_or_id "$OUT_DIR" \
  --data_dirs "$DATA_DIR/ban_val" \
  --seq_len 512 \
  --report_to none

echo "=== eval_mcqa for arm $ARM ==="
"$PY" eval_mcqa.py \
  --model_path_or_id "$OUT_DIR" \
  --data_path "$ROOT/autoresearch/exp/cache/bali_mmlu.json" \
  --lang bali \
  --report_to none
