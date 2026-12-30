"""E5 prep -- convert dataset/bali_mmlu (HF arrow dataset) to the JSON-list format
eval_mcqa.py expects. Schema already matches 1:1: question/answer/context/choices/
category/grade/question_id.

Usage: .venv/bin/python exp/e5_prep_mmlu.py
Writes: exp/cache/bali_mmlu.json
"""
import json
from datasets import load_from_disk

ds = load_from_disk("/home/haznitrama/scale-resources/dataset/bali_mmlu")
rows = ds.to_list()
out_path = "/home/haznitrama/scale-resources/autoresearch/exp/cache/bali_mmlu.json"
with open(out_path, "w") as f:
    json.dump(rows, f, ensure_ascii=False)
print(f"wrote {len(rows)} rows to {out_path}")
