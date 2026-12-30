#!/bin/bash
# Final Cirebonese sequence: rebuild the Arm C matched cell with EXACT token
# accounting, finish the remaining cells, retry the CUDA-killed one, then run
# benchmarks. Single chain, strictly serial (D013).
#
# WHY THE REBUILD. Arm A sets the shared budget by exact streaming count
# (88,889,226 tokens). Arm C was taking budget/per_doc using a 1,500-doc probe
# that put Arm C at 580 tok/doc when the true mean is 637, so Arm C trained on
# 101,568,142 tokens against Arm A's 92,838,118 -- a 9.4% advantage to the arm
# being used as the control. Measured directly with the Rust tokenizer over both
# saved datasets, not inferred. phase21 now counts Arm C exactly.
#
# The over-budget run is NOT discarded: it is kept as small__mixC_match_plus9pct,
# an upper bound on Arm C. If Arm A wins against a 9.4%-advantaged Arm C, the
# matched result is that much safer.
cd /home/haznitrama/scale-resources || exit 1
LOG=autoresearch/experiments/chain_cbn.log
PY=.venv/bin/python
DATA=autoresearch/exp/cache/phase21_data
RESULTS=autoresearch/experiments/results/phase21_cirebonese.json
say() { echo "[$(date -u +%H:%M:%S)] [final] $*" | tee -a "$LOG"; }

busy() {
  for p in $(pgrep -f "$1" 2>/dev/null); do
    case "$(cat /proc/$p/comm 2>/dev/null)" in python|python3|python3.*) return 0 ;; esac
  done
  return 1
}

run_cell() {
  while busy "phase21_cirebonese|phase07_model_size_sweep.py|train.py"; do sleep 30; done
  say "training $1"
  nice -n 10 $PY autoresearch/experiments/phase21_cirebonese_mixing.py \
    --only "$1" >> autoresearch/experiments/phase21.log 2>&1
  say "$1 rc=$?"
}

say "waiting for the in-flight over-budget run to finish"
while busy "phase21_cirebonese|train.py"; do sleep 30; done

# --- preserve the over-budget result, then force a clean rebuild -------------
say "archiving over-budget Arm C result and clearing its dataset"
$PY - <<'PYEOF'
import json, pathlib, shutil
res = pathlib.Path("autoresearch/experiments/results/phase21_cirebonese.json")
d = json.loads(res.read_text())
p = d.get("points", {})
if "small__mixC_match" in p and "HEADLINE_ood" in p["small__mixC_match"]:
    rec = p.pop("small__mixC_match")
    rec["note"] = ("Arm C at 101,568,142 tokens against Arm A's 92,838,118 "
                   "(+9.4%): built with a probe estimate before exact token "
                   "accounting was added. Kept as an upper bound on Arm C, not "
                   "as the matched control.")
    rec["tokens_exact_measured"] = 101568142
    p["small__mixC_match_plus9pct"] = rec
    res.write_text(json.dumps(d, indent=2, ensure_ascii=False))
    print("archived small__mixC_match -> small__mixC_match_plus9pct")
else:
    print("no completed small__mixC_match to archive")
shutil.rmtree("autoresearch/exp/cache/phase21_data/mixC_match", ignore_errors=True)
print("cleared mixC_match dataset")
PYEOF

run_cell small/mixC_match
run_cell gpt2/mixC_match
run_cell small/javOnly
run_cell gpt2/mixA_match     # retry: died at step 450 with CUDA unknown error

# --- retry anything still marked failed, once -------------------------------
failed=$($PY - <<'PYEOF'
import json, pathlib
p = pathlib.Path("autoresearch/experiments/results/phase21_cirebonese.json")
d = json.loads(p.read_text()) if p.exists() else {}
bad = [k for k, v in d.get("points", {}).items()
       if v.get("failed") or "HEADLINE_ood" not in v]
print(" ".join(k.replace("__", "/", 1) for k in sorted(bad)))
PYEOF
)
if [ -n "$failed" ]; then
  say "still failed, one more pass: $failed"
  for cell in $failed; do run_cell "$cell"; done
else
  say "all cells have results"
fi

# --- benchmarks, only once nothing else touches the GPU ---------------------
while busy "phase21_cirebonese|phase07_model_size_sweep.py|train.py"; do sleep 30; done
say "running benchmarks"
nice -n 10 $PY autoresearch/experiments/phase23_benchmarks.py \
  >> autoresearch/experiments/phase23.log 2>&1
say "benchmarks rc=$?"
say "FINAL SEQUENCE DONE"
