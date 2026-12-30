"""Priority 14: fresh Arm A generation using the new, filtered, full-scale exemplar
pools (priority13f: ban=625,432 / cbn=840,254 -- vs the original 661/1,303 that caused
~12.6x/~14x per-exemplar reuse in the just-completed 1M-token seed-sweep, the likely
root cause of Arm A losing to Arm B on both PPL and MMLU).

Deliberately NOT additive on top of the old gen_{lang}_A_1m.jsonl base -- that base
was entirely generated from the old, undersized pool and would still carry its
heavy-reuse character. This is a clean, from-scratch Arm A corpus so the reuse-rate
comparison against Arm B is not muddied by legacy data.

Targets the SAME final token scale Arm B already reached (ban=1,232,660 tok,
cbn=1,018,412 tok, from priority6) for a fair, matched-scale retrain comparison.
Request sizes are generous (accounting for pass-rate attrition) since both filtered
pools are now large enough that a SINGLE e2_generate.py call comfortably covers the
full request without needing priority6's multi-batch pool-cycling logic.

Requires: llama-server running at -np 24, port 8080 (restarted this run after being
stopped for CPT training).

Writes:
  exp/cache/gen_{ban,cbn}_A_filtered_v1.jsonl (via e2_generate.py, tag=filtered_v1)
  experiments/results/priority14_generate_arm_a_filtered.json (summary + reuse-rate
    comparison vs Arm B)

Usage (long-running, run detached):
  nohup .venv/bin/python autoresearch/experiments/priority14_generate_arm_a_filtered.py \
    > autoresearch/experiments/priority14_generate_arm_a_filtered.log 2>&1 & disown
"""
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import tiktoken

REPO_ROOT = Path("/home/haznitrama/scale-resources")
AUTORESEARCH = REPO_ROOT / "autoresearch"
CACHE_DIR = AUTORESEARCH / "exp" / "cache"
RESULTS_OUT = AUTORESEARCH / "experiments" / "results"
RESULTS_OUT.mkdir(parents=True, exist_ok=True)
PYTHON = str(REPO_ROOT / ".venv" / "bin" / "python")
E2_SCRIPT = str(AUTORESEARCH / "exp" / "e2_generate.py")

TAG = "filtered_v1"
# generous request sizes: pool sizes (625432 ban / 840254 cbn) hugely exceed these,
# so reuse rate stays negligible even with the safety margin.
REQUEST_N = {"ban": 12000, "cbn": 13000}
LANG_FULL = {"ban": "balinese", "cbn": "cirebonese"}
POOL_SIZES = {"ban": 625432, "cbn": 840254}
ARM_B_FINAL = {"ban": {"docs": 9764, "tokens": 1232660}, "cbn": {"docs": 8587, "tokens": 1018412}}
ARM_A_OLD_POOL = {"ban": 661, "cbn": 1303}

try:
    ENC = tiktoken.encoding_for_model("gpt-5-nano")
except KeyError:
    ENC = tiktoken.get_encoding("cl100k_base")


def count_passing_tokens(path):
    if not Path(path).exists():
        return 0, 0
    n_pass, total = 0, 0
    for line in open(path):
        d = json.loads(line)
        if d.get("passed") and d.get("text"):
            n_pass += 1
            total += len(ENC.encode(d["text"], disallowed_special=()))
    return n_pass, total


def run_batch(lang_code, n_request):
    env = os.environ.copy()
    env["E2_MAX_WORKERS"] = "24"
    env["E2_NP_LABEL"] = "24"
    env["E2_ARM_A_POOL_SUFFIX"] = "_filtered"
    t0 = time.time()
    r = subprocess.run(
        [PYTHON, E2_SCRIPT, "--lang", LANG_FULL[lang_code], "--arm", "A",
         "--n", str(n_request), "--tag", TAG],
        cwd=str(AUTORESEARCH), env=env, capture_output=True, text=True,
    )
    elapsed = time.time() - t0
    if r.returncode != 0:
        print(f"BATCH FAILED lang={lang_code} \nstdout:{r.stdout[-3000:]}\nstderr:{r.stderr[-3000:]}", flush=True)
        return None, elapsed
    batch_path = CACHE_DIR / f"gen_{lang_code}_A_{TAG}.jsonl"
    n_pass, tok = count_passing_tokens(batch_path)
    print(f"[{lang_code}/A] requested={n_request} -> n_pass={n_pass} tokens={tok} ({elapsed:.0f}s)", flush=True)
    return str(batch_path), elapsed


def main():
    summary = {"exp": "priority14_generate_arm_a_filtered", "created": datetime.now(timezone.utc).isoformat(),
               "config": {"tag": TAG, "request_n": REQUEST_N, "pool_sizes_filtered": POOL_SIZES,
                          "pool_sizes_old": ARM_A_OLD_POOL},
               "results": {}}
    for lang_code in ("ban", "cbn"):
        print(f"[{lang_code}/A] starting fresh generation from filtered pool (n={POOL_SIZES[lang_code]})", flush=True)
        batch_path, elapsed = run_batch(lang_code, REQUEST_N[lang_code])
        if batch_path is None:
            summary["results"][lang_code] = {"failed": True}
            continue
        n_pass, tok = count_passing_tokens(batch_path)
        reuse_rate = REQUEST_N[lang_code] / POOL_SIZES[lang_code]
        old_reuse_rate = REQUEST_N[lang_code] / ARM_A_OLD_POOL[lang_code]
        arm_b = ARM_B_FINAL[lang_code]
        summary["results"][lang_code] = {
            "n_requested": REQUEST_N[lang_code],
            "n_pass": n_pass,
            "pass_rate_pct": round(100.0 * n_pass / REQUEST_N[lang_code], 1),
            "tokens": tok,
            "elapsed_s": round(elapsed, 1),
            "reuse_rate_new_pool": round(reuse_rate, 4),
            "reuse_rate_old_pool_for_comparison": round(old_reuse_rate, 2),
            "arm_b_reference": arm_b,
            "vs_arm_b_token_ratio": round(tok / arm_b["tokens"], 3) if arm_b["tokens"] else None,
        }
        print(json.dumps(summary["results"][lang_code], indent=2), flush=True)

    (RESULTS_OUT / "priority14_generate_arm_a_filtered.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("wrote priority14_generate_arm_a_filtered.json", flush=True)
    print("ALL LANGS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
