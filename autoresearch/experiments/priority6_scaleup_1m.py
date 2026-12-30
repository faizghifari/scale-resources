"""Priority 6 (this run's addition): extend Arms A/B for both languages from the
existing 400-docs/arm base up to ~1,000,000 PASSING synthetic tokens/arm/language,
per user direction that 400 (and even the previously-planned 2000) docs/arm is too
small to see a meaningful training/PPL signal against an 807,631-token HQ corpus
(current synthetic share of the CPT mix is only ~5.6%, see
experiments/results/e5_data_prep_ban_rerun.json).

Method: ADDITIVE on top of the existing gen_{lang}_{arm}_combined_scaleup.jsonl (400
docs/arm: 100-doc pilot + 300-doc more1, tag-seeded so re-running with a new --tag
gives fresh generations, not duplicates of the pilot/more1 content -- see
exp/e2_generate.py's seed_for()). Repeatedly invokes the existing, unmodified
exp/e2_generate.py (only its MAX_WORKERS/serving-label are now env-overridable, see
E2_MAX_WORKERS/E2_NP_LABEL) as a subprocess per batch:
  - Arm A: exemplar pool is capped per-invocation (661 ban / 1303 cbn gap-latent
    exemplars, gap_exemplar_pool_{lang}.json) -- exp/e2_generate.py's own `n =
    min(args.n, len(exemplars))` clips any --n above pool size. So Arm A needs
    MULTIPLE tagged batches (scale1m_01, scale1m_02, ...) to accumulate enough
    requests; each batch cycles through the full exemplar pool again with a fresh
    tag-derived seed per doc (real new generations, not cached repeats).
  - Arm B: exemplar pool is the full 40,000-chunk Indonesian neighbor pool -- large
    enough that the remaining token budget can be requested in one or two batches.

Server must already be running (llama-server, restarted at -np 16 this run per the
throughput benchmark in ralph/results/e2_ban_A_bench_np16.json: 33.8 docs/min vs the
original ~13 docs/min at -np 8, no pass-rate degradation: 94.0% vs baseline 95.2%).

Writes (progress, resumable/inspectable while running):
  experiments/results/priority6_scaleup_1m_status.json   (updated after every batch)
Writes (final per-arm concatenated corpus, existing combined_scaleup.jsonl files are
NEVER modified/deleted -- this script only reads them for the running token total):
  exp/cache/gen_{lang}_{arm}_1m.jsonl   (existing combined_scaleup + all new batches)

Usage (run detached, this is a multi-hour job):
  nohup .venv/bin/python autoresearch/experiments/priority6_scaleup_1m.py \
    > autoresearch/experiments/priority6_scaleup_1m.log 2>&1 & disown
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
STATUS_PATH = RESULTS_OUT / "priority6_scaleup_1m_status.json"
PYTHON = str(REPO_ROOT / ".venv" / "bin" / "python")
E2_SCRIPT = str(AUTORESEARCH / "exp" / "e2_generate.py")

TARGET_TOKENS = 1_000_000
POOL_CAP = {"ban": {"A": 661, "B": 40000}, "cbn": {"A": 1303, "B": 40000}}
LANG_FULL = {"ban": "balinese", "cbn": "cirebonese"}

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


def load_status():
    if STATUS_PATH.exists():
        return json.loads(STATUS_PATH.read_text())
    return {"exp": "priority6_scaleup_1m", "target_tokens_per_arm": TARGET_TOKENS, "arms": {}}


def save_status(status):
    status["updated"] = datetime.now(timezone.utc).isoformat()
    STATUS_PATH.write_text(json.dumps(status, indent=2, ensure_ascii=False))


def run_batch(lang_code, arm, tag, n_request):
    env = os.environ.copy()
    env["E2_MAX_WORKERS"] = "24"
    env["E2_NP_LABEL"] = "24"
    t0 = time.time()
    r = subprocess.run(
        [PYTHON, E2_SCRIPT, "--lang", LANG_FULL[lang_code], "--arm", arm,
         "--n", str(n_request), "--tag", tag],
        cwd=str(AUTORESEARCH), env=env, capture_output=True, text=True,
    )
    elapsed = time.time() - t0
    if r.returncode != 0:
        print(f"BATCH FAILED lang={lang_code} arm={arm} tag={tag}\nstdout:{r.stdout[-2000:]}\nstderr:{r.stderr[-2000:]}", flush=True)
        return None, elapsed
    batch_path = CACHE_DIR / f"gen_{lang_code}_{arm}_{tag}.jsonl"
    n_pass, tok = count_passing_tokens(batch_path)
    print(f"[{lang_code}/{arm}] tag={tag} requested={n_request} -> n_pass={n_pass} tokens={tok} ({elapsed:.0f}s)", flush=True)
    return str(batch_path), elapsed


def process_arm(lang_code, arm):
    status = load_status()
    key = f"{lang_code}_{arm}"
    st = status["arms"].setdefault(key, {"batches": [], "base_files": [], "done": False})
    if st["done"]:
        print(f"[{lang_code}/{arm}] already marked done, skipping", flush=True)
        return

    base_file = CACHE_DIR / f"gen_{lang_code}_{arm}_combined_scaleup.jsonl"
    if not st["base_files"]:
        st["base_files"] = [str(base_file)]
    base_pass, base_tok = count_passing_tokens(base_file)
    total_tok = base_tok + sum(b["tokens"] for b in st["batches"])
    print(f"[{lang_code}/{arm}] starting: base={base_pass} docs/{base_tok} tok, "
          f"{len(st['batches'])} prior new batches, running_total={total_tok} tok, "
          f"target={TARGET_TOKENS}", flush=True)

    batch_idx = len(st["batches"]) + 1
    pool_cap = POOL_CAP[lang_code][arm]
    while total_tok < TARGET_TOKENS:
        remaining = TARGET_TOKENS - total_tok
        if arm == "A":
            n_request = pool_cap  # always request full pool; script clips anyway
        else:
            # Arm B: estimate docs needed from the running average tokens/pass-doc
            n_done = base_pass + sum(b["n_pass"] for b in st["batches"])
            avg_tok = (total_tok / n_done) if n_done else 130.0
            pass_rate = 0.85  # conservative floor if no batches yet this arm
            if st["batches"]:
                n_req_prior = sum(b["n_requested"] for b in st["batches"])
                n_pass_prior = sum(b["n_pass"] for b in st["batches"])
                if n_req_prior:
                    pass_rate = max(0.3, n_pass_prior / n_req_prior)
            n_request = int((remaining / avg_tok) / pass_rate * 1.1) + 50
            n_request = min(n_request, pool_cap)

        tag = f"scale1m_{batch_idx:02d}"
        batch_path, elapsed = run_batch(lang_code, arm, tag, n_request)
        if batch_path is None:
            print(f"[{lang_code}/{arm}] stopping after failed batch tag={tag}", flush=True)
            save_status(status)
            return
        n_pass, tok = count_passing_tokens(batch_path)
        st["batches"].append({
            "tag": tag, "n_requested": n_request, "n_pass": n_pass,
            "tokens": tok, "elapsed_s": round(elapsed, 1),
            "path": str(batch_path),
        })
        total_tok = base_tok + sum(b["tokens"] for b in st["batches"])
        st["running_total_tokens"] = total_tok
        save_status(status)
        batch_idx += 1
        if arm == "A" and n_pass == 0:
            print(f"[{lang_code}/{arm}] batch produced 0 passing docs, aborting to avoid infinite loop", flush=True)
            break

    # merge base + all new batches into one combined corpus file for this arm
    out_path = CACHE_DIR / f"gen_{lang_code}_{arm}_1m.jsonl"
    with open(out_path, "w") as out:
        for src in [base_file] + [Path(b["path"]) for b in st["batches"]]:
            if src.exists():
                out.write(src.read_text())
    final_pass, final_tok = count_passing_tokens(out_path)
    st["done"] = True
    st["final_merged_file"] = str(out_path)
    st["final_n_pass"] = final_pass
    st["final_tokens"] = final_tok
    save_status(status)
    print(f"[{lang_code}/{arm}] DONE: {final_pass} passing docs, {final_tok} tokens -> {out_path}", flush=True)


def main():
    for lang_code in ["ban", "cbn"]:
        for arm in ["A", "B"]:
            process_arm(lang_code, arm)
    print("ALL ARMS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
