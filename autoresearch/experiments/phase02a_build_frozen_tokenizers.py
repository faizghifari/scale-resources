"""Phase 02a: build and FREEZE one tokenizer family per language.

Rationale -- perplexity is not comparable across tokenizers, and a tokenizer
fitted to one arm's output flatters that arm. Every arm comparison from here on
must share a tokenizer, and that tokenizer must be trained on data that is
neutral with respect to the arms. So: REAL human-written corpora only. No
synthetic text of any arm ever enters tokenizer training.

Vocab size is not a free choice, because embedding parameters dominate at small
model scale: a 32k vocab at dim=256 is 8.2M embedding params, which would swamp
a 5-25M-param ablation model. So three sizes are built per language and frozen
together; each phase declares which it uses, and bits-per-byte carries
comparisons across phases.

  8k   -> Phase 03 ablation models (~5-25M params)
  16k  -> mid-scale / fallback
  32k  -> Phase 04 flagship (176M params), matches prior work in this repo

Balinese trains on dataset/cpt/bali_hq_no_val (196,404 docs, ~12.6M tokens),
which is the val-disjoint split -- verified this session that
bali_hq_200k = bali_hq_no_val (+) bali_valid_hq_5000 exactly, 0 shared docs.

Cirebonese is the hard case: dataset/cpt/cbn_hq_no_val is only 1,605 docs
(~1.0M tokens), too thin to estimate 32k merges. Two variants are built:
  cbn_only  -- real Cirebonese alone, honest but data-starved
  cbn_jav   -- real Cirebonese + a real Javanese subsample (dataset/cpt/jav_cpt)
Both are real-text-only and therefore equally neutral across arms; cbn_jav is
expected to be the usable one, and the pair lets us report what the Javanese
admixture actually bought. Javanese is capped so Cirebonese is not drowned out
in the merge statistics.

Writes: models/tokenizers/{ban,cbn_only,cbn_jav}_{8k,16k,32k}/
        experiments/results/phase02a_tokenizers.json
"""
import json
import random
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from datasets import load_from_disk, Dataset

REPO_ROOT = Path("/home/haznitrama/scale-resources")
PY = str(REPO_ROOT / ".venv" / "bin" / "python")
OUT_ROOT = REPO_ROOT / "models" / "tokenizers"
STAGE = REPO_ROOT / "autoresearch" / "exp" / "cache" / "tokenizer_corpora"
RESULTS = REPO_ROOT / "autoresearch" / "experiments" / "results" / "phase02a_tokenizers.json"

BAN_HQ = "/home/haznitrama/scale-resources/dataset/cpt/bali_hq_no_val"
CBN_HQ = "/home/haznitrama/scale-resources/dataset/cpt/cbn_hq_no_val"
JAV = "/home/haznitrama/scale-resources/dataset/cpt/jav_cpt"

VOCABS = [8000, 16000, 32000]
SEED = 42
JAV_DOCS_FOR_CBN = 40000   # ~2.7M tokens, keeps cbn a meaningful share of merges

# held-out text for measuring compression; real corpora, never synthetic
BAN_VAL = "/home/haznitrama/scale-resources/dataset/cpt/bali_valid_hq_5000"
CBN_VAL = "/home/haznitrama/scale-resources/dataset/cpt/cbn_valid_hq_1000"


def stage_corpus(name, builder):
    d = STAGE / name
    if d.exists():
        print(f"[{name}] staged corpus exists, reusing", flush=True)
        return d
    texts = builder()
    d.parent.mkdir(parents=True, exist_ok=True)
    Dataset.from_dict({"text": texts}).save_to_disk(str(d))
    print(f"[{name}] staged {len(texts):,} docs -> {d}", flush=True)
    return d


def build_ban():
    return list(load_from_disk(BAN_HQ)["text"])


def build_cbn_only():
    return list(load_from_disk(CBN_HQ)["text"])


def build_cbn_jav():
    cbn = list(load_from_disk(CBN_HQ)["text"])
    jav = load_from_disk(JAV)
    idx = random.Random(SEED).sample(range(len(jav)), min(JAV_DOCS_FOR_CBN, len(jav)))
    mix = cbn + [jav[int(i)]["text"] for i in sorted(idx)]
    random.Random(SEED + 1).shuffle(mix)
    return mix


def train_one(corpus_dir, out_dir, vocab):
    if (out_dir / "tokenizer.json").exists():
        print(f"  {out_dir.name}: exists, skipping", flush=True)
        return True, 0.0
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    r = subprocess.run(
        [PY, "train_tokenizer.py",
         "--train_dirs", str(corpus_dir),
         "--output_dir", str(out_dir),
         "--vocab_size", str(vocab),
         "--seed", str(SEED)],
        cwd=str(REPO_ROOT), capture_output=True, text=True,
    )
    el = time.time() - t0
    if r.returncode != 0:
        print(f"  {out_dir.name}: FAILED\n{r.stderr[-1500:]}", flush=True)
        shutil.rmtree(out_dir, ignore_errors=True)
        return False, el
    print(f"  {out_dir.name}: trained in {el:.0f}s", flush=True)
    return True, el


def compression(tok_dir, val_path, n=1500):
    """bytes-per-token on held-out REAL text -- the metric that matters, since
    bits-per-byte = log2(PPL)/bytes_per_token is how we compare across vocabs."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(tok_dir))
    ds = load_from_disk(val_path)
    texts = list(ds["text"])[:n]
    nb = sum(len(t.encode()) for t in texts)
    nt = sum(len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts)
    return {"docs": len(texts), "bytes": nb, "tokens": nt,
            "bytes_per_token": round(nb / nt, 4), "tokens_per_doc": round(nt / len(texts), 1)}


def main():
    print("staging real-text-only corpora (no synthetic, no arm data)", flush=True)
    corpora = {
        "ban": (stage_corpus("ban_real", build_ban), BAN_VAL),
        "cbn_only": (stage_corpus("cbn_real", build_cbn_only), CBN_VAL),
        "cbn_jav": (stage_corpus("cbn_jav_real", build_cbn_jav), CBN_VAL),
    }

    out = {
        "exp": "phase02a_frozen_tokenizers",
        "created": datetime.now(timezone.utc).isoformat(),
        "policy": ("FROZEN. Trained on real human-written corpora only -- no synthetic "
                   "text from any arm. Every arm comparison must use the same tokenizer. "
                   "Do not retrain these; if a change is ever needed, version it as a new "
                   "directory and re-run every affected experiment."),
        "vocab_assignment": {
            "8000": "Phase 03 ablation models (~5-25M params)",
            "16000": "mid-scale / fallback",
            "32000": "Phase 04 flagship (176M params); matches prior repo work",
        },
        "tokenizers": {},
    }

    for lang, (corpus_dir, val_path) in corpora.items():
        print(f"=== {lang} ===", flush=True)
        for vocab in VOCABS:
            name = f"{lang}_{vocab//1000}k"
            out_dir = OUT_ROOT / name
            ok, el = train_one(corpus_dir, out_dir, vocab)
            if not ok:
                out["tokenizers"][name] = {"failed": True}
                continue
            comp = compression(out_dir, val_path)
            out["tokenizers"][name] = {
                "path": str(out_dir), "vocab_size": vocab,
                "train_corpus": str(corpus_dir), "train_seconds": round(el, 1),
                "heldout_compression": comp,
            }
            print(f"    bytes/token on held-out real text: {comp['bytes_per_token']}", flush=True)
            RESULTS.parent.mkdir(parents=True, exist_ok=True)
            RESULTS.write_text(json.dumps(out, indent=2, ensure_ascii=False))

    RESULTS.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("\n=== SUMMARY (bytes/token on held-out real text; higher = better compression) ===", flush=True)
    for k, v in out["tokenizers"].items():
        if v.get("failed"):
            print(f"  {k:16s} FAILED"); continue
        print(f"  {k:16s} vocab={v['vocab_size']:>6}  bytes/token={v['heldout_compression']['bytes_per_token']:>7}", flush=True)
    print("PHASE02A COMPLETE", flush=True)


if __name__ == "__main__":
    main()
