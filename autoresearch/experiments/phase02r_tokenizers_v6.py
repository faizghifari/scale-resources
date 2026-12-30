"""Phase 02r: rebuild the frozen tokenizers on CLEAN real text.

The v1 tokenizers (models/tokenizers/) were trained on bali_hq_no_val and
cbn_hq_no_val before those corpora were audited. Both turned out to be badly
contaminated -- the Balinese pool is ~25% English/German e-commerce keyword spam
and the Cirebonese pool is ~50% standard Indonesian. A BPE tokenizer trained on
that spends merges on "sterling", "jewellery" and Indonesian poetry vocabulary
instead of on Balinese and Cirebonese morphology, and every downstream
perplexity inherits the distortion.

v1 is NOT overwritten. phase02a's own policy says a change must be versioned as
a new directory and the affected experiments re-run, so these are written to
models/tokenizers_v6/ and v1 is left in place for comparison.

Training data (phase02e outputs, real text only, no synthetic of any arm):
    ban_*        ban_clean_v6_train        116,557 docs
    cbn_only_*   cbn_expanded_v4_train           620 docs
    cbn_jav_*    cbn_expanded_v4_train + a capped sample of jav_clean_v3

620 real Cirebonese documents cannot support a 32k vocabulary, and saying so is
the point of building cbn_only anyway: it makes the data-starvation visible in a
number instead of leaving it as an assumption. cbn_jav is the variant expected
to be usable. Note that v1 found cbn_only BEAT cbn_jav on compression -- that
result was measured against a Cirebonese val set which is now known to be ~60%
Indonesian, so it needs re-deciding here on clean data rather than carrying over.

Writes: models/tokenizers_v6/{ban,cbn_only,cbn_jav}_{8k,16k,32k}/
        experiments/results/phase02n_tokenizers_v6.json
"""
import json
import random
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from datasets import load_from_disk, Dataset

ROOT = Path("/home/haznitrama/scale-resources")
PY = str(ROOT / ".venv" / "bin" / "python")
OUT_ROOT = ROOT / "models" / "tokenizers_v6"
STAGE = ROOT / "autoresearch" / "exp" / "cache" / "tokenizer_corpora_v6"
RESULTS = ROOT / "autoresearch" / "experiments" / "results" / "phase02n_tokenizers_v6.json"

BAN_TRAIN = str(ROOT / "dataset/cpt/ban_clean_v6_train")
BAN_VAL = str(ROOT / "dataset/cpt/ban_clean_v6_val")
CBN_TRAIN = str(ROOT / "dataset/cpt/cbn_expanded_v4_train")
CBN_VAL = str(ROOT / "dataset/cpt/cbn_expanded_v4_val")
JAV = str(ROOT / "dataset/cpt/jav_clean_v3")

VOCABS = [8000, 16000, 32000]
SEED = 42
JAV_DOCS_FOR_CBN = 40000


def stage_corpus(name, builder):
    d = STAGE / name
    if (d / "dataset_info.json").exists() or (d / "state.json").exists():
        print(f"[{name}] staged, reusing", flush=True)
        return d
    texts = builder()
    d.parent.mkdir(parents=True, exist_ok=True)
    Dataset.from_dict({"text": texts}).save_to_disk(str(d))
    print(f"[{name}] staged {len(texts):,} docs", flush=True)
    return d


def build_ban():
    return list(load_from_disk(BAN_TRAIN)["text"])


def build_cbn_only():
    return list(load_from_disk(CBN_TRAIN)["text"])


def build_cbn_jav():
    cbn = list(load_from_disk(CBN_TRAIN)["text"])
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
        [PY, "train_tokenizer.py", "--train_dirs", str(corpus_dir),
         "--output_dir", str(out_dir), "--vocab_size", str(vocab), "--seed", str(SEED)],
        cwd=str(ROOT), capture_output=True, text=True)
    el = time.time() - t0
    if r.returncode != 0:
        print(f"  {out_dir.name}: FAILED\n{r.stderr[-1200:]}", flush=True)
        shutil.rmtree(out_dir, ignore_errors=True)
        return False, el
    print(f"  {out_dir.name}: {el:.0f}s", flush=True)
    return True, el


def compression(tok_dir, val_path, n=1500):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(tok_dir))
    texts = list(load_from_disk(val_path)["text"])[:n]
    nb = sum(len(t.encode()) for t in texts)
    nt = sum(len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts)
    return {"docs": len(texts), "bytes": nb, "tokens": nt,
            "bytes_per_token": round(nb / nt, 4)}


def main():
    corpora = {
        "ban": (stage_corpus("ban_clean", build_ban), BAN_VAL),
        "cbn_only": (stage_corpus("cbn_clean", build_cbn_only), CBN_VAL),
        "cbn_jav": (stage_corpus("cbn_jav_clean", build_cbn_jav), CBN_VAL),
    }
    out = {
        "exp": "phase02f_tokenizers_v6",
        "created": datetime.now(timezone.utc).isoformat(),
        "policy": ("FROZEN v6. Real human-written text only, post-audit (phase02d) and "
                   "post-clean (phase02e). No synthetic text of any arm, and explicitly "
                   "NOT bali_cpt_705k / cbn_cpt_705k, which are machine-translated. "
                   "v1 in models/tokenizers/ is retained, not overwritten."),
        "supersedes": "phase02a and phase02f (v1 trained on unaudited, ~25%-spam / ~50%-Indonesian corpora)",
        "tokenizers": {},
    }

    for lang, (corpus_dir, val_path) in corpora.items():
        print(f"=== {lang} ===", flush=True)
        for vocab in VOCABS:
            name = f"{lang}_{vocab//1000}k"
            out_dir = OUT_ROOT / name
            ok, el = train_one(corpus_dir, out_dir, vocab)
            if not ok:
                out["tokenizers"][name] = {"failed": True,
                                           "likely_cause": "insufficient training text for this vocab size"}
                RESULTS.write_text(json.dumps(out, indent=2, ensure_ascii=False))
                continue
            comp = compression(out_dir, val_path)
            out["tokenizers"][name] = {
                "path": str(out_dir), "vocab_size": vocab,
                "train_corpus": str(corpus_dir), "train_seconds": round(el, 1),
                "heldout_compression": comp,
            }
            print(f"    bytes/token = {comp['bytes_per_token']}", flush=True)
            RESULTS.parent.mkdir(parents=True, exist_ok=True)
            RESULTS.write_text(json.dumps(out, indent=2, ensure_ascii=False))

    RESULTS.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\n{'tokenizer':16s}{'vocab':>8s}{'bytes/token':>14s}", flush=True)
    for k, v in out["tokenizers"].items():
        if v.get("failed"):
            print(f"{k:16s}{'':>8s}{'FAILED':>14s}", flush=True)
        else:
            print(f"{k:16s}{v['vocab_size']:>8}{v['heldout_compression']['bytes_per_token']:>14}", flush=True)
    print("PHASE02R COMPLETE", flush=True)


if __name__ == "__main__":
    main()
