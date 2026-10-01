#!/usr/bin/env python
"""S2.27 -- frozen tokenizers for the expansion languages (min, ace, bug).

Same recipe as the ban/cbn v6 tokenizers (autoresearch/experiments/phase02r_tokenizers_v6.py),
so numbers are comparable across languages: byte-level BPE via train_tokenizer.py (gpt2
template), seed 42, vocab 8k / 16k / 32k, real human-written text only, no synthetic of any
kind. mak is out of scope (D13).

Training corpora (v8; v7 was trained on min_real_v5 / ace_real_v6 / bug_real_v5 and its longest
vocabulary entries exposed the junk S2.28 then removed):
    min  dataset/cpt/min_real_v6_train   (S2.28: bot stubs, Indonesian, foreign junk removed)
    ace  dataset/cpt/ace_real_v7_train   (Indonesian dropped in v6; S2.28 foreign junk removed)
    bug  dataset/cpt/bug_real_v6_train   (S2.28 foreign junk removed; code-mixing kept, D14)

Every tokenizer is measured on three things, because compression on its own val split alone
cannot tell a tokenizer that learned the language from one that learned its corpus:
    val      held-out split of the training corpus              bytes/token
    gold     the eval floor (FLORES+/NusaX), never trained on   bytes/token, tokens/word
    ind      Indonesian reference text                           bytes/token
The ind/gold ratio shows how much of the vocabulary went to the neighbour: a tokenizer that
compresses Indonesian as well as its own language spent its merges on shared material.

    python -m scaleres.training.build_expansion_tokenizers
Writes models/tokenizers_v8/{lang}_{8,16,32}k/ and
       autoresearch/experiments/results/S2_27_expansion_tokenizers_v8.json
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT_ROOT = ROOT / "models" / "tokenizers_v8"
RESULTS = ROOT / "autoresearch/experiments/results/S2_27_expansion_tokenizers_v8.json"

CORPORA = {
    "min": ("dataset/cpt/min_real_v6_train", "dataset/cpt/min_real_v6_val", "dataset/eval/min/ood_clean"),
    "ace": ("dataset/cpt/ace_real_v7_train", "dataset/cpt/ace_real_v7_val", "dataset/eval/ace/ood_clean"),
    "bug": ("dataset/cpt/bug_real_v6_train", "dataset/cpt/bug_real_v6_val", "dataset/eval/bug/ood_clean"),
}
IND = "dataset/cpt/id_valid_hq_5000"
VOCABS = [8000, 16000, 32000]
SEED = 42
N_EVAL = 2000
WORD = re.compile(r"\w+")


def texts(path: str, n: int = N_EVAL) -> list:
    from datasets import load_from_disk
    d = load_from_disk(str(ROOT / path))
    col = "text" if "text" in d.column_names else d.column_names[0]
    return [t for t in d[col][:n] if t and t.strip()]


def measure(tok, docs: list) -> dict:
    nb = sum(len(t.encode()) for t in docs)
    nt = sum(len(tok(t, add_special_tokens=False)["input_ids"]) for t in docs)
    nw = sum(len(WORD.findall(t)) for t in docs)
    return {"docs": len(docs), "bytes_per_token": round(nb / max(nt, 1), 4),
            "tokens_per_word": round(nt / max(nw, 1), 4)}


def train_one(corpus: str, out_dir: Path, vocab: int) -> tuple[bool, float]:
    if (out_dir / "tokenizer.json").exists():
        print(f"  {out_dir.name}: exists, skipping", flush=True)
        return True, 0.0
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    r = subprocess.run([sys.executable, "-m", "scaleres.training.train_tokenizer",
                        "--train_dirs", str(ROOT / corpus), "--output_dir", str(out_dir),
                        "--vocab_size", str(vocab), "--seed", str(SEED)],
                       cwd=str(ROOT), capture_output=True, text=True)
    el = time.time() - t0
    if r.returncode != 0:
        print(f"  {out_dir.name}: FAILED\n{r.stderr[-1500:]}", flush=True)
        shutil.rmtree(out_dir, ignore_errors=True)
        return False, el
    print(f"  {out_dir.name}: trained in {el:.0f}s", flush=True)
    return True, el


def main():
    from transformers import AutoTokenizer
    out = {"exp": "S2.27_expansion_tokenizers", "created": datetime.now(timezone.utc).isoformat(),
           "policy": "real human-written text only, post-screen corpora; same recipe as tokenizers_v6",
           "tokenizers": {}}
    ind = texts(IND)
    for lang, (train, val, gold) in CORPORA.items():
        print(f"=== {lang} ({train})", flush=True)
        val_docs, gold_docs = texts(val), texts(gold)
        for vocab in VOCABS:
            name = f"{lang}_{vocab // 1000}k"
            d = OUT_ROOT / name
            ok, el = train_one(train, d, vocab)
            if not ok:
                out["tokenizers"][name] = {"failed": True}
                continue
            tok = AutoTokenizer.from_pretrained(str(d))
            m = {"val": measure(tok, val_docs), "gold": measure(tok, gold_docs), "ind": measure(tok, ind)}
            m["ind_over_gold_bpt"] = round(m["ind"]["bytes_per_token"] / m["gold"]["bytes_per_token"], 3)
            out["tokenizers"][name] = {"path": str(d.relative_to(ROOT)), "vocab_size": vocab,
                                       "train_corpus": train, "train_seconds": round(el, 1),
                                       "gold_source": gold, **m}
            print(f"    bytes/token val {m['val']['bytes_per_token']}  gold {m['gold']['bytes_per_token']}"
                  f"  ind {m['ind']['bytes_per_token']}  | gold tokens/word {m['gold']['tokens_per_word']}",
                  flush=True)
            RESULTS.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    RESULTS.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"wrote {RESULTS}\nS2.27 COMPLETE", flush=True)


if __name__ == "__main__":
    main()
