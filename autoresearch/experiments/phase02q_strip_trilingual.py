"""Phase 02q: extract the Balinese out of interleaved trilingual documents.

WHAT WAS FOUND
--------------
Building the harder minimal-pair set surfaced that 28% of generated pairs
contained the literal string "In English: In Indonesian: In Balinese:".
Measuring the corpus behind it:

    ban_clean_v5_train   30,296 / 157,758 docs  (19.2%)   21.7M chars
    ban_clean_v5_val      1,638 /   6,000 docs  (27.3%)    1.2M chars

The source is the BASAbali Virtual Library, whose entries interleave three
languages under labels:

    "In English: In Indonesian: Walaupun demikian prilaku kakaknya I Grantang
     masih menerima dengan baik. In Balinese: Yan kola tusing maan metanding
     ngajak I Benaru jengah kola, Adi. ... In English: In Indonesian: Aku akan
     mengantar beliau ke istan"

This is two problems, not one.

  1. The labels themselves are high-frequency English boilerplate repeated tens
     of thousands of times. They consume tokenizer merges and are trivially
     predictable, so a model can score well on them without knowing Balinese.

  2. Worse: the documents carry real INDONESIAN text ("Walaupun demikian
     prilaku kakaknya...", "Aku akan mengantar beliau ke istana"). It survived
     the Indonesian-dominance filter because that filter scores whole documents,
     and the Balinese portions of these entries balance the Indonesian ones out.
     Document-level filtering cannot see interleaving.

WHY THIS HAD TO BE FIXED BEFORE THE CURVE, NOT AFTER
The headline experiment compares real-only, synthetic-only and mixed training
against a real held-out set. The real corpus contains this boilerplate at 19%
and the real val set at 27%; the synthetic corpus contains none of it. So a
real-trained model could score partly by memorising label sequences that the
synthetic-trained model has never seen -- inflating precisely the real-vs-
synthetic gap the result rests on. That is a confound in the primary comparison,
not a cosmetic issue, so the curve was stopped one point in and restarted here.

METHOD
Documents WITHOUT any label pass through untouched. Documents WITH labels are
segmented on the label markers and only the spans introduced by "In Balinese:"
are kept; English and Indonesian spans and all labels are discarded. Segments
are then re-filtered individually with the existing gauntlet, so an extracted
span that is too short, or that turns out to be Indonesian anyway, is dropped.
Nothing is deleted wholesale -- the Balinese in these entries is genuine and
worth keeping; only its wrapper and its neighbours in other languages go.

Writes: dataset/cpt/ban_clean_v6_{train,val}
        experiments/results/phase02q_trilingual_strip.json
"""
import json
import re
import statistics
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from datasets import load_from_disk, Dataset

sys.path.insert(0, "/home/haznitrama/scale-resources/autoresearch/exp")
sys.path.insert(0, "/home/haznitrama/scale-resources/autoresearch/experiments")
from lexicon_utils import tokenize, target_lexicon, idn_to_target
from phase02i_strip_slang import slang_frac

ROOT = Path("/home/haznitrama/scale-resources")
RESULTS = ROOT / "autoresearch/experiments/results/phase02q_trilingual_strip.json"

IND_LEX = set(idn_to_target("balinese")) | set(idn_to_target("cirebonese"))
BAN_LEX = set(target_lexicon("balinese"))

LABEL_RE = re.compile(r"\bIn\s+(English|Indonesian|Balinese)\s*:", re.I)
VLIB_RE = re.compile(r"[⚙*]?\s*Usage examples pulled from the Virtual Library", re.I)
SPACE_RE = re.compile(r"\s{2,}")

MIN_SEG_CHARS = 60
S_LEX_MIN = 0.15
IND_DOM_DELTA = 0.20
SLANG_MAX = 0.15
MIN_CHARS_VAL = 100
MIN_WORDS_TRAIN = 5


def lex_score(text, lex):
    toks = [x for x in set(tokenize(text)) if len(x) >= 3]
    if not toks:
        return 0.0
    return sum(1 for x in toks if x in lex) / len(toks)


def extract_balinese(text):
    """Documents without labels pass through. Labelled ones keep only the
    spans introduced by 'In Balinese:'."""
    text = VLIB_RE.sub(" ", text)
    if not LABEL_RE.search(text):
        return [text.strip()], False

    segs, out = [], []
    last_end, last_lang = 0, None
    for m in LABEL_RE.finditer(text):
        if last_lang is not None:
            segs.append((last_lang, text[last_end:m.start()]))
        last_lang = m.group(1).lower()
        last_end = m.end()
    if last_lang is not None:
        segs.append((last_lang, text[last_end:]))

    for lang, body in segs:
        if lang != "balinese":
            continue
        body = SPACE_RE.sub(" ", body).strip()
        if len(body) >= MIN_SEG_CHARS:
            out.append(body)
    return out, True


def keep(text, for_val):
    words = [w.lower() for w in tokenize(text)]
    if not words:
        return False
    self_s = lex_score(text, BAN_LEX)
    if self_s < S_LEX_MIN:
        return False
    if lex_score(text, IND_LEX) - self_s >= IND_DOM_DELTA:
        return False
    if slang_frac(text) >= SLANG_MAX:
        return False
    if for_val:
        return len(text) >= MIN_CHARS_VAL
    return len(words) >= MIN_WORDS_TRAIN


def process(src_rel, out_rel, for_val, report):
    texts = list(load_from_disk(str(ROOT / src_rel))["text"])
    n_labelled = 0
    kept, seen = [], set()
    dropped = Counter()
    for t in texts:
        segs, was_labelled = extract_balinese(t)
        if was_labelled:
            n_labelled += 1
        for s in segs:
            if not s:
                continue
            k = " ".join(s.split())
            if k in seen:
                dropped["duplicate"] += 1
                continue
            if not keep(s, for_val):
                dropped["failed_filter"] += 1
                continue
            seen.add(k)
            kept.append(s)

    Dataset.from_dict({"text": kept}).save_to_disk(str(ROOT / out_rel))
    report[out_rel] = {
        "source": src_rel, "docs_in": len(texts),
        "docs_with_labels": n_labelled,
        "labelled_rate": round(n_labelled / max(1, len(texts)), 4),
        "docs_out": len(kept), "dropped": dict(dropped),
        "chars_in": sum(len(t) for t in texts),
        "chars_out": sum(len(t) for t in kept),
        "median_chars_out": int(statistics.median([len(t) for t in kept])) if kept else 0,
    }
    print(f"  {src_rel:32s} {len(texts):>8,} docs ({n_labelled:,} labelled) "
          f"-> {len(kept):>8,}  chars {sum(len(t) for t in texts)/1e6:.1f}M "
          f"-> {sum(len(t) for t in kept)/1e6:.1f}M", flush=True)
    return kept


def main():
    t0 = time.time()
    report = {
        "exp": "phase02q_strip_trilingual",
        "created": datetime.now(timezone.utc).isoformat(),
        "problem": ("BASAbali Virtual Library entries interleave English, Indonesian "
                    "and Balinese under 'In X:' labels. 19.2% of ban_clean_v5_train and "
                    "27.3% of its val set. Document-level Indonesian-dominance filtering "
                    "cannot see interleaving, so real Indonesian text survived inside "
                    "these documents."),
        "why_before_the_curve": ("The real corpus carries this at 19% and the real val "
                                 "set at 27%; the synthetic corpus carries none. A "
                                 "real-trained model could score partly by memorising "
                                 "label sequences the synthetic-trained model never saw, "
                                 "inflating the exact real-vs-synthetic gap the headline "
                                 "result depends on."),
        "method": ("Unlabelled documents pass through untouched. Labelled ones are "
                   "segmented on the markers; only 'In Balinese:' spans are kept, then "
                   "re-filtered individually (lexicon floor, Indonesian dominance, slang, "
                   "length). The Balinese content is genuine and retained; only the "
                   "wrapper and the other-language spans are removed."),
        "splits": {},
    }
    print("=== stripping trilingual wrappers ===", flush=True)
    process("dataset/cpt/ban_clean_v5_train", "dataset/cpt/ban_clean_v6_train", False, report["splits"])
    process("dataset/cpt/ban_clean_v5_val", "dataset/cpt/ban_clean_v6_val", True, report["splits"])

    # confirm the marker is actually gone
    leftover = {}
    for rel in ["dataset/cpt/ban_clean_v6_train", "dataset/cpt/ban_clean_v6_val"]:
        t = list(load_from_disk(str(ROOT / rel))["text"])
        n = sum(1 for x in t if LABEL_RE.search(x))
        leftover[rel] = {"docs": len(t), "still_labelled": n,
                         "rate": round(n / max(1, len(t)), 5)}
        print(f"  verify {rel:34s} residual labelled docs: {n}", flush=True)
    report["verification"] = leftover

    report["elapsed_s"] = round(time.time() - t0, 1)
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("PHASE02Q COMPLETE", flush=True)


if __name__ == "__main__":
    main()
