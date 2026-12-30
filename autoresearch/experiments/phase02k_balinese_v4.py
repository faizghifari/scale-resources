"""Phase 02k: rebuild the real Balinese corpus per-source, and add HPLT v2.0.

WHY PER-SOURCE
--------------
phase02e/g/i treated dataset/bali_hq/ as one pool and filtered it uniformly.
Measuring the sources separately shows that was the wrong instrument:

    source          docs      median chars   ban_latn
    bali_wiki       20,611          527        94.9%
    bali_glot500     8,027          138        98.6%
    bali_indonmt     5,165          223        94.4%
    bali_nllb      244,545           65        50.5%   <- 87% of the pool

Essentially all of the English SEO spam, Betawi and Malay came from bali_nllb,
and because NLLB dominates the pool by volume, its noise set the tone for
filters that were then applied to everything. The curated sources are clean and
have far longer documents; they were being judged by NLLB's company.

The filters here are unchanged from phase02g/02i -- inventing new thresholds now
would make the result incomparable with everything already measured. What changes
is that keep rates are tracked PER SOURCE, so the difference is visible in the
output instead of hidden in an aggregate, and long documents are chunked rather
than accepted or rejected whole.

HPLT v2.0 (new external source)
    HPLT/HPLT2.0_cleaned, ban_Latn split, CC0: 10,700 documents, 77.2M
    characters (~17M tokens, roughly 4x the entire current real corpus).
    It is NOT clean despite the name. Measured: only 50.2% of documents label
    ban_latn, and 47.3% return no confident label at all -- among them

        "- Your shopping cart is empty! ---Replica Championship ring,Custom
         Championship Ring--The Best Christmas Gift for Sports Fans---"

    which is the SAME jewelry-SEO contamination already found three times in
    this project, admitted by the same homograph: "ring" is a high-frequency
    Balinese function word. HPLT's own language ID fell for it exactly as the
    local pipeline did.

CHUNKING LONG DOCUMENTS
    HPLT documents are whole web pages (median 2,969 chars) that mix Balinese
    prose with navigation, product listings and other languages. Judged whole
    they are ambiguous: LID says ban_latn for 50.2% of full documents but 78.9%
    of their first 1,000 characters. Splitting on blank lines and filtering each
    chunk keeps the Balinese parts of a mixed page and drops the rest, which
    both salvages real text and removes spam that whole-document filtering would
    have waved through.

VERSIONING
    v3 is left completely untouched. The Phase 02c scaling curve is running
    against ban_clean_v3_val right now, and changing it mid-flight would make
    those numbers uninterpretable. v4 is written to new paths, and every
    ban_clean_v3_val document is excluded from v4 train so the two remain
    compatible for any later comparison.

Writes: dataset/cpt/ban_clean_v4_{train,val}
        experiments/results/phase02k_balinese_v4.json
"""
import glob
import html
import json
import random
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
from lid_utils import check_text
from phase02i_strip_slang import slang_frac

ROOT = Path("/home/haznitrama/scale-resources")
RESULTS = ROOT / "autoresearch/experiments/results/phase02k_balinese_v4.json"
HPLT = ROOT / "dataset/hplt_ban/ban_Latn/train-00000-of-00001.parquet"

IND_LEX = set(idn_to_target("balinese")) | set(idn_to_target("cirebonese"))
BAN_LEX = set(target_lexicon("balinese"))

EN_MARKERS = set(
    "the and with for from this that ring rings silver gold gift gifts price preise "
    "teile und der die mit fur size shipping sale buy shop free new best top of in on "
    "at to a is are was were be been have has had will would can could should you your "
    "our their its it he she they we i not no yes all any more most other some such "
    "sterling jewelry jewellery necklace bracelet earrings pendant charm bead wedding "
    "engagement diamond gemstone crystal handmade custom bespoke unique kind cheap "
    "discount order online store product review click here home page contact about "
    "cart checkout search sort show replica championship fans sports".split()
)

EN_MAX = 0.30
S_LEX_MIN = 0.15
REPEAT_MIN_WORDS = 20
REPEAT_MAX_SHARE = 0.25
IND_DOM_DELTA = 0.20
SLANG_MAX = 0.15
MIN_CHARS_VAL = 100
MIN_WORDS_TRAIN = 5
CHUNK_OVER = 1400          # documents longer than this get split
TARGET_CHUNK = 700
SEED = 42
N_VAL = 6000

# curated sources: small, high ban_latn, long documents
CURATED = ["bali_wiki", "bali_glot500", "bali_indonmt", "bali_nusax",
           "bali_sib200", "bali_udhr", "bali_madlad"]
WEB = ["bali_nllb"]

TAG_RE = re.compile(r"<[a-zA-Z/][^>]{0,40}>")
SPACE_RE = re.compile(r"[ \t ]{2,}")
JUNK_RE = re.compile(r"[�\x00-\x08\x0b\x0c\x0e-\x1f]")


def normalise(t):
    t = t.replace("\\n", "\n").replace("\\t", " ").replace("\\r", " ")
    t = JUNK_RE.sub(" ", t)
    t = html.unescape(t)
    t = TAG_RE.sub(" ", t)
    t = SPACE_RE.sub(" ", t)
    return t.strip()


def chunk(t):
    """Split an over-long document into ~TARGET_CHUNK paragraphs."""
    if len(t) <= CHUNK_OVER:
        return [t]
    out, cur = [], []
    for ln in [x.strip() for x in t.split("\n") if x.strip()]:
        cur.append(ln)
        if len(" ".join(cur)) >= TARGET_CHUNK:
            out.append(" ".join(cur))
            cur = []
    if cur:
        out.append(" ".join(cur))
    return [c for c in out if len(c) >= 60]


def lex_score(text, lex):
    toks = [x for x in set(tokenize(text)) if len(x) >= 3]
    if not toks:
        return 0.0
    return sum(1 for x in toks if x in lex) / len(toks)


def reject(text, for_val, lid_label):
    words = [w.lower() for w in tokenize(text)]
    n = len(words) or 1
    cnt = Counter(words)
    if sum(1 for w in words if w in EN_MARKERS) / n >= EN_MAX:
        return "en_spam"
    self_s = lex_score(text, BAN_LEX)
    if self_s < S_LEX_MIN:
        return "low_lexicon"
    if len(words) >= REPEAT_MIN_WORDS and cnt and cnt.most_common(1)[0][1] / n >= REPEAT_MAX_SHARE:
        return "repetitive_spam"
    if lex_score(text, IND_LEX) - self_s >= IND_DOM_DELTA:
        return "indonesian_dominant"
    if slang_frac(text) >= SLANG_MAX:
        return "slang"
    if lid_label and lid_label != "None" and lid_label != "ban_latn":
        return "lid_other_language"
    if for_val and len(text) < MIN_CHARS_VAL:
        return "too_short_for_val"
    if not for_val and len(words) < MIN_WORDS_TRAIN:
        return "too_short_for_train"
    return None


def load_sources():
    """-> list of (source_name, text) after normalise+chunk, before filtering."""
    items = []
    for name in CURATED + WEB:
        p = ROOT / "dataset/bali_hq" / name
        if not p.exists():
            print(f"  {name}: missing", flush=True)
            continue
        d = load_from_disk(str(p))
        if hasattr(d, "keys") and not hasattr(d, "column_names"):
            d = d[list(d.keys())[0]]
        col = "text" if "text" in d.column_names else ("sentence" if "sentence" in d.column_names else d.column_names[0])
        n0 = 0
        for t in d[col]:
            for c in chunk(normalise(t)):
                items.append((name, c))
                n0 += 1
        print(f"  {name:16s} {len(d):>8,} docs -> {n0:>8,} chunks", flush=True)

    if HPLT.exists():
        import pyarrow.parquet as pq
        txt = pq.read_table(str(HPLT)).column("text").to_pylist()
        n0 = 0
        for t in txt:
            for c in chunk(normalise(t)):
                items.append(("hplt_v2", c))
                n0 += 1
        print(f"  {'hplt_v2':16s} {len(txt):>8,} docs -> {n0:>8,} chunks", flush=True)
    return items


def main():
    t0 = time.time()
    print("=== loading + chunking ===", flush=True)
    items = load_sources()

    # dedupe across every source, keeping first occurrence
    seen, uniq = set(), []
    for src, t in items:
        k = " ".join(t.split())
        if k and k not in seen:
            seen.add(k)
            uniq.append((src, t))
    print(f"  {len(items):,} chunks -> {len(uniq):,} unique "
          f"(removed {len(items)-len(uniq):,} duplicates)", flush=True)

    # protect the currently-running curve: never train on its val documents
    v3_val = set(load_from_disk(str(ROOT / "dataset/cpt/ban_clean_v3_val"))["text"])
    v3_val_norm = {" ".join(t.split()) for t in v3_val}

    print("=== LID ===", flush=True)
    labels = []
    for i, (_, t) in enumerate(uniq):
        try:
            _, _, lab, _ = check_text(t, "balinese")
        except Exception:
            lab = None
        labels.append(str(lab) if lab is not None else "None")
        if (i + 1) % 50000 == 0:
            print(f"    {i+1:,}/{len(uniq):,}", flush=True)

    per_src = {}
    train_ok, val_ok, reasons = [], [], Counter()
    for (src, t), lab in zip(uniq, labels):
        st = per_src.setdefault(src, {"seen": 0, "kept": 0, "rejected": Counter()})
        st["seen"] += 1
        r = reject(t, False, lab)
        if r is None:
            st["kept"] += 1
            if " ".join(t.split()) not in v3_val_norm:
                train_ok.append(t)
        else:
            st["rejected"][r] += 1
            reasons[r] += 1
        if reject(t, True, lab) is None and " ".join(t.split()) not in v3_val_norm:
            val_ok.append(t)

    rng = random.Random(SEED)
    n_val = min(N_VAL, max(0, len(val_ok) // 4))
    val = rng.sample(val_ok, n_val) if n_val else []
    vset = set(val)
    train = [t for t in train_ok if t not in vset]
    assert not (set(train) & vset), "train/val overlap"

    Dataset.from_dict({"text": train}).save_to_disk(str(ROOT / "dataset/cpt/ban_clean_v4_train"))
    Dataset.from_dict({"text": val}).save_to_disk(str(ROOT / "dataset/cpt/ban_clean_v4_val"))

    report = {
        "exp": "phase02k_balinese_v4",
        "created": datetime.now(timezone.utc).isoformat(),
        "supersedes": "phase02e/g/i (v3) for Balinese; v3 left intact for the in-flight curve",
        "new_source": {
            "hplt_v2": {
                "repo": "HPLT/HPLT2.0_cleaned", "split": "ban_Latn", "license": "CC0",
                "raw_docs": 10700, "raw_chars": 77_200_000,
                "caveat": ("Not clean despite the name: only 50.2% of documents label "
                           "ban_latn and 47.3% get no confident label, including the same "
                           "jewelry-SEO spam found three times already in this project "
                           "('Replica Championship ring'), admitted by the 'ring' homograph."),
            },
        },
        "filters": {"unchanged_from": "phase02g + phase02i",
                    "en_marker_frac_max": EN_MAX, "s_lexicon_min": S_LEX_MIN,
                    "indonesian_dominant_delta": IND_DOM_DELTA, "slang_max": SLANG_MAX,
                    "chunk_over_chars": CHUNK_OVER},
        "per_source": {k: {"chunks_seen": v["seen"], "kept": v["kept"],
                           "keep_rate": round(v["kept"] / max(1, v["seen"]), 4),
                           "top_rejects": dict(v["rejected"].most_common(3))}
                       for k, v in sorted(per_src.items())},
        "rejected_by_reason": dict(reasons),
        "lid_distribution": dict(Counter(labels).most_common(6)),
        "totals": {
            "chunks": len(items), "unique": len(uniq),
            "train_docs": len(train), "val_docs": len(val),
            "train_chars": sum(len(t) for t in train),
            "train_median_words": int(statistics.median([len(tokenize(t)) for t in train])) if train else 0,
            "previous_v3_train_docs": 91048,
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(report, indent=2, ensure_ascii=False))

    print(f"\n{'source':16s}{'chunks':>10s}{'kept':>10s}{'keep':>8s}", flush=True)
    for k, v in report["per_source"].items():
        print(f"{k:16s}{v['chunks_seen']:>10,}{v['kept']:>10,}{v['keep_rate']:>8.3f}", flush=True)
    print(f"\n  train {len(train):,}  val {len(val):,}  chars {report['totals']['train_chars']:,}", flush=True)
    print(f"  rejected: {dict(reasons.most_common(6))}", flush=True)
    print("PHASE02K COMPLETE", flush=True)


if __name__ == "__main__":
    main()
