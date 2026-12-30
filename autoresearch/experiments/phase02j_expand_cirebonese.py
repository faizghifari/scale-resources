"""Phase 02j: expand the real Cirebonese corpus from workspace sources.

THE PROBLEM
-----------
phase02g left 573 real Cirebonese training documents. That is not a corpus; it
cannot support a tokenizer, let alone a real-data control arm for Phase 05. The
cbn_hq_* family it came from was ~60% standard Indonesian, and removing that is
what shrank it.

SOURCES FOUND (in /home/haznitrama/Cirebonese/corpus/)
    textbook/   475 .txt  2,571 KB   464/475 Cirebonese-leaning
                "Blajar Basa lan Sastra Cerbon-Dermayu", school textbooks for
                SMP/MTs and SD, published by Dinas Pendidikan Jawa Barat
    stories/    307 .txt    272 KB   218/307 Cirebonese-leaning
                wayang narratives, folk tales, babad (Wiralodra, Purwa Crita
                Jagat Dermayu), Cirebon-language short stories
    others/     137 .txt    147 KB   132/137 Cirebonese-leaning
                school exam papers, drama scripts, assorted classroom material

  plus quiz CONTEXT passages -- reading-comprehension passages carried by the
  Cirebonese MCQA sets. The question, choices and answer are DISCARDED; only the
  passage is kept, so this contributes prose without leaking eval items. Contexts
  are deduplicated because many questions share one passage.

DELIBERATELY EXCLUDED
    id_crb/     1,321 .txt  1,244 KB  but only 46/1321 Cirebonese-leaning.
                These are INDONESIAN books ABOUT Cirebon (SEJARAH KEARIFAN LOKAL
                INDRAMAYU CIREBON, Susur Jejak Kereta Api CIREBON) together with
                guepedia.com publisher boilerplate. Being about Cirebon is not
                the same as being in Cirebonese, and including them would rebuild
                exactly the Indonesian contamination phase02g just removed.
    dict/       multi-column Sunda/Cirebon/Jawa/Indonesia dictionary tables --
                lexicon material, not prose. Useful elsewhere, not here.

PDF-EXTRACTION ARTIFACTS
These files are pdftotext output and carry layout debris: centred title blocks
padded with runs of spaces, page numbers on their own line, running headers
repeated per page, form-field markers, and the replacement character from failed
glyph decoding. That debris is stripped before chunking, because left in place it
would be learned as Cirebonese and would waste tokenizer merges.

CHUNKING
Textbook and story files are whole books, far too long to be single documents.
They are split on blank lines into paragraphs, then adjacent paragraphs are
merged up to a target of ~700 characters so that documents resemble the length
distribution of ordinary prose rather than one-line fragments.

FILTERING
Identical to phase02g/02i, so the expanded corpus is directly comparable to what
it replaces and no new threshold is invented here: English/German markers,
lexicon floor, length-conditioned repetition, Indonesian dominance, the GlotLID
language gate (accepting jav_latn as the Cirebonese proxy, per the standing
project convention that GlotLID has no Cirebonese class), and the Kaskus-slang
filter. Deduplication is exact, after whitespace normalisation, and runs across
ALL sources including the existing corpus -- the user flagged likely overlap
between the workspace sources and the cbn_hq_* family, and there is.

Writes: dataset/cpt/cbn_expanded_v4_{train,val}
        experiments/results/phase02j_cirebonese_expansion.json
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
from phase02i_strip_slang import SLANG, slang_frac

ROOT = Path("/home/haznitrama/scale-resources")
CBN_DIR = Path("/home/haznitrama/Cirebonese")
RESULTS = ROOT / "autoresearch/experiments/results/phase02j_cirebonese_expansion.json"

IND_LEX = set(idn_to_target("balinese")) | set(idn_to_target("cirebonese"))
CBN_LEX = set(target_lexicon("cirebonese"))

EN_MARKERS = set(
    "the and with for from this that ring rings silver gold gift gifts price preise "
    "teile und der die mit fur size shipping sale buy shop free new best top of in on "
    "at to a is are was were be been have has had will would can could should you your "
    "our their its it he she they we i not no yes all any more most other some such "
    "sterling jewelry jewellery necklace bracelet earrings pendant charm bead wedding "
    "engagement diamond gemstone crystal handmade custom bespoke unique kind cheap "
    "discount order online store product review click here home page contact about "
    "guepedia upload naskah income sign up publish book".split()
)

EN_MAX = 0.30
S_LEX_MIN = 0.15
REPEAT_MIN_WORDS = 20
REPEAT_MAX_SHARE = 0.25
IND_DOM_DELTA = 0.20
SLANG_MAX = 0.15
MIN_CHARS_VAL = 100
MIN_WORDS_TRAIN = 5
TARGET_CHUNK = 700
MAX_CHUNK = 1400
SEED = 42
N_VAL = 400

SOURCES = ["textbook", "stories", "others"]

TAG_RE = re.compile(r"<[a-zA-Z/][^>]{0,40}>")
SPACE_RE = re.compile(r"[ \t ]{2,}")
PAGENUM_RE = re.compile(r"^\s*\d{1,4}\s*$")
DOTLEADER_RE = re.compile(r"\.{4,}")
JUNK_RE = re.compile(r"[�\x00-\x08\x0b\x0c\x0e-\x1f]")


def clean_line(ln):
    ln = JUNK_RE.sub(" ", ln)
    ln = html.unescape(ln)
    ln = TAG_RE.sub(" ", ln)
    ln = DOTLEADER_RE.sub(" ", ln)
    ln = SPACE_RE.sub(" ", ln)
    return ln.strip()


def file_to_chunks(path):
    """Strip pdftotext debris, then merge paragraphs to ~TARGET_CHUNK chars."""
    try:
        raw = Path(path).read_text(errors="ignore")
    except Exception:
        return []
    lines = []
    for ln in raw.split("\n"):
        c = clean_line(ln)
        if not c or PAGENUM_RE.match(c):
            continue
        lines.append(c)

    # drop running headers: identical lines repeated many times across the book
    freq = Counter(lines)
    lines = [l for l in lines if not (freq[l] >= 4 and len(l) < 80)]

    paras, cur = [], []
    for l in lines:
        cur.append(l)
        if len(" ".join(cur)) >= TARGET_CHUNK:
            paras.append(" ".join(cur)[:MAX_CHUNK])
            cur = []
    if cur:
        paras.append(" ".join(cur))
    return [p for p in paras if len(p) >= 60]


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
    self_s = lex_score(text, CBN_LEX)
    if self_s < S_LEX_MIN:
        return "low_lexicon"
    if len(words) >= REPEAT_MIN_WORDS and cnt and cnt.most_common(1)[0][1] / n >= REPEAT_MAX_SHARE:
        return "repetitive_spam"
    if lex_score(text, IND_LEX) - self_s >= IND_DOM_DELTA:
        return "indonesian_dominant"
    if slang_frac(text) >= SLANG_MAX:
        return "slang"
    if lid_label and lid_label != "None" and lid_label != "jav_latn":
        return "lid_other_language"
    if for_val and len(text) < MIN_CHARS_VAL:
        return "too_short_for_val"
    if not for_val and len(words) < MIN_WORDS_TRAIN:
        return "too_short_for_train"
    return None


def collect_quiz_contexts():
    out, seen = [], set()
    files = (glob.glob(str(CBN_DIR / "quiz" / "*.json"))
             + glob.glob(str(ROOT / "dataset/quiz/*.json"))
             + glob.glob(str(ROOT / "dataset/quiz/*/*.json")))
    for f in files:
        try:
            d = json.loads(Path(f).read_text())
        except Exception:
            continue
        if not isinstance(d, list):
            continue
        for it in d:
            if not isinstance(it, dict):
                continue
            c = (it.get("context") or "").strip()
            # question/choices/answer are DISCARDED -- passage only
            if c and len(c) >= 60 and c not in seen:
                seen.add(c)
                out.append(c)
    return out


def main():
    t0 = time.time()
    report = {
        "exp": "phase02j_expand_cirebonese",
        "created": datetime.now(timezone.utc).isoformat(),
        "excluded_sources": {
            "corpus/id_crb": ("1,321 files but only 46 Cirebonese-leaning -- Indonesian "
                              "books ABOUT Cirebon plus guepedia.com publisher boilerplate."),
            "corpus/dict": "multi-column dictionary tables, not prose.",
        },
        "sources": {}, "filters": {}, "totals": {},
    }

    pool = []
    for src in SOURCES:
        files = glob.glob(str(CBN_DIR / "corpus" / src / "**" / "*.txt"), recursive=True)
        chunks = []
        for f in files:
            chunks.extend(file_to_chunks(f))
        report["sources"][src] = {"files": len(files), "chunks": len(chunks),
                                  "chars": sum(len(c) for c in chunks)}
        print(f"  {src:10s} {len(files):>5} files -> {len(chunks):>6,} chunks", flush=True)
        pool.extend(chunks)

    ctx = collect_quiz_contexts()
    report["sources"]["quiz_contexts"] = {"unique_passages": len(ctx),
                                          "chars": sum(len(c) for c in ctx),
                                          "note": "question/choices/answer discarded"}
    print(f"  {'quiz_ctx':10s} {len(ctx):>6,} unique passages", flush=True)
    pool.extend(ctx)

    existing = list(load_from_disk(str(ROOT / "dataset/cpt/cbn_clean_v3_train"))["text"])
    existing += list(load_from_disk(str(ROOT / "dataset/cpt/cbn_clean_v3_val"))["text"])
    report["sources"]["cbn_clean_v3"] = {"docs": len(existing)}
    print(f"  {'existing':10s} {len(existing):>6,} docs", flush=True)
    pool.extend(existing)

    # dedupe across ALL sources (workspace sources overlap the cbn_hq_* family)
    seen, uniq = set(), []
    for t in pool:
        k = " ".join(t.split())
        if k and k not in seen:
            seen.add(k)
            uniq.append(t)
    dup = len(pool) - len(uniq)
    print(f"  pooled {len(pool):,} -> {len(uniq):,} unique (removed {dup:,} duplicates)", flush=True)

    labels = []
    for i, t in enumerate(uniq):
        try:
            _, _, lab, _ = check_text(t, "cirebonese")
        except Exception:
            lab = None
        labels.append(str(lab) if lab is not None else "None")
        if (i + 1) % 10000 == 0:
            print(f"    lid {i+1:,}/{len(uniq):,}", flush=True)

    train_ok, val_ok, reasons = [], [], Counter()
    for t, lab in zip(uniq, labels):
        r = reject(t, False, lab)
        if r is None:
            train_ok.append(t)
        else:
            reasons[r] += 1
        if reject(t, True, lab) is None:
            val_ok.append(t)

    rng = random.Random(SEED)
    n_val = min(N_VAL, max(0, len(val_ok) // 3))
    val = rng.sample(val_ok, n_val) if n_val else []
    vset = set(val)
    train = [t for t in train_ok if t not in vset]
    assert not (set(train) & vset), "train/val overlap"

    Dataset.from_dict({"text": train}).save_to_disk(str(ROOT / "dataset/cpt/cbn_expanded_v4_train"))
    Dataset.from_dict({"text": val}).save_to_disk(str(ROOT / "dataset/cpt/cbn_expanded_v4_val"))

    report["filters"] = {"rejected_by_reason": dict(reasons),
                         "lid_distribution": dict(Counter(labels).most_common(6))}
    report["totals"] = {
        "pooled": len(pool), "unique": len(uniq), "duplicates_removed": dup,
        "train_docs": len(train), "val_docs": len(val),
        "train_chars": sum(len(t) for t in train),
        "train_median_words": int(statistics.median([len(tokenize(t)) for t in train])) if train else 0,
        "previous_train_docs": 573,
        "growth_factor": round(len(train) / 573, 1) if train else 0,
    }
    report["elapsed_s"] = round(time.time() - t0, 1)
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(report, indent=2, ensure_ascii=False))

    print(f"\n  train {len(train):,}  val {len(val):,}  "
          f"({report['totals']['growth_factor']}x the previous 573)", flush=True)
    print(f"  rejected: {dict(reasons.most_common())}", flush=True)
    print(f"  train chars: {report['totals']['train_chars']:,}", flush=True)
    print("PHASE02J COMPLETE", flush=True)


if __name__ == "__main__":
    main()
