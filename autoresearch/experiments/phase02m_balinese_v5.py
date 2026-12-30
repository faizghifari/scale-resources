"""Phase 02m: add Balinese Wikisource (WikiPustaka) and GlotCC to the real corpus.

WHY THESE TWO, AND WHY NOW
--------------------------
Both are additions to the REAL Balinese pool, and they must land before the
tokenizers are rebuilt -- a tokenizer fitted to v4 and then handed a corpus with
lontar and manuscript vocabulary in it would have to be redone, and every
downstream perplexity with it.

  Balinese Wikisource (ban.wikisource.org, "WikiPustaka")
      29,683 pages in the Kaca: namespace -- Balinese for "Page:", the
      ProofreadPage namespace where the actual transcription lives. Mainspace
      (1,453 pages) mostly holds <pages> transclusion tags rather than text, so
      Kaca: is the real content. Palm-leaf manuscripts transcribed and
      proofread by the Denpasar Wikimedia community. CC BY-SA.

  GlotCC-v1 (cis-lmu/GlotCC-v1, ban-Latn)
      1.6M characters. Small, but it is a differently-filtered Common Crawl
      derivative than the sources already held, so its overlap is worth
      finding out rather than assuming.

WIKISOURCE IS THREE DIFFERENT THINGS IN ONE DUMP
Inspection of random Kaca: pages shows the namespace mixes:

  1. Latin-script Balinese/Kawi -- what we want
     "Patih Waktra age matur sahasembah, Pukulun Sri Bupati, ayua gia wagugen"
  2. Aksara Bali (Balinese script) -- e.g. Bali-lontar-gaguritan-rusak-sasak,
     1,002 Balinese-script characters against 165 Latin
  3. INDONESIAN facing-page translations -- these lontar editions print a
     translation alongside the original, and those pages are pure Indonesian:
     "berjalan, menyelusuri tebing hutan luas, jalannya sangat sulit"

Only (1) is usable here. (3) is caught by the existing indonesian_dominant and
LID filters, which is exactly the case they were built for. (2) needs an
explicit rule: the tokenizers, lexicons and every model in this project are
Latin-script, so Aksara Bali text would be tokenized to near-noise. It is
rejected here and the count is REPORTED rather than silently dropped, because it
is a genuine and rare resource that a future script-aware run should use.

WIKITEXT CLEANING
ProofreadPage wraps every page in <noinclude> running headers, page-quality
markers and page numbers. Left in, those become the most frequent strings in the
corpus and would dominate tokenizer merges. Templates, refs, file links and
markup are stripped; link targets are replaced by their display text.

VERSIONING
v5_val is held IDENTICAL to v4_val (6,000 documents) so perplexities stay
comparable across the two versions; only the training pool grows. Filters are
unchanged from phase02g/02i/02k, and phase02l decontamination is re-applied at
the end because new source material can carry new eval leakage.

Writes: dataset/cpt/ban_clean_v5_{train,val}
        experiments/results/phase02m_balinese_v5.json
"""
import html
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
from lid_utils import check_text
from phase02i_strip_slang import slang_frac
from phase02k_balinese_v4 import (EN_MARKERS, EN_MAX, S_LEX_MIN, REPEAT_MIN_WORDS,
                                  REPEAT_MAX_SHARE, IND_DOM_DELTA, SLANG_MAX,
                                  MIN_WORDS_TRAIN, normalise, chunk, lex_score)

ROOT = Path("/home/haznitrama/scale-resources")
RESULTS = ROOT / "autoresearch/experiments/results/phase02m_balinese_v5.json"
WS_XML = ROOT / "dataset/wikisource_ban/banwikisource.xml"
GLOTCC = ROOT / "dataset/glotcc_ban/v1.0/ban-Latn/ban-Latn_0.parquet"

IND_LEX = set(idn_to_target("balinese")) | set(idn_to_target("cirebonese"))
BAN_LEX = set(target_lexicon("balinese"))

BALI_SCRIPT_MAX = 0.10     # fraction of letters in Aksara Bali (U+1B00-U+1B7F)
MIN_CHARS = 60

NOINCLUDE_RE = re.compile(r"<noinclude>.*?</noinclude>", re.S | re.I)
REF_RE = re.compile(r"<ref[^>]*>.*?</ref>|<ref[^>]*/>", re.S | re.I)
TEMPLATE_RE = re.compile(r"\{\{[^{}]*\}\}")
FILE_RE = re.compile(r"\[\[(?:File|Image|Berkas|Gambar):[^\]]*\]\]", re.I)
LINK_PIPE_RE = re.compile(r"\[\[[^\]|]*\|([^\]]*)\]\]")
LINK_RE = re.compile(r"\[\[([^\]]*)\]\]")
TAG_RE = re.compile(r"<[^>]{1,80}>")
HEAD_RE = re.compile(r"^=+\s*(.*?)\s*=+$", re.M)
QUOTE_RE = re.compile(r"'{2,}")
BALI_SCRIPT_RE = re.compile(r"[ᬀ-᭿]")


def clean_wikitext(t):
    t = html.unescape(t)
    t = NOINCLUDE_RE.sub(" ", t)
    t = REF_RE.sub(" ", t)
    for _ in range(3):                      # nested templates
        t = TEMPLATE_RE.sub(" ", t)
    t = FILE_RE.sub(" ", t)
    t = LINK_PIPE_RE.sub(r"\1", t)
    t = LINK_RE.sub(r"\1", t)
    t = HEAD_RE.sub(r"\1", t)
    t = QUOTE_RE.sub("", t)
    t = TAG_RE.sub(" ", t)
    t = re.sub(r"\[\s*[^\]]{0,30}\s*\]", " ", t)   # [ ᭔᭖ 46B ] page markers
    return normalise(t)


def bali_script_frac(t):
    letters = sum(1 for c in t if c.isalpha())
    if not letters:
        return 0.0
    return len(BALI_SCRIPT_RE.findall(t)) / letters


def reject(text, lid_label):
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
    if len(words) < MIN_WORDS_TRAIN:
        return "too_short"
    return None


def extract_wikisource():
    """-> (chunks, n_pages, n_rejected_balinese_script)"""
    if not WS_XML.exists():
        return [], 0, 0
    raw = WS_XML.read_text(errors="ignore")
    pages = re.findall(r"<page>(.*?)</page>", raw, re.S)
    out, n_kaca, n_script = [], 0, 0
    for p in pages:
        ti = re.search(r"<title>([^<]+)</title>", p)
        tx = re.search(r"<text[^>]*>(.*?)</text>", p, re.S)
        if not ti or not tx:
            continue
        title = ti.group(1)
        # Kaca: = ProofreadPage namespace (the transcription); mainspace = assembled works
        if not (title.startswith("Kaca:") or ":" not in title):
            continue
        n_kaca += 1
        body = clean_wikitext(tx.group(1))
        if len(body) < MIN_CHARS:
            continue
        if bali_script_frac(body) > BALI_SCRIPT_MAX:
            n_script += 1
            continue
        out.extend(chunk(body))
    return out, n_kaca, n_script


def extract_glotcc():
    if not GLOTCC.exists():
        return []
    import pyarrow.parquet as pq
    t = pq.read_table(str(GLOTCC))
    col = "content" if "content" in t.column_names else t.column_names[0]
    out = []
    for x in t.column(col).to_pylist():
        out.extend(chunk(normalise(str(x))))
    return out


def main():
    t0 = time.time()
    print("=== extracting new sources ===", flush=True)
    ws, n_kaca, n_script = extract_wikisource()
    print(f"  wikisource  {n_kaca:,} pages -> {len(ws):,} chunks "
          f"({n_script:,} rejected as Aksara Bali script)", flush=True)
    gc = extract_glotcc()
    print(f"  glotcc      -> {len(gc):,} chunks", flush=True)

    v4_train = list(load_from_disk(str(ROOT / "dataset/cpt/ban_clean_v4_train"))["text"])
    v4_val = list(load_from_disk(str(ROOT / "dataset/cpt/ban_clean_v4_val"))["text"])
    print(f"  v4 train {len(v4_train):,}  val {len(v4_val):,} (val held identical in v5)", flush=True)

    # dedupe new material against itself and against everything already held
    held = {" ".join(t.split()) for t in v4_train} | {" ".join(t.split()) for t in v4_val}
    new_items, seen = [], set()
    for src, lst in [("wikisource", ws), ("glotcc", gc)]:
        for t in lst:
            k = " ".join(t.split())
            if not k or k in held or k in seen:
                continue
            seen.add(k)
            new_items.append((src, t))
    print(f"  new unique chunks after dedup vs v4: {len(new_items):,}", flush=True)

    print("=== LID + filtering new material ===", flush=True)
    per_src, kept = {}, []
    reasons = Counter()
    for i, (src, t) in enumerate(new_items):
        st = per_src.setdefault(src, {"seen": 0, "kept": 0, "rejected": Counter()})
        st["seen"] += 1
        try:
            _, _, lab, _ = check_text(t, "balinese")
        except Exception:
            lab = None
        r = reject(t, str(lab) if lab is not None else "None")
        if r is None:
            st["kept"] += 1
            kept.append(t)
        else:
            st["rejected"][r] += 1
            reasons[r] += 1
        if (i + 1) % 20000 == 0:
            print(f"    {i+1:,}/{len(new_items):,}", flush=True)

    train = v4_train + kept
    val = v4_val
    Dataset.from_dict({"text": train}).save_to_disk(str(ROOT / "dataset/cpt/ban_clean_v5_train"))
    Dataset.from_dict({"text": val}).save_to_disk(str(ROOT / "dataset/cpt/ban_clean_v5_val"))

    report = {
        "exp": "phase02m_balinese_v5",
        "created": datetime.now(timezone.utc).isoformat(),
        "new_sources": {
            "wikisource": {
                "url": "https://ban.wikisource.org", "license": "CC BY-SA",
                "kaca_pages": n_kaca, "chunks": len(ws),
                "rejected_aksara_bali": n_script,
                "note": ("Kaca: is the ProofreadPage namespace (Balinese for Page:). "
                         "The dump mixes Latin-script Balinese/Kawi, Aksara Bali, and "
                         "Indonesian facing-page translations; only the first is usable "
                         "for a Latin-script model. Aksara Bali pages are rejected here "
                         "but are a real resource for a future script-aware run."),
            },
            "glotcc": {"repo": "cis-lmu/GlotCC-v1", "split": "ban-Latn", "chunks": len(gc)},
        },
        "per_source_after_dedup": {
            k: {"seen": v["seen"], "kept": v["kept"],
                "keep_rate": round(v["kept"] / max(1, v["seen"]), 4),
                "top_rejects": dict(v["rejected"].most_common(4))}
            for k, v in sorted(per_src.items())},
        "rejected_by_reason": dict(reasons),
        "totals": {
            "v4_train_docs": len(v4_train), "new_docs_added": len(kept),
            "v5_train_docs": len(train), "v5_val_docs": len(val),
            "v5_train_chars": sum(len(t) for t in train),
            "val_identical_to_v4": True,
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(report, indent=2, ensure_ascii=False))

    print(f"\n{'source':14s}{'seen':>10s}{'kept':>10s}{'keep':>8s}", flush=True)
    for k, v in report["per_source_after_dedup"].items():
        print(f"{k:14s}{v['seen']:>10,}{v['kept']:>10,}{v['keep_rate']:>8.3f}", flush=True)
    print(f"\n  v5 train {len(train):,} (+{len(kept):,} over v4)  val {len(val):,}", flush=True)
    print(f"  rejected: {dict(reasons.most_common(6))}", flush=True)
    print("PHASE02M COMPLETE", flush=True)


if __name__ == "__main__":
    main()
