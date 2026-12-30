"""Phase 02d: audit EVERY real corpus for contamination, before anything is built on them.

WHY
---
The Balinese validation set turned out to be 23% English/German e-commerce
keyword spam, because "ring" is a high-frequency Balinese function word (at/in)
and character-n-gram LID scores a jewelry-SEO page repeating it as confident
Balinese. That defect was found by reading the data, not by any metric that was
being tracked.

If one corpus in this pipeline is contaminated that way, the assumption that the
others are clean is unearned. Everything built on top of them inherits the
defect silently: the frozen tokenizers were trained on bali_hq_no_val and
cbn_hq_no_val, the real-data control arm trains on them, and the Javanese mix
used for the Cirebonese tokenizer was never inspected at all.

So: audit every real corpus, including the ones already used, and including
Cirebonese and Javanese which have had no spam check of any kind.

DIAGNOSIS ONLY -- writes no filtered data and picks no thresholds. Thresholds
get chosen after the distributions are on the table. This ordering is not
pedantry: Arm A pool filtering went wrong three times in this project precisely
because cutoffs were set before anyone looked, and the copy_rate filter that
almost destroyed 63% of the Arm C corpus was rejected only because phase00b
measured the distribution against gold first.

SIGNALS (per document)
  en_marker_frac   English/German function words + the jewelry-SEO vocabulary
                   that drives the known contamination
  s_lexicon_self   coverage against the corpus's OWN target lexicon
  s_lexicon_ind    coverage against the Indonesian lexicon -- a Balinese corpus
                   full of documents that score high here and low on self is a
                   corpus of Indonesian text wearing a Balinese label
  lid              glotlid label + probability
  ascii_word_frac  fraction of tokens that are pure ASCII letters
  digit_frac       numeric/table/catalogue junk
  nonlatin_frac    script contamination
  ttr              type-token ratio; low = repetitive/degenerate
  top_token_share  share of the single most frequent token; the "ring ring ring"
                   signature specifically
  url              contains a URL or email
  n_chars, n_words

Writes: experiments/results/phase02d_real_corpus_audit.json
        experiments/figures/phase02d_worst_examples.txt
"""
import json
import random
import re
import statistics
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from datasets import load_from_disk

sys.path.insert(0, "/home/haznitrama/scale-resources/autoresearch/exp")
from lexicon_utils import s_lexicon_score, tokenize, idn_to_target, target_lexicon
from lid_utils import check_text

# lexicon_utils has no Indonesian lexicon (it only exposes ban/cbn target sides),
# but the id->target dictionaries are keyed BY Indonesian, so their union is one.
_IND_LEX = set(idn_to_target("balinese")) | set(idn_to_target("cirebonese"))


def _lex_for(lang):
    return _IND_LEX if lang == "indonesian" else set(target_lexicon(lang))


def lex_score(text, lex):
    toks = [t for t in set(tokenize(text)) if len(t) >= 3]
    if not toks:
        return 0.0
    return sum(1 for t in toks if t in lex) / len(toks)

ROOT = Path("/home/haznitrama/scale-resources")
RESULTS = ROOT / "autoresearch/experiments/results/phase02d_real_corpus_audit.json"
EXAMPLES = ROOT / "autoresearch/experiments/figures/phase02d_worst_examples.txt"

N_SAMPLE = 25000
SEED = 42

# (path, lang-for-lexicon-and-LID, note)
CORPORA = [
    ("dataset/cpt/bali_hq_no_val", "balinese", "tokenizer ban_* trained on this; real-data control arm"),
    ("dataset/cpt/bali_hq_200k", "balinese", "stage-3 training pool"),
    ("dataset/cpt/bali_valid_hq_5000", "balinese", "KNOWN BAD -- 23% SEO spam; included as calibration"),
    ("dataset/cpt/bali_real_clean_val", "balinese", "phase02b replacement val -- verify it is actually clean"),
    ("dataset/cpt/bali_real_clean_train", "balinese", "phase02b replacement train"),
    ("dataset/cpt/bali_cpt_705k", "balinese", "large unfiltered-ish pool"),
    ("dataset/cpt/cbn_hq_no_val", "cirebonese", "tokenizer cbn_only_* trained on this; NEVER spam-checked"),
    ("dataset/cpt/cbn_hq_2k", "cirebonese", "training pool; NEVER spam-checked"),
    ("dataset/cpt/cbn_valid_hq_1000", "cirebonese", "val set; NEVER spam-checked"),
    ("dataset/cpt/cbn_valid_hq_500", "cirebonese", "val set; NEVER spam-checked"),
    ("dataset/cpt/cbn_cpt_705k", "cirebonese", "large pool"),
    ("dataset/cpt/jav_cpt", "cirebonese", "Javanese mix for cbn_jav_* tokenizer; NEVER inspected"),
    ("dataset/cpt/id_valid_hq_5000", "indonesian", "Indonesian reference val"),
]

EN_MARKERS = set(
    "the and with for from this that ring rings silver gold gift gifts price preise "
    "teile und der die mit fur size shipping sale buy shop free new best top of in on "
    "at to a is are was were be been have has had will would can could should you your "
    "our their its it he she they we i not no yes all any more most other some such "
    "sterling jewelry jewellery necklace bracelet earrings pendant charm bead wedding "
    "engagement diamond gemstone crystal handmade custom bespoke unique kind cheap "
    "discount order online store product review click here home page contact about".split()
)
URL_RE = re.compile(r"https?://|www\.|@[\w.]+\.\w+")
LATIN_RE = re.compile(r"[a-zA-ZÀ-ɏ]")


def pct(xs, q):
    if len(xs) < 100:
        return round(sorted(xs)[int(q / 100 * (len(xs) - 1))], 4)
    return round(statistics.quantiles(xs, n=100)[q - 1], 4)


def describe(xs):
    return {"mean": round(statistics.mean(xs), 4), "p05": pct(xs, 5), "p25": pct(xs, 25),
            "median": round(statistics.median(xs), 4), "p75": pct(xs, 75), "p95": pct(xs, 95)}


def signals(text, lang, self_lex):
    words = tokenize(text)
    lw = [w.lower() for w in words]
    n = len(lw) or 1
    cnt = Counter(lw)
    chars = text or " "
    nonlatin = sum(1 for c in chars if c.isalpha() and not LATIN_RE.match(c))
    alpha = sum(1 for c in chars if c.isalpha()) or 1
    return {
        "en_marker_frac": sum(1 for w in lw if w in EN_MARKERS) / n,
        "s_lexicon_self": lex_score(text, self_lex),
        "s_lexicon_ind": lex_score(text, _IND_LEX),
        "ascii_word_frac": sum(1 for w in words if w.isascii() and w.isalpha()) / n,
        "digit_frac": sum(1 for c in chars if c.isdigit()) / len(chars),
        "nonlatin_frac": nonlatin / alpha,
        "ttr": len(cnt) / n,
        "top_token_share": (cnt.most_common(1)[0][1] / n) if cnt else 0.0,
        "url": 1.0 if URL_RE.search(text) else 0.0,
        "n_chars": float(len(text)),
        "n_words": float(len(words)),
    }


def main():
    t0 = time.time()
    out = {
        "exp": "phase02d_real_corpus_audit",
        "created": datetime.now(timezone.utc).isoformat(),
        "note": ("DIAGNOSIS ONLY. No data filtered, no thresholds chosen. Triggered by "
                 "the discovery that bali_valid_hq_5000 is 23% English/German SEO spam "
                 "('ring' is a Balinese function word, so jewelry pages pass LID)."),
        "n_sample_max": N_SAMPLE,
        "corpora": {},
    }
    ex_lines = []

    for path, lang, note in CORPORA:
        p = ROOT / path
        if not p.exists():
            print(f"SKIP (missing) {path}", flush=True)
            continue
        print(f"=== {path} [{lang}] ===", flush=True)
        t1 = time.time()
        ds = load_from_disk(str(p))
        if hasattr(ds, "keys") and not hasattr(ds, "column_names"):
            ds = ds[list(ds.keys())[0]]
        col = "text" if "text" in ds.column_names else ds.column_names[0]
        n_total = len(ds)
        idx = (sorted(random.Random(SEED).sample(range(n_total), N_SAMPLE))
               if n_total > N_SAMPLE else list(range(n_total)))
        texts = list(ds.select(idx)[col])

        self_lex = _lex_for(lang)
        rows = [signals(t, lang, self_lex) for t in texts]
        lid_labels, lid_probs = Counter(), []
        for t in texts:
            try:
                ok, reason, label, prob = check_text(t, lang if lang != "indonesian" else "balinese")
            except Exception as e:  # LID unavailable for this lang; labels still useful
                label, prob = f"ERR:{type(e).__name__}", 0.0
            lid_labels[str(label)] += 1
            lid_probs.append(float(prob))

        keys = list(rows[0].keys())
        dist = {k: describe([r[k] for r in rows]) for k in keys}
        dist["lid_prob"] = describe(lid_probs)

        n = len(rows)
        dup = n - len({t.strip() for t in texts})
        flags = {
            "en_marker_frac>=0.30": sum(1 for r in rows if r["en_marker_frac"] >= 0.30) / n,
            "s_lexicon_self<0.15": sum(1 for r in rows if r["s_lexicon_self"] < 0.15) / n,
            "ind_dominant (s_ind - s_self >= 0.20)":
                sum(1 for r in rows if r["s_lexicon_ind"] - r["s_lexicon_self"] >= 0.20) / n,
            "top_token_share>=0.25": sum(1 for r in rows if r["top_token_share"] >= 0.25) / n,
            "ttr<=0.40": sum(1 for r in rows if r["ttr"] <= 0.40) / n,
            "digit_frac>=0.20": sum(1 for r in rows if r["digit_frac"] >= 0.20) / n,
            "nonlatin_frac>=0.20": sum(1 for r in rows if r["nonlatin_frac"] >= 0.20) / n,
            "has_url": sum(r["url"] for r in rows) / n,
            "n_chars<60": sum(1 for r in rows if r["n_chars"] < 60) / n,
            "exact_dup_rate": dup / n,
        }
        flags = {k: round(v, 4) for k, v in flags.items()}
        union_bad = sum(
            1 for r in rows
            if r["en_marker_frac"] >= 0.30 or r["s_lexicon_self"] < 0.15
            or r["top_token_share"] >= 0.25
        ) / n

        out["corpora"][path] = {
            "lang": lang, "note": note, "docs_total": n_total, "docs_sampled": n,
            "distributions": dist,
            "flags": flags,
            "union_spam_or_lowlex_or_repetitive": round(union_bad, 4),
            "lid_top_labels": dict(lid_labels.most_common(6)),
            "elapsed_s": round(time.time() - t1, 1),
        }
        print(f"  spam>=.30 {flags['en_marker_frac>=0.30']:.3f}  lowlex {flags['s_lexicon_self<0.15']:.3f}  "
              f"ind-dom {flags['ind_dominant (s_ind - s_self >= 0.20)']:.3f}  "
              f"repet {flags['top_token_share>=0.25']:.3f}  UNION {union_bad:.3f}", flush=True)
        print(f"  lid: {dict(lid_labels.most_common(3))}", flush=True)

        # worst examples by each signal, so thresholds can be judged by eye
        ex_lines.append(f"\n{'='*100}\n{path}  [{lang}]  {note}\n{'='*100}")
        for sig, rev in [("en_marker_frac", True), ("top_token_share", True),
                         ("s_lexicon_self", False), ("nonlatin_frac", True)]:
            order = sorted(range(n), key=lambda i: rows[i][sig], reverse=rev)[:4]
            ex_lines.append(f"\n--- worst by {sig} ---")
            for i in order:
                ex_lines.append(
                    f"  [{sig}={rows[i][sig]:.3f} self={rows[i]['s_lexicon_self']:.2f} "
                    f"ind={rows[i]['s_lexicon_ind']:.2f}] {texts[i][:180]!r}")

        RESULTS.parent.mkdir(parents=True, exist_ok=True)
        RESULTS.write_text(json.dumps(out, indent=2, ensure_ascii=False))

    EXAMPLES.parent.mkdir(parents=True, exist_ok=True)
    EXAMPLES.write_text("\n".join(ex_lines))
    out["elapsed_s"] = round(time.time() - t0, 1)
    RESULTS.write_text(json.dumps(out, indent=2, ensure_ascii=False))

    print(f"\n{'='*104}\n{'corpus':44s}{'docs':>10s}{'spam':>8s}{'lowlex':>8s}{'ind-dom':>9s}{'repet':>8s}{'UNION':>8s}", flush=True)
    for k, v in out["corpora"].items():
        f = v["flags"]
        print(f"{k[-44:]:44s}{v['docs_total']:>10,}{f['en_marker_frac>=0.30']:>8.3f}"
              f"{f['s_lexicon_self<0.15']:>8.3f}{f['ind_dominant (s_ind - s_self >= 0.20)']:>9.3f}"
              f"{f['top_token_share>=0.25']:>8.3f}{v['union_spam_or_lowlex_or_repetitive']:>8.3f}", flush=True)
    print(f"\nworst examples -> {EXAMPLES}", flush=True)
    print("PHASE02D COMPLETE", flush=True)


if __name__ == "__main__":
    main()
