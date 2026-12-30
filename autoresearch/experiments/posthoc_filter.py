"""Post-hoc quality filter for Cirebonese synthetic corpora.

The generation-time filter (scripts/quality_utils.py) only asks whether the top
LID label is in the Javanese-Sundanese family. That was the right call --
Cirebon sits on the Javanese-Sundanese border and Cirebonese draws on both, so
a sun_Latn prediction can be correct -- but it admits two defects it cannot see:

  1. PLAIN SUNDANESE. Measured on 40k sun-labelled documents, 76.4% carry zero
     Javanese function words. Those are Sundanese, not Cirebonese.
  2. INVENTED WORD-FORMS. sun-labelled text has a 0.256 median out-of-vocabulary
     rate against real Javanese-family text, against 0.125 for real Cirebonese.

Both rules are LEXICAL, so they apply identically to Arm A and Arm C without
re-running LID -- which matters because the matched-budget comparison is only
meaningful if both arms clear the same quality bar.

WHAT THIS DOES NOT CATCH: semantic garbling in text whose words all exist.
"gula tengah" for "Jawa Tengah" is two real words in the wrong place; no lexical
rule sees it. That needs a native speaker or a fluency model. Documented in
FINDINGS section 8e.

Marker lists come from phase22_posthoc_calibrate.py, which derives them from the
corpus by document-frequency ratio rather than hand-writing them.
"""
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path("/home/haznitrama/scale-resources")
MARKERS = ROOT / "autoresearch/experiments/cbn_markers.json"
VOCAB_CACHE = ROOT / "autoresearch/experiments/cbn_real_vocab.json"
CBN_REAL = ROOT / "dataset/cpt/cbn_expanded_v4_train"
JAV_REAL = ROOT / "dataset/cpt/jav_clean_v3"

TOKEN_RE = re.compile(r"[a-zA-Zéèêëǔěāīū]+")

# A word must appear this often in real text to vouch for a generated one --
# at 1, a real-corpus typo would whitelist the same typo in generation.
MIN_COUNT = 3
JAV_REAL_DOCS = 200_000

# Minimum Javanese function words for a document to count as Javanese-family
# rather than plain Sundanese. 1 is deliberate: the target is text that MIXES,
# and 97.3% of jav-labelled text clears it, so the rule costs almost nothing on
# the half it is not aimed at.
MIN_JAV_MARKERS = 1

# Real held-out Cirebonese sits at median 0.125 / p90 0.204 on this measure.
# 0.30 sits above the real p90, so it trims outliers rather than cutting into
# the legitimate distribution.
MAX_OOV = 0.30


def tokens(text):
    return [t.lower() for t in TOKEN_RE.findall(text)]


def _build_vocab():
    from datasets import load_from_disk
    cnt = Counter()
    for path, cap in ((CBN_REAL, None), (JAV_REAL, JAV_REAL_DOCS)):
        texts = load_from_disk(str(path))["text"]
        if cap is not None:
            texts = texts[:cap]
        for t in texts:
            cnt.update(tokens(t))
    vocab = {w for w, c in cnt.items() if c >= MIN_COUNT}
    import sys
    sys.path.insert(0, str(ROOT / "autoresearch/exp"))
    from lexicon_utils import target_lexicon
    vocab |= set(target_lexicon("cirebonese"))
    return vocab


def load_vocab(rebuild=False):
    if VOCAB_CACHE.exists() and not rebuild:
        return set(json.loads(VOCAB_CACHE.read_text()))
    vocab = _build_vocab()
    VOCAB_CACHE.write_text(json.dumps(sorted(vocab), ensure_ascii=False))
    return vocab


class PosthocFilter:
    def __init__(self):
        self.jav_markers = set(json.loads(MARKERS.read_text())["jav_markers"])
        self.vocab = load_vocab()
        self.counts = Counter()

    def ok(self, text):
        if not text or not text.strip():
            self.counts["empty"] += 1
            return False
        toks = tokens(text)
        uniq = set(toks)
        if len(uniq & self.jav_markers) < MIN_JAV_MARKERS:
            self.counts["no_javanese_features"] += 1
            return False
        content = [w for w in toks if len(w) >= 3]
        if not content:
            self.counts["empty"] += 1
            return False
        oov = sum(1 for w in content if w not in self.vocab) / len(content)
        if oov > MAX_OOV:
            self.counts["invented_wordforms"] += 1
            return False
        self.counts["kept"] += 1
        return True

    def report(self, label=""):
        tot = sum(self.counts.values())
        if not tot:
            return
        kept = self.counts["kept"]
        parts = "  ".join(
            f"{k} {v:,} ({v/tot:.1%})"
            for k, v in self.counts.most_common() if k != "kept")
        print(f"  [posthoc{(' ' + label) if label else ''}] kept {kept:,}/{tot:,} "
              f"({kept/tot:.1%})   dropped: {parts}", flush=True)
