"""Calibrate a garbled-text detector for the Cirebonese Arm A corpus.

The defect: text that passes LID (the words are Sundanese/Javanese-shaped) and
passes s_lexicon (they are real lexicon words) but does not mean anything --
"Cangkrep Kidul sekeret kelurahan nu ayah di anatap Purworejo, Purworejo, gula
tengah" where "gula tengah" is a corruption of "Jawa Tengah".

Candidate signal: out-of-vocabulary rate against a vocabulary built from REAL
text in the language family (real Cirebonese + real Javanese + the Cirebonese
lexicon). Genuine text reuses real words; hallucinated word-forms do not.

Only measures and prints. Writes no corpus.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path("/home/haznitrama/scale-resources")
sys.path.insert(0, str(ROOT))
from datasets import load_from_disk  # noqa: E402
from autoresearch.exp import lexicon_utils  # noqa: E402

GEN = ROOT / "dataset/arms/a/cbn/raw/gen_scaled_cirebonese_A.jsonl"
CBN_REAL = ROOT / "dataset/cpt/cbn_expanded_v4_train"
JAV_REAL = ROOT / "dataset/cpt/jav_clean_v3"
TOKEN_RE = re.compile(r"[a-zA-Zéèêëǔěāīū]+")
SAMPLE = 60_000
# Vocabulary floor: a word must appear at least this many times in real text to
# count as "known". 1 would let real-corpus typos vouch for generated ones.
MIN_COUNT = 3


def toks(text):
    return [t.lower() for t in TOKEN_RE.findall(text)]


def build_vocab():
    cnt = Counter()
    for path, cap in ((CBN_REAL, None), (JAV_REAL, 200_000)):
        ds = load_from_disk(str(path))
        texts = ds["text"] if cap is None else ds["text"][:cap]
        for t in texts:
            cnt.update(toks(t))
        print(f"  {path.name}: {len(texts):,} docs, vocab now {len(cnt):,}",
              flush=True)
    vocab = {w for w, c in cnt.items() if c >= MIN_COUNT}
    # The Cirebonese lexicon is curated, so its keys count as known regardless.
    vocab |= set(lexicon_utils.target_lexicon("cirebonese"))
    print(f"  vocab (count>={MIN_COUNT} or in lexicon): {len(vocab):,}\n", flush=True)
    return vocab


def oov_rate(text, vocab):
    t = [w for w in toks(text) if len(w) >= 3]
    if not t:
        return 1.0
    return sum(1 for w in t if w not in vocab) / len(t)


def main():
    print("building real-text vocabulary", flush=True)
    vocab = build_vocab()

    docs = []
    with GEN.open() as f:
        for line in f:
            if not line.strip():
                continue
            docs.append(json.loads(line))
            if len(docs) >= SAMPLE:
                break
    for d in docs:
        d["oov"] = oov_rate(d["text"], vocab)
    print(f"scored {len(docs):,} docs\n", flush=True)

    import statistics as st
    for lab in ("jav_latn", "sun_latn"):
        sub = [d["oov"] for d in docs if d.get("lid_label") == lab]
        if not sub:
            continue
        sub.sort()
        q = lambda p: sub[int(p * (len(sub) - 1))]  # noqa: E731
        print(f"{lab}: n={len(sub):,}  median {st.median(sub):.3f}  "
              f"p75 {q(.75):.3f}  p90 {q(.90):.3f}  p95 {q(.95):.3f}  "
              f"p99 {q(.99):.3f}")

    allv = sorted(d["oov"] for d in docs)
    print("\noverall OOV percentiles:")
    for p in (50, 75, 90, 95, 97, 99):
        print(f"  p{p}: {allv[int(p/100*(len(allv)-1))]:.3f}")

    print("\n=== HIGHEST OOV (candidates for 'garbled') ===")
    for d in sorted(docs, key=lambda x: -x["oov"])[:6]:
        print(f"\n  oov={d['oov']:.3f}  s_lex={d.get('s_lexicon')}  "
              f"label={d.get('lid_label')}")
        print("   ", d["text"][:230].replace("\n", " "))

    print("\n=== MEDIAN-OOV CONTROLS (should read fine) ===")
    mid = sorted(docs, key=lambda x: x["oov"])[len(docs) // 2: len(docs) // 2 + 4]
    for d in mid:
        print(f"\n  oov={d['oov']:.3f}  s_lex={d.get('s_lexicon')}  "
              f"label={d.get('lid_label')}")
        print("   ", d["text"][:230].replace("\n", " "))

    # Does s_lexicon already catch this? If it did, no new signal is needed.
    pairs = [(d["oov"], d.get("s_lexicon") or 0.0) for d in docs]
    n = len(pairs)
    mx = sum(a for a, _ in pairs) / n
    my = sum(b for _, b in pairs) / n
    cov = sum((a - mx) * (b - my) for a, b in pairs) / n
    sx = (sum((a - mx) ** 2 for a, _ in pairs) / n) ** 0.5
    sy = (sum((b - my) ** 2 for _, b in pairs) / n) ** 0.5
    print(f"\ncorr(oov, s_lexicon) = {cov / (sx * sy + 1e-12):+.3f}")

    for thr in (0.20, 0.25, 0.30, 0.35, 0.40):
        drop = sum(1 for d in docs if d["oov"] > thr)
        print(f"  drop at oov>{thr:.2f}: {drop:,}/{len(docs):,} ({drop/len(docs):.1%})")


if __name__ == "__main__":
    main()
