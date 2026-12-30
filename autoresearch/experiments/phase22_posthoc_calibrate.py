"""Calibrate a post-hoc filter for the Cirebonese Arm A corpus.

Two defects to remove, both invisible to the generation-time filter because that
filter only asks "is the top LID label in the Javanese-Sundanese family":

  1. Sundanese with NO Javanese features. Admitting sun_Latn was correct --
     Cirebon sits on the Javanese-Sundanese border and Cirebonese draws on both
     -- but it admitted plain Sundanese along with the genuinely mixed text.
  2. Semantically garbled text. Observed in generation: "gula tengah" for "Jawa
     Tengah", "nu ayah di anatap Purworejo". LID passes it (the words are
     Sundanese-shaped) and s_lexicon passes it (they are real lexicon words);
     neither metric can see that the sentence means nothing.

This script only MEASURES. It writes no corpus. Marker lists are derived from
the corpus itself rather than hand-written, so they are auditable and not a
guess about which function words are exclusive to which language.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path("/home/haznitrama/scale-resources")
sys.path.insert(0, str(ROOT))

GEN = ROOT / "dataset/arms/a/cbn/raw/gen_scaled_cirebonese_A.jsonl"
TOKEN_RE = re.compile(r"[a-zA-Zéèêëǔěāīū]+")

# How many docs per label to use for deriving markers. Document frequency is
# stable well before this, and it keeps the pass cheap.
CALIB_PER_LABEL = 40_000


def toks(text):
    return [t.lower() for t in TOKEN_RE.findall(text)]


def load_pools():
    pools = {"jav_latn": [], "sun_latn": []}
    n = 0
    with GEN.open() as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            n += 1
            lab = str(d.get("lid_label", ""))
            if lab in pools and len(pools[lab]) < CALIB_PER_LABEL:
                pools[lab].append(d)
            if all(len(v) >= CALIB_PER_LABEL for v in pools.values()):
                break
    print(f"read {n:,} records for calibration pools", flush=True)
    return pools


def doc_freq(docs):
    df = Counter()
    for d in docs:
        for t in set(toks(d["text"])):
            df[t] += 1
    return df


def derive_markers(jav_docs, sun_docs, min_df=0.02, ratio=8.0, top=60):
    """A marker is a token that is common in one pool and rare in the other.

    min_df: must appear in >=2% of its own pool's documents (so it is a function
            word, not a topic word).
    ratio:  must be >=8x more frequent there than in the other pool.
    """
    jd, sd = doc_freq(jav_docs), doc_freq(sun_docs)
    nj, ns = len(jav_docs), len(sun_docs)
    jav_m, sun_m = [], []
    for tok in set(jd) | set(sd):
        if len(tok) < 2:
            continue
        pj = jd[tok] / nj
        ps = sd[tok] / ns
        if pj >= min_df and pj >= ratio * max(ps, 1e-9):
            jav_m.append((tok, pj, ps))
        elif ps >= min_df and ps >= ratio * max(pj, 1e-9):
            sun_m.append((tok, ps, pj))
    jav_m.sort(key=lambda x: -x[1])
    sun_m.sort(key=lambda x: -x[1])
    return jav_m[:top], sun_m[:top]


def main():
    pools = load_pools()
    jav_docs, sun_docs = pools["jav_latn"], pools["sun_latn"]
    print(f"pools: jav={len(jav_docs):,}  sun={len(sun_docs):,}\n", flush=True)

    jav_m, sun_m = derive_markers(jav_docs, sun_docs)
    print("=== derived JAVANESE markers (token, df_in_jav, df_in_sun) ===")
    for t, a, b in jav_m[:35]:
        print(f"  {t:16s} {a:6.3f}  {b:6.3f}")
    print("\n=== derived SUNDANESE markers ===")
    for t, a, b in sun_m[:35]:
        print(f"  {t:16s} {a:6.3f}  {b:6.3f}")

    jset = {t for t, _, _ in jav_m}
    sset = {t for t, _, _ in sun_m}

    # How many Javanese markers does each pool's text actually carry?
    def marker_hist(docs, mset):
        h = Counter()
        for d in docs:
            h[min(len(set(toks(d["text"])) & mset), 5)] += 1
        n = len(docs)
        return [(k, h[k], h[k] / n) for k in range(6)]

    print("\n=== Javanese-marker count per doc ===")
    print("  n_markers   jav_latn pool      sun_latn pool")
    hj = marker_hist(jav_docs, jset)
    hs = marker_hist(sun_docs, jset)
    for (k, cj, fj), (_, cs, fs) in zip(hj, hs):
        lbl = f"{k}" if k < 5 else "5+"
        print(f"  {lbl:>9s}   {cj:7,d} ({fj:5.1%})   {cs:7,d} ({fs:5.1%})")

    for thr in (1, 2, 3):
        keep = sum(1 for d in sun_docs if len(set(toks(d["text"])) & jset) >= thr)
        print(f"  sun-labelled docs with >={thr} Javanese marker: "
              f"{keep:,}/{len(sun_docs):,} ({keep/len(sun_docs):.1%})")

    json.dump({"jav_markers": sorted(jset), "sun_markers": sorted(sset)},
              open(ROOT / "autoresearch/experiments/cbn_markers.json", "w"),
              ensure_ascii=False, indent=1)
    print("\nwrote experiments/cbn_markers.json")


if __name__ == "__main__":
    main()
