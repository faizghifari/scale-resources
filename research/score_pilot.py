#!/usr/bin/env python
"""Score a Cirebonese generation pilot on both instruments at once.

Two instruments, because they disagree and the disagreement is informative
(F62). s_disc is 15,546 weighted lexicon entries -- broad, but a fluent
near-neighbour sharing that lexicon can score respectably on it. The marker test
is a handful of Cerbon-Dermayu forms against their standard Javanese
counterparts -- narrow, but chosen precisely where the two languages differ.
When they conflict, trust the narrow one: the broad one was never validated
against fluent Javanese.

Numbers reported on the RAW output and on what survives the production filter,
because those ranked the two generators in opposite orders.

    python research/score_pilot.py dataset/synthetic_raw/pilot_cbn_*
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "autoresearch/exp"))

W = re.compile(r"[a-zà-ÿ']+")
# STEER forms appear in the contrastive system prompt; HELD forms never do.
# Reporting them apart is what separates prompt compliance from the model
# actually reaching for the register: STEER rising alone is Goodhart, both
# rising together is a real shift. HELD carries the headline ratio.
STEER = set("maning sekien lamon baé bae kuen teng".split())
HELD = set("pribèn priben kepriben isun reang beli gudu dulur jeh".split())
CBN = STEER | HELD
JAV = set("manèh maneh piyé piye kepriye saiki yèn yen waé wae ngendi banjur "
          "dhèwè dhewe kowe".split())
# Reference points, same scorer version. Real Cirebonese is the held-out floor.
REF = {}   # measured live below, so held-out/steer split stays consistent


def markers(texts):
    """(held-out cbn/1k, jav/1k, steer cbn/1k) per 1000 tokens."""
    h = st = j = n = 0
    for t in texts:
        for w in W.findall(t.lower()):
            n += 1
            h += w in HELD
            st += w in STEER
            j += w in JAV
    f = 1000.0 / max(1, n)
    return h * f, j * f, st * f


def load(d):
    out = []
    for fn in sorted(glob.glob(str(Path(d) / "shard_*.jsonl"))):
        for line in open(fn, encoding="utf-8"):
            try:
                t = (json.loads(line).get("text") or "").strip()
            except json.JSONDecodeError:
                continue
            if len(t) > 60:
                out.append(t)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--fpr5", type=float, default=1.037)
    ap.add_argument("--fpr10", type=float, default=0.716)
    a = ap.parse_args()

    from s_disc import s_disc_score, SCORER_VERSION
    from scaleres.dataprep.quality_utils import evaluate_text, LANG_CONFIGS
    cfg = LANG_CONFIGS["cirebonese"]

    # References measured live so the held-out/steer split is identical.
    from datasets import load_from_disk
    import random
    rng = random.Random(0)
    real = [t for t in load_from_disk(str(ROOT / "dataset/eval/cbn/ood_clean_v2"))["text"] if t]
    jd = load_from_disk(str(ROOT / "dataset/cpt/jav_clean_v3"))
    jcol = "text" if "text" in jd.column_names else jd.column_names[0]
    jav = [t for t in jd.select(rng.sample(range(len(jd)), 2500))[jcol] if t and len(t) > 60]

    print(f"scorer {SCORER_VERSION}   T(fpr5%)={a.fpr5:+.3f}  T(fpr10%)={a.fpr10:+.3f}")
    print("HELD = markers never shown to the model; STEER = markers in the "
          "contrastive prompt.\n")
    hdr = (f"{'pilot':26s} {'n':>5} {'ok%':>6} {'kept':>5} {'held/1k':>8} "
           f"{'jav/1k':>7} {'RATIO':>7} {'steer/1k':>9}")
    print(hdr); print("-" * len(hdr))
    for nm, ts in (("real cirebonese", real), ("real javanese", jav)):
        h, j, st = markers(ts)
        print(f"{nm:26s} {len(ts):>5} {'--':>6} {'--':>5} {h:>8.2f} {j:>7.2f} "
              f"{h/max(.01,j):>7.2f} {st:>9.2f}")
    print()

    rows = []
    for d in a.dirs:
        texts = load(d)
        if not texts:
            print(f"{Path(d).name:26s} EMPTY"); continue
        clean = [t for t in texts if evaluate_text(t, cfg, lid=None).ok]
        okp = 100.0 * len(clean) / len(texts)
        keep = [t for t in clean if s_disc_score(t, "cirebonese") >= a.fpr10]
        h, j, st = markers(keep) if keep else (0.0, 0.0, 0.0)
        r = h / max(0.01, j) if keep else 0.0
        print(f"{Path(d).name:26s} {len(texts):>5} {okp:>5.1f}% {len(keep):>5} "
              f"{h:>8.2f} {j:>7.2f} {r:>7.2f} {st:>9.2f}")
        rows.append({"pilot": Path(d).name, "n": len(texts),
                     "quality_ok_pct": round(okp, 1), "kept_at_fpr10": len(keep),
                     "held_per_1k": round(h, 3), "jav_per_1k": round(j, 3),
                     "held_ratio": round(r, 3), "steer_per_1k": round(st, 3)})

    out = ROOT / "autoresearch/experiments/results/cbn_pilots.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    prev = json.loads(out.read_text()) if out.exists() else []
    prev = [p for p in prev if p.get("pilot") not in {r["pilot"] for r in rows}]
    out.write_text(json.dumps(prev + rows, indent=1), encoding="utf-8")
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
