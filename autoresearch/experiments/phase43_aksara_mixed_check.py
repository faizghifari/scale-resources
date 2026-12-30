#!/usr/bin/env python
"""Phase 43 (#33): how much LATIN Balinese is the Aksara-Bali filter throwing away?

WHAT #33 ORIGINALLY PROPOSED, AND WHY IT IS OFF THE TABLE. phase02m rejected 20,911
of 31,136 Wikisource ProofreadPage entries because their Aksara Bali (U+1B00-U+1B7F)
fraction exceeded BALI_SCRIPT_MAX = 0.10. The task proposed transliterating that
script into Latin to roughly double the Wikisource yield. The user has ruled that out
(2026-08-24): the project accepts Balinese in Latin script only, and does not want
Latin text manufactured out of script material.

WHAT IS STILL WORTH CHECKING, and it is the user's other clause: "if the data is mixed
and only a small portion is Balinese script, that is still fine." The current filter
drops a page the moment script letters pass 10% of all letters. A page that is 85%
Latin and 15% Aksara Bali is real, human-transcribed Latin Balinese -- and it is
currently discarded whole. Nobody has measured how many rejects look like that.

SO THIS SCRIPT ONLY MEASURES. It reports the distribution of script fraction across
the rejected pages and, for a range of candidate thresholds, how many pages and how
much LATIN text would be recovered. It transliterates nothing and writes no corpus.

READING THE RESULT. Two very different worlds are possible and the data decides:
  - rejects cluster near 1.0  -> they are genuine pure-script manuscripts, the 0.10
                                 cut is right, and #33 closes with nothing to recover.
  - a real mass sits at 0.1-0.5 -> those are mixed pages carrying majority-Latin text
                                 that the filter discards whole, and raising the cut
                                 recovers real data at a stated script cost.

The Latin-only character count is the honest yield measure: recovering a page that is
60% script does not buy 100% of its characters, only the Latin ones.
"""
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path("/home/haznitrama/scale-resources")
sys.path.insert(0, str(ROOT / "autoresearch/experiments"))

import phase02m_balinese_v5 as p2m  # reuse the EXACT filter logic under test

WS_XML = ROOT / "dataset/wikisource_ban/banwikisource.xml"
OUT = ROOT / "autoresearch/experiments/results/phase43_aksara_mixed_check.json"
THRESHOLDS = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.75, 0.90]


def latin_letters(t):
    return sum(1 for c in t if c.isalpha() and not ("ᬀ" <= c <= "᭿"))


def main():
    raw = WS_XML.read_text(errors="ignore")
    pages = re.findall(r"<page>(.*?)</page>", raw, re.S)
    print(f"pages in dump: {len(pages):,}")

    recs = []
    for p in pages:
        ti = re.search(r"<title>([^<]+)</title>", p)
        tx = re.search(r"<text[^>]*>(.*?)</text>", p, re.S)
        if not ti or not tx:
            continue
        title = ti.group(1)
        if not (title.startswith("Kaca:") or ":" not in title):
            continue
        body = p2m.clean_wikitext(tx.group(1))
        if len(body) < p2m.MIN_CHARS:
            continue
        recs.append({"frac": p2m.bali_script_frac(body),
                     "latin": latin_letters(body), "chars": len(body)})

    n = len(recs)
    kept = [r for r in recs if r["frac"] <= p2m.BALI_SCRIPT_MAX]
    rej = [r for r in recs if r["frac"] > p2m.BALI_SCRIPT_MAX]
    print(f"pages passing the length gate: {n:,}")
    print(f"  kept at current BALI_SCRIPT_MAX={p2m.BALI_SCRIPT_MAX}: {len(kept):,}")
    print(f"  rejected as Aksara Bali:                        {len(rej):,}")

    # Where do the rejects actually sit?
    bins = Counter()
    for r in rej:
        bins[min(9, int(r["frac"] * 10))] += 1
    print("\nscript-fraction distribution of REJECTED pages:")
    for b in range(10):
        lo, hi = b / 10, (b + 1) / 10
        c = bins.get(b, 0)
        bar = "#" * int(60 * c / max(1, len(rej)))
        print(f"  {lo:.1f}-{hi:.1f}  {c:>6,}  {bar}")

    base_latin = sum(r["latin"] for r in kept)
    print(f"\nLatin letters currently kept: {base_latin:,}")
    print(f"\n{'threshold':>9s} {'pages recovered':>16s} {'latin letters':>15s} "
          f"{'vs current':>11s} {'script letters admitted':>24s}")
    rows = []
    for t in THRESHOLDS:
        rec = [r for r in rej if r["frac"] <= t]
        lat = sum(r["latin"] for r in rec)
        scr = sum(int(r["chars"] * r["frac"]) for r in rec)
        rows.append({"threshold": t, "pages_recovered": len(rec),
                     "latin_letters_recovered": lat,
                     "pct_gain_vs_current": round(100.0 * lat / max(1, base_latin), 1),
                     "script_letters_admitted": scr})
        print(f"{t:>9.2f} {len(rec):>16,} {lat:>15,} "
              f"{100.0*lat/max(1,base_latin):>10.1f}% {scr:>24,}")

    res = {"exp": "phase43_aksara_mixed_check",
           "transliteration": "ruled out by user 2026-08-24; measurement only",
           "pages_total": n, "kept_current": len(kept), "rejected_current": len(rej),
           "current_threshold": p2m.BALI_SCRIPT_MAX,
           "kept_latin_letters": base_latin,
           "reject_frac_median": round(statistics.median([r["frac"] for r in rej]), 4) if rej else None,
           "reject_frac_histogram_decile": {f"{b/10:.1f}-{(b+1)/10:.1f}": bins.get(b, 0)
                                            for b in range(10)},
           "thresholds": rows}
    OUT.write_text(json.dumps(res, indent=2))
    print(f"\nmedian script fraction among rejects: {res['reject_frac_median']}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
