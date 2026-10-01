#!/usr/bin/env python
"""Human gold labels, aggregated WORST-CASE, and judge certification against them.

WHY WORST-CASE AND NOT THE VERDICT COLUMN
-----------------------------------------
The annotation sheets carry two annotators plus a reconciled `QC Verdict`. For
Cirebonese the annotators between them produced 8 BAD labels and the verdict
column contains ZERO -- the reconciliation erased every negative. That is where
the familiar "295/300 acceptable" comes from, and a gold set with no negatives
cannot certify anything: a judge that always says "acceptable" scores 98% on it.

So the aggregation here is the strict minimum over annotators -- BAD if ANY
annotator said BAD, GOOD only if ALL did. On Balinese that turns the verdict
column's 91 negatives into 151, which is a harsher and far more useful set.

WHY THAT STILL DOES NOT RESCUE CIREBONESE, AND WHY THE CHECK IS COMPUTED
------------------------------------------------------------------------
Cohen's kappa between the two Cirebonese annotators is about -0.023: AT CHANCE.
The 85% raw agreement is both annotators defaulting to OK on ~92% of items.
There is no shared signal to aggregate, so no aggregation rule recovers a gold
set -- the problem is upstream of the rule. Balinese, on the identical
instrument, sits at kappa 0.474.

This is not an annotation defect. Cirebonese sits on a Javanese-Sundanese
dialect continuum -- measured on this project's own human-curated register
table, 60.6% of comparable daily vocabulary is IDENTICAL between Cirebonese
Bagongan and Javanese Ngoko -- so two native speakers genuinely do not share an
absolute threshold for "is this Cirebonese". A three-point absolute quality
scale is the wrong instrument for that, and forced-choice (see
scaleres.eval.minimal_pairs) is the right one: annotators never have to agree on
a threshold, only on which of two variants is better.

KAPPA IS THEREFORE COMPUTED HERE AND GATES THE GOLD SET, rather than the
conclusion being hardcoded. If better Cirebonese annotation arrives, this file
starts admitting it without being edited.

    python -m scaleres.eval.gold --lang balinese
    python -m scaleres.eval.gold --lang balinese --certify results/quality_ban.json
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "dataset/annotation/raw"

SHEETS = {
    "balinese": "Balinese Quality Check - Annotation Sheets - ban.csv",
    "cirebonese": "Cirebonese Quality Check - Annotation Sheets - cbn.csv",
}
ISO = {"balinese": "ban", "cirebonese": "cbn"}

# The sheets are in Indonesian. Only the first word is needed to disambiguate:
#   "Sangat Baik, tidak memerlukan perubahan apapun"      -> GOOD
#   "Dapat Diterima, tetapi butuh diperbaiki dengan ..."   -> OK
#   "Buruk, tidak dapat diperbaiki kecuali dengan ..."     -> BAD
LABEL = {"Sangat": "GOOD", "Dapat": "OK", "Buruk": "BAD"}
ORDER = {"BAD": 0, "OK": 1, "GOOD": 2}

# Below this, the two annotators carry no shared signal and the gold set is
# refused. 0.2 is deliberately lenient -- it is a floor on "better than chance",
# not a claim about what good agreement looks like.
KAPPA_FLOOR = 0.2


def label(s):
    s = (s or "").strip()
    if not s:
        return None
    return LABEL.get(s.split(",")[0].split(" ")[0])


def kappa(a, b):
    pair = [(x, y) for x, y in zip(a, b) if x and y]
    if not pair:
        return None, 0, None
    n = len(pair)
    po = sum(1 for x, y in pair if x == y) / n
    ca = collections.Counter(x for x, _ in pair)
    cb = collections.Counter(y for _, y in pair)
    pe = sum(ca[k] / n * cb[k] / n for k in set(ca) | set(cb))
    return ((po - pe) / (1 - pe) if pe < 1 else None), n, po


def load(lang):
    """Per-item worst-case labels plus the agreement statistics behind them."""
    path = RAW / SHEETS[lang]
    if not path.exists():
        raise SystemExit(f"missing annotation sheet: {path}")
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        rows = list(csv.DictReader(fh))
    cols = [c for c in rows[0] if c and re.match(r"ANT\d+ QC$", c)]
    if len(cols) < 2:
        raise SystemExit(f"{path.name}: expected >=2 'ANTnn QC' columns, got {cols}")
    per = {c: [label(r.get(c)) for r in rows] for c in cols}
    k, n, po = kappa(per[cols[0]], per[cols[1]])
    items = []
    for i, r in enumerate(rows):
        ls = [per[c][i] for c in cols if per[c][i]]
        if not ls:
            continue
        items.append({
            "id": r.get("id"),
            # the synthetic text as generated, which is what a judge sees
            "text": (r.get("Teks Sintetis Awal") or "").strip(),
            "annotators": {c: per[c][i] for c in cols},
            "worst": min(ls, key=lambda s: ORDER[s]),
            "verdict": label(r.get("QC Verdict")),
        })
    return {
        "lang": lang, "sheet": path.name, "n_rows": len(rows),
        "annotator_columns": cols,
        "per_annotator": {c: dict(collections.Counter(x for x in per[c] if x))
                          for c in cols},
        "verdict": dict(collections.Counter(
            x for x in (label(r.get("QC Verdict")) for r in rows) if x)),
        "worst_case": dict(collections.Counter(i["worst"] for i in items)),
        "kappa": (round(k, 4) if k is not None else None),
        "kappa_n": n,
        "raw_agreement": (round(po, 4) if po is not None else None),
        "items": items,
    }


def usable(g):
    """A gold set needs better-than-chance agreement AND actual negatives."""
    k = g["kappa"]
    neg = g["worst_case"].get("BAD", 0)
    reasons = []
    if k is None or k < KAPPA_FLOOR:
        reasons.append(f"kappa {k} < {KAPPA_FLOOR} (annotators carry no shared signal)")
    if neg < 30:
        reasons.append(f"only {neg} BAD labels worst-case; a judge that always "
                       f"says acceptable would score "
                       f"{1 - neg / max(1, len(g['items'])):.0%}")
    return (not reasons), reasons


def certify(g, quality_path):
    """Score each judge's fluency ratings against the worst-case human labels.

    Reported as the mean judged fluency per human class. A judge that cannot
    order BAD < OK < GOOD on text humans agreed about is not measuring quality,
    whatever its control-gate deltas say.
    """
    res = json.loads(Path(quality_path).read_text())
    by_text = {}
    for it in g["items"]:
        if it["text"]:
            by_text[it["text"][:300]] = it["worst"]
    blind = Path(quality_path).with_name(
        Path(quality_path).stem + "_blind_items.jsonl")
    if not blind.exists():
        raise SystemExit(f"need the blinded pool at {blind} to join ids to text")
    idtext = {}
    for line in blind.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            idtext[d["id"]] = d["text"][:300]
    out = {}
    for model, got in res.get("ratings", {}).items():
        buckets = collections.defaultdict(list)
        for rid, v in got.items():
            cls = by_text.get(idtext.get(rid, ""))
            if cls and isinstance(v.get("fluency"), (int, float)):
                buckets[cls].append(float(v["fluency"]))
        row = {c: (round(sum(x) / len(x), 2) if x else None)
               for c, x in buckets.items()}
        row["n"] = {c: len(x) for c, x in buckets.items()}
        got_order = [row.get(c) for c in ("BAD", "OK", "GOOD")]
        row["orders_correctly"] = bool(
            all(v is not None for v in got_order)
            and got_order[0] < got_order[1] < got_order[2])
        out[model] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="balinese", choices=sorted(SHEETS))
    ap.add_argument("--certify", default="",
                    help="a quality.py results json to score against the gold")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    g = load(a.lang)
    print(f"{g['sheet']}  ({g['n_rows']} rows, annotators {g['annotator_columns']})")
    for c, d in g["per_annotator"].items():
        print(f"  {c:12s} {d}")
    print(f"  {'QC Verdict':12s} {g['verdict']}")
    print(f"  {'WORST-CASE':12s} {g['worst_case']}")
    print(f"  kappa {g['kappa']} on n={g['kappa_n']} (raw agreement {g['raw_agreement']})")

    ok, reasons = usable(g)
    print(f"\ngold set usable: {'YES' if ok else 'NO'}")
    for r in reasons:
        print(f"  - {r}")
    if not ok:
        print("  -> no judge can be certified on this language's sheet. Use "
              "forced-choice (scaleres.eval.minimal_pairs) instead of an "
              "absolute quality scale.")

    rep = {k: v for k, v in g.items() if k != "items"}
    rep["usable"] = ok
    rep["unusable_reasons"] = reasons
    rep["kappa_floor"] = KAPPA_FLOOR
    if a.certify:
        if not ok:
            print("\nrefusing to certify against an unusable gold set")
        else:
            rep["certification"] = certify(g, a.certify)
            print(f"\n{'judge':26s}{'BAD':>8s}{'OK':>8s}{'GOOD':>8s}{'ordered':>10s}")
            for m, row in rep["certification"].items():
                f = lambda k: ("%.2f" % row[k]) if row.get(k) is not None else "--"
                print(f"{m:26s}{f('BAD'):>8s}{f('OK'):>8s}{f('GOOD'):>8s}"
                      f"{'YES' if row['orders_correctly'] else 'NO':>10s}")

    out = Path(a.out) if a.out else (
        ROOT / f"autoresearch/experiments/results/gold_{ISO[a.lang]}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
