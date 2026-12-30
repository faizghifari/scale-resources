#!/usr/bin/env python
"""Phase 55: is the target lexicon itself contaminated, and is that ONE bug or THREE?

THE SUSPICION. Three separate findings look like they could share a root cause:

  1. s_lexicon is ANTI-correlated with judged quality on Balinese. Seen three times now
     -- r=0.123 against 300 human labels (#25), BAD 0.560 vs acceptable 0.538 on 1,255
     judged docs (phase49), and HIGH 0.5482 vs LOW 0.5756 on 30,339 (phase51).
  2. The G2 gate passes 81.3% of BAD text and only 76.6% of GOOD (#25).
  3. The Cirebonese Arm C corpus scores jav_lean 0.9964 -- effectively Javanese --
     against real Cirebonese at 0.0005 (phase53).

If dict/cbn_idn.json contains Javanese forms as "Cirebonese", then s_lexicon_score()
rewards a generator for writing Javanese, and all three are the same bug wearing three
hats. phase53 spot-checked four words (menyang, babagan, maneh, menehi all returned
True) and that is not an audit. This is the audit: every entry, both languages.

THE METHOD. For each key in the target lexicon, count how many documents of the REAL
target corpus and of the REAL contaminant corpus contain it, then classify by a
smoothed document-frequency ratio -- the same criterion phase53 settled on after two
stricter rules produced wildly asymmetric vocabularies:

    target-only      attested in target, >=RATIO rarer in the contaminant
    contaminant-only attested in the contaminant, >=RATIO rarer in the target
    shared           attested in both, neither dominates  (EXPECTED, not a defect:
                     Cirebonese IS a Javanese variety and Balinese borrows heavily
                     from Indonesian; a shared entry is not evidence of contamination)
    unattested       in neither corpus -- dictionary-only forms, many archaic

WHY THE HEADLINE IS USAGE-WEIGHTED, NOT ENTRY-COUNTED. A dictionary can hold ten
thousand dead entries without harming anything, because s_lexicon only ever sees the
words a document actually uses. So the number that matters is: of all the lexicon HITS
that s_lexicon counts on a real corpus, what share land on contaminant-only entries?
The entry-count share is reported too, but it is the weaker statistic and must not be
quoted as the finding.

THE FALSIFIABLE PART. Balinese has 23,880 judge-labelled documents on disk with their
text (phase51's HIGH/LOW strata, matched on length and arm). If lexicon contamination
is what inverts s_lexicon, then recomputing s_lexicon over ONLY the target-only entries
should move the HIGH-vs-LOW separation toward the judge. If the cleaned score is still
inverted, contamination is NOT the explanation and finding 1 needs a different one.
That test can fail, and it is the point of running this.

WHAT THIS CANNOT DO. Neither real corpus is large (573 clean Cirebonese documents),
so "unattested" mostly means "absent from a small sample", not "not a word". No entry
is deleted here and no filter is changed -- this is a measurement that tells us whether
changing them is warranted.

Writes: experiments/results/phase55_lexicon_audit.json
        experiments/results/phase55_cbn_function_words.json  (input to the #x probe)
"""
import argparse
import collections
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path("/home/haznitrama/scale-resources")
sys.path.insert(0, str(ROOT / "autoresearch/exp"))
OUT = ROOT / "autoresearch/experiments/results/phase55_lexicon_audit.json"
FW_OUT = ROOT / "autoresearch/experiments/results/phase55_cbn_function_words.json"
STRATA = ROOT / "autoresearch/exp/cache/phase51_strata_ban"

WORD = re.compile(r"[a-zàéèêëìíîïòóôõöùúûüñçăěĕîôû']+", re.I)

# target lexicon file, real target corpus, real contaminant corpus, contaminant name
LANGS = {
    "cirebonese": {
        "lexicon": "cbn_idn.json",
        "idn_to_target": "idn_cbn.json",
        "target": [ROOT / "dataset/cpt/cbn_clean_v3_train",
                   ROOT / "dataset/eval/cbn_ood_clean"],
        "contaminant": ROOT / "dataset/cpt/jav_clean_v3",
        "contaminant_name": "javanese",
        # SECOND SCREEN, added after the first run. Ranking Cirebonese function words
        # against Javanese alone put dan/pada/dari/untuk/tidak/karena at the top --
        # all plain Indonesian, called "Cirebonese-only" merely because they are rare
        # in Javanese. The real Cirebonese corpus carries a lot of Indonesian, so a
        # genuine closed-class Cirebonese word must be frequent in Cirebonese AND rare
        # in Javanese AND rare in Indonesian. Without this screen the probe would have
        # been handed an Indonesian word list to enforce.
        "second_screen": ROOT / "dataset/cpt/id_valid_hq_5000",
    },
    "balinese": {
        "lexicon": "bali_idn.json",
        "idn_to_target": "idn_bali.json",
        "target": [ROOT / "dataset/cpt/ban_clean_v6_train"],
        "contaminant": ROOT / "dataset/cpt/id_valid_hq_5000",
        "contaminant_name": "indonesian",
    },
}


def tokens(t):
    return WORD.findall((t or "").lower())


def doc_freq(paths, limit):
    """Document frequency of every word, over one or more HF datasets on disk."""
    from datasets import load_from_disk
    df = collections.Counter()
    n_docs = 0
    for p in ([paths] if isinstance(paths, Path) else paths):
        d = load_from_disk(str(p))
        if hasattr(d, "keys") and not hasattr(d, "column_names"):
            d = d[list(d.keys())[0]]
        col = next((c for c in ("text", "cirebonese", "balinese", "javanese", "content")
                    if c in d.column_names), d.column_names[0])
        n = min(limit, len(d))
        for t in d.select(range(n))[col]:
            n_docs += 1
            for w in set(tokens(t)):
                df[w] += 1
    return df, n_docs


def classify(lex_keys, dft, nt, dfc, nc, ratio, min_df):
    """Smoothed df-ratio classification, phase53's criterion applied per entry."""
    out = {}
    for w in lex_keys:
        a = (dft.get(w, 0) + 0.5) / (nt + 1)          # target rate
        b = (dfc.get(w, 0) + 0.5) / (nc + 1)          # contaminant rate
        seen_t, seen_c = dft.get(w, 0) > 0, dfc.get(w, 0) > 0
        if not seen_t and not seen_c:
            cls = "unattested"
        elif a >= min_df and a / b >= ratio:
            cls = "target_only"
        elif b >= min_df and b / a >= ratio:
            cls = "contaminant_only"
        else:
            cls = "shared"
        out[w] = cls
    return out


def s_lexicon_hits(texts, lex, cls=None, keep=None):
    """Reimplements lexicon_utils.s_lexicon_score, optionally over a subset of the
    lexicon, and also returns which classes the hits landed on."""
    scores, by_class = [], collections.Counter()
    for t in texts:
        toks = [x for x in set(tokens(t)) if len(x) >= 3]
        if not toks:
            scores.append(0.0)
            continue
        hits = 0
        for x in toks:
            if x not in lex:
                continue
            if cls is not None:
                by_class[cls.get(x, "unattested")] += 1
            if keep is not None and cls is not None and cls.get(x) not in keep:
                continue
            hits += 1
        scores.append(hits / len(toks))
    return scores, by_class


def auc(pos, neg):
    """Rank-based AUC. pos = scores of acceptable docs, neg = scores of BAD docs.
    >0.5 means a HIGHER score predicts acceptable, which is what the filter assumes."""
    vals = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    ranks, i = {}, 0
    r = [0.0] * len(vals)
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[j + 1][0] == vals[i][0]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            r[k] = avg
        i = j + 1
    sr = sum(r[k] for k in range(len(vals)) if vals[k][1] == 1)
    n1, n0 = len(pos), len(neg)
    if not n1 or not n0:
        return None
    return round((sr - n1 * (n1 + 1) / 2) / (n1 * n0), 4)


def mean(v):
    return round(sum(v) / len(v), 4) if v else None


def audit_lang(lang, cfg, args, res):
    print(f"\n=== {lang} ===", flush=True)
    lex = json.loads((ROOT / "dict" / cfg["lexicon"]).read_text())
    keys = [k for k in lex if len(k) >= 3]
    print(f"  lexicon {cfg['lexicon']}: {len(lex):,} entries, "
          f"{len(keys):,} of length>=3 (the ones s_lexicon can ever see)", flush=True)

    dft, nt = doc_freq(cfg["target"], args.limit)
    dfc, nc = doc_freq(cfg["contaminant"], args.limit)
    print(f"  real {lang}: {nt:,} docs, {len(dft):,} types", flush=True)
    print(f"  real {cfg['contaminant_name']}: {nc:,} docs, {len(dfc):,} types", flush=True)

    cls = classify(keys, dft, nt, dfc, nc, args.ratio, args.min_df)
    counts = collections.Counter(cls.values())
    entry_share = {k: round(v / len(keys), 4) for k, v in counts.items()}
    print(f"  entries: " + "  ".join(f"{k}={v:,}" for k, v in counts.most_common()), flush=True)

    # ---- usage weighting: where do s_lexicon's hits actually land? ----
    from datasets import load_from_disk
    usage = {}
    for label, paths in (("real_target", cfg["target"]),
                         ("real_contaminant", [cfg["contaminant"]])):
        texts = []
        for p in ([paths] if isinstance(paths, Path) else paths):
            d = load_from_disk(str(p))
            if hasattr(d, "keys") and not hasattr(d, "column_names"):
                d = d[list(d.keys())[0]]
            col = next((c for c in ("text", "cirebonese", "balinese", "javanese", "content")
                        if c in d.column_names), d.column_names[0])
            texts += list(d.select(range(min(2000, len(d))))[col])
        _, by = s_lexicon_hits(texts, lex, cls)
        tot = sum(by.values()) or 1
        usage[label] = {"n_docs": len(texts), "hits": dict(by),
                        "contaminant_only_share": round(by["contaminant_only"] / tot, 4),
                        "target_only_share": round(by["target_only"] / tot, 4)}
        print(f"  s_lexicon hits on {label}: "
              f"{usage[label]['contaminant_only_share']:.1%} land on "
              f"{cfg['contaminant_name']}-only entries", flush=True)

    # ---- CAN THE GATE SEE THE DISEASE AT ALL? ----
    # The share of hits landing on one-sided entries says what the lexicon is made of.
    # This says what it DOES: if real contaminant text scores as highly as real target
    # text, then s_lexicon cannot separate the two languages and no threshold on it
    # ever could -- which is what would let a jav_lean 0.9964 corpus pass the G2 gate.
    sep = {}
    for label, paths, cap in (("real_target", cfg["target"], 2000),
                              ("real_contaminant", [cfg["contaminant"]], 2000)):
        texts = []
        for p in paths:
            d = load_from_disk(str(p))
            if hasattr(d, "keys") and not hasattr(d, "column_names"):
                d = d[list(d.keys())[0]]
            col = next((c for c in ("text", "cirebonese", "balinese", "javanese", "content")
                        if c in d.column_names), d.column_names[0])
            texts += list(d.select(range(min(cap, len(d))))[col])
        sc, _ = s_lexicon_hits(texts, lex)
        sep[label] = mean(sc)
    sep["separation"] = round((sep["real_target"] or 0) - (sep["real_contaminant"] or 0), 4)
    # DIRECTION IS THE WHOLE POINT. A large separation with the wrong sign is worse
    # than no separation at all: it means the gate actively prefers the contaminant,
    # so raising the threshold makes the corpus MORE contaminated, not less.
    sep["verdict"] = (
        f"INVERTED -- s_lexicon prefers {cfg['contaminant_name']} over {lang}"
        if sep["separation"] <= -0.02 else
        "blind -- cannot separate the languages" if abs(sep["separation"]) < 0.02 else
        f"correct -- s_lexicon prefers {lang}")
    print(f"  s_lexicon: real {lang} {sep['real_target']} vs real "
          f"{cfg['contaminant_name']} {sep['real_contaminant']}  "
          f"-> {sep['verdict']}", flush=True)

    res[lang] = {
        "lexicon_file": cfg["lexicon"],
        "s_lexicon_separation": sep,
        "entries_total": len(lex),
        "entries_scorable": len(keys),
        "corpora": {"target_docs": nt, "contaminant": cfg["contaminant_name"],
                    "contaminant_docs": nc},
        "entry_counts": dict(counts),
        "entry_share": entry_share,
        "usage_weighted": usage,
        "examples": {
            c: sorted([w for w, k in cls.items() if k == c],
                      key=lambda w: -dfc.get(w, 0) if c == "contaminant_only" else -dft.get(w, 0))[:30]
            for c in ("contaminant_only", "target_only")
        },
    }
    return cls, lex, dft, nt, dfc, nc


def balinese_falsification(cls, lex, res):
    """The test that can fail: does a cleaned lexicon un-invert s_lexicon against the
    judge, on 23,880 documents the judge actually labelled?"""
    if not (STRATA / "high.jsonl").exists():
        res["balinese_falsification"] = {"skipped": "phase51 strata not on disk"}
        return
    hi = [json.loads(l)["text"] for l in open(STRATA / "high.jsonl", encoding="utf-8")]
    lo = [json.loads(l)["text"] for l in open(STRATA / "low.jsonl", encoding="utf-8")]
    out = {"n_acceptable": len(hi), "n_bad": len(lo),
           "note": ("AUC > 0.5 means a higher score predicts ACCEPTABLE, which is what "
                    "the production filter assumes. The published full-lexicon value is "
                    "the inversion.")}
    for label, keep in (("full_lexicon", None),
                        ("target_only", {"target_only"}),
                        ("target_only_plus_shared", {"target_only", "shared"})):
        a, _ = s_lexicon_hits(hi, lex, cls, keep)
        b, _ = s_lexicon_hits(lo, lex, cls, keep)
        out[label] = {"acceptable_mean": mean(a), "bad_mean": mean(b),
                      "delta": round((mean(a) or 0) - (mean(b) or 0), 4),
                      "auc": auc(a, b)}
        print(f"  {label:24s} acceptable {out[label]['acceptable_mean']}  "
              f"BAD {out[label]['bad_mean']}  AUC {out[label]['auc']}", flush=True)
    full, clean = out["full_lexicon"]["auc"], out["target_only"]["auc"]
    out["verdict"] = (
        "contamination explains the inversion" if full < 0.5 <= clean else
        "cleaning helps but does not un-invert" if full < clean < 0.5 else
        "cleaning does NOT explain the inversion -- look elsewhere")
    res["balinese_falsification"] = out


def cbn_function_words(cls, dft, nt, dfc, nc, lex, dfi, ni, top):
    """Rank candidate CLOSED-CLASS Cirebonese words for the mandatory-block probe.

    Closed class is what matters: phase36's human corrections are almost entirely
    function words (ning->teng, reang->kula, uwis->sampun, wong->tiang), and phase53's
    Javanese markers are too (menyang, babagan, maneh, menehi). Content words are
    already handled by the donor-triggered hint path; the closed class is the layer
    that never fires because encyclopedic Indonesian donors do not trigger it.

    Ranked by document frequency in real Cirebonese, restricted to entries this audit
    classed target_only, and short (closed-class words are short). The Javanese
    counterpart is looked up through the Indonesian gloss so the probe can present a
    contrast pair rather than a bare word list.
    """
    cands, rejected_as_indonesian = [], []
    for w, c in cls.items():
        if c != "target_only" or not (3 <= len(w) <= 9):
            continue
        d = dft.get(w, 0)
        if d < 3:
            continue
        gloss = lex.get(w) or []
        rec = {"cbn": w, "df_cbn": d, "df_jav": dfc.get(w, 0), "df_idn": dfi.get(w, 0),
               "idn_gloss": gloss[0] if gloss else None}
        # THE INDONESIAN SCREEN. A word as common in Indonesian as in Cirebonese is an
        # Indonesian word this corpus happens to contain, not a Cirebonese marker.
        rate_c = (d + 0.5) / (nt + 1)
        rate_i = (dfi.get(w, 0) + 0.5) / (ni + 1)
        if rate_i * 4 >= rate_c:
            rejected_as_indonesian.append(w)
            continue
        cands.append(rec)
    cands.sort(key=lambda r: -r["df_cbn"])
    return cands[:top], rejected_as_indonesian


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=40000,
                    help="max docs read per corpus")
    ap.add_argument("--ratio", type=float, default=8.0,
                    help="smoothed df ratio for calling an entry one-sided")
    ap.add_argument("--min-df", type=float, default=0.002,
                    help="minimum document rate to call an entry attested")
    ap.add_argument("--top", type=int, default=120)
    a = ap.parse_args()

    res = {"exp": "phase55_lexicon_audit",
           "params": {"limit": a.limit, "ratio": a.ratio, "min_df": a.min_df}}

    cls_cbn, lex_cbn, dft_c, nt_c, dfc_c, nc_c = audit_lang("cirebonese", LANGS["cirebonese"], a, res)
    cls_ban, lex_ban, _, _, _, _ = audit_lang("balinese", LANGS["balinese"], a, res)

    print("\n=== falsification test: cleaned s_lexicon vs the judge (balinese) ===", flush=True)
    balinese_falsification(cls_ban, lex_ban, res)

    # phase53 spot-checked four Javanese forms and found them all in the Cirebonese
    # lexicon. Recording where the full audit places them keeps that claim checkable.
    res["phase53_spotcheck"] = {
        w: {"in_lexicon": w in lex_cbn, "class": cls_cbn.get(w),
            "df_cbn": dft_c.get(w, 0), "df_jav": dfc_c.get(w, 0)}
        for w in ("menyang", "babagan", "maneh", "menehi")}

    dfi, ni = doc_freq([LANGS["cirebonese"]["second_screen"]], a.limit)
    fw, rej = cbn_function_words(cls_cbn, dft_c, nt_c, dfc_c, nc_c, lex_cbn, dfi, ni, a.top)
    FW_OUT.write_text(json.dumps(
        {"exp": "phase55_cbn_function_words",
         "source": ("phase55 lexicon audit: target_only against Javanese, then screened "
                    "against real Indonesian, ranked by real-cbn document frequency"),
         "n": len(fw), "rejected_as_indonesian": sorted(rej)[:200],
         "candidates": fw}, indent=2, ensure_ascii=False))
    res["cbn_function_word_candidates"] = {
        "n": len(fw), "n_rejected_as_indonesian": len(rej), "written_to": str(FW_OUT),
        "top30": [r["cbn"] for r in fw[:30]]}
    print(f"\n  {len(fw)} closed-class candidates after the Indonesian screen "
          f"({len(rej)} rejected as Indonesian) -> {FW_OUT.name}", flush=True)
    print("  top 30: " + ", ".join(r["cbn"] for r in fw[:30]), flush=True)

    OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print("\nPHASE55 COMPLETE")


if __name__ == "__main__":
    main()
