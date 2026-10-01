#!/usr/bin/env python
"""S2.25 -- marker screens for contaminants the target-vocabulary screen cannot separate.

S2.18's vocabulary screen drops chunks whose tokens are mostly outside the target vocabulary.
On ace it removed three quarters of the romanised Korean (6.06% of real_v3 chars -> 1.59% of
real_v4) and then stopped, because romanised Korean shares its highest-frequency syllables
with Acehnese function words -- geu, nan, nal, han, neo, neun, eun, keu, hana, mot, man, sok,
mam, nun -- so K-pop lyric transliterations score ~0.30 vocab_rate against a 0.25 threshold.
Every Korean chunk that survived sits AT OR JUST ABOVE the cut (min 0.250, p10 0.250, median
0.300); they pile against the threshold rather than sneaking past it, so raising it would
delete real Acehnese before it deleted the lyrics. That collision is the same one that made
GlotLID read Korean as Acehnese in the first place, which is why vocab_rate is not an
independent check on it.

A marker screen is independent: closed-class words and high-frequency content words of the
CONTAMINANT language, which the target does not use. Markers the target itself uses are struck
automatically against its own trusted reference, and the screen is then applied only if it
flags (near) none of that language's gold text -- the same self-gating as the label
classifier's audit in build_real_v4. A screen that fails validation is reported and NOT applied.

Tokenisation is qc_parallel.toks (diacritics folded, >=3 chars) so a marker rate is directly
comparable with the vocab_rate it supplements; folding can only create collisions, and any
marker it causes to collide with the target is struck before the screen is used.

    python -m scaleres.dataprep.screen_offlanguage report --langs min ace bug mak ban cbn
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict

from scaleres.dataprep.qc_parallel import DICT, PAR, ROOT, toks

RESULTS = ROOT / "autoresearch/experiments/results"

MIN_TOKENS = 8          # shorter passages carry too little evidence either way
FLAG_RATE = 0.02        # marker share at which a passage is called the contaminant language
MAX_FPR = 0.005         # a screen flagging more gold text than this is not applied

# Hangul PRESENCE is not evidence: a genuine Minangkabau article on Sungkyunkwan University
# and a genuine Balinese one on Girl's Generation both quote the name in Hangul, and an early
# version of this screen dropped both. Only a passage substantially WRITTEN in Hangul counts.
HANGUL = re.compile(r"[가-힯ᄀ-ᇿ㄰-㆏]")
HANGUL_SHARE = 0.05

# --- contaminant marker sets -------------------------------------------------------------
# Korean was derived, not guessed: documents containing literal Hangul seeded a positive set,
# their Latin text was scored against trusted Acehnese by log-odds, and the result hand-filtered
# down to romanisation morphology (pronouns, particles, high-frequency content words). All
# pure-ASCII, since Acehnese orthography is heavy in e-diaeresis/acute and apostrophes.
MARKERS = {
    "korean": """
naega nareul naneun naege nae nal naui naye naegen nado naboda
neoreul neoneun neoui neowa nega niga neol neon neodo neoman neoye nege
geudae geudaega geudaereul geudaeneun geudael geudaero geudaeui
uri urin uriui uril neomu jigeum hamkke jeongmal annyeong saranghae saranghaetdeon
eotteoke eopseo eopsi isseo isseoyo isseul isseulkka gateun gatayo geureon geureoke geureohge
modeun dareun haneun ganeun inneun eomneun jageun areumdaun sojunghan saeroun
sarang sarangeul sarange sarangi maeum maeume maeumi mameun mameul mami mame
gaseum gaseumi gaseumsoge nunmul sesang sesangeul oneul oneuldo oneulttara haru haruga
hangsang eonjena ajik ajikdo ajigeun dasi jebal molla mothan malhae malhaji
bogo bwa bwado joeun jal jom jogeum neul nuga imi idaero hollo honja
hajiman geurigo geujeo geol geoya geonji ttaemune ttae ttara cheoeum cheoeumbuteo
yeogi yeope yeojeonhi seoro seororeul sigan siganeul sori moksori moksoriga
gireul georeo gyesok gyeote jeomjeom jeoldae gakkeum eolmana eotteon eoneusae
haeyo haedo hago haji doel doen doeeo dwae jul juneun deureo deul dul
bomyeon bomyeo boyeo boilkka baram barami bameul bami bam bit biga bichi bicheul
kkum kkumeul saram sarami sarameul geuriun geuriwo geuttae mwol mom sumi sum
yeppeo arayo alge algo aneun aesseo apeun""",
    # Dutch travel/hotel listings sit in the ace web sources next to genuine Acehnese pages
    # about the colonial period, so the markers avoid proper nouns and stick to function words.
    "dutch": """
het een van de en is niet met voor zijn worden aan bij uit naar door ook dat deze hebben
werd wordt kunt kunnen heeft zich onze meer over tussen tijdens waar hier zeer alle
bezienswaardigheden vlakbij hotels kamers ligging omgeving beoordelingen gasten prijzen
boeken nachten ontbijt gratis inclusief bekijk""",
    "german": """
der die das und ist nicht mit sich auf fuer ein eine den dem des auch werden wird bei aus
nach ueber haben sie ihre unsere sehr mehr zwischen waehrend hier alle kann koennen hat
sehenswuerdigkeiten unterkunft zimmer bewertungen gaeste preise buchen naechte fruehstueck""",
    # French and English are used by clean_residual (S2.28), not by the S2.25 build stage: the
    # min/bug parallel sets quote enough English and French titles that membership-striking
    # empties these lists, so S2.28 strikes by frequency and pairs them with target markers.
    "french": """
les des une est dans pour que qui pas sur avec par sont mais nous vous leur ces cette aux ont
ete etre plus tout comme elle ils fait peut aussi tres sans entre chez notre votre hotel
chambres reserver prix avis concessionnaire voir""",
    "english": """
the and that with for this are was were have has had not but from they you your will would
which their there been what when could more about also into than them only other some these
such very should our who how any just like out get new may after before most make time here
where why being those because through while between free online best buy shop price
review click please download""",
    # Furniture / interior / classifieds vocabulary, derived from the 10,868 ace_real_v7 passages
    # mentioning meuble/meubel: 8.5% of that corpus by chars was French and Dutch keyword spam
    # ("meuble tv scandinave salle de bain brico depot"). It carries no function words, so the
    # lists above miss it, and `meuble` itself cannot be a marker -- it is an ace dictionary
    # headword (meublè), which is also how the S2.18 vocabulary screen let the spam through.
    # clean_residual therefore strikes this list by usage FREQUENCY only, never by dictionary
    # membership, so `meuble` stays a marker unless genuine target text actually uses it.
    "commerce": """
meubles meubel meubels meubelen meubl meubs ameublement mobilier bois massif salle bain blanc
gris noir ikea conforama besta moderne cuisine garde rangement vasque lavabo magasin achat vente
industriel chene laque brico jardin vintage brut tiroir tiroirs bureau occasion idee deco teck
luxe appartement leroy merlin hifi hauteur baroque dangle dentree mobilier redoute contemporain
scandinave chambre buffet coiffeuse wenge merisier bahut peindre peinture verre louer vendre
cher ancien canape armoire etagere commode bibliotheque meubelenpollier innenarchitektur
kijiji meuble ordinateur dordinateur showroom palette tele design""",
}

# Which contaminants to screen for, per language. A contaminant is listed once it has been
# observed in that language's sources; screening for one that is absent costs only a report line.
CONTAMINANTS = {
    "ace": ["korean", "dutch", "german"],
    "min": ["korean"],
    "bug": ["korean"],
    "mak": ["korean"],
    "ban": ["korean"],
    "cbn": ["korean"],
}

# Gold text per language for the false-positive check. Eval sets are used HERE ONLY to measure
# this screen's false-positive rate -- never as vocabulary, never as training data.
GOLD = {
    "ace": [("hf", "dataset/eval/ace/ood_clean", "text")],
    "min": [("hf", "dataset/eval/min/ood_clean", "text")],
    "bug": [("hf", "dataset/eval/bug/ood_clean", "text")],
    "mak": [("parallel_human", "mak_v1", "tgt_text")],
    "ban": [("hf", "dataset/raw/ban/bali_udhr", None), ("hf", "dataset/raw/ban/bali_wiki", None)],
    "cbn": [("csv", "dataset/annotation/cbn_sample_300/cbn.csv", "cirebonese")],
}

# Extra trusted text for languages with no dictionary and no parallel set, used ONLY to strike
# markers the target legitimately uses. Without this, trusted_reference() came back empty for
# ban and cbn, nothing was struck, and Korean `sarang` ("love") flagged genuine Balinese
# beekeeping articles -- `sarang` is "nest" in Balinese and Indonesian. Same non-eval sources
# S2.22 trusted. A seeded STRIKE_SHARE of each is used here; the remainder stays for the
# false-positive check above, so striking and validation never read the same text.
TRUSTED_EXTRA = {
    "ban": [("hf", "dataset/raw/ban/bali_wiki", None), ("hf", "dataset/raw/ban/bali_udhr", None),
            ("hf", "dataset/raw/ban/bali_indonmt", None)],
    "cbn": [("csv", "dataset/annotation/cbn_sample_300/cbn.csv", "cirebonese")],
}
STRIKE_SHARE = 0.7
SEED = 0


def _load(sources: list) -> list:
    """Read a list of (kind, path, field) trusted/gold sources into a flat list of texts."""
    from datasets import load_from_disk
    out = []
    for kind, path, field in sources:
        if kind == "parallel_human":
            if not (PAR / path).exists():
                continue
            df = load_from_disk(str(PAR / path)).select_columns(["tier", field]).to_pandas()
            out += df[df.tier == "human"][field].dropna().tolist()
            continue
        p = ROOT / path
        if not p.exists():
            continue
        if kind == "csv":
            import pandas as pd
            out += pd.read_csv(p)[field].dropna().tolist()
        else:
            d = load_from_disk(str(p))
            col = field or ("text" if "text" in d.column_names else d.column_names[0])
            out += list(d[col])
    return out


def _extra_split(lang: str) -> tuple[list, list]:
    """(strike, validate) halves of TRUSTED_EXTRA, so the two uses never read the same text."""
    texts = _load(TRUSTED_EXTRA.get(lang, []))
    if not texts:
        return [], []
    random.Random(SEED).shuffle(texts)
    cut = int(len(texts) * STRIKE_SHARE)
    return texts[:cut], texts[cut:]


def trusted_reference(lang: str) -> set:
    """Tokens that genuinely belong to the target language: dictionary headwords, its human-tier
    parallel targets, and (for languages with neither) a share of its trusted raw corpora.
    Used to strike markers the target legitimately uses."""
    from datasets import load_from_disk
    ref = set()
    dict_path = DICT / lang / "combined_v1.jsonl"
    if dict_path.exists():
        with open(dict_path, encoding="utf-8") as f:
            for l in f:
                ref.update(toks(json.loads(l)["headword"]))
    p = PAR / f"{lang}_v1"
    if p.exists():
        df = load_from_disk(str(p)).select_columns(["tier", "tgt_text"]).to_pandas()
        ref.update(t for x in df[df.tier == "human"].tgt_text.dropna() for t in toks(x))
    strike, _ = _extra_split(lang)
    ref.update(t for x in strike for t in toks(x))
    return ref


def markers_for(lang: str, contaminant: str, ref: set | None = None) -> tuple[set, list]:
    """Marker set for `contaminant`, minus anything the target language legitimately uses."""
    if ref is None:
        ref = trusted_reference(lang)
    cand = {t for m in MARKERS[contaminant].split() for t in toks(m)}
    return {m for m in cand if m not in ref}, sorted(m for m in cand if m in ref)


def rate(text: str, markers: set) -> float | None:
    tt = toks(text)
    if len(tt) < MIN_TOKENS:
        return None
    return sum(w in markers for w in tt) / len(tt)


def gold_texts(lang: str) -> list:
    """Text the screen must NOT flag. For a language whose trusted corpora also supply the
    striking reference, this is the held-out remainder of them, never the striking half."""
    if lang in TRUSTED_EXTRA:
        return _extra_split(lang)[1]
    return _load(GOLD.get(lang, []))


def validate(lang: str, markers: set) -> dict:
    """False-positive rate on gold text. The screen is applied only if it stays under MAX_FPR."""
    scored = [r for r in (rate(t, markers) for t in gold_texts(lang)) if r is not None]
    if not scored:
        return {"gold_n": 0, "fpr": None, "usable": False,
                "why_not": "no gold text on disk to measure a false-positive rate"}
    fpr = sum(r >= FLAG_RATE for r in scored) / len(scored)
    rep = {"gold_n": len(scored), "gold_max_rate": round(max(scored), 4),
           "fpr": round(fpr, 5), "usable": fpr <= MAX_FPR}
    if not rep["usable"]:
        rep["why_not"] = f"flags {fpr:.2%} of gold {lang} text, above MAX_FPR {MAX_FPR:.2%}"
    return rep


def screens_for(lang: str) -> dict:
    """Validated screens for one language: {contaminant: {markers, struck, validation}}."""
    ref = trusted_reference(lang)
    out = {}
    for c in CONTAMINANTS.get(lang, []):
        mk, struck = markers_for(lang, c, ref)
        out[c] = {"markers": mk, "struck_collisions": struck, "validation": validate(lang, mk)}
    return out


def hangul_share(text: str) -> float:
    t = text or ""
    return len(HANGUL.findall(t)) / max(len(t), 1)


def flag(text: str, screens: dict) -> str | None:
    """Name of the contaminant language this passage is, or None. Only usable screens vote."""
    if hangul_share(text) >= HANGUL_SHARE:
        return "korean"
    best, best_r = None, FLAG_RATE
    for c, s in screens.items():
        if not s["validation"]["usable"]:
            continue
        r = rate(text, s["markers"])
        if r is not None and r >= best_r:
            best, best_r = c, r
    return best


# --- reporting ----------------------------------------------------------------------------
CORPORA = {
    "ace": ["dataset/cpt/ace_real_v4_train", "dataset/cpt/ace_real_v3_train"],
    "min": ["dataset/cpt/min_real_v4_train"],
    "bug": ["dataset/cpt/bug_real_v4_train"],
    "mak": ["dataset/clean/mak/mono.jsonl"],
    "ban": ["dataset/cpt/ban_clean_v6_train", "dataset/cpt/ban_hq_200k"],
    "cbn": ["dataset/cpt/cbn_clean_v3_train", "dataset/cpt/cbn_expanded_v4_train"],
}


def corpus_rows(path: str):
    from datasets import load_from_disk
    p = ROOT / path
    if p.suffix == ".jsonl":
        with open(p, encoding="utf-8") as f:
            for l in f:
                r = json.loads(l)
                yield r["text"], r.get("source", "?")
        return
    d = load_from_disk(str(p))
    src = d["source"] if "source" in d.column_names else ["?"] * len(d)
    for t, s in zip(d["text"], src):
        yield t, s


def report(langs: list[str]) -> None:
    out = {}
    for lang in langs:
        sc = screens_for(lang)
        rep = {"lang": lang, "flag_rate": FLAG_RATE, "max_fpr": MAX_FPR,
               "screens": {}, "corpora": {}}
        print(f"\n===== {lang}", flush=True)
        for c, s in sc.items():
            v = s["validation"]
            rep["screens"][c] = {"markers": len(s["markers"]), "struck": s["struck_collisions"], **v}
            print(f"  screen {c}: {len(s['markers'])} markers "
                  f"(struck {len(s['struck_collisions'])} used by {lang}); gold n={v['gold_n']}, "
                  f"fpr={v['fpr']}, usable={v['usable']}", flush=True)
        for path in CORPORA.get(lang, []):
            if not (ROOT / path).exists():
                print(f"  {path}: MISSING")
                continue
            tot = 0
            hit = defaultdict(lambda: [0, 0])
            bysrc = defaultdict(lambda: [0, 0])
            ex = defaultdict(list)
            for t, s in corpus_rows(path):
                tot += len(t)
                bysrc[s][0] += len(t)
                c = flag(t, sc)
                if c:
                    hit[c][0] += 1
                    hit[c][1] += len(t)
                    bysrc[s][1] += len(t)
                    if len(ex[c]) < 2:
                        ex[c].append(t[:110])
            rep["corpora"][path] = {
                "chars": tot,
                "flagged_char_share": round(sum(v[1] for v in hit.values()) / max(tot, 1), 4),
                "by_contaminant": {c: {"docs": v[0], "chars": v[1],
                                       "share": round(v[1] / max(tot, 1), 4)}
                                   for c, v in sorted(hit.items(), key=lambda kv: -kv[1][1])},
                "by_source": {k: round(v[1] / v[0], 4) for k, v in
                              sorted(bysrc.items(), key=lambda kv: -kv[1][1]) if v[0]},
                "examples": dict(ex)}
            print(f"  {path}: {tot/1e6:.1f}M chars, off-language "
                  f"{rep['corpora'][path]['flagged_char_share']:.2%}", flush=True)
            for c, v in rep["corpora"][path]["by_contaminant"].items():
                print(f"      {c}: {v['docs']:,} docs, {v['share']:.2%}", flush=True)
        out[lang] = rep
    path = RESULTS / "S2_25_offlanguage_markers.json"
    prev = json.loads(path.read_text()) if path.exists() else {}
    prev.update(out)
    path.write_text(json.dumps(prev, indent=1, ensure_ascii=False))
    print(f"\nwrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["report"])
    ap.add_argument("--langs", nargs="+", default=list(CONTAMINANTS))
    report(ap.parse_args().langs)


if __name__ == "__main__":
    main()
