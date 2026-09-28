#!/usr/bin/env python
"""S2.18 -- real_v4 mono corpora: paragraph dedup, chunk-level religious labels, capped.

real_v3 (dataset/cpt/<lang>_real_v3_*) is left untouched. Its `religious_flag` is a
document-level regex, and on these languages it is wrong in the direction that hurts most:

  * it keys on Islamic vocabulary (nabi, rasul, Allah Ta'ala, Musa, Sulaiman), which is
    everyday cultural language in Acehnese and Minangkabau, not a register skew;
  * one flag covers a whole document, so two hits in a 3,500-char web page flag all of it;
  * among the largest flagged min documents are a Minangkabau dictionary (650K chars), a
    kaba/pantun collection (343K) and tambo history (190K) -- native literature that a
    cap on the flag would delete, while the actual skew (whole Bible translations, some
    present twice across HPLT and fineweb-2) sits beside them.

So v4 works on chunks, not documents, and separates Christian/Bible text from Islamic text:

  chunk  v3 train+val -> paragraph-level exact dedup across sources (repeated verses,
         boilerplate, Wikipedia copied inside web pages) -> ~1.5K-char chunks on
         paragraph boundaries -> a broad, high-recall keyword prefilter
  label  the local VLM server labels every prefiltered chunk, plus a random sample of
         chunks the prefilter passed over (to measure its recall)
  build  cap per class, write capped train/val AND the full annotated chunk table, so
         the cap can be re-tuned without relabelling

    python -m scaleres.dataprep.build_real_v4 chunk --langs min ace bug
    python -m scaleres.dataprep.build_real_v4 label --langs min ace bug --workers 4
    python -m scaleres.dataprep.build_real_v4 build --langs min ace bug
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CPT = ROOT / "dataset/cpt"
WORK = ROOT / "dataset/clean"
RESULTS = ROOT / "autoresearch/experiments/results"

# Paragraph dedup keeps the first copy, so sources are visited best-first.
PROVENANCE_PRIORITY = ["human_native", "human_translation_ind", "human_translation_eng",
                       "wikipedia", "aggregate", "web", "fineweb_translations", "unknown"]
MIN_DEDUP_CHARS = 30       # shorter lines ("Caliak pulo", headers) repeat legitimately
CHUNK_TARGET = 1500
CHUNK_MAX = 2500

# High recall on purpose: this only decides what the model reads. Indonesian plus the
# Minangkabau / Acehnese / Buginese spellings seen in the flagged samples.
RELIGIOUS_WORDS = r"""
allah allataala alla?h?ta'?ala tuhan tuhanta po\s?teu\s?allah puang\s?allataala saddae dewata
yesus yesus yesus isa\s?almasih almasih mesias kristus kristu nabi rasul rasulullah
musa daud ibrahim abraham ishak yakub yusuf sulaiman salomo nuh adam hawa firaun farao
israel israil yerusalem yahudi farisi petrus paulus yohanes injil taurat zabur kitab
surga sarugo syuruga seuruga neraka naraka dosa doso pahala malaikat malaikaik setan
syaitan setan iblis jin doa do'a du'a sembahyang sumbayang seumayang salat shalat solat
sholat masjid musajik mesjid meunasah surau gereja greja jemaat iman umat ummat quran
qur'an alquran ayat hadis hadits hadith sunnah tafsir khutbah ceramah dakwah zakat
puasa ramadan ramadhan lebaran haji umrah ulama ustadz ustaz tengku teungku imam kiai
kyai syariat syariaik akhirat kiamat baptis salib paskah natal rohul roh
""".split()
PREFILTER = re.compile(r"\b(" + "|".join(RELIGIOUS_WORDS) + r")\b", re.I)
VERSE_LINE = re.compile(r"^\s*\d{1,3}\s*[A-ZÀ-ÿ\"'“]", re.M)
VERSE_REF = re.compile(r"\b\d{1,3}:\d{1,3}\b")


def norm_para(p: str) -> str:
    p = unicodedata.normalize("NFKC", p).lower()
    p = re.sub(r"^\s*[\d:.\-]+\s*", "", p)          # verse / list numbers differ between copies
    p = re.sub(r"[^\w\s]", "", p)
    return " ".join(p.split())


def h64(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little")


def chunks_of(paras: list[str]) -> list[str]:
    out, buf = [], []
    size = 0
    for p in paras:
        if buf and size + len(p) > CHUNK_MAX:
            out.append("\n".join(buf)); buf, size = [], 0
        buf.append(p); size += len(p) + 1
        if size >= CHUNK_TARGET:
            out.append("\n".join(buf)); buf, size = [], 0
    if buf:
        out.append("\n".join(buf))
    return out


def lang_dir(lang: str) -> Path:
    d = WORK / lang / "real_v4"
    d.mkdir(parents=True, exist_ok=True)
    return d


VAL_SHARE = 0.05


def load_v3_docs(lang: str) -> list:
    """(split, index, row) for every v3 document. Languages that never got a real_v3 --
    mak, whose whole corpus is 119 documents -- are read from dataset/clean/<lang>/mono.jsonl
    instead, with a seeded val split and no provenance or v3 flag to inherit."""
    from datasets import load_from_disk
    docs = []
    if (CPT / f"{lang}_real_v3_train").exists():
        for split in ("train", "val"):
            ds = load_from_disk(str(CPT / f"{lang}_real_v3_{split}"))
            for i, r in enumerate(ds):
                docs.append((split, i, r))
        return docs
    mono = WORK / lang / "mono.jsonl"
    if not mono.exists():
        raise SystemExit(f"{lang}: neither {CPT}/{lang}_real_v3_train nor {mono}")
    rows = [json.loads(l) for l in open(mono, encoding="utf-8")]
    rng = random.Random(0)
    n = {"train": 0, "val": 0}
    for r in rows:
        split = "val" if rng.random() < VAL_SHARE else "train"
        r = {**r, "provenance": r.get("provenance", "web"), "religious_flag": r.get("religious_flag", False)}
        docs.append((split, n[split], r))
        n[split] += 1
    return docs


def stage_chunk(lang: str) -> dict:
    docs = load_v3_docs(lang)
    rank = {p: k for k, p in enumerate(PROVENANCE_PRIORITY)}
    # train before val, so a paragraph shared by both is removed from val (no leakage)
    order = sorted(range(len(docs)), key=lambda k: (docs[k][0] != "train",
                                                    rank.get(docs[k][2]["provenance"], 99), k))
    seen: set[int] = set()
    st = defaultdict(Counter)
    out_path = lang_dir(lang) / "chunks.jsonl"
    n_chunks = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for k in order:
            split, i, r = docs[k]
            s = st[r["source"]]
            s["docs"] += 1
            s["chars_in"] += len(r["text"])
            kept = []
            for p in r["text"].split("\n"):
                if not p.strip():
                    continue
                n = norm_para(p)
                if len(n) >= MIN_DEDUP_CHARS:
                    key = h64(n)
                    if key in seen:
                        s["para_dupe"] += 1
                        s["chars_dupe"] += len(p)
                        continue
                    seen.add(key)
                kept.append(p)
            for ci, c in enumerate(chunks_of(kept)):
                hits = len(PREFILTER.findall(c))
                verses = len(VERSE_LINE.findall(c)) + len(VERSE_REF.findall(c))
                f.write(json.dumps({
                    "chunk_id": f"{split}-{i}-{ci}", "split": split, "doc": i, "chunk": ci,
                    "source": r["source"], "provenance": r["provenance"],
                    "v3_religious_flag": r["religious_flag"], "text": c, "n_chars": len(c),
                    "kw_hits": hits, "verse_marks": verses,
                    "prefilter": hits >= 1 or verses >= 2}, ensure_ascii=False) + "\n")
                n_chunks += 1
                s["chunks"] += 1
                s["chars_out"] += len(c)
                s["prefilter_chunks"] += hits >= 1 or verses >= 2
    tot = {k: sum(v[k] for v in st.values()) for k in
           ("docs", "chars_in", "chars_dupe", "chars_out", "chunks", "prefilter_chunks")}
    rep = {"lang": lang, "chunks": n_chunks, **tot,
           "dupe_char_share": round(tot["chars_dupe"] / max(tot["chars_in"], 1), 4),
           "prefilter_share": round(tot["prefilter_chunks"] / max(n_chunks, 1), 4),
           "by_source": {k: dict(v) for k, v in sorted(st.items(), key=lambda kv: -kv[1]["chars_in"])}}
    (lang_dir(lang) / "chunk_report.json").write_text(json.dumps(rep, indent=1))
    print(f"{lang}: {tot['docs']:,} docs {tot['chars_in']/1e6:.1f}MB -> dedup drops "
          f"{tot['chars_dupe']/1e6:.1f}MB ({100*rep['dupe_char_share']:.1f}%) -> {n_chunks:,} chunks, "
          f"prefilter {tot['prefilter_chunks']:,} ({100*rep['prefilter_share']:.1f}%)")
    for src, v in list(rep["by_source"].items())[:8]:
        print(f"   {src:32s} in {v['chars_in']/1e6:6.1f}MB  dupe {100*v.get('chars_dupe',0)/max(v['chars_in'],1):5.1f}%"
              f"  chunks {v.get('chunks',0):7,}  prefilter {100*v.get('prefilter_chunks',0)/max(v.get('chunks',1),1):5.1f}%")
    return rep


LABELS = ["bible", "christian", "islamic", "other_religious", "culture_mention", "secular"]
LABEL_PROMPT = """You are classifying text passages written in {language} (a regional language of Indonesia; passages may also contain some Indonesian or English).

For EACH numbered passage, choose exactly one label:
- bible: text of the Christian Bible or a translation of it (Old or New Testament narrative, verses, genealogies, gospels, psalms), even without verse numbers
- christian: other Christian religious content (sermon, hymn, prayer, church teaching or news, devotional)
- islamic: Islamic religious content itself (Quran or hadith text or translation, tafsir, sermon/khutbah, prayer, religious instruction, fiqh, stories of prophets told as religious teaching)
- other_religious: religious or devotional content of another religion
- culture_mention: secular text (news, history, biography, literature, folk tales, pantun, customs, place or event description, dictionary) that only mentions religion, religious people, places or holidays
- secular: no religious content

Judge what the passage IS, not which words it contains: a history of a mosque or a news report about Eid is culture_mention; a Bible chapter is bible even if it only names places.

Answer with one line per passage, in order, formatted exactly as `N=label`, and nothing else.

{items}"""
LANGUAGE_NAME = {"min": "Minangkabau", "ace": "Acehnese", "bug": "Buginese", "mak": "Makassarese"}
ITEM_CHARS = 1200          # enough to recognise a register; a chunk's middle adds little
GROUP_ITEMS = 12
GROUP_CHARS = 4000
AUDIT_PER_LANG = 500       # non-prefiltered chunks labelled too, to measure prefilter recall


def excerpt(t: str) -> str:
    t = " ".join(t.split())
    return t if len(t) <= ITEM_CHARS else t[:ITEM_CHARS - 250] + " ... " + t[-240:]


def parse_labels(raw: str, n: int) -> list[str] | None:
    got = {}
    for m in re.finditer(r"^\s*(\d{1,2})\s*[=:.)-]\s*([a-z_]+)", raw, re.M | re.I):
        k, lab = int(m.group(1)), m.group(2).lower()
        if 1 <= k <= n and lab in LABELS:
            got[k] = lab
    return [got[k] for k in range(1, n + 1)] if len(got) == n else None


def stage_label(lang: str, workers: int) -> None:
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from scaleres.dataprep.ocr_dictionary import call
    d = lang_dir(lang)
    out = d / "labels.jsonl"
    done = set()
    if out.exists():
        with open(out, encoding="utf-8") as f:
            done = {json.loads(l)["chunk_id"] for l in f if l.strip()}
    todo, rest = [], []
    with open(d / "chunks.jsonl", encoding="utf-8") as f:
        for l in f:
            r = json.loads(l)
            (todo if r["prefilter"] else rest).append(
                {"chunk_id": r["chunk_id"], "text": r["text"], "n_chars": r["n_chars"]})
    # char-weighted sample of what the prefilter skipped: recall is what matters for a cap
    rng = random.Random(0)
    audit = rng.choices(rest, weights=[r["n_chars"] for r in rest], k=AUDIT_PER_LANG) if rest else []
    audit_ids = {r["chunk_id"] for r in audit}
    items = [dict(r, audit=False) for r in todo] + \
            [dict(r, audit=True) for r in {r["chunk_id"]: r for r in audit}.values()]
    items = [r for r in items if r["chunk_id"] not in done]
    groups, cur, size = [], [], 0
    for r in items:
        e = excerpt(r["text"])
        if cur and (len(cur) >= GROUP_ITEMS or size + len(e) > GROUP_CHARS):
            groups.append(cur); cur, size = [], 0
        cur.append((r, e)); size += len(e)
    if cur:
        groups.append(cur)
    print(f"{lang}: {len(todo):,} prefiltered + {len(audit_ids)} audit chunks; "
          f"{len(done):,} already labelled; {len(groups):,} calls to make", flush=True)

    def run(group):
        body = "\n\n".join(f"[{k}]\n{e}" for k, (_, e) in enumerate(group, 1))
        prompt = LABEL_PROMPT.format(language=LANGUAGE_NAME[lang], items=body)
        for attempt in range(3):
            raw, _u, _f = call([{"role": "user", "content": prompt}], 20 * len(group) + 40)
            labs = parse_labels(raw, len(group))
            if labs:
                return group, labs
        if len(group) > 1:                       # a stubborn group: label items one by one
            labs = []
            for r, e in group:
                labs.extend(run([(r, e)])[1])
            return group, labs
        return group, ["unparsed"]

    t0, n = datetime.now(), 0
    with open(out, "a", encoding="utf-8") as f, ThreadPoolExecutor(workers) as ex:
        for fut in as_completed([ex.submit(run, g) for g in groups]):
            group, labs = fut.result()
            for (r, _), lab in zip(group, labs):
                f.write(json.dumps({"chunk_id": r["chunk_id"], "label": lab, "audit": r["audit"]}) + "\n")
            f.flush()
            n += 1
            if n % 200 == 0 or n == len(groups):
                rate = (datetime.now() - t0).total_seconds() / n
                print(f"  {lang} {n:,}/{len(groups):,} calls, {rate:.1f}s/call, "
                      f"ETA {rate * (len(groups) - n) / 3600:.1f}h", flush=True)


RELIGIOUS = {"bible": "christian", "christian": "christian", "islamic": "islamic",
             "other_religious": "other_religious"}
# Share of the FINAL corpus's characters each group may occupy. Christian/Bible text is
# held lowest: in these languages it is almost entirely translated scripture, a register
# the eval floors (FLORES+, NusaX) never test. Islamic religious text is native writing
# in Acehnese and Minangkabau, so it keeps more room. Culture_mention is never capped.
DEFAULT_CAPS = {"christian": 0.03, "islamic": 0.10, "other_religious": 0.01}


def solve_caps(avail: dict, secular: int, caps: dict) -> dict:
    """Chars to keep per capped group so each is <= its share of the final total."""
    keep = dict(avail)
    for _ in range(100):
        total = secular + sum(keep.values())
        new = {g: min(avail[g], int(caps[g] * total)) for g in avail}
        if new == keep:
            break
        keep = new
    return keep


MIN_VOCAB = 0.25
# Second-stage screen. The keyword prefilter only reaches ~12-15% of chunks and the
# char-weighted audit still finds 1.3% (min) to 7.7% (ace) religious chars among what it
# skipped, which is more than the christian cap itself. Labelling the rest with the model
# would be ~6K more calls, so a char n-gram classifier trained on the model's own labels
# scores it instead: on the held-out audit chunks (a sample of exactly that skipped
# population) it gets the group right for 90% (ace), 95% (bug) and 98% (min) of them, and
# recovers ~84% of the christian chars the model had found there. Its false positives cost
# some secular text to the cap (ace 6.7% of secular audit chunks), which is the cheaper error.
CLF_NGRAMS = (3, 5)
CLF_FEATURES = 200_000
# The classifier is only trusted when it passes its own audit. mak's labels are 90%
# religious, so its classifier called EVERY secular audit chunk religious (accuracy 0.48,
# false-positive share 1.0) and the cap then deleted most of the corpus. A classifier that
# fails these is discarded and only the model's own labels are used.
CLF_MIN_ACCURACY = 0.85
CLF_MAX_FALSE_POSITIVE = 0.10
JUNK_SOURCES_NOTE = ("GlotLID reads romanised Korean as Acehnese -- 20% of the ace corpus chars were "
                     "K-pop lyric transliterations, English makeup keyword spam, OCR-mangled German "
                     "and Dutch listings, mostly from KoPI-NLLB and goldfish fish-food.")


def target_vocabulary(lang: str) -> set | None:
    """Dictionary headwords + tokens seen twice in the human-tier parallel targets. None when
    there is no parallel set to build it from, in which case no junk screen runs."""
    from collections import Counter as C
    from datasets import load_from_disk
    from scaleres.dataprep.qc_parallel import PAR, load_dict, toks
    if not (PAR / f"{lang}_v1").exists():
        return None
    _, heads = load_dict(lang)
    df = load_from_disk(str(PAR / f"{lang}_v1")).select_columns(["tier", "tgt_text"]).to_pandas()
    human = df[df.tier == "human"].tgt_text
    return heads | {w for w, c in C(t for x in human for t in set(toks(x))).items() if c >= 2}


def classify_unlabelled(rows: list, labels: dict, audit: dict) -> dict:
    """Fit on the model-labelled chunks, predict the group of every chunk the prefilter
    skipped. Returns the audit-sample report."""
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    fit = [r for r in rows if r["chunk_id"] in labels and r["chunk_id"] not in audit
           and r["label"] in LABELS]
    todo = [r for r in rows if not r["prefilter"] and r["chunk_id"] not in labels]
    if len(fit) < 500 or not todo:
        return None
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=CLF_NGRAMS, min_df=3,
                          max_features=CLF_FEATURES, sublinear_tf=True)
    X = vec.fit_transform([r["text"] for r in fit])
    y = [RELIGIOUS.get(r["label"], "none") for r in fit]
    clf = LogisticRegression(max_iter=3000, C=2).fit(X, y)
    for r, g in zip(todo, clf.predict(vec.transform([r["text"] for r in todo]))):
        r["group"] = g
        r["label"] = f"clf_{g}"
    check = [r for r in rows if r["chunk_id"] in audit]
    rep = {"applied": True}
    if check:
        truth = np.array([RELIGIOUS.get(audit[r["chunk_id"]], "none") for r in check])
        pred = clf.predict(vec.transform([r["text"] for r in check]))
        rep |= {"n": len(check), "group_accuracy": round(float((pred == truth).mean()), 3),
               "religious_char_recall": round(float(
                   sum(r["n_chars"] for r, t, p in zip(check, truth, pred) if t != "none" and p != "none")
                   / max(sum(r["n_chars"] for r, t in zip(check, truth) if t != "none"), 1)), 3),
               "false_positive_share_of_secular": round(float(
                   ((pred != "none") & (truth == "none")).sum() / max((truth == "none").sum(), 1)), 3)}
        if rep["group_accuracy"] < CLF_MIN_ACCURACY or rep["false_positive_share_of_secular"] > CLF_MAX_FALSE_POSITIVE:
            for r in todo:                      # undo: fall back to the model's labels alone
                r["group"] = "none"
                r["label"] = "not_prefiltered"
            rep["applied"] = False
            rep["why_not"] = (f"failed its audit (accuracy {rep['group_accuracy']} < {CLF_MIN_ACCURACY} or "
                              f"false positives {rep['false_positive_share_of_secular']} > {CLF_MAX_FALSE_POSITIVE}); "
                              "the prefilter-skipped mass keeps no religious group and is NOT capped")
    return rep


def stage_build(lang: str, caps: dict = DEFAULT_CAPS, out_version: str = "v5") -> dict:
    from datasets import Dataset
    from scaleres.dataprep.qc_parallel import toks
    d = lang_dir(lang)
    labels = {}
    audit = {}
    with open(d / "labels.jsonl", encoding="utf-8") as f:
        for l in f:
            r = json.loads(l)
            labels[r["chunk_id"]] = r["label"]
            if r.get("audit"):
                audit[r["chunk_id"]] = r["label"]
    rows = []
    with open(d / "chunks.jsonl", encoding="utf-8") as f:
        for l in f:
            r = json.loads(l)
            if r["prefilter"]:
                r["label"] = labels.get(r["chunk_id"], "unlabelled")
            else:
                r["label"] = labels.get(r["chunk_id"], "not_prefiltered")
            r["group"] = RELIGIOUS.get(r["label"], "none")
            rows.append(r)
    # Not-the-language screen. The corpora passed a GlotLID document screen, but it reads
    # romanised Korean as Acehnese, so a fifth of the ace chars were lyrics, keyword spam
    # and mangled German. Chunks whose tokens are mostly outside the target vocabulary are
    # dropped BEFORE the caps, so the religious shares are shares of real target-language text.
    all_rows = rows
    vocab = target_vocabulary(lang)
    junk_by_source = defaultdict(lambda: [0, 0])
    for r in rows:
        tt = toks(r["text"]) if vocab is not None else []
        r["vocab_rate"] = round(sum(w in vocab for w in tt) / len(tt), 3) if tt else None
        r["junk"] = bool(tt) and r["vocab_rate"] < MIN_VOCAB
        acc = junk_by_source[r["source"]]
        acc[0] += r["n_chars"]
        acc[1] += r["n_chars"] * r["junk"]
    rows = [r for r in rows if not r["junk"]] if vocab is not None else rows

    # Independent off-language screen (S2.25). vocab_rate cannot separate romanised Korean from
    # Acehnese -- they share their most frequent syllables (geu, nan, nal, han, neo, neun, eun),
    # so Korean lyrics score ~0.30 against MIN_VOCAB 0.25 and every surviving Korean chunk sat
    # at or just above the cut. Marker screens are validated on gold text first and a screen
    # that flags too much of it is not applied, so this can only remove what it can identify.
    from scaleres.dataprep.screen_offlanguage import flag as offlang_flag, screens_for
    screens = screens_for(lang)
    offlang_by_source = defaultdict(lambda: [0, 0])
    offlang_chars = Counter()
    for r in rows:
        c = offlang_flag(r["text"], screens) if screens else None
        r["off_language"] = c
        acc = offlang_by_source[r["source"]]
        acc[0] += r["n_chars"]
        if c:
            acc[1] += r["n_chars"]
            offlang_chars[c] += r["n_chars"]
    offlang_in = sum(v[0] for v in offlang_by_source.values())
    rows = [r for r in rows if not r["off_language"]]

    clf_rep = classify_unlabelled(rows, labels, audit)
    missing = sum(r["label"] in ("unlabelled", "unparsed") for r in rows if r["prefilter"])
    if missing:
        raise SystemExit(f"{lang}: {missing:,} prefiltered chunks have no label -- run `label` to completion first")

    # recall of the prefilter, from the char-weighted audit of what it skipped; junk chunks
    # are excluded because the labeller guesses "bible" on unreadable text
    kept_ids = {r["chunk_id"] for r in rows}
    audit = {k: v for k, v in audit.items() if k in kept_ids}
    rel_audit = sum(RELIGIOUS.get(v) is not None for v in audit.values())
    skipped_chars = sum(r["n_chars"] for r in rows if not r["prefilter"])
    est_missed = skipped_chars * rel_audit / max(len(audit), 1)

    avail = {g: sum(r["n_chars"] for r in rows if r["group"] == g) for g in caps}
    secular = sum(r["n_chars"] for r in rows if r["group"] == "none")
    keep_chars = solve_caps(avail, secular, caps)
    rng = random.Random(0)
    for g in caps:
        members = [r for r in rows if r["group"] == g]
        rng.shuffle(members)
        budget = keep_chars[g]
        for r in members:
            r["keep"] = budget >= r["n_chars"]
            if r["keep"]:
                budget -= r["n_chars"]
    for r in rows:
        r.setdefault("keep", True)

    # consecutive kept chunks of one v3 document stay one document
    docs = {"train": [], "val": []}
    cur, cur_key = [], None
    def flush():
        if cur:
            text = "\n".join(c["text"] for c in cur)
            by_label = Counter()
            for c in cur:
                by_label[c["label"]] += c["n_chars"]
            docs[cur[0]["split"]].append({
                "text": text, "source": cur[0]["source"], "provenance": cur[0]["provenance"],
                "lang": lang, "n_chars": len(text), "v3_doc": f"{cur[0]['split']}-{cur[0]['doc']}",
                "religious_label": by_label.most_common(1)[0][0]})
    for r in sorted(rows, key=lambda r: (r["split"], r["doc"], r["chunk"])):
        key = (r["split"], r["doc"])
        if not r["keep"] or key != cur_key:
            flush(); cur = []
        cur_key = key
        if r["keep"]:
            cur.append(r)
    flush()
    for split, ds_rows in docs.items():
        Dataset.from_list(ds_rows).save_to_disk(str(CPT / f"{lang}_real_{out_version}_{split}"))
    ann_cols = ["chunk_id", "split", "doc", "chunk", "source", "provenance", "text", "n_chars",
                "kw_hits", "verse_marks", "prefilter", "v3_religious_flag", "label", "group",
                "vocab_rate", "junk", "off_language", "keep"]
    Dataset.from_list([{c: r.get(c) for c in ann_cols} for r in all_rows]).save_to_disk(
        str(d / f"annotated_{out_version}"))

    tot_in = sum(r["n_chars"] for r in rows)
    tot_out = sum(r["n_chars"] for r in rows if r["keep"])
    share = lambda sel, tot: round(sum(r["n_chars"] for r in rows if sel(r)) / max(tot, 1), 4)
    rep = {
        "exp": f"S2.18_real_{out_version}", "lang": lang, "caps": caps,
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "chars_after_dedup": tot_in, "chars_out": tot_out,
        "docs_out": {k: len(v) for k, v in docs.items()},
        "share_before": {g: share(lambda r, g=g: r["group"] == g, tot_in) for g in caps},
        "share_after": {g: share(lambda r, g=g: r["group"] == g and r["keep"], tot_out) for g in caps},
        "culture_mention_share": share(lambda r: r["label"] == "culture_mention", tot_in),
        "v3_flag_share": share(lambda r: r["v3_religious_flag"], tot_in),
        "v3_flag_vs_labels": {lab: n for lab, n in Counter(
            r["label"] for r in rows if r["v3_religious_flag"] and r["prefilter"]).most_common()},
        "prefilter_audit": {"n": len(audit), "religious": rel_audit,
                            "est_missed_religious_char_share": round(est_missed / max(tot_in, 1), 4)},
        "labels": dict(Counter(r["label"] for r in rows if r["prefilter"])),
        "classifier_screen": clf_rep,
        "classifier_labels": dict(Counter(r["label"] for r in rows if r["label"].startswith("clf_"))),
        "junk_screen": None if vocab is None else {
            "min_vocab_rate": MIN_VOCAB, "note": JUNK_SOURCES_NOTE,
            "chars_in": sum(v[0] for v in junk_by_source.values()),
            "junk_chars": sum(v[1] for v in junk_by_source.values()),
            "junk_char_share": round(sum(v[1] for v in junk_by_source.values())
                                     / max(sum(v[0] for v in junk_by_source.values()), 1), 4),
            "by_source": {k: round(v[1] / v[0], 4) for k, v in
                          sorted(junk_by_source.items(), key=lambda kv: -kv[1][1])}},
        "offlanguage_screen": {
            "note": "S2.25 marker screens, applied after the vocabulary screen and before the caps",
            "screens": {c: {"markers": len(s["markers"]), **s["validation"]}
                        for c, s in screens.items()},
            "chars_in": offlang_in,
            "off_language_chars": sum(offlang_chars.values()),
            "off_language_char_share": round(sum(offlang_chars.values()) / max(offlang_in, 1), 4),
            "by_contaminant": {c: {"chars": n, "share": round(n / max(offlang_in, 1), 4)}
                               for c, n in offlang_chars.most_common()},
            "by_source": {k: round(v[1] / v[0], 4) for k, v in
                          sorted(offlang_by_source.items(), key=lambda kv: -kv[1][1]) if v[0]}},
    }
    (RESULTS / f"S2_18_real_{out_version}_{lang}.json").write_text(json.dumps(rep, indent=1))
    print(f"{lang}: {tot_in/1e6:.1f}MB -> {tot_out/1e6:.1f}MB  before {rep['share_before']}  "
          f"after {rep['share_after']}  culture_mention {rep['culture_mention_share']}  "
          f"prefilter audit {rel_audit}/{len(audit)} religious  "
          f"junk {rep['junk_screen'] and rep['junk_screen']['junk_char_share']}")
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["chunk", "label", "build"])
    ap.add_argument("--langs", nargs="+", default=["min", "ace", "bug"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--caps", type=json.loads, default=None,
                    help='e.g. \'{"christian": 0.03, "islamic": 0.10, "other_religious": 0.01}\'')
    ap.add_argument("--out-version", default="v5",
                    help="corpus version to write; earlier versions are never overwritten")
    a = ap.parse_args()
    for lang in a.langs:
        if a.stage == "chunk":
            stage_chunk(lang)
        elif a.stage == "label":
            stage_label(lang, a.workers)
        else:
            stage_build(lang, a.caps or DEFAULT_CAPS, a.out_version)


if __name__ == "__main__":
    main()
