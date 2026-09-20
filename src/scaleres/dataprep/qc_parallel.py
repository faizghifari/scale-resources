#!/usr/bin/env python
"""S2.19 -- quality signals and a filtered v2 for the combined parallel sets.

The mined tier is most of ace_v1 (413K of 426K pairs, NLLB) and it passed GlotLID and
LASER >= 1.06, yet a read of pairs across LASER bands found the target side French
("tres peu sale"), unrecognisable ("Roo seuk dee lae pook"), or a Bible verse paired
with a regional HIV regulation -- including in the 1.12-1.16 band. LASER alone cannot
gate this language, so each pair gets signals that do not depend on the same encoder:

  dict_cov      share of source words that have a dictionary entry whose target-language
                equivalent actually appears in the target (the dictionaries built in
                S2.15-S2.17: 72K ace<->ind/eng pairs). None when < 2 source words have
                an entry -- too little evidence either way.
  tgt_vocab     share of target tokens that are known target-language vocabulary
                (dictionary headwords + frequent tokens of the human-tier targets)
  tgt_src_vocab share of target tokens that are source-language vocabulary and NOT
                target vocabulary -- an untranslated copy
  copy_jaccard  token Jaccard of source and target
  num_ok        the digit sequences in source and target agree

    python -m scaleres.dataprep.qc_parallel signals --lang ace
    python -m scaleres.dataprep.qc_parallel judge   --lang min --sample 4000 --audit 300
    python -m scaleres.dataprep.qc_parallel build   --lang ace

`--audit N` also judges N pairs of every non-mined tier plus N human pairs with their
targets shuffled (known-bad), into <lang>_v1_qc_judge_audit.jsonl: the judge's hit rate on
known-good and known-bad pairs says how far its labels can be trusted for that language.
"""
from __future__ import annotations

import argparse
import time
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PAR = ROOT / "dataset/parallel/combined"
DICT = ROOT / "dataset/dict"
RESULTS = ROOT / "autoresearch/experiments/results"
TOK = re.compile(r"[a-z]{3,}")
NUM = re.compile(r"\d+")
MIN_DICT_WORDS = 2
STOP = set("""yang dan dengan untuk tidak adalah akan dari pada dalam atau kepada oleh ini itu
ada juga bisa dapat harus telah sudah akan lebih para the and for with that this from are was
were have has had not but you your they their them his her its our who which what when""".split())


def fold(s: str) -> str:
    """Strip diacritics and apostrophes: the dictionary spells talö, NLLB text often talo."""
    s = unicodedata.normalize("NFKD", s.lower())
    return "".join(ch for ch in s if not unicodedata.combining(ch)).replace("'", "").replace("’", "")


def toks(s: str) -> list[str]:
    return TOK.findall(fold(s))


def load_dict(lang: str):
    """src word -> set of single-token target equivalents, per source language."""
    fwd = {"ind": defaultdict(set), "eng": defaultdict(set)}
    heads = Counter()
    with open(DICT / lang / "combined_v1.jsonl", encoding="utf-8") as f:
        for l in f:
            r = json.loads(l)
            h = toks(r["headword"])
            heads.update(h)
            sl = r.get("translation_lang")
            if sl not in fwd:
                continue
            for piece in re.split(r"[,;/]", r["translation"]):
                w = toks(piece)
                if len(w) == 1 and w[0] not in STOP:
                    fwd[sl][w[0]].update(h)
    return fwd, set(heads)


def signals(lang: str) -> None:
    import numpy as np
    import pandas as pd
    from datasets import load_from_disk
    ds = load_from_disk(str(PAR / f"{lang}_v1"))
    df = ds.to_pandas()
    fwd, heads = load_dict(lang)
    # vocabulary of the trusted tiers, target side and source side
    human = df[df.tier.isin(["human", "human_unverified"])]
    tgt_v = Counter(t for x in human.tgt_text for t in set(toks(x)))
    tgt_vocab = heads | {w for w, c in tgt_v.items() if c >= 2}
    src_v = Counter(t for x in df.src_text.sample(min(len(df), 200_000), random_state=0) for t in set(toks(x)))
    src_vocab = {w for w, c in src_v.items() if c >= 20} - tgt_vocab

    out = defaultdict(list)
    for s, t, sl in zip(df.src_text, df.tgt_text, df.src_lang):
        st, tt = toks(s), toks(t)
        tset = set(tt)
        with_entry = [w for w in set(st) if w not in STOP and w in fwd.get(sl, {})]
        hit = sum(1 for w in with_entry if fwd[sl][w] & tset)
        out["n_dict_words"].append(len(with_entry))
        out["dict_cov"].append(hit / len(with_entry) if len(with_entry) >= MIN_DICT_WORDS else np.nan)
        out["tgt_vocab"].append(sum(w in tgt_vocab for w in tt) / len(tt) if tt else np.nan)
        out["tgt_src_vocab"].append(sum(w in src_vocab for w in tt) / len(tt) if tt else np.nan)
        ss = set(st)
        out["copy_jaccard"].append(len(ss & tset) / len(ss | tset) if ss | tset else 0.0)
        out["num_ok"].append(sorted(NUM.findall(s)) == sorted(NUM.findall(t)))
    sig = pd.DataFrame(out)
    sig["row"] = np.arange(len(df))
    path = PAR / f"{lang}_v1_qc_signals.parquet"
    sig.to_parquet(path)
    full = pd.concat([df[["tier", "source", "config", "src_lang", "laser_score"]], sig], axis=1)
    g = full.groupby(["tier", "config"]).agg(
        n=("row", "size"), dict_cov=("dict_cov", "median"), dict_cov_na=("dict_cov", lambda x: x.isna().mean()),
        tgt_vocab=("tgt_vocab", "median"), tgt_src_vocab=("tgt_src_vocab", "median"),
        copy=("copy_jaccard", "median"), num_ok=("num_ok", "mean"))
    print(g.round(3).to_string())
    print(f"wrote {path}")


JUDGE_PROMPT = """Each numbered item pairs a SOURCE sentence (Indonesian or English) with a CANDIDATE that is supposed to be its translation into {language} (a regional language of Indonesia). A glossary gives {gloss_lang} meanings for {language} words found in the candidate.

Label each item:
- good: the candidate is {language} and conveys the same meaning as the source
- partial: the candidate is {language} and clearly about the same content, but loose, incomplete or with a wrong detail
- bad: different meaning, a different verse or sentence on a similar topic, a mismatched name/place/number, or the candidate is not {language} (Indonesian copy, English, Korean, Vietnamese, French, gibberish)

Answer one line per item, exactly `N=label`, nothing else.

{items}"""
LANGUAGE_NAME = {"ace": "Acehnese", "min": "Minangkabau", "bug": "Buginese", "mak": "Makassarese"}
JUDGE_GROUP = 10           # the size validated against hand judgements (S2.19 notes)
# Buginese has only 2.2K Indonesian dictionary glosses against 5.6K English ones
GLOSS_LANGS = {"bug": ("ind", "eng")}


def load_gloss(lang: str) -> dict:
    """Target-language word -> up to two short Indonesian glosses, for the judge prompt."""
    gloss = defaultdict(list)
    with open(DICT / lang / "combined_v1.jsonl", encoding="utf-8") as f:
        for l in f:
            r = json.loads(l)
            h = toks(r["headword"])
            if len(h) == 1 and r["translation_lang"] in GLOSS_LANGS.get(lang, ("ind",)) and len(r["translation"]) <= 25 \
                    and len(gloss[h[0]]) < 2:
                gloss[h[0]].append(r["translation"])
    return gloss


def judge_prompt(lang: str, pairs: list[tuple[str, str]], gloss: dict) -> str:
    items = []
    for k, (s, t) in enumerate(pairs, 1):
        g = [f"{w}={'/'.join(gloss[w])}" for w in dict.fromkeys(toks(t)) if w in gloss][:12]
        items.append(f"[{k}]\nSOURCE: {s[:300]}\nCANDIDATE: {t[:300]}\nGLOSSARY: {'; '.join(g) or '-'}")
    gloss_lang = "Indonesian or English" if "eng" in GLOSS_LANGS.get(lang, ()) else "Indonesian"
    return JUDGE_PROMPT.format(language=LANGUAGE_NAME[lang], gloss_lang=gloss_lang, items="\n\n".join(items))


def parse_judgements(raw: str, n: int) -> list[str] | None:
    labs = {int(a): b for a, b in re.findall(r"^\s*(\d+)\s*=\s*(good|partial|bad)", raw, re.M)}
    return [labs[k] for k in range(1, n + 1)] if len(labs) == n and all(k in labs for k in range(1, n + 1)) else None


def pre_drop(sig, src_lang):
    """Pairs the judge never needs to see. On 80 hand-judged mined ace pairs this removed
    15, of which 1 was usable (a partial) and 0 were faithful translations; on the full
    mined tier it removes about half."""
    return ((src_lang == "ind") & (sig.dict_cov == 0)) | (sig.tgt_vocab < 0.3)


def judge(lang: str, workers: int, sample: int | None = None, audit: int = 0) -> None:
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import pandas as pd
    from datasets import load_from_disk
    from scaleres.dataprep.ocr_dictionary import call
    ds = load_from_disk(str(PAR / f"{lang}_v1"))
    meta = ds.select_columns(["tier", "src_lang"]).to_pandas()
    sig = pd.read_parquet(PAR / f"{lang}_v1_qc_signals.parquet")
    todo = meta.index[(meta.tier == "mined") & ~pre_drop(sig, meta.src_lang)].tolist()
    if sample:
        # Judging every survivor is ~23M prompt tokens (~a day on the local server) for a
        # judge that is only ~56% precise, so a seeded sample trains a cheap classifier instead.
        import random
        todo = sorted(random.Random(0).sample(todo, min(sample, len(todo))))
    import random
    out = PAR / f"{lang}_v1_qc_judge.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(l)["row"] for l in open(out, encoding="utf-8") if l.strip()}
    todo = [i for i in todo if i not in done]
    gloss = load_gloss(lang)
    # audit items are (kind, row, target row): target row != row only for shuffled pairs
    audit_items = []
    if audit:
        rng = random.Random(1)
        for tier in sorted(set(meta.tier) - {"mined"}):
            rows = meta.index[meta.tier == tier].tolist()
            audit_items += [(tier, i, i) for i in rng.sample(rows, min(audit, len(rows)))]
        # pre-dropped mined pairs: the pre-drop rule was validated on ace only
        dropped = meta.index[(meta.tier == "mined") & pre_drop(sig, meta.src_lang)].tolist()
        audit_items += [("mined_pre_dropped", i, i) for i in rng.sample(dropped, min(audit, len(dropped)))]
        human = meta.index[meta.tier == "human"].tolist()
        a, b = rng.sample(human, audit), rng.sample(human, audit)
        audit_items += [("shuffled", i, j) for i, j in zip(a, b) if i != j]
        aout = PAR / f"{lang}_v1_qc_judge_audit.jsonl"
        if aout.exists():
            adone = {(r["kind"], r["row"]) for r in map(json.loads, open(aout, encoding="utf-8"))}
            audit_items = [x for x in audit_items if (x[0], x[1]) not in adone]
        agroups = [audit_items[i:i + JUDGE_GROUP] for i in range(0, len(audit_items), JUDGE_GROUP)]
        print(f"{lang}: audit {len(audit_items):,} pairs, {len(agroups):,} calls", flush=True)

        def run_audit(items):
            prompt = judge_prompt(lang, [(ds[i]["src_text"], ds[j]["tgt_text"]) for _, i, j in items], gloss)
            for _ in range(3):
                labs = parse_judgements(call([{"role": "user", "content": prompt}], 20 * len(items) + 40)[0], len(items))
                if labs:
                    return items, labs
            return items, ["unparsed"] * len(items)

        with open(aout, "a", encoding="utf-8") as f, ThreadPoolExecutor(workers) as ex:
            for fut in as_completed([ex.submit(run_audit, g) for g in agroups]):
                items, labs = fut.result()
                for (kind, i, j), lab in zip(items, labs):
                    f.write(json.dumps({"kind": kind, "row": i, "tgt_row": j, "judge": lab}) + "\n")
                f.flush()

    def run(rows):
        prompt = judge_prompt(lang, [(ds[i]["src_text"], ds[i]["tgt_text"]) for i in rows], gloss)
        for _ in range(3):
            raw, _u, _f = call([{"role": "user", "content": prompt}], 20 * len(rows) + 40)
            labs = {int(a): b for a, b in re.findall(r"^\s*(\d+)\s*=\s*(good|partial|bad)", raw, re.M)}
            if len(labs) == len(rows):
                return rows, [labs[k] for k in range(1, len(rows) + 1)]
        return rows, ["unparsed"] * len(rows)

    groups = [todo[i:i + JUDGE_GROUP] for i in range(0, len(todo), JUDGE_GROUP)]
    print(f"{lang}: judging {len(todo):,} mined pairs that survive the pre-drop, "
          f"{len(done):,} done, {len(groups):,} calls", flush=True)
    t0, n = time.time(), 0
    with open(out, "a", encoding="utf-8") as f, ThreadPoolExecutor(workers) as ex:
        for fut in as_completed([ex.submit(run, g) for g in groups]):
            rows, labs = fut.result()
            for i, lab in zip(rows, labs):
                f.write(json.dumps({"row": i, "judge": lab}) + "\n")
            f.flush()
            n += 1
            if n % 500 == 0 or n == len(groups):
                rate = (time.time() - t0) / n
                print(f"  {n:,}/{len(groups):,} calls {rate:.1f}s/call ETA {rate*(len(groups)-n)/3600:.1f}h", flush=True)


BIBLE = re.compile(r"\b\d{1,3}:\d{1,3}\b|^\s*\d{1,3}\s*[A-ZÀ-ÿ\"“]|\b(TUHAN|Israel|Yerusalem|Musa|Daud|Yesus|Isa Almasih|"
                   r"Almaseh|Po teu Allah|Allataala)\b")
# Added for min/bug (English-source Buginese mining is KJV-like); ace_v2 was built without
# them, so they apply only to other languages and ace stays reproducible.
BIBLE_EXTRA = re.compile(r"\b(PUWANGNGE|Puwang Allataala|Isa Almasi|LORD|Jesus|Jerusalem|thee|thou|thy|unto|hath)\b")
GOLD = None                # hand judgements, optional: path to a csv with columns index,j (G/P/B)


def features(df, sig, lang="ace"):
    import numpy as np
    import pandas as pd
    ls, lt = df.src_text.str.len(), df.tgt_text.str.len()
    return pd.DataFrame({
        "ind": (df.src_lang == "ind").astype(int),
        "dict_cov": sig.dict_cov.fillna(-1), "dict_na": sig.dict_cov.isna().astype(int),
        "n_dict_words": sig.n_dict_words, "tgt_vocab": sig.tgt_vocab.fillna(0),
        "tgt_src_vocab": sig.tgt_src_vocab.fillna(0), "copy": sig.copy_jaccard,
        "num_ok": sig.num_ok.astype(int), "laser": df.laser_score.fillna(0),
        "log_len_src": np.log1p(ls), "log_len_tgt": np.log1p(lt), "len_ratio": lt / ls.clip(lower=1),
        "bible_src": bible_like(df.src_text, lang).astype(int),
        "bible_tgt": bible_like(df.tgt_text, lang).astype(int)})


def bible_like(text, lang):
    hit = text.str.contains(BIBLE)
    return hit if lang == "ace" else hit | text.str.contains(BIBLE_EXTRA)


USABLE_MIN = 0.80          # CV judge-usable precision a register's kept set must reach
MIN_REGISTER_LABELS = 200
THRESHOLDS = [round(0.05 * k, 2) for k in range(1, 19)]


def judge_unverified(lang: str, workers: int) -> None:
    """Judge EVERY human_unverified pair. The S2.19 audit found these tiers are mostly
    sentence-misaligned book corpora (min NusaBukuMT 56% good, Exqrch id_min 6%, bug
    korpus-nusantara wajo/kelolao 2%), small enough to judge in full."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from datasets import load_from_disk
    from scaleres.dataprep.ocr_dictionary import call
    ds = load_from_disk(str(PAR / f"{lang}_v1"))
    tier = ds["tier"]
    out = PAR / f"{lang}_v1_qc_judge_unverified.jsonl"
    done = {json.loads(l)["row"] for l in open(out, encoding="utf-8")} if out.exists() else set()
    todo = [i for i, t in enumerate(tier) if t == "human_unverified" and i not in done]
    gloss = load_gloss(lang)

    def run(rows):
        prompt = judge_prompt(lang, [(ds[i]["src_text"], ds[i]["tgt_text"]) for i in rows], gloss)
        for _ in range(3):
            labs = parse_judgements(call([{"role": "user", "content": prompt}], 20 * len(rows) + 40)[0], len(rows))
            if labs:
                return rows, labs
        return rows, ["unparsed"] * len(rows)

    groups = [todo[i:i + JUDGE_GROUP] for i in range(0, len(todo), JUDGE_GROUP)]
    print(f"{lang}: judging {len(todo):,} human_unverified pairs, {len(groups):,} calls", flush=True)
    with open(out, "a", encoding="utf-8") as f, ThreadPoolExecutor(workers) as ex:
        for fut in as_completed([ex.submit(run, g) for g in groups]):
            rows, labs = fut.result()
            for i, lab in zip(rows, labs):
                f.write(json.dumps({"row": i, "judge": lab}) + "\n")
            f.flush()


def build(lang: str, gold: str | None = None, out_version: str = "v2", usable_min: float = USABLE_MIN) -> None:
    import numpy as np
    import pandas as pd
    from datasets import Dataset, load_from_disk
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.metrics import roc_auc_score
    ds = load_from_disk(str(PAR / f"{lang}_v1"))
    df = ds.to_pandas()
    sig = pd.read_parquet(PAR / f"{lang}_v1_qc_signals.parquet")
    X = features(df, sig, lang)
    mined = (df.tier == "mined").to_numpy()
    dropped = (mined & pre_drop(sig, df.src_lang).to_numpy())
    judged = pd.Series("", index=df.index)
    for l in open(PAR / f"{lang}_v1_qc_judge.jsonl", encoding="utf-8"):
        r = json.loads(l)
        judged[r["row"]] = r["judge"]
    bible = (X.bible_src.astype(bool) | X.bible_tgt.astype(bool)).to_numpy()
    all_lab = judged[judged.isin(["good", "partial", "bad"])]
    # Mined NLLB rows are stored sorted by LASER score, so unshuffled CV folds are LASER
    # bands with different base rates: the S2.19 ace build reported non-Bible AUC 0.60
    # (and bug came out at 0.34) purely from that. Shuffled folds give 0.77-0.84.
    # Each register (Bible-like / general) gets its own classifier -- one fit on both
    # learns "Bible -> good" -- and its own threshold: the lowest whose CV judge-usable
    # precision reaches USABLE_MIN. A register with too few labels or no such threshold
    # is excluded.
    p = np.zeros(len(df))
    keep_mined = np.zeros(len(df), bool)
    registers = {}
    for name, reg in (("mined_bible", bible), ("mined_general", ~bible)):
        lab = all_lab[reg[all_lab.index]]
        info = {"n_labels": int(len(lab)), "label_counts": lab.value_counts().to_dict(),
                "survivors": int((mined & ~dropped & reg).sum())}
        registers[name] = info
        if len(lab) < MIN_REGISTER_LABELS:
            info["decision"] = "excluded: too few judge labels"
            continue
        y = (lab == "good").astype(int).to_numpy()
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)
        cv = cross_val_predict(clf, X.loc[lab.index], y, method="predict_proba",
                               cv=StratifiedKFold(5, shuffle=True, random_state=0))[:, 1]
        usable = lab.isin(["good", "partial"]).to_numpy()
        curve = []
        for t in THRESHOLDS:
            sel = cv >= t
            if sel.sum() < 20:
                break
            curve.append({"threshold": t, "kept_share": round(float(sel.mean()), 3),
                          "good": round(float(y[sel].mean()), 3), "usable": round(float(usable[sel].mean()), 3)})
        info.update({"cv_auc_good": round(float(roc_auc_score(y, cv)), 3), "cv_curve": curve})
        ok = [c for c in curve if c["usable"] >= usable_min]
        if not ok:
            info["decision"] = f"excluded: no threshold reaches usable >= {usable_min}"
            continue
        t = ok[0]["threshold"]
        clf.fit(X.loc[lab.index], y)
        cand = mined & ~dropped & reg
        p[cand] = clf.predict_proba(X[cand])[:, 1]
        keep_mined |= cand & (p >= t)
        info.update({"threshold": t, "kept": int((cand & (p >= t)).sum()), "decision": "kept above threshold",
                     "expected_good": ok[0]["good"], "expected_usable": ok[0]["usable"]})

    unverified = (df.tier == "human_unverified").to_numpy()
    uv_judge = pd.Series("", index=df.index)
    uv_path = PAR / f"{lang}_v1_qc_judge_unverified.jsonl"
    if uv_path.exists():
        for l in open(uv_path, encoding="utf-8"):
            r = json.loads(l)
            uv_judge[r["row"]] = r["judge"]
        missing = int((unverified & (uv_judge == "").to_numpy()).sum())
        if missing:
            raise SystemExit(f"{lang}: {missing} human_unverified pairs not judged yet")
        keep_uv = uv_judge.isin(["good", "partial"]).to_numpy()
    else:
        keep_uv = np.ones(len(df), bool)       # ace: the kamus examples, extracted and checked in S2.17
    keep = np.where(mined, keep_mined, np.where(unverified, keep_uv, True))

    gold_rep = None
    if gold:
        g = pd.read_csv(gold, keep_default_na=False)
        idx = g["index"].astype(int).to_numpy()
        sel = keep[idx]
        ok = g.j.isin(["G", "P"]).to_numpy()
        gold_rep = {"n": len(g), "kept": int(sel.sum()),
                    "kept_usable_precision": round(float(ok[sel].mean()), 3) if sel.any() else None,
                    "usable_recall": round(float((ok & sel).sum() / max(ok.sum(), 1)), 3),
                    "faithful_recall": round(float(((g.j == "G").to_numpy() & sel).sum() / max((g.j == "G").sum(), 1)), 3),
                    "note": "stratified sample, 8 pairs per (src_lang, dict_cov bin): NOT population-weighted"}

    audit = None
    a_path = PAR / f"{lang}_v1_qc_judge_audit.jsonl"
    if a_path.exists():
        a = pd.read_json(a_path, lines=True)
        audit = {k: v.judge.value_counts().to_dict() for k, v in a.groupby("kind")}

    ann = df.copy()
    for c in ["dict_cov", "n_dict_words", "tgt_vocab", "tgt_src_vocab", "copy_jaccard", "num_ok"]:
        ann[c] = sig[c]
    ann["pre_drop"] = dropped
    ann["judge"] = judged.where(judged != "", uv_judge)
    ann["p_good"] = p
    ann["keep"] = keep
    ann["bible_like"] = bible
    Dataset.from_pandas(ann, preserve_index=False).save_to_disk(str(PAR / f"{lang}_{out_version}_annotated"))
    # p_good travels with the kept rows so a mix can tighten the threshold without refitting
    out = df[keep].copy()
    out["p_good"] = p[keep]
    out.loc[(out.tier == "mined") & bible[keep], "tier"] = "mined_bible"
    out.loc[out.tier == "mined", "tier"] = "mined_general"
    Dataset.from_pandas(out, preserve_index=False).save_to_disk(str(PAR / f"{lang}_{out_version}"))

    rep = {"exp": "S2.19_qc_parallel", "lang": lang, "version": out_version, "v1_rows": len(df),
           "out_rows": int(keep.sum()), "usable_min": usable_min,
           "mined_in": int(mined.sum()), "mined_pre_dropped": int(dropped.sum()),
           "mined_kept": int((mined & keep).sum()), "registers": registers,
           "human_unverified": {"in": int(unverified.sum()), "kept": int((unverified & keep).sum()),
                                "judge": uv_judge[unverified].value_counts().to_dict() if uv_path.exists() else None},
           "judge_audit": audit, "gold_check": gold_rep,
           "tiers_out": out.tier.value_counts().to_dict(),
           "by_source_out": out.groupby(["tier", "source"]).size().rename("n").reset_index().to_dict("records")}
    name = "" if out_version == "v2" else f"_{out_version}"
    (RESULTS / f"S2_19_qc_parallel_{lang}{name}.json").write_text(json.dumps(rep, indent=1, default=int))
    print(json.dumps({k: rep[k] for k in ["lang", "out_rows", "mined_kept", "human_unverified", "tiers_out"]}, indent=1, default=int))
    for k, v in registers.items():
        print(k, {x: v.get(x) for x in ["n_labels", "survivors", "cv_auc_good", "threshold", "kept", "expected_good", "expected_usable", "decision"]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["signals", "judge", "judge_unverified", "build"])
    ap.add_argument("--lang", default="ace")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--audit", type=int, default=0, help="also judge N pairs per non-mined tier + N shuffled")
    ap.add_argument("--gold", default=None, help="csv of hand judgements (index, j in G/P/B)")
    ap.add_argument("--usable-min", type=float, default=USABLE_MIN)
    ap.add_argument("--out-version", default="v2", help="output name; ace_v2 is the S2.19 Bible-only build")
    a = ap.parse_args()
    if a.stage == "signals":
        signals(a.lang)
    elif a.stage == "judge":
        judge(a.lang, a.workers, a.sample, a.audit)
    elif a.stage == "judge_unverified":
        judge_unverified(a.lang, a.workers)
    else:
        build(a.lang, a.gold, a.out_version, a.usable_min)


if __name__ == "__main__":
    main()
