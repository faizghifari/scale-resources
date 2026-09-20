#!/usr/bin/env python
"""S2.21 -- is the Aya MT task data (lowres_aya_mt_unchecked, ~4.0M rows each for ace and
min) worth keeping?

Every row is an English task set pushed through NLLB, prompt and response translated
separately. A read of rows per subset shows failure modes NLLB is known for: <unk>
tokens, repetition loops ("kapalo kapalo kapalo ..."), list markers hallucinated into
place names (ace "c) Meulaboh", "Nyan Nyan" for a yes/no answer), song and film titles
translated word by word, Indonesian left in the prompt. So each row gets cheap signals,
and a seeded per-subset sample goes to the local judge to measure how much is usable.

    signals   every row: vocabulary shares, <unk>, repetition, duplicates -> <lang>_qc_signals.parquet
    judge     SAMPLE_PER_SUBSET rows per subset -> <lang>_qc_judge.jsonl (row, lang_label, quality)
    report    per-subset rates and how well the signals predict the judge -> S2_21_qc_aya_mt_<lang>.json
    build     drop weak subsets, <unk>, loops, hallucinated list markers -> lowres_aya_mt_v1/<lang>
              (+ lowres_aya_mt_v1_annotated/<lang> with keep/drop_reason; the unchecked pool stays)

    python -m scaleres.dataprep.qc_aya_mt signals --lang ace
    python -m scaleres.dataprep.qc_aya_mt judge   --lang ace
    python -m scaleres.dataprep.qc_aya_mt report  --lang ace
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import Counter

from scaleres.dataprep.qc_parallel import LANGUAGE_NAME, PAR, RESULTS, ROOT, load_dict, load_gloss, toks

AYA = ROOT / "dataset/midtraining/lowres_aya_mt_unchecked"
SAMPLE_PER_SUBSET = 40
GROUP = 5
CLIP = 500


def vocabularies(lang: str):
    """Target vocabulary (dictionary headwords + tokens seen twice in human-tier targets) and
    Indonesian-only / English-only vocabularies from the parallel sources."""
    from datasets import load_from_disk
    _, heads = load_dict(lang)
    df = load_from_disk(str(PAR / f"{lang}_v1")).select_columns(["tier", "src_lang", "src_text", "tgt_text"]).to_pandas()
    human = df[df.tier.isin(["human", "human_unverified"])]
    tgt = heads | {w for w, c in Counter(t for x in human.tgt_text for t in set(toks(x))).items() if c >= 2}
    out = {"tgt": tgt}
    for sl in ("ind", "eng"):
        src = df[df.src_lang == sl].src_text
        src = src.sample(min(len(src), 200_000), random_state=0)
        out[sl] = {w for w, c in Counter(t for x in src for t in set(toks(x))).items() if c >= 20} - tgt
    return out


def rep3(tt: list[str]) -> float:
    """Share of word 3-grams that repeat an earlier one: 0 for normal text, near 1 for a loop."""
    if len(tt) < 6:
        return 0.0
    grams = list(zip(tt, tt[1:], tt[2:]))
    return 1 - len(set(grams)) / len(grams)


def signals(lang: str, procs: int) -> None:
    import pandas as pd
    from datasets import load_from_disk
    ds = load_from_disk(str(AYA / lang))
    voc = vocabularies(lang)

    def f(batch):
        o = {k: [] for k in ["p_len", "r_len", "p_tgt", "r_tgt", "p_ind", "r_ind", "p_eng", "r_eng",
                             "unk", "p_rep", "r_rep", "r_distinct"]}
        for p, r in zip(batch["prompt"], batch["response"]):
            o["p_len"].append(len(p)); o["r_len"].append(len(r))
            o["unk"].append("<unk>" in p or "<unk>" in r)
            for side, text in (("p", p), ("r", r)):
                tt = toks(text)
                n = max(len(tt), 1)
                o[f"{side}_tgt"].append(sum(w in voc["tgt"] for w in tt) / n if tt else None)
                o[f"{side}_ind"].append(sum(w in voc["ind"] for w in tt) / n if tt else None)
                o[f"{side}_eng"].append(sum(w in voc["eng"] for w in tt) / n if tt else None)
                o[f"{side}_rep"].append(rep3(tt))
                if side == "r":
                    o["r_distinct"].append(len(set(tt)) / n if tt else None)
        return o

    sig = ds.map(f, batched=True, batch_size=2000, num_proc=procs,
                 remove_columns=ds.column_names, desc=f"{lang} signals").to_pandas()
    meta = ds.select_columns(["subset", "prompt", "response"]).to_pandas()
    sig.insert(0, "subset", meta.subset)
    sig["r_dup"] = meta.groupby("response").response.transform("size").astype("int32")
    sig["pr_dup"] = meta.groupby(["prompt", "response"]).response.transform("size").astype("int32")
    del meta
    path = AYA / f"{lang}_qc_signals.parquet"
    sig.to_parquet(path)
    g = sig.groupby("subset").agg(n=("r_len", "size"), r_len=("r_len", "median"), p_tgt=("p_tgt", "median"),
                                  r_tgt=("r_tgt", "median"), p_ind=("p_ind", "mean"), r_ind=("r_ind", "mean"),
                                  unk=("unk", "mean"), r_rep=("r_rep", "mean"),
                                  r_dup_gt1=("r_dup", lambda x: (x > 1).mean()))
    print(g.round(3).sort_values("n", ascending=False).to_string())
    print(f"wrote {path}")


JUDGE_PROMPT = """Each numbered item is an instruction-tuning example (a PROMPT and a RESPONSE) that was machine-translated from English into {language} (a regional language of Indonesia). A glossary gives Indonesian meanings for {language} words found in the item.

For each item give two labels.
Language of the item: target ({language}), indonesian (mostly Indonesian), mixed (large parts in both, or English left in), other.
Quality:
- good: prompt and response are understandable, the response is a sensible answer or continuation of the prompt; small wording slips are fine
- flawed: understandable and on task, but with clear defects: untranslated fragments, several wrong words, an odd or doubtful short answer, <unk> tokens
- broken: cannot be understood, repeated word loops, garbled numbering or options, the response does not fit the prompt, names or titles translated into nonsense, or a yes/no/option answer that no longer says which option

Answer one line per item, exactly `N=language,quality`, nothing else.

{items}"""
JUDGE_LINE = re.compile(r"^\s*\[?(\d+)\]?\s*=\s*(target|indonesian|mixed|other)\s*,\s*(good|flawed|broken)", re.M)


def judge_prompt(lang: str, rows: list[dict], gloss: dict) -> str:
    items = []
    for k, r in enumerate(rows, 1):
        g = [f"{w}={'/'.join(gloss[w])}" for w in dict.fromkeys(toks(r["prompt"][:CLIP] + " " + r["response"][:CLIP]))
             if w in gloss][:15]
        items.append(f"[{k}]\nPROMPT: {r['prompt'][:CLIP]}\nRESPONSE: {r['response'][:CLIP]}\nGLOSSARY: {'; '.join(g) or '-'}")
    return JUDGE_PROMPT.format(language=LANGUAGE_NAME[lang], items="\n\n".join(items))


def sample_rows(lang: str, per_subset: int) -> list[int]:
    from datasets import load_from_disk
    sub = load_from_disk(str(AYA / lang)).select_columns(["subset"]).to_pandas().subset
    rng = random.Random(0)
    rows = []
    for s, idx in sorted(sub.groupby(sub).groups.items()):
        rows += rng.sample(list(idx), min(per_subset, len(idx)))
    return sorted(rows)


def judge(lang: str, workers: int, per_subset: int) -> None:
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from datasets import load_from_disk
    from scaleres.dataprep.ocr_dictionary import call
    ds = load_from_disk(str(AYA / lang))
    out = AYA / f"{lang}_qc_judge.jsonl"
    done = {json.loads(l)["row"] for l in open(out, encoding="utf-8")} if out.exists() else set()
    todo = [i for i in sample_rows(lang, per_subset) if i not in done]
    # mixed-subset groups: with one subset per call the judge gives every item the same label
    random.Random(0).shuffle(todo)
    gloss = load_gloss(lang)

    def run(rows):
        prompt = judge_prompt(lang, [ds[i] for i in rows], gloss)
        for _ in range(3):
            raw = call([{"role": "user", "content": prompt}], 20 * len(rows) + 40)[0]
            labs = {int(k): (a, b) for k, a, b in JUDGE_LINE.findall(raw)}
            if all(k in labs for k in range(1, len(rows) + 1)):
                return rows, [labs[k] for k in range(1, len(rows) + 1)]
        return rows, [("unparsed", "unparsed")] * len(rows)

    groups = [todo[i:i + GROUP] for i in range(0, len(todo), GROUP)]
    print(f"{lang}: judging {len(todo):,} Aya rows ({len(done):,} done), {len(groups):,} calls", flush=True)
    t0 = time.time()
    with open(out, "a", encoding="utf-8") as f, ThreadPoolExecutor(workers) as ex:
        for n, fut in enumerate(as_completed([ex.submit(run, g) for g in groups]), 1):
            rows, labs = fut.result()
            for i, (lg, q) in zip(rows, labs):
                f.write(json.dumps({"row": i, "lang_label": lg, "quality": q}) + "\n")
            f.flush()
            if n % 50 == 0 or n == len(groups):
                print(f"  {n}/{len(groups)} calls {(time.time() - t0) / n:.1f}s/call", flush=True)


FEATURES = ["p_len", "r_len", "p_tgt", "r_tgt", "p_ind", "r_ind", "p_eng", "r_eng", "unk", "p_rep", "r_rep",
            "r_distinct", "r_dup"]


def report(lang: str) -> None:
    """Per-subset judge rates, population-weighted by subset size, and whether the row
    signals can pick the good rows (shuffled-fold CV: rows are not in random order)."""
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    sig = pd.read_parquet(AYA / f"{lang}_qc_signals.parquet")
    j = pd.read_json(AYA / f"{lang}_qc_judge.jsonl", lines=True).drop_duplicates("row").set_index("row")
    j = j[j.quality != "unparsed"]
    lab = sig.loc[j.index].join(j)
    sizes = sig.subset.value_counts()
    per = {}
    for s, g in lab.groupby("subset"):
        q = g.quality.value_counts(normalize=True)
        per[s] = {"rows": int(sizes[s]), "judged": len(g), "good": round(float(q.get("good", 0)), 3),
                  "flawed": round(float(q.get("flawed", 0)), 3), "broken": round(float(q.get("broken", 0)), 3),
                  "lang_target": round(float((g.lang_label == "target").mean()), 3),
                  "est_good_rows": int(q.get("good", 0) * sizes[s]),
                  "unk_rate": round(float(sig.unk[sig.subset == s].mean()), 3)}
    w = pd.DataFrame(per).T
    pop = {k: round(float((w[k] * w.rows).sum() / w.rows.sum()), 3) for k in ["good", "flawed", "broken"]}
    X = pd.get_dummies(lab[FEATURES + ["subset"]], columns=["subset"]).astype(float)
    y = (lab.quality == "good").astype(int).to_numpy()
    cv = cross_val_predict(HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0), X, y,
                           cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    curve = []
    for t in (0.3, 0.4, 0.5, 0.6, 0.7):
        sel = cv >= t
        if sel.sum() >= 20:
            curve.append({"threshold": t, "kept_share": round(float(sel.mean()), 3), "good": round(float(y[sel].mean()), 3),
                          "broken": round(float((lab.quality.to_numpy()[sel] == "broken").mean()), 3)})
    rep = {"exp": "S2.21_qc_aya_mt", "lang": lang, "rows": len(sig), "judged": len(lab),
           "population_weighted": pop, "judge_lang_labels": lab.lang_label.value_counts().to_dict(),
           "signal_filter": {"cv_auc_good": round(float(roc_auc_score(y, cv)), 3), "curve": curve,
                             "note": "features: row signals + subset; unweighted judged sample (40 per subset)"},
           "per_subset": per}
    (RESULTS / f"S2_21_qc_aya_mt_{lang}.json").write_text(json.dumps(rep, indent=1, default=int))
    print(w.sort_values("rows", ascending=False).to_string())
    print(json.dumps({k: rep[k] for k in ["population_weighted", "judge_lang_labels", "signal_filter"]}, indent=1))


# Subset rule from the judged sample (~35-40 rows per subset, so +-15 points): drop a subset
# whose judge-good share is < 0.25 or broken share >= 0.15. Hand-checked 42 rows (ace 24,
# min 18): 62% exact agreement with the judge, one good/broken confusion.
SUBSET_MIN_GOOD = 0.25
SUBSET_MAX_BROKEN = 0.15
MAX_R_REP = 0.2
# list markers and option letters NLLB rewrote into words: "c) Meulaboh", "1. geunyang X",
# min "2. buah X", "6 buah.", "7. Langue"; flagged only when the prompt lacks the word
HALLUC = re.compile(r"\b(Meulaboh|geunyang|Limong|tanaman|buah|Langue|Langsung)\b")
INDONESIAN = re.compile(r"\b(yang|adalah|dengan|tidak|berikut|untuk)\b")


def build(lang: str, procs: int) -> None:
    import pandas as pd
    from datasets import load_from_disk
    ds = load_from_disk(str(AYA / lang))
    rep = json.loads((RESULTS / f"S2_21_qc_aya_mt_{lang}.json").read_text())
    per = rep["per_subset"]
    kept_subsets = {s for s, v in per.items() if v["good"] >= SUBSET_MIN_GOOD and v["broken"] < SUBSET_MAX_BROKEN}
    sig = pd.read_parquet(AYA / f"{lang}_qc_signals.parquet", columns=["unk", "r_rep"])
    good_est = {s: v["good"] for s, v in per.items()}

    def f(batch, idx):
        o = {"keep": [], "drop_reason": [], "subset_good_est": [], "prompt_indonesian": []}
        for i, sub, pr, r in zip(idx, batch["subset"], batch["prompt"], batch["response"]):
            h = HALLUC.search(r)
            reason = ("subset" if sub not in kept_subsets else "unk" if sig.unk.iat[i]
                      else "repetition" if sig.r_rep.iat[i] > MAX_R_REP
                      else "hallucinated_marker" if h and h.group(1) not in pr else "")
            o["keep"].append(reason == ""); o["drop_reason"].append(reason)
            o["subset_good_est"].append(good_est[sub])
            o["prompt_indonesian"].append(bool(INDONESIAN.search(pr)))
        return o

    ann = ds.map(f, batched=True, batch_size=5000, with_indices=True, num_proc=procs, desc=f"{lang} build")
    ann = ann.remove_columns([c for c in ["quality_flag"] if c in ann.column_names]).add_column(
        "quality_flag", ["mt_nllb_qc_v1"] * len(ann))
    ann.save_to_disk(str(AYA.parent / "lowres_aya_mt_v1_annotated" / lang))
    out = ann.filter(lambda k: k, input_columns="keep", num_proc=procs).remove_columns(["keep", "drop_reason"])
    out.save_to_disk(str(AYA.parent / "lowres_aya_mt_v1" / lang))
    meta = ann.select_columns(["subset", "drop_reason", "prompt_indonesian"]).to_pandas()
    rep["build"] = {"kept_subsets": sorted(kept_subsets), "rows_in": len(ann), "rows_out": len(out),
                    "drop_reasons": meta.drop_reason.value_counts().to_dict(),
                    "kept_by_subset": meta[meta.drop_reason == ""].subset.value_counts().to_dict(),
                    "kept_prompt_indonesian_share": round(float(meta[meta.drop_reason == ""].prompt_indonesian.mean()), 3),
                    "est_judge_good_share_kept": round(float(sum(per[s]["good"] * n for s, n in
                        meta[meta.drop_reason == ""].subset.value_counts().items()) / max(len(out), 1)), 3),
                    "rules": {"subset_min_good": SUBSET_MIN_GOOD, "subset_max_broken": SUBSET_MAX_BROKEN,
                              "max_r_rep": MAX_R_REP, "halluc": HALLUC.pattern}}
    (RESULTS / f"S2_21_qc_aya_mt_{lang}.json").write_text(json.dumps(rep, indent=1, default=int))
    print(json.dumps(rep["build"], indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["signals", "judge", "report", "build"])
    ap.add_argument("--lang", default="ace")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--per-subset", type=int, default=SAMPLE_PER_SUBSET)
    a = ap.parse_args()
    if a.stage == "signals":
        signals(a.lang, a.procs)
    elif a.stage == "judge":
        judge(a.lang, a.workers, a.per_subset)
    elif a.stage == "report":
        report(a.lang)
    else:
        build(a.lang, a.procs)


if __name__ == "__main__":
    main()
