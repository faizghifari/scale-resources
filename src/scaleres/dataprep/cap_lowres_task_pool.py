#!/usr/bin/env python
"""S2.20 -- lowres_task_v2: dedup and cap the templated rows of lowres_task_v1.

lowres_task_v1 is left untouched. Its Cendol-templated rows repeat the same content under
different prompt phrasings, and for min the repetition dominates:

  wikipedia_min            1,431,742 rows -> 232,997 distinct responses. One asteroid
                           stub response alone appears 102,822 times; 91% of distinct
                           responses are bot-written species/asteroid stubs.
  nusaparagraph_*          ~15 rows per paragraph (classify-it and write-one-like-it
                           prompts over the same text).

Rules, per language:
  wiki_t2t                 one row per distinct response (the prompt variants only
                           rephrase "explain X"); stub responses capped at
                           STUB_MAX_SHARE of the subset after dedup.
  everything else          at most PER_PAYLOAD rows per (subset, payload), preferring
                           distinct templates. The payload is the longest text among the
                           prompt lines and the response -- the paragraph, whether it is
                           the thing classified or the thing generated.
  human / llm_generated    exact (prompt, response) duplicates only.

Writes dataset/midtraining/lowres_task_v2/<lang> (kept rows) and
lowres_task_v2_annotated/<lang> (every v1 row, with keep / drop_reason / dup_group_size /
is_stub), so a different cap is a filter, not a rebuild.

    python -m scaleres.dataprep.cap_lowres_task_pool --langs min ban mak ace bug
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "dataset/midtraining/lowres_task_v1"
OUT = ROOT / "dataset/midtraining/lowres_task_v2"
ANN = ROOT / "dataset/midtraining/lowres_task_v2_annotated"
RESULTS = ROOT / "autoresearch/experiments/results"
STUB_MAX_SHARE = 0.25
PER_PAYLOAD = 3
STUB = re.compile(r"\b(adolah|adalah|iolah|mupakan|marupokan|ialah)\b.{0,40}\b(spesies|genus|langau|lawah|"
                  r"kumbang|ngengat|tumbuhan|ikan|siput|kupu-kupu|famili|asteroid|jinih|species)", re.I)


def norm(s: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", s.lower()).split())


def stable(s: str) -> int:
    """Deterministic tie-break that is not file order, so the kept template is not always the first."""
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little")


def cap(lang: str) -> dict:
    import pandas as pd
    from datasets import Dataset, load_from_disk
    ds = load_from_disk(str(SRC / lang))
    df = ds.to_pandas()
    df["template"] = df.extra.map(lambda e: (json.loads(e) if e else {}).get("template", ""))
    df["is_stub"] = False
    df["drop_reason"] = ""
    df["order"] = [stable(i) for i in df.id.astype(str)]

    wiki = df.task_type == "wiki_t2t"
    df.loc[wiki, "is_stub"] = df.loc[wiki, "response"].map(lambda r: bool(STUB.search(r[:250])))
    trusted = df.creation.isin(["human", "llm_generated"])
    payload = [max(p.split("\n") + [r], key=len) for p, r in zip(df.prompt, df.response)]
    df["key"] = [norm(x) for x in payload]
    df.loc[wiki, "key"] = df.loc[wiki, "response"].map(norm)
    df.loc[trusted, "key"] = [norm(p) + "\x00" + norm(r) for p, r in
                              zip(df.loc[trusted, "prompt"], df.loc[trusted, "response"])]
    df["dup_group_size"] = df.groupby(["subset", "key"]).key.transform("size")

    df = df.sort_values(["subset", "key", "order"])
    rank = df.groupby(["subset", "key"]).cumcount()
    # prefer a different template for the 2nd and 3rd row of a payload
    tmpl_rank = df.groupby(["subset", "key", "template"]).cumcount()
    limit = pd.Series(PER_PAYLOAD, index=df.index)
    limit[df.task_type == "wiki_t2t"] = 1
    limit[df.creation.isin(["human", "llm_generated"])] = 1
    df.loc[(tmpl_rank > 0) & (limit > 1), "drop_reason"] = "repeat_template"
    alive = df.drop_reason == ""
    rank_alive = df[alive].groupby(["subset", "key"]).cumcount()
    over = rank_alive[rank_alive >= limit[rank_alive.index]].index
    df.loc[over, "drop_reason"] = "dup_payload"

    for sub in df.loc[wiki, "subset"].unique():
        kept = (df.subset == sub) & (df.drop_reason == "")
        stubs = df.index[kept & df.is_stub]
        n_non = int((kept & ~df.is_stub).sum())
        allow = int(STUB_MAX_SHARE / (1 - STUB_MAX_SHARE) * n_non)
        if len(stubs) > allow:
            victims = df.loc[stubs].sort_values("order").index[allow:]
            df.loc[victims, "drop_reason"] = "stub_cap"

    df["keep"] = df.drop_reason == ""
    df = df.sort_index()
    cols = [c for c in ds.column_names] + ["keep", "drop_reason", "dup_group_size", "is_stub"]
    ANN.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    Dataset.from_pandas(df[cols], preserve_index=False).save_to_disk(str(ANN / lang))
    Dataset.from_pandas(df.loc[df.keep, ds.column_names], preserve_index=False).save_to_disk(str(OUT / lang))

    by = df.groupby("subset").agg(v1=("keep", "size"), v2=("keep", "sum"))
    rep = {"lang": lang, "v1_rows": len(df), "v2_rows": int(df.keep.sum()),
           "drop_reasons": df.drop_reason.value_counts().to_dict(),
           "by_subset": by.to_dict(orient="index"),
           "stub_share_v2_wiki": round(float(df[df.keep & wiki].is_stub.mean()), 3) if (df.keep & wiki).any() else None}
    print(f"{lang}: {len(df):,} -> {int(df.keep.sum()):,} rows  {rep['drop_reasons']}")
    for s, r in by.iterrows():
        print(f"   {s[:46]:46s} {r.v1:>10,} -> {r.v2:>8,}")
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="+", default=["min", "ban", "mak", "ace", "bug"])
    a = ap.parse_args()
    reps = {l: cap(l) for l in a.langs}
    (RESULTS / "S2_20_cap_lowres_task_pool.json").write_text(json.dumps(reps, indent=1, default=int))


if __name__ == "__main__":
    main()
