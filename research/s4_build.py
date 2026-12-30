"""S4 / data-value E0, TACO step: decontaminate, count tokens, save components.

Input  S4/in/<lang>/{syn,real,eval[,neighbour]}.jsonl  (from s4_export.py)
       S4/raw_ind/data/ind_Latn/train/*.parquet         (FineWeb-2 Indonesian, a shard
                                                          NOT used as a generator exemplar source)
Output S4/parts/<lang>/{real,syn,neigh,eval}            HF datasets with an `ntok` column
       S4/parts/<lang>/build_meta.json

Rules (same as S119):
  * any document sharing a word 10-gram with the language's eval floor is dropped,
    and the count recorded; the real split must already be clean (reported, not fatal)
  * the Indonesian neighbour is additionally decontaminated against every floor of the
    four Indonesian-neighbour languages and against NusaX Indonesian (the source the
    NusaX floors were translated from), if it could be fetched
  * token counts are in the language's OWN 16k training tokenizer
  * order is preserved: syn stays in hash order, so a budget = a prefix = a uniform sample
"""
import argparse
import json
import os
import random
import sys
from multiprocessing import Pool
from pathlib import Path

S4 = Path(os.environ.get("S4_ROOT", "/root/s4"))
NGRAM = 10
IND_LANGS = ["ban", "min", "ace", "bug"]           # cbn's neighbour is Javanese
TOK = {"ban": "tok/ban_16k", "cbn": "tok/cbn_only_16k", "min": "tok/min_16k",
       "ace": "tok/ace_16k", "bug": "tok/bug_16k"}
IND_EST_TOKENS = 160e6     # chars/4 collected from FineWeb before per-language counting


def ngrams(text):
    w = text.split()
    return {" ".join(w[i:i + NGRAM]) for i in range(len(w) - NGRAM + 1)}


def leaks(text, ev):
    w = text.split()
    return any(" ".join(w[i:i + NGRAM]) in ev for i in range(len(w) - NGRAM + 1))


def read_jsonl(p):
    with open(p, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh]


def eval_grams(lang):
    s = set()
    for r in read_jsonl(S4 / "in" / lang / "eval.jsonl"):
        s |= ngrams(r["text"])
    return s


def nusax_ind_grams():
    """NusaX Indonesian (all splits) -- the source text of the NusaX floor items."""
    import csv
    import io
    import urllib.request
    s, n = set(), 0
    base = "https://raw.githubusercontent.com/IndoNLP/nusax/main/datasets/sentiment/indonesian/"
    for split in ("train", "valid", "test"):
        raw = urllib.request.urlopen(base + split + ".csv", timeout=60).read().decode("utf-8")
        for row in csv.DictReader(io.StringIO(raw)):
            s |= ngrams(row["text"])
            n += 1
    if n < 900:
        raise SystemExit(f"NusaX-ind looks incomplete: {n} rows")
    return s, n


def build_ind():
    """Collect Indonesian once (lang-independent), decontaminated."""
    out = S4 / "ind_pool.jsonl"
    if out.exists():
        return
    import pyarrow.parquet as pq
    ev = set()
    for lang in IND_LANGS:
        ev |= eval_grams(lang)
    nx, n_nx = nusax_ind_grams()
    ev |= nx
    shards = sorted((S4 / "raw_ind").rglob("*.parquet"))
    rows, chars, n_seen, n_lowlid, n_leak = [], 0, 0, 0, 0
    for sh in shards:
        f = pq.ParquetFile(sh)
        groups = list(range(f.num_row_groups))
        random.Random(42).shuffle(groups)          # spread across the shard, not its head
        for g in groups:
            tb = f.read_row_group(g, columns=["text", "id", "language_score"]).to_pylist()
            for r in tb:
                n_seen += 1
                if (r.get("language_score") or 0) < 0.90:
                    n_lowlid += 1
                    continue
                t = r["text"]
                if leaks(t, ev):
                    n_leak += 1
                    continue
                rows.append({"text": t, "source": f"fineweb2:{sh.name}:{r['id']}"})
                chars += len(t)
            if chars / 4 >= IND_EST_TOKENS:
                break
        if chars / 4 >= IND_EST_TOKENS:
            break
    random.Random(7).shuffle(rows)
    with open(out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    meta = {"shards": [s.name for s in shards], "seen": n_seen, "dropped_lid_below_0.90": n_lowlid,
            "dropped_eval_leak": n_leak, "nusax_ind_items": n_nx, "docs": len(rows),
            "est_tokens": chars // 4}
    (S4 / "ind_pool_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[ind] {meta}", flush=True)


def count(tok, texts):
    out = []
    for i in range(0, len(texts), 20000):
        out += [len(x) for x in tok(texts[i:i + 20000], add_special_tokens=False)["input_ids"]]
    return out


def build_lang(lang):
    from datasets import Dataset
    from transformers import AutoTokenizer
    od = S4 / "parts" / lang
    if (od / "build_meta.json").exists():
        print(f"[{lang}] reusing", flush=True)
        return
    tok = AutoTokenizer.from_pretrained(str(S4 / TOK[lang]))
    ev = eval_grams(lang)
    meta = {"lang": lang, "eval_10grams": len(ev), "tokenizer": TOK[lang]}

    def save(name, rows):
        texts = [r["text"] for r in rows]
        nt = count(tok, texts)
        cols = {k: [r.get(k) for r in rows] for k in rows[0]} if rows else {"text": []}
        cols["ntok"] = nt
        Dataset.from_dict(cols).save_to_disk(str(od / name))
        return {"docs": len(rows), "tokens": sum(nt)}

    for name, src in (("real", "real.jsonl"), ("syn", "syn.jsonl")):
        rows = read_jsonl(S4 / "in" / lang / src)
        kept = [r for r in rows if not leaks(r["text"], ev)]
        m = save(name, kept)
        m["eval_leak_dropped"] = len(rows) - len(kept)
        meta[name] = m
        print(f"[{lang}] {name} {m}", flush=True)

    ev_rows = read_jsonl(S4 / "in" / lang / "eval.jsonl")
    meta["eval"] = save("eval", ev_rows)
    # DEV / TEST split of the floor. Every selection, mixing or tuning decision is made on
    # eval_dev; eval_test is scored only for reporting. Split per source so both halves
    # keep the floor's FLORES/NusaX proportions; deterministic by text hash.
    import hashlib
    dev, test = [], []
    by_src = {}
    for r in ev_rows:
        by_src.setdefault(r.get("source", "_"), []).append(r)
    for src, rs in sorted(by_src.items()):
        rs = sorted(rs, key=lambda r: hashlib.md5(r["text"].encode()).hexdigest())
        dev += rs[: len(rs) // 2]
        test += rs[len(rs) // 2:]
    meta["eval_dev"] = save("eval_dev", dev)
    meta["eval_test"] = save("eval_test", test)
    if lang == "cbn":
        rows = read_jsonl(S4 / "in" / lang / "neighbour.jsonl")
        kept = [r for r in rows if not leaks(r["text"], ev)]
        m = save("neigh", kept)
        m.update(eval_leak_dropped=len(rows) - len(kept), source="jav_cpt")
    else:
        rows = read_jsonl(S4 / "ind_pool.jsonl")
        kept = [r for r in rows if not leaks(r["text"], ev)]   # already clean; re-check own floor
        m = save("neigh", kept)
        m.update(eval_leak_dropped=len(rows) - len(kept), source="fineweb2 ind_Latn")
    meta["neigh"] = m
    print(f"[{lang}] neigh {m}", flush=True)
    (od / "build_meta.json").write_text(json.dumps(meta, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="*", default=["ban", "cbn", "min", "ace", "bug"])
    a = ap.parse_args()
    build_ind()
    (S4 / "parts").mkdir(exist_ok=True)
    with Pool(len(a.langs)) as p:
        p.map(build_lang, a.langs)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
