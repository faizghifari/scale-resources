"""Phase 08c: which NusaX SPLIT is contaminated into our training corpus?

WHY THE SPLIT MATTERS
---------------------
phase08b found 372 of 998 unique NusaX Balinese items appear verbatim in
ban_clean_v6_train, but pooled all splits together. That conflates two very
different situations:

  NusaX TRAIN in our pretraining corpus   fine. It is human-written Balinese and
                                          we are doing language modelling, not
                                          competing on their train split.
  NusaX TEST in our pretraining corpus    a benchmark leak. Any future score we
                                          or anyone else reports on NusaX test
                                          using these checkpoints is invalid.

So the actionable question is not "is NusaX contaminated" but "is NusaX TEST
contaminated, and by how much".

WHAT THIS DOES
--------------
Re-downloads NusaX per split (sentiment train/valid/test and MT train/valid/test),
matches each item against ban_clean_v6_train and ban_clean_v6_val by normalised
text, and reports contamination per split. Writes the exact leaked test items to
a file so they can be removed from the training corpus, and writes a clean test
subset so NusaX test can still be used as an eval on decontaminated items.

Note the val side too: leakage into ban_clean_v6_val would be a different and
worse problem, since that is the set every perplexity in the programme is
measured on.

Writes: experiments/results/phase08c_nusax_split_contamination.json
        exp/cache/nusax_leaked_into_train.json   (normalised texts to strip)
        dataset/eval/ban_nusax_test_clean        (usable NusaX test remainder)
"""
import csv
import io
import json
import re
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/home/haznitrama/scale-resources")
RESULTS = ROOT / "autoresearch/experiments/results/phase08c_nusax_split_contamination.json"
LEAKED = ROOT / "autoresearch/exp/cache/nusax_leaked_into_train.json"
TEST_CLEAN = ROOT / "dataset/eval/ban_nusax_test_clean"

BASE = "https://raw.githubusercontent.com/IndoNLP/nusax/main/datasets"
SOURCES = {
    **{f"senti/{s}": f"{BASE}/sentiment/balinese/{s}.csv" for s in ("train", "valid", "test")},
    **{f"mt/{s}": f"{BASE}/mt/{s}.csv" for s in ("train", "valid", "test")},
}
WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


def norm(t):
    return " ".join(WORD_RE.findall(t.lower()))


def fetch(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return list(csv.DictReader(io.StringIO(r.read().decode("utf-8"))))


def texts_for(key, url):
    rows = fetch(url)
    if not rows:
        return []
    if key.startswith("mt/"):
        col = next((c for c in rows[0] if "balines" in c.lower()), None)
    else:
        col = next((c for c in ("text", "sentence") if c in rows[0]), None)
    if not col:
        return []
    return [r[col].strip() for r in rows if r.get(col, "").strip()]


def main():
    from datasets import Dataset, load_from_disk

    train = {norm(t) for t in load_from_disk(str(ROOT / "dataset/cpt/ban_clean_v6_train"))["text"]}
    val = {norm(t) for t in load_from_disk(str(ROOT / "dataset/cpt/ban_clean_v6_val"))["text"]}
    print(f"corpus: {len(train):,} train docs, {len(val):,} val docs (normalised)", flush=True)

    res = {
        "exp": "phase08c_nusax_split_contamination",
        "created": datetime.now(timezone.utc).isoformat(),
        "question": ("NusaX TRAIN inside our pretraining corpus is acceptable; NusaX "
                     "TEST inside it is a benchmark leak. Which is it?"),
        "splits": {},
    }
    leaked_train, test_items, test_clean = [], [], []

    for key, url in SOURCES.items():
        try:
            items = texts_for(key, url)
        except Exception as e:
            print(f"  {key}: fetch failed {type(e).__name__}", flush=True)
            continue
        uniq = {}
        for t in items:
            uniq.setdefault(norm(t), t)
        in_train = [n for n in uniq if n in train]
        in_val = [n for n in uniq if n in val]
        res["splits"][key] = {
            "n_items": len(items), "n_unique": len(uniq),
            "in_train": len(in_train), "in_val": len(in_val),
            "pct_in_train": round(100 * len(in_train) / max(1, len(uniq)), 1),
            "pct_in_val": round(100 * len(in_val) / max(1, len(uniq)), 1),
        }
        print(f"  {key:14s} {len(uniq):>5} unique  in_train {len(in_train):>4} "
              f"({res['splits'][key]['pct_in_train']:>5.1f}%)  in_val {len(in_val)}", flush=True)
        if key.endswith("/test"):
            test_items += list(uniq.values())
            test_clean += [uniq[n] for n in uniq if n not in train and n not in val]
            leaked_train += [uniq[n] for n in in_train]

    n_test = len({norm(t) for t in test_items})
    n_leak = len({norm(t) for t in leaked_train})
    res["test_split_summary"] = {
        "unique_test_items": n_test,
        "leaked_into_train": n_leak,
        "pct_leaked": round(100 * n_leak / max(1, n_test), 1),
        "clean_remainder": len({norm(t) for t in test_clean}),
    }
    res["verdict"] = (
        f"BENCHMARK LEAK: {n_leak} of {n_test} NusaX TEST items ({res['test_split_summary']['pct_leaked']}%) "
        f"are in ban_clean_v6_train. Strip them from the training corpus before any "
        f"released checkpoint, and never report a NusaX test score from a model "
        f"trained on the current corpus."
        if n_leak else
        f"NO TEST LEAK: none of the {n_test} NusaX test items appear in the training "
        f"corpus. The contamination phase08b found is confined to non-test splits, "
        f"which is acceptable -- it is just more human-written Balinese.")

    LEAKED.parent.mkdir(parents=True, exist_ok=True)
    LEAKED.write_text(json.dumps(sorted({norm(t) for t in leaked_train}), ensure_ascii=False))
    if test_clean:
        seen, out = set(), []
        for t in test_clean:
            n = norm(t)
            if n not in seen:
                seen.add(n)
                out.append(t)
        TEST_CLEAN.parent.mkdir(parents=True, exist_ok=True)
        Dataset.from_dict({"text": out}).save_to_disk(str(TEST_CLEAN))
        print(f"\nclean NusaX test remainder: {len(out)} items -> {TEST_CLEAN}", flush=True)

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"\n{json.dumps(res['test_split_summary'], indent=2)}")
    print(f"\nVERDICT: {res['verdict']}", flush=True)
    print("PHASE08C COMPLETE", flush=True)


if __name__ == "__main__":
    main()
