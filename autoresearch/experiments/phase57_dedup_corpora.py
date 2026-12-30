#!/usr/bin/env python
"""Phase 57: deduplicate every synthetic corpus, both languages, both arms.

WHY THIS IS THE FIRST THING TO RUN. phase54 found the judge's quality label does not
predict downstream training value, and it was tempting to write that up as "quality does
not matter". It does not license that claim. What phase54 varied was JUDGED FLUENCY.
The one defect class the literature says cleaning DOES fix is duplication -- the
Wikipedia audit (arXiv 2411.05527) found cleaning helped most in the worst editions,
Cebuano gaining 12%, driven by 80% partial-duplicate removal. And phase51 already found
the Balinese pool is 37.9% exact duplicates and nobody has ever tested what removing
them does.

So this is the filtering experiment we have not run, and it is the one most likely to
come back positive. Running it protects the phase54 null from being an overclaim, and if
dedup wins it puts a positive result inside an otherwise negative section.

NOTHING IS OVERWRITTEN. Every output goes to a NEW path under exp/cache/dedup/. The
source jsonl shards and the Arm C parallel dataset are opened read-only and left exactly
as they are. That is a hard requirement (user, 2026-08-28), not a courtesy: the raw
generations cost $36.85 for Cirebonese Arm A alone and cannot be regenerated for free.

TWO PASSES, REPORTED SEPARATELY.

  exact  whitespace-normalised text, hashed. This is unambiguous -- two identical
         documents contribute nothing but repetition, and phase30 measured that
         repetition damage compounds worse than a power law.
  near   MinHash LSH over word 5-grams at Jaccard >= 0.80. Reported for every corpus so
         the decision to apply it is made on measured rates rather than assumed ones.
         Near-duplicate removal is the more dangerous of the two: at a low threshold it
         starts deleting legitimately similar short documents, and Arm A's documents are
         63 words with a hard 173-word ceiling, so they are similar by construction.

ARM C IS PER-COLUMN, AND THAT MATTERS. dataset/synthetic_gen_parallel_clean holds one
row per Indonesian donor with 'indonesian', 'balinese' and 'cirebonese' columns. Two
rows can be duplicates in one target language and not the other, because they are
separate generations. Training consumes ONE column, so dedup is computed per column.
The Indonesian source column is also scored, because duplicate donors are the upstream
cause and knowing that rate tells us whether the fix belongs here or in the donor
sampler.

Writes: exp/cache/dedup/<name>.dedup.jsonl          (deduplicated copies)
        exp/cache/dedup/keep_<name>.json            (kept indices, for the HF dataset)
        experiments/results/phase57_dedup.json      (rates and examples)
"""
import argparse
import collections
import glob
import hashlib
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path("/home/haznitrama/scale-resources")
OUT_DIR = ROOT / "autoresearch/exp/cache/dedup"
RESULTS = ROOT / "autoresearch/experiments/results/phase57_dedup.json"
ARMC = ROOT / "dataset/parallel/synthetic_clean"
ARMC_SPLIT = "clean_v1"

WS = re.compile(r"\s+")
WORD = re.compile(r"[^\W\d_]+", re.UNICODE)

# jsonl corpora: label -> (glob, text field candidates)
# NOTE 2026-09-01: this dedup pass's own outputs (formerly exp/cache/dedup/) plus the
# gen_scaled_*.jsonl raw sources below were consolidated into dataset/arms/ during a
# dataset/ reorg -- see dataset/arms/ and the workspace-refactor-2026-09 memory. Rerunning
# this script writes fresh outputs to OUT_DIR (scratch) as before; re-consolidate into
# dataset/arms/ afterward if the rerun output should become the new canonical copy.
JSONL_TARGETS = {
    "ban_armA_scaled":  ("dataset/arms/a/ban/raw/gen_scaled_balinese_A.jsonl", None),
    "ban_armB_scaled":  ("dataset/arms/b/ban/raw/gen_scaled_balinese_B.jsonl", None),
    "cbn_armA_scaled":  ("dataset/arms/a/cbn/raw/gen_scaled_cirebonese_A.jsonl", None),
    "ban_pool_shards":  ("autoresearch/exp/cache/gen_ban_*.jsonl", None),
    "cbn_pool_shards":  ("autoresearch/exp/cache/gen_cbn_*.jsonl", None),
}
TEXT_FIELDS = ("text", "output", "generated", "completion", "balinese", "cirebonese")


def norm(t):
    return WS.sub(" ", (t or "").strip())


def h(t):
    return hashlib.blake2b(norm(t).encode("utf-8"), digest_size=16).digest()


def pick_field(rec):
    for f in TEXT_FIELDS:
        v = rec.get(f)
        if isinstance(v, str) and v.strip():
            return f
    return None


def iter_jsonl(paths):
    """Yield (source_path, line_no, record). Streams -- these files reach 611MB."""
    for p in paths:
        with open(p, encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                line = line.strip()
                if not line:
                    continue
                try:
                    yield p, i, json.loads(line)
                except json.JSONDecodeError:
                    continue


def minhash_dupes(texts_iter, n, threshold, num_perm, min_words):
    """Greedy near-duplicate detection. Returns the set of indices to DROP.

    Greedy rather than connected-component: a document is dropped if it is already
    within `threshold` of something kept. That keeps one representative per cluster,
    which is what a training corpus wants -- component-wise merging would drop entire
    clusters or need a centroid choice nothing here can make.
    """
    from datasketch import MinHash, MinHashLSH
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    drop = set()
    kept = 0
    for i, t in texts_iter:
        ws = WORD.findall((t or "").lower())
        if len(ws) < min_words:
            continue                      # too short to shingle honestly; never dropped
        grams = {" ".join(ws[j:j + 5]) for j in range(max(1, len(ws) - 4))}
        m = MinHash(num_perm=num_perm)
        m.update_batch([g.encode("utf-8") for g in grams])
        if lsh.query(m):
            drop.add(i)
        else:
            lsh.insert(str(i), m)
            kept += 1
        if kept and kept % 200000 == 0:
            print(f"      minhash: {kept:,} kept, {len(drop):,} dropped", flush=True)
    return drop


def dedup_jsonl(label, pattern, args, res):
    paths = sorted(glob.glob(str(ROOT / pattern)))
    if not paths:
        print(f"[{label}] no files match {pattern}, skipping", flush=True)
        return
    print(f"\n[{label}] {len(paths)} file(s)", flush=True)
    t0 = time.time()

    # ---- pass 1: exact ----
    seen = {}
    order = []          # (path, lineno, field) for records surviving exact dedup
    n_total = n_empty = 0
    dup_examples = []
    for p, i, rec in iter_jsonl(paths):
        n_total += 1
        f = pick_field(rec)
        if f is None:
            n_empty += 1
            continue
        k = h(rec[f])
        if k in seen:
            if len(dup_examples) < 3:
                dup_examples.append(norm(rec[f])[:160])
            continue
        seen[k] = True
        order.append((p, i, f))
    n_exact = n_total - n_empty - len(order)
    print(f"  records {n_total:,}  no-text {n_empty:,}  "
          f"exact dupes {n_exact:,} ({n_exact / max(1, n_total):.1%})", flush=True)

    # ---- pass 2: near ----
    drop_near = set()
    if args.near:
        keep_set = {(p, i) for p, i, _ in order}
        def gen():
            idx = 0
            for p, i, rec in iter_jsonl(paths):
                if (p, i) not in keep_set:
                    continue
                f = pick_field(rec)
                yield idx, rec[f]
                idx += 1
        drop_near = minhash_dupes(gen(), len(order), args.threshold,
                                  args.num_perm, args.min_words)
        print(f"  near dupes {len(drop_near):,} "
              f"({len(drop_near) / max(1, len(order)):.1%} of exact-unique)", flush=True)

    # ---- write the copy ----
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{label}.dedup.jsonl"
    keep_set = {(p, i) for p, i, _ in order}
    written = 0
    with open(out, "w", encoding="utf-8") as fh:
        idx = 0
        for p, i, rec in iter_jsonl(paths):
            if (p, i) not in keep_set:
                continue
            j, idx = idx, idx + 1
            if j in drop_near:
                continue
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1
    print(f"  wrote {written:,} -> {out.name}  ({time.time() - t0:.0f}s)", flush=True)

    res[label] = {
        "source_files": [str(Path(p).name) for p in paths],
        "records": n_total, "no_text": n_empty,
        "exact_duplicates": n_exact,
        "exact_duplicate_rate": round(n_exact / max(1, n_total), 4),
        "after_exact": len(order),
        "near_duplicates": len(drop_near) if args.near else None,
        "near_duplicate_rate": (round(len(drop_near) / max(1, len(order)), 4)
                                if args.near else None),
        "written": written,
        "total_removed_rate": round(1 - written / max(1, n_total), 4),
        "output": str(out),
        "duplicate_examples": dup_examples,
    }


def dedup_armc(args, res):
    """Per-column dedup of the parallel Arm C corpus. Indices only by default: the
    dataset is 12GB and three columns, and each training recipe uses one of them."""
    from datasets import load_from_disk
    print(f"\n[armC parallel] loading {ARMC.name}", flush=True)
    d = load_from_disk(str(ARMC))[ARMC_SPLIT]
    n = len(d)
    print(f"  {n:,} rows, columns {d.column_names}", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for col in ("indonesian", "balinese", "cirebonese"):
        if col not in d.column_names:
            continue
        t0 = time.time()
        seen, keep = set(), []
        # Chunked read: d[col] would materialise ~4GB of Python strings at once.
        step = 50000
        for s in range(0, n, step):
            for off, t in enumerate(d[s:s + step][col]):
                k = h(t)
                if k in seen:
                    continue
                seen.add(k)
                keep.append(s + off)
        n_exact = n - len(keep)
        print(f"  [{col}] exact dupes {n_exact:,} ({n_exact / n:.1%}) "
              f"-> {len(keep):,} unique  ({time.time() - t0:.0f}s)", flush=True)

        drop_near = set()
        if args.near:
            def gen():
                for j, gi in enumerate(keep):
                    yield j, d[gi][col]
            drop_near = minhash_dupes(gen(), len(keep), args.threshold,
                                      args.num_perm, args.min_words)
            print(f"  [{col}] near dupes {len(drop_near):,} "
                  f"({len(drop_near) / max(1, len(keep)):.1%})", flush=True)
        final = [gi for j, gi in enumerate(keep) if j not in drop_near]

        kp = OUT_DIR / f"keep_armC_{col}.json"
        kp.write_text(json.dumps(final))
        res[f"armC_{col}"] = {
            "source": str(ARMC), "split": ARMC_SPLIT, "rows": n,
            "exact_duplicates": n_exact,
            "exact_duplicate_rate": round(n_exact / n, 4),
            "after_exact": len(keep),
            "near_duplicates": len(drop_near) if args.near else None,
            "near_duplicate_rate": (round(len(drop_near) / max(1, len(keep)), 4)
                                    if args.near else None),
            "kept": len(final),
            "total_removed_rate": round(1 - len(final) / n, 4),
            "keep_indices": str(kp),
            "note": ("indices into the ORIGINAL dataset; the source is untouched. "
                     "materialise with --materialise <col>"),
        }

        if args.materialise and col in args.materialise.split(","):
            outp = OUT_DIR / f"armC_{col}_dedup"
            sub = d.select(final).remove_columns(
                [c for c in d.column_names if c != col])
            sub.save_to_disk(str(outp))
            res[f"armC_{col}"]["materialised"] = str(outp)
            print(f"  [{col}] materialised -> {outp.name}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--near", action="store_true", help="also run MinHash near-dedup")
    ap.add_argument("--threshold", type=float, default=0.80)
    ap.add_argument("--num-perm", type=int, default=64)
    ap.add_argument("--min-words", type=int, default=25,
                    help="documents shorter than this are never near-dropped")
    ap.add_argument("--only", default=None, help="comma list of labels, or 'armc'")
    ap.add_argument("--materialise", default=None,
                    help="comma list of Arm C columns to write as datasets")
    args = ap.parse_args()

    res = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    res.setdefault("exp", "phase57_dedup_corpora")
    res.setdefault("params", {})
    res["params"].update({"near": args.near, "threshold": args.threshold,
                          "num_perm": args.num_perm, "min_words": args.min_words})
    res["INVARIANT"] = ("no source file or dataset is modified; all outputs are new "
                        "paths under exp/cache/dedup/")

    want = set(args.only.split(",")) if args.only else None
    for label, (pattern, _) in JSONL_TARGETS.items():
        if want and label not in want:
            continue
        dedup_jsonl(label, pattern, args, res)
    if not want or "armc" in want:
        dedup_armc(args, res)

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(res, indent=2, ensure_ascii=False))

    print(f"\n{'corpus':22s}{'records':>12s}{'exact%':>9s}{'near%':>9s}{'kept':>12s}{'removed%':>10s}")
    for k, v in res.items():
        if not isinstance(v, dict) or "exact_duplicate_rate" not in v:
            continue
        near = v.get("near_duplicate_rate")
        print(f"{k:22s}{v.get('records', v.get('rows', 0)):>12,}"
              f"{v['exact_duplicate_rate']:>9.1%}"
              f"{(f'{near:.1%}' if near is not None else '-'):>9s}"
              f"{v.get('written', v.get('kept', 0)):>12,}"
              f"{v['total_removed_rate']:>10.1%}")
    print("\nPHASE57 COMPLETE")


if __name__ == "__main__":
    main()
