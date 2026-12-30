#!/usr/bin/env python
"""Freeze a generation run into a self-contained bundle for an offline host.

The taco container has Python 3.12 but no pip, no torch and no `datasets`, so
the generation client there cannot import this repo's machinery. Rather than
reimplement lexicon lookup and parallel retrieval in stdlib -- and risk it
silently diverging from what was A/B tested -- this script renders the FINAL
PROMPTS here and ships them. The remote runner then only needs HTTP and JSON.

That also makes the run reproducible after the fact: the bundle is exactly what
was sent, not a recipe for reconstructing it.

    python research/export_generation_bundle.py --lang balinese --parallel-k 4
"""
from __future__ import annotations

import argparse
import gzip
import os
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "autoresearch/exp"))
OUT = ROOT / "research" / "bundles"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True, choices=["balinese", "cirebonese"])
    ap.add_argument("--parallel-k", type=int, default=4)
    ap.add_argument("--real-k", type=int, default=0,
                    help="real target-language passages as a style anchor")
    ap.add_argument("--pool-suffix", default="_filtered")
    ap.add_argument("--limit", type=int, default=0, help="0 = whole pool")
    ap.add_argument("--index-offset", type=int, default=0,
                    help="added to every prompt's `i`. An EXTENSION pool must not reuse "
                         "the indices of the pool it extends: taco_generate resumes and "
                         "splits on `i`, so a collision would silently skip or double "
                         "prompts. The cbn ext1 pool starts at 840,254.")
    ap.add_argument("--out-name", default=None,
                    help="bundle filename (default {lang}_p{k}_r{r}.jsonl.gz, which would "
                         "OVERWRITE the production bundle for an extension pool)")
    ap.add_argument("--max-hints", type=int, default=10,
                    help="Lexicon glosses injected per prompt. RAISING THIS "
                         "DOES ALMOST NOTHING and the reason is measured, not "
                         "guessed: at the default the mean is 1.64 hints per "
                         "prompt with a MEDIAN OF 1, and only 1.1%% of prompts "
                         "reach the cap of 10. Going to 30 moves the mean to "
                         "1.66. The binding constraint is dictionary coverage "
                         "-- just 4.8%% of Indonesian content tokens have an "
                         "idn->bali entry across 16,072 entries, and exemplars "
                         "carry ~22 content tokens, which predicts ~1.1 hits. "
                         "Indonesian affixation is NOT the cause: naive prefix/"
                         "suffix stripping recovers only 0.3 points more. So "
                         "prompt-side vocabulary injection through this "
                         "dictionary is capped at 1-2 words per prompt and "
                         "cannot address F71's lexical thinness; a bigger "
                         "dictionary or seeding rare words straight from the "
                         "real corpus would be needed instead.")
    a = ap.parse_args()

    import e2_generate as e2
    from lexicon_utils import lexicon_hints
    from parallel_hints import warm, NO_PARALLEL

    # Fail before rendering 600k prompts, not after (F53).
    if a.parallel_k and a.lang in NO_PARALLEL:
        raise SystemExit(
            f"--parallel-k {a.parallel_k} is not available for {a.lang}.\n"
            f"  {NO_PARALLEL[a.lang]}\n"
            f"  Re-run with --parallel-k 0 (and --real-k 2 for a style anchor).")

    if a.lang == "cirebonese" and os.environ.get("E2_CBN_CONTRAST", "0") != "2":
        raise SystemExit("cirebonese bundles must match production: set E2_CBN_CONTRAST=2 "
                         "(or edit this guard deliberately for an A/B)")
    e2._ARM_A_POOL_SUFFIX = a.pool_suffix
    e2._PARALLEL_K = a.parallel_k
    e2._REAL_K = a.real_k
    if a.parallel_k:
        warm(a.lang)
    if a.real_k:
        from parallel_hints import warm_real
        warm_real(a.lang)

    texts, latents = e2.load_pool(a.lang, "A")
    n = len(texts) if a.limit == 0 else min(a.limit, len(texts))
    system = e2.build_system(a.lang)

    OUT.mkdir(parents=True, exist_ok=True)
    suffix = "" if a.max_hints == 10 else f"_h{a.max_hints}"
    path = OUT / (a.out_name or f"{a.lang}_p{a.parallel_k}_r{a.real_k}{suffix}.jsonl.gz")
    if path.exists():
        raise SystemExit(f"{path} exists -- refusing to overwrite; pass a new --out-name")
    n_par = 0
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write(json.dumps({
            "_meta": True, "lang": a.lang, "parallel_k": a.parallel_k,
            "pool_suffix": a.pool_suffix, "real_k": a.real_k,
            "max_hints": a.max_hints, "index_offset": a.index_offset,
            # The production Cirebonese bundle was rendered with E2_CBN_CONTRAST=2
            # (register instruction in the system prompt). Unset, build_system falls
            # back to the generic prompt SILENTLY -- verified 2026-09-15 by byte-exact
            # re-rendering of prod prompts 0-2 and 500000-500002 only with mode 2.
            "cbn_contrast": os.environ.get("E2_CBN_CONTRAST", "0"),
            "n": n, "system": system,
            "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }, ensure_ascii=False) + "\n")
        for i in range(n):
            hints = lexicon_hints(texts[i], a.lang, max_hints=a.max_hints)
            user = e2.build_user(a.lang, texts[i], hints)
            if "Contoh kalimat paralel" in user or "Contoh tulisan asli" in user:
                n_par += 1
            f.write(json.dumps({"i": i + a.index_offset, "latent": latents[i], "user": user},
                               ensure_ascii=False) + "\n")
            if (i + 1) % 50000 == 0:
                print(f"  {i+1:,}/{n:,}", flush=True)

    mb = path.stat().st_size / 1e6
    print(f"\nwrote {path.relative_to(ROOT)}  {mb:.1f} MB gz  ({n:,} prompts)")
    print(f"  prompts carrying examples: {n_par:,}/{n:,} = {n_par/n:.1%}")
    print(f"  system prompt: {system[:80]}...")


if __name__ == "__main__":
    main()
