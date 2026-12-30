#!/usr/bin/env python
"""
phase62 -- local generator bake-off (PLAN3 Stage F1), dual-gated.

WHY NOT JUST RUN phase26
------------------------
phase26 already measures throughput and `usable_tok_s = completion_tok_s x
pass_rate`. But its pass gate is `e2_generate`'s, which is
`GlotLID_ok AND s_lexicon >= 0.15`, and BOTH HALVES ARE BROKEN FOR CIREBONESE:

  * GlotLID has no `cbn` label at all -- `lid_utils` approximates Cirebonese via
    Javanese labels, so "LID ok" certifies "looks Javanese-family", not "is
    Cirebonese".
  * `s_lexicon` is INVERTED on Cirebonese (phase55): it scores real Javanese
    0.4527 above real Cirebonese 0.4015.

Cirebonese is precisely the discriminating case in this bake-off -- it is where
SEA-LION E2B fell to 73.0% against gpt-oss-120b's 92.4%. Selecting a generator on
those two gates would reward whichever candidate writes the most convincing
Javanese. So this script scores every generation under BOTH gates and reports two
`usable_tok_s` columns:

    usable_tok_s_legacy   phase26's number, kept for comparability with the
                          recorded gpt-oss reference points
    usable_tok_s_sdisc    the same rate gated on s_disc (phase60), the one
                          language instrument that has passed a pre-committed
                          separation test on this language pair

phase26 also does not persist the generated text, so its runs cannot be rescored
after the fact. This one writes every generation to JSONL.

SCOPE NOTE, so this is not oversold: s_disc measures LANGUAGE, not quality. Its
AUC against judge-labelled quality strata is 0.5015 -- chance (phase60). Per
FINDINGS 11c no instrument in this programme has been shown to select synthetic
data that trains better models, and this script does not claim otherwise. Gate F2
(quality equivalence via matched training runs) is still required before any
candidate is trusted at scale.

Usage (server must already be serving the candidate):
    python phase62_generator_bakeoff.py \
        --base-url http://127.0.0.1:8080/v1 --model qwen3-4b \
        --label Qwen3-4B-Instruct-Q5KM --lang cirebonese --n 120 --concurrency 8
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import random
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/home/haznitrama/scale-resources")
sys.path.insert(0, str(ROOT / "autoresearch/exp"))

import e2_generate as e2                        # noqa: E402
from llm_client import get_client               # noqa: E402
import llm_client                               # noqa: E402
from s_disc import s_disc_score, ANCHORS, SCORER_VERSION        # noqa: E402

RESULTS = ROOT / "autoresearch/experiments/results/phase62_generator_bakeoff.json"
GENDIR = ROOT / "autoresearch/experiments/results/phase62_generations"
SDISC_THRESHOLD = 0.0   # sign of the log-odds; see s_disc.py for the anchors


def run_sweep(client, model, lang, arm, pool, n, workers, tag):
    texts, latents = pool
    idx = random.Random(20260901 + workers).sample(range(len(texts)), min(n, len(texts)))
    t0 = time.time()
    recs = []
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(e2.generate_one, client, lang, arm, tag, i,
                          texts[j], latents[j])
                for i, j in enumerate(idx)]
        for f in cf.as_completed(futs):
            recs.append(f.result())
    wall = time.time() - t0

    errs = [r for r in recs if r.get("error")]
    ok = [r for r in recs if not r.get("error")]
    if not ok:
        return {"workers": workers, "n": len(recs), "errors": len(errs),
                "fatal": "every request failed",
                "first_error": errs[0]["error"][:300] if errs else None}, []

    # Rescore under the validated instrument.
    for r in ok:
        r["s_disc"] = round(s_disc_score(r.get("text") or "", lang), 4)
        r["passed_sdisc"] = bool(r.get("passed")) and r["s_disc"] >= SDISC_THRESHOLD

    comp = sum(r.get("completion_tokens") or 0 for r in ok)
    comp_tok_s = comp / wall
    # Usable output, not billed output. A thinking model can post a high
    # tok/s while returning an empty `content` (F26), so characters actually
    # written is the throughput number that means anything.
    chars = sum(len(r.get("text") or "") for r in ok)
    pr_legacy = sum(1 for r in ok if r.get("passed")) / len(ok)
    pr_sdisc = sum(1 for r in ok if r["passed_sdisc"]) / len(ok)
    sd = sorted(r["s_disc"] for r in ok)

    return {
        "workers": workers,
        "n": len(recs),
        "errors": len(errs),
        "wall_seconds": round(wall, 1),
        "docs_per_min": round(len(ok) / wall * 60, 1),
        "tokens_per_doc": round(comp / len(ok), 1),
        "completion_tok_s": round(comp_tok_s, 1),
        "chars_per_doc": round(chars / len(ok), 1),
        "chars_per_completion_token": round(chars / comp, 3) if comp else None,
        "usable_chars_s": round(chars / wall, 1),
        "usable_chars_s_sdisc": round(chars / wall * pr_sdisc, 1),
        "pass_rate_legacy": round(pr_legacy, 4),
        "pass_rate_sdisc": round(pr_sdisc, 4),
        "usable_tok_s_legacy": round(comp_tok_s * pr_legacy, 1),
        "usable_tok_s_sdisc": round(comp_tok_s * pr_sdisc, 1),
        "s_disc_mean": round(sum(sd) / len(sd), 4),
        "s_disc_median": round(sd[len(sd) // 2], 4),
        "real_target_anchor": ANCHORS[lang]["real_target"],
        "scorer_version": SCORER_VERSION,
        "fail_reasons": dict(Counter(
            r.get("lid_reason") for r in ok if not r.get("passed")).most_common()),
    }, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--lang", default="cirebonese", choices=["cirebonese", "balinese"])
    ap.add_argument("--arm", default="A", choices=["A", "B"])
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--concurrency", default="8")
    ap.add_argument("--pool-suffix", default="_filtered")
    a = ap.parse_args()

    e2._ARM_A_POOL_SUFFIX = a.pool_suffix
    os.environ["E2_ARM_A_POOL_SUFFIX"] = a.pool_suffix
    llm_client.LOCAL_API_KEY = "not-needed"

    pool = e2.load_pool(a.lang, a.arm)
    print(f"pool: {len(pool[0]):,} exemplars, {len(set(pool[1])):,} latents", flush=True)
    client = get_client(a.base_url)

    GENDIR.mkdir(parents=True, exist_ok=True)
    rows, all_gens = [], []
    for workers in [int(x) for x in a.concurrency.split(",")]:
        tag = f"bake62_{a.label}_{workers}"
        r, gens = run_sweep(client, a.model, a.lang, a.arm, pool, a.n, workers, tag)
        r["label"], r["lang"], r["model"] = a.label, a.lang, a.model
        rows.append(r)
        all_gens.extend(gens)
        if "fatal" in r:
            print(f"  w={workers}: FATAL {r['fatal']}: {r.get('first_error')}", flush=True)
            continue
        print(f"  w={workers:3d}  {r['usable_chars_s']:7.1f} ch/s "
              f"({r['chars_per_completion_token']} ch/tok)  "
              f"legacy {r['pass_rate_legacy']:6.1%} -> {r['usable_tok_s_legacy']:7.1f}  |  "
              f"s_disc {r['pass_rate_sdisc']:6.1%} -> {r['usable_tok_s_sdisc']:7.1f}  "
              f"(mean {r['s_disc_mean']:+.3f} vs real {r['real_target_anchor']:+.3f})",
              flush=True)

    gpath = GENDIR / f"{a.label}__{a.lang}.jsonl"
    with open(gpath, "w", encoding="utf-8") as f:
        for g in all_gens:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
    print(f"\nwrote {len(all_gens)} generations -> {gpath}")

    prev = json.loads(RESULTS.read_text()) if RESULTS.exists() else []
    prev = [p for p in prev if not (p.get("label") == a.label and p.get("lang") == a.lang)]
    for r in rows:
        r["ts"] = datetime.now(timezone.utc).isoformat()
    prev.extend(rows)
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(prev, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {RESULTS}")

    good = [r for r in prev if "fatal" not in r and r.get("lang") == a.lang]
    if good:
        print(f"\n=== leaderboard ({a.lang}), ranked by s_disc-gated usable tok/s ===")
        print(f"{'label':34s} {'usable ch/s':>12s} {'ch/tok':>7s} "
              f"{'pass_sd':>8s} {'pass_lg':>8s} {'s_disc med':>11s}")
        seen = set()
        for r in sorted(good, key=lambda x: -(x.get("usable_chars_s_sdisc") if
                                              x.get("usable_chars_s_sdisc") is not None else -1)):
            if r["label"] in seen:
                continue
            seen.add(r["label"])
            # Runs recorded before the chars metrics existed have no usable
            # ch/s. Printing 0.0 would rank them last as if measured; they are
            # unmeasured, and they were also run with thinking ON (F26).
            u = r.get("usable_chars_s_sdisc")
            ustr = f"{u:12,.1f}" if u is not None else f"{'n/a (pre-F26)':>12s}"
            print(f"{r['label']:34s} {ustr} "
                  f"{str(r.get('chars_per_completion_token')):>7s} "
                  f"{r['pass_rate_sdisc']:8.1%} {r['pass_rate_legacy']:8.1%} "
                  f"{r.get('s_disc_median') or 0:+11.3f}")


if __name__ == "__main__":
    main()
