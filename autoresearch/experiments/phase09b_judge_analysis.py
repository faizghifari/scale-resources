"""Phase 09b: pool the three judges, and check whether they agree before believing them.

Inter-judge agreement comes FIRST here, before any per-checkpoint score, because
an average over judges who disagree is a number with no referent. Three things
get reported in order:

1. THE CONTROL GATE. Each judge's mean fluency on real vs word-scrambled vs
   Indonesian-substituted Balinese, all built from the same 20 source documents
   so condition is the only variable. A judge that cannot separate real from
   scrambled is dropped, not down-weighted.

2. AGREEMENT. Pearson and Spearman between judges on items all of them rated,
   plus mean absolute difference on the 1-5 scale. Spearman matters more than
   Pearson: the question is whether the judges RANK checkpoints the same way,
   not whether they use the scale identically. A judge that is systematically
   harsh but correctly ordered is still useful.

3. PER-CHECKPOINT SCORES, with the human ceiling in the same blind pool. Scores
   are reported per judge as well as pooled, so a conclusion that depends on one
   judge is visible as such.

Claude's ratings come from a 60-item blind subsample graded in-session before
any label was revealed; the file is optional and the analysis runs without it.

Writes: experiments/results/phase09b_judge_analysis.json
"""
import argparse
import json
import statistics
from pathlib import Path

ROOT = Path("/home/haznitrama/scale-resources")
RES_IN = ROOT / "autoresearch/experiments/results/phase09_fluency_judge.json"
RES_OUT = ROOT / "autoresearch/experiments/results/phase09b_judge_analysis.json"
ITEMS = ROOT / "autoresearch/experiments/figures/phase09_blind_items.jsonl"
CLAUDE = Path("/tmp/claude-1000/-home-haznitrama-scale-resources/"
              "df552ff9-1ed4-43c9-b620-89ab8651e64b/scratchpad/claude_ratings.json")


def corr(xs, ys):
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    dx = sum((a - mx) ** 2 for a in xs) ** 0.5
    dy = sum((b - my) ** 2 for b in ys) ** 0.5
    return round(num / (dx * dy), 3) if dx and dy else None


def rank(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def main():
    d = json.loads(RES_IN.read_text())
    items = {}
    with open(ITEMS, encoding="utf-8") as fh:
        for line in fh:
            it = json.loads(line)
            items[it["id"]] = it["group"]

    ratings = {m: {i: r.get("fluency") for i, r in v.items()
                   if isinstance(r.get("fluency"), (int, float))}
               for m, v in d.get("ratings", {}).items()}
    if CLAUDE.exists():
        cr = json.loads(CLAUDE.read_text())
        ratings["claude (blind subsample)"] = {i: f for i, (f, _) in cr.items()}

    out = {"exp": "phase09b_judge_analysis",
           "n_items_in_pool": len(items),
           "spend_usd": d.get("spend", {}),
           "validation_gate": d.get("validation_gate", {})}

    # ---- 1. control gate ----
    gate = {}
    print(f"{'judge':32s}{'real':>7s}{'scram':>7s}{'idswap':>8s}{'gap':>7s}{'':>7s}")
    for m, rr in ratings.items():
        row = {}
        for cond in ("control_real", "control_scrambled", "control_id_swapped"):
            v = [f for i, f in rr.items() if items.get(i) == cond]
            row[cond] = round(statistics.mean(v), 2) if v else None
        ok = (row["control_real"] is not None and row["control_scrambled"] is not None
              and row["control_real"] - row["control_scrambled"] >= 1.0)
        row["gap"] = (round(row["control_real"] - row["control_scrambled"], 2)
                      if ok or (row["control_real"] and row["control_scrambled"]) else None)
        row["passes"] = bool(ok)
        gate[m] = row
        print(f"{m:32s}{row['control_real'] or float('nan'):>7.2f}"
              f"{row['control_scrambled'] or float('nan'):>7.2f}"
              f"{row['control_id_swapped'] or float('nan'):>8.2f}"
              f"{row['gap'] or float('nan'):>7.2f}{'PASS' if ok else 'FAIL':>7s}")
    out["control_gate"] = gate
    usable = [m for m, r in gate.items() if r["passes"]]

    # ---- 2. agreement ----
    agree = {}
    ms = list(ratings)
    for a in range(len(ms)):
        for b in range(a + 1, len(ms)):
            ma, mb = ms[a], ms[b]
            shared = sorted(set(ratings[ma]) & set(ratings[mb]))
            if len(shared) < 5:
                continue
            xs = [ratings[ma][i] for i in shared]
            ys = [ratings[mb][i] for i in shared]
            agree[f"{ma} vs {mb}"] = {
                "n_shared": len(shared),
                "pearson": corr(xs, ys),
                "spearman": corr(rank(xs), rank(ys)),
                "mean_abs_diff": round(sum(abs(x - y) for x, y in zip(xs, ys)) / len(xs), 2),
            }
    out["agreement"] = agree
    print("\nagreement (shared items):")
    for k, v in agree.items():
        print(f"  {k}\n    n={v['n_shared']}  pearson={v['pearson']}  "
              f"spearman={v['spearman']}  mean|diff|={v['mean_abs_diff']}")

    # ---- 3. per-checkpoint ----
    groups = sorted({g for g in items.values()
                     if g.startswith("gen:") or g == "human_ceiling"})
    per = {}
    print(f"\n{'group':26s}" + "".join(f"{m.split('/')[-1][:14]:>16s}" for m in usable)
          + f"{'pooled':>10s}")
    for g in groups:
        row, allv = {}, []
        for m in usable:
            v = [f for i, f in ratings[m].items() if items.get(i) == g]
            row[m] = {"n": len(v), "mean": round(statistics.mean(v), 2) if v else None}
            allv += v
        row["pooled"] = {"n": len(allv),
                         "mean": round(statistics.mean(allv), 2) if allv else None}
        per[g] = row
        print(f"{g:26s}" + "".join(
            f"{(row[m]['mean'] if row[m]['mean'] is not None else float('nan')):>16.2f}"
            for m in usable) + f"{row['pooled']['mean'] or float('nan'):>10.2f}")
    out["per_checkpoint"] = per
    out["usable_judges"] = usable

    RES_OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("\nPHASE09B COMPLETE")


if __name__ == "__main__":
    # --lang selects which phase09 run to analyse. It was hardcoded to the Balinese
    # pool, which is why chain_phase47's Cirebonese ratings sat unanalysed: the judge
    # wrote phase09_fluency_judge__cirebonese.json and nothing ever read it.
    #
    # NOTE ON THE ITEMS FILE. phase09_fluency_judge REWRITES figures/phase09_blind_items.jsonl
    # in place on every run, and the 2026-08-26 Cirebonese run overwrote the Balinese
    # mapping. That file is the only item_id -> checkpoint mapping, so the BALINESE
    # analysis can no longer be regenerated from raw ratings -- its published
    # phase09b_judge_analysis.json is now the only copy. Hence the separate output path
    # below: re-running for Cirebonese must not overwrite that too.
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="balinese",
                    choices=["balinese", "cirebonese"])
    a = ap.parse_args()
    if a.lang == "cirebonese":
        RES_IN = ROOT / ("autoresearch/experiments/results/"
                         "phase09_fluency_judge__cirebonese.json")
        RES_OUT = ROOT / ("autoresearch/experiments/results/"
                          "phase09b_judge_analysis__cirebonese.json")
    print(f"lang={a.lang}\n  in  {RES_IN.name}\n  out {RES_OUT.name}\n"
          f"  items {ITEMS.name}")
    main()
