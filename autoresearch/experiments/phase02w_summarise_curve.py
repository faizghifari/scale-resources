"""Pool phase02o + phase02v into one table, with seed statistics where they exist.

Run at any time; it reads whatever has been recorded so far and is safe to call
mid-queue. Nothing here trains anything.

Three things it does that reading the raw JSONs does not:

1. POOLS SEEDS. phase02v's `__s123` / `__s7` runs replicate a phase02o or
   phase02v point at a different seed. Grouped together they give a mean and a
   range, which is the only honest way to compare two points that differ by less
   than a few percent.

2. REPORTS TOKENS PER PARAMETER. Every run in this programme is under-trained --
   real_only sits at 0.39 against a Chinchilla-optimal ~20 -- so a bare
   perplexity ranking silently conflates "better data" with "more tokens". The
   column makes that visible.

3. SEPARATES THE TWO COMPARISONS THAT MATTER. Fixed-data (does synthetic beat
   repeating the real corpus you already have?) and fixed-compute (at matched
   token budget, is synthetic a better use of the surplus than more epochs?).
   These have different answers and mixing them up is the main way this result
   could be mis-stated.

Writes nothing; prints.
"""
import json
import statistics
from pathlib import Path

ROOT = Path("/home/haznitrama/scale-resources")
RES = ROOT / "autoresearch/experiments/results"
PARAMS = 33_497_600
CHINCHILLA = 20.0


def load(name):
    p = RES / name
    return json.loads(p.read_text())["points"] if p.exists() else {}


def ppl(d):
    pr = d.get("primary") or {}
    return pr.get("ppl"), pr.get("bits_per_byte")


def main():
    o = load("phase02o_mixing_curve.json")
    v = load("phase02v_mixing_consolidation.json")

    # group name -> list of (run_name, ppl, bpb, tokens)
    groups = {}
    for src, pts in (("02o", o), ("02v", v)):
        for name, d in pts.items():
            if d.get("failed"):
                continue
            p, b = ppl(d)
            if p is None:
                continue
            base = (d.get("replicates_phase02o_point")
                    or d.get("replicates_phase02v_point")
                    or name)
            groups.setdefault(base, []).append((name, p, b, d["tokens"]))

    rows = []
    for base, runs in groups.items():
        ppls = [r[1] for r in runs]
        bpbs = [r[2] for r in runs if r[2] is not None]
        toks = runs[0][3]
        rows.append({
            "name": base, "n": len(runs), "tokens": toks,
            "tok_per_param": toks / PARAMS,
            "ppl_mean": statistics.mean(ppls),
            "ppl_min": min(ppls), "ppl_max": max(ppls),
            "ppl_sd": statistics.stdev(ppls) if len(ppls) > 1 else None,
            "bpb_mean": statistics.mean(bpbs) if bpbs else None,
        })
    rows.sort(key=lambda r: r["ppl_mean"])

    print(f"\n{'run':22s}{'n':>3s}{'tokens':>13s}{'tok/par':>9s}"
          f"{'PPL mean':>10s}{'range':>17s}{'bpb':>9s}")
    print("-" * 83)
    for r in rows:
        rng = (f"{r['ppl_min']:.2f}-{r['ppl_max']:.2f}" if r["n"] > 1 else "")
        bpb = f"{r['bpb_mean']:.4f}" if r["bpb_mean"] else ""
        print(f"{r['name']:22s}{r['n']:>3d}{r['tokens']:>13,}{r['tok_per_param']:>9.2f}"
              f"{r['ppl_mean']:>10.2f}{rng:>17s}{bpb:>9s}")
    best = rows[0]
    deepest = max(rows, key=lambda r: r["tok_per_param"])
    print(f"\nChinchilla-optimal is ~{CHINCHILLA:.0f} tokens/param.")
    print(f"  best model      {best['name']} at {best['tok_per_param']:.2f} tok/param "
          f"-- {CHINCHILLA / best['tok_per_param']:.0f}x under-trained")
    print(f"  most tokens     {deepest['name']} at {deepest['tok_per_param']:.2f} tok/param, "
          f"and PPL {deepest['ppl_mean']:.0f}")
    print("  So token count does not order these runs -- data composition does. Any ranking\n"
          "  quoted without tok/param invites the reading that the winner simply trained longer.")

    by = {r["name"]: r for r in rows}

    def cmp(a, b, label, note):
        ra, rb = by.get(a), by.get(b)
        if not ra or not rb:
            missing = a if not ra else b
            print(f"\n{label}\n  pending: {missing} not recorded yet")
            return
        d = rb["ppl_mean"] - ra["ppl_mean"]
        # both sides can be n=1, in which case there is no spread to compare against
        spread = max([s for s in (ra["ppl_sd"], rb["ppl_sd"]) if s] or [0.0])
        verdict = ("within seed noise" if spread and abs(d) < 2 * spread
                   else f"{a} better by {d:.2f}" if d > 0 else f"{b} better by {-d:.2f}")
        print(f"\n{label}")
        print(f"  {a:22s} n={ra['n']} PPL {ra['ppl_mean']:.2f}  ({ra['tok_per_param']:.2f} tok/par)")
        print(f"  {b:22s} n={rb['n']} PPL {rb['ppl_mean']:.2f}  ({rb['tok_per_param']:.2f} tok/par)")
        print(f"  -> {verdict}")
        print(f"  {note}")

    print("\n" + "=" * 83)
    cmp("real_only_4x", "mix_300M_real4x",
        "FIXED DATA -- you have 13.0M real tokens. Is synthetic worth adding?",
        "Same real repeats on both sides; the mixture adds 302M synthetic and 7x the compute.")
    cmp("real_only_28x", "mix_300M_real4x",
        "FIXED COMPUTE -- ~360M tokens of budget. More epochs, or synthetic?",
        "Matched token budget. Muennighoff et al. put useful real repetition near 4 epochs,\n"
        "  so 28 epochs should be deep into diminishing returns -- this is synthetic's best shot.")
    cmp("mix_300M_real4x", "mix_matched_tok",
        "TOTAL-TOKEN CONTROL -- was phase02o's real4x gain just a longer run?",
        "Both ~359M tokens; only the real-repeat count differs (x4 vs x1).")

    print("\n" + "=" * 83)
    print("PURE-REPEAT CURVE (no synthetic at all)")
    for n in ("real_only", "real_only_2x", "real_only_4x", "real_only_8x",
              "real_only_16x", "real_only_28x"):
        r = by.get(n)
        if r:
            rng = f"  [{r['ppl_min']:.2f}-{r['ppl_max']:.2f}]" if r["n"] > 1 else ""
            print(f"  {n:16s} n={r['n']} {r['tok_per_param']:>6.2f} tok/par  "
                  f"PPL {r['ppl_mean']:>8.2f}{rng}")
        else:
            print(f"  {n:16s} pending")


if __name__ == "__main__":
    main()
