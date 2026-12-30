"""Phase 24 summary: the Arm A vs Arm C gap, with a spread and a trend line.

Reads phase21_cirebonese.json, which now holds cells named <size>__<point> at
seed 42 and <size>__<point>__sN at the replication seeds, and answers the two
questions chain_phase24.sh was built for:

  1. Is the gap larger than seed-to-seed noise, at each size?
  2. Does the gap shrink monotonically with parameters, and where does the
     fitted line cross zero?

CAVEAT CARRIED THROUGH TO THE OUTPUT. prepare() caches one dataset per point,
so all seeds of a cell train on identical bytes. The spread here is optimiser
noise ONLY. Real replication would also resample which synthetic documents are
drawn, which can only add variance -- so every interval printed below is a lower
bound on the true one, and a gap that fails to clear this bar certainly fails to
clear the real one.
"""
import json
import math
import pathlib
import re

RESULTS = pathlib.Path(__file__).parent / "results" / "phase21_cirebonese.json"
ORDER = ["tiny", "small", "gpt2", "large"]


def collect():
    """-> {(size, point): [(seed, ood, ind, params, tokens), ...]}"""
    d = json.loads(RESULTS.read_text())
    out = {}
    for name, v in d.get("points", {}).items():
        if v.get("failed") or "HEADLINE_ood" not in v:
            continue
        m = re.match(r"^(?P<size>[a-z0-9]+)__(?P<point>.+?)(?:__s(?P<seed>\d+))?$", name)
        if not m:
            continue
        key = (m["size"], m["point"])
        out.setdefault(key, []).append((
            int(m["seed"] or v.get("seed", 42)),
            v["HEADLINE_ood"]["ood_ppl"],
            v["in_distribution"]["ppl"],
            v["params"], v["tokens"],
        ))
    for runs in out.values():
        runs.sort()
    return out


def mean_sd(xs):
    n = len(xs)
    mu = sum(xs) / n
    if n < 2:
        return mu, None
    return mu, math.sqrt(sum((x - mu) ** 2 for x in xs) / (n - 1))


def welch(a, b):
    """(t, df, cohen_d) for two small samples; None when either has n<2."""
    if len(a) < 2 or len(b) < 2:
        return None
    ma, sa = mean_sd(a)
    mb, sb = mean_sd(b)
    na, nb = len(a), len(b)
    va, vb = sa ** 2 / na, sb ** 2 / nb
    if va + vb == 0:
        return None
    t = (ma - mb) / math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (na - 1) + vb ** 2 / (nb - 1))
    pooled = math.sqrt(((na - 1) * sa ** 2 + (nb - 1) * sb ** 2) / (na + nb - 2))
    return t, df, ((ma - mb) / pooled if pooled else None)


def fit_line(xs, ys):
    """Least squares on (log10 params, gap). Returns slope, intercept, x0."""
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return None
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    icept = my - slope * mx
    x0 = (-icept / slope) if slope else None
    return slope, icept, x0


def main():
    data = collect()
    sizes = [s for s in ORDER if (s, "mixA_match") in data or (s, "mixC_match") in data]

    print("\nPHASE 24 -- Arm A vs Arm C at matched budget, with seed spread")
    print("=" * 78)
    print(f"{'size':7s} {'params':>9s} {'tok/par':>8s} {'arm':4s} {'n':>2s} "
          f"{'OOD mean':>9s} {'sd':>7s} {'seeds':>12s}")
    print("-" * 78)
    for size in sizes:
        for arm, point in (("A", "mixA_match"), ("C", "mixC_match")):
            runs = data.get((size, point))
            if not runs:
                continue
            oods = [r[1] for r in runs]
            mu, sd = mean_sd(oods)
            params, tokens = runs[0][3], runs[0][4]
            sds = "     --" if sd is None else f"{sd:7.2f}"
            print(f"{size:7s} {params/1e6:8.1f}M {tokens/params:8.2f} {arm:4s} "
                  f"{len(runs):2d} {mu:9.2f} {sds} "
                  f"{','.join(str(r[0]) for r in runs):>12s}")
    # The token budget is fixed across sizes, so tok/param falls as size rises.
    # Chinchilla is 20; nothing in this sweep is close, and the largest cell is
    # the most starved. Any claim about "capacity" has to survive that fact.
    print("\n(Chinchilla is 20 tok/param. Token budget is FIXED across sizes, "
          "so bigger = more starved,\nnot more capable -- the two are "
          "confounded in this design and only a fixed-size token\nsweep can "
          "separate them.)")

    print("\nGAP (Arm C minus Arm A -- positive means Arm A is better)")
    print("-" * 78)
    pts = []
    for size in sizes:
        A = data.get((size, "mixA_match"))
        C = data.get((size, "mixC_match"))
        if not (A and C):
            continue
        a, c = [r[1] for r in A], [r[1] for r in C]
        ma, mc = sum(a) / len(a), sum(c) / len(c)
        gap = mc - ma
        params = A[0][3]
        pts.append((math.log10(params), gap))
        w = welch(c, a)
        if w:
            t, df, d = w
            verdict = ("Arm A ahead of noise" if t > 2.0 else
                       "INSIDE NOISE -- not separable")
            extra = f"  t={t:+.2f} df={df:.1f} d={d:+.2f}  {verdict}"
        else:
            extra = "  n=1 per arm -- no error bar, do not report as a win"
        print(f"{size:7s} {params/1e6:8.1f}M  gap {gap:+8.2f} ppl"
              f"  ({ma:.2f} vs {mc:.2f}){extra}")

    if len(pts) >= 3:
        print("\nTREND across sizes")
        print("-" * 78)
        gaps = [g for _, g in pts]
        # Fit a line ONLY if the gaps are monotonic. A least-squares slope
        # through a non-monotonic curve is not a trend -- it is an artefact of
        # whichever end has the extreme value, and extrapolating it to a
        # "crossover" would invent a number the data does not contain.
        rising = all(b >= a for a, b in zip(gaps, gaps[1:]))
        falling = all(b <= a for a, b in zip(gaps, gaps[1:]))
        if not (rising or falling):
            peak = max(range(len(pts)), key=lambda i: gaps[i])
            print("  NON-MONOTONIC -- no line fitted, and no crossover "
                  "extrapolated.")
            print(f"  gap peaks at {10 ** pts[peak][0] / 1e6:.1f}M params "
                  f"({gaps[peak]:+.2f} ppl) and is lower on both sides:")
            print("    " + "  ".join(f"{10 ** x / 1e6:.1f}M:{g:+.1f}"
                                     for x, g in pts))
            # Two readings fit this shape and they have OPPOSITE implications,
            # so name both rather than picking the flattering one. Parameters
            # are the wrong x-axis for telling them apart: the token budget is
            # fixed across sizes, so more parameters means a more STARVED model,
            # not a more capable one. tok/param is printed above for that reason.
            # A gap is a difference of two curves, and the difference hides
            # which one moved. Print both arms' trajectories: if the gap closes
            # because the LOSER improved, that is a different mechanism from the
            # gap closing because the winner degraded, and the two imply
            # opposite things about what to build.
            print("\n  PER-ARM TRAJECTORY (what actually moved)")
            for arm, point in (("A", "mixA_match"), ("C", "mixC_match")):
                traj = []
                for size in sizes:
                    runs = data.get((size, point))
                    if not runs:
                        continue
                    mu, _ = mean_sd([r[1] for r in runs])
                    traj.append((runs[0][3], mu))
                if len(traj) < 2:
                    continue
                steps = "  ".join(
                    f"{p/1e6:.0f}M:{m:.1f}" for p, m in traj)
                deltas = [b - a for (_, a), (_, b) in zip(traj, traj[1:])]
                worsens = sum(1 for d in deltas if d > 0)
                shape = ("monotonically improving" if all(d < 0 for d in deltas)
                         else "monotonically degrading" if all(d > 0 for d in deltas)
                         else f"mixed ({worsens} of {len(deltas)} steps worsen)")
                print(f"    Arm {arm}: {steps}   [{shape}]")
            print("  If the arms move in OPPOSITE directions across the top of "
                  "the range, the gap is closing because")
            print("  the corpora scale differently with capacity -- not "
                  "because either recipe stopped working.")

            print("\n  Readings, and what this sweep can say about each:")
            print("    (a) CAPACITY WINDOW -- too small a model cannot exploit "
                  "the guidance, too large a one does not need it.")
            print("    (b) STARVATION EFFECT -- guidance pays when the model is "
                  "data-starved for its capacity.")
            print("        CONTRADICTED if the gap SHRINKS as tok/param falls: "
                  "the most starved cell would then")
            print("        have the smallest gap, which is the opposite of "
                  "what (b) predicts.")
            print("    (c) CORPUS DIVERSITY -- the arms' corpora differ in "
                  "internal diversity, not just token count,")
            print("        and diversity is what a larger model can exploit. "
                  "Predicts Arm C keeps improving with")
            print("        capacity while Arm A saturates or overfits.")
            print("  Separate these by varying tokens at FIXED size (phase27) "
                  "and exemplar count at fixed tokens.")
        else:
            f = fit_line([p[0] for p in pts], gaps)
            if f:
                slope, icept, x0 = f
                print(f"  monotonically {'rising' if rising else 'falling'}")
                print(f"  gap = {slope:+.2f} * log10(params) {icept:+.2f}")
                if x0 and slope < 0 and max(p[0] for p in pts) < x0 < 12:
                    print(f"  crosses zero at {10 ** x0 / 1e6:,.0f}M params -- "
                          f"above this, gap guidance buys nothing on this budget")
                elif slope >= 0:
                    print("  slope is positive: the advantage GROWS with "
                          "capacity over the range measured")
    else:
        print(f"\n(trend needs 3+ sizes with both arms; have {len(pts)})")

    print("\nNOTE: all seeds of a cell share one cached dataset, so these are "
          "optimiser-noise\nintervals only -- a lower bound on the true spread.")
    print("PHASE24 SUMMARY COMPLETE")


if __name__ == "__main__":
    main()
