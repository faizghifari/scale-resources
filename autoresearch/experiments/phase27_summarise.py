"""Phase 27 summary: Arm C's data-scaling curve against Arm A's fixed point.

phase24 asks which recipe is better PER TOKEN, by capping Arm C at Arm A's
88.9M-token budget. This asks the question that decides what to build: Arm C's
corpus holds ~983.5M tokens (11.1x the cap) because translation scales with a
bilingual lexicon, while gap guidance is bounded by an 840,254-item exemplar
pool. If Arm C catches up when it is allowed to spend what it has, "Arm A wins"
is a statement about token efficiency and not about the end product.

WHAT THIS CAN AND CANNOT CONCLUDE. Arm A is a horizontal line here, not a curve,
because its corpus is exhausted -- there is no more Arm A data to give it at this
exemplar pool size. So a crossing means "Arm C overtakes Arm A AT ARM A'S
CEILING", which is the practically decisive comparison but NOT evidence that Arm
A would lose given equal data. Lifting Arm A's ceiling needs either a bigger
exemplar pool or fleet-scale regeneration; both are tracked separately.
"""
import json
import math
import pathlib
import re

RESULTS = pathlib.Path(__file__).parent / "results" / "phase21_cirebonese.json"
ORDER = ["tiny", "small", "gpt2", "large"]


def collect():
    """-> {size: {point: [(seed, ood, params, tokens), ...]}}"""
    d = json.loads(RESULTS.read_text())
    out = {}
    for name, v in d.get("points", {}).items():
        if v.get("failed") or "HEADLINE_ood" not in v:
            continue
        m = re.match(r"^(?P<size>[a-z0-9]+)__(?P<point>.+?)(?:__s(?P<seed>\d+))?$", name)
        if not m:
            continue
        out.setdefault(m["size"], {}).setdefault(m["point"], []).append((
            int(m["seed"] or v.get("seed", 42)),
            v["HEADLINE_ood"]["ood_ppl"], v["params"], v["tokens"],
        ))
    return out


def mean_sd(xs):
    n = len(xs)
    mu = sum(xs) / n
    if n < 2:
        return mu, None
    return mu, math.sqrt(sum((x - mu) ** 2 for x in xs) / (n - 1))


def main():
    data = collect()
    print("\nPHASE 27 -- Arm C data scaling vs Arm A's capped budget")
    print("=" * 78)

    for size in ORDER:
        pts = data.get(size)
        if not pts:
            continue
        armc = {p: r for p, r in pts.items() if p.startswith("mixC")}
        arma = pts.get("mixA_match")
        if not armc:
            continue

        print(f"\n{size}")
        print("-" * 78)
        rows = []
        for point, runs in armc.items():
            oods = [r[1] for r in runs]
            mu, sd = mean_sd(oods)
            rows.append((runs[0][3], point, mu, sd, len(runs), runs[0][2]))
        rows.sort()

        ref_mu = ref_sd = None
        if arma:
            a_oods = [r[1] for r in arma]
            ref_mu, ref_sd = mean_sd(a_oods)

        print(f"  {'point':22s} {'tokens':>9s} {'tok/par':>8s} {'n':>2s} "
              f"{'OOD':>9s} {'sd':>7s}  vs Arm A")
        for tokens, point, mu, sd, n, params in rows:
            sds = "     --" if sd is None else f"{sd:7.2f}"
            if ref_mu is None:
                delta = ""
            else:
                d = mu - ref_mu
                # Arm A's own seed spread is the only honest yardstick here:
                # these Arm C rungs are mostly n=1, so a difference smaller than
                # Arm A's sd is not a difference.
                if ref_sd and abs(d) < ref_sd:
                    delta = f"  {d:+7.2f}  INSIDE Arm A's seed spread"
                else:
                    delta = f"  {d:+7.2f}" + ("  Arm C AHEAD" if d < 0 else "")
            print(f"  {point:22s} {tokens/1e6:8.1f}M {tokens/params:8.2f} "
                  f"{n:2d} {mu:9.2f} {sds}{delta}")

        if ref_mu is not None:
            r = f"{ref_sd:.2f}" if ref_sd else "--"
            print(f"  {'mixA_match (ceiling)':22s} "
                  f"{arma[0][3]/1e6:8.1f}M {arma[0][3]/arma[0][2]:8.2f} "
                  f"{len(arma):2d} {ref_mu:9.2f} {r:>7s}   <- Arm A has no more "
                  f"data to give")

        # Is the curve still going down? If the best rung is the largest budget
        # tried, the measurement has not found a floor and the next rung is
        # still worth its GPU-hours. Saying so explicitly stops the ladder from
        # being read as "Arm C plateaus here" when it simply stopped.
        if len(rows) >= 2:
            best = min(rows, key=lambda r: r[2])
            if best[0] == rows[-1][0]:
                print(f"  STILL DESCENDING at the largest budget tried "
                      f"({rows[-1][0]/1e6:.1f}M) -- no floor found; the next "
                      f"rung is still informative.")
            else:
                print(f"  floor at {best[1]} ({best[0]/1e6:.1f}M tokens); "
                      f"larger budgets did not improve on it.")

    print("\nRead: Arm A is a horizontal line, not a curve -- its corpus is "
          "exhausted at this exemplar\npool size. A crossing therefore means "
          "'Arm C overtakes Arm A AT ARM A'S CEILING', which is the\n"
          "build decision, not a claim that Arm A loses given equal data.")
    print("PHASE27 SUMMARY COMPLETE")


if __name__ == "__main__":
    main()
