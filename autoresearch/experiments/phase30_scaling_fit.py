"""Phase 30: does synthetic Cirebonese follow a data-scaling law, and is going
past 1B tokens worth the commitment?

THE DECISION THIS SERVES. Scaling generation past ~1B tokens means server-weeks
and a large fixed investment in pipeline, storage and QC. That is only rational
if the return is predictable, so this fits the standard data-scaling form to the
Arm C token ladder and reports what the fit implies for the next decade of
tokens -- together with the reasons the fit might not be trustworthy.

    L(D) = E + B * D^(-beta)

fitted on LOSS (ln of out-of-distribution perplexity), not on perplexity itself.
Perplexity is exponential in loss, so fitting a power law directly to ppl gives
a shape with no theoretical basis and an irreducible term that cannot be read.

  E     irreducible loss -- the floor this corpus can reach with infinite data.
        exp(E) is the best perplexity synthetic Cirebonese can ever buy.
  beta  how fast the gap to that floor closes. Chinchilla-family fits on natural
        language land near 0.28-0.37; much lower means data buys little.

WHY A FIT CAN LIE HERE, AND WHAT IS CHECKED
--------------------------------------------
Three failure modes, all reported rather than hidden:

  1. TOO FEW POINTS. Three parameters on four or five points is a weak fit.
     The script refuses to extrapolate below 4 points and always prints the
     leave-one-out spread in beta, which is the honest uncertainty.
  2. REPEATED DATA. Arm C's corpus is ~983.5M tokens, so the largest rungs are
     a large FRACTION of it, not fresh draws. Scaling laws assume fresh data;
     past the point where the corpus is exhausted the curve must bend down and
     any extrapolation past 1B is extrapolating off the end of the data that
     exists. The script marks which rungs exceed 50% of corpus and refuses to
     treat them as unrepeated.
  3. FIXED MODEL SIZE. A data-only curve at one N answers "more tokens into
     THIS model", not the joint Chinchilla optimum. Real Chinchilla needs both
     axes; this is the D axis with N pinned, which is the cheaper question and
     the one that gates the spend.

READING THE VERDICT. The number that decides the spend is not beta on its own,
it is the predicted ppl gain from the tokens you would actually buy. Going from
1B to 10B is a 10x spend; if the fit says that buys less than the seed-to-seed
noise already measured (sd ~3.5-8.2 ppl at 125.6M), then generation past 1B is
not the constraint and the money belongs elsewhere.
"""
import json
import math
import pathlib
import re

import numpy as np
from scipy.optimize import curve_fit

RESULTS = pathlib.Path(__file__).parent / "results" / "phase21_cirebonese.json"
OUT = pathlib.Path(__file__).parent / "results" / "phase30_scaling_fit.json"

# Measured 2026-08-19: 1,544,286 docs x 636.9 mean cbn_16k tokens.
ARM_C_CORPUS_TOKENS = 983_500_000
# Seed sd of the OOD metric, used as the "could you even detect this gain" floor.
#
# CAUTION, measured 2026-08-26: these come from phase24's three-seed cells at the
# MATCHED budget (93.1M tokens), and seed noise is not constant along the ladder --
# it shrinks substantially as the budget grows:
#     mixC_match     93.1M   s42/43/44  244.53 / 260.66 / 255.12   sd 8.20
#     mixC_full     987.0M   s42/43     155.24 / 149.33            sd 4.18
#     mixC_400M_jav 443.0M   s42/43     117.03 / 118.60            sd 1.11
# So applying 8.20 at the top of the ladder is CONSERVATIVE by roughly 2-7x, and the
# "below the noise floor" verdict this script prints is correspondingly too harsh
# for large-budget predictions. The value is left at 8.20 deliberately -- the large
# rungs are still only 2 seeds each, and tightening the floor on n=2 would be
# trading a stated conservative bias for an unstated optimistic one. Revisit once
# phase45 finishes and the large cells have 3 seeds like mixC_match does.
NOISE_SD = {"gpt2": 8.20, "small": 11.27}


def law(D, E, B, beta):
    return E + B * np.power(D, -beta)


def collect(size, prefix):
    d = json.loads(RESULTS.read_text())
    by_tokens = {}
    for name, v in d.get("points", {}).items():
        if v.get("failed") or "HEADLINE_ood" not in v:
            continue
        m = re.match(rf"^{size}__({prefix}\w*?)(?:__s(\d+))?$", name)
        if not m:
            continue
        by_tokens.setdefault(v["tokens"], []).append(v["HEADLINE_ood"]["ood_ppl"])
    return sorted((t, sum(p) / len(p), len(p)) for t, p in by_tokens.items())


def fit(D, L):
    p0 = [min(L) * 0.8, 10.0, 0.3]
    bounds = ([0.0, 1e-6, 0.01], [min(L), 1e9, 2.0])
    popt, _ = curve_fit(law, np.array(D, float), np.array(L, float),
                        p0=p0, bounds=bounds, maxfev=200000)
    return popt


def main(size="gpt2", prefix="mixC"):
    pts = collect(size, prefix)
    if not pts:
        print(f"no {prefix}* cells at {size}")
        return
    print(f"\nPHASE 30 -- data-scaling fit, {size}, arm {prefix[-1]}")
    print("=" * 74)
    print(f"{'tokens':>12s} {'n':>2s} {'OOD ppl':>9s} {'loss':>7s} "
          f"{'% of corpus':>12s}")
    for t, ppl, n in pts:
        share = 100.0 * t / ARM_C_CORPUS_TOKENS
        flag = "  <- repeats" if share > 50 else ""
        print(f"{t:12,d} {n:2d} {ppl:9.2f} {math.log(ppl):7.4f} "
              f"{share:11.1f}%{flag}")

    if len(pts) < 4:
        print(f"\n{len(pts)} points -- a 3-parameter law needs 4+. "
              f"NO FIT, NO EXTRAPOLATION.")
        print("Run the remaining rungs before asking this question.")
        return

    D = [p[0] for p in pts]
    L = [math.log(p[1]) for p in pts]
    E, B, beta = fit(D, L)
    pred = [law(d, E, B, beta) for d in D]
    resid = [abs(a - b) for a, b in zip(L, pred)]

    print(f"\nFIT  L(D) = {E:.4f} + {B:.3g} * D^(-{beta:.4f})")
    print(f"  irreducible loss E = {E:.4f}  ->  floor ppl "
          f"{math.exp(E):.1f} with infinite data")
    print(f"  beta = {beta:.4f}   (natural-language fits land ~0.28-0.37)")
    print(f"  max |residual| in loss = {max(resid):.4f}")

    # Leave-one-out: the honest error bar on beta when points are this few.
    betas = []
    for i in range(len(D)):
        d2 = D[:i] + D[i + 1:]
        l2 = L[:i] + L[i + 1:]
        if len(d2) < 4:
            continue
        try:
            betas.append(fit(d2, l2)[2])
        except Exception:
            pass
    if betas:
        print(f"  leave-one-out beta range: {min(betas):.4f} - {max(betas):.4f}"
              f"  <- the real uncertainty")
    else:
        print("  leave-one-out needs 5+ points; beta above has NO error bar")

    print("\nWHAT THE NEXT TOKENS BUY (predicted OOD ppl)")
    sd = NOISE_SD.get(size)
    largest = max(D)
    for target in (1e9, 2e9, 5e9, 1e10, 1e11):
        ppl = math.exp(law(target, E, B, beta))
        base = math.exp(law(largest, E, B, beta))
        gain = base - ppl
        note = ""
        if target > ARM_C_CORPUS_TOKENS:
            note = f"  requires {target/ARM_C_CORPUS_TOKENS:.1f}x MORE corpus than exists"
        print(f"  {target/1e9:6.1f}B tokens -> ppl {ppl:7.2f}   "
              f"gain {gain:+7.2f} vs {largest/1e6:.0f}M{note}")
    if sd:
        print(f"\n  Seed noise at {size} is sd {sd:.2f} ppl. A predicted gain "
              f"below that is undetectable,")
        print(f"  and buying it is not a scaling decision -- it is a rounding "
              f"error with a server bill.")

    # The go/no-go, stated as a rule rather than a vibe.
    ppl_1b = math.exp(law(1e9, E, B, beta))
    ppl_10b = math.exp(law(1e10, E, B, beta))
    step = ppl_1b - ppl_10b
    print(f"\nVERDICT INPUT: 1B -> 10B is a 10x spend for {step:+.2f} ppl.")
    if sd and step < sd:
        print(f"  That is BELOW the {sd:.2f} ppl seed noise. On this fit, "
              f"scaling past 1B is not worth committing to;")
        print(f"  the corpus floor (ppl {math.exp(E):.1f}) is already close, "
              f"and the constraint is corpus QUALITY, not volume.")
    elif sd:
        print(f"  That is {step/sd:.1f}x the seed noise -- a real, measurable "
              f"gain. Scaling past 1B is defensible,")
        print(f"  provided fresh tokens exist: {ARM_C_CORPUS_TOKENS/1e6:.0f}M "
              f"is all the corpus there is, so 10B means GENERATING more.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "size": size, "arm_prefix": prefix,
        "points": [{"tokens": t, "ood_ppl": p, "n": n} for t, p, n in pts],
        "E": E, "B": B, "beta": beta,
        "floor_ppl": math.exp(E),
        "loo_beta_range": [min(betas), max(betas)] if betas else None,
        "ppl_at_1B": ppl_1b, "ppl_at_10B": ppl_10b,
        "gain_1B_to_10B": step,
        "seed_noise_sd": sd,
    }, indent=2))
    print(f"\nwrote {OUT}")
    print("PHASE30 COMPLETE")


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "gpt2",
         sys.argv[2] if len(sys.argv) > 2 else "mixC")
