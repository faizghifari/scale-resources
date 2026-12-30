"""Tables from dv/results with paired bootstrap CIs.

  analyze.py table [PATTERN]          ppl dev/test per run (+ 95% CI on dev)
  analyze.py d1                       D1 gate: each selection vs the random baseline, per language
  analyze.py pair RUN_A RUN_B [SET]   paired bootstrap of log-ppl difference (A - B)
Paired = the same resampled eval documents for both runs, so doc difficulty cancels.
"""
import glob
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

D = Path(os.environ.get("S4_ROOT", "/root/s4")) / "dv"
B = 2000


def load(name):
    return json.loads((D / "results" / f"{name}.json").read_text())


def arr(r, s):
    return np.asarray(r[s]["doc_nll"]), np.asarray(r[s]["doc_cnt"])


def boot_ppl(nll, cnt, rng):
    n = len(nll)
    ix = rng.integers(0, n, (B, n))
    return np.exp(nll[ix].sum(1) / cnt[ix].sum(1))


def paired(ra, rb, s="eval_dev", seed=0):
    rng = np.random.default_rng(seed)
    na, ca = arr(ra, s)
    nb, cb = arr(rb, s)
    assert (ca == cb).all()
    n = len(na)
    ix = rng.integers(0, n, (B, n))
    d = na[ix].sum(1) / ca[ix].sum(1) - nb[ix].sum(1) / cb[ix].sum(1)   # log-ppl diff
    point = na.sum() / ca.sum() - nb.sum() / cb.sum()
    return point, np.percentile(d, 2.5), np.percentile(d, 97.5)


def table(pat="*"):
    rng = np.random.default_rng(0)
    for f in sorted(glob.glob(str(D / "results" / f"{pat}.json"))):
        r = json.loads(Path(f).read_text())
        bs = boot_ppl(*arr(r, "eval_dev"), rng)
        print(f"{Path(f).stem:40s} tok {r['total_tokens'] / 1e6:7.1f}M  dev {r['eval_dev']['ppl']:9.2f} "
              f"[{np.percentile(bs, 2.5):8.1f},{np.percentile(bs, 97.5):8.1f}]  test {r['eval_test']['ppl']:9.2f}  "
              f"{r['train_seconds'] / 60:5.1f} min")


def d1():
    """Each D1 selection vs the mean of the three random-sample seeds (same data, seed noise)."""
    for lang in ["ban", "cbn", "min", "ace", "bug"]:
        rand = [load(f"15_w1v2_{lang}_R1_S25rand_s{s}") for s in (0, 1, 2)
                if (D / "results" / f"15_w1v2_{lang}_R1_S25rand_s{s}.json").exists()]
        if not rand:
            continue
        rp = [r["eval_dev"]["ppl"] for r in rand]
        lr = np.log(rp)
        sd = np.std(lr, ddof=1) if len(lr) > 1 else float("nan")
        print(f"\n{lang}: random x{len(rand)} dev ppl {np.exp(lr.mean()):.2f}  seed sd(log ppl) {sd:.4f}  "
              f"[{', '.join(f'{x:.1f}' for x in rp)}]")
        groups = {}
        for f in sorted(glob.glob(str(D / "results" / f"25_d1_{lang}_*.json"))):
            r = json.loads(Path(f).read_text())
            groups.setdefault(Path(f).stem.rsplit("_s", 1)[0], []).append(r)
        for g, rs in groups.items():
            lp = np.log([r["eval_dev"]["ppl"] for r in rs])
            d = lp.mean() - lr.mean()
            p, lo, hi = paired(rs[0], rand[0])
            print(f"  {g:30s} n={len(rs)} dev {np.exp(lp.mean()):9.2f}  vs random {(math.exp(d) - 1) * 100:+6.1f}%  "
                  f"= {d / sd:+5.1f} seed-sd   (eval-only CI s0 vs rand s0 [{lo:+.3f},{hi:+.3f}])")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "table":
        table(*(sys.argv[2:3] or ["*"]))
    elif cmd == "d1":
        d1()
    elif cmd == "pair":
        print(paired(load(sys.argv[2]), load(sys.argv[3]), *(sys.argv[4:5] or ["eval_dev"])))
