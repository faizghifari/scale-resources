"""D2 bucket specs and D3 random-mixture specs.

  mixes.py d2 LANG                 10 buckets = reallm quintile x score half; R1 + 8M from bucket (smallest cbn bucket is 8.9M), 2 seeds
  mixes.py d3 LANG SIGNAL [N]      N random mixtures (default 24) at a fixed 50M-token total, 1 seed
  mixes.py fit [SIGNAL]            fit + leave-one-out the mixture->dev log-ppl regression per language
  mixes.py validate                queue each language's predicted-best mixture, 2 seeds (45_val_*)
  mixes.py al ROUND                refit on every finished mixture run; queue a trust-region "safe" and an
                                   two "explore" picks per language, 2 seeds (46_alROUND_*)
  mixes.py rep [SEED]              second seed of every D3 mixture (48_d3rep_*)
  mixes.py final                   each language's best-mean (>= 2 seeds) mixture at 125M (61_fin_*)
  mixes.py transfer [K]            K D3 mixtures per language spread over the observed range, at 125M (60_tr_*)

D3 components (weights w, Dirichlet(1) sample, sum 1, total T = 50M tokens):
  real   -> repeats = w*T / real_tokens, capped at 4 (the measured repetition limit);
            the excess is moved to the other components proportionally
  sg/sm/sb -> synthetic good / middle / bad thirds by SIGNAL (from D1's best signal)
  neigh  -> Indonesian (cbn: Javanese)
Fractional real repeats are realised as floor(r) full copies + a uniform prefix of the rest.
Prompt-leak docs (feat column `leak`, features.py leak) are excluded from every bucket/third.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

S4 = Path(os.environ.get("S4_ROOT", "/root/s4"))
D = S4 / "dv"
M = 1_000_000
T = 50 * M
SIGN = {"reallm": +1, "ml": +1, "score": -1, "glued": +1}


def real_tokens(lang):
    off = np.load(S4 / "tok_parts" / lang / "real.off.npy")
    return int(off[-1])


def d2(lang):
    import pandas as pd
    df = pd.read_parquet(D / "feat" / f"{lang}.parquet")
    df = df[~df["leak"]]                     # positions below are still stored-order rows
    q = pd.qcut(df["reallm"].rank(method="first"), 5, labels=False)
    sc = df["score"].fillna(df["score"].median())
    h = (sc.rank(method="first") > len(sc) / 2).astype(int)
    rng = np.random.default_rng(0)
    for a in range(5):
        for b in range(2):
            ix = df.index.to_numpy()[np.where((q == a) & (h == b))[0]]
            f = f"sel/d2_{lang}_q{a}h{b}.npy"
            np.save(D / f, rng.permutation(ix))
            for seed in (0, 1):
                name = f"35_d2_{lang}_q{a}h{b}_s{seed}"
                spec = {"name": name, "lang": lang, "size": "proxy", "seed": seed, "save": False,
                        "components": [{"comp": "real", "repeats": 1},
                                       {"comp": "syn", "idx": f, "tokens": 8 * M}]}
                (D / "queue" / f"{name}.json").write_text(json.dumps(spec))
            print(name, len(ix))


def thirds(lang, signal):
    import pandas as pd
    df = pd.read_parquet(D / "feat" / f"{lang}.parquet")
    v = df[signal].to_numpy(dtype=float) * SIGN[signal]
    idx = np.where(np.isfinite(v) & ~df["leak"].to_numpy())[0]
    order = idx[np.argsort(v[idx], kind="stable")]
    k = len(order) // 3
    rng = np.random.default_rng(1)
    out = {}
    for name, part in (("sg", order[:k]), ("sm", order[k:2 * k]), ("sb", order[2 * k:])):
        f = f"sel/d3_{lang}_{signal}_{name}.npy"
        np.save(D / f, rng.permutation(part))
        out[name] = f
    return out


def mix_components(lang, w, files, rtok):
    """w: dict over real/sg/sm/sb/neigh summing to 1 -> spec components + realised weights."""
    w = dict(w)
    r = w["real"] * T / rtok
    if r > 4:
        excess = (r - 4) * rtok / T
        w["real"] = 4 * rtok / T
        rest = [k for k in w if k != "real"]
        s = sum(w[k] for k in rest)
        for k in rest:
            w[k] += excess * (w[k] / s if s > 0 else 1 / len(rest))
        r = 4.0
    comps = []
    full = int(np.floor(r))
    if full:
        comps.append({"comp": "real", "repeats": full})
    frac = (r - full) * rtok
    if frac >= 1e5:
        comps.append({"comp": "real", "tokens": float(frac)})
    for k in ("sg", "sm", "sb"):
        if w[k] * T >= 1e5:
            comps.append({"comp": "syn", "idx": files[k], "tokens": float(w[k] * T)})
    if w["neigh"] * T >= 1e5:
        comps.append({"comp": "neigh", "tokens": float(w["neigh"] * T)})
    return comps, w


def d3(lang, signal, n=24, seed=0):
    files = thirds(lang, signal)
    rtok = real_tokens(lang)
    rng = np.random.default_rng(seed + ["ban", "cbn", "min", "ace", "bug"].index(lang) * 101)
    keys = ["real", "sg", "sm", "sb", "neigh"]
    plan = []
    for i in range(int(n)):
        w = dict(zip(keys, rng.dirichlet(np.ones(len(keys)))))
        comps, wr = mix_components(lang, w, files, rtok)
        name = f"40_d3_{lang}_m{i:02d}_s0"
        spec = {"name": name, "lang": lang, "size": "proxy", "seed": 0, "save": False,
                "components": comps, "mix_weights": wr, "mix_signal": signal}
        (D / "queue" / f"{name}.json").write_text(json.dumps(spec))
        plan.append({"name": name, **{k: round(v, 4) for k, v in wr.items()}})
    (D / f"d3_plan_{lang}.json").write_text(json.dumps(plan, indent=1))
    print(lang, signal, len(plan), "mixtures; real tokens", rtok)


def feats_of(w, rtok):
    """Regression features of a realised mixture (fixed total T)."""
    r = w["real"] * T / rtok
    return [w["real"], w["sg"], w["sm"], w["sb"], w["neigh"], np.log1p(r), r ** 2]


def feats2(w, rtok):
    """fit2 features: weights + log(1+real repeats). Dropping D3's r**2 term lowered grouped-LOO error
    (ban 0.050 -> 0.039 log-ppl, others equal) and stops the optimiser chasing the repeat cap."""
    return [w["real"], w["sg"], w["sm"], w["sb"], w["neigh"], np.log1p(w["real"] * T / rtok)]


def fit(signal=None):
    """Per language: ridge on mixture features -> dev log-ppl; LOO error; predicted optimum.
    Returns {lang: {"pred_ppl", "weights", "signal", "loo_spearman"}}."""
    from sklearn.linear_model import RidgeCV
    out = {}
    for lang in ["ban", "cbn", "min", "ace", "bug"]:
        pf = D / f"d3_plan_{lang}.json"
        if not pf.exists():
            continue
        rtok = real_tokens(lang)
        X, y = [], []
        for p in json.loads(pf.read_text()):
            rf = D / "results" / f"{p['name']}.json"
            if not rf.exists():
                continue
            r = json.loads(rf.read_text())
            X.append(feats_of(r["spec"]["mix_weights"], rtok))
            sig = r["spec"]["mix_signal"]
            y.append(np.log(r["eval_dev"]["ppl"]))
        if len(y) < 8:
            print(lang, "only", len(y), "mixtures done")
            continue
        X, y = np.array(X), np.array(y)
        loo = []
        for i in range(len(y)):
            m = RidgeCV(alphas=np.logspace(-4, 2, 13)).fit(np.delete(X, i, 0), np.delete(y, i))
            loo.append(m.predict(X[i:i + 1])[0])
        loo = np.array(loo)
        from scipy.stats import spearmanr
        rho = spearmanr(loo, y).correlation
        m = RidgeCV(alphas=np.logspace(-4, 2, 13)).fit(X, y)
        rng = np.random.default_rng(0)
        best = None
        for _ in range(20000):
            w = dict(zip(["real", "sg", "sm", "sb", "neigh"], rng.dirichlet(np.ones(5))))
            _, wr = mix_components(lang, w, {"sg": "", "sm": "", "sb": ""}, rtok)
            p = m.predict(np.array([feats_of(wr, rtok)]))[0]
            if best is None or p < best[0]:
                best = (p, wr)
        print(f"{lang}: n={len(y)} LOO spearman {rho:.3f}  LOO MAE {np.abs(loo - y).mean():.4f} log-ppl  "
              f"observed best {np.exp(y.min()):.1f}  predicted best {np.exp(best[0]):.1f} at "
              + ", ".join(f"{k}={v:.2f}" for k, v in best[1].items()))
        out[lang] = {"pred_ppl": float(np.exp(best[0])), "weights": best[1], "signal": sig,
                     "loo_spearman": float(rho), "n": len(y)}
    return out


def validate():
    """Queue each language's predicted-best mixture (2 seeds) to test the predictor directly."""
    res = fit()
    for lang, v in res.items():
        files = {k: f"sel/d3_{lang}_{v['signal']}_{k}.npy" for k in ("sg", "sm", "sb")}
        comps, wr = mix_components(lang, v["weights"], files, real_tokens(lang))
        for seed in (0, 1):
            name = f"45_val_{lang}_best_s{seed}"
            spec = {"name": name, "lang": lang, "size": "proxy", "seed": seed, "save": False,
                    "components": comps, "mix_weights": wr, "mix_signal": v["signal"],
                    "predicted_dev_ppl": v["pred_ppl"]}
            (D / "queue" / f"{name}.json").write_text(json.dumps(spec))
        print("queued", lang, f"predicted {v['pred_ppl']:.1f}", comps)


KEYS = ["real", "sg", "sm", "sb", "neigh"]


def collect(lang):
    """Every finished proxy run of `lang` that carries mix_weights (D3, validation, AL rounds, replicates).
    Returns X (features), W (realised weights), y (dev log-ppl), groups (mixture id, seeds share one)."""
    rtok = real_tokens(lang)
    X, W, y, g, sig = [], [], [], [], None
    for rf in sorted((D / "results").glob("*.json")):
        r = json.loads(rf.read_text())
        if not isinstance(r, dict):              # d3_plan_*.json lists
            continue
        s = r.get("spec", {})
        if s.get("lang") != lang or s.get("size") != "proxy" or "mix_weights" not in s:
            continue
        X.append(feats2(s["mix_weights"], rtok))
        W.append([s["mix_weights"][k] for k in KEYS])
        y.append(np.log(r["eval_dev"]["ppl"]))
        g.append(s.get("mix_id", s["name"].rsplit("_s", 1)[0]))
        sig = s["mix_signal"]
    return np.array(X), np.array(W), np.array(y), np.array(g), sig, rtok


def _ridge():
    from sklearn.linear_model import RidgeCV
    return RidgeCV(alphas=np.logspace(-4, 2, 13))


def fit2(lang, n_boot=64, n_cand=20000):
    """Grouped-LOO check, then a bootstrap ensemble over mixtures; candidates restricted to a trust
    region (L1 weight distance to the nearest trained mixture <= median nearest-neighbour distance).
    safe = argmin(mean + sd) inside it; explore1/explore2 = argmin(mean - sd) inside twice that radius,
    at least tau/2 from every trained mixture and from the picks before them."""
    from scipy.stats import spearmanr
    X, W, y, g, sig, rtok = collect(lang)
    ug = np.unique(g)
    loo = np.empty_like(y)
    for u in ug:
        te = g == u
        loo[te] = _ridge().fit(X[~te], y[~te]).predict(X[te])
    gm = {u: y[g == u].mean() for u in ug}
    rho = spearmanr([loo[g == u].mean() for u in ug], [gm[u] for u in ug]).correlation
    Wg = np.array([W[g == u][0] for u in ug])
    nn = np.array([np.sort(np.abs(Wg - w).sum(1))[1] for w in Wg])
    tau = float(np.median(nn))
    rng = np.random.default_rng(0)
    cand, cf = [], []
    for _ in range(n_cand):
        _, wr = mix_components(lang, dict(zip(KEYS, rng.dirichlet(np.ones(5)))), {"sg": "", "sm": "", "sb": ""}, rtok)
        cand.append(wr)
        cf.append(feats2(wr, rtok))
    cf = np.array(cf)
    cw = np.array([[w[k] for k in KEYS] for w in cand])
    dist = np.min(np.abs(cw[:, None, :] - Wg[None, :, :]).sum(2), 1)
    preds = []
    for _ in range(n_boot):
        pick = rng.choice(ug, len(ug), replace=True)
        ix = np.concatenate([np.where(g == u)[0] for u in pick])
        preds.append(_ridge().fit(X[ix], y[ix]).predict(cf))
    preds = np.array(preds)
    mu, sd = preds.mean(0), preds.std(0)
    out = {"lang": lang, "signal": sig, "n_runs": len(y), "n_mix": len(ug), "loo_spearman": float(rho),
           "loo_mae": float(np.abs(loo - y).mean()), "tau": tau,
           "observed_best": float(np.exp(min(gm.values()))),
           "observed_best_mix": min(gm, key=gm.get)}
    chosen = []
    for tag, score, rad in (("safe", mu + sd, tau), ("explore1", mu - sd, 2 * tau), ("explore2", mu - sd, 2 * tau)):
        ok = dist <= rad
        if tag != "safe":
            ok &= dist >= tau / 2
        for j in chosen:
            ok &= np.abs(cw - cw[j]).sum(1) >= tau / 2
        ok = np.where(ok)[0]
        i = ok[np.argmin(score[ok])]
        chosen.append(i)
        out[tag] = {"weights": cand[i], "pred_ppl": float(np.exp(mu[i])), "pred_sd": float(sd[i]),
                    "dist": float(dist[i])}
    return out


def al(rnd):
    """Active-learning round `rnd`: refit on everything, queue safe + 2 explore picks, 2 seeds each."""
    rnd = int(rnd)
    log = []
    for lang in ["ban", "cbn", "min", "ace", "bug"]:
        v = fit2(lang)
        log.append(v)
        files = {k: f"sel/d3_{lang}_{v['signal']}_{k}.npy" for k in ("sg", "sm", "sb")}
        print(f"{lang}: runs={v['n_runs']} mixes={v['n_mix']} LOO rho={v['loo_spearman']:.3f} "
              f"MAE={v['loo_mae']:.4f} tau={v['tau']:.3f} observed best {v['observed_best']:.1f} ({v['observed_best_mix']})")
        for tag in ("safe", "explore1", "explore2"):
            p = v[tag]
            comps, wr = mix_components(lang, p["weights"], files, real_tokens(lang))
            mid = f"46_al{rnd}_{lang}_{tag}"
            print(f"   {tag:7s} pred {p['pred_ppl']:.1f} +- {p['pred_sd']:.3f} dist {p['dist']:.3f}  "
                  + " ".join(f"{k}={x:.2f}" for k, x in wr.items()))
            for seed in (0, 1):
                name = f"{mid}_s{seed}"
                spec = {"name": name, "lang": lang, "size": "proxy", "seed": seed, "save": False,
                        "components": comps, "mix_weights": wr, "mix_signal": v["signal"], "mix_id": mid,
                        "predicted_dev_ppl": p["pred_ppl"], "predicted_sd": p["pred_sd"]}
                (D / "queue" / f"{name}.json").write_text(json.dumps(spec))
    (D / f"al{rnd}_log.json").write_text(json.dumps(log, indent=1, default=float))


def rep(seed=1):
    """Second seed of every D3 mixture (names 48_d3rep_*, mix_id = the D3 mixture)."""
    for pf in sorted(D.glob("d3_plan_*.json")):
        for p in json.loads(pf.read_text()):
            s = json.loads((D / "results" / f"{p['name']}.json").read_text())["spec"]
            mid = s["name"].rsplit("_s", 1)[0]
            s.update(name=f"48_d3rep_{mid[6:]}_s{seed}", seed=int(seed), mix_id=mid)
            (D / "queue" / f"{s['name']}.json").write_text(json.dumps(s))
    print("queued replicates")


def transfer(k=4):
    """125M runs of k D3 mixtures per language spread over the observed range (best, worst, quantiles)."""
    for lang in ["ban", "cbn", "min", "ace", "bug"]:
        X, W, y, g, sig, rtok = collect(lang)
        d3 = sorted({u for u in g if u.startswith("40_d3_")}, key=lambda u: y[g == u].mean())
        pick = [d3[int(round(q * (len(d3) - 1)))] for q in np.linspace(0, 1, int(k))]
        for u in pick:
            s = json.loads((D / "results" / f"{u}_s0.json").read_text())["spec"]
            s.update(name=f"60_tr_{u[6:]}_s0", size="base", seed=0, mix_id=u)
            (D / "queue" / f"{s['name']}.json").write_text(json.dumps(s))
            print("queued", s["name"], f"proxy {np.exp(y[g == u].mean()):.1f}")


def final():
    """Per language, the mixture with the best mean dev ppl over >= 2 seeds, queued at 125M (61_fin_*)."""
    for lang in ["ban", "cbn", "min", "ace", "bug"]:
        X, W, y, g, sig, rtok = collect(lang)
        gm = {u: y[g == u].mean() for u in np.unique(g) if (g == u).sum() >= 2}
        u = min(gm, key=gm.get)
        src = next(f for f in sorted((D / "results").glob("*.json"))
                   if isinstance(r := json.loads(f.read_text()), dict)
                   and r.get("spec", {}).get("lang") == lang and r["spec"].get("size") == "proxy"
                   and r["spec"].get("mix_id", r["spec"]["name"].rsplit("_s", 1)[0]) == u)
        s = json.loads(src.read_text())["spec"]
        s.update(name=f"61_fin_{lang}_s0", size="base", seed=0, mix_id=u, proxy_mean_dev_ppl=float(np.exp(gm[u])))
        (D / "queue" / f"{s['name']}.json").write_text(json.dumps(s))
        print("queued", s["name"], u, f"proxy mean {np.exp(gm[u]):.1f} over {(g == u).sum()} seeds")


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
