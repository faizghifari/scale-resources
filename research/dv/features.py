"""Per-doc features of the synthetic sample, D1 selections, and annotation items.

  features.py feats LANG     -> dv/feat/<lang>.parquet (one row per syn doc, stored order)
  features.py d1 LANG        -> dv/sel/d1_<lang>_<signal>_{top,bot}.npy + specs in dv/queue
  features.py annot LANG     -> dv/annot/<lang>_items.json (+ _key.json, never shown to annotators)

Signals (direction = which end is predicted GOOD):
  reallm  mean token loss under the real-only proxy        low  = good (real-like)
  ml      reallm - synlm (Moore-Lewis cross-entropy diff)  low  = good
  score   s_disc (ban/cbn) / neighbour margin (min/ace/bug) high = good (target, not Indonesian)
  glued   sentence joins with no space per 100 words       low  = good (fewer topic jumps)
"""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

S4 = Path(os.environ.get("S4_ROOT", "/root/s4"))
D = S4 / "dv"
GLUE = re.compile(r"[a-z\u00e0-\u00ff][.!?][A-Z\u00c0-\u00de]")
SIGNALS = {"reallm": +1, "ml": +1, "score": -1, "glued": +1}   # +1: ascending = good first
M = 1_000_000


def feats(lang):
    import pandas as pd
    from datasets import load_from_disk
    ds = load_from_disk(str(S4 / "parts" / lang / "syn"))
    real = np.load(D / "feat" / f"{lang}_reallm.npy")
    syn = np.load(D / "feat" / f"{lang}_synlm.npy")
    assert len(real) == len(ds) == len(syn)
    rows = []
    for t, c, si, la, sc, nt in zip(ds["text"], ds["corpus"], ds["src_i"], ds["latent"], ds["score"], ds["ntok"]):
        w = t.split()
        nw = max(1, len(w))
        tri = [tuple(w[i:i + 3]) for i in range(len(w) - 2)]
        rep = 1 - len(set(tri)) / len(tri) if tri else 0.0
        rows.append((c, si, la, sc, nt, nw, 100 * len(GLUE.findall(t)) / nw, rep))
    df = pd.DataFrame(rows, columns=["corpus", "src_i", "latent", "score", "ntok", "nwords", "glued", "rep3"])
    df["reallm"], df["synlm"] = real, syn
    df["ml"] = df["reallm"] - df["synlm"]
    df.to_parquet(D / "feat" / f"{lang}.parquet")
    print(lang, len(df), df[["score", "ntok", "glued", "rep3", "reallm", "synlm", "ml"]].describe().round(3).to_string())


def leak(lang):
    """Flag prompt-leak docs (filter_synthetic.has_leak, incl. the 2026-12-30 family).

    Adds a `leak` column to the feature parquet (kept for the "does the signal catch it"
    side analysis) and writes sel/syn_noleak_<lang>.npy: every non-leak doc in stored
    (md5) order, so any token prefix of it is still a uniform sample. All mixes built
    after D1 draw synthetic docs from this list or exclude leak rows."""
    import pandas as pd
    from datasets import load_from_disk
    sys.path.insert(0, str(D))
    from filter_synthetic import has_leak
    ds = load_from_disk(str(S4 / "parts" / lang / "syn"))
    flag = np.fromiter((has_leak(t) for t in ds["text"]), dtype=bool, count=len(ds))
    pf = D / "feat" / f"{lang}.parquet"
    df = pd.read_parquet(pf)
    assert len(df) == len(flag)
    df["leak"] = flag
    df.to_parquet(pf)
    np.save(D / "sel" / f"syn_noleak_{lang}.npy", np.where(~flag)[0])
    print(lang, "leak docs", int(flag.sum()), "of", len(flag), f"({100 * flag.mean():.3f}%)")


def d1(lang):
    import pandas as pd
    df = pd.read_parquet(D / "feat" / f"{lang}.parquet")
    (D / "sel").mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    for sig, sgn in SIGNALS.items():
        v = df[sig].to_numpy(dtype=float) * sgn
        v = np.where(np.isnan(v), np.inf, v)                 # unscorable -> neither end
        ok = np.isfinite(v)
        idx = np.where(ok)[0]
        order = idx[np.argsort(v[idx], kind="stable")]
        k = len(order) // 3
        for end, part in (("top", order[:k]), ("bot", order[-k:])):
            part = rng.permutation(part)                    # budget prefix = uniform within tercile
            f = f"sel/d1_{lang}_{sig}_{end}.npy"
            np.save(D / f, part)
            for seed in (0, 1):
                name = f"25_d1_{lang}_{sig}{end}_s{seed}"
                spec = {"name": name, "lang": lang, "size": "proxy", "seed": seed, "save": False,
                        "components": [{"comp": "real", "repeats": 1},
                                       {"comp": "syn", "idx": f, "tokens": 25 * M}]}
                (D / "queue" / f"{name}.json").write_text(json.dumps(spec))
            print(name, len(part))


def passage(t, lo=60, hi=120):
    w = t.split()
    if len(w) <= hi:
        return t.strip()
    out = " ".join(w[:hi])
    cut = max(out.rfind(". ", 0), out.rfind("? "), out.rfind("! "))
    if cut > 0 and len(out[:cut + 1].split()) >= lo:
        return out[:cut + 1]
    return out + " …"


def annot(lang, n_syn=200, n_real=30, n_rep=20, seed=0):
    import pandas as pd
    from datasets import load_from_disk
    rng = np.random.default_rng(seed)
    df = pd.read_parquet(D / "feat" / f"{lang}.parquet")
    df["q_real"] = pd.qcut(df["reallm"].rank(method="first"), 5, labels=False)
    df["q_score"] = pd.qcut(df["score"].fillna(df["score"].median()).rank(method="first"), 3, labels=False)
    strata = df.groupby(["q_real", "q_score"]).groups
    per = int(np.ceil(n_syn / len(strata)))
    pick = []
    for key, ix in sorted(strata.items()):
        ix = np.array(list(ix))
        pick += [(int(i), f"r{key[0]}s{key[1]}") for i in rng.choice(ix, min(per, len(ix)), replace=False)]
    pick = [pick[i] for i in rng.permutation(len(pick))[:n_syn]]
    syn = load_from_disk(str(S4 / "parts" / lang / "syn"))
    real = load_from_disk(str(S4 / "parts" / lang / "real"))
    items, key = [], {}
    for j, (i, st) in enumerate(pick):
        iid = f"{lang}{j:03d}"
        items.append({"id": iid, "text": passage(syn[i]["text"])})
        key[iid] = {"kind": "syn", "doc": i, "stratum": st}
    for j, i in enumerate(rng.choice(len(real), n_real, replace=False)):
        iid = f"{lang}{n_syn + j:03d}"
        items.append({"id": iid, "text": passage(real[int(i)]["text"])})
        key[iid] = {"kind": "real", "doc": int(i), "source": real[int(i)].get("source")}
    order = [items[i] for i in rng.permutation(len(items))]
    reps = rng.choice([k for k in range(len(order)) if key[order[k]["id"]]["kind"] == "syn"], n_rep, replace=False)
    for r, p in enumerate(sorted(reps, reverse=True)):
        src = order[p]
        rid = f"{lang}R{r:02d}"
        key[rid] = {"kind": "repeat", "of": src["id"]}
        lo = min(len(order), p + 60)
        pos = int(rng.integers(lo, len(order) + 1))
        order.insert(pos, {"id": rid, "text": src["text"]})
    (D / "annot").mkdir(exist_ok=True)
    (D / "annot" / f"{lang}_items.json").write_text(json.dumps(order, ensure_ascii=False))
    (D / "annot" / f"{lang}_key.json").write_text(json.dumps(key, ensure_ascii=False, indent=0))
    print(lang, len(order), "items", "words/item", np.mean([len(x["text"].split()) for x in order]).round(1))


if __name__ == "__main__":
    globals()[sys.argv[1]](sys.argv[2])
