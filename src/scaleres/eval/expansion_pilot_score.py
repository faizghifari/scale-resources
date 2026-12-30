#!/usr/bin/env python
"""Score the min/ace/bug generator pilot (raw taco output) against real text.

Arms are directories of taco_generate shards (`{i, src_i, text, ...}`), generated
from the same bundle with the same per-item seeds, so they can be compared at
matched documents and paired per exemplar. Every arm is scored the same way:

  gates      URL / heuristic (quality_utils, LID off) / exact dedup -> keep rate.
             The same first three gates filter_synthetic applies; there is no
             s_disc for these languages, so the language signal is reported
             separately below instead of being folded into "keep".
  language   GlotLID top label share (WEAK here: it called romanised Korean
             Acehnese), the S2.26 target-vs-Indonesian marker screen
             (share below its gold threshold = "Indonesian-like", and the share
             it cannot score), and the S2.25 off-language screen.
  vocabulary eval-floor type coverage at a MATCHED WORD BUDGET, both over all
             eval types (the F71/F83 metric) and over TARGET-SPECIFIC eval types
             -- eval types never seen in an Indonesian reference. The second is
             the one that matters for min: Indonesian output covers the shared
             Malayic vocabulary and would score well on the first.
  REAL       the same metrics on the language's real corpus at the same budget,
             as the ceiling.

    python -m scaleres.eval.expansion_pilot_score --lang min \
        --arm untuned=dataset/synthetic_raw/pilot_min_untuned \
        --arm tuned=dataset/synthetic_raw/pilot_min_tuned

Unattended decision on taco (this host may be off): export a reference once,
locally, then decide there with the stdlib + src/scaleres only:

    python -m scaleres.eval.expansion_pilot_score --lang min --export-ref ref.json
    python -m scaleres.eval.expansion_pilot_score --lang min --ref ref.json \
        --arm untuned=/root/gen/pilot_min_untuned --arm tuned=/root/gen/pilot_min_tuned \
        --decision-out /root/gen/decision_min.json

Decision mode drops GlotLID and the off-language screen (local-only data). Its
rule is DECIDE_RULE below, fixed before any tuned output was seen.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "autoresearch/experiments/results"
sys.path.insert(0, str(ROOT / "autoresearch/exp"))

URL = re.compile(r"(?:https?|ftp)://|\bwww\.", re.I)
WORD = re.compile(r"[a-zà-ÿ']+")
GLOT = {"min": "min_latn", "ace": "ace_latn", "bug": "bug_latn"}   # _normalize_label lowercases
REF_WORDS = 400_000          # real-corpus words shipped in the reference (> any pilot budget)

# Fixed 2026-11-09, BEFORE any tuned pilot output existed.
#   winner  = higher target-specific eval coverage (ts_cov) at the matched budget;
#             ties go to "tuned" (the F83 recipe). If the winner's Indonesian-like
#             share is more than 0.10 above the loser's, the loser wins instead.
#   launch  = only if the winner reaches >= 0.5 x REAL ts_cov at the same budget
#             AND its Indonesian-like share is <= 0.30. Otherwise BLOCKED: no
#             production run, a person looks at it.
DECIDE_RULE = dict(ind_margin=0.10, min_ts_ratio=0.5, max_indonesian_like=0.30, tie="tuned")


def words(t: str) -> list[str]:
    return WORD.findall((t or "").lower())


def read_arm(path: str) -> list[dict]:
    rows = []
    for f in sorted(Path(ROOT / path).glob("shard_*.jsonl")):
        for line in open(f, encoding="utf-8"):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def gate(rows: list[dict]) -> tuple[list[dict], Counter]:
    from scaleres.dataprep.quality_utils import evaluate_text, LANG_CONFIGS
    heur = LANG_CONFIGS["balinese"]                    # heuristics only, language-agnostic
    why, kept, seen = Counter(), [], set()
    for r in rows:
        t = (r.get("text") or "").strip()
        if not t:
            why["empty_or_error"] += 1; continue
        if URL.search(t):
            why["url"] += 1; continue
        ev = evaluate_text(t, heur, lid=None)
        if not ev.ok:
            why[ev.reason] += 1; continue
        k = " ".join(t.lower().split())
        if k in seen:
            why["duplicate"] += 1; continue
        seen.add(k)
        kept.append(r)
    return kept, why


def budget_sample(texts: list[str], budget: int, seed: str) -> list[str]:
    order = list(range(len(texts)))
    random.Random(seed).shuffle(order)
    out, n = [], 0
    for i in order:
        w = words(texts[i])
        if n + len(w) > budget:
            w = w[: budget - n]
        out.extend(w)
        n += len(w)
        if n >= budget:
            break
    return out


def vocab_metrics(ws: list[str], eval_types: set, ts_types: set) -> dict:
    types = set(ws)
    return dict(words=len(ws), types=len(types), ttr=round(len(types) / max(len(ws), 1), 4),
                eval_cov=round(len(types & eval_types) / len(eval_types), 4),
                ts_cov=round(len(types & ts_types) / len(ts_types), 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True, choices=sorted(GLOT))
    ap.add_argument("--arm", action="append", default=[], help="name=raw_dir")
    ap.add_argument("--budget", type=int, default=0,
                    help="matched word budget; 0 = smallest arm's kept words")
    ap.add_argument("--export-ref", help="write the decision reference JSON and exit")
    ap.add_argument("--ref", help="decision mode: use this reference instead of local data")
    ap.add_argument("--decision-out", help="decision mode: where to write the decision JSON")
    a = ap.parse_args()
    if a.ref:
        return decide(a)
    from datasets import load_from_disk
    from scaleres.dataprep import screen_neighbour as sn, screen_offlanguage as so
    from scaleres.generation.expansion_bundle import LANGS

    cfg = LANGS[a.lang]
    fit = sn.fit(a.lang)
    tm, nm, thr = fit["tm"], fit["nm"], fit["thr"]
    eval_texts = load_from_disk(str(ROOT / cfg["eval"]))["text"]
    eval_types = {w for t in eval_texts for w in words(t) if len(w) >= 3}
    ind_ref = sn.read_texts(sn.ID_CORPUS) + sn.parallel_sides(a.lang)[1]
    ind_types = {w for t in ind_ref for w in words(t)}
    ts_types = eval_types - ind_types
    real = load_from_disk(str(ROOT / cfg["corpus"]))["text"]
    if a.export_ref:
        ref = dict(lang=a.lang, tm=sorted(tm), nm=sorted(nm), thr=thr,
                   min_markers=sn.MIN_MARKERS, detect=round(fit["detect"], 4),
                   eval_types=sorted(eval_types), ts_types=sorted(ts_types),
                   real_words=budget_sample(real, REF_WORDS, f"{a.lang}-real"),
                   rule=DECIDE_RULE, corpus=cfg["corpus"], eval=cfg["eval"],
                   ts=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        Path(a.export_ref).write_text(json.dumps(ref, ensure_ascii=False))
        print(f"wrote {a.export_ref}: {len(tm)} target / {len(nm)} neighbour markers, "
              f"thr {thr}, {len(eval_types)} eval / {len(ts_types)} target-specific types")
        return
    if not a.arm:
        ap.error("--arm is required unless --export-ref")
    screens = so.screens_for(a.lang)

    arms = {}
    for spec in a.arm:
        name, path = spec.split("=", 1)
        rows = read_arm(path)
        kept, why = gate(rows)
        arms[name] = dict(path=path, rows=rows, kept=kept, why=why)
    budget = a.budget or min(sum(len(words(r["text"])) for r in v["kept"]) for v in arms.values())

    def language(texts: list[str]) -> dict:
        nb = [sn.score(t, tm, nm) for t in texts]
        scored = [x for x in nb if x is not None]
        return dict(
            neighbour_scored=round(len(scored) / max(len(texts), 1), 4),
            indonesian_like=round(sum(x < thr for x in scored) / max(len(scored), 1), 4),
            neighbour_median=round(statistics.median(scored), 4) if scored else None,
            offlanguage=dict(Counter(f for f in (so.flag(t, screens) for t in texts) if f)),
        )

    from scaleres.dataprep.quality_utils import GlotLanguageIdentifier, LANG_CONFIGS
    from lid_utils import GLOTLID_MODEL
    glid = GlotLanguageIdentifier(GLOTLID_MODEL, LANG_CONFIGS["balinese"])  # all labels loaded

    def glot_share(texts: list[str]) -> dict:
        c = Counter(glid.predict(t.replace("\n", " "))[0] for t in texts)
        n = max(len(texts), 1)
        return dict(target=round(c.get(GLOT[a.lang], 0) / n, 4),
                    top=[(k, round(v / n, 4)) for k, v in c.most_common(5)])

    out = dict(lang=a.lang, budget_words=budget, neighbour_thr=thr,
               neighbour_detect=round(fit["detect"], 4),
               eval_types=len(eval_types), target_specific_eval_types=len(ts_types), arms={})
    for name, v in arms.items():
        texts = [r["text"] for r in v["kept"]]
        n = len(v["rows"])
        lens = [len(words(t)) for t in texts]
        out["arms"][name] = dict(
            path=v["path"], docs=n, kept=len(texts), keep_rate=round(len(texts) / max(n, 1), 4),
            dropped=dict(v["why"]), words_per_doc=round(statistics.mean(lens), 1) if lens else 0,
            **language(texts), glotlid=glot_share(texts),
            vocab=vocab_metrics(budget_sample(texts, budget, f"{a.lang}-{name}"), eval_types, ts_types))
    real_sample = [real[i] for i in random.Random(f"real-{a.lang}").sample(range(len(real)), 4000)]
    out["arms"]["REAL"] = dict(
        path=cfg["corpus"], **language(real_sample), glotlid=glot_share(real_sample),
        vocab=vocab_metrics(budget_sample(real, budget, f"{a.lang}-real"), eval_types, ts_types))

    # paired per exemplar: same i, same seed, different weights
    names = [k for k in arms]
    if len(names) == 2:
        x, y = (({r["i"]: r["text"] for r in arms[k]["kept"]}) for k in names)
        both = sorted(set(x) & set(y))
        dx = [sn.score(x[i], tm, nm) for i in both]
        dy = [sn.score(y[i], tm, nm) for i in both]
        pairs = [(p, q) for p, q in zip(dx, dy) if p is not None and q is not None]
        out["paired"] = dict(arms=names, n_both_kept=len(both), n_scored=len(pairs),
                             neighbour_mean_diff=round(statistics.mean(q - p for p, q in pairs), 4)
                             if pairs else None)
    out["ts"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    RESULTS.mkdir(parents=True, exist_ok=True)
    dst = RESULTS / f"expansion_pilot_{a.lang}.json"
    dst.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in out.items() if k != "arms"}, ensure_ascii=False))
    for k, v in out["arms"].items():
        print(f"{k:9s}", json.dumps({kk: vv for kk, vv in v.items() if kk not in ("path",)},
                                     ensure_ascii=False))
    print(f"wrote {dst.relative_to(ROOT)}")


def decide(a) -> None:
    """Unattended untuned-vs-tuned decision from an exported reference (see DECIDE_RULE)."""
    from scaleres.dataprep.qc_parallel import toks
    ref = json.loads(Path(a.ref).read_text())
    assert ref["lang"] == a.lang, (ref["lang"], a.lang)
    tm, nm, thr, mm = set(ref["tm"]), set(ref["nm"]), ref["thr"], ref["min_markers"]
    eval_types, ts_types = set(ref["eval_types"]), set(ref["ts_types"])
    rule = ref["rule"]

    def nscore(t):
        tt = toks(t)
        x, y = sum(w in tm for w in tt), sum(w in nm for w in tt)
        return None if x + y < mm else (x - y) / (x + y)

    arms = {}
    for spec in a.arm:
        name, path = spec.split("=", 1)
        rows = read_arm(path)
        kept, why = gate(rows)
        arms[name] = dict(path=path, docs=len(rows), kept=kept, why=why)
    assert set(arms) == {"untuned", "tuned"}, f"decision needs untuned and tuned arms, got {set(arms)}"
    budget = a.budget or min(sum(len(words(r["text"])) for r in v["kept"]) for v in arms.values())
    budget = min(budget, len(ref["real_words"]))
    real = vocab_metrics(ref["real_words"][:budget], eval_types, ts_types)
    out = dict(lang=a.lang, budget_words=budget, rule=rule, REAL=real, arms={})
    for name, v in arms.items():
        texts = [r["text"] for r in v["kept"]]
        sc = [x for x in (nscore(t) for t in texts) if x is not None]
        out["arms"][name] = dict(
            path=v["path"], docs=v["docs"], kept=len(texts),
            keep_rate=round(len(texts) / max(v["docs"], 1), 4), dropped=dict(v["why"]),
            words_per_doc=round(statistics.mean(len(words(t)) for t in texts), 1) if texts else 0,
            indonesian_like=round(sum(x < thr for x in sc) / max(len(sc), 1), 4),
            neighbour_scored=round(len(sc) / max(len(texts), 1), 4),
            vocab=vocab_metrics(budget_sample(texts, budget, f"{a.lang}-{name}"), eval_types, ts_types))
    u, t = out["arms"]["untuned"], out["arms"]["tuned"]
    if t["vocab"]["ts_cov"] > u["vocab"]["ts_cov"]:
        win, lose = "tuned", "untuned"
    elif u["vocab"]["ts_cov"] > t["vocab"]["ts_cov"]:
        win, lose = "untuned", "tuned"
    else:
        win, lose = rule["tie"], ("untuned" if rule["tie"] == "tuned" else "tuned")
    W, L = out["arms"][win], out["arms"][lose]
    if W["indonesian_like"] > L["indonesian_like"] + rule["ind_margin"]:
        win, lose, W, L = lose, win, L, W
    ratio = W["vocab"]["ts_cov"] / max(real["ts_cov"], 1e-9)
    ok = ratio >= rule["min_ts_ratio"] and W["indonesian_like"] <= rule["max_indonesian_like"]
    out.update(winner=win, ts_ratio_vs_real=round(ratio, 4), launch=ok,
               verdict=("LAUNCH" if ok else "BLOCKED"),
               ts=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    dst = Path(a.decision_out or f"decision_{a.lang}.json")
    dst.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({k: out[k] for k in ("lang", "winner", "verdict", "ts_ratio_vs_real", "budget_words")}))
    for k in ("untuned", "tuned"):
        v = out["arms"][k]
        print(f"  {k:8s} ts_cov={v['vocab']['ts_cov']} ind_like={v['indonesian_like']} "
              f"wpd={v['words_per_doc']} keep={v['keep_rate']}")
    print(f"  REAL     ts_cov={real['ts_cov']}  -> {dst}")


if __name__ == "__main__":
    main()
