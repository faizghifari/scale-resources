#!/usr/bin/env python
"""Blind fluency judging of generated text, with the control gates made binding.

THE PROGRAMME'S OBJECTIVE IS A MODEL THAT WRITES PLAUSIBLE TEXT, and perplexity
does not measure that. Measured on this project's own checkpoints, perplexity
kept improving to real x16 while minimal-pair grammar peaked at x4 and blind
fluency peaked at x4 -- and x16 was nearly the worst model on unseen text.
Corpus-quality instruments have now failed to predict training value six times.
So this is the ruler the scale-up decisions get made on, and it lives in
src/ rather than in autoresearch/experiments/ because it is load-bearing.

WHAT CHANGED IN THE PORT, AND WHY
---------------------------------
THE id_swapped GATE IS NOW BINDING. The previous runs built the control, scored
it, printed it, and gated on nothing but real-vs-scrambled. The id_swapped
numbers it printed were real minus id_swapped of 0.31-1.03, i.e. the judges
largely CANNOT tell the target language from the target language with its
high-frequency words replaced by Indonesian. For languages living in
Indonesian's shadow that is the single most important failure mode, and a judge
that fails it cannot be used to claim a model writes Balinese or Cirebonese
rather than Indonesian with local vocabulary. It is therefore a gate, and
--id-swap-floor records the bar in the manifest. The historical range means this
gate is expected to EXCLUDE judges; that is the point.

THE HUMAN CEILING IS NOT OPTIONAL. Without it "3.8/5" is uninterpretable. With
it, "2.73 against a human 4.21" is a claim -- and that 1.5-point gap is the
programme's actual scoreboard.

BLINDING. Items are shuffled and carry only an opaque content-addressed id. No
judge sees which checkpoint produced what, or that controls exist at all.

IDS ARE CONTENT-ADDRESSED, AND THIS IS LOAD-BEARING. They used to be positional,
assigned after the shuffle, which is safe only if the pool never changes. The
pool grows whenever new samples are written. On 2026-08-19 it went 362 -> 755
items, the resume path joined cached ratings by OLD position onto NEW items, and
every rating was attached to a different document than it was given for. Nothing
errored; the gate printed a clean, plausible, entirely meaningless number.

    python -m scaleres.eval.quality --lang balinese \\
        --samples 'models/S120-ban-*/samples.txt' --out results/quality_ban.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "autoresearch/exp"))

from scaleres.eval import judge_client as jc  # noqa: E402

WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
MCQ_RE = re.compile(r"\b[a-d]\.\s", re.I)

N_CONTROL = 20          # per control condition, all three built from the same docs
N_CEILING = 40          # real held-out text, unlabelled, as the reference
MAX_CHARS = 700
SEED = 20261001

# Balinese -> Indonesian, for the id_swapped control.
ID_SWAP_BAN = {"sane": "yang", "sané": "yang", "punika": "itu", "wenten": "ada",
               "nenten": "tidak", "nénten": "tidak", "miwah": "dan",
               "sareng": "dengan", "antuk": "untuk", "sampun": "sudah",
               "iraga": "kita", "puniki": "ini", "mangda": "agar",
               "pisan": "sangat", "raris": "lalu"}

# Cirebonese -> Indonesian. DERIVED, THEN CURATED: candidates came from ranking
# the Cirebonese corpora by token frequency and keeping words with a gloss in
# dict/cbn_idn.json, not from memory. Three classes were dropped by hand, because
# a swap that is not actually a swap silently weakens the control:
#   - glosses that are themselves Cirebonese/Javanese (sing -> "ingkang")
#   - source words that are ALREADY Indonesian, so the swap changes nothing a
#     judge can see (pada, kita)
#   - proper nouns, which test vocabulary rather than grammar (dermayu)
# `lan` is glossed "bersama" in the dictionary but means "dan"; the frequent
# sense is used.
ID_SWAP_CBN = {"ning": "di", "kang": "yang", "ingkang": "yang", "ana": "ada",
               "wong": "orang", "teng": "di", "dadi": "jadi", "wis": "sudah",
               "uwis": "sudah", "iku": "itu", "kuwe": "itu", "karo": "dengan",
               "kula": "saya", "ora": "tidak", "beli": "tidak", "iki": "ini",
               "kien": "ini", "lan": "dan", "maca": "membaca",
               "supaya": "agar", "banget": "sangat"}

LANGS = {
    "balinese": {
        "iso": "ban",
        "name": "Balinese (bahasa Bali, ISO 639-3 'ban')",
        "about": ("Balinese is an Austronesian language of Bali, Indonesia, "
                  "related to but distinct from Indonesian and Javanese."),
        "val_sets": ["dataset/cpt/ban_clean_v6_val"],
        "id_swap": ID_SWAP_BAN,
        "clean_controls": False,
    },
    "cirebonese": {
        "iso": "cbn",
        "name": "Cirebonese (basa Cerbon / Cerbon-Dermayu, ISO 639-3 'cbn')",
        "about": ("Cirebonese is an Austronesian language of the "
                  "Cirebon-Indramayu coast of West Java, Indonesia. It is in "
                  "the Javanese family but is distinct from standard Javanese, "
                  "from Sundanese, and from Indonesian."),
        # The carved eval floor, not the clean lineage's own val splits: those
        # are not held out (174 of 574 rows are exact duplicates of training) and
        # cbn_valid_hq_1000 is 36% Indonesian by LID despite the name.
        "val_sets": ["dataset/eval/cbn/ood_clean", "dataset/cpt/cbn_expanded_v4_val"],
        "id_swap": ID_SWAP_CBN,
        # Cirebonese needs this: the pooled sources are thick with exam
        # questions, glossaries and dialect tables, whose word ORDER carries no
        # information -- scrambling one leaves it nearly unchanged, which weakens
        # the real-vs-scrambled gate by construction.
        "clean_controls": True,
    },
}

SYSTEM_TMPL = """You are a careful linguist rating short passages of {name}.

{about}

Rate only what is in front of you. Do not explain your reasoning at length."""

USER_TMPL = """Rate this passage of text.

--- PASSAGE ---
{text}
--- END PASSAGE ---

Scales:
  fluency      1 = word salad, 3 = understandable but awkward, 5 = reads like a
               fluent native writer
  grammatical  1 = pervasive errors, 3 = noticeable errors, 5 = clean
Judge fluency and grammar even if the passage is not {name} (rate the text as
the language it appears to be)."""


def words(t):
    return WORD_RE.findall(t)


def _is_clean_prose(t, lang):
    """Reject anything whose word ORDER carries no information."""
    w = words(t)
    if not (40 <= len(w) <= 400):
        return False
    if len(MCQ_RE.findall(t)) >= 3 or t.count("=") > 2:
        return False
    if sum(c.isdigit() for c in t) / max(1, len(t)) > 0.02:
        return False
    lines = [len(words(l)) for l in t.splitlines() if l.strip()]
    if lines and sorted(lines)[len(lines) // 2] < 8:
        return False
    # The project's own G2 bar, so controls clear what generations must clear.
    # Raises rather than degrading: a language configured with clean_controls
    # needs this screen, and quietly falling back to the heuristics above would
    # weaken the real-vs-scrambled gate by exactly the amount the flag exists to
    # prevent. The caller converts this into a loud error or an explicit opt-out.
    from lid_utils import check_text
    from lexicon_utils import s_lexicon_score
    ok, _r, _l, _p = check_text(t, lang)
    return bool(ok) and s_lexicon_score(t, lang) >= 0.15


def load_real(lang, n, seed, allow_unscreened=False):
    from datasets import load_from_disk
    cfg = LANGS[lang]
    pool = []
    for ds in cfg["val_sets"]:
        p = ROOT / ds
        if not p.exists():
            continue
        pool += [x for x in load_from_disk(str(p))["text"] if x]
    if cfg["clean_controls"]:
        try:
            pool = [x for x in pool if _is_clean_prose(x, lang)]
        except Exception as e:
            # Typically fasttext missing from the judge venv. Not recoverable by
            # degrading: see _is_clean_prose.
            if not allow_unscreened:
                raise SystemExit(
                    f"{lang} requires the LID/s_lexicon control screen and it "
                    f"is unavailable ({type(e).__name__}: {e}).\n"
                    f"Install the LID stack into this interpreter, or pass "
                    f"--allow-unscreened-controls to proceed on the word-order "
                    f"heuristics alone -- which WEAKENS the real-vs-scrambled "
                    f"gate, and is recorded as such in the manifest.")
            print(f"WARNING: control screen unavailable ({type(e).__name__}); "
                  f"using word-order heuristics only", flush=True)
            pool = [x for x in pool if len(words(x)) >= 25]
    else:
        pool = [x for x in pool if len(words(x)) >= 25]
    if len(pool) < n:
        raise SystemExit(f"only {len(pool)} usable {lang} documents, need {n}")
    return [x[:MAX_CHARS] for x in random.Random(seed).sample(pool, n)]


def scramble(t, rng):
    w = words(t)
    rng.shuffle(w)
    return " ".join(w)[:MAX_CHARS]


def id_swap(t, table):
    return WORD_RE.sub(lambda m: table.get(m.group(0).lower(), m.group(0)), t)[:MAX_CHARS]


def read_samples(pattern):
    """Generations, from .txt (blank-line--- separated, as phase06 wrote) or
    .jsonl with a `text` field. Both, so old sample files stay usable."""
    out = []
    for f in sorted(Path(ROOT).glob(pattern)) or sorted(Path("/").glob(pattern.lstrip("/"))):
        tag = f.parent.name if f.name in ("samples.txt", "samples.jsonl") else f.stem
        if f.suffix == ".jsonl":
            chunks = [json.loads(l).get("text", "")
                      for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
        else:
            chunks = [c.strip() for c in
                      f.read_text(encoding="utf-8").split("\n\n---\n\n")]
        for c in chunks:
            if len(words(c)) >= 25:
                out.append({"group": f"gen:{tag}", "source": tag, "text": c[:MAX_CHARS]})
    return out


def build_pool(lang, samples_pattern, allow_unscreened=False):
    rng = random.Random(SEED)
    cfg = LANGS[lang]
    items = []
    # All three control conditions are built from the SAME documents, so the
    # condition is the only thing that differs between them.
    base = load_real(lang, N_CONTROL, SEED + 1, allow_unscreened)
    for t in base:
        items.append({"group": "control_real", "source": "held-out human", "text": t})
        items.append({"group": "control_scrambled", "source": "held-out human, shuffled",
                      "text": scramble(t, rng)})
        items.append({"group": "control_id_swapped", "source": "held-out human, ID words",
                      "text": id_swap(t, cfg["id_swap"])})
    for t in load_real(lang, N_CEILING, SEED + 2, allow_unscreened):
        items.append({"group": "human_ceiling", "source": "held-out human", "text": t})
    if samples_pattern:
        items += read_samples(samples_pattern)
    rng.shuffle(items)
    for it in items:
        h = hashlib.sha1(f"{it['group']}\x00{it['text']}".encode()).hexdigest()
        it["id"] = f"it_{h[:16]}"
    return items


def summarise(items, ratings, id_swap_floor, scramble_floor):
    groups = {it["id"]: it["group"] for it in items}
    report = {}
    for model, got in ratings.items():
        m = {}
        for cond in ("control_real", "control_scrambled", "control_id_swapped"):
            v = [d["fluency"] for i, d in got.items()
                 if groups.get(i) == cond and isinstance(d.get("fluency"), (int, float))]
            m[cond] = (sum(v) / len(v)) if v else None
        row = {k: (round(v, 2) if v is not None else None) for k, v in m.items()}
        if None in m.values():
            row.update(scramble_delta=None, id_swap_delta=None,
                       passes_scrambled=False, passes_id_swap=False, usable=False)
        else:
            sd = m["control_real"] - m["control_scrambled"]
            isd = m["control_real"] - m["control_id_swapped"]
            row.update(scramble_delta=round(sd, 2), id_swap_delta=round(isd, 2),
                       passes_scrambled=bool(sd >= scramble_floor),
                       passes_id_swap=bool(isd >= id_swap_floor),
                       usable=bool(sd >= scramble_floor and isd >= id_swap_floor))
        # Coverage guard. Every mean is over items whose id matched; a low match
        # rate means the mean is computed on a biased remnant and is not
        # comparable to anything. Say so rather than printing a confident number.
        matched = sum(1 for i in got if i in groups)
        row["coverage"] = round(matched / max(1, len(items)), 4)
        report[model] = row
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="balinese", choices=sorted(LANGS))
    ap.add_argument("--samples", default="",
                    help="glob of generation sample files (.txt or .jsonl); "
                         "omit for a control-only validation pass")
    ap.add_argument("--judges", nargs="+", default=list(jc.DEFAULT_JUDGES))
    ap.add_argument("--out", default="")
    ap.add_argument("--sync", action="store_true",
                    help="one request per item instead of a batch job. The "
                         "documented exception to batch-first: use it for a "
                         "control-only check, never for a full pool.")
    ap.add_argument("--validate-only", action="store_true",
                    help="grade only the control items and stop")
    ap.add_argument("--id-swap-floor", type=float, default=0.5,
                    help="minimum real-minus-id_swapped fluency gap for a judge "
                         "to be usable. Previously measured at 0.31-1.03, so "
                         "this is expected to exclude judges.")
    ap.add_argument("--scramble-floor", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=800)
    ap.add_argument("--allow-unscreened-controls", action="store_true",
                    help="proceed when the LID/s_lexicon control screen is "
                         "unavailable. WEAKENS the real-vs-scrambled gate; "
                         "recorded in the manifest.")
    ap.add_argument("--dry-run", action="store_true",
                    help="build the pool, write it, print the request count, "
                         "and make no API call")
    a = ap.parse_args()

    out_path = Path(a.out) if a.out else (
        ROOT / f"autoresearch/experiments/results/quality_{LANGS[a.lang]['iso']}.json")
    items = build_pool(a.lang, a.samples, a.allow_unscreened_controls)
    controls = [it for it in items if it["group"].startswith("control_")]
    pool = controls if (a.validate_only or not a.samples) else items
    n_gen = sum(1 for i in items if i["group"].startswith("gen:"))
    print(f"pool: {len(pool)} to rate | {len(controls)} controls, "
          f"{sum(1 for i in items if i['group'] == 'human_ceiling')} human ceiling, "
          f"{n_gen} generations", flush=True)

    blind = out_path.with_name(out_path.stem + "_blind_items.jsonl")
    blind.parent.mkdir(parents=True, exist_ok=True)
    with open(blind, "w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"blinded pool -> {blind.name}", flush=True)

    cfg = LANGS[a.lang]
    system = SYSTEM_TMPL.format(name=cfg["name"], about=cfg["about"])
    user = USER_TMPL.replace("{name}", cfg["name"])

    res = json.loads(out_path.read_text()) if out_path.exists() else {
        "exp": "quality", "lang": a.lang,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "judges": list(a.judges), "excluded_judge": jc.EXCLUDED_JUDGE,
        "preview_judges": sorted(set(a.judges) & jc.PREVIEW),
        # Whether the controls cleared the LID/s_lexicon screen. False means the
        # real-vs-scrambled gate is weaker than designed, so it is on the record
        # next to every number the run produces rather than only in a log line.
        "controls_screened": bool(cfg["clean_controls"]
                                  and not a.allow_unscreened_controls),
        "controls_screen_required": bool(cfg["clean_controls"]),
        "ratings": {}, "tokens": {},
    }

    if a.dry_run:
        n_req = len(pool) * len(a.judges)
        print(f"DRY RUN: {len(pool)} items x {len(a.judges)} judges = {n_req} "
              f"requests, {'sync' if a.sync else 'batch'} mode. No call made.",
              flush=True)
        return

    client = jc.get_client()
    for model in a.judges:
        # Resume PER ITEM, not per model. The old check treated a judge as
        # finished the moment it had rated anything, so growing the pool left the
        # new items unrated while the summary reported on the whole pool.
        have = {k: v for k, v in res["ratings"].get(model, {}).items()
                if k.startswith("it_")}
        todo = [it for it in pool if it["id"] not in have]
        if not todo:
            print(f"[{model}] all {len(pool)} items already rated", flush=True)
            res["ratings"][model] = have
            continue
        print(f"=== {model} === {len(todo)}/{len(pool)} to rate "
              f"({len(have)} reused)", flush=True)
        fn = jc.run_sync if a.sync else jc.run_batch
        r = fn(client, model, system, todo, user, max_tokens=a.max_tokens, seed=SEED)
        res["ratings"][model] = {**have, **r["ratings"]}
        tk = res["tokens"].setdefault(model, {"in": 0, "out": 0})
        tk["in"] += r["tokens_in"]
        tk["out"] += r["tokens_out"]
        res.setdefault("mode", {})[model] = r["mode"]
        res.setdefault("failures", {})[model] = r["failures"]
        if r["unparsed"]:
            # Per-group, because a drop rate HIGHER on one condition biases the
            # gate toward that condition. A judge that refuses to emit JSON for
            # word salad silently deletes the items the gate depends on.
            g = {}
            for k, v in r["unparsed"].items():
                g[v.get("group") or "?"] = g.get(v.get("group") or "?", 0) + 1
            print(f"  [{model}] {len(r['unparsed'])} replies arrived but did not "
                  f"parse (paid for, no verdict): {g}", flush=True)
            miss = out_path.with_name(out_path.stem + "_unparsed_" +
                                      re.sub(r'[^a-z0-9]+', '_', model.lower()) + ".json")
            miss.write_text(json.dumps(r["unparsed"], indent=1, ensure_ascii=False))
        print(f"  {len(r['ratings'])}/{len(todo)} newly parsed, "
              f"{r['tokens_in']:,} in / {r['tokens_out']:,} out tokens", flush=True)
        out_path.write_text(json.dumps(res, indent=1, ensure_ascii=False))

    res["gate"] = summarise(items, res["ratings"], a.id_swap_floor, a.scramble_floor)
    res["gate_floors"] = {"scrambled": a.scramble_floor, "id_swapped": a.id_swap_floor}
    hdr = f"\n{'judge':26s}{'real':>7s}{'scram':>7s}{'idswap':>8s}{'d_scr':>7s}{'d_ids':>7s}{'cov':>7s}{'verdict':>10s}"
    print(hdr)
    for model, row in res["gate"].items():
        f = lambda k: ("%.2f" % row[k]) if row.get(k) is not None else "--"
        v = "USABLE" if row["usable"] else (
            "no:idswap" if row["passes_scrambled"] else "no:scram")
        print(f"{model:26s}{f('control_real'):>7s}{f('control_scrambled'):>7s}"
              f"{f('control_id_swapped'):>8s}{f('scramble_delta'):>7s}"
              f"{f('id_swap_delta'):>7s}{row['coverage']:>7.2f}{v:>10s}")
    usable = [m for m, r in res["gate"].items() if r["usable"]]
    print(f"\nusable judges: {usable or 'NONE'}")
    if not usable:
        print("NO JUDGE PASSED BOTH GATES -- no fluency claim can be made from "
              "this run. Do not report the generation scores.", flush=True)
    for model, tk in res["tokens"].items():
        print(f"tokens {model}: {tk['in']:,} in / {tk['out']:,} out")
    out_path.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
