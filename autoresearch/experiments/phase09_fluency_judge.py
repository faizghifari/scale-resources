"""Phase 09: three-way blind fluency judging of generated Balinese.

WHY
---
The programme's objective is a model that writes plausible Balinese, and until
now nothing has judged whether any generation is actually good. phase06
established that the text is novel (verbatim 10-gram overlap 0.09 against a
0.55 human floor), diverse, and lexically Balinese by function-word profile --
none of which is the same as fluent or grammatical.

DESIGN, AND WHY EACH PIECE IS THERE
-----------------------------------
THREE JUDGES. google/gemini-3.7-flash:batch, openai/gpt-5.6-luna-pro, and
Claude (this session, judging a stratified subsample by hand). Two API judges
alone give you agreement or disagreement with no way to tell which is right; a
third breaks ties and, more usefully, makes disagreement visible.

NOT gpt-oss-120b. It generated the Arm C corpus that half these checkpoints
trained on, and asking a model to grade text derived from its own output is the
textbook setup for self-preference bias.

VALIDATE THE JUDGES BEFORE BELIEVING THEM. Balinese is low-resource enough that
a frontier model may be fluent-sounding and wrong. Every judge, including
Claude, first grades a control set blind:

    real          20 held-out human Balinese documents
    scrambled     20 of the same with word order destroyed
    id_swapped    20 with high-frequency words replaced by Indonesian

A judge that cannot rate real >> scrambled cannot grade our models, and its
scores are discarded rather than averaged in. The controls stay mixed into the
main pool afterwards as embedded calibration, so a judge drifting mid-run shows
up instead of silently skewing a mean.

HUMAN CEILING IN THE SAME BLIND POOL. Real held-out Balinese is graded
alongside the generations, unlabelled. Without it a score of 3.8/5 is
uninterpretable; with it, "3.8 against a human 4.4" is a claim.

BLINDING. Items are shuffled and identified only by an opaque id. No judge sees
which checkpoint produced what, or that controls exist at all.

COST. Estimated ~$0.30 for ~390 items x 2 API judges at the pricing pulled from
OpenRouter on 2026-08-16 (gemini batch $0.1875/$0.9375 per M, luna-pro
$0.10/$0.60 per M). MAX_SPEND_USD below is a hard stop, checked against the cost
OpenRouter reports per call, not against an estimate.

Writes: experiments/results/phase09_fluency_judge.json
        experiments/figures/phase09_blind_items.jsonl        (all items, blinded)
        experiments/figures/phase09_claude_subset.jsonl      (what Claude grades)
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/home/haznitrama/scale-resources")
sys.path.insert(0, str(ROOT / "autoresearch/exp"))

RESULTS = ROOT / "autoresearch/experiments/results/phase09_fluency_judge.json"
FIGDIR = ROOT / "autoresearch/experiments/figures"
SAMPLES = FIGDIR  # phase06 wrote phase06_samples__<ckpt>.txt here

# google/gemini-3.7-flash:batch is 50% cheaper but is served ONLY through
# OpenRouter's /api/beta/batches endpoint, which llm_client (sync chat
# completions) does not speak -- it returns 404. Implementing the batch path
# would save about $0.15 on this job, so the sync route wins on effort. Revisit
# if a judging run ever gets large enough for the discount to matter.
JUDGES = ["google/gemini-3.7-flash", "openai/gpt-5.6-luna-pro"]
# Hard stop, checked against the cost OpenRouter reports per call. Sized to the
# job, not left at a loose ceiling: the 2026-08-16 run was 362 items for $0.4417
# ($0.00122/item), and this pass rebuilds the pool from all 13 sample files at
# 634 + ~96 new = ~730 items, projecting ~$0.89. $1.20 leaves headroom for a
# retry storm without letting a bug run up the bill.
#
# BATCHING NOTE. 730 items x 2 judges is ~1,460 independent requests, which the
# batch-first policy would normally route to OpenRouter's /v1/batches at 50%
# off. Not taken here: llm_client speaks sync chat-completions only, the saving
# is ~$0.45, and batch results land on a window up to 24h. Revisit if the judged
# item count ever grows by an order of magnitude.
MAX_SPEND_USD = 1.20
CLAUDE_SUBSET = 150
SEED = 20260816

LANG = "balinese"       # set from --lang in main(); LANGS[LANG] is the config

N_CONTROL = 20          # per control condition
N_CEILING = 40          # real held-out Balinese in the blind pool
MAX_CHARS = 700

WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
# common Balinese -> Indonesian swaps, for the id_swapped control
ID_SWAP = {"sane": "yang", "sané": "yang", "punika": "itu", "wenten": "ada",
           "nenten": "tidak", "nénten": "tidak", "miwah": "dan", "sareng": "dengan",
           "antuk": "untuk", "sampun": "sudah", "iraga": "kita", "puniki": "ini",
           "mangda": "agar", "pisan": "sangat", "raris": "lalu"}

# Cirebonese -> Indonesian, for the same control in the other language.
#
# DERIVED, THEN CURATED. Candidates came from ranking the Cirebonese val corpora
# by token frequency and keeping words that have a gloss in the project's own
# dict/cbn_idn.json (15,681 entries), rather than from memory. Three classes of
# candidate were then dropped by hand, because a swap that is not actually a
# swap silently weakens the control:
#   - glosses that are themselves Cirebonese/Javanese: sing -> "ingkang"
#   - source words that are ALREADY Indonesian, so replacing them changes
#     nothing a judge can see: pada, kita
#   - proper nouns, which test vocabulary rather than grammar: dermayu
# `lan` is glossed "bersama" in the dictionary but means "dan"; the frequent
# sense is used here.
ID_SWAP_CBN = {"ning": "di", "kang": "yang", "ingkang": "yang", "ana": "ada",
               "wong": "orang", "teng": "di", "dadi": "jadi", "wis": "sudah",
               "uwis": "sudah", "iku": "itu", "kuwe": "itu", "karo": "dengan",
               "kula": "saya", "ora": "tidak", "beli": "tidak", "iki": "ini",
               "kien": "ini", "lan": "dan", "maca": "membaca",
               "supaya": "agar", "banget": "sangat"}

# Per-language configuration. Everything language-specific lives here so the one
# validated code path -- content-addressed ids, per-item resume, tolerant parser
# -- serves both languages instead of being forked and maintained twice.
LANGS = {
    "balinese": {
        "iso": "ban",
        "name": "Balinese (bahasa Bali, ISO 639-3 'ban')",
        "about": ("Balinese is an Austronesian language of Bali, Indonesia, "
                  "related to but distinct from Indonesian and Javanese."),
        "field": "is_balinese",
        "val_sets": ["dataset/cpt/ban_clean_v6_val"],
        "id_swap": ID_SWAP,
        "sample_prefix": "phase06_samples__",
        # ban_clean_v6_val was used as-is for the 2026-08-16/19 runs; leaving it
        # unfiltered keeps those numbers reproducible.
        "clean_controls": False,
    },
    "cirebonese": {
        "iso": "cbn",
        "name": "Cirebonese (basa Cerbon / Cerbon-Dermayu, ISO 639-3 'cbn')",
        "about": ("Cirebonese is an Austronesian language of the "
                  "Cirebon-Indramayu coast of West Java, Indonesia. It is in "
                  "the Javanese family but is distinct from standard Javanese, "
                  "from Sundanese, and from Indonesian."),
        "field": "is_cirebonese",
        # Pooled, because no single Cirebonese val set yields enough clean prose:
        # cbn_valid_hq_1000 is 36% Indonesian by LID despite its name, and
        # cbn_expanded_v4_val is thick with exam questions and glossaries.
        "val_sets": ["dataset/cpt/cbn_expanded_v4_val",
                     "dataset/cpt/cbn_valid_hq_1000",
                     "dataset/cpt/cbn_clean_v3_val"],
        "id_swap": ID_SWAP_CBN,
        "sample_prefix": "phase06_cbn_samples__",
        # MANDATORY here. Scrambling a wordlist or a multiple-choice question
        # produces something a judge cannot distinguish from the original,
        # because word order carries no information in a list -- which would
        # collapse the real-vs-scrambled gate by construction.
        "clean_controls": True,
    },
}

def build_system():
    c = LANGS[LANG]
    return (f"You are a careful evaluator of {c['name']} text. {c['about']} "
            "Judge only what is in front of you. If you are not confident you "
            f"can read {c['name'].split(' (')[0]} well enough to judge a "
            "passage, say so honestly in the 'confidence' field rather than "
            "guessing.")

USER_TMPL = """Rate this passage of text.

--- PASSAGE ---
{text}
--- END PASSAGE ---

Answer with a single JSON object, no other text:
{{"{field}": true or false,
  "fluency": 1-5 integer,
  "grammatical": 1-5 integer,
  "confidence": "high" | "medium" | "low",
  "reason": "one short sentence"}}

Scales:
  fluency      1 = word salad, 3 = understandable but awkward, 5 = reads like a
               fluent native writer
  grammatical  1 = pervasive errors, 3 = noticeable errors, 5 = clean
Judge fluency and grammar even if {field} is false (rate the text as the
language it appears to be)."""


def words(t):
    return WORD_RE.findall(t)


MCQ_RE = re.compile(r"\b[a-d]\.\s", re.I)


def _is_clean_prose(t, lang):
    """Reject anything whose word ORDER carries no information.

    A scrambled wordlist, glossary or multiple-choice block is nearly
    indistinguishable from the original, so admitting one into the controls
    weakens the real-vs-scrambled gate by construction. Cirebonese needs this:
    cbn_expanded_v4_val is thick with exam questions and dialect tables, and
    cbn_valid_hq_1000 is 36% Indonesian by LID despite the name.
    """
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
    # the project's own G2 bar, so controls clear what generations must clear
    from lid_utils import check_text
    from lexicon_utils import s_lexicon_score
    ok, _reason, _label, _prob = check_text(t, lang)
    return bool(ok) and s_lexicon_score(t, lang) >= 0.15


def load_real(n, seed):
    from datasets import load_from_disk
    cfg = LANGS[LANG]
    pool = []
    for ds in cfg["val_sets"]:
        pool += [x for x in load_from_disk(str(ROOT / ds))["text"] if x]
    if cfg["clean_controls"]:
        pool = [x for x in pool if _is_clean_prose(x, LANG)]
    else:
        pool = [x for x in pool if len(words(x)) >= 25]
    if len(pool) < n:
        raise SystemExit(f"only {len(pool)} clean {LANG} documents, need {n}")
    return [x[:MAX_CHARS] for x in random.Random(seed).sample(pool, min(n, len(pool)))]


def scramble(t, rng):
    w = words(t)
    rng.shuffle(w)
    return " ".join(w)[:MAX_CHARS]


def id_swap(t):
    def rep(m):
        w = m.group(0)
        return LANGS[LANG]["id_swap"].get(w.lower(), w)
    return WORD_RE.sub(rep, t)[:MAX_CHARS]


def build_pool():
    rng = random.Random(SEED)
    items = []
    # controls: 3 conditions built from the SAME 20 documents, so condition is the
    # only thing that varies between them
    base = load_real(N_CONTROL, SEED + 1)
    for i, t in enumerate(base):
        items.append({"group": "control_real", "source": "held-out human", "text": t})
        items.append({"group": "control_scrambled", "source": "held-out human, shuffled",
                      "text": scramble(t, rng)})
        items.append({"group": "control_id_swapped", "source": "held-out human, ID words",
                      "text": id_swap(t)})
    # ceiling: different real documents, in the pool as an unlabelled reference
    for t in load_real(N_CEILING, SEED + 2):
        items.append({"group": "human_ceiling", "source": "held-out human", "text": t})
    # the actual generations
    pfx = LANGS[LANG]["sample_prefix"]
    for f in sorted(SAMPLES.glob(pfx + "*.txt")):
        ck = f.stem.replace(pfx, "")
        chunks = [c.strip() for c in f.read_text(encoding="utf-8").split("\n\n---\n\n")]
        for c in chunks:
            if len(words(c)) >= 25:
                items.append({"group": f"gen:{ck}", "source": ck, "text": c[:MAX_CHARS]})
    rng.shuffle(items)
    # IDs ARE CONTENT-ADDRESSED, AND THIS IS LOAD-BEARING.
    #
    # They used to be positional -- f"it{k:04d}" assigned after the shuffle. That
    # is safe only if the pool never changes, and the pool grows every time
    # phase06 writes a new sample file. On 2026-08-19 the pool went from 362 to
    # 755 items; the resume path reloaded ratings keyed by the OLD positions and
    # joined them to the NEW items, so every rating was attached to a different
    # document than the one it was given for. Nothing errored. The control gate
    # printed real 2.70 vs scrambled 2.86 -- a clean, plausible, entirely
    # meaningless number that would have been read as "the judges cannot tell
    # real Cirebonese from word salad".
    #
    # Hashing the text makes an id mean the same document forever, so a cached
    # rating either matches the right item or does not match at all.
    for it in items:
        h = hashlib.sha1(f"{it['group']}\x00{it['text']}".encode()).hexdigest()
        it["id"] = f"it_{h[:16]}"
    return items


def parse(content):
    """Recover a verdict from a judge reply, tolerantly.

    The original was a single greedy `\\{.*\\}`. That spans from the first brace
    to the LAST one, so any prose containing a stray brace -- or a fenced block
    followed by commentary -- makes json.loads fail and the reply is discarded.
    On 2026-08-19 that silently dropped 160 of 755 paid replies, and the drops
    were NOT uniform: 100% of scrambled controls parsed against 85% of real
    ones, biasing the very gap the control gate measures.

    Retrying is not the fix. Calls use temperature 0.0 and a fixed seed, so a
    retry returns the identical unreadable text and pays twice for it. Parsing
    better is the fix, which is also why run_judge now stores raw content for
    misses -- so a future parser improvement costs nothing to apply.
    """
    if not content:
        return None
    cands = []
    # fenced blocks first: the most common wrapper, and the cleanest signal
    cands += re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", content, re.S)
    # then every balanced-looking object, shortest first, rather than one
    # greedy span across the whole reply
    cands += re.findall(r"\{[^{}]*\}", content, re.S)
    cands.append(content)
    for c in cands:
        try:
            d = json.loads(c)
        except Exception:
            continue
        if isinstance(d, dict) and "fluency" in d:
            return d
    # last resort: the field alone, however it was wrapped. A judge that wrote
    # `fluency: 4` in prose still told us what it thought.
    m = re.search(r'"?fluency"?\s*[:=]\s*"?([0-9]+(?:\.[0-9]+)?)', content, re.I)
    if m:
        return {"fluency": float(m.group(1)), "recovered_from_prose": True}
    return None


def run_judge(model, items, budget):
    from llm_client import get_client, chat
    client = get_client("https://openrouter.ai/api/v1")
    # unparsed is tracked SEPARATELY from fails. fails counts API exceptions;
    # unparsed counts replies that arrived and cost money but carried no
    # readable verdict. Folding the second into "0 failures" is how a run
    # reported 595/755 parsed and 0 failures on 2026-08-19 -- a 21% silent loss
    # that never appeared in any summary line.
    out, spent, fails, unparsed, raw_misses = {}, 0.0, 0, {}, {}
    for i, it in enumerate(items):
        if spent >= budget:
            print(f"  [{model}] budget stop at item {i}, spent ${spent:.4f}", flush=True)
            break
        try:
            # max_tokens was 200 and it silently cost 61 replies. On OpenRouter,
            # reasoning tokens are billed against the SAME completion budget as
            # content, so a reasoning model spends the allowance thinking and the
            # JSON comes back truncated mid-token ('```json\n{"is_cire'). Retrying
            # cannot fix it -- temperature is 0.0 with a fixed seed, so the
            # truncation reproduces exactly. It pushed luna's coverage to 89.2%,
            # under the 90% guard, and the dropped items were measurably the
            # BETTER text (+0.47), so low-coverage cells were deflated rather than
            # inflated. 800 leaves room for reasoning plus a short JSON object.
            r = chat(client, build_system(), USER_TMPL.format(text=it["text"], field=LANGS[LANG]["field"]),
                     seed=SEED, model=model, max_tokens=800, temperature=0.0)
        except Exception as e:
            fails += 1
            if fails <= 3:
                print(f"  [{model}] call failed: {type(e).__name__}: {e}", flush=True)
            if fails > 20:
                print(f"  [{model}] too many failures, stopping", flush=True)
                break
            continue
        spent += float(r.get("cost") or 0.0)
        p = parse(r["content"])
        if p:
            out[it["id"]] = p
        else:
            unparsed[it["group"]] = unparsed.get(it["group"], 0) + 1
            # Keep the reply. It is already paid for, and temperature 0.0 with a
            # fixed seed means re-asking buys the same bytes again -- so the only
            # cheap route to recovering these is a better parser run offline.
            raw_misses[it["id"]] = {"group": it["group"],
                                    "content": (r.get("content") or "")[:2000]}
        if i and i % 50 == 0:
            print(f"  [{model}] {i}/{len(items)}  ${spent:.4f}", flush=True)
    if unparsed:
        # Per-group, because a drop rate that is HIGHER on one condition biases
        # the control gate in the direction of that condition. A judge that
        # refuses to emit JSON for word salad, say, silently deletes the very
        # items the gate depends on.
        tot = sum(unparsed.values())
        print(f"  [{model}] {tot} replies arrived but did not parse "
              f"(paid for, no verdict): {dict(sorted(unparsed.items()))}",
              flush=True)
    if raw_misses:
        d = ROOT / "autoresearch/experiments/results"
        d.mkdir(parents=True, exist_ok=True)
        f = d / ("phase09_unparsed__" + re.sub(r"[^a-z0-9]+", "_", model.lower()) + ".json")
        f.write_text(json.dumps(raw_misses, indent=2, ensure_ascii=False))
        print(f"  [{model}] raw text of {len(raw_misses)} unparsed replies -> {f.name}", flush=True)
    return out, spent, fails, unparsed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate-only", action="store_true",
                    help="grade only the 60 control items and stop")
    ap.add_argument("--budget", type=float, default=MAX_SPEND_USD)
    ap.add_argument("--lang", default="balinese", choices=sorted(LANGS))
    args = ap.parse_args()
    global LANG, RESULTS
    LANG = args.lang
    if LANG != "balinese":
        RESULTS = RESULTS.with_name(f"phase09_fluency_judge__{LANG}.json")

    # the provider pin from the gpt-oss work names coreweave/deepinfra, which do
    # not serve Gemini or OpenAI routes -- leaving it set returns no endpoints
    os.environ.pop("AUTORESEARCH_LLM_PROVIDERS", None)
    os.environ.setdefault("AUTORESEARCH_LLM_REASONING", "low")
    # llm_client reads AUTORESEARCH_LLM_API_KEY (default "not-needed", which is
    # correct for the local llama.cpp endpoint and a 401 against OpenRouter).
    # Bridge from the key actually stored in .env, without ever echoing it.
    if not os.environ.get("AUTORESEARCH_LLM_API_KEY", "").startswith("sk-"):
        key = os.environ.get("OPENROUTER_API_KEY", "")
        if not key:
            env = ROOT / ".env"
            if env.exists():
                for line in env.read_text().splitlines():
                    if line.strip().startswith("OPENROUTER_API_KEY="):
                        key = line.split("=", 1)[1].strip().strip("'\"")
                        break
        if not key:
            print("ERROR: no OPENROUTER_API_KEY in environment or .env", flush=True)
            sys.exit(1)
        os.environ["AUTORESEARCH_LLM_API_KEY"] = key
    # llm_client captured LOCAL_API_KEY at import time, so refresh the module
    import llm_client
    llm_client.LOCAL_API_KEY = os.environ["AUTORESEARCH_LLM_API_KEY"]
    print("auth: OpenRouter key loaded", flush=True)

    items = build_pool()
    controls = [it for it in items if it["group"].startswith("control_")]
    pool = controls if args.validate_only else items
    print(f"pool: {len(pool)} items ({len(controls)} controls, "
          f"{sum(1 for i in items if i['group'].startswith('gen:'))} generations, "
          f"{sum(1 for i in items if i['group'] == 'human_ceiling')} human ceiling)",
          flush=True)

    FIGDIR.mkdir(parents=True, exist_ok=True)
    with open(FIGDIR / "phase09_blind_items.jsonl", "w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    # what Claude grades: stratified so every group is represented
    rng = random.Random(SEED + 9)
    bygroup = {}
    for it in items:
        bygroup.setdefault(it["group"], []).append(it)
    per = max(1, CLAUDE_SUBSET // max(1, len(bygroup)))
    subset = [x for g in bygroup.values() for x in rng.sample(g, min(per, len(g)))]
    with open(FIGDIR / "phase09_claude_subset.jsonl", "w", encoding="utf-8") as fh:
        for it in subset:
            fh.write(json.dumps({"id": it["id"], "text": it["text"]},
                                ensure_ascii=False) + "\n")
    print(f"claude subset: {len(subset)} items -> phase09_claude_subset.jsonl", flush=True)

    res = json.loads(RESULTS.read_text()) if RESULTS.exists() else {
        "exp": "phase09_fluency_judge",
        "created": datetime.now(timezone.utc).isoformat(),
        "judges": JUDGES + ["claude (this session, blind subset)"],
        "excluded_judge": "gpt-oss-120b -- it generated the Arm C corpus (self-preference bias)",
        "max_spend_usd": args.budget,
        "n_items": len(items),
        "ratings": {}, "spend": {},
    }

    # Resume PER ITEM, not per model. The old check was `if model in
    # res["ratings"]: skip`, which treated a judge as finished the moment it had
    # rated anything -- so growing the pool silently left the new items unrated
    # while the summary reported on the whole pool. Now a judge is asked for
    # exactly the items it is missing, and ids are content-addressed, so a
    # cached rating is either for this exact text or is not used at all.
    # --validate-only means what its help text says: grade the 60 control items
    # and stop. It previously only forced a re-judge, so it re-rated the WHOLE
    # pool at full cost -- the opposite of the cheap safety check it advertises.
    if args.validate_only:
        pool = [it for it in pool if it["group"].startswith("control_")]
        print(f"validate-only: {len(pool)} control items, generations skipped",
              flush=True)

    per_judge_budget = args.budget / max(1, len(JUDGES))
    for model in JUDGES:
        have = res["ratings"].get(model, {}) if not args.validate_only else {}
        stale = [k for k in have if not k.startswith("it_")]
        if stale:
            # Positional leftovers from before the id scheme changed. They
            # cannot be matched to a document, so they are dropped rather than
            # silently mis-joined.
            print(f"[{model}] discarding {len(stale)} ratings with pre-hash "
                  f"positional ids -- they cannot be matched to a document",
                  flush=True)
            have = {k: v for k, v in have.items() if k.startswith("it_")}
        todo = [it for it in pool if it["id"] not in have]
        if not todo:
            print(f"[{model}] all {len(pool)} items already rated, skipping",
                  flush=True)
            res["ratings"][model] = have
            continue
        print(f"=== {model} === {len(todo)}/{len(pool)} items to rate "
              f"({len(have)} reused)", flush=True)
        got, spent, fails, unparsed = run_judge(model, todo, per_judge_budget)
        res["ratings"][model] = {**have, **got}
        res["spend"][model] = round(res["spend"].get(model, 0) + spent, 4)
        res.setdefault("failures", {})[model] = fails
        res.setdefault("unparsed_by_group", {})[model] = unparsed
        print(f"  {len(got)}/{len(todo)} newly parsed, "
              f"{len(res['ratings'][model])}/{len(pool)} total, "
              f"${spent:.4f}, {fails} failures", flush=True)
        RESULTS.parent.mkdir(parents=True, exist_ok=True)
        res["n_items"] = len(items)
        RESULTS.write_text(json.dumps(res, indent=2, ensure_ascii=False))

    # control discrimination: the gate every judge has to pass
    groups = {it["id"]: it["group"] for it in items}
    # Coverage guard. Every number below is a mean over items whose id matched;
    # if the match rate is low the means are computed on a biased remnant and
    # are not comparable to anything. Say so loudly rather than printing a
    # confident-looking average over 4% of the pool.
    for model, got in res["ratings"].items():
        matched = sum(1 for i in got if i in groups)
        if not got:
            continue
        pct = 100.0 * matched / len(pool)
        if pct < 90.0:
            print(f"WARNING [{model}] only {matched}/{len(pool)} ratings "
                  f"({pct:.1f}%) match a current pool item -- every mean below "
                  f"is over a partial, non-random remnant", flush=True)
    print(f"\n{'judge':40s}{'real':>8s}{'scram':>8s}{'idswap':>8s}{'gate':>10s}")
    for model, got in res["ratings"].items():
        m = {}
        for cond in ("control_real", "control_scrambled", "control_id_swapped"):
            v = [d["fluency"] for i, d in got.items()
                 if groups.get(i) == cond and isinstance(d.get("fluency"), (int, float))]
            m[cond] = sum(v) / len(v) if v else float("nan")
        ok = m["control_real"] - m["control_scrambled"] >= 1.0
        res.setdefault("control_check", {})[model] = {
            **{k: round(v, 2) for k, v in m.items()},
            "real_minus_scrambled": round(m["control_real"] - m["control_scrambled"], 2),
            "passes": bool(ok)}
        print(f"{model:40s}{m['control_real']:>8.2f}{m['control_scrambled']:>8.2f}"
              f"{m['control_id_swapped']:>8.2f}{'PASS' if ok else 'FAIL':>10s}")
    print(f"\ntotal spend ${sum(res['spend'].values()):.4f}", flush=True)
    RESULTS.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print("PHASE09 COMPLETE", flush=True)


if __name__ == "__main__":
    main()
