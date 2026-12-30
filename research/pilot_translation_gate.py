#!/usr/bin/env python
"""S2.23 -- can an available model write min/ace/bug at all?

The ban/cbn pipeline generates by TRANSLATING Indonesian into the target language with
lexicon hints (prompts.TRANSLATION_INSTRUCTION), so that is what this gate tests. Cirebonese
had to be gated on marker rates because it has no gold translations (F61); min, ace and bug
have human parallel pairs, so this scores against the reference directly.

Three reference points per language, because a translation score alone says nothing:

    copy      the Indonesian source, submitted unchanged as the "translation". This is the
              floor a model beats only by actually changing language, and for close pairs
              like Indonesian-Minangkabau it is high.
    model     the model under test, with and without a lexicon hint block
    human     a second human translation is not available, so the reference itself is the
              ceiling (chrF 100) -- read the model's score against copy, not against 100.

Metrics: chrF (character 6-gram F-score, beta=2, implemented here to avoid a dependency),
target-vocabulary rate of the output (the F89/F94 screen -- does it even use target words),
and dictionary coverage of the reference's content words.

    python research/pilot_translation_gate.py --langs min ace bug --n 150 --workers 4
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scaleres.dataprep.qc_parallel import DICT, LANGUAGE_NAME, PAR, toks  # noqa: E402

RESULTS = ROOT / "autoresearch/experiments/results"
OUT = ROOT / "dataset/synthetic_raw"
N_DEFAULT = 150
HINT_MAX = 25            # lexicon entries per prompt, as the production prompt does
CHRF_N, CHRF_BETA = 6, 2

SYSTEM = ("You are a precise translation assistant. Follow every user instruction carefully. "
          "Never describe internal reasoning or thought processes. Always reply only with a "
          'single valid JSON object containing exactly one string key: "{key}". Never add '
          "commentary, code fences, or extra text.")
INSTRUCTION = (
    "Given the text above in Indonesian, translate it into {language}. Translate only the "
    "content inside <text>...</text>; do not translate or echo <instruction> or any lexicon "
    "blocks.{hint_note} Do not translate word-by-word. Produce a proper, high-quality "
    "translation that is grammatically correct and natural while keeping the meaning the "
    "same. You may change word order, add or omit function words, and apply appropriate "
    "affixes, particles and pronouns to fit {language} grammar. Use a neutral, natural "
    "register. Priority: (1) natural, idiomatic {language} grammar, (2) faithful meaning"
    "{hint_priority}. Return only a single valid, minified JSON object with exactly one "
    'string field: "{key}"; no explanations, tags, lists, headings or code fences. If '
    "uncertain, choose the most natural single rendering and commit without hedging.")
HINT_NOTE = (" You will be given a small lexicon of candidate equivalents from Indonesian to "
             "{language} for some words from the text. Treat it only as a reference. Lexicon "
             "entries are lemmas; inflect or derive as needed. If a listed equivalent is "
             "unnatural or incorrect in context, ignore it and choose a better alternative.")


def chrf(hyp: str, ref: str, n: int = CHRF_N, beta: int = CHRF_BETA) -> float:
    """chrF: F-score over character n-grams, spaces removed, averaged over orders 1..n."""
    def grams(s, k):
        s = re.sub(r"\s+", "", s.lower())
        return Counter(s[i:i + k] for i in range(len(s) - k + 1))
    ps, rs = [], []
    for k in range(1, n + 1):
        h, r = grams(hyp, k), grams(ref, k)
        overlap = sum((h & r).values())
        ps.append(overlap / max(sum(h.values()), 1))
        rs.append(overlap / max(sum(r.values()), 1))
    p, r = sum(ps) / n, sum(rs) / n
    if p + r == 0:
        return 0.0
    b2 = beta * beta
    return 100 * (1 + b2) * p * r / (b2 * p + r)


def ind_to_target(lang: str, mined: bool = True) -> dict:
    """Indonesian word -> target equivalents, for the prompt's hint block.

    Reads the BUILT dict/idn_<lang>.json rather than the raw jsonl: the raw bug and mak
    entries carry schwa and glottal notation that is not how the language is written, and
    the first bug pilot duly emitted that notation into its own output ("Ri okko e..."),
    losing 8 chrF to the copy baseline. Mined pairs fill in behind the curated entries for
    the languages whose dictionaries are English-glossed."""
    fwd = defaultdict(list)
    built = ROOT / "dict" / f"idn_{lang}.json"
    src = json.loads(built.read_text()) if built.exists() else {}
    for w, targets in src.items():
        fwd[w] = list(targets)
    extra = ROOT / "dict" / f"idn_{lang}_mined.json"
    if mined and extra.exists():
        for w, targets in json.loads(extra.read_text()).items():
            for t in targets:
                if t != w and t not in fwd[w]:      # identity pairs teach the model nothing
                    fwd[w].append(t)
    return fwd


def target_vocabulary(lang: str, exclude_rows: set) -> set:
    """Dictionary headwords + tokens seen twice in human targets, minus the test rows."""
    from datasets import load_from_disk
    heads = Counter()
    with open(DICT / lang / "combined_v1.jsonl", encoding="utf-8") as f:
        for l in f:
            heads.update(toks(json.loads(l)["headword"]))
    df = load_from_disk(str(PAR / f"{lang}_v1")).select_columns(["tier", "tgt_text"]).to_pandas()
    human = [t for i, t in enumerate(df[df.tier == "human"].tgt_text) if i not in exclude_rows]
    seen = Counter(t for x in human for t in set(toks(x)))
    return set(heads) | {w for w, c in seen.items() if c >= 2}


def sample_pairs(lang: str, n: int, seed: int = 0) -> list:
    from datasets import load_from_disk
    ds = load_from_disk(str(PAR / f"{lang}_v1"))
    meta = ds.select_columns(["tier", "src_lang"]).to_pandas()
    rows = meta.index[(meta.tier == "human") & (meta.src_lang == "ind")].tolist()
    if not rows:
        # ace has no Indonesian-source human pairs -- its human tier is the English-source
        # oldi_seed. The dictionary example pairs are ind->ace and match the pipeline's
        # direction, so they stand in, at the cost of being phrases rather than sentences.
        rows = meta.index[(meta.tier == "human_unverified") & (meta.src_lang == "ind")].tolist()
    if not rows:
        raise SystemExit(f"{lang}: no Indonesian-source reference pairs")
    rows = random.Random(seed).sample(rows, min(n, len(rows)))
    sel = ds.select(rows)
    return [{"row": int(r), "src": s, "ref": t, "source": src, "config": cfg}
            for r, s, t, src, cfg in zip(rows, sel["src_text"], sel["tgt_text"],
                                         sel["source"], sel["config"])]


def build_prompt(lang: str, src: str, fwd: dict, hints: bool) -> tuple[str, str]:
    key = LANGUAGE_NAME[lang].lower()
    block = ""
    if hints:
        seen, lines = set(), []
        for w in [t for t in re.findall(r"[A-Za-z']+", src.lower())]:
            if w in fwd and w not in seen and len(lines) < HINT_MAX:
                seen.add(w)
                lines.append(f"{w}: {', '.join(fwd[w][:3])}")
        block = "\n<lexicon>\n" + "\n".join(lines) + "\n</lexicon>" if lines else ""
    instruction = INSTRUCTION.format(
        language=LANGUAGE_NAME[lang], key=key,
        hint_note=HINT_NOTE.format(language=LANGUAGE_NAME[lang]) if hints and block else "",
        hint_priority=", (3) use of the lexicon where helpful" if hints and block else "")
    user = f"<text>\n{src}\n</text>{block}\n<instruction>\n{instruction}\n</instruction>"
    return SYSTEM.format(key=key), user


def parse_out(raw: str, key: str) -> str:
    m = re.search(r'"' + key + r'"\s*:\s*"((?:[^"\\]|\\.)*)"', raw)
    if m:
        return json.loads('"' + m.group(1) + '"')
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    try:
        d = json.loads(raw)
        if isinstance(d, dict) and d:
            return str(list(d.values())[0])
    except Exception:
        pass
    return raw.strip()


def run_lang(lang: str, n: int, workers: int) -> dict:
    from scaleres.dataprep.ocr_dictionary import call
    pairs = sample_pairs(lang, n)
    fwd = ind_to_target(lang)
    vocab = target_vocabulary(lang, {p["row"] for p in pairs})
    key = LANGUAGE_NAME[lang].lower()
    out_path = OUT / f"pilot_{lang}_translation" / "shard_000.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if out_path.exists():
        for l in open(out_path, encoding="utf-8"):
            r = json.loads(l)
            done[(r["row"], r["arm"])] = r
    todo = [(p, arm) for p in pairs for arm in ("hint", "plain") if (p["row"], arm) not in done]

    def one(item):
        p, arm = item
        sysmsg, user = build_prompt(lang, p["src"], fwd, arm == "hint")
        t0 = time.time()
        raw, usage, _ = call([{"role": "system", "content": sysmsg},
                              {"role": "user", "content": user}], 600)
        return {**p, "arm": arm, "hyp": parse_out(raw, key), "raw_len": len(raw),
                "secs": round(time.time() - t0, 1),
                "prompt_tokens": (usage or {}).get("prompt_tokens")}

    print(f"{lang}: {len(pairs)} pairs x 2 arms, {len(todo)} calls to make", flush=True)
    with open(out_path, "a", encoding="utf-8") as f:
        with ThreadPoolExecutor(workers) as ex:
            for k, fut in enumerate(as_completed([ex.submit(one, it) for it in todo]), 1):
                r = fut.result()
                done[(r["row"], r["arm"])] = r
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
                if k % 50 == 0:
                    print(f"  {lang} {k}/{len(todo)}", flush=True)

    def stats(texts, refs):
        vr = []
        for t in texts:
            tt = toks(t)
            vr.append(sum(w in vocab for w in tt) / len(tt) if tt else 0.0)
        return {"chrf": round(sum(chrf(h, r) for h, r in zip(texts, refs)) / max(len(texts), 1), 2),
                "target_vocab_rate": round(sum(vr) / max(len(vr), 1), 3),
                "n": len(texts)}

    refs = [p["ref"] for p in pairs]
    rep = {"lang": lang, "n_pairs": len(pairs),
           "copy_source_baseline": stats([p["src"] for p in pairs], refs),
           "human_reference": stats(refs, refs)}
    for arm in ("plain", "hint"):
        hyps = [done[(p["row"], arm)]["hyp"] for p in pairs if (p["row"], arm) in done]
        hrefs = [p["ref"] for p in pairs if (p["row"], arm) in done]
        rep[arm] = stats(hyps, hrefs)
        rep[arm]["beats_copy_baseline"] = rep[arm]["chrf"] > rep["copy_source_baseline"]["chrf"]
    rep["examples"] = [{"src": p["src"][:160], "ref": p["ref"][:160],
                        "hint": done[(p["row"], "hint")]["hyp"][:160]}
                       for p in pairs[:4] if (p["row"], "hint") in done]
    rep["sources"] = dict(Counter(f"{p['source']}/{p['config']}" for p in pairs))
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="+", default=["min", "ace", "bug"])
    ap.add_argument("--n", type=int, default=N_DEFAULT)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    out = {}
    for lang in a.langs:
        out[lang] = run_lang(lang, a.n, a.workers)
        print(json.dumps({k: v for k, v in out[lang].items() if k != "examples"}, indent=1))
    path = RESULTS / "S2_23_pilot_translation_gate.json"
    prev = json.loads(path.read_text()) if path.exists() else {}
    prev.update(out)
    path.write_text(json.dumps(prev, indent=1, ensure_ascii=False))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
