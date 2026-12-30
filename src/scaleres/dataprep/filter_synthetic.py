#!/usr/bin/env python
"""Filter a raw synthetic corpus. Every generated corpus must pass through this.

Generation on taco is deliberately unfiltered (F48 design note): GlotLID and
s_disc live here, and this programme has twice shipped a filter that later
turned out to be wrong (F35, F38), so raw rescoreable output is the safer
artifact. This is where the judgement gets applied.

Five gates, in cost order so the cheap ones run first:

  1. WEB BOILERPLATE. The CPT'd generator emits links; the exemplar pool barely
     matters. Measured 2026-10-01 across every clean corpus, holding the pool
     fixed at the old (0-625,431) range: the older generator produced URLs in
     0.009-0.010% of kept docs (ban_100M_real2, ban_real2, ban_ctrl) while the
     current llamatuned generator produces 0.514% on that SAME pool
     (ban_107M_llamatuned) -- a 50x jump. Switching pool moves it only ~20-25%
     further (cbn old pool 0.250% -> cbn ext1 0.295%). An earlier note here
     blamed the FineWeb-derived ext1 pool on a 0.64%-vs-0.01% comparison; that
     comparison confounded pool with generator and was wrong. The gate is still
     right, for a different reason: it must run on EVERY current-generator
     corpus, not just ext1 ones. The degenerate-text gate below catches only the
     long ones, because it triggers on token length. A Balinese sentence built
     around a link is not useful training text, so the doc goes.
  2. DEGENERATE TEXT. ~1% of generations are repetition loops that ran to the
     token cap -- tails like " a a a a a a a a ..." (F48). They are caught by
     the repetition heuristics in quality_utils, which reject 100% of capped
     docs and 1.3% of normal ones. This is the gate the operator asked to be
     sure of.
  3. EXACT DUPLICATES on normalised text.
  4. LANGUAGE ID via GlotLID, using the language's accept-list.
  5. s_disc, the discriminative language score, at a configurable threshold.

Each gate's removals are counted and reported separately, because "how much did
we lose and to what" is the number that tells you whether a corpus is healthy or
whether the generator drifted.

A sixth gate, PROMPT LEAK, applies to every language: the CPT'd generator sometimes
writes its own chat template or system instruction into the output (found
2026-12-29, ~0.1% of docs in the ban and cbn corpora filtered before that date; a
second family, the echoed user-message scaffolding, added 2026-12-30).

min / ace / bug have no s_disc and no LID accept-list, so gates 4 and 5 differ:
  4. GlotLID top label must be the target (no probability bar: real ace text sits
     below 0.5 in ~9% of docs).
  5. The S2.26 target-vs-Indonesian marker screen. bug's fitted threshold (0.25)
     flags genuine Buginese, so it is capped at 0: drop only text that carries more
     Indonesian than Buginese markers. Unscorable text is kept.
  Off-language: only the Hangul-script check. The romanised-Korean marker list
  flags genuine Acehnese synthetic text (geu, nan, ...), so it is not applied.

    python -m scaleres.dataprep.filter_synthetic \\
        --in dataset/synthetic_raw/ban_real2 --lang balinese \\
        --out dataset/synthetic_clean/ban_real2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "autoresearch/exp"))
REPORT = ROOT / "autoresearch/experiments/results/filter_synthetic.json"

WS = re.compile(r"\s+")
# Deliberately conservative: an explicit scheme or a www. host, nothing that
# guesses at bare domains. This is the exact pattern every URL-rate figure in the
# docstring was measured with, and a false positive here deletes real Balinese.
URL = re.compile(r"(?:https?|ftp)://|\bwww\.", re.I)
# Chat-template headers, special tokens, and the generator's instruction echoed back.
# The echo is usually PARAPHRASED into the target language or Javanese, so matching the
# system prompt verbatim finds only a small part of it (cbn: 36 docs verbatim, ~0.7%
# with these). Patterns were read for precision on the clean corpora; "penulis ... mahir"
# (genuine Balinese about skilled poets) and "Tugas:" (genuine Cirebonese worksheets)
# were rejected as false positives. Still a lower bound.
LEAK = re.compile(
    r"Cutting Knowledge Date|Today Date:|<\|[a-z0-9_]+\|>|"
    r"Kamu adalah penulis bahasa|Tugasmu\w{0,2}\s*:\s*(?:menulis|nulis|tulis)|"
    r"\b4\s?[-–—]\s?8\s+(?:kalimat|ukara)|"
    r"\bSATU\b[^.\n]{0,30}\b(?:paragraf|kalimat|ukara)\b|"
    r"\b(?:HANYA|KANTOS)\b[^.\n]{0,20}\b(?:bahasa|basa|Basa)\b|ATURAN KETAT|"
    r"BUKAN (?:bahasa|basa) Jawa standar|"
    r"gaya alami (?:lan|dan|tur) bervariasi|Jawa \w+ Solo/Yogya|4-8 sentences|"
    r"(?i:\bteks (?:bahasa |basa )?indon[eé]sia\b[^.\n]{0,60}\bkonteks\b)|"
    r"(?i:terje?mah\w*[^.\n]{0,30}\bkalimat (?:demi|per|antawis) kalimat)|"
    # Second family (found 2026-12-30): the user-message scaffolding echoed back --
    # "Kosakata bantu (Indonesia -> X)", "Contoh kalimat paralel ..., perhatikan gaya lan
    # tata bahasane", "Contoh tulisan asli ... (perhatikan gayanya saja, JANGAN disalin)".
    # Every sampled match in all 5 languages was scaffolding.
    r"(?i:kosakata bantu|contoh (?:kalimat|ukara) paralel|contoh tulisan asli|"
    r"jangan disalin|perhat\w* gaya\w* (?:saja|lan tata|dan tata|tur tata)|"
    r"\((?:basa |bahasa )?indon[eé]sia\s*(?:→|->|—>|-->)\s*(?:basa |bahasa )?\w+\))")

# Every LEAK alternative contains one of these (lowercased). Checking them first is
# several times faster than running the regex over every document.
LEAK_HINTS = ("cutting knowledge", "today date", "<|", "penulis bahasa", "tugasmu", "satu",
              "hanya", "kantos", "aturan ketat", "bukan", "onteks", "kalimat", "ukara",
              "gaya alami", "solo/yogya", "4-8 sentences", "kosakata bantu", "tulisan asli",
              "jangan disalin", "gaya", "indon")


def has_leak(text: str) -> bool:
    low = text.lower()
    return any(k in low for k in LEAK_HINTS) and LEAK.search(text) is not None


# Languages scored with the neighbour screen instead of s_disc.
EXPANSION = ("min", "ace", "bug")


def norm(t: str) -> str:
    return WS.sub(" ", unicodedata.normalize("NFKC", t or "")).strip().lower()


def h(t: str) -> str:
    return hashlib.blake2b(t.encode(), digest_size=8).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--lang", required=True, choices=["balinese", "cirebonese", *EXPANSION])
    ap.add_argument("--out", required=True)
    ap.add_argument("--s-disc-min", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=0,
                    help="stop once this many est. tokens are kept (0 = all)")
    ap.add_argument("--chars-per-token", type=float, default=3.99)
    ap.add_argument("--no-lid", action="store_true",
                    help="skip GlotLID (heuristics + s_disc only)")
    ap.add_argument("--keep-urls", action="store_true",
                    help="keep docs containing a URL (reproduces pre-2026-09-30 runs)")
    a = ap.parse_args()

    from scaleres.dataprep.quality_utils import evaluate_text, LANG_CONFIGS
    expansion = a.lang in EXPANSION
    # evaluate_text(lid=None) uses only the repetition/length heuristics, which are
    # language-agnostic, so the expansion languages borrow the Balinese config.
    cfg = LANG_CONFIGS["balinese" if expansion else a.lang]
    lid = score = None
    if expansion:
        from scaleres.dataprep import screen_neighbour as sn, screen_offlanguage as so
        fit = sn.fit(a.lang)
        thr = min(fit["thr"], 0.0)
        SCORER_VERSION, score_key = "S2.26-neighbour", "neighbour"
        if not a.no_lid:
            from scaleres.dataprep.quality_utils import GlotLanguageIdentifier
            from lid_utils import GLOTLID_MODEL
            glid = GlotLanguageIdentifier(GLOTLID_MODEL, cfg)

            def lid(text, lang):
                label, prob = glid.predict(text.replace("\n", " "))
                return label == f"{lang}_latn", None, label, prob
    else:
        from s_disc import s_disc_score, SCORER_VERSION
        score_key = "s_disc"
        if not a.no_lid:
            from lid_utils import check_text
            lid = check_text

    files = sorted(Path(a.inp).glob("*.jsonl"))
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "clean.jsonl"

    seen: set[str] = set()
    n_in = kept = kept_chars = 0
    drop = Counter()
    heur_reason = Counter()
    lid_labels = Counter()
    sdisc_kept: list[float] = []

    with open(out_path, "w", encoding="utf-8") as fout:
        for f in files:
            for line in open(f, encoding="utf-8"):
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    drop["malformed_line"] += 1
                    continue
                n_in += 1
                text = (r.get("text") or "").strip()
                if not text:
                    drop["empty"] += 1
                    continue

                # 1. web boilerplate carried over from the FineWeb-derived pool
                if not a.keep_urls and URL.search(text):
                    drop["url"] += 1
                    continue

                if has_leak(text):
                    drop["prompt_leak"] += 1
                    continue

                # 2. degenerate / repetition / malformed tokens
                ev = evaluate_text(text, cfg, lid=None)
                if not ev.ok:
                    drop["heuristic"] += 1
                    heur_reason[ev.reason] += 1
                    continue

                # 3. exact duplicate
                key = h(norm(text))
                if key in seen:
                    drop["duplicate"] += 1
                    continue
                seen.add(key)

                # 4. language id
                if lid is not None:
                    ok, reason, label, prob = lid(text, a.lang)
                    lid_labels[label or "none"] += 1
                    if not ok:
                        drop["lid"] += 1
                        continue

                # 5. discriminative language score (neighbour screen for EXPANSION)
                if expansion:
                    if so.hangul_share(text) >= so.HANGUL_SHARE:
                        drop["hangul"] += 1
                        continue
                    sd = sn.score(text, fit["tm"], fit["nm"])
                    if sd is not None and sd < thr:
                        drop["indonesian_like"] += 1
                        continue
                else:
                    sd = s_disc_score(text, a.lang)
                    if sd < a.s_disc_min:
                        drop["s_disc"] += 1
                        continue

                fout.write(json.dumps(
                    {"text": text, score_key: None if sd is None else round(sd, 4),
                     "src_i": r.get("src_i"), "latent": r.get("latent")},
                    ensure_ascii=False) + "\n")
                kept += 1
                kept_chars += len(text)
                if sd is not None:
                    sdisc_kept.append(sd)
                if a.max_tokens and kept_chars / a.chars_per_token >= a.max_tokens:
                    break
            if a.max_tokens and kept_chars / a.chars_per_token >= a.max_tokens:
                break

    est = kept_chars / a.chars_per_token
    sdisc_kept.sort()
    summary = {
        "input": a.inp, "output": str(out_path),
        "lang": a.lang, "scorer_version": SCORER_VERSION,
        "s_disc_min": None if expansion else a.s_disc_min, "lid": not a.no_lid,
        **({"neighbour_thr": thr, "neighbour_detect": round(fit["detect"], 4)} if expansion else {}),
        "url_gate": not a.keep_urls,
        "docs_in": n_in, "docs_kept": kept,
        "keep_rate": round(kept / max(1, n_in), 4),
        "est_tokens_kept": int(est), "chars_kept": kept_chars,
        "dropped": dict(drop), "heuristic_reasons": dict(heur_reason),
        "lid_labels": dict(lid_labels.most_common(8)),
        f"{score_key}_median": round(sdisc_kept[len(sdisc_kept) // 2], 4) if sdisc_kept else None,
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    print(json.dumps(summary, indent=1, ensure_ascii=False))

    # Also drop the summary NEXT TO the corpus. The central REPORT is keyed by input
    # path and is easy to lose track of; a corpus directory that cannot say its own
    # keep rate, token count and scorer version is unciteable months later.
    (out_path.parent / "manifest.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")

    prev = json.loads(REPORT.read_text()) if REPORT.exists() else []
    prev = [p for p in prev if p.get("input") != a.inp]
    prev.append(summary)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(prev, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
