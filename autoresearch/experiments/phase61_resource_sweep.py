#!/usr/bin/env python
"""
phase61 -- P1.1 resource sweep: what monolingual/parallel text actually exists on
the Hub for the five target languages and their neighbour candidates.

Answers the question the expansion plan is blocked on: for min/ace/mak, is there
enough real text to train a from-scratch baseline at all (Gate G1), and how big is
each language's NEIGHBOUR corpus (the 42x lever from FINDINGS 8l)?

METHOD -- deliberately does not download anything. The HF datasets-server exposes
per-config row counts and byte sizes; this script resolves each (dataset, language)
pair to a config name and reads the size endpoint. That turns a multi-hundred-GB
download into a few hundred HTTP calls.

Numbers reported are ROWS and BYTES as the server reports them, NOT tokens. Rows
are not comparable across datasets (a NusaX row is a sentence, a FineWeb-2 row is a
document). Bytes are the honest cross-dataset comparator; a token estimate needs
the actual training tokenizer, which is P1 follow-up work, not this script.

CAVEAT, load-bearing: a size here is an UPPER BOUND on usable text. Every prior
corpus in this programme lost a large fraction to dedup + language screening --
and per FINDINGS 11a / the `ring` homograph incident, the screening step is where
Minangkabau in particular is expected to lose most, because its overlap with
Indonesian is structural rather than accidental. Do not quote these numbers as
corpus sizes.
"""
from __future__ import annotations

import json
import re
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path("/home/haznitrama/scale-resources")
OUT = ROOT / "autoresearch/experiments/results/phase61_resource_sweep.json"
API = "https://datasets-server.huggingface.co"

# ISO codes, with the aliases each source actually uses.
TARGETS = {
    "ban": ["ban", "ban_Latn", "balinese"],
    "cbn": ["cbn", "cbn_Latn", "cirebonese"],                # rarely present
    "min": ["min", "min_Latn", "min_Arab", "minangkabau"],
    "ace": ["ace", "ace_Latn", "ace_Arab", "acehnese"],
    # `mak` is Makasar in ISO 639-3. Some Hub configs also carry `mks_Latn`;
    # `mks` is Silacayoapan Mixtec, NOT Makassarese, so it is deliberately NOT
    # aliased here -- conflating them would inflate the Makassarese total with an
    # unrelated Mesoamerican language.
    "mak": ["mak", "mak_Latn", "makassarese", "makassar"],
}
NEIGHBOURS = {
    "bug": ["bug", "bug_Latn", "buginese"],                  # -> mak
    "jv":  ["jv", "jav", "jav_Latn", "javanese"],            # -> cbn, ban
    "su":  ["su", "sun", "sun_Latn", "sundanese"],           # -> ban
    "id":  ["id", "ind", "ind_Latn", "indonesian"],          # -> min
    "ms":  ["ms", "msa", "zsm", "zsm_Latn", "malay"],        # -> min
    "bjn": ["bjn", "bjn_Latn", "banjarese"],                 # related Malayic
}
ALL_LANGS = {**TARGETS, **NEIGHBOURS}

# Sources worth sweeping, from the P1.1 list. `kind` records what a row means, so
# the report cannot silently compare a sentence count against a document count.
SOURCES = [
    ("HuggingFaceFW/fineweb-2",            "web docs"),
    ("HuggingFaceFW/finepdfs",             "pdf docs"),
    ("cis-lmu/GlotCC-V1",                  "web docs"),
    ("cis-lmu/Glot500",                    "mixed docs"),
    ("HPLT/HPLT2.0_cleaned",               "web docs"),
    ("openbmb/DCAD-2000",                  "web docs"),
    ("uonlp/CulturaX",                      "web docs"),
    ("wikimedia/wikipedia",                "wiki articles"),
    ("omarkamali/wikipedia-monthly",       "wiki articles"),
    ("sabilmakbar/sea_wiki",               "wiki articles"),
    ("goldfish-models/fish-food",          "LM train text"),
    ("indonlp/NusaX-senti",                "sentences"),
    ("Davlan/sib200",                      "sentences"),
    ("openlanguagedata/flores_plus",       "sentences"),
    ("google/smol",                        "translations"),
    ("CohereLabs/aya_collection_language_split", "instructions"),
    ("akoksal/muri-it-language-split",     "instructions"),
    ("alexandrainst/multi-wiki-qa",        "QA pairs"),
    ("HuggingFaceFW/finetranslations",     "parallel"),
]

TOKEN = os.environ.get("HF_TOKEN") or ""
if not TOKEN:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("HF_TOKEN="):
                TOKEN = line.split("=", 1)[1].strip()


def get(path, **params):
    url = f"{API}/{path}?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url)
    if TOKEN:
        req.add_header("Authorization", f"Bearer {TOKEN}")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                return {"_error": f"gated/{e.code}"}
            if e.code == 404:
                return {"_error": "404"}
            if e.code in (429, 500, 502, 503) and attempt < 3:
                time.sleep(3 * (attempt + 1))
                continue
            return {"_error": f"http/{e.code}"}
        except Exception as e:  # noqa: BLE001 - network sweep, keep going
            if attempt < 3:
                time.sleep(3 * (attempt + 1))
                continue
            return {"_error": type(e).__name__}
    return {"_error": "retries"}


def match_config(configs, aliases):
    """Resolve a language to a config name, preferring exact then prefixed matches."""
    low = {c.lower(): c for c in configs}
    for a in aliases:
        if a.lower() in low:
            return low[a.lower()]
    # Separator-tolerant match. Sources disagree on the delimiter and on case:
    # fineweb-2/DCAD use `ace_Latn`, GlotCC uses `ace-Latn`, goldfish uses
    # `ace_latn`, wikipedia uses `20231101.ace`. An earlier version of this
    # function handled only `.` and `_`, which silently dropped GlotCC-V1 for
    # EVERY language -- the kind of false zero that would have wrongly retired a
    # language at Gate G1. Match on a token boundary of any of `._-` instead.
    for a in aliases:
        al = re.escape(a.lower())
        pat = re.compile(rf"(?:^|[._-]){al}(?:[._-]|$)")
        for c in configs:
            if pat.search(c.lower()):
                return c
    return None


def sweep():
    out = {"exp": "phase61_resource_sweep",
           "note": "rows/bytes are UPPER BOUNDS before dedup + language screening; "
                   "rows are not comparable across sources (see `kind`)",
           "sources": {}}
    for ds, kind in SOURCES:
        print(f"\n=== {ds} ({kind})", flush=True)
        info = get("compatible-libraries", dataset=ds)  # cheap existence probe
        cfg = get("splits", dataset=ds)
        if "_error" in cfg:
            print(f"  !! {cfg['_error']}", flush=True)
            out["sources"][ds] = {"kind": kind, "error": cfg["_error"]}
            continue
        configs = sorted({s["config"] for s in cfg.get("splits", [])})
        sizes = get("size", dataset=ds)
        by_cfg = {}
        if "size" in sizes:
            for c in sizes["size"].get("configs", []):
                by_cfg[c["config"]] = c
        entry = {"kind": kind, "n_configs": len(configs), "langs": {}}
        for lang, aliases in ALL_LANGS.items():
            c = match_config(configs, aliases)
            if not c:
                continue
            s = by_cfg.get(c, {})
            rec = {"config": c,
                   "rows": s.get("num_rows"),
                   "bytes": s.get("num_bytes_original_files") or s.get("num_bytes_parquet_files")}
            entry["langs"][lang] = rec
            mb = (rec["bytes"] or 0) / 1e6
            print(f"  {lang:4s} {c:24s} rows={str(rec['rows']):>12s} "
                  f"{mb:>10.1f} MB", flush=True)
        out["sources"][ds] = entry
        time.sleep(0.4)
    return out


def summarize(out):
    """Per-language roll-up across sources, split target vs neighbour."""
    roll = {}
    for lang in ALL_LANGS:
        tot_b, tot_r, present = 0, 0, []
        for ds, e in out["sources"].items():
            rec = e.get("langs", {}).get(lang)
            if not rec:
                continue
            present.append(ds)
            tot_b += rec.get("bytes") or 0
            tot_r += rec.get("rows") or 0
        roll[lang] = {
            "role": "target" if lang in TARGETS else "neighbour",
            "n_sources": len(present),
            "total_bytes_upper_bound": tot_b,
            "total_MB_upper_bound": round(tot_b / 1e6, 1),
            "total_rows": tot_r,
            "sources": present,
        }
    out["per_language"] = roll
    print("\n\n==================== ROLL-UP (upper bounds) ====================")
    print(f"{'lang':6s} {'role':10s} {'srcs':>5s} {'MB':>12s} {'rows':>14s}")
    for lang, r in sorted(roll.items(), key=lambda kv: -kv[1]["total_bytes_upper_bound"]):
        print(f"{lang:6s} {r['role']:10s} {r['n_sources']:5d} "
              f"{r['total_MB_upper_bound']:12,.1f} {r['total_rows']:14,d}")
    return out


def main():
    out = summarize(sweep())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
