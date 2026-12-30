#!/usr/bin/env python
"""Render generation bundles for the expansion languages (min / ace / bug).

The Balinese/Cirebonese bundles come from research/export_generation_bundle.py,
which routes through autoresearch/exp/e2_generate.py. That path is wired for two
languages and FALLS BACK SILENTLY on anything else (load_pool maps every
non-Balinese language to the Cirebonese pool; build_system drops to the generic
prompt). Rather than thread three more languages through production code, this
module is a separate, explicit path:

  * Same prompt TEMPLATE as Balinese production (generic system prompt, same
    user-turn layout, real_k=2 style anchors, parallel_k=0). `selftest`
    re-renders Balinese through this module and asserts byte-equality with
    e2_generate, so the template cannot drift.
  * Same EXEMPLARS, keyed by the same `i` as the Balinese current-method
    corpora (old pool i < 625,432, ext1 pool after). Every language then gets
    the same Indonesian topics, so a cross-language comparison varies only the
    language, and outputs can be paired per exemplar. The `latent` field is a
    BALINESE SAE gap latent kept for provenance only -- it means nothing here.
  * Hints from dict/idn_<lang>.json (S2.24, already orthography-folded for
    bug, F99). Two deliberate differences from Balinese, recorded in _meta:
    identity glosses are skipped (min's dictionary is ~34% identity pairs, and
    "kamu -> kamu" teaches nothing), and glosses carrying characters outside
    Latin/Latin-1 are skipped (dictionary notation such as "kau" with a macron,
    plus a few OCR artefacts in ace).
  * Real style anchors from the language's current corpus, gated on: secular
    religious_label only, prose/heuristic checks identical to parallel_hints,
    the S2.26 target-vs-Indonesian marker screen (score >= its gold threshold),
    and ZERO 10-gram overlap with the language's OOD eval floor.

    python -m scaleres.generation.expansion_bundle selftest
    python -m scaleres.generation.expansion_bundle pilot --langs min ace bug --n 1000
    python -m scaleres.generation.expansion_bundle full --langs min ace bug
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
import re
import sys
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / "autoresearch/exp/cache"
OUT = ROOT / "research/bundles"

LANGS = {
    "min": dict(name="Minangkabau (Baso Minang)", corpus="dataset/cpt/min_real_v6_train",
                eval="dataset/eval/min/ood_clean", idn="dict/idn_min.json"),
    "ace": dict(name="Aceh (Bahsa Acèh)", corpus="dataset/cpt/ace_real_v7_train",
                eval="dataset/eval/ace/ood_clean", idn="dict/idn_ace.json"),
    "bug": dict(name="Bugis (Basa Ugi)", corpus="dataset/cpt/bug_real_v6_train",
                eval="dataset/eval/bug/ood_clean", idn="dict/idn_bug.json"),
}
SECULAR = {"clf_none", "secular", "culture_mention"}
OLD_POOL = CACHE / "gap_exemplar_pool_ban_filtered.json"       # i 0 .. 625,431
EXT1_POOL = CACHE / "gap_exemplar_pool_ban_ext1_shuf.json"     # i 625,432 ..
EXT1_OFFSET = 625_432
POOL_END = 1_421_720                                           # exclusive
# ext2 (2026-11-10, 500M target): Cirebonese FineWeb ext1 exemplars that are NOT in either
# Balinese pool (normalized-text md5 of the first 300 chars, and not from a FineWeb doc_id
# the Balinese ext1 pool already used), cbn_ext1_shuf order kept, i POOL_END .. POOL2_END-1.
CBN_EXT1_POOL = CACHE / "gap_exemplar_pool_cbn_ext1_shuf.json"
EXT2_POOL = CACHE / "gap_exemplar_pool_exp_ext2.json"
REAL_K, MAX_HINTS = 2, 10
_TOKEN_RE = re.compile(r"[a-zA-Z]+")
_ODD = re.compile(r"[^\x00-\x7FÀ-ÿ]")


def _need(lang: str) -> dict:
    if lang not in LANGS:
        raise SystemExit(f"unknown expansion language {lang!r}; known: {sorted(LANGS)}")
    return LANGS[lang]


# ---------------------------------------------------------------- template
# Verbatim copy of e2_generate.build_system's generic branch and build_user's
# layout. `selftest` proves the copy is exact.
def build_system(name: str) -> str:
    return (
        f"Kamu adalah penulis bahasa {name} yang mahir dan asli. Tugasmu: menulis SATU "
        f"paragraf pendek (4-8 kalimat) HANYA dalam bahasa {name} tentang topik yang sama "
        "dengan teks Indonesia yang diberikan sebagai konteks. Jangan menerjemahkan "
        "kalimat demi kalimat; tulis konten baru dengan gaya alami dan bervariasi. "
        "Gunakan beberapa kosakata yang disediakan jika cocok, tapi jangan memaksakan "
        "semuanya. ATURAN KETAT: keluarkan HANYA teks dalam bahasa tersebut, tanpa "
        "penjelasan, tanpa judul, tanpa markdown, tanpa terjemahan ke bahasa Indonesia, "
        "tanpa daftar pilihan, tanpa proses berpikir/penalaran sebelum jawabannya."
    )


def render_real(passages: list[str], label: str) -> str:
    if not passages:
        return ""
    body = "\n\n".join(f"[{i+1}] {p}" for i, p in enumerate(passages))
    return (f"\nContoh tulisan asli dalam bahasa {label} "
            f"(perhatikan gayanya saja, JANGAN disalin atau dilanjutkan):\n{body}\n")


def build_user(name: str, exemplar: str, hints: list, real: list[str]) -> str:
    label = name.split(" ")[0]
    hint_str = "; ".join(f"{a} -> {b}" for a, b in hints) if hints else "(tidak ada)"
    return (
        "Teks Indonesia (untuk konteks topik saja, JANGAN diterjemahkan langsung):\n"
        f"{exemplar[:600]}\n\n"
        f"Kosakata bantu (Indonesia -> {label}): {hint_str}\n"
        f"{render_real(real, label)}\n"
        "Tulis paragrafnya sekarang:"
    )


# ---------------------------------------------------------------- hints
@lru_cache(maxsize=None)
def _idn(lang: str) -> dict:
    return json.loads((ROOT / _need(lang)["idn"]).read_text())


def hints_for(text: str, lang: str, max_hints: int = MAX_HINTS) -> list:
    mapping, seen, out = _idn(lang), set(), []
    for tok in (t.lower() for t in _TOKEN_RE.findall(text)):
        if len(tok) < 4 or tok in seen:
            continue
        seen.add(tok)
        for g in mapping.get(tok) or ():
            if isinstance(g, str) and g.strip() and g.lower() != tok and not _ODD.search(g):
                out.append((tok, g))
                break
        if len(out) >= max_hints:
            break
    return out


# ---------------------------------------------------------------- real anchors
def _ngrams(text: str, n: int = 10) -> set:
    w = text.lower().split()
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


@lru_cache(maxsize=None)
def real_pool(lang: str, cap: int = 20000) -> tuple[list[str], dict]:
    sys.path.insert(0, str(ROOT / "autoresearch/exp"))
    from datasets import load_from_disk
    from parallel_hints import _paragraphs, _is_prose, REAL_MIN, REAL_MAX
    from scaleres.dataprep.quality_utils import evaluate_text, LANG_CONFIGS
    from scaleres.dataprep import screen_neighbour as sn

    cfg_l = _need(lang)
    heur = LANG_CONFIGS["balinese"]          # heuristics only (lid=None): language-agnostic
    fit = sn.fit(lang)
    if fit is None:
        raise SystemExit(f"{lang}: screen_neighbour could not fit (no human parallel side)")
    tm, nm, thr = fit["tm"], fit["nm"], fit["thr"]
    ev = load_from_disk(str(ROOT / cfg_l["eval"]))
    eval_ng = set()
    for t in ev["text"]:
        eval_ng |= _ngrams(t)
    d = load_from_disk(str(ROOT / cfg_l["corpus"]))
    texts, rel = d["text"], d["religious_label"]
    order = list(range(len(d)))
    random.Random(f"anchors-{lang}").shuffle(order)
    stats = dict(docs_seen=0, religious=0, chunks=0, not_prose=0, heuristic=0,
                 no_markers=0, neighbour_like=0, eval_overlap=0, dup=0, kept=0)
    out, seen = [], set()
    for i in order:
        stats["docs_seen"] += 1
        if rel[i] not in SECULAR:
            stats["religious"] += 1
            continue
        for ch in _paragraphs((texts[i] or "").strip()):
            if not (REAL_MIN <= len(ch) <= REAL_MAX):
                continue
            stats["chunks"] += 1
            if not _is_prose(ch):
                stats["not_prose"] += 1; continue
            if not evaluate_text(ch, heur, lid=None).ok:
                stats["heuristic"] += 1; continue
            s = sn.score(ch, tm, nm)
            if s is None:
                stats["no_markers"] += 1; continue
            if s < thr:
                stats["neighbour_like"] += 1; continue
            if _ngrams(ch) & eval_ng:
                stats["eval_overlap"] += 1; continue
            k = ch[:120]
            if k in seen:
                stats["dup"] += 1; continue
            seen.add(k)
            out.append(ch)
        if len(out) >= cap:
            break
    stats.update(kept=len(out), neighbour_thr=thr, neighbour_detect=round(fit["detect"], 4))
    if len(out) < 500:
        raise SystemExit(f"{lang}: only {len(out)} real anchors survived -- check the gates")
    return out, stats


def real_ids(seed_key: str, lang: str, k: int = REAL_K) -> list[int]:
    pool, _ = real_pool(lang)
    rng = random.Random(seed_key)
    return [rng.randrange(len(pool)) for _ in range(k)]


def real_for(seed_key: str, lang: str, k: int = REAL_K) -> list[str]:
    pool, _ = real_pool(lang)
    return [pool[j] for j in real_ids(seed_key, lang, k)]


# ---------------------------------------------------------------- exemplars
@lru_cache(maxsize=1)
def _pools():
    old = json.loads(OLD_POOL.read_text())
    ext = json.loads(EXT1_POOL.read_text())
    assert len(old) == EXT1_OFFSET and EXT1_OFFSET + len(ext) == POOL_END, (len(old), len(ext))
    return old, ext


def _norm_key(text: str) -> str:
    import hashlib
    return hashlib.md5(re.sub(r"\s+", " ", text.strip().lower())[:300].encode()).hexdigest()


def build_ext2() -> None:
    if EXT2_POOL.exists():
        raise SystemExit(f"{EXT2_POOL} exists -- refusing to overwrite")
    old, ext = _pools()
    seen = {_norm_key(e["text"]) for e in old + ext}
    used_docs = {e["doc_id"] for e in ext if e.get("doc_id")}
    out = []
    for e in json.loads(CBN_EXT1_POOL.read_text()):
        k = _norm_key(e["text"])
        if k in seen or (e.get("doc_id") and e["doc_id"] in used_docs):
            continue
        seen.add(k)
        out.append(e)
    EXT2_POOL.write_text(json.dumps(out, ensure_ascii=False))
    print(f"wrote {EXT2_POOL.relative_to(ROOT)}  n={len(out):,}  i {POOL_END:,} .. {POOL_END + len(out) - 1:,}")


@lru_cache(maxsize=1)
def _ext2():
    return json.loads(EXT2_POOL.read_text())


def pool2_end() -> int:
    return POOL_END + len(_ext2())


def exemplar(i: int) -> dict:
    if i >= POOL_END:
        return _ext2()[i - POOL_END]
    old, ext = _pools()
    return old[i] if i < EXT1_OFFSET else ext[i - EXT1_OFFSET]


KINDS = {"full": lambda: range(POOL_END), "ext2": lambda: range(POOL_END, pool2_end())}


def pilot_indices(n: int) -> list[int]:
    """Deterministic, shared by every language: half from each pool so both
    exemplar sources are represented."""
    rng = random.Random("expansion-pilot-v1")
    a = rng.sample(range(0, EXT1_OFFSET), n // 2)
    b = rng.sample(range(EXT1_OFFSET, POOL_END), n - n // 2)
    return sorted(a + b)


# ---------------------------------------------------------------- commands
def write_bundle(lang: str, idx: list[int], name: str) -> Path:
    cfg = _need(lang)
    path = OUT / name
    if path.exists():
        raise SystemExit(f"{path} exists -- refusing to overwrite")
    _, stats = real_pool(lang)
    system = build_system(cfg["name"])
    n_hint = 0
    OUT.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write(json.dumps({
            "_meta": True, "lang": lang, "language_name": cfg["name"],
            "parallel_k": 0, "real_k": REAL_K, "max_hints": MAX_HINTS,
            "exemplar_pools": [str(OLD_POOL.relative_to(ROOT)), str(EXT1_POOL.relative_to(ROOT))]
                              + ([str(EXT2_POOL.relative_to(ROOT))] if idx and max(idx) >= POOL_END else []),
            "exemplar_note": "Balinese current-method pools, same i as ban corpora; latent is a "
                             "Balinese SAE latent kept for provenance only",
            "hint_rules": "skip identity glosses; skip glosses outside Latin/Latin-1",
            "real_source": cfg["corpus"], "real_gates": stats,
            "n": len(idx), "system": system,
            "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }, ensure_ascii=False) + "\n")
        for i in idx:
            ex = exemplar(i)
            h = hints_for(ex["text"], lang)
            n_hint += bool(h)
            user = build_user(cfg["name"], ex["text"], h, real_for(ex["text"][:80], lang))
            f.write(json.dumps({"i": i, "latent": ex.get("latent"), "user": user},
                               ensure_ascii=False) + "\n")
    print(f"wrote {path.relative_to(ROOT)}  n={len(idx):,}  prompts with >=1 hint: "
          f"{n_hint/len(idx):.1%}  anchors={stats['kept']:,}")
    print("  anchor gates:", json.dumps(stats))
    return path


def selftest() -> None:
    """Balinese rendered through this module must equal e2_generate byte-for-byte."""
    sys.path.insert(0, str(ROOT / "autoresearch/exp"))
    import e2_generate as e2
    name = e2.LANG_NAME["balinese"]
    assert build_system(name) == e2.build_system("balinese"), "system prompt drifted"
    e2._PARALLEL_K, e2._REAL_K = 0, 2
    from parallel_hints import real_hints
    from lexicon_utils import lexicon_hints
    for i in (0, 1, 2, 700_000):
        t = exemplar(i)["text"]
        hints = lexicon_hints(t, "balinese", max_hints=10)
        ref = e2.build_user("balinese", t, hints)
        mine = build_user(name, t, hints, real_hints(t[:80], "balinese", k=2))
        assert mine == ref, f"user prompt drifted at i={i}"
    # and against the shipped production bundle (ext1 prompts carry i >= 625,432)
    with gzip.open(OUT / "balinese_p0_r2_ext1.jsonl.gz", "rt", encoding="utf-8") as f:
        meta = json.loads(f.readline())
        for _ in range(3):
            row = json.loads(f.readline())
            t = exemplar(row["i"])["text"]
            mine = build_user(name, t, lexicon_hints(t, "balinese", max_hints=10),
                              real_hints(t[:80], "balinese", k=2))
            assert mine == row["user"], f"production prompt i={row['i']} not reproduced"
    assert meta["system"] == build_system(name)
    print("selftest OK: template + exemplar indexing reproduce Balinese production byte-for-byte")


# ---------------------------------------------------------------- compact transfer
# A full bundle is ~600 MB gz per language, mostly the two real anchors, which come
# from a 20k-passage pool. For a slow link, ship the pools once plus per-row
# (exemplar[:600], hints, anchor ids) and re-render remotely with build_user;
# `unpack` checks the md5 of every re-rendered bundle against the original.
def _bundle_md5(path: Path) -> tuple[str, str]:
    import hashlib
    h = hashlib.md5()
    with gzip.open(path, "rt", encoding="utf-8") as f:
        meta = f.readline()
        h.update(meta.encode())
        for line in f:
            h.update(line.encode())
    return meta, h.hexdigest()


def pack(langs: list[str], dst: Path, kind: str = "full") -> None:
    head = dict(metas={}, md5={}, pools={}, names={}, kind=kind)
    for lang in langs:
        meta, md5 = _bundle_md5(OUT / f"{lang}_p0_r2_{kind}.jsonl.gz")
        head["metas"][lang], head["md5"][lang] = meta, md5
        head["pools"][lang] = real_pool(lang)[0]
        head["names"][lang] = _need(lang)["name"]
    with open(dst, "w", encoding="utf-8") as f:
        f.write(json.dumps(head, ensure_ascii=False) + "\n")
        for i in KINDS[kind]():
            ex = exemplar(i)
            t = ex["text"]
            per = {l: [hints_for(t, l), real_ids(t[:80], l)] for l in langs}
            f.write(json.dumps([i, ex.get("latent"), t[:600], per], ensure_ascii=False) + "\n")
    print(f"packed {dst} for {langs}")


def unpack(src: Path, outdir: Path) -> None:
    import hashlib
    with open(src, encoding="utf-8") as f:
        head = json.loads(f.readline())
        langs = list(head["metas"])
        outs, hs = {}, {}
        for l in langs:
            outs[l] = gzip.open(outdir / f"{l}_p0_r2_{head.get('kind', 'full')}.jsonl.gz", "wt",
                                encoding="utf-8")
            hs[l] = hashlib.md5()
            outs[l].write(head["metas"][l]); hs[l].update(head["metas"][l].encode())
        for line in f:
            i, latent, ex600, per = json.loads(line)
            for l in langs:
                hints, ids = per[l]
                user = build_user(head["names"][l], ex600, [tuple(h) for h in hints],
                                  [head["pools"][l][j] for j in ids])
                row = json.dumps({"i": i, "latent": latent, "user": user}, ensure_ascii=False) + "\n"
                outs[l].write(row); hs[l].update(row.encode())
    bad = []
    for l in langs:
        outs[l].close()
        ok = hs[l].hexdigest() == head["md5"][l]
        print(f"{l}: md5 {'OK' if ok else 'MISMATCH'} {hs[l].hexdigest()}")
        bad += [] if ok else [l]
    if bad:
        raise SystemExit(f"re-rendered bundles differ from the originals: {bad}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    p = sub.add_parser("pilot")
    p.add_argument("--langs", nargs="+", default=list(LANGS))
    p.add_argument("--n", type=int, default=1000)
    f = sub.add_parser("full", help="production bundle: every exemplar, i 0 .. POOL_END-1, "
                                    "in index order (the order the Balinese corpora used)")
    f.add_argument("--langs", nargs="+", default=list(LANGS))
    sub.add_parser("build-ext2", help="write the ext2 exemplar pool (cbn FineWeb, not in ban pools)")
    e2 = sub.add_parser("ext2", help="production bundle over the ext2 pool, i POOL_END .. pool2_end-1")
    e2.add_argument("--langs", nargs="+", default=list(LANGS))
    pk = sub.add_parser("pack", help="compact transfer form of the full (or ext2) bundles")
    pk.add_argument("--langs", nargs="+", default=list(LANGS))
    pk.add_argument("--kind", choices=sorted(KINDS), default="full")
    pk.add_argument("--out", required=True)
    up = sub.add_parser("unpack", help="re-render full bundles from a pack, md5-checked")
    up.add_argument("--src", required=True)
    up.add_argument("--outdir", required=True)
    a = ap.parse_args()
    if a.cmd == "pack":
        pack(a.langs, Path(a.out), a.kind); return
    if a.cmd == "build-ext2":
        build_ext2(); return
    if a.cmd == "ext2":
        for lang in a.langs:
            write_bundle(lang, list(KINDS["ext2"]()), f"{lang}_p0_r2_ext2.jsonl.gz")
        return
    if a.cmd == "unpack":
        unpack(Path(a.src), Path(a.outdir)); return
    if a.cmd == "selftest":
        selftest()
        return
    if a.cmd == "full":
        for lang in a.langs:
            write_bundle(lang, list(range(POOL_END)), f"{lang}_p0_r2_full.jsonl.gz")
        return
    idx = pilot_indices(a.n)
    for lang in a.langs:
        write_bundle(lang, idx, f"{lang}_pilot_p0_r2_n{a.n}.jsonl.gz")


if __name__ == "__main__":
    main()
