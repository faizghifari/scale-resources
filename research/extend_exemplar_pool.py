"""Extend the gap-guided exemplar pool with NEW Indonesian text, by the SAME method.

The Cirebonese pool (gap_exemplar_pool_cbn_filtered.json, 840,254 exemplars) is fully
consumed by generation, and its source (id_hq_data_dedup_filtered, ~70% Indonesian
Wikipedia) is exhausted: id_hq_data_dedup holds only 46,632 docs beyond it. This adds
exemplars from FineWeb-2 ind_Latn while reproducing priority13d/13f exactly:

  chunk     common.paragraph_chunks (min 40 / max 1000 chars), exemplar = chunk[:300].
            ONE ADAPTATION: FineWeb-2 separates paragraphs with a SINGLE newline
            (mean 27.7 single and 0.05 double newlines per doc, 5.0k chars), while the
            Wikipedia source used blank lines. Unchanged, paragraph_chunks turns a web
            page into one chunk = its first 1,000 chars. Single newlines are therefore
            promoted to paragraph breaks before chunking, so the chunk is a paragraph
            in both sources (old chunk mean 345 chars). Pages are capped at
            MAX_CHUNKS_PER_DOC=5 random paragraphs (old source: 4.6 chunks/doc).
  embed     sentence-transformers/LaBSE, normalize=False (priority13 embed), run in
            fp16: validated on 8,000 stored neighbour chunks at embedding cosine
            0.999999, gap-latent firing Jaccard 0.998, activation r 0.9996 (the
            TopK rank-32 boundary jitter fullscale_verifier documents), 2.8x faster
  debias    project_out(emb, basis_shared)   (fullscale_verifier: neighbour text)
  encode    sae_state_full.pt TopK SAE
  collect   every chunk with activation > 0 on a gap latent, top-by-activation up to a
            per-latent ceiling. priority13d used 15,000 per 2,784,231 chunks; the
            ceiling here is scaled to the new chunk count so the selection DENSITY
            (not the absolute number) matches.
  pool      priority13d.build_pool order: latents in gap order (recovered as first
            appearance in the old full pool), exact-text dedup seeded with the old
            pool's texts so nothing already used can re-enter
  filter    priority13f.filter_pool run on OLD FULL + NEW RAW together, old first, so
            near-duplicates of used exemplars are removed by the same fingerprint and
            the latent-level checks see the enlarged pool; only NEW survivors are kept
  webspam   NEW STAGE, web source only (Wikipedia had none of this). On ext1 before this
            stage: gambling 6.8% of new exemplars (old pool 0.13%), adult 0.47% (0.16%),
            contact/SEO 0.34% (~0%). Drops keyword matches, every exemplar from a domain
            whose exemplars are >=30% spam (catches a casino site's keyword-free pages),
            and exemplars whose latent the ORIGINAL filter had rejected, so the combined
            filter's latent-level decisions cannot re-admit a latent through dilution.

Stages cache to OUT_DIR and resume. Usage:
  python research/extend_exemplar_pool.py chunk  --target-chunks 4500000
  python research/extend_exemplar_pool.py score
  python research/extend_exemplar_pool.py pool
"""
import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path("/home/haznitrama/scale-resources")
sys.path.insert(0, str(ROOT / "autoresearch/exp"))
sys.path.insert(0, str(ROOT / "autoresearch/experiments"))
CACHE = ROOT / "autoresearch/exp/cache"
SHARD = ROOT / "dataset/raw/ind/fineweb2_ind_Latn/data/ind_Latn/train/000_00003.parquet"
SOURCE_TAG = "fineweb2_ind_Latn/000_00003"
# --lang / --out-dir make this reusable: ban reuses the identical pipeline (the
# exemplars are Indonesian chunks either way; only the gap-latent index differs --
# 151 latents for ban, 182 for cbn -- and fullscale_verifier.load_gap_index picks
# the right one per language).
LANG = "cbn"
OUT_DIR = CACHE / "pool_ext1"
OLD_CHUNKS = 2_784_231
OLD_CEILING = 15_000
MIN_LANG_SCORE = 0.90
BLOCK = 100_000
# Web pages split into 21.6 paragraphs on average vs 4.6 chunks/doc in the Wikipedia
# source (2,784,231 / 605,224). Uncapped, 4.5M chunks would come from ~210K pages and
# narrow topic breadth; 5 randomly chosen paragraphs per page keeps density comparable.
MAX_CHUNKS_PER_DOC = 5


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def stage_chunk(target_chunks):
    import pyarrow.parquet as pq
    from common import paragraph_chunks
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "chunks.jsonl"
    if (OUT_DIR / "chunks.done").exists():
        log("chunks already built")
        return
    old = json.loads((CACHE / f"gap_exemplar_pool_{LANG}_full.json").read_text())
    seen = {hashlib.md5(e["text"].encode()).digest()[:8] for e in old}
    del old
    f = pq.ParquetFile(SHARD)
    rng = random.Random(7)
    groups = list(range(f.num_row_groups))
    random.Random(42).shuffle(groups)   # spread across the shard, not its head (F57)
    n_docs = n_kept_docs = n_chunks = n_dup = 0
    with open(out, "w", encoding="utf-8") as fh:
        for g in groups:
            t = f.read_row_group(g, columns=["text", "id", "dump", "url", "language_score"]).to_pylist()
            for r in t:
                n_docs += 1
                if (r["language_score"] or 0) < MIN_LANG_SCORE:
                    continue
                n_kept_docs += 1
                chs = paragraph_chunks(r["text"].replace("\n", "\n\n"))
                if len(chs) > MAX_CHUNKS_PER_DOC:
                    keep = sorted(rng.sample(range(len(chs)), MAX_CHUNKS_PER_DOC))
                    chs = [chs[k] for k in keep]
                for ch in chs:
                    key = hashlib.md5(ch[:300].encode()).digest()[:8]
                    if key in seen:
                        n_dup += 1
                        continue
                    seen.add(key)
                    fh.write(json.dumps({"text": ch, "doc_id": r["id"], "dump": r["dump"],
                                         "url": r["url"]}, ensure_ascii=False) + "\n")
                    n_chunks += 1
            if n_chunks >= target_chunks:
                break
            if g % 50 == 0:
                log(f"docs {n_docs:,} kept {n_kept_docs:,} chunks {n_chunks:,} dup {n_dup:,}")
    meta = {"source": SOURCE_TAG, "docs_read": n_docs, "docs_kept_lang_score": n_kept_docs,
            "min_language_score": MIN_LANG_SCORE, "max_chunks_per_doc": MAX_CHUNKS_PER_DOC,
            "newline_as_paragraph": True, "chunks": n_chunks, "dup_chunks_dropped": n_dup}
    (OUT_DIR / "chunks_meta.json").write_text(json.dumps(meta, indent=2))
    (OUT_DIR / "chunks.done").write_text("ok")
    log(f"chunk stage done: {meta}")


def stage_score(device="cuda", batch_size=512):
    """Embed -> debias -> SAE, in resumable blocks. Stores only the gap-latent columns."""
    import torch
    from sentence_transformers import SentenceTransformer
    from e1_sae_gap_discovery import TopKSAE, EXPANSION, TOP_K
    from fullscale_verifier import get_basis, load_gap_index, project_out
    gap_idx = load_gap_index(LANG)
    np.save(OUT_DIR / "gap_idx.npy", gap_idx)
    basis, _ = get_basis("shared")
    model = SentenceTransformer("sentence-transformers/LaBSE", device=device).half()
    sae = TopKSAE(768, 768 * EXPANSION, TOP_K).to(device)
    sae.load_state_dict(torch.load(CACHE / "sae_state_full.pt", map_location=device))
    sae.eval()
    texts = [json.loads(l)["text"] for l in open(OUT_DIR / "chunks.jsonl", encoding="utf-8")]
    n = len(texts)
    log(f"scoring {n:,} chunks against {len(gap_idx)} {LANG} gap latents")
    t0 = time.time()
    for b, s in enumerate(range(0, n, BLOCK)):
        p = OUT_DIR / f"acts_{b:04d}.npy"
        if p.exists():
            continue
        emb = model.encode(texts[s:s + BLOCK], batch_size=batch_size, show_progress_bar=False,
                           convert_to_numpy=True).astype(np.float32)
        emb = project_out(emb, basis)
        cols = []
        with torch.no_grad():
            for i in range(0, emb.shape[0], 8192):
                a = sae.encode(torch.from_numpy(emb[i:i + 8192]).to(device))
                cols.append(a[:, torch.from_numpy(gap_idx).to(device)].cpu().numpy())
        np.save(p, np.concatenate(cols).astype(np.float32))
        done = min(s + BLOCK, n)
        rate = done / (time.time() - t0)
        log(f"block {b}: {done:,}/{n:,}  {rate:.0f} chunks/s  eta {(n-done)/max(rate,1)/60:.0f} min")
    (OUT_DIR / "score.done").write_text("ok")


SPAM = {
    "gambling": r"\b(judi|togel|slot\s*(online|gacor)?|kasino|casino|poker|dominoqq|domino\s*qq|bandarq|"
                r"bandar\s*(togel|judi|bola|q)|taruhan|betting|bettor|sbobet|sabung|toto\s*gelap|"
                r"agen\s*(judi|bola|sbobet|slot))\b",
    "adult": r"\b(bokep|porno?|seks|sex|ngentot|memek|kontol|telanjang|mesum|obat\s*kuat|"
             r"pembesar\s*penis|viagra|jablay)\b",
    "seo_contact": r"(hubungi\s*(kami|wa|whatsapp)|wa\s*:?\s*0?8\d{8,}|whatsapp\s*:?\s*\+?\d|pin\s*bb|"
                   r"klik\s*di\s*sini|daftar\s*sekarang|harga\s*murah|jual\s*murah)",
}
SPAM_DOMAIN_FRAC = 0.30


def stage_webspam():
    import re
    from collections import Counter, defaultdict
    pats = {k: re.compile(v) for k, v in SPAM.items()}
    src = CACHE / f"gap_exemplar_pool_{LANG}_ext1_filtered.json"
    new = json.loads(src.read_text())
    old_lat = {e["latent"] for e in json.loads((CACHE / f"gap_exemplar_pool_{LANG}_filtered.json").read_text())}
    flags = []
    for e in new:
        t = e["text"].lower()
        flags.append([k for k, p in pats.items() if p.search(t)])
    dom_n, dom_spam = Counter(), Counter()
    for e, f in zip(new, flags):
        d = e["url"].split("/")[2] if "//" in e["url"] else e["url"]
        dom_n[d] += 1
        dom_spam[d] += bool(f)
    bad_dom = {d for d in dom_n if dom_n[d] >= 5 and dom_spam[d] / dom_n[d] >= SPAM_DOMAIN_FRAC}
    reasons, kept = Counter(), []
    for e, f in zip(new, flags):
        d = e["url"].split("/")[2] if "//" in e["url"] else e["url"]
        if e["latent"] not in old_lat:
            reasons["latent_rejected_by_original_filter"] += 1
        elif f:
            reasons["keyword_" + f[0]] += 1
        elif d in bad_dom:
            reasons["spam_domain"] += 1
        else:
            kept.append(e)
    out = CACHE / f"gap_exemplar_pool_{LANG}_ext1_clean.json"
    out.write_text(json.dumps(kept, ensure_ascii=False))
    lat = Counter(e["latent"] for e in kept)
    rep = {"in": len(new), "kept": len(kept), "removed": dict(reasons), "spam_domains": len(bad_dom),
           "top10_latent_share": round(sum(c for _, c in lat.most_common(10)) / len(kept), 4),
           "n_latents": len(lat), "output": str(out)}
    (OUT_DIR / "webspam_summary.json").write_text(json.dumps(rep, indent=2))
    log(f"webspam: {rep}")


def stage_pool():
    from priority13f_filter_exemplar_pool_v2 import filter_pool
    gap_idx = np.load(OUT_DIR / "gap_idx.npy")
    chunks = [json.loads(l) for l in open(OUT_DIR / "chunks.jsonl", encoding="utf-8")]
    n = len(chunks)
    blocks = sorted(OUT_DIR.glob("acts_*.npy"))
    acts = np.concatenate([np.load(p) for p in blocks])
    assert acts.shape[0] == n, (acts.shape, n)
    ceiling = int(math.ceil(OLD_CEILING * n / OLD_CHUNKS))
    log(f"{n:,} chunks, per-latent ceiling {ceiling:,} (density-matched to {OLD_CEILING}/{OLD_CHUNKS:,})")

    old_full = json.loads((CACHE / f"gap_exemplar_pool_{LANG}_full.json").read_text())
    order, seen_lat = [], set()
    for e in old_full:
        if e["latent"] not in seen_lat:
            seen_lat.add(e["latent"])
            order.append(int(e["latent"]))
    order += [int(x) for x in gap_idx if int(x) not in seen_lat]
    col = {int(li): c for c, li in enumerate(gap_idx)}

    seen_texts = {e["text"] for e in old_full}
    new_raw, per_latent_hits, capped = [], {}, 0
    for li in order:
        a = acts[:, col[li]]
        nz = np.nonzero(a > 0)[0]
        per_latent_hits[li] = int(len(nz))
        if len(nz) > ceiling:
            capped += 1
        top = nz[np.argsort(-a[nz])][:ceiling]
        for r in top:
            text = chunks[r]["text"][:300]
            if text in seen_texts:
                continue
            seen_texts.add(text)
            new_raw.append({"text": text, "latent": li, "activation": float(a[r]),
                            "source": SOURCE_TAG, "doc_id": chunks[r]["doc_id"],
                            "dump": chunks[r]["dump"], "url": chunks[r]["url"]})
    log(f"new raw pool {len(new_raw):,} ({capped} latents hit the ceiling)")

    combined = old_full + new_raw           # old FIRST: near-dups of used exemplars go
    final, report = filter_pool(LANG, combined)
    new_final = [e for e in final if e.get("source") == SOURCE_TAG]
    old_kept = len(final) - len(new_final)
    out = CACHE / f"gap_exemplar_pool_{LANG}_ext1_filtered.json"
    out.write_text(json.dumps(new_final, ensure_ascii=False))
    summary = {"n_chunks": n, "ceiling": ceiling, "latents_capped": capped,
               "new_raw": len(new_raw), "new_final": len(new_final),
               "old_full_in": len(old_full), "old_kept_in_combined_filter": old_kept,
               "old_filtered_on_disk": 840254, "filter_report": {k: v for k, v in report.items()
                                                                  if k not in ("skeleton_hits_detail",)},
               "per_latent_hits": per_latent_hits, "output": str(out)}
    (OUT_DIR / "pool_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    log(f"wrote {out} ({len(new_final):,} new exemplars); old entries kept by the combined "
        f"filter: {old_kept:,} (on-disk old filtered: 840,254)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["chunk", "score", "pool", "webspam"])
    ap.add_argument("--lang", choices=["cbn", "ban"], default="cbn")
    ap.add_argument("--target-chunks", type=int, default=4_500_000)
    ap.add_argument("--out-dir")
    a = ap.parse_args()
    global OUT_DIR, LANG
    LANG = a.lang
    OUT_DIR = Path(a.out_dir) if a.out_dir else CACHE / f"pool_ext1_{LANG}"
    if a.stage == "chunk":
        stage_chunk(a.target_chunks)
    elif a.stage == "score":
        stage_score()
    elif a.stage == "pool":
        stage_pool()
    else:
        stage_webspam()


if __name__ == "__main__":
    main()
