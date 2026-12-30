"""Priority 13 (this run's addition, follow-up to the user's 1M-token scale-up
seed-sweep result): the just-completed 5-seed CPT comparison found Arm B (random
exemplar, 40,000-chunk pool) decisively beats Arm A (gap-guided, 661-exemplar pool)
on both PPL and MMLU. Root-cause analysis (this conversation) traced this to Arm A's
exemplar pool being capped not by the number of gap latents found, but by
exp/e1_embed_cache.py using only a small subsample of the available data to build the
Indonesian "neighbor" pool that gap discovery AND exemplar sourcing both draw from:

  CAP_NEIGHBOR_DOCS=15000 of 605,224 available (2.5%), CAP_NEIGHBOR_CHUNKS=40000 of
  2,784,231 possible paragraph chunks (1.4%). CAP_BAN_DOCS=15000 of 262,601 available
  (5.7%), vs 265,215 possible Balinese chunks. Cirebonese (14,803 chunks) was already
  used in full.

At 8,332 Arm-A generations from a 661-exemplar pool, each exemplar was reused ~12.6x
on average (vs Arm B's ~0.24x) -- very plausibly the dominant cause of Arm A's
diversity/downstream-quality deficit, independent of whether gap-guided targeting is
conceptually sound.

This script re-runs E1-style gap discovery (SAE + coverage-gap analysis, same
hyperparams as exp/e1_sae_gap_discovery.py: dict_size=6144, k=32, 30 epochs) on the
FULL available corpora (no doc/chunk caps) to see how many gap latents -- and how much
bigger an exemplar pool -- this actually supports, before deciding whether further
scale-up (e.g. sourcing more Indonesian web text) is worth pursuing. Uses
corpus-centroid debiasing (validated in priority8/9 to generalize far better than the
original parallel-PCA basis to non-parallel bulk data -- exactly the regime this full-
corpus embedding operates in), NOT the original parallel-PCA basis.

Heavy step is LaBSE-embedding ~3.06M total chunks (benchmarked ~389 chunks/sec on this
GPU at batch_size=128 -> ~2.2h; a batch-size sweep informed the final choice, see
priority13_bs_benchmark note in the log). Everything downstream (SAE training, gap
analysis) is fast by comparison.

Writes:
  exp/cache/emb_neighbor_ind_full.npy, emb_target_ban_full.npy, emb_target_cbn_full.npy
  exp/cache/chunks_neighbor_ind_full.json, chunks_target_ban_full.json,
    chunks_target_cbn_full.json (raw text, pre-debiasing; embeddings are debiased)
  exp/cache/sae_state_full.pt
  exp/cache/gap_latents_{ban,cbn}_full.json (top-15 by neighbor mass, for inspection)
  exp/cache/gap_exemplar_pool_{ban,cbn}_full.json (large deduped pool, ALL gap latents
    not just top-15, scaled N_EXEMPLARS_PER_LATENT/MAX_POOL_SIZE -- this is the number
    that answers "how much bigger can Arm A's exemplar pool get")
  experiments/results/priority13_full_scale_gap_discovery.json

Usage (long-running, run detached):
  nohup .venv/bin/python autoresearch/experiments/priority13_full_scale_gap_discovery.py \
    > autoresearch/experiments/priority13_full_scale_gap_discovery.log 2>&1 & disown
"""
import json
import sys
import time
from datetime import datetime, timezone

import numpy as np
import torch

sys.path.insert(0, "/home/haznitrama/scale-resources/autoresearch/exp")
from common import CACHE_DIR, REPO_ROOT, paragraph_chunks
from e1_sae_gap_discovery import (
    TopKSAE, train_sae, get_activations, coverage_gap_analysis, top_exemplars_for_latent,
    DEVICE, SEED, GAP_THRESHOLD_R, P_THRESHOLD, MAX_GAP_LATENTS_TO_LABEL, N_EXEMPLARS_PER_GAP,
)

RESULTS_OUT = REPO_ROOT / "autoresearch" / "experiments" / "results"
RESULTS_OUT.mkdir(parents=True, exist_ok=True)

DATASET_PATHS = {
    "neighbor_ind": "dataset/id_hq/id_hq_data_dedup_filtered",
    "target_ban": "dataset/bali_hq/all_bali_hq_dedup",
    "target_cbn": "dataset/cbn_hq/all_cbn_hq_dedup",
}
EMBED_BATCH_SIZE = 256  # informed by this run's throughput benchmark

# large-pool exemplar dump config -- proportionally scaled vs e1_dump_gap_exemplar_pool.py's
# N_EXEMPLARS_PER_LATENT=10/MAX_POOL_SIZE=3000 (which was sized for a 40,000-chunk neighbor
# pool); no fixed pool cap here since the whole point is to see the real ceiling, but exemplars
# per latent stays modest to preserve intra-latent diversity too.
N_EXEMPLARS_PER_LATENT_FULL = 30
MAX_POOL_SIZE_FULL = 10 ** 9  # effectively uncapped; report the real number

_model = None


def get_labse():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer("sentence-transformers/LaBSE", device=DEVICE)
    return _model


def embed(texts, bs=EMBED_BATCH_SIZE):
    model = get_labse()
    out = []
    n = len(texts)
    t0 = time.time()
    for i in range(0, n, 20000):
        batch = texts[i:i + 20000]
        out.append(model.encode(batch, batch_size=bs, show_progress_bar=False, convert_to_numpy=True))
        done = min(i + 20000, n)
        print(f"  embedded {done}/{n} ({time.time()-t0:.0f}s, {done/(time.time()-t0):.1f} chunks/sec)", flush=True)
    return np.concatenate(out, axis=0).astype(np.float32)


def build_chunks(dataset_path, text_col="text"):
    from datasets import load_from_disk
    ds = load_from_disk(str(REPO_ROOT / dataset_path))
    chunks = []
    for i in range(len(ds)):
        chunks.extend(paragraph_chunks(ds[i][text_col]))
    return chunks


def centroid_basis(e_target, e_neighbor):
    d = e_target.mean(axis=0) - e_neighbor.mean(axis=0)
    d = d / (np.linalg.norm(d) + 1e-9)
    return d.reshape(1, -1).astype(np.float32)


def project_out(emb, basis):
    coeffs = emb @ basis.T
    return emb - coeffs @ basis


def exemplar_text_set(gap_exemplars_dict):
    texts = set()
    for latent_info in gap_exemplars_dict.values():
        for ex in latent_info["exemplars"]:
            texts.add(ex["text"])
    return texts


def jaccard(a, b):
    if not a and not b:
        return None
    return len(a & b) / len(a | b)


def main():
    t0 = time.time()

    print("=== building full chunk pools (no doc/chunk caps) ===", flush=True)
    chunks_neighbor = build_chunks(DATASET_PATHS["neighbor_ind"])
    chunks_ban = build_chunks(DATASET_PATHS["target_ban"])
    chunks_cbn = build_chunks(DATASET_PATHS["target_cbn"])
    print(f"neighbor={len(chunks_neighbor)} ban={len(chunks_ban)} cbn={len(chunks_cbn)} chunks "
          f"({time.time()-t0:.0f}s)", flush=True)
    (CACHE_DIR / "chunks_neighbor_ind_full.json").write_text(json.dumps(chunks_neighbor))
    (CACHE_DIR / "chunks_target_ban_full.json").write_text(json.dumps(chunks_ban))
    (CACHE_DIR / "chunks_target_cbn_full.json").write_text(json.dumps(chunks_cbn))

    print("=== embedding (LaBSE, raw, no debiasing yet) ===", flush=True)
    t1 = time.time()
    print(f"neighbor ({len(chunks_neighbor)} chunks)...", flush=True)
    e_neighbor_raw = embed(chunks_neighbor)
    print(f"ban ({len(chunks_ban)} chunks)...", flush=True)
    e_ban_raw = embed(chunks_ban)
    print(f"cbn ({len(chunks_cbn)} chunks)...", flush=True)
    e_cbn_raw = embed(chunks_cbn)
    print(f"embedding done in {time.time()-t1:.0f}s", flush=True)

    print("=== corpus-centroid debiasing (priority8/9 method, validated for non-parallel data) ===", flush=True)
    basis_ban = centroid_basis(e_ban_raw, e_neighbor_raw)
    basis_cbn = centroid_basis(e_cbn_raw, e_neighbor_raw)
    basis_shared = (basis_ban + basis_cbn) / 2.0
    basis_shared = basis_shared / (np.linalg.norm(basis_shared) + 1e-9)

    e_neighbor_d = project_out(e_neighbor_raw, basis_shared).astype(np.float32)
    e_ban_d = project_out(e_ban_raw, basis_ban).astype(np.float32)
    e_cbn_d = project_out(e_cbn_raw, basis_cbn).astype(np.float32)

    np.save(CACHE_DIR / "emb_neighbor_ind_full.npy", e_neighbor_d)
    np.save(CACHE_DIR / "emb_target_ban_full.npy", e_ban_d)
    np.save(CACHE_DIR / "emb_target_cbn_full.npy", e_cbn_d)

    print("=== training fresh SAE on full-scale pooled embeddings (same hyperparams as e1) ===", flush=True)
    X = np.concatenate([e_neighbor_d, e_ban_d, e_cbn_d], axis=0).astype(np.float32)
    print(f"X={X.shape}, dict_size={X.shape[1]*8}, k=32, 30 epochs", flush=True)
    t2 = time.time()
    sae, losses = train_sae(X)
    print(f"SAE trained in {time.time()-t2:.0f}s, final recon MSE={losses[-1]:.5f} (first={losses[0]:.5f})", flush=True)
    torch.save(sae.state_dict(), CACHE_DIR / "sae_state_full.pt")

    acts_neighbor = get_activations(sae, e_neighbor_d)
    acts_ban = get_activations(sae, e_ban_d)
    acts_cbn = get_activations(sae, e_cbn_d)
    dict_size = sae.d_hidden
    all_acts = np.concatenate([acts_neighbor, acts_ban, acts_cbn], axis=0)
    fires = (all_acts > 0).any(axis=0)
    dead_latent_rate = float(1.0 - fires.mean())
    print(f"dead_latent_rate={dead_latent_rate:.4f}", flush=True)

    print("=== gap analysis ===", flush=True)
    results = {}
    gap_exemplars_top15 = {}
    gap_idx_full = {}
    for lang, acts_target, chunks_target in [("ban", acts_ban, chunks_ban), ("cbn", acts_cbn, chunks_cbn)]:
        r_f, p_values, matched_n = coverage_gap_analysis(acts_target, acts_neighbor, seed=SEED)
        gap_mask = (r_f < GAP_THRESHOLD_R) & (p_values < P_THRESHOLD) & fires
        gap_idx = np.where(gap_mask)[0]
        neighbor_mass_all = acts_neighbor.sum(axis=0)
        gap_idx_sorted = gap_idx[np.argsort(-neighbor_mass_all[gap_idx])]
        gap_idx_full[lang] = gap_idx_sorted

        top_gap_idx = gap_idx_sorted[:MAX_GAP_LATENTS_TO_LABEL]
        exemplars = {}
        for li in top_gap_idx:
            exemplars[int(li)] = {
                "r_f": float(r_f[li]), "p_value": float(p_values[li]),
                "exemplars": top_exemplars_for_latent(acts_neighbor, chunks_neighbor, int(li), n=N_EXEMPLARS_PER_GAP),
            }
        gap_exemplars_top15[lang] = exemplars

        results[lang] = {
            "n_gap_latents": int(len(gap_idx)),
            "matched_n": int(matched_n),
            "mean_r_f_gap": float(r_f[gap_idx].mean()) if len(gap_idx) else None,
        }
        print(f"[{lang}] n_gap_latents (full-scale, corpus-centroid) = {len(gap_idx)} / {dict_size}", flush=True)

    print("=== building large exemplar pool (all gap latents, not just top-15) ===", flush=True)
    pool_sizes = {}
    for lang, chunks_target in [("ban", chunks_ban), ("cbn", chunks_cbn)]:
        seen_texts = set()
        pool = []
        for li in gap_idx_full[lang]:
            col = acts_neighbor[:, li]
            top_idx = np.argsort(-col)[:N_EXEMPLARS_PER_LATENT_FULL]
            for i in top_idx:
                if col[i] <= 0:
                    continue
                text = chunks_neighbor[i]
                if text in seen_texts:
                    continue
                seen_texts.add(text)
                pool.append({"text": text, "latent": int(li), "activation": float(col[i])})
                if len(pool) >= MAX_POOL_SIZE_FULL:
                    break
            if len(pool) >= MAX_POOL_SIZE_FULL:
                break
        pool_sizes[lang] = len(pool)
        print(f"[{lang}] full-scale exemplar pool (deduped) = {len(pool)}", flush=True)
        (CACHE_DIR / f"gap_exemplar_pool_{lang}_full.json").write_text(json.dumps(pool, indent=2, ensure_ascii=False))

    print("=== comparing vs prior gap-latent sets (text-overlap Jaccard, index identity not comparable) ===", flush=True)
    comparison = {}
    for lang in ("ban", "cbn"):
        new_set = exemplar_text_set(gap_exemplars_top15[lang])
        entry = {"n_gap_latents_full_scale": results[lang]["n_gap_latents"],
                 "exemplar_pool_size_full_scale": pool_sizes[lang]}
        orig_path = CACHE_DIR / f"gap_latents_{lang}.json"
        if orig_path.exists():
            orig_set = exemplar_text_set(json.loads(orig_path.read_text()))
            entry["jaccard_vs_original_parallel_pca_smallscale"] = round(jaccard(orig_set, new_set), 4)
        cc_path = CACHE_DIR / f"gap_latents_{lang}_corpus_centroid.json"
        if cc_path.exists():
            cc_set = exemplar_text_set(json.loads(cc_path.read_text()))
            entry["jaccard_vs_corpus_centroid_smallscale"] = round(jaccard(cc_set, new_set), 4)
        comparison[lang] = entry

    try:
        e1_orig = json.loads((REPO_ROOT / "autoresearch" / "ralph" / "results" / "e1_sae_gap_discovery.json").read_text())
        comparison["ban"]["n_gap_latents_original_smallscale_parallel_pca"] = e1_orig["e1"]["n_gap_latents_ban"]
        comparison["cbn"]["n_gap_latents_original_smallscale_parallel_pca"] = e1_orig["e1"]["n_gap_latents_cbn"]
    except Exception as e:
        print(f"could not load original e1 counts: {e}", flush=True)
    try:
        p9 = json.loads((RESULTS_OUT / "priority9_gap_rediscovery_corpus_centroid.json").read_text())
        comparison["ban"]["n_gap_latents_smallscale_corpus_centroid"] = p9["per_lang"]["ban"]["n_gap_latents_new_corpus_centroid"]
        comparison["cbn"]["n_gap_latents_smallscale_corpus_centroid"] = p9["per_lang"]["cbn"]["n_gap_latents_new_corpus_centroid"]
        comparison["ban"]["exemplar_pool_size_smallscale"] = 661
        comparison["cbn"]["exemplar_pool_size_smallscale"] = 1303
    except Exception as e:
        print(f"could not load priority9 counts: {e}", flush=True)

    out = {
        "exp": "priority13_full_scale_gap_discovery",
        "created": datetime.now(timezone.utc).isoformat(),
        "config": {
            "debiasing_method": "corpus_centroid_mean_difference (priority8/9 method)",
            "sae_dict_size": dict_size, "input_dim": int(X.shape[1]),
            "n_neighbor_chunks": int(e_neighbor_d.shape[0]), "n_ban_chunks": int(e_ban_d.shape[0]),
            "n_cbn_chunks": int(e_cbn_d.shape[0]), "dead_latent_rate": round(dead_latent_rate, 4),
            "final_recon_mse": losses[-1], "initial_recon_mse": losses[0],
            "n_neighbor_docs_available": 605224, "n_ban_docs_available": 262601, "n_cbn_docs_available": 2117,
            "caps_used": "NONE (full corpora, vs original CAP_NEIGHBOR_DOCS=15000/CAP_NEIGHBOR_CHUNKS=40000/CAP_BAN_DOCS=15000/CAP_BAN_CHUNKS=40000)",
        },
        "per_lang": results,
        "exemplar_pool_sizes": pool_sizes,
        "comparison_vs_prior_runs": comparison,
        "total_wall_clock_s": round(time.time() - t0, 0),
        "notes": (
            f"Full-corpus rerun of gap discovery (no CAP_*_DOCS/CAP_*_CHUNKS subsampling), "
            f"using corpus-centroid debiasing throughout (not the original parallel-PCA "
            f"basis). Neighbor pool grew from 40,000 to {e_neighbor_d.shape[0]:,} chunks "
            f"(605,224 docs, ~2.78M possible chunks -- all used), Balinese target from "
            f"~15,000-doc-capped to {e_ban_d.shape[0]:,} chunks (all 262,601 docs). "
            f"Cirebonese was already using its full 2,117-doc corpus. Gap-latent counts "
            f"and, more importantly, the resulting exemplar-pool sizes "
            f"(ban={pool_sizes.get('ban')}, cbn={pool_sizes.get('cbn')}) directly answer "
            f"whether Arm A's exemplar-reuse problem (~12.6x reuse at the just-completed "
            f"1M-token/arm scale-up, vs Arm B's ~0.24x) is fixable with EXISTING data "
            f"alone, or whether genuinely more Indonesian source text (beyond this "
            f"605,224-doc corpus) would be needed for a much larger future generation run."
        ),
    }
    RESULTS_OUT_PATH = RESULTS_OUT / "priority13_full_scale_gap_discovery.json"
    RESULTS_OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"wrote {RESULTS_OUT_PATH}. total time {time.time()-t0:.0f}s", flush=True)
    print(json.dumps(comparison, indent=2), flush=True)


if __name__ == "__main__":
    main()
