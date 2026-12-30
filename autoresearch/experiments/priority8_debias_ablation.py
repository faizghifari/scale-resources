"""Priority 8 (this run's addition): debiasing-method ablation, directly testing the
user's concern that the current parallel-diff-PCA debiasing (exp/e1_embed_cache.py)
pulls PARALLEL pair centroids closer (the only thing it's ever validated against) but
may not do anything meaningful to the genuinely non-parallel/unknown region it's
uniformly applied to for gap discovery.

Three conditions, same frozen LaBSE encoder, no SAE retraining (SAE retrain-per-
condition, E16-style, is flagged as a natural follow-up in the results notes if this
diagnostic shows a real difference -- deliberately NOT done here to avoid GPU
contention with the concurrent 1M-token generation job and to get a fast answer
first, cheap-diagnostic-before-expensive-validation per this project's own established
practice, e.g. E14's n-gram-LM fallback before a full KenLM build):

  (a) no_debias    -- identity projection (0 removed dims)
  (b) parallel_pca -- EXISTING method: top-8 PCA components of (ind-ban)/(ind-cbn)
                       first-paragraph diffs on parallel pairs (exp/cache/debias_projection.npy)
  (c) corpus_centroid -- NEW: single direction = normalized(mean(target HQ chunks) -
                       mean(neighbor HQ chunks)), fit on a TRAIN split of the SAME
                       non-parallel HQ chunk pools used for SAE gap discovery
                       (exp/cache/chunks_{target_ban,target_cbn,neighbor_ind}.json),
                       unsupervised -- no parallel data needed at all. Only 1 direction
                       vs (b)'s 8, by construction (a single centroid pair only defines
                       one difference vector) -- noted as an honest capacity asymmetry,
                       not hidden.

For each condition, measures centroid movement (does the target distribution's center
get closer to the neighbor distribution's center) on TWO regimes side by side:
  1. PARALLEL held-out pairs (same split e1_embed_cache.py validates on) -- the ONLY
     regime the current method has ever been checked against.
  2. NON-PARALLEL held-out HQ chunks (test split of chunks_target_{ban,cbn}.json vs
     chunks_neighbor_ind.json) -- the regime gap discovery actually runs on, and the
     one nothing in this project has directly measured before.

If regime 1 shows debiasing closing much more distance than regime 2 under condition
(b), that is a direct, quantified confirmation of the user's qualitative observation.

Writes: autoresearch/experiments/results/priority8_debias_ablation_{ban,cbn}.json
"""
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk

sys.path.insert(0, "/home/haznitrama/scale-resources/autoresearch/exp")
from common import REPO_ROOT, CACHE_DIR, RESULTS_DIR, first_paragraph, seeded_split, load_env

load_env()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42
HELDOUT_FRAC = 0.10
MAX_HELDOUT = 2000
N_DEBIAS_PAIRS = 6000
N_NONPARALLEL_SAMPLE = 8000  # subsample of the cached chunk pools, for speed
TRAIN_FRAC_NONPARALLEL = 0.7

RESULTS_OUT = REPO_ROOT / "autoresearch" / "experiments" / "results"
RESULTS_OUT.mkdir(parents=True, exist_ok=True)

_model = None


def get_labse():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer("sentence-transformers/LaBSE", device=DEVICE)
    return _model


def embed(texts, bs=128):
    if not texts:
        return np.zeros((0, 768), dtype=np.float32)
    model = get_labse()
    return model.encode(texts, batch_size=bs, show_progress_bar=False, convert_to_numpy=True)


def retrieval_accuracy(emb_a, emb_b):
    a = emb_a / (np.linalg.norm(emb_a, axis=1, keepdims=True) + 1e-9)
    b = emb_b / (np.linalg.norm(emb_b, axis=1, keepdims=True) + 1e-9)
    sims = a @ b.T
    pred = sims.argmax(axis=1)
    return float((pred == np.arange(len(a))).mean())


def centroid_stats(emb_target, emb_neighbor):
    ct = emb_target.mean(axis=0)
    cn = emb_neighbor.mean(axis=0)
    euclid = float(np.linalg.norm(ct - cn))
    cos = float(ct @ cn / (np.linalg.norm(ct) * np.linalg.norm(cn) + 1e-9))
    return {"centroid_euclidean_dist": round(euclid, 5), "centroid_cosine_sim": round(cos, 5)}


def project_out(emb, basis):
    if basis is None or basis.shape[0] == 0:
        return emb
    coeffs = emb @ basis.T
    return emb - coeffs @ basis


def load_parallel_splits():
    ds = load_from_disk(str(REPO_ROOT / "dataset/paralel_3_lang/paralel_dataset_44k"))
    n = len(ds)
    train_idx, heldout_idx = seeded_split(n, HELDOUT_FRAC, seed=SEED)
    if len(heldout_idx) > MAX_HELDOUT:
        rng = random.Random(SEED)
        heldout_idx = sorted(rng.sample(heldout_idx, MAX_HELDOUT))
    rng = random.Random(SEED)
    train_sample = sorted(rng.sample(train_idx, min(N_DEBIAS_PAIRS, len(train_idx))))
    return ds.select(train_sample), ds.select(heldout_idx)


def clean_triplet(sub):
    ind = [first_paragraph(t) for t in sub["indonesian"]]
    ban = [first_paragraph(t) for t in sub["balinese"]]
    cbn = [first_paragraph(t) for t in sub["cirebonese"]]
    keep = [i for i in range(len(ind)) if ind[i] and ban[i] and cbn[i]]
    return [ind[i] for i in keep], [ban[i] for i in keep], [cbn[i] for i in keep]


def load_chunk_pool(fname, n, seed=SEED):
    chunks = json.loads((CACHE_DIR / fname).read_text())
    rng = random.Random(seed)
    if len(chunks) > n:
        chunks = rng.sample(chunks, n)
    return chunks


def run():
    print("loading + embedding parallel train/heldout splits (raw LaBSE)...", flush=True)
    train_sub, heldout_sub = load_parallel_splits()
    tr_ind, tr_ban, tr_cbn = clean_triplet(train_sub)
    ho_ind, ho_ban, ho_cbn = clean_triplet(heldout_sub)
    print(f"parallel train pairs={len(tr_ind)} heldout pairs={len(ho_ind)}", flush=True)

    e_tr_ind = embed(tr_ind)
    e_tr_ban = embed(tr_ban)
    e_tr_cbn = embed(tr_cbn)
    e_ho_ind = embed(ho_ind)
    e_ho_ban = embed(ho_ban)
    e_ho_cbn = embed(ho_cbn)

    print("loading + embedding non-parallel HQ chunk pools (raw LaBSE)...", flush=True)
    neighbor_chunks = load_chunk_pool("chunks_neighbor_ind.json", N_NONPARALLEL_SAMPLE)
    ban_chunks = load_chunk_pool("chunks_target_ban.json", N_NONPARALLEL_SAMPLE)
    cbn_chunks = load_chunk_pool("chunks_target_cbn.json", N_NONPARALLEL_SAMPLE)
    print(f"nonparallel pools: neighbor={len(neighbor_chunks)} ban={len(ban_chunks)} cbn={len(cbn_chunks)}", flush=True)

    def split(lst, frac=TRAIN_FRAC_NONPARALLEL, seed=SEED):
        rng = random.Random(seed)
        idx = list(range(len(lst)))
        rng.shuffle(idx)
        k = int(len(lst) * frac)
        return [lst[i] for i in idx[:k]], [lst[i] for i in idx[k:]]

    neighbor_tr, neighbor_te = split(neighbor_chunks)
    ban_tr, ban_te = split(ban_chunks)
    cbn_tr, cbn_te = split(cbn_chunks)

    e_neighbor_tr, e_neighbor_te = embed(neighbor_tr), embed(neighbor_te)
    e_ban_tr, e_ban_te = embed(ban_tr), embed(ban_te)
    e_cbn_tr, e_cbn_te = embed(cbn_tr), embed(cbn_te)

    # ---- condition (a): identity ----
    basis_a = np.zeros((0, 768), dtype=np.float32)

    # ---- condition (b): existing parallel-diff PCA basis ----
    basis_b = np.load(CACHE_DIR / "debias_projection.npy")

    # ---- condition (c): corpus-centroid mean-difference, fit on TRAIN split only ----
    def centroid_basis(e_target_tr, e_neighbor_tr_local):
        d = e_target_tr.mean(axis=0) - e_neighbor_tr_local.mean(axis=0)
        d = d / (np.linalg.norm(d) + 1e-9)
        return d.reshape(1, -1).astype(np.float32)

    basis_c_ban = centroid_basis(e_ban_tr, e_neighbor_tr)
    basis_c_cbn = centroid_basis(e_cbn_tr, e_neighbor_tr)

    conditions = {
        "a_no_debias": {"ban": basis_a, "cbn": basis_a, "n_components": 0},
        "b_parallel_pca_existing": {"ban": basis_b, "cbn": basis_b, "n_components": int(basis_b.shape[0])},
        "c_corpus_centroid_new": {"ban": basis_c_ban, "cbn": basis_c_cbn, "n_components": 1},
    }

    for lang, e_tr_target, e_ho_target, e_target_tr, e_target_te in [
        ("balinese", e_tr_ban, e_ho_ban, e_ban_tr, e_ban_te),
        ("cirebonese", e_tr_cbn, e_ho_cbn, e_cbn_tr, e_cbn_te),
    ]:
        lang_code = "ban" if lang == "balinese" else "cbn"
        result = {
            "exp": "priority8_debias_ablation", "created": datetime.now(timezone.utc).isoformat(),
            "lang": lang,
            "config": {
                "n_parallel_heldout_pairs": len(e_ho_target),
                "n_nonparallel_test_chunks_target": len(e_target_te),
                "n_nonparallel_test_chunks_neighbor": len(neighbor_te),
                "nonparallel_train_frac": TRAIN_FRAC_NONPARALLEL,
            },
            "conditions": {},
        }
        for cname, cbasis in conditions.items():
            basis = cbasis[lang_code]
            n_comp = cbasis["n_components"]

            # regime 1: parallel held-out pairs
            e_ho_ind_d = project_out(e_ho_ind, basis)
            e_ho_target_d = project_out(e_ho_target, basis)
            parallel_retrieval = retrieval_accuracy(e_ho_ind_d, e_ho_target_d)
            parallel_centroid = centroid_stats(e_ho_target_d, e_ho_ind_d)

            # regime 2: non-parallel held-out HQ chunks (the region gap discovery runs on)
            e_neighbor_te_d = project_out(e_neighbor_te, basis)
            e_target_te_d = project_out(e_target_te, basis)
            nonparallel_centroid = centroid_stats(e_target_te_d, e_neighbor_te_d)

            result["conditions"][cname] = {
                "n_components": n_comp,
                "parallel_heldout": {"retrieval_accuracy": round(parallel_retrieval, 4), **parallel_centroid},
                "nonparallel_heldout": nonparallel_centroid,
            }
            print(f"[{lang}] {cname}: parallel_retrieval={parallel_retrieval:.4f} "
                  f"parallel_centroid_dist={parallel_centroid['centroid_euclidean_dist']} "
                  f"nonparallel_centroid_dist={nonparallel_centroid['centroid_euclidean_dist']}", flush=True)

        raw_parallel_dist = result["conditions"]["a_no_debias"]["parallel_heldout"]["centroid_euclidean_dist"]
        raw_nonparallel_dist = result["conditions"]["a_no_debias"]["nonparallel_heldout"]["centroid_euclidean_dist"]
        b_parallel_dist = result["conditions"]["b_parallel_pca_existing"]["parallel_heldout"]["centroid_euclidean_dist"]
        b_nonparallel_dist = result["conditions"]["b_parallel_pca_existing"]["nonparallel_heldout"]["centroid_euclidean_dist"]
        parallel_pct_closed = round(100 * (raw_parallel_dist - b_parallel_dist) / raw_parallel_dist, 1) if raw_parallel_dist else None
        nonparallel_pct_closed = round(100 * (raw_nonparallel_dist - b_nonparallel_dist) / raw_nonparallel_dist, 1) if raw_nonparallel_dist else None
        result["headline"] = {
            "existing_method_pct_centroid_dist_closed_on_parallel_heldout": parallel_pct_closed,
            "existing_method_pct_centroid_dist_closed_on_nonparallel_heldout": nonparallel_pct_closed,
        }
        result["notes"] = (
            "headline compares condition (b), the CURRENT production debiasing method, "
            "against condition (a), no debiasing, on both regimes: what % of the raw "
            "target-vs-neighbor centroid distance does debiasing close. If the parallel "
            "% is much larger than the nonparallel %, that is a direct, quantified "
            "confirmation of the observation that motivated this ablation (debiasing "
            "moves the region it's validated on, not necessarily the region gap "
            "discovery actually runs on). Condition (c) is a candidate alternative that "
            "needs no parallel data at all -- fit directly on the same nonparallel "
            "distribution debiasing is meant to help, at the cost of only 1 direction "
            "vs (b)'s 8 (a real capacity asymmetry, not a controlled comparison). No SAE "
            "retraining/gap-rediscovery done in this pass -- if this diagnostic shows a "
            "real difference, the natural next step is an E16-style full rerun (new SAE "
            "per condition) to see whether it changes the actual gap-latent set, not "
            "just centroid geometry."
        )
        (RESULTS_OUT / f"priority8_debias_ablation_{lang_code}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
        print(f"wrote priority8_debias_ablation_{lang_code}.json", flush=True)
        print(json.dumps(result["headline"], indent=2), flush=True)


if __name__ == "__main__":
    run()
