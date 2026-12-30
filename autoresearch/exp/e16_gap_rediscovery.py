"""Phase 2/3 E16 -- gap rediscovery on a candidate embedding (PLAN3.md note 3's real
test). Re-runs Phase 1's E1 pipeline (debias + SAE + gap criterion + auto-label
topicality) but with two changes: (1) debiasing is estimated from the E13-CLEANED
parallel split, not the raw 43,818-row set; (2) the embedding model is a parameter,
so this can be run once for off-the-shelf LaBSE and once for the E15-adapted variant,
to compare which gap latents each finds -- not just how many.

The target/neighbor corpora (bali_hq, cbn_hq, id_hq) are intentionally the SAME as
Phase 1 (not re-audited -- out of scope for this 48h pass, which only audited the
parallel data per note 4) so that embedding/debiasing choice is the only thing that
changes between this and Phase 1's original E1 result.

Usage:
  .venv/bin/python exp/e16_gap_rediscovery.py --embedding_name labse_base \
      --embedding_model sentence-transformers/LaBSE
  .venv/bin/python exp/e16_gap_rediscovery.py --embedding_name labse_adapted \
      --embedding_model exp/cache/labse_adapted_ban_cbn

Writes: ralph/results/e16_<embedding_name>.json
        exp/cache/e16_<embedding_name>_emb_*.npy (cached embeddings, for reuse)
"""
import argparse
import json
import sys
import time
from datetime import datetime, timezone

import numpy as np
import torch
from datasets import load_from_disk
from sentence_transformers import SentenceTransformer

sys.path.insert(0, "/home/haznitrama/scale-resources/autoresearch/exp")
from common import REPO_ROOT, CACHE_DIR, RESULTS_DIR, first_paragraph, paragraph_chunks, seeded_split

# reuse Phase 1's SAE machinery directly (unchanged: architecture, gap criterion,
# permutation test) -- only the embeddings feeding into it differ here.
from e1_sae_gap_discovery import (
    TopKSAE, train_sae, get_activations, coverage_gap_analysis,
    kmeans_baseline, top_exemplars_for_latent,
    EXPANSION, TOP_K, GAP_THRESHOLD_R, N_PERMUTATIONS, P_THRESHOLD, KMEANS_K,
    SEED as E1_SEED,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42
N_DEBIAS_PAIRS = 6000
N_COMPONENTS = 8
HELDOUT_FRAC = 0.10
MAX_HELDOUT = 2000
CAP_NEIGHBOR_DOCS = 15000
CAP_BAN_DOCS = 15000
CAP_NEIGHBOR_CHUNKS = 40000
CAP_BAN_CHUNKS = 40000
MAX_GAP_LATENTS_TO_LABEL = 15


def get_model(model_path):
    return SentenceTransformer(model_path, device=DEVICE)


def embed(model, texts, bs=128):
    return model.encode(texts, batch_size=bs, show_progress_bar=False, convert_to_numpy=True)


def retrieval_accuracy(emb_a, emb_b):
    a = emb_a / (np.linalg.norm(emb_a, axis=1, keepdims=True) + 1e-9)
    b = emb_b / (np.linalg.norm(emb_b, axis=1, keepdims=True) + 1e-9)
    sims = a @ b.T
    pred = sims.argmax(axis=1)
    return float((pred == np.arange(len(a))).mean())


def build_debiasing(model, clean_ids):
    ds = load_from_disk(str(REPO_ROOT / "dataset/paralel_3_lang/paralel_dataset_44k"))
    clean_sub_all = ds.select(clean_ids)
    n = len(clean_sub_all)
    train_idx, heldout_idx = seeded_split(n, HELDOUT_FRAC, seed=SEED)
    if len(heldout_idx) > MAX_HELDOUT:
        import random
        rng = random.Random(SEED)
        heldout_idx = sorted(rng.sample(heldout_idx, MAX_HELDOUT))
    import random
    rng = random.Random(SEED)
    train_sample = sorted(rng.sample(train_idx, min(N_DEBIAS_PAIRS, len(train_idx))))

    train_sub = clean_sub_all.select(train_sample)
    heldout_sub = clean_sub_all.select(heldout_idx)

    def texts(sub, key):
        return [first_paragraph(t) for t in sub[key]]

    tr_ind, tr_ban, tr_cbn = texts(train_sub, "indonesian"), texts(train_sub, "balinese"), texts(train_sub, "cirebonese")
    ho_ind, ho_ban, ho_cbn = texts(heldout_sub, "indonesian"), texts(heldout_sub, "balinese"), texts(heldout_sub, "cirebonese")

    def clean(*lists):
        keep = [i for i in range(len(lists[0])) if all(l[i] for l in lists)]
        return tuple([l[i] for i in keep] for l in lists)

    tr_ind, tr_ban, tr_cbn = clean(tr_ind, tr_ban, tr_cbn)
    ho_ind, ho_ban, ho_cbn = clean(ho_ind, ho_ban, ho_cbn)

    e_tr_ind, e_tr_ban, e_tr_cbn = embed(model, tr_ind), embed(model, tr_ban), embed(model, tr_cbn)
    e_ho_ind, e_ho_ban, e_ho_cbn = embed(model, ho_ind), embed(model, ho_ban), embed(model, ho_cbn)

    acc_ban_raw = retrieval_accuracy(e_ho_ind, e_ho_ban)
    acc_cbn_raw = retrieval_accuracy(e_ho_ind, e_ho_cbn)

    diffs_ban = e_tr_ind - e_tr_ban
    diffs_cbn = e_tr_ind - e_tr_cbn
    diffs = np.concatenate([diffs_ban, diffs_cbn], axis=0).astype(np.float64)
    U, S, Vt = np.linalg.svd(diffs, full_matrices=False)
    basis = Vt[:N_COMPONENTS].astype(np.float32)
    explained = (S[:N_COMPONENTS] ** 2) / (S ** 2).sum()

    def project_out(emb):
        coeffs = emb @ basis.T
        return emb - coeffs @ basis

    acc_ban_debiased = retrieval_accuracy(project_out(e_ho_ind), project_out(e_ho_ban))
    acc_cbn_debiased = retrieval_accuracy(project_out(e_ho_ind), project_out(e_ho_cbn))

    return {
        "basis": basis,
        "n_train_pairs": len(tr_ind),
        "n_heldout_pairs": len(ho_ind),
        "explained_variance": [round(float(x), 4) for x in explained],
        "acc_ban_raw": acc_ban_raw,
        "acc_cbn_raw": acc_cbn_raw,
        "acc_ban_debiased": acc_ban_debiased,
        "acc_cbn_debiased": acc_cbn_debiased,
    }


def project_out(emb, basis):
    coeffs = emb @ basis.T
    return emb - coeffs @ basis


def build_pool_chunks(dataset_path, text_col, cap_docs, cap_chunks, seed=SEED):
    ds = load_from_disk(str(REPO_ROOT / dataset_path))
    n = len(ds)
    import random
    rng = random.Random(seed)
    idx = list(range(n))
    rng.shuffle(idx)
    idx = idx[:cap_docs] if cap_docs else idx
    chunks = []
    for i in idx:
        text = ds[i][text_col]
        chunks.extend(paragraph_chunks(text))
        if len(chunks) >= cap_chunks:
            break
    return chunks[:cap_chunks]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedding_name", required=True, help="short tag, e.g. labse_base / labse_adapted")
    ap.add_argument("--embedding_model", required=True, help="HF id or local path")
    args = ap.parse_args()
    tag = args.embedding_name

    t_start = time.time()
    clean_ids = json.loads((CACHE_DIR / "paralel_44k_clean_ids.json").read_text())
    model = get_model(args.embedding_model)

    print(f"[{tag}] building debiasing basis from {len(clean_ids)} E13-cleaned rows...", flush=True)
    deb = build_debiasing(model, clean_ids)
    print(f"[{tag}] retrieval acc raw: ban={deb['acc_ban_raw']:.4f} cbn={deb['acc_cbn_raw']:.4f}", flush=True)
    print(f"[{tag}] retrieval acc debiased: ban={deb['acc_ban_debiased']:.4f} cbn={deb['acc_cbn_debiased']:.4f}", flush=True)
    basis = deb["basis"]

    print(f"[{tag}] building neighbor/target chunk pools (same corpora/caps as Phase 1)...", flush=True)
    neighbor_chunks = build_pool_chunks("dataset/id_hq/id_hq_data_dedup_filtered", "text", CAP_NEIGHBOR_DOCS, CAP_NEIGHBOR_CHUNKS)
    ban_chunks = build_pool_chunks("dataset/bali_hq/all_bali_hq_dedup", "text", CAP_BAN_DOCS, CAP_BAN_CHUNKS)
    cbn_chunks = build_pool_chunks("dataset/cbn_hq/all_cbn_hq_dedup", "text", None, 10 ** 9)
    print(f"[{tag}] chunks: neighbor={len(neighbor_chunks)} ban={len(ban_chunks)} cbn={len(cbn_chunks)}", flush=True)

    e_neighbor = project_out(embed(model, neighbor_chunks), basis).astype(np.float32)
    e_ban = project_out(embed(model, ban_chunks), basis).astype(np.float32)
    e_cbn = project_out(embed(model, cbn_chunks), basis).astype(np.float32)

    np.save(CACHE_DIR / f"e16_{tag}_emb_neighbor.npy", e_neighbor)
    np.save(CACHE_DIR / f"e16_{tag}_emb_ban.npy", e_ban)
    np.save(CACHE_DIR / f"e16_{tag}_emb_cbn.npy", e_cbn)

    X = np.concatenate([e_neighbor, e_ban, e_cbn], axis=0).astype(np.float32)
    print(f"[{tag}] training SAE on pooled X={X.shape}...", flush=True)
    sae, losses_ = train_sae(X)
    acts_neighbor = get_activations(sae, e_neighbor)
    acts_ban = get_activations(sae, e_ban)
    acts_cbn = get_activations(sae, e_cbn)
    all_acts = np.concatenate([acts_neighbor, acts_ban, acts_cbn], axis=0)
    fires = (all_acts > 0).any(axis=0)
    dead_latent_rate = float(1.0 - fires.mean())
    dict_size = sae.d_hidden
    print(f"[{tag}] dead_latent_rate={dead_latent_rate:.4f}", flush=True)

    results = {}
    gap_exemplars = {}
    for lang, acts_target, chunks_target in [("ban", acts_ban, ban_chunks), ("cbn", acts_cbn, cbn_chunks)]:
        r_f, p_values, matched_n = coverage_gap_analysis(acts_target, acts_neighbor, seed=E1_SEED)
        gap_mask = (r_f < GAP_THRESHOLD_R) & (p_values < P_THRESHOLD) & fires
        gap_idx = np.where(gap_mask)[0]
        neighbor_mass_all = acts_neighbor.sum(axis=0)
        gap_idx_sorted = gap_idx[np.argsort(-neighbor_mass_all[gap_idx])]
        top_gap_idx = gap_idx_sorted[:MAX_GAP_LATENTS_TO_LABEL]
        exemplars = {}
        for li in top_gap_idx:
            exemplars[int(li)] = {
                "r_f": float(r_f[li]),
                "p_value": float(p_values[li]),
                "exemplars": top_exemplars_for_latent(acts_neighbor, neighbor_chunks, int(li)),
            }
        gap_exemplars[lang] = exemplars
        results[lang] = {"n_gap_latents": int(len(gap_idx)), "matched_n": int(matched_n)}
        print(f"[{tag}][{lang}] n_gap_latents={len(gap_idx)}", flush=True)

    n_gap_ban_kmeans, _ = kmeans_baseline(e_ban, e_neighbor, KMEANS_K, seed=E1_SEED)
    n_gap_cbn_kmeans, _ = kmeans_baseline(e_cbn, e_neighbor, KMEANS_K, seed=E1_SEED)

    out = {
        "exp": "e16",
        "created": datetime.now(timezone.utc).isoformat(),
        "config": {
            "embedding_name": tag,
            "embedding_model": args.embedding_model,
            "n_debias_train_pairs": deb["n_train_pairs"],
            "n_debias_heldout_pairs": deb["n_heldout_pairs"],
            "sae_dict_size": dict_size,
            "n_neighbor_chunks": len(neighbor_chunks),
            "n_ban_chunks": len(ban_chunks),
            "n_cbn_chunks": len(cbn_chunks),
        },
        f"e16_{tag}": {
            "retrieval_acc_ban_raw": round(deb["acc_ban_raw"], 4),
            "retrieval_acc_cbn_raw": round(deb["acc_cbn_raw"], 4),
            "retrieval_acc_ban_debiased": round(deb["acc_ban_debiased"], 4),
            "retrieval_acc_cbn_debiased": round(deb["acc_cbn_debiased"], 4),
            "dead_latent_rate": round(dead_latent_rate, 4),
            "n_gap_latents_ban": results["ban"]["n_gap_latents"],
            "n_gap_latents_cbn": results["cbn"]["n_gap_latents"],
            "kmeans_n_gap_clusters_ban": n_gap_ban_kmeans,
            "kmeans_n_gap_clusters_cbn": n_gap_cbn_kmeans,
        },
        "notes": (
            f"Gap rediscovery with embedding='{tag}' ({args.embedding_model}), "
            f"debiasing basis estimated from {deb['n_train_pairs']} E13-CLEANED "
            "parallel train pairs (vs Phase 1's uncleaned 6000). Target/neighbor "
            "corpora (bali_hq/cbn_hq/id_hq) are the SAME as Phase 1, unaudited "
            "(out of scope this pass), so this isolates embedding+debiasing-cleanliness "
            f"as the only changed variable. n_gap_latents: ban={results['ban']['n_gap_latents']}, "
            f"cbn={results['cbn']['n_gap_latents']} (Phase 1 LaBSE-uncleaned: 78/145) "
            f"out of {dict_size} total latents, dead_latent_rate={dead_latent_rate:.4f} "
            "(Phase 1: 0.5514)."
        ),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"e16_{tag}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    for lang in ("ban", "cbn"):
        (CACHE_DIR / f"e16_{tag}_gap_latents_{lang}.json").write_text(json.dumps(gap_exemplars[lang], indent=2, ensure_ascii=False))
    import torch as _torch
    _torch.save(sae.state_dict(), CACHE_DIR / f"e16_{tag}_sae_state.pt")
    print(f"[{tag}] wrote ralph/results/e16_{tag}.json. total time {time.time()-t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
