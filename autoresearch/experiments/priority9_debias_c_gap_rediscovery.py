"""Priority 9 (this run's addition): follow-through on priority8_debias_ablation.py's
own recommendation. That diagnostic found the EXISTING parallel-diff-PCA debiasing
closes 78-90% of target-vs-neighbor centroid distance on PARALLEL held-out pairs (the
only regime it's ever validated against) but only 6-28% on NON-PARALLEL held-out data
(the regime gap discovery actually runs on) -- while a trivial unsupervised
alternative (single corpus-centroid mean-difference direction, no parallel data
needed) closes 88-91% of the non-parallel distance at near-identical parallel
retrieval accuracy (priority8_debias_ablation_{ban,cbn}.json).

This script asks the question that actually matters: does swapping to that better-
generalizing debiasing method change WHICH latents get flagged as coverage gaps, or
just centroid geometry? E16-style full rerun: fresh SAE (same hyperparams as
exp/e1_sae_gap_discovery.py: dict_size=6144, k=32, 30 epochs) trained on the FULL
pools (not the ablation's 8k-sample subsample) debiased via the corpus-centroid
method, gap-latent discovery rerun, compared against the original (condition-b)
gap-latent set via exemplar-text Jaccard overlap (index identity is meaningless
across two independently-trained SAEs, exactly the reasoning ralph/results/
e16_synthesis.json already used for the labse_base-vs-adapted comparison).

Writes: autoresearch/experiments/results/priority9_gap_rediscovery_corpus_centroid.json
"""
import json
import sys
import time
from datetime import datetime, timezone

import numpy as np
import torch

sys.path.insert(0, "/home/haznitrama/scale-resources/autoresearch/exp")
from common import CACHE_DIR, REPO_ROOT
from e1_sae_gap_discovery import (
    TopKSAE, train_sae, get_activations, coverage_gap_analysis, top_exemplars_for_latent,
    DEVICE, SEED, GAP_THRESHOLD_R, P_THRESHOLD, MAX_GAP_LATENTS_TO_LABEL, N_EXEMPLARS_PER_GAP,
)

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
    model = get_labse()
    return model.encode(texts, batch_size=bs, show_progress_bar=False, convert_to_numpy=True)


def project_out(emb, basis):
    coeffs = emb @ basis.T
    return emb - coeffs @ basis


def centroid_basis(e_target, e_neighbor):
    d = e_target.mean(axis=0) - e_neighbor.mean(axis=0)
    d = d / (np.linalg.norm(d) + 1e-9)
    return d.reshape(1, -1).astype(np.float32)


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
    print("re-embedding full chunk pools RAW (no debiasing) via LaBSE...", flush=True)
    chunks_neighbor = json.loads((CACHE_DIR / "chunks_neighbor_ind.json").read_text())
    chunks_ban = json.loads((CACHE_DIR / "chunks_target_ban.json").read_text())
    chunks_cbn = json.loads((CACHE_DIR / "chunks_target_cbn.json").read_text())
    e_neighbor_raw = embed(chunks_neighbor)
    e_ban_raw = embed(chunks_ban)
    e_cbn_raw = embed(chunks_cbn)
    print(f"raw embeds: neighbor={e_neighbor_raw.shape} ban={e_ban_raw.shape} cbn={e_cbn_raw.shape} ({time.time()-t0:.0f}s)", flush=True)

    basis_ban = centroid_basis(e_ban_raw, e_neighbor_raw)
    basis_cbn = centroid_basis(e_cbn_raw, e_neighbor_raw)

    # neighbor gets projected against the AVERAGE of the two target-specific centroid
    # directions (matches how the existing method's single shared 8-dim basis is also
    # applied uniformly to the shared neighbor pool for one shared SAE dictionary)
    basis_shared = (basis_ban + basis_cbn) / 2.0
    basis_shared = basis_shared / (np.linalg.norm(basis_shared) + 1e-9)

    e_neighbor_d = project_out(e_neighbor_raw, basis_shared).astype(np.float32)
    e_ban_d = project_out(e_ban_raw, basis_ban).astype(np.float32)
    e_cbn_d = project_out(e_cbn_raw, basis_cbn).astype(np.float32)

    X = np.concatenate([e_neighbor_d, e_ban_d, e_cbn_d], axis=0).astype(np.float32)
    print(f"training fresh SAE on corpus-centroid-debiased pooled X={X.shape} (same hyperparams as e1)...", flush=True)
    sae, losses = train_sae(X)
    print(f"final recon loss={losses[-1]:.5f} (first={losses[0]:.5f})", flush=True)

    acts_neighbor = get_activations(sae, e_neighbor_d)
    acts_ban = get_activations(sae, e_ban_d)
    acts_cbn = get_activations(sae, e_cbn_d)
    dict_size = sae.d_hidden
    all_acts = np.concatenate([acts_neighbor, acts_ban, acts_cbn], axis=0)
    fires = (all_acts > 0).any(axis=0)
    dead_latent_rate = float(1.0 - fires.mean())
    print(f"dead_latent_rate={dead_latent_rate:.4f}", flush=True)

    results = {}
    new_gap_exemplars = {}
    for lang, acts_target, chunks_target in [("ban", acts_ban, chunks_ban), ("cbn", acts_cbn, chunks_cbn)]:
        r_f, p_values, matched_n = coverage_gap_analysis(acts_target, acts_neighbor, seed=SEED)
        gap_mask = (r_f < GAP_THRESHOLD_R) & (p_values < P_THRESHOLD) & fires
        gap_idx = np.where(gap_mask)[0]
        neighbor_mass_all = acts_neighbor.sum(axis=0)
        gap_idx_sorted = gap_idx[np.argsort(-neighbor_mass_all[gap_idx])]
        top_gap_idx = gap_idx_sorted[:MAX_GAP_LATENTS_TO_LABEL]
        exemplars = {}
        for li in top_gap_idx:
            exemplars[int(li)] = {
                "r_f": float(r_f[li]), "p_value": float(p_values[li]),
                "exemplars": top_exemplars_for_latent(acts_neighbor, chunks_neighbor, int(li), n=N_EXEMPLARS_PER_GAP),
            }
        new_gap_exemplars[lang] = exemplars
        results[lang] = {
            "n_gap_latents_new_corpus_centroid": int(len(gap_idx)),
            "matched_n": int(matched_n),
            "mean_r_f_gap": float(r_f[gap_idx].mean()) if len(gap_idx) else None,
        }
        print(f"[{lang}] n_gap_latents (corpus-centroid debias) = {len(gap_idx)} / {dict_size}", flush=True)

    # compare against ORIGINAL (condition-b parallel-PCA) gap latents already on disk
    comparison = {}
    for lang in ("ban", "cbn"):
        orig_path = CACHE_DIR / f"gap_latents_{lang}.json"
        if not orig_path.exists():
            comparison[lang] = {"error": f"{orig_path} not found, cannot compare"}
            continue
        orig_exemplars_dict = json.loads(orig_path.read_text())
        orig_set = exemplar_text_set(orig_exemplars_dict)
        new_set = exemplar_text_set(new_gap_exemplars[lang])
        jac = jaccard(orig_set, new_set)
        n_gap_orig_key = "n_gap_latents_ban" if lang == "ban" else "n_gap_latents_cbn"
        comparison[lang] = {
            "n_gap_latents_original_parallel_pca": None,  # filled from e1_sae_gap_discovery.json below if present
            "n_gap_latents_new_corpus_centroid": results[lang]["n_gap_latents_new_corpus_centroid"],
            "top_exemplar_text_jaccard_overlap": round(jac, 4) if jac is not None else None,
            "n_top_exemplar_texts_original": len(orig_set),
            "n_top_exemplar_texts_new": len(new_set),
        }

    import json as _json
    try:
        e1_orig = _json.loads((REPO_ROOT / "autoresearch" / "ralph" / "results" / "e1_sae_gap_discovery.json").read_text())
        comparison["ban"]["n_gap_latents_original_parallel_pca"] = e1_orig["e1"]["n_gap_latents_ban"]
        comparison["cbn"]["n_gap_latents_original_parallel_pca"] = e1_orig["e1"]["n_gap_latents_cbn"]
    except Exception as e:
        print(f"could not load original e1 counts: {e}", flush=True)

    out = {
        "exp": "priority9_gap_rediscovery_corpus_centroid",
        "created": datetime.now(timezone.utc).isoformat(),
        "config": {
            "debiasing_method": "corpus_centroid_mean_difference (1 direction per language, unsupervised, no parallel data)",
            "sae_dict_size": dict_size, "input_dim": int(X.shape[1]),
            "n_neighbor_chunks": int(e_neighbor_d.shape[0]), "n_ban_chunks": int(e_ban_d.shape[0]),
            "n_cbn_chunks": int(e_cbn_d.shape[0]), "dead_latent_rate": round(dead_latent_rate, 4),
            "final_recon_mse": losses[-1], "initial_recon_mse": losses[0],
        },
        "per_lang": results,
        "comparison_vs_original_parallel_pca_debiasing": comparison,
        "notes": (
            "Full E16-style rerun following priority8_debias_ablation.py's finding "
            "(existing debiasing closes only 6-28% of nonparallel centroid distance vs "
            "88-91% for this corpus-centroid alternative, at near-identical parallel "
            "retrieval accuracy). Everything downstream of debiasing is freshly "
            "retrained (new SAE, same hyperparams/seed as exp/e1_sae_gap_discovery.py) "
            "-- gap-latent index numbers are NOT comparable across the two independently"
            "-trained SAEs, so the comparison uses top-exemplar TEXT overlap (Jaccard "
            "over the top-15-gap-latents' top-6-exemplars-each text sets, same approach "
            "ralph/results/e16_synthesis.json used for its labse_base-vs-adapted "
            "comparison), not raw latent-index overlap."
        ),
    }
    (RESULTS_OUT / "priority9_gap_rediscovery_corpus_centroid.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    for lang in ("ban", "cbn"):
        (CACHE_DIR / f"gap_latents_{lang}_corpus_centroid.json").write_text(json.dumps(new_gap_exemplars[lang], indent=2))
    print(f"wrote priority9_gap_rediscovery_corpus_centroid.json. total time {time.time()-t0:.0f}s", flush=True)
    print(json.dumps(comparison, indent=2), flush=True)


if __name__ == "__main__":
    main()
