"""Resume of priority13_full_scale_gap_discovery.py after it was OOM-killed (confirmed
via dmesg: process hit ~23.6GB RSS on a 23GB-RAM machine, right as it began SAE
training). Root causes, both fixed here:

1. The original script held RAW and DEBIASED copies of all three embedding arrays
   simultaneously (~18GB) before even concatenating for SAE training -- fixed by never
   reloading raw embeddings; this script starts from the already-saved DEBIASED
   embeddings on disk (emb_{neighbor_ind,target_ban,target_cbn}_full.npy -- these WERE
   written successfully before the crash, confirmed present and correctly sized).
2. The deeper issue: get_activations(sae, e_neighbor_d) would materialize a DENSE
   (2,784,231 x 6144) float32 activation matrix = ~68GB -- impossible regardless of
   the above fix, since TopKSAE activations are 32/6144 sparse by construction and were
   being stored densely. Fixed by streaming the neighbor pool through the SAE in
   batches, never holding more than one batch's activations at a time, accumulating
   only what's actually needed:
     - neighbor_mass_all (6144,) and fires_neighbor (6144,) via running accumulation
     - a matched_n-sized RANDOM SUBSAMPLE of neighbor activations per target language
       (matched_n = min(target_n, neighbor_n), same convention
       e1_sae_gap_discovery.coverage_gap_analysis already uses internally -- pre-
       selecting which global row indices fall in each subsample lets a single
       streaming pass populate both, then coverage_gap_analysis is called UNMODIFIED
       with that pre-sized subsample standing in for the full neighbor set, which is
       exactly what it would have subsampled down to internally anyway)
   Balinese (265,215 chunks, ~6.5GB dense) and Cirebonese (14,803 chunks, ~0.4GB
   dense) targets are small enough to activate densely without issue -- only the
   neighbor pool needed this treatment.
   A second streaming pass (after gap latents are known) extracts full-corpus top
   exemplars per gap latent without ever materializing the dense neighbor activation
   matrix either -- maintains a small per-latent top-K heap updated batch-by-batch.

Writes (same as the original script):
  exp/cache/sae_state_full.pt
  exp/cache/gap_exemplar_pool_{ban,cbn}_full.json
  experiments/results/priority13_full_scale_gap_discovery.json
"""
import gc
import heapq
import json
import resource
import sys
import time
from datetime import datetime, timezone

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/haznitrama/scale-resources/autoresearch/exp")
from common import CACHE_DIR, REPO_ROOT
from e1_sae_gap_discovery import (
    TopKSAE, coverage_gap_analysis, DEVICE, SEED,
    GAP_THRESHOLD_R, P_THRESHOLD, MAX_GAP_LATENTS_TO_LABEL, N_EXEMPLARS_PER_GAP,
    EXPANSION, TOP_K, N_EPOCHS, BATCH_SIZE, LR,
)

RESULTS_OUT = REPO_ROOT / "autoresearch" / "experiments" / "results"
RESULTS_OUT.mkdir(parents=True, exist_ok=True)

STREAM_BATCH = 8192
N_EXEMPLARS_PER_LATENT_FULL = 30
MAX_POOL_SIZE_FULL = 10 ** 9


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # KB->GB on Linux


def log(msg):
    print(f"{msg}  [peak_rss={rss_gb():.2f}GB]", flush=True)


def train_sae_inplace(X: np.ndarray) -> TopKSAE:
    """Same as e1_sae_gap_discovery.train_sae, just logging memory as it goes."""
    d_in = X.shape[1]
    d_hidden = d_in * EXPANSION
    sae = TopKSAE(d_in, d_hidden, TOP_K).to(DEVICE)
    opt = torch.optim.Adam(sae.parameters(), lr=LR)
    X_t = torch.from_numpy(X).float()
    n = X_t.shape[0]
    losses = []
    for epoch in range(N_EPOCHS):
        perm = torch.randperm(n)
        epoch_loss = 0.0
        n_batches = 0
        for i in range(0, n, BATCH_SIZE):
            idx = perm[i : i + BATCH_SIZE]
            batch = X_t[idx].to(DEVICE)
            recon, acts = sae(batch)
            loss = F.mse_loss(recon, batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sae._normalize_decoder()
            epoch_loss += loss.item()
            n_batches += 1
        losses.append(epoch_loss / n_batches)
        if epoch % 5 == 0 or epoch == N_EPOCHS - 1:
            log(f"  epoch {epoch+1}/{N_EPOCHS} recon_mse={losses[-1]:.5f}")
    return sae, losses


@torch.no_grad()
def dense_activations(sae, emb):
    """OK for small arrays only (ban/cbn targets)."""
    sae.eval()
    X_t = torch.from_numpy(np.asarray(emb)).float()
    outs = []
    for i in range(0, X_t.shape[0], 1024):
        batch = X_t[i : i + 1024].to(DEVICE)
        outs.append(sae.encode(batch).cpu().numpy())
    return np.concatenate(outs, axis=0)


@torch.no_grad()
def stream_neighbor_pass_a(sae, e_neighbor_mmap, subsample_pos_maps):
    """One streaming pass over the (possibly huge) neighbor pool.
    subsample_pos_maps: dict[name] -> dict[global_row_idx -> position_in_output_buffer]
    Returns: neighbor_mass_all (D,), fires (D,) bool, dict[name] -> dense subsample buffer
    """
    sae.eval()
    n, d_in = e_neighbor_mmap.shape
    d_hidden = sae.d_hidden
    mass = np.zeros(d_hidden, dtype=np.float64)
    fires = np.zeros(d_hidden, dtype=bool)
    buffers = {name: np.zeros((len(m), d_hidden), dtype=np.float32) for name, m in subsample_pos_maps.items()}
    t0 = time.time()
    for i in range(0, n, STREAM_BATCH):
        j = min(i + STREAM_BATCH, n)
        batch_np = np.asarray(e_neighbor_mmap[i:j])  # materialize just this slice
        batch_t = torch.from_numpy(batch_np).float().to(DEVICE)
        acts = sae.encode(batch_t).cpu().numpy()
        mass += acts.sum(axis=0, dtype=np.float64)
        fires |= (acts > 0).any(axis=0)
        for name, pos_map in subsample_pos_maps.items():
            for global_idx in range(i, j):
                pos = pos_map.get(global_idx)
                if pos is not None:
                    buffers[name][pos] = acts[global_idx - i]
        if (i // STREAM_BATCH) % 50 == 0:
            log(f"  pass A: {j}/{n} ({time.time()-t0:.0f}s)")
        del batch_np, batch_t, acts
    log(f"pass A done in {time.time()-t0:.0f}s")
    return mass.astype(np.float32), fires, buffers


@torch.no_grad()
def stream_neighbor_pass_b(sae, e_neighbor_mmap, chunks_neighbor, gap_indices_by_lang, n_top):
    """Second streaming pass: maintain a top-n heap per gap latent (global, full-corpus),
    without ever holding the dense neighbor activation matrix."""
    sae.eval()
    n, d_in = e_neighbor_mmap.shape
    all_latents = sorted(set(li for idxs in gap_indices_by_lang.values() for li in idxs))
    latent_to_col = {li: c for c, li in enumerate(all_latents)}
    heaps = {li: [] for li in all_latents}  # min-heap of (activation, row_idx)
    t0 = time.time()
    for i in range(0, n, STREAM_BATCH):
        j = min(i + STREAM_BATCH, n)
        batch_np = np.asarray(e_neighbor_mmap[i:j])
        batch_t = torch.from_numpy(batch_np).float().to(DEVICE)
        acts = sae.encode(batch_t).cpu().numpy()
        sub = acts[:, all_latents]  # (batch, n_latents)
        for c, li in enumerate(all_latents):
            col = sub[:, c]
            nz = np.nonzero(col > 0)[0]
            for r in nz:
                val = float(col[r])
                gidx = i + int(r)
                h = heaps[li]
                if len(h) < n_top:
                    heapq.heappush(h, (val, gidx))
                elif val > h[0][0]:
                    heapq.heapreplace(h, (val, gidx))
        if (i // STREAM_BATCH) % 50 == 0:
            log(f"  pass B: {j}/{n} ({time.time()-t0:.0f}s)")
        del batch_np, batch_t, acts, sub
    log(f"pass B done in {time.time()-t0:.0f}s")
    result = {}
    for li, h in heaps.items():
        h_sorted = sorted(h, key=lambda x: -x[0])
        result[li] = [{"text": chunks_neighbor[gidx][:300], "activation": val} for val, gidx in h_sorted]
    return result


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
    log("loading cached debiased embeddings (ban/cbn dense in RAM, neighbor mmap'd)...")
    e_ban_d = np.load(CACHE_DIR / "emb_target_ban_full.npy")
    e_cbn_d = np.load(CACHE_DIR / "emb_target_cbn_full.npy")
    e_neighbor_d = np.load(CACHE_DIR / "emb_neighbor_ind_full.npy", mmap_mode="r")
    chunks_neighbor = json.loads((CACHE_DIR / "chunks_neighbor_ind_full.json").read_text())
    n_neighbor = e_neighbor_d.shape[0]
    n_ban, n_cbn = e_ban_d.shape[0], e_cbn_d.shape[0]
    log(f"ban={e_ban_d.shape} cbn={e_cbn_d.shape} neighbor={e_neighbor_d.shape} (mmap) "
        f"chunks_neighbor={len(chunks_neighbor)}")

    log("=== building X and training SAE (same hyperparams as e1_sae_gap_discovery.py) ===")
    X = np.concatenate([e_neighbor_d, e_ban_d, e_cbn_d], axis=0).astype(np.float32)
    log(f"X built: {X.shape}, dict_size={X.shape[1]*EXPANSION}, k={TOP_K}, {N_EPOCHS} epochs")
    sae, losses = train_sae_inplace(X)
    log(f"SAE trained: final recon MSE={losses[-1]:.5f} (first={losses[0]:.5f})")
    torch.save(sae.state_dict(), CACHE_DIR / "sae_state_full.pt")
    dict_size = sae.d_hidden
    del X
    gc.collect()
    torch.cuda.empty_cache()

    log("=== dense activations for ban/cbn targets (small, safe) ===")
    acts_ban = dense_activations(sae, e_ban_d)
    acts_cbn = dense_activations(sae, e_cbn_d)
    log(f"acts_ban={acts_ban.shape} acts_cbn={acts_cbn.shape}")

    log("=== streaming pass A over neighbor pool (mass/fires + matched subsamples) ===")
    rng_ban = np.random.default_rng(SEED)
    rng_cbn = np.random.default_rng(SEED)
    matched_n_ban = min(n_ban, n_neighbor)
    matched_n_cbn = min(n_cbn, n_neighbor)
    ban_sel = rng_ban.choice(n_neighbor, size=matched_n_ban, replace=False)
    cbn_sel = rng_cbn.choice(n_neighbor, size=matched_n_cbn, replace=False)
    ban_pos_map = {int(idx): pos for pos, idx in enumerate(ban_sel)}
    cbn_pos_map = {int(idx): pos for pos, idx in enumerate(cbn_sel)}
    neighbor_mass_all, fires_neighbor, subsample_buffers = stream_neighbor_pass_a(
        sae, e_neighbor_d, {"ban": ban_pos_map, "cbn": cbn_pos_map}
    )
    fires_ban = (acts_ban > 0).any(axis=0)
    fires_cbn = (acts_cbn > 0).any(axis=0)
    fires = fires_neighbor | fires_ban | fires_cbn
    dead_latent_rate = float(1.0 - fires.mean())
    log(f"dead_latent_rate={dead_latent_rate:.4f}")

    log("=== gap analysis (using matched neighbor subsamples in place of full dense neighbor) ===")
    results = {}
    gap_idx_full = {}
    for lang, acts_target in [("ban", acts_ban), ("cbn", acts_cbn)]:
        neighbor_subsample = subsample_buffers[lang]
        r_f, p_values, matched_n = coverage_gap_analysis(acts_target, neighbor_subsample, seed=SEED)
        gap_mask = (r_f < GAP_THRESHOLD_R) & (p_values < P_THRESHOLD) & fires
        gap_idx = np.where(gap_mask)[0]
        gap_idx_sorted = gap_idx[np.argsort(-neighbor_mass_all[gap_idx])]
        gap_idx_full[lang] = gap_idx_sorted
        results[lang] = {
            "n_gap_latents": int(len(gap_idx)),
            "matched_n": int(matched_n),
            "mean_r_f_gap": float(r_f[gap_idx].mean()) if len(gap_idx) else None,
        }
        log(f"[{lang}] n_gap_latents (full-scale, corpus-centroid) = {len(gap_idx)} / {dict_size}")

    del subsample_buffers, acts_ban, acts_cbn
    gc.collect()

    log("=== streaming pass B: full-corpus top exemplars for identified gap latents ===")
    gap_indices_by_lang = {lang: [int(x) for x in idxs] for lang, idxs in gap_idx_full.items()}
    per_latent_exemplars = stream_neighbor_pass_b(
        sae, e_neighbor_d, chunks_neighbor, gap_indices_by_lang, N_EXEMPLARS_PER_LATENT_FULL
    )

    log("=== building large deduped exemplar pool + top-15 label set per language ===")
    pool_sizes = {}
    gap_exemplars_top15 = {}
    for lang in ("ban", "cbn"):
        gap_idx_sorted = gap_idx_full[lang]
        top_gap_idx = gap_idx_sorted[:MAX_GAP_LATENTS_TO_LABEL]
        exemplars_top15 = {}
        for li in top_gap_idx:
            li = int(li)
            ex_list = per_latent_exemplars.get(li, [])[:N_EXEMPLARS_PER_GAP]
            exemplars_top15[li] = {"r_f": None, "p_value": None, "exemplars": ex_list}
        gap_exemplars_top15[lang] = exemplars_top15

        seen_texts = set()
        pool = []
        for li in gap_idx_sorted:
            li = int(li)
            for ex in per_latent_exemplars.get(li, []):
                if ex["text"] in seen_texts:
                    continue
                seen_texts.add(ex["text"])
                pool.append({"text": ex["text"], "latent": li, "activation": ex["activation"]})
                if len(pool) >= MAX_POOL_SIZE_FULL:
                    break
            if len(pool) >= MAX_POOL_SIZE_FULL:
                break
        pool_sizes[lang] = len(pool)
        log(f"[{lang}] full-scale exemplar pool (deduped) = {len(pool)}")
        (CACHE_DIR / f"gap_exemplar_pool_{lang}_full.json").write_text(json.dumps(pool, indent=2, ensure_ascii=False))

    log("=== comparing vs prior gap-latent sets ===")
    comparison = {}
    for lang in ("ban", "cbn"):
        new_set = exemplar_text_set(gap_exemplars_top15[lang])
        entry = {"n_gap_latents_full_scale": results[lang]["n_gap_latents"],
                 "exemplar_pool_size_full_scale": pool_sizes[lang]}
        orig_path = CACHE_DIR / f"gap_latents_{lang}.json"
        if orig_path.exists():
            orig_set = exemplar_text_set(json.loads(orig_path.read_text()))
            j = jaccard(orig_set, new_set)
            entry["jaccard_vs_original_parallel_pca_smallscale"] = round(j, 4) if j is not None else None
        cc_path = CACHE_DIR / f"gap_latents_{lang}_corpus_centroid.json"
        if cc_path.exists():
            cc_set = exemplar_text_set(json.loads(cc_path.read_text()))
            j = jaccard(cc_set, new_set)
            entry["jaccard_vs_corpus_centroid_smallscale"] = round(j, 4) if j is not None else None
        comparison[lang] = entry

    try:
        e1_orig = json.loads((REPO_ROOT / "autoresearch" / "ralph" / "results" / "e1_sae_gap_discovery.json").read_text())
        comparison["ban"]["n_gap_latents_original_smallscale_parallel_pca"] = e1_orig["e1"]["n_gap_latents_ban"]
        comparison["cbn"]["n_gap_latents_original_smallscale_parallel_pca"] = e1_orig["e1"]["n_gap_latents_cbn"]
    except Exception as e:
        log(f"could not load original e1 counts: {e}")
    try:
        p9 = json.loads((RESULTS_OUT / "priority9_gap_rediscovery_corpus_centroid.json").read_text())
        comparison["ban"]["n_gap_latents_smallscale_corpus_centroid"] = p9["per_lang"]["ban"]["n_gap_latents_new_corpus_centroid"]
        comparison["cbn"]["n_gap_latents_smallscale_corpus_centroid"] = p9["per_lang"]["cbn"]["n_gap_latents_new_corpus_centroid"]
        comparison["ban"]["exemplar_pool_size_smallscale"] = 661
        comparison["cbn"]["exemplar_pool_size_smallscale"] = 1303
    except Exception as e:
        log(f"could not load priority9 counts: {e}")

    out = {
        "exp": "priority13_full_scale_gap_discovery",
        "created": datetime.now(timezone.utc).isoformat(),
        "config": {
            "debiasing_method": "corpus_centroid_mean_difference (priority8/9 method)",
            "sae_dict_size": dict_size, "input_dim": int(e_ban_d.shape[1]),
            "n_neighbor_chunks": int(n_neighbor), "n_ban_chunks": int(n_ban), "n_cbn_chunks": int(n_cbn),
            "dead_latent_rate": round(dead_latent_rate, 4),
            "final_recon_mse": losses[-1], "initial_recon_mse": losses[0],
            "n_neighbor_docs_available": 605224, "n_ban_docs_available": 262601, "n_cbn_docs_available": 2117,
            "caps_used": "NONE (full corpora, vs original CAP_NEIGHBOR_DOCS=15000/CAP_NEIGHBOR_CHUNKS=40000/CAP_BAN_DOCS=15000/CAP_BAN_CHUNKS=40000)",
            "resumed_after_oom": True,
            "memory_safety_method": "neighbor pool streamed through SAE in batches (never materialized dense: would have been ~68GB); ban/cbn targets small enough to activate densely",
        },
        "per_lang": results,
        "exemplar_pool_sizes": pool_sizes,
        "comparison_vs_prior_runs": comparison,
        "total_wall_clock_s_this_resume": round(time.time() - t0, 0),
        "notes": (
            f"Full-corpus rerun of gap discovery (no CAP_*_DOCS/CAP_*_CHUNKS subsampling), "
            f"corpus-centroid debiasing throughout. Neighbor pool grew from 40,000 to "
            f"{n_neighbor:,} chunks (605,224 docs, all used), Balinese target from "
            f"~15,000-doc-capped to {n_ban:,} chunks (all 262,601 docs). Cirebonese "
            f"({n_cbn:,} chunks) was already using its full 2,117-doc corpus. "
            f"Gap-latent counts and exemplar-pool sizes "
            f"(ban={pool_sizes.get('ban')}, cbn={pool_sizes.get('cbn')}) directly answer "
            f"whether Arm A's exemplar-reuse problem (~12.6x reuse at the just-completed "
            f"1M-token/arm scale-up, vs Arm B's ~0.24x) is fixable with EXISTING data "
            f"alone, or whether more Indonesian source text would be needed. This run "
            f"resumed after an OOM kill during the original single-pass script's SAE-"
            f"training step (23.6GB RSS on a 23GB-RAM box, confirmed via dmesg) -- the "
            f"already-computed debiased embeddings were reused from disk, and gap "
            f"analysis/exemplar extraction were rewritten to stream the 2.78M-chunk "
            f"neighbor pool through the SAE in batches rather than materializing a dense "
            f"(2,784,231 x 6144) activation matrix (~68GB, the real root cause beyond "
            f"just the earlier raw/debiased duplication)."
        ),
    }
    RESULTS_OUT_PATH = RESULTS_OUT / "priority13_full_scale_gap_discovery.json"
    RESULTS_OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    log(f"wrote {RESULTS_OUT_PATH}. total resume time {time.time()-t0:.0f}s")
    print(json.dumps(comparison, indent=2), flush=True)


if __name__ == "__main__":
    main()
