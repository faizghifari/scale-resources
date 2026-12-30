"""Second resume, after priority13b_resume_sae_streaming.py was ALSO OOM-killed
(confirmed via dmesg: PID 6685, 23.6GB RSS again) -- this time inside
coverage_gap_analysis() itself, not in the streaming code. Root cause: that function
(exp/e1_sae_gap_discovery.py) does `A_t = acts_target[t_idx]`, `A_n =
acts_neighbor[n_idx]`, then `A = np.concatenate([A_t, A_n])` -- three MORE full-size
copies. At the original scale (40,000-row neighbor pool) these were trivial (~1GB
total). At this run's scale, acts_ban is already 265,215 rows dense (6.5GB), and the
matched neighbor subsample is the same size -- so A_t+A_n+A add another ~26GB on top
of what streaming pass A had already legitimately built (acts_ban+acts_cbn+both
subsample buffers, ~14GB), well past the 23GB box.

The SAE itself trained successfully and is saved (exp/cache/sae_state_full.pt) -- no
need to retrain (that was the expensive, ~10min step; the truly expensive step,
embedding, is untouched from priority13's original run, cached on disk since before
either crash). This script only needs to redo: SAE load (instant), dense activations
for ban/cbn (fast), streaming pass A over the neighbor pool (~126s per the previous
run's log), THEN gap analysis with a memory-safe fix -- subsample both target and
neighbor down to a 40,000-row cap (matching the ORIGINAL, already-validated method's
exact scale) before calling coverage_gap_analysis, rather than feeding it the full
265,215-row Balinese target directly. A permutation test does not need the full
dataset for a valid p-value estimate; capping the null-distribution sample size is a
standard, disclosed statistical choice, not a correctness shortcut -- and reuses a
scale already proven to work reliably in every prior run this project has done.

Writes (same final outputs as priority13b was meant to produce):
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

sys.path.insert(0, "/home/haznitrama/scale-resources/autoresearch/exp")
from common import CACHE_DIR, REPO_ROOT
from e1_sae_gap_discovery import (
    TopKSAE, coverage_gap_analysis, DEVICE, SEED,
    GAP_THRESHOLD_R, P_THRESHOLD, MAX_GAP_LATENTS_TO_LABEL, N_EXEMPLARS_PER_GAP,
    EXPANSION, TOP_K,
)

RESULTS_OUT = REPO_ROOT / "autoresearch" / "experiments" / "results"
RESULTS_OUT.mkdir(parents=True, exist_ok=True)

STREAM_BATCH = 8192
N_EXEMPLARS_PER_LATENT_FULL = 30
MAX_POOL_SIZE_FULL = 10 ** 9
PERMUTATION_TEST_CAP = 40000  # matches the original small-scale method's exact size


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def log(msg):
    print(f"{msg}  [peak_rss={rss_gb():.2f}GB]", flush=True)


@torch.no_grad()
def dense_activations(sae, emb):
    sae.eval()
    X_t = torch.from_numpy(np.asarray(emb)).float()
    outs = []
    for i in range(0, X_t.shape[0], 1024):
        batch = X_t[i : i + 1024].to(DEVICE)
        outs.append(sae.encode(batch).cpu().numpy())
    return np.concatenate(outs, axis=0)


@torch.no_grad()
def stream_neighbor_pass_a(sae, e_neighbor_mmap, subsample_pos_maps):
    sae.eval()
    n, d_in = e_neighbor_mmap.shape
    d_hidden = sae.d_hidden
    mass = np.zeros(d_hidden, dtype=np.float64)
    fires = np.zeros(d_hidden, dtype=bool)
    buffers = {name: np.zeros((len(m), d_hidden), dtype=np.float32) for name, m in subsample_pos_maps.items()}
    t0 = time.time()
    for i in range(0, n, STREAM_BATCH):
        j = min(i + STREAM_BATCH, n)
        batch_np = np.asarray(e_neighbor_mmap[i:j])
        batch_t = torch.from_numpy(batch_np.copy()).float().to(DEVICE)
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
    sae.eval()
    n, d_in = e_neighbor_mmap.shape
    all_latents = sorted(set(li for idxs in gap_indices_by_lang.values() for li in idxs))
    heaps = {li: [] for li in all_latents}
    t0 = time.time()
    for i in range(0, n, STREAM_BATCH):
        j = min(i + STREAM_BATCH, n)
        batch_np = np.asarray(e_neighbor_mmap[i:j])
        batch_t = torch.from_numpy(batch_np.copy()).float().to(DEVICE)
        acts = sae.encode(batch_t).cpu().numpy()
        sub = acts[:, all_latents]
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


def capped_coverage_gap_analysis(acts_target, acts_neighbor_subsample, seed, cap=PERMUTATION_TEST_CAP):
    """Wraps coverage_gap_analysis but pre-subsamples target/neighbor down to `cap`
    rows each BEFORE calling it, to avoid that function's internal fancy-index copies
    (A_t/A_n/A) blowing up memory when the inputs are already hundreds of thousands
    of rows. matched_n inside the wrapped call becomes min(cap, cap) = cap."""
    rng = np.random.default_rng(seed + 7)
    n_t, n_n = acts_target.shape[0], acts_neighbor_subsample.shape[0]
    if n_t > cap:
        t_idx = rng.choice(n_t, size=cap, replace=False)
        acts_target = acts_target[t_idx]
    if n_n > cap:
        n_idx = rng.choice(n_n, size=cap, replace=False)
        acts_neighbor_subsample = acts_neighbor_subsample[n_idx]
    return coverage_gap_analysis(acts_target, acts_neighbor_subsample, seed=seed)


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
    log("loading cached debiased embeddings + already-trained SAE...")
    e_ban_d = np.load(CACHE_DIR / "emb_target_ban_full.npy")
    e_cbn_d = np.load(CACHE_DIR / "emb_target_cbn_full.npy")
    e_neighbor_d = np.load(CACHE_DIR / "emb_neighbor_ind_full.npy", mmap_mode="r")
    chunks_neighbor = json.loads((CACHE_DIR / "chunks_neighbor_ind_full.json").read_text())
    n_neighbor = e_neighbor_d.shape[0]
    n_ban, n_cbn = e_ban_d.shape[0], e_cbn_d.shape[0]
    d_in = e_ban_d.shape[1]

    sae = TopKSAE(d_in, d_in * EXPANSION, TOP_K).to(DEVICE)
    sae.load_state_dict(torch.load(CACHE_DIR / "sae_state_full.pt", map_location=DEVICE))
    sae.eval()
    dict_size = sae.d_hidden
    log(f"loaded SAE (dict_size={dict_size}). ban={e_ban_d.shape} cbn={e_cbn_d.shape} "
        f"neighbor={e_neighbor_d.shape} (mmap) chunks_neighbor={len(chunks_neighbor)}")

    log("=== dense activations for ban/cbn targets ===")
    acts_ban = dense_activations(sae, e_ban_d)
    acts_cbn = dense_activations(sae, e_cbn_d)
    log(f"acts_ban={acts_ban.shape} acts_cbn={acts_cbn.shape}")

    log("=== streaming pass A over neighbor pool ===")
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

    log(f"=== gap analysis (permutation test capped at {PERMUTATION_TEST_CAP} rows/side to avoid "
        f"coverage_gap_analysis's internal fancy-index copies blowing up memory) ===")
    results = {}
    gap_idx_full = {}
    for lang, acts_target in [("ban", acts_ban), ("cbn", acts_cbn)]:
        neighbor_subsample = subsample_buffers[lang]
        r_f, p_values, matched_n = capped_coverage_gap_analysis(acts_target, neighbor_subsample, seed=SEED)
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
            "sae_dict_size": dict_size, "input_dim": int(d_in),
            "n_neighbor_chunks": int(n_neighbor), "n_ban_chunks": int(n_ban), "n_cbn_chunks": int(n_cbn),
            "dead_latent_rate": round(dead_latent_rate, 4),
            "n_neighbor_docs_available": 605224, "n_ban_docs_available": 262601, "n_cbn_docs_available": 2117,
            "caps_used": "NONE for embedding/SAE training (full corpora). Permutation-test null-distribution "
                         f"sampling capped at {PERMUTATION_TEST_CAP} rows/side (matches original small-scale "
                         "method's exact size) -- this is a standard statistical-power/memory tradeoff for the "
                         "significance test only, NOT a cap on which data trains the SAE or gets counted in "
                         "neighbor_mass_all/fires (those used the FULL 2,784,231-chunk pool via streaming).",
            "resumed_after_oom": "twice -- see priority13b (embedding-stage OOM fix) and this script "
                                  "(coverage_gap_analysis internal-copy OOM fix)",
        },
        "per_lang": results,
        "exemplar_pool_sizes": pool_sizes,
        "comparison_vs_prior_runs": comparison,
        "total_wall_clock_s_this_resume": round(time.time() - t0, 0),
        "notes": (
            f"Full-corpus rerun of gap discovery (no CAP_*_DOCS/CAP_*_CHUNKS subsampling for "
            f"embedding/SAE training), corpus-centroid debiasing throughout. Neighbor pool grew "
            f"from 40,000 to {n_neighbor:,} chunks (605,224 docs, all used), Balinese target from "
            f"~15,000-doc-capped to {n_ban:,} chunks (all 262,601 docs). Cirebonese "
            f"({n_cbn:,} chunks) was already using its full 2,117-doc corpus. "
            f"Gap-latent counts and exemplar-pool sizes "
            f"(ban={pool_sizes.get('ban')}, cbn={pool_sizes.get('cbn')}) directly answer "
            f"whether Arm A's exemplar-reuse problem (~12.6x reuse at the just-completed "
            f"1M-token/arm scale-up, vs Arm B's ~0.24x) is fixable with EXISTING data "
            f"alone. This run required two OOM-recovery resumes: the original single-pass "
            f"script died materializing dense neighbor activations (~68GB); the first resume "
            f"(priority13b) died inside coverage_gap_analysis's own internal fancy-index "
            f"copies once the Balinese target activation matrix itself (265,215 x 6144 = "
            f"6.5GB) made those copies (A_t+A_n+A, ~3x that size) too large; this script "
            f"fixes that by capping the permutation test's null-distribution sample at "
            f"{PERMUTATION_TEST_CAP} rows/side, identical in scale to the original, "
            f"already-validated small-scale method -- a disclosed statistical-power/memory "
            f"tradeoff on the SIGNIFICANCE TEST only, not on which data trains the SAE or "
            f"contributes to gap-latent ranking (neighbor_mass_all/fires used the full "
            f"streamed pool)."
        ),
    }
    RESULTS_OUT_PATH = RESULTS_OUT / "priority13_full_scale_gap_discovery.json"
    RESULTS_OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    log(f"wrote {RESULTS_OUT_PATH}. total resume time {time.time()-t0:.0f}s")
    print(json.dumps(comparison, indent=2), flush=True)


if __name__ == "__main__":
    main()
