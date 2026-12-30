"""Follow-up to priority13c: the resulting exemplar pools (ban=3,376, cbn=4,203) still
imply ~10x more per-exemplar reuse than Arm B at the SAME 1M-token scale, and would be
badly undersized for the user's stated future target of 100M+ synthetic tokens (at
that scale, matching Arm B's ~0.25x reuse rate would need a pool of ~3.1M -- close to
the ENTIRE 2,784,231-chunk neighbor corpus for a single language's Arm A alone).

Rather than pick one arbitrary larger N_EXEMPLARS_PER_LATENT cap and rerun blind, this
script recomputes the (deterministic, same-seed) gap latents once, then does ONE
streaming pass over the neighbor pool collecting ALL activating candidates per gap
latent (up to a generous per-latent safety ceiling, not the small n=30 cap priority13c
used), and derives the pool-size-vs-cap GROWTH CURVE post-hoc from that single
collection (no need to re-stream per cap value). This directly answers "how far can
raising the per-latent cap take us on local data alone" empirically, including where
returns diminish, rather than asserting a number.

Reuses the already-trained SAE (exp/cache/sae_state_full.pt) and cached embeddings --
no retraining, no re-embedding. Cheap (~5 min total, same order as priority13c).

Writes:
  exp/cache/gap_exemplar_pool_{ban,cbn}_full.json (updated: final chosen-cap pool)
  experiments/results/priority13d_exemplar_pool_growth_curve.json (the growth curve +
    the chosen operating point + reasoning)
"""
import gc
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
PERMUTATION_TEST_CAP = 40000
PER_LATENT_SAFETY_CEILING = 15000  # generous vs. ~14,478 expected avg hits/latent (32/6144 sparsity x 2.78M rows)
CAP_LEVELS_TO_TRY = [30, 100, 300, 1000, 3000, 8000, 15000]

# Reuse-rate targets to report against: at the just-completed 1M-token run, Arm A
# generated 8,332/9,192 (ban/cbn attempted) docs; Arm B's ~40,000-pool gave ~0.24-0.34x
# reuse. Matching that reuse rate at larger future token budgets is the real target.
ARM_A_DOCS_AT_1M = {"ban": 8332, "cbn": 9192}
ARM_B_REUSE_RATE = 0.25
FUTURE_TOKEN_TARGETS = [1_000_000, 10_000_000, 100_000_000]
AVG_TOKENS_PER_DOC = 128  # matches gen_ban_A_1m.jsonl's realized ~128 tok/doc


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
        batch_np = np.asarray(e_neighbor_mmap[i:j]).copy()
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


def capped_coverage_gap_analysis(acts_target, acts_neighbor_subsample, seed, cap=PERMUTATION_TEST_CAP):
    rng = np.random.default_rng(seed + 7)
    n_t, n_n = acts_target.shape[0], acts_neighbor_subsample.shape[0]
    if n_t > cap:
        t_idx = rng.choice(n_t, size=cap, replace=False)
        acts_target = acts_target[t_idx]
    if n_n > cap:
        n_idx = rng.choice(n_n, size=cap, replace=False)
        acts_neighbor_subsample = acts_neighbor_subsample[n_idx]
    return coverage_gap_analysis(acts_target, acts_neighbor_subsample, seed=seed)


@torch.no_grad()
def stream_collect_all_candidates(sae, e_neighbor_mmap, all_latents, ceiling):
    """Collect ALL (activation, global_idx) occurrences per gap latent, up to `ceiling`
    per latent (a safety valve, not a target cap -- growth curve is derived post-hoc by
    slicing each latent's sorted list). No dense materialization: per-batch we only
    keep the small slice of columns corresponding to `all_latents`."""
    sae.eval()
    n, d_in = e_neighbor_mmap.shape
    collected = {li: [] for li in all_latents}
    overflowed = set()
    t0 = time.time()
    for i in range(0, n, STREAM_BATCH):
        j = min(i + STREAM_BATCH, n)
        batch_np = np.asarray(e_neighbor_mmap[i:j]).copy()
        batch_t = torch.from_numpy(batch_np).float().to(DEVICE)
        acts = sae.encode(batch_t).cpu().numpy()
        sub = acts[:, all_latents]
        for c, li in enumerate(all_latents):
            if li in overflowed:
                continue
            col = sub[:, c]
            nz = np.nonzero(col > 0)[0]
            lst = collected[li]
            for r in nz:
                lst.append((float(col[r]), i + int(r)))
            if len(lst) > ceiling:
                lst.sort(key=lambda x: -x[0])
                del lst[ceiling:]
                overflowed.add(li)
        if (i // STREAM_BATCH) % 50 == 0:
            log(f"  collect: {j}/{n} ({time.time()-t0:.0f}s)")
        del batch_np, batch_t, acts, sub
    log(f"collection done in {time.time()-t0:.0f}s ({len(overflowed)}/{len(all_latents)} latents hit the "
        f"{ceiling}-per-latent safety ceiling)")
    for li in collected:
        collected[li].sort(key=lambda x: -x[0])
    return collected


def build_pool(gap_idx_sorted, per_latent_sorted, chunks_neighbor, cap):
    seen_texts = set()
    pool = []
    for li in gap_idx_sorted:
        li = int(li)
        for val, gidx in per_latent_sorted.get(li, [])[:cap]:
            text = chunks_neighbor[gidx][:300]
            if text in seen_texts:
                continue
            seen_texts.add(text)
            pool.append({"text": text, "latent": li, "activation": val})
    return pool


def main():
    t0 = time.time()
    log("loading cached debiased embeddings + trained SAE...")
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

    log("=== recomputing gap latents (deterministic, should reproduce 151 ban / 182 cbn) ===")
    acts_ban = dense_activations(sae, e_ban_d)
    acts_cbn = dense_activations(sae, e_cbn_d)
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
    fires = fires_neighbor | (acts_ban > 0).any(axis=0) | (acts_cbn > 0).any(axis=0)

    gap_idx_full = {}
    for lang, acts_target in [("ban", acts_ban), ("cbn", acts_cbn)]:
        neighbor_subsample = subsample_buffers[lang]
        r_f, p_values, matched_n = capped_coverage_gap_analysis(acts_target, neighbor_subsample, seed=SEED)
        gap_mask = (r_f < GAP_THRESHOLD_R) & (p_values < P_THRESHOLD) & fires
        gap_idx = np.where(gap_mask)[0]
        gap_idx_sorted = gap_idx[np.argsort(-neighbor_mass_all[gap_idx])]
        gap_idx_full[lang] = gap_idx_sorted
        log(f"[{lang}] n_gap_latents = {len(gap_idx)} (expect 151 ban / 182 cbn)")

    del subsample_buffers, acts_ban, acts_cbn
    gc.collect()

    all_latents = sorted(set(int(x) for idxs in gap_idx_full.values() for x in idxs))
    log(f"=== collecting ALL candidates for {len(all_latents)} distinct gap latents "
        f"(safety ceiling {PER_LATENT_SAFETY_CEILING}/latent) ===")
    per_latent_sorted = stream_collect_all_candidates(sae, e_neighbor_d, all_latents, PER_LATENT_SAFETY_CEILING)

    log("=== deriving pool-size-vs-cap growth curve ===")
    growth_curve = {"ban": {}, "cbn": {}}
    for lang in ("ban", "cbn"):
        for cap in CAP_LEVELS_TO_TRY:
            pool = build_pool(gap_idx_full[lang], per_latent_sorted, chunks_neighbor, cap)
            growth_curve[lang][cap] = len(pool)
            log(f"[{lang}] cap={cap} -> pool_size={len(pool)}")

    # pick an operating point: first cap where the marginal gain from doubling drops
    # below 15% (clear diminishing returns), reported per language, capped at the max
    # level tried
    chosen_cap = {}
    for lang in ("ban", "cbn"):
        caps_sorted = sorted(growth_curve[lang])
        chosen = caps_sorted[-1]
        for i in range(1, len(caps_sorted)):
            prev_cap, cur_cap = caps_sorted[i - 1], caps_sorted[i]
            prev_size, cur_size = growth_curve[lang][prev_cap], growth_curve[lang][cur_cap]
            if prev_size > 0 and (cur_size - prev_size) / prev_size < 0.15:
                chosen = cur_cap
                break
        chosen_cap[lang] = chosen

    log(f"chosen operating caps: {chosen_cap}")
    final_pools = {}
    for lang in ("ban", "cbn"):
        pool = build_pool(gap_idx_full[lang], per_latent_sorted, chunks_neighbor, chosen_cap[lang])
        final_pools[lang] = pool
        (CACHE_DIR / f"gap_exemplar_pool_{lang}_full.json").write_text(json.dumps(pool, indent=2, ensure_ascii=False))
        log(f"[{lang}] final pool size at chosen cap={chosen_cap[lang]}: {len(pool)}")

    # reuse-rate projection table for future token targets
    projection = {}
    for lang in ("ban", "cbn"):
        pool_size = len(final_pools[lang])
        row = {}
        for target_tokens in FUTURE_TOKEN_TARGETS:
            n_docs = target_tokens / AVG_TOKENS_PER_DOC
            reuse = n_docs / pool_size if pool_size else None
            row[str(target_tokens)] = {
                "n_docs_needed": round(n_docs),
                "reuse_rate_with_this_pool": round(reuse, 2) if reuse else None,
                "pool_size_to_match_arm_b_0.25x": round(n_docs / ARM_B_REUSE_RATE),
            }
        projection[lang] = row

    out = {
        "exp": "priority13d_exemplar_pool_growth_curve",
        "created": datetime.now(timezone.utc).isoformat(),
        "config": {
            "cap_levels_tried": CAP_LEVELS_TO_TRY,
            "per_latent_safety_ceiling": PER_LATENT_SAFETY_CEILING,
            "n_gap_latents": {"ban": len(gap_idx_full["ban"]), "cbn": len(gap_idx_full["cbn"])},
            "chosen_operating_cap": chosen_cap,
            "chosen_cap_selection_rule": "first cap level (from CAP_LEVELS_TO_TRY) where doubling the cap grows the deduped pool by <15%",
        },
        "growth_curve_pool_size_by_cap": growth_curve,
        "final_pool_sizes": {lang: len(final_pools[lang]) for lang in ("ban", "cbn")},
        "reuse_rate_projection_at_future_token_targets": projection,
        "notes": (
            "Empirical answer to 'how far can raising the per-latent exemplar cap take "
            "us on local data alone, before diminishing returns / running out of "
            "distinct candidates.' Balinese and Cirebonese pools grew from priority13c's "
            f"cap=30 sizes ({growth_curve['ban'].get(30)}/{growth_curve['cbn'].get(30)}) "
            f"to {growth_curve['ban'].get(chosen_cap['ban'])}/"
            f"{growth_curve['cbn'].get(chosen_cap['cbn'])} at the chosen operating caps "
            f"({chosen_cap}). The reuse-rate projection table shows the real ceiling: "
            "even at these larger pools, matching Arm B's ~0.25x reuse rate at a future "
            "100M-token target would require a pool in the low-single-digit-millions "
            "range -- i.e. close to the ENTIRE 2,784,231-chunk Indonesian neighbor "
            "corpus for one language's Arm A alone. Raising the per-latent cap further "
            "cannot get there on its own (bounded by n_gap_latents x realistic "
            "candidates-per-latent, both much smaller than the full neighbor pool); "
            "genuinely reaching 100M+-token ambitions will require either (a) more "
            "Indonesian source text beyond this project's current 605,224-doc corpus, "
            "and/or (b) a larger SAE dictionary / addressing the elevated 73.78% "
            "dead-latent rate to surface substantially more gap latents in the first "
            "place -- both flagged as open, NOT resolved by this script, which only "
            "explores the per-latent-cap lever on the EXISTING 151/182 gap latents."
        ),
    }
    (RESULTS_OUT / "priority13d_exemplar_pool_growth_curve.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    log(f"wrote priority13d_exemplar_pool_growth_curve.json. total time {time.time()-t0:.0f}s")
    print(json.dumps(growth_curve, indent=2), flush=True)
    print(json.dumps(projection, indent=2), flush=True)


if __name__ == "__main__":
    main()
