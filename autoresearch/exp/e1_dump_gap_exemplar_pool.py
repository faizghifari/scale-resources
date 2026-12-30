"""Small follow-up to e1_sae_gap_discovery.py: the main script only saves exemplars
for the top 15 gap latents per language (enough for G1 auto-labeling). E2 generation
needs a bigger, deduped pool of (exemplar text, source gap latent) pairs to sample
from without excessive reuse of the same source text. This script reloads the trained
SAE + cached embeddings, recomputes gap latent indices deterministically (same code,
same seed => identical result to e1_sae_gap_discovery.py), and dumps a flat deduped
exemplar pool per language.

Writes: exp/cache/gap_exemplar_pool_ban.json, gap_exemplar_pool_cbn.json
        (list of {"text":..., "latent": int, "activation": float})
"""
import json
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/haznitrama/scale-resources/autoresearch/exp")
from common import CACHE_DIR
from e1_sae_gap_discovery import TopKSAE, get_activations, coverage_gap_analysis, DEVICE, SEED, GAP_THRESHOLD_R, P_THRESHOLD, EXPANSION, TOP_K

N_EXEMPLARS_PER_LATENT = 10
MAX_POOL_SIZE = 3000


def main():
    e_neighbor = np.load(CACHE_DIR / "emb_neighbor_ind.npy")
    e_ban = np.load(CACHE_DIR / "emb_target_ban.npy")
    e_cbn = np.load(CACHE_DIR / "emb_target_cbn.npy")
    chunks_neighbor = json.loads((CACHE_DIR / "chunks_neighbor_ind.json").read_text())

    d_in = e_neighbor.shape[1]
    sae = TopKSAE(d_in, d_in * EXPANSION, TOP_K).to(DEVICE)
    sae.load_state_dict(torch.load(CACHE_DIR / "sae_state.pt", map_location=DEVICE))
    sae.eval()

    acts_neighbor = get_activations(sae, e_neighbor)
    acts_ban = get_activations(sae, e_ban)
    acts_cbn = get_activations(sae, e_cbn)
    all_acts = np.concatenate([acts_neighbor, acts_ban, acts_cbn], axis=0)
    fires = (all_acts > 0).any(axis=0)

    neighbor_mass_all = acts_neighbor.sum(axis=0)

    for lang, acts_target in [("ban", acts_ban), ("cbn", acts_cbn)]:
        r_f, p_values, matched_n = coverage_gap_analysis(acts_target, acts_neighbor, seed=SEED)
        gap_mask = (r_f < GAP_THRESHOLD_R) & (p_values < P_THRESHOLD) & fires
        gap_idx = np.where(gap_mask)[0]
        gap_idx_sorted = gap_idx[np.argsort(-neighbor_mass_all[gap_idx])]
        print(f"[{lang}] n_gap_latents={len(gap_idx)}", flush=True)

        seen_texts = set()
        pool = []
        for li in gap_idx_sorted:
            col = acts_neighbor[:, li]
            top_idx = np.argsort(-col)[:N_EXEMPLARS_PER_LATENT]
            for i in top_idx:
                if col[i] <= 0:
                    continue
                text = chunks_neighbor[i]
                if text in seen_texts:
                    continue
                seen_texts.add(text)
                pool.append({"text": text, "latent": int(li), "activation": float(col[i])})
                if len(pool) >= MAX_POOL_SIZE:
                    break
            if len(pool) >= MAX_POOL_SIZE:
                break
        print(f"[{lang}] exemplar pool size (deduped) = {len(pool)}", flush=True)
        (CACHE_DIR / f"gap_exemplar_pool_{lang}.json").write_text(json.dumps(pool, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
