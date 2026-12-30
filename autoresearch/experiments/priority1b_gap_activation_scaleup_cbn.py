"""Cirebonese counterpart of priority1b_gap_activation_scaleup.py: recompute the
per-document gap-latent activation check on this run's scaled-up Cirebonese Arm A/B
data (400 docs/arm: 100-doc pilot + 300 new docs, tag 'more1').

Writes: autoresearch/experiments/results/priority1b_gap_activation_scaleup_cbn.json
"""
import json
import sys
from datetime import datetime, timezone

import numpy as np
import torch

sys.path.insert(0, "/home/haznitrama/scale-resources/autoresearch/exp")
from common import CACHE_DIR
from e1_sae_gap_discovery import (
    TopKSAE, get_activations, coverage_gap_analysis, DEVICE, SEED,
    GAP_THRESHOLD_R, P_THRESHOLD, EXPANSION, TOP_K,
)

RESULTS_OUT = CACHE_DIR.parent.parent / "experiments" / "results"
RESULTS_OUT.mkdir(parents=True, exist_ok=True)

_labse = None


def get_labse():
    global _labse
    if _labse is None:
        from sentence_transformers import SentenceTransformer
        _labse = SentenceTransformer("sentence-transformers/LaBSE", device=DEVICE)
    return _labse


def embed_and_debias(texts, basis):
    if not texts:
        return np.zeros((0, basis.shape[1]), dtype=np.float32)
    model = get_labse()
    emb = model.encode(texts, batch_size=64, show_progress_bar=False, convert_to_numpy=True)
    coeffs = emb @ basis.T
    return (emb - coeffs @ basis).astype(np.float32)


def load_passing_texts(path):
    docs = [json.loads(l) for l in open(path)]
    return [d["text"] for d in docs if d.get("passed")]


def per_doc_gap_stats(acts_docs, gap_idx):
    if acts_docs.shape[0] == 0 or len(gap_idx) == 0:
        return np.array([]), np.array([])
    sub = acts_docs[:, gap_idx]
    n_fired = (sub > 0).sum(axis=1)
    mass = sub.sum(axis=1)
    return n_fired, mass


def main():
    basis = np.load(CACHE_DIR / "debias_projection.npy")
    e_neighbor = np.load(CACHE_DIR / "emb_neighbor_ind.npy")
    e_target = np.load(CACHE_DIR / "emb_target_cbn.npy")
    d_in = e_neighbor.shape[1]
    sae = TopKSAE(d_in, d_in * EXPANSION, TOP_K).to(DEVICE)
    sae.load_state_dict(torch.load(CACHE_DIR / "sae_state.pt", map_location=DEVICE))
    sae.eval()

    acts_neighbor = get_activations(sae, e_neighbor)
    acts_target = get_activations(sae, e_target)
    fires = (np.concatenate([acts_neighbor, acts_target], axis=0) > 0).any(axis=0)
    r_f, p_values, _ = coverage_gap_analysis(acts_target, acts_neighbor, seed=SEED)
    gap_mask = (r_f < GAP_THRESHOLD_R) & (p_values < P_THRESHOLD) & fires
    gap_idx = np.where(gap_mask)[0]
    n_gap = len(gap_idx)
    print(f"n_gap_latents (cbn)={n_gap}", flush=True)

    arm_paths = {
        "A": CACHE_DIR / "gen_cbn_A_combined_scaleup.jsonl",
        "B": CACHE_DIR / "gen_cbn_B_combined_scaleup.jsonl",
        "C": CACHE_DIR / "arm_c_cbn.jsonl",
    }
    stats = {}
    for arm, path in arm_paths.items():
        texts = load_passing_texts(path)
        emb_d = embed_and_debias(texts, basis)
        acts_docs = get_activations(sae, emb_d) if emb_d.shape[0] else np.zeros((0, sae.d_hidden))
        n_fired, mass = per_doc_gap_stats(acts_docs, gap_idx)
        stats[arm] = {
            "n_docs": len(texts),
            "mean_gap_latents_fired_per_doc": round(float(n_fired.mean()), 3) if len(n_fired) else None,
            "std_gap_latents_fired_per_doc": round(float(n_fired.std()), 3) if len(n_fired) else None,
            "mean_gap_activation_mass_per_doc": round(float(mass.mean()), 5) if len(mass) else None,
        }
        print(f"[{arm}] n_docs={len(texts)} mean_fired={stats[arm]['mean_gap_latents_fired_per_doc']} "
              f"(+/-{stats[arm]['std_gap_latents_fired_per_doc']}) mean_mass={stats[arm]['mean_gap_activation_mass_per_doc']}", flush=True)

    out = {
        "exp": "priority1b_gap_activation_scaleup_cbn",
        "created": datetime.now(timezone.utc).isoformat(),
        "lang": "cirebonese",
        "n_gap_latents": int(n_gap),
        "arms": stats,
        "notes": (
            "Cirebonese counterpart of priority1b_gap_activation_scaleup.json, "
            "recomputed on this run's scaled-up Arm A/B data (400 docs/arm: 100-doc "
            "pilot + 300 new docs, tag 'more1'). Arm C unchanged (19 docs). Same "
            "frozen SAE / debiasing projection / gap-latent index set as the "
            "pilot-scale check (no retraining)."
        ),
    }
    (RESULTS_OUT / "priority1b_gap_activation_scaleup_cbn.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("wrote priority1b_gap_activation_scaleup_cbn.json", flush=True)


if __name__ == "__main__":
    main()
