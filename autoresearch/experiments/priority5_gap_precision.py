"""Per-latent gap-targeting PRECISION check, requested after the addendum's Section 3.2
metric was found to only measure BREADTH (how many of the language's gap latents fire
per doc, in aggregate) not PRECISION (does a doc generated to target gap latent L
actually activate latent L specifically).

Arm A's generation records a definite intended target latent per document
(exp/e2_generate.py's `latent` field, sourced from gap_exemplar_pool_{lang}.json,
threaded into every gen_{lang}_A_*.jsonl record). This script re-embeds each passing
Arm-A document through the frozen LaBSE -> debias -> SAE pipeline (no retraining) and
checks whether the SAE activation at the doc's own intended latent index is nonzero.

Baseline for comparison: if a doc's activations were unrelated to its intended latent,
the chance the intended latent fires by coincidence is well-approximated by the average
per-latent fire rate across all gap latents, i.e. (mean gap latents fired/doc) / n_gap
-- exactly the "Fired as % of gaps" figure already in
priority1b_gap_activation_scaleup(.json)/_cbn.json. Comparing measured precision against
this baseline answers: does gap-guided generation land preferentially on its OWN
intended latent, above and beyond just touching more gap latents overall?

Writes: autoresearch/experiments/results/priority5_gap_precision_{ban,cbn}.json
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


def load_arm_a_docs(path):
    docs = [json.loads(l) for l in open(path)]
    return [(d["text"], d["latent"]) for d in docs if d.get("passed")]


def run_lang(lang, emb_target_file, gen_path):
    basis = np.load(CACHE_DIR / "debias_projection.npy")
    e_neighbor = np.load(CACHE_DIR / "emb_neighbor_ind.npy")
    e_target = np.load(CACHE_DIR / emb_target_file)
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
    print(f"[{lang}] n_gap_latents={n_gap}", flush=True)

    pairs = load_arm_a_docs(gen_path)
    texts = [t for t, _ in pairs]
    latents = np.array([l for _, l in pairs])
    emb_d = embed_and_debias(texts, basis)
    acts_docs = get_activations(sae, emb_d) if emb_d.shape[0] else np.zeros((0, sae.d_hidden))

    n_docs = len(texts)
    own_latent_acts = acts_docs[np.arange(n_docs), latents]
    own_fired = (own_latent_acts > 0)
    precision = float(own_fired.mean()) if n_docs else None

    gap_idx_set = set(gap_idx.tolist())
    is_own_a_gap = np.array([l in gap_idx_set for l in latents])
    n_own_is_gap = int(is_own_a_gap.sum())

    sub = acts_docs[:, gap_idx]
    n_fired_any = (sub > 0).sum(axis=1)
    mean_fired_any = float(n_fired_any.mean()) if n_docs else None
    baseline_rate = mean_fired_any / n_gap if n_gap else None

    ranks = []
    for i in range(n_docs):
        row = acts_docs[i, gap_idx]
        own_val = acts_docs[i, latents[i]]
        if own_val <= 0:
            continue
        rank = int((row > own_val).sum()) + 1
        ranks.append(rank)
    mean_rank_when_fired = float(np.mean(ranks)) if ranks else None

    out = {
        "exp": "priority5_gap_precision",
        "created": datetime.now(timezone.utc).isoformat(),
        "lang": lang,
        "n_gap_latents": int(n_gap),
        "n_docs": n_docs,
        "n_docs_whose_own_target_is_itself_a_gap_latent": n_own_is_gap,
        "precision_own_intended_latent_fires": round(precision, 4) if precision is not None else None,
        "baseline_rate_any_random_gap_latent_fires": round(baseline_rate, 4) if baseline_rate is not None else None,
        "precision_over_baseline_ratio": round(precision / baseline_rate, 2) if (precision and baseline_rate) else None,
        "mean_gap_latents_fired_per_doc_any": round(mean_fired_any, 3) if mean_fired_any is not None else None,
        "mean_rank_of_own_latent_among_fired_gap_latents_when_it_fires": round(mean_rank_when_fired, 2) if mean_rank_when_fired is not None else None,
        "notes": (
            "precision_own_intended_latent_fires = fraction of Arm-A docs where the "
            "SAE activation at the doc's OWN recorded target-latent index (exp/e2_generate.py's "
            "`latent` field, the gap latent whose top-exemplar the doc was generated from) is "
            "nonzero after re-embedding the generated text and passing it through the frozen "
            "LaBSE->debias->SAE pipeline. baseline_rate is the chance any single gap latent "
            "fires by coincidence, estimated as (mean gap latents fired/doc, any) / n_gap_latents "
            "-- i.e. exactly the 'fired as % of gaps' figure already reported in "
            "priority1b_gap_activation_scaleup(.json)/_cbn.json. "
            "n_docs_whose_own_target_is_itself_a_gap_latent should equal n_docs if every doc's "
            "intended latent index is itself in the gap set; if lower, some docs' target latents "
            "did not survive the (deterministic, re-derived) gap criterion this run and precision "
            "for those docs is evaluated against a latent that is not itself flagged gap, but is "
            "still reported since e2_generate.py conditioned generation on it regardless."
        ),
    }
    fname = f"priority5_gap_precision_{lang}.json"
    (RESULTS_OUT / fname).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"[{lang}] n_docs={n_docs} precision={out['precision_own_intended_latent_fires']} "
          f"baseline={out['baseline_rate_any_random_gap_latent_fires']} "
          f"ratio={out['precision_over_baseline_ratio']}x "
          f"mean_rank_when_fired={out['mean_rank_of_own_latent_among_fired_gap_latents_when_it_fires']}", flush=True)
    print(f"wrote {fname}", flush=True)


def main():
    run_lang("balinese", "emb_target_ban.npy", CACHE_DIR / "gen_ban_A_combined_scaleup.jsonl")
    run_lang("cirebonese", "emb_target_cbn.npy", CACHE_DIR / "gen_cbn_A_combined_scaleup.jsonl")


if __name__ == "__main__":
    main()
