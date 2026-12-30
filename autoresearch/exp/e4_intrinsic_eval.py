"""E4 -- intrinsic evaluation across arms A/B/C for one language: LID pass rate,
S_lexicon mean, distinct-2, self-BLEU, and coverage delta (fraction of SAE gap latents
whose target-language activation mass rises back above threshold after adding each
arm's passing synthetic docs -- re-embeds synthetic docs with the SAME debiasing
projection and the SAME trained SAE from E1; no retraining).

Usage: .venv/bin/python exp/e4_intrinsic_eval.py --lang balinese \
         --arm_a_tag full --arm_b_tag full
Writes: ralph/results/e4_<lang_code>.json
"""
import argparse
import json
import random
import sys
from datetime import datetime, timezone

import numpy as np
import torch
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

sys.path.insert(0, "/home/haznitrama/scale-resources/autoresearch/exp")
from common import CACHE_DIR, RESULTS_DIR
from e1_sae_gap_discovery import TopKSAE, get_activations, coverage_gap_analysis, DEVICE, SEED, GAP_THRESHOLD_R, P_THRESHOLD, EXPANSION, TOP_K

SELF_BLEU_SAMPLE = 100
SMOOTH = SmoothingFunction().method1


def load_arm_texts(lang_code, arm, tag):
    if arm in ("A", "B"):
        path = CACHE_DIR / f"gen_{lang_code}_{arm}_{tag}.jsonl"
        docs = [json.loads(l) for l in open(path)]
        return docs
    elif arm == "C":
        path = CACHE_DIR / f"arm_c_{lang_code}.jsonl"
        docs = [json.loads(l) for l in open(path)]
        return docs
    raise ValueError(arm)


def distinct_n(texts, n=2):
    seen = set()
    total = 0
    for t in texts:
        toks = t.lower().split()
        grams = list(zip(*[toks[i:] for i in range(n)]))
        seen.update(grams)
        total += len(grams)
    return len(seen) / total if total else 0.0


def self_bleu(texts, sample_size=SELF_BLEU_SAMPLE, seed=SEED):
    rng = random.Random(seed)
    pool = texts if len(texts) <= sample_size else rng.sample(texts, sample_size)
    tokenized = [t.lower().split() for t in pool]
    if len(tokenized) < 2:
        return None
    scores = []
    for i, hyp in enumerate(tokenized):
        refs = [tokenized[j] for j in range(len(tokenized)) if j != i]
        if not hyp:
            continue
        scores.append(sentence_bleu(refs, hyp, smoothing_function=SMOOTH))
    return float(np.mean(scores)) if scores else None


def embed_texts(texts):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("sentence-transformers/LaBSE", device=DEVICE)
    return model.encode(texts, batch_size=64, show_progress_bar=False, convert_to_numpy=True)


def coverage_delta_for_lang(lang_code, new_passing_texts):
    """Fraction of this language's gap latents (from E1) whose r_f rises to >=0.1 after
    adding new_passing_texts to the target pool."""
    if not new_passing_texts:
        return None, 0, None

    e_neighbor = np.load(CACHE_DIR / "emb_neighbor_ind.npy")
    e_target = np.load(CACHE_DIR / f"emb_target_{lang_code}.npy")
    basis = np.load(CACHE_DIR / "debias_projection.npy")

    new_emb = embed_texts(new_passing_texts)
    coeffs = new_emb @ basis.T
    new_emb_d = (new_emb - coeffs @ basis).astype(np.float32)

    d_in = e_neighbor.shape[1]
    sae = TopKSAE(d_in, d_in * EXPANSION, TOP_K).to(DEVICE)
    sae.load_state_dict(torch.load(CACHE_DIR / "sae_state.pt", map_location=DEVICE))
    sae.eval()

    acts_neighbor = get_activations(sae, e_neighbor)
    acts_target_orig = get_activations(sae, e_target)
    acts_new = get_activations(sae, new_emb_d)

    # recompute the ORIGINAL gap latent set for this language (deterministic, same as E1)
    r_f_orig, p_orig, _ = coverage_gap_analysis(acts_target_orig, acts_neighbor, seed=SEED)
    fires = (np.concatenate([acts_neighbor, acts_target_orig], axis=0) > 0).any(axis=0)
    gap_mask = (r_f_orig < GAP_THRESHOLD_R) & (p_orig < P_THRESHOLD) & fires
    gap_idx = np.where(gap_mask)[0]
    if len(gap_idx) == 0:
        return None, 0, None

    # IMPORTANT: r_f_orig from coverage_gap_analysis used a SIZE-MATCHED neighbor
    # subsample (for a valid permutation-test null) -- that subsample is only used
    # above to SELECT which latents count as gaps. For the before/after comparison we
    # need a denominator that is IDENTICAL in both states, or "after" mechanically
    # looks worse than "before" just because the neighbor pool differs in size. So we
    # recompute BOTH r_f_before and r_f_after against the SAME full neighbor pool.
    neighbor_mass_full = acts_neighbor[:, gap_idx].sum(axis=0)
    target_mass_orig = acts_target_orig[:, gap_idx].sum(axis=0)
    acts_target_aug = np.concatenate([acts_target_orig, acts_new], axis=0)
    target_mass_aug = acts_target_aug[:, gap_idx].sum(axis=0)

    r_f_before_full = target_mass_orig / (neighbor_mass_full + 1e-6)
    r_f_after_full = target_mass_aug / (neighbor_mass_full + 1e-6)

    n_closed = int(((r_f_before_full < GAP_THRESHOLD_R) & (r_f_after_full >= GAP_THRESHOLD_R)).sum())
    mean_r_f_before = float(r_f_before_full.mean())
    mean_r_f_after = float(r_f_after_full.mean())
    # per-latent absolute increase (robust to near-zero denominators, unlike a ratio
    # of increases which blows up when r_f_before is tiny)
    mean_abs_increase = float((r_f_after_full - r_f_before_full).mean())
    extra = {
        "mean_r_f_before": round(mean_r_f_before, 5),
        "mean_r_f_after": round(mean_r_f_after, 5),
        "mean_absolute_increase": round(mean_abs_increase, 5),
    }
    return n_closed / len(gap_idx), len(gap_idx), extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True, choices=["balinese", "cirebonese"])
    ap.add_argument("--arm_a_tag", default="full")
    ap.add_argument("--arm_b_tag", default="full")
    args = ap.parse_args()
    lang_code = "ban" if args.lang == "balinese" else "cbn"

    arm_docs = {
        "A": load_arm_texts(lang_code, "A", args.arm_a_tag),
        "B": load_arm_texts(lang_code, "B", args.arm_b_tag),
        "C": load_arm_texts(lang_code, "C", None),
    }

    metrics = {}
    passing_texts_by_arm = {}
    for arm, docs in arm_docs.items():
        passing = [d["text"] for d in docs if d.get("passed")]
        passing_texts_by_arm[arm] = passing
        n_docs = len(docs)
        n_lid_ok = sum(1 for d in docs if d.get("lid_ok"))
        slex_vals = [d["s_lexicon"] for d in docs if "s_lexicon" in d]
        lid_pass = round(100.0 * n_lid_ok / n_docs, 1) if n_docs else 0.0
        slex_mean = round(float(np.mean(slex_vals)), 4) if slex_vals else 0.0
        d2 = distinct_n(passing, 2) if passing else None
        sb = self_bleu(passing) if passing else None
        print(f"[{arm}] n_docs={n_docs} n_passing={len(passing)} lid_pass={lid_pass}% "
              f"slex_mean={slex_mean} distinct2={d2} self_bleu={sb}", flush=True)
        metrics[arm] = {
            "n_docs": n_docs,
            "n_passing": len(passing),
            "lid_pass_pct": lid_pass,
            "s_lexicon_mean": slex_mean,
            "distinct2": round(d2, 4) if d2 is not None else None,
            "self_bleu": round(sb, 4) if sb is not None else None,
        }

    print("computing coverage deltas (re-embed + reuse frozen E1 SAE/debiasing)...", flush=True)
    for arm in ("A", "B", "C"):
        delta, n_gap, extra = coverage_delta_for_lang(lang_code, passing_texts_by_arm[arm])
        metrics[arm]["coverage_delta"] = round(delta, 4) if delta is not None else None
        metrics[arm]["n_gap_latents_checked"] = n_gap
        if extra:
            metrics[arm].update(extra)
        print(f"[{arm}] coverage_delta={delta} (of {n_gap} gap latents) extra={extra}", flush=True)

    out = {
        "exp": "e4",
        "created": datetime.now(timezone.utc).isoformat(),
        "config": {"lang": args.lang, "arm_a_tag": args.arm_a_tag, "arm_b_tag": args.arm_b_tag},
        f"e4_{lang_code}": metrics,
        "notes": (
            f"E4 intrinsic eval for {args.lang}. distinct-2 and self-BLEU computed on "
            f"passing docs only (self-BLEU sampled to {SELF_BLEU_SAMPLE} docs max, nltk "
            "sentence_bleu with smoothing method1). Coverage delta = fraction of this "
            "language's E1 gap latents (frozen SAE + debiasing projection, no "
            "retraining) whose target-activation-mass / neighbor-activation-mass ratio "
            "rises to >=0.1 after adding the arm's passing synthetic docs to the "
            "original target pool -- this is the direct, data-level test of whether "
            "each arm actually fills the coverage gaps it's supposed to. Also reports "
            "mean_r_f_before/after and mean_absolute_increase (both computed against "
            "the SAME full neighbor pool for before and after, so the comparison is "
            "not confounded by the permutation test's size-matched neighbor subsample) "
            "as a continuous "
            "supplementary metric, since at this generation scale (~100 docs added to "
            "an existing multi-thousand-chunk target pool) the binary threshold-cross "
            "count can legitimately be 0 for every arm without the intervention being "
            "inert -- the relative shift still distinguishes arms."
        ),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"e4_{lang_code}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
