"""Phase 2/3 E14, candidate 1 -- validate the EXISTING models/discriminator_balinese.pkl
(intfloat/multilingual-e5-base embeddings + LogisticRegression) actually separates
HQ Balinese text from Phase-1 LLM-generated synthetic text, before trusting its scores
as a linguistic-quality-gate candidate (PLAN3.md note 1).

Provenance (found via merge.sh, scripts/train_discriminator.py itself no longer exists
in the repo): trained with --human dataset/cpt/bali_hq_200k/ --synthetic
metrics/cache/balinese/{translations_clean,bali_cpt_705k_clean}.jsonl. Label semantics
(which of classes_ [0,1] means "human"/HQ) are NOT documented anywhere recoverable --
determined empirically here rather than guessed.

Usage: .venv/bin/python exp/e14_discriminator_check.py
Writes: ralph/results/e14_discriminator_check.json
"""
import json
import random
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
import torch
from datasets import load_from_disk

sys.path.insert(0, "/home/haznitrama/scale-resources/autoresearch/exp")
from common import CACHE_DIR, RESULTS_DIR, REPO_ROOT

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42
N_PER_GROUP = 150

_model = None


def get_e5():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer("intfloat/multilingual-e5-base", device=DEVICE)
    return _model


def embed(texts, prefix):
    model = get_e5()
    prefixed = [f"{prefix}{t}" for t in texts] if prefix else list(texts)
    return model.encode(prefixed, batch_size=32, show_progress_bar=False,
                         convert_to_numpy=True, normalize_embeddings=True)


def load_hq_sample(n, seed=SEED):
    ds = load_from_disk(str(REPO_ROOT / "dataset/bali_hq/all_bali_hq_dedup"))
    rng = random.Random(seed)
    idx = rng.sample(range(len(ds)), min(n, len(ds)))
    return [ds[i]["text"][:800] for i in idx if ds[i]["text"] and ds[i]["text"].strip()]


def load_phase1_synthetic_sample(n, seed=SEED):
    """Pool Phase 1's Arm A (pilot) + Arm B (full) generated Balinese docs (passed=True
    only, i.e. what actually made it through the LID+S_lexicon filter) as the
    'synthetic' comparison group."""
    texts = []
    for fname in ("gen_ban_A_pilot.jsonl", "gen_ban_B_full.jsonl"):
        path = CACHE_DIR / fname
        if not path.exists():
            continue
        for line in open(path):
            d = json.loads(line)
            if d.get("passed") and d.get("text"):
                texts.append(d["text"])
    rng = random.Random(seed)
    if len(texts) > n:
        texts = rng.sample(texts, n)
    return texts


def evaluate_prefix(clf, hq_texts, synth_texts, prefix_label, prefix_str):
    hq_emb = embed(hq_texts, prefix_str)
    synth_emb = embed(synth_texts, prefix_str)
    hq_probs = clf.predict_proba(hq_emb)[:, 1]  # P(class=1)
    synth_probs = clf.predict_proba(synth_emb)[:, 1]
    hq_mean, synth_mean = float(hq_probs.mean()), float(synth_probs.mean())
    # figure out which class(0 or 1) corresponds to "human"/HQ empirically
    hq_is_class1 = hq_mean > synth_mean
    separation = abs(hq_mean - synth_mean)
    # simple accuracy if we call whichever class is more common in each group "correct"
    hq_pred_label = 1 if hq_is_class1 else 0
    synth_pred_label = 1 - hq_pred_label
    hq_acc = float(((hq_probs >= 0.5).astype(int) == hq_pred_label).mean())
    synth_acc = float(((synth_probs >= 0.5).astype(int) == synth_pred_label).mean())
    return {
        "prefix": prefix_label,
        "hq_mean_p_class1": round(hq_mean, 4),
        "synth_mean_p_class1": round(synth_mean, 4),
        "separation": round(separation, 4),
        "inferred_hq_class": 1 if hq_is_class1 else 0,
        "hq_group_accuracy": round(hq_acc, 4),
        "synth_group_accuracy": round(synth_acc, 4),
        "mean_group_accuracy": round((hq_acc + synth_acc) / 2, 4),
    }


def main():
    obj = joblib.load(str(REPO_ROOT / "models/discriminator_balinese.pkl"))
    clf = obj["model"]
    print(f"loaded discriminator: encoder={obj['encoder']}, config={obj['config']}, classes_={clf.classes_}", flush=True)

    hq_texts = load_hq_sample(N_PER_GROUP)
    synth_texts = load_phase1_synthetic_sample(N_PER_GROUP)
    print(f"hq n={len(hq_texts)}, synthetic n={len(synth_texts)}", flush=True)

    results = []
    for label, prefix in [("no_prefix", ""), ("query_prefix", "query: "), ("passage_prefix", "passage: ")]:
        r = evaluate_prefix(clf, hq_texts, synth_texts, label, prefix)
        print(json.dumps(r, indent=2), flush=True)
        results.append(r)

    best = max(results, key=lambda r: r["mean_group_accuracy"])

    out = {
        "exp": "e14_discriminator",
        "created": datetime.now(timezone.utc).isoformat(),
        "config": {
            "discriminator_path": "models/discriminator_balinese.pkl",
            "discriminator_provenance": (
                "scripts.train_discriminator --lang balinese --human "
                "dataset/cpt/bali_hq_200k/ --synthetic "
                "metrics/cache/balinese/{translations_clean,bali_cpt_705k_clean}.jsonl "
                "(found via merge.sh; scripts/train_discriminator.py no longer exists "
                "in the repo, so this is the only recoverable provenance record)"
            ),
            "n_hq": len(hq_texts),
            "n_synthetic": len(synth_texts),
            "synthetic_source": "Phase 1 Arm A (pilot) + Arm B (full) Balinese generations, passed=True only",
        },
        "e14_discriminator": {
            "best_prefix": best["prefix"],
            "best_separation": best["separation"],
            "best_mean_group_accuracy": best["mean_group_accuracy"],
            "inferred_hq_class": best["inferred_hq_class"],
        },
        "all_prefix_results": results,
        "notes": (
            "Validates whether models/discriminator_balinese.pkl (e5 embeddings + "
            "LogisticRegression, trained on prior-workspace HQ vs. machine-translated-"
            "synthetic data) also separates Phase-1-generated LLM synthetic Balinese "
            f"text from HQ text, tested across 3 e5 prompt-prefix conventions since the "
            "original training prefix convention is not recoverable from the saved "
            f"artifact. Best: {best['prefix']}, mean group accuracy "
            f"{best['mean_group_accuracy']} (0.5 = no separation, 1.0 = perfect). "
            "This determines whether the discriminator is reusable as-is for a "
            "linguistic-quality gate on THIS project's synthetic text (trained on a "
            "different, machine-translation-era synthetic distribution) or whether it "
            "would need retraining on Phase-1/2-generated text specifically to be "
            "trustworthy here."
        ),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "e14_discriminator_check.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("wrote ralph/results/e14_discriminator_check.json")


if __name__ == "__main__":
    main()
