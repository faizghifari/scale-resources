"""Priority 7 (this run's addition): train models/discriminator_cirebonese.pkl, the
counterpart to models/discriminator_balinese.pkl that E14/E25's own findings flagged
as missing (report.md Section 17; synthetic_generation_findings.md Section 6.1).

User's explicit direction (LLM-judge idea rejected): since linguists widely treat
Cirebonese as a Javanese dialect, use JAVANESE as the "grammatically correct"
reference class instead of trying to build a from-scratch Cirebonese grammar
resource or an LLM-judge rubric. Concretely reuses a recipe already SKETCHED but
never executed in this repo -- merge.sh's (dead, scripts/train_discriminator.py no
longer exists) command:
  --human dataset/cpt/jav_cpt dataset/cpt/cbn_hq_2k
  --synthetic metrics/cache/cirebonese/{translations_clean,cbn_cpt_705k_clean}.jsonl
i.e. "human"/HQ = Javanese HQ corpus (729,250 rows, already LID-verified jav_latn,
prob=1.0) + the tiny native Cirebonese HQ corpus (2,105 docs); "synthetic" = the
PRIOR (pre-SAE-gap-project) topic+lexicon/machine-translation-era synthetic Cirebonese
data -- same negative-class convention as the Balinese discriminator, for recipe
parity.

Same encoder/model family as the Balinese discriminator (intfloat/multilingual-e5-base
+ LogisticRegression) so the two are directly comparable artifacts.

Validation mirrors exp/e14_discriminator_check.py exactly: after training/in-
distribution testing, the REAL test is whether this classifier also separates a
held-out HQ sample from THIS project's actual Arm A/B (E2/priority2) generated
Cirebonese synthetic docs -- a distribution it never saw during training, exactly
how E14 validated the Balinese artifact generalizes beyond its own training
distribution.

Writes:
  models/discriminator_cirebonese.pkl
  autoresearch/experiments/results/priority7_discriminator_cirebonese.json
"""
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import torch
from datasets import load_from_disk
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

sys.path.insert(0, "/home/haznitrama/scale-resources/autoresearch/exp")
from common import CACHE_DIR, REPO_ROOT

RESULTS_OUT = REPO_ROOT / "autoresearch" / "experiments" / "results"
RESULTS_OUT.mkdir(parents=True, exist_ok=True)
MODELS_DIR = REPO_ROOT / "models"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42
N_JAV = 13000
N_SYNTH = 15105  # matched to N_JAV + all of cbn_hq_2k (2105) for balanced classes
MAX_CHARS = 800

_model = None


def get_e5():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer("intfloat/multilingual-e5-base", device=DEVICE)
    return _model


def embed(texts, prefix=""):
    model = get_e5()
    prefixed = [f"{prefix}{t}" for t in texts] if prefix else list(texts)
    return model.encode(prefixed, batch_size=64, show_progress_bar=False,
                         convert_to_numpy=True, normalize_embeddings=True)


def load_jav_sample(n, seed=SEED):
    ds = load_from_disk(str(REPO_ROOT / "dataset/cpt/jav_cpt"))
    rng = random.Random(seed)
    idx = rng.sample(range(len(ds)), min(n, len(ds)))
    return [ds[i]["text"][:MAX_CHARS] for i in idx if ds[i]["text"] and ds[i]["text"].strip()]


def load_cbn_hq_all():
    ds = load_from_disk(str(REPO_ROOT / "dataset/cpt/cbn_hq_2k"))
    return [ds[i]["text"][:MAX_CHARS] for i in range(len(ds)) if ds[i]["text"] and ds[i]["text"].strip()]


def systematic_sample_jsonl(path, n):
    """Even-spread sample without a random-access seek pass: count lines once,
    then keep every k-th line while streaming (deterministic, reproducible)."""
    total = sum(1 for _ in open(path))
    k = max(1, total // n)
    out = []
    with open(path) as f:
        for i, line in enumerate(f):
            if i % k == 0:
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                t = d.get("text", "")
                if t and t.strip():
                    out.append(t[:MAX_CHARS])
            if len(out) >= n:
                break
    return out


def load_synthetic_sample(n, seed=SEED):
    half = n // 2
    a = systematic_sample_jsonl("/home/haznitrama/scale-resources/metrics/cache/cirebonese/translations_clean.jsonl", half)
    b = systematic_sample_jsonl("/home/haznitrama/scale-resources/metrics/cache/cirebonese/cbn_cpt_705k_clean.jsonl", n - half)
    texts = a + b
    random.Random(seed).shuffle(texts)
    return texts


def load_current_project_synthetic():
    """Arm A + Arm B combined-scaleup Cirebonese docs from THIS SAE-gap project
    (priority2 generation), passed=True only -- the real generalization test,
    distinct from the legacy translations_clean/cbn_cpt_705k training distribution."""
    texts = []
    for fname in ("gen_cbn_A_combined_scaleup.jsonl", "gen_cbn_B_combined_scaleup.jsonl"):
        path = CACHE_DIR / fname
        if not path.exists():
            continue
        for line in open(path):
            d = json.loads(line)
            if d.get("passed") and d.get("text"):
                texts.append(d["text"])
    return texts


def group_accuracy(clf, hq_texts, synth_texts, prefix=""):
    hq_emb = embed(hq_texts, prefix)
    synth_emb = embed(synth_texts, prefix)
    hq_probs = clf.predict_proba(hq_emb)[:, 1]
    synth_probs = clf.predict_proba(synth_emb)[:, 1]
    hq_mean, synth_mean = float(hq_probs.mean()), float(synth_probs.mean())
    hq_is_class1 = hq_mean > synth_mean
    hq_pred_label = 1 if hq_is_class1 else 0
    synth_pred_label = 1 - hq_pred_label
    hq_acc = float(((hq_probs >= 0.5).astype(int) == hq_pred_label).mean())
    synth_acc = float(((synth_probs >= 0.5).astype(int) == synth_pred_label).mean())
    return {
        "hq_mean_p_class1": round(hq_mean, 4), "synth_mean_p_class1": round(synth_mean, 4),
        "separation": round(abs(hq_mean - synth_mean), 4),
        "inferred_hq_class": hq_pred_label,
        "hq_group_accuracy": round(hq_acc, 4), "synth_group_accuracy": round(synth_acc, 4),
        "mean_group_accuracy": round((hq_acc + synth_acc) / 2, 4),
    }


def main():
    print("loading Javanese HQ sample...", flush=True)
    jav_texts = load_jav_sample(N_JAV)
    cbn_hq_texts = load_cbn_hq_all()
    print(f"jav n={len(jav_texts)}, cbn_hq n={len(cbn_hq_texts)}", flush=True)

    print("loading legacy synthetic Cirebonese sample...", flush=True)
    synth_texts = load_synthetic_sample(N_SYNTH)
    print(f"synthetic (training-negative) n={len(synth_texts)}", flush=True)

    # held out 15% of jav/cbn_hq/synth for in-distribution check, rest for training
    jav_tr, jav_te = train_test_split(jav_texts, test_size=0.15, random_state=SEED)
    cbn_tr, cbn_te = train_test_split(cbn_hq_texts, test_size=0.15, random_state=SEED)
    synth_tr, synth_te = train_test_split(synth_texts, test_size=0.15, random_state=SEED)

    hq_train = jav_tr + cbn_tr
    hq_test = jav_te + cbn_te
    print(f"train: hq={len(hq_train)} synth={len(synth_tr)} | test: hq={len(hq_test)} synth={len(synth_te)}", flush=True)

    print("embedding training set (intfloat/multilingual-e5-base, no prefix)...", flush=True)
    X_hq = embed(hq_train, "")
    X_synth = embed(synth_tr, "")
    X_train = np.concatenate([X_hq, X_synth], axis=0)
    y_train = np.array([1] * len(X_hq) + [0] * len(X_synth))  # 1 = human/HQ, matches discriminator_balinese.pkl's inferred convention

    clf = LogisticRegression(max_iter=2000, random_state=SEED)
    clf.fit(X_train, y_train)
    print(f"trained, classes_={clf.classes_}", flush=True)

    print("evaluating in-distribution held-out test set...", flush=True)
    in_dist = group_accuracy(clf, hq_test, synth_te, "")

    print("evaluating generalization to THIS project's Arm A/B Cirebonese synthetic docs...", flush=True)
    current_synth = load_current_project_synthetic()
    print(f"current-project synthetic n={len(current_synth)}", flush=True)
    generalization = group_accuracy(clf, hq_test, current_synth, "")

    obj = {"encoder": "intfloat/multilingual-e5-base", "model": clf,
           "config": {"lang": "cirebonese", "prefix": "", "hq_class_label": 1,
                      "human_sources": ["dataset/cpt/jav_cpt (Javanese, used as grammar/HQ proxy per linguistic dialect relationship)",
                                         "dataset/cpt/cbn_hq_2k (native Cirebonese HQ)"],
                      "synthetic_sources": ["metrics/cache/cirebonese/translations_clean.jsonl",
                                             "metrics/cache/cirebonese/cbn_cpt_705k_clean.jsonl"]}}
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, str(MODELS_DIR / "discriminator_cirebonese.pkl"))
    print(f"wrote {MODELS_DIR / 'discriminator_cirebonese.pkl'}", flush=True)

    out = {
        "exp": "priority7_discriminator_cirebonese",
        "created": datetime.now(timezone.utc).isoformat(),
        "config": {
            "encoder": "intfloat/multilingual-e5-base", "classifier": "LogisticRegression",
            "n_jav_total": len(jav_texts), "n_cbn_hq_total": len(cbn_hq_texts),
            "n_synthetic_legacy_total": len(synth_texts),
            "human_class_rationale": (
                "Cirebonese is widely classified by linguists as a dialect of Javanese; "
                "the native Cirebonese HQ corpus (cbn_hq_2k) is tiny (2,105 docs), too "
                "small alone to train a robust discriminator, so this run augments it "
                "with a large, already LID-verified (jav_latn, prob=1.0) Javanese HQ "
                "corpus (729,250 rows, dataset/cpt/jav_cpt) as the grammaticality "
                "reference, per user direction (explicit rejection of an LLM-judge "
                "approach). Mirrors a recipe already sketched but never executed in "
                "merge.sh (scripts/train_discriminator.py no longer exists in the repo)."
            ),
        },
        "priority7_discriminator_cirebonese": {
            "in_distribution_held_out": in_dist,
            "generalization_to_current_project_synthetic": generalization,
        },
        "notes": (
            f"In-distribution (held-out legacy synthetic vs. held-out Javanese+Cirebonese "
            f"HQ): mean_group_accuracy={in_dist['mean_group_accuracy']}. Generalization "
            f"(held-out HQ vs. THIS SAE-gap project's actual Arm A/B Cirebonese synthetic "
            f"docs, n={len(current_synth)}, a distribution never seen in training): "
            f"mean_group_accuracy={generalization['mean_group_accuracy']} -- this second "
            f"number is the one that matters for whether this discriminator is usable as "
            f"a filter addition to exp/e2_generate.py's Cirebonese pipeline (exactly how "
            f"E14 validated the Balinese discriminator's generalization, "
            f"ralph/results/e14_discriminator_check.json). Caveat carried over from "
            f"synthetic_generation_findings.md Section 6.1: this measures fit to a "
            f"Javanese-as-proxy HQ distribution, not verified native-Cirebonese "
            f"grammaticality specifically -- a real, stated limitation of the "
            f"dialect-relationship shortcut, not a claim of Cirebonese-native ground truth."
        ),
    }
    (RESULTS_OUT / "priority7_discriminator_cirebonese.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("wrote experiments/results/priority7_discriminator_cirebonese.json", flush=True)
    print(json.dumps(out["priority7_discriminator_cirebonese"], indent=2), flush=True)


if __name__ == "__main__":
    main()
