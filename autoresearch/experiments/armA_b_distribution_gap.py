"""Phase 03b: measure the real-vs-synthetic distribution gap, its diversity, and
its translationese signature.

THE TWO ISSUES THIS ADDRESSES
-----------------------------
1. THE SOURCE DISTRIBUTION IS NOT THE TARGET DISTRIBUTION. Arm C is translation:
   Indonesian source -> Balinese output. Whatever the translation quality, the
   resulting corpus can only ever be ABOUT what the Indonesian source was about.
   If Indonesian text and real Balinese text discuss different things, no amount
   of translation fidelity closes that gap.

   This is directly measurable and the measurement is unusually clean here,
   because LaBSE is cross-lingual: a Balinese sentence and an Indonesian
   sentence with the same meaning land in the same neighbourhood. So embedding
   the Indonesian SOURCE and the real Balinese corpus into the same space and
   asking how separable they are isolates a CONTENT gap from a LANGUAGE gap. If
   the source is separable from real Balinese in LaBSE space, the two corpora
   are about different subject matter, and Arm C inherited that.

2. NOTHING IN THE PIPELINE ENFORCES LINGUISTIC QUALITY. There is no grammar or
   naturalness check anywhere in Arm A/B/C. This file establishes the
   text-statistical part of that (length, type-token, vocabulary leakage from
   the source language); the model-based part -- perplexity under an LM trained
   only on real Balinese, which is the standard translationese filter from
   Doddapaneni et al., EMNLP 2024 -- needs the GPU and lands in phase03c.

WHAT IS MEASURED
----------------
A. CLASSIFIER TWO-SAMPLE TEST. Logistic regression on LaBSE embeddings, 5-fold
   cross-validated, real vs each other corpus. ROC-AUC 0.5 means the two are
   indistinguishable in embedding space; 1.0 means trivially separable. This is
   the single headline number for "how far is this from real Balinese".
   Reported with a label-shuffled null so the floor is empirical, not assumed.

B. DIVERSITY. Mean pairwise cosine distance, and the effective rank of the
   embedding covariance (exp of the entropy of the normalised eigenvalue
   spectrum) -- how many independent directions the corpus actually occupies out
   of 768. A corpus can be close to real on average and still collapsed.

C. TRANSLATIONESE / SOURCE INTERFERENCE. Length distributions against real, and
   for Arm C the per-pair Balinese/Indonesian length ratio. Plus vocabulary
   leakage: word types in the synthetic Balinese that occur in the Indonesian
   source vocabulary but NEVER in real Balinese -- Indonesian words surviving
   translation.

Sample size is deliberately modest (3,000 docs/corpus): the GPU is busy with the
mixing curve, LaBSE runs on CPU here, and these are distributional statistics
where n=3,000 is already tight for every quantity reported.

Writes: experiments/results/phase03b_distribution_gap.json
"""
import json
import random
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/home/haznitrama/scale-resources")
RESULTS = ROOT / "autoresearch/experiments/results/phase03b_distribution_gap.json"

N_SAMPLE = 3000
SEED = 42
MAX_CHARS = 1200  # LaBSE truncates at 256 wordpieces anyway

WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


def words(t):
    return WORD_RE.findall(t.lower())


def load_corpora():
    """Returns {name: list[str]} plus the aligned Arm C pairs for the ratio test."""
    from datasets import load_from_disk
    rng = random.Random(SEED)
    out, pairs = {}, None

    def take(texts):
        texts = [t for t in texts if t and t.strip()]
        if len(texts) > N_SAMPLE:
            texts = rng.sample(texts, N_SAMPLE)
        return [t[:MAX_CHARS] for t in texts]

    real = load_from_disk(str(ROOT / "dataset/cpt/ban_clean_v6_train"))
    out["real_ban"] = take(list(real["text"]))

    armc = load_from_disk(str(ROOT / "dataset/synthetic_gen_parallel_clean"))["clean_v1"]
    idx = rng.sample(range(len(armc)), min(N_SAMPLE, len(armc)))
    sub = armc.select(sorted(idx))
    ban_c, id_c = list(sub["balinese"]), list(sub["indonesian"])
    pairs = [(a, b) for a, b in zip(ban_c, id_c) if a and b and a.strip() and b.strip()]
    out["armC_ban"] = [t[:MAX_CHARS] for t in ban_c if t and t.strip()]
    out["armC_source_id"] = [t[:MAX_CHARS] for t in id_c if t and t.strip()]

    for name, p in [("armA", "dataset/arms/a/ban/pilot/filtered"),
                    ("armB", "dataset/arms/b/ban/pilot/1m")]:
        d = ROOT / p
        if not d.exists():
            print(f"  [skip] {name}: {d} missing", flush=True)
            continue
        ds = load_from_disk(str(d))
        col = "text" if "text" in ds.column_names else ds.column_names[0]
        out[name] = take(list(ds[col]))

    return out, pairs


def embed(texts, model, batch_size=32):
    return model.encode(texts, batch_size=batch_size, show_progress_bar=False,
                        convert_to_numpy=True, normalize_embeddings=True)


def c2st(x_real, x_other, seed=SEED):
    """5-fold cross-validated logistic-regression ROC-AUC, real vs other.
    Also fits on shuffled labels to give an empirical chance floor."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score, StratifiedKFold
    n = min(len(x_real), len(x_other))
    X = np.concatenate([x_real[:n], x_other[:n]], axis=0)
    y = np.concatenate([np.zeros(n), np.ones(n)])
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    clf = LogisticRegression(max_iter=2000, C=1.0)
    auc = cross_val_score(clf, X, y, cv=cv, scoring="roc_auc")
    y_sh = y.copy()
    np.random.default_rng(seed).shuffle(y_sh)
    auc_null = cross_val_score(clf, X, y_sh, cv=cv, scoring="roc_auc")
    return {"auc_mean": round(float(auc.mean()), 4),
            "auc_std": round(float(auc.std()), 4),
            "auc_shuffled_null": round(float(auc_null.mean()), 4),
            "n_per_class": int(n)}


def effective_rank(x):
    """exp(entropy of the normalised eigenvalue spectrum) -- how many independent
    directions the corpus actually spans, out of 768."""
    xc = x - x.mean(axis=0, keepdims=True)
    cov = (xc.T @ xc) / max(1, len(xc) - 1)
    ev = np.linalg.eigvalsh(cov)
    ev = np.clip(ev, 0, None)
    if ev.sum() <= 0:
        return 0.0
    p = ev / ev.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def mean_pairwise_distance(x, n_pairs=200_000, seed=SEED):
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(x), n_pairs)
    j = rng.integers(0, len(x), n_pairs)
    keep = i != j
    return float(1.0 - (x[i[keep]] * x[j[keep]]).sum(axis=1).mean())


def lexical_stats(texts):
    toks, types_per_doc, lens = Counter(), [], []
    for t in texts:
        w = words(t)
        toks.update(w)
        lens.append(len(w))
        if w:
            types_per_doc.append(len(set(w)) / len(w))
    total = sum(toks.values())
    return {
        "n_docs": len(texts),
        "n_tokens": total,
        "n_types": len(toks),
        "type_token_ratio": round(len(toks) / max(1, total), 5),
        "mean_ttr_per_doc": round(float(np.mean(types_per_doc)) if types_per_doc else 0.0, 4),
        "mean_words_per_doc": round(float(np.mean(lens)), 1),
        "median_words_per_doc": float(np.median(lens)),
        "_vocab": toks,
    }


def main():
    torch.set_num_threads(6)  # leave cores for the GPU job's dataloader
    from sentence_transformers import SentenceTransformer

    corpora, pairs = load_corpora()
    for k, v in corpora.items():
        print(f"  {k:16s} {len(v):,} docs", flush=True)

    print("embedding with LaBSE on CPU...", flush=True)
    model = SentenceTransformer("sentence-transformers/LaBSE", device="cpu")
    emb = {k: embed(v, model) for k, v in corpora.items()}

    res = {
        "exp": "phase03b_distribution_gap",
        "created": datetime.now(timezone.utc).isoformat(),
        "n_sample_target": N_SAMPLE,
        "corpora": {k: len(v) for k, v in corpora.items()},
    }

    # ---- A. how separable is each corpus from real Balinese? ----
    ref = emb["real_ban"]
    res["A_classifier_two_sample_test"] = {
        k: c2st(ref, v) for k, v in emb.items() if k != "real_ban"}
    res["A_classifier_two_sample_test"]["_reading"] = (
        "ROC-AUC 0.5 = indistinguishable from real Balinese; 1.0 = trivially "
        "separable. armC_source_id is the key row: LaBSE is cross-lingual, so a "
        "high AUC there means the Indonesian SOURCE is about different subject "
        "matter than real Balinese -- a content gap Arm C cannot translate away.")

    # ---- B. diversity ----
    res["B_diversity"] = {
        k: {"effective_rank_of_768": round(effective_rank(v), 1),
            "mean_pairwise_cosine_distance": round(mean_pairwise_distance(v), 4),
            "centroid_cosine_distance_to_real": round(
                float(1.0 - np.dot(v.mean(0) / np.linalg.norm(v.mean(0)),
                                   ref.mean(0) / np.linalg.norm(ref.mean(0)))), 4)}
        for k, v in emb.items()}

    # ---- C. lexical / translationese ----
    lex = {k: lexical_stats(v) for k, v in corpora.items()}
    real_vocab = set(lex["real_ban"]["_vocab"])
    src_vocab = set(lex["armC_source_id"]["_vocab"]) if "armC_source_id" in lex else set()

    lex_out = {}
    for k, s in lex.items():
        vocab = s.pop("_vocab")
        total = max(1, sum(vocab.values()))
        oov_types = set(vocab) - real_vocab
        oov_tok = sum(vocab[w] for w in oov_types)
        # Indonesian words that survived into the Balinese output and never occur
        # in real Balinese: the clearest single translationese signal available
        leak_types = oov_types & src_vocab
        leak_tok = sum(vocab[w] for w in leak_types)
        s["oov_vs_real_type_rate"] = round(len(oov_types) / max(1, len(vocab)), 4)
        s["oov_vs_real_token_rate"] = round(oov_tok / total, 4)
        s["source_lang_leak_type_rate"] = round(len(leak_types) / max(1, len(vocab)), 4)
        s["source_lang_leak_token_rate"] = round(leak_tok / total, 4)
        lex_out[k] = s
    res["C_lexical"] = lex_out
    res["C_lexical"]["_reading"] = (
        "source_lang_leak_* counts word types present in the Indonesian source "
        "vocabulary and absent from real Balinese. For real_ban it is a baseline "
        "(shared Austronesian vocabulary), so read the SYNTHETIC rows against "
        "that floor, not against zero.")

    if pairs:
        ratios = [len(words(b)) / max(1, len(words(i))) for b, i in pairs]
        res["C_armC_length_ratio_ban_over_id"] = {
            "mean": round(float(np.mean(ratios)), 4),
            "median": round(float(np.median(ratios)), 4),
            "p10": round(float(np.percentile(ratios, 10)), 4),
            "p90": round(float(np.percentile(ratios, 90)), 4),
            "n_pairs": len(ratios),
            "_reading": ("a ratio tightly concentrated near 1.0 means the output "
                         "tracks the source clause-for-clause, which is the "
                         "structural fingerprint of translationese"),
        }

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res.items() if k.startswith(("A_", "B_", "C_"))},
                     indent=2, ensure_ascii=False), flush=True)
    print("PHASE03B COMPLETE", flush=True)


if __name__ == "__main__":
    main()
