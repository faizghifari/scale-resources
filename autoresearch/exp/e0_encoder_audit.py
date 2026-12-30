"""E0 -- encoder audit: pick a multilingual sentence encoder by held-out parallel
retrieval accuracy on ban<->ind and cbn<->ind pairs from paralel_dataset_44k.

Retrieval unit = first paragraph of each document (documents are whole
Wikipedia-derived articles, not sentence-aligned across languages, so document/
paragraph-level retrieval is the defensible granularity here -- see DECISIONS D006).

Usage: .venv/bin/python exp/e0_encoder_audit.py
Writes: ralph/results/e0_encoder_audit.json
"""
import json
import sys
import time
from datetime import datetime, timezone

import numpy as np
import torch
from datasets import load_from_disk

sys.path.insert(0, "/home/haznitrama/scale-resources/autoresearch/exp")
from common import REPO_ROOT, RESULTS_DIR, first_paragraph, seeded_split, load_env

load_env()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42
HELDOUT_FRAC = 0.10
MAX_HELDOUT = 2000  # cap for speed; sampled from the heldout split


def get_texts():
    ds = load_from_disk(str(REPO_ROOT / "dataset/paralel_3_lang/paralel_dataset_44k"))
    n = len(ds)
    train_idx, heldout_idx = seeded_split(n, HELDOUT_FRAC, seed=SEED)
    if len(heldout_idx) > MAX_HELDOUT:
        import random
        rng = random.Random(SEED)
        heldout_idx = sorted(rng.sample(heldout_idx, MAX_HELDOUT))
    sub = ds.select(heldout_idx)
    ind = [first_paragraph(t) for t in sub["indonesian"]]
    ban = [first_paragraph(t) for t in sub["balinese"]]
    cbn = [first_paragraph(t) for t in sub["cirebonese"]]
    # drop rows where any side is empty after truncation
    keep = [i for i in range(len(ind)) if ind[i] and ban[i] and cbn[i]]
    ind = [ind[i] for i in keep]
    ban = [ban[i] for i in keep]
    cbn = [cbn[i] for i in keep]
    return ind, ban, cbn


def retrieval_accuracy(emb_a: np.ndarray, emb_b: np.ndarray) -> float:
    """Top-1 accuracy retrieving the matching b for each a (cosine sim)."""
    a = emb_a / (np.linalg.norm(emb_a, axis=1, keepdims=True) + 1e-9)
    b = emb_b / (np.linalg.norm(emb_b, axis=1, keepdims=True) + 1e-9)
    sims = a @ b.T
    pred = sims.argmax(axis=1)
    correct = (pred == np.arange(len(a))).mean()
    return float(correct)


def embed_labse(texts):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("sentence-transformers/LaBSE", device=DEVICE)
    return model.encode(texts, batch_size=64, show_progress_bar=False, convert_to_numpy=True)


def embed_e5(texts):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("intfloat/multilingual-e5-base", device=DEVICE)
    prefixed = [f"query: {t}" for t in texts]
    return model.encode(prefixed, batch_size=64, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True)


def embed_glot500(texts):
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained("cis-lmu/glot500-base", use_fast=False)
    model = AutoModel.from_pretrained("cis-lmu/glot500-base").to(DEVICE).eval()
    out = []
    bs = 32
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            batch = texts[i : i + bs]
            enc = tok(batch, padding=True, truncation=True, max_length=128, return_tensors="pt").to(DEVICE)
            o = model(**enc)
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (o.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            out.append(pooled.cpu().numpy())
    return np.concatenate(out, axis=0)


def main():
    t0 = time.time()
    ind, ban, cbn = get_texts()
    n_pairs = len(ind)
    print(f"n_eval_pairs={n_pairs}", flush=True)

    encoders = {
        "LaBSE": embed_labse,
        "glot500-base": embed_glot500,
        "multilingual-e5-base": embed_e5,
    }

    results = {}
    for name, fn in encoders.items():
        print(f"embedding with {name} ...", flush=True)
        t1 = time.time()
        emb_ind = fn(ind)
        emb_ban = fn(ban)
        emb_cbn = fn(cbn)
        acc_ban = retrieval_accuracy(emb_ind, emb_ban)
        acc_cbn = retrieval_accuracy(emb_ind, emb_cbn)
        dt = time.time() - t1
        print(f"  {name}: ban_acc={acc_ban:.4f} cbn_acc={acc_cbn:.4f} ({dt:.1f}s)", flush=True)
        results[name] = {"acc_ban": acc_ban, "acc_cbn": acc_cbn, "seconds": dt}
        del emb_ind, emb_ban, emb_cbn
        torch.cuda.empty_cache() if DEVICE == "cuda" else None

    # pick winner by mean accuracy
    winner = max(results, key=lambda k: (results[k]["acc_ban"] + results[k]["acc_cbn"]) / 2)

    out = {
        "exp": "e0",
        "created": datetime.now(timezone.utc).isoformat(),
        "config": {
            "heldout_frac": HELDOUT_FRAC,
            "seed": SEED,
            "max_heldout": MAX_HELDOUT,
            "retrieval_unit": "first_paragraph_of_document (max 800 chars)",
            "candidates": list(encoders.keys()),
        },
        "e0": {
            "n_eval_pairs": n_pairs,
            "encoder_chosen": winner,
            "retrieval_acc_ban_ind_raw": results[winner]["acc_ban"],
            "retrieval_acc_cbn_ind_raw": results[winner]["acc_cbn"],
            "labse": {"acc_ban": results["LaBSE"]["acc_ban"], "acc_cbn": results["LaBSE"]["acc_cbn"]},
            "glot500": {"acc_ban": results["glot500-base"]["acc_ban"], "acc_cbn": results["glot500-base"]["acc_cbn"]},
            "e5": {"acc_ban": results["multilingual-e5-base"]["acc_ban"], "acc_cbn": results["multilingual-e5-base"]["acc_cbn"]},
        },
        "notes": (
            f"Document-level (first-paragraph) retrieval accuracy on {n_pairs} held-out "
            "parallel triples from paralel_dataset_44k (10% split, seed=42, capped at "
            f"{MAX_HELDOUT} pairs for speed). Sanity check: chance-level accuracy would "
            f"be ~{1.0 / max(n_pairs, 1):.4f}; all three encoders should be far above this "
            "or something is broken. Winner chosen by mean(ban_acc, cbn_acc). Total wall "
            f"time {time.time() - t0:.1f}s on {DEVICE}."
        ),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "e0_encoder_audit.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
