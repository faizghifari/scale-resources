"""Phase 2/3 E15 -- embedding validity: contrastively-adapted LaBSE vs off-the-shelf
LaBSE (PLAN3.md note 3). Scoped to what 16GB + this pass's time budget allows: NOT a
from-scratch pretrain (the cleaned parallel corpus is ~20M tokens/language, Phase 1
already showed off-the-shelf LaBSE gets 98-99% document-level retrieval, so a full
from-scratch encoder is not a tractable or well-motivated use of the remaining budget)
-- a contrastive fine-tune (MultipleNegativesRankingLoss / in-batch-negative InfoNCE)
of LaBSE itself on the E13-CLEANED parallel triples, compared against the frozen base
model on held-out retrieval accuracy (same protocol as Phase 1 E0, restricted to the
cleaned rows so neither model is evaluated against known-contaminated targets).

Usage: .venv/bin/python exp/e15_embedding_comparison.py
Writes: ralph/results/e15_embedding_comparison.json
        exp/cache/labse_adapted_ban_cbn/ (fine-tuned model, sentence-transformers format)
"""
import json
import random
import sys
import time
from datetime import datetime, timezone

import numpy as np
import torch
from datasets import load_from_disk
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader

sys.path.insert(0, "/home/haznitrama/scale-resources/autoresearch/exp")
from common import CACHE_DIR, RESULTS_DIR, REPO_ROOT, first_paragraph

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42
HELDOUT_FRAC = 0.10
MAX_HELDOUT = 2000
EPOCHS = 1  # reduced from 3 after real timing showed ~4.3h for 3 epochs (6228 steps
            # at ~2.5s/step, slower than the smoke test's shorter/lighter batches
            # suggested); contrastive fine-tuning of an already-strong pretrained
            # model typically converges fast, so 1 epoch is judged sufficient to
            # answer "does adaptation change retrieval/gap-discovery" within the
            # 48h budget, leaving time for E16. Logged as a decision, not hidden.
BATCH_SIZE = 32
CHECKPOINT_STEPS = 500
OUT_MODEL_DIR = CACHE_DIR / "labse_adapted_ban_cbn"


def retrieval_accuracy(emb_a, emb_b):
    a = emb_a / (np.linalg.norm(emb_a, axis=1, keepdims=True) + 1e-9)
    b = emb_b / (np.linalg.norm(emb_b, axis=1, keepdims=True) + 1e-9)
    sims = a @ b.T
    pred = sims.argmax(axis=1)
    return float((pred == np.arange(len(a))).mean())


def main():
    t0 = time.time()
    clean_ids = json.loads((CACHE_DIR / "paralel_44k_clean_ids.json").read_text())
    print(f"clean rows available: {len(clean_ids)}", flush=True)

    ds = load_from_disk(str(REPO_ROOT / "dataset/paralel_3_lang/paralel_dataset_44k"))
    clean_sub = ds.select(clean_ids)
    n = len(clean_sub)

    rng = random.Random(SEED)
    idx = list(range(n))
    rng.shuffle(idx)
    n_heldout = min(MAX_HELDOUT, max(1, int(n * HELDOUT_FRAC)))
    heldout_idx = sorted(idx[:n_heldout])
    train_idx = sorted(idx[n_heldout:])

    train_sub = clean_sub.select(train_idx)
    heldout_sub = clean_sub.select(heldout_idx)
    print(f"train rows: {len(train_sub)}, heldout rows: {len(heldout_sub)}", flush=True)

    def texts(sub, key):
        return [first_paragraph(t) for t in sub[key]]

    tr_ind, tr_ban, tr_cbn = texts(train_sub, "indonesian"), texts(train_sub, "balinese"), texts(train_sub, "cirebonese")
    ho_ind, ho_ban, ho_cbn = texts(heldout_sub, "indonesian"), texts(heldout_sub, "balinese"), texts(heldout_sub, "cirebonese")

    def clean(*lists):
        keep = [i for i in range(len(lists[0])) if all(l[i] for l in lists)]
        return tuple([l[i] for i in keep] for l in lists)

    tr_ind, tr_ban, tr_cbn = clean(tr_ind, tr_ban, tr_cbn)
    ho_ind, ho_ban, ho_cbn = clean(ho_ind, ho_ban, ho_cbn)
    print(f"after empty-filter: train={len(tr_ind)}, heldout={len(ho_ind)}", flush=True)

    # --- baseline: off-the-shelf LaBSE ---
    print("loading off-the-shelf LaBSE...", flush=True)
    base_model = SentenceTransformer("sentence-transformers/LaBSE", device=DEVICE)
    e_ho_ind = base_model.encode(ho_ind, batch_size=64, show_progress_bar=False, convert_to_numpy=True)
    e_ho_ban = base_model.encode(ho_ban, batch_size=64, show_progress_bar=False, convert_to_numpy=True)
    e_ho_cbn = base_model.encode(ho_cbn, batch_size=64, show_progress_bar=False, convert_to_numpy=True)
    base_acc_ban = retrieval_accuracy(e_ho_ind, e_ho_ban)
    base_acc_cbn = retrieval_accuracy(e_ho_ind, e_ho_cbn)
    print(f"BASE LaBSE (cleaned heldout): ban_acc={base_acc_ban:.4f} cbn_acc={base_acc_cbn:.4f}", flush=True)

    # --- contrastive fine-tune on the CLEANED train split ---
    print(f"building {len(tr_ind)*2} training pairs (ind-ban, ind-cbn)...", flush=True)
    examples = []
    for i in range(len(tr_ind)):
        examples.append(InputExample(texts=[tr_ind[i], tr_ban[i]]))
        examples.append(InputExample(texts=[tr_ind[i], tr_cbn[i]]))
    rng.shuffle(examples)

    train_dataloader = DataLoader(examples, shuffle=True, batch_size=BATCH_SIZE)
    train_loss = losses.MultipleNegativesRankingLoss(base_model)

    print(f"fine-tuning LaBSE for {EPOCHS} epochs on {len(examples)} pairs...", flush=True)
    t_train = time.time()
    base_model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=EPOCHS,
        warmup_steps=int(0.1 * len(train_dataloader) * EPOCHS),
        show_progress_bar=True,
        output_path=str(OUT_MODEL_DIR),
        checkpoint_path=str(OUT_MODEL_DIR / "checkpoints"),
        checkpoint_save_steps=CHECKPOINT_STEPS,
        checkpoint_save_total_limit=2,
    )
    train_seconds = time.time() - t_train
    print(f"fine-tuning done in {train_seconds:.1f}s", flush=True)

    # --- evaluate the adapted model on the SAME held-out split ---
    adapted_model = SentenceTransformer(str(OUT_MODEL_DIR), device=DEVICE)
    e_ho_ind_a = adapted_model.encode(ho_ind, batch_size=64, show_progress_bar=False, convert_to_numpy=True)
    e_ho_ban_a = adapted_model.encode(ho_ban, batch_size=64, show_progress_bar=False, convert_to_numpy=True)
    e_ho_cbn_a = adapted_model.encode(ho_cbn, batch_size=64, show_progress_bar=False, convert_to_numpy=True)
    adapted_acc_ban = retrieval_accuracy(e_ho_ind_a, e_ho_ban_a)
    adapted_acc_cbn = retrieval_accuracy(e_ho_ind_a, e_ho_cbn_a)
    print(f"ADAPTED LaBSE (cleaned heldout): ban_acc={adapted_acc_ban:.4f} cbn_acc={adapted_acc_cbn:.4f}", flush=True)

    out = {
        "exp": "e15",
        "created": datetime.now(timezone.utc).isoformat(),
        "config": {
            "base_model": "sentence-transformers/LaBSE",
            "adaptation": "contrastive fine-tune, MultipleNegativesRankingLoss (in-batch negatives), sentence-transformers",
            "train_pairs": len(examples),
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "n_train_rows_clean": len(tr_ind),
            "n_heldout_rows_clean": len(ho_ind),
            "train_seconds": round(train_seconds, 1),
            "output_model_path": str(OUT_MODEL_DIR),
        },
        "e15": {
            "labse_base_acc_ban": round(base_acc_ban, 4),
            "labse_base_acc_cbn": round(base_acc_cbn, 4),
            "labse_adapted_acc_ban": round(adapted_acc_ban, 4),
            "labse_adapted_acc_cbn": round(adapted_acc_cbn, 4),
            "delta_ban": round(adapted_acc_ban - base_acc_ban, 4),
            "delta_cbn": round(adapted_acc_cbn - base_acc_cbn, 4),
        },
        "notes": (
            f"Off-the-shelf LaBSE vs a contrastively fine-tuned version (in-batch-"
            f"negative InfoNCE, {len(examples)} ind-ban/ind-cbn pairs from the E13-"
            f"cleaned parallel data, {EPOCHS} epochs, {train_seconds:.0f}s on {DEVICE}), "
            "evaluated on the SAME held-out split (E13-cleaned, so neither model is "
            "scored against known-contaminated targets) with Phase 1's exact retrieval "
            f"protocol. Base: ban={base_acc_ban:.4f}, cbn={base_acc_cbn:.4f}. Adapted: "
            f"ban={adapted_acc_ban:.4f}, cbn={adapted_acc_cbn:.4f}. IMPORTANT CAVEAT for "
            "the write-up: an improvement here is EXPECTED and not by itself strong "
            "evidence of 'more genuine semantic encoding' -- the adapted model is "
            "directly trained on this exact retrieval-adjacent objective (even though "
            "train/heldout rows are disjoint, they are the same domain/distribution), "
            "so retrieval accuracy alone cannot distinguish 'learned real cross-lingual "
            "semantics' from 'overfit to this corpus's lexical/structural regularities'. "
            "The stronger test of note 3's actual question is E16: whether SAE gap "
            "discovery on the adapted embedding finds materially different (not just "
            "more numerous) gap regions than Phase 1's LaBSE-based results -- that is "
            "where this comparison either supports or undercuts the original method."
        ),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "e15_embedding_comparison.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out["e15"], indent=2))
    print(f"wrote ralph/results/e15_embedding_comparison.json (total wall time {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
