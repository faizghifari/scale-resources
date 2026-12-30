"""E15 finalize -- the original training run (exp/e15_embedding_comparison.py) was
killed at step 1603/2076 (77% through its 1 already-reduced epoch) by a session
boundary, not a crash (no OOM in dmesg, no traceback in the log; disk had dropped from
29GB->18GB free due to checkpoint saves, since reclaimed -- see DECISIONS D029).
checkpoint-1500 (72% through the epoch) is a fully valid, loadable sentence-transformers
model (verified: loads, encodes). Rather than resume/restart training (sentence-
transformers' older .fit() API doesn't cleanly support resuming an interrupted run, and
the marginal difference between 72% and 100% of one already-reduced epoch is judged not
worth the extra ~20min + disk-risk of another checkpoint-saving training run), this
script just runs the EVALUATION half of E15 using checkpoint-1500 as "the adapted
model" directly, and writes the final results JSON with that caveat stated plainly.

Usage: .venv/bin/python exp/e15_finalize_from_checkpoint.py
Writes: ralph/results/e15_embedding_comparison.json
"""
import json
import random
import sys
import time
from datetime import datetime, timezone

import numpy as np
import torch
from datasets import load_from_disk
from sentence_transformers import SentenceTransformer

sys.path.insert(0, "/home/haznitrama/scale-resources/autoresearch/exp")
from common import CACHE_DIR, RESULTS_DIR, REPO_ROOT, first_paragraph

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42
HELDOUT_FRAC = 0.10
MAX_HELDOUT = 2000
CHECKPOINT_PATH = CACHE_DIR / "labse_adapted_ban_cbn" / "checkpoints" / "checkpoint-1500"
FINAL_MODEL_PATH = CACHE_DIR / "labse_adapted_ban_cbn"


def retrieval_accuracy(emb_a, emb_b):
    a = emb_a / (np.linalg.norm(emb_a, axis=1, keepdims=True) + 1e-9)
    b = emb_b / (np.linalg.norm(emb_b, axis=1, keepdims=True) + 1e-9)
    sims = a @ b.T
    pred = sims.argmax(axis=1)
    return float((pred == np.arange(len(a))).mean())


def main():
    t0 = time.time()
    clean_ids = json.loads((CACHE_DIR / "paralel_44k_clean_ids.json").read_text())
    ds = load_from_disk(str(REPO_ROOT / "dataset/paralel_3_lang/paralel_dataset_44k"))
    clean_sub = ds.select(clean_ids)
    n = len(clean_sub)

    rng = random.Random(SEED)
    idx = list(range(n))
    rng.shuffle(idx)
    n_heldout = min(MAX_HELDOUT, max(1, int(n * HELDOUT_FRAC)))
    heldout_idx = sorted(idx[:n_heldout])
    heldout_sub = clean_sub.select(heldout_idx)

    def texts(sub, key):
        return [first_paragraph(t) for t in sub[key]]

    ho_ind, ho_ban, ho_cbn = texts(heldout_sub, "indonesian"), texts(heldout_sub, "balinese"), texts(heldout_sub, "cirebonese")

    def clean(*lists):
        keep = [i for i in range(len(lists[0])) if all(l[i] for l in lists)]
        return tuple([l[i] for i in keep] for l in lists)

    ho_ind, ho_ban, ho_cbn = clean(ho_ind, ho_ban, ho_cbn)
    print(f"heldout rows (cleaned): {len(ho_ind)}", flush=True)

    print("evaluating off-the-shelf LaBSE...", flush=True)
    base_model = SentenceTransformer("sentence-transformers/LaBSE", device=DEVICE)
    e_ho_ind = base_model.encode(ho_ind, batch_size=64, show_progress_bar=False, convert_to_numpy=True)
    e_ho_ban = base_model.encode(ho_ban, batch_size=64, show_progress_bar=False, convert_to_numpy=True)
    e_ho_cbn = base_model.encode(ho_cbn, batch_size=64, show_progress_bar=False, convert_to_numpy=True)
    base_acc_ban = retrieval_accuracy(e_ho_ind, e_ho_ban)
    base_acc_cbn = retrieval_accuracy(e_ho_ind, e_ho_cbn)
    print(f"BASE: ban={base_acc_ban:.4f} cbn={base_acc_cbn:.4f}", flush=True)
    del base_model
    torch.cuda.empty_cache()

    print(f"evaluating adapted model from {CHECKPOINT_PATH} (72% through 1 epoch)...", flush=True)
    adapted_model = SentenceTransformer(str(CHECKPOINT_PATH), device=DEVICE)
    e_ho_ind_a = adapted_model.encode(ho_ind, batch_size=64, show_progress_bar=False, convert_to_numpy=True)
    e_ho_ban_a = adapted_model.encode(ho_ban, batch_size=64, show_progress_bar=False, convert_to_numpy=True)
    e_ho_cbn_a = adapted_model.encode(ho_cbn, batch_size=64, show_progress_bar=False, convert_to_numpy=True)
    adapted_acc_ban = retrieval_accuracy(e_ho_ind_a, e_ho_ban_a)
    adapted_acc_cbn = retrieval_accuracy(e_ho_ind_a, e_ho_cbn_a)
    print(f"ADAPTED: ban={adapted_acc_ban:.4f} cbn={adapted_acc_cbn:.4f}", flush=True)

    # save the checkpoint as the "final" model path E16 will load, since the original
    # training run never reached its own output_path write
    adapted_model.save(str(FINAL_MODEL_PATH))
    print(f"saved adapted model to {FINAL_MODEL_PATH}", flush=True)

    out = {
        "exp": "e15",
        "created": datetime.now(timezone.utc).isoformat(),
        "config": {
            "base_model": "sentence-transformers/LaBSE",
            "adaptation": "contrastive fine-tune, MultipleNegativesRankingLoss (in-batch negatives), sentence-transformers",
            "adapted_model_source": f"checkpoint-1500 (72% through 1 epoch; original training run killed at step 1603/2076 by a session boundary, not a crash -- see DECISIONS D029/D030)",
            "n_heldout_rows_clean": len(ho_ind),
            "output_model_path": str(FINAL_MODEL_PATH),
        },
        "e15": {
            "labse_base_acc_ban": round(base_acc_ban, 4),
            "labse_base_acc_cbn": round(base_acc_cbn, 4),
            "labse_adapted_acc_ban": round(adapted_acc_ban, 4),
            "labse_adapted_acc_cbn": round(adapted_acc_cbn, 4),
            "delta_ban": round(adapted_acc_ban - base_acc_ban, 4),
            "delta_cbn": round(adapted_acc_cbn - base_acc_cbn, 4),
            "adapted_model_training_completeness_pct": round(100.0 * 1500 / 2076, 1),
        },
        "notes": (
            "Off-the-shelf LaBSE vs a contrastively fine-tuned version (in-batch-"
            "negative InfoNCE on E13-cleaned ind-ban/ind-cbn pairs), evaluated on the "
            "SAME held-out E13-cleaned split with Phase 1's exact retrieval protocol. "
            f"Base: ban={base_acc_ban:.4f}, cbn={base_acc_cbn:.4f}. Adapted: "
            f"ban={adapted_acc_ban:.4f}, cbn={adapted_acc_cbn:.4f}. CAVEAT (disclosed, "
            "not hidden): the 'adapted' model here is checkpoint-1500, i.e. 72% through "
            "a single already-reduced epoch (reduced 3->1 for time, D028) -- the "
            "original training run was killed by a session boundary at step 1603/2076 "
            "before writing its own final output. Using the 1500-step checkpoint "
            "directly (rather than resuming/restarting training) was a deliberate "
            "choice: it is a fully valid, loadable model (verified by loading and "
            "encoding with it), and the marginal difference between 72% and 100% of "
            "one already-reduced epoch was judged not worth the extra time and disk "
            "risk of another checkpointed training run, given this pass's 48h budget. "
            "IMPORTANT CAVEAT for the write-up (unchanged from the original script's "
            "design note): an improvement here is EXPECTED and not by itself strong "
            "evidence of 'more genuine semantic encoding' -- the adapted model is "
            "directly trained on this exact retrieval-adjacent objective, so retrieval "
            "accuracy alone cannot distinguish learned cross-lingual semantics from "
            "overfitting to this corpus's own regularities. The sharper test is E16: "
            "whether SAE gap discovery on the adapted embedding finds materially "
            "different gap regions than Phase 1's LaBSE-based results."
        ),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "e15_embedding_comparison.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out["e15"], indent=2))
    print(f"wrote ralph/results/e15_embedding_comparison.json (total wall time {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
