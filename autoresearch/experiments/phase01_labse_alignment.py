"""Phase 01: does LaBSE actually align id / ban / cbn?

Arm A's entire premise is that a multilingual encoder maps semantically
equivalent Indonesian, Balinese and Cirebonese text to nearby vectors -- that is
what makes "regions covered by Indonesian but not by Balinese" a meaningful
notion. If the assumption fails, the SAE gap latents describe an artefact of the
embedding geometry (e.g. a language-identity direction) rather than genuine
coverage gaps, and no amount of exemplar-pool growth or filtering fixes that.

The assumption has never been tested directly. It now can be: the Arm C corpus
provides 1,585,294 aligned id/ban/cbn triples, which is exactly the ground truth
a cross-lingual retrieval test needs.

Protocol -- for a held-out pool of N triples, embed each language separately and
ask: given the Indonesian text, is its true Balinese counterpart the nearest
neighbour among all N Balinese candidates? Report P@1 / P@5 / MRR against the
1/N random floor. Same for id->cbn and ban->cbn (the hardest pair -- two
low-resource languages with no high-resource anchor between them).

Two granularities, because they answer different questions:
  "document" -- full text, LaBSE-truncated. Tests alignment as a document-level
      retrieval property.
  "chunk"    -- first paragraph_chunks() chunk, matching EXACTLY what
      exp/e1_embed_cache.py feeds the SAE. This is the one that licenses Arm A.

Also reports the raw cosine similarity of true pairs vs. random pairs: a high
P@1 with true-pair similarity barely above random-pair similarity would mean
retrieval works only via a weak residual signal, which is worth knowing before
trusting gap geometry.

Note on interpretation: these are MACHINE translations produced by gpt-oss-120b
from the Indonesian, so they are more literal and more parallel than organic
text. That biases retrieval accuracy UPWARD -- this test gives an optimistic
bound on LaBSE's alignment. A poor result here is therefore decisive; a strong
result is necessary but not sufficient.

GPU. Single job -- do not run alongside training (project rule D013). The Phase 00
audit is CPU-only and is safe to run concurrently.

Writes: experiments/results/phase01_labse_alignment.json
"""
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from datasets import load_from_disk

sys.path.insert(0, "/home/haznitrama/scale-resources/autoresearch/exp")
from common import paragraph_chunks

DATA_PATH = "/home/haznitrama/scale-resources/dataset/synthetic_gen_parallel_subsets"
SPLIT = "filtered_heuristic"
RESULTS_PATH = Path("/home/haznitrama/scale-resources/autoresearch/experiments/results/phase01_labse_alignment.json")

N_PAIRS = 2000          # retrieval pool size; random floor = 1/2000 = 0.0005
EMBED_BATCH = 64
SEED = 42
PAIRS = [("indonesian", "balinese"), ("indonesian", "cirebonese"), ("balinese", "cirebonese")]


def get_labse():
    from sentence_transformers import SentenceTransformer
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"loading LaBSE on {dev}", flush=True)
    return SentenceTransformer("sentence-transformers/LaBSE", device=dev)


def embed(model, texts):
    v = model.encode(texts, batch_size=EMBED_BATCH, show_progress_bar=False,
                     convert_to_numpy=True, normalize_embeddings=True)
    return v.astype(np.float32)


def retrieval_metrics(src, tgt):
    """src/tgt: (N,D) L2-normalised, row i of src is the true pair of row i of tgt."""
    sim = src @ tgt.T                      # (N,N) cosine
    n = sim.shape[0]
    true_sim = np.diag(sim).copy()
    order = np.argsort(-sim, axis=1)
    ranks = np.array([int(np.where(order[i] == i)[0][0]) for i in range(n)])
    off = sim.copy()
    np.fill_diagonal(off, np.nan)
    return {
        "n_candidates": n,
        "random_floor_p_at_1": round(1.0 / n, 6),
        "p_at_1": round(float((ranks == 0).mean()), 4),
        "p_at_5": round(float((ranks < 5).mean()), 4),
        "p_at_10": round(float((ranks < 10).mean()), 4),
        "mrr": round(float((1.0 / (ranks + 1)).mean()), 4),
        "median_rank": int(np.median(ranks)) + 1,
        "true_pair_cos_mean": round(float(true_sim.mean()), 4),
        "true_pair_cos_std": round(float(true_sim.std()), 4),
        "random_pair_cos_mean": round(float(np.nanmean(off)), 4),
        "random_pair_cos_std": round(float(np.nanstd(off)), 4),
        "separation": round(float(true_sim.mean() - np.nanmean(off)), 4),
    }


def first_chunk(text):
    ch = paragraph_chunks(text)
    return ch[0] if ch else text[:1000]


def main():
    print(f"loading {DATA_PATH}[{SPLIT}] ...", flush=True)
    t0 = time.time()
    ds = load_from_disk(DATA_PATH)[SPLIT]
    n_rows = len(ds)
    print(f"loaded {n_rows:,} rows in {time.time()-t0:.0f}s", flush=True)

    idx = sorted(random.Random(SEED).sample(range(n_rows), N_PAIRS))
    sub = ds.select(idx)
    cols = {c: list(sub[c]) for c in ["indonesian", "balinese", "cirebonese"]}
    print(f"sampled {N_PAIRS} aligned triples", flush=True)

    model = get_labse()
    out = {
        "exp": "phase01_labse_alignment",
        "created": datetime.now(timezone.utc).isoformat(),
        "config": {"data": f"{DATA_PATH}[{SPLIT}]", "n_pairs": N_PAIRS, "seed": SEED,
                   "encoder": "sentence-transformers/LaBSE", "normalized": True},
        "caveat": ("Targets are gpt-oss-120b machine translations of the Indonesian "
                   "source, so pairs are more literal than organic text. Retrieval "
                   "accuracy here is an OPTIMISTIC bound on LaBSE's id/ban/cbn "
                   "alignment; a weak result is decisive, a strong one is necessary "
                   "but not sufficient."),
        "granularities": {},
    }

    for gran in ["document", "chunk"]:
        print(f"=== granularity: {gran} ===", flush=True)
        texts = {c: (cols[c] if gran == "document" else [first_chunk(t) for t in cols[c]])
                 for c in cols}
        if gran == "chunk":
            lens = [len(t) for t in texts["balinese"]]
            print(f"  chunk chars: mean={np.mean(lens):.0f} median={np.median(lens):.0f}", flush=True)
        vecs = {}
        for c, tx in texts.items():
            te = time.time()
            vecs[c] = embed(model, tx)
            print(f"  embedded {c}: {vecs[c].shape} ({time.time()-te:.0f}s)", flush=True)
        g = {}
        for a, b in PAIRS:
            m = retrieval_metrics(vecs[a], vecs[b])
            m_rev = retrieval_metrics(vecs[b], vecs[a])
            g[f"{a}->{b}"] = m
            g[f"{b}->{a}"] = m_rev
            print(f"  {a}->{b}: P@1={m['p_at_1']} MRR={m['mrr']} "
                  f"sep={m['separation']} (true={m['true_pair_cos_mean']} "
                  f"rand={m['random_pair_cos_mean']})", flush=True)
        out["granularities"][gran] = g
        RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        RESULTS_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False))

    RESULTS_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("\n=== SUMMARY (P@1, random floor = %.5f) ===" % (1.0 / N_PAIRS), flush=True)
    for gran, g in out["granularities"].items():
        for k, v in g.items():
            print(f"  {gran:9s} {k:28s} P@1={v['p_at_1']:.4f}  MRR={v['mrr']:.4f}  sep={v['separation']:.4f}", flush=True)
    print("PHASE01 COMPLETE", flush=True)


if __name__ == "__main__":
    main()
