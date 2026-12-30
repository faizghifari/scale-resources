"""Phase 03a: is the SAE dictionary itself bounded by the high-resource language?

THE QUESTION
------------
Arm A is a settled negative: gap-latent-guided exemplar selection raises gap
coverage 2.04x and still loses downstream (33.090 vs 32.130, d=6.61). The
programme-level question is WHY, and the hypothesis under test here is
structural rather than incidental:

    The gap latents can only ever describe semantics the HIGH-RESOURCE side
    already has, so steering generation toward them steers away from Balinese.

Two facts make that more than a story.

1. priority13 line 176 trains one shared dictionary on POOLED embeddings:

       X = np.concatenate([e_neighbor_d, e_ban_d, e_cbn_d], axis=0)

   with row counts 2,784,231 / 265,215 / 14,803 -- that is 90.86% Indonesian,
   8.66% Balinese, 0.48% Cirebonese. A TopK SAE minimises reconstruction error
   over its training distribution, so ~91% of the pressure shaping those 6,144
   atoms comes from Indonesian.

2. A gap latent is DEFINED as one Indonesian fires and Balinese does not:
   coverage_gap_analysis computes r_f = balinese_mass / indonesian_mass and
   priority13 keeps (r_f < 0.1) & (p < 0.01) & fires. So the gap set is a subset
   of the Indonesian-dominated dictionary, selected for being maximally
   un-Balinese. Conditioning generation on it is, mechanically, conditioning on
   "write about the things Indonesian writes about and Balinese does not".

WHAT THIS FILE MEASURES
-----------------------
A. REVERSE GAP. The forward test asks how many atoms Indonesian owns and
   Balinese does not (expected ~151). Flip it: how many atoms does BALINESE own
   that Indonesian does not (r_f > 1/0.1 = 10)? Under the hypothesis, the
   dictionary has few such atoms, because 8.66% of the training rows could not
   buy many dedicated directions. A large forward/reverse asymmetry is the
   signature of a dictionary that cannot represent what makes the target
   language distinct -- which is exactly the local knowledge the programme wants
   to generate.

B. DICTIONARY UTILISATION. How much of the 6,144-atom dictionary does each
   language actually use? If Balinese activates a substantially narrower slice,
   the SAE allocated capacity roughly in proportion to data share, and Balinese
   semantics are being coded as combinations of Indonesian-shaped atoms rather
   than in their own basis.

C. WHERE THE GAP SET SITS. Rank the 151 gap latents by Indonesian mass against
   the whole dictionary. If they are high-mass Indonesian atoms, Arm A was
   steering toward the CORE of Indonesian usage, not toward some neglected
   periphery -- the worst case for cross-lingual transfer.

METHOD NOTES
------------
The cached emb_*_full.npy files are ALREADY debiased (fullscale_verifier
recovers the debiasing basis by finding their null direction), so they feed the
SAE directly.

Sampling is stratified blocks, not scattered rows: the neighbor file is 8.1GB
and a scattered read of 120k rows costs minutes of seeking, while 40 evenly
spaced contiguous blocks cost 40 seeks and still span the corpus's ordering. A
purely contiguous block would NOT do here -- unlike basis recovery, per-latent
activation rates depend on which documents you look at.

Group sizes are matched before computing r_f, exactly as coverage_gap_analysis
does, because r_f is a ratio of summed masses and is not size-invariant.

Writes: experiments/results/phase03a_dictionary_bias.json
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/home/haznitrama/scale-resources")
sys.path.insert(0, str(ROOT / "autoresearch/exp"))

from e1_sae_gap_discovery import TopKSAE, EXPANSION, TOP_K, GAP_THRESHOLD_R  # noqa: E402
import fullscale_verifier as fv  # noqa: E402

CACHE = ROOT / "autoresearch/exp/cache"
RESULTS = ROOT / "autoresearch/experiments/results/phase03a_dictionary_bias.json"
DICT_SIZE = 768 * EXPANSION

N_BLOCKS = 40
N_PER_LANG = 120_000
SEED = 42

EMB = {"neighbor_ind": "emb_neighbor_ind_full.npy",
       "target_ban": "emb_target_ban_full.npy",
       "target_cbn": "emb_target_cbn_full.npy"}


def stratified_blocks(path, n_want, n_blocks=N_BLOCKS):
    """n_blocks evenly spaced contiguous runs totalling ~n_want rows."""
    a = np.load(CACHE / path, mmap_mode="r")
    n_total = a.shape[0]
    if n_want >= n_total:
        return np.asarray(a, dtype=np.float32), n_total
    per = max(1, n_want // n_blocks)
    starts = np.linspace(0, n_total - per, n_blocks).astype(int)
    out = [np.asarray(a[s:s + per], dtype=np.float32) for s in starts]
    return np.concatenate(out, axis=0), n_total


def sae_activations(x, sae, batch=4096):
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            out.append(sae.encode(torch.from_numpy(x[i:i + batch])).numpy())
    return np.concatenate(out, axis=0)


def main():
    torch.set_num_threads(6)  # the GPU job's dataloader needs the rest
    rng = np.random.default_rng(SEED)

    sae = TopKSAE(768, DICT_SIZE, TOP_K)
    sae.load_state_dict(torch.load(CACHE / "sae_state_full.pt", map_location="cpu"))
    sae.eval()

    res = {
        "exp": "phase03a_dictionary_bias",
        "created": datetime.now(timezone.utc).isoformat(),
        "question": ("Are the gap latents -- and the SAE dictionary they live in -- "
                     "structurally bounded by the high-resource language?"),
        "sae": {"dict_size": DICT_SIZE, "top_k": TOP_K, "d_in": 768,
                "state": "sae_state_full.pt"},
        "gap_rule": {"r_f_threshold": GAP_THRESHOLD_R, "p_threshold": 0.01,
                     "r_f_definition": "target_mass / neighbor_mass"},
    }

    acts, rows_total = {}, {}
    for tag, path in EMB.items():
        x, n_total = stratified_blocks(path, N_PER_LANG)
        rows_total[tag] = n_total
        acts[tag] = sae_activations(x, sae)
        print(f"[{tag}] sampled {len(x):,} of {n_total:,} rows", flush=True)

    total_rows = sum(rows_total.values())
    res["sae_training_composition"] = {
        tag: {"rows": rows_total[tag], "pct": round(100 * rows_total[tag] / total_rows, 2)}
        for tag in rows_total}
    res["sae_training_composition"]["note"] = (
        "priority13 line 176 trains ONE dictionary on the concatenation of all three")

    # ---- A. forward vs reverse gap, group sizes matched ----
    A_n, A_t = acts["neighbor_ind"], acts["target_ban"]
    m = min(len(A_n), len(A_t))
    A_n = A_n[rng.choice(len(A_n), m, replace=False)]
    A_t = A_t[rng.choice(len(A_t), m, replace=False)]

    nb_mass = A_n.sum(axis=0)
    tg_mass = A_t.sum(axis=0)
    fires = (A_n.sum(axis=0) + A_t.sum(axis=0)) > 0
    r_f = tg_mass / (nb_mass + 1e-6)

    fwd = np.where((r_f < GAP_THRESHOLD_R) & fires)[0]           # Indonesian-only
    rev = np.where((r_f > 1.0 / GAP_THRESHOLD_R) & fires)[0]     # Balinese-only

    res["A_gap_asymmetry"] = {
        "matched_group_size": int(m),
        "n_latents_firing_at_all": int(fires.sum()),
        "forward_gap_indonesian_only": int(len(fwd)),
        "reverse_gap_balinese_only": int(len(rev)),
        "asymmetry_ratio": round(len(fwd) / max(1, len(rev)), 3),
        "stored_forward_gap_set_size": int(len(fv.load_gap_index("ban"))),
        # mass, not count, is what decides whether a latent set is worth steering at
        "forward_share_of_indonesian_mass": round(float(nb_mass[fwd].sum() / nb_mass.sum()), 4),
        "forward_share_of_balinese_mass": round(float(tg_mass[fwd].sum() / tg_mass.sum()), 4),
        "reverse_share_of_balinese_mass": round(float(tg_mass[rev].sum() / tg_mass.sum()), 4),
        "reverse_share_of_indonesian_mass": round(float(nb_mass[rev].sum() / nb_mass.sum()), 4),
        "reverse_gap_index": [int(i) for i in rev],
    }

    # ---- B. dictionary utilisation per language ----
    util = {}
    for tag in ("neighbor_ind", "target_ban", "target_cbn"):
        a = acts[tag]
        ever = (a > 0).any(axis=0).sum()
        # atoms carrying the bulk of the mass: how many to reach 90% cumulative
        mass = np.sort(a.sum(axis=0))[::-1]
        c = np.cumsum(mass) / max(1e-9, mass.sum())
        util[tag] = {
            "atoms_ever_firing": int(ever),
            "pct_of_dictionary": round(100 * ever / DICT_SIZE, 2),
            "atoms_for_90pct_mass": int(np.searchsorted(c, 0.90) + 1),
        }
    res["B_dictionary_utilisation"] = util

    # ---- C. where the real gap set sits in the Indonesian mass ranking ----
    gap_idx = fv.load_gap_index("ban")
    # Rank among ACTIVE atoms only. Ranking against all 6,144 is misleading here:
    # only ~1,535 ever fire, so the ~4,600 dead atoms would pad every rank and make
    # a peripheral latent look mid-table.
    active = np.where(fires)[0]
    order = active[np.argsort(-nb_mass[active])]
    rank_of = np.full(DICT_SIZE, -1, dtype=int)
    rank_of[order] = np.arange(len(order))
    gr = rank_of[gap_idx]
    gr = gr[gr >= 0]
    n_active = len(order)
    res["C_gap_set_position"] = {
        "n_gap_latents": int(len(gap_idx)),
        "n_active_atoms": int(n_active),
        "indonesian_mass_rank_median_among_active": int(np.median(gr)),
        "indonesian_mass_rank_median_pctile": round(100 * float(np.median(gr)) / n_active, 1),
        "pct_in_top_decile_of_active_by_indonesian_mass": round(
            100 * float((gr < n_active * 0.1).mean()), 1),
        "share_of_total_indonesian_mass": round(float(nb_mass[gap_idx].sum() / nb_mass.sum()), 4),
        "share_of_total_balinese_mass": round(float(tg_mass[gap_idx].sum() / tg_mass.sum()), 4),
    }

    # ---- D. exemplars for the reverse gap: what DOES Balinese own? ----
    # If the reverse-gap atoms carry real Balinese mass, Arm A targeted the wrong
    # set, and the fix is to steer toward these instead of away from them.
    try:
        chunks = json.loads((CACHE / "chunks_target_ban_full.json").read_text())
        texts = chunks if isinstance(chunks, list) else chunks.get("chunks", [])
        if texts and isinstance(texts[0], dict):
            texts = [t.get("text", "") for t in texts]
        # acts["target_ban"] rows are the stratified sample, not the full corpus, so
        # recover which corpus rows those were.
        n_total = rows_total["target_ban"]
        per = max(1, N_PER_LANG // N_BLOCKS)
        starts = np.linspace(0, n_total - per, N_BLOCKS).astype(int)
        row_ids = np.concatenate([np.arange(s, s + per) for s in starts])
        A_ban_full = acts["target_ban"]
        top_rev = rev[np.argsort(-tg_mass[rev])][:8]
        ex = {}
        for li in top_rev:
            col = A_ban_full[:, li]
            best = np.argsort(-col)[:3]
            ex[int(li)] = [{"activation": round(float(col[b]), 3),
                            "text": texts[row_ids[b]][:220]}
                           for b in best if row_ids[b] < len(texts)]
        res["D_reverse_gap_exemplars"] = ex
    except Exception as e:  # exemplars are diagnostic sugar, not the result
        res["D_reverse_gap_exemplars"] = {"error": f"{type(e).__name__}: {e}"}

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res.items()
                      if k.startswith(("A_", "B_", "C_", "sae_training"))},
                     indent=2, ensure_ascii=False), flush=True)
    print("PHASE03A COMPLETE", flush=True)


if __name__ == "__main__":
    main()
