"""Full-scale gap-latent verifier: text -> LaBSE -> debias -> SAE -> gap coverage.

WHY THIS EXISTS
---------------
The Arm A exemplar pool actually in use (gap_exemplar_pool_ban_filtered.json,
625,432 entries) was built by priority13/13b/13c from:

    embedder   sentence-transformers/LaBSE
    debiasing  corpus-centroid (priority8/9 method), NOT the older parallel-PCA
    SAE        exp/cache/sae_state_full.pt   (TopK, d=768, dict=6144, k=32)
    gap set    151 latents for ban / 182 for cbn

None of the pre-existing scoring code matches that pipeline:

  * e4_intrinsic_eval.coverage_delta_for_lang loads sae_state.pt +
    debias_projection.npy + emb_target_ban.npy -- the SMALL-SCALE, parallel-PCA
    artifacts. Jaccard of its gap set against the full-scale one is 0.006.
  * The eight gap_latents_*.json files on disk all hold exactly 15 latents. They
    are the MAX_GAP_LATENTS_TO_LABEL=15 top-15 *labelling* subset, not the gap
    set. Their overlap with the pool's latents is 0-1 of 15.

So scoring Arm A output with any of those would measure coverage of latents that
Arm A never targeted. This module reconstructs the true full-scale pipeline.

TWO THINGS HAD TO BE RECOVERED, BECAUSE priority13 NEVER SAVED THEM
-------------------------------------------------------------------
1. The 151-latent gap index. priority13c holds it in `gap_idx_full` and writes
   only counts to its results JSON. Recovered from the distinct `latent` values
   of gap_exemplar_pool_ban_full.json -> exactly 151, matching the logged
   n_gap_latents_full_scale. The filtered pool's 131 are a strict subset (20
   latents lost every exemplar to filtering).

2. The debiasing bases. priority13 computes basis_ban / basis_shared at runtime
   and saves only the already-debiased embeddings. But project_out removes a
   rank-1 direction, so the saved matrix has exactly one null direction, and
   that direction IS the basis (sign-ambiguous, which project_out is invariant
   to). Recovered as the smallest right singular vector; validated by checking
   the singular spectrum really does have one near-zero and a clear gap to the
   next.

WHICH BASIS APPLIES TO WHAT
   neighbor/Indonesian text  -> basis_shared  (as priority13 embedded it)
   target Balinese text      -> basis_ban     (generated Balinese is a candidate
                                               addition to the target pool)
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/haznitrama/scale-resources/autoresearch/exp")
from e1_sae_gap_discovery import TopKSAE, EXPANSION, TOP_K

CACHE = Path("/home/haznitrama/scale-resources/autoresearch/exp/cache")
DICT_SIZE = 768 * EXPANSION  # 6144

_labse = None
_sae = None
_bases = {}


def get_labse(device="cpu"):
    """CPU by default: the mixing-curve training job owns the GPU (rule D013)."""
    global _labse
    if _labse is None:
        from sentence_transformers import SentenceTransformer
        _labse = SentenceTransformer("sentence-transformers/LaBSE", device=device)
    return _labse


def get_sae(device="cpu"):
    global _sae
    if _sae is None:
        sae = TopKSAE(768, DICT_SIZE, TOP_K).to(device)
        sae.load_state_dict(torch.load(CACHE / "sae_state_full.pt", map_location=device))
        sae.eval()
        _sae = sae
    return _sae


def recover_basis(emb_path, n_sample=20000, offset=0):
    """Smallest right singular vector of a debiased embedding matrix == the rank-1
    direction that was projected out. Returns (basis (1,768), diagnostics).

    A CONTIGUOUS block is used, not a random sample. Every row of the debiased
    matrix lies in the same 767-dim subspace, so any block spanning it recovers
    the same null direction -- and on the 8.1GB neighbor file a scattered read of
    20k rows takes minutes while a contiguous one takes seconds. The
    null_gap_ratio diagnostic confirms the block did span the subspace.
    """
    a = np.load(CACHE / emb_path, mmap_mode="r")
    n = min(n_sample, a.shape[0] - offset)
    x = np.asarray(a[offset:offset + n], dtype=np.float64)
    # project_out is linear about the origin -- do NOT mean-centre
    _, s, vt = np.linalg.svd(x, full_matrices=False)
    basis = vt[-1:].astype(np.float32)
    diag = {
        "rows_sampled": int(x.shape[0]),
        "smallest_sv": float(s[-1]),
        "second_smallest_sv": float(s[-2]),
        "largest_sv": float(s[0]),
        # a genuine single null direction => smallest is orders of magnitude below
        # the next one. This is the check that the recovery is real.
        "null_gap_ratio": float(s[-2] / (s[-1] + 1e-12)),
        "residual_along_basis": float(np.abs(x @ basis.T).max()),
    }
    return basis, diag


def get_basis(kind):
    """kind: 'ban' | 'cbn' | 'shared'. Cached to disk -- recovery needs a 20k-row
    read of files up to 8.1GB, which is not worth repeating per process."""
    if kind in _bases:
        return _bases[kind]
    npy = CACHE / f"debias_basis_{kind}_fullscale.npy"
    jsn = CACHE / f"debias_basis_{kind}_fullscale.json"
    if npy.exists():
        _bases[kind] = (np.load(npy), json.loads(jsn.read_text()) if jsn.exists() else {})
        return _bases[kind]
    path = {"ban": "emb_target_ban_full.npy",
            "cbn": "emb_target_cbn_full.npy",
            "shared": "emb_neighbor_ind_full.npy"}[kind]
    basis, diag = recover_basis(path)
    np.save(npy, basis)
    jsn.write_text(json.dumps(diag, indent=2))
    _bases[kind] = (basis, diag)
    return _bases[kind]


def load_gap_index(lang_code="ban"):
    p = CACHE / f"gap_latent_index_{lang_code}_fullscale.json"
    if p.exists():
        return np.array(json.loads(p.read_text()), dtype=np.int64)
    pool = json.loads((CACHE / f"gap_exemplar_pool_{lang_code}_full.json").read_text())
    idx = np.array(sorted({int(x["latent"]) for x in pool}), dtype=np.int64)
    p.write_text(json.dumps([int(i) for i in idx]))
    return idx


def project_out(emb, basis):
    return emb - (emb @ basis.T) @ basis


def activations(texts, basis_kind, device="cpu", batch_size=64):
    """texts -> (n, DICT_SIZE) sparse-by-construction SAE activations."""
    model = get_labse(device)
    emb = model.encode(list(texts), batch_size=batch_size, show_progress_bar=False,
                       convert_to_numpy=True)
    basis, _ = get_basis(basis_kind)
    emb_d = project_out(emb.astype(np.float32), basis)
    sae = get_sae(device)
    with torch.no_grad():
        acts = sae.encode(torch.from_numpy(emb_d).to(device)).cpu().numpy()
    return acts


def gap_coverage(texts, basis_kind="ban", lang_code="ban", device="cpu"):
    """Per-text count of gap latents that fire, plus the chance-level null.

    TOP_K=32 of DICT_SIZE=6144 latents fire per text, so a text with no real
    relationship to the gap set still hits, in expectation,
    n_gap * TOP_K / DICT_SIZE latents. That is the number any result must beat.
    """
    gap_idx = load_gap_index(lang_code)
    acts = activations(texts, basis_kind, device=device)
    fired = (acts[:, gap_idx] > 0)
    return {
        "n_texts": len(texts),
        "n_gap_latents": int(len(gap_idx)),
        "per_text_count": fired.sum(axis=1).astype(int),
        "mean_fired": float(fired.sum(axis=1).mean()),
        "frac_zero": float((fired.sum(axis=1) == 0).mean()),
        "chance_mean": float(len(gap_idx) * TOP_K / DICT_SIZE),
        "gap_mass": float(acts[:, gap_idx].sum(axis=1).mean()),
        "total_mass": float(acts.sum(axis=1).mean()),
    }
