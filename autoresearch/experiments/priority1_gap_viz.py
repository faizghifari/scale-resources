"""Priority 1 (this run's addition, not part of the original pipeline):

(a) Gap-latent activation check: for each language (ban, cbn) and each arm
    (A=gap-guided, B=random, C=prior topic-based), embed that arm's PASSING
    generated docs with LaBSE, apply the frozen debiasing projection
    (exp/cache/debias_projection.npy), get activations on the frozen SAE
    (exp/cache/sae_state.pt), and compute per-doc how many of that language's
    gap latents fire (activation > 0) and how much total activation mass they
    carry. Gap latent index sets are recomputed deterministically (same code,
    same seed as exp/e1_sae_gap_discovery.py / e1_dump_gap_exemplar_pool.py)
    from the frozen cached embeddings -- NOT retrained.

(b) 2D PCA visualization per language: real target-language corpus (frozen
    cache), real Indonesian neighbor corpus (frozen cache, subsampled), and
    the 3 arms' generated docs (debiased embeddings from step a), fit and
    plotted together so it's visually clear whether Arm A's generated points
    concentrate in a different region than Arm B/C's.

Writes:
  autoresearch/experiments/results/priority1_gap_activation.json
  autoresearch/experiments/figures/gap_viz_ban.png
  autoresearch/experiments/figures/gap_viz_cbn.png

Run from repo root: /home/haznitrama/scale-resources/.venv/bin/python
  autoresearch/experiments/priority1_gap_viz.py
"""
import json
import sys
from datetime import datetime, timezone

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/haznitrama/scale-resources/autoresearch/exp")
from common import CACHE_DIR
from e1_sae_gap_discovery import (
    TopKSAE, get_activations, coverage_gap_analysis, DEVICE, SEED,
    GAP_THRESHOLD_R, P_THRESHOLD, EXPANSION, TOP_K,
)

RESULTS_OUT = CACHE_DIR.parent.parent / "experiments" / "results"
FIG_OUT = CACHE_DIR.parent.parent / "experiments" / "figures"
RESULTS_OUT.mkdir(parents=True, exist_ok=True)
FIG_OUT.mkdir(parents=True, exist_ok=True)

RNG_SEED = 42
N_REAL_SUBSAMPLE = 2000  # points per real corpus in the PCA plot (readability + speed)

# dataviz-skill-validated categorical colors (first 3 slots pass all-pairs CVD checks
# in both light/dark; light-mode contrast WARN on aqua is satisfied via visible legend
# labels, i.e. the "relief rule").
COLOR_ARM_A = "#2a78d6"  # blue
COLOR_ARM_B = "#eb6834"  # orange
COLOR_ARM_C = "#1baf7a"  # aqua
COLOR_REAL_NEIGHBOR = "#c9c7bd"  # neutral light gray (context layer, not focal)
COLOR_REAL_TARGET = "#7a7873"    # neutral darker gray (context layer, not focal)

_labse = None


def get_labse():
    global _labse
    if _labse is None:
        from sentence_transformers import SentenceTransformer
        _labse = SentenceTransformer("sentence-transformers/LaBSE", device=DEVICE)
    return _labse


def embed_and_debias(texts, basis):
    if not texts:
        return np.zeros((0, basis.shape[1]), dtype=np.float32)
    model = get_labse()
    emb = model.encode(texts, batch_size=64, show_progress_bar=False, convert_to_numpy=True)
    coeffs = emb @ basis.T
    return (emb - coeffs @ basis).astype(np.float32)


def load_passing_texts(path):
    docs = [json.loads(l) for l in open(path)]
    return [d["text"] for d in docs if d.get("passed")]


def load_sae(d_in):
    sae = TopKSAE(d_in, d_in * EXPANSION, TOP_K).to(DEVICE)
    sae.load_state_dict(torch.load(CACHE_DIR / "sae_state.pt", map_location=DEVICE))
    sae.eval()
    return sae


def recompute_gap_idx(acts_target, acts_neighbor, fires):
    r_f, p_values, matched_n = coverage_gap_analysis(acts_target, acts_neighbor, seed=SEED)
    gap_mask = (r_f < GAP_THRESHOLD_R) & (p_values < P_THRESHOLD) & fires
    return np.where(gap_mask)[0]


def per_doc_gap_stats(acts_docs, gap_idx):
    """Per doc: how many gap latents fire (act>0), and total activation mass over
    the gap-latent subset. Returns arrays of length n_docs (empty-safe)."""
    if acts_docs.shape[0] == 0 or len(gap_idx) == 0:
        return np.array([]), np.array([])
    sub = acts_docs[:, gap_idx]
    n_fired = (sub > 0).sum(axis=1)
    mass = sub.sum(axis=1)
    return n_fired, mass


def main():
    out_json = {
        "created": datetime.now(timezone.utc).isoformat(),
        "notes": (
            "Priority-1 gap-latent activation check and embedding-space visualization, "
            "produced this run. Gap latent index sets recomputed deterministically "
            "(same code/seed as exp/e1_sae_gap_discovery.py) from frozen cached "
            "embeddings + frozen sae_state.pt + frozen debias_projection.npy -- no "
            "retraining. Per-doc gap-latent fire count = number of this language's gap "
            "latents with activation>0 for that doc (out of the language's total gap "
            "latent count, matching report.md Section 5.2's 78 (ban) / 145 (cbn)). "
            "Per-doc gap mass = sum of SAE activations restricted to gap-latent columns."
        ),
        "languages": {},
    }

    basis = np.load(CACHE_DIR / "debias_projection.npy")
    e_neighbor = np.load(CACHE_DIR / "emb_neighbor_ind.npy")
    d_in = e_neighbor.shape[1]
    sae = load_sae(d_in)
    acts_neighbor = get_activations(sae, e_neighbor)

    rng = np.random.default_rng(RNG_SEED)

    for lang_code, lang_name in [("ban", "balinese"), ("cbn", "cirebonese")]:
        print(f"=== {lang_code} ===", flush=True)
        e_target = np.load(CACHE_DIR / f"emb_target_{lang_code}.npy")
        acts_target = get_activations(sae, e_target)
        all_acts = np.concatenate([acts_neighbor, acts_target], axis=0)
        fires = (all_acts > 0).any(axis=0)

        gap_idx = recompute_gap_idx(acts_target, acts_neighbor, fires)
        n_gap = len(gap_idx)
        print(f"[{lang_code}] recomputed n_gap_latents={n_gap}", flush=True)

        # arm doc paths (existing pipeline's cache convention, "passed" field).
        # Uses the COMBINED pilot+scale-up files (400 docs/arm for A/B, this run's
        # Priority-2 generation merged with the original 100-doc pilot) rather than
        # the pilot-only files, for the most statistically robust final figures.
        arm_paths = {
            "A": CACHE_DIR / f"gen_{lang_code}_A_combined_scaleup.jsonl",
            "B": CACHE_DIR / f"gen_{lang_code}_B_combined_scaleup.jsonl",
            "C": CACHE_DIR / f"arm_c_{lang_code}.jsonl",
        }

        arm_debiased_emb = {}
        arm_stats = {}
        for arm, path in arm_paths.items():
            texts = load_passing_texts(path)
            emb_d = embed_and_debias(texts, basis)
            arm_debiased_emb[arm] = emb_d
            acts_docs = get_activations(sae, emb_d) if emb_d.shape[0] else np.zeros((0, sae.d_hidden))
            n_fired, mass = per_doc_gap_stats(acts_docs, gap_idx)
            arm_stats[arm] = {
                "n_docs": len(texts),
                "mean_gap_latents_fired_per_doc": round(float(n_fired.mean()), 3) if len(n_fired) else None,
                "mean_gap_activation_mass_per_doc": round(float(mass.mean()), 5) if len(mass) else None,
                "pct_gap_latents_of_total": round(100.0 * (float(n_fired.mean()) / n_gap), 2) if len(n_fired) and n_gap else None,
            }
            print(f"[{lang_code}][{arm}] n_docs={len(texts)} "
                  f"mean_fired={arm_stats[arm]['mean_gap_latents_fired_per_doc']} "
                  f"mean_mass={arm_stats[arm]['mean_gap_activation_mass_per_doc']}", flush=True)

        # reference rows: real corpora themselves, for sanity/context (NOT one of the
        # 3 requested arms, reported separately so it doesn't clutter the arm table)
        real_target_fired, real_target_mass = per_doc_gap_stats(acts_target, gap_idx)
        real_neighbor_fired, real_neighbor_mass = per_doc_gap_stats(acts_neighbor, gap_idx)
        reference_stats = {
            "real_target_corpus": {
                "n_chunks": int(acts_target.shape[0]),
                "mean_gap_latents_fired_per_chunk": round(float(real_target_fired.mean()), 3),
                "mean_gap_activation_mass_per_chunk": round(float(real_target_mass.mean()), 5),
            },
            "real_neighbor_corpus": {
                "n_chunks": int(acts_neighbor.shape[0]),
                "mean_gap_latents_fired_per_chunk": round(float(real_neighbor_fired.mean()), 3),
                "mean_gap_activation_mass_per_chunk": round(float(real_neighbor_mass.mean()), 5),
            },
        }
        print(f"[{lang_code}][real_target] mean_fired={reference_stats['real_target_corpus']['mean_gap_latents_fired_per_chunk']}", flush=True)
        print(f"[{lang_code}][real_neighbor] mean_fired={reference_stats['real_neighbor_corpus']['mean_gap_latents_fired_per_chunk']}", flush=True)

        out_json["languages"][lang_code] = {
            "n_gap_latents": int(n_gap),
            "arms": arm_stats,
            "reference": reference_stats,
        }

        # ---- PCA visualization ----
        n_real_target = min(N_REAL_SUBSAMPLE, e_target.shape[0])
        n_real_neighbor = min(N_REAL_SUBSAMPLE, e_neighbor.shape[0])
        idx_target = rng.choice(e_target.shape[0], size=n_real_target, replace=False)
        idx_neighbor = rng.choice(e_neighbor.shape[0], size=n_real_neighbor, replace=False)
        sub_target = e_target[idx_target]
        sub_neighbor = e_neighbor[idx_neighbor]

        pool_parts = [sub_neighbor, sub_target]
        pool_labels = (["real_neighbor"] * len(sub_neighbor)) + (["real_target"] * len(sub_target))
        for arm in ("A", "B", "C"):
            e = arm_debiased_emb[arm]
            if e.shape[0]:
                pool_parts.append(e)
                pool_labels.extend([f"arm_{arm}"] * e.shape[0])
        pool = np.concatenate(pool_parts, axis=0)

        from sklearn.decomposition import PCA
        pca = PCA(n_components=2, random_state=RNG_SEED)
        proj = pca.fit_transform(pool)
        print(f"[{lang_code}] PCA explained_variance_ratio={pca.explained_variance_ratio_}", flush=True)

        pool_labels = np.array(pool_labels)

        fig, ax = plt.subplots(figsize=(8, 6.5), dpi=150)
        fig.patch.set_facecolor("#fcfcfb")
        ax.set_facecolor("#fcfcfb")

        def scatter_group(label, color, size, alpha, zorder):
            mask = pool_labels == label
            if mask.sum() == 0:
                return
            ax.scatter(proj[mask, 0], proj[mask, 1], s=size, c=color, alpha=alpha,
                       linewidths=0, zorder=zorder, label=None)

        # context layers first (gray, low alpha, behind)
        scatter_group("real_neighbor", COLOR_REAL_NEIGHBOR, 6, 0.35, 1)
        scatter_group("real_target", COLOR_REAL_TARGET, 6, 0.45, 2)
        # focal categorical layers on top
        scatter_group("arm_A", COLOR_ARM_A, 16, 0.85, 3)
        scatter_group("arm_B", COLOR_ARM_B, 16, 0.85, 4)
        scatter_group("arm_C", COLOR_ARM_C, 22, 0.9, 5)

        # manual legend with visible labels (relief rule for the aqua contrast WARN)
        import matplotlib.lines as mlines
        legend_handles = [
            mlines.Line2D([], [], color=COLOR_REAL_NEIGHBOR, marker='o', linestyle='None',
                          markersize=6, label=f"Real Indonesian (neighbor), n={n_real_neighbor} (subsample)"),
            mlines.Line2D([], [], color=COLOR_REAL_TARGET, marker='o', linestyle='None',
                          markersize=6, label=f"Real {lang_name.capitalize()} (target), n={n_real_target} (subsample)"),
            mlines.Line2D([], [], color=COLOR_ARM_A, marker='o', linestyle='None',
                          markersize=7, label=f"Arm A gap-guided, n={arm_stats['A']['n_docs']}"),
            mlines.Line2D([], [], color=COLOR_ARM_B, marker='o', linestyle='None',
                          markersize=7, label=f"Arm B random, n={arm_stats['B']['n_docs']}"),
            mlines.Line2D([], [], color=COLOR_ARM_C, marker='o', linestyle='None',
                          markersize=7, label=f"Arm C prior topic-based, n={arm_stats['C']['n_docs']}"),
        ]
        ax.legend(handles=legend_handles, loc="best", fontsize=8, framealpha=0.9,
                  facecolor="#fcfcfb", edgecolor="#d8d6cc")

        ax.set_title(
            f"Debiased LaBSE embedding space (PCA 2D): {lang_name} target vs.\n"
            f"Indonesian neighbor vs. generated arms A/B/C",
            fontsize=11, color="#0b0b0b", loc="left",
        )
        ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)", fontsize=9, color="#52514e")
        ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)", fontsize=9, color="#52514e")
        ax.tick_params(colors="#52514e", labelsize=8)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color("#d8d6cc")

        fig.tight_layout()
        fig_path = FIG_OUT / f"gap_viz_{lang_code}.png"
        fig.savefig(fig_path, facecolor=fig.get_facecolor())
        plt.close(fig)
        print(f"[{lang_code}] wrote {fig_path}", flush=True)

    out_path = RESULTS_OUT / "priority1_gap_activation_final.json"
    out_path.write_text(json.dumps(out_json, indent=2, ensure_ascii=False))
    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
