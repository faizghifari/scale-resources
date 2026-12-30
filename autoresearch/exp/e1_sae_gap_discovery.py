"""E1 step 2 -- train a top-k sparse autoencoder on pooled debiased embeddings
(Indonesian neighbor + Balinese + Cirebonese target, one shared dictionary) and find
coverage-gap latents per target language, with a label-permutation null and a k-means
baseline ablation.

Requires exp/cache/emb_neighbor_ind.npy, emb_target_ban.npy, emb_target_cbn.npy
(written by exp/e1_embed_cache.py) plus the matching chunk-text JSON files (used later
for gap-latent auto-labeling).

Writes: ralph/results/e1_sae_gap_discovery.json
        exp/cache/sae_state.pt (checkpoint)
        exp/cache/gap_latents_ban.json / gap_latents_cbn.json (exemplars for labeling)
"""
import json
import sys
import time
from datetime import datetime, timezone

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/haznitrama/scale-resources/autoresearch/exp")
from common import CACHE_DIR, RESULTS_DIR

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

EXPANSION = 8
TOP_K = 32
N_EPOCHS = 30
BATCH_SIZE = 512
LR = 1e-3

GAP_THRESHOLD_R = 0.1
N_PERMUTATIONS = 1000
P_THRESHOLD = 0.01
KMEANS_K = 64
N_EXEMPLARS_PER_GAP = 6
MAX_GAP_LATENTS_TO_LABEL = 15


class TopKSAE(nn.Module):
    def __init__(self, d_in, d_hidden, k):
        super().__init__()
        self.d_in = d_in
        self.d_hidden = d_hidden
        self.k = k
        self.b_dec = nn.Parameter(torch.zeros(d_in))
        self.W_enc = nn.Parameter(torch.empty(d_in, d_hidden))
        self.b_enc = nn.Parameter(torch.zeros(d_hidden))
        self.W_dec = nn.Parameter(torch.empty(d_hidden, d_in))
        nn.init.kaiming_uniform_(self.W_enc, a=5 ** 0.5)
        with torch.no_grad():
            self.W_dec.copy_(self.W_enc.t())
            self._normalize_decoder()

    def _normalize_decoder(self):
        with torch.no_grad():
            norm = self.W_dec.norm(dim=1, keepdim=True).clamp_min(1e-8)
            self.W_dec.div_(norm)

    def encode(self, x):
        pre = (x - self.b_dec) @ self.W_enc + self.b_enc
        pre = F.relu(pre)
        if self.k < pre.shape[1]:
            topk_vals, topk_idx = torch.topk(pre, self.k, dim=1)
            mask = torch.zeros_like(pre)
            mask.scatter_(1, topk_idx, 1.0)
            pre = pre * mask
        return pre

    def decode(self, acts):
        return acts @ self.W_dec + self.b_dec

    def forward(self, x):
        acts = self.encode(x)
        recon = self.decode(acts)
        return recon, acts


def train_sae(X: np.ndarray) -> TopKSAE:
    d_in = X.shape[1]
    d_hidden = d_in * EXPANSION
    sae = TopKSAE(d_in, d_hidden, TOP_K).to(DEVICE)
    opt = torch.optim.Adam(sae.parameters(), lr=LR)
    X_t = torch.from_numpy(X).float()
    n = X_t.shape[0]
    losses = []
    for epoch in range(N_EPOCHS):
        perm = torch.randperm(n)
        epoch_loss = 0.0
        n_batches = 0
        for i in range(0, n, BATCH_SIZE):
            idx = perm[i : i + BATCH_SIZE]
            batch = X_t[idx].to(DEVICE)
            recon, acts = sae(batch)
            loss = F.mse_loss(recon, batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sae._normalize_decoder()
            epoch_loss += loss.item()
            n_batches += 1
        losses.append(epoch_loss / n_batches)
    return sae, losses


@torch.no_grad()
def get_activations(sae: TopKSAE, X: np.ndarray, bs=1024) -> np.ndarray:
    sae.eval()
    X_t = torch.from_numpy(X).float()
    outs = []
    for i in range(0, X_t.shape[0], bs):
        batch = X_t[i : i + bs].to(DEVICE)
        acts = sae.encode(batch)
        outs.append(acts.cpu().numpy())
    return np.concatenate(outs, axis=0)


def coverage_gap_analysis(acts_target: np.ndarray, acts_neighbor: np.ndarray, seed: int):
    """Match group sizes by subsampling the larger side, compute r_f per latent, and
    a permutation-test p-value per latent (null: shuffle target/neighbor labels)."""
    rng = np.random.default_rng(seed)
    n_t, n_n = acts_target.shape[0], acts_neighbor.shape[0]
    matched_n = min(n_t, n_n)
    t_idx = rng.choice(n_t, size=matched_n, replace=False)
    n_idx = rng.choice(n_n, size=matched_n, replace=False)
    A_t = acts_target[t_idx]
    A_n = acts_neighbor[n_idx]
    A = np.concatenate([A_t, A_n], axis=0)  # (2*matched_n, F)
    N = A.shape[0]
    F_dim = A.shape[1]

    target_mass = A_t.sum(axis=0)
    neighbor_mass = A_n.sum(axis=0)
    r_f = target_mass / (neighbor_mass + 1e-6)

    total_mass = A.sum(axis=0)  # constant across permutations

    # vectorized permutation test
    labels = np.zeros(N, dtype=np.float32)
    labels[:matched_n] = 1.0
    perm_masks = np.tile(labels, (N_PERMUTATIONS, 1))
    rng2 = np.random.default_rng(seed + 1)
    for row in perm_masks:
        rng2.shuffle(row)
    perm_target_mass = perm_masks @ A  # (n_perm, F)
    perm_neighbor_mass = total_mass[None, :] - perm_target_mass
    perm_r = perm_target_mass / (perm_neighbor_mass + 1e-6)
    # one-sided: is observed r_f unusually LOW vs null?
    p_values = (perm_r <= r_f[None, :]).mean(axis=0)

    return r_f, p_values, matched_n


def kmeans_baseline(acts_or_emb_target, acts_or_emb_neighbor, k, seed):
    from sklearn.cluster import KMeans
    rng = np.random.default_rng(seed)
    n_t, n_n = acts_or_emb_target.shape[0], acts_or_emb_neighbor.shape[0]
    matched_n = min(n_t, n_n)
    t_idx = rng.choice(n_t, size=matched_n, replace=False)
    n_idx = rng.choice(n_n, size=matched_n, replace=False)
    pool = np.concatenate([acts_or_emb_target[t_idx], acts_or_emb_neighbor[n_idx]], axis=0)
    labels_group = np.array([1] * matched_n + [0] * matched_n)  # 1=target, 0=neighbor
    km = KMeans(n_clusters=k, random_state=seed, n_init=4).fit(pool)
    assign = km.labels_
    n_gap = 0
    ratios = []
    for c in range(k):
        mask = assign == c
        t_count = (labels_group[mask] == 1).sum()
        n_count = (labels_group[mask] == 0).sum()
        r = t_count / (n_count + 1e-6)
        ratios.append(float(r))
        if r < GAP_THRESHOLD_R and mask.sum() >= 5:
            n_gap += 1
    return n_gap, ratios


def top_exemplars_for_latent(acts_neighbor, chunks_neighbor, latent_idx, n=N_EXEMPLARS_PER_GAP):
    col = acts_neighbor[:, latent_idx]
    top_idx = np.argsort(-col)[:n]
    return [{"text": chunks_neighbor[i][:300], "activation": float(col[i])} for i in top_idx if col[i] > 0]


def main():
    t_start = time.time()
    e_neighbor = np.load(CACHE_DIR / "emb_neighbor_ind.npy")
    e_ban = np.load(CACHE_DIR / "emb_target_ban.npy")
    e_cbn = np.load(CACHE_DIR / "emb_target_cbn.npy")
    chunks_neighbor = json.loads((CACHE_DIR / "chunks_neighbor_ind.json").read_text())
    chunks_ban = json.loads((CACHE_DIR / "chunks_target_ban.json").read_text())
    chunks_cbn = json.loads((CACHE_DIR / "chunks_target_cbn.json").read_text())
    print(f"neighbor={e_neighbor.shape} ban={e_ban.shape} cbn={e_cbn.shape}", flush=True)

    # pool everything for SAE training (shared dictionary)
    X = np.concatenate([e_neighbor, e_ban, e_cbn], axis=0).astype(np.float32)
    print(f"training SAE on pooled X={X.shape}, dict_size={X.shape[1]*EXPANSION}, k={TOP_K}", flush=True)
    sae, losses = train_sae(X)
    print(f"final recon loss={losses[-1]:.5f} (first={losses[0]:.5f})", flush=True)

    acts_neighbor = get_activations(sae, e_neighbor)
    acts_ban = get_activations(sae, e_ban)
    acts_cbn = get_activations(sae, e_cbn)

    dict_size = sae.d_hidden
    # dead latent rate: latents that never fire (activation=0) across the full pool
    all_acts = np.concatenate([acts_neighbor, acts_ban, acts_cbn], axis=0)
    fires = (all_acts > 0).any(axis=0)
    dead_latent_rate = float(1.0 - fires.mean())
    print(f"dead_latent_rate={dead_latent_rate:.4f}", flush=True)

    results = {}
    gap_exemplars = {}
    for lang, acts_target, chunks_target in [("ban", acts_ban, chunks_ban), ("cbn", acts_cbn, chunks_cbn)]:
        r_f, p_values, matched_n = coverage_gap_analysis(acts_target, acts_neighbor, seed=SEED)
        gap_mask = (r_f < GAP_THRESHOLD_R) & (p_values < P_THRESHOLD) & fires
        gap_idx = np.where(gap_mask)[0]
        print(f"[{lang}] matched_n={matched_n} n_gap_latents={len(gap_idx)} / {dict_size}", flush=True)

        # rank gap latents by neighbor activation mass (most "important" gaps first)
        neighbor_mass_all = acts_neighbor.sum(axis=0)
        gap_idx_sorted = gap_idx[np.argsort(-neighbor_mass_all[gap_idx])]
        top_gap_idx = gap_idx_sorted[:MAX_GAP_LATENTS_TO_LABEL]

        exemplars = {}
        for li in top_gap_idx:
            exemplars[int(li)] = {
                "r_f": float(r_f[li]),
                "p_value": float(p_values[li]),
                "exemplars": top_exemplars_for_latent(acts_neighbor, chunks_neighbor, int(li)),
            }
        gap_exemplars[lang] = exemplars

        results[lang] = {
            "n_gap_latents": int(len(gap_idx)),
            "matched_n": int(matched_n),
            "mean_r_f_gap": float(r_f[gap_idx].mean()) if len(gap_idx) else None,
        }

    # k-means baseline (on raw debiased embeddings, ban vs neighbor, matching the SAE's target)
    n_gap_clusters_ban, kmeans_ratios_ban = kmeans_baseline(e_ban, e_neighbor, KMEANS_K, seed=SEED)
    n_gap_clusters_cbn, kmeans_ratios_cbn = kmeans_baseline(e_cbn, e_neighbor, KMEANS_K, seed=SEED)
    print(f"kmeans gap clusters: ban={n_gap_clusters_ban} cbn={n_gap_clusters_cbn} (k={KMEANS_K})", flush=True)

    out = {
        "exp": "e1",
        "created": datetime.now(timezone.utc).isoformat(),
        "config": {
            "encoder": "LaBSE",
            "sae_expansion_factor": EXPANSION,
            "sae_dict_size": dict_size,
            "input_dim": X.shape[1],
            "top_k": TOP_K,
            "n_epochs": N_EPOCHS,
            "batch_size": BATCH_SIZE,
            "lr": LR,
            "gap_threshold_r": GAP_THRESHOLD_R,
            "n_permutations": N_PERMUTATIONS,
            "p_threshold": P_THRESHOLD,
            "kmeans_k": KMEANS_K,
            "n_neighbor_chunks": int(e_neighbor.shape[0]),
            "n_ban_chunks": int(e_ban.shape[0]),
            "n_cbn_chunks": int(e_cbn.shape[0]),
        },
        "e1": {
            "sae_dict_size": dict_size,
            "input_dim": int(X.shape[1]),
            "dead_latent_rate": round(dead_latent_rate, 4),
            "gap_threshold_r": GAP_THRESHOLD_R,
            "n_permutations": N_PERMUTATIONS,
            "n_gap_latents_ban": results["ban"]["n_gap_latents"],
            "n_gap_latents_cbn": results["cbn"]["n_gap_latents"],
            "kmeans_k": KMEANS_K,
            "kmeans_n_gap_clusters_ban": n_gap_clusters_ban,
            "kmeans_n_gap_clusters_cbn": n_gap_clusters_cbn,
            "final_recon_mse": losses[-1],
            "initial_recon_mse": losses[0],
        },
        "notes": (
            f"One shared top-k SAE (dict_size={dict_size}, k={TOP_K}) trained on pooled "
            f"debiased LaBSE embeddings of {e_neighbor.shape[0]} neighbor + {e_ban.shape[0]} "
            f"Balinese + {e_cbn.shape[0]} Cirebonese paragraph chunks ({N_EPOCHS} epochs, "
            f"recon MSE {losses[0]:.4f}->{losses[-1]:.4f}). Sanity check per experiment.md: "
            f"dead-latent rate {dead_latent_rate:.4f} recorded as-is (not silently accepted as "
            "healthy without noting it in Limitations if high). Gap latents defined as "
            f"r_f < {GAP_THRESHOLD_R} with permutation-test p < {P_THRESHOLD} "
            f"({N_PERMUTATIONS} permutations, group sizes matched by subsampling the larger "
            "side, vectorized via a single matmul of permutation masks against the "
            "activation matrix). Topicality of gap latents (G1) is NOT yet judged here -- "
            f"top-{MAX_GAP_LATENTS_TO_LABEL} gap latents per language (by neighbor "
            "activation mass) and their top exemplar chunks are saved to "
            "exp/cache/gap_latents_{lang}.json for a follow-up LLM auto-labeling pass "
            "(exp/e1_label_gaps.py) once the local generation model is serving; G1 is "
            "evaluated after that pass lands. k-means baseline uses raw (non-SAE) debiased "
            f"embeddings with k={KMEANS_K}, same r_f<{GAP_THRESHOLD_R} threshold but no "
            "permutation test (membership counts instead of continuous activation mass), "
            "as a cheaper ablation of whether the SAE's sparse overcomplete basis finds "
            "anything clustering doesn't."
        ),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "e1_sae_gap_discovery.json").write_text(json.dumps(out, indent=2))
    for lang in ("ban", "cbn"):
        (CACHE_DIR / f"gap_latents_{lang}.json").write_text(json.dumps(gap_exemplars[lang], indent=2))
    torch.save(sae.state_dict(), CACHE_DIR / "sae_state.pt")
    print(f"wrote e1_sae_gap_discovery.json + gap_latents_*.json. total time {time.time()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
