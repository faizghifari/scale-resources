"""Phase 03d: how much of the gap analysis was computed on text that is not Balinese?

WHY
---
phase03a found that the 97 "Balinese-owned" reverse-gap latents carry 13.7% of
Balinese activation mass, against 0.13% for the 151 forward-gap latents Arm A
actually targeted. That makes the reverse gap the obvious thing to steer toward
instead -- but reading its top exemplars stops that plan cold:

    latent  746   "set in a ring ringPaymaster ringPAmasto ringPaymaster"
    latent 2592   "concave ring cz ring women heart ring set fashion jewelry..."
    latent 1819   "Kuht tarilacna ke luhlahlfongi luhn muhtwacn misineri..."
    latent 2795   "merupa bebaosan ngenenin indik pedarma suakan"        <- real
    latent 4313   "Tetujon iraga mabanyu pinaruh wantah nyuciang raga..."  <- real

Two of the five are English e-commerce spam and one is some other language.
There is a plausible mechanism for the English: `ring` is a high-frequency
BALINESE preposition ("in/at"), and a keyword- or frequency-based corpus filter
that trusted it would happily admit English jewellery listings. This file tests
that mechanism rather than asserting it.

The stake is not tidiness. The corpus audited here, chunks_target_ban_full.json,
is the one priority13 ran gap discovery on. Contamination in it does not just
add noise -- it manufactures latents. A cluster of English spam inside the
"Balinese" side is, to the r_f test, a direction Balinese owns and Indonesian
does not: a perfect reverse-gap latent made entirely of junk. So the 13.7%
figure is an upper bound, and the usable part of it is what this measures.

METHOD
------
Language assignment is a transparent function-word heuristic, not a trained LID
model -- no LID checkpoint is available offline here, and the discrimination
required (Balinese vs English vs Indonesian vs other) is easy enough that
function words do it reliably. Balinese and Indonesian share Austronesian
vocabulary, so the Balinese profile uses forms that are distinctively Balinese
(sané, punika, wantah, ida, dané, ipun, miwah, sapunika) and Indonesian uses
forms Balinese does not (yang, dengan, untuk, adalah, tidak, akan, dari).
Documents matching nothing are reported as "unknown" rather than forced into a
class.

Writes: experiments/results/phase03d_gap_corpus_contamination.json
"""
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/home/haznitrama/scale-resources")
sys.path.insert(0, str(ROOT / "autoresearch/exp"))
from e1_sae_gap_discovery import TopKSAE, EXPANSION, TOP_K  # noqa: E402
import fullscale_verifier as fv  # noqa: E402

CACHE = ROOT / "autoresearch/exp/cache"
RESULTS = ROOT / "autoresearch/experiments/results/phase03d_gap_corpus_contamination.json"
DICT_SIZE = 768 * EXPANSION
N_BLOCKS, N_PER_LANG, SEED = 40, 120_000, 42
TOP_EXEMPLARS = 20

WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)

BALINESE = {"sané", "sane", "punika", "wantah", "antuk", "ida", "dané", "dane",
            "ipun", "nika", "sampun", "manut", "miwah", "sareng", "kaanggen",
            "pisan", "sapunika", "nénten", "nenten", "raris", "irika", "mangda",
            "iraga", "ngraga", "kocap", "inggih", "puniki", "malih", "sakéwanten",
            "sakewanten", "tiang", "ané", "ane", "ento", "ngaénang", "kayun"}
INDONESIAN = {"yang", "dengan", "untuk", "adalah", "tidak", "akan", "dari",
              "pada", "dalam", "sebagai", "juga", "telah", "dapat", "oleh",
              "mereka", "sudah", "bisa", "atau", "karena", "harus"}
ENGLISH = {"the", "and", "for", "with", "you", "this", "that", "are", "from",
           "your", "have", "will", "can", "all", "our", "was", "has", "not"}
# the specific hypothesis: English retail text riding in on Balinese "ring"
JEWELLERY = {"jewelry", "jewellery", "necklace", "bracelet", "earring", "pendant",
             "silver", "gold", "diamond", "wedding", "engagement", "plated",
             "zircon", "topaz", "charm", "bridal"}


def classify(text):
    w = set(WORD_RE.findall(text.lower()))
    if not w:
        return "empty"
    scores = {"balinese": len(w & BALINESE), "indonesian": len(w & INDONESIAN),
              "english": len(w & ENGLISH)}
    best = max(scores, key=scores.get)
    if scores[best] == 0:
        return "unknown"
    # Balinese and Indonesian overlap; require a clear margin before calling it
    # Indonesian, since Balinese text does contain some shared function words.
    ranked = sorted(scores.values(), reverse=True)
    if ranked[0] == ranked[1]:
        return "ambiguous"
    return best


def load_chunks():
    raw = json.loads((CACHE / "chunks_target_ban_full.json").read_text())
    items = raw if isinstance(raw, list) else raw.get("chunks", [])
    if items and isinstance(items[0], dict):
        items = [i.get("text", "") for i in items]
    return items


def stratified_rows(n_total, n_want=N_PER_LANG, n_blocks=N_BLOCKS):
    per = max(1, n_want // n_blocks)
    starts = np.linspace(0, n_total - per, n_blocks).astype(int)
    return np.concatenate([np.arange(s, s + per) for s in starts])


def main():
    torch.set_num_threads(6)
    texts = load_chunks()
    print(f"gap-discovery Balinese corpus: {len(texts):,} chunks", flush=True)

    res = {
        "exp": "phase03d_gap_corpus_contamination",
        "created": datetime.now(timezone.utc).isoformat(),
        "corpus": "chunks_target_ban_full.json (the corpus priority13 ran gap discovery on)",
        "n_chunks": len(texts),
        "method": "function-word heuristic, not a trained LID model",
    }

    # ---- A. corpus-wide language profile ----
    rng = np.random.default_rng(SEED)
    audit_idx = rng.choice(len(texts), min(60_000, len(texts)), replace=False)
    labels = Counter(classify(texts[i]) for i in audit_idx)
    n = sum(labels.values())
    res["A_corpus_language_profile"] = {
        "n_audited": n,
        "counts": dict(labels),
        "pct": {k: round(100 * v / n, 2) for k, v in labels.most_common()},
    }

    # ---- B. the "ring" hypothesis ----
    has_ring = jewel = both = 0
    for i in audit_idx:
        w = set(WORD_RE.findall(texts[i].lower()))
        r, j = "ring" in w, bool(w & JEWELLERY)
        has_ring += r
        jewel += j
        both += (r and j)
    res["B_ring_collision"] = {
        "docs_containing_ring": has_ring,
        "docs_with_english_jewellery_terms": jewel,
        "docs_with_both": both,
        "pct_of_ring_docs_that_are_jewellery": round(100 * both / max(1, has_ring), 2),
        "reading": ("`ring` is a common Balinese preposition. If a large share of "
                    "documents containing it are English retail listings, a filter "
                    "keying on Balinese function words is how they got in."),
    }

    # ---- C. per-latent exemplar language, forward vs reverse gap ----
    sae = TopKSAE(768, DICT_SIZE, TOP_K)
    sae.load_state_dict(torch.load(CACHE / "sae_state_full.pt", map_location="cpu"))
    sae.eval()

    emb = np.load(CACHE / "emb_target_ban_full.npy", mmap_mode="r")
    rows = stratified_rows(emb.shape[0])
    x = np.asarray(emb[rows[0]:rows[0] + 1])  # touch, keeps mypy-ish readers happy
    blocks = []
    per = max(1, N_PER_LANG // N_BLOCKS)
    starts = np.linspace(0, emb.shape[0] - per, N_BLOCKS).astype(int)
    for s in starts:
        blocks.append(np.asarray(emb[s:s + per], dtype=np.float32))
    x = np.concatenate(blocks, axis=0)
    with torch.no_grad():
        acts = np.concatenate([sae.encode(torch.from_numpy(x[i:i + 4096])).numpy()
                               for i in range(0, len(x), 4096)], axis=0)

    prev = json.loads((ROOT / "autoresearch/experiments/results/"
                       "phase03a_dictionary_bias.json").read_text())
    rev_idx = np.array(prev["A_gap_asymmetry"]["reverse_gap_index"], dtype=int)
    fwd_idx = fv.load_gap_index("ban")

    def profile(latents, tag):
        """A latent counts as clean if, among exemplars the heuristic can actually
        classify, >=60% are Balinese. Unknowns are EXCLUDED rather than counted
        against the latent: ~58% of chunks carry no function word the heuristic
        knows, mostly because they are short, and treating those as evidence of
        contamination would understate every latent uniformly."""
        per_lat, agg = {}, Counter()
        for li in latents:
            col = acts[:, li]
            top = np.argsort(-col)[:TOP_EXEMPLARS]
            top = [t for t in top if col[t] > 0]
            labs = Counter(classify(texts[rows[t]]) for t in top if rows[t] < len(texts))
            agg.update(labs)
            known = sum(v for k, v in labs.items() if k not in ("unknown", "empty", "ambiguous"))
            per_lat[int(li)] = {
                "n_exemplars": sum(labs.values()),
                "n_classifiable": known,
                "pct_balinese_of_classifiable": (
                    round(100 * labs["balinese"] / known, 1) if known else None),
                "pct_english_of_classifiable": (
                    round(100 * labs["english"] / known, 1) if known else None),
            }
        t = max(1, sum(agg.values()))
        t_known = max(1, sum(v for k, v in agg.items()
                             if k not in ("unknown", "empty", "ambiguous")))
        # need at least 5 classifiable exemplars before judging a latent either way
        judged = {l: v for l, v in per_lat.items() if (v["n_classifiable"] or 0) >= 5}
        clean = [l for l, v in judged.items() if v["pct_balinese_of_classifiable"] >= 60]
        junk = [l for l, v in judged.items() if v["pct_english_of_classifiable"] >= 40]
        return {
            "n_latents": len(latents),
            "exemplar_language_pct_all": {k: round(100 * v / t, 2) for k, v in agg.most_common()},
            "exemplar_language_pct_of_classifiable": {
                k: round(100 * v / t_known, 2) for k, v in agg.most_common()
                if k not in ("unknown", "empty", "ambiguous")},
            "n_latents_judgeable": len(judged),
            "n_latents_predominantly_balinese": len(clean),
            "pct_of_judgeable_that_are_balinese": round(100 * len(clean) / max(1, len(judged)), 1),
            "n_latents_predominantly_english": len(junk),
            "clean_latent_index": clean,
            "english_latent_index": junk,
        }, clean

    rev_prof, rev_clean = profile(rev_idx, "reverse")
    fwd_prof, _ = profile(fwd_idx, "forward")
    res["C_reverse_gap_exemplar_languages"] = rev_prof
    res["C_forward_gap_exemplar_languages"] = fwd_prof

    # ---- D. usable Balinese-specific mass, after discounting junk latents ----
    tg_mass = acts.sum(axis=0)
    res["D_usable_reverse_gap"] = {
        "reverse_share_of_balinese_mass_all": round(float(tg_mass[rev_idx].sum() / tg_mass.sum()), 4),
        "reverse_share_of_balinese_mass_clean_only": round(
            float(tg_mass[np.array(rev_clean, dtype=int)].sum() / tg_mass.sum()), 4) if rev_clean else 0.0,
        "n_clean_reverse_latents": len(rev_clean),
        "reading": ("the clean-only figure is what a redirected Arm A could actually "
                    "target; the difference is contamination-manufactured latents"),
    }

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res.items() if k.startswith(("A_", "B_", "C_", "D_"))},
                     indent=2, ensure_ascii=False)[:3000], flush=True)
    print("PHASE03D COMPLETE", flush=True)


if __name__ == "__main__":
    main()
