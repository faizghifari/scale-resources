"""Phase 03c: does selecting synthetic data by real-LM perplexity beat selecting
it at random?

THE IDEA, AND WHERE IT COMES FROM
---------------------------------
Doddapaneni et al., "Pretraining Language Models Using Translationese" (EMNLP
2024), hit the same wall this programme did: synthetic text produced by
translation carries source-language structure and degrades the model. Their fix
is a filter, not a better generator. They train a tiny LM on CLEAN monolingual
data only, score every synthetic document by its perplexity under that model,
and keep the low-perplexity tail. Filtered synthetic then costs only 0.87% NLU /
2.35% NLG against clean data, versus a much larger drop unfiltered.

The setup transfers almost exactly:

    their TinyLM      4 layers / 28M params, trained on clean monolingual text
    our filter model  8 layers / 33.5M params -- phase02o's `real_only`, trained
                      from scratch on 13.0M tokens of real Balinese and nothing
                      else. It has never seen a synthetic token.

THE EXPERIMENT
--------------
Everything is held at phase02o's best configuration -- real x4 + a 300M-token
synthetic budget -- and the ONLY thing that changes is which 300M tokens get
picked out of the 937M-token Arm C corpus:

    mix_300M_real4x            random selection          real PPL 40.0 (measured)
    mix300_real4x_pplbest      lowest real-LM PPL        <- this run
    mix300_real4x_pplworst     highest real-LM PPL       <- this run

The worst-tail arm is the point of the design. A two-point comparison
(random vs filtered) can be explained away by any incidental property of the
kept subset; a three-point ORDERING -- worst < random < best -- is what a real
quality axis looks like, and if the ordering does not appear, real-LM
perplexity is not measuring quality here and the filter should be abandoned
rather than tuned.

Token budget, real repeats, model, schedule and eval are identical across all
three, so the selection rule is the only free variable.

WHAT phase10 DID TO THIS EXPERIMENT'S HYPOTHESIS (2026-08-16)
-------------------------------------------------------------
This file was written when the programme believed synthetic data was worthless
and the question was whether filtering could rescue it. Out-of-distribution
scoring reversed that: on 400 verified-unseen NusaX test items, mix_300M_real4x
is the BEST model measured (OOD 269.2) and beats pure repetition at every repeat
count (real_only_4x 328.9, real_only_16x 1371.5). Synthetic data was already
winning; the in-distribution eval was hiding it.

That inverts what a perplexity filter is likely to do here, and the experiment
becomes more interesting rather than less.

The filter selects synthetic documents that a model trained ONLY on our real
corpus finds probable -- that is, documents that look like our corpus. But the
evidence now says synthetic data earns its place precisely by NOT looking like
our corpus: it supplies topical breadth (social media, flooding, water quality)
that the Wikisource-heavy real corpus never covers, and phase06 measured its
verbatim 10-gram overlap with the real corpus at 0.0000. Filtering toward
corpus-likeness may therefore destroy the very property that makes synthetic
data useful.

So the worst-perplexity arm is no longer just a control that ought to lose. It
is a live hypothesis that it WINS on the out-of-distribution eval, and the
three-point ordering is what distinguishes:

    best  > random > worst   the filter selects quality (Doddapaneni)
    worst > random > best    perplexity under a corpus-trained model is
                             measuring corpus-similarity, and corpus-similarity
                             is the wrong objective for the synthetic half

TWO PAPERS THAT DISAGREE ABOUT WHAT WILL HAPPEN
-----------------------------------------------
This is not a foregone conclusion, and the design is set up so the disagreement
resolves empirically.

  Doddapaneni et al. (2024) predict BEST > random. Their synthetic data is
  translationese whose defect is unnaturalness, and low real-LM perplexity
  selects against exactly that.

  Zhu et al., "How to Synthesize Text Data without Model Collapse?" (arXiv
  2412.14689), predict BEST <= random, possibly worse. They show synthetic
  corpora already suffer "coverage narrowing": generated text concentrates in
  the lower quartile of human data's perplexity range and misses the long tail.
  If Arm C is already narrow, then keeping its lowest-perplexity tail narrows it
  further, and the filter trades diversity for typicality at a loss.

The run therefore also scores a real-Balinese sample with the same model and
reports both perplexity distributions, so coverage narrowing is measured here
rather than assumed in either direction. If Arm C's distribution already sits
inside real Balinese's lower quartile, Zhu et al.'s prediction is the live one
and the worst-tail arm may be the one that wins.

TWO THINGS TO WATCH
-------------------
1. SELECTION IS NOT CONTAMINATION. The filter model was trained on
   ban_clean_v6_train and the eval is ban_clean_v6_val. Picking synthetic docs
   that look like train could in principle drag in material resembling val. The
   run therefore reports 8-gram overlap between each selection and the val set,
   against the random baseline's overlap as the floor.

2. QUALITY FILTERS COST DIVERSITY. Keeping the lowest-perplexity tail keeps the
   most typical documents, which is exactly how a filter collapses a corpus.
   Lexical diversity of each selection is reported alongside, so a PPL win that
   comes with a diversity crash is visible rather than hidden.

Writes: experiments/results/phase03c_ppl_filtered_synth.json
        exp/cache/armc_real_lm_nll.npz   (per-doc scores, reusable)
"""
import json
import math
import random
import re
import shutil
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/home/haznitrama/scale-resources")
sys.path.insert(0, str(ROOT / "autoresearch/experiments"))
import phase02o_mixing_curve as base  # noqa: E402

RESULTS = ROOT / "autoresearch/experiments/results/phase03c_ppl_filtered_synth.json"
SCORES = ROOT / "autoresearch/exp/cache/armc_real_lm_nll.npz"
MODEL_ROOT = ROOT / "autoresearch/exp/cache/phase03c_models"
FILTER_MODEL = ROOT / "autoresearch/exp/cache/phase02o_models/real_only"

SYNTH_BUDGET = 300_000_000
REAL_REPEATS = 4
SEED = 42
SCORE_MAX_TOKENS = 256   # score the head of each doc; full length still recorded
SKIP_FIRST = 10          # Doddapaneni et al. skip the high-uncertainty prefix
SCORE_BATCH = 128

WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


# ----------------------------------------------------------------- scoring ---
_model = None


def get_model():
    global _model
    if _model is None:
        from transformers import AutoModelForCausalLM
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        m = AutoModelForCausalLM.from_pretrained(
            str(FILTER_MODEL),
            torch_dtype=torch.bfloat16 if dev == "cuda" else torch.float32)
        _model = m.to(dev).eval()
    return _model


def _score_ids(enc_all, tok, progress_every=None):
    """Mean NLL per sequence, skipping the first SKIP_FIRST target positions."""
    model = get_model()
    dev = next(model.parameters()).device
    n = len(enc_all)
    nll = np.full(n, np.nan, dtype=np.float32)
    order = np.argsort([min(len(x), SCORE_MAX_TOKENS) for x in enc_all])
    # NOT tok.pad_token_id: the v6 tokenizers carry <pad> as an ADDED token at id
    # 16000, while the models are built with vocab_size=tok.vocab_size=16000, so
    # valid ids stop at 15999 and padding with 16000 raises IndexError in the
    # embedding lookup. train.py never trips over this because it packs into
    # exact seq_len blocks and never pads. Any in-range id works here -- padded
    # positions are masked out of the loss below -- so use eos.
    pad = tok.eos_token_id if tok.eos_token_id is not None else 0
    vocab = getattr(model.config, "vocab_size", None)
    if vocab is not None and pad >= vocab:
        pad = 0
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, n, SCORE_BATCH):
            chunk = order[s:s + SCORE_BATCH]
            seqs = [enc_all[j][:SCORE_MAX_TOKENS] for j in chunk]
            L = max(len(x) for x in seqs)
            if L < SKIP_FIRST + 2:
                continue
            inp = torch.full((len(seqs), L), pad, dtype=torch.long)
            msk = torch.zeros((len(seqs), L), dtype=torch.bool)
            for r, x in enumerate(seqs):
                inp[r, :len(x)] = torch.tensor(x, dtype=torch.long)
                msk[r, :len(x)] = True
            inp, msk = inp.to(dev), msk.to(dev)
            logits = model(input_ids=inp, attention_mask=msk.long()).logits.float()
            lp = torch.log_softmax(logits[:, :-1], dim=-1)
            tok_nll = -lp.gather(-1, inp[:, 1:].unsqueeze(-1)).squeeze(-1)
            valid = msk[:, 1:].clone()
            valid[:, :SKIP_FIRST] = False
            cnt = valid.sum(dim=1)
            ok = cnt > 0
            vals = ((tok_nll * valid).sum(dim=1)[ok] / cnt[ok]).cpu().numpy()
            for r, j in enumerate(np.array(chunk)[ok.cpu().numpy()]):
                nll[j] = vals[r]
            if progress_every and s % progress_every == 0:
                print(f"    {s:,}/{n:,}  {(time.time()-t0)/60:.1f} min", flush=True)
    return nll


def ood_ppl_for(model_dir, tok):
    """Perplexity on the 400 verified-unseen NusaX test items, via phase10's
    scorer so the numbers are directly comparable to every other checkpoint."""
    ood_set = ROOT / "dataset/eval/ban_nusax_test_clean"
    try:
        from phase10_ood_scoring import score as ood_score
        from datasets import load_from_disk
        from transformers import AutoModelForCausalLM
        if not ood_set.exists():
            return {"error": f"missing {ood_set}; run phase08c"}
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        m = AutoModelForCausalLM.from_pretrained(str(model_dir)).to(dev).eval()
        nll, n = ood_score(m, tok, list(load_from_disk(str(ood_set))["text"]), device=dev)
        del m
        if dev == "cuda":
            torch.cuda.empty_cache()
        return {"ood_ppl": round(math.exp(nll), 2), "ood_tokens": n}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def real_sample_texts(n=20000, split="val"):
    """Reference real text for the coverage-narrowing comparison.

    Defaults to the VAL set. The filter model was trained on REAL_TRAIN, so
    perplexities there are memorisation-inflated downward and would make real
    text look artificially easy -- exactly the direction that would fake a
    coverage-narrowing result. Val is unseen by the filter model and is the
    honest reference. Train is still scored alongside, because the gap between
    the two says how much of the model's confidence is memorisation.
    """
    from datasets import load_from_disk
    src = base.REAL_VAL if split == "val" else base.REAL_TRAIN
    t = list(load_from_disk(src)["text"])
    return random.Random(SEED).sample(t, min(n, len(t)))


def score_texts(texts, tok):
    enc = tok(list(texts), add_special_tokens=False)["input_ids"]
    v = _score_ids(enc, tok)
    return v[~np.isnan(v)]


def score_corpus(tok, chunk=20000):
    """Per-document mean NLL under the real-only LM, plus full token length.

    STREAMS in chunks. The first version tokenised all 1,544,286 documents up
    front -- `tok(list(texts))` -- which materialises ~1.5M Python lists of ints
    at roughly 17KB each and was OOM-killed at 22GB RSS on this 23GB machine
    (rc=137, 2026-08-17). Only two small arrays need to survive a chunk: the
    per-document NLL and its token count. Same bug class as the one already
    fixed in phase02o.count_tokens; it should have been fixed here at the same
    time.
    """
    if SCORES.exists():
        z = np.load(SCORES)
        print(f"  reusing {SCORES.name}: {len(z['nll']):,} docs", flush=True)
        return z["nll"], z["ntok"]

    from datasets import load_from_disk
    ds = load_from_disk(str(base.ARMC))[base.ARMC_SPLIT]
    n = len(ds)
    print(f"  scoring {n:,} docs with {FILTER_MODEL.name} in chunks of {chunk:,}",
          flush=True)

    nll = np.full(n, np.nan, dtype=np.float32)
    ntok = np.zeros(n, dtype=np.int32)
    t0 = time.time()
    for s0 in range(0, n, chunk):
        s1 = min(n, s0 + chunk)
        texts = ds.select(range(s0, s1))["balinese"]
        enc = tok(list(texts), add_special_tokens=False)["input_ids"]
        # full length, not the truncated scoring length -- select()'s budget
        # accounting has to match what training will actually consume
        ntok[s0:s1] = [len(x) for x in enc]
        nll[s0:s1] = _score_ids(enc, tok)
        del enc, texts
        el = (time.time() - t0) / 60
        done = s1 / n
        print(f"    {s1:,}/{n:,}  {el:.1f} min elapsed, "
              f"~{el / max(done, 1e-9) - el:.0f} min left", flush=True)

    SCORES.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SCORES, nll=nll, ntok=ntok)
    print(f"  scored in {(time.time()-t0)/60:.1f} min -> {SCORES.name}", flush=True)
    return nll, ntok


# --------------------------------------------------------------- selection ---
def select(nll, ntok, mode, budget, excluded):
    """Indices of docs to keep, taken from the ranked ends of the NLL distribution."""
    ok = np.where(~np.isnan(nll))[0]
    ok = np.array([i for i in ok if i not in excluded])
    order = ok[np.argsort(nll[ok])]
    if mode == "worst":
        order = order[::-1]
    elif mode == "random":
        rng = np.random.default_rng(SEED)
        order = order.copy()
        rng.shuffle(order)
    cum = np.cumsum(ntok[order].astype(np.int64))
    cut = int(np.searchsorted(cum, budget)) + 1
    return np.sort(order[:cut])


def lexical_diversity(texts, cap=20000):
    sub = texts[:cap]
    uni, bi, tot = Counter(), Counter(), 0
    for t in sub:
        w = WORD_RE.findall(t.lower())
        tot += len(w)
        uni.update(w)
        bi.update(zip(w, w[1:]))
    return {"n_docs_sampled": len(sub), "n_tokens": tot,
            "distinct_1": round(len(uni) / max(1, tot), 5),
            "distinct_2": round(len(bi) / max(1, tot), 5),
            "n_types": len(uni)}


def val_ngram_overlap(texts, n=8, cap=20000):
    """Fraction of val 8-grams that appear anywhere in the selection. Reported
    against the random selection's value, which is the natural floor."""
    from datasets import load_from_disk
    val = load_from_disk(base.REAL_VAL)["text"]
    vg = set()
    for t in val:
        w = WORD_RE.findall(t.lower())
        vg.update(tuple(w[i:i + n]) for i in range(len(w) - n + 1))
    if not vg:
        return None
    seen = set()
    for t in texts[:cap]:
        w = WORD_RE.findall(t.lower())
        for i in range(len(w) - n + 1):
            g = tuple(w[i:i + n])
            if g in vg:
                seen.add(g)
    return {"val_ngrams": len(vg), "matched": len(seen),
            "frac_val_ngrams_present": round(len(seen) / len(vg), 6)}


def build_dataset(name, keep_idx):
    from datasets import load_from_disk, concatenate_datasets
    out_dir = base.DATA_ROOT / name
    if (out_dir / "dataset_info.json").exists() or (out_dir / "state.json").exists():
        print(f"  [{name}] reusing", flush=True)
        return str(out_dir), None
    real = load_from_disk(base.REAL_TRAIN)
    ds = load_from_disk(str(base.ARMC))[base.ARMC_SPLIT]
    syn = ds.select(keep_idx)
    texts = list(syn["balinese"])
    syn = syn.remove_columns([c for c in syn.column_names if c != "balinese"])
    syn = syn.rename_column("balinese", "text")
    combined = concatenate_datasets([real] * REAL_REPEATS + [syn]).shuffle(seed=SEED + 1)
    combined.save_to_disk(str(out_dir))
    print(f"  [{name}] real {len(real):,}x{REAL_REPEATS} + synth {len(syn):,}", flush=True)
    return str(out_dir), texts


def main():
    from transformers import AutoTokenizer
    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    base.DATA_ROOT.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(base.TOKENIZER)

    res = json.loads(RESULTS.read_text()) if RESULTS.exists() else {
        "exp": "phase03c_ppl_filtered_synth",
        "created": datetime.now(timezone.utc).isoformat(),
        "question": ("Does selecting the 300M synthetic tokens by perplexity under an "
                     "LM trained only on real Balinese beat selecting them at random, "
                     "at identical budget and real-repeat count?"),
        "method_source": "Doddapaneni et al., EMNLP 2024 (arXiv 2403.13638)",
        "filter_model": str(FILTER_MODEL),
        "baseline_random": {"point": "phase02o mix_300M_real4x", "real_ppl": 40.019,
                            "bits_per_byte": 1.1962},
        "points": {}, "selection_stats": {},
    }

    nll, ntok = score_corpus(tok)
    fin = nll[~np.isnan(nll)]

    def dist(v):
        return {"n": int(len(v)),
                "ppl_p05": round(float(math.exp(np.percentile(v, 5))), 2),
                "ppl_p25": round(float(math.exp(np.percentile(v, 25))), 2),
                "ppl_median": round(float(math.exp(np.median(v))), 2),
                "ppl_p75": round(float(math.exp(np.percentile(v, 75))), 2),
                "ppl_p95": round(float(math.exp(np.percentile(v, 95))), 2),
                "nll_mean": round(float(v.mean()), 4),
                "nll_std": round(float(v.std()), 4)}

    res["score_distribution"] = {"armC_synthetic": dist(fin),
                                 "n_failed": int(np.isnan(nll).sum())}

    # Coverage narrowing (Zhu et al. 2412.14689): score real Balinese with the
    # SAME model and compare. The filter model was trained on this data, so its
    # absolute perplexity here is optimistic -- but the comparison of interest is
    # the SPREAD and the overlap of the two distributions, not the level.
    real_nll = score_texts(real_sample_texts(split="val"), tok)
    train_nll = score_texts(real_sample_texts(n=5000, split="train"), tok)
    if len(train_nll):
        res["score_distribution"]["real_balinese_train_heldin"] = dist(train_nll)
    if len(real_nll):
        res["score_distribution"]["real_balinese_val_heldout"] = dist(real_nll)
        lo, hi = np.percentile(real_nll, [25, 75])
        res["score_distribution"]["coverage_narrowing"] = {
            "frac_synth_below_real_p25": round(float((fin < lo).mean()), 4),
            "frac_synth_above_real_p75": round(float((fin > hi).mean()), 4),
            "synth_nll_std_over_real": round(float(fin.std() / max(1e-9, real_nll.std())), 3),
            "reading": ("Zhu et al. report synthetic text piling into the lower "
                        "quartile of the human perplexity range. A high "
                        "frac_synth_below_real_p25 plus a std ratio well under 1 "
                        "is that signature, and predicts the low-perplexity filter "
                        "will narrow the corpus further rather than clean it."),
        }
    print(f"  score dist: {json.dumps(res['score_distribution'])[:600]}", flush=True)

    excluded = set(json.loads(base.ARMC_VAL_IDX.read_text()))
    bpb_real = base.bytes_per_token(tok, base.REAL_VAL)
    bpb_syn = base.bytes_per_token(tok, base.ARMC_VAL)

    for mode, name in [("best", "mix300_real4x_pplbest"),
                       ("worst", "mix300_real4x_pplworst")]:
        # Check the key this file actually writes. It used to be "primary"; the
        # OOD rework renamed it to "primary_indist", which left the resume test
        # looking for a key that no longer exists -- so a re-run would silently
        # redo the 2.5h pplworst training as well as the failed pplbest.
        done = res["points"].get(name, {})
        if "HEADLINE_ood" in done or "primary_indist" in done:
            print(f"[{name}] done, skipping", flush=True)
            continue
        print(f"=== {name} ===", flush=True)
        keep = select(nll, ntok, mode, SYNTH_BUDGET, excluded)
        sel_nll = nll[keep]
        data_dir, texts = build_dataset(name, keep)
        if texts is not None:
            res["selection_stats"][name] = {
                "n_docs": int(len(keep)),
                "synth_tokens_est": int(ntok[keep].sum()),
                "mean_ppl_of_selection": round(float(math.exp(sel_nll.mean())), 2),
                "lexical_diversity": lexical_diversity(texts),
                "val_8gram_overlap": val_ngram_overlap(texts),
            }
            save(res)

        ntok_total, exact = base.count_tokens(tok, data_dir)
        out_dir = MODEL_ROOT / name
        out_dir.mkdir(parents=True, exist_ok=True)
        rc, secs, log = base.train_one(name, data_dir, out_dir)
        if rc != 0:
            res["points"][name] = {"failed": True, "log": log}
            save(res)
            continue
        prim = base.eval_ppl(out_dir, base.REAL_VAL, "real")
        diag = base.eval_ppl(out_dir, base.ARMC_VAL, "synthetic")
        mp = base.score_minimal_pairs(out_dir, name)

        def pack(d, bb):
            ppl = d.get("perplexity") or d.get("ppl")
            if ppl is None:
                return d
            return {"ppl": ppl, "bits_per_byte": round(math.log(ppl) / (bb * math.log(2)), 4)}

        # The deciding number. In-distribution perplexity ranked real_only_16x
        # best in the whole programme when it is nearly the worst model on unseen
        # Balinese (phase10), so it cannot be the headline for a filtering
        # experiment whose whole question is what the synthetic half should look
        # like. Baselines to compare against, same eval, same scorer:
        #   mix_300M_real4x (random selection) OOD 269.2
        #   real_only_4x    (no synthetic)     OOD 328.9
        ood = ood_ppl_for(out_dir, tok)
        res["points"][name] = {
            "selection": mode, "tokens": ntok_total, "tokens_exact": exact,
            "train_seconds": round(secs, 1),
            "HEADLINE_ood": ood,
            "ood_baselines": {"mix_300M_real4x_random": 269.2, "real_only_4x": 328.9},
            "primary_indist": pack(prim, bpb_real), "diagnostic": pack(diag, bpb_syn),
            "minimal_pairs": mp,
        }
        save(res)
        print(f"  OOD {ood.get('ood_ppl')} (random baseline 269.2)  "
              f"in-dist {res['points'][name]['primary_indist']}", flush=True)
        for sub in out_dir.glob("checkpoint-*"):
            shutil.rmtree(sub, ignore_errors=True)

    print("PHASE03C COMPLETE", flush=True)


def save(r):
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(r, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
