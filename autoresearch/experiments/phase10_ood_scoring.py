"""Phase 10: score every checkpoint on held-out text it provably never saw.

THE QUESTION
------------
Every perplexity in this programme is measured on ban_clean_v6_val, a random
split of the SAME pooled sources as training. It rewards fitting our corpus, and
the corpus is formulaic -- held-out human Balinese shares 55.4% of its 10-grams
with the training split. A model that memorises Wikisource catalogue boilerplate
scores well. So the repetition result (x16 reaching PPL 17.31, against 189.64 at
x1) might be corpus fit rather than Balinese competence.

WHAT THIS SCORES ON
-------------------
dataset/eval/ban_nusax_ood_clean: 523 NusaX Balinese items with ZERO 10-gram
overlap with ban_clean_v6_train. Provably unseen.

Two things must be said about this set rather than buried.

1. NusaX as a whole is CONTAMINATED into our training corpus -- 372 of 998 items
   appear verbatim (phase08b). This subset is what survives after removing
   everything with any 10-gram overlap. That is why it is 523 items and not 998.
2. Selecting ON dissimilarity to training biases the subset toward atypical
   text. Absolute perplexities here are NOT comparable to ban_clean_v6_val and
   will be much higher. The subset is for RANKING models against each other,
   which is all that is needed to answer whether the repetition ordering
   survives out of distribution.

Items are short (mean 23 words) where v6_val documents are long, so this also
probes the short end of the objective, which nothing else has.

Runs on CPU by design: the GPU is busy with the size sweep, the models are
33.5M parameters and the eval set is 523 short items.

Writes: experiments/results/phase10_ood_scoring.json
"""
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/home/haznitrama/scale-resources")
RESULTS = ROOT / "autoresearch/experiments/results/phase10b_ood_nusax_test.json"
OOD = ROOT / "dataset/eval/ban_nusax_test_clean"
IND = ROOT / "dataset/cpt/ban_clean_v6_val"
TOKENIZER = str(ROOT / "models/tokenizers_v6/ban_16k")

CHECKPOINTS = {
    "real_only":       "autoresearch/exp/cache/phase02o_models/real_only",
    "real_only_2x":    "autoresearch/exp/cache/phase02v_models/real_only_2x",
    "real_only_4x":    "autoresearch/exp/cache/phase02v_models/real_only_4x",
    "real_only_8x":    "autoresearch/exp/cache/phase02v_models/real_only_8x",
    "real_only_16x":   "autoresearch/exp/cache/phase02v_models/real_only_16x",
    "real_only_28x":   "autoresearch/exp/cache/phase02v_models/real_only_28x",
    "mix_100M":        "autoresearch/exp/cache/phase02o_models/mix_100M",
    "mix_300M":        "autoresearch/exp/cache/phase02o_models/mix_300M",
    "mix_300M_real4x": "autoresearch/exp/cache/phase02o_models/mix_300M_real4x",
    # total-token control: real x1 + 346M synth = 361.7M tokens, matched to
    # mix_300M_real4x's 359M. Isolates real-repeat count from run length.
    "mix_matched_tok": "autoresearch/exp/cache/phase02v_models/mix_matched_tok",
    "synth_full":      "autoresearch/exp/cache/phase02o_models/synth_full",
}
MAX_TOKENS = 256
SKIP_FIRST = 5      # shorter than phase03c's 10: NusaX items average 23 words
BATCH = 32
N_IND = 523         # match the OOD set size so the two are equally powered


def score(model, tok, texts, device="cpu"):
    enc = tok(list(texts), add_special_tokens=False)["input_ids"]
    pad = tok.eos_token_id if tok.eos_token_id is not None else 0
    vocab = getattr(model.config, "vocab_size", None)
    if vocab is not None and pad >= vocab:
        pad = 0
    order = np.argsort([min(len(x), MAX_TOKENS) for x in enc])
    tot_nll, tot_tok = 0.0, 0
    with torch.no_grad():
        for s in range(0, len(order), BATCH):
            seqs = [enc[j][:MAX_TOKENS] for j in order[s:s + BATCH]]
            seqs = [x for x in seqs if len(x) >= SKIP_FIRST + 2]
            if not seqs:
                continue
            L = max(len(x) for x in seqs)
            inp = torch.full((len(seqs), L), pad, dtype=torch.long)
            msk = torch.zeros((len(seqs), L), dtype=torch.bool)
            for r, x in enumerate(seqs):
                inp[r, :len(x)] = torch.tensor(x, dtype=torch.long)
                msk[r, :len(x)] = True
            logits = model(input_ids=inp.to(device),
                           attention_mask=msk.long().to(device)).logits.float()
            lp = torch.log_softmax(logits[:, :-1], dim=-1)
            nll = -lp.gather(-1, inp[:, 1:].unsqueeze(-1).to(device)).squeeze(-1)
            valid = msk[:, 1:].clone()
            valid[:, :SKIP_FIRST] = False
            valid = valid.to(device)
            tot_nll += float((nll * valid).sum())
            tot_tok += int(valid.sum())
    return tot_nll / max(1, tot_tok), tot_tok


def main():
    from datasets import load_from_disk
    from transformers import AutoTokenizer, AutoModelForCausalLM
    torch.set_num_threads(4)

    if not OOD.exists():
        print(f"missing {OOD}; run phase08b first", flush=True)
        sys.exit(1)
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    ood = list(load_from_disk(str(OOD))["text"])
    ind = list(load_from_disk(str(IND))["text"])[:N_IND]
    print(f"OOD {len(ood)} items (mean {np.mean([len(t.split()) for t in ood]):.0f} words), "
          f"in-dist {len(ind)} items", flush=True)

    res = json.loads(RESULTS.read_text()) if RESULTS.exists() else {
        "exp": "phase10_ood_scoring",
        "created": datetime.now(timezone.utc).isoformat(),
        "ood_set": str(OOD),
        "caveats": [
            "NusaX TEST split, verified by phase08c to have ZERO overlap with"
            " ban_clean_v6_train or _val -- unseen by construction, not by filtering",
            "unlike the earlier ban_nusax_ood_clean set this is NOT selected on"
            " dissimilarity to training, so it carries no selection bias and its"
            " absolute perplexities are meaningful, not just its ranking",
            "items are short (mean ~26 words) where v6_val documents are long,"
            " so this also probes the short end of the objective",
        ],
        "points": {},
    }

    for name, rel in CHECKPOINTS.items():
        d = ROOT / rel
        if not (d / "config.json").exists():
            print(f"[{name}] not trained yet", flush=True)
            continue
        if name in res["points"]:
            print(f"[{name}] done", flush=True)
            continue
        m = AutoModelForCausalLM.from_pretrained(str(d)).eval()
        nll_o, n_o = score(m, tok, ood)
        nll_i, n_i = score(m, tok, ind)
        del m
        res["points"][name] = {
            "ood_ppl": round(math.exp(nll_o), 2), "ood_tokens": n_o,
            "indist_ppl": round(math.exp(nll_i), 2), "indist_tokens": n_i,
            "ood_over_indist": round(math.exp(nll_o) / math.exp(nll_i), 2),
        }
        RESULTS.parent.mkdir(parents=True, exist_ok=True)
        RESULTS.write_text(json.dumps(res, indent=2, ensure_ascii=False))
        print(f"[{name}] OOD {res['points'][name]['ood_ppl']:.1f}  "
              f"in-dist {res['points'][name]['indist_ppl']:.1f}  "
              f"ratio {res['points'][name]['ood_over_indist']}", flush=True)

    print(f"\n{'checkpoint':20s}{'OOD ppl':>10s}{'in-dist ppl':>13s}{'ratio':>8s}")
    for n, p in sorted(res["points"].items(), key=lambda kv: kv[1]["ood_ppl"]):
        print(f"{n:20s}{p['ood_ppl']:>10.1f}{p['indist_ppl']:>13.1f}{p['ood_over_indist']:>8.2f}")
    print("\nratio = how much worse the model does on text it never saw. A model that "
          "\nmemorised the corpus should show a LARGER ratio than one that learned the "
          "\nlanguage, even if its in-distribution number is better.")
    print("PHASE10 COMPLETE", flush=True)


if __name__ == "__main__":
    main()
