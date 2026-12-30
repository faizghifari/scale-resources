"""Build the matched-budget mixtures for the Arm A vs Arm C comparison (#52).

THE BUDGET MUST BE MEASURED IN ban_16k TOKENS, NOT GENERATOR TOKENS.

phase12 sizes Arm A by `completion_tokens`, which the *generator's* tokenizer
produced (gpt-oss). The model trains on ban_16k. Measured on 2,000 Arm A docs:

    ban_16k 121.8 tok/doc   vs   gpt-oss 190.0 tok/doc   (ratio 0.641)

so phase12's "100M token" target is ~62.6M ban_16k tokens. Comparing that
against the existing 100M-ban_16k Arm C cell would hand Arm C a 1.6x data
advantage and reproduce, in a new form, exactly the ruler problem this
programme already got caught by once.

So: measure what Arm A actually delivers, then cut Arm C to the same ban_16k
budget. Everything else -- real corpus, repeat count, seed, shuffle, Arm C
val-index exclusions, per-doc probe method -- is inherited from
phase02o.prepare so the two mixtures differ ONLY in the synthetic source.

Writes two dirs under phase02o's data cache:
    mix_armA_matched   real x4 + all passing Arm A docs
    mix_armC_matched   real x4 + Arm C sampled to the same ban_16k token count
"""
import json
import random
import statistics
import sys
from pathlib import Path

ROOT = Path("/home/haznitrama/scale-resources")
sys.path.insert(0, str(ROOT / "autoresearch/experiments"))

from datasets import Dataset, load_from_disk, concatenate_datasets  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

import phase02o_mixing_curve as base  # noqa: E402

ARM_A_JSONL = ROOT / "dataset/arms/a/ban/raw/gen_scaled_balinese_A.jsonl"
OUT_A = base.DATA_ROOT / "mix_armA_matched"
OUT_C = base.DATA_ROOT / "mix_armC_matched"
REPORT = ROOT / "autoresearch/experiments/results/phase52_matched_budget.json"


def load_arm_a():
    """Passing Arm A documents only.

    Two record shapes exist in the JSONL: successful generations, and {i, error}
    failures (916 of 370,356 at the time of writing). Filter on the presence of
    `text` rather than assuming the schema, then on the pipeline's own `passed`.
    """
    texts, n_lines, n_err, n_failed = [], 0, 0, 0
    with open(ARM_A_JSONL, encoding="utf-8") as fh:
        for line in fh:
            n_lines += 1
            try:
                d = json.loads(line)
            except Exception:
                n_err += 1
                continue
            if "text" not in d:
                n_err += 1
                continue
            if not d.get("passed"):
                n_failed += 1
                continue
            texts.append(d["text"])
    print(f"  Arm A: {n_lines:,} lines -> {len(texts):,} passing "
          f"({n_err:,} error records, {n_failed:,} filtered out)", flush=True)
    return texts


def exact_tokens(tok, texts, chunk=20000):
    """Exact ban_16k token count, streamed.

    Not a probe estimate: this number defines the budget Arm C is cut to, so an
    estimate here would silently unmatch the comparison. Chunked because
    tok(list_of_1.5M_strings) is what OOM-killed phase03c.
    """
    total = 0
    for i in range(0, len(texts), chunk):
        enc = tok(texts[i:i + chunk], add_special_tokens=False)["input_ids"]
        total += sum(len(x) for x in enc)
    return total


def build_arm_c(tok, budget, real_parts):
    """Arm C cut to `budget` ban_16k tokens -- same recipe as phase02o.prepare."""
    ds = load_from_disk(base.ARMC)[base.ARMC_SPLIT]
    excluded = set(json.loads(base.ARMC_VAL_IDX.read_text()))
    avail = [i for i in range(len(ds)) if i not in excluded]
    rng = random.Random(base.SEED)
    rng.shuffle(avail)
    probe = ds.select(sorted(avail[:1500]))
    per_doc = statistics.mean(
        len(tok(t, add_special_tokens=False)["input_ids"]) for t in probe["balinese"])
    take = avail[: min(len(avail), int(budget / per_doc))]
    print(f"  Arm C: {per_doc:.0f} tok/doc -> {len(take):,} docs for {budget:,} tokens",
          flush=True)
    syn = ds.select(sorted(take))
    syn = syn.remove_columns([c for c in syn.column_names if c != "balinese"])
    syn = syn.rename_column("balinese", "text")
    return concatenate_datasets(real_parts + [syn]), len(take), per_doc


def main():
    tok = AutoTokenizer.from_pretrained(base.TOKENIZER)
    base.DATA_ROOT.mkdir(parents=True, exist_ok=True)

    real = load_from_disk(base.REAL_TRAIN)
    real_parts = [real] * 4
    print(f"  real: {len(real):,} docs x4", flush=True)

    texts = load_arm_a()
    budget = exact_tokens(tok, texts)
    print(f"  Arm A budget: {budget:,} ban_16k tokens "
          f"({budget / len(texts):.1f} tok/doc)", flush=True)

    if not OUT_A.exists():
        arm_a = Dataset.from_dict({"text": texts})
        combined = concatenate_datasets(real_parts + [arm_a])
        combined.shuffle(seed=base.SEED + 1).save_to_disk(str(OUT_A))
        print(f"  wrote {OUT_A}", flush=True)
    else:
        print(f"  {OUT_A} exists, reusing", flush=True)

    n_c = per_doc_c = None
    if not OUT_C.exists():
        combined_c, n_c, per_doc_c = build_arm_c(tok, budget, real_parts)
        combined_c.shuffle(seed=base.SEED + 1).save_to_disk(str(OUT_C))
        print(f"  wrote {OUT_C}", flush=True)
    else:
        print(f"  {OUT_C} exists, reusing", flush=True)

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps({
        "exp": "phase52_matched_budget",
        "question": ("At an IDENTICAL ban_16k synthetic-token budget, is Arm A or "
                     "Arm C the better complement to real x4?"),
        "budget_ban16k_tokens": budget,
        "arm_a": {"docs": len(texts), "tok_per_doc": round(budget / len(texts), 1),
                  "source": str(ARM_A_JSONL)},
        "arm_c": {"docs": n_c, "tok_per_doc": round(per_doc_c, 1) if per_doc_c else None,
                  "source": base.ARMC, "split": base.ARMC_SPLIT},
        "real": {"docs": len(real), "repeats": 4, "source": base.REAL_TRAIN},
        "note": ("Budget is measured in ban_16k tokens, the tokenizer the model "
                 "trains on. phase12's target was in generator tokens, which are "
                 "1.56x more numerous for this text."),
    }, indent=2), encoding="utf-8")
    print(f"  wrote {REPORT}", flush=True)


if __name__ == "__main__":
    main()
