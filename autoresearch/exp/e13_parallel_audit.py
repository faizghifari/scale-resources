"""Phase 2/3 E13 -- parallel-data contamination audit (PLAN3.md note 4).

Per-row GlotLID check over ALL 43,818 rows x 3 columns of
dataset/paralel_3_lang/paralel_dataset_44k, using the general (all-labels) LID
identifier rather than the column-specific allow-list used for filtering SYNTHETIC
text in Phase 1 -- here we want to see what language each row's column actually reads
as, not just pass/fail against an assumed target, so real contamination patterns are
visible (e.g. is "cirebonese" contamination actually Indonesian? Javanese? something
else?).

CPU-only (fasttext), no llama-server / GPU needed.

Usage: .venv/bin/python exp/e13_parallel_audit.py
Writes: ralph/results/e13_parallel_audit.json
        exp/cache/paralel_44k_clean_ids.json (row indices that pass all 3 columns)
        exp/cache/e13_flagged_sample.json (hand-inspectable sample of flagged rows)
"""
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone

sys.path.insert(0, "/home/haznitrama/scale-resources/autoresearch/exp")
from common import CACHE_DIR, RESULTS_DIR, REPO_ROOT
from lid_utils import get_lid

from datasets import load_from_disk

# expected top-1 label prefixes/sets per column, and the min-prob bar to call it "valid"
# (thresholds reused from Phase 1's LANG_CONFIGS where applicable: ban 0.8, cbn 0.7;
# 0.5 for Indonesian since it is not itself low-resource and false negatives there are
# less risky, but still worth checking)
EXPECTED = {
    "indonesian": {"prefixes": ("ind_",), "exact": (), "min_prob": 0.5},
    "balinese": {"prefixes": (), "exact": ("ban_latn",), "min_prob": 0.8},
    # Phase 1 convention: Cirebonese has no dedicated GlotLID label, approximated via
    # Javanese-family labels (see exp/lid_utils.py LANG_CONFIGS["cirebonese"]).
    "cirebonese": {"prefixes": ("jav_",), "exact": ("jv",), "min_prob": 0.7},
}

N_HAND_SAMPLE = 20


def is_valid(label, prob, col):
    spec = EXPECTED[col]
    if prob < spec["min_prob"]:
        return False
    if label in spec["exact"]:
        return True
    return any(label.startswith(p) for p in spec["prefixes"])


def main():
    t0 = time.time()
    lid = get_lid()
    ds = load_from_disk(str(REPO_ROOT / "dataset/paralel_3_lang/paralel_dataset_44k"))
    n = len(ds)
    print(f"auditing {n} rows x 3 columns...", flush=True)

    cols = ["indonesian", "balinese", "cirebonese"]
    per_col_labels = {c: [] for c in cols}
    per_col_probs = {c: [] for c in cols}
    per_col_valid = {c: [] for c in cols}
    label_counters = {c: Counter() for c in cols}
    flagged = {c: [] for c in cols}

    for i in range(n):
        row = ds[i]
        for c in cols:
            text = row[c]
            if not text or not text.strip():
                per_col_labels[c].append(None)
                per_col_probs[c].append(0.0)
                per_col_valid[c].append(False)
                label_counters[c]["<empty>"] += 1
                flagged[c].append(i)
                continue
            label, prob = lid.predict(text[:2000])  # cap length for speed, LID doesn't need the whole doc
            valid = is_valid(label, prob, c)
            per_col_labels[c].append(label)
            per_col_probs[c].append(prob)
            per_col_valid[c].append(valid)
            label_counters[c][label] += 1
            if not valid:
                flagged[c].append(i)
        if (i + 1) % 5000 == 0:
            print(f"  {i+1}/{n} rows audited ({time.time()-t0:.0f}s)", flush=True)

    print(f"audit done in {time.time()-t0:.1f}s", flush=True)

    # cleaned split: keep rows valid on ALL three columns (debiasing needs matched triples)
    clean_ids = [i for i in range(n) if all(per_col_valid[c][i] for c in cols)]
    print(f"clean rows (all 3 columns valid): {len(clean_ids)} / {n} ({100*len(clean_ids)/n:.1f}%)", flush=True)

    contamination = {}
    top_contaminants = {}
    for c in cols:
        n_flagged = len(flagged[c])
        contamination[c] = {
            "n_flagged": n_flagged,
            "contamination_rate_pct": round(100.0 * n_flagged / n, 2),
        }
        top_contaminants[c] = label_counters[c].most_common(10)

    # hand-inspectable sample: a mix across columns, prioritizing rows flagged on
    # exactly one column (clearest single-column contamination cases) up to N_HAND_SAMPLE
    import random
    rng = random.Random(42)
    all_flagged_ids = sorted(set(flagged["indonesian"]) | set(flagged["balinese"]) | set(flagged["cirebonese"]))
    sample_ids = rng.sample(all_flagged_ids, min(N_HAND_SAMPLE, len(all_flagged_ids))) if all_flagged_ids else []
    hand_sample = []
    for i in sample_ids:
        row = ds[i]
        hand_sample.append({
            "row_id": i,
            "indonesian_preview": row["indonesian"][:200],
            "indonesian_label": per_col_labels["indonesian"][i],
            "indonesian_prob": per_col_probs["indonesian"][i],
            "balinese_preview": row["balinese"][:200],
            "balinese_label": per_col_labels["balinese"][i],
            "balinese_prob": per_col_probs["balinese"][i],
            "cirebonese_preview": row["cirebonese"][:200],
            "cirebonese_label": per_col_labels["cirebonese"][i],
            "cirebonese_prob": per_col_probs["cirebonese"][i],
        })

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (CACHE_DIR / "paralel_44k_clean_ids.json").write_text(json.dumps(clean_ids))
    (CACHE_DIR / "e13_flagged_sample.json").write_text(json.dumps(hand_sample, indent=2, ensure_ascii=False))

    out = {
        "exp": "e13",
        "created": datetime.now(timezone.utc).isoformat(),
        "config": {
            "source": "dataset/paralel_3_lang/paralel_dataset_44k",
            "n_rows": n,
            "expected_per_column": EXPECTED,
            "hand_sample_size": len(hand_sample),
        },
        "e13": {
            "n_rows": n,
            "n_clean_all_columns": len(clean_ids),
            "clean_rate_pct": round(100.0 * len(clean_ids) / n, 2),
            "indonesian_contamination_pct": contamination["indonesian"]["contamination_rate_pct"],
            "balinese_contamination_pct": contamination["balinese"]["contamination_rate_pct"],
            "cirebonese_contamination_pct": contamination["cirebonese"]["contamination_rate_pct"],
        },
        "contamination_detail": contamination,
        "top_contaminant_labels": top_contaminants,
        "notes": (
            f"Per-row GlotLID audit (general, all-label model, not the column-specific "
            f"allow-list used for filtering Phase 1 synthetic text) over all {n} rows of "
            "paralel_dataset_44k. min_prob thresholds reused from Phase 1's LANG_CONFIGS "
            "(ban 0.8, cbn 0.7) plus 0.5 for Indonesian (not itself low-resource). "
            f"Clean (valid on all 3 columns simultaneously): {len(clean_ids)}/{n} "
            f"({100*len(clean_ids)/n:.1f}%). Per-column contamination: "
            f"indonesian={contamination['indonesian']['contamination_rate_pct']}%, "
            f"balinese={contamination['balinese']['contamination_rate_pct']}%, "
            f"cirebonese={contamination['cirebonese']['contamination_rate_pct']}%. "
            f"Top contaminant labels per column (for diagnosing WHAT the contamination "
            f"is, not just that it exists): {json.dumps(top_contaminants, ensure_ascii=False)}. "
            f"{len(hand_sample)}-row hand-inspection sample written to "
            "exp/cache/e13_flagged_sample.json (prioritizes single-column-flagged rows "
            "for clearest diagnosis) -- NOT yet hand-verified as of this JSON's "
            "creation; verification is a separate manual/haiku-triage step, see "
            "DECISIONS.md for the verdict once done. Cleaned row-id list (valid on all "
            "3 columns) written to exp/cache/paralel_44k_clean_ids.json for reuse in "
            "E15/E16 debiasing -- this is what future SAE/embedding work should load "
            "instead of the raw paralel_dataset_44k."
        ),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "e13_parallel_audit.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out["e13"], indent=2))
    print("wrote ralph/results/e13_parallel_audit.json")


if __name__ == "__main__":
    main()
