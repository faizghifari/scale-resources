"""Phase 02l: remove evaluation items that leaked into the training corpora.

WHY
---
The Cirebonese expansion (phase02j) drew on /home/haznitrama/Cirebonese/corpus/
including others/, which holds past school exam papers ("US-Bahasa-Cirebon-2014"
and similar). The Cirebonese MCQA and SQA evaluation sets were themselves built
from school exam material. Those two facts together mean the training corpus can
contain evaluation questions verbatim, and a spot check confirmed it: 9 of 1,619
evaluation questions of >=25 characters appear word-for-word in the training
text, among them

    "Kenangapa Nyi Endang Darma dikongkon meneng ning kulon kali Cimanuk?"
    "Apa sing diarani lingkungan urip?"

0.56% is small, but train/test contamination is not the kind of defect that is
acceptable at low rates -- it inflates exactly the benchmark the research will be
judged on, and it is invisible in any aggregate quality metric.

The same check is run against the Balinese corpora and the Balinese MCQA set,
because bali_hq sources could carry the same risk and an unchecked assumption is
what produced every other contamination finding in this project.

METHOD
Whitespace-normalised substring matching of each evaluation QUESTION against each
training document. Questions shorter than 25 characters are skipped: they are
generic stems ("Apa artine ...") whose appearance in ordinary prose is
coincidence rather than leakage, and matching on them would delete legitimate
text. Any training document containing a longer question verbatim is dropped
whole -- the surrounding context is exam material too, so trimming just the
matched span would leave the answer-bearing text in place.

Answers are deliberately NOT matched. Cirebonese SQA answers have a median length
of 10 characters (single words like "gangsal"), so matching them would delete
every document containing a common word.

Rewrites the affected splits in place and records what was removed.

Writes: experiments/results/phase02l_decontamination.json
"""
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from datasets import load_from_disk, Dataset

ROOT = Path("/home/haznitrama/scale-resources")
RESULTS = ROOT / "autoresearch/experiments/results/phase02l_decontamination.json"

MIN_Q_CHARS = 25

# (corpus split path, [eval files to protect against])
TARGETS = [
    ("dataset/cpt/cbn_expanded_v4_train",
     ["dataset/quiz/cbn_mcqa.json", "dataset/quiz/cbn_sqa.json"]),
    ("dataset/cpt/cbn_expanded_v4_val",
     ["dataset/quiz/cbn_mcqa.json", "dataset/quiz/cbn_sqa.json"]),
    ("dataset/cpt/ban_clean_v4_train", ["dataset/quiz/bali_mcqa.json"]),
    ("dataset/cpt/ban_clean_v4_val", ["dataset/quiz/bali_mcqa.json"]),
    ("dataset/cpt/ban_clean_v5_train", ["dataset/quiz/bali_mcqa.json"]),
    ("dataset/cpt/ban_clean_v3_train", ["dataset/quiz/bali_mcqa.json"]),
]


def norm(s):
    return " ".join(str(s).split())


def load_questions(files):
    qs = []
    for f in files:
        p = ROOT / f
        if not p.exists():
            continue
        try:
            d = json.loads(p.read_text())
        except Exception:
            continue
        if not isinstance(d, list):
            continue
        for it in d:
            if not isinstance(it, dict):
                continue
            q = norm(it.get("question", ""))
            if len(q) >= MIN_Q_CHARS:
                qs.append(q)
    return sorted(set(qs))


def main():
    t0 = time.time()
    report = {
        "exp": "phase02l_decontaminate",
        "created": datetime.now(timezone.utc).isoformat(),
        "method": (f"whitespace-normalised substring match of eval QUESTIONS "
                   f">= {MIN_Q_CHARS} chars against training documents; matching "
                   f"documents dropped whole. Answers not matched (Cirebonese SQA "
                   f"answers have median length 10 chars, so matching them would "
                   f"delete any document containing a common word)."),
        "splits": {},
    }

    for rel, eval_files in TARGETS:
        p = ROOT / rel
        if not p.exists():
            print(f"  {rel}: missing, skipping", flush=True)
            continue
        qs = load_questions(eval_files)
        if not qs:
            print(f"  {rel}: no eval questions loaded, skipping", flush=True)
            continue

        texts = list(load_from_disk(str(p))["text"])
        keep, removed, matched_q = [], 0, []
        for t in texts:
            n = norm(t)
            hit = next((q for q in qs if q in n), None)
            if hit:
                removed += 1
                if len(matched_q) < 8:
                    matched_q.append(hit[:100])
            else:
                keep.append(t)

        if removed:
            tmp = ROOT / (rel + "__tmp")
            Dataset.from_dict({"text": keep}).save_to_disk(str(tmp))
            shutil.rmtree(str(p))
            tmp.rename(p)

        report["splits"][rel] = {
            "eval_questions_checked": len(qs),
            "before": len(texts), "after": len(keep), "removed": removed,
            "removed_rate": round(removed / max(1, len(texts)), 5),
            "example_leaked_questions": matched_q,
        }
        print(f"  {rel:36s} {len(texts):>8,} -> {len(keep):>8,}  (-{removed}, "
              f"{100*removed/max(1,len(texts)):.3f}%)  [{len(qs)} eval qs]", flush=True)

    report["elapsed_s"] = round(time.time() - t0, 1)
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("PHASE02L COMPLETE", flush=True)


if __name__ == "__main__":
    main()
