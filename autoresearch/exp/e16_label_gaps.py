"""E16 continued -- topic-level auto-labeling for the labse_base and labse_adapted gap
latents (same procedure as Phase 1's exp/e1_label_gaps.py), so the cross-embedding
comparison is at the level of TOPICS, not latent indices or raw exemplar-text overlap
(which the E15/E16 write-up already flagged as the sharper, correct test).

Usage: .venv/bin/python exp/e16_label_gaps.py --embedding_name labse_base
       .venv/bin/python exp/e16_label_gaps.py --embedding_name labse_adapted
Writes: ralph/results/e16_<embedding_name>_labels.json
"""
import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone

sys.path.insert(0, "/home/haznitrama/scale-resources/autoresearch/exp")
from common import CACHE_DIR, RESULTS_DIR
from llm_client import get_client, chat, LOCAL_MODEL
from e1_label_gaps import SYSTEM, build_user, parse_json_loose


def label_latents(lang, gap_data, client, model_name, seed_base):
    labeled = {}
    for i, (latent_id, info) in enumerate(gap_data.items()):
        exemplars = info["exemplars"]
        if not exemplars:
            continue
        user = build_user(exemplars)
        try:
            out = chat(client, SYSTEM, user, seed=seed_base + i, model=model_name,
                       max_tokens=1400, temperature=0.3)
        except Exception as e:
            print(f"  [{lang}] latent {latent_id}: request failed: {e}", flush=True)
            continue
        parsed = parse_json_loose(out["content"])
        if parsed is None or "topical" not in parsed:
            print(f"  [{lang}] latent {latent_id}: unparsable (finish={out['finish_reason']}): {out['content'][:150]!r}", flush=True)
            continue
        labeled[latent_id] = {
            "topical": bool(parsed["topical"]),
            "topic": str(parsed.get("topic", ""))[:200],
            "r_f": info["r_f"],
            "p_value": info["p_value"],
        }
        print(f"  [{lang}] latent {latent_id}: topical={parsed['topical']} topic={parsed.get('topic','')!r}", flush=True)
    return labeled


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedding_name", required=True)
    args = ap.parse_args()
    tag = args.embedding_name

    client = get_client()
    t0 = time.time()
    all_labels = {}
    for lang in ("ban", "cbn"):
        path = CACHE_DIR / f"e16_{tag}_gap_latents_{lang}.json"
        gap_data = json.loads(path.read_text())
        print(f"labeling {len(gap_data)} gap latents for {lang} ({tag})...", flush=True)
        labeled = label_latents(lang, gap_data, client, LOCAL_MODEL,
                                 seed_base=3000 if lang == "ban" else 4000)
        all_labels[lang] = labeled

    out = {
        "exp": f"e16_{tag}_labels",
        "created": datetime.now(timezone.utc).isoformat(),
        "config": {"model": LOCAL_MODEL, "embedding_name": tag, "labeling_seconds": round(time.time() - t0, 1)},
        f"e16_{tag}_labels": {},
        "notes": "",
    }
    summary_lines = []
    for lang in ("ban", "cbn"):
        labeled = all_labels[lang]
        n = len(labeled)
        n_topical = sum(1 for v in labeled.values() if v["topical"])
        pct = round(100.0 * n_topical / n, 1) if n else 0.0
        out[f"e16_{tag}_labels"][f"pct_gap_latents_topical_{lang}"] = pct
        out[f"e16_{tag}_labels"][f"n_gap_latents_labeled_{lang}"] = n
        topics = [v["topic"] for v in labeled.values() if v["topical"]]
        summary_lines.append(f"{lang}: {n_topical}/{n} ({pct}%) topical. Topics: {topics}")

    out["notes"] = f"Auto-labeling of top-15-per-language gap latents for embedding='{tag}'. " + " | ".join(summary_lines)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"e16_{tag}_labels.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    (CACHE_DIR / f"e16_{tag}_gap_labels_full.json").write_text(json.dumps(all_labels, indent=2, ensure_ascii=False))
    print(f"wrote ralph/results/e16_{tag}_labels.json")
    print(json.dumps(out[f"e16_{tag}_labels"], indent=2))


if __name__ == "__main__":
    main()
