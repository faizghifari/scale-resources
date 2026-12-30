"""Phase 2 -- stream the prior pipeline's massive topic tree (generated_topics.json,
989MB, too large to safely json.load() alongside other concurrent work) into a compact
topic/subtopic/question pool for Arm H (hybrid exemplar+topic prompting).

Usage: .venv/bin/python exp/build_topic_pool.py
Writes: exp/cache/topic_pool.json (list of {"topic","subtopic","question"})
"""
import ijson
import json
import random
import time
from pathlib import Path

SRC = "/home/haznitrama/scale-resources/generated_topics.json"
OUT = Path("/home/haznitrama/scale-resources/autoresearch/exp/cache/topic_pool.json")
SEED = 42


def main():
    t0 = time.time()
    rng = random.Random(SEED)
    pool = []
    n_seen = 0
    with open(SRC, "rb") as f:
        for topic_entry in ijson.items(f, "item"):
            n_seen += 1
            topic_title = str(topic_entry.get("topic", "")).strip().lstrip("﻿")
            subtopics = topic_entry.get("subtopics", [])
            if not topic_title or not subtopics:
                continue
            sub = rng.choice(subtopics)
            sub_title = str(sub.get("title", "")).strip()
            questions = sub.get("questions", [])
            q = rng.choice(questions) if questions else ""
            if not sub_title:
                continue
            pool.append({"topic": topic_title, "subtopic": sub_title, "question": q})
            if n_seen % 5000 == 0:
                print(f"  scanned {n_seen} topics, pool={len(pool)}, {time.time()-t0:.1f}s", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(pool, ensure_ascii=False))
    print(f"done: {n_seen} topics scanned, {len(pool)} pooled, wrote {OUT} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
