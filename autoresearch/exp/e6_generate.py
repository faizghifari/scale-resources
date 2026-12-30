"""Phase 2 E6 -- four-arm generation (A gap-guided, B random, H hybrid exemplar+topic,
C reused from prior pipeline) at larger scale than Phase 1, with LID + S_lexicon +
MinHash-dedup filtering (extends Phase 1's exp/e2_generate.py; kept as a separate file
so Phase 1's already-verified script/results are untouched).

Usage:
  .venv/bin/python exp/e6_generate.py --lang balinese --arm H --n 100 --tag pilot
  .venv/bin/python exp/e6_generate.py --lang balinese --arm A --n 2000 --tag full

Writes: ralph/results/e6_<lang_code>_<arm>_<tag>.json
        exp/cache/gen6_<lang_code>_<arm>_<tag>.jsonl
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import random
import sys
import time
from datetime import datetime, timezone

sys.path.insert(0, "/home/haznitrama/scale-resources/autoresearch/exp")
from common import CACHE_DIR, RESULTS_DIR
from llm_client import get_client, chat, LOCAL_MODEL
from lexicon_utils import s_lexicon_score, lexicon_hints
from lid_utils import check_text
from dedup_utils import DedupIndex
from e2_generate import LANG_NAME, S_LEXICON_PASS_THRESHOLD, MIN_CHARS, MAX_WORKERS

DEDUP_THRESHOLD = 0.8


def build_system(lang):
    name = LANG_NAME[lang]
    return (
        f"Kamu adalah penulis bahasa {name} yang mahir dan asli. Tugasmu: menulis SATU "
        f"paragraf pendek (4-8 kalimat) HANYA dalam bahasa {name}. KONTEN UTAMA paragraf "
        "harus tentang isi TEKS INDONESIA yang diberikan (fakta, tokoh, peristiwa "
        "spesifiknya) -- jangan menerjemahkan kalimat demi kalimat, tulis ulang dengan "
        "gaya alami. 'Sudut pandang panduan' hanyalah LENSA atau ANGLE opsional untuk "
        "menceritakan isi teks itu (jika relevan); JANGAN mengganti topik teks dengan "
        "topik sudut pandang, dan JANGAN menjawabnya sebagai pertanyaan terpisah kalau "
        "temanya tidak nyambung sama sekali dengan teks -- dalam kasus itu, abaikan "
        "sudut pandangnya dan fokus penuh ke isi teks. Gunakan beberapa kosakata yang "
        "disediakan jika cocok, tapi jangan memaksakan semuanya. ATURAN KETAT: keluarkan "
        "HANYA teks dalam bahasa tersebut, tanpa penjelasan, tanpa judul, tanpa "
        "markdown, tanpa terjemahan ke bahasa Indonesia, tanpa daftar pilihan, tanpa "
        "proses berpikir/penalaran sebelum jawabannya."
    )


def build_user(lang, exemplar_text, hints, topic=None):
    hint_str = "; ".join(f"{a} -> {b}" for a, b in hints) if hints else "(tidak ada)"
    lang_short = LANG_NAME[lang].split(" ")[0]
    parts = [
        "TEKS INDONESIA (ini yang harus diceritakan ulang -- konten utama, JANGAN "
        "diterjemahkan langsung):",
        exemplar_text[:600],
        "",
    ]
    if topic:
        parts += [
            f"Sudut pandang panduan (opsional, hanya lensa/angle, BUKAN topik baru): "
            f"{topic['topic']} -- {topic['subtopic']}",
        ]
        if topic.get("question"):
            parts.append(
                "Pertanyaan panduan (pakai HANYA jika relevan dengan teks di atas, "
                f"kalau tidak relevan abaikan saja): {topic['question']}"
            )
        parts.append("")
    parts += [
        f"Kosakata bantu (Indonesia -> {lang_short}): {hint_str}",
        "",
        "Tulis paragrafnya sekarang (ingat: isi teks Indonesia di atas adalah fokus "
        "utamanya):",
    ]
    return "\n".join(parts)


def seed_for(lang, arm, tag, i):
    h = hashlib.sha256(f"e6-{lang}-{arm}-{tag}-{i}".encode()).hexdigest()
    return int(h[:8], 16) % (2 ** 31)


def load_pool(lang, arm, seed=42):
    lang_code = "ban" if lang == "balinese" else "cbn"
    if arm in ("A", "H"):
        pool = json.loads((CACHE_DIR / f"gap_exemplar_pool_{lang_code}.json").read_text())
        exemplars = [p["text"] for p in pool]
        latents = [p.get("latent") for p in pool]
    elif arm == "B":
        chunks = json.loads((CACHE_DIR / "chunks_neighbor_ind.json").read_text())
        rng = random.Random(seed)
        idx = list(range(len(chunks)))
        rng.shuffle(idx)
        exemplars = [chunks[i] for i in idx]
        latents = [None] * len(idx)
    else:
        raise ValueError(arm)

    topics = [None] * len(exemplars)
    if arm == "H":
        topic_pool = json.loads((CACHE_DIR / "topic_pool.json").read_text())
        rng2 = random.Random(seed + 1)
        # sample independently (with replacement if the topic pool is smaller)
        topics = [rng2.choice(topic_pool) for _ in range(len(exemplars))]
    return exemplars, latents, topics


def generate_one(client, lang, arm, tag, i, exemplar_text, latent, topic):
    """Generates + LID/S_lexicon-checks one doc. Dedup is intentionally NOT done here:
    MinHashLSH insert/query ordering must be deterministic and single-threaded, so it
    runs as a sequential post-pass over `results` (in original index order) after this
    thread pool finishes -- see main()."""
    hints = lexicon_hints(exemplar_text, lang, max_hints=10)
    system = build_system(lang)
    user = build_user(lang, exemplar_text, hints, topic)
    seed = seed_for(lang, arm, tag, i)
    t0 = time.time()
    try:
        out = chat(client, system, user, seed=seed, model=LOCAL_MODEL)
    except Exception as e:
        return {"i": i, "error": str(e), "exemplar": exemplar_text[:200], "latent": latent, "topic": topic}
    text = out["content"]
    ok_len = len(text) >= MIN_CHARS
    lid_ok, lid_reason, lid_label, lid_prob = check_text(text, lang) if ok_len else (False, "too_short", None, 0.0)
    slex = s_lexicon_score(text, lang) if ok_len else 0.0
    # is_duplicate/passed are placeholders here, overwritten by the sequential dedup
    # pass in main() once all generations have completed.
    passed = bool(lid_ok and slex >= S_LEXICON_PASS_THRESHOLD)
    return {
        "i": i,
        "arm": arm,
        "lang": lang,
        "latent": latent,
        "topic": topic,
        "exemplar": exemplar_text[:300],
        "hints": hints,
        "text": text,
        "finish_reason": out["finish_reason"],
        "completion_tokens": out["usage"].get("completion_tokens"),
        "lid_ok": lid_ok,
        "lid_reason": lid_reason,
        "lid_label": lid_label,
        "lid_prob": lid_prob,
        "s_lexicon": slex,
        "is_duplicate": False,
        "passed": passed,
        "seed": seed,
        "seconds": round(time.time() - t0, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True, choices=["balinese", "cirebonese"])
    ap.add_argument("--arm", required=True, choices=["A", "B", "H"])
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--tag", default="full")
    args = ap.parse_args()

    exemplars, latents, topics = load_pool(args.lang, args.arm)
    n = min(args.n, len(exemplars))
    if n < args.n:
        print(f"WARNING: pool has only {len(exemplars)} exemplars, requested {args.n}", flush=True)

    client = get_client()
    t0 = time.time()
    results = [None] * n
    with cf.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {
            ex.submit(
                generate_one, client, args.lang, args.arm, args.tag, i,
                exemplars[i], latents[i], topics[i],
            ): i
            for i in range(n)
        }
        done_count = 0
        for fut in cf.as_completed(futs):
            i = futs[fut]
            results[i] = fut.result()
            done_count += 1
            if done_count % 25 == 0:
                print(f"  {done_count}/{n} done ({time.time()-t0:.0f}s)", flush=True)

    # sequential dedup pass (thread-safe by construction: single-threaded here) over
    # results in original order, so dedup decisions are deterministic regardless of
    # completion order from the thread pool above.
    real_dedup = DedupIndex(threshold=DEDUP_THRESHOLD)
    for r in results:
        if r and "error" not in r and len(r["text"]) >= MIN_CHARS:
            is_dup = real_dedup.is_duplicate(r["text"])
            r["is_duplicate"] = is_dup
            r["passed"] = bool(r["lid_ok"] and r["s_lexicon"] >= S_LEXICON_PASS_THRESHOLD and not is_dup)

    errors = [r for r in results if r and "error" in r]
    valid = [r for r in results if r and "error" not in r]
    n_pass = sum(1 for r in valid if r["passed"])
    n_dup = sum(1 for r in valid if r.get("is_duplicate"))
    pass_rate = round(100.0 * n_pass / len(valid), 1) if valid else 0.0
    lid_pass_rate = round(100.0 * sum(1 for r in valid if r["lid_ok"]) / len(valid), 1) if valid else 0.0
    slex_mean = round(sum(r["s_lexicon"] for r in valid) / len(valid), 4) if valid else 0.0
    reason_counts = {}
    for r in valid:
        if not r["lid_ok"]:
            reason_counts[r["lid_reason"]] = reason_counts.get(r["lid_reason"], 0) + 1

    lang_code = "ban" if args.lang == "balinese" else "cbn"
    key_ns = f"e6_{args.arm}_{lang_code}_{args.tag}"
    out = {
        "exp": "e6",
        "created": datetime.now(timezone.utc).isoformat(),
        "config": {
            "lang": args.lang,
            "arm": args.arm,
            "tag": args.tag,
            "n_requested": args.n,
            "n_attempted": n,
            "model": LOCAL_MODEL,
            "sampling": "temperature=1.0 top_p=0.95 top_k=64 min_p=0.0 repeat_penalty=1.0 max_tokens=1400",
            "s_lexicon_pass_threshold": S_LEXICON_PASS_THRESHOLD,
            "dedup_threshold": DEDUP_THRESHOLD,
            "serving": "llama.cpp llama-server, Gemma-SEA-LION-v4.5-E2B-IT-Q8_0.gguf, -ngl 99 -fa on -c 65536 -np 8 -b 2048 -ub 512 --cache-type-k q8_0 --cache-type-v q8_0",
        },
        key_ns: {
            "n_generated": len(valid),
            "n_errors": len(errors),
            "n_duplicate": n_dup,
            "n_pass": n_pass,
            "pass_rate_pct": pass_rate,
            "lid_pass_rate_pct": lid_pass_rate,
            "s_lexicon_mean": slex_mean,
            "fail_reason_counts": reason_counts,
        },
        "notes": (
            f"Phase 2 E6 arm {args.arm} generation for {args.lang}, tag={args.tag}. "
            f"{len(valid)} docs generated ({len(errors)} request errors), {n_dup} "
            f"flagged as near-duplicates (MinHash Jaccard>={DEDUP_THRESHOLD}, "
            f"5-gram shingles, sequential pass in generation-index order), {n_pass} "
            f"passed LID+S_lexicon+dedup filter ({pass_rate}%). LID pass rate alone: "
            f"{lid_pass_rate}%. Mean S_lexicon: {slex_mean}. "
            f"Failure reasons among LID-checked docs: {reason_counts}."
            + (" Arm H pairs each gap-region exemplar with an independently-sampled "
               "topic/subtopic/question triple from the prior pipeline's topic tree "
               "(exp/cache/topic_pool.json)." if args.arm == "H" else "")
        ),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"e6_{lang_code}_{args.arm}_{args.tag}.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))

    jsonl_path = CACHE_DIR / f"gen6_{lang_code}_{args.arm}_{args.tag}.jsonl"
    with open(jsonl_path, "w") as f:
        for r in results:
            if r:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"wrote {out_path}", flush=True)
    print(f"wrote {jsonl_path}", flush=True)
    print(json.dumps(out[key_ns], indent=2), flush=True)


if __name__ == "__main__":
    main()
