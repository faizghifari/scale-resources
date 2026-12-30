"""E2/E3 -- gap-guided (Arm A) and random-exemplar (Arm B) synthetic generation via the
local llama.cpp-served instruction model, with LID + lexicon-coverage filtering (G2).

Usage:
  .venv/bin/python exp/e2_generate.py --lang balinese --arm A --n 100 --tag pilot
  .venv/bin/python exp/e2_generate.py --lang balinese --arm A --n 300 --tag full

Writes: ralph/results/e2_<lang>_<arm>_<tag>.json  (per-run metrics + config)
        exp/cache/gen_<lang>_<arm>_<tag>.jsonl    (every doc, raw + filter verdict)
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone

sys.path.insert(0, "/home/haznitrama/scale-resources/autoresearch/exp")
from common import CACHE_DIR, RESULTS_DIR
from llm_client import get_client, chat, LOCAL_MODEL
from lexicon_utils import s_lexicon_score, lexicon_hints
from lid_utils import check_text

LANG_NAME = {"balinese": "Bali (Basa Bali)", "cirebonese": "Cirebon (Basa Cirebonan)"}
S_LEXICON_PASS_THRESHOLD = 0.15
MIN_CHARS = 60
# Overridable for the 1M-token scale-up run (priority6): server started with a matching
# -np so client concurrency and server slot count stay consistent. Default 8 preserves
# original pilot/scale-up behavior for any other caller.
MAX_WORKERS = int(os.environ.get("E2_MAX_WORKERS", "8"))
_NP_LABEL = os.environ.get("E2_NP_LABEL", "8")


# Contrastive steering for Cirebonese. The observed failure is not disfluency --
# every model tested writes fluent text -- it is that they default to standard
# Javanese, which is the nearest well-resourced neighbour. Naming the specific
# forms is the one prompt lever that addresses that directly.
#
# THE SET IS SPLIT ON PURPOSE. Steering with the same words the evaluation
# counts would measure prompt compliance rather than language, and the marker
# ratio would rise for a reason that means nothing. Only STEER forms go in the
# prompt; the held-out forms (priben/kepriben, isun, reang, beli, gudu, dulur,
# jeh) are never shown and carry the evaluation. Compliance and generalisation
# are then separable: the steer set moving alone is Goodhart, both moving
# together is the model actually reaching for the register.
_CBN_STEER = [
    ("maning", "manèh"), ("sekien", "saiki"), ("lamon", "yèn"),
    ("baé", "waé"), ("kuen", "kuwi"), ("teng", "ing"),
]


def build_system(lang):
    name = LANG_NAME[lang]
    # Mode 2 names the register and the speaker community but gives NO word
    # list. Mode 1 overshot badly -- 65.16 steer forms per 1k against a natural
    # 12.82, i.e. the model stuffing prompted vocabulary at 5x the rate a real
    # writer uses it, which is compliance rather than language. Mode 2 tests
    # whether the register instruction alone does the work without the stuffing.
    _mode = os.environ.get("E2_CBN_CONTRAST", "0")
    if lang == "cirebonese" and _mode == "2":
        return (
            f"Kamu adalah penulis bahasa {name} yang mahir dan asli, lahir dan "
            "besar di Cirebon atau Indramayu. Tugasmu: menulis SATU paragraf "
            "pendek (4-8 kalimat) HANYA dalam bahasa Cirebon tentang topik yang "
            "sama dengan teks Indonesia yang diberikan sebagai konteks. Jangan "
            "menerjemahkan kalimat demi kalimat; tulis konten baru dengan gaya "
            "alami dan bervariasi.\n"
            "PENTING: bahasa Cirebon (Cerbon-Dermayu) BUKAN bahasa Jawa standar "
            "Solo/Yogya, dan bukan bahasa Sunda. Tulislah persis seperti orang "
            "Cirebon atau Indramayu berbicara sehari-hari. Perhatikan contoh "
            "kalimat dan tulisan asli yang diberikan, lalu tirukan dialeknya -- "
            "bukan kosakata bahasa Jawa baku.\n"
            "Gunakan beberapa kosakata yang disediakan jika cocok, tapi jangan "
            "memaksakan semuanya. ATURAN KETAT: keluarkan HANYA teks dalam "
            "bahasa tersebut, tanpa penjelasan, tanpa judul, tanpa markdown, "
            "tanpa terjemahan ke bahasa Indonesia, tanpa daftar pilihan, tanpa "
            "proses berpikir/penalaran sebelum jawabannya."
        )
    if lang == "cirebonese" and _mode == "1":
        pairs = ", ".join(f"{a} (bukan {b})" for a, b in _CBN_STEER)
        return (
            f"Kamu adalah penulis bahasa {name} yang mahir dan asli. Tugasmu: menulis "
            f"SATU paragraf pendek (4-8 kalimat) HANYA dalam bahasa {name} tentang "
            "topik yang sama dengan teks Indonesia yang diberikan sebagai konteks. "
            "Jangan menerjemahkan kalimat demi kalimat; tulis konten baru dengan gaya "
            "alami dan bervariasi.\n"
            "PENTING: bahasa Cirebon (Cerbon-Dermayu) BUKAN bahasa Jawa standar. "
            "Jangan menulis dalam bahasa Jawa Solo/Yogya. Gunakan bentuk khas Cirebon "
            f"seperti: {pairs}. "
            "Tulislah seperti orang Cirebon atau Indramayu berbicara sehari-hari, "
            "bukan seperti teks bahasa Jawa baku.\n"
            "Gunakan beberapa kosakata yang disediakan jika cocok, tapi jangan "
            "memaksakan semuanya. ATURAN KETAT: keluarkan HANYA teks dalam bahasa "
            "tersebut, tanpa penjelasan, tanpa judul, tanpa markdown, tanpa "
            "terjemahan ke bahasa Indonesia, tanpa daftar pilihan, tanpa proses "
            "berpikir/penalaran sebelum jawabannya."
        )
    return (
        f"Kamu adalah penulis bahasa {name} yang mahir dan asli. Tugasmu: menulis SATU "
        f"paragraf pendek (4-8 kalimat) HANYA dalam bahasa {name} tentang topik yang sama "
        "dengan teks Indonesia yang diberikan sebagai konteks. Jangan menerjemahkan "
        "kalimat demi kalimat; tulis konten baru dengan gaya alami dan bervariasi. "
        "Gunakan beberapa kosakata yang disediakan jika cocok, tapi jangan memaksakan "
        "semuanya. ATURAN KETAT: keluarkan HANYA teks dalam bahasa tersebut, tanpa "
        "penjelasan, tanpa judul, tanpa markdown, tanpa terjemahan ke bahasa Indonesia, "
        "tanpa daftar pilihan, tanpa proses berpikir/penalaran sebelum jawabannya."
    )


# Opt-in: inject retrieved parallel SENTENCE pairs alongside the lexicon glosses.
# The literature says this is the ingredient that matters -- Aycock et al.
# (arXiv 2409.19151) find almost all of a grammar book's benefit comes from its
# parallel examples rather than its explanations. Off by default so the existing
# corpus stays reproducible; set E2_PARALLEL_K to enable and A/B it.
_PARALLEL_K = int(os.environ.get("E2_PARALLEL_K", "0"))
# Independent toggle so parallel pairs and real passages can be varied
# factorially rather than confounded together.
_REAL_K = int(os.environ.get("E2_REAL_K", "0"))


def build_user(lang, exemplar_text, hints):
    hint_str = "; ".join(f"{a} -> {b}" for a, b in hints) if hints else "(tidak ada)"
    label = LANG_NAME[lang].split(" ")[0]
    examples = ""
    if _PARALLEL_K > 0:
        from parallel_hints import parallel_hints, render, warm
        warm(lang)          # thread-safe; no-op after the first call
        examples = render(parallel_hints(exemplar_text, lang, k=_PARALLEL_K), label)
    if _REAL_K > 0:
        from parallel_hints import real_hints, render_real, warm_real
        warm_real(lang)
        examples += render_real(real_hints(exemplar_text[:80], lang, k=_REAL_K), label)
    return (
        "Teks Indonesia (untuk konteks topik saja, JANGAN diterjemahkan langsung):\n"
        f"{exemplar_text[:600]}\n\n"
        f"Kosakata bantu (Indonesia -> {label}): {hint_str}\n"
        f"{examples}\n"
        "Tulis paragrafnya sekarang:"
    )


def seed_for(lang, arm, tag, i):
    h = hashlib.sha256(f"{lang}-{arm}-{tag}-{i}".encode()).hexdigest()
    return int(h[:8], 16) % (2 ** 31)


_ARM_A_POOL_SUFFIX = os.environ.get("E2_ARM_A_POOL_SUFFIX", "")


def load_pool(lang, arm):
    lang_code = "ban" if lang == "balinese" else "cbn"
    if arm == "A":
        pool_path = CACHE_DIR / f"gap_exemplar_pool_{lang_code}{_ARM_A_POOL_SUFFIX}.json"
        pool = json.loads(pool_path.read_text())
        return [p["text"] for p in pool], [p.get("latent") for p in pool]
    elif arm == "B":
        chunks = json.loads((CACHE_DIR / "chunks_neighbor_ind.json").read_text())
        import random
        rng = random.Random(42)
        idx = list(range(len(chunks)))
        rng.shuffle(idx)
        return [chunks[i] for i in idx], [None] * len(idx)
    raise ValueError(arm)


def generate_one(client, lang, arm, tag, i, exemplar_text, latent):
    hints = lexicon_hints(exemplar_text, lang, max_hints=10)
    system = build_system(lang)
    user = build_user(lang, exemplar_text, hints)
    seed = seed_for(lang, arm, tag, i)
    t0 = time.time()
    try:
        out = chat(client, system, user, seed=seed, model=LOCAL_MODEL)
    except Exception as e:
        return {"i": i, "error": str(e), "exemplar": exemplar_text[:200], "latent": latent}
    text = out["content"]
    ok_len = len(text) >= MIN_CHARS
    lid_ok, lid_reason, lid_label, lid_prob = check_text(text, lang) if ok_len else (False, "too_short", None, 0.0)
    slex = s_lexicon_score(text, lang) if ok_len else 0.0
    passed = bool(lid_ok and slex >= S_LEXICON_PASS_THRESHOLD)
    return {
        "i": i,
        "arm": arm,
        "lang": lang,
        "latent": latent,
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
        "passed": passed,
        "seed": seed,
        "seconds": round(time.time() - t0, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True, choices=["balinese", "cirebonese"])
    ap.add_argument("--arm", required=True, choices=["A", "B"])
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--tag", default="full")
    args = ap.parse_args()

    exemplars, latents = load_pool(args.lang, args.arm)
    n = min(args.n, len(exemplars))
    if n < args.n:
        print(f"WARNING: pool has only {len(exemplars)} exemplars, requested {args.n}", flush=True)

    client = get_client()
    t0 = time.time()
    results = [None] * n
    with cf.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {
            ex.submit(generate_one, client, args.lang, args.arm, args.tag, i, exemplars[i], latents[i]): i
            for i in range(n)
        }
        done_count = 0
        for fut in cf.as_completed(futs):
            i = futs[fut]
            results[i] = fut.result()
            done_count += 1
            if done_count % 25 == 0:
                print(f"  {done_count}/{n} done ({time.time()-t0:.0f}s)", flush=True)

    errors = [r for r in results if r and "error" in r]
    valid = [r for r in results if r and "error" not in r]
    n_pass = sum(1 for r in valid if r["passed"])
    pass_rate = round(100.0 * n_pass / len(valid), 1) if valid else 0.0
    lid_pass_rate = round(100.0 * sum(1 for r in valid if r["lid_ok"]) / len(valid), 1) if valid else 0.0
    slex_mean = round(sum(r["s_lexicon"] for r in valid) / len(valid), 4) if valid else 0.0
    reason_counts = {}
    for r in valid:
        if not r["lid_ok"]:
            reason_counts[r["lid_reason"]] = reason_counts.get(r["lid_reason"], 0) + 1

    lang_code = "ban" if args.lang == "balinese" else "cbn"
    key_ns = f"e2_{args.arm}_{lang_code}_{args.tag}"
    out = {
        "exp": "e2",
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
            "serving": f"llama.cpp llama-server, Gemma-SEA-LION-v4.5-E2B-IT-Q8_0.gguf, -ngl 99 -fa on -c 65536 -np {_NP_LABEL} -b 2048 -ub 512 --cache-type-k q8_0 --cache-type-v q8_0",
        },
        key_ns: {
            "n_generated": len(valid),
            "n_errors": len(errors),
            "n_pass": n_pass,
            "pass_rate_pct": pass_rate,
            "lid_pass_rate_pct": lid_pass_rate,
            "s_lexicon_mean": slex_mean,
            "fail_reason_counts": reason_counts,
        },
        "notes": (
            f"Arm {args.arm} ({'gap-guided' if args.arm=='A' else 'random-exemplar'}) "
            f"generation for {args.lang}, tag={args.tag}. {len(valid)} docs generated "
            f"({len(errors)} request errors), {n_pass} passed LID+S_lexicon filter "
            f"({pass_rate}%). LID pass rate alone: {lid_pass_rate}%. Mean S_lexicon "
            f"(fraction of unique tokens found in the target-language lexicon; "
            f"pass threshold {S_LEXICON_PASS_THRESHOLD}): {slex_mean}. "
            f"Failure reasons among LID-checked docs: {reason_counts}."
        ),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"e2_{lang_code}_{args.arm}_{args.tag}.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))

    jsonl_path = CACHE_DIR / f"gen_{lang_code}_{args.arm}_{args.tag}.jsonl"
    with open(jsonl_path, "w") as f:
        for r in results:
            if r:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"wrote {out_path}", flush=True)
    print(f"wrote {jsonl_path}", flush=True)
    print(json.dumps(out[key_ns], indent=2), flush=True)


if __name__ == "__main__":
    main()
