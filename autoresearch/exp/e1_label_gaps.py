"""E1 step 3 -- auto-label gap latents (topic + topical-vs-artifact judgment) using the
local llama.cpp-served instruction model. Tests G1: are coverage gaps content gaps or
orthographic/length/formatting artifacts?

Reads exp/cache/gap_latents_ban.json / gap_latents_cbn.json (written by
exp/e1_sae_gap_discovery.py). Writes ralph/results/e1_gap_labels.json.
"""
import json
import re
import sys
import time
from datetime import datetime, timezone

sys.path.insert(0, "/home/haznitrama/scale-resources/autoresearch/exp")
from common import CACHE_DIR, RESULTS_DIR
from llm_client import get_client, chat

SYSTEM = (
    "Kamu adalah asisten riset linguistik. Kamu akan diberi beberapa cuplikan teks "
    "berbahasa Indonesia yang semuanya mengaktifkan satu fitur laten yang sama dari "
    "sebuah model. Tugasmu:\n"
    "1. Tentukan apakah cuplikan-cuplikan ini berbagi SATU TEMA/TOPIK dunia-nyata yang "
    "koheren (misal: 'olahraga sepak bola', 'resep masakan', 'sejarah kerajaan'), ATAU "
    "hanya berbagi kemiripan dangkal (format penulisan, panjang teks, daftar angka, "
    "potongan HTML/wiki, dsb) tanpa tema yang jelas.\n"
    "2. Jika ada tema, beri label topik singkat (3-6 kata, dalam bahasa Indonesia).\n"
    "Jawab HANYA dalam format JSON satu baris, tanpa penjelasan lain, persis seperti:\n"
    '{"topical": true, "topic": "label topik singkat"}\n'
    "atau\n"
    '{"topical": false, "topic": "alasan singkat kenapa bukan tema (mis. format/panjang/artefak)"}\n'
    "JANGAN menunjukkan proses berpikir/penalaran apa pun sebelum JSON; langsung tulis JSON-nya saja."
)


def build_user(exemplars):
    lines = [f"- {e['text']}" for e in exemplars]
    return "Cuplikan:\n" + "\n".join(lines) + "\n\nJawab dalam format JSON yang diminta."


def parse_json_loose(text):
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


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
            print(f"  [{lang}] latent {latent_id}: unparsable (finish={out['finish_reason']}, "
                  f"tokens={out['usage'].get('completion_tokens')}): {out['content'][:200]!r}", flush=True)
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
    from llm_client import LOCAL_MODEL
    client = get_client()
    t0 = time.time()
    all_labels = {}
    for lang in ("ban", "cbn"):
        path = CACHE_DIR / f"gap_latents_{lang}.json"
        gap_data = json.loads(path.read_text())
        print(f"labeling {len(gap_data)} gap latents for {lang}...", flush=True)
        labeled = label_latents(lang, gap_data, client, LOCAL_MODEL, seed_base=1000 if lang == "ban" else 2000)
        all_labels[lang] = labeled

    out = {
        "exp": "e1_gap_labels",
        "created": datetime.now(timezone.utc).isoformat(),
        "config": {"model": LOCAL_MODEL, "labeling_seconds": round(time.time() - t0, 1)},
        "e1": {},
        "notes": "",
    }
    summary_lines = []
    for lang in ("ban", "cbn"):
        labeled = all_labels[lang]
        n = len(labeled)
        n_topical = sum(1 for v in labeled.values() if v["topical"])
        pct = round(100.0 * n_topical / n, 1) if n else 0.0
        out["e1"][f"pct_gap_latents_topical_{lang}"] = pct
        out["e1"][f"n_gap_latents_labeled_{lang}"] = n
        topics = [v["topic"] for v in labeled.values() if v["topical"]][:8]
        summary_lines.append(f"{lang}: {n_topical}/{n} ({pct}%) topical. Example topics: {topics}")

    out["notes"] = (
        "Auto-labeling of the top gap latents (by neighbor activation mass, capped at "
        f"{15} per language in exp/e1_sae_gap_discovery.py) via the local "
        f"llama.cpp-served {LOCAL_MODEL}: each latent's top-activating Indonesian "
        "exemplar chunks are shown to the model, which judges whether they share a "
        "coherent real-world topic (topical=true) or only superficial/formatting "
        "similarity (topical=false), and gives a short topic label if topical. "
        "This is the direct empirical input to Gate G1. " + " | ".join(summary_lines)
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "e1_gap_labels.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    (CACHE_DIR / "gap_labels_full.json").write_text(json.dumps(all_labels, indent=2, ensure_ascii=False))
    print("wrote e1_gap_labels.json")
    print(json.dumps(out["e1"], indent=2))


if __name__ == "__main__":
    main()
