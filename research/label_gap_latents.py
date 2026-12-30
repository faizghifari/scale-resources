#!/usr/bin/env python
"""Label the SAE gap latents that the PRODUCTION exemplar pool actually uses.

Why this is needed. e1_label_gaps.py labelled 15 latents per language from the
pilot SAE run. The production pool draws on 131 (Balinese) / 167 (Cirebonese)
latents from the full-scale run, and the intersection with those labels is
ZERO -- so nothing readable exists for the latents in use. Latent-conditioned
generation cannot be built without this, because a latent id is a number and
means nothing to a generator.

It also re-runs the G1 question (are these gaps topical or artifacts?) on the
latent set that is actually in use, rather than on 15 that are not.

Method: for each latent take its top-activating exemplars, ask the served
instruction model for one short Indonesian topic label plus a topical/artifact
judgment, reusing the system prompt from e1_label_gaps.py so the judgments stay
comparable to the pilot.

    python research/label_gap_latents.py --lang balinese \
        --servers 9005,9006,9007 --out autoresearch/exp/cache/gap_labels_prod_ban.json
"""
from __future__ import annotations
import argparse, json, re, sys, threading, queue, urllib.request
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "autoresearch/exp/cache"

SYSTEM = (
    "Kamu adalah asisten riset linguistik. Kamu akan diberi beberapa cuplikan teks "
    "berbahasa Indonesia yang semuanya mengaktifkan satu fitur laten yang sama dari "
    "sebuah model. Tugasmu:\n"
    "1. Tentukan apakah cuplikan-cuplikan ini berbagi SATU TEMA/TOPIK dunia-nyata yang "
    "koheren (misal: 'olahraga sepak bola', 'resep masakan', 'sejarah kerajaan'), ATAU "
    "hanya berbagi kemiripan dangkal (format penulisan, panjang teks, daftar angka, "
    "potongan HTML/wiki, dsb) tanpa tema yang jelas.\n"
    "2. Jika topikal, beri LABEL TOPIK singkat (3-6 kata) dalam bahasa Indonesia.\n"
    "Jawab HANYA dengan JSON: {\"topical\": true/false, \"topic\": \"...\"}"
)


def post(port, payload, timeout=180):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True, choices=["balinese", "cirebonese"])
    ap.add_argument("--pool", default=None)
    ap.add_argument("--servers", default="9005,9006,9007")
    ap.add_argument("--workers-per-server", type=int, default=2)
    ap.add_argument("--top-k", type=int, default=8,
                    help="exemplars per latent, taken by activation")
    ap.add_argument("--snippet", type=int, default=350)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    code = "ban" if a.lang == "balinese" else "cbn"
    pool_path = Path(a.pool) if a.pool else CACHE / f"gap_exemplar_pool_{code}_filtered.json"
    pool = json.loads(pool_path.read_text())

    by_latent: dict[str, list] = {}
    for e in pool:
        by_latent.setdefault(str(e["latent"]), []).append(e)
    for k in by_latent:
        by_latent[k].sort(key=lambda e: -float(e.get("activation") or 0))
        by_latent[k] = by_latent[k][:a.top_k]
    print(f"{a.lang}: {len(by_latent)} latents, {len(pool):,} exemplars in pool")

    work = queue.Queue()
    for lat, exs in by_latent.items():
        work.put((lat, exs))
    ports = [p.strip() for p in a.servers.split(",") if p.strip()]
    out, lock = {}, threading.Lock()

    def worker(port):
        while True:
            try:
                lat, exs = work.get_nowait()
            except queue.Empty:
                return
            snips = "\n\n".join(
                f"[{i+1}] {e['text'][:a.snippet]}" for i, e in enumerate(exs))
            payload = {"model": "label", "temperature": 0.2, "max_tokens": 200,
                       "messages": [{"role": "system", "content": SYSTEM},
                                    {"role": "user", "content": snips}],
                       "chat_template_kwargs": {"enable_thinking": False}}
            try:
                txt = post(port, payload)["choices"][0]["message"]["content"]
            except Exception as e:
                with lock:
                    out[lat] = {"error": f"{type(e).__name__}: {e}"[:120]}
                continue
            m = re.search(r"\{.*\}", txt, re.S)
            rec = {"raw": txt[:200]}
            if m:
                try:
                    j = json.loads(m.group(0))
                    rec = {"topical": bool(j.get("topical")),
                           "topic": str(j.get("topic", "")).strip()[:80]}
                except Exception:
                    pass
            rec["n_exemplars"] = len(exs)
            with lock:
                out[lat] = rec
                if len(out) % 20 == 0:
                    print(f"  {len(out)}/{len(by_latent)}", flush=True)

    ts = []
    for p in ports:
        for _ in range(a.workers_per_server):
            t = threading.Thread(target=worker, args=(p,), daemon=True)
            t.start(); ts.append(t)
    for t in ts:
        t.join()

    ok = [v for v in out.values() if "topic" in v]
    top = [v for v in ok if v.get("topical")]
    Path(a.out).write_text(json.dumps(
        {"lang": a.lang, "pool": str(pool_path), "top_k": a.top_k,
         "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
         "labels": out}, ensure_ascii=False, indent=1))
    print(f"wrote {a.out}: {len(out)} latents, {len(ok)} parsed, "
          f"{len(top)} topical ({100*len(top)/max(len(ok),1):.1f}%)")
    for lat, v in list(out.items())[:8]:
        print(f"  {lat:>5}  topical={v.get('topical')}  {v.get('topic','')}")


if __name__ == "__main__":
    main()
