#!/usr/bin/env python
"""Build the four prompt variants for the latent-conditioning experiment.

F39 identified the hole this fills: the SAE gap latent is attached to every
exemplar and recorded in the output, but is NEVER stated in the prompt. Gap
guidance has therefore only ever acted through WHICH exemplar is sampled. This
is the first test of stating it.

  A_control   the production prompt: Indonesian exemplar + lexicon glosses
              + real target-language style anchors.
  B_latent    A, plus "Topik: <label of THIS exemplar's latent>".
  C_mismatch  A, plus "Topik: <label of a DIFFERENT, randomly chosen latent>".
  D_freeform  the label ALONE -- no Indonesian exemplar at all -- plus the same
              style anchors.

WHY C EXISTS. If B beats A, C says whether the CORRECT gap topic did the work
or whether any topic instruction would have. Without it a positive B is
uninterpretable, and F65 is the cautionary case: naming target-language words
in the prompt raised the very score that gates the corpus while making the text
worse, so "adding words to the prompt helps" is a claim this programme has
already been burned by.

WHY D IS THE INTERESTING ARM. A/B/C are all anchored to one Indonesian passage,
so output vocabulary is tied to that passage's topic AND phrasing. D removes the
anchor, which is where latent conditioning does real work rather than restating
the input, and it is the only arm that could plausibly move F71's lexical
thinness.

KNOWN RISK, recorded before running: the labels describe gaps relative to
Indonesian Wikipedia, so many are world-encyclopedia topics ("Uni Eropa",
"Sejarah dan Politik Israel"). Vocabulary generated for those may be real but
irrelevant to a Balinese-domain eval set, which would sink D without saying
anything about latent conditioning as such.

    python research/build_latent_bundles.py --lang balinese --limit 12000
"""
from __future__ import annotations
import argparse, gzip, json, random, sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "autoresearch/exp"))
OUT = ROOT / "research" / "bundles"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True, choices=["balinese", "cirebonese"])
    ap.add_argument("--limit", type=int, default=12000)
    ap.add_argument("--real-k", type=int, default=2)
    ap.add_argument("--parallel-k", type=int, default=None,
                    help="Retrieved parallel sentence pairs. Default is "
                         "PER-LANGUAGE, matching the production recipe each "
                         "language's factorial actually chose: 0 for Balinese "
                         "(F44 -- real passages alone win, parallel on top is "
                         "slightly worse) and 4 for Cirebonese (F43 -- parallel "
                         "+ real gives 82.1%% LID pass against 72.9%% for real "
                         "alone; F65 made it the production recipe). Testing "
                         "latent conditioning against a NON-production control "
                         "would not transfer to a production run.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--topical-only", action="store_true",
                    help="Keep only latents the labeller called topical. OFF by "
                         "default: spot-checking showed that flag misfires -- it "
                         "marked 'Perang dan Militer Kuno' and 'Daftar film dan "
                         "serial' non-topical, which are plainly topics.")
    a = ap.parse_args()

    import e2_generate as e2
    from lexicon_utils import lexicon_hints

    code = "ban" if a.lang == "balinese" else "cbn"
    pool = json.loads((ROOT / f"autoresearch/exp/cache/gap_exemplar_pool_{code}_filtered.json").read_text())
    labels = json.loads((ROOT / f"autoresearch/exp/cache/gap_labels_prod_{code}.json").read_text())["labels"]

    usable = {k: v["topic"] for k, v in labels.items()
              if v.get("topic") and (v.get("topical") or not a.topical_only)}
    print(f"{a.lang}: {len(labels)} latents labelled, {len(usable)} usable as topics")

    items = [e for e in pool if str(e["latent"]) in usable][:a.limit]
    print(f"exemplars selected: {len(items):,}")

    pk = a.parallel_k
    if pk is None:
        pk = 0 if a.lang == "balinese" else 4
    _src = "production default" if a.parallel_k is None else "EXPLICIT OVERRIDE"
    print(f"parallel_k={pk} real_k={a.real_k} ({_src} for {a.lang})")
    e2._ARM_A_POOL_SUFFIX = "_filtered"
    e2._PARALLEL_K = pk
    e2._REAL_K = a.real_k
    if pk:
        from parallel_hints import warm
        warm(a.lang)
    if a.real_k:
        from parallel_hints import warm_real
        warm_real(a.lang)
    system = e2.build_system(a.lang)
    label_name = e2.LANG_NAME[a.lang].split(" ")[0]

    rng = random.Random(a.seed)
    all_topics = sorted(set(usable.values()))

    def anchors(seed_text):
        out = ""
        if pk:
            from parallel_hints import parallel_hints, render
            out += render(parallel_hints(seed_text, a.lang, k=pk), label_name)
        if a.real_k:
            from parallel_hints import real_hints, render_real
            out += render_real(real_hints(seed_text[:80], a.lang, k=a.real_k), label_name)
        return out

    OUT.mkdir(parents=True, exist_ok=True)
    arms = ("A_control", "B_latent", "C_mismatch", "D_freeform")
    # Tag the filename with parallel_k. Without it a second build at a different
    # parallel_k SILENTLY OVERWRITES the first one's bundles, which is exactly
    # what happened on 2026-09-09 -- the pk0 bundles behind the Balinese arms
    # were clobbered by a pk4 build and had to be recovered from taco. The
    # generated corpora and scores survived; the exact prompts nearly did not.
    tag = f"_pk{pk}"
    fh = {arm: gzip.open(OUT / f"{a.lang}_latent_{arm}{tag}.jsonl.gz", "wt",
                         encoding="utf-8")
          for arm in arms}
    meta = {"_meta": True, "lang": a.lang, "parallel_k": pk, "real_k": a.real_k,
            "pool_suffix": "_filtered", "n": len(items), "system": system,
            "generated": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    for arm in arms:
        fh[arm].write(json.dumps({**meta, "arm": arm}, ensure_ascii=False) + "\n")

    for i, e in enumerate(items):
        lat = str(e["latent"])
        topic = usable[lat]
        wrong = rng.choice([t for t in all_topics if t != topic]) or topic
        text = e["text"]
        hints = lexicon_hints(text, a.lang, max_hints=10)
        hint_str = "; ".join(f"{x} -> {y}" for x, y in hints) if hints else "(tidak ada)"
        base = (
            "Teks Indonesia (untuk konteks topik saja, JANGAN diterjemahkan langsung):\n"
            f"{text[:600]}\n\n"
            f"Kosakata bantu (Indonesia -> {label_name}): {hint_str}\n"
        )
        anc = anchors(text)
        common = dict(i=i, latent=e["latent"])
        rows = {
            "A_control": base + anc + "\nTulis paragrafnya sekarang:",
            "B_latent": base + f"Topik yang harus ditulis: {topic}\n" + anc
                        + "\nTulis paragrafnya sekarang:",
            "C_mismatch": base + f"Topik yang harus ditulis: {wrong}\n" + anc
                          + "\nTulis paragrafnya sekarang:",
            # D drops the Indonesian passage entirely; anchors are retrieved by
            # the TOPIC so the arm never sees the exemplar in any form.
            "D_freeform": f"Topik yang harus ditulis: {topic}\n"
                          + anchors(topic) + "\nTulis paragrafnya sekarang:",
        }
        for arm in arms:
            fh[arm].write(json.dumps({**common, "user": rows[arm],
                                      "topic": topic if arm != "C_mismatch" else wrong},
                                     ensure_ascii=False) + "\n")
    for arm in arms:
        fh[arm].close()
        p = OUT / f"{a.lang}_latent_{arm}{tag}.jsonl.gz"
        print(f"  wrote {p.name}  {p.stat().st_size/1e6:.1f} MB")


if __name__ == "__main__":
    main()
