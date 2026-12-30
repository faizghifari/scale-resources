"""S4 / data-value E0, LOCAL step: pack each language's inputs for taco.

Light I/O only (the heavy steps -- 10-gram decontamination, tokenizer counts, cell
assembly, training -- run on taco, see s4_build.py). Per language writes to OUT/<lang>/:

  syn.jsonl      a uniform random sample of the leak-filtered synthetic pool, ~TARGET
                 est. tokens (chars/4), sorted by a text-hash key so every prefix is
                 itself a uniform sample (nested budgets = prefixes). Keeps the per-doc
                 metadata the data-value work needs: corpus, src_i, latent, score.
  real.jsonl     the current real train split (text, source)
  eval.jsonl     the OOD floor (text, source)
  meta.json      counts, sampling rate, source corpora

Then xz everything and write MD5SUMS. Deterministic: same inputs -> same bytes.
"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path("/home/haznitrama/scale-resources")
SC = ROOT / "dataset/synthetic_clean"

LANGS = {
    "ban": dict(
        syn=["ban_107M_llamatuned", "ban_rest_apple", "ban_rest_taco", "ban_ext1_apple_taco",
             "ban_ext1_taco", "ban_gap_rest_stew", "ban_gap_ext1_stew_taco",
             "ban_gap_ext1_tail", "ban_gap_ext1_stew_apple_on_taco"],
        real="dataset/cpt/ban_clean_v6_train", eval="dataset/eval/ban/nusax_test_clean",
        tok="models/tokenizers_v6/ban_16k"),
    "cbn": dict(
        syn=["cbn_277M_llamasealion", "cbn_ext1_llamasealion"],
        real="dataset/cpt/cbn_train_disjoint", eval="dataset/eval/cbn/ood_clean_v2",
        tok="models/tokenizers_v6/cbn_only_16k", neighbour="dataset/cpt/jav_cpt"),
    "min": dict(syn=["min_500M_llamatuned"], real="dataset/cpt/min_real_v6_train",
                eval="dataset/eval/min/ood_clean_v2", tok="models/tokenizers_v8/min_16k"),
    "ace": dict(syn=["ace_500M_llamatuned"], real="dataset/cpt/ace_real_v7_train",
                eval="dataset/eval/ace/ood_clean", tok="models/tokenizers_v8/ace_16k"),
    "bug": dict(syn=["bug_500M_llamatuned"], real="dataset/cpt/bug_real_v6_train",
                eval="dataset/eval/bug/ood_clean", tok="models/tokenizers_v8/bug_16k"),
}


def key(text):
    return int(hashlib.md5(text.encode("utf-8")).hexdigest()[:15], 16) / 16 ** 15


def dump_ds(path, out, cols=("text", "source")):
    from datasets import load_from_disk
    ds = load_from_disk(str(ROOT / path))
    keep = [c for c in cols if c in ds.column_names]
    n = 0
    with open(out, "w", encoding="utf-8") as fh:
        for row in ds.select_columns(keep):
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--langs", nargs="*", default=list(LANGS))
    ap.add_argument("--target", type=float, default=200e6, help="est. tokens (chars/4) per language")
    a = ap.parse_args()
    for lang in a.langs:
        cfg = LANGS[lang]
        od = Path(a.out) / lang
        od.mkdir(parents=True, exist_ok=True)
        tot_tok = sum(json.loads((SC / c / "manifest.json").read_text())["est_tokens_kept"]
                      for c in cfg["syn"])
        rate = min(1.0, a.target / tot_tok * 1.03)
        rows, chars, n_in = [], 0, 0
        for c in cfg["syn"]:
            with open(SC / c / "clean.jsonl", encoding="utf-8") as fh:
                for line in fh:
                    n_in += 1
                    d = json.loads(line)
                    t = d["text"]
                    k = key(t)
                    if k >= rate:
                        continue
                    score = d.get("s_disc", d.get("neighbour"))
                    rows.append((k, {"text": t, "corpus": c, "src_i": d.get("src_i"),
                                     "latent": d.get("latent"), "score": score}))
                    chars += len(t)
        rows.sort(key=lambda r: r[0])
        with open(od / "syn.jsonl", "w", encoding="utf-8") as fh:
            for k, r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        n_real = dump_ds(cfg["real"], od / "real.jsonl")
        n_eval = dump_ds(cfg["eval"], od / "eval.jsonl")
        meta = {"lang": lang, "syn_corpora": cfg["syn"], "pool_docs": n_in,
                "pool_est_tokens": tot_tok, "sample_rate": rate, "syn_docs": len(rows),
                "syn_est_tokens": chars // 4, "real_docs": n_real, "eval_docs": n_eval,
                "real_path": cfg["real"], "eval_path": cfg["eval"], "tokenizer": cfg["tok"],
                "order": "ascending md5(text)[:15] -- every prefix is a uniform sample"}
        if "neighbour" in cfg:
            meta["neighbour_docs"] = dump_ds(cfg["neighbour"], od / "neighbour.jsonl")
            meta["neighbour_path"] = cfg["neighbour"]
        (od / "meta.json").write_text(json.dumps(meta, indent=2))
        print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
